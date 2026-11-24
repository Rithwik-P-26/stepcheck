"""Dry-run stand-ins: deterministic fakes for everything that needs the live model.

Numbers produced with stand-ins are PLUMBING CHECKS, NOT MEASUREMENTS. Every result row records which
components were real and which were stand-ins (`impl`), and the report prints a banner for dry runs.

- `StandinPipeline` mimics `stepcheck.pipeline` (verify_steps / analyze_image). It is an oracle with
  seeded noise: it knows the current case's ground truth (set via `set_page`) and answers wrongly
  for a deterministic ~15% of cases. It routes model work through `stepcheck.providers.get_provider`
  so that provider overrides (dry-run fakes, injected faults) behave like in the real pipeline.
- `dry_run_vision_provider()` / `dry_run_judge_provider()` are `FakeProvider`s scripted from the
  current page / case.
- `write_synthetic_data()` writes a tiny hand-checked data set (cases, rendered pages, failure files)
  so tests and dry runs work before problem-gen / handwriting-render deliver.
"""

from __future__ import annotations

import contextvars
import hashlib
import io
import json
from dataclasses import dataclass, field
from pathlib import Path

from stepcheck.errors import StepCheckError
from stepcheck.schemas import AppError, ErrorDiagnosis, Hint, ModelInfo, Report, ReportWarning, StepIn, StepResult

from evals.harness.align import align_lines, map_pred_index

STANDIN_LINE_PROMPT = "[stand-in] transcribe this line"
STANDIN_FULL_PROMPT = "[stand-in] transcribe every line"
_LINE_SCHEMA = {"type": "object", "properties": {"latex": {"type": "string"}}, "required": ["latex"]}
_FULL_SCHEMA = {"type": "object", "properties": {"lines": {"type": "array"}}, "required": ["lines"]}


@dataclass
class Page:
    """Ground truth of the item under test, visible to stand-ins only."""

    key: str
    steps: list[str]
    first_error_index: int | None
    lines: list[str] = field(default_factory=list)  # what the simulated page "shows" (may add a header)
    seed: int = 0


_page: contextvars.ContextVar[Page | None] = contextvars.ContextVar("standin_page", default=None)


def set_page(page: Page | None) -> None:
    _page.set(page)


def current_page() -> Page | None:
    return _page.get()


def unit_noise(key: str, seed: int, salt: str = "") -> float:
    """Deterministic pseudo-random number in [0, 1) from a key."""
    h = hashlib.sha256(f"{seed}:{salt}:{key}".encode()).digest()
    return int.from_bytes(h[:8], "big") / 2**64


def noisy_answer(page: Page, salt: str, p_wrong: float = 0.15) -> tuple[str, int | None]:
    """(verdict, gold-space index) that matches the ground truth except for a seeded ~p_wrong share."""
    n = len(page.steps)
    gold = page.first_error_index
    u = unit_noise(page.key, page.seed, salt)
    if u < p_wrong / 3:
        return ("abstain", None)
    if u < 2 * p_wrong / 3:
        if gold is None:
            return ("error", 1 + int(unit_noise(page.key, page.seed, salt + "i") * max(1, n - 1)))
        return ("correct", None)
    if u < p_wrong and gold is not None:
        return ("error", gold + 1 if gold + 1 < n else gold - 1 if gold > 1 else gold)
    return ("error", gold) if gold is not None else ("correct", None)


def simulated_page_lines(steps: list[str], key: str, seed: int, *, allow_header: bool = True) -> list[str]:
    """Page content for a dry run: sometimes a one-character misread and (stand-in pipeline only, where no
    real segmenter counts the lines on the image) sometimes an extra header line on top."""
    lines = list(steps)
    if allow_header and unit_noise(key, seed, "header") < 0.25:
        lines = ["Q1."] + lines
    if unit_noise(key, seed, "misread") < 0.25 and len(steps) > 1:
        k = len(lines) - 1
        lines[k] = lines[k].replace("x", "y", 1) if "x" in lines[k] else lines[k] + "1"
    return lines


def dry_run_vision_provider():  # -> FakeProvider
    """FakeProvider that 'reads' the current simulated page, one line per call (or all at once)."""
    from stepcheck.providers import FakeProvider

    counter = {"k": 0}

    def reply(prompt: str, images: list[bytes]) -> dict:
        # One reply shape that satisfies both the per-line schema (latex/is_math/uncertain) and the
        # whole-page schema (lines), so the same fake drives the real transcriber and the stand-in.
        page = current_page()
        lines = page.lines if page else []
        k = counter["k"]
        counter["k"] += 1
        return {
            "latex": lines[k] if k < len(lines) else "",
            "is_math": True,
            "uncertain": False,
            "lines": [{"latex": s, "is_math": True} for s in lines],
        }

    return FakeProvider(default=reply, model="dry-run-fake-vision")


def dry_run_judge_provider(variant: str):  # -> FakeProvider
    """FakeProvider that plays the LLM-only judge from the current page's ground truth (+ noise)."""
    from stepcheck.providers import FakeProvider

    def reply(prompt: str, images: list[bytes]) -> str | dict:
        page = current_page()
        if page is None:
            return {"first_error_index": None}
        verdict, idx = noisy_answer(page, salt="judge-" + variant, p_wrong=0.35)
        if verdict == "abstain":
            return "I am not sure which step is wrong."
        out: dict = {"first_error_index": idx}
        if variant == "cot":
            out = {"reasoning": "[dry-run stand-in reasoning]", **out}
        return out

    return FakeProvider(default=reply, model="dry-run-fake-judge")


class StandinPipeline:
    """Stand-in for `stepcheck.pipeline` with the same two coroutine signatures."""

    async def verify_steps(
        self, steps: list[StepIn], *, problem: str | None = None, want_hint: bool = True, hint_level: int = 1
    ) -> Report:
        texts = [s.text for s in steps]
        if len(texts) < 2:
            err = AppError(code="too_few_steps", message="Need at least two steps.", user_action="Add a step.")
            return Report(status="cannot_verify", steps=_results(texts, None, None), error=err)
        page = current_page() or Page("unknown", texts, None)
        verdict, gold_idx = noisy_answer(page, salt="verifier")
        if verdict == "abstain":
            err = AppError(code="parse_failed", message="Could not check these steps.", user_action="Edit them.")
            return Report(status="cannot_verify", steps=_results(texts, None, None), error=err)
        if verdict == "correct":
            return Report(status="verified_correct", steps=_results(texts, None, None))
        al = align_lines(page.steps, texts)  # gold step -> transcribed line
        line_idx = map_pred_index(al, gold_idx) if gold_idx is not None else None
        line_idx = line_idx if line_idx is not None and line_idx >= 1 else min(1, len(texts) - 1)
        report = Report(
            status="error_found",
            steps=_results(texts, line_idx, "error"),
            first_error_index=line_idx,
            diagnosis=ErrorDiagnosis(error_type="other", title="[stand-in]", explanation="[stand-in]"),
        )
        if want_hint:
            await self._add_hint(report, hint_level)
        return report

    async def _add_hint(self, report: Report, level: int) -> None:
        from stepcheck.providers import get_provider

        try:
            res = await get_provider("text").generate("[stand-in] write a hint", timeout_s=30)
            report.hint = Hint(text=res.text[:200], level=level, source="llm")
            report.models.append(ModelInfo(role="text", provider=res.provider, model=res.model, latency_s=res.latency_s))
        except StepCheckError as exc:
            report.hint = Hint(text="Compare this step with the one before it.", level=level, source="template")
            report.warnings.append(ReportWarning(code="hint_fallback_template", message=exc.code))

    async def analyze_image(self, data: bytes, *, mode: str = "lines", want_hint: bool = True) -> Report:
        from stepcheck.providers import get_provider

        bad = _image_problem(data)
        if bad is not None:
            return Report(status="unreadable", error=AppError(code=bad, message="[stand-in] image problem"))
        provider = get_provider("vision")
        page = current_page()
        n_lines = len(page.lines) if page else 3
        texts: list[str] = []
        warnings: list[ReportWarning] = []
        try:
            if mode == "full":
                res = await provider.generate(STANDIN_FULL_PROMPT, images=[data], json_schema=_FULL_SCHEMA)
                texts = [str(e.get("latex", "")) for e in (res.parsed or {}).get("lines", [])]
            else:
                for k in range(n_lines):
                    try:
                        res = await provider.generate(STANDIN_LINE_PROMPT, images=[data], json_schema=_LINE_SCHEMA)
                        texts.append(str((res.parsed or {}).get("latex", "")))
                    except StepCheckError as exc:
                        if k == 0 and exc.code == "model_unavailable":
                            raise
                        texts.append("")
                        warnings.append(ReportWarning(code="line_transcription_failed", message=exc.code, step_index=k))
        except StepCheckError as exc:
            return Report(status="unreadable", error=exc.to_app_error())
        report = await self.verify_steps([StepIn(text=t) for t in texts], want_hint=want_hint)
        report.warnings.extend(warnings)
        return report


def _image_problem(data: bytes) -> str | None:
    """Minimal stand-in image gate: undecodable -> image_unreadable, no ink -> no_math_found."""
    from PIL import Image, UnidentifiedImageError

    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except (UnidentifiedImageError, OSError, ValueError):
        return "image_unreadable"
    lo, _ = img.convert("L").getextrema()
    return "no_math_found" if lo > 200 else None


def _results(texts: list[str], err_idx: int | None, status: str | None) -> list[StepResult]:
    out = []
    for i, t in enumerate(texts):
        st = "given" if i == 0 else ("error" if i == err_idx else "unknown" if err_idx and i > err_idx else "ok")
        out.append(StepResult(index=i, raw=t, latex=t, status=st if t else "unknown", parse_ok=bool(t)))
    return out


# ---- tiny synthetic data set (hand-checked) --------------------------------------------------

SYNTHETIC_CASES: list[dict] = [
    {"id": "syn-lin-001", "split": "dev", "category": "linear_equation", "difficulty": 1,
     "steps": ["2x+3=7", "2x=4", "x=2"], "label": [False, None, None]},
    {"id": "syn-lin-002", "split": "dev", "category": "linear_equation", "difficulty": 1,
     "steps": ["2x+3=7", "2x=10", "x=5"], "label": [True, 1, "sign_error"]},
    {"id": "syn-lin-003", "split": "dev", "category": "linear_equation", "difficulty": 2,
     "steps": ["3(x-2)=12", "3x-6=12", "3x=18", "x=6"], "label": [False, None, None]},
    {"id": "syn-lin-004", "split": "dev", "category": "linear_equation", "difficulty": 2,
     "steps": ["3(x-2)=12", "3x-2=12", "3x=14", "x=14/3"], "label": [True, 1, "distribution_error"]},
    {"id": "syn-quad-001", "split": "dev", "category": "quadratic_equation", "difficulty": 3,
     "steps": ["x^2-5x+6=0", "(x-2)(x-3)=0", "x=2 \\text{ or } x=3"], "label": [False, None, None]},
    {"id": "syn-quad-002", "split": "dev", "category": "quadratic_equation", "difficulty": 3,
     "steps": ["x^2-5x+6=0", "(x-1)(x-6)=0", "x=1 \\text{ or } x=6"], "label": [True, 1, "factoring_error"]},
    {"id": "syn-simp-001", "split": "test", "category": "simplify", "difficulty": 1,
     "steps": ["2x+3x-4", "5x-4"], "label": [False, None, None]},
    {"id": "syn-simp-002", "split": "test", "category": "simplify", "difficulty": 1,
     "steps": ["2x+3x-4", "6x-4"], "label": [True, 1, "combine_like_terms"]},
    {"id": "syn-exp-001", "split": "test", "category": "exponents", "difficulty": 2,
     "steps": ["x^2 \\cdot x^3", "x^5"], "label": [False, None, None]},
    {"id": "syn-exp-002", "split": "test", "category": "exponents", "difficulty": 2,
     "steps": ["x^2 \\cdot x^3", "x^6"], "label": [True, 1, "exponent_rule"]},
    {"id": "syn-lin-005", "split": "test", "category": "linear_equation", "difficulty": 3,
     "steps": ["5x-7=2x+8", "3x-7=8", "3x=15", "x=5"], "label": [False, None, None]},
    {"id": "syn-lin-006", "split": "test", "category": "linear_equation", "difficulty": 3,
     "steps": ["5x-7=2x+8", "3x-7=8", "3x=1", "x=1/3"], "label": [True, 2, "sign_error"]},
]


def _case_json(c: dict) -> dict:
    has, idx, et = c["label"]
    return {"id": c["id"], "split": c["split"], "category": c["category"], "difficulty": c["difficulty"],
            "problem": c["steps"][0], "steps": c["steps"],
            "label": {"has_error": has, "first_error_index": idx, "error_type": et}, "seed": 0, "image": True}


def render_page(lines: list[str], *, width: int = 900, line_h: int = 90) -> tuple[bytes, list[dict]]:
    """Plain typed-text 'page' (NOT handwriting) with ground-truth normalized line boxes."""
    from PIL import Image, ImageDraw, ImageFont

    height = line_h * (len(lines) + 1)
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.load_default(size=48)
    except TypeError:  # very old Pillow
        font = ImageFont.load_default()
    boxes = []
    for i, text in enumerate(lines):
        y = line_h // 2 + i * line_h
        draw.text((40, y), text, fill="black", font=font)
        x0, y0, x1, y1 = draw.textbbox((40, y), text, font=font)
        boxes.append({"x": x0 / width, "y": y0 / height, "w": (x1 - x0) / width, "h": (y1 - y0) / height})
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92)
    return buf.getvalue(), boxes


def write_synthetic_data(data_dir: Path, *, with_images: bool = True) -> None:
    """Write the tiny synthetic data set in the SPEC section-5 layout under `data_dir`."""
    data_dir.mkdir(parents=True, exist_ok=True)
    cases = [_case_json(c) for c in SYNTHETIC_CASES]
    (data_dir / "cases.jsonl").write_text("".join(json.dumps(c) + "\n" for c in cases), encoding="utf-8")
    if not with_images:
        return
    img_dir = data_dir / "images"
    fail_dir = img_dir / "failures"
    fail_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    for n, c in enumerate(cases):
        header = [f"Q{n + 1}."] if n % 3 == 0 else []  # some pages carry a header line, like render's pages
        lines = header + c["steps"]
        kinds = ["header"] * len(header) + ["math"] * len(c["steps"])
        renders = [("typed", 90, True)] + ([("typed-wide", 120, False)] if n < 2 else [])  # mini style study
        for style, line_h, primary in renders:
            data, boxes = render_page(lines, line_h=line_h)
            name = f"{c['id']}__{style}.jpg"
            (img_dir / name).write_bytes(data)
            manifest.append({"id": c["id"], "style": style, "path": f"images/{name}", "line_boxes": boxes,
                             "line_texts": lines, "line_kinds": kinds, "primary": primary,
                             "style_study": not primary, "difficulty": c["difficulty"], "synthetic": True})
    (data_dir / "images_manifest.jsonl").write_text("".join(json.dumps(m) + "\n" for m in manifest), encoding="utf-8")
    from PIL import Image

    blank = io.BytesIO()
    Image.new("RGB", (800, 600), "white").save(blank, format="JPEG")
    (fail_dir / "blank_page.jpg").write_bytes(blank.getvalue())
    (fail_dir / "corrupt.jpg").write_bytes(b"\xff\xd8\xff not really a jpeg")
    fm = [
        {"file": "blank_page.jpg", "expected_code": "no_math_found", "description": "empty page"},
        {"file": "corrupt.jpg", "expected_code": "image_unreadable", "description": "truncated file"},
    ]
    (fail_dir / "failures_manifest.jsonl").write_text("".join(json.dumps(m) + "\n" for m in fm), encoding="utf-8")
