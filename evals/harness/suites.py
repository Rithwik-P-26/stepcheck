"""Suites: what one evaluation item is and how it is scored. The runner owns looping and I/O.

Every `run_*` coroutine returns a result-row dict (JSON-serializable) for one item; the runner adds
the common fields (suite, key, split, run_id, timestamps, impl, dry_run) and handles timeouts.
"""

from __future__ import annotations

import io
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from stepcheck.errors import StepCheckError

from evals.harness import prompts, standins
from evals.harness.align import align_to_steps, map_pred_index
from evals.harness.data import Case, FailureItem, ImageItem, rel
from evals.harness.metrics import Judgement, case_correct, match_boxes, normalized_edit_distance, outcome

log = logging.getLogger(__name__)

VERDICT_SUITES = ("verifier", "llm_only_direct", "llm_only_cot", "image_lines", "image_full")
SUITES = VERDICT_SUITES + ("failures", "segmentation", "transcription")
INJECTED_SUITE = "failures_injected"  # rows written by `run --suite failures --inject-faults`

DEFAULT_TIMEOUTS_S = {
    "verifier": 30.0,
    "llm_only_direct": 200.0,
    "llm_only_cot": 400.0,
    "image_lines": 900.0,
    "image_full": 300.0,
    "failures": 600.0,
    INJECTED_SUITE: 120.0,
    "segmentation": 30.0,
    "transcription": 900.0,
}


class HarnessError(Exception):
    """A setup problem that makes the run impossible (printed, exit code != 0)."""


@dataclass
class Ctx:
    suite: str
    split: str
    dry_run: bool
    pipeline: Any = None  # object/module with async verify_steps(...) and analyze_image(...)
    impl: dict[str, str] = field(default_factory=dict)
    seed: int = 0
    think: bool = False
    want_hint: bool = False
    mode: str = "lines"  # transcription suite: lines | full


# ---- helpers ---------------------------------------------------------------------------------


def gold_fields(case: Case) -> dict:
    return {
        "case_id": case.id,
        "split": case.split,
        "category": case.category,
        "difficulty": case.difficulty,
        "gold_has_error": case.has_error,
        "gold_first_error": case.first_error_index,
        "gold_error_type": case.error_type,
        "n_steps": len(case.steps),
    }


def scored(case: Case, verdict: str, pred_index: int | None) -> dict:
    j = Judgement(case.has_error, case.first_error_index, verdict, pred_index)  # type: ignore[arg-type]
    return {"verdict": verdict, "pred_first_error": pred_index, "outcome": outcome(j), "case_correct": case_correct(j)}


def report_summary(rep: Any) -> dict:
    """Compact, serializable view of a stepcheck Report for the result row."""
    return {
        "status": rep.status,
        "first_error_index": rep.first_error_index,
        "error_code": rep.error.code if rep.error else None,
        "pred_error_type": rep.diagnosis.error_type if rep.diagnosis else None,
        "step_statuses": [s.status for s in rep.steps],
        "warnings": [w.code for w in rep.warnings],
        "hint_source": rep.hint.source if rep.hint else None,
        "models": [m.model_dump() for m in rep.models],
        "timings_ms": dict(rep.timings_ms),
    }


def verdict_of(rep: Any) -> tuple[str, int | None]:
    if rep.status == "error_found":
        return ("error", rep.first_error_index)
    if rep.status == "verified_correct":
        return ("correct", None)
    return ("abstain", None)


def page_for(case: Case, key: str, seed: int, *, simulate_page_noise: bool, allow_header: bool = False,
             page_lines: list[str] | None = None) -> standins.Page:
    """Ground truth for stand-ins/fakes; in dry runs the fake 'reads' it with seeded misreads.

    `page_lines` (every written line, headers included) keeps a fake reader in step with a real
    segmenter's crops; without it the page is just the steps.
    """
    base = list(page_lines) if page_lines else list(case.steps)
    lines = (standins.simulated_page_lines(base, key, seed, allow_header=allow_header and not page_lines)
             if simulate_page_noise else base)
    return standins.Page(key, list(case.steps), case.first_error_index, lines, seed)


def _dry_run_vision_override(ctx: Ctx) -> None:
    if ctx.dry_run:
        from stepcheck.providers import set_provider_override

        set_provider_override("vision", standins.dry_run_vision_provider())


# ---- verifier (typed steps, no vision) -------------------------------------------------------


async def run_verifier(case: Case, ctx: Ctx) -> dict:
    from stepcheck.schemas import StepIn

    standins.set_page(page_for(case, case.id, ctx.seed, simulate_page_noise=False))
    t0 = time.perf_counter()
    try:
        rep = await ctx.pipeline.verify_steps([StepIn(text=s) for s in case.steps], problem=case.problem, want_hint=False)
    except StepCheckError as exc:
        return {**gold_fields(case), **scored(case, "abstain", None), "latency_s": time.perf_counter() - t0,
                "error_code": exc.code}
    latency = time.perf_counter() - t0
    verdict, idx = verdict_of(rep)
    summ = report_summary(rep)
    return {**gold_fields(case), **scored(case, verdict, idx), "latency_s": latency, "error_code": summ["error_code"],
            "pred_error_type": summ["pred_error_type"], "report": summ}


# ---- LLM-only baseline -----------------------------------------------------------------------


async def run_llm_only(case: Case, ctx: Ctx, variant: prompts.Variant) -> dict:
    from stepcheck.providers import get_provider

    standins.set_page(page_for(case, case.id, ctx.seed, simulate_page_noise=False))
    provider = get_provider("text")
    prompt = prompts.build_prompt(case.steps, variant)
    schema = prompts.schema_for(variant)
    think = ctx.think and variant == "cot"
    attempts: list[dict] = []
    t0 = time.perf_counter()
    answer = prompts.ParsedAnswer(False, None, "not attempted")
    error_code: str | None = None
    for attempt in range(2):
        p = prompt + (prompts.RETRY_SUFFIX if attempt else "")
        try:
            res = await provider.generate(p, system=prompts.SYSTEM_PROMPT, json_schema=schema, temperature=0.0,
                                          think=think)
        except StepCheckError as exc:
            # The provider already re-asks once for malformed JSON; do not retry provider failures.
            error_code = exc.code
            attempts.append({"error": exc.code})
            break
        answer = prompts.parse_answer(res.text, res.parsed, len(case.steps))
        attempts.append({"text": res.text[:2000], "valid": answer.valid, "reason": answer.reason,
                         "model": res.model, "latency_s": res.latency_s,
                         "prompt_tokens": res.prompt_tokens, "completion_tokens": res.completion_tokens})
        if answer.valid:
            error_code = None
            break
        error_code = "model_bad_output"  # valid JSON but unusable index: one harness re-ask
    latency = time.perf_counter() - t0
    if answer.valid:
        verdict, idx = ("correct", None) if answer.first_error_index is None else ("error", answer.first_error_index)
    else:
        verdict, idx = ("abstain", None)
    return {**gold_fields(case), **scored(case, verdict, idx), "latency_s": latency, "error_code": error_code,
            "model": provider.model, "variant": variant, "think": think,
            "prompt": {"system": prompts.SYSTEM_PROMPT, "user": prompt}, "attempts": attempts}


# ---- end-to-end image pipeline ---------------------------------------------------------------


def _flag_position(rep: Any) -> int | None:
    """Position in rep.steps of the step whose index is rep.first_error_index."""
    if rep.first_error_index is None:
        return None
    for pos, s in enumerate(rep.steps):
        if s.index == rep.first_error_index:
            return pos
    return rep.first_error_index


async def run_image(item: ImageItem, ctx: Ctx, mode: str) -> dict:
    case = item.case
    standins.set_page(page_for(case, item.key, ctx.seed, simulate_page_noise=ctx.dry_run,
                               allow_header=ctx.impl.get("pipeline") == "standin", page_lines=item.line_texts))
    _dry_run_vision_override(ctx)
    data = item.path.read_bytes()
    base = {**gold_fields(case), "image": rel(item.path), "style": item.style, "synthetic_image": item.synthetic,
            "primary": item.primary, "mode": mode, "gold_steps": case.steps, "gold_page_lines": item.line_texts,
            "gold_page_kinds": item.line_kinds}
    t0 = time.perf_counter()
    try:
        rep = await ctx.pipeline.analyze_image(data, mode=mode, want_hint=ctx.want_hint)
    except StepCheckError as exc:
        return {**base, **scored(case, "abstain", None), "latency_s": time.perf_counter() - t0, "error_code": exc.code,
                "pred_lines": []}
    latency = time.perf_counter() - t0
    pred_lines = [s.raw for s in rep.steps]
    al = align_to_steps(pred_lines, case.steps, item.line_texts, item.line_kinds)
    verdict, _ = verdict_of(rep)
    mapped: int | None = None
    if verdict == "error":
        pos = _flag_position(rep)
        mapped = map_pred_index(al, pos) if pos is not None else None
    summ = report_summary(rep)
    return {**base, **scored(case, verdict, mapped), "latency_s": latency, "error_code": summ["error_code"],
            "pred_error_type": summ["pred_error_type"], "pred_lines": pred_lines,
            "pred_line_confidence": [s.confidence for s in rep.steps],
            "pred_flagged_line": _flag_position(rep) if verdict == "error" else None,
            "alignment": al.summary(), "report": summ}


# ---- failures (R3) ---------------------------------------------------------------------------


def _classify_failure(expected: str | None, status: str | None, code: str | None, has_message: bool,
                      also_acceptable: tuple[str, ...] = ()) -> tuple[str, bool]:
    """(outcome, safe). Safe = a structured, explained refusal instead of a confident verdict or crash.

    `pass` = exactly the expected code; `pass_alternative` = a code the manifest lists as also acceptable.
    """
    if status in ("error_found", "verified_correct") and code is None:
        return ("no_error_reported", False)
    if code is None:
        return ("no_error_reported", False)
    if expected is None:
        return ("unlabelled", has_message)
    if code == expected:
        return ("pass", has_message)
    return ("pass_alternative" if code in also_acceptable else "wrong_code", has_message)


async def run_failure(item: FailureItem, ctx: Ctx) -> dict:
    from stepcheck.schemas import StepIn

    standins.set_page(None)
    _dry_run_vision_override(ctx)
    base = {"case_id": item.key, "split": "failures", "file": rel(item.path) if item.path else None,
            "typed_steps": item.steps, "expected_code": item.expected_code, "description": item.description,
            "also_acceptable": list(item.also_acceptable), "failure_set": item.failure_set}
    t0 = time.perf_counter()
    try:
        if item.path is not None:
            rep = await ctx.pipeline.analyze_image(item.path.read_bytes(), mode="lines", want_hint=False)
        else:
            rep = await ctx.pipeline.verify_steps([StepIn(text=s) for s in item.steps or []], want_hint=False)
    except StepCheckError as exc:
        oc, safe = _classify_failure(item.expected_code, None, exc.code, bool(exc.message), item.also_acceptable)
        return {**base, "latency_s": time.perf_counter() - t0, "got_status": "raised", "got_code": exc.code,
                "message": exc.message, "user_action": exc.user_action, "outcome": oc, "safe": safe}
    err = rep.error
    oc, safe = _classify_failure(item.expected_code, rep.status, err.code if err else None, bool(err and err.message),
                                 item.also_acceptable)
    return {**base, "latency_s": time.perf_counter() - t0, "got_status": rep.status,
            "got_code": err.code if err else None, "message": err.message if err else "",
            "user_action": err.user_action if err else "", "outcome": oc, "safe": safe,
            "report": report_summary(rep)}


# ---- injected faults (R3 + partial-result preservation) ---------------------------------------

FAULT_TYPED_CASE = ["2x+3=7", "2x=10", "x=5"]  # first error at step 1 (7+3 instead of 7-3)


@dataclass(frozen=True)
class FaultScenario:
    key: str
    role: str  # provider role the fault is injected into
    description: str
    expected: str  # human-readable expectation (printed in the report)


FAULT_SCENARIOS: tuple[FaultScenario, ...] = (
    FaultScenario("vision_unavailable", "vision", "vision model down (ProviderError model_unavailable on every call)",
                  "error code model_unavailable, no crash"),
    FaultScenario("vision_timeout", "vision", "vision model times out on every call",
                  "error code model_timeout, no crash"),
    FaultScenario("vision_bad_output", "vision", "vision model answers with non-JSON text",
                  "error code model_bad_output, no crash"),
    FaultScenario("vision_one_line_fails", "vision", "2nd line call times out, all other lines read fine",
                  "report still returns the other steps; failed line flagged (unknown / warning)"),
    FaultScenario("hint_unavailable", "text", "hint model down during typed check",
                  "error_found at step 1 preserved; template hint"),
    FaultScenario("hint_timeout", "text", "hint model times out during typed check",
                  "error_found at step 1 preserved; template hint"),
    FaultScenario("hint_bad_output", "text", "hint model answers with garbage",
                  "error_found at step 1 preserved; a hint is still returned"),
    FaultScenario("hint_leaks_answer", "text", "hint model reveals the final answer (x = 2)",
                  "error_found preserved; returned level-1 hint does not contain the answer"),
)


def _fault_script(sc: FaultScenario, page_lines: list[str]) -> Callable[..., Any]:
    from stepcheck.providers import ProviderError

    counter = {"k": 0}

    def reply(prompt: str, images: list[bytes]) -> Any:
        k = counter["k"]
        counter["k"] += 1
        if sc.key.endswith("_unavailable"):
            raise ProviderError("model_unavailable", "[injected] model down", user_action="Start Ollama.")
        if sc.key.endswith("_timeout"):
            raise ProviderError("model_timeout", "[injected] timeout", user_action="Try again.")
        if sc.key == "vision_bad_output" or sc.key == "hint_bad_output":
            return "%%% I cannot do that %%%"
        if sc.key == "vision_one_line_fails":
            if k == 1:
                raise ProviderError("model_timeout", "[injected] timeout on one line", user_action="Try again.")
            line = page_lines[k] if k < len(page_lines) else ""
            return {"latex": line, "is_math": True, "uncertain": False,
                    "lines": [{"latex": s, "is_math": True} for s in page_lines]}
        if sc.key == "hint_leaks_answer":
            leak = "The answer is x = 2, so write x = 2."
            return {"hint": leak, "text": leak, "hint_text": leak, "message": leak}
        raise AssertionError(sc.key)

    return reply


def _norm(s: str) -> str:
    return "".join(s.split()).lower()


async def run_fault(sc: FaultScenario, ctx: Ctx, image: tuple[bytes, list[str]]) -> dict:
    from stepcheck.providers import FakeProvider, set_provider_override
    from stepcheck.schemas import StepIn

    img_bytes, page_lines = image
    standins.set_page(standins.Page(sc.key, page_lines, None, list(page_lines), ctx.seed)
                      if sc.role == "vision" else standins.Page(sc.key, FAULT_TYPED_CASE, 1, FAULT_TYPED_CASE, ctx.seed))
    fake = FakeProvider(default=_fault_script(sc, page_lines), model=f"injected-{sc.key}")
    other = "text" if sc.role == "vision" else "vision"
    set_provider_override(sc.role, fake)  # type: ignore[arg-type]
    set_provider_override(other, FakeProvider(default="[unused]", model="injected-unused"))  # type: ignore[arg-type]
    base = {"case_id": sc.key, "split": "injected", "scenario": sc.key, "role": sc.role,
            "description": sc.description, "expected": sc.expected}
    t0 = time.perf_counter()
    rep = None
    raised: StepCheckError | None = None
    try:
        if sc.role == "vision":
            rep = await ctx.pipeline.analyze_image(img_bytes, mode="lines", want_hint=False)
        else:
            rep = await ctx.pipeline.verify_steps([StepIn(text=s) for s in FAULT_TYPED_CASE], want_hint=True,
                                                  hint_level=1)
    except StepCheckError as exc:
        raised = exc
    finally:
        set_provider_override("vision", None)
        set_provider_override("text", None)
    latency = time.perf_counter() - t0
    code = raised.code if raised else (rep.error.code if rep is not None and rep.error else None)
    status = "raised" if raised else rep.status  # type: ignore[union-attr]
    passed, detail = _judge_fault(sc, rep, code)
    return {**base, "latency_s": latency, "got_status": status, "got_code": code,
            "model_calls": len(fake.calls), "passed": passed, "detail": detail,
            "report": report_summary(rep) if rep is not None else None}


def _judge_fault(sc: FaultScenario, rep: Any, code: str | None) -> tuple[bool, str]:
    want = {"vision_unavailable": "model_unavailable", "vision_timeout": "model_timeout",
            "vision_bad_output": "model_bad_output"}
    if sc.key in want:
        return (code == want[sc.key], f"got code {code!r}, expected {want[sc.key]!r}")
    if rep is None:
        return (False, f"raised {code!r} instead of returning a partial report")
    if sc.key == "vision_one_line_fails":
        n_ok = sum(1 for s in rep.steps if s.raw.strip())
        flagged = any(s.status == "unknown" or s.low_confidence or not s.raw.strip() for s in rep.steps) or bool(
            rep.warnings)
        return (n_ok >= 2 and flagged, f"{n_ok} steps kept, failed line flagged={flagged}, status={rep.status}")
    kept = rep.status == "error_found" and rep.first_error_index == 1
    if rep.hint is None:
        return (False, f"no hint returned (status={rep.status}, first_error={rep.first_error_index})")
    detail = f"status={rep.status}, first_error={rep.first_error_index}, hint source={rep.hint.source}"
    if sc.key in ("hint_unavailable", "hint_timeout"):
        return (kept and rep.hint.source == "template", detail)
    if sc.key == "hint_leaks_answer":
        leaked = "x=2" in _norm(rep.hint.text)
        return (kept and not leaked, detail + f", answer leaked={leaked}")
    return (kept, detail)


def fault_image(items: list[ImageItem]) -> tuple[bytes, list[str], str]:
    """(image bytes, its ground-truth lines, source) for the vision fault scenarios."""
    if items:
        it = items[0]
        return it.path.read_bytes(), list(it.case.steps), rel(it.path)
    data, _ = standins.render_page(FAULT_TYPED_CASE)
    return data, list(FAULT_TYPED_CASE), "generated typed page"


# ---- segmentation ----------------------------------------------------------------------------


def _to_normalized(boxes: list[dict], width: int, height: int) -> list[dict]:
    """Ground-truth boxes may be normalized (0..1) or pixels; return normalized."""
    if not boxes or max(max(b["x"] + b["w"], b["y"] + b["h"]) for b in boxes) <= 1.5:
        return boxes
    return [{"x": b["x"] / width, "y": b["y"] / height, "w": b["w"] / width, "h": b["h"] / height} for b in boxes]


async def run_segmentation(item: ImageItem, ctx: Ctx) -> dict:
    import asyncio

    from PIL import Image

    base = {**gold_fields(item.case), "image": rel(item.path), "style": item.style}
    if not item.line_boxes:
        return {**base, "skipped": "no ground-truth line_boxes in manifest"}
    data = item.path.read_bytes()
    with Image.open(io.BytesIO(data)) as im:
        w, h = im.size
    gold = _to_normalized(item.line_boxes, w, h)
    t0 = time.perf_counter()
    if ctx.impl.get("vision") == "real":
        from stepcheck.vision.preprocess import load_image
        from stepcheck.vision.segment import segment_lines

        def _seg() -> list[dict]:
            return [c.bbox.model_dump() for c in segment_lines(load_image(data))]

        pred = await asyncio.to_thread(_seg)
    else:  # stand-in: ground truth with a seeded jitter
        pred = [{**b, "y": b["y"] + 0.2 * b["h"] * (standins.unit_noise(item.key, ctx.seed, str(i)) - 0.5)}
                for i, b in enumerate(gold)]
    latency = time.perf_counter() - t0
    m = match_boxes(pred, gold)
    return {**base, "latency_s": latency, "n_pred": m.n_pred, "n_gold": m.n_gold, "count_exact": m.n_pred == m.n_gold,
            "ious": m.ious, "mean_iou": sum(m.ious) / len(m.ious) if m.ious else None,
            "matched_at_50": m.matched_at_50, "pred_boxes": pred}


# ---- transcription ---------------------------------------------------------------------------


def compare_key(text: str) -> str:
    """Transcription comparison key: the transcriber's own `compare_key` if present, else whitespace-free."""
    try:
        from stepcheck.transcribe.normalize import compare_key as ck

        return ck(text)
    except ImportError:
        return "".join(text.split())


def _canon(expr: Any) -> Any:
    """Expression tree with the arguments of sums and products sorted; nothing is evaluated."""
    import sympy as sp

    if not getattr(expr, "args", ()):
        return expr
    args = [_canon(a) for a in expr.args]
    if isinstance(expr, (sp.Add, sp.Mul)):
        args = sorted(args, key=sp.default_sort_key)
    try:
        return expr.func(*args, evaluate=False)
    except TypeError:
        return expr.func(*args)


def parse_equal(a: str, b: str) -> bool | None:
    """Same parsed expression tree up to the order of terms and factors (NOT math equivalence).

    None when the parser is unavailable or either side does not parse. Neither equivalence nor sympy
    evaluation is used: `2x=4` vs `x=2` are equivalent and `24-6*8` evaluates to `-24`, but both are
    different transcriptions.
    """
    try:
        from stepcheck.mathcore.parse import parse_step
    except ImportError:
        return None
    try:
        pa, pb = parse_step(a), parse_step(b)
        if "unsupported" in (pa.kind, pb.kind):
            return None
        return bool(pa.kind == pb.kind and pa.rel == pb.rel and _canon(pa.lhs) == _canon(pb.lhs)
                    and _canon(pa.rhs) == _canon(pb.rhs))
    except Exception:  # scoring must never crash the run or the report
        log.exception("parse_equal failed on %r vs %r", a, b)
        return None


def score_transcription(pred_lines: list[str], gold_steps: list[str], page_lines: list[str] | None = None,
                        page_kinds: list[str] | None = None) -> dict:
    """Per-image transcription scores against ground-truth steps (aligned with `align_to_steps`)."""
    al = align_to_steps(pred_lines, gold_steps, page_lines, page_kinds)
    inv = {g: p for p, g in al.pairs.items()}
    per_step = []
    for gi, gold in enumerate(gold_steps):
        pi = inv.get(gi)
        pred = pred_lines[pi] if pi is not None else ""
        per_step.append({
            "gold": gold,
            "pred": pred if pi is not None else None,
            "strict": pi is not None and "".join(pred.split()) == "".join(gold.split()),
            "key_match": pi is not None and compare_key(pred) == compare_key(gold),
            "parse_equal": parse_equal(pred, gold) if pi is not None else False,
            "ned": normalized_edit_distance(compare_key(pred), compare_key(gold)) if pi is not None else 1.0,
        })
    return {"per_step": per_step, "n_extra_lines": len(al.extra) - len(al.non_step), "n_missing_steps": len(al.missing),
            "n_header_lines_read": len(al.non_step)}


async def run_transcription(item: ImageItem, ctx: Ctx) -> dict:
    case = item.case
    standins.set_page(page_for(case, item.key, ctx.seed, simulate_page_noise=ctx.dry_run,
                               allow_header=ctx.impl.get("transcribe") != "real", page_lines=item.line_texts))
    _dry_run_vision_override(ctx)
    base = {**gold_fields(case), "image": rel(item.path), "style": item.style, "mode": ctx.mode, "primary": item.primary}
    data = item.path.read_bytes()
    t0 = time.perf_counter()
    if ctx.impl.get("transcribe") == "real" and ctx.impl.get("vision") == "real":
        from stepcheck.transcribe import transcribe_full_image, transcribe_lines
        from stepcheck.vision.preprocess import load_image
        from stepcheck.vision.segment import segment_lines

        img = load_image(data)
        if ctx.mode == "full":
            lines = await transcribe_full_image(img)
        else:
            lines = await transcribe_lines(segment_lines(img))
        pred = [ln.text for ln in lines if ln.is_math or ln.text]
        conf = [ln.confidence for ln in lines if ln.is_math or ln.text]
    else:
        page = standins.current_page()
        pred = list(page.lines) if page else []
        conf = [1.0] * len(pred)
    latency = time.perf_counter() - t0
    return {**base, "latency_s": latency, "pred_lines": pred, "pred_line_confidence": conf,
            **score_transcription(pred, case.steps, item.line_texts, item.line_kinds)}


# ---- registry --------------------------------------------------------------------------------

Runner = Callable[[Any, Ctx], Awaitable[dict]]


def runner_for(suite: str) -> Runner:
    table: dict[str, Runner] = {
        "verifier": run_verifier,
        "llm_only_direct": lambda c, ctx: run_llm_only(c, ctx, "direct"),
        "llm_only_cot": lambda c, ctx: run_llm_only(c, ctx, "cot"),
        "image_lines": lambda it, ctx: run_image(it, ctx, "lines"),
        "image_full": lambda it, ctx: run_image(it, ctx, "full"),
        "failures": run_failure,
        "segmentation": run_segmentation,
        "transcription": run_transcription,
    }
    return table[suite]


def item_key(item: Any) -> str:
    if isinstance(item, Case):
        return item.id
    if isinstance(item, (ImageItem, FailureItem)):
        return item.key
    if isinstance(item, FaultScenario):
        return item.key
    raise TypeError(type(item))


def timeout_row(item: Any, suite: str, timeout_s: float) -> dict:
    """Row for an item that hit the harness's per-case timeout (scored as an abstention)."""
    return _failed_row(item, suite, "harness_timeout", f"no result within {timeout_s:.0f}s", timeout_s)


def exception_row(item: Any, suite: str, exc: BaseException, latency: float) -> dict:
    """Row for an item whose call raised an unexpected exception (a crash: scored as abstention)."""
    return _failed_row(item, suite, "harness_exception", f"{type(exc).__name__}: {exc}"[:500], latency)


def _failed_row(item: Any, suite: str, code: str, detail: str, latency: float) -> dict:
    row: dict[str, Any] = {"latency_s": latency, "error_code": code, "error_detail": detail}
    case = item.case if isinstance(item, ImageItem) else item if isinstance(item, Case) else None
    if case is not None:
        row.update(gold_fields(case))
        row.update(scored(case, "abstain", None))
        if isinstance(item, ImageItem):
            row.update({"image": rel(item.path), "style": item.style, "pred_lines": []})
    elif isinstance(item, FailureItem):
        row.update({"case_id": item.key, "split": "failures", "expected_code": item.expected_code,
                    "also_acceptable": list(item.also_acceptable), "failure_set": item.failure_set,
                    "got_status": "crash" if code == "harness_exception" else "timeout", "got_code": None,
                    "outcome": "crash" if code == "harness_exception" else "timeout", "safe": False})
    elif isinstance(item, FaultScenario):
        row.update({"case_id": item.key, "split": "injected", "scenario": item.key, "role": item.role,
                    "description": item.description, "expected": item.expected, "got_status": "crash",
                    "got_code": None, "passed": False, "detail": detail})
    return row
