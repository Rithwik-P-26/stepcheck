"""Blind reference reader (benchmark only, never part of the product): subset, blinding and scoring.

`select`: a deterministic, documented subset of held-out synthetic pages: test split, primary renders,
10 per style (default), label-balanced as far as each style allows (see `subset`), each (style, label)
cell filled by a round-robin over categories (each category in key order). The images are copied under random file names into an empty folder, in batches of
`--batch` files per sub-folder; the name -> item key mapping is written to a separate file that the
reader never sees.

`score`: reads the reader's answers (`{"<file name>": {"lines": [{"text", "is_math"}...],
"first_wrong": <index into lines or null>}}`) and scores them with the harness's own scorer:
transcription vs ground truth (`score_transcription`), the reader's own first-wrong-line judgement
(mapped to a ground-truth step with the image-suite alignment rule), and the reader's math lines run
through StepCheck's sympy verifier (`verify_steps`, no model: want_hint off).

    uv run python -m evals.harness.reference select --dest <empty dir> --mapping <file>
    uv run python -m evals.harness.reference score --answers <json> --mapping <file> --reader claude-opus
"""

from __future__ import annotations

import argparse
import asyncio
import json
import secrets
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from evals.harness.align import align_to_steps, map_pred_index
from evals.harness.cli import V2_RESULTS_DIR, round_robin_limit
from evals.harness.data import DEFAULT_DATA_DIR, ImageItem, harness_fingerprint, load_image_items, rel
from evals.harness.runner import append_row
from evals.harness.suites import gold_fields, score_transcription, scored

SUITE = "reference_reader"
STYLES = ("clean", "messy", "notebook", "photo")


def subset(data_dir: Path, per_cell: int = 5, split: str = "test") -> list[ImageItem]:
    """Deterministic subset: 2*per_cell pages per style, label-balanced as far as the style allows.

    In the rendered set style and label are confounded (e.g. few correct `photo` pages), so per style the
    scarcer label contributes min(per_cell, available) pages and the other label fills up to 2*per_cell.
    Within a (style, label) cell: round-robin over categories, each category in key order.
    """
    items = [it for it in load_image_items(split, data_dir) if it.primary]
    chosen: list[ImageItem] = []
    for style in STYLES:
        cells = {e: [it for it in items if it.style == style and it.case.has_error == e] for e in (False, True)}
        scarce = min(cells, key=lambda e: (len(cells[e]), e))
        take = {scarce: min(per_cell, len(cells[scarce]))}
        take[not scarce] = min(2 * per_cell - take[scarce], len(cells[not scarce]))
        for e in (False, True):
            chosen += round_robin_limit(cells[e], take[e], lambda it: it.case.category)
    return chosen


def blind_copy(items: list[ImageItem], dest: Path, batch: int, rng: secrets.SystemRandom | None = None) -> dict:
    """Copy images under random names into dest/batch-<k>/; return {"batches": {...}, "files": {name: key}}."""
    if dest.exists() and any(dest.iterdir()):
        raise SystemExit(f"{dest} is not empty")
    dest.mkdir(parents=True, exist_ok=True)
    rng = rng or secrets.SystemRandom()
    order = list(items)
    rng.shuffle(order)
    files: dict[str, str] = {}
    batches: dict[str, list[str]] = {}
    for i, it in enumerate(order):
        b = f"batch-{i // batch + 1}"
        name = f"img-{secrets.token_hex(4)}{it.path.suffix.lower()}"
        (dest / b).mkdir(exist_ok=True)
        shutil.copyfile(it.path, dest / b / name)
        files[name] = it.key
        batches.setdefault(b, []).append(name)
    return {"batches": batches, "files": files}


def _math_lines(ans: dict) -> tuple[list[str], int | None]:
    """The reader's math lines and the position of its first-wrong flag among them (None = no flag)."""
    lines = ans.get("lines") or []
    math_pos: dict[int, int] = {}
    texts: list[str] = []
    for i, ln in enumerate(lines):
        text = str(ln.get("text", "") if isinstance(ln, dict) else ln).strip()
        is_math = bool(ln.get("is_math", True)) if isinstance(ln, dict) else True
        if is_math and text:
            math_pos[i] = len(texts)
            texts.append(text)
    fw = ans.get("first_wrong")
    flag = math_pos.get(fw) if isinstance(fw, int) else None
    return texts, flag


async def score_one(item: ImageItem, ans: dict | None, reader: str) -> dict:
    from stepcheck import pipeline
    from stepcheck.schemas import StepIn

    case = item.case
    base = {"suite": SUITE, "key": item.key, "reader": reader, **gold_fields(case), "image": rel(item.path),
            "style": item.style, "synthetic_image": item.synthetic, "gold_steps": case.steps}
    if ans is None:
        return {**base, "answered": False, **scored(case, "abstain", None),
                "sympy": {**scored(case, "abstain", None)}}
    texts, flag = _math_lines(ans)
    al = align_to_steps(texts, case.steps, item.line_texts, item.line_kinds)
    fw = ans.get("first_wrong")
    if fw is None:
        judge = scored(case, "correct", None)
    elif flag is None:
        judge = scored(case, "error", None)  # flagged a non-math or out-of-range line: never correct
    else:
        judge = scored(case, "error", map_pred_index(al, flag))
    sym: dict[str, Any]
    if len(texts) >= 1:
        rep = await pipeline.verify_steps([StepIn(text=t) for t in texts], problem=None, want_hint=False)
        verdict = {"error_found": "error", "verified_correct": "correct"}.get(rep.status, "abstain")
        pos = next((p for p, s in enumerate(rep.steps) if s.index == rep.first_error_index), None)
        mapped = map_pred_index(al, pos) if verdict == "error" and pos is not None else None
        sym = {**scored(case, verdict, mapped), "status": rep.status,
               "error_code": rep.error.code if rep.error else None,
               "step_statuses": [s.status for s in rep.steps]}
    else:
        sym = {**scored(case, "abstain", None), "status": "no_lines", "error_code": None}
    return {**base, "answered": True, "pred_lines": texts, "reader_first_wrong": fw, "reader_raw": ans,
            "alignment": al.summary(), **judge, "sympy": sym,
            **score_transcription(texts, case.steps, item.line_texts, item.line_kinds)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m evals.harness.reference", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select")
    s.add_argument("--dest", type=Path, required=True)
    s.add_argument("--mapping", type=Path, required=True)
    s.add_argument("--per-cell", type=int, default=5)
    s.add_argument("--batch", type=int, default=10)
    s.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    c = sub.add_parser("score")
    c.add_argument("--answers", type=Path, nargs="+", required=True)
    c.add_argument("--mapping", type=Path, required=True)
    c.add_argument("--reader", required=True)
    c.add_argument("--out", type=Path, default=V2_RESULTS_DIR / "reference_reader__test.jsonl")
    c.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    a = ap.parse_args(argv)
    if a.cmd == "select":
        items = subset(a.data_dir, a.per_cell)
        m = blind_copy(items, a.dest, a.batch)
        m["rule"] = (f"test split, primary renders; {2 * a.per_cell} per style; the scarcer label of the style gives "
                     f"min({a.per_cell}, available) pages, the other label fills the rest; within a cell a "
                     "round-robin over categories (key order)")
        m["keys"] = [it.key for it in items]
        a.mapping.write_text(json.dumps(m, indent=2) + "\n", encoding="utf-8")
        print(f"{len(items)} images in {len(m['batches'])} batches", file=sys.stderr)
        return 0
    mapping = json.loads(a.mapping.read_text(encoding="utf-8"))
    answers: dict[str, dict] = {}
    for f in a.answers:
        answers.update(json.loads(f.read_text(encoding="utf-8")))
    by_key = {it.key: it for it in load_image_items("test", a.data_dir)}

    async def go() -> None:
        from stepcheck import pipeline

        await pipeline.startup()
        try:
            for name, key in sorted(mapping["files"].items(), key=lambda kv: kv[1]):
                row = await score_one(by_key[key], answers.get(name), a.reader)
                row.update({"blind_file": name, "harness_version": harness_fingerprint(), "dry_run": False,
                            "ts": datetime.now(UTC).isoformat(timespec="seconds")})
                append_row(a.out, row)
        finally:
            await pipeline.shutdown()

    a.out.parent.mkdir(parents=True, exist_ok=True)
    asyncio.run(go())
    print(f"scored {len(mapping['files'])} -> {rel(a.out)}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
