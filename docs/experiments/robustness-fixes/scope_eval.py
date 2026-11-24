"""Rates of `stepcheck.mathcore.scope.classify_scope` on SAVED reads (no model calls).

In-scope pages (every synthetic case is in scope): the dev split and the old test split, both development data
(the old test split is SEEN and was tuned on). Out-of-scope pages: hand transcriptions of the real failure photos
(tests/mathcore/data/scope_real_failure_hand_reads.json; the saved failure rows have no reads). Real in-scope
photos (AI-labelled) are reported for information only.

Run from the repository root:  uv run python docs/experiments/robustness-fixes/scope_eval.py [--out FILE]
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from stepcheck.mathcore.scope import ScopeLine, classify_scope

ROOT = Path(__file__).resolve().parents[3]
RES = ROOT / "evals" / "results"
TX = ROOT / "docs" / "experiments" / "transcription" / "results"


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def page_rows(path: Path) -> list[tuple[str, list[ScopeLine]]]:
    """Harness rows: `pred_lines` are the lines the pipeline kept as math (headers already dropped)."""
    return [(r["key"], [ScopeLine(t) for t in r["pred_lines"]]) for r in _jsonl(path)]


def all_lines_rows(path: Path) -> list[tuple[str, list[ScopeLine]]]:
    """Transcription-suite rows: every line read on the page, headers included (no is_math flag saved)."""
    return [(r["key"], [ScopeLine(t) for t in r["pred_lines"]]) for r in _jsonl(path)]


def per_line_rows(path: Path) -> list[tuple[str, list[ScopeLine]]]:
    """Dev experiment rows: one row per line (`id` = page#k), with the model's is_math flag."""
    pages: dict[str, list[tuple[int, ScopeLine]]] = defaultdict(list)
    for r in _jsonl(path):
        page, k = r["id"].rsplit("#", 1)
        pages[page].append((int(k), ScopeLine(r.get("pred") or "", bool(r.get("is_math_pred", True)))))
    return [(p, [ln for _, ln in sorted(v, key=lambda t: t[0])]) for p, v in sorted(pages.items())]


def gold_typed() -> list[tuple[str, list[ScopeLine]]]:
    """The typed steps of every dev + old-test case (ground truth, no reading errors)."""
    return [(r["id"], [ScopeLine(t) for t in r["steps"]]) for r in _jsonl(ROOT / "evals" / "data" / "cases.jsonl")
            if r["split"] in ("dev", "test")]


def gold_pages() -> list[tuple[str, list[ScopeLine]]]:
    """Every rendered dev + old-test page as perfectly read lines, headers included (is_math from the line kind)."""
    out = []
    for r in _jsonl(ROOT / "evals" / "data" / "images_manifest.jsonl"):
        if r.get("split") in ("dev", "test") and r.get("line_texts"):
            out.append((Path(r["path"]).stem, [ScopeLine(t, k == "math") for t, k in
                                               zip(r["line_texts"], r["line_kinds"])]))
    return out


SETS = {
    "dev+test / gold typed steps": gold_typed,
    "dev+test / gold page lines (all renders)": gold_pages,
    # dev split (75 pages each read)
    "dev / per-line GT crops (v3)": lambda: per_line_rows(TX / "dev_all_v3_strike_h300.jsonl"),
    "dev / whole-page reads": lambda: per_line_rows(TX / "dev_full.jsonl"),
    "dev / segmenter crops (23-page screen)": lambda: per_line_rows(TX / "screen_v3_seg_fracfix.jsonl"),
    # old test split, SEEN (90 pages each, 30 style-study re-renders)
    "test / image_lines (kept lines)": lambda: page_rows(RES / "image_lines__test.jsonl"),
    "test / image_full (kept lines)": lambda: page_rows(RES / "image_full__test.jsonl"),
    "test / image_lines style study": lambda: page_rows(RES / "image_lines__test__study.jsonl"),
    "test / transcription suite (all lines)": lambda: all_lines_rows(RES / "transcription__test__lines.jsonl"),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=None, help="write per-page decisions (jsonl)")
    args = ap.parse_args()
    out_rows = []
    total = rejected = 0
    print("IN-SCOPE synthetic reads (want: in scope)")
    for name, load in SETS.items():
        pages = load()
        bad = []
        for key, lines in pages:
            d = classify_scope(lines)
            out_rows.append({"set": name, "key": key, "in_scope": d.in_scope, "code": d.code,
                             "lines": [ln.text for ln in lines]})
            if not d.in_scope:
                bad.append((key, d.code))
        total += len(pages)
        rejected += len(bad)
        print(f"  {name:42s} n={len(pages):3d} rejected={len(bad):2d} {bad}")
    print(f"  ALL in-scope synthetic: n={total} false rejects={rejected} ({100 * rejected / max(1, total):.1f}%)")

    hand = json.loads((ROOT / "tests" / "mathcore" / "data" / "scope_real_failure_hand_reads.json").read_text())
    print("OUT-OF-SCOPE real failure photos, HAND transcriptions (want: out of scope)")
    codes = Counter()
    n_out = 0
    for page in hand["pages"]:
        lines = [ScopeLine(ln["text"], ln.get("is_math", True), ln.get("notes", "")) for ln in page["lines"]]
        d = classify_scope(lines)
        n_out += not d.in_scope
        codes[d.code] += 1
        out_rows.append({"set": "real failures (hand reads)", "key": page["id"], "in_scope": d.in_scope,
                         "code": d.code})
        print(f"  {page['id']:22s} -> {d.code}")
    print(f"  rejected {n_out}/{len(hand['pages'])}")

    print("REAL in-scope photos, saved model reads (AI-labelled; information only)")
    real = page_rows(RES / "image_lines__real.jsonl")
    for key, lines in real:
        d = classify_scope(lines)
        out_rows.append({"set": "real in-scope (model reads)", "key": key, "in_scope": d.in_scope, "code": d.code})
        print(f"  {key:16s} -> {d.code:20s} {[ln.text for ln in lines][:4]}")
    if args.out:
        args.out.write_text("".join(json.dumps(r) + "\n" for r in out_rows))


if __name__ == "__main__":
    main()
