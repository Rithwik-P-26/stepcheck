"""Offline replay: re-check the lines an earlier photo run READ, with the current verifier and a chosen gate
configuration. No model calls: the transcriptions (`pred_lines`) and their confidences come from the rows.

This isolates verdict-gating designs from reading changes. It replays only `verify_steps` (header stripping
etc. already happened in the original run), so it is exact for gating changes and approximate for anything
else. Rows are re-scored with the harness's own alignment and outcome rules.

    uv run python docs/experiments/photo-fix/replay.py evals/results/image_lines__test.jsonl --variants all
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from summarize import HEADER, load_rows, metrics, real_sources, table_row  # noqa: E402

from evals.harness.align import align_to_steps, map_pred_index  # noqa: E402
from evals.harness.metrics import Judgement, case_correct, outcome  # noqa: E402

OFF = {"island": False, "shaky": False, "fragment": False, "unread_tail": 0, "carried_overrides": False,
       "final_step_must_be_checked": False}
ON = {"island": True, "shaky": True, "fragment": True, "unread_tail": 2, "carried_overrides": True,
      "final_step_must_be_checked": True}
VARIANTS: dict[str, dict] = {
    "v1 rules (no gate)": OFF,
    "final-line rule only": {**OFF, "final_step_must_be_checked": True},
    "island only": {**OFF, "island": True},
    "conf>=0.6 only": {**OFF, "shaky": True},
    "conf>=0.85 only": {**OFF, "shaky": True, "min_confidence": 0.85},
    "island+conf0.6": {**OFF, "island": True, "shaky": True, "carried_overrides": True},
    "island+conf0.6+fragment": {**OFF, "island": True, "shaky": True, "carried_overrides": True, "fragment": True},
    "all (product)": ON,
    "all, conf0.85": {**ON, "min_confidence": 0.85},
    "all, no carried override": {**ON, "carried_overrides": False},
    "all + block later errors": {**ON, "gated_blocks_later_error": True},
    "all + half-checked rule": {**ON, "error_needs_half_checked": True},
}


async def replay_row(row: dict) -> dict:
    from stepcheck import pipeline
    from stepcheck.schemas import StepIn

    lines = row.get("pred_lines") or []
    if not lines:
        return row
    confs = row.get("pred_line_confidence") or [None] * len(lines)
    rep = await pipeline.verify_steps([StepIn(text=t, confidence=c) for t, c in zip(lines, confs)],
                                      want_hint=False)
    verdict = {"error_found": "error", "verified_correct": "correct"}.get(rep.status, "abstain")
    mapped = None
    pos = None
    if verdict == "error":
        pos = next((p for p, s in enumerate(rep.steps) if s.index == rep.first_error_index), None)
        al = align_to_steps(lines, row["gold_steps"], row.get("gold_page_lines") or None,
                            row.get("gold_page_kinds") or None)
        mapped = map_pred_index(al, pos) if pos is not None else None
    j = Judgement(row["gold_has_error"], row.get("gold_first_error"), verdict, mapped)  # type: ignore[arg-type]
    return {**row, "verdict": verdict, "pred_first_error": mapped, "outcome": outcome(j), "case_correct": case_correct(j),
            "pred_flagged_line": pos, "replay_statuses": [s.status for s in rep.steps],
            "replay_methods": [s.method for s in rep.steps], "replay_error_code": rep.error.code if rep.error else None}


async def run(paths: list[Path], variants: list[str], show_changes: bool) -> None:
    from stepcheck import gate, pipeline

    await pipeline.startup()
    try:
        for path in paths:
            rows = load_rows(path)
            print(f"\n### {path.name} (replay of recorded reads; tuned-on data)\n")
            print(HEADER)
            base: list[dict] | None = None
            for name in variants:
                gate.CONFIG = dataclasses.replace(gate.GateConfig(), **VARIANTS[name])
                out = [await replay_row(r) for r in rows]
                clusters = None
                if rows and all(r.get("split") == "real" for r in rows):
                    src = real_sources()
                    clusters = [src.get(r["case_id"], r["case_id"]) for r in rows]
                print(table_row(name, metrics(out, clusters=clusters)))
                if show_changes and base is not None:
                    for a, b in zip(base, out):
                        if a["outcome"] != b["outcome"]:
                            print(f"    {b['key']}: {a['outcome']} -> {b['outcome']} "
                                  f"{b.get('replay_methods')}", file=sys.stderr)
                if base is None:
                    base = out
    finally:
        gate.CONFIG = gate.GateConfig()
        await pipeline.shutdown()


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("files", nargs="+", type=Path)
    p.add_argument("--variants", default="all", help="comma-separated variant names or 'all'")
    p.add_argument("--changes", action="store_true", help="print rows whose outcome differs from the first variant")
    args = p.parse_args()
    names = list(VARIANTS) if args.variants == "all" else [v.strip() for v in args.variants.split(",")]
    asyncio.run(run(args.files, names, args.changes))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
