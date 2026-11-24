"""Offline simulation: confirm each surviving accusation with a SECOND READ taken from a recorded whole-image run.

For a page where the gated verifier accuses step k (anchor a) on the per-line reads, the whole-image reads of
the same two lines (matched by the harness's line alignment) are checked with sympy. The accusation stands
only if the second reading also gives an error; otherwise step k becomes `unknown` (counted as an abstention
unless a later step is accused). Policies for a line with no matched second read are compared.

    uv run python docs/experiments/photo-fix/sim_second_read.py evals/results/image_lines__test.jsonl \
        evals/results/image_full__test.jsonl
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from replay import replay_row  # noqa: E402
from summarize import HEADER, load_rows, metrics, table_row  # noqa: E402

from evals.harness.align import align_lines  # noqa: E402
from evals.harness.metrics import Judgement, case_correct, outcome  # noqa: E402


def anchor_of(statuses: list[str], methods: list[str], k: int) -> int | None:
    for i in range(k - 1, -1, -1):
        if statuses[i] == "ok" or (i == 0 and statuses[0] == "given") or methods[i] == "no_previous_line":
            return i
    return None


async def main_async(lines_path: Path, full_path: Path) -> None:
    from stepcheck import pipeline
    from stepcheck.mathcore.equivalence import check_step
    from stepcheck.mathcore.parse import parse_step

    full = {r["key"]: r for r in load_rows(full_path)}
    await pipeline.startup()
    rows = [await replay_row(r) for r in load_rows(lines_path)]
    results: dict[str, list[dict]] = {"gated (no second read)": rows}
    for policy in ("unmatched keeps accusation", "unmatched gates", "anchor only"):
        out = []
        for r in rows:
            if r["verdict"] != "error" or r["key"] not in full:
                out.append(r)
                continue
            k = r["pred_flagged_line"]
            a = anchor_of(r["replay_statuses"], r["replay_methods"], k)
            alt = full[r["key"]].get("pred_lines") or []
            al = align_lines(r["pred_lines"], alt)
            ak, aa = al.pairs.get(k), al.pairs.get(a) if a is not None else None
            if policy == "anchor only":
                alt_a = alt[aa] if aa is not None else r["pred_lines"][a]
                pa, pk = parse_step(alt_a), parse_step(r["pred_lines"][k])
                confirmed = "unsupported" in (pa.kind, pk.kind) or check_step(pa, pk).status == "error"
            elif ak is None or aa is None:
                confirmed = policy == "unmatched keeps accusation"
            else:
                pa, pk = parse_step(alt[aa]), parse_step(alt[ak])
                if "unsupported" in (pa.kind, pk.kind):
                    confirmed = policy == "unmatched keeps accusation"
                else:
                    confirmed = check_step(pa, pk).status == "error"
            if confirmed:
                out.append(r)
            else:
                j = Judgement(r["gold_has_error"], r.get("gold_first_error"), "abstain", None)
                out.append({**r, "verdict": "abstain", "pred_first_error": None, "outcome": outcome(j),
                            "case_correct": case_correct(j)})
                print(f"  {policy}: {r['key']} {r['outcome']} -> abstain", file=sys.stderr)
        results[policy] = out
    # (c) hybrid: every line whose whole-image reading differs is marked shaky (0.3) before checking
    from stepcheck.transcribe.normalize import compare_key

    hybrid = []
    for r in load_rows(lines_path):
        alt = (full.get(r["key"]) or {}).get("pred_lines") or []
        lines = r.get("pred_lines") or []
        if not lines:
            hybrid.append(r)
            continue
        al = align_lines(lines, alt)
        confs = list(r.get("pred_line_confidence") or [0.9] * len(lines))
        for i, line in enumerate(lines):
            j = al.pairs.get(i)
            if j is None or compare_key(alt[j]) != compare_key(line):
                confs[i] = min(confs[i], 0.3)
        hybrid.append(await replay_row({**r, "pred_line_confidence": confs}))
    results["(c) hybrid: all disagreeing lines shaky"] = hybrid
    await pipeline.shutdown()
    print(HEADER)
    for name, rs in results.items():
        print(table_row(name, metrics(rs)))


if __name__ == "__main__":
    asyncio.run(main_async(Path(sys.argv[1]), Path(sys.argv[2])))
