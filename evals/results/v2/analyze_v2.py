"""v2 evaluator's post-run tallies (read-only over evals/results/v2/*.jsonl; writes nothing).

Prints, per verdict result file: outcomes, false alarms, abstention causes, and per-style / per-category tables, so
the numbers in docs/EVALUATION.md (v2 section) can be traced. Bootstrap CIs come from the harness report /
summary.json; this script only counts. Run after every run is final:

    uv run python evals/results/v2/analyze_v2.py
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

V2 = Path(__file__).resolve().parent


def rows(name: str) -> list[dict]:
    p = V2 / name
    if not p.is_file():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def abstain_cause(r: dict) -> str:
    rep = r.get("report") or {}
    st, code = rep.get("status"), rep.get("error_code") or r.get("error_code")
    warns = set(rep.get("warnings") or [])
    if not rep:
        return f"exception:{code}"
    if st == "unreadable":
        return f"unreadable:{code}"
    if code == "unsupported_problem_type":
        return "scope_refusal:unsupported_problem_type"
    if "possible_misread" in warns:
        return f"gate:possible_misread ({code})"
    return f"other:{code}"


def tally(name: str) -> None:
    rs = [r for r in rows(name) if not r.get("dry_run")]
    if not rs:
        print(f"\n## {name}: (no rows)")
        return
    print(f"\n## {name}: {len(rs)} rows")
    oc = Counter(r["outcome"] for r in rs)
    corr = [r for r in rs if not r["gold_has_error"]]
    err = [r for r in rs if r["gold_has_error"]]
    print("outcomes:", dict(oc))
    print(f"whole case right {sum(r['case_correct'] for r in rs)}/{len(rs)}; "
          f"false alarms {sum(r['outcome'] == 'false_alarm' for r in corr)}/{len(corr)}; "
          f"exact {sum(r['outcome'] == 'exact' for r in err)}/{len(err)}; "
          f"abstain {sum(r['verdict'] == 'abstain' for r in rs)}/{len(rs)} "
          f"(correct pages {sum(r['verdict'] == 'abstain' for r in corr)}/{len(corr)}, "
          f"error pages {sum(r['verdict'] == 'abstain' for r in err)}/{len(err)})")
    ab = [r for r in rs if r["verdict"] == "abstain"]
    if ab:
        print("abstain causes:", dict(Counter(abstain_cause(r) for r in ab)))
    for facet in ("style", "category"):
        if not all(facet in r for r in rs):
            continue
        g: dict[str, list[dict]] = defaultdict(list)
        for r in rs:
            g[r[facet]].append(r)
        print(f"by {facet}: " + "; ".join(
            f"{k} right {sum(x['case_correct'] for x in v)}/{len(v)} FA "
            f"{sum(x['outcome'] == 'false_alarm' for x in v)}/{sum(not x['gold_has_error'] for x in v)} "
            f"abst {sum(x['verdict'] == 'abstain' for x in v)}" for k, v in sorted(g.items())))
    lat = sorted(r["latency_s"] for r in rs if r.get("latency_s") is not None)
    if lat:
        print(f"latency p50 {lat[len(lat) // 2]:.1f} s, max {lat[-1]:.1f} s (n={len(lat)}; harness timing)")


def main() -> int:
    names = sys.argv[1:] or sorted(p.name for p in V2.glob("*.jsonl")
                                   if p.name.split("__")[0] in ("verifier", "image_lines", "image_full",
                                                                "llm_only_direct", "llm_only_cot"))
    for n in names:
        tally(n)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
