"""Metrics for photo-fix result rows (harness-shaped image rows), with n and 95% bootstrap CIs.

Uses the harness's own metric definitions (`evals.harness.metrics`). Every number from the dev split, the old
test split and the real photos is TUNED-ON for this work: label it so wherever it is quoted.

    uv run python docs/experiments/photo-fix/summarize.py evals/results/dev_v2/image_lines__dev__v2.jsonl ...
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from evals.harness.metrics import (  # noqa: E402
    Judgement,
    bootstrap_ratio_ci,
    cluster_bootstrap_ratio_ci,
    latency_percentiles,
    outcome,
)


def load_rows(path: Path, *, primary_only: bool = True) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if primary_only:
        rows = [r for r in rows if r.get("primary", True)]
    return rows


def sleep_windows() -> list[tuple[float, float]]:
    """(start, end) epoch seconds when this Mac was not fully awake, from `pmset -g log` (macOS only).

    Wall-clock latency of a page whose run overlapped one of these windows is not a real latency.
    """
    import subprocess
    from datetime import datetime

    try:
        out = subprocess.run(["pmset", "-g", "log"], capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    events = []
    for line in out.splitlines():
        parts = line.split()
        if len(parts) < 5 or parts[3] not in ("Sleep", "Wake") or parts[4] not in ("Entering", "Wake", "DarkWake"):
            continue
        try:
            t = datetime.strptime(" ".join(parts[:3]), "%Y-%m-%d %H:%M:%S %z").timestamp()
        except ValueError:
            continue
        events.append((t, parts[3]))
    windows, start = [], None
    for t, kind in events:
        if kind == "Sleep" and start is None:
            start = t
        elif kind == "Wake" and start is not None:
            windows.append((start, t))
            start = None
    if start is not None:
        windows.append((start, float("inf")))
    return windows


def awake_latency(r: dict, windows: list[tuple[float, float]]) -> float | None:
    """The row's latency, or None when its run overlapped a sleep window."""
    from datetime import datetime

    lat = r.get("latency_est_s", r.get("latency_s"))
    if lat is None or not r.get("ts"):
        return lat
    end = datetime.fromisoformat(r["ts"]).timestamp()
    start = end - float(r.get("latency_s") or 0.0) - 5.0
    return None if any(a < end and b > start for a, b in windows) else lat


def real_sources() -> dict[str, str]:
    """Real photo id -> source photo id (for the cluster bootstrap)."""
    path = REPO / "evals" / "data" / "real" / "labels.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return {d["id"]: d.get("source_id") or d["id"] for d in rows}


_WINDOWS: list[tuple[float, float]] | None = None


def use_sleep_log() -> None:
    """Exclude pages whose run overlapped a sleep of this Mac from the latency columns."""
    global _WINDOWS
    _WINDOWS = sleep_windows()


def judgement(r: dict) -> Judgement:
    return Judgement(bool(r["gold_has_error"]), r.get("gold_first_error"), r["verdict"], r.get("pred_first_error"))


def _ci(num: list[float], den: list[float], clusters: list[str] | None) -> tuple[float, float, float]:
    if clusters is not None:
        return cluster_bootstrap_ratio_ci(num, den, clusters, n_boot=2000, seed=0)
    return bootstrap_ratio_ci(num, den, n_boot=2000, seed=0)


def metrics(rows: list[dict], *, clusters: list[str] | None = None) -> dict:
    """Headline photo metrics. `clusters` (one id per row) switches to a cluster bootstrap (real photos)."""
    js = [judgement(r) for r in rows]
    oc = [outcome(j) for j in js]

    def m(num: list[bool], den: list[bool]) -> dict:
        n_, d_ = [float(x) for x in num], [float(x) for x in den]
        p, lo, hi = _ci(n_, d_, clusters)
        return {"k": int(sum(n_)), "n": int(sum(d_)), "rate": p, "lo": lo, "hi": hi}

    correct = [not j.gold_has_error for j in js]
    err = [j.gold_has_error for j in js]
    windows = _WINDOWS if _WINDOWS is not None else []
    lat = [awake_latency(r, windows) for r in rows]
    p50, p95 = latency_percentiles(lat)
    return {
        "pages": len(rows),
        "whole_case": m([o in ("exact", "true_negative") for o in oc], [True] * len(js)),
        "false_alarm": m([j.verdict == "error" and not j.gold_has_error for j in js], correct),
        "first_error_exact": m([o == "exact" for o in oc], err),
        "early_flag": m([o == "early" for o in oc], err),
        "correct_step_accused": m([o in ("false_alarm", "early") for o in oc], [True] * len(js)),
        "missed_said_correct": m([j.gold_has_error and j.verdict == "correct" for j in js], err),
        "not_detected": m([j.gold_has_error and j.verdict != "error" for j in js], err),
        "abstain": m([j.verdict == "abstain" for j in js], [True] * len(js)),
        "abstain_correct_pages": m([j.verdict == "abstain" and not j.gold_has_error for j in js], correct),
        "latency_p50_s": p50,
        "latency_p95_s": p95,
        "latency_n": sum(x is not None for x in lat),
    }


def fmt(d: dict) -> str:
    return f"{d['k']}/{d['n']} ({100 * d['rate']:.1f}%, CI {100 * d['lo']:.1f}-{100 * d['hi']:.1f})"


def table_row(name: str, mt: dict) -> str:
    return (f"| {name} | {mt['pages']} | {fmt(mt['false_alarm'])} | {fmt(mt['early_flag'])} | "
            f"{fmt(mt['first_error_exact'])} | "
            f"{fmt(mt['missed_said_correct'])} | {fmt(mt['not_detected'])} | {fmt(mt['abstain'])} | "
            f"{fmt(mt['whole_case'])} | {mt['latency_p50_s']:.1f} / {mt['latency_p95_s']:.1f} "
            f"(n={mt['latency_n']}) |")


HEADER = ("| config | pages | false alarms (correct pages) | flag before the real error (error pages) "
          "| first error exact (error pages) | missed: said correct "
          "| not detected (incl. abstain) | abstain (all) | whole case | latency p50 / p95 s |\n"
          "|---|---|---|---|---|---|---|---|---|---|")


def main() -> int:
    use_sleep_log()
    print(HEADER)
    for arg in sys.argv[1:]:
        rows = load_rows(Path(arg))
        clusters = None
        if all(r.get("split") == "real" for r in rows):  # crops of one source photo are not independent
            src = real_sources()
            clusters = [src.get(r["case_id"], r["case_id"]) for r in rows]
        print(table_row(Path(arg).name, metrics(rows, clusters=clusters)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


def paired(a_rows: list[dict], b_rows: list[dict]) -> dict:
    """Exact McNemar on the same pages: whole-case correctness, and 'no false alarm' on correct pages."""
    from evals.harness.metrics import mcnemar_exact

    a = {r["key"]: r for r in a_rows}
    b = {r["key"]: r for r in b_rows}
    keys = sorted(set(a) & set(b))
    whole = mcnemar_exact([a[k]["outcome"] in ("exact", "true_negative") for k in keys],
                          [b[k]["outcome"] in ("exact", "true_negative") for k in keys])
    ok_keys = [k for k in keys if not a[k]["gold_has_error"]]
    fa = mcnemar_exact([a[k]["outcome"] != "false_alarm" for k in ok_keys],
                       [b[k]["outcome"] != "false_alarm" for k in ok_keys])
    return {"n": len(keys), "whole_case": whole, "no_false_alarm": fa}
