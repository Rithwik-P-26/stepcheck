"""Flat, machine-readable summary of every measured result: `evals/results/summary.json`.

One record per number: metric, value, numerator, n (denominator), 95% CI (method stated), split,
suite, config, data provenance and the result files it was computed from. Dry-run rows are never
included. Real-photo rates use a cluster bootstrap over source photos (crops of one photo are not
independent) and are labelled "real photos, AI-labelled, not human-verified".

    uv run python -m evals.harness.summary
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np

from evals.harness.data import DEFAULT_DATA_DIR, data_fingerprint, harness_fingerprint, read_jsonl, rel
from evals.harness.metrics import (
    RATIO_METRICS,
    Judgement,
    bootstrap_ratio_ci,
    cluster_bootstrap_ratio_ci,
    latency_percentiles,
    mcnemar_exact,
    ratio_arrays,
)
from evals.harness.report import (
    base_key,
    base_split,
    config_label,
    dedupe,
    is_repeat_run,
    judgement,
    load_results,
    verdict_groups,
)
from evals.harness.suites import score_transcription

SYNTH = "synthetic"
REAL = "real photos, AI-labelled, not human-verified"
OWN = "the owner's own handwritten photos, labelled by the owner"


def data_label(split: str | None) -> str:
    b = base_split(split)
    return REAL if b == "real" else OWN if b == "own" else SYNTH
N_BOOT = 2000
SEED = 0


def _f(x: float) -> float | None:
    # 6 significant digits, so tiny p-values survive
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else float(f"{float(x):.6g}")


class Out:
    def __init__(self, trusted_latency: set[str] | None = None) -> None:
        self.records: list[dict] = []
        # result-file names whose wall-clock latencies may be reported (None = all); runs that overlapped a
        # machine sleep or a lid-closed dark wake are left out by the caller
        self.trusted_latency = trusted_latency

    def latency_ok(self, rows: list[dict]) -> bool:
        return self.trusted_latency is None or all(r.get("_file") in self.trusted_latency for r in rows)

    def add(self, metric: str, value: float | None, *, n: int | float | None, split: str | None, suite: str,
            config: str = "", num: float | None = None, ci: tuple[float, float] | None = None,
            ci_method: str | None = None, data: str = SYNTH, files: Iterable[str] = (), subset: str = "",
            note: str = "") -> None:
        self.records.append({
            "metric": metric, "value": _f(value) if value is not None else None,
            "num": _f(num) if num is not None else None, "n": n,
            "ci95_lo": _f(ci[0]) if ci else None, "ci95_hi": _f(ci[1]) if ci else None,
            "ci_method": ci_method if ci else None, "split": split, "suite": suite, "config": config,
            "subset": subset, "data": data, "result_files": sorted(set(files)), "note": note,
        })

    def ratio(self, metric: str, num: list[float], den: list[float] | None, *, clusters: list[str] | None = None,
              **kw: Any) -> None:
        den_v = den if den is not None else [1.0] * len(num)
        if clusters is not None:
            p, lo, hi = cluster_bootstrap_ratio_ci(num, den_v, clusters, n_boot=N_BOOT, seed=SEED)
            method = f"cluster bootstrap over {len(set(clusters))} source photos, {N_BOOT} resamples, seed {SEED}"
        else:
            p, lo, hi = bootstrap_ratio_ci(num, den_v, n_boot=N_BOOT, seed=SEED)
            method = f"percentile bootstrap over items, {N_BOOT} resamples, seed {SEED}"
        self.add(metric, p, n=int(sum(den_v)), num=float(sum(num)), ci=(lo, hi), ci_method=method, **kw)
        if all(v in (0.0, 1.0) for v in [*num, *den_v]) and sum(den_v) > 0:
            # binary per-item counts: also an exact (Clopper-Pearson) interval, which stays honest at 0/n and n/n
            from scipy.stats import binomtest

            k, n = int(sum(num)), int(sum(den_v))
            ex = binomtest(k, n).proportion_ci(0.95, method="exact")
            self.records[-1].update(ci95_exact_lo=_f(ex.low), ci95_exact_hi=_f(ex.high))


def _files(rows: list[dict]) -> list[str]:
    return [r.get("_path") or f"evals/results/{r['_file']}" for r in rows if r.get("_file")]


def _source_ids(data_dir: Path) -> dict[str, str]:
    p = data_dir / "real" / "labels.jsonl"
    return {str(d["id"]): str(d.get("source_id") or d["id"]) for d in read_jsonl(p)} if p.is_file() else {}


def verdict_metrics(o: Out, rows: list[dict], *, suite: str, config: str, split: str, data_dir: Path,
                    subset: str = "") -> None:
    js = [judgement(r) for r in rows]
    real = base_split(split) == "real"
    clusters = None
    if real:
        src = _source_ids(data_dir)
        clusters = [src.get(str(r.get("case_id")), str(r.get("case_id"))) for r in rows]
    kw = {"split": split, "suite": suite, "config": config, "data": data_label(split), "files": _files(rows),
          "subset": subset}
    for m in RATIO_METRICS:
        num, den = ratio_arrays(js, m)
        if float(den.sum()) == 0:
            continue
        o.ratio(m, list(num), list(den), clusters=clusters, **kw)
    answered = [j for j in js if j.verdict != "abstain"]
    if answered and len(answered) < len(js):
        num, den = ratio_arrays(answered, "verdict_accuracy")
        o.ratio("answered_verdict_accuracy", list(num), list(den), clusters=None,
                note="whole-case accuracy over the cases that got a verdict (abstentions left out)", **kw)
    if o.latency_ok(rows):
        p50, p95 = latency_percentiles([r.get("latency_s") for r in rows])
        o.add("latency_p50_s", p50, n=len(rows), **kw)
        o.add("latency_p95_s", p95, n=len(rows), **kw)
    body = [s for r in rows for s in ((r.get("report") or {}).get("step_statuses") or [])[1:]]
    if body:
        o.add("unknown_step_rate", sum(s == "unknown" for s in body) / len(body), n=len(body),
              num=sum(s == "unknown" for s in body), note="share of non-given steps with status unknown", **kw)


def section_verdicts(o: Out, rows: list[dict], data_dir: Path) -> None:
    for g in verdict_groups(rows):
        verdict_metrics(o, g.rows, suite=g.suite, config=g.config, split=g.split, data_dir=data_dir)
        if g.suite.startswith("image"):
            for style in sorted({r.get("style") for r in g.rows if r.get("style")}):
                sub = [r for r in g.rows if r.get("style") == style]
                js = [judgement(r) for r in sub]
                for m in ("verdict_accuracy", "false_alarm_rate", "first_error_accuracy", "abstain_rate"):
                    num, den = ratio_arrays(js, m)
                    if float(den.sum()):
                        o.ratio(f"{m}__style_{style}", list(num), list(den), split=g.split, suite=g.suite,
                                config=g.config, data=data_label(g.split), files=_files(sub))


def _pairs(groups: list) -> list[tuple]:
    by_split: dict[str, list] = defaultdict(list)
    for g in groups:
        by_split[g.split].append(g)
    pairs = []
    for gs in by_split.values():
        for a in (g for g in gs if g.suite == "verifier"):
            pairs += [(a, b) for b in gs if b.suite.startswith("llm_only")]
        for a in (g for g in gs if g.suite == "image_lines"):
            pairs += [(a, b) for b in gs if b.suite == "image_full" and b.config == a.config]
    return pairs


def mcnemar_record(o: Out, a_rows: dict[str, dict], b_rows: dict[str, dict], *, a: str, b: str, split: str,
                   metric: str = "verdict_accuracy", subset: str = "", data: str = SYNTH) -> None:
    keys = sorted(set(a_rows) & set(b_rows))
    if not keys:
        return
    fn = RATIO_METRICS[metric]
    usable = [k for k in keys if fn(judgement(a_rows[k]))[1] > 0]
    ac = [bool(fn(judgement(a_rows[k]))[0]) for k in usable]
    bc = [bool(fn(judgement(b_rows[k]))[0]) for k in usable]
    if not usable:
        return
    res = mcnemar_exact(ac, bc)
    o.add(f"mcnemar_p__{metric}", res.p_value, n=res.n_pairs, split=split, suite=f"{a} vs {b}", subset=subset,
          data=data, files=_files(list(a_rows.values()) + list(b_rows.values())),
          note=(f"A={a}: {sum(ac)}/{len(ac)}; B={b}: {sum(bc)}/{len(bc)}; b (A only right)={res.a_only}, "
                f"c (B only right)={res.b_only}, both right={res.both_correct}, both wrong={res.both_wrong}; "
                "exact two-sided binomial McNemar"))


def section_pairs(o: Out, rows: list[dict]) -> None:
    for a, b in _pairs(verdict_groups(rows)):
        ra = {base_key(r): r for r in a.rows}
        rb = {base_key(r): r for r in b.rows}
        for metric in ("verdict_accuracy", "false_alarm_rate", "first_error_accuracy"):
            mcnemar_record(o, ra, rb, a=a.label, b=b.label, split=a.split, metric=metric,
                           data=data_label(a.split))


def section_segmentation(o: Out, rows: list[dict]) -> None:
    seg = [r for r in rows if r.get("suite") == "segmentation" and r.get("ious") is not None]
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in seg:
        groups[(r.get("split"), "all")].append(r)
        groups[(r.get("split"), r.get("style"))].append(r)
    for (split, style), rs in sorted(groups.items(), key=lambda kv: (str(kv[0][0]), str(kv[0][1]))):
        kw = {"split": split, "suite": "segmentation", "config": f"style={style}", "files": _files(rs),
              "subset": "primary + style-study renders"}
        o.ratio("line_count_exact", [float(r["count_exact"]) for r in rs], None, **kw)
        o.ratio("line_mean_iou", [v for r in rs for v in r["ious"]], None, note="per ground-truth line", **kw)
        o.ratio("line_recall_at_iou50", [float(r["matched_at_50"]) for r in rs], [float(r["n_gold"]) for r in rs],
                **kw)


def _transcription_rows(rows: list[dict]) -> dict[tuple, list[dict]]:
    out: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        if (r.get("suite") in ("image_lines", "image_full") and r.get("gold_steps") and not is_repeat_run(r)
                and r.get("primary", True) is not False):
            sc = score_transcription(r.get("pred_lines") or [], r["gold_steps"], r.get("gold_page_lines"),
                                     r.get("gold_page_kinds"))
            for style in ("all", r.get("style")):
                out[(r["suite"], config_label(r), r.get("split"), style)].append({**r, **sc})
    return out


def transcription_metrics(o: Out, rs: list[dict], **kw: Any) -> None:
    steps = [s for r in rs for s in r["per_step"]]
    if not steps:
        return
    o.ratio("transcription_normalized_exact", [float(s["key_match"]) for s in steps], None,
            note="per ground-truth step; images where nothing was read count as all steps missing", **kw)
    o.ratio("transcription_mean_ned", [float(s["ned"]) for s in steps], None, note="lower is better", **kw)
    dec = [s for s in steps if s["parse_equal"] is not None]
    if dec:
        o.ratio("transcription_parse_equal", [float(bool(s["parse_equal"])) for s in dec], None,
                note="over steps where both sides parse", **kw)


def section_transcription(o: Out, rows: list[dict]) -> None:
    for (suite, cfg, split, style), rs in sorted(_transcription_rows(rows).items(),
                                                 key=lambda kv: tuple(str(x) for x in kv[0])):
        transcription_metrics(o, rs, split=split, suite=suite, config=f"{cfg} style={style}",
                              data=data_label(split), files=_files(rs))
    # the transcription suite itself (reads only, no verdict), primary renders
    ts: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        if r.get("suite") == "transcription" and "per_step" in r and r.get("primary", True) is not False:
            for style in ("all", r.get("style")):
                ts[(r.get("mode"), r.get("split"), style)].append(r)
    for (mode, split, style), rs in sorted(ts.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
        transcription_metrics(o, rs, split=split, suite="transcription", config=f"mode={mode} style={style}",
                              files=_files(rs))


def section_style_study(o: Out, rows: list[dict]) -> None:
    """Same cases drawn in every style: image-suite rows of cases that have style-study re-renders."""
    for suite in ("image_lines", "image_full"):
        img = [r for r in rows if r.get("suite") == suite and r.get("split") == "test" and not is_repeat_run(r)
               and "verdict" in r]
        study_cases = {r["case_id"] for r in img if r.get("primary") is False}
        if not study_cases:
            continue
        sub = [r for r in img if r["case_id"] in study_cases]
        for style in sorted({r.get("style") for r in sub}):
            rs = [r for r in sub if r.get("style") == style]
            kw = {"split": "test", "suite": suite, "config": f"style study, style={style}", "files": _files(rs),
                  "subset": f"{len(study_cases)} cases drawn in every style"}
            num, den = ratio_arrays([judgement(r) for r in rs], "verdict_accuracy")
            o.ratio("verdict_accuracy", list(num), list(den), **kw)
            transcription_metrics(o, [{**r, **score_transcription(r.get("pred_lines") or [], r["gold_steps"],
                                                                    r.get("gold_page_lines"), r.get("gold_page_kinds"))}
                                      for r in rs if r.get("gold_steps")], **kw)


def section_failures(o: Out, rows: list[dict]) -> None:
    fr = [r for r in rows if r.get("suite") == "failures"]
    labels = {"synthetic": SYNTH, "real": "real photos, expected codes AI-labelled, not human-verified", "own": OWN}
    for fset, rset in sorted({(r.get("failure_set", "synthetic"), r.get("_set") or "") for r in fr}):
        fs = [r for r in fr if r.get("failure_set", "synthetic") == fset and (r.get("_set") or "") == rset]
        if not fs:
            continue
        kw = {"split": "failures" + (f"@{rset}" if rset else ""), "suite": "failures", "config": f"set={fset}",
              "files": _files(fs), "data": labels.get(fset, fset)}
        for name, pred in (("failure_exact_code", lambda r: r.get("outcome") == "pass"),
                           ("failure_exact_or_alternative_code",
                            lambda r: r.get("outcome") in ("pass", "pass_alternative")),
                           ("failure_safe_refusal", lambda r: bool(r.get("safe")))):
            hits = sum(1 for r in fs if pred(r))
            o.add(name, hits / len(fs), n=len(fs), num=hits, **kw)


def section_repeats(o: Out, rows: list[dict]) -> None:
    reps: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        if is_repeat_run(r) and "verdict" in r:
            reps[(r["suite"], config_label(r), r.get("split"), base_key(r))].append(r)
    agg: dict[tuple, list] = defaultdict(lambda: [0, 0, 0, []])
    for (suite, cfg, split, _), rs in reps.items():
        a = agg[(suite, cfg, split)]
        a[0] += 1
        a[1] += len({(r.get("verdict"), r.get("pred_first_error")) for r in rs}) == 1
        a[2] = max(a[2], len(rs))
        a[3] += rs
    for (suite, cfg, split), (n, same, runs, rs) in sorted(agg.items()):
        o.add("repeat_identical_answer", same / n, n=n, num=same, split=split, suite=suite, config=cfg,
              files=_files(rs), note=f"items run {runs} times; identical = same verdict and same flagged step")


def section_latency(o: Out, rows: list[dict]) -> None:
    lat = [r for r in rows if r.get("suite") == "latency_idle"]
    by_kind: dict[str, list[dict]] = defaultdict(list)
    for r in lat:
        by_kind[r["kind"]].append(r)
    for kind, rs in sorted(by_kind.items()):
        vals = [float(r["latency_s"]) for r in rs]
        kw = {"split": "dev", "suite": "latency_idle", "config": kind, "files": _files(rs),
              "note": "end-to-end seconds per request through stepcheck.pipeline, in-process, serial"}
        p50, p95 = latency_percentiles(vals)
        o.add("latency_p50_s", p50, n=len(vals), **kw)
        o.add("latency_p95_s", p95, n=len(vals), **kw)
        o.add("latency_min_s", min(vals), n=len(vals), **kw)
        o.add("latency_max_s", max(vals), n=len(vals), **kw)
        stages = sorted({k for r in rs for k in (r.get("timings_ms") or {})})
        for st in stages:
            sv = [float(r["timings_ms"][st]) / 1000 for r in rs if st in (r.get("timings_ms") or {})]
            o.add(f"stage_{st}_p50_s", float(np.median(sv)), n=len(sv), **kw)


def section_hints(o: Out, rows: list[dict]) -> None:
    hs = [r for r in rows if r.get("suite") == "hint_quality"]
    if not hs:
        return
    used = [r for r in hs if r.get("used")]
    skipped = [r for r in hs if not r.get("used")]
    split = (hs[0].get("split") or "?")
    n_used, n_seen = len({r["case_id"] for r in used}), len({r["case_id"] for r in hs})
    o.add("hint_cases_used_share", n_used / n_seen, num=n_used, n=n_seen, split=split, suite="hint_quality",
          files=_files(hs),
          note=f"{len({r['case_id'] for r in skipped})} error cases skipped because the verifier flagged no error")
    for level in sorted({r["level"] for r in used}):
        lv = [r for r in used if r["level"] == level]
        kw = {"split": split, "suite": "hint_quality", "config": f"level={level}", "files": _files(lv)}
        llm = sum(1 for r in lv if r.get("hint_source") == "llm")
        o.add("hint_from_llm_passed_guard", llm / len(lv), n=len(lv), num=llm,
              note="LLM hint accepted by the product's leak/consistency guard; the rest are template hints", **kw)
        for field, name in (("contains_ref_corrected", "hint_contains_corrected_step"),
                            ("contains_ref_final", "hint_contains_final_answer"),
                            ("contains_product_corrected", "hint_contains_product_corrected_step")):
            dec = [r for r in lv if r.get(field) is not None]
            if dec:
                hits = sum(1 for r in dec if r[field])
                o.add(name, hits / len(dec), n=len(dec), num=hits,
                      note="verbatim containment after normalization (lower bound on leaks)", **kw)


def section_reference(o: Out, rows: list[dict]) -> None:
    ref = [r for r in rows if r.get("suite") == "reference_reader"]
    if not ref:
        return
    keys = {r["key"] for r in ref}
    for reader in sorted({r["reader"] for r in ref}):
        rs = [r for r in ref if r["reader"] == reader]
        sub = f"reference subset ({len(rs)} test pages)"
        kw = {"split": "test", "files": _files(rs), "subset": sub}
        transcription_metrics(o, [r for r in rs if r.get("answered")], suite=f"reference_reader:{reader}",
                              config="transcription", **kw)
        js = [judgement(r) for r in rs]
        sym = [Judgement(bool(r["gold_has_error"]), r.get("gold_first_error"), r["sympy"]["verdict"],
                         r["sympy"].get("pred_first_error")) for r in rs]
        for label, jj in (("own judgement", js), ("lines checked by StepCheck sympy verifier", sym)):
            for m in ("verdict_accuracy", "first_error_accuracy", "false_alarm_rate", "abstain_rate"):
                num, den = ratio_arrays(jj, m)
                if float(den.sum()):
                    o.ratio(m, list(num), list(den), suite=f"reference_reader:{reader}", config=label, **kw)
        sym_rows = {r["key"]: {**r, **r["sympy"]} for r in rs}
        for g in verdict_groups(rows):
            if g.split != "test" or not g.suite.startswith("image"):
                continue
            same = [r for r in g.rows if r.get("key") in keys]
            if not same:
                continue
            verdict_metrics(o, same, suite=g.suite, config=g.config, split="test", data_dir=DEFAULT_DATA_DIR,
                            subset=sub)
            transcription_metrics(o, [{**r, **score_transcription(r.get("pred_lines") or [], r["gold_steps"],
                                                                    r.get("gold_page_lines"),
                                                                    r.get("gold_page_kinds"))}
                                      for r in same if r.get("gold_steps")],
                                  split="test", suite=g.suite, config=f"{g.config} transcription", files=_files(same),
                                  subset=sub)
            mcnemar_record(o, {r["key"]: r for r in same}, sym_rows, a=g.label,
                           b=f"reference_reader:{reader} lines + sympy", split="test", subset=sub)


def build_summary(results_dir: Path, data_dir: Path = DEFAULT_DATA_DIR,
                  trusted_latency: set[str] | None = None, also: Iterable[Path] = ()) -> dict:
    rows, _ = load_results(results_dir, list(also))
    rows = dedupe([r for r in rows if not r.get("dry_run")])
    o = Out(trusted_latency)
    section_verdicts(o, rows, data_dir)
    section_pairs(o, rows)
    section_segmentation(o, rows)
    section_transcription(o, rows)
    section_style_study(o, rows)
    section_failures(o, rows)
    section_repeats(o, rows)
    section_latency(o, rows)
    section_hints(o, rows)
    section_reference(o, rows)
    return {"generated_by": "uv run python -m evals.harness.summary", "harness_version": harness_fingerprint(),
            "data_hashes": data_fingerprint(data_dir), "bootstrap": {"n_boot": N_BOOT, "seed": SEED},
            "latency_reported_only_for": sorted(trusted_latency) if trusted_latency is not None else "all files",
            "records": o.records}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m evals.harness.summary", description=__doc__.split("\n")[0])
    ap.add_argument("--results-dir", type=Path, default=Path(__file__).resolve().parents[1] / "results")
    ap.add_argument("--out", type=Path, help="default: <results-dir>/summary.json, or "
                                             "<first --also DIR>/summary_side_by_side.json")
    ap.add_argument("--also", type=Path, action="append", default=[], metavar="DIR",
                    help="also read DIR (e.g. evals/results/v2); its rows get split labels <split>@<data tag or DIR>")
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--trusted-latency", nargs="*", metavar="FILE",
                    help="result file names whose harness latencies may be reported (default: all); use it to "
                         "leave out runs that overlapped a machine sleep. latency_idle rows are always kept.")
    a = ap.parse_args(argv)
    out = a.out or (a.also[0] / "summary_side_by_side.json" if a.also else a.results_dir / "summary.json")
    trusted = None if a.trusted_latency is None else set(a.trusted_latency)
    s = build_summary(a.results_dir, a.data_dir, trusted, a.also)
    out.write_text(json.dumps(s, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{len(s['records'])} records -> {rel(out)}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
