"""Merge result JSONL files into REPORT.md (tables + PNG/CSV charts). Read by judges: be explicit."""

from __future__ import annotations

import json
import logging
import math
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from evals.harness import charts
from evals.harness.align import ALIGNMENT_RULE
from evals.harness.data import REPO_ROOT, data_fingerprint, harness_fingerprint, rel
from evals.harness.metrics import (
    METRIC_DEFINITIONS,
    Judgement,
    MetricValue,
    bootstrap_ratio_ci,
    compute_metric,
    latency_percentiles,
    mcnemar_exact,
)
from evals.harness.suites import FAULT_SCENARIOS, INJECTED_SUITE, VERDICT_SUITES, score_transcription

log = logging.getLogger(__name__)

SPLIT_ORDER = ("test", "dev", "real", "own", "all")
SUITE_TITLES = {
    "verifier": "StepCheck verifier on typed steps (sympy, no vision, no LLM)",
    "llm_only_direct": "LLM-only judge, direct answer (baseline, no symbolic check)",
    "llm_only_cot": "LLM-only judge, brief reasoning first (baseline, no symbolic check)",
    "image_lines": "Full image pipeline, per-line crops",
    "image_full": "Full image pipeline, whole image in one call",
}


# ---- loading ---------------------------------------------------------------------------------


def split_label(row: dict, result_set: str | None = None) -> str:
    """Split as reported: `<split>@<data tag>` for rows on other data (a fresh held-out split, ...), and
    `<split>@<result set>` for rows of a side-by-side result folder (`--also`) on the default data."""
    split = str(row.get("split", "?"))
    tag = row.get("data_tag")
    if tag and tag != split:
        return f"{split}@{tag}"
    if result_set:
        return f"{split}@{result_set}"
    return split


def base_split(split: str | None) -> str:
    """`test@heldout2` -> `test`."""
    return str(split or "").split("@", 1)[0]


def load_results(results_dir: Path, also: Sequence[Path] = ()) -> tuple[list[dict], list[dict]]:
    """Rows and metas of every `*.jsonl` directly in `results_dir` (not subfolders: the v1 folder's report never
    picks up `evals/results/v2/`), plus those of each `also` folder, labelled with that folder's name.

    Each row keeps its original split in `split_base`; `split` becomes the reported label (see split_label)."""
    sources = [(Path(results_dir), None)] + [(Path(d), Path(d).name) for d in also]
    files = [(f, d, rs) for d, rs in sources for f in sorted(d.glob("*.jsonl"))]
    if not files:
        raise FileNotFoundError(f"no *.jsonl result files in {rel(results_dir)}")
    rows: list[dict] = []
    for f, d, rs in files:
        name = f.name if rs is None else f"{rs}/{f.name}"
        for n, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                log.warning("%s:%d: unreadable row skipped", name, n)
                continue
            row["_file"] = name
            row["_path"] = rel(f) if f.resolve().is_relative_to(REPO_ROOT) else name
            row["_set"] = rs
            row["split_base"] = row.get("split")
            row["split"] = split_label(row, rs)
            rows.append(row)
    metas = []
    for d, rs in sources:
        for f in sorted(d.glob("*.meta.json")):
            try:
                m = json.loads(f.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                continue
            m["_file"] = f.name if rs is None else f"{rs}/{f.name}"
            if rs or (m.get("data_tag") and m.get("data_tag") != m.get("split")):
                m["split"] = split_label({"split": m.get("split"), "data_tag": m.get("data_tag")}, rs)
            metas.append(m)
    return rows, metas


def config_label(row: dict) -> str:
    """What was varied for this row's suite: the model (and thinking) for model-backed suites."""
    suite = row.get("suite", "")
    if row.get("dry_run"):
        impl = row.get("impl") or {}
        real_pipeline = "real" in (impl.get("pipeline"), impl.get("transcribe"))
        return "dry-run" if real_pipeline or suite.startswith("llm_only") else "dry-run stand-in"
    if suite == "verifier":
        return "sympy"
    if suite.startswith("llm_only"):
        return str(row.get("model") or "?") + (" +think" if row.get("think") else "")
    if suite in ("image_lines", "image_full", "transcription"):
        for m in (row.get("report") or {}).get("models") or []:
            if m.get("role") == "vision":
                return str(m.get("model"))
        prov = str((row.get("impl") or {}).get("providers", ""))
        if "vision=" in prov:
            return prov.split("vision=", 1)[1].split()[0]
    return ""


def dedupe(rows: list[dict]) -> list[dict]:
    """Keep the latest row per (suite, config, item key incl. any `#r<k>` suffix), across all result files.

    The full key keeps rows of a `--repeats` run (keys `<id>#r<k>`) apart from the one-shot run of the
    same item, so a later consistency run never replaces a reported one-shot result.
    """
    latest: dict[tuple, dict] = {}
    for r in sorted(rows, key=lambda r: r.get("ts", "")):
        # the (reported) split is part of the key: a fresh split reuses case ids like `ari-0003`
        latest[(r.get("suite"), config_label(r), r.get("split"), str(r.get("key", "")), r.get("repeat", 0))] = r
    return list(latest.values())


def is_repeat_run(r: dict) -> bool:
    """Row written by a `--repeats N` run (consistency check only, never in headline numbers)."""
    return "#r" in str(r.get("key", ""))


@dataclass
class Group:
    suite: str
    config: str
    split: str
    rows: list[dict] = field(default_factory=list)

    @property
    def label(self) -> str:
        return f"{self.suite} [{self.config}]" if self.config else self.suite

    def judgements(self, rows: Iterable[dict] | None = None) -> list[Judgement]:
        return [judgement(r) for r in (self.rows if rows is None else rows)]


def base_key(r: dict) -> str:
    """Item key without the `#r<k>` repeat suffix."""
    return str(r.get("key", "")).split("#r")[0]


def judgement(r: dict) -> Judgement:
    return Judgement(bool(r.get("gold_has_error")), r.get("gold_first_error"), r.get("verdict", "abstain"),
                     r.get("pred_first_error"))


def verdict_groups(rows: list[dict]) -> list[Group]:
    groups: dict[tuple, Group] = {}
    for r in rows:
        if r.get("suite") not in VERDICT_SUITES or "verdict" not in r or is_repeat_run(r):
            continue
        if r.get("primary") is False:  # style-study re-renders: reported per style, not in headline numbers
            continue
        k = (r["suite"], config_label(r), r.get("split", "?"))
        groups.setdefault(k, Group(*k)).rows.append(r)
    order = {s: i for i, s in enumerate(VERDICT_SUITES)}
    return sorted(groups.values(), key=lambda g: (SPLIT_ORDER.index(g.split) if g.split in SPLIT_ORDER else 9,
                                                  order[g.suite], g.config))


# ---- formatting ------------------------------------------------------------------------------


def _nan(v: float | None) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v))


def pct(v: float | None) -> str:
    return "–" if _nan(v) else f"{100 * v:.1f}"


def ci(mv: MetricValue) -> str:
    if _nan(mv.value):
        return "–"
    if _nan(mv.lo):
        return pct(mv.value)
    return f"{pct(mv.value)} [{pct(mv.lo)}–{pct(mv.hi)}]"


def secs(v: float) -> str:
    return "–" if _nan(v) else (f"{v:.3f}" if v < 1 else f"{v:.1f}")


def md_table(headers: Sequence[str], rows: Sequence[Sequence[object]]) -> list[str]:
    def cell(x: object) -> str:
        return str(x).replace("|", "\\|").replace("\n", " ")

    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(cell(x) for x in r) + " |" for r in rows]
    return out + [""]


# ---- sections --------------------------------------------------------------------------------


@dataclass
class Ctx:
    seed: int
    n_boot: int
    fig_dir: Path
    out_dir: Path
    tag: str = ""  # appended to every chart title (dry-run marker)

    def m(self, js: Sequence[Judgement], metric: str) -> MetricValue:
        return compute_metric(js, metric, n_boot=self.n_boot, seed=self.seed)

    def fig(self, name: str) -> Path:
        return self.fig_dir / name

    def link(self, name: str) -> str:
        p = self.fig_dir / name
        return p.relative_to(self.out_dir).as_posix() if p.is_relative_to(self.out_dir) else p.as_posix()


def _unknown_step_rate(rows: list[dict]) -> float:
    num = den = 0
    for r in rows:
        sts = (r.get("report") or {}).get("step_statuses") or []
        body = sts[1:]
        num += sum(1 for s in body if s == "unknown")
        den += len(body)
    return num / den if den else float("nan")


def summary_section(groups: list[Group], c: Ctx) -> list[str]:
    out = ["## 1. Headline results (first wrong step)", ""]
    out.append("All numbers are percentages with 95% bootstrap CIs in brackets; n is the number of cases. "
               "`test` is the held-out split (nobody tuned on it); `dev` was used for development. "
               "Definitions are in section 10.")
    out.append("")
    headers = ["Suite [config]", "Split", "n (err/ok)", "Verdict acc", "First-error acc", "Precision", "Recall",
               "False alarm (lower is better)", "Abstain", "Unknown steps", "p50 s", "p95 s"]
    rows = []
    for g in groups:
        js = g.judgements()
        n_err = sum(j.gold_has_error for j in js)
        p50, p95 = latency_percentiles([r.get("latency_s") for r in g.rows])
        rows.append([g.label, g.split, f"{len(js)} ({n_err}/{len(js) - n_err})", ci(c.m(js, "verdict_accuracy")),
                     ci(c.m(js, "first_error_accuracy")), ci(c.m(js, "detection_precision")),
                     ci(c.m(js, "detection_recall")), ci(c.m(js, "false_alarm_rate")), ci(c.m(js, "abstain_rate")),
                     pct(_unknown_step_rate(g.rows)), secs(p50), secs(p95)])
    out += md_table(headers, rows)
    out.append("Suites: " + "; ".join(f"`{k}` = {v}" for k, v in SUITE_TITLES.items()) + ".")
    out.append("")
    return out


def headline_split(groups: list[Group], prefer: str | None = None) -> str | None:
    splits = {g.split for g in groups}
    if prefer and prefer in splits:
        return prefer
    for s in SPLIT_ORDER:
        if s in splits:
            return s
    return next(iter(splits), None)


def accuracy_figure(groups: list[Group], split: str, c: Ctx) -> list[str]:
    gs = [g for g in groups if g.split == split]
    if not gs:
        return []
    stats = []
    for g in gs:
        js = g.judgements()
        stats.append((g, c.m(js, "verdict_accuracy"), c.m(js, "first_error_accuracy"), c.m(js, "false_alarm_rate")))
    stats.sort(key=lambda t: -1 if _nan(t[1].value) else t[1].value, reverse=True)

    def bars(i: int) -> list[charts.Bar]:
        return [charts.Bar(t[0].label, t[i].value, t[i].lo, t[i].hi, int(t[i].den)) for t in stats]

    name = f"fig_accuracy_{split}.png"
    charts.metric_panels(c.fig(name), [("Verdict accuracy (all cases)", bars(1)),
                                       ("First-error accuracy (error cases)", bars(2)),
                                       ("False-alarm rate (correct cases, lower is better)", bars(3))],
                         title=f"First-wrong-step detection, {split} split{c.tag}",
                         note="Whiskers: 95% percentile-bootstrap CI over cases. Data: same-named .csv.")
    return [f"![Accuracy by suite, {split} split]({c.link(name)})", "",
            f"Data: [`{name.replace('.png', '.csv')}`]({c.link(name.replace('.png', '.csv'))})", ""]


def paired_section(groups: list[Group], c: Ctx) -> list[str]:
    out = ["## 2. Paired comparisons (same cases, exact McNemar test)", ""]
    out.append("Each row compares two configurations on the cases both ran (matched by case key), using "
               "per-case verdict correctness. b = only A right, c = only B right. A small p means the "
               "difference is unlikely to be chance on these cases; it says nothing about other data.")
    out.append("")
    by_split: dict[str, list[Group]] = defaultdict(list)
    for g in groups:
        by_split[g.split].append(g)
    pairs: list[tuple[Group, Group]] = []
    for gs in by_split.values():
        ver = [g for g in gs if g.suite == "verifier"]
        for a in ver:
            pairs += [(a, b) for b in gs if b.suite.startswith("llm_only")]
        for a in (g for g in gs if g.suite == "image_lines"):
            pairs += [(a, b) for b in gs if b.suite == "image_full" and b.config == a.config]
        for suite in ("llm_only_direct", "llm_only_cot", "image_lines", "image_full"):
            same = [g for g in gs if g.suite == suite]
            pairs += [(same[i], same[j]) for i in range(len(same)) for j in range(i + 1, len(same))]
    if not pairs:
        return out + ["_No pairable result sets yet (needs e.g. `verifier` and `llm_only_direct` on the same split)._", ""]
    rows = []
    for a, b in pairs:
        ra = {base_key(r): r for r in a.rows}
        rb = {base_key(r): r for r in b.rows}
        keys = sorted(set(ra) & set(rb))
        if not keys:
            continue
        ac = [bool(ra[k].get("case_correct")) for k in keys]
        bc = [bool(rb[k].get("case_correct")) for k in keys]
        res = mcnemar_exact(ac, bc)
        rows.append([a.label, b.label, a.split, res.n_pairs, pct(sum(ac) / len(ac)), pct(sum(bc) / len(bc)),
                     res.a_only, res.b_only, f"{res.p_value:.3g}"])
    out += md_table(["A", "B", "Split", "Paired n", "A verdict acc", "B verdict acc", "b (A only)", "c (B only)",
                     "p (exact McNemar)"], rows)
    return out


def model_section(groups: list[Group], c: Ctx) -> list[str]:
    multi = defaultdict(list)
    for g in groups:
        multi[(g.suite, g.split)].append(g)
    comps = {k: v for k, v in multi.items() if len(v) > 1}
    out = ["## 3. Model comparison (rubric A1)", ""]
    if not comps:
        return out + ["_Only one model configuration per suite so far. Run a suite with `--model <name>` on the "
                      "dev split to add candidates._", ""]
    rows = []
    points = []
    for (suite, split), gs in sorted(comps.items()):
        for g in gs:
            js = g.judgements()
            va = c.m(js, "verdict_accuracy")
            p50, p95 = latency_percentiles([r.get("latency_s") for r in g.rows])
            rows.append([suite, g.config, split, len(js), ci(va), ci(c.m(js, "false_alarm_rate")),
                         ci(c.m(js, "abstain_rate")), secs(p50), secs(p95)])
            points.append((f"{suite} · {g.config} ({split})", va.value, va.lo, va.hi, p50, len(js)))
    out += md_table(["Suite", "Model", "Split", "n", "Verdict acc", "False alarm", "Abstain", "p50 s", "p95 s"], rows)
    name = "fig_models.png"
    charts.accuracy_vs_latency(c.fig(name), points, title=f"Model candidates: accuracy vs median latency{c.tag}")
    if c.fig(name).exists():
        out += [f"![Model comparison]({c.link(name)})", ""]
    out.append("All candidate models are free and run locally (cost $0 per case); size and licence are listed in "
               "docs/EVALUATION.md by the experiments run.")
    out.append("")
    return out


def _breakdown(groups: list[Group], key: Callable[[dict], str | None], metric: str, c: Ctx,
               only_errors: bool) -> tuple[list[str], list[str], list[list[float]], list[list[int]]]:
    cats = sorted({k for g in groups for r in g.rows if (k := key(r)) is not None})
    cols = [g.label for g in groups]
    vals, counts = [], []
    for cat in cats:
        vrow, crow = [], []
        for g in groups:
            sub = [r for r in g.rows if key(r) == cat and (r.get("gold_has_error") or not only_errors)]
            mv = c.m(g.judgements(sub), metric) if sub else MetricValue(float("nan"), float("nan"), float("nan"), 0, 0)
            vrow.append(mv.value)
            crow.append(int(mv.den))
        vals.append(vrow)
        counts.append(crow)
    return cats, cols, vals, counts


def style_table(rows: list[dict], split: str, c: Ctx) -> list[str]:
    """Image suites by handwriting style, including the style-study re-renders (same cases, 4 styles)."""
    groups: dict[tuple, Group] = {}
    for r in rows:
        if r.get("suite") in ("image_lines", "image_full") and r.get("split") == split and not is_repeat_run(r):
            k = (r["suite"], config_label(r), split)
            groups.setdefault(k, Group(*k)).rows.append(r)
    gs = sorted(groups.values(), key=lambda g: (g.suite, g.config))
    if not gs:
        return []
    cats, cols, vals, counts = _breakdown(gs, lambda r: r.get("style"), "verdict_accuracy", c, False)
    out = ["### Verdict accuracy by handwriting style (image suites)", "",
           "Includes the style-study re-renders (the same cases drawn in every style), which the headline table "
           "excludes so that each case counts once.", ""]
    table = [[cat] + [("–" if _nan(v) else f"{pct(v)} (n={n})") for v, n in zip(vr, cr)]
             for cat, vr, cr in zip(cats, vals, counts)]
    return out + md_table(["style"] + cols, table)


def breakdown_section(groups: list[Group], split: str, c: Ctx, all_rows: list[dict]) -> list[str]:
    gs = [g for g in groups if g.split == split]
    if not gs:
        return []
    out = [f"## 4. Breakdowns ({split} split)", ""]
    specs = [
        ("category", lambda r: r.get("category"), "verdict_accuracy", False,
         "Verdict accuracy by problem category (all cases)"),
        ("error_type", lambda r: r.get("gold_error_type") if r.get("gold_has_error") else None,
         "first_error_accuracy", True, "First-error accuracy by ground-truth error type (error cases)"),
        ("difficulty", lambda r: f"difficulty {r.get('difficulty')}", "verdict_accuracy", False,
         "Verdict accuracy by difficulty (all cases)"),
    ]
    for slug, key, metric, only_err, title in specs:
        cats, cols, vals, counts = _breakdown(gs, key, metric, c, only_err)
        if not cats:
            continue
        out += [f"### {title}", ""]
        table = [[cat] + [("–" if _nan(v) else f"{pct(v)} (n={n})") for v, n in zip(vr, cr)]
                 for cat, vr, cr in zip(cats, vals, counts)]
        out += md_table([slug] + cols, table)
        if slug != "difficulty":
            name = f"fig_{slug}_{split}.png"
            charts.heatmap(c.fig(name), cats, cols, vals, counts, title=f"{title}, {split} split{c.tag}",
                           note="Cell = accuracy and n. Data: same-named .csv.")
            out += [f"![{title}]({c.link(name)})", ""]
    out += style_table(all_rows, split, c)
    diag = []
    for g in gs:
        hits = [r for r in g.rows if r.get("outcome") == "exact" and r.get("pred_error_type") is not None]
        if hits:
            right = sum(1 for r in hits if r.get("pred_error_type") == r.get("gold_error_type"))
            point, lo, hi = bootstrap_ratio_ci([float(r.get("pred_error_type") == r.get("gold_error_type"))
                                                for r in hits], n_boot=c.n_boot, seed=c.seed)
            diag.append([g.label, len(hits), right, ci(MetricValue(point, lo, hi, right, len(hits)))])
    if diag:
        out += ["### Mistake-type naming (diagnosis)", "",
                "Among cases where the first wrong step was located exactly: how often the named error type "
                "equals the ground-truth `error_type`.", ""]
        out += md_table(["Suite [config]", "Exact hits with a diagnosis", "Type matches", "Type accuracy"], diag)
    return out


def latency_section(groups: list[Group], split: str, c: Ctx) -> list[str]:
    gs = [g for g in groups if g.split == split]
    items = []
    for g in gs:
        p50, p95 = latency_percentiles([r.get("latency_s") for r in g.rows])
        items.append((g.label, p50, p95, len(g.rows)))
    if not items:
        return []
    name = f"fig_latency_{split}.png"
    charts.latency_ranges(c.fig(name), items, title=f"Seconds per case, {split} split{c.tag}")
    out = ["## 5. Latency", "", "Wall-clock per case measured by the harness, serial runs on one local machine "
           "(Apple M5, 24 GB, one model request at a time). The verifier column excludes any LLM.", ""]
    if c.fig(name).exists():
        out += [f"![Latency]({c.link(name)})", ""]
    return out


def abstain_section(groups: list[Group]) -> list[str]:
    out = ["## 6. Why the system abstained", "",
           "Error codes on abstentions (status `cannot_verify` / `unreadable`, a raised error, a timeout, or an "
           "unusable model answer). `harness_timeout` / `harness_exception` are failures of the code under test "
           "observed by the harness.", ""]
    rows = []
    for g in groups:
        codes = Counter(r.get("error_code") or "none" for r in g.rows if r.get("verdict") == "abstain")
        if codes:
            rows.append([g.label, g.split, sum(codes.values()), ", ".join(f"{k}: {v}" for k, v in codes.most_common())])
    if not rows:
        return out + ["_No abstentions._", ""]
    return out + md_table(["Suite [config]", "Split", "Abstentions", "Codes"], rows)


def repeat_section(rows: list[dict]) -> list[str]:
    reps = defaultdict(list)
    for r in rows:
        if r.get("suite") in VERDICT_SUITES and "verdict" in r and is_repeat_run(r):
            reps[(r["suite"], config_label(r), base_key(r))].append(r)
    reps = {k: v for k, v in reps.items() if len(v) > 1}  # only items that were run more than once
    out = ["## 7. Repeat consistency (same input, run again)", ""]
    if not reps:
        return out + ["_No repeated runs yet (use `--repeats 2`)._", ""]
    agg = defaultdict(lambda: [0, 0])
    for (suite, cfg, _), rs in reps.items():
        answers = {(r.get("verdict"), r.get("pred_first_error")) for r in rs}
        agg[(suite, cfg)][0] += 1
        agg[(suite, cfg)][1] += len(answers) == 1
    table = [[s, cfgl, n, same, pct(same / n)] for (s, cfgl), (n, same) in sorted(agg.items())]
    return out + md_table(["Suite", "Config", "Cases repeated", "Identical answer every time", "Consistency"], table)


def r2_section(groups: list[Group], split: str | None, case_ids: list[str] | None) -> list[str]:
    out = ["## 8. Case table for the demo (rubric R2)", ""]
    if split is None:
        return out + ["_No verdict results yet._", ""]
    gs = [g for g in groups if g.split == split]
    by_case: dict[str, dict[str, dict]] = defaultdict(dict)
    for g in gs:
        for r in g.rows:
            by_case[r["case_id"]][g.label] = r
    if case_ids:
        chosen = [(cid, "requested") for cid in case_ids if cid in by_case]
        rule = "Cases requested with `--case-ids`."
    else:
        any_rows = sorted({r["case_id"]: r for g in gs for r in g.rows}.values(), key=lambda r: r["case_id"])
        d1 = [r["case_id"] for r in any_rows if r.get("difficulty") == 1][:2]
        d3 = [r["case_id"] for r in any_rows if r.get("difficulty") == 3][:1]
        chosen = [(cid, "ordinary") for cid in d1] + [(cid, "demanding") for cid in d3]
        rule = (f"Selected by a fixed rule, NOT by outcome: the two lowest case ids with difficulty 1 (ordinary) and "
                f"the lowest id with difficulty 3 (demanding) on the {split} split. Section 7 covers the repeat.")
    out += [rule, ""]
    rows = []
    for cid, kind in chosen:
        for label, r in sorted(by_case[cid].items()):
            exp = f"error at step {r['gold_first_error']}" if r.get("gold_has_error") else "correct"
            got = {"error": f"error at step {r.get('pred_first_error')}", "correct": "correct",
                   "abstain": f"abstained ({r.get('error_code')})"}.get(r.get("verdict"), "?")
            rows.append([cid, kind, r.get("category"), label, exp, got, r.get("outcome")])
    if not rows:
        return out + ["_None of the requested cases have results._", ""]
    return out + md_table(["Case", "Kind", "Category", "Suite [config]", "Expected", "Actual", "Outcome"], rows)


def segmentation_section(rows: list[dict], c: Ctx) -> list[str]:
    seg = [r for r in rows if r.get("suite") == "segmentation" and r.get("ious") is not None]
    out = ["## 9a. Line segmentation", ""]
    if not seg:
        return out + ["_No segmentation results yet._", ""]
    out.append("Predicted line boxes are matched one-to-one to ground-truth boxes (Hungarian assignment on IoU). "
               "Mean IoU averages over ground-truth lines (an unmatched line scores 0). Recall@0.5 = share of "
               "ground-truth lines matched with IoU >= 0.5; precision@0.5 = matched / predicted boxes.")
    out.append("")
    table = []
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in seg:
        groups[(r.get("split"), "all styles")].append(r)
        groups[(r.get("split"), r.get("style"))].append(r)
    for (split, style), rs in sorted(groups.items(), key=lambda kv: (str(kv[0][0]), kv[0][1] != "all styles", str(kv[0][1]))):
        cnt = bootstrap_ratio_ci([float(r["count_exact"]) for r in rs], n_boot=c.n_boot, seed=c.seed)
        ious = [v for r in rs for v in r["ious"]]
        miou = bootstrap_ratio_ci(ious, n_boot=c.n_boot, seed=c.seed)
        n_gold = sum(r["n_gold"] for r in rs)
        n_pred = sum(r["n_pred"] for r in rs)
        m50 = sum(r["matched_at_50"] for r in rs)
        mae = sum(abs(r["n_pred"] - r["n_gold"]) for r in rs) / len(rs)
        p50, _ = latency_percentiles([r.get("latency_s") for r in rs])
        table.append([split, style, len(rs), ci(MetricValue(*cnt, 0, 0)), f"{mae:.2f}", ci(MetricValue(*miou, 0, 0)),
                      pct(m50 / n_gold if n_gold else float("nan")), pct(m50 / n_pred if n_pred else float("nan")),
                      secs(p50)])
    return out + md_table(["Split", "Style", "Images", "Line count exact", "Mean abs count error", "Mean IoU",
                           "Recall@0.5", "Precision@0.5", "p50 s"], table)


def transcription_section(rows: list[dict], c: Ctx) -> list[str]:
    out = ["## 9b. Transcription", ""]
    sources: dict[tuple, list[dict]] = defaultdict(list)
    by_style: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        if r.get("suite") == "transcription" and "per_step" in r:
            sources[("transcription suite", r.get("mode"), config_label(r), r.get("split"))].append(r)
        elif (r.get("suite") in ("image_lines", "image_full") and r.get("gold_steps") and not is_repeat_run(r)
              and r.get("primary", True) is not False):
            # images where nothing was read (quality gate, raised error) count as every step missing
            sc = score_transcription(r.get("pred_lines") or [], r.get("gold_steps") or [], r.get("gold_page_lines"),
                                     r.get("gold_page_kinds"))
            sources[(f"from {r['suite']} runs", r.get("mode"), config_label(r), r.get("split"))].append({**r, **sc})
            by_style[(r["suite"], config_label(r), r.get("split"), r.get("style"))].append({**r, **sc})
    if not sources:
        return out + ["_No transcription results yet._", ""]
    out.append("Transcribed lines are aligned to ground-truth steps with the rule in section 10. Per ground-truth "
               "step: strict = identical after removing whitespace; normalized = identical `compare_key` "
               "(the transcriber's canonical form: delimiters, spacing, brace style ignored); parsed-equal = "
               "same parsed expression tree up to the order of terms and factors, without evaluating anything "
               "(NOT mathematical equivalence: `2x=4` vs `x=2` and `24-6\\cdot 8` vs `-24` are mismatches), over "
               "steps where both sides parse; NED = normalized edit distance of the "
               "normalized forms (missing step = 1.0). Image-suite rows reuse the pipeline's own transcription, "
               "so no extra model calls are needed.")
    out.append("")
    table = []
    for (src, mode, cfg, split), rs in sorted(sources.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
        steps = [s for r in rs for s in r["per_step"]]
        strict = bootstrap_ratio_ci([float(s["strict"]) for s in steps], n_boot=c.n_boot, seed=c.seed)
        key = bootstrap_ratio_ci([float(s["key_match"]) for s in steps], n_boot=c.n_boot, seed=c.seed)
        decided = [s for s in steps if s["parse_equal"] is not None]
        peq = bootstrap_ratio_ci([float(bool(s["parse_equal"])) for s in decided], n_boot=c.n_boot, seed=c.seed)
        ned = bootstrap_ratio_ci([s["ned"] for s in steps], n_boot=c.n_boot, seed=c.seed)
        extra = sum(r.get("n_extra_lines", 0) for r in rs)
        missing = sum(r.get("n_missing_steps", 0) for r in rs)
        table.append([src, mode or "", cfg, split, len(rs), len(steps), ci(MetricValue(*strict, 0, 0)),
                      ci(MetricValue(*key, 0, 0)), f"{ci(MetricValue(*peq, 0, 0))} (n={len(decided)})",
                      f"{ned[0]:.3f} [{ned[1]:.3f}–{ned[2]:.3f}]" if not _nan(ned[0]) else "–", extra, missing])
    out += md_table(["Source", "Mode", "Model", "Split", "Images", "GT steps", "Strict exact", "Normalized exact",
                     "Parsed-equal", "Mean NED (lower is better)", "Extra lines", "Missing steps"], table)
    if by_style:
        out += ["### Transcription by handwriting style (image suites, primary renders)", "",
                "Same scoring as above, split by the rendering style of the page (synthetic styles; `real` = real "
                "photos).", ""]
        st_rows = []
        for (suite, cfg, split, style), rs in sorted(by_style.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
            steps = [s for r in rs for s in r["per_step"]]
            key = bootstrap_ratio_ci([float(s["key_match"]) for s in steps], n_boot=c.n_boot, seed=c.seed)
            ned = bootstrap_ratio_ci([s["ned"] for s in steps], n_boot=c.n_boot, seed=c.seed)
            st_rows.append([suite, cfg, split, style, len(rs), len(steps), ci(MetricValue(*key, 0, 0)),
                            f"{ned[0]:.3f} [{ned[1]:.3f}–{ned[2]:.3f}]" if not _nan(ned[0]) else "–",
                            sum(r.get("n_missing_steps", 0) for r in rs)])
        out += md_table(["Suite", "Model", "Split", "Style", "Images", "GT steps", "Normalized exact",
                         "Mean NED", "Missing steps"], st_rows)
    return out


def failures_section(rows: list[dict]) -> list[str]:
    out = ["## 9c. Failure handling (rubric R3)", ""]
    fr = [r for r in rows if r.get("suite") == "failures"]
    ij = [r for r in rows if r.get("suite") == INJECTED_SUITE]
    if not fr and not ij:
        return out + ["_No failure-suite results yet._", ""]
    folders = {"synthetic": "`evals/data/images/failures/` (synthetic bad inputs)",
               "real": "`evals/data/real/failures/` (real photos; expected codes AI-labelled, not yet human-verified)",
               "own": "the owner's own-photo folder (deliberately bad photos; expected codes from the owner's labels)"}
    sets = sorted({(r.get("failure_set", "synthetic"), r.get("_set") or "") for r in fr},
                  key=lambda k: (("synthetic", "real", "own").index(k[0]) if k[0] in folders else 9, k[1]))
    for fset, rset in sets:
        fs = [r for r in fr if r.get("failure_set", "synthetic") == fset and (r.get("_set") or "") == rset]
        if not fs:
            continue
        n_pass = sum(1 for r in fs if r.get("outcome") == "pass")
        n_alt = sum(1 for r in fs if r.get("outcome") == "pass_alternative")
        n_safe = sum(1 for r in fs if r.get("safe"))
        out += [f"**Bad inputs, {fset}{' @' + rset if rset else ''}** (files in {folders.get(fset, fset)}): {n_pass}/{len(fs)} returned exactly the "
                f"expected error code" + (f", {n_alt}/{len(fs)} a code listed as also acceptable" if n_alt else "")
                + f"; {n_safe}/{len(fs)} were handled safely (a structured refusal with a message instead of a "
                "verdict or a crash).", ""]
        table = [[r.get("case_id"), r.get("description") or "", r.get("expected_code"),
                  ", ".join(r.get("also_acceptable") or []) or "-", r.get("got_status"),
                  r.get("got_code"), r.get("outcome"), "yes" if r.get("safe") else "NO",
                  (r.get("user_action") or "")[:80]] for r in sorted(fs, key=lambda r: str(r.get("case_id")))]
        out += md_table(["Input", "Cause", "Expected code", "Also acceptable", "Got status", "Got code", "Outcome",
                         "Safe", "User action shown"], table)
    if ij:
        n_pass = sum(1 for r in ij if r.get("passed"))
        out += [f"**Injected model faults** (FakeProvider forced into each failure; checks that partial results "
                f"survive): {n_pass}/{len(ij)} scenarios behaved as expected.", ""]
        order = {s.key: i for i, s in enumerate(FAULT_SCENARIOS)}
        table = [[r.get("scenario"), r.get("description"), r.get("expected"), r.get("got_status"), r.get("got_code"),
                  "pass" if r.get("passed") else "FAIL", r.get("detail")]
                 for r in sorted(ij, key=lambda r: order.get(r.get("scenario"), 99))]
        out += md_table(["Scenario", "Injected fault", "Expected", "Got status", "Got code", "Result", "Detail"], table)
    return out


def failure_patterns_section(groups: list[Group], split: str | None) -> list[str]:
    out = ["## 9d. Where it fails", ""]
    if split is None:
        return out + ["_No verdict results yet._", ""]
    out.append("Most frequent wrong outcomes per configuration (" + split + " split), grouped by category, "
               "ground-truth error type and outcome. Outcomes: `early` / `late` = flagged a step before / after "
               "the true first error; `missed` = said correct; `misplaced` = flagged a line that maps to no step; "
               "`false_alarm` = flagged a correct solution; `abstain` = no verdict.")
    out.append("")
    any_rows = False
    for g in (g for g in groups if g.split == split):
        bad = [r for r in g.rows if r.get("outcome") not in ("exact", "true_negative")]
        if not bad:
            continue
        any_rows = True
        pats: dict[tuple, list[str]] = defaultdict(list)
        for r in bad:
            et = r.get("gold_error_type") if r.get("gold_has_error") else "(correct solution)"
            pats[(r.get("category"), et, r.get("outcome"))].append(str(r.get("key")))
        top = sorted(pats.items(), key=lambda kv: (-len(kv[1]), kv[0]))[:8]
        out += [f"### {g.label}: {len(bad)} of {len(g.rows)} cases wrong", ""]
        out += md_table(["Category", "True error type", "Outcome", "Count", "Example ids"],
                        [[k[0], k[1], k[2], len(v), ", ".join(sorted(v)[:4])] for k, v in top])
        if g.suite.startswith("image"):
            al = [r["alignment"] for r in g.rows if r.get("alignment")]
            headers = sum(1 for a in al if a.get("n_header_matched", 0) > 0)
            extra = sum(1 for a in al if a["n_extra"] - a.get("n_header_matched", 0) > 0)
            missing = sum(1 for a in al if a["n_missing"] > 0)
            mis = sum(1 for r in g.rows if r.get("outcome") == "misplaced")
            out += [f"Alignment ({len(al)} images): {headers} had header lines transcribed (expected; they map to "
                    f"no step), {extra} had other extra lines, {missing} had missing steps, {mis} flags could not "
                    "be mapped to a step.", ""]
    if not any_rows:
        out += ["_No wrong outcomes._", ""]
    return out


def definitions_section() -> list[str]:
    out = ["## 10. Metric definitions", ""]
    out += [f"- **{k}**: {v}" for k, v in METRIC_DEFINITIONS.items()]
    out += ["- **Unknown steps**: share of non-given steps whose status is `unknown` (could not be parsed or decided)"
            " in the system's report; such steps are never counted as errors.",
            f"- **Alignment rule (image suites)**: {ALIGNMENT_RULE}",
            "- **`--limit N` subsets**: the first N items of a round-robin over categories (each category in id "
            "order), so every suite sees the same subset for the same N.",
            "- **LLM-only baseline**: same typed steps as the verifier, the ground-truth definition of a wrong step, "
            "JSON output, temperature 0; the exact prompts are stored in every result row and in the run metadata.",
            ""]
    return out


def repro_section(metas: list[dict], data_dir: Path) -> list[str]:
    now = data_fingerprint(data_dir)
    out = ["## 11. Reproduction", "", "Run from the repository root. Each command re-creates one result file "
           "(add `--resume` to continue an interrupted run). Then rebuild this report with "
           "`uv run python -m evals.harness report`.", ""]
    if not metas:
        return out + ["_No run metadata found._", ""]
    out.append("```sh")
    out += [m.get("command", "?") for m in metas]
    out.append("```")
    out.append("")
    rows = []
    for m in metas:
        s = m.get("settings", {})
        if "--synthetic-data" in str(m.get("command", "")):
            data_state = "built-in synthetic set"
        elif m.get("data_dir") != rel(data_dir):
            other = REPO_ROOT / str(m.get("data_dir"))
            if str(m.get("data_dir", "")).startswith("evals/") and other.is_dir():  # e.g. evals/data/heldout2
                then = m.get("data_hashes") or {}
                changed = [k for k, v in data_fingerprint(other).items() if k in then and v != then[k]]
                data_state = (("CHANGED: " + ", ".join(changed)) if changed else "same") + f" ({m.get('data_dir')})"
            else:
                data_state = f"other data dir ({m.get('data_dir')})"
        else:
            changed = [k for k, v in (m.get("data_hashes") or {}).items() if v != now.get(k)]
            data_state = "CHANGED: " + ", ".join(changed) if changed else "same"
        sessions = m.get("sessions") or []
        rows.append([m.get("_file", "").removesuffix(".meta.json"), m.get("split"), "yes" if m.get("dry_run") else "no",
                     s.get("text_model"), s.get("vision_model"), "on" if m.get("think") else "off",
                     m.get("harness_version"), (m.get("data_hashes") or {}).get("cases.jsonl"),
                     data_state,
                     "yes" if m.get("tuning_flags_on_heldout") else "no",
                     sessions[-1].get("finished", "?") if sessions else "?",
                     "yes" if any(x.get("interrupted") for x in sessions) else "no"])
    out += md_table(["Result file", "Split", "Dry run", "Text model", "Vision model", "Think", "Harness ver",
                     "cases.jsonl sha", "Data vs now", "Tuning flags on test", "Finished (UTC)", "Interrupted"], rows)
    out.append("LLM settings for every run: temperature 0, `think` off unless the Think column says on, serial "
               "requests to one local Ollama server, per-call timeout and retry counts as in `stepcheck.config`.")
    out.append("")
    return out


# ---- entry point -----------------------------------------------------------------------------


def build_report(
    results_dir: Path,
    out: Path,
    *,
    seed: int = 0,
    n_boot: int = 2000,
    include_dry_run: bool = False,
    case_ids: list[str] | None = None,
    data_dir: Path,
    also: Sequence[Path] = (),
    headline: str | None = None,
) -> None:
    rows, metas = load_results(results_dir, also)
    real = [r for r in rows if not r.get("dry_run")]
    excluded = 0
    if real and not include_dry_run:
        excluded = len(rows) - len(real)
        rows = real
        metas = [m for m in metas if not m.get("dry_run")]
    rows = dedupe(rows)
    dry = any(r.get("dry_run") for r in rows)
    c_tag = "  [DRY RUN: not measurements]" if dry else ""
    out.parent.mkdir(parents=True, exist_ok=True)
    fig_dir = out.parent / "figures"
    fig_dir.mkdir(exist_ok=True)
    c = Ctx(seed, n_boot, fig_dir, out.parent, c_tag)
    groups = verdict_groups(rows)
    split = headline_split(groups, headline)
    synthetic_images = any(r.get("synthetic_image") for r in rows)

    now = datetime.now(UTC).isoformat(timespec="seconds")
    hashes = data_fingerprint(data_dir)
    lines = ["# StepCheck evaluation report", ""]
    if dry:
        lines += ["> **DRY RUN: these numbers are NOT measurements.** They come from `--dry-run`, where every model "
                  "call is answered by a scripted FakeProvider and missing components are deterministic stand-ins "
                  "(an oracle with seeded noise). They only show that the harness, metrics and report work end to "
                  "end. See the `impl` column of each result row for what was real.", ""]
    lines += ["> **Data provenance.** The eval cases are **synthetic** (generated problems with injected, labelled "
              "mistakes). Image results use **synthetic rendered handwriting**" + (" (present in this report)"
              if synthetic_images else "") + " unless the split is `real` (the owner's own photos). Synthetic "
              "results overstate real-world accuracy.", ""]
    lines += [f"Version stamp: generated {now}; harness `{harness_fingerprint()}`; data sha256[:12] "
              + ", ".join(f"`{k}`={v or 'absent'}" for k, v in hashes.items())
              + f"; bootstrap seed {seed}, {n_boot} resamples.", ""]
    if excluded:
        lines += [f"({excluded} dry-run rows were excluded; pass `--include-dry-run` to show them.)", ""]
    lines += [f"Result files: {', '.join(sorted({r['_file'] for r in rows}))}", ""]

    if groups:
        lines += summary_section(groups, c)
        lines += accuracy_figure(groups, split, c)
    else:
        lines += ["## 1. Headline results", "", "_No first-wrong-step results yet._", ""]
    lines += paired_section(groups, c)
    lines += model_section(groups, c)
    if split:
        lines += breakdown_section(groups, split, c, rows)
        lines += latency_section(groups, split, c)
    lines += abstain_section(groups)
    lines += repeat_section(rows)
    lines += r2_section(groups, split, case_ids)
    lines += segmentation_section(rows, c)
    lines += transcription_section(rows, c)
    lines += failures_section(rows)
    lines += failure_patterns_section(groups, split)
    lines += definitions_section()
    lines += repro_section(metas, data_dir)
    out.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
