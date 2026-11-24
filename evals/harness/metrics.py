"""Metric definitions for the StepCheck eval harness (pure functions, no I/O).

Every headline metric is a *ratio of per-case sums* (numerator / denominator), which makes the
case-level percentile bootstrap uniform for all of them. The plain-language definitions that the
report prints live in `METRIC_DEFINITIONS`; keep them in sync with the code below.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

Verdict = Literal["correct", "error", "abstain"]

# Outcome labels for one case (used by tables and the "Where it fails" section).
OUTCOMES_ERROR_CASE = ("exact", "early", "late", "misplaced", "missed", "abstain")
OUTCOMES_CORRECT_CASE = ("true_negative", "false_alarm", "abstain")


@dataclass(frozen=True)
class Judgement:
    """Gold label vs system answer for one case.

    gold_index / pred_index are indices into the ground-truth `steps` list (always >= 1 for a real
    error). pred_index may be None with verdict "error" when an image-pipeline error could not be
    mapped onto a ground-truth step (see `align.py`).
    """

    gold_has_error: bool
    gold_index: int | None
    verdict: Verdict
    pred_index: int | None = None


def outcome(j: Judgement) -> str:
    """Classify one case into an outcome label (see OUTCOMES_*)."""
    if not j.gold_has_error:
        return {"correct": "true_negative", "error": "false_alarm", "abstain": "abstain"}[j.verdict]
    if j.verdict == "abstain":
        return "abstain"
    if j.verdict == "correct":
        return "missed"
    if j.pred_index is None or j.gold_index is None:
        return "misplaced"
    if j.pred_index == j.gold_index:
        return "exact"
    return "early" if j.pred_index < j.gold_index else "late"


def case_correct(j: Judgement) -> bool:
    """Whole-case correctness: right verdict, and for error cases the exact first-error step."""
    return outcome(j) in ("exact", "true_negative")


# ---- ratio metrics -------------------------------------------------------------------------

RatioFn = Callable[[Judgement], tuple[float, float]]


def _first_error_accuracy(j: Judgement) -> tuple[float, float]:
    return (float(outcome(j) == "exact"), float(j.gold_has_error))


def _verdict_accuracy(j: Judgement) -> tuple[float, float]:
    return (float(case_correct(j)), 1.0)


def _detection_precision(j: Judgement) -> tuple[float, float]:
    flagged = j.verdict == "error"
    return (float(flagged and j.gold_has_error), float(flagged))


def _detection_recall(j: Judgement) -> tuple[float, float]:
    return (float(j.verdict == "error" and j.gold_has_error), float(j.gold_has_error))


def _false_alarm_rate(j: Judgement) -> tuple[float, float]:
    return (float(j.verdict == "error" and not j.gold_has_error), float(not j.gold_has_error))


def _abstain_rate(j: Judgement) -> tuple[float, float]:
    return (float(j.verdict == "abstain"), 1.0)


def _localization_given_detected(j: Judgement) -> tuple[float, float]:
    detected = j.verdict == "error" and j.gold_has_error
    return (float(outcome(j) == "exact"), float(detected))


RATIO_METRICS: dict[str, RatioFn] = {
    "verdict_accuracy": _verdict_accuracy,
    "first_error_accuracy": _first_error_accuracy,
    "detection_precision": _detection_precision,
    "detection_recall": _detection_recall,
    "false_alarm_rate": _false_alarm_rate,
    "abstain_rate": _abstain_rate,
    "localization_given_detected": _localization_given_detected,
}

METRIC_DEFINITIONS: dict[str, str] = {
    "verdict_accuracy": (
        "Over ALL cases: share where the system got the whole case right, i.e. said 'correct' on a "
        "correct solution, or flagged exactly the ground-truth first wrong step on a solution with an "
        "error. Abstentions count as wrong."
    ),
    "first_error_accuracy": (
        "Over cases WITH an error only: share where the flagged first wrong step equals the "
        "ground-truth `first_error_index` exactly. Abstentions, misses and off-by-one flags count as wrong."
    ),
    "detection_precision": (
        "Of the cases the system flagged as containing an error (any step), the share that really "
        "contain an error (location ignored)."
    ),
    "detection_recall": (
        "Of the cases that really contain an error, the share the system flagged as containing an "
        "error (location ignored). Abstentions count as not flagged."
    ),
    "false_alarm_rate": (
        "PRIMARY SAFETY METRIC. Over CORRECT solutions only: share the system flagged as wrong. "
        "Abstentions on correct solutions are not false alarms (they are counted in abstain_rate)."
    ),
    "abstain_rate": (
        "Over all cases: share with no verdict (status cannot_verify / unreadable, a raised error, an "
        "unusable model answer, or a harness timeout)."
    ),
    "localization_given_detected": (
        "Over error cases that the system correctly flagged as containing an error: share where the "
        "flagged step is exactly the ground-truth first wrong step."
    ),
    "latency": (
        "Wall-clock seconds per case measured by the harness around the call under test (includes "
        "model time; excludes data loading). p50 = median, p95 = 95th percentile (linear interpolation)."
    ),
    "ci": (
        "95% CI = percentile bootstrap over cases (resample cases with replacement, recompute the "
        "ratio, take the 2.5th and 97.5th percentiles), fixed seed. With small n these intervals are "
        "too narrow and collapse to a point at 0% or 100%: always read n alongside."
    ),
    "mcnemar": (
        "Exact McNemar test on paired cases (same case ids, per-case `verdict_accuracy`): two-sided "
        "binomial test of the discordant pairs b (A right, B wrong) vs c (A wrong, B right), p = 0.5."
    ),
}


def ratio_arrays(judgements: Sequence[Judgement], metric: str) -> tuple[np.ndarray, np.ndarray]:
    """Per-case numerator and denominator arrays for a named ratio metric."""
    fn = RATIO_METRICS[metric]
    pairs = [fn(j) for j in judgements]
    if not pairs:
        return np.zeros(0), np.zeros(0)
    num, den = zip(*pairs)
    return np.asarray(num, dtype=float), np.asarray(den, dtype=float)


def ratio(num: np.ndarray, den: np.ndarray) -> float:
    """sum(num) / sum(den); NaN when the denominator is zero."""
    d = float(np.sum(den))
    return float(np.sum(num)) / d if d > 0 else float("nan")


def bootstrap_ratio_ci(
    num: Sequence[float] | np.ndarray,
    den: Sequence[float] | np.ndarray | None = None,
    *,
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """(point, lo, hi) for sum(num)/sum(den) with a case-level percentile bootstrap.

    `den=None` means a plain mean. Resamples whose denominator is zero are dropped. Returns NaNs
    when there is no data.
    """
    num_a = np.asarray(num, dtype=float)
    den_a = np.ones_like(num_a) if den is None else np.asarray(den, dtype=float)
    point = ratio(num_a, den_a)
    n = len(num_a)
    if n == 0 or np.isnan(point):
        return (float("nan"), float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    num_s = num_a[idx].sum(axis=1)
    den_s = den_a[idx].sum(axis=1)
    keep = den_s > 0
    if not np.any(keep):
        return (point, float("nan"), float("nan"))
    stats = num_s[keep] / den_s[keep]
    lo, hi = np.percentile(stats, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return (point, float(lo), float(hi))


def cluster_bootstrap_ratio_ci(
    num: Sequence[float] | np.ndarray,
    den: Sequence[float] | np.ndarray,
    clusters: Sequence[str],
    *,
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Like `bootstrap_ratio_ci`, but resamples whole clusters (e.g. crops of one source photo) together.

    Use when items are not independent; with few clusters the interval is wide, as it should be.
    """
    num_a = np.asarray(num, dtype=float)
    den_a = np.asarray(den, dtype=float)
    point = ratio(num_a, den_a)
    if len(num_a) == 0 or np.isnan(point):
        return (float("nan"), float("nan"), float("nan"))
    names = sorted(set(clusters))
    idx = {c: i for i, c in enumerate(names)}
    cnum = np.zeros(len(names))
    cden = np.zeros(len(names))
    for n_, d_, c in zip(num_a, den_a, clusters):
        cnum[idx[c]] += n_
        cden[idx[c]] += d_
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(names), size=(n_boot, len(names)))
    num_s = cnum[pick].sum(axis=1)
    den_s = cden[pick].sum(axis=1)
    keep = den_s > 0
    if not np.any(keep):
        return (point, float("nan"), float("nan"))
    lo, hi = np.percentile(num_s[keep] / den_s[keep], [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return (point, float(lo), float(hi))


@dataclass(frozen=True)
class MetricValue:
    value: float
    lo: float
    hi: float
    num: float
    den: float


def compute_metric(judgements: Sequence[Judgement], metric: str, *, n_boot: int = 2000, seed: int = 0) -> MetricValue:
    num, den = ratio_arrays(judgements, metric)
    point, lo, hi = bootstrap_ratio_ci(num, den, n_boot=n_boot, seed=seed)
    return MetricValue(point, lo, hi, float(num.sum()), float(den.sum()))


def latency_percentiles(latencies: Sequence[float | None]) -> tuple[float, float]:
    """(p50, p95) over non-missing latencies; NaNs when empty."""
    vals = np.asarray([x for x in latencies if x is not None], dtype=float)
    if vals.size == 0:
        return (float("nan"), float("nan"))
    p50, p95 = np.percentile(vals, [50, 95])
    return (float(p50), float(p95))


# ---- paired test ---------------------------------------------------------------------------


@dataclass(frozen=True)
class McNemarResult:
    n_pairs: int
    both_correct: int
    a_only: int  # b: A right, B wrong
    b_only: int  # c: A wrong, B right
    both_wrong: int
    p_value: float


def mcnemar_exact(a_correct: Sequence[bool], b_correct: Sequence[bool]) -> McNemarResult:
    """Exact (binomial) McNemar test for two paired lists of per-case correctness."""
    from scipy.stats import binomtest

    if len(a_correct) != len(b_correct):
        raise ValueError("paired lists must have equal length")
    pairs = list(zip(a_correct, b_correct))
    both = sum(1 for a, b in pairs if a and b)
    a_only = sum(1 for a, b in pairs if a and not b)
    b_only = sum(1 for a, b in pairs if b and not a)
    neither = sum(1 for a, b in pairs if not a and not b)
    discordant = a_only + b_only
    p = 1.0 if discordant == 0 else float(binomtest(a_only, discordant, 0.5, alternative="two-sided").pvalue)
    return McNemarResult(len(pairs), both, a_only, b_only, neither, p)


# ---- strings and boxes ---------------------------------------------------------------------


def levenshtein(a: str, b: str) -> int:
    """Classic edit distance (insert / delete / substitute, unit cost)."""
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def normalized_edit_distance(a: str, b: str) -> float:
    """levenshtein(a, b) / max(len(a), len(b)); 0.0 for two empty strings."""
    m = max(len(a), len(b))
    return levenshtein(a, b) / m if m else 0.0


def box_iou(a: dict, b: dict) -> float:
    """IoU of two boxes given as {x, y, w, h} (any consistent unit)."""
    ax2, ay2 = a["x"] + a["w"], a["y"] + a["h"]
    bx2, by2 = b["x"] + b["w"], b["y"] + b["h"]
    iw = max(0.0, min(ax2, bx2) - max(a["x"], b["x"]))
    ih = max(0.0, min(ay2, by2) - max(a["y"], b["y"]))
    inter = iw * ih
    union = a["w"] * a["h"] + b["w"] * b["h"] - inter
    return min(1.0, inter / union) if union > 0 else 0.0


@dataclass(frozen=True)
class BoxMatch:
    ious: list[float]  # one per ground-truth box (0.0 when unmatched)
    n_pred: int
    n_gold: int
    matched_at_50: int  # one-to-one matches with IoU >= 0.5


def match_boxes(pred: Sequence[dict], gold: Sequence[dict]) -> BoxMatch:
    """One-to-one assignment (Hungarian, maximize IoU) of predicted to ground-truth line boxes."""
    from scipy.optimize import linear_sum_assignment

    if not gold:
        return BoxMatch([], len(pred), 0, 0)
    ious = [0.0] * len(gold)
    if pred:
        mat = np.array([[box_iou(p, g) for g in gold] for p in pred])
        rows, cols = linear_sum_assignment(-mat)
        for r, c in zip(rows, cols):
            ious[c] = float(mat[r, c])
    return BoxMatch(ious, len(pred), len(gold), sum(1 for v in ious if v >= 0.5))
