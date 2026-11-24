"""Metric functions on hand-computed examples (evals/harness/metrics.py, prompts.py)."""

from __future__ import annotations

import math

import pytest

from evals.harness import prompts
from evals.harness.metrics import (
    Judgement,
    bootstrap_ratio_ci,
    box_iou,
    case_correct,
    compute_metric,
    latency_percentiles,
    levenshtein,
    match_boxes,
    mcnemar_exact,
    normalized_edit_distance,
    outcome,
)

J = Judgement


@pytest.mark.parametrize(
    ("j", "expected"),
    [
        (J(False, None, "correct"), "true_negative"),
        (J(False, None, "error", 2), "false_alarm"),
        (J(False, None, "abstain"), "abstain"),
        (J(True, 2, "error", 2), "exact"),
        (J(True, 2, "error", 1), "early"),
        (J(True, 2, "error", 3), "late"),
        (J(True, 2, "error", None), "misplaced"),
        (J(True, 2, "correct"), "missed"),
        (J(True, 2, "abstain"), "abstain"),
    ],
)
def test_outcome_table(j: Judgement, expected: str) -> None:
    assert outcome(j) == expected
    assert case_correct(j) == (expected in ("exact", "true_negative"))


# 4 correct solutions + 4 with an error, hand-scored:
#   correct cases: TN, TN, false alarm, abstain
#   error cases:   exact, late, missed, exact
SAMPLE = [
    J(False, None, "correct"),
    J(False, None, "correct"),
    J(False, None, "error", 1),
    J(False, None, "abstain"),
    J(True, 1, "error", 1),
    J(True, 1, "error", 2),
    J(True, 2, "correct"),
    J(True, 3, "error", 3),
]


@pytest.mark.parametrize(
    ("metric", "num", "den"),
    [
        ("verdict_accuracy", 4, 8),  # TN, TN, exact, exact
        ("first_error_accuracy", 2, 4),  # exact x2 of 4 error cases
        ("detection_precision", 3, 4),  # flagged: FA, exact, late, exact -> 3 real errors
        ("detection_recall", 3, 4),  # missed one
        ("false_alarm_rate", 1, 4),  # one of 4 correct solutions flagged
        ("abstain_rate", 1, 8),
        ("localization_given_detected", 2, 3),
    ],
)
def test_ratio_metrics_hand_computed(metric: str, num: int, den: int) -> None:
    mv = compute_metric(SAMPLE, metric, n_boot=500, seed=1)
    assert (mv.num, mv.den) == (num, den)
    assert mv.value == pytest.approx(num / den)
    assert mv.lo <= mv.value <= mv.hi


def test_false_alarm_ignores_error_cases_and_abstentions() -> None:
    js = [J(False, None, "abstain"), J(False, None, "correct"), J(True, 1, "error", 2)]
    mv = compute_metric(js, "false_alarm_rate", n_boot=100)
    assert (mv.num, mv.den, mv.value) == (0, 2, 0.0)


def test_bootstrap_ci_sanity() -> None:
    data = [1.0] * 30 + [0.0] * 70
    point, lo, hi = bootstrap_ratio_ci(data, n_boot=2000, seed=0)
    assert point == pytest.approx(0.3)
    assert lo < 0.3 < hi
    # Normal-approximation 95% half width is ~0.09 for p=0.3, n=100: the bootstrap should be close.
    assert 0.15 < hi - lo < 0.23
    assert bootstrap_ratio_ci(data, n_boot=2000, seed=0) == (point, lo, hi)  # fixed seed -> reproducible


def test_bootstrap_degenerate_and_empty() -> None:
    assert bootstrap_ratio_ci([1.0, 1.0, 1.0]) == (1.0, 1.0, 1.0)
    assert all(math.isnan(v) for v in bootstrap_ratio_ci([]))
    assert all(math.isnan(v) for v in bootstrap_ratio_ci([0.0, 0.0], [0.0, 0.0]))


def test_bootstrap_ratio_drops_zero_denominator_resamples() -> None:
    point, lo, hi = bootstrap_ratio_ci([1, 0, 0], [1, 1, 0], n_boot=500, seed=3)
    assert point == pytest.approx(0.5)
    assert 0.0 <= lo <= hi <= 1.0


def test_latency_percentiles() -> None:
    assert latency_percentiles([1, 2, 3, 4, None]) == (2.5, pytest.approx(3.85))
    assert all(math.isnan(v) for v in latency_percentiles([None]))


def test_mcnemar_exact() -> None:
    a = [True] * 5 + [True, False]
    b = [False] * 5 + [True, False]
    res = mcnemar_exact(a, b)
    assert (res.n_pairs, res.both_correct, res.a_only, res.b_only, res.both_wrong) == (7, 1, 5, 0, 1)
    assert res.p_value == pytest.approx(2 * 0.5**5)
    assert mcnemar_exact([True, False], [False, True]).p_value == pytest.approx(1.0)
    assert mcnemar_exact([True], [True]).p_value == 1.0
    with pytest.raises(ValueError):
        mcnemar_exact([True], [])


def test_edit_distance() -> None:
    assert levenshtein("kitten", "sitting") == 3
    assert normalized_edit_distance("kitten", "sitting") == pytest.approx(3 / 7)
    assert normalized_edit_distance("", "") == 0.0
    assert normalized_edit_distance("abc", "") == 1.0


def test_box_iou_and_matching() -> None:
    a = {"x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0}
    b = {"x": 0.5, "y": 0.0, "w": 1.0, "h": 1.0}
    assert box_iou(a, a) == 1.0
    assert box_iou(a, {"x": 2.0, "y": 2.0, "w": 1.0, "h": 1.0}) == 0.0
    assert box_iou(a, b) == pytest.approx(0.5 / 1.5)
    gold = [{"x": 0.1, "y": 0.1, "w": 0.8, "h": 0.1}, {"x": 0.1, "y": 0.3, "w": 0.8, "h": 0.1}]
    pred = [gold[1], gold[0], {"x": 0.1, "y": 0.8, "w": 0.1, "h": 0.05}]  # shuffled + one spurious
    m = match_boxes(pred, gold)
    assert m.ious == pytest.approx([1.0, 1.0])
    assert (m.n_pred, m.n_gold, m.matched_at_50) == (3, 2, 2)
    assert match_boxes([], gold).ious == [0.0, 0.0]


@pytest.mark.parametrize(
    ("text", "parsed", "n", "valid", "idx"),
    [
        ('{"first_error_index": 2}', {"first_error_index": 2}, 4, True, 2),
        ('{"first_error_index": null}', {"first_error_index": None}, 4, True, None),
        ('```json\n{"first_error_index": 1}\n```', None, 3, True, 1),
        ('Sure! {"reasoning": "1 ok", "first_error_index": "3"}', None, 4, True, 3),
        ("first_error_index: none", None, 3, True, None),
        ('{"first_error_index": 0}', None, 3, False, None),  # step 0 is never wrong
        ('{"first_error_index": 7}', None, 3, False, None),
        ('{"first_error_index": true}', None, 3, False, None),
        ("I am not sure.", None, 3, False, None),
    ],
)
def test_parse_answer(text: str, parsed: dict | None, n: int, valid: bool, idx: int | None) -> None:
    ans = prompts.parse_answer(text, parsed, n)
    assert (ans.valid, ans.first_error_index) == (valid, idx)


def test_prompts_are_fair_and_complete() -> None:
    steps = ["2x+3=7", "2x=4", "x=2"]
    for variant in ("direct", "cot"):
        p = prompts.build_prompt(steps, variant)
        assert "0: 2x+3=7\n1: 2x=4\n2: x=2" in p
        assert "solution set" in p and "null" in p and "ignore notation" in p
        assert "first_error_index" in p
    assert "reasoning" in prompts.build_prompt(steps, "cot")
    assert "reasoning" not in prompts.build_prompt(steps, "direct")
    assert list(prompts.SCHEMA_COT["properties"]) == ["reasoning", "first_error_index"]  # reason before answering
    assert set(prompts.prompt_templates()) == {"system", "direct", "cot", "retry_suffix"}


@pytest.mark.parametrize(
    ("a", "b", "same"),
    [
        ("2x+3=7", "3+2x=7", True),  # order of terms does not matter
        ("3(x-2)=12", "3(x - 2) = 12", True),
        ("2x=4", "x=2", False),  # equivalent, but a different line
        ("24-6 \\cdot 8", "-24", False),  # nothing is evaluated
        ("x(x+2)", "x^2+2x", False),
    ],
)
def test_parse_equal_is_structural_not_equivalence(a: str, b: str, same: bool) -> None:
    pytest.importorskip("stepcheck.mathcore.parse")
    from evals.harness.suites import parse_equal

    assert parse_equal(a, b) is same


def test_score_transcription_uses_page_lines() -> None:
    from evals.harness.suites import score_transcription

    steps = ["2x+3=7", "2x=4", "x=2"]
    sc = score_transcription(["Q4.", "2x+3=7", "2x=4", "x=7"], steps, ["Q4.", *steps], ["header", "math", "math", "math"])
    assert [s["strict"] for s in sc["per_step"]] == [True, True, False]
    assert sc["n_header_lines_read"] == 1 and sc["n_extra_lines"] == 0 and sc["n_missing_steps"] == 0
    assert sc["per_step"][2]["ned"] > 0
