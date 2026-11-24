"""False-accusation hunt: valid student moves must never be judged `error` (the worst product failure).

The corpus (`valid_moves.py`) is hand-written and independent of the eval generator. Below it are
regression tests for the false accusations the hardening review found, each next to a real mistake of
the same shape that must still be caught (so the fix did not just switch checking off).
"""

from __future__ import annotations

import pytest
from valid_moves import VALID_CHAINS, all_pairs

from stepcheck.mathcore import equivalence
from stepcheck.mathcore.parse import parse_step
from stepcheck.pipeline import verify_steps
from stepcheck.providers.base import ProviderError
from stepcheck.providers.fake import FakeProvider
from stepcheck.providers.registry import set_provider_override
from stepcheck.schemas import StepIn

PAIRS = all_pairs()


@pytest.fixture(scope="module", autouse=True)
def _warm():
    equivalence.warm_up()
    yield


def check(prev: str, nxt: str):
    return equivalence.check_step(parse_step(prev), parse_step(nxt))


def test_corpus_is_big_enough():
    assert len(PAIRS) >= 300


def test_no_valid_move_is_judged_an_error():
    wrong = []
    for cat, prev, nxt in PAIRS:
        res = check(prev, nxt)
        if res.status == "error":
            wrong.append(f"{cat}: {prev!r} -> {nxt!r}: {res.detail}")
    assert not wrong, "\n".join(wrong)


def test_most_valid_moves_are_confirmed_not_just_abstained():
    """Abstaining on everything would also avoid false accusations; keep the checker useful."""
    ok = sum(check(p, n).status == "ok" for _, p, n in PAIRS)
    assert ok / len(PAIRS) >= 0.97


@pytest.mark.parametrize("chain", VALID_CHAINS, ids=[c[0][:30] for c in VALID_CHAINS])
async def test_valid_chains_never_come_back_error_found(chain):
    set_provider_override("text", FakeProvider(default=ProviderError("model_unavailable", "down (test)")))
    try:
        report = await verify_steps([StepIn(text=t) for t in chain], want_hint=False)
    finally:
        set_provider_override("text", None)
    assert report.status == "verified_correct", [(s.raw, s.status, s.detail) for s in report.steps]
    assert report.first_error_index is None


# ---- regressions found by this review ---------------------------------------------------------


@pytest.mark.parametrize("prev,nxt", [
    ("x = \\frac{2}{3}", "x = 0.666"),  # answer cut off, not rounded
    ("\\frac{2}{3}", "0.666"),
    ("x/3 = 1", "0.33x = 1"),  # coefficient rounded in this step
    ("x/3 + 1 = 2", "0.33x + 1 = 2"),
    ("\\frac{1}{3}x + 2 = 3", "0.33x = 1"),
    ("x/3 < 1", "0.33x < 1"),
])
def test_rounded_or_cut_off_decimals_are_not_errors(prev, nxt):
    res = check(prev, nxt)
    assert res.status != "error", res.detail


@pytest.mark.parametrize("prev,nxt", [
    ("2x = 7", "x = 3.6"),  # 3.5 is exact: 3.6 is neither rounded nor cut off
    ("x^2 = 2", "x = 1.414"),  # the negative root was lost
    ("2x + 3 = 7", "x = 2.5"),
    ("\\frac{2}{3}", "0.5"),  # neither rounded (0.7) nor cut off (0.6)
    ("x/4 = 2", "0.2x = 2"),  # 25% off: not a rounded 0.25
])
def test_real_decimal_mistakes_are_still_errors(prev, nxt):
    assert check(prev, nxt).status == "error"


@pytest.mark.parametrize("prev,nxt", [
    ("1/2x = 4", "1 = 8x"),  # valid if the student meant 1/(2x)
    ("1/2x = 4", "x = 1/8"),
    ("x/2x", "1/2"),
    ("2x = 5", "x = 2,5"),  # decimal comma
    ("x = 2,5", "x = 2.5"),
    ("3 x 3 x (2-3x)", "-27x^3 + 18x^2"),  # an x read as a times sign while x is also the variable
])
def test_errors_resting_on_an_ambiguous_reading_become_unknown(prev, nxt):
    res = check(prev, nxt)
    assert res.status == "unknown" and res.method == "ambiguous_reading", (res.status, res.detail)


def test_x_between_numbers_in_pure_arithmetic_still_reads_as_times():
    assert check("2 x 3 + 4", "11").status == "error"
    assert check("2 x 3 + 4", "10").status == "ok"


@pytest.mark.parametrize("prev,nxt,status", [
    ("x^2+39x/5+21 = 5-x/5", "3x^3+78x/5+42 = 10-2x/5", "error"),  # roots like 2*CRootOf(...)
    ("3x^3+16x+32=0", "3x^3+16x=-32", "ok"),
    ("\\frac{1}{3x^3+16x+32}", "\\frac{2}{6x^3+32x+64}", "ok"),
])
def test_scaled_cubic_roots_do_not_crash_the_checker(prev, nxt, status):
    res = check(prev, nxt)
    assert res.method != "internal_error" and res.status == status, (res.status, res.detail)


@pytest.mark.parametrize("text", ["x = 3 + (-2)", "x = 3 - (-2)", "y = 4 + (-3)", "x = 3 \\cdot (-2)",
                                  "x = 3 × (-2)", "2x = 6 / (-2)"])
def test_signed_bracket_after_an_operator_is_math_not_a_note(text):
    assert parse_step(text).kind == "eq"


@pytest.mark.parametrize("text", ["2x+3=7 (-3)", "x^2=4 (+2)", "x=2 (-1)"])
def test_signed_bracket_after_an_operand_is_still_treated_as_a_possible_note(text):
    assert parse_step(text).kind == "unsupported"
