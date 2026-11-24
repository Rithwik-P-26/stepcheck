"""Photo-fix accusation gate (`stepcheck.gate` + `pipeline.verify_steps`): a step READ from a photo is only
called wrong when the evidence cannot come from a misreading. Typed and student-edited lines are never gated.

The cases mirror the v1 false alarms diagnosed in docs/devlog/photo-fix.md (misread digit, letter for a digit,
stacked fraction split into two lines, hole-punch read as a fraction) and the real slips that must still be
found. No model calls.
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from stepcheck import gate, pipeline
from stepcheck.mathcore import equivalence
from stepcheck.providers import clear_provider_cache
from stepcheck.schemas import Report, StepIn

READ = 0.9  # a clean read (no red flag)
SHAKY = 0.45  # the model said "uncertain"


@pytest.fixture(autouse=True)
def _isolated() -> Iterator[None]:
    clear_provider_cache()
    gate.CONFIG = gate.GateConfig()
    yield
    gate.CONFIG = gate.GateConfig()
    clear_provider_cache()


@pytest.fixture(scope="module", autouse=True)
def _warm_worker() -> None:
    equivalence.warm_up()


async def check(lines: list[str], confs: list[float | None]) -> Report:
    return await pipeline.verify_steps([StepIn(text=t, confidence=c) for t, c in zip(lines, confs)],
                                       want_hint=False)


def methods(rep: Report) -> list[str]:
    return [s.method for s in rep.steps]


# ---- false alarms from v1 that the gate must turn into "possibly misread" -----------------------------


async def test_island_misread_middle_line_is_not_an_error() -> None:
    # lfr-0012__notebook (v1): "11x=1320" read as "\frac{11}{x}=1320"; the next line follows from the one above
    lines = ["5x+6x=1320", "\\frac{11}{x}=1320", "\\frac{11x}{11}=\\frac{1320}{11}", "x=120"]
    rep = await check(lines, [READ] * 4)
    assert rep.status == "cannot_verify" and rep.first_error_index is None
    assert rep.steps[1].status == "unknown" and rep.steps[1].method == "possible_misread"
    assert rep.steps[1].low_confidence and "a later line of yours does" in rep.steps[1].detail
    assert rep.steps[2].status == rep.steps[3].status == "ok"
    assert rep.error is not None and rep.error.code == "parse_failed"
    assert any(w.code == "possible_misread" and w.step_index == 1 for w in rep.warnings)


async def test_island_letter_for_digit() -> None:
    # ls1-0009__clean (v1): "x=5+4" read as "x=5+y" (the page check had already lowered its confidence)
    rep = await check(["x-4=5", "x=5+y", "x=9"], [READ, 0.54, READ])
    assert rep.status == "cannot_verify" and rep.steps[1].method == "possible_misread"


async def test_island_seen_further_down_after_two_misread_lines() -> None:
    # exr-0001__clean (dev, v1): two exponent lines misread in a row; the last line follows from the start
    lines = ["\\frac{x^{-5}y^2}{x^2y^{-1}}", "x^{-5}-2y^{2}-(-1)", "x-7y^3", "\\frac{y^3}{x^7}"]
    rep = await check(lines, [READ] * 4)
    assert rep.status == "cannot_verify" and "error" not in [s.status for s in rep.steps]
    assert rep.steps[1].method == "possible_misread"


async def test_line_followed_only_by_unreadable_lines_is_not_an_error() -> None:
    # lbs-0001__messy (dev, v1): "5x=-10" read as "6x=-10", then three lines the parser could not read
    lines = ["3x=-2x-10", "3x+2x=-10", "6x=-10", "5x=\\frac{-10}{-}", "\\overline{5}-5", "x=-3 2"]
    rep = await check(lines, [READ, READ, READ, 0.3, 0.3, 0.3])
    assert rep.status == "cannot_verify" and rep.steps[2].method == "possible_misread"
    assert "couldn't read the lines after it" in rep.steps[2].detail


async def test_shaky_anchor_such_as_a_hole_punch_is_not_evidence() -> None:
    # fac-0011__notebook (v1): a binder hole read as \frac{1}{2} became the starting line
    lines = ["\\frac{1}{2}", "x^2-5x-14", "x^2+2x-7x-14", "x(x+2)-7(x+2)", "(x-7)(x+2)"]
    rep = await check(lines, [SHAKY, READ, READ, READ, READ])
    assert rep.status == "cannot_verify" and rep.first_error_index is None
    assert "error" not in [s.status for s in rep.steps]
    assert rep.steps[1].method == "possible_misread" and "misread step 1" in rep.steps[1].detail


@pytest.mark.parametrize(("lines", "fragment"), [
    (["\\frac{(x+2)(x+5)}{(x+5)(x+6)}", "x+2", "\\frac{x+6}{}"], 2),  # rat-0014__clean: last fraction split
    (["-12-5x=0", "x=-12", "5"], 2),  # real-018: x = -12/5 split into "x=-12" and "5"
    (["10=\\frac{50k}{2^{2}}", "10=50k", "\\overline{4}"], 2),  # real-012: denominator read as its own line
])
async def test_half_of_a_split_fraction_is_not_an_error(lines: list[str], fragment: int) -> None:
    rep = await check(lines, [READ] * len(lines))
    assert rep.status == "cannot_verify" and rep.first_error_index is None
    accused = rep.steps[fragment - 1]
    assert accused.method == "possible_misread" and "fraction" in accused.detail


async def test_shaky_last_line_is_not_an_error() -> None:
    # real-013: "r=4" read as "v = 4H" (parser guessed, red flags)
    rep = await check(["r=\\frac{0.8(80)}{4^{2}}", "r=\\frac{64}{16}", "v=4H"], [READ, READ, 0.324])
    assert rep.status == "cannot_verify" and rep.steps[2].method == "possible_misread"


# ---- real slips that must still be found -----------------------------------------------------------


async def test_clean_wrong_last_line_is_still_an_error() -> None:
    rep = await check(["2x+3=7", "2x=4", "x=3"], [READ] * 3)
    assert rep.status == "error_found" and rep.first_error_index == 2


async def test_slip_that_carries_through_is_still_an_error() -> None:
    rep = await check(["2(x+3)=14", "2x+3=14", "2x=11", "x=\\frac{11}{2}"], [READ] * 4)
    assert rep.status == "error_found" and rep.first_error_index == 1


async def test_carried_through_outweighs_a_shaky_read_of_the_accused_line() -> None:
    # the next line follows from the accused line AS READ, so the read is probably right
    rep = await check(["2(x+3)=14", "2x+3=14", "2x=11"], [READ, 0.54, READ])
    assert rep.status == "error_found" and rep.first_error_index == 1
    assert any(w.code == "error_may_be_misread" and w.step_index == 1 for w in rep.warnings)


async def test_a_later_clean_error_after_a_possible_misread_is_still_reported() -> None:
    lines = ["x-4=5", "x=5+y", "x=9", "x+1=11", "x=10"]  # step 1 island (misread), step 3 a real slip
    rep = await check(lines, [READ, 0.54, READ, READ, READ])
    assert rep.steps[1].method == "possible_misread"
    assert rep.status == "error_found" and rep.first_error_index == 3


# ---- what is never gated ---------------------------------------------------------------------------


async def test_typed_steps_are_never_gated() -> None:
    lines = ["5x+6x=1320", "\\frac{11}{x}=1320", "\\frac{11x}{11}=\\frac{1320}{11}", "x=120"]
    rep = await check(lines, [None] * 4)
    assert rep.status == "error_found" and rep.first_error_index == 1


async def test_lines_the_student_confirmed_are_never_gated() -> None:
    # the web app sends confidence 1 for a line the student edited: there is no reading left to doubt
    rep = await check(["x-4=5", "x=5+y", "x=9"], [1.0, 1.0, 1.0])
    assert rep.status == "error_found" and rep.first_error_index == 1


async def test_a_possibly_misread_step_never_lets_the_page_pass_as_correct() -> None:
    lines = ["2x+3=7", "2x=4", "x=2", "x=2", "x=3"]  # last line wrong but shaky: gated, not "correct"
    rep = await check(lines, [READ, READ, READ, READ, SHAKY])
    assert rep.steps[4].method == "possible_misread"
    assert rep.status == "cannot_verify"


def test_fragment_rule_only_fires_on_fraction_pieces() -> None:
    from stepcheck.mathcore.parse import parse_step

    eq = parse_step("x=-12")
    assert gate.looks_like_fragment("5", parse_step("5"), eq)
    assert gate.looks_like_fragment("\\frac{}{(x+6)(x+1)}", parse_step("\\frac{}{(x+6)(x+1)}"), eq)
    assert not gate.looks_like_fragment("x=4", parse_step("x=4"), eq)
    assert not gate.looks_like_fragment("18", parse_step("18"), parse_step("8+10"))  # arithmetic pages


# ---- an unchecked answer line never passes (EVALUATION.md section 7, issue 2) ----------------------------


@pytest.mark.parametrize("confs", [[None] * 5, [READ] * 5], ids=["typed", "photo"])
async def test_unchecked_last_line_blocks_verified_correct(confs: list[float | None]) -> None:
    lines = ["\\frac{x-3}{4}=\\frac{x-1}{5}", "5(x-3)=4(x-1)", "5x-15=4x-4", "5x-4x=-4+15", "x \\approx 21"]
    rep = await check(lines, confs)
    assert rep.status == "cannot_verify" and rep.steps[4].status == "unknown"
    assert rep.error is not None and "last line" in rep.error.message
    # with "=" the same wrong answer is found
    rep = await check([*lines[:4], "x=21"], confs)
    assert rep.status == "error_found" and rep.first_error_index == 4


async def test_unchecked_middle_line_still_allows_a_correct_verdict() -> None:
    rep = await check(["2x+3=7", "2x=4 (?)", "2x=4", "x=2"], [None] * 4)
    assert rep.steps[1].status == "unknown" and rep.status == "verified_correct"


# ---- v2.1: an unchecked step anywhere blocks a correct verdict on a PHOTO page ---------------------------
# (patch made after the fresh held-out run; docs/EVALUATION.md Part A "v2.1 patch")


async def test_photo_page_with_unchecked_first_step_is_not_verified_correct() -> None:
    # ari-0023__photo in the fresh run: the starting line was read with low confidence and could not be used, so
    # step 1 (the one with the mistake) had nothing to be compared with, and the page came back "correct".
    lines = ["5 : \\frac{3}{5} + \\frac{4}{3}", "3+\\frac{4}{3}", "\\frac{9}{3} + \\frac{4}{3}", "\\frac{13}{3}"]
    rep = await check(lines, [0.3, READ, READ, READ])
    assert rep.steps[1].status == "unknown"
    assert rep.status == "cannot_verify" and rep.first_error_index is None
    assert rep.error is not None and rep.error.code == "parse_failed" and "step 2" in rep.error.message


async def test_photo_page_with_unchecked_middle_step_is_not_verified_correct() -> None:
    rep = await check(["2x+3=7", "2x=4 (?)", "2x=4", "x=2"], [READ] * 4)
    assert rep.steps[1].status == "unknown"
    assert rep.status == "cannot_verify" and rep.error is not None and "step 2" in rep.error.message


@pytest.mark.parametrize("confs", [[None] * 4, [1.0] * 4], ids=["typed", "student-confirmed"])
async def test_unchecked_middle_step_on_typed_or_confirmed_lines_keeps_the_warning_only_behaviour(
        confs: list[float | None]) -> None:
    rep = await check(["2x+3=7", "2x=4 (?)", "2x=4", "x=2"], confs)
    assert rep.status == "verified_correct" and any(w.code == "steps_not_checked" for w in rep.warnings)


async def test_unchecked_step_patch_can_be_switched_off() -> None:
    gate.CONFIG = gate.GateConfig(unchecked_step_blocks_correct=False)
    rep = await check(["2x+3=7", "2x=4 (?)", "2x=4", "x=2"], [READ] * 4)
    assert rep.status == "verified_correct"


@pytest.mark.parametrize("confs", [[None] * 5, [READ] * 5], ids=["typed", "photo"])
async def test_approximate_step_in_the_middle_is_unknown_and_blocks_a_correct_verdict(
        confs: list[float | None]) -> None:
    lines = ["3x=10", "x=\\frac{10}{3}", "x \\approx 3.33", "x=\\frac{10}{3}", "3x=10"]
    rep = await check(lines, confs)
    assert rep.steps[2].status == "unknown" and "error" not in [s.status for s in rep.steps]
    assert rep.status == "cannot_verify" and rep.error is not None and "≈" in rep.error.message
    assert any(w.code == "approximate_step" and w.step_index == 2 for w in rep.warnings)


async def test_approximate_step_does_not_hide_a_clean_mistake_elsewhere() -> None:
    rep = await check(["2x+3=7", "2x=4", "x \\approx 2", "x=3"], [None] * 4)
    assert rep.status == "error_found" and rep.first_error_index == 3
