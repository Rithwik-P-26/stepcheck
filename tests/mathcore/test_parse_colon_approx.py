"""Robustness fixes in the parser (eval known issues 1 and 2).

1. The vision model writes a handwritten '÷' as ':' (3 of 6 arithmetic pages of the seen test split), and many
   students write ':' for division. In an arithmetic context ':' is read as division; ratios, times and labels
   stay unsupported, and lines where ':' could be a misread '=' are refused as ambiguous.
2. Approximate relations (≈ and its ASCII / unicode spellings) are never read as an exact '=' and say why.
"""

from __future__ import annotations

import asyncio

import pytest
import sympy as sp

from stepcheck.mathcore import parse as mp
from stepcheck.mathcore.parse import has_approximation, parse_step

x = sp.Symbol("x")


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("(7-3)^{2} : 2+10", 18),  # ari-0011 (seen test split), as read by the model
        ("4^{2} : 2 + 10", 18),
        ("16 : 2 + 10", 18),
        ("16-3 \\cdot (-8) : 3", 24),  # ari-0017
        ("(8-11)^{2} : 7 + 12", sp.Rational(9, 7) + 12),  # ari-0018 (misread digits, but the ':' is a ÷)
        ("3:\\frac{1}{2}+1", 7),
        ("48:(2+4)", 8),  # no space before the colon: not a "48:" label
    ],
)
def test_colon_between_numbers_in_arithmetic_is_division(text: str, value: object) -> None:
    p = parse_step(text)
    assert p.kind == "expr", p.reason
    assert sp.simplify(p.lhs - value) == 0
    assert "colon_as_division" in p.warnings
    assert "÷" in p.reason  # the student is told how ':' was read


def test_colon_division_with_a_relation() -> None:
    p = parse_step("12:4=3")
    assert p.kind == "eq" and sp.simplify(p.lhs - 3) == 0 and p.rhs == 3
    p = parse_step("x:2=5")  # letters are fine when the line already has a relation
    assert p.kind == "eq" and sp.simplify(p.lhs - x / 2) == 0


@pytest.mark.parametrize(
    "text",
    [
        "2:3",  # a ratio
        "10:30",  # a time
        "a:b",  # a ratio of letters (e.g. in a header)
        "2x+3 : 7",  # letters and no relation: could be a misread '2x+3 = 7'
        "x: 2x=4",  # a label
        "x : -\\frac{12}{5}",  # ':' for '=' before a sign (seen on a real photo's handwriting)
        "-12-5x:0",
    ],
)
def test_colon_that_is_not_division_stays_unsupported(text: str) -> None:
    p = parse_step(text)
    assert p.kind == "unsupported"
    assert p.reason == mp.R_COLON
    assert "colon_as_division" not in p.warnings


def test_labels_are_still_stripped() -> None:
    for text in ("Q1: 2x+3=7", "a: 2x=4", "1: x+3=7", "Step 2: 2x = 4"):
        p = parse_step(text)
        assert p.kind == "eq", (text, p.reason)
    assert parse_step("Ratio a:b").reason.startswith("This line contains words")
    assert parse_step("Name: Sam Date: 3/15").kind == "unsupported"
    assert parse_step("2x=4 (:2)").kind == "eq"  # margin note, unchanged


def test_colon_that_could_be_equals_is_ambiguous() -> None:
    """`8+4 : 12` reads as a true sentence with '=': it may be a misread '='. Neither reading is safe."""
    p = parse_step("8+4 : 12")
    assert p.kind == "unsupported" and p.reason == mp.R_COLON_AMBIGUOUS
    assert parse_step("16 : 16").kind == "unsupported"


def test_number_label_or_division_is_ambiguous_in_arithmetic() -> None:
    """`48 : (2+4)` could be 48÷6 or problem 48; the old parser silently dropped the '48 :'."""
    for text in ("48 : (2+4)", "6: (7-3)^{2} \\div 2+10", "12 : -4 + 1"):
        p = parse_step(text)
        assert p.kind == "unsupported" and p.reason == mp.R_COLON_LABEL, text
    # with letters it is still a label, as before
    assert parse_step("2 : (x+1)=4").kind == "eq"


def test_colon_reasons_are_reading_problems_not_scope() -> None:
    """The two new reasons are about reading, so a photo page with them gets parse_failed, not unsupported."""
    from stepcheck.pipeline import is_scope_reason

    assert not is_scope_reason(mp.R_COLON_AMBIGUOUS)
    assert not is_scope_reason(mp.R_COLON_LABEL)
    assert is_scope_reason(mp.R_COLON)


def test_eval_repro_colon_page_is_checked() -> None:
    """docs/EVALUATION.md section 7, issue 1: the ':' page used to be 'unsupported_problem_type'."""
    from stepcheck.pipeline import verify_steps
    from stepcheck.schemas import StepIn

    steps = ["(7-3)^{2} : 2+10", "4^{2} : 2 + 10", "16 \\div 2+10", "8+10", "18"]
    report = asyncio.run(verify_steps([StepIn(text=s) for s in steps], want_hint=False))
    assert report.status == "verified_correct"
    assert [s.status for s in report.steps] == ["given", "ok", "ok", "ok", "ok"]


# ---- approximate relations ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    ["x \\approx 21", "x ≈ 21", "x ≃ 21", "x ≅ 21", "x ≒ 21", "x ~= 21", "x =~ 21", "x ~~ 3.33", "x \\simeq 2"],
)
def test_approximate_relation_is_never_an_exact_equation(text: str) -> None:
    p = parse_step(text)
    assert p.kind == "unsupported"
    assert p.reason == mp.R_APPROX
    assert has_approximation(text)


def test_approx_reason_is_plain_language() -> None:
    assert "≈" in mp.R_APPROX and "can't be checked exactly" in mp.R_APPROX
    assert "=" in mp.R_APPROX  # tells the student what to write instead


def test_latex_tilde_spacing_is_not_approximate() -> None:
    p = parse_step("x~=~3")
    assert p.kind == "eq"
    assert not has_approximation("x~=~3")
    assert not has_approximation("x = 21")
    assert not has_approximation(None)  # type: ignore[arg-type]


def test_approx_is_still_a_scope_reason() -> None:
    from stepcheck.pipeline import is_scope_reason

    assert is_scope_reason(mp.R_APPROX)
