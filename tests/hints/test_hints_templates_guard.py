"""Templates for every ErrorType x level, and property tests that levels 1-2 never leak."""

from __future__ import annotations

import re
from typing import get_args

import pytest
import sympy as sp
from hintcases import diag, step
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st

from stepcheck.hints import guard, mathx, templates
from stepcheck.schemas import ErrorType

ERROR_TYPES = list(get_args(ErrorType))

# (prev, wrong next, corrected) covering the supported scope.
CASES = [
    ("2x+3=7", "2x=10", "2x=4"),
    ("3(x+2)=12", "3x+2=12", "3x+6=12"),
    ("x^2-5x+6=0", "(x-2)(x+3)=0", "(x-2)(x-3)=0"),
    ("(x+1)^2", "x^2+1", "x^2+2x+1"),
    ("-2x>6", "x>-3", "x<-3"),
    ("x/2+x/3=5", "2x/5=5", "5x/6=5"),
    ("x^2=9", "x=3", "x=3 \\text{ or } x=-3"),
    ("x^3 \\cdot x^2", "x^6", "x^5"),
    ("5x-2x+4=10", "7x+4=10", "3x+4=10"),
]


def test_every_error_type_has_a_template():
    assert set(templates.TEMPLATES) == set(ERROR_TYPES)


@pytest.mark.parametrize("error_type", ERROR_TYPES)
@pytest.mark.parametrize("level", [1, 2, 3])
@pytest.mark.parametrize("case", CASES, ids=[c[0] for c in CASES])
def test_template_renders_for_every_type_and_level(error_type, level, case):
    prev_s, nxt_s, corr = case
    prev, nxt, d = step(prev_s), step(nxt_s), diag(error_type, corrected=corr, title="Something is off")
    text = templates.render_template(d, prev, nxt, level)
    assert text and not re.search(r"\{(step|prev|title)\}", text), "unfilled placeholder"
    assert len(text) <= 400
    assert text.count("$") % 2 == 0, "inline math delimiters must be balanced"
    corr_inline = f"${corr}$"
    if level == 3:
        assert corr_inline in text
    else:
        assert corr_inline not in text
        assert guard.check_hint(text, guard.build_context(problem=None, prev=prev, nxt=nxt, diagnosis=d),
                                check_consistency=False).ok


def test_level3_without_corrected_step_is_level2_plus_notice():
    prev, nxt, d = step("2x+3=7"), step("2x=10"), diag(corrected=None)
    text = templates.render_template(d, prev, nxt, 3)
    assert text.startswith(templates.render_template(d, prev, nxt, 2))
    assert text.endswith(templates.NO_CORRECTED)


def test_level1_does_not_name_the_rule():
    prev, nxt = step("3(x+2)=12"), step("3x+2=12")
    text = templates.render_template(diag("distribution_error", "3x+6=12"), prev, nxt, 1).lower()
    assert "distributive" not in text


# ---- property tests ---------------------------------------------------------------------------

nonzero = st.integers(-9, 9).filter(lambda n: n not in (0, 1, -1))
ints = st.integers(-20, 20)


def _lin(a: int, b: int, c: str = "") -> str:
    lhs = f"{a}x" + (f"+{b}" if b > 0 else (f"{b}" if b < 0 else ""))
    return lhs + c


@st.composite
def linear_cases(draw):
    """a*x + b = c, student writes a*x = wrong, corrected a*x = c - b."""
    a, b, c = draw(nonzero), draw(ints.filter(lambda n: n != 0)), draw(ints)
    right = c - b
    wrong = draw(st.sampled_from([c + b, -right, right + 1, right - 2, c]).filter(lambda w: w != right))
    return f"{_lin(a, b)}={c}", f"{a}x={wrong}", f"{a}x={right}", sp.Rational(right, a)


def _verbatim_in(corr: str, text: str) -> bool:
    """`corr` appears in `text` as a whole token run (spaces / $ ignored), so the corrected `2x=1` is
    NOT found inside the student's quoted `2x=11` (a plain substring test was a false alarm)."""
    body = r"[\s$]*".join(re.escape(ch) for ch in corr.replace(" ", ""))
    return re.search(r"(?<![0-9A-Za-z.])" + body + r"(?![0-9A-Za-z^]|\.\d)", text) is not None


def test_verbatim_oracle_uses_token_boundaries():
    assert not _verbatim_in("2x=1", "Recompute each number in $2x=11$ from $2x+10=11$.")
    assert not _verbatim_in("2x=1", "Look at $12x=1$.")
    for leak in ("It is 2x=1.", "so 2x = 1, then", "$2x=1$", "is 2x=1"):
        assert _verbatim_in("2x=1", leak), leak


def _snippets_equivalent_to(text: str, target: str, quotes: tuple[str, ...]) -> bool:
    """Independent oracle: any math in `text` (other than verbatim quotes) equivalent to `target`."""
    tgt = mathx._local_parse_step(target)
    for snip in guard.extract_snippets(text, {"x"}):
        if snip.replace(" ", "") in {q.replace(" ", "") for q in quotes}:
            continue
        for sn in mathx.parse_snippet(snip):
            if sn.rel and tgt and tgt.rhs is not None and mathx.proportional(
                    sn.sides[0] - sn.sides[1], tgt.lhs - tgt.rhs) is not None:
                return True
    return False


@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(case=linear_cases(), error_type=st.sampled_from(ERROR_TYPES), level=st.sampled_from([1, 2]))
def test_property_templates_never_leak(case, error_type, level):
    prev_s, nxt_s, corr, _sol = case
    prev, nxt, d = step(prev_s), step(nxt_s), diag(error_type, corrected=corr)
    text = templates.render_template(d, prev, nxt, level)
    assert not _verbatim_in(corr, text)
    assert not _snippets_equivalent_to(text, corr, (prev_s, nxt_s))
    ctx = guard.build_context(problem=None, prev=prev, nxt=nxt, diagnosis=d)
    assert guard.check_hint(text, ctx, check_consistency=False).ok


@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(case=linear_cases(), style=st.integers(0, 6))
def test_property_guard_catches_generated_leaks(case, style):
    prev_s, nxt_s, corr, sol = case
    prev, nxt, d = step(prev_s), step(nxt_s), diag("arithmetic_error", corrected=corr)
    lhs, rhs = corr.split("=")
    sol_txt = str(sol)
    leak = [
        f"It should be ${corr}$.",
        f"Close, but it is {lhs} = {rhs}.",
        f"Write it as ${rhs} = {lhs}$.",
        f"So `x = {sol_txt}`.",
        f"The answer is {sol_txt}.",
        f"Try \\({lhs} - ({rhs}) = 0\\).",
        f"In the end x equals {sol_txt}.",
    ][style]
    # When the problem is `ax+b=0`, style 5 reproduces the student's own previous line, which a hint may
    # always quote (e.g. prev 2x-1=0, leak "2x - (1) = 0"): not a leak, so skip that draw.
    assume(not (style == 5 and prev_s.endswith("=0")))
    ctx = guard.build_context(problem=None, prev=prev, nxt=nxt, diagnosis=d)
    assert not guard.check_hint(leak, ctx).ok, leak


@pytest.mark.parametrize("hint", [
    "Look at $2x=10$ again. Is that what you get from $2x+3=7$?",
    "Check the right side of 2x = 10: what happens to the 3?",
    "Is 7 - 3 really 10?",
    "Compare step 2 with step 1. What did you do to the +3?",
])
def test_guard_accepts_honest_hints(hint):
    ctx = guard.build_context(problem=None, prev=step("2x+3=7"), nxt=step("2x=10"), diagnosis=diag())
    assert guard.check_hint(hint, ctx).ok, guard.check_hint(hint, ctx)


def test_guard_quotes_must_be_literal_not_just_equivalent():
    """3x+6 is equivalent to the student's 3(x+2) but it *is* the corrected left side: a leak."""
    prev, nxt = step("3(x+2)=12"), step("3x+2=12")
    ctx = guard.build_context(problem=None, prev=prev, nxt=nxt, diagnosis=diag("distribution_error", "3x+6=12"))
    assert guard.check_hint("Look at $3(x+2)=12$ again.", ctx).ok
    assert not guard.check_hint("Expand it to get 6 + 3x.", ctx).ok
    assert not guard.check_hint("You should have $3x+6=12$.", ctx).ok


def test_guard_inequality_direction():
    prev, nxt = step("-2x>6"), step("x>-3")
    ctx = guard.build_context(problem=None, prev=prev, nxt=nxt, diagnosis=diag("inequality_direction", "x<-3"))
    assert not guard.check_hint("It should be $-3 > x$.", ctx).ok
    assert guard.check_hint("Look at the sign in $x>-3$. What happens when you divide by a negative?", ctx).ok


def test_extract_snippets_styles():
    text = "See $a+b$, `c=2`, \\(d^2\\) and also 3x + 4 = 10 in words."
    snips = guard.extract_snippets(text, {"x"})
    assert {"a+b", "c=2", "d^2"} <= set(snips)
    assert any(re.sub(r"\s", "", s) == "3x+4=10" for s in snips)


@pytest.mark.parametrize("behaviour", ["unsupported", "raises", "works"])
def test_parse_swap_point_falls_back(monkeypatch, behaviour):
    """When stepcheck.mathcore.parse exists it is used for the corrected step; failures fall back."""
    import sys
    import types

    from stepcheck.mathcore.types import ParsedStep

    def parse_step(text: str) -> ParsedStep:
        if behaviour == "raises":
            raise RuntimeError("parser bug")
        if behaviour == "unsupported":
            return ParsedStep(raw=text, normalized="", kind="unsupported", reason="test")
        return mathx._local_parse_step(text)

    fake = types.ModuleType("stepcheck.mathcore.parse")
    fake.parse_step = parse_step  # type: ignore[attr-defined]
    fake.normalize_math_text = lambda t: ""  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "stepcheck.mathcore.parse", fake)
    ctx = guard.build_context(problem=None, prev=step("2x+3=7"), nxt=step("2x=10"), diagnosis=diag())
    assert ctx.corrected is not None and ctx.corrected.kind == "eq"
    assert not guard.check_hint("It is 4 = 2x.", ctx).ok
