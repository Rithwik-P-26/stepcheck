"""Hand-written cases for diagnose(): (prev, next, expected error type, expected corrected step).

Every case runs twice: with steps from a small local sympy helper (evaluated trees, structure recovered from
``normalized``) and with steps from the real ``parse_step`` (unevaluated trees). The corrected step is checked by
re-parsing its LaTeX with ``parse_step`` and comparing side by side with the expected step.
expected corrected: None = not checked, "" = must be None, otherwise the expected step text.
"""

from __future__ import annotations

import re
import time

import pytest
import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

from stepcheck.mathcore.diagnose import diagnose
from stepcheck.mathcore.parse import parse_step
from stepcheck.mathcore.types import EquivalenceResult, ParsedStep
from stepcheck.schemas import ErrorDiagnosis

_T = standard_transformations + (implicit_multiplication_application, convert_xor)
_TEX = {"=": "=", "<": "<", "<=": r"\le", ">": ">", ">=": r"\ge"}
ERR = EquivalenceResult(status="error", relation="different", method="symbolic", detail="Different values")


def step(text: str) -> ParsedStep:
    """Minimal ParsedStep builder (ASCII math, one relation, 'x = a or x = b' solution lists)."""
    norm = text.replace("^", "**")
    if " or " in norm:
        parts = [p.split("=") for p in norm.split(" or ")]
        x = sp.Symbol(parts[0][0].strip())
        vals = [parse_expr(p[1], transformations=_T) for p in parts]
        latex = r" \text{ or } ".join(f"{sp.latex(x)} = {sp.latex(v)}" for v in sorted(vals, key=float))
        return ParsedStep(text, norm, "eq", x, sp.FiniteSet(*vals), "=", (x,), latex, warnings=["solution_set"])
    m = re.search(r"<=|>=|=|<|>", norm)
    if not m:
        e = parse_expr(norm, transformations=_T)
        return ParsedStep(text, norm, "expr", e, None, None, tuple(sorted(e.free_symbols, key=str)), sp.latex(e))
    rel = m.group()
    lhs = parse_expr(norm[: m.start()], transformations=_T)
    rhs = parse_expr(norm[m.end() :], transformations=_T)
    syms = tuple(sorted(lhs.free_symbols | rhs.free_symbols, key=str))
    kind = "eq" if rel == "=" else "ineq"
    return ParsedStep(text, norm, kind, lhs, rhs, rel, syms, f"{sp.latex(lhs)} {_TEX[rel]} {sp.latex(rhs)}")


# (prev, next, expected_type, expected_corrected)
CASES: list[tuple[str, str, str, str | None]] = [
    # sign_error
    ("2x+3=7", "2x=7+3", "sign_error", "2x=4"),
    ("x+5=12", "x=17", "sign_error", "x=7"),
    ("-(x-3)+2", "-x-3+2", "sign_error", None),
    ("3x+2+5x-7", "8x+9", "sign_error", "8x-5"),
    ("5-(x+2)", "5-x+2", "sign_error", "3-x"),
    ("-2x=6", "x=3", "sign_error", "x=-3"),
    ("4x-7=9", "4x=2", "sign_error", "4x=16"),
    ("(x-2)(x+3)=0", "x=-2 or x=3", "sign_error", "x=-3 or x=2"),
    ("-3(x-4)", "-3x-12", "sign_error", "12-3x"),
    ("x-4=2x+1", "x-2x=1-4", "sign_error", "-x=5"),
    # distribution_error
    ("2(x+3)+4x", "2x+3+4x", "distribution_error", "6x+6"),
    ("2(x+3)=10", "2x+3=10", "distribution_error", "2x+6=10"),
    ("3(2x-5)=9", "6x-5=9", "distribution_error", "6x-15=9"),
    ("(x+3)^2", "x^2+9", "distribution_error", "x^2+6x+9"),
    ("(x+2)(x+3)", "x^2+6", "distribution_error", "x^2+5x+6"),
    ("2x+4=10", "x+4=5", "distribution_error", "x+2=5"),
    ("4(x-1)+2=10", "4x-1+2=10", "distribution_error", "4x-2=10"),
    ("x(x+5)", "x^2+5", "distribution_error", "x^2+5x"),
    # arithmetic_error
    ("2x+3=7", "2x=5", "arithmetic_error", "2x=4"),
    ("3x=15", "x=6", "arithmetic_error", "x=5"),
    ("7+8", "16", "arithmetic_error", "15"),
    ("4x-3=2x+9", "2x=13", "arithmetic_error", "2x=12"),
    ("6*7", "48", "arithmetic_error", "42"),
    ("x/4=3", "x=13", "arithmetic_error", "x=12"),
    ("5x+2=3x+10", "2x=7", "arithmetic_error", "2x=8"),
    # dropped_term
    ("x^2+3x+2+4x", "x^2+7x", "dropped_term", "x^2+7x+2"),
    ("2(x+1)+3", "2x+2", "dropped_term", "2x+5"),
    ("x^2+5x+6=0", "x^2+6=0", "dropped_term", "x^2+5x+6=0"),
    ("3x+4y-2x+y", "x+4y", "dropped_term", "x+5y"),
    ("a+b+5-a", "b", "dropped_term", "b+5"),
    # combine_like_terms
    ("3x+5x", "8x^2", "combine_like_terms", "8x"),
    ("3x+5x", "15x", "combine_like_terms", "8x"),
    ("3x+2", "5x", "combine_like_terms", "3x+2"),
    ("2x^2+3x", "5x^3", "combine_like_terms", "2x^2+3x"),
    ("7x-3x+4", "10x+4", "combine_like_terms", "4x+4"),
    ("3x+5x+2=18", "9x+2=18", "combine_like_terms", "8x+2=18"),
    # exponent_rule
    ("x^2*x^3", "x^6", "exponent_rule", "x^5"),
    ("(x^2)^3", "x^5", "exponent_rule", "x^6"),
    ("(2x)^3", "2x^3", "exponent_rule", "8x^3"),
    ("x^6/x^2", "x^3", "exponent_rule", "x^4"),
    ("2^3", "6", "exponent_rule", "8"),
    ("x^(-2)", "-x^2", "exponent_rule", "1/x^2"),
    ("(3x^2)^2", "6x^4", "exponent_rule", "9x^4"),
    ("y^4*y^2", "y^8", "exponent_rule", "y^6"),
    # fraction_error
    ("1/2+1/3", "2/5", "fraction_error", "5/6"),
    ("x/2+x/3", "2x/5", "fraction_error", "5x/6"),
    ("(x+6)/2", "x+3", "fraction_error", "x/2+3"),
    ("1/2+1/3", "2/6", "fraction_error", "5/6"),
    ("(x+3)/(x+5)", "3/5", "fraction_error", "(x+3)/(x+5)"),
    ("6/(3/4)", "18/4", "fraction_error", "8"),
    ("x/3+1/2=1", "2x+1/2=6", "fraction_error", "2x+3=6"),
    ("2/x+3/x", "5/(2x)", "fraction_error", "5/x"),
    # one_side_only
    ("2x+3=7", "2x=7", "one_side_only", "2x=4"),
    ("2x=6", "x=6", "one_side_only", "x=3"),
    ("x+3=7", "x+3=4", "one_side_only", "x=4"),
    ("5x=2x+9", "5x-2x=2x+9", "one_side_only", "3x=9"),
    ("x/3=4", "x=4", "one_side_only", "x=12"),
    ("3x-5=10", "3x=10", "one_side_only", "3x=15"),
    # factoring_error
    ("x^2+5x+6=0", "(x+2)(x+4)=0", "factoring_error", "(x+2)(x+3)=0"),
    ("x^2-x-6=0", "(x-3)(x-2)=0", "factoring_error", "(x-3)(x+2)=0"),
    ("6x+9", "3(2x+9)", "factoring_error", "3(2x+3)"),
    ("x^2-9", "(x-3)^2", "factoring_error", "(x-3)(x+3)"),
    ("x^2+7x+12", "(x+3)(x+5)", "factoring_error", "(x+3)(x+4)"),
    ("2x^2+4x", "2x(x+4)", "factoring_error", "2x(x+2)"),
    # root_error
    ("x^2=9", "x=3", "root_error", "x=-3 or x=3"),
    ("sqrt(x^2+9)", "x+3", "root_error", "sqrt(x^2+9)"),
    ("sqrt(12)", "4sqrt(3)", "root_error", "2sqrt(3)"),
    ("(x+1)^2=16", "x+1=4", "root_error", None),
    ("sqrt(16)", "8", "root_error", "4"),
    ("x^2=25", "x=5", "root_error", "x=-5 or x=5"),
    ("sqrt(9x^2)", "9x", "root_error", None),
    # inequality_direction
    ("-2x<6", "x<-3", "inequality_direction", "x>-3"),
    ("-3x>=12", "x>=-4", "inequality_direction", "x<=-4"),
    ("-x+2>5", "x>-3", "inequality_direction", "x<-3"),
    ("-x/2<=4", "x<=-8", "inequality_direction", "x>=-8"),
    ("4-2x>10", "x>-3", "inequality_direction", "x<-3"),
    # other: wrong operation, several slips at once, unexplainable, lost solution
    ("2x+3=7", "x=9", "other", ""),
    ("3x=12", "x=9", "other", "x=4"),
    ("2(x+3)=10", "-2x+3=10", "other", ""),
    ("x^2+5x+6", "x^3-1", "other", ""),
    ("x/3=4", "x=4/3", "other", "x=12"),
    ("x^2=4x", "x=4", "other", "x=0 or x=4"),
]


def _check_answer_free(d: ErrorDiagnosis, prev: ParsedStep, nxt: ParsedStep) -> None:
    """Explanation names the slip without giving results: no corrected step, no numbers absent from both lines."""
    if d.corrected_step_latex:
        assert d.corrected_step_latex.replace(" ", "") not in d.explanation.replace(" ", "")
    given = set(re.findall(r"\d+(?:\.\d+)?", " ".join([prev.raw, prev.normalized, nxt.raw, nxt.normalized])))
    for num in re.findall(r"\d+(?:\.\d+)?", d.explanation + " " + d.title):
        assert num in given, f"explanation introduces number {num}: {d.explanation!r}"
    if prev.kind == "eq" and len(prev.symbols) == 1:
        x = prev.symbols[0]
        for sol in sp.solve(sp.Eq(prev.lhs, prev.rhs), x):
            assert not re.search(rf"{x}\s*=\s*{re.escape(str(sol))}(?![\d/.])", d.explanation)


def _value(e: sp.Basic) -> sp.Basic:
    return sp.sympify(str(e))  # rebuild evaluated (parse_step trees are unevaluated)


def _same_step(a: ParsedStep, b: ParsedStep) -> bool:
    """Same kind and relation, and each side has the same value (solution lists: same set)."""
    if a.kind != b.kind or a.rel != b.rel or a.kind == "unsupported":
        return False
    for u, v in ((a.lhs, b.lhs), (a.rhs, b.rhs)):
        if (u is None) != (v is None):
            return False
        if isinstance(u, sp.FiniteSet) or isinstance(v, sp.FiniteSet):
            if not (isinstance(u, sp.FiniteSet) and isinstance(v, sp.FiniteSet)):
                return False
            if {sp.nsimplify(_value(t)) for t in u} != {sp.nsimplify(_value(t)) for t in v}:
                return False
        elif u is not None and sp.simplify(_value(u) - _value(v)) != 0:
            return False
    return True


BUILDERS = {"helper": step, "parse_step": parse_step}


@pytest.mark.parametrize("builder", list(BUILDERS))
@pytest.mark.parametrize(("prev", "nxt", "etype", "corrected"), CASES, ids=[f"{c[2]}:{c[0]}->{c[1]}" for c in CASES])
def test_hand_cases(builder: str, prev: str, nxt: str, etype: str, corrected: str | None) -> None:
    make = BUILDERS[builder]
    p, n = make(prev), make(nxt)
    assert p.kind != "unsupported" and n.kind != "unsupported", (p.reason, n.reason)
    t0 = time.perf_counter()
    d = diagnose(p, n, ERR)
    elapsed = time.perf_counter() - t0
    assert d.error_type == etype, (d.error_type, d.title, d.explanation)
    if corrected == "":
        assert d.corrected_step_latex is None
    elif corrected is not None:
        assert d.corrected_step_latex is not None
        got = parse_step(d.corrected_step_latex)
        assert _same_step(got, parse_step(corrected)), (d.corrected_step_latex, got.reason)
    assert d.title and len(d.title) <= 60
    assert 0.0 <= d.confidence <= 1.0
    assert d.explanation.count(".") <= 3
    _check_answer_free(d, p, n)
    assert elapsed < 1.0


def test_corrected_latex_matches_parser_style() -> None:
    d = diagnose(parse_step("6x+9"), parse_step("3(2x+9)"), ERR)
    assert d.corrected_step_latex == "3(2x+3)"
    d = diagnose(parse_step("2(x+3)=10"), parse_step("2x+3=10"), ERR)
    assert d.corrected_step_latex == "2x+6=10"
    d = diagnose(parse_step("x^2=9"), parse_step("x=3"), ERR)
    assert d.corrected_step_latex == r"x=-3 \text{ or } x=3"
    d = diagnose(parse_step("-2x<6"), parse_step("x<-3"), ERR)
    assert d.corrected_step_latex == r"x>-3"


def test_case_count_and_coverage() -> None:
    assert len(CASES) >= 60
    types = {c[2] for c in CASES}
    assert types == {"sign_error", "distribution_error", "arithmetic_error", "dropped_term", "combine_like_terms",
                     "exponent_rule", "fraction_error", "one_side_only", "factoring_error", "root_error",
                     "inequality_direction", "other"}


def test_confidence_reflects_match_quality() -> None:
    exact = diagnose(step("2(x+3)+4x"), step("2x+3+4x"), ERR)
    unexplained = diagnose(step("2x+3=7"), step("x=9"), ERR)
    assert exact.confidence >= 0.8
    assert unexplained.confidence <= 0.3


def test_typical_speed() -> None:
    t0 = time.perf_counter()
    for prev, nxt, _, _ in CASES:
        diagnose(step(prev), step(nxt), ERR)
    mean = (time.perf_counter() - t0) / len(CASES)
    assert mean < 0.2


# ---- safety: never raise, never over-claim


@pytest.mark.parametrize("status", ["ok", "unknown"])
def test_non_error_status_is_safe_other(status: str) -> None:
    eq = EquivalenceResult(status=status, relation="equivalent" if status == "ok" else None, method="symbolic",
                           detail="")
    d = diagnose(step("2x+3=7"), step("2x=4"), eq)
    assert d.error_type == "other"
    assert d.corrected_step_latex is None
    assert d.confidence <= 0.2


def test_unsupported_step_is_safe() -> None:
    bad = ParsedStep(raw="the area is big", normalized="", kind="unsupported", reason="words")
    for prev, nxt in ((bad, step("x=2")), (step("x+1=3"), bad), (bad, bad)):
        d = diagnose(prev, nxt, ERR)
        assert d.error_type == "other"
        assert d.corrected_step_latex is None


def test_kind_change_is_safe() -> None:
    d = diagnose(step("x+1=3"), step("x+1<3"), ERR)
    assert d.error_type == "other"
    d = diagnose(step("x^2+5x+6=0"), step("(x+2)(x+3)"), ERR)
    assert d.error_type == "other"


def test_garbage_inputs_never_raise() -> None:
    x = sp.Symbol("x")
    weird = [
        ParsedStep(raw="?", normalized="(((", kind="expr", lhs=sp.zoo),
        ParsedStep(raw="?", normalized="x=", kind="eq", lhs=x, rhs=sp.nan, rel="="),
        ParsedStep(raw="?", normalized="1/0", kind="expr", lhs=sp.Integer(1) / x - sp.Integer(1) / x),
        ParsedStep(raw="?", normalized="x = {1, 2}", kind="eq", lhs=x, rhs=sp.FiniteSet(1, 2), rel="="),
        ParsedStep(raw="?", normalized="Abs(x)", kind="expr", lhs=sp.Abs(x)),
        ParsedStep(raw="?", normalized="sin(x)", kind="expr", lhs=sp.sin(x)),
    ]
    for a in weird:
        for b in weird + [step("x+1"), step("x=2")]:
            d = diagnose(a, b, ERR)
            assert isinstance(d, ErrorDiagnosis)


def test_equivalent_steps_flagged_as_error_get_other() -> None:
    d = diagnose(step("2x+3=7"), step("2x=4"), ERR)
    assert d.error_type == "other"
    assert d.confidence <= 0.3


def test_large_input_is_bounded() -> None:
    x = sp.Symbol("x")
    big = sp.expand((x + 1) ** 25 + (x - 2) ** 20)
    prev = ParsedStep(raw="big", normalized=str(big), kind="expr", lhs=big, symbols=(x,))
    nxt = ParsedStep(raw="big2", normalized=str(big + 1), kind="expr", lhs=big + 7 * x**3, symbols=(x,))
    t0 = time.perf_counter()
    d = diagnose(prev, nxt, ERR)
    assert time.perf_counter() - t0 < 1.5
    assert isinstance(d, ErrorDiagnosis)


# ---- integration through parse_step with the input styles the app sees (LaTeX from the VLM, unicode, typed)

INTEGRATION = [
    (r"2\left(x+3\right)=10", r"2x+3=10", "distribution_error"),
    (r"\frac{x}{2}+\frac{x}{3}", r"\frac{2x}{5}", "fraction_error"),
    ("x² · x³", "x⁶", "exponent_rule"),
    ("−2x < 6", "x < −3", "inequality_direction"),
    (r"x^{2}=9", r"x=3", "root_error"),
    (r"\sqrt{x^2+16}", "x+4", "root_error"),
    ("(x−2)(x+3)=0", r"x=-2 \text{ or } x=3", "sign_error"),
    ("3x + 5 = 20", "3x = 20 + 5", "sign_error"),
    (r"\frac{x}{3}=4", "x=4", "one_side_only"),
]


@pytest.mark.parametrize(("prev", "nxt", "etype"), INTEGRATION)
def test_parse_step_integration(prev: str, nxt: str, etype: str) -> None:
    p, n = parse_step(prev), parse_step(nxt)
    assert p.kind != "unsupported" and n.kind != "unsupported", (p.reason, n.reason)
    d = diagnose(p, n, ERR)
    assert d.error_type == etype, (d.error_type, d.explanation)
    _check_answer_free(d, p, n)
    if d.corrected_step_latex is not None:
        fixed = parse_step(d.corrected_step_latex)
        if fixed.kind != "unsupported":
            assert fixed.kind == p.kind


def test_relation_hint_used_when_no_slip_found() -> None:
    lost = EquivalenceResult(status="error", relation="loses_solutions", method="solution_set", detail="")
    d = diagnose(step("x^2=4x"), step("x=4"), lost)
    assert d.error_type == "other" and "lost" in d.explanation.lower()
    # same values but flagged (e.g. a domain issue): no invented slip, but the checker's relation is reported
    d = diagnose(step("x(x-1)/(x-1)=2"), step("x=2"), lost)
    assert d.error_type == "other" and d.confidence <= 0.4
