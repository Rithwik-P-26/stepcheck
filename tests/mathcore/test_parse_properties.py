"""Property, fuzz, round-trip and performance tests for stepcheck.mathcore.parse."""

from __future__ import annotations

import operator
import time

import sympy as sp
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st

from stepcheck.mathcore.parse import normalize_math_text, parse_step

KINDS = {"expr", "eq", "ineq", "unsupported"}
X, Y = sp.symbols("x y")

MATH_ALPHABET = list("0123456789xyabe+-*/^()[]{}|=<>.,;!%_ \\") + list("²³√π½≤≥±×÷−") + [
    "\\frac", "\\sqrt", "\\left(", "\\right)", "\\cdot", "\\pi", "\\le", "\\pm", "\\text{ or }",
    "sqrt", "abs", " or ", "**", "\\dfrac", "\\sqrt[3]", "{", "}", "\\,", "$",
]


def _check_contract(text: str) -> None:
    t0 = time.perf_counter()
    ps = parse_step(text)
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.5, (text[:60], elapsed)
    assert ps.kind in KINDS
    assert ps.raw == text
    assert isinstance(ps.warnings, list) and all(isinstance(w, str) for w in ps.warnings)
    if ps.kind == "unsupported":
        assert ps.reason, text[:60]
        assert ps.lhs is None and ps.rhs is None
    else:
        assert isinstance(ps.lhs, sp.Basic)
        assert (ps.rhs is None) == (ps.kind == "expr")
        assert ps.latex and ps.normalized
        assert len(ps.symbols) <= 2


@settings(max_examples=400, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(st.text(max_size=300))
def test_fuzz_arbitrary_text_never_raises(text: str) -> None:
    _check_contract(text)


@settings(max_examples=600, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(st.lists(st.sampled_from(MATH_ALPHABET), max_size=60).map("".join))
def test_fuzz_math_like_text_never_raises(text: str) -> None:
    _check_contract(text)
    assert isinstance(normalize_math_text(text), str)


# --- round trip: sympy.latex(expr) -> parse_step -> same value --------------------------------
_LEAVES = st.sampled_from(
    [X, Y, sp.Integer(1), sp.Integer(2), sp.Integer(3), sp.Integer(7), sp.Rational(1, 2),
     sp.Rational(-3, 4), sp.sqrt(2), sp.pi]
)


def _extend(children: st.SearchStrategy) -> st.SearchStrategy:
    return st.one_of(
        st.builds(operator.add, children, children),
        st.builds(operator.sub, children, children),
        st.builds(operator.mul, children, children),
        st.builds(operator.truediv, children, children),
        st.builds(operator.pow, children, st.integers(-3, 3)),
        st.builds(sp.sqrt, children),
    )


_EXPRS = st.recursive(_LEAVES, _extend, max_leaves=6)


def _values_close(a: sp.Basic, b: sp.Basic) -> bool:
    checked = 0
    for point in ({X: sp.Rational(7, 10), Y: sp.Rational(13, 10)}, {X: sp.Rational(-19, 10), Y: sp.Rational(5, 2)}):
        try:
            va = complex(sp.sympify(a).evalf(30, subs=point))
            vb = complex(sp.sympify(b).evalf(30, subs=point))
        except (TypeError, ValueError, ZeroDivisionError):
            continue
        checked += 1
        if abs(va - vb) > 1e-9 * max(1.0, abs(va)):
            return False
    return checked > 0 or sp.simplify(a - b) == 0


@settings(max_examples=300, deadline=None, suppress_health_check=[HealthCheck.too_slow, HealthCheck.filter_too_much])
@given(_EXPRS)
def test_round_trip_sympy_latex(expr: sp.Basic) -> None:
    assume(not expr.has(sp.zoo, sp.nan, sp.oo, -sp.oo, sp.I))
    assume(all(abs(p.exp) <= 50 for p in expr.atoms(sp.Pow) if p.exp.is_Number))
    assume(all(abs(i) < 10**20 for i in expr.atoms(sp.Integer)))
    latex = sp.latex(expr)
    assume(len(latex) <= 150)
    ps = parse_step(latex)
    assert ps.kind == "expr", (latex, ps.reason)
    assert _values_close(ps.lhs, expr), (latex, ps.lhs, expr)


@settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow, HealthCheck.filter_too_much])
@given(_EXPRS, _EXPRS, st.sampled_from(["=", "<", "\\le ", ">", "\\ge "]))
def test_round_trip_relations(left: sp.Basic, right: sp.Basic, rel: str) -> None:
    for e in (left, right):
        assume(not e.has(sp.zoo, sp.nan, sp.oo, -sp.oo, sp.I))
        assume(all(abs(p.exp) <= 50 for p in e.atoms(sp.Pow) if p.exp.is_Number))
        assume(all(abs(i) < 10**20 for i in e.atoms(sp.Integer)))
    text = sp.latex(left) + rel + sp.latex(right)
    assume(len(text) <= 200)
    ps = parse_step(text)
    assert ps.kind == ("eq" if rel == "=" else "ineq"), (text, ps.reason)
    assert _values_close(ps.lhs, left) and _values_close(ps.rhs, right), text


@settings(max_examples=200, deadline=None, suppress_health_check=[HealthCheck.too_slow, HealthCheck.filter_too_much])
@given(_EXPRS)
def test_own_latex_is_a_fixed_point(expr: sp.Basic) -> None:
    """Rendering our parse and parsing it again gives the same rendering (canonical form)."""
    assume(not expr.has(sp.zoo, sp.nan, sp.oo, -sp.oo, sp.I))
    assume(all(abs(p.exp) <= 50 for p in expr.atoms(sp.Pow) if p.exp.is_Number))
    assume(all(abs(i) < 10**20 for i in expr.atoms(sp.Integer)))
    latex = sp.latex(expr)
    assume(len(latex) <= 150)
    first = parse_step(latex)
    assume(first.kind == "expr")
    second = parse_step(first.latex)
    assert second.kind == "expr", (first.latex, second.reason)
    assert second.latex == first.latex
    assert _values_close(second.lhs, first.lhs)


# --- performance ---------------------------------------------------------------------------
PERF_INPUTS = [
    "2x+3=7", r"2\left(x+3\right)=14", r"\frac{1}{2}x-3\le 5", "x^2-5x+6=0", "(x-2)(x-3)=0",
    r"x=2 \text{ or } x=3", r"x+4=0 \text{ or } x+2=0", "x^2-4=0 or x=1", r"x=\pm 3",
    r"\frac{x+1}{x-1}=\frac{2}{x}", r"\sqrt{x+1}=3", "√(2x+1) ≥ 3", "x² − 4 = 0", "3 x 4 = 12",
    "sin(x)=1", "Therefore the answer is 5", "9^9^9", "(" * 30 + "x" + ")" * 30, "x" * 600,
    r"x = \frac{-4 \pm \sqrt{16-12}}{2}", "2(x+3) - 4(x-1) = 3(2x+5) - 7", "|2x-1| < 5",
    r"\frac{3}{4}x + \frac{1}{6} = \frac{5}{12}x - 2", "0.25x + 1.5 = 3.75", "x^{-2} \\cdot x^{5}",
]


def test_performance_budget() -> None:
    for text in PERF_INPUTS:  # warm caches (sympy's first Poly/roots call is slower)
        parse_step(text)
    worst = 0.0
    t0 = time.perf_counter()
    rounds = 10
    for _ in range(rounds):
        for text in PERF_INPUTS:
            s = time.perf_counter()
            parse_step(text)
            worst = max(worst, time.perf_counter() - s)
    mean = (time.perf_counter() - t0) / (rounds * len(PERF_INPUTS))
    assert worst < 0.5, worst
    assert mean < 0.02, mean


def test_first_call_cold_paths_under_budget() -> None:
    for text in ["x^2+3x-10=0 or x=4", "x^2 = 7 or x = 0", "(x+1)^{100}", "x^{x^{x^{x}}}"]:
        t0 = time.perf_counter()
        parse_step(text)
        assert time.perf_counter() - t0 < 0.5, text
