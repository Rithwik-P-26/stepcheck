"""Hypothesis property tests for check_step, with explicit false-positive / false-negative counts.

* valid: random polynomial / rational expressions rewritten by sympy (expand, factor, collect, horner,
  cancel, apart, together, split fractions) and random equations / inequalities transformed by valid
  moves must never be judged "error" (a false accusation) and should be judged "ok".
* invalid: a +-1 change to one coefficient (or one root / inequality direction) must never be judged "ok".

Counts are collected in STATS and printed by the last test. Set EQUIV_PROPERTY_EXAMPLES to run more
examples (default 150 per property). derandomize=True keeps the counts reproducible.
"""

from __future__ import annotations

import os
from collections import Counter
from fractions import Fraction

import pytest
import sympy as sp
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st

from stepcheck.mathcore.equivalence import check_step, warm_up
from stepcheck.mathcore.types import ParsedStep

x, y = sp.symbols("x y")
N_EXAMPLES = int(os.environ.get("EQUIV_PROPERTY_EXAMPLES", "150"))
SETTINGS = settings(
    max_examples=N_EXAMPLES, deadline=None, derandomize=True,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.filter_too_much, HealthCheck.data_too_large],
)
STATS: dict[str, Counter] = {"valid": Counter(), "invalid": Counter()}
DISTINCT: dict[str, set[tuple[str, str]]] = {"valid": set(), "invalid": set()}  # hypothesis may repeat examples


@pytest.fixture(scope="module", autouse=True)
def _worker_ready() -> None:
    assert warm_up(60.0)


def _expr_step(e: sp.Expr) -> ParsedStep:
    text = sp.sstr(e)
    return ParsedStep(raw=text, normalized=text, kind="expr", lhs=e)


def _cond_step(lhs: sp.Expr, rel: str, rhs: sp.Basic) -> ParsedStep:
    text = f"{sp.sstr(lhs)}{rel}{sp.sstr(rhs)}"
    kind = "eq" if rel == "=" else "ineq"
    return ParsedStep(raw=text, normalized=text, kind=kind, lhs=lhs, rhs=rhs, rel=rel)  # type: ignore[arg-type]


def _record_valid(prev: ParsedStep, nxt: ParsedStep) -> None:
    res = check_step(prev, nxt)
    STATS["valid"]["trials"] += 1
    STATS["valid"][res.status] += 1
    DISTINCT["valid"].add((prev.normalized, nxt.normalized))
    assert res.status != "error", (prev.normalized, nxt.normalized, res)  # false accusation
    assert res.status == "ok", (prev.normalized, nxt.normalized, res)


def _record_invalid(prev: ParsedStep, nxt: ParsedStep) -> None:
    res = check_step(prev, nxt)
    STATS["invalid"]["trials"] += 1
    STATS["invalid"][res.status] += 1
    DISTINCT["invalid"].add((prev.normalized, nxt.normalized))
    assert res.status != "ok", (prev.normalized, nxt.normalized, res)  # missed mistake


# ---- strategies ----------------------------------------------------------------------------------

small = st.integers(-6, 6)
nonzero = small.filter(lambda v: v != 0)


@st.composite
def linear_factor(draw: st.DrawFn, var: sp.Symbol = x) -> sp.Expr:
    return draw(st.integers(1, 3)) * var + draw(small)


@st.composite
def univariate_poly(draw: st.DrawFn) -> sp.Expr:
    if draw(st.booleans()):
        factors = draw(st.lists(linear_factor(), min_size=1, max_size=3))
        extra = draw(st.sampled_from([0, 0, 1, -2, x]))
        return draw(nonzero) * sp.Mul(*factors) + extra
    coeffs = draw(st.lists(small, min_size=2, max_size=5))
    assume(any(coeffs[1:]))
    return sum(c * x**k for k, c in enumerate(coeffs))


@st.composite
def bivariate_poly(draw: st.DrawFn) -> sp.Expr:
    terms = draw(st.lists(st.tuples(small, st.integers(0, 2), st.integers(0, 2)), min_size=2, max_size=5))
    p = sum(c * x**i * y**j for c, i, j in terms)
    if draw(st.booleans()):
        p = p * (draw(st.integers(1, 2)) * x + draw(small) * y + draw(small))
    assume(p.free_symbols)
    return p


@st.composite
def rational_function(draw: st.DrawFn) -> sp.Expr:
    num = draw(univariate_poly())
    den = sp.Mul(*draw(st.lists(linear_factor(), min_size=1, max_size=2)))
    assume(sp.degree(den, x) >= 1)
    return num / den


def _poly_rewrites(p: sp.Expr, gens: tuple[sp.Symbol, ...]) -> list[sp.Expr]:
    out = [sp.expand(p), sp.factor(p), sp.collect(sp.expand(p), gens[0]), sp.factor_terms(sp.expand(p))]
    if len(gens) == 1:
        out.append(sp.horner(sp.expand(p), gens[0]))
    return out


# ---- valid rewrites ------------------------------------------------------------------------------


@SETTINGS
@given(univariate_poly(), st.integers(0, 4))
def test_univariate_polynomial_rewrites_are_equivalent(p: sp.Expr, which: int) -> None:
    rewrites = _poly_rewrites(p, (x,))
    _record_valid(_expr_step(p), _expr_step(rewrites[which % len(rewrites)]))


@SETTINGS
@given(bivariate_poly(), st.integers(0, 3))
def test_bivariate_polynomial_rewrites_are_equivalent(p: sp.Expr, which: int) -> None:
    rewrites = _poly_rewrites(p, (x, y))
    _record_valid(_expr_step(p), _expr_step(rewrites[which % len(rewrites)]))


@SETTINGS
@given(rational_function(), st.integers(0, 4), univariate_poly())
def test_rational_rewrites_are_equivalent(f: sp.Expr, which: int, split: sp.Expr) -> None:
    num, den = sp.fraction(sp.together(f))
    rewrites = [
        sp.cancel(f),
        sp.apart(f, x),
        sp.factor(f),
        sp.together(sp.apart(f, x)),
        sp.Add(sp.expand(num - split) / den, split / den, evaluate=False),  # split into two fractions
    ]
    _record_valid(_expr_step(f), _expr_step(rewrites[which]))


@SETTINGS
@given(nonzero, small, nonzero, small, st.integers(0, 4), nonzero)
def test_linear_equation_moves_are_equivalent(a: int, b: int, c: int, d: int, move: int, k: int) -> None:
    assume(a != c)
    lhs, rhs = a * x + b, c * x + d
    moves = [
        (lhs + k, rhs + k),  # add the same number to both sides
        (k * lhs, k * rhs),  # multiply both sides by a nonzero number
        (rhs, lhs),  # swap sides
        ((a - c) * x, sp.Integer(d - b)),  # move terms across
        (x, sp.Rational(d - b, a - c)),  # solved form
    ]
    new_l, new_r = moves[move]
    _record_valid(_cond_step(lhs, "=", rhs), _cond_step(new_l, "=", new_r))


@SETTINGS
@given(st.integers(-9, 9), st.integers(-9, 9), nonzero, st.integers(0, 2))
def test_quadratic_forms_are_equivalent(r1: int, r2: int, k: int, form: int) -> None:
    prev = _cond_step(k * (x - r1) * (x - r2), "=", sp.Integer(0))
    h, m = Fraction(r1 + r2, 2), Fraction(r1 - r2, 2) ** 2
    forms = [
        _cond_step(sp.expand(k * (x - r1) * (x - r2)), "=", sp.Integer(0)),
        _cond_step(x, "=", sp.FiniteSet(r1, r2)),
        _cond_step((x - sp.Rational(h.numerator, h.denominator)) ** 2, "=", sp.Rational(m.numerator, m.denominator)),
    ]
    _record_valid(prev, forms[form])


@SETTINGS
@given(nonzero, small, small)
def test_linear_inequality_solved_correctly_is_equivalent(a: int, b: int, c: int) -> None:
    bound = sp.Rational(c - b, a)
    rel = ">" if a > 0 else "<"
    _record_valid(_cond_step(a * x + b, ">", sp.Integer(c)), _cond_step(x, rel, bound))


# ---- invalid perturbations -----------------------------------------------------------------------


@SETTINGS
@given(univariate_poly(), st.integers(0, 4), st.sampled_from([-1, 1]), st.integers(0, 4))
def test_univariate_coefficient_perturbation_is_never_ok(p: sp.Expr, k: int, delta: int, which: int) -> None:
    rewrites = _poly_rewrites(p, (x,))
    _record_invalid(_expr_step(rewrites[which % len(rewrites)]), _expr_step(sp.expand(p) + delta * x**k))


@SETTINGS
@given(bivariate_poly(), st.integers(0, 2), st.integers(0, 2), st.sampled_from([-1, 1]))
def test_bivariate_coefficient_perturbation_is_never_ok(p: sp.Expr, i: int, j: int, delta: int) -> None:
    _record_invalid(_expr_step(sp.factor(p)), _expr_step(sp.expand(p) + delta * x**i * y**j))


@SETTINGS
@given(rational_function(), st.integers(0, 3), st.sampled_from([-1, 1]))
def test_rational_numerator_perturbation_is_never_ok(f: sp.Expr, k: int, delta: int) -> None:
    num, den = sp.fraction(sp.together(f))
    _record_invalid(_expr_step(f), _expr_step((sp.expand(num) + delta * x**k) / den))


@SETTINGS
@given(nonzero, small, nonzero, small, st.integers(0, 3), st.sampled_from([-1, 1]))
def test_linear_equation_perturbation_is_never_ok(a: int, b: int, c: int, d: int, which: int, delta: int) -> None:
    assume(a != c)
    coeffs = [a, b, c, d]
    coeffs[which] += delta
    a2, b2, c2, d2 = coeffs
    before = sp.solveset(sp.Eq(a * x + b, c * x + d), x, sp.S.Reals)
    after = sp.solveset(sp.Eq(a2 * x + b2, c2 * x + d2), x, sp.S.Reals)
    assume(before != after)  # ground truth: the perturbation really changed the solutions
    _record_invalid(_cond_step(a * x + b, "=", c * x + d), _cond_step(a2 * x + b2, "=", c2 * x + d2))


@SETTINGS
@given(st.integers(-9, 9), st.integers(-9, 9), nonzero, st.sampled_from([-1, 1]), st.booleans())
def test_quadratic_root_or_constant_perturbation_is_never_ok(r1: int, r2: int, k: int, delta: int, root: bool) -> None:
    prev = _cond_step(sp.expand(k * (x - r1) * (x - r2)), "=", sp.Integer(0))
    if root:
        nxt = _cond_step(x, "=", sp.FiniteSet(r1 + delta, r2))
        assume({r1 + delta, r2} != {r1, r2})
    else:
        nxt = _cond_step(sp.expand(k * (x - r1) * (x - r2)) + delta, "=", sp.Integer(0))
    _record_invalid(prev, nxt)


@SETTINGS
@given(nonzero, small, small)
def test_inequality_direction_slip_is_never_ok(a: int, b: int, c: int) -> None:
    bound = sp.Rational(c - b, a)
    wrong = "<" if a > 0 else ">"
    _record_invalid(_cond_step(a * x + b, ">", sp.Integer(c)), _cond_step(x, wrong, bound))


# ---- report --------------------------------------------------------------------------------------


def test_zz_report_rates(capsys: pytest.CaptureFixture[str]) -> None:
    v, i = STATS["valid"], STATS["invalid"]
    if not v["trials"] or not i["trials"]:
        pytest.skip("property tests did not run in this session")
    with capsys.disabled():
        print(
            f"\n[equivalence properties] valid transformations: {v['trials']} trials "
            f"({len(DISTINCT['valid'])} distinct), false positives (flagged error) {v['error']}, "
            f"unknown {v['unknown']}; perturbed (wrong) steps: {i['trials']} trials "
            f"({len(DISTINCT['invalid'])} distinct), false negatives (judged ok) {i['ok']}, unknown {i['unknown']}"
        )
    assert v["error"] == 0 and i["ok"] == 0
