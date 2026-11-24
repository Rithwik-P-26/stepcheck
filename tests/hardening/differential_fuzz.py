"""Differential fuzzing of parse_step + check_step against an independent numeric oracle.

Random expressions, equations and inequalities are built as sympy objects, rewritten (valid moves) or
perturbed (one changed coefficient, root or sign), rendered as text in three styles (sympy ASCII, sympy
LaTeX, student shorthand like ``3(x+1)^2``) and fed to the product's parser and checker. The ground
truth never uses the product's code: expressions are compared by mpmath evaluation (40 digits) at many
random points; equations / inequalities by brute force (each line's truth value at every real root of
either line, points just beside each root, and random points).

Verdicts that count as wrong:
  * ``error`` on an equivalent pair (a false accusation: the worst failure),
  * ``ok`` on a pair that is not equivalent (a missed mistake).
``unknown`` is always allowed (it is an abstention).

Run the big version by hand:  uv run python tests/hardening/differential_fuzz.py --trials 6000
The pytest module ``test_hardening_fuzz.py`` runs a small fixed-seed slice.
"""

from __future__ import annotations

import argparse
import random
import re
import sys
import time
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction

import mpmath
import sympy as sp

X, Y = sp.symbols("x y")
_MP = mpmath.mp  # the oracle runs inside mpmath.workdps(40) (see run()); global precision is never changed
REL_FLIP = {"<": ">", ">": "<", "<=": ">=", ">=": "<="}


@dataclass
class Case:
    kind: str  # expr | eq | ineq
    truth: str  # equiv | different
    prev: str
    nxt: str
    how: str  # which rewrite / perturbation produced it


# ---- random objects ---------------------------------------------------------------------------


def _q(rng: random.Random, lo: int = -6, hi: int = 6, frac: float = 0.2) -> sp.Rational:
    n = rng.randint(lo, hi)
    if rng.random() < frac:
        return sp.Rational(n, rng.choice([2, 3, 4, 5]))
    return sp.Integer(n)


def _nz(rng: random.Random, lo: int = -6, hi: int = 6) -> sp.Integer:
    while True:
        n = rng.randint(lo, hi)
        if n:
            return sp.Integer(n)


def _linear(rng: random.Random, v: sp.Symbol = X) -> sp.Expr:
    return _nz(rng, -4, 4) * v + _q(rng, frac=0.0)


def rand_expr(rng: random.Random) -> sp.Expr:
    """A random school-algebra expression in x (sometimes x and y), kept unevaluated-friendly."""
    pick = rng.randrange(8)
    if pick == 0:  # polynomial
        return sum((_q(rng) * X**k for k in range(rng.randint(1, 4))), _nz(rng) * X ** rng.randint(1, 3))
    if pick == 1:  # product of linear factors
        return _nz(rng, -3, 3) * sp.Mul(*[_linear(rng) for _ in range(rng.randint(2, 3))], evaluate=False)
    if pick == 2:  # rational function
        return sp.Mul(*[_linear(rng) for _ in range(rng.randint(1, 2))]) / sp.Mul(
            *[_linear(rng) for _ in range(rng.randint(1, 2))])
    if pick == 3:  # sum of fractions
        return _nz(rng) / _linear(rng) + _nz(rng) / _linear(rng)
    if pick == 4:  # binomial power
        return (_linear(rng)) ** rng.randint(2, 4)
    if pick == 5:  # two variables
        return (_nz(rng, -3, 3) * X + _nz(rng, -3, 3) * Y) * (_linear(rng, X) + _nz(rng, -3, 3) * Y)
    if pick == 6:  # exponent rules
        a, b = rng.randint(1, 5), rng.randint(1, 5)
        return _nz(rng, 1, 5) * X**a * (_nz(rng, 1, 4) * X**b) ** rng.randint(1, 3) / X ** rng.randint(1, 4)
    k = rng.choice([2, 3, 5, 6, 7])  # radicals with numbers
    return _nz(rng, 1, 5) * sp.sqrt(k * rng.choice([1, 4, 9, 16])) + _q(rng) * sp.sqrt(k) + _linear(rng)


def _rewrites(e: sp.Expr) -> list[tuple[str, sp.Expr]]:
    out = [("expand", sp.expand(e)), ("factor", sp.factor(e)), ("cancel", sp.cancel(e)),
           ("together", sp.together(e))]
    if e.free_symbols == {X} and e.is_rational_function(X):
        try:
            out.append(("apart", sp.apart(e, X)))
        except Exception:  # noqa: BLE001
            pass
    return out


def perturb(e: sp.Expr, rng: random.Random) -> sp.Expr | None:
    """Change one integer in the tree (a coefficient, constant or exponent) by a small amount."""
    ints = [s for s in sp.preorder_traversal(e) if s.is_Integer and s not in (sp.S.One, sp.S.NegativeOne)]
    ints += [s for s in sp.preorder_traversal(e) if s.is_Integer]
    if not ints:
        return None
    target = rng.choice(ints)
    delta = rng.choice([-2, -1, 1, 2])
    return e.xreplace({target: target + delta})


# ---- rendering --------------------------------------------------------------------------------


def render(e: sp.Basic, style: str) -> str:
    if style == "latex":
        return sp.latex(e)
    s = sp.sstr(e).replace("Abs(", "abs(")
    if style == "student":
        s = s.replace("**", "^")
        s = re.sub(r"(\d)\*([a-z(])", r"\1\2", s)
        s = re.sub(r"([a-z)])\*([a-z(])", r"\1\2", s)
        s = s.replace("sqrt", "√").replace(" ", "")
        s = re.sub(r"√\((\d+)\)", r"√\1", s)
    return s


def render_rel(lhs: sp.Expr, rel: str, rhs: sp.Expr, style: str) -> str:
    tex = {"<=": " \\le ", ">=": " \\ge ", "<": " < ", ">": " > ", "=": " = "}
    sep = tex[rel] if style == "latex" else f" {rel} "
    return render(lhs, style) + sep + render(rhs, style)


# ---- independent oracle -----------------------------------------------------------------------


def _mp_eval(e: sp.Expr, env: dict[sp.Symbol, Fraction]):
    f = sp.lambdify(sorted(e.free_symbols, key=str), e, modules="mpmath")
    args = [_MP.mpf(env[s].numerator) / env[s].denominator for s in sorted(e.free_symbols, key=str)]
    try:
        with mpmath.workdps(40):
            v = f(*args)
    except (ZeroDivisionError, ValueError, TypeError, OverflowError):
        return None
    if isinstance(v, mpmath.mpc):
        if abs(v.imag) > mpmath.mpf("1e-30") * max(1, abs(v.real)):
            return None
        v = v.real
    if not mpmath.isfinite(v):
        return None
    return v


def _points(rng: random.Random, n: int, syms: list[sp.Symbol]) -> list[dict]:
    return [{s: Fraction(rng.randint(-200, 200), rng.randint(1, 17)) for s in syms} for _ in range(n)]


def expr_truth(a: sp.Expr, b: sp.Expr, rng: random.Random) -> str | None:
    syms = sorted(a.free_symbols | b.free_symbols, key=str) or []
    same = diff = 0
    for env in _points(rng, 40, syms) if syms else [{}]:
        va, vb = _mp_eval(a, env) if a.free_symbols else _const(a), _mp_eval(b, env) if b.free_symbols else _const(b)
        if va is None or vb is None:
            continue
        scale = max(1, abs(va), abs(vb))
        if abs(va - vb) <= mpmath.mpf("1e-25") * scale:
            same += 1
        elif abs(va - vb) >= mpmath.mpf("1e-8") * scale:
            diff += 1
    if diff:
        return "different"
    return "equiv" if same >= (8 if syms else 1) else None


def _const(e: sp.Expr):
    try:
        with mpmath.workdps(40):
            v = mpmath.mpf(sp.N(e, 45)) if e.is_real else None
    except (TypeError, ValueError):
        return None
    return v


def _holds(lhs: sp.Expr, rel: str, rhs: sp.Expr, xv) -> bool | None:
    fl = sp.lambdify([X], lhs, modules="mpmath")
    fr = sp.lambdify([X], rhs, modules="mpmath")
    try:
        with mpmath.workdps(40):
            a, b = _MP.mpf(fl(xv)), _MP.mpf(fr(xv))
    except (ZeroDivisionError, ValueError, TypeError, OverflowError):
        return False  # undefined: the line is not true there
    d = a - b
    tol = mpmath.mpf("1e-25") * max(1, abs(a), abs(b))
    if rel == "=":
        return abs(d) <= tol
    if abs(d) <= tol:
        return rel in ("<=", ">=")
    return (d < 0) if rel in ("<", "<=") else (d > 0)


def _real_roots(poly: sp.Poly) -> list:
    """Exact real roots (sympy's own root isolation, not the product's code) as 40-digit numbers."""
    return [_MP.mpf(str(sp.N(r, 45))) for r in poly.real_roots()]


def cond_truth(c1: tuple, c2: tuple, rng: random.Random) -> str:
    """Brute force over real roots of both lines, points beside them, and random points (one variable)."""
    cands: list = []
    for lhs, _rel, rhs in (c1, c2):
        num, den = sp.fraction(sp.together(lhs - rhs))
        for p in (num, den):
            try:
                poly = sp.Poly(p, X)
            except sp.PolynomialError:
                continue
            if poly.degree() >= 1:
                cands += _real_roots(poly)
    pts = []
    for r in cands:
        pts += [r, r - mpmath.mpf("1e-6"), r + mpmath.mpf("1e-6")]
    pts += [_MP.mpf(rng.randint(-300, 300)) / rng.randint(1, 9) for _ in range(30)]
    for xv in pts:
        h1, h2 = _holds(*c1, xv), _holds(*c2, xv)
        if h1 != h2:
            return "different"
    return "equiv"


# ---- case generators --------------------------------------------------------------------------


def gen_expr_case(rng: random.Random) -> Case | None:
    e = rand_expr(rng)
    name, target = rng.choice(_rewrites(e))
    how = f"expr:{name}"
    if rng.random() < 0.5:
        p = perturb(target, rng)
        if p is None:
            return None
        target, how = p, how + "+perturb"
    truth = expr_truth(e, target, rng)
    if truth is None:
        return None
    return Case("expr", truth, render(e, rng.choice(["latex", "sstr", "student"])),
                render(target, rng.choice(["latex", "sstr", "student"])), how)


def _equation(rng: random.Random) -> tuple[sp.Expr, sp.Expr, list]:
    roots = [_q(rng, -5, 5, 0.25) for _ in range(rng.randint(1, 2))]
    p = _nz(rng, -3, 3) * sp.Mul(*[X - r for r in roots])
    if rng.random() < 0.25:  # irrational roots
        p = _nz(rng, 1, 3) * (X**2 - rng.choice([2, 3, 5, 7]))
        roots = []
    t = sum((_q(rng) * X**k for k in range(rng.randint(0, 2))), sp.Integer(0))
    return sp.expand(p + t), t, roots


def gen_eq_case(rng: random.Random) -> Case | None:
    lhs, rhs, roots = _equation(rng)
    moves = ["move", "scale", "swap", "expand_factor", "zero_form", "divide"]
    if roots and len(set(roots)) == len(roots):
        moves.append("solutions")
    move = rng.choice(moves)
    style = rng.choice(["latex", "sstr", "student"])
    if move == "move":
        t = _q(rng) * X ** rng.randint(0, 2)
        l2, r2 = sp.expand(lhs - t), sp.expand(rhs - t)
    elif move == "scale":
        k = rng.choice([2, 3, -1, -2, sp.Rational(1, 2), sp.Rational(-1, 3)])
        l2, r2 = sp.expand(k * lhs), sp.expand(k * rhs)
    elif move == "swap":
        l2, r2 = rhs, lhs
    elif move == "expand_factor":
        l2, r2 = sp.factor(lhs - rhs), sp.Integer(0)
    elif move == "zero_form":
        l2, r2 = sp.expand(lhs - rhs), sp.Integer(0)
    elif move == "divide":
        lead = sp.Poly(lhs - rhs, X).LC()
        l2, r2 = sp.expand((lhs - rhs) / lead), sp.Integer(0)
    else:
        sols = sorted(set(roots))
        if rng.random() < 0.5:  # a wrong answer list: one root changed
            i = rng.randrange(len(sols))
            sols[i] = sols[i] + rng.choice([-1, 1, 2])
            move += "+perturb"
        if len(set(sols)) != len(sols):
            return None
        joiner = " \\text{ or } " if style == "latex" else " or "
        nxt = joiner.join(f"x = {render(s, style)}" for s in sols)
        truth = _list_truth(lhs, rhs, sols)
        return Case("eq", truth, render_rel(lhs, "=", rhs, style), nxt, f"eq:{move}")
    how = f"eq:{move}"
    if rng.random() < 0.45:  # perturb one side only
        side = rng.randrange(2)
        p = perturb(l2 if side == 0 else r2, rng)
        if p is None:
            return None
        l2, r2 = (p, r2) if side == 0 else (l2, p)
        how += "+perturb"
    truth = cond_truth((lhs, "=", rhs), (l2, "=", r2), rng)
    return Case("eq", truth, render_rel(lhs, "=", rhs, style),
                render_rel(l2, "=", r2, rng.choice(["latex", "sstr", "student"])), how)


def _list_truth(lhs: sp.Expr, rhs: sp.Expr, sols: list) -> str:
    """Answer list vs equation: equivalent iff the list is exactly the real solution set."""
    pts = [_MP.mpf(s.p) / s.q for s in sols]
    for xv in pts:
        if not _holds(lhs, "=", rhs, xv):
            return "different"
    num, _ = sp.fraction(sp.together(lhs - rhs))
    for r in _real_roots(sp.Poly(num, X)):
        if not any(abs(r - p) < 1e-25 for p in pts):
            return "different"
    return "equiv"


def gen_ineq_case(rng: random.Random) -> Case | None:
    rel = rng.choice(["<", "<=", ">", ">="])
    if rng.random() < 0.7:
        lhs, rhs = _linear(rng) + _q(rng) * X, _q(rng) + _q(rng, frac=0) * X
    else:
        lhs, rhs = sp.expand(_linear(rng) * _linear(rng)), _q(rng)
    if sp.expand(lhs - rhs).free_symbols == set():
        return None
    move = rng.choice(["move", "scale_pos", "scale_neg", "swap", "expand"])
    r2 = rel
    if move == "move":
        t = _q(rng) * X ** rng.randint(0, 1)
        l2, rr2 = sp.expand(lhs - t), sp.expand(rhs - t)
    elif move == "scale_pos":
        k = rng.choice([2, 3, sp.Rational(1, 2)])
        l2, rr2 = sp.expand(k * lhs), sp.expand(k * rhs)
    elif move == "scale_neg":
        k = rng.choice([-1, -2, sp.Rational(-1, 3)])
        l2, rr2, r2 = sp.expand(k * lhs), sp.expand(k * rhs), REL_FLIP[rel]
    elif move == "swap":
        l2, rr2, r2 = rhs, lhs, REL_FLIP[rel]
    else:
        l2, rr2 = sp.expand(lhs - rhs), sp.Integer(0)
    how = f"ineq:{move}"
    roll = rng.random()
    if roll < 0.2:  # the classic slip: direction not flipped / flipped wrongly
        r2 = REL_FLIP[r2]
        how += "+flip"
    elif roll < 0.45:
        p = perturb(l2, rng)
        if p is None:
            return None
        l2, how = p, how + "+perturb"
    truth = cond_truth((lhs, rel, rhs), (l2, r2, rr2), rng)
    style = rng.choice(["latex", "sstr", "student"])
    return Case("ineq", truth, render_rel(lhs, rel, rhs, style),
                render_rel(l2, r2, rr2, rng.choice(["latex", "sstr", "student"])), how)


GENERATORS = {"expr": gen_expr_case, "eq": gen_eq_case, "ineq": gen_ineq_case}


def run(trials: int, seed: int, verbose: bool = False) -> dict:
    """Generate `trials` cases per kind, check each, return counts and the wrong verdicts."""
    from stepcheck.mathcore import equivalence
    from stepcheck.mathcore.parse import parse_step

    equivalence.warm_up()
    rng = random.Random(seed)
    counts: Counter = Counter()
    wrong: list[tuple[Case, str, str]] = []
    gains = 0
    t0 = time.monotonic()
    for kind, gen in GENERATORS.items():
        made = 0
        while made < trials:
            try:
                with mpmath.workdps(40):  # 40-digit oracle; restored before the product's code runs
                    case = gen(rng)
            except (sp.PolynomialError, ZeroDivisionError, ValueError, TypeError):
                case = None
            if case is None:
                continue
            made += 1
            pa, pb = parse_step(case.prev), parse_step(case.nxt)
            if pa.kind == "unsupported" or pb.kind == "unsupported":
                counts[(kind, case.truth, "unparsed")] += 1
                continue
            res = equivalence.check_step(pa, pb)
            counts[(kind, case.truth, res.status)] += 1
            bad = (case.truth == "equiv" and res.status == "error") or (
                case.truth == "different" and res.status == "ok" and res.relation != "gains_solutions")
            gains += case.truth == "different" and res.status == "ok" and res.relation == "gains_solutions"
            if bad:
                wrong.append((case, res.status, res.detail))
                if verbose:
                    print(f"WRONG {case.truth:9} -> {res.status:7} {case.how:24} {case.prev!r} -> {case.nxt!r}: "
                          f"{res.detail}", flush=True)
    return {"counts": counts, "wrong": wrong, "gains": gains, "seconds": time.monotonic() - t0}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--trials", type=int, default=2000, help="cases per kind (expr, eq, ineq)")
    ap.add_argument("--seed", type=int, default=20261122)
    args = ap.parse_args(argv)
    out = run(args.trials, args.seed, verbose=True)
    c = out["counts"]
    print(f"\n{sum(c.values())} cases in {out['seconds']:.0f} s (seed {args.seed})")
    for kind in GENERATORS:
        for truth in ("equiv", "different"):
            row = {s: c[(kind, truth, s)] for s in ("ok", "error", "unknown", "unparsed") if c[(kind, truth, s)]}
            print(f"  {kind:5} {truth:9} {row}")
    fa = sum(c[(k, "equiv", "error")] for k in GENERATORS)
    eq_n = sum(c[(k, "equiv", s)] for k in GENERATORS for s in ("ok", "error", "unknown"))
    print(f"false accusations: {fa} / {eq_n} equivalent pairs checked")
    print(f"missed mistakes (ok on a non-equivalent pair): {len(out['wrong']) - fa}")
    print(f"non-equivalent pairs accepted only with the 'may add solutions' warning: {out['gains']}")
    return 1 if out["wrong"] else 0


if __name__ == "__main__":
    sys.path[:0] = ["src", "."]
    raise SystemExit(main())
