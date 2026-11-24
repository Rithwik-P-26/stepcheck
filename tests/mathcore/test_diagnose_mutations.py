"""Programmatic mutation benchmark for diagnose(): random correct steps x one injected slip per error type.

Caveat (stated in the devlog too): this generator was written by the same author as diagnose.py, so its accuracy is an
optimistic upper bound. The independent check is the eval set's own error injector (evals/, not read here).

Run with ``-s`` to see the per-type accuracy table.
"""

from __future__ import annotations

import random
import re
import time
from collections import Counter, defaultdict
from typing import Callable

import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

from stepcheck.mathcore.diagnose import diagnose
from stepcheck.mathcore.types import EquivalenceResult, ParsedStep

_T = standard_transformations + (implicit_multiplication_application, convert_xor)
_TEX = {"=": "=", "<": "<", "<=": r"\le", ">": ">", ">=": r"\ge"}
ERR = EquivalenceResult(status="error", relation="different", method="symbolic", detail="Different values")
N_PER_FAMILY = 12
SEED = 20261122


def step(text: str) -> ParsedStep:
    """Minimal ParsedStep builder (same conventions as test_diagnose.step; kept local so files run alone)."""
    norm = text.replace("^", "**")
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


def _is_wrong(prev: ParsedStep, nxt: ParsedStep) -> bool:
    """Independent sympy check that the injected step really is not equivalent (drops degenerate draws)."""
    x = sp.Symbol("x")
    if prev.kind == "expr":
        return sp.simplify(prev.lhs - nxt.lhs) != 0
    if prev.kind == "eq":
        sol = lambda s: sp.solveset(sp.Eq(s.lhs, s.rhs), x, sp.S.Reals)  # noqa: E731
        return sol(prev) != sol(nxt)
    rel = {"<": sp.Lt, "<=": sp.Le, ">": sp.Gt, ">=": sp.Ge}
    sol = lambda s: sp.solve_univariate_inequality(rel[s.rel](s.lhs, s.rhs), x, relational=False)  # noqa: E731
    return sol(prev) != sol(nxt)


Gen = Callable[[random.Random], tuple[str, str]]


def _n(r: random.Random, lo: int = 2, hi: int = 9) -> int:
    return r.randint(lo, hi)


def _slip(r: random.Random) -> int:
    return r.choice([-2, -1, 1, 2])


FAMILIES: dict[str, list[Gen]] = {
    "sign_error": [
        lambda r: (lambda a, b, c: (f"{a}x+{b}={c}", f"{a}x={c}+{b}"))(_n(r), _n(r), _n(r, 10, 30)),
        lambda r: (lambda k, b: (f"{k}-(x+{b})", f"{k}-x+{b}"))(_n(r, 5, 20), _n(r)),
        lambda r: (lambda a, b: (f"-{a}(x-{b})", f"-{a}x-{a * b}"))(_n(r), _n(r)),
        lambda r: (lambda a, b, c: (f"{a}x^2+{b}x-{c}", f"{a}x^2-{b}x-{c}"))(_n(r), _n(r), _n(r)),
    ],
    "distribution_error": [
        lambda r: (lambda a, b, c: (f"{a}(x+{b})+{c}x", f"{a}x+{b}+{c}x"))(_n(r), _n(r), _n(r)),
        lambda r: (lambda a, b, c: (f"{a}(x+{b})={c}", f"{a}x+{b}={c}"))(_n(r), _n(r), _n(r, 10, 40)),
        lambda r: (lambda b: (f"(x+{b})^2", f"x^2+{b * b}"))(_n(r)),
        lambda r: (lambda a, b, k: (f"{a}x+{b}={a * k}", f"x+{b}={k}"))(_n(r), _n(r), _n(r)),
    ],
    "arithmetic_error": [
        lambda r: (lambda a, b, c, d: (f"{a}x+{b}={c}", f"{a}x={c - b + d}"))(_n(r), _n(r), _n(r, 12, 30), _slip(r)),
        lambda r: (lambda a, k, d: (f"{a}x={a * k}", f"x={k + d}"))(_n(r, 3, 9), _n(r, 3, 9), _slip(r)),
        lambda r: (lambda p, q, d: (f"{p}+{q}", f"{p + q + d}"))(_n(r, 5, 50), _n(r, 5, 50), _slip(r)),
        lambda r: (lambda a, b, c, d: (f"{a}x-{b}={c}", f"{a}x={b + c + d}"))(_n(r), _n(r), _n(r, 5, 20), _slip(r)),
    ],
    "dropped_term": [
        lambda r: (lambda a, b, c, d: (f"{a}x^2+{b}x+{c}+{d}x", f"{a}x^2+{b + d}x"))(_n(r), _n(r), _n(r), _n(r)),
        lambda r: (lambda a, b, c: (f"{a}(x+{b})+{c}", f"{a}x+{a * b}"))(_n(r), _n(r), _n(r)),
        lambda r: (lambda b, c: (f"x^2+{b}x+{c}=0", f"x^2+{c}=0"))(_n(r), _n(r)),
    ],
    "combine_like_terms": [
        lambda r: (lambda a, b, d: (f"{a}x+{b}x", f"{a + b + d}x"))(_n(r), _n(r), _slip(r)),
        lambda r: (lambda a, b: (f"{a}x+{b}", f"{a + b}x"))(_n(r), _n(r)),
        lambda r: (lambda a, b: (f"{a}x+{b}x", f"{a * b}x"))(_n(r), _n(r)),
        lambda r: (lambda a, b: (f"{a}x+{b}x", f"{a + b}x^2"))(_n(r), _n(r)),
    ],
    "exponent_rule": [
        lambda r: (lambda a, b: (f"x^{a}*x^{b}", f"x^{a * b}"))(_n(r, 2, 6), _n(r, 3, 6)),
        lambda r: (lambda a, b: (f"(x^{a})^{b}", f"x^{a + b}"))(_n(r, 2, 6), _n(r, 3, 6)),
        lambda r: (lambda c, n: (f"({c}x)^{n}", f"{c}x^{n}"))(_n(r, 2, 5), _n(r, 2, 4)),
        lambda r: (lambda b, k: (f"x^{b * k}/x^{b}", f"x^{k}"))(_n(r, 2, 4), _n(r, 3, 6)),
    ],
    "fraction_error": [
        lambda r: (lambda a, b: (f"x/{a}+x/{b}", f"2x/{a + b}"))(_n(r, 2, 5), _n(r, 6, 9)),
        lambda r: (lambda p, a, q, b: (f"{p}/{a}+{q}/{b}", f"{p + q}/{a + b}"))(1, _n(r, 2, 5), _n(r, 1, 4), _n(r, 6, 9)),
        lambda r: (lambda a, k: (f"(x+{a * k})/{a}", f"x+{k}"))(_n(r, 2, 6), _n(r)),
        lambda r: (lambda c, p, q: (f"{c}/({p}/{q})", f"{c * p}/{q}"))(_n(r), _n(r, 2, 5), _n(r, 6, 9)),
    ],
    "one_side_only": [
        lambda r: (lambda a, b, c: (f"{a}x+{b}={c}", f"{a}x={c}"))(_n(r), _n(r), _n(r, 10, 30)),
        lambda r: (lambda a, c: (f"{a}x={c}", f"x={c}"))(_n(r), _n(r, 10, 30)),
        lambda r: (lambda b, c: (f"x+{b}={c}", f"x+{b}={c - b}"))(_n(r), _n(r, 10, 30)),
        lambda r: (lambda a, b, c: (f"{a + b}x={b}x+{c}", f"{a + b}x-{b}x={b}x+{c}"))(_n(r), _n(r), _n(r)),
    ],
    "factoring_error": [
        lambda r: (lambda p, q: (f"x^2+{p + q}x+{p * q}=0", f"(x+{p})(x-{q})=0"))(_n(r, 1, 6), _n(r, 1, 6)),
        lambda r: (lambda p, q: (f"x^2+{p + q}x+{p * q}", f"(x+{p})(x+{q + 1})"))(_n(r, 1, 6), _n(r, 1, 6)),
        lambda r: (lambda k, a, b: (f"{k * a}x+{k * b}", f"{k}({a}x+{k * b})"))(_n(r, 2, 5), _n(r, 1, 5), _n(r, 1, 7)),
        lambda r: (lambda a: (f"x^2-{a * a}", f"(x-{a})^2"))(_n(r)),
    ],
    "root_error": [
        lambda r: (lambda a: (f"x^2={a * a}", f"x={a}"))(_n(r)),
        lambda r: (lambda a: (f"sqrt(x^2+{a * a})", f"x+{a}"))(_n(r)),
        lambda r: (lambda a, b: (f"(x+{b})^2={a * a}", f"x+{b}={a}"))(_n(r), _n(r)),
        lambda r: (lambda s, q: (f"sqrt({s * s * q})", f"{s * s}sqrt({q})"))(_n(r, 2, 5), r.choice([2, 3, 5, 6, 7])),
    ],
    "inequality_direction": [
        lambda r: (lambda a, k: (f"-{a}x<{a * k}", f"x<-{k}"))(_n(r), _n(r)),
        lambda r: (lambda a, k, b: (f"-{a}x+{b}>={b + a * k}", f"x>=-{k}"))(_n(r), _n(r), _n(r)),
        lambda r: (lambda a, c: (f"-x/{a}>{c}", f"x>-{a * c}"))(_n(r), _n(r)),
    ],
}


def run_benchmark() -> tuple[dict[str, Counter], list[float], list[tuple[str, str, str, str]]]:
    r = random.Random(SEED)
    results: dict[str, Counter] = defaultdict(Counter)
    times: list[float] = []
    misses: list[tuple[str, str, str, str]] = []
    for etype, gens in FAMILIES.items():
        for gen in gens:
            made = 0
            for _ in range(N_PER_FAMILY * 3):
                if made == N_PER_FAMILY:
                    break
                prev_t, nxt_t = gen(r)
                prev, nxt = step(prev_t), step(nxt_t)
                if not _is_wrong(prev, nxt):
                    continue
                made += 1
                t0 = time.perf_counter()
                d = diagnose(prev, nxt, ERR)
                times.append(time.perf_counter() - t0)
                results[etype][d.error_type == etype] += 1
                if d.error_type != etype:
                    misses.append((etype, prev_t, nxt_t, d.error_type))
    return results, times, misses


def test_mutation_benchmark_accuracy() -> None:
    results, times, misses = run_benchmark()
    total = sum(sum(c.values()) for c in results.values())
    correct = sum(c[True] for c in results.values())
    lines = ["", f"{'error type':<22}{'n':>5}{'correct':>9}{'accuracy':>10}"]
    for etype, c in results.items():
        n = sum(c.values())
        lines.append(f"{etype:<22}{n:>5}{c[True]:>9}{c[True] / n:>10.1%}")
    lines.append(f"{'overall':<22}{total:>5}{correct:>9}{correct / total:>10.1%}")
    times.sort()
    lines.append(f"latency ms: median {1000 * times[len(times) // 2]:.0f}, p95 {1000 * times[int(len(times) * .95)]:.0f}, "
                 f"max {1000 * times[-1]:.0f}")
    lines += [f"  miss: [{e}] {p} -> {n}  got {g}" for e, p, n, g in misses[:25]]
    print("\n".join(lines))
    assert total >= 400
    assert correct / total >= 0.9
    for etype, c in results.items():
        assert c[True] / sum(c.values()) >= 0.75, etype
    assert times[-1] < 1.0


# Two slips in one step: there is no single right label, so we want mostly "other" and low confidence.
DOUBLE_SLIPS: list[Gen] = [
    lambda r: (lambda a, b, c: (f"{a}(x+{b})={c}", f"-{a}x+{b}={c}"))(_n(r), _n(r), _n(r, 10, 30)),
    lambda r: (lambda a, b, c: (f"{a}x+{b}={c}", f"x={c}+{b}+1"))(_n(r), _n(r), _n(r, 10, 30)),
    lambda r: (lambda a, b, c: (f"{a}(x+{b})+{c}x", f"{a + c + 1}x+{b}"))(_n(r), _n(r), _n(r)),
    lambda r: (lambda a, b, c: (f"x^{a}*x^{b}", f"{c}x^{a * b}"))(_n(r, 2, 5), _n(r, 3, 5), _n(r)),
    lambda r: (lambda a, b, c: (f"{a}x-{b}={c}", f"x={c}-{b}"))(_n(r), _n(r), _n(r, 10, 30)),
    lambda r: (lambda a, c: (f"-{a}x<{c}", f"x<{c}"))(_n(r), _n(r, 10, 30)),
    lambda r: (lambda a, b, c: (f"{a}x+{b}x+{c}", f"{a * b}x^2"))(_n(r), _n(r), _n(r)),
]


def test_double_slips_are_not_overclaimed() -> None:
    r = random.Random(SEED + 1)
    labels: Counter = Counter()
    confs: list[float] = []
    for gen in DOUBLE_SLIPS:
        for _ in range(N_PER_FAMILY):
            prev_t, nxt_t = gen(r)
            prev, nxt = step(prev_t), step(nxt_t)
            if not _is_wrong(prev, nxt):
                continue
            d = diagnose(prev, nxt, ERR)
            labels[d.error_type] += 1
            confs.append(d.confidence)
    share_other = labels["other"] / sum(labels.values())
    print(f"\ndouble slips: n={sum(labels.values())} labels={dict(labels)} share_other={share_other:.1%} "
          f"mean_conf={sum(confs) / len(confs):.2f}")
    assert share_other >= 0.6
    assert sum(confs) / len(confs) < 0.45
