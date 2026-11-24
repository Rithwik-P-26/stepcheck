"""Shared helpers for the synthetic case generator: LaTeX-ish formatting and the step builder.

All numbers are `fractions.Fraction` so generated arithmetic is exact. Step strings use the
LaTeX-ish format of SPEC section 2 (no `$`, one step per string).
"""

from __future__ import annotations

import random
from fractions import Fraction as Fr
from math import gcd, isqrt

Term = tuple[Fr, str]  # (coefficient, monomial) with monomial like "", "x", "x^2", "y", "xy"

REL_TEX = {"=": "=", "<": "<", ">": ">", "<=": "\\le ", ">=": "\\ge "}
FLIP = {"=": "=", "<": ">", ">": "<", "<=": ">=", ">=": "<="}


def num(q: Fr | int) -> str:
    """Render a rational: 5, -5, \\frac{3}{2}, -\\frac{3}{2}."""
    q = Fr(q)
    if q.denominator == 1:
        return str(q.numerator)
    sign = "-" if q < 0 else ""
    return f"{sign}\\frac{{{abs(q.numerator)}}}{{{q.denominator}}}"




def coef_mono(c: Fr, mono: str, over: bool = False) -> str:
    """Signed term without a leading '+'. `over=True` writes 2/3 x as \\frac{2x}{3}."""
    c = Fr(c)
    if mono == "":
        return num(c)
    if c.denominator != 1 and over:
        sign = "-" if c < 0 else ""
        top = abs(c.numerator)
        top_s = mono if top == 1 else f"{top}{mono}"
        return f"{sign}\\frac{{{top_s}}}{{{c.denominator}}}"
    if c == 1:
        return mono
    if c == -1:
        return "-" + mono
    return num(c) + mono


def join_signed(parts: list[str]) -> str:
    """Join already-signed pieces: ['2x', '-3', '5'] -> '2x-3+5'."""
    out = ""
    for i, p in enumerate(parts):
        if i == 0 or p.startswith("-"):
            out += p
        else:
            out += "+" + p
    return out or "0"


def poly(terms: list[Term], over: bool = False, keep_zero: bool = False) -> str:
    """Render terms in the given (student) order, skipping zero coefficients."""
    parts = [coef_mono(c, m, over) for c, m in terms if keep_zero or c != 0]
    return join_signed(parts)


def combine(terms: list[Term]) -> list[Term]:
    """Combine like terms keeping first-appearance order; drop zeros."""
    order: list[str] = []
    acc: dict[str, Fr] = {}
    for c, m in terms:
        if m not in acc:
            order.append(m)
            acc[m] = Fr(0)
        acc[m] += Fr(c)
    return [(acc[m], m) for m in order if acc[m] != 0]


def neg(terms: list[Term]) -> list[Term]:
    return [(-c, m) for c, m in terms]


def mono_mul(m1: str, m2: str) -> str:
    """Multiply monomials over x only ('' , 'x', 'x^2', 'x^3')."""
    deg = mono_deg(m1) + mono_deg(m2)
    return x_pow(deg)


def mono_deg(m: str) -> int:
    if m == "":
        return 0
    if m == "x":
        return 1
    if m.startswith("x^"):
        return int(m[2:].strip("{}"))
    raise ValueError(m)


def x_pow(d: int) -> str:
    return "" if d == 0 else "x" if d == 1 else f"x^{d}" if d < 10 else f"x^{{{d}}}"


def poly_mul(a: list[Term], b: list[Term]) -> list[Term]:
    """FOIL-order product (uncombined) of two x-polynomials."""
    return [(ca * cb, mono_mul(ma, mb)) for ca, ma in a for cb, mb in b]


def by_degree(terms: list[Term]) -> list[Term]:
    return sorted(combine(terms), key=lambda t: -mono_deg(t[1]))


def sqrt_split(n: int) -> tuple[int, int]:
    """sqrt(n) = k*sqrt(m) with m square-free."""
    k = 1
    for f in range(isqrt(n), 1, -1):
        if n % (f * f) == 0:
            k = f
            break
    return k, n // (k * k)


def nonzero_delta(rng: random.Random) -> int:
    return rng.choice([-2, -1, 1, 1, 2, 10, -10])


def lcm(a: int, b: int) -> int:
    return a * b // gcd(a, b)


class GenFail(Exception):
    """Raised by a template when the requested variant cannot be produced; caller retries."""


class Builder:
    """Collects steps and decides where the single injected mistake goes.

    Templates call `want(err_type)` at every point where that mistake could happen. In counting
    mode (target None) it only counts opportunities; in injection mode it returns True exactly at
    opportunity number `target`, and the template then adds a wrong step with `add(..., err=True)`
    and keeps solving *validly from the wrong line* (error propagation).
    """

    def __init__(self, rng: random.Random, err: str | None, target: int | None) -> None:
        self.rng = rng
        self.err = err
        self.target = target
        self.count = 0
        self.steps: list[str] = []
        self.err_index: int | None = None
        self.injected = False

    def want(self, etype: str) -> bool:
        if self.err != etype or self.injected:
            return False
        hit = self.target is not None and self.count == self.target
        self.count += 1
        if hit:
            self.injected = True
        return hit

    def add(self, s: str, err: bool = False) -> None:
        if err:
            self.err_index = len(self.steps)
        elif self.steps and self.steps[-1] == s:
            return
        self.steps.append(s)

    def chance(self, p: float) -> bool:
        return self.rng.random() < p
