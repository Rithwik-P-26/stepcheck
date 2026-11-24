"""Quadratic equations: by factoring (zero-product) and by the quadratic formula."""

from __future__ import annotations

from fractions import Fraction as Fr
from math import gcd, isqrt

from evals.gen.algebra import P, fac_tex, pmul
from evals.gen.core import Builder, GenFail, num, poly, sqrt_split

OR = " \\text{ or } "


def _nz(b: Builder, lo: int, hi: int) -> int:
    v = 0
    while v == 0:
        v = b.rng.randint(lo, hi)
    return v


def roots_line(roots: list[Fr]) -> str:
    return OR.join(f"x={num(v)}" for v in roots)


def _solve_factors(b: Builder, factors: list[tuple[int, int]], allow_middle: bool = True) -> None:
    """Factors (p, q) meaning p x + q = 0: zero-product lines, then the roots.

    Slips: sign_error (one root's sign), root_error (a root is lost)."""
    if allow_middle and b.rng.random() < 0.7:
        b.add(OR.join(f"{poly(P(p, q))}=0" for p, q in factors))
    roots = [Fr(-q, p) for p, q in factors]
    if b.want("sign_error"):
        i = b.rng.randrange(len(roots))
        if roots[i] == 0 or -roots[i] in roots:
            raise GenFail("sign slip invisible")
        roots[i] = -roots[i]
        b.add(roots_line(roots), err=True)
        return
    if len(roots) == 2 and b.want("root_error"):
        b.add(roots_line([roots[b.rng.randrange(2)]]), err=True)
        return
    b.add(roots_line(roots))


def by_factoring(b: Builder, d: int) -> None:
    r = b.rng
    if d == 1:
        r1, r2 = r.sample([v for v in range(-9, 10) if v != 0], 2)
        b.add(f"{poly(pmul(P(1, -r1), P(1, -r2)))}=0")
        _factor_and_solve(b, 1, [(1, -r1), (1, -r2)])
        return
    if d == 2:
        kind = r.choice(["move", "gcf", "dos"])
        if kind == "move":
            r1, r2 = r.sample([v for v in range(-8, 9) if v != 0], 2)
            full = pmul(P(1, -r1), P(1, -r2))
            const = full[-1][0]
            if len(full) < 3:
                raise GenFail("no middle")
            b.add(f"{poly(full[:-1])}={num(-const)}")
            b.add(f"{poly(full)}=0")
            _factor_and_solve(b, 1, [(1, -r1), (1, -r2)])
        elif kind == "gcf":
            k = _nz(b, -9, 9)
            b.add(f"x^2={poly(P(k, 0))}")
            if b.want("root_error"):
                b.add(f"\\frac{{x^2}}{{x}}=\\frac{{{poly(P(k, 0))}}}{{x}}", err=True)
                b.add(f"x={k}")
                return
            b.add(f"{poly(P(1, -k, 0))}=0")
            b.add(f"x({poly(P(1, -k))})=0")
            b.add(f"x=0{OR}{poly(P(1, -k))}=0")
            b.add(f"x=0{OR}x={k}")
        else:
            rr = r.randint(2, 12)
            b.add(f"x^2-{rr * rr}=0")
            if r.random() < 0.5:
                b.add(f"x^2={rr * rr}")
                if b.want("root_error"):
                    b.add(f"x={rr}", err=True)
                    return
                b.add(f"x=\\pm {rr}" if r.random() < 0.5 else roots_line([Fr(rr), Fr(-rr)]))
            else:
                _factor_and_solve(b, 1, [(1, -rr), (1, rr)])
        return
    if r.random() < 0.5:
        k = r.randint(2, 5)
        r1, r2 = r.sample([v for v in range(-7, 8) if v != 0], 2)
        inner = pmul(P(1, -r1), P(1, -r2))
        b.add(f"{poly(pmul([(Fr(k), '')], inner))}=0")
        b.add(f"{fac_tex(k, [inner])}=0")
        _factor_and_solve(b, k, [(1, -r1), (1, -r2)])
    else:
        p, u = r.choice([(2, 1), (3, 1), (2, 3), (5, 1), (4, 1), (3, 2)])
        q, v = _nz(b, -7, 7), _nz(b, -7, 7)
        if gcd(p, abs(q)) != 1 or gcd(u, abs(v)) != 1 or Fr(-q, p) == Fr(-v, u):
            raise GenFail("degenerate")
        b.add(f"{poly(pmul(P(p, q), P(u, v)))}=0")
        _factor_and_solve(b, 1, [(p, q), (u, v)])


def _factor_and_solve(b: Builder, k: int, factors: list[tuple[int, int]]) -> None:
    """Write k(p1 x + q1)(p2 x + q2) = 0 (factoring_error: wrong signs), then solve."""
    if b.want("factoring_error"):
        if b.rng.random() < 0.5 or factors[0][1] == -factors[1][1]:
            wrong = [(p, -q) for p, q in factors]  # both signs swapped
        else:
            wrong = [factors[0], (factors[1][0], -factors[1][1])]
        if sorted(Fr(-q, p) for p, q in wrong) == sorted(Fr(-q, p) for p, q in factors):
            raise GenFail("same roots")
        b.add(f"{fac_tex(k, [P(p, q) for p, q in wrong])}=0", err=True)
        _solve_factors(b, wrong)
        return
    b.add(f"{fac_tex(k, [P(p, q) for p, q in factors])}=0")
    _solve_factors(b, factors)


def by_formula(b: Builder, d: int) -> None:
    r = b.rng
    if d in (1, 2):
        p, u = r.choice([(1, 1), (2, 1), (1, 3), (2, 3), (3, 1), (1, 2), (5, 1)])
        q, v = _nz(b, -6, 6), _nz(b, -6, 6)
        A, B, C = p * u, p * v + q * u, q * v
        if B == 0 or Fr(-q, p) == Fr(-v, u):
            raise GenFail("degenerate")
    else:
        A, B, C = r.randint(1, 3), _nz(b, -8, 8), _nz(b, -9, 9)
        D = B * B - 4 * A * C
        if D <= 0 or isqrt(D) ** 2 == D:
            raise GenFail("want irrational roots")
    if d == 2:
        # rearranged problem: A x^2 = -B x - C  (or A x^2 + B x = -C)
        if r.random() < 0.5:
            b.add(f"{poly(P(A, 0, 0))}={poly([(Fr(-B), 'x'), (Fr(-C), '')])}")
        else:
            b.add(f"{poly(P(A, B, 0))}={num(-C)}")
        b.add(f"{poly(P(A, B, C))}=0")
    else:
        b.add(f"{poly(P(A, B, C))}=0")

    def pn(v: int) -> str:
        return f"({v})" if v < 0 else str(v)

    nb = -B
    if b.want("sign_error"):
        nb = B  # wrote b instead of -b
        b.add(f"x=\\frac{{{B}\\pm\\sqrt{{{pn(B)}^2-4({A})({C})}}}}{{2({A})}}", err=True)
    else:
        b.add(f"x=\\frac{{-{pn(B)}\\pm\\sqrt{{{pn(B)}^2-4({A})({C})}}}}{{2({A})}}")
    den = 2 * A
    b2, m4 = B * B, -4 * A * C
    if r.random() < 0.75:
        slip = False
        if abs(B) > 2 and b.want("exponent_rule"):
            b2 = 2 * B
            slip = True
        elif C < 0 and b.want("sign_error"):
            m4 = -m4
            slip = True
        sgn = "+" if m4 >= 0 else "-"
        b.add(f"x=\\frac{{{nb}\\pm\\sqrt{{{b2}{sgn}{abs(m4)}}}}}{{{den}}}", err=slip)
    D = b2 + m4
    if b.want("arithmetic_error"):
        D += r.choice([-1, 1, 2, -2, 10])
        b.add(f"x=\\frac{{{nb}\\pm\\sqrt{{{D}}}}}{{{den}}}", err=True)
    else:
        b.add(f"x=\\frac{{{nb}\\pm\\sqrt{{{D}}}}}{{{den}}}")
    if D <= 0:
        raise GenFail("no real roots after slip")
    s = isqrt(D)
    if s * s == D:
        if b.want("root_error"):
            b.add(f"x=\\frac{{{nb}+{s}}}{{{den}}}", err=True)
            b.add(f"x={num(Fr(nb + s, den))}")
            return
        b.add(f"x=\\frac{{{nb}\\pm {s}}}{{{den}}}")
        if den != 1 and b.want("fraction_error"):
            b.add(f"x={nb}\\pm {num(Fr(s, den))}", err=True)
            b.add(roots_line([nb + Fr(s, den), nb - Fr(s, den)]))
            return
        if r.random() < 0.3:
            b.add(OR.join([f"x=\\frac{{{nb}+{s}}}{{{den}}}", f"x=\\frac{{{nb}-{s}}}{{{den}}}"]))
        b.add(roots_line([Fr(nb + s, den), Fr(nb - s, den)]))
        return
    k, m = sqrt_split(D)

    def rad(c: int) -> str:
        return f"\\sqrt{{{m}}}" if c == 1 else f"{c}\\sqrt{{{m}}}"

    if k > 1:
        if b.want("root_error"):
            k = k * k  # took the square out without rooting it
            b.add(f"x=\\frac{{{nb}\\pm {rad(k)}}}{{{den}}}", err=True)
        else:
            b.add(f"x=\\frac{{{nb}\\pm {rad(k)}}}{{{den}}}")
    g = gcd(gcd(abs(nb), k), den)
    if g > 1:
        if b.want("fraction_error"):
            # divides -b and 2a by g but not the root term
            nb2, den2 = nb // g, den // g
            body = f"{nb2}\\pm {rad(k)}"
            b.add(f"x={body}" if den2 == 1 else f"x=\\frac{{{body}}}{{{den2}}}", err=True)
            return
        nb2, k2, den2 = nb // g, k // g, den // g
        body = f"{nb2}\\pm {rad(k2)}"
        b.add(f"x={body}" if den2 == 1 else f"x=\\frac{{{body}}}{{{den2}}}")
