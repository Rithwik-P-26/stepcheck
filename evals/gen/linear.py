"""Linear equations and inequalities: one-step, two-step, both sides, parentheses, fractions, inequalities.

One shared solving engine writes the student's lines; every place a mistake can happen calls
`Builder.want(...)`, and after an injected mistake the engine keeps solving from the wrong state.
"""

from __future__ import annotations

from fractions import Fraction as Fr

from evals.gen.core import (
    FLIP,
    REL_TEX,
    Builder,
    GenFail,
    Term,
    coef_mono,
    combine,
    join_signed,
    lcm,
    neg,
    nonzero_delta,
    num,
    poly,
)

Item = tuple  # ("t", c, m) | ("p", k, terms) | ("f", terms, den, sign)


# ---------------------------------------------------------------- rendering


def item_str(it: Item, over: bool = True) -> str:
    kind = it[0]
    if kind == "t":
        return coef_mono(it[1], it[2], over)
    if kind == "p":
        k, terms = it[1], it[2]
        inner = f"({poly(terms)})"
        if k == 1:
            return inner
        if k == -1:
            return "-" + inner
        return f"{num(k)}{inner}"
    terms, den, sign = it[1], it[2], it[3]
    return f"{'-' if sign < 0 else ''}\\frac{{{poly(terms)}}}{{{den}}}"


def side_str(items: list[Item], over: bool = True) -> str:
    return join_signed([item_str(it, over) for it in items])




def eq_line(lhs: list[Term], rhs: list[Term], rel: str, over: bool = True) -> str:
    return f"{poly(lhs, over)}{REL_TEX[rel]}{poly(rhs, over)}"


def items_line(lhs: list[Item], rhs: list[Item], rel: str) -> str:
    return f"{side_str(lhs)}{REL_TEX[rel]}{side_str(rhs)}"


def has_like_terms(terms: list[Term]) -> bool:
    monos = [m for c, m in terms if c != 0]
    return len(monos) != len(set(monos))


# ---------------------------------------------------------------- engine stages


def combine_stage(b: Builder, lhs: list[Term], rhs: list[Term], rel: str) -> tuple[list[Term], list[Term]]:
    """Write the line where each side's like terms are combined (if any need combining)."""
    if not (has_like_terms(lhs) or has_like_terms(rhs)):
        return combine(lhs), combine(rhs)
    new_l, new_r = combine(lhs), combine(rhs)
    sides = [s for s, old in (("l", lhs), ("r", rhs)) if has_like_terms(old)]
    if b.want("arithmetic_error"):
        side = b.rng.choice(sides)
        target = new_l if side == "l" else new_r
        old = lhs if side == "l" else rhs
        monos = [m for m in {mm for _, mm in old} if sum(1 for _, mm in old if mm == m) > 1]
        mono = b.rng.choice(sorted(monos))
        target = [(c + nonzero_delta(b.rng) if m == mono else c, m) for c, m in target]
        if not any(m == mono for _, m in target):
            target.append((Fr(nonzero_delta(b.rng)), mono))
        target = [t for t in target if t[0] != 0]
        new_l, new_r = (target, new_r) if side == "l" else (new_l, target)
        b.add(eq_line(new_l, new_r, rel), err=True)
        return new_l, new_r
    frac_side = [
        s for s, old in (("l", lhs), ("r", rhs))
        if len([c for c, m in old if m == "" and c != 0]) == 2
        and any(c.denominator != 1 for c, m in old if m == "")
        and len({c.denominator for c, m in old if m == "" and c != 0}) == 2
    ]
    if frac_side and b.want("fraction_error"):
        side = frac_side[0]
        old = lhs if side == "l" else rhs
        c1, c2 = [c for c, m in old if m == ""]
        wrong = Fr(c1.numerator + c2.numerator, c1.denominator + c2.denominator)
        if wrong == c1 + c2:
            raise GenFail("fraction slip coincides")
        rest = [t for t in combine(old) if t[1] != ""]
        target = rest + [(wrong, "")]
        new_l, new_r = (target, new_r) if side == "l" else (new_l, target)
        b.add(eq_line(new_l, new_r, rel), err=True)
        return new_l, new_r
    b.add(eq_line(new_l, new_r, rel))
    return new_l, new_r


def merge_unlike(b: Builder, lhs: list[Term], rhs: list[Term], rel: str) -> tuple[list[Term], list[Term]] | None:
    """combine_like_terms slip: a side with an x term and a constant is merged into one x term."""
    cand = [s for s, t in (("l", lhs), ("r", rhs)) if {m for c, m in t if c} == {"x", ""}]
    if cand and b.want("combine_like_terms"):
        side = b.rng.choice(cand)
        old = lhs if side == "l" else rhs
        merged = [(sum((c for c, _ in old), Fr(0)), "x")]
        if merged[0][0] == 0:
            raise GenFail("merge gives zero")
        lhs, rhs = (merged, rhs) if side == "l" else (lhs, merged)
        b.add(eq_line(lhs, rhs, rel), err=True)
        return lhs, rhs
    return None


def move_stage(b: Builder, lhs: list[Term], rhs: list[Term], rel: str) -> tuple[list[Term], list[Term]]:
    """Bring x terms to the left and constants to the right."""
    xr = [t for t in rhs if t[1] == "x" and t[0] != 0]
    cl = [t for t in lhs if t[1] == "" and t[0] != 0]
    groups: list[tuple[str, list[Term]]] = []
    if xr and cl and b.chance(0.5):
        groups = [("both", xr + cl)]
    else:
        if xr:
            groups.append(("x", xr))
        if cl:
            groups.append(("c", cl))
    for _kind, grp in groups:
        g_l = [t for t in grp if t in lhs]
        g_r = [t for t in grp if t not in g_l]
        rest_l = [t for t in lhs if t not in g_l]
        rest_r = [t for t in rhs if t not in g_r]
        # correct targets: lhs keeps rest_l + moved-from-right; rhs keeps rest_r + moved-from-left
        new_l = rest_l + neg(g_r)
        new_r = rest_r + neg(g_l)
        explicit = len(grp) == 1 and b.chance(0.4)
        if explicit:
            g = grp[0]
            op = neg([g])
            if b.want("one_side_only"):
                if g in lhs:
                    b.add(eq_line(lhs + op, rhs, rel), err=True)
                    lhs, rhs = combine(lhs + op), combine(rhs)
                else:
                    b.add(eq_line(lhs, rhs + op, rel), err=True)
                    lhs, rhs = combine(lhs), combine(rhs + op)
                b.add(eq_line(lhs, rhs, rel))
                continue
            b.add(eq_line(lhs + op, rhs + op, rel))
            lhs, rhs = combine(lhs + op), combine(rhs + op)
            b.add(eq_line(lhs, rhs, rel))
            continue
        if b.want("sign_error"):
            g = b.rng.choice(grp)
            new_l = rest_l + [(-c, m) if (c, m) in g_r and (c, m) != g else (c, m) for c, m in g_r]
            new_r = rest_r + [(-c, m) if (c, m) in g_l and (c, m) != g else (c, m) for c, m in g_l]
            b.add(eq_line(new_l, new_r, rel), err=True)
        elif len(new_l) + len(new_r) >= 3 and b.want("dropped_term"):
            g = b.rng.choice(grp)
            new_l = rest_l + neg([t for t in g_r if t != g])
            new_r = rest_r + neg([t for t in g_l if t != g])
            if not new_l or not new_r:
                raise GenFail("dropped everything")
            b.add(eq_line(new_l, new_r, rel), err=True)
        else:
            b.add(eq_line(new_l, new_r, rel))
        lhs, rhs = combine_stage(b, new_l, new_r, rel)
    return lhs, rhs


def isolate_stage(b: Builder, a: Fr, k: Fr, rel: str) -> None:
    """From a*x REL k write the remaining lines down to x REL value."""
    if a == 0:
        raise GenFail("x vanished")
    flip = a < 0 and rel != "="
    rel2 = FLIP[rel] if flip else rel
    val = k / a

    def final(v: Fr, r: str) -> str:
        return f"x{REL_TEX[r]}{num(v)}"

    if a == 1:
        return
    if flip and b.want("inequality_direction"):
        style = b.rng.choice(["shown", "direct"])
        if style == "shown" and a.denominator == 1:
            b.add(f"\\frac{{{coef_mono(a, 'x')}}}{{{num(a)}}}{REL_TEX[rel]}\\frac{{{num(k)}}}{{{num(a)}}}", err=True)
            b.add(final(val, rel))
        else:
            b.add(final(val, rel), err=True)
        return
    if a == -1:
        if val != 0 and b.want("sign_error"):
            b.add(final(-val, rel2), err=True)
            return
        b.add(final(val, rel2))
        return
    if a.denominator == 1:
        style = b.rng.choice(["shown", "quot", "direct"])
        if style == "shown":
            if b.want("one_side_only"):
                if k == val:
                    raise GenFail("one-side slip coincides")
                b.add(f"\\frac{{{coef_mono(a, 'x')}}}{{{num(a)}}}{REL_TEX[rel2]}{num(k)}", err=True)
                b.add(final(k, rel2))
                return
            b.add(f"\\frac{{{coef_mono(a, 'x')}}}{{{num(a)}}}{REL_TEX[rel2]}\\frac{{{num(k)}}}{{{num(a)}}}")
        elif k != 0 and k.denominator == 1 and b.want("fraction_error"):
            wrong = a / k
            if wrong == val:
                raise GenFail("inverted equals value")
            b.add(f"x{REL_TEX[rel2]}\\frac{{{num(a)}}}{{{num(k)}}}", err=True)
            b.add(final(wrong, rel2))
            return
        if style == "quot" and k.denominator == 1:
            b.add(f"x{REL_TEX[rel2]}\\frac{{{num(k)}}}{{{num(a)}}}")
        if style != "direct" and val.denominator == 1 and b.want("arithmetic_error"):
            b.add(final(val + nonzero_delta(b.rng), rel2), err=True)
            return
        if a < 0 and val != 0 and b.want("sign_error"):
            b.add(final(-val, rel2), err=True)
            return
        b.add(final(val, rel2))
        return
    # fractional coefficient a = p/q: multiply by the reciprocal
    p, q = a.numerator, a.denominator
    recip = Fr(q, p)
    shown = b.chance(0.5)
    if shown:
        mult = num(recip) if p != 1 else str(q)
        a_s = coef_mono(a, "x", over=True)
        if b.want("one_side_only"):
            if k == val:
                raise GenFail("coincide")
            b.add(f"{mult} \\cdot {a_s}{REL_TEX[rel2]}{num(k)}", err=True)
            b.add(final(k, rel2))
            return
        b.add(f"{mult} \\cdot {a_s}{REL_TEX[rel2]}{paren_k(k)} \\cdot {mult}")
    if b.want("fraction_error"):
        wrong = k * a
        if wrong == val:
            raise GenFail("coincide")
        b.add(f"x{REL_TEX[rel2]}{paren_k(k)} \\cdot {num(a)}", err=True)
        b.add(final(wrong, rel2))
        return
    if not shown and p == 1 and k.denominator == 1:
        b.add(f"x{REL_TEX[rel2]}{paren_k(k)} \\cdot {q}")
        if b.want("arithmetic_error"):
            b.add(final(val + nonzero_delta(b.rng), rel2), err=True)
            return
    b.add(final(val, rel2))


def paren_k(k: Fr) -> str:
    s = num(k)
    return f"({s})" if k < 0 else s


def solve_terms(b: Builder, lhs: list[Term], rhs: list[Term], rel: str, divide_first: bool = False) -> None:
    """Full solve from term lists (no products/fractions left)."""
    merged = merge_unlike(b, lhs, rhs, rel)
    if merged:
        lhs, rhs = merged
    lhs, rhs = combine_stage(b, lhs, rhs, rel)
    if divide_first:
        lhs, rhs = divide_first_stage(b, lhs, rhs, rel)
    lhs, rhs = move_stage(b, lhs, rhs, rel)
    a = sum((c for c, m in lhs if m == "x"), Fr(0)) - sum((c for c, m in rhs if m == "x"), Fr(0))
    k = sum((c for c, m in rhs if m == ""), Fr(0)) - sum((c for c, m in lhs if m == ""), Fr(0))
    isolate_stage(b, a, k, rel)


def divide_first_stage(b: Builder, lhs: list[Term], rhs: list[Term], rel: str) -> tuple[list[Term], list[Term]]:
    """Two-step style `2x+6=10 -> x+3=5`; the slip divides only the x term (distribution_error)."""
    xs = [c for c, m in lhs if m == "x"]
    if rel != "=" or len(xs) != 1 or len(lhs) != 2 or len(rhs) != 1:
        return lhs, rhs
    a = xs[0]
    if a.denominator != 1 or abs(a) < 2 or any((c / a).denominator != 1 for c, _ in lhs + rhs):
        return lhs, rhs
    if b.want("distribution_error"):
        new_l = [(c / a, m) if m == "x" else (c, m) for c, m in lhs]
        new_r = [(c / a, m) for c, m in rhs]
        b.add(eq_line(new_l, new_r, rel), err=True)
        return new_l, new_r
    if b.chance(0.3):
        new_l = [(c / a, m) for c, m in lhs]
        new_r = [(c / a, m) for c, m in rhs]
        b.add(eq_line(new_l, new_r, rel))
        return new_l, new_r
    return lhs, rhs


def expand_stage(b: Builder, lhs: list[Item], rhs: list[Item], rel: str) -> tuple[list[Term], list[Term]]:
    """Distribute every k(...) product; slips: distribution_error, sign_error."""

    slipped: list[bool] = []

    def expand(items: list[Item]) -> list[Term]:
        out: list[Term] = []
        for it in items:
            if it[0] == "t":
                out.append((Fr(it[1]), it[2]))
                continue
            k, terms = Fr(it[1]), it[2]
            if len(terms) >= 2 and k != 1 and b.want("distribution_error"):
                out += [(k * terms[0][0], terms[0][1])] + [(Fr(c), m) for c, m in terms[1:]]
                slipped.append(True)
                continue
            if len(terms) >= 2 and k < 0 and b.want("sign_error"):
                out += [(k * terms[0][0], terms[0][1])] + [(-k * c, m) for c, m in terms[1:]]
                slipped.append(True)
                continue
            out += [(k * c, m) for c, m in terms]
        return out

    new_l, new_r = expand(lhs), expand(rhs)
    b.add(eq_line(new_l, new_r, rel), err=bool(slipped))
    return new_l, new_r


def clear_fractions_stage(b: Builder, lhs: list[Item], rhs: list[Item], rel: str) -> tuple[list[Item], list[Item]]:
    """Multiply every term by the LCD. Slips: one_side_only, fraction_error, distribution_error."""
    dens = [it[2] for it in lhs + rhs if it[0] == "f"]
    L = 1
    for d in dens:
        L = lcm(L, d)

    def shown(items: list[Item]) -> str:
        parts = []
        for it in items:
            if it[0] == "f":
                body = item_str(("f", it[1], it[2], 1))
                parts.append(f"{'-' if it[3] < 0 else ''}{L} \\cdot {body}")
            else:
                c, m = Fr(it[1]), it[2]
                parts.append(f"{'-' if c < 0 else ''}{L} \\cdot {coef_mono(abs(c), m)}")
        return join_signed(parts)

    def cleared(items: list[Item], wrong_f: int | None = None, skip_t: bool = False) -> list[Item]:
        out: list[Item] = []
        fi = 0
        for it in items:
            if it[0] == "f":
                mult = Fr(L // it[2])
                if wrong_f is not None and fi == wrong_f:
                    mult = Fr(it[2]) if it[2] != L // it[2] else mult + 1
                fi += 1
                k = mult * it[3]
                if len(it[1]) == 1:
                    c, m = it[1][0]
                    out.append(("t", k * c, m))
                else:
                    out.append(("p", k, it[1]))
            else:
                out.append(("t", Fr(it[1]) * (1 if skip_t else L), it[2]))
        return out

    nf_l = sum(1 for it in lhs if it[0] == "f")
    if b.chance(0.5):
        if b.want("one_side_only"):
            side = "r" if b.chance(0.6) else "l"
            if side == "r":
                b.add(f"{shown(lhs)}{REL_TEX[rel]}{side_str(rhs)}", err=True)
                new = (cleared(lhs), [it if it[0] == "t" else it for it in rhs])
                if any(it[0] == "f" for it in rhs):
                    raise GenFail("rhs fraction left")
            else:
                b.add(f"{side_str(lhs)}{REL_TEX[rel]}{shown(rhs)}", err=True)
                if any(it[0] == "f" for it in lhs):
                    raise GenFail("lhs fraction left")
                new = (lhs, cleared(rhs))
            b.add(items_line(new[0], new[1], rel))
            return new
        b.add(f"{shown(lhs)}{REL_TEX[rel]}{shown(rhs)}")
    if b.want("fraction_error"):
        idx = b.rng.randrange(len(dens))
        if idx < nf_l:
            new = (cleared(lhs, wrong_f=idx), cleared(rhs))
        else:
            new = (cleared(lhs), cleared(rhs, wrong_f=idx - nf_l))
        b.add(items_line(new[0], new[1], rel), err=True)
        return new
    has_t = any(it[0] == "t" and it[1] != 0 for it in lhs + rhs)
    if has_t and b.want("distribution_error"):
        new = (cleared(lhs, skip_t=True), cleared(rhs, skip_t=True))
        b.add(items_line(new[0], new[1], rel), err=True)
        return new
    new = (cleared(lhs), cleared(rhs))
    b.add(items_line(new[0], new[1], rel))
    return new


def run_items(b: Builder, lhs: list[Item], rhs: list[Item], rel: str = "=", divide_first: bool = False) -> None:
    """Problem line + full solution for sides given as items."""
    lhs = [it for it in lhs if not (it[0] == "t" and it[1] == 0)] or [("t", Fr(0), "")]
    rhs = [it for it in rhs if not (it[0] == "t" and it[1] == 0)] or [("t", Fr(0), "")]
    b.add(items_line(lhs, rhs, rel))
    if any(it[0] == "f" for it in lhs + rhs):
        lhs, rhs = clear_fractions_stage(b, lhs, rhs, rel)
    if any(it[0] == "p" for it in lhs + rhs):
        tl, tr = expand_stage(b, lhs, rhs, rel)
    else:
        tl = [(Fr(it[1]), it[2]) for it in lhs]
        tr = [(Fr(it[1]), it[2]) for it in rhs]
    solve_terms(b, tl, tr, rel, divide_first=divide_first)


# ---------------------------------------------------------------- templates


def _nz(b: Builder, lo: int, hi: int) -> int:
    v = 0
    while v == 0:
        v = b.rng.randint(lo, hi)
    return v


def T(c: int | Fr, m: str = "") -> Item:
    return ("t", Fr(c), m)


def one_step(b: Builder, d: int) -> None:
    r = b.rng
    kind = r.choice(["add", "sub", "mul", "div"] if d < 3 else ["addf", "mulf", "mulneg", "div"])
    x0 = _nz(b, -12, 15) if d >= 2 else r.randint(1, 15)
    if kind == "add":
        a = r.randint(2, 20)
        lhs = [T(a), T(1, "x")] if r.random() < 0.3 else [T(1, "x"), T(a)]
        rhs = [T(x0 + a)]
    elif kind == "sub":
        a = r.randint(2, 20)
        lhs, rhs = [T(1, "x"), T(-a)], [T(x0 - a)]
    elif kind == "mul":
        a = _nz(b, -9, 9) if d >= 2 else r.randint(2, 9)
        if abs(a) == 1:
            a = 4
        lhs, rhs = [T(a, "x")], [T(a * x0)]
    elif kind == "div":
        a = r.randint(2, 9)
        lhs, rhs = [T(Fr(1, a), "x")], [T(_nz(b, -9, 12))]
    elif kind == "addf":
        q1, q2 = r.sample([2, 3, 4, 5, 6, 8], 2)
        p1, p2 = r.randint(1, q1 - 1), r.randint(1, q2 - 1)
        lhs = [T(1, "x"), T(Fr(p1, q1) * r.choice([1, -1]))]
        rhs = [T(Fr(p2, q2))]
    elif kind == "mulf":
        q = r.randint(2, 7)
        p = r.choice([p for p in range(2, 9) if Fr(p, q).denominator == q])
        lhs, rhs = [T(Fr(p, q), "x")], [T(p * r.randint(1, 6))]
    else:
        a = -r.randint(2, 9)
        lhs, rhs = [T(a, "x")], [T(r.randint(-30, 30))]
    run_items(b, lhs, rhs)


def two_step(b: Builder, d: int) -> None:
    r = b.rng
    a = r.randint(2, 9) if d == 1 else _nz(b, -9, 9)
    if abs(a) == 1:
        a = r.choice([3, -4, 5])
    x0 = r.randint(1, 10) if d == 1 else _nz(b, -10, 10)
    c0 = _nz(b, -20, 20) if d > 1 else r.randint(1, 20)
    if d < 3 and r.random() < 0.35:
        c0 = a * _nz(b, -5, 5)  # divisible: allows the "divide everything by a first" style
    if d == 3 and r.random() < 0.5:
        q = r.randint(2, 6)
        lhs, rhs = [T(Fr(1, q), "x"), T(c0)], [T(r.randint(-10, 10))]
    elif d == 3:
        lhs, rhs = [T(a, "x"), T(c0)], [T(a * x0 + c0 + r.choice([1, -1, 2]))]
    elif r.random() < 0.25:
        lhs, rhs = [T(c0), T(a, "x")], [T(a * x0 + c0)]
    else:
        lhs, rhs = [T(a, "x"), T(c0)], [T(a * x0 + c0)]
    if r.random() < 0.15:
        lhs, rhs = rhs, lhs  # e.g. 17 = 3x + 2
        run_items(b, lhs, rhs)
        return
    run_items(b, lhs, rhs, divide_first=True)


def both_sides(b: Builder, d: int) -> None:
    r = b.rng
    x0 = _nz(b, -8, 10)
    a = r.randint(2, 9)
    c = r.choice([v for v in range(-6, 9) if v not in (0, a)])
    if d == 1:
        dd = r.randint(-15, 15)
        lhs, rhs = [T(a, "x")], [T(c, "x"), T((a - c) * x0)]
        if r.random() < 0.5:
            lhs, rhs = [T(a, "x"), T(dd)], [T(c, "x"), T((a - c) * x0 + dd)]
    elif d == 2:
        bb = _nz(b, -15, 15)
        lhs, rhs = [T(a, "x"), T(bb)], [T(c, "x"), T((a - c) * x0 + bb)]
    else:
        bb, e = _nz(b, -12, 12), _nz(b, -5, 5)
        if a + e == c or a + e == 0:
            e = e + 1 if a + e + 1 != c else e + 2
        rhs_c = (a + e - c) * x0 + bb + r.choice([0, 0, 1, -1])
        if rhs_c == 0:
            rhs_c = 1
        lhs, rhs = [T(a, "x"), T(bb), T(e, "x")], [T(c, "x"), T(rhs_c)]
    run_items(b, lhs, rhs)


def with_parens(b: Builder, d: int) -> None:
    r = b.rng
    x0 = _nz(b, -6, 8)
    k = r.choice([2, 3, 4, 5, -2, -3, -4]) if d > 1 else r.randint(2, 6)
    p = _nz(b, -9, 9)
    if d == 1:
        lhs, rhs = [("p", Fr(k), [(Fr(1), "x"), (Fr(p), "")])], [T(k * (x0 + p))]
        if r.random() < 0.4:
            q = r.randint(2, 4)
            lhs = [("p", Fr(k), [(Fr(q), "x"), (Fr(p), "")])]
            rhs = [T(k * (q * x0 + p))]
    elif d == 2:
        c = r.choice([v for v in range(-5, 6) if v not in (0, k)])
        rhs_c = k * (x0 + p) - c * x0
        lhs, rhs = [("p", Fr(k), [(Fr(1), "x"), (Fr(p), "")])], [T(c, "x"), T(rhs_c)]
    else:
        k2 = r.choice([2, 3, 4, 5])
        q = _nz(b, -8, 8)
        if k - k2 == 0:
            k2 += 1
        e = k * (x0 + p) - k2 * (x0 + q)
        lhs = [("p", Fr(k), [(Fr(1), "x"), (Fr(p), "")]), ("p", Fr(-k2), [(Fr(1), "x"), (Fr(q), "")])]
        rhs = [T(e)]
        if r.random() < 0.5 and k != k2:
            lhs = [("p", Fr(k), [(Fr(1), "x"), (Fr(p), "")])]
            rhs = [("p", Fr(k2), [(Fr(1), "x"), (Fr(q), "")]), T(k * (x0 + p) - k2 * (x0 + q))]
    run_items(b, lhs, rhs)


def with_fractions(b: Builder, d: int) -> None:
    r = b.rng
    if d == 1:
        q1, q2 = r.sample([2, 3, 4, 5, 6], 2)
        L = lcm(q1, q2)
        x0 = L * r.randint(1, 4)
        lhs = [("f", [(Fr(1), "x")], q1, 1), ("f", [(Fr(1), "x")], q2, 1)]
        rhs = [T(Fr(x0, q1) + Fr(x0, q2))]
        if (Fr(x0, q1) + Fr(x0, q2)).denominator != 1:
            raise GenFail("non-integer rhs")
    elif d == 2:
        q = r.randint(2, 6)
        p = r.randint(1, 5)
        x0 = q * _nz(b, -4, 6)
        c = _nz(b, -9, 9)
        lhs = [("f", [(Fr(p), "x")], q, 1), T(c)]
        rhs = [T(Fr(p * x0, q) + c)]
        if Fr(p, q).denominator == 1:
            raise GenFail("trivial fraction")
    else:
        q1, q2 = r.sample([2, 3, 4, 5], 2)
        s1, s2 = _nz(b, -6, 6), _nz(b, -6, 6)
        if r.random() < 0.5:
            lhs = [("f", [(Fr(1), "x"), (Fr(s1), "")], q1, 1)]
            rhs = [("f", [(Fr(1), "x"), (Fr(s2), "")], q2, 1)]
        else:
            lhs = [("f", [(Fr(1), "x"), (Fr(s1), "")], q1, 1), ("f", [(Fr(1), "x"), (Fr(s2), "")], q2, -1)]
            rhs = [T(r.randint(1, 5))]
    run_items(b, lhs, rhs)


def inequality(b: Builder, d: int) -> None:
    r = b.rng
    rel = r.choice(["<", ">", "<=", ">="])
    x0 = _nz(b, -8, 8)
    if d == 1:
        if r.random() < 0.5:
            a = r.randint(2, 20)
            lhs, rhs = [T(1, "x"), T(a)], [T(x0 + a)]
        else:
            a = r.choice([2, 3, 4, 5, -2, -3, -4, -5])
            lhs, rhs = [T(a, "x")], [T(a * x0)]
    elif d == 2:
        a = r.choice([-2, -3, -4, -5, -6, 2, 3, 4])
        c0 = _nz(b, -12, 12)
        if r.random() < 0.5:
            lhs, rhs = [T(a, "x"), T(c0)], [T(a * x0 + c0)]
        else:
            c = r.choice([v for v in range(-5, 6) if v not in (0, a)])
            lhs, rhs = [T(a, "x"), T(c0)], [T(c, "x"), T((a - c) * x0 + c0)]
    else:
        k = r.choice([2, 3, 4, -2, -3])
        p = _nz(b, -6, 6)
        c = r.choice([v for v in range(-6, 7) if v not in (0, k)])
        lhs = [("p", Fr(k), [(Fr(1), "x"), (Fr(p), "")])]
        rhs = [T(c, "x"), T(k * (x0 + p) - c * x0)]
    run_items(b, lhs, rhs, rel=rel)
