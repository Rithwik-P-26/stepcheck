"""Expression categories: combine like terms, expand, exponent rules, radicals, rational expressions, factoring."""

from __future__ import annotations

from fractions import Fraction as Fr
from math import gcd

from evals.gen.core import (
    Builder,
    GenFail,
    Term,
    by_degree,
    coef_mono,
    combine,
    join_signed,
    mono_deg,
    neg,
    nonzero_delta,
    num,
    poly,
    poly_mul,
    sqrt_split,
)


def _nz(b: Builder, lo: int, hi: int) -> int:
    v = 0
    while v == 0:
        v = b.rng.randint(lo, hi)
    return v


def _terms_pieces(terms: list[Term]) -> list[str]:
    return [coef_mono(c, m) for c, m in terms if c != 0]


# ---------------------------------------------------------------- combine like terms


def combine_like_terms(b: Builder, d: int) -> None:
    r = b.rng
    monos = {1: ["x", ""], 2: ["x^2", "x", ""], 3: r.choice([["x", "y", "xy", ""], ["x^2", "x", "y", ""]])}[d]
    terms: list[Term] = []
    for m in monos:
        for _ in range(r.choice([1, 2, 2, 3] if d > 1 else [2, 2, 3])):
            terms.append((Fr(_nz(b, -9, 9)), m))
    groups_n = sum(1 for m in monos if sum(1 for _, mm in terms if mm == m) > 1)
    if groups_n < 2 or len(terms) > 8:
        raise GenFail("not enough like terms")
    r.shuffle(terms)
    order: list[str] = []
    for _, m in terms:
        if m not in order:
            order.append(m)
    if [m for _, m in terms] == sorted((m for _, m in terms), key=order.index):
        raise GenFail("already grouped")
    b.add(poly(terms))
    groups = [(m, [c for c, mm in terms if mm == m]) for m in order]
    if r.random() < 0.7:
        flat = [(c, m) for m, cs in groups for c in cs]
        if b.want("sign_error"):
            i = r.randrange(1, len(flat))
            flat[i] = (-flat[i][0], flat[i][1])
            groups = [(m, [c for c, mm in flat if mm == m]) for m in order]
            b.add(poly(flat), err=True)
        elif b.want("dropped_term"):
            i = r.randrange(1, len(flat))
            flat.pop(i)
            groups = [(m, [c for c, mm in flat if mm == m]) for m in order]
            groups = [g for g in groups if g[1]]
            b.add(poly(flat), err=True)
        elif r.random() < 0.3:
            pieces = []
            for m, cs in groups:
                s = poly([(c, m) for c in cs])
                pieces.append(f"({s})" if len(cs) > 1 else s)
            b.add(join_signed(pieces))
        else:
            b.add(poly(flat))
    partial = d >= 2 and r.random() < 0.5
    while any(len(cs) > 1 for _, cs in groups):
        idxs = [i for i, (_, cs) in enumerate(groups) if len(cs) > 1]
        targets = idxs[:1] if partial else idxs
        slip = False
        new = []
        for i, (m, cs) in enumerate(groups):
            if i in targets:
                s = sum(cs, Fr(0))
                if not slip and b.want("arithmetic_error"):
                    s += nonzero_delta(r)
                    slip = True
                new.append((m, [s]))
            else:
                new.append((m, cs))
        groups = [(m, cs) for m, cs in new if any(c != 0 for c in cs)]
        if not slip and len(groups) >= 2 and all(len(cs) == 1 for _, cs in groups[:2]) and b.want("combine_like_terms"):
            (m1, c1), (_, c2) = groups[0], groups[1]
            groups = [(m1, [c1[0] + c2[0]])] + groups[2:]
            if groups[0][1][0] == 0:
                raise GenFail("merge to zero")
            slip = True
        b.add(poly([(c, m) for m, cs in groups for c in cs]), err=slip)
    if len(groups) >= 2 and b.want("combine_like_terms"):
        (m1, c1), (m2, c2) = groups[0], groups[1]
        mono = m1 if mono_deg_safe(m1) >= mono_deg_safe(m2) else m2
        groups = [(mono, [c1[0] + c2[0]])] + groups[2:]
        if groups[0][1][0] == 0:
            raise GenFail("merge to zero")
        b.add(poly([(c, m) for m, cs in groups for c in cs]), err=True)


def mono_deg_safe(m: str) -> int:
    try:
        return mono_deg(m)
    except ValueError:
        return len(m)


# ---------------------------------------------------------------- expand


def _render_seg(seg: tuple) -> list[str]:
    kind = seg[0]
    if kind == "terms":
        return _terms_pieces(seg[1])
    if kind == "neg":
        return [f"-({poly(seg[1])})"]
    _, A, B, sgn, square = seg
    if len(A) == 1:
        c, m = A[0]
        head = coef_mono(c, m) if not (c in (1, -1) and m == "") else ("" if c == 1 else "-")
        return [f"{head}({poly(B)})"]
    if square:
        return [f"{'-' if sgn < 0 else ''}({poly(A)})^2"]
    return [f"{'-' if sgn < 0 else ''}({poly(A)})({poly(B)})"]


def _line(segs: list[tuple]) -> str:
    return join_signed([p for s in segs for p in _render_seg(s)])


def _lin(b: Builder, lead: tuple[int, int] = (1, 3)) -> list[Term]:
    return [(Fr(b.rng.randint(*lead)), "x"), (Fr(_nz(b, -9, 9)), "")]


def expand(b: Builder, d: int) -> None:
    r = b.rng
    segs: list[tuple] = []
    if d == 1:
        k1 = r.choice([2, 3, 4, 5, 6])
        segs.append(("p", [(Fr(k1), "")], _lin(b), 1, False))
        if r.random() < 0.5:
            segs.append(("p", [(Fr(r.choice([-2, -3, -4, 2, 3, -1])), "")], _lin(b), 1, False))
        else:
            segs.append(("terms", [(Fr(_nz(b, -9, 9)), r.choice(["x", ""]))]))
    elif d == 2:
        if r.random() < 0.6:
            A, B = _lin(b, (1, 2)), _lin(b, (1, 3))
            segs.append(("p", A, B, 1, False))
            if r.random() < 0.4:
                segs.append(("terms", [(Fr(_nz(b, -9, 9)), "x")]))
        else:
            segs.append(("p", [(Fr(r.choice([1, 2, 3])), "x")], _lin(b), 1, False))
            segs.append(("p", [(Fr(r.choice([-2, -3, -4, -5])), "")], _lin(b), 1, False))
    else:
        if r.random() < 0.5:
            A = [(Fr(1), "x"), (Fr(_nz(b, -7, 7)), "")]
            segs.append(("p", A, A, 1, True))
            segs.append(("p", [(Fr(r.choice([-2, -3, 2, 4])), "")], _lin(b), 1, False))
        else:
            segs.append(("p", _lin(b, (1, 3)), _lin(b, (1, 2)), 1, False))
            segs.append(("p", [(Fr(1), "x"), (Fr(_nz(b, -6, 6)), "")], [(Fr(1), "x"), (Fr(_nz(b, -6, 6)), "")], -1, False))
    b.add(_line(segs))
    one_line = r.random() < 0.5
    while any(s[0] in ("p", "neg") for s in segs):
        slip = False
        out: list[tuple] = []
        done_one = False
        for seg in segs:
            if seg[0] == "terms" or (done_one and not one_line):
                out.append(seg)
                continue
            done_one = True
            if seg[0] == "neg":
                if not slip and len(seg[1]) >= 2 and b.want("sign_error"):
                    out.append(("terms", [(-seg[1][0][0], seg[1][0][1])] + seg[1][1:]))
                    slip = True
                else:
                    out.append(("terms", neg(seg[1])))
                continue
            _, A, B, sgn, square = seg
            if len(A) == 1:
                c0, m0 = A[0]
                full = [(c0 * c, _mm(m0, m)) for c, m in B]
                if not slip and b.want("distribution_error"):
                    full = [full[0]] + [(c, m) for c, m in B[1:]]
                    slip = True
                elif not slip and c0 < 0 and b.want("sign_error"):
                    full = [full[0]] + [(-c, m) for c, m in full[1:]]
                    slip = True
                out.append(("terms", full))
                continue
            foil = poly_mul(A, B)
            if not slip and square and b.want("exponent_rule"):
                foil = [foil[0], foil[-1]]
                slip = True
            elif not slip and not square and b.want("distribution_error"):
                foil = [foil[0], foil[-1]]
                slip = True
            if sgn < 0:
                out.append(("neg", by_degree(foil)))
            else:
                out.append(("terms", foil if r.random() < 0.7 else by_degree(foil)))
        segs = out
        b.add(_line(segs), err=slip)
    flat = [t for s in segs for t in s[1]]
    if len(combine(flat)) == len([t for t in flat if t[0] != 0]):
        return
    if r.random() < 0.4:
        grouped = sorted(flat, key=lambda t: -mono_deg(t[1]))
        if b.want("dropped_term"):
            i = r.randrange(1, len(grouped))
            grouped.pop(i)
            b.add(poly(grouped), err=True)
        else:
            b.add(poly(grouped))
        flat = grouped
    final = by_degree(flat)
    if len(final) >= 2 and b.want("dropped_term"):
        i = r.randrange(len(final))
        final = final[:i] + final[i + 1 :]
        b.add(poly(final), err=True)
        return
    if len(final) >= 2 and b.want("combine_like_terms"):
        merged = [(final[0][0] + final[1][0], final[0][1])] + final[2:]
        if merged[0][0] == 0:
            raise GenFail("zero")
        b.add(poly(merged), err=True)
        return
    b.add(poly(final))


def _mm(m1: str, m2: str) -> str:
    deg = mono_deg(m1) + mono_deg(m2)
    return "" if deg == 0 else "x" if deg == 1 else f"x^{deg}"


# ---------------------------------------------------------------- exponents


def mono_tex(c: Fr, exps: dict[str, object]) -> str:
    """Monomial with exponents that may be ints or literal strings like '3+4'."""
    parts = []
    for v, e in exps.items():
        if e == 0:
            continue
        if e == 1:
            parts.append(v)
        else:
            es = str(e)
            parts.append(f"{v}^{es}" if len(es) == 1 else f"{v}^{{{es}}}")
    body = "".join(parts)
    if not body:
        return num(c)
    if c == 1:
        return body
    if c == -1:
        return "-" + body
    return num(c) + body


def exponents(b: Builder, d: int) -> None:
    r = b.rng
    if d == 1:
        kind = r.choice(["prod", "quot", "pow", "prodc"])
        if kind in ("prod", "prodc"):
            a, e = r.randint(2, 7), r.randint(2, 7)
            c1, c2 = (r.randint(2, 6), r.randint(2, 6)) if kind == "prodc" else (1, 1)
            b.add(f"{mono_tex(Fr(c1), {'x': a})} \\cdot {mono_tex(Fr(c2), {'x': e})}")
            E = a + e
            if b.want("exponent_rule"):
                if a * e == E:
                    raise GenFail("same")
                pre = f"{c1} \\cdot {c2}" if kind == "prodc" else ""
                b.add(f"{pre}{mono_tex(Fr(1), {'x': f'{a} \\cdot {e}'})}", err=True)
                b.add(mono_tex(Fr(c1 * c2), {"x": a * e}))
                return
            if kind == "prodc" or r.random() < 0.6:
                pre = f"{c1} \\cdot {c2}" if kind == "prodc" else ""
                b.add(f"{pre}{mono_tex(Fr(1), {'x': f'{a}+{e}'})}")
            C = Fr(c1 * c2)
            if kind == "prodc" and b.want("arithmetic_error"):
                C += nonzero_delta(r)
                b.add(mono_tex(C, {"x": E}), err=True)
                return
            b.add(mono_tex(C, {"x": E}))
        elif kind == "quot":
            e = r.randint(2, 5)
            a = e * r.randint(2, 4) if r.random() < 0.5 else e + r.randint(1, 6)
            b.add(f"\\frac{{{mono_tex(Fr(1), {'x': a})}}}{{{mono_tex(Fr(1), {'x': e})}}}")
            if b.want("exponent_rule"):
                b.add(mono_tex(Fr(1), {"x": f"{a}+{e}"}), err=True)
                b.add(mono_tex(Fr(1), {"x": a + e}))
                return
            b.add(mono_tex(Fr(1), {"x": f"{a}-{e}"}))
            b.add(mono_tex(Fr(1), {"x": a - e}))
        else:
            a, n = r.randint(2, 6), r.randint(2, 4)
            if a == 2 and n == 2:
                a = 3
            b.add(f"({mono_tex(Fr(1), {'x': a})})^{n}")
            if b.want("exponent_rule"):
                b.add(mono_tex(Fr(1), {"x": f"{a}+{n}"}), err=True)
                b.add(mono_tex(Fr(1), {"x": a + n}))
                return
            b.add(mono_tex(Fr(1), {"x": f"{a} \\cdot {n}"}))
            b.add(mono_tex(Fr(1), {"x": a * n}))
        return
    if d == 2:
        if r.random() < 0.55:
            c = r.choice([2, 3, 4, 5, -2, -3])
            a, n, e = r.randint(2, 5), r.choice([2, 2, 3]), r.randint(1, 6)
            if a == 2 and n == 2:
                a = 3
            b.add(f"({mono_tex(Fr(c), {'x': a})})^{n} \\cdot {mono_tex(Fr(1), {'x': e})}")
            C, A = Fr(c) ** n, a * n
            slip = False
            if b.want("exponent_rule"):
                if r.random() < 0.5:
                    C = Fr(c)  # coefficient not raised to the power
                else:
                    A = a + n  # added instead of multiplied
                slip = True
            elif c < 0 and n % 2 == 0 and b.want("sign_error"):
                C = -C
                slip = True
            if not slip and r.random() < 0.4:
                b.add(f"{paren(c)}^{n}{mono_tex(Fr(1), {'x': A})} \\cdot {mono_tex(Fr(1), {'x': e})}")
            if not slip and b.want("arithmetic_error"):
                C += nonzero_delta(r)
                slip = True
            b.add(f"{mono_tex(C, {'x': A})} \\cdot {mono_tex(Fr(1), {'x': e})}", err=slip)
            if b.want("exponent_rule"):
                b.add(mono_tex(C, {"x": A * e}), err=True)
                return
            b.add(mono_tex(C, {"x": A + e}))
        else:
            c2 = r.randint(2, 6)
            c1 = c2 * r.randint(2, 6)
            e = r.randint(1, 5)
            a = e + r.randint(1, 6)
            b.add(f"\\frac{{{mono_tex(Fr(c1), {'x': a})}}}{{{mono_tex(Fr(c2), {'x': e})}}}")
            if r.random() < 0.6:
                b.add(f"\\frac{{{c1}}}{{{c2}}}{mono_tex(Fr(1), {'x': f'{a}-{e}'})}")
            C, E = Fr(c1, c2), a - e
            slip = False
            if b.want("exponent_rule"):
                E = a // e if a % e == 0 and a // e != a - e else a + e
                slip = True
            elif b.want("arithmetic_error"):
                C += nonzero_delta(r)
                slip = True
            b.add(mono_tex(C, {"x": E}), err=slip)
        return
    # d3: two variables, powers of products and quotients, negative exponents
    if r.random() < 0.5:
        c, n = r.choice([2, 3, -2]), r.choice([2, 3])
        a, bb = r.randint(1, 4), r.randint(1, 3)
        cn = c ** n
        e = r.choice([k for k in (1, 2, 3, 4, 6, 8, 9) if cn % k == 0])
        p, q = r.randint(1, a * n), r.randint(1, bb * n)
        b.add(f"\\frac{{({mono_tex(Fr(c), {'x': a, 'y': bb})})^{n}}}{{{mono_tex(Fr(e), {'x': p, 'y': q})}}}")
        C, A, B = Fr(cn), a * n, bb * n
        slip = False
        if b.want("exponent_rule"):
            if r.random() < 0.5:
                A, B = a + n, bb + n
            else:
                C = Fr(c)
            slip = True
        elif c < 0 and n % 2 == 0 and b.want("sign_error"):
            C = -C
            slip = True
        b.add(f"\\frac{{{mono_tex(C, {'x': A, 'y': B})}}}{{{mono_tex(Fr(e), {'x': p, 'y': q})}}}", err=slip)
        if b.want("arithmetic_error"):
            b.add(mono_tex(C / e + nonzero_delta(r), {"x": A - p, "y": B - q}), err=True)
            return
        if r.random() < 0.5:
            b.add(mono_tex(C / e, {"x": f"{A}-{p}", "y": f"{B}-{q}"}))
        b.add(mono_tex(C / e, {"x": A - p, "y": B - q}))
        return
    a, bb, c, dd = r.randint(1, 5), r.randint(1, 5), r.randint(1, 4), r.randint(1, 4)
    b.add(f"\\frac{{{mono_tex(Fr(1), {'x': -a, 'y': bb})}}}{{{mono_tex(Fr(1), {'x': c, 'y': -dd})}}}")
    X_e, Y_e = -a - c, bb + dd
    slip = False
    if b.want("sign_error"):
        Y_e = bb - dd
        slip = True
        if Y_e == bb + dd:
            raise GenFail("same")
    elif b.want("exponent_rule"):
        X_e = -a + c
        slip = True
        if X_e == -a - c:
            raise GenFail("same")
    if not slip and r.random() < 0.6:
        b.add(mono_tex(Fr(1), {"x": f"-{a}-{c}", "y": f"{bb}-(-{dd})"}))
    b.add(mono_tex(Fr(1), {"x": X_e, "y": Y_e}), err=slip)
    num_e = {"y": Y_e} if Y_e > 0 else {}
    den_e = {"x": -X_e} if X_e < 0 else {}
    num_x = {"x": X_e} if X_e > 0 else {}
    den_y = {"y": -Y_e} if Y_e < 0 else {}
    top = mono_tex(Fr(1), {**num_x, **num_e}) if (num_x or num_e) else "1"
    bot = mono_tex(Fr(1), {**den_e, **den_y}) if (den_e or den_y) else ""
    if bot:
        b.add(f"\\frac{{{top}}}{{{bot}}}")


def paren(c: int) -> str:
    return f"({c})" if c < 0 else str(c)


# ---------------------------------------------------------------- radicals


def rad_tex(c: int, m: int) -> str:
    if m == 1:
        return str(c)
    if c == 1:
        return f"\\sqrt{{{m}}}"
    if c == -1:
        return f"-\\sqrt{{{m}}}"
    return f"{c}\\sqrt{{{m}}}"


def rad_sum(terms: list[tuple[int, int]]) -> str:
    return join_signed([rad_tex(c, m) for c, m in terms if c != 0])


SQUAREFREE = [2, 3, 5, 6, 7, 10, 11]


def radicals(b: Builder, d: int) -> None:
    r = b.rng
    if d == 1:
        k, m = r.randint(2, 9), r.choice(SQUAREFREE)
        n = k * k * m
        c0 = r.choice([1, 1, 1, 2, 3])
        b.add(rad_tex(c0, n))
        _simplify_one(b, c0, k, m, allow_two_stage=True)
        return
    if d == 2:
        m = r.choice(SQUAREFREE)
        k1, k2 = r.sample([1, 2, 3, 4, 5], 2)
        if k1 == 1 and k2 == 1:
            raise GenFail("nothing")
        unlike = r.random() < 0.3
        m2 = r.choice([s for s in SQUAREFREE if s != m]) if unlike else m
        c1, c2 = 1, r.choice([1, 1, -1, 2])
        n1, n2 = k1 * k1 * m, k2 * k2 * m2
        if n1 == 1 or n2 == 1:
            raise GenFail("integer")
        b.add(rad_sum([(c1, n1), (c2, n2)]))
        if abs(c2) == 1 and n1 + c2 * n2 > 1 and b.want("root_error"):
            total = n1 + c2 * n2
            b.add(f"\\sqrt{{{n1}{'+' if c2 > 0 else '-'}{n2}}}", err=True)
            b.add(f"\\sqrt{{{total}}}")
            kk, mm = sqrt_split(total)
            if kk > 1:
                b.add(rad_tex(kk, mm))
            return
        if r.random() < 0.5:
            b.add(join_signed([_sq_prod(c1, k1, m), _sq_prod(c2, k2, m2)]))
        t1, t2 = c1 * k1, c2 * k2
        if b.want("arithmetic_error"):
            t2 += r.choice([-1, 1])
            if t2 == 0:
                raise GenFail("zero")
            b.add(rad_sum([(t1, m), (t2, m2)]), err=True)
        else:
            b.add(rad_sum([(t1, m), (t2, m2)]))
        if unlike:
            if b.want("combine_like_terms"):
                b.add(rad_tex(t1 + t2, m + m2 if r.random() < 0.5 else m * m2), err=True)
            return
        if t1 + t2 != 0:
            b.add(rad_tex(t1 + t2, m))
        return
    if r.random() < 0.5:
        # product of radicals
        a, c = r.randint(2, 5), r.randint(2, 5)
        p, q = r.sample([2, 3, 5, 6, 10, 15], 2)
        b.add(f"{rad_tex(a, p)} \\cdot {rad_tex(c, q)}")
        coef = a * c
        if b.want("arithmetic_error"):
            coef += r.choice([-1, 1, 2])
            b.add(rad_tex(coef, p * q), err=True)
        else:
            b.add(rad_tex(coef, p * q))
        k, m = sqrt_split(p * q)
        if k == 1:
            raise GenFail("nothing to simplify")
        _simplify_one(b, coef, k, m, allow_two_stage=False, show_problem=False)
        return
    # three terms, two radicands
    m1, m2 = r.sample([2, 3, 5, 6, 7], 2)
    ks = [r.randint(2, 5), r.randint(2, 5), r.randint(1, 4)]
    signs = [1, r.choice([1, -1]), r.choice([1, -1])]
    rads = [(signs[0], ks[0] ** 2 * m1), (signs[1], ks[1] ** 2 * m2), (signs[2], ks[2] ** 2 * m1)]
    if any(n == 1 for _, n in rads):
        raise GenFail("integer")
    b.add(rad_sum(rads))
    simp = [(signs[0] * ks[0], m1), (signs[1] * ks[1], m2), (signs[2] * ks[2], m1)]
    if b.want("root_error"):
        i = r.randrange(3)
        simp[i] = (signs[i] * ks[i] ** 2, simp[i][1])
        b.add(rad_sum(simp), err=True)
    elif b.want("arithmetic_error"):
        i = r.randrange(3)
        simp[i] = (simp[i][0] + r.choice([-1, 1]), simp[i][1])
        if simp[i][0] == 0:
            raise GenFail("zero")
        b.add(rad_sum(simp), err=True)
    else:
        b.add(rad_sum(simp))
    if r.random() < 0.4:
        b.add(rad_sum([simp[0], simp[2], simp[1]]))
    final = [(simp[0][0] + simp[2][0], m1), simp[1]]
    final = [t for t in final if t[0] != 0]
    b.add(rad_sum(final))
    if len(final) == 2 and b.want("combine_like_terms"):
        b.add(rad_tex(final[0][0] + final[1][0], m1 if r.random() < 0.5 else m1 + m2), err=True)


def _sq_prod(c: int, k: int, m: int) -> str:
    if k == 1:
        return rad_tex(c, m)
    inner = f"\\sqrt{{{k * k} \\cdot {m}}}"
    if c == 1:
        return inner
    if c == -1:
        return "-" + inner
    return f"{c}{inner}"


def _simplify_one(b: Builder, c0: int, k: int, m: int, allow_two_stage: bool, show_problem: bool = True) -> None:
    """c0*sqrt(k^2 m) -> c0*k*sqrt(m), student style, with root/arithmetic slips."""
    r = b.rng
    n = k * k * m
    pre = "" if c0 == 1 else f"{c0}"
    # two-stage: first pull out a smaller square factor
    small = [f for f in range(2, k) if k % f == 0]
    if allow_two_stage and small and r.random() < 0.4:
        f = r.choice(small)
        b.add(f"{pre}\\sqrt{{{f * f} \\cdot {n // (f * f)}}}")
        b.add(rad_tex(c0 * f, n // (f * f)))
        c0, k = c0 * f, k // f
        pre = f"{c0}"
    if b.want("arithmetic_error"):
        wrong_m = r.choice([q for q in SQUAREFREE + [13, 14, 15] if q != m])
        b.add(f"{pre}\\sqrt{{{k * k} \\cdot {wrong_m}}}", err=True)
        if r.random() < 0.5:
            b.add(f"{pre}\\sqrt{{{k * k}}} \\cdot \\sqrt{{{wrong_m}}}")
        b.add(rad_tex(c0 * k, wrong_m))
        return
    b.add(f"{pre}\\sqrt{{{k * k} \\cdot {m}}}")
    if b.want("root_error"):
        b.add(rad_tex(c0 * k * k, m), err=True)
        return
    if r.random() < 0.5:
        b.add(f"{pre}\\sqrt{{{k * k}}} \\cdot \\sqrt{{{m}}}")
    if c0 != 1 and r.random() < 0.5:
        b.add(f"{c0} \\cdot {k}\\sqrt{{{m}}}")
    b.add(rad_tex(c0 * k, m))


# ---------------------------------------------------------------- polynomials over x for rational / factoring


def P(*coefs: int) -> list[Term]:
    """P(1, -3) = x - 3; P(1, 0, -4) = x^2 - 4 (highest degree first)."""
    deg = len(coefs) - 1
    out = []
    for i, c in enumerate(coefs):
        if c:
            e = deg - i
            out.append((Fr(c), "" if e == 0 else "x" if e == 1 else f"x^{e}"))
    return out


def pmul(*polys: list[Term]) -> list[Term]:
    out = [(Fr(1), "")]
    for p in polys:
        out = by_degree(poly_mul(out, p))
    return out


def fac_tex(g: int, factors: list[list[Term]], gx: str = "") -> str:
    """g * x-part * product of (factor)."""
    head = "" if g == 1 and not gx else "-" if g == -1 and not gx else coef_mono(Fr(g), gx)
    body = "".join(f"({poly(f)})" for f in factors)
    if not body:
        return head or "1"
    return head + body


def frac_tex(top: str, bot: str) -> str:
    return f"\\frac{{{top}}}{{{bot}}}"




def rational(b: Builder, d: int) -> None:
    r = b.rng
    if d == 1:
        kind = r.choice(["gcf", "xgcf", "ratio"])
        if kind == "gcf":
            k = r.randint(2, 6)
            p = _nz(b, -9, 9)
            a = r.choice([1, 1, 2])
            if gcd(a, abs(p)) != 1:
                raise GenFail("gcd")
            inner = P(a, p)
            b.add(frac_tex(poly(pmul([(Fr(k), "")], inner)), str(k)))
            if b.want("fraction_error"):
                # cancels the common factor against the first term only
                b.add(poly([(Fr(a), "x"), (Fr(k * p), "")]), err=True)
                return
            b.add(frac_tex(fac_tex(k, [inner]), str(k)))
            b.add(poly(inner))
        elif kind == "xgcf":
            p = _nz(b, -9, 9)
            inner = P(1, p)
            b.add(frac_tex(poly(pmul(P(1, 0), inner)), "x"))
            if b.want("fraction_error"):
                # cancels x against the x^2 term only: x + px
                b.add(poly([(Fr(1), "x"), (Fr(p), "x")]), err=True)
                if 1 + p != 0:
                    b.add(poly([(Fr(1 + p), "x")]))
                return
            b.add(frac_tex(fac_tex(1, [inner], "x"), "x"))
            b.add(poly(inner))
        else:
            k, m = r.sample([2, 3, 4, 5, 6], 2)
            p = _nz(b, -8, 8)
            inner = P(1, p)
            b.add(frac_tex(poly(pmul([(Fr(k), "")], inner)), poly(pmul([(Fr(m), "")], inner))))
            b.add(frac_tex(fac_tex(k, [inner]), fac_tex(m, [inner])))
            b.add(num(Fr(k, m)))
        return
    # d2 / d3: common linear factor (x - c), other factors (x - s) / (x - t)
    c, s, t = r.sample([v for v in range(-7, 8) if v != 0], 3)
    g = r.choice([2, 3, 4]) if d == 3 else 1
    common, ftop, fbot = P(1, -c), P(1, -s), P(1, -t)
    top_poly = pmul([(Fr(g), "")], ftop, common)
    bot_poly = pmul(fbot, common)
    b.add(frac_tex(poly(top_poly), poly(bot_poly)))
    if b.want("fraction_error"):
        # cancels the x^2 terms as if they were factors
        top_rest = [t_ for t_ in top_poly if t_[1] != "x^2"]
        bot_rest = [t_ for t_ in bot_poly if t_[1] != "x^2"]
        if g != 1 or not top_rest or not bot_rest:
            raise GenFail("form")
        b.add(frac_tex(poly(top_rest), poly(bot_rest)), err=True)
        return
    top_f, bot_f = [ftop, common], [common, fbot]
    if r.random() < 0.5:
        top_f = [common, ftop]
    if g != 1 and r.random() < 0.6:
        b.add(frac_tex(fac_tex(g, [pmul(ftop, common)]), fac_tex(1, bot_f)))
    slip = False
    if b.want("factoring_error"):
        bad = P(1, s)  # sign slip on the factor that survives
        top_f = [bad if f is ftop else f for f in top_f]
        ftop = bad
        slip = True
    b.add(frac_tex(fac_tex(g, top_f), fac_tex(1, bot_f)), err=slip)
    top_s = fac_tex(g, [ftop]) if g != 1 else poly(ftop)
    b.add(frac_tex(top_s, poly(fbot)))
    if g != 1 and r.random() < 0.6:
        expanded = pmul([(Fr(g), "")], ftop)
        if b.want("distribution_error"):
            expanded = [expanded[0], ftop[1]] if len(ftop) > 1 else expanded
            b.add(frac_tex(poly(expanded), poly(fbot)), err=True)
            return
        b.add(frac_tex(poly(expanded), poly(fbot)))
        return
    if b.want("fraction_error"):
        # cancels the x terms of the remaining binomials
        a_c, b_c = ftop[-1][0] * g, fbot[-1][0]
        if len(ftop) < 2 or len(fbot) < 2:
            raise GenFail("form")
        b.add(frac_tex(num(a_c), num(b_c)), err=True)
        b.add(num(a_c / b_c))


# ---------------------------------------------------------------- factoring


def factoring(b: Builder, d: int) -> None:
    r = b.rng
    if d == 1:
        kind = r.choice(["gcf", "gcfx", "trin", "dos"])
        if kind in ("gcf", "gcfx"):
            k = r.randint(2, 7)
            a, p = r.randint(1, 5), _nz(b, -9, 9)
            if gcd(a, abs(p)) != 1 or (a == 1 and kind == "gcf"):
                raise GenFail("gcd")
            gx = "x" if kind == "gcfx" else ""
            inner = P(a, p)
            full = pmul([(Fr(k), gx)], inner) if gx else pmul([(Fr(k), "")], inner)
            b.add(poly(full))
            g_s = coef_mono(Fr(k), gx)
            b.add(join_signed([f"{g_s} \\cdot {coef_mono(c, m)}" if c > 0 else f"-{g_s} \\cdot {coef_mono(-c, m)}"
                               for c, m in inner]))
            _gcf_final(b, k, gx, inner)
        elif kind == "trin":
            s, t = r.sample([v for v in range(-9, 10) if v != 0], 2)
            _monic_trinomial(b, s, t)
        else:
            rr = r.randint(2, 11)
            b.add(poly(P(1, 0, -rr * rr)))
            b.add(f"x^2-{rr}^2")
            if b.want("factoring_error"):
                b.add(fac_tex(1, [P(1, -rr), P(1, -rr)]), err=True)
                return
            b.add(fac_tex(1, [P(1, -rr), P(1, rr)]))
        return
    if d == 2:
        k = r.randint(2, 5)
        if r.random() < 0.5:
            s, t = r.sample([v for v in range(-7, 8) if v != 0], 2)
            inner = pmul(P(1, s), P(1, t))
            if len(inner) < 3:
                raise GenFail("no middle term")
            b.add(poly(pmul([(Fr(k), "")], inner)))
            if b.want("dropped_term"):
                b.add(fac_tex(k, [inner[:2]]), err=True)
                b.add(fac_tex(1, [P(1, inner[1][0].numerator)], gx=f"{k}x" if k != 1 else "x"))
                return
            b.add(fac_tex(k, [inner]))
            _finish_pair(b, k, s, t)
        else:
            rr = r.randint(2, 9)
            b.add(poly(P(k, 0, -k * rr * rr)))
            b.add(fac_tex(k, [P(1, 0, -rr * rr)]))
            if b.want("factoring_error"):
                b.add(fac_tex(k, [P(1, -rr), P(1, -rr)]), err=True)
                return
            b.add(fac_tex(k, [P(1, -rr), P(1, rr)]))
        return
    if r.random() < 0.6:
        # grouping: (p x + q)(u x + v), a = p u >= 2
        p, u = r.choice([(1, 2), (2, 1), (1, 3), (3, 1), (2, 3), (3, 2), (1, 5), (2, 5)])
        q, v = _nz(b, -5, 5), _nz(b, -5, 5)
        if gcd(p, abs(q)) != 1 or gcd(u, abs(v)) != 1 or p * v == q * u:
            raise GenFail("degenerate")
        full = pmul(P(p, q), P(u, v))
        if len(full) < 3:
            raise GenFail("no middle")
        b.add(poly(full))
        m1, m2 = p * v, q * u  # split middle term: p u x^2 + p v x + q u x + q v
        if b.want("sign_error"):
            b.add(poly([(Fr(p * u), "x^2"), (Fr(-m1), "x"), (Fr(-m2), "x"), (Fr(q * v), "")]), err=True)
            v, q = -v, -q
        else:
            b.add(poly([(Fr(p * u), "x^2"), (Fr(m1), "x"), (Fr(m2), "x"), (Fr(q * v), "")]))
        # px(ux+v) + q(ux+v)
        grp = join_signed([f"{coef_mono(Fr(p), 'x')}({poly(P(u, v))})",
                           f"{num(q)}({poly(P(u, v))})"])
        b.add(grp)
        if b.want("factoring_error"):
            b.add(fac_tex(1, [P(p, -q), P(u, v)]), err=True)
            return
        b.add(fac_tex(1, [P(p, q), P(u, v)]))
        return
    s, t = r.sample([v for v in range(-6, 7) if v != 0], 2)
    inner = pmul(P(1, s), P(1, t))
    if len(inner) < 3:
        raise GenFail("no middle term")
    full = pmul([(Fr(1), "x")], inner)
    b.add(poly(full))
    if b.want("dropped_term"):
        b.add(fac_tex(1, [inner[:2]], gx="x"), err=True)
        b.add(fac_tex(1, [P(1, inner[1][0].numerator)], gx="x^2"))
        return
    b.add(fac_tex(1, [inner], gx="x"))
    _finish_pair(b, 1, s, t, gx="x")


def _gcf_final(b: Builder, k: int, gx: str, inner: list[Term]) -> None:
    if b.want("factoring_error"):
        # did not divide the second term by the common factor
        wrong = [inner[0], (inner[1][0] * k, inner[1][1])]
        b.add(fac_tex(k, [wrong], gx), err=True)
        return
    if b.want("sign_error"):
        b.add(fac_tex(k, [[inner[0], (-inner[1][0], inner[1][1])]], gx), err=True)
        return
    if b.want("arithmetic_error"):
        b.add(fac_tex(k, [[inner[0], (inner[1][0] + nonzero_delta(b.rng), inner[1][1])]], gx), err=True)
        return
    b.add(fac_tex(k, [inner], gx))


def _finish_pair(b: Builder, k: int, s: int, t: int, gx: str = "") -> None:
    """k * (x^2 + (s+t)x + st) -> k (x+s)(x+t), with a factoring/sign slip."""
    if b.want("factoring_error"):
        b.add(fac_tex(k, [P(1, -s), P(1, -t)], gx), err=True)
        return
    if b.want("sign_error"):
        b.add(fac_tex(k, [P(1, -s), P(1, t)], gx), err=True)
        return
    b.add(fac_tex(k, [P(1, s), P(1, t)], gx))


def _monic_trinomial(b: Builder, s: int, t: int) -> None:
    """x^2 + (s+t)x + st by splitting the middle term and grouping."""
    if s + t == 0:
        raise GenFail("no middle term")
    b.add(poly(pmul(P(1, s), P(1, t))))
    if b.want("sign_error"):
        b.add(poly([(Fr(1), "x^2"), (Fr(-s), "x"), (Fr(-t), "x"), (Fr(s * t), "")]), err=True)
        s, t = -s, -t
    else:
        b.add(poly([(Fr(1), "x^2"), (Fr(s), "x"), (Fr(t), "x"), (Fr(s * t), "")]))
    b.add(join_signed([f"x({poly(P(1, s))})", f"{num(t)}({poly(P(1, s))})"]))
    if b.want("factoring_error"):
        b.add(fac_tex(1, [P(1, -t), P(1, s)]), err=True)
        return
    b.add(fac_tex(1, [P(1, t), P(1, s)]))
