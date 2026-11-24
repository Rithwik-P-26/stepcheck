"""Arithmetic with order of operations (integers, negatives, powers, fractions), one reduction per line."""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction as Fr

from evals.gen.core import Builder, GenFail, lcm, nonzero_delta, num

PREC = {"+": 1, "-": 1, "*": 2, "/": 2, "^": 3}


@dataclass
class N:
    v: Fr
    disp: str | None = None


@dataclass
class Op:
    op: str
    l: N | Op
    r: N | Op
    style: dict = field(default_factory=dict)


Node = N | Op


def render(node: Node, mul: str, lead: bool = True) -> str:
    if isinstance(node, N):
        s = node.disp or num(node.v)
        return s if lead or node.v >= 0 else f"({s})"
    p = PREC[node.op]
    if node.op == "^":
        base = render(node.l, mul, lead=False)
        if isinstance(node.l, Op) or (isinstance(node.l, N) and (node.l.v.denominator != 1 or node.l.v < 0)):
            if not base.startswith("("):
                base = f"({base})"
        e = render(node.r, mul)
        return f"{base}^{e}" if len(e) == 1 else f"{base}^{{{e}}}"
    ls = render(node.l, mul, lead)
    if isinstance(node.l, Op) and PREC[node.l.op] < p:
        ls = f"({render(node.l, mul)})"
    rs = render(node.r, mul, lead=False)
    if isinstance(node.r, Op) and (PREC[node.r.op] < p or (PREC[node.r.op] == p and node.op in "-/")):
        rs = f"({render(node.r, mul)})"
    if node.op == "*":
        if node.style.get("implicit") and rs.startswith("(") and isinstance(node.l, N) and node.l.v > 0 \
                and node.l.v.denominator == 1:
            return f"{ls}{rs}"
        return f"{ls} {mul} {rs}"
    if node.op == "/":
        return f"{ls} \\div {rs}"
    return f"{ls}{node.op}{rs}"


def value(node: Node) -> Fr:
    if isinstance(node, N):
        return node.v
    a, c = value(node.l), value(node.r)
    if node.op == "+":
        return a + c
    if node.op == "-":
        return a - c
    if node.op == "*":
        return a * c
    if node.op == "/":
        return a / c
    return a ** int(c)


def candidates(node: Node, parent: Op | None = None, is_right: bool = False) -> list[tuple[int, Op]]:
    """Operations ready to evaluate, with PEMDAS priority: 0 brackets, 1 powers, 2 x/÷, 3 +/-."""
    if isinstance(node, N):
        return []
    if isinstance(node.l, N) and isinstance(node.r, N):
        bracketed = parent is not None and (
            parent.op == "^" or PREC[node.op] < PREC[parent.op]
            or (PREC[node.op] == PREC[parent.op] and is_right and parent.op in "-/"))
        prio = 0 if bracketed else {"^": 1, "*": 2, "/": 2, "+": 3, "-": 3}[node.op]
        return [(prio, node)]
    return candidates(node.l, node) + candidates(node.r, node, True)


def replace(node: Node, target: Op, new: Node) -> Node:
    if node is target:
        return new
    if isinstance(node, Op):
        return Op(node.op, replace(node.l, target, new), replace(node.r, target, new), node.style)
    return node


def reduce_node(b: Builder, node: Op) -> tuple[Fr, bool]:
    """Value the student writes for one operation, possibly with an injected slip."""
    a, c = node.l.v, node.r.v
    v = value(node)
    if node.op == "^":
        if a < 0 and int(c) % 2 == 0 and b.want("sign_error"):
            return -v, True
        if a > 1 and a.denominator == 1 and a * c != v and b.want("exponent_rule"):
            return a * c, True
        return v, False
    fracs = a.denominator != 1 or c.denominator != 1
    if node.op in "+-" and fracs and a.denominator != c.denominator and b.want("fraction_error"):
        sgn = 1 if node.op == "+" else -1
        wrong = Fr(a.numerator + sgn * c.numerator, a.denominator + c.denominator)
        if wrong == v:
            raise GenFail("fraction slip coincides")
        return wrong, True
    if node.op == "/" and c.denominator != 1 and b.want("fraction_error"):
        wrong = a * c
        if wrong == v:
            raise GenFail("coincide")
        return wrong, True
    neg_case = (node.op == "-" and v < 0) or (node.op in "*/" and (a < 0) != (c < 0) and v != 0)
    if neg_case and b.want("sign_error"):
        return -v, True
    if b.want("arithmetic_error"):
        if fracs:
            return v + Fr(nonzero_delta(b.rng), v.denominator), True
        return v + nonzero_delta(b.rng), True
    return v, False


def run(b: Builder, tree: Node) -> None:
    mul = b.rng.choice(["\\cdot", "\\cdot", "\\times"])
    b.add(render(tree, mul))
    while isinstance(tree, Op):
        cands = sorted(candidates(tree), key=lambda t: t[0])  # stable: leftmost first within a priority
        prio, node = cands[0]
        a, c = node.l, node.r
        # common-denominator line before adding/subtracting unlike fractions
        if node.op in "+-" and (a.v.denominator != 1 or c.v.denominator != 1) and a.v.denominator != c.v.denominator \
                and not a.disp and b.chance(0.6):
            L = lcm(a.v.denominator, c.v.denominator)
            na, nc = a.v * L, c.v * L
            slip = b.want("fraction_error")
            if slip:  # rewrites the denominators but forgets to scale one numerator
                which = b.rng.choice(["a", "c"]) if a.v.denominator != L and c.v.denominator != L else (
                    "a" if a.v.denominator != L else "c")
                if which == "a":
                    na = a.v.numerator
                else:
                    nc = c.v.numerator
            a2 = N(Fr(int(na), L), f"\\frac{{{int(na)}}}{{{L}}}" if na >= 0 else f"-\\frac{{{-int(na)}}}{{{L}}}")
            c2 = N(Fr(int(nc), L), f"\\frac{{{int(nc)}}}{{{L}}}" if nc >= 0 else f"-\\frac{{{-int(nc)}}}{{{L}}}")
            new = Op(node.op, a2, c2, node.style)
            tree = replace(tree, node, new)
            b.add(render(tree, mul), err=slip)
            node = new
            # same-denominator add: numerators over L
            v = value(node)
            if b.want("arithmetic_error"):
                v = v + Fr(nonzero_delta(b.rng), L)
                tree = replace(tree, node, N(v))
                b.add(render(tree, mul), err=True)
            else:
                tree = replace(tree, node, N(v))
                b.add(render(tree, mul))
            continue
        v, slip = reduce_node(b, node)
        tree = replace(tree, node, N(v))
        # sometimes also do a second independent operation of the same depth on the same line
        if not slip and b.chance(0.3):
            more = [n for p, n in candidates(tree) if p == prio and n.op in "*/^" and n.op == node.op]
            if more:
                v2, slip2 = reduce_node(b, more[0])
                tree = replace(tree, more[0], N(v2))
                b.add(render(tree, mul), err=slip2)
                continue
        b.add(render(tree, mul), err=slip)


def _n(v: int | Fr) -> N:
    return N(Fr(v))


def _f(b: Builder, dens: list[int]) -> N:
    q = b.rng.choice(dens)
    p = b.rng.choice([p for p in range(1, 2 * q) if Fr(p, q).denominator == q])
    return N(Fr(p, q))


def arithmetic(b: Builder, d: int) -> None:
    r = b.rng
    ri = r.randint
    imp = {"implicit": r.random() < 0.4}
    if d == 1:
        kind = r.choice(["a", "b", "c", "f", "e"])
        if kind == "a":
            t = Op("+", _n(ri(2, 20)), Op("*", _n(ri(2, 9)), _n(ri(2, 9))))
        elif kind == "b":
            t = Op("-", Op("*", _n(ri(2, 9)), _n(ri(2, 9))), Op("*", _n(ri(2, 9)), _n(ri(2, 9))))
        elif kind == "c":
            t = Op("-", Op("*", Op("+", _n(ri(1, 9)), _n(ri(1, 9))), _n(ri(2, 6)), imp), _n(ri(2, 30)))
            t.l.style = {}
        elif kind == "f":
            t = Op("+", _f(b, [2, 3, 4, 5]), _f(b, [3, 4, 6, 8]))
            if t.l.v.denominator == t.r.v.denominator:
                raise GenFail("same denominators")
        else:
            t = Op("+", _n(ri(2, 15)), Op("*", Op("^", _n(ri(2, 5)), _n(ri(2, 3))), _n(ri(2, 4))))
    elif d == 2:
        kind = r.choice(["d", "e", "g", "h"])
        if kind == "d":
            c, dd = r.sample(range(1, 10), 2)
            t = Op("+", _n(ri(2, 15)), Op("*", _n(ri(2, 5)), Op("^", Op("-", _n(c), _n(dd)), _n(2))))
        elif kind == "e":
            a, bb = ri(5, 15), ri(1, 4)
            sq = (a - bb) ** 2
            divs = [k for k in range(2, 10) if sq % k == 0]
            if not divs:
                raise GenFail("no divisor")
            t = Op("+", Op("/", Op("^", Op("-", _n(a), _n(bb)), _n(2)), _n(r.choice(divs))), _n(ri(1, 12)))
        elif kind == "g":
            c = ri(1, 6)
            t = Op("-", _n(ri(2, 20)), Op("*", _n(ri(2, 7)), Op("-", _n(c), _n(c + ri(1, 8))), imp))
        else:
            t = Op("*", Op("-", _f(b, [2, 3, 4]), _f(b, [3, 5, 6])), _n(r.choice([6, 12, 10, 4])))
            if t.l.l.v.denominator == t.l.r.v.denominator:
                raise GenFail("same denominators")
    else:
        kind = r.choice(["i", "j", "k", "l"])
        if kind == "i":
            c = ri(1, 5)
            dd = c + ri(1, 3)
            cube = (c - dd) ** 3
            bb = ri(2, 4)
            divs = [k for k in range(2, 9) if (bb * cube) % k == 0]
            t = Op("-", Op("^", _n(ri(2, 6)), _n(2)),
                   Op("/", Op("*", _n(bb), Op("^", Op("-", _n(c), _n(dd)), _n(3)), imp), _n(r.choice(divs))))
        elif kind == "j":
            t = Op("+", _f(b, [2, 3, 4, 5]), Op("*", _f(b, [3, 4, 5]), _f(b, [2, 3, 7])))
        elif kind == "k":
            a, bb = ri(4, 12), ri(1, 3)
            sq = (a - bb) ** 2
            divs = [k for k in range(2, 10) if sq % k == 0]
            if not divs:
                raise GenFail("no divisor")
            e = ri(1, 5)
            t = Op("-", Op("/", Op("^", Op("-", _n(a), _n(bb)), _n(2)), _n(r.choice(divs))),
                   Op("*", _n(ri(2, 6)), Op("-", _n(e), _n(e + ri(1, 6))), imp))
        else:
            t = Op("+", Op("/", _n(ri(2, 12)), _f(b, [3, 4, 5])), _f(b, [2, 3, 6]))
    if abs(value(t)) > 2000:
        raise GenFail("too big")
    run(b, t)
