"""Local ParsedStep builder for the equivalence tests (independent of parse.py, so these tests run alone).

Syntax: ASCII sympy-ish math with implicit multiplication and ``^``; one relation (= < <= > >=);
solution lists as ``x = 2 or x = -3``, ``x = 2, -3`` or ``x = 1 +- sqrt(2)`` (lhs must be the same
expression in every alternative).
"""

from __future__ import annotations

import re

import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

from stepcheck.mathcore.types import ParsedStep

_T = standard_transformations + (implicit_multiplication_application, convert_xor)
_REL_RE = re.compile(r"(<=|>=|<|>|=)")
_LOCALS = {name: sp.Symbol(name) for name in ("x", "y", "z", "a", "b", "c", "h", "t", "n", "A", "E", "S", "N", "Q")}
_LOCALS.update({"sqrt": sp.sqrt, "abs": sp.Abs, "exp": sp.exp, "log": sp.log, "pi": sp.pi, "cbrt": sp.cbrt})


def expr(text: str, evaluate: bool = True) -> sp.Expr:
    return parse_expr(text, local_dict=dict(_LOCALS), transformations=_T, evaluate=evaluate)


def _pm(text: str) -> list[str]:
    """'a +- b' -> ['(a) + (b)', '(a) - (b)']; the +- must be at the top level (not inside brackets)."""
    if "+-" not in text:
        return [text]
    head, tail = text.split("+-", 1)
    assert head.count("(") == head.count(")"), f"+- inside brackets is not supported: {text!r}"
    head = head.strip() or "0"
    return [f"({head}) + ({tail})", f"({head}) - ({tail})"]


def P(text: str, evaluate: bool = True) -> ParsedStep:
    """Build a ParsedStep the way parse_step is specified to (solution lists -> FiniteSet)."""
    parts = _REL_RE.split(text, maxsplit=1)
    if len(parts) == 1:
        e = expr(text, evaluate)
        return ParsedStep(raw=text, normalized=text, kind="expr", lhs=e, symbols=tuple(sorted(e.free_symbols, key=str)))
    lhs_txt, rel, rhs_txt = (p.strip() for p in parts)
    alternatives = [a.strip() for a in re.split(r"\bor\b|,", rhs_txt)]
    rhs_items: list[str] = []
    for alt in alternatives:
        if "=" in alt:
            left, right = (s.strip() for s in alt.split("=", 1))
            assert left.replace(" ", "") == lhs_txt.replace(" ", ""), f"mixed left sides in {text!r}"
            alt = right
        rhs_items.extend(_pm(alt))
    lhs = expr(lhs_txt, evaluate)
    if rel == "=" and len(rhs_items) > 1:
        rhs: sp.Basic = sp.FiniteSet(*[expr(r) for r in rhs_items])
        warnings = ["solution_set"]
    else:
        rhs = expr(rhs_items[0], evaluate)
        warnings = []
    syms = lhs.free_symbols | rhs.free_symbols
    kind = "eq" if rel == "=" else "ineq"
    return ParsedStep(
        raw=text, normalized=text, kind=kind, lhs=lhs, rhs=rhs, rel=rel,  # type: ignore[arg-type]
        symbols=tuple(sorted(syms, key=str)), warnings=warnings,
    )


def unsupported(text: str = "the answer is blue") -> ParsedStep:
    return ParsedStep(raw=text, normalized="", kind="unsupported", reason="test")
