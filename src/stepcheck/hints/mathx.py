"""Small, safe math helpers for the hint leak guard.

Everything here works on short snippets pulled out of free text (LLM hints, templates), so it is
deliberately strict: a snippet is only handed to sympy after a character whitelist, and any failure
returns ``None`` instead of raising.

The heavy-duty parser lives in ``stepcheck.mathcore.parse`` (owned by another module). When it is
importable we use its ``normalize_math_text`` / ``parse_step``; otherwise a local minimal normalizer
is used. ``normalize`` and ``parse_full_step`` are the two swap points.
"""

from __future__ import annotations

import logging
import re
import string
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Callable, Optional

import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

from stepcheck.mathcore.types import ParsedStep

log = logging.getLogger(__name__)

_TRANSFORMS = standard_transformations + (implicit_multiplication_application, convert_xor)
_MAX_SNIPPET = 120
# After normalization a snippet may only contain these characters (no quotes, underscores, brackets
# or attribute access), which keeps sympy's eval-based parser safe on untrusted text.
_SAFE = re.compile(r"^[0-9a-zA-Z+\-*/^().=<>, ]*$")
_REL_SPLIT = re.compile(r"(<=|>=|=|<|>)")


@lru_cache(maxsize=1)
def _globals() -> dict[str, Any]:
    g: dict[str, Any] = {}
    exec("from sympy import *", g)  # noqa: S102 - constant string, standard sympy idiom
    return g


@lru_cache(maxsize=1)
def _locals() -> dict[str, Any]:
    loc: dict[str, Any] = {c: sp.Symbol(c) for c in string.ascii_letters}
    loc.update({"sqrt": sp.sqrt, "pi": sp.pi})
    return loc


# ---- normalization ---------------------------------------------------------------------------

_UNICODE = {
    "×": "*", "÷": "/", "−": "-", "–": "-", "—": "-", "·": "*", "⋅": "*",
    "²": "^2", "³": "^3", "√": "sqrt", "π": "pi", "≤": "<=", "≥": ">=",
}
_LATEX_SIMPLE = [
    (r"\\left|\\right|\\displaystyle", ""),
    (r"\\[,;:! ]|\\quad|\\qquad", " "),
    (r"\\cdot|\\times|\\ast", "*"),
    (r"\\div", "/"),
    (r"\\leq?(?![a-z])|\\leqslant", "<="),
    (r"\\geq?(?![a-z])|\\geqslant", ">="),
    (r"\\lt(?![a-z])", "<"),
    (r"\\gt(?![a-z])", ">"),
    (r"\\pi(?![a-z])", "pi"),
    (r"\\text\{\s*or\s*\}|\\(?:text|mathrm)\{\s*and\s*\}", " or "),
]
_FRAC = re.compile(r"\\[dt]?frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}")
_SQRT_N = re.compile(r"\\sqrt\s*\[([^\[\]]*)\]\s*\{([^{}]*)\}")
_SQRT = re.compile(r"\\sqrt\s*\{([^{}]*)\}")


def _local_normalize(text: str) -> str:
    """Minimal LaTeX/unicode/ASCII -> sympy ASCII. Returns "" when it gives up."""
    s = text.strip().strip("$").strip()
    for k, v in _UNICODE.items():
        s = s.replace(k, v)
    for pat, rep in _LATEX_SIMPLE:
        s = re.sub(pat, rep, s)
    for _ in range(6):  # innermost-first rewriting handles a few levels of nesting
        new = _FRAC.sub(r"((\1)/(\2))", s)
        new = _SQRT_N.sub(r"((\2)^(1/(\1)))", new)
        new = _SQRT.sub(r"sqrt(\1)", new)
        if new == s:
            break
        s = new
    s = s.replace("{", "(").replace("}", ")")
    if "\\" in s:
        return ""
    s = s.replace("**", "^")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _external_normalize() -> Optional[Callable[[str], str]]:
    try:
        from stepcheck.mathcore.parse import normalize_math_text  # type: ignore[attr-defined]
    except Exception:  # module not written yet / broken: use local fallback
        return None
    return normalize_math_text


def _safe(out: str) -> str:
    if not out or len(out) > _MAX_SNIPPET or not _SAFE.match(out):
        return ""
    if re.search(r"[a-zA-Z]\.|\.[a-zA-Z(]|\.\.", out):
        return ""  # only decimal points are allowed, never attribute access
    return out


def normalize(text: str) -> str:
    """Normalize a snippet to whitelisted sympy ASCII ("" if hopeless). Swap point #1.

    The local normalizer goes first (it is tuned for short snippets and keeps the guard's behaviour
    stable); ``mathcore.parse.normalize_math_text`` is tried for LaTeX the local one cannot handle.
    """
    out = _safe(_local_normalize(text))
    if out:
        return out
    ext = _external_normalize()
    if ext is None:
        return ""
    try:
        return _safe(ext(text).replace("**", "^"))
    except Exception:
        log.debug("external normalize failed on %r", text, exc_info=True)
        return ""


# ---- parsing ---------------------------------------------------------------------------------


def _parse_side(s: str, evaluate: bool) -> Optional[sp.Expr]:
    s = s.strip()
    if not s:
        return None
    try:
        e = parse_expr(s, local_dict=_locals(), global_dict=_globals(),
                       transformations=_TRANSFORMS, evaluate=evaluate)
    except Exception:
        return None
    return e if isinstance(e, sp.Expr) else None


_MAX_EXPONENT = 1000
_MAX_SMALL = 1e6


def _small_value(e: sp.Basic) -> Optional[float]:
    """Float value of a number-only tree, or None when any part gets big (never builds a big integer)."""
    try:
        if e.is_Number or e.is_NumberSymbol:
            v = float(e)
        elif e.is_Add or e.is_Mul:
            parts = [_small_value(a) for a in e.args]
            if any(p is None for p in parts):
                return None
            v = 0.0 if e.is_Add else 1.0
            for p in parts:
                v = v + p if e.is_Add else v * p  # type: ignore[operator]
        elif e.is_Pow:
            b, x = _small_value(e.base), _small_value(e.exp)
            if b is None or x is None or abs(x) > 64:
                return None
            v = abs(b) ** x if b else 0.0
        else:
            return None
    except (TypeError, ValueError, OverflowError, ZeroDivisionError):
        return None
    return v if abs(v) <= _MAX_SMALL else None


def has_huge_power(text: str) -> bool:
    """A power tower or a huge exponent (9^9^9, 2^100000): evaluating it could block for minutes."""
    norm = normalize(text)
    if "^" not in norm:
        return False
    for piece in re.split(r"\bor\b|,|<=|>=|=|<|>", norm):
        e = _parse_side(piece, False)
        if e is None:
            continue
        for p in sp.preorder_traversal(e):
            if p.is_Pow and not p.exp.free_symbols:
                v = _small_value(p.exp)
                if v is None or abs(v) > _MAX_EXPONENT:
                    return True
    return False


@dataclass
class Snippet:
    """One piece of math found in text. ``rel`` is None for a bare expression."""

    text: str
    rel: Optional[str]
    sides: tuple[sp.Expr, ...]  # evaluated
    raw_sides: tuple[sp.Expr, ...]  # parsed with evaluate=False (keeps "7-3" as a computation)


def parse_snippet(text: str) -> list[Snippet]:
    """Parse a snippet into one or more Snippets (chains / "or"-lists are split). Never raises."""
    norm = normalize(text)
    if not norm:
        return []
    out: list[Snippet] = []
    for part in re.split(r"\bor\b|,", norm):
        part = part.strip()
        if not part:
            continue
        pieces = _REL_SPLIT.split(part)
        exprs = pieces[0::2]
        rels = pieces[1::2]
        ev = [_parse_side(p, True) for p in exprs]
        raw = [_parse_side(p, False) for p in exprs]
        if any(e is None for e in ev) or any(r is None for r in raw):
            continue
        if not rels:
            out.append(Snippet(part, None, (ev[0],), (raw[0],)))
            continue
        for i, rel in enumerate(rels):
            out.append(Snippet(part, rel, (ev[i], ev[i + 1]), (raw[i], raw[i + 1])))
    return out


def _local_parse_step(text: str) -> Optional[ParsedStep]:
    snips = parse_snippet(text)
    if not snips:
        return None
    if len(snips) > 1 and all(s.rel == "=" and isinstance(s.sides[0], sp.Symbol) for s in snips):
        sym = snips[0].sides[0]
        if all(s.sides[0] == sym for s in snips):  # "x=2 or x=-3" solution list
            vals = sp.FiniteSet(*[s.sides[1] for s in snips])
            return ParsedStep(raw=text, normalized=normalize(text), kind="eq", lhs=sym, rhs=vals,
                              rel="=", symbols=(sym,), warnings=["solution_set"])
    s = snips[0]
    if s.rel is None:
        e = s.sides[0]
        return ParsedStep(raw=text, normalized=s.text, kind="expr", lhs=e,
                          symbols=tuple(sorted(e.free_symbols, key=str)))
    lhs, rhs = s.sides
    syms = tuple(sorted(lhs.free_symbols | rhs.free_symbols, key=str))
    return ParsedStep(raw=text, normalized=s.text, kind="eq" if s.rel == "=" else "ineq",
                      lhs=lhs, rhs=rhs, rel=s.rel, symbols=syms)  # type: ignore[arg-type]


def parse_full_step(text: str) -> Optional[ParsedStep]:
    """Parse a whole step (e.g. the corrected step). Swap point #2: prefers mathcore.parse."""
    try:
        from stepcheck.mathcore.parse import parse_step  # type: ignore[attr-defined]
    except Exception:
        parse_step = None
    if parse_step is not None:
        try:
            ps = parse_step(text)
            if ps.kind != "unsupported" and ps.lhs is not None:
                return ps
        except Exception:
            log.debug("external parse_step failed on %r", text, exc_info=True)
    return _local_parse_step(text)


# ---- comparison ------------------------------------------------------------------------------

_SAMPLES = (0.37, 1.91, -2.43, 3.17, -0.71, 5.3, 2.6)


def _points(syms: list[sp.Symbol]) -> list[dict[sp.Symbol, float]]:
    return [{s: _SAMPLES[(i + 2 * j) % len(_SAMPLES)] + 0.11 * j for j, s in enumerate(syms)}
            for i in range(len(_SAMPLES))]


def _num(e: sp.Expr, pt: dict[sp.Symbol, float]) -> Optional[complex]:
    try:
        v = complex(e.evalf(subs=pt))
    except Exception:
        return None
    if v != v or abs(v) == float("inf"):
        return None
    return v


def _as_set(e: Any) -> Optional[set]:
    if isinstance(e, sp.FiniteSet):
        return {sp.nsimplify(x) for x in e}
    return None


def equivalent(a: Any, b: Any) -> bool:
    """True if two expressions (or finite sets) are equal as functions. Never raises."""
    try:
        sa, sb = _as_set(a), _as_set(b)
        if sa is not None or sb is not None:
            if sa is None:
                sa = {sp.nsimplify(a)}
            if sb is None:
                sb = {sp.nsimplify(b)}
            return sa == sb
        if not isinstance(a, sp.Expr) or not isinstance(b, sp.Expr):
            return False
        d = a - b
        if d == 0:
            return True
        syms = sorted(d.free_symbols, key=str)
        vals = [v for v in (_num(d, p) for p in _points(syms)) if v is not None]
        scale = [v for v in (_num(a, p) for p in _points(syms)) if v is not None]
        if len(vals) < 3:
            return bool(sp.simplify(d) == 0)
        tol = 1e-8 * (1 + max((abs(x) for x in scale), default=0))
        return all(abs(v) < tol for v in vals)
    except Exception:
        return False


def proportional(f: sp.Expr, g: sp.Expr) -> Optional[float]:
    """If f == k*g for a nonzero real constant k (both non-identically-zero), return k."""
    try:
        syms = sorted((f.free_symbols | g.free_symbols), key=str)
        if not syms:
            return None
        ratios = []
        for p in _points(syms):
            fv, gv = _num(f, p), _num(g, p)
            if fv is None or gv is None or abs(gv) < 1e-12:
                continue
            ratios.append(fv / gv)
        if len(ratios) < 3 or abs(ratios[0]) < 1e-12:
            return None
        r0 = ratios[0]
        if all(abs(r - r0) < 1e-8 * (1 + abs(r0)) for r in ratios) and abs(r0.imag) < 1e-9:
            return r0.real
    except Exception:
        return None
    return None


def numbers_in(e: Any) -> set[sp.Rational]:
    """Absolute values of the numbers written in an (unevaluated) expression; p and q for p/q."""
    out: set[sp.Rational] = set()
    try:
        atoms = e.atoms(sp.Number) if hasattr(e, "atoms") else set()
    except Exception:
        return out
    for n in atoms:
        if isinstance(n, sp.Rational) and not isinstance(n, sp.Integer):
            out.update({abs(sp.Integer(n.p)), abs(sp.Integer(n.q))})
        else:
            out.add(abs(sp.nsimplify(n)))
    return out


def complexity(e: sp.Expr) -> int:
    """Operation count; a written negative literal counts as 0 like any other literal."""
    if isinstance(e, sp.Number):
        return 0
    try:
        return int(sp.count_ops(e))
    except Exception:
        return 99
