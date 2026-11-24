"""Name the kind of mistake in the first wrong step (deterministic, no LLM).

Hypothesis search over *single slips*:

* forward: re-parse the previous step without evaluation (so ``2(x+3)`` and ``x^2 x^3`` keep their shape), apply one
  known misconception at one place, or do one equation move wrongly, and test whether the result matches the next step;
* backward: repair the next step with one minimal edit (flip one sign, change one number) and test whether it then
  follows from the previous step;
* special checks: factoring, flipped / lost solutions, inequality direction.

Matching uses numeric fingerprints at fixed generic points (fast and bounded). Equations match up to a non-zero
constant factor (so "moved a term and also divided" still matches), inequalities up to a positive factor. The best
supported hypothesis wins; if nothing explains the step we say so ("other", low confidence) instead of guessing.
"""

from __future__ import annotations

import logging
import math
import re
import time
from dataclasses import dataclass, replace
from fractions import Fraction
from itertools import combinations
from typing import Callable, Iterator, Optional

import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

from stepcheck.mathcore.types import EquivalenceResult, ParsedStep
from stepcheck.schemas import ErrorDiagnosis, ErrorType

log = logging.getLogger(__name__)

_BUDGET_S = 0.8  # soft wall-clock budget for the whole search
_MAX_NODES = 150  # skip structural search on huge trees
_TRANSFORMS = standard_transformations + (implicit_multiplication_application, convert_xor)
_REL_TEX = {"=": "=", "<": "<", "<=": r"\le", ">": ">", ">=": r"\ge"}
_REL_FLIP = {"<": ">", ">": "<", "<=": ">=", ">=": "<=", "=": "="}
_REL_STRICT = {"<": "<=", "<=": "<", ">": ">=", ">=": ">"}
_BASE_PTS = (1.3719, 2.6183, 0.5477, 3.2911, 1.9073, 0.8361, 2.2459, 4.1137)
_Z = sp.Dummy("z")

# Scores: how strongly an exact single-slip match supports a hypothesis (also the reported confidence).
_S_FLIP_INEQ = 0.92
_S_STRUCT = 0.9  # a specific misconception (distribution, exponent, fraction, root, factoring) explains it exactly
_S_MOVE_SIGN = 0.88
_S_COMBINE = 0.85
_S_SOLSET = 0.85
_S_ONE_SIDE = 0.82
_S_SIGN = 0.8
_S_DROP = 0.78
_S_NUMFIX = 0.74
_S_WRONG_OP = 0.66
_S_STRICT = 0.6
_S_LOST = 0.55
_S_OTHER = 0.2

_GENERIC: dict[str, tuple[str, str]] = {
    "sign_error": ("Sign error", "A plus or minus sign changed in this step without a reason."),
    "distribution_error": (
        "Multiplying out brackets",
        "When multiplying out brackets, the number in front has to multiply every term inside.",
    ),
    "arithmetic_error": ("Arithmetic slip", "One of the calculations in this step does not come out right."),
    "dropped_term": ("A term went missing", "A term from the line before disappeared in this step."),
    "combine_like_terms": ("Combining like terms", "Terms were combined in a way that does not keep their value."),
    "exponent_rule": ("Exponent rule", "An exponent rule was applied the wrong way in this step."),
    "fraction_error": ("Fraction mistake", "The fractions in this step were handled in a way that changes their value."),
    "one_side_only": ("Only one side changed", "Whatever you do to one side of the equation, do to the other side too."),
    "factoring_error": ("Factoring mistake", "Multiplying the factors back out does not give the line before."),
    "root_error": ("Square root mistake", "A square root was taken or simplified in a way that changes the value."),
    "inequality_direction": ("Inequality sign", "The inequality sign points the wrong way compared with the line before."),
    "other": (
        "This step doesn't follow",
        "This line does not follow from the line before, and it does not match one common slip. "
        "Compare the two lines piece by piece.",
    ),
}


@dataclass(frozen=True)
class _State:
    """A step as values: an expression (rhs None) or a relation lhs <rel> rhs."""

    lhs: sp.Basic
    rhs: Optional[sp.Basic] = None
    rel: Optional[str] = None

    def side(self, i: int) -> sp.Basic:
        return self.lhs if i == 0 else self.rhs  # type: ignore[return-value]

    def with_side(self, i: int, value: sp.Basic) -> "_State":
        return replace(self, lhs=value) if i == 0 else replace(self, rhs=value)

    @property
    def n_sides(self) -> int:
        return 1 if self.rhs is None else 2


@dataclass
class _Hyp:
    error_type: ErrorType
    title: str
    explanation: str
    score: float
    corrected: Optional[str] = None  # LaTeX of what the step should have been


# ---------------------------------------------------------------------------------------------- sympy helpers


def _ev(e: sp.Basic) -> sp.Basic:
    """Fully evaluate an unevaluated tree."""
    if not isinstance(e, sp.Basic) or e.is_Atom or not e.args:
        return e
    return e.func(*[_ev(a) for a in e.args])


def _is_recip_int(e: sp.Basic) -> bool:
    return isinstance(e, sp.Pow) and e.base.is_Integer and e.exp == -1 and e.base != 0


def _tidy(e: sp.Basic, top: bool = True) -> sp.Basic:
    """Clean parser artefacts of evaluate=False trees (``-1*3`` -> ``-3``, ``1*2**-1`` -> ``1/2``) keeping structure."""
    if not isinstance(e, sp.Basic) or e.is_Atom or not e.args:
        return e
    args = [_tidy(a, top=False) for a in e.args]
    if isinstance(e, sp.Mul):
        nums = [a for a in args if a.is_Number]
        rest = [a for a in args if not a.is_Number]
        if len(nums) > 1 or (nums and nums[0] == 1):
            c = sp.Mul(*nums)
            args = ([c] if c != 1 else []) + rest
        if (len(args) == 2 and args[0].is_Integer and _is_recip_int(args[1])
                and math.gcd(int(args[0]), int(args[1].base)) == 1):
            return sp.Rational(int(args[0]), int(args[1].base))
        if not args:
            return sp.Integer(1)
        if len(args) == 1:
            e, args = args[0], None  # type: ignore[assignment]
    if isinstance(e, sp.Add) and args is not None:
        args = [sp.Rational(1, int(a.base)) if _is_recip_int(a) else a for a in args]
    if args is not None:
        try:
            e = e.func(*args, evaluate=False)
        except TypeError:
            e = e.func(*args)
    if top and _is_recip_int(e):
        return sp.Rational(1, int(e.base))
    return e


def _evaluated(st: "_State") -> "_State":
    return _State(_ev(st.lhs), None if st.rhs is None else _ev(st.rhs), st.rel)


def _walk(e: sp.Basic, path: tuple[int, ...] = ()) -> Iterator[tuple[tuple[int, ...], sp.Basic]]:
    yield path, e
    if isinstance(e, (sp.Add, sp.Mul, sp.Pow)):
        for i, a in enumerate(e.args):
            yield from _walk(a, path + (i,))


def _replace_at(e: sp.Basic, path: tuple[int, ...], new: sp.Basic) -> sp.Basic:
    if not path:
        return new
    args = list(e.args)
    args[path[0]] = _replace_at(args[path[0]], path[1:], new)
    try:
        return e.func(*args, evaluate=False)
    except TypeError:
        return e.func(*args)


def _uadd(*terms: sp.Basic) -> sp.Basic:
    terms = tuple(t for t in terms if t != 0)
    if not terms:
        return sp.Integer(0)
    return terms[0] if len(terms) == 1 else sp.Add(*terms, evaluate=False)


def _terms(e: sp.Basic) -> list[sp.Basic]:
    return list(e.args) if isinstance(e, sp.Add) else [e]


def _num_den(t: sp.Basic) -> tuple[sp.Basic, sp.Basic]:
    """Numerator and denominator as written (an unreduced 3/9 stays 3 over 9)."""
    try:
        p, q = sp.fraction(t)
        return _ev(p), _ev(q)
    except Exception:  # noqa: BLE001
        return sp.fraction(_ev(t))


def _coeff_mono(t: sp.Basic) -> tuple[sp.Basic, sp.Basic]:
    c, m = _ev(t).as_coeff_Mul()
    return c, m


def _has_den(e: sp.Basic) -> bool:
    return any(
        isinstance(n, sp.Pow) and n.exp.is_Number and n.exp < 0 and n.base.free_symbols for n in sp.preorder_traversal(e)
    )


def _nice(v: complex) -> Optional[sp.Rational]:
    """A real value as a small rational, or None."""
    if abs(v.imag) > 1e-9 * max(1.0, abs(v.real)) or not math.isfinite(v.real):
        return None
    fr = Fraction(v.real).limit_denominator(1000)
    if abs(float(fr) - v.real) > 1e-8 * max(1.0, abs(v.real)):
        return None
    return sp.Rational(fr.numerator, fr.denominator)


def _plain(e: sp.Basic) -> str:
    """Short plain-text math for explanations, e.g. ``2(x + 3)``, ``x^2``."""
    try:
        s = sp.sstr(e)
    except Exception:  # noqa: BLE001 - printing must never break diagnosis
        s = str(e)
    s = s.replace("**", "^")
    s = re.sub(r"(?<![\^\d.])(\d+)\*(?=[A-Za-z(])", r"\1", s)  # 2*(x+3) -> 2(x+3), but x^2*x^3 keeps its dot
    s = re.sub(r"\^\((-?\d+)\)", r"^\1", s)
    return s.replace("*", "·")


def _tex(e: sp.Basic) -> str:
    """sympy LaTeX in the compact style of ParsedStep.latex (``2x+6``, ``(x+2)(x+3)``)."""
    s = sp.latex(e).replace(r"\left(", "(").replace(r"\right)", ")")

    def space(m: re.Match[str]) -> str:  # keep a space only where it ends a command name before a letter
        before, after = s[: m.start()], s[m.end() : m.end() + 1]
        return " " if re.search(r"\\[A-Za-z]+$", before) and after.isalpha() else ""

    return re.sub(r"\s+", space, s)


def _state_latex(st: _State) -> str:
    if st.rhs is None:
        return _tex(st.lhs)
    rel = _REL_TEX.get(st.rel or "=", "=")
    return f"{_tex(st.lhs)}{rel + ' ' if rel.startswith(chr(92)) else rel}{_tex(st.rhs)}"


def _split_relation(text: str) -> Optional[tuple[str, str, str]]:
    """Split ``a <= b`` at its single top-level relation; None if there is not exactly one."""
    depth, found, i = 0, [], 0
    while i < len(text):
        ch = text[i]
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif depth == 0:
            m = re.match(r"<=|>=|==|=|<|>", text[i:])
            if m:
                found.append((i, m.group()))
                i += len(m.group())
                continue
        i += 1
    if len(found) != 1:
        return None
    pos, op = found[0]
    return text[:pos], ("=" if op == "==" else op), text[pos + len(op) :]


# ---------------------------------------------------------------------------------------------- local mutations


@dataclass
class _Mut:
    wrong: sp.Basic
    correct: sp.Basic
    error_type: ErrorType
    title: str
    explanation: str
    score: float


def _mutations(node: sp.Basic, allow_neg_exp: bool) -> list[_Mut]:
    """Single misconceptions that can be applied at this node of the previous step."""
    out: list[_Mut] = []
    if isinstance(node, sp.Mul):
        out += _mul_mutations(node)
    elif isinstance(node, sp.Pow):
        out += _pow_mutations(node, allow_neg_exp)
    elif isinstance(node, sp.Add):
        out += _add_mutations(node)
    return out


def _expanded_slips(node: sp.Basic, what: str) -> list[_Mut]:
    """Sign flip / dropped term in the correctly multiplied-out form of ``node``."""
    correct = sp.expand(_ev(node))
    terms = _terms(correct)
    out: list[_Mut] = []
    if len(terms) < 2 or len(terms) > 6:
        return out
    for k, t in enumerate(terms):
        flipped = _uadd(*[-u if j == k else u for j, u in enumerate(terms)])
        out.append(_Mut(flipped, correct, "sign_error", "Sign error when multiplying out",
                        f"When multiplying out {what}, one of the products got the wrong sign. "
                        "Remember: a negative times a negative is positive.", _S_SIGN))
        dropped = _uadd(*[u for j, u in enumerate(terms) if j != k])
        out.append(_Mut(dropped, correct, "dropped_term", "A term went missing",
                        f"When multiplying out {what}, one of the terms went missing.", _S_DROP))
    return out


def _mul_mutations(node: sp.Mul) -> list[_Mut]:
    out: list[_Mut] = []
    facs = list(node.args)
    adds = [i for i, f in enumerate(facs) if isinstance(f, sp.Add)]
    what = _plain(node)
    if len(adds) == 1 and len(facs[adds[0]].args) <= 6:
        i = adds[0]
        inner = facs[i]
        others = _ev(sp.Mul(*(facs[:i] + facs[i + 1 :])))
        terms = list(inner.args)
        prods = [_ev(sp.Mul(others, t)) for t in terms]
        correct = _uadd(*prods)
        num, den = sp.fraction(others)
        is_recip = den != 1 and num in (1, -1)
        for k, t in enumerate(terms):
            wrong = _uadd(*[prods[j] if j == k else terms[j] for j in range(len(terms))])
            if others == -1:
                out.append(_Mut(wrong, correct, "sign_error", "Sign error when removing brackets",
                                "The minus sign in front of the brackets changes the sign of every term inside, "
                                "not just the first one.", _S_STRUCT))
            elif is_recip:
                out.append(_Mut(wrong, correct, "fraction_error", "Divided only one term",
                                f"In {what}, every term on top has to be divided by {_plain(den)}, "
                                f"not just {_plain(t)}.", _S_STRUCT))
            else:
                out.append(_Mut(wrong, correct, "distribution_error", "Distribution applied to one term only",
                                f"In {what}, the {_plain(others)} multiplies every term inside the brackets. "
                                f"Here it only multiplied {_plain(t)}.", _S_STRUCT))
        if others != -1 and not is_recip:
            out += _expanded_slips(node, what)
    elif len(adds) >= 2:
        a_, b_ = facs[adds[0]], facs[adds[1]]
        rest = [f for j, f in enumerate(facs) if j not in adds[:2]]
        if len(a_.args) == 2 and len(b_.args) == 2:
            (a, b), (c, d) = a_.args, b_.args
            wrong = sp.Mul(*rest, _uadd(_ev(a * c), _ev(b * d)))
            out.append(_Mut(wrong, sp.expand(_ev(node)), "distribution_error", "Brackets not fully multiplied",
                            f"In {what}, every term in the first bracket must multiply every term in the second. "
                            "The middle terms are missing.", _S_STRUCT))
        out += _expanded_slips(node, what)
    out += _same_base_mutations(node)
    for j, f in enumerate(facs):
        if isinstance(f, sp.Pow) and f.exp == -1:
            d = f.base
            if (d.is_Rational and not d.is_Integer) or (isinstance(d, sp.Mul) and _has_any_den(d)):
                wrong = sp.Mul(*(facs[:j] + [d] + facs[j + 1 :]), evaluate=False)
                out.append(_Mut(wrong, node, "fraction_error", "Dividing by a fraction",
                                "Dividing by a fraction means multiplying by its reciprocal (flip it upside down).",
                                _S_STRUCT))
            if isinstance(d, sp.Add) and len(adds) == 1:
                numer = facs[adds[0]]
                rest = [g for k, g in enumerate(facs) if k not in (j, adds[0])]
                for t in numer.args:
                    if any(_ev(t) == _ev(u) for u in d.args):
                        n2 = _ev(numer) - _ev(t)
                        d2 = _ev(d) - _ev(t)
                        if d2 != 0:
                            out.append(_Mut(sp.Mul(*rest, n2 / d2), node, "fraction_error", "Cancelled terms, not factors",
                                            f"In {what}, only common factors can be cancelled, not terms that "
                                            "are added.", _S_STRUCT))
    return out


def _has_any_den(e: sp.Basic) -> bool:
    return any(isinstance(n, sp.Pow) and n.exp.is_Number and n.exp < 0 for n in sp.preorder_traversal(e)) or any(
        n.is_Rational and not n.is_Integer for n in sp.preorder_traversal(e)
    )


def _same_base_mutations(node: sp.Mul) -> list[_Mut]:
    out: list[_Mut] = []
    facs = list(node.args)
    if len(facs) > 6:
        return out
    be = [_ev(f).as_base_exp() for f in facs]
    for i, j in combinations(range(len(facs)), 2):
        (b1, e1), (b2, e2) = be[i], be[j]
        if b1 != b2 or not (e1.is_Number and e2.is_Number) or b1 in (0, 1, -1):
            continue
        if b1.is_Number and e1 == 1 and e2 == 1:
            continue
        rest = [f for k, f in enumerate(facs) if k not in (i, j)]
        correct = sp.Mul(*rest, sp.Pow(b1, e1 + e2, evaluate=False), evaluate=False)
        if e1 > 0 and e2 > 0 and e1 * e2 != e1 + e2:
            wrong = sp.Mul(*rest, sp.Pow(b1, e1 * e2), evaluate=False)
            out.append(_Mut(wrong, correct, "exponent_rule", "Exponents multiplied instead of added",
                            f"In {_plain(node)}, the powers have the same base, so the exponents are added, "
                            "not multiplied.", _S_STRUCT))
        elif (e1 > 0 > e2 or e2 > 0 > e1) and e1 + e2 != 0:
            top, bot = (e1, -e2) if e1 > 0 else (e2, -e1)
            if top / bot != top - bot:
                wrong = sp.Mul(*rest, sp.Pow(b1, top / bot), evaluate=False)
                out.append(_Mut(wrong, correct, "exponent_rule", "Exponents divided instead of subtracted",
                                "When dividing powers with the same base, subtract the exponents; "
                                "don't divide them.", _S_STRUCT))
    return out


def _pow_mutations(node: sp.Pow, allow_neg_exp: bool) -> list[_Mut]:
    out: list[_Mut] = []
    b, e = node.args
    what = _plain(node)
    if isinstance(b, sp.Add) and e.is_Integer and 2 <= e <= 4 and len(b.args) <= 4:
        correct = sp.expand(_ev(node))
        out.append(_Mut(_uadd(*[_ev(t**e) for t in b.args]), correct, "distribution_error",
                        "Powered each term separately",
                        f"{what} means the bracket multiplied by itself, so there are middle terms too; "
                        "raising each term to the power separately leaves them out.", _S_STRUCT))
        if e == 2 and len(b.args) == 2:
            p, q = (_ev(t) for t in b.args)
            out.append(_Mut(_uadd(p**2, p * q, q**2), correct, "distribution_error", "Middle term not doubled",
                            f"When multiplying out {what}, the middle term appears twice.", _S_STRUCT))
        out += _expanded_slips(node, what)
    if isinstance(b, sp.Pow) and b.exp.is_Number and e.is_Number and b.exp + e != b.exp * e:
        out.append(_Mut(sp.Pow(b.base, b.exp + e), sp.Pow(b.base, b.exp * e), "exponent_rule",
                        "Exponents added instead of multiplied",
                        f"In {what}, a power raised to a power means the exponents multiply, not add.", _S_STRUCT))
    if isinstance(b, sp.Mul) and e.is_Number and e not in (1, -1) and len(b.args) <= 5:
        is_root = e == sp.Rational(1, 2)
        etype: ErrorType = "root_error" if is_root else "exponent_rule"
        fs = list(b.args)
        correct = sp.Mul(*[sp.Pow(f, e) for f in fs])
        for k, f in enumerate(fs):
            wrong = sp.Mul(f, *[sp.Pow(g, e) for j, g in enumerate(fs) if j != k])
            expl = (f"The square root applies to every factor in {what}, including {_plain(f)}." if is_root else
                    f"In {what}, the exponent applies to every factor inside the brackets, including {_plain(f)}.")
            out.append(_Mut(wrong, correct, etype, "Power not applied to every factor", expl, _S_STRUCT))
            if f.is_Number and not is_root and f * e != f**e:
                wrong2 = sp.Mul(f * e, *[sp.Pow(g, e) for j, g in enumerate(fs) if j != k])
                out.append(_Mut(wrong2, correct, "exponent_rule", "Multiplied by the exponent",
                                f"In {what}, {_plain(f)} should be raised to the power {_plain(e)}, "
                                "not multiplied by it.", _S_STRUCT))
    if allow_neg_exp and e.is_Integer and e < 0 and not b.is_Integer:
        k = -e
        for wrong in (-sp.Pow(b, k), sp.Pow(b, k)):
            out.append(_Mut(wrong, node, "exponent_rule", "Negative exponent",
                            "A negative exponent means a reciprocal (one over the power), not a negative number.",
                            _S_STRUCT))
    if e == 0 and b != 0:
        out.append(_Mut(sp.Integer(0), sp.Integer(1), "exponent_rule", "Power of zero",
                        "Check the rule for a power of zero: it does not make the term vanish.", _S_STRUCT))
    if b.is_Integer and b >= 2 and e.is_Integer and e >= 2 and b * e != b**e:
        out.append(_Mut(b * e, b**e, "exponent_rule", "Power read as multiplication",
                        f"{what} means {_plain(b)} multiplied by itself {_plain(e)} times, "
                        f"not {_plain(b)} times {_plain(e)}.", _S_STRUCT))
    if e == sp.Rational(1, 2):
        if isinstance(b, sp.Add) and len(b.args) <= 4:
            out.append(_Mut(_uadd(*[sp.sqrt(_ev(t)) for t in b.args]), node, "root_error", "Square root split over a sum",
                            f"The square root of a sum is not the sum of the square roots: {what} cannot be split "
                            "term by term.", _S_STRUCT))
        if b.is_Integer and b > 1:
            n = int(b)
            r = math.isqrt(n)
            if r * r == n and n % 2 == 0 and n // 2 != r:
                out.append(_Mut(sp.Integer(n // 2), sp.Integer(r), "root_error", "Square root halved",
                                f"The square root of {n} is the number that multiplies by itself to give {n}, "
                                "not half of it.", _S_STRUCT))
            for s in range(2, r + 1):
                if n % (s * s) == 0 and s * s != n:
                    out.append(_Mut(sp.Integer(s * s) * sp.sqrt(n // (s * s)), sp.sqrt(n), "root_error",
                                    "Square factor not rooted",
                                    f"When simplifying {what}, a square factor comes out of the root as its square "
                                    "root, not as itself.", _S_STRUCT))
    return out


def _add_mutations(node: sp.Add) -> list[_Mut]:
    out: list[_Mut] = []
    terms = list(node.args)
    if len(terms) > 8:
        return out
    for k, t in enumerate(terms):
        flipped = _uadd(*[_ev(-u) if j == k else u for j, u in enumerate(terms)])
        out.append(_Mut(flipped, node, "sign_error", "Sign error",
                        f"The sign of {_plain(t)} changed between these lines without a reason.", _S_SIGN))
        dropped = _uadd(*[u for j, u in enumerate(terms) if j != k])
        out.append(_Mut(dropped, node, "dropped_term", "A term went missing",
                        f"The term {_plain(t)} disappeared from this line without being dealt with.", _S_DROP))
    for i, j in combinations(range(len(terms)), 2):
        ti, tj = terms[i], terms[j]
        rest = [u for k, u in enumerate(terms) if k not in (i, j)]
        pair = f"{_plain(ti)} and {_plain(tj)}"
        (ci, mi), (cj, mj) = _coeff_mono(ti), _coeff_mono(tj)
        correct = node
        if ci.is_Rational and cj.is_Rational and (mi.free_symbols or mj.free_symbols):
            if mi == mj:
                cands = [((ci * cj) * mi, "When combining like terms, add the coefficients; don't multiply them.")
                         ] if abs(ci) != 1 and abs(cj) != 1 else []
                cands += [((ci + cj) * mi**2, "Combining like terms adds the coefficients but keeps the same power."),
                         ((ci - cj) * mi, "Watch the signs when combining these like terms."),
                         ((cj - ci) * mi, "Watch the signs when combining these like terms.")]
                for wrong, why in cands:
                    if _ev(wrong) != _ev((ci + cj) * mi):
                        out.append(_Mut(_uadd(*rest, wrong), correct, "combine_like_terms",
                                        "Like terms combined wrongly", f"{pair}: {why}", _S_COMBINE))
            else:
                s = ci + cj
                cands = [s * mi, s * mj, s * mi * mj] + ([s] if mi != 1 and mj != 1 else [])
                for wrong in cands:
                    out.append(_Mut(_uadd(*rest, wrong), correct, "combine_like_terms", "Combined unlike terms",
                                    f"{pair} are not like terms, so they cannot be combined into one term.",
                                    _S_COMBINE))
        (pi, qi), (pj, qj) = _num_den(ti), _num_den(tj)
        if qi != 1 or qj != 1:
            cands = [((pi + pj) / (qi + qj), "Fractions are not added by adding the tops and adding the bottoms; "
                                             "rewrite them over a common denominator first.")]
            if qi != qj:
                why = ("When writing them over a common denominator, each top must be multiplied by the same "
                       "number as its bottom.")
                cands += [((pi + pj) / (qi * qj), why), ((pi + pj) / qi, why), ((pi + pj) / qj, why)]
            for wrong, why in cands:
                out.append(_Mut(_uadd(*rest, wrong), correct, "fraction_error", "Adding fractions",
                                f"To add {pair}: {why}", _S_STRUCT))
    return out


# ---------------------------------------------------------------------------------------------- the search


class _Search:
    def __init__(self, prev: ParsedStep, nxt: ParsedStep) -> None:
        self.deadline = time.perf_counter() + _BUDGET_S
        self.prev, self.nxt = prev, nxt
        # parse.py builds sides with evaluate=False: *v = evaluated values, *u = structure as written
        self.pv = _evaluated(_State(prev.lhs, prev.rhs, prev.rel if prev.kind != "expr" else None))
        self.nv = _evaluated(_State(nxt.lhs, nxt.rhs, nxt.rel if nxt.kind != "expr" else None))
        syms: set[sp.Symbol] = set(prev.symbols) | set(nxt.symbols)
        for st in (self.pv, self.nv):
            for side in (st.lhs, st.rhs):
                if isinstance(side, sp.Basic):
                    syms |= {s for s in side.free_symbols if isinstance(s, sp.Symbol)}
        self.syms = sorted(syms, key=lambda s: s.name)
        self.points = [
            {s: sp.Float(_BASE_PTS[(i * 3 + j * 5) % len(_BASE_PTS)] + 0.137 * j) for j, s in enumerate(self.syms)}
            for i in range(4)
        ]
        self.local = {s.name: s for s in self.syms}
        self._vcache: dict[sp.Basic, Optional[tuple[complex, ...]]] = {}
        self.hyps: list[_Hyp] = []
        self._weak: Optional[bool] = None
        self.pu = self._reparse(prev, self.pv)
        self.nu = self._reparse(nxt, self.nv)
        self.allow_neg_exp = bool(re.search(r"\*\*\s*\(?\s*-|\^\s*\(?\s*-", prev.normalized or ""))

    # ---- numeric fingerprints

    def expired(self) -> bool:
        return time.perf_counter() > self.deadline

    def vals(self, e: Optional[sp.Basic]) -> Optional[tuple[complex, ...]]:
        if e is None or not isinstance(e, sp.Expr):
            return None
        if e in self._vcache:
            return self._vcache[e]
        out: Optional[tuple[complex, ...]]
        try:
            vs = []
            for p in self.points:
                c = complex(e.xreplace(p).evalf(15))
                if not (math.isfinite(c.real) and math.isfinite(c.imag)):
                    raise ValueError("non-finite")
                vs.append(c)
            out = tuple(vs)
        except Exception:  # noqa: BLE001 - undefined at a sample point / not numeric
            out = None
        self._vcache[e] = out
        return out

    def _f(self, st: _State, numerators: bool = False) -> Optional[sp.Basic]:
        if st.rhs is None:
            return st.lhs
        if isinstance(st.rhs, sp.Set) or isinstance(st.lhs, sp.Set):
            return None
        f = st.lhs - st.rhs if st.rel in ("=", "<", "<=") else st.rhs - st.lhs
        if numerators:
            f = sp.fraction(sp.together(f))[0]
        return f

    @staticmethod
    def _ratio(a: tuple[complex, ...], b: tuple[complex, ...]) -> Optional[complex]:
        k: Optional[complex] = None
        for x, y in zip(a, b):
            if abs(x) < 1e-9:
                if abs(y) > 1e-7:
                    return None
                continue
            r = y / x
            if k is None:
                k = r
            elif abs(r - k) > 1e-7 * max(1.0, abs(k)):
                return None
        if k is None:
            return complex(1.0)
        return None if abs(k) < 1e-12 else k

    def match(self, cand: _State, other: _State) -> Optional[tuple[str, complex, bool]]:
        """How ``other`` relates to ``cand``: ("equiv" | "flipped" | "strictness", factor K, used_numerators)."""
        if (cand.rhs is None) != (other.rhs is None):
            return None
        if cand.rhs is None:
            a, b = self.vals(cand.lhs), self.vals(other.lhs)
            if a is None or b is None:
                return None
            ok = all(abs(x - y) <= 1e-8 * max(1.0, abs(x)) for x, y in zip(a, b))
            return ("equiv", complex(1.0), False) if ok else None
        c_eq, o_eq = cand.rel == "=", other.rel == "="
        if c_eq != o_eq:
            return None
        for numer in (False, True):
            if numer:
                fa0, fb0 = self._f(cand), self._f(other)
                if not c_eq or fa0 is None or fb0 is None or not (_has_den(fa0) or _has_den(fb0)):
                    break
            fa, fb = self._f(cand, numer), self._f(other, numer)
            a, b = self.vals(fa), self.vals(fb)
            if a is None or b is None:
                continue
            k = self._ratio(a, b)
            if k is None:
                continue
            if c_eq:
                return "equiv", k, numer
            if abs(k.imag) > 1e-9 * max(1.0, abs(k)):
                return None
            same_strict = (cand.rel in ("<", ">")) == (other.rel in ("<", ">"))
            if not same_strict:
                return ("strictness", k, numer) if k.real > 0 else None
            return ("equiv" if k.real > 0 else "flipped"), k, numer
        return None

    def equiv_prev(self, st: _State) -> bool:
        m = self.match(self.pv, st)
        return m is not None and m[0] == "equiv"

    # ---- parsing helpers

    def _reparse(self, step: ParsedStep, val: _State) -> _State:
        """Structure of the step's sides as written: the parser's unevaluated trees, else ``normalized`` re-parsed
        without evaluation, else the evaluated values. Any candidate must have the same value as the side."""
        given = [step.lhs, step.rhs]
        parts: Optional[list[str]] = None
        text = step.normalized or ""
        if val.rhs is None:
            parts = [text]
        else:
            split = _split_relation(text)
            parts = [split[0], split[2]] if split else None
        out: list[Optional[sp.Basic]] = [val.lhs, val.rhs]
        for i in range(val.n_sides):
            ref = self.vals(val.side(i))
            cands: list[Callable[[], sp.Basic]] = []
            if isinstance(given[i], sp.Expr) and _ev(given[i]) != given[i]:
                cands.append(lambda g=given[i]: _tidy(g))
            if parts:
                cands.append(lambda t=parts[i]: _tidy(parse_expr(t, local_dict=dict(self.local),
                                                                 transformations=_TRANSFORMS, evaluate=False)))
            for make in cands:
                try:
                    tree = make()
                    a = self.vals(_ev(tree))
                    if a is not None and ref is not None and all(abs(x - y) <= 1e-8 * max(1.0, abs(y))
                                                                 for x, y in zip(a, ref)):
                        out[i] = tree
                        break
                except Exception:  # noqa: BLE001 - structure recovery is best effort
                    log.debug("structure recovery failed for %r", text)
        return _State(out[0], out[1], val.rel)

    # ---- hypothesis bookkeeping

    def add(self, etype: ErrorType, title: str, expl: str, score: float, corrected: Optional[str]) -> None:
        if corrected is None:
            score -= 0.03
        self.hyps.append(_Hyp(etype, title, expl, score, corrected))

    def fit_penalty(self, w: _State, k: complex, used_num: bool) -> float:
        """0 when the next step matches the hypothesis side by side; more when only the whole equation matches.

        For a one-variable linear equation, "proportional" only means "same solution", which many different slips
        share, so such matches count for less.
        """
        if w.rhs is None:
            return 0.0
        if not used_num:
            sides = [(self.vals(w.lhs), self.vals(self.nv.lhs)), (self.vals(w.rhs), self.vals(self.nv.rhs))]
            if all(a is not None and b is not None and
                   all(abs(k * x - y) <= 1e-8 * max(1.0, abs(y)) for x, y in zip(a, b)) for a, b in sides):
                return 0.0 if abs(k - 1) < 1e-9 else 0.02
        return 0.12 if self.weak_eq else 0.04

    @property
    def weak_eq(self) -> bool:
        if self._weak is None:
            self._weak = False
            try:
                if self.pv.rhs is not None and len(self.syms) == 1:
                    num = sp.fraction(sp.together(self.pv.lhs - self.pv.rhs))[0]
                    self._weak = sp.Poly(num, self.syms[0]).degree() <= 1
            except Exception:  # noqa: BLE001
                self._weak = False
        return self._weak

    def corrected_from(self, w: _State, c: _State, k: complex, used_num: bool) -> Optional[str]:
        """The student's next step with the slip undone (keeps their layout where possible)."""
        options: list[str] = []
        try:
            kr = _nice(k)
            if kr is not None and not used_num:
                if self.nv.rhs is None:
                    cand = _State(self.nv.lhs + sp.expand(c.lhs - w.lhs))
                else:
                    dl = sp.expand(c.lhs - w.lhs)
                    dr = sp.expand(c.rhs - w.rhs)
                    cand = _State(self.nv.lhs + kr * dl, self.nv.rhs + kr * dr, self.nv.rel)
                if self.equiv_prev(cand):
                    options.append(_state_latex(cand))
            if self.equiv_prev(c):
                options.append(_state_latex(c))
        except Exception:  # noqa: BLE001
            log.debug("corrected step construction failed", exc_info=True)
        return min(options, key=len) if options else None

    # ---- generators

    def forward_structural(self) -> None:
        for i in range(self.pu.n_sides):
            tree = self.pu.side(i)
            nodes = list(_walk(tree))
            if len(nodes) > _MAX_NODES:
                continue
            for path, node in nodes:
                if self.expired():
                    return
                for mut in _mutations(node, self.allow_neg_exp):
                    try:
                        w = self.pv.with_side(i, _ev(_replace_at(tree, path, mut.wrong)))
                        m = self.match(w, self.nv)
                        if m is None or m[0] != "equiv":
                            continue
                        c = self.pv.with_side(i, _ev(_replace_at(tree, path, mut.correct)))
                        self.add(mut.error_type, mut.title, mut.explanation,
                                 mut.score - self.fit_penalty(w, m[1], m[2]), self.corrected_from(w, c, m[1], m[2]))
                    except Exception:  # noqa: BLE001 - one bad mutation must not stop the search
                        log.debug("mutation failed", exc_info=True)

    def _side_terms(self, i: int) -> list[tuple[sp.Basic, bool]]:
        """(term value, is_written_term) for top-level written terms and the expanded terms of side i."""
        seen: list[sp.Basic] = []
        out: list[tuple[sp.Basic, bool]] = []
        for t, written in [(_ev(t), True) for t in _terms(self.pu.side(i))] + \
                          [(t, False) for t in _terms(sp.expand(self.pv.side(i)))]:
            if t != 0 and t not in seen and len(seen) < 10:
                seen.append(t)
                out.append((t, written))
        return out

    def _scalars(self) -> list[tuple[str, sp.Rational]]:
        """("div", c) for whole-number coefficients of variable terms, ("mul", d) for denominators and their LCM."""
        coeffs: set[sp.Rational] = set()
        dens: set[int] = set()
        for side in (self.pv.lhs, self.pv.rhs):
            for t in _terms(sp.expand(side)):
                c, m = t.as_coeff_Mul()
                if not c.is_Rational:
                    continue
                if c.q != 1:
                    dens.add(int(c.q))
                if m.free_symbols and c.q == 1 and abs(c) > 1:
                    coeffs.add(c)
        out = [("div", c) for c in sorted(coeffs, key=lambda c: (abs(c), c))[:4]]
        if dens:
            dens.add(math.lcm(*dens))
        out += [("mul", sp.Integer(d)) for d in sorted(dens)[-3:]]
        return out

    def forward_equation(self) -> None:
        pv = self.pv
        L, R = pv.lhs, pv.rhs
        ineq = pv.rel != "="
        word = "inequality sign" if ineq else "equals sign"
        for i in (0, 1):
            here, there = ("left", "right") if i == 0 else ("right", "left")
            terms = self._side_terms(i)
            for t, written in terms:
                if self.expired():
                    return
                both = _State(L - t, R - t, pv.rel)
                moved_wrong = _State(L - t, R + t, pv.rel) if i == 0 else _State(L + t, R - t, pv.rel)
                self._try(moved_wrong, both, "sign_error", "Sign error when moving a term",
                          f"When {_plain(t)} moves to the other side of the {word}, its sign must change.",
                          _S_MOVE_SIGN)
                rest = pv.side(i) - t
                isolating = written and not t.free_symbols and rest.free_symbols and len(terms) > 1
                own_only = pv.with_side(i, pv.side(i) - t)
                if isolating:
                    self._try(own_only, both, "one_side_only", "Changed only one side",
                              f"{_plain(t)} was taken off the {here} side, but the {there} side was not changed "
                              "the same way. Whatever you do to one side, do to the other.", _S_ONE_SIDE)
                else:
                    self._try(own_only, both, "dropped_term", "A term went missing",
                              f"The term {_plain(t)} disappeared from the {here} side without being dealt with.",
                              _S_DROP)
                other_only = pv.with_side(1 - i, pv.side(1 - i) - t)
                neg = t.as_coeff_Mul()[0] < 0
                did = f"{_plain(-t)} was added to" if neg else f"{_plain(t)} was subtracted from"
                self._try(other_only, both, "one_side_only", "Changed only one side",
                          f"{did} the {there} side but not the {here} side. "
                          "Whatever you do to one side, do to the other.", _S_ONE_SIDE)
        for op, c in self._scalars():
            if self.expired():
                return
            if ineq and c < 0:
                continue
            cs = _plain(c)
            verb = "divided" if op == "div" else "multiplied"

            def f(e: sp.Basic, c: sp.Rational = c, op: str = op) -> sp.Basic:
                return e / c if op == "div" else e * c

            both = _State(f(L), f(R), pv.rel)
            for i, here in ((0, "left"), (1, "right")):
                self._try(pv.with_side(i, f(pv.side(i))), both, "one_side_only", "Changed only one side",
                          f"Only the {here} side was {verb} by {cs}; the other side must be {verb} by {cs} too.",
                          _S_ONE_SIDE)
            for i in (0, 1):
                terms = _terms(sp.expand(pv.side(i)))
                if len(terms) < 2 or len(terms) > 5:
                    continue
                for k, t in enumerate(terms):
                    part = _uadd(*[f(u) if j != k else u for j, u in enumerate(terms)])
                    w = _State(_ev(part), f(R), pv.rel) if i == 0 else _State(f(L), _ev(part), pv.rel)
                    if op == "div":
                        self._try(w, both, "distribution_error", "Divided only part of a side",
                                  f"When dividing both sides by {cs}, every term must be divided, "
                                  f"including {_plain(t)}.", _S_STRUCT)
                    else:
                        self._try(w, both, "fraction_error", "Missed a term when clearing fractions",
                                  f"When multiplying both sides by {cs} to clear the fractions, every term "
                                  f"must be multiplied, including {_plain(t)}.", _S_STRUCT)
        if not ineq:
            self._wrong_inverse()

    def _wrong_inverse(self) -> None:
        pv = self.pv
        for i in (0, 1):
            side, other = _ev(pv.side(i)), pv.side(1 - i)
            if other.free_symbols or not side.free_symbols:
                continue

            def st(v: sp.Basic, o: sp.Basic) -> _State:
                return _State(v, o, "=") if i == 0 else _State(o, v, "=")

            c, m = side.as_coeff_Mul()
            if isinstance(side, sp.Mul) and c.is_Rational and c not in (0, 1, -1):
                if c.q == 1:
                    good = st(m, other / c)
                    for wrong, how in ((other - c, "subtracting"), (other * c, "multiplying")):
                        self._try(st(m, wrong), good, "other", "Used the wrong operation",
                                  f"{_plain(c)} multiplies {_plain(m)}, so undo it by dividing both sides by "
                                  f"{_plain(c)}, not by {how}.", _S_WRONG_OP)
                    if other != 0:
                        self._try(st(m, c / other), good, "other", "Divided the wrong way round",
                                  f"To undo multiplying by {_plain(c)}, divide the other side by {_plain(c)} "
                                  "(the division goes the other way round).", _S_WRONG_OP)
                elif c.p == 1:
                    self._try(st(m, other / c.q), st(m, other * c.q), "other", "Used the wrong operation",
                              f"{_plain(m)} is divided by {c.q}, so undo it by multiplying both sides by {c.q}, "
                              "not by dividing.", _S_WRONG_OP)
            if isinstance(side, sp.Add) and len(side.args) == 2:
                consts = [a for a in side.args if not a.free_symbols]
                if len(consts) == 1 and consts[0] not in (0, 1, -1):
                    k = consts[0]
                    m2 = side - k
                    self._try(st(m2, other / k), st(m2, other - k), "other", "Used the wrong operation",
                              f"{_plain(k)} is added, so undo it by subtracting {_plain(k)} from both sides, "
                              "not by dividing.", _S_WRONG_OP)

    def _try(self, w: _State, c: _State, etype: ErrorType, title: str, expl: str, score: float) -> None:
        try:
            m = self.match(w, self.nv)
            if m is not None and m[0] == "equiv":
                self.add(etype, title, expl, score - self.fit_penalty(w, m[1], m[2]),
                         self.corrected_from(w, c, m[1], m[2]))
        except Exception:  # noqa: BLE001
            log.debug("hypothesis test failed", exc_info=True)

    def _given(self, t: sp.Basic) -> bool:
        """Does ±t literally occur in the previous step (so naming it reveals nothing new)?"""
        tv = _ev(t)
        for i in range(self.pu.n_sides):
            for _, n in _walk(self.pu.side(i)):
                nv = _ev(n)
                if nv == tv or nv == -tv:
                    return True
        return False

    def backward(self) -> None:
        forms = [self.nu] + ([self.nv] if self.nv != self.nu else [])
        for form in forms:
            for i in range(form.n_sides):
                if self.expired():
                    return
                self._backward_side(form, i)

    def _backward_side(self, form: _State, i: int) -> None:
        tree = form.side(i)
        if not isinstance(tree, sp.Expr):
            return
        nodes = list(_walk(tree))
        if len(nodes) > _MAX_NODES:
            return
        where = "in this line" if form.rhs is None else ("on the left side" if i == 0 else "on the right side")
        solution_line = form.rhs is not None and form.lhs in self.syms and not form.rhs.free_symbols
        # 1. flip one sign
        flips: list[tuple[sp.Basic, sp.Basic]] = [(tree, _ev(-_ev(tree)))] if not isinstance(tree, sp.Add) else []
        for path, node in nodes:
            if isinstance(node, sp.Add) and len(node.args) <= 8:
                for k, t in enumerate(node.args):
                    new = _uadd(*[_ev(-u) if j == k else u for j, u in enumerate(node.args)])
                    flips.append((t, _replace_at(tree, path, new)))
        for term, new_tree in flips:
            if self.expired():
                return
            try:
                cand = _evaluated(form.with_side(i, new_tree))
                if self.equiv_prev(cand):
                    if solution_line:
                        expl = f"The sign of the result {where} is wrong."
                    elif self._given(term):
                        expl = f"Check the sign of {_plain(term)} {where}: it should be the other way round."
                    else:
                        expl = f"One term {where} has the wrong sign."
                    self.add("sign_error", "Sign error", expl, _S_SIGN, _state_latex(cand))
            except Exception:  # noqa: BLE001
                log.debug("sign repair failed", exc_info=True)
        # 2. change one number
        like_monos = self._prev_monomial_counts()
        for path, node in nodes:
            if self.expired():
                return
            if not node.is_Number or node in (-1, 1) and path and self._parent(tree, path).is_Mul:
                continue
            parent = self._parent(tree, path) if path else None
            in_exp = isinstance(parent, sp.Pow) and path[-1] == 1
            if in_exp and node in (-1, sp.Rational(1, 2)):
                continue
            try:
                self._number_fix(form, i, tree, path, node, in_exp, like_monos, where)
            except Exception:  # noqa: BLE001
                log.debug("number repair failed", exc_info=True)

    @staticmethod
    def _parent(tree: sp.Basic, path: tuple[int, ...]) -> sp.Basic:
        node = tree
        for k in path[:-1]:
            node = node.args[k]
        return node

    def _prev_monomial_counts(self) -> dict[sp.Basic, int]:
        counts: dict[sp.Basic, int] = {}
        for i in range(self.pu.n_sides):
            for _, node in _walk(self.pu.side(i)):
                pieces: list[sp.Basic] = []
                if isinstance(node, sp.Add):
                    pieces = list(node.args)
                elif isinstance(node, sp.Mul) and any(isinstance(f, sp.Add) for f in node.args):
                    pieces = _terms(sp.expand(_ev(node)))
                for t in pieces:
                    m = _coeff_mono(t)[1]
                    if m.free_symbols:
                        counts[m] = counts.get(m, 0) + 1
        return counts

    def _solve_z(self, form: _State, i: int, tree_z: sp.Basic) -> Optional[sp.Rational]:
        st = _evaluated(form.with_side(i, tree_z))
        for numer in (False, True):
            f = self._f(st, numer) if st.rhs is not None else st.lhs - self.pv.lhs
            p = self.vals(self._f(self.pv, numer)) if st.rhs is not None else None
            if f is None:
                return None
            a = self.vals(f.xreplace({_Z: sp.Integer(0)}))
            a1 = self.vals(f.xreplace({_Z: sp.Integer(1)}))
            if a is None or a1 is None:
                continue
            b = [y - x for x, y in zip(a, a1)]
            if st.rhs is None:
                for x, y in zip(a, b):
                    if abs(y) > 1e-9:
                        return _nice(-x / y)
                return None
            if p is None:
                continue
            for r, s in ((0, 1), (0, 2), (1, 2)):
                det = -b[r] * p[s] + b[s] * p[r]
                if abs(det) > 1e-9:
                    z = (a[r] * p[s] - a[s] * p[r]) / det
                    return _nice(z)
            if not numer and not _has_den(self.pv.lhs - self.pv.rhs):
                return None
        return None

    def _number_fix(self, form: _State, i: int, tree: sp.Basic, path: tuple[int, ...], node: sp.Basic,
                    in_exp: bool, like_monos: dict[sp.Basic, int], where: str) -> None:
        z = self._solve_z(form, i, _replace_at(tree, path, _Z))
        if z is None or z == node:
            return
        cand = _evaluated(form.with_side(i, _replace_at(tree, path, z)))
        if not self.equiv_prev(cand):
            return
        orig = node
        delta = abs(z - orig)
        corrected = _state_latex(cand)
        if z == -orig:
            self.add("sign_error", "Sign error",
                     f"The sign of the result {where} is wrong." if form.lhs in self.syms
                     else f"Check the sign of {_plain(orig)} {where}.", _S_SIGN - 0.01, corrected)
            return
        if in_exp:
            if delta <= 3:
                self.add("exponent_rule", "Exponent rule",
                         f"The exponent {_plain(orig)} {where} is off: recheck which exponent rule applies here.",
                         _S_NUMFIX, corrected)
            return
        big = max(abs(orig), abs(z), 1)
        if not (delta <= 2 or (delta <= 12 and delta <= sp.Rational(1, 2) * big)):
            return
        score = _S_NUMFIX - (0 if delta <= 2 else 0.14) - (0 if z.is_Integer == orig.is_Integer else 0.08)
        term = self._enclosing_term(tree, path)
        c, m = _coeff_mono(term)
        if m.free_symbols and abs(c) == abs(orig) and like_monos.get(m, 0) >= 2:
            self.add("combine_like_terms", "Like terms added up wrongly",
                     f"The {_plain(m)} terms were combined with the wrong total; recheck that addition.",
                     score, corrected)
            return
        self.add("arithmetic_error", "Arithmetic slip",
                 f"Recheck the arithmetic that gave {_plain(orig)} {where}.", score, corrected)

    @staticmethod
    def _enclosing_term(tree: sp.Basic, path: tuple[int, ...]) -> sp.Basic:
        """The term (child of an Add, or the whole side) that contains the node at ``path``."""
        node, term = tree, tree
        for k in path:
            if isinstance(node, sp.Add):
                term = node.args[k]
            node = node.args[k]
        return term

    def identity(self) -> Optional[str]:
        m = self.match(self.pv, self.nv)
        if m is None:
            return None
        if m[0] == "flipped":
            neg = any(t.as_coeff_Mul()[0] < 0 for side in (self.pv.lhs, self.pv.rhs)
                      for t in _terms(sp.expand(side)) if t.free_symbols and t.as_coeff_Mul()[0].is_Number)
            expl = ("When you multiply or divide both sides of an inequality by a negative number, the inequality "
                    "sign must flip." if neg else
                    "The inequality sign points the wrong way compared with the line before.")
            fixed = replace(self.nv, rel=_REL_FLIP[self.nv.rel or "="])
            self.add("inequality_direction", "Inequality sign not flipped" if neg else "Inequality sign reversed",
                     expl, _S_FLIP_INEQ, _state_latex(fixed) if self.equiv_prev(fixed) else None)
        elif m[0] == "strictness":
            fixed = replace(self.nv, rel=_REL_STRICT[self.nv.rel or "<"])
            self.add("other", "Strict and non-strict mixed up",
                     "The inequality changed between strict (< or >) and 'or equal to' (≤ or ≥) without a reason.",
                     _S_STRICT, _state_latex(fixed) if self.equiv_prev(fixed) else None)
        return m[0]

    def factoring(self) -> None:
        for i in range(self.pv.n_sides):
            pu_side, nu_side = self.pu.side(i), self.nu.side(i)
            if self.pv.n_sides == 2:
                a, b = self.vals(self.pv.side(1 - i)), self.vals(self.nv.side(1 - i))
                if a is None or b is None or any(abs(x - y) > 1e-8 * max(1.0, abs(x)) for x, y in zip(a, b)):
                    continue
            if not isinstance(pu_side, sp.Add) or not isinstance(nu_side, sp.Expr):
                continue
            factored = (isinstance(nu_side, sp.Mul) and any(isinstance(f, sp.Add) for f in nu_side.args)) or (
                isinstance(nu_side, sp.Pow) and isinstance(nu_side.base, sp.Add) and nu_side.exp.is_Integer
                and nu_side.exp >= 2)
            if not factored:
                continue
            pval = self.pv.side(i)
            if not pval.free_symbols or not pval.is_polynomial(*pval.free_symbols):
                continue
            fac = sp.factor(pval)
            fixed = self.nv.with_side(i, fac)
            corrected = _state_latex(fixed) if (fac != pval and self.equiv_prev(fixed)) else None
            self.add("factoring_error", "Factoring mistake",
                     f"Multiplying your factors back out does not give {_plain(pu_side)}, so the factoring is off.",
                     _S_STRUCT, corrected)

    def _roots(self, st: _State, x: sp.Symbol) -> Optional[list[complex]]:
        if isinstance(st.rhs, sp.FiniteSet):
            if st.lhs != x:
                return None
            return sorted((complex(sp.N(v)) for v in st.rhs), key=lambda c: c.real)
        if st.rhs is None or isinstance(st.rhs, sp.Set):
            return None
        num, den = sp.fraction(sp.together(st.lhs - st.rhs))
        poly = sp.Poly(num, x)
        if poly.degree() < 1 or poly.degree() > 6 or not all(c.is_Rational for c in poly.all_coeffs()):
            return None
        out: list[complex] = []
        for r in poly.nroots(n=15):
            c = complex(r)
            if abs(c.imag) > 1e-9:
                continue
            dv = complex(sp.N(den.xreplace({x: sp.Float(c.real)}))) if den.free_symbols else 1
            if abs(dv) < 1e-9:
                continue
            if all(abs(c.real - o.real) > 1e-7 for o in out):
                out.append(complex(c.real))
        return sorted(out, key=lambda c: c.real)

    def solution_sets(self) -> None:
        if self.pv.rel != "=" or self.nv.rel != "=" or len(self.syms) != 1:
            return
        x = self.syms[0]
        sp_, sn = self._roots(self.pv, x), self._roots(self.nv, x)
        if sp_ is None or sn is None or not sn:
            return

        def has(s: list[complex], v: complex) -> bool:
            return any(abs(v.real - o.real) < 1e-6 for o in s)

        if len(sp_) == len(sn) and all(has(sn, v) for v in sp_):
            return
        solution_line = self.nv.lhs == x and (isinstance(self.nv.rhs, sp.FiniteSet) or not self.nv.rhs.free_symbols)
        corrected = self._solution_latex(x) if solution_line else None
        neg = [complex(-v.real) for v in sp_]
        if len(sn) == len(sp_) and all(has(sn, v) for v in neg) and not all(has(sp_, v) for v in neg):
            self.add("sign_error", "Solutions have the wrong signs",
                     "The solutions came out with the wrong signs. If x - a = 0, then x = +a, "
                     "and if x + a = 0, then x = -a.", _S_SOLSET, corrected)
        elif all(has(sp_, v) for v in sn) and len(sn) < len(sp_):
            missing = [v for v in sp_ if not has(sn, v)]
            lhs_v, rhs_v = _ev(self.pu.lhs), _ev(self.pu.rhs)
            square_eq = any(isinstance(a, sp.Pow) and a.exp.is_Integer and a.exp % 2 == 0 and not b.free_symbols
                            for a, b in ((lhs_v, rhs_v), (rhs_v, lhs_v)))
            if all(has(sn, complex(-v.real)) for v in missing) or square_eq:
                fixed = None
                lhs = _ev(self.pu.lhs)
                if not solution_line and isinstance(lhs, sp.Pow) and lhs.exp == 2 and not self.pv.rhs.free_symbols:
                    fixed = f"{_tex(lhs.base)}=\\pm {_tex(sp.sqrt(self.pv.rhs))}"
                self.add("root_error", "Missing the negative root",
                         "Taking a square root gives two answers, a positive one and a negative one; "
                         "one of them is missing here.", _S_SOLSET, corrected or fixed)
            else:
                self.add("other", "A solution was lost",
                         "A solution was lost in this step. Dividing both sides by something that contains the "
                         "variable can remove a solution.", _S_LOST, corrected)
        elif all(has(sn, v) for v in sp_) and len(sn) > len(sp_):
            self.add("other", "An extra solution appeared",
                     "This step adds a solution that the line before does not have.", _S_LOST, corrected)

    def _solution_latex(self, x: sp.Symbol) -> Optional[str]:
        num, den = sp.fraction(sp.together(self.pv.lhs - self.pv.rhs))
        poly = sp.Poly(num, x)
        if poly.degree() > 4:
            return None
        roots = [r for r in sp.roots(poly) if r.is_real and (not den.free_symbols or den.subs(x, r) != 0)]
        if not roots:
            return None
        return r" \text{ or } ".join(f"{_tex(x)}={_tex(r)}" for r in sorted(roots, key=lambda r: float(r)))

    def solution_answers(self) -> list[str]:
        """Text forms of the previous line's solution(s), for the answer-leak guard."""
        if self.pv.rel != "=" or len(self.syms) != 1:
            return []
        try:
            roots = self._roots(self.pv, self.syms[0]) or []
        except Exception:  # noqa: BLE001
            return []
        out = []
        for r in roots:
            v = _nice(r)
            if v is not None:
                out.append(str(v))
        return out

    # ---- driver

    def run(self) -> Optional[_Hyp]:
        rel = self.identity()
        if rel == "equiv":
            return None
        steps = [self.factoring, self.solution_sets, self.forward_structural]
        if self.pv.rhs is not None:
            steps.append(self.forward_equation)
        steps.append(self.backward)
        for step in steps:
            if self.expired():
                break
            try:
                step()
            except Exception:  # noqa: BLE001 - a failing generator only loses its own hypotheses
                log.debug("generator %s failed", step.__name__, exc_info=True)
        if not self.hyps:
            return None
        self.hyps.sort(key=lambda h: -h.score)
        best = self.hyps[0]
        rival = next((h for h in self.hyps[1:] if h.error_type != best.error_type), None)
        if rival is not None and rival.score >= best.score - 0.03:
            best.score *= 0.85  # two different explanations fit about equally well
        return best


# ---------------------------------------------------------------------------------------------- public API


def _other(title: str, explanation: str, confidence: float = _S_OTHER) -> ErrorDiagnosis:
    return ErrorDiagnosis(error_type="other", title=title, explanation=explanation, corrected_step_latex=None,
                          confidence=confidence)


def _leaks(expl: str, prev: ParsedStep, nxt: ParsedStep, answers: list[str]) -> bool:
    """True if the explanation contains a number not written in either line (could reveal a result)."""
    given = set(re.findall(r"\d+(?:\.\d+)?", f"{prev.raw} {prev.normalized} {nxt.raw} {nxt.normalized}"))
    nums = re.findall(r"\d+(?:\.\d+)?", expl)
    if any(n not in given for n in nums):
        return True
    return any(re.search(rf"=\s*{re.escape(a)}(?![\d/.])", expl) for a in answers)


def diagnose(prev: ParsedStep, nxt: ParsedStep, eq: EquivalenceResult) -> ErrorDiagnosis:
    """Say what kind of slip turned ``prev`` into the wrong step ``nxt``. Never raises."""
    try:
        if eq.status != "error":
            return _other("No specific mistake identified",
                          "This step was not marked wrong, so there is no mistake to describe.", 0.1)
        if prev.kind == "unsupported" or nxt.kind == "unsupported" or prev.lhs is None or nxt.lhs is None:
            return _other("Could not analyse this step",
                          "One of these lines could not be read as math, so the mistake can't be pinpointed.", 0.1)
        if (prev.kind == "eq") != (nxt.kind == "eq") or (prev.kind == "expr") != (nxt.kind == "expr"):
            return _other("The kind of line changed",
                          "This line is a different kind of statement than the line before (for example an equation "
                          "became an expression, or an equals sign became an inequality).", 0.4)
        search = _Search(prev, nxt)
        best = search.run()
        if best is None:
            if eq.relation == "loses_solutions":
                return _other("A solution was lost", "This step loses a solution that the line before has. Dividing "
                              "both sides by something that contains the variable can do this.", 0.4)
            if eq.relation == "gains_solutions":
                return _other("An extra solution appeared",
                              "This step adds a solution that the line before does not have.", 0.4)
            return _other(*_GENERIC["other"])
        expl = best.explanation
        if _leaks(expl, prev, nxt, search.solution_answers()) or (
            best.corrected and best.corrected.replace(" ", "") in expl.replace(" ", "")
        ):
            expl = _GENERIC[best.error_type][1]
        return ErrorDiagnosis(error_type=best.error_type, title=best.title, explanation=expl,
                              corrected_step_latex=best.corrected, confidence=round(min(best.score, 0.95), 2))
    except Exception:  # noqa: BLE001 - diagnosis must never break the pipeline
        log.warning("diagnose failed; returning generic diagnosis", exc_info=True)
        return _other(*_GENERIC["other"])
