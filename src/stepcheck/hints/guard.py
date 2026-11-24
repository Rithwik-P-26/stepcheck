"""Deterministic leak guard + consistency check for hints (sympy-based, no LLM).

For levels 1-2 a hint must not reveal the corrected step, anything equivalent to it, the solved final
value, or say "the answer is ...". It also must not introduce math that is not in the student's own
lines (the diagnosis comes from a verified symbolic engine; the hint only phrases it) and must not
contradict the diagnosis. The check is conservative: when unsure, reject (the template is safe).
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Literal, Optional

import sympy as sp

from stepcheck.hints import mathx
from stepcheck.mathcore.types import ParsedStep
from stepcheck.schemas import ErrorDiagnosis

log = logging.getLogger(__name__)

GuardKind = Literal["ok", "leak", "new_math", "inconsistent", "format"]


@dataclass
class GuardResult:
    ok: bool
    kind: GuardKind = "ok"
    reason: str = ""


@dataclass
class GuardContext:
    """Everything the guard needs, precomputed once per hint request."""

    prev_raw: str
    nxt_raw: str
    diagnosis: ErrorDiagnosis
    corrected: Optional[ParsedStep] = None
    forbidden_values: list[sp.Expr] = field(default_factory=list)  # novel corrected sides + solutions
    solutions: list[sp.Expr] = field(default_factory=list)
    solve_symbol: Optional[sp.Symbol] = None
    quote_rels: list[tuple[str, sp.Expr, sp.Expr]] = field(default_factory=list)  # unevaluated
    quote_exprs: set[sp.Expr] = field(default_factory=set)  # unevaluated subexpressions of lines
    allowed_numbers: set[sp.Rational] = field(default_factory=set)
    allowed_symbols: set[str] = field(default_factory=set)


# ---- text extraction -------------------------------------------------------------------------

_DELIMITED = re.compile(r"\$\$(.+?)\$\$|\$(.+?)\$|\\\((.+?)\\\)|\\\[(.+?)\\\]|`([^`]+)`", re.S)
_STEP_REF = re.compile(r"\b(?:step|line|row)\s*#?\s*\d+\b", re.I)
_WORD_OPS = [
    (re.compile(r"\bis equal to\b|\bequals?\b", re.I), " = "),
    (re.compile(r"\bplus\b", re.I), " + "),
    (re.compile(r"\bminus\b", re.I), " - "),
    (re.compile(r"\btimes\b|\bmultiplied by\b", re.I), " * "),
    (re.compile(r"\bdivided by\b", re.I), " / "),
]
_TOKEN = re.compile(
    r"\d+(?:\.\d+)?|sqrt|pi|[A-Za-z]+|<=|>=|[+\-*/^=<>()×÷−·²³√≤≥π]|\s+|.", re.S
)
_OPS = set("+-*/^=<>×÷−·√≤≥")
_STATEMENT = re.compile(
    r"\b([A-Za-z])\s+(?:is|should be|must be|would be|will be|becomes|gives)\s+"
    r"(-?\s*\d+(?:\.\d+)?(?:\s*/\s*\d+)?)",
)

_PHRASE_LEAKS = re.compile(
    r"\b(?:the|your|final|correct|right)\s+(?:answer|result|solution)\s+(?:is|=|should be|would be|will be)"
    r"|\banswer\s*(?:is|=|:)"
    r"|\bcorrect(?:ed)?\s+(?:step|line|version|form)\s+(?:is|=|would be|should be|reads)"
    r"|\bit should (?:read|say|look like)\b"
    r"|\bshould (?:read|say)\b"
    r"|\bshould have (?:written|gotten|got)\b",
    re.I,
)
_SAYS_CORRECT = re.compile(
    r"\b(?:this|your|the)\s+(?:step|line|work)\s+(?:is|looks)\s+(?:correct|right|fine|good)\b"
    r"|\bno (?:mistakes?|errors?)\b|\bwell done\b|\bnothing wrong\b",
    re.I,
)

# Distinctive vocabulary per error type, used only to spot a hint that clearly talks about a
# *different* kind of mistake than the verified diagnosis.
_FAMILY: dict[str, tuple[str, ...]] = {
    "sign_error": ("sign", "negative", "minus", "positive", "+", "-"),
    "distribution_error": ("distribut", "bracket", "parenthes", "expand", "each term", "every term"),
    "arithmetic_error": ("arithmetic", "calculat", "add", "subtract", "multipl", "divid", "comput",
                         "sum", "product", "number"),
    "dropped_term": ("dropped", "missing", "disappear", "lost", "left out", "where did", "gone"),
    "combine_like_terms": ("like term", "combin", "collect"),
    "exponent_rule": ("exponent", "power", "squar", "cube"),
    "fraction_error": ("fraction", "denominator", "numerator"),
    "one_side_only": ("both sides", "each side", "other side", "one side", "balance"),
    "factoring_error": ("factor",),
    "root_error": ("root", "radical"),
    "inequality_direction": ("inequality", "flip", "direction", "reverse"),
    "other": (),
}
_DISTINCTIVE = ("distribution_error", "combine_like_terms", "exponent_rule", "fraction_error",
                "factoring_error", "root_error", "inequality_direction")


def extract_snippets(text: str, symbols: set[str]) -> list[str]:
    """Pull math-looking snippets out of free text: $..$, \\(..\\), `..`, and bare expressions."""
    found: list[str] = []
    for m in _DELIMITED.finditer(text):
        found.append(next(g for g in m.groups() if g is not None))
    rest = _DELIMITED.sub(" ; ", text)
    rest = _STEP_REF.sub(" ; ", rest)
    for m in _STATEMENT.finditer(rest):
        if m.group(1) in symbols:
            found.append(f"{m.group(1)} = {m.group(2)}")
    for pat, rep in _WORD_OPS:
        rest = pat.sub(rep, rest)
    span: list[str] = []

    def flush() -> None:
        s = "".join(span).strip()
        span.clear()
        has_digit = any(c.isdigit() for c in s)
        has_op = any(c in _OPS for c in s)
        has_letter = any(c.isalpha() for c in s)
        if has_digit or (has_op and has_letter):
            found.append(s)

    for tok in _TOKEN.findall(rest):
        is_math = (
            tok[0].isdigit()
            or tok in ("sqrt", "pi")
            or tok in _OPS or tok in ("<=", ">=", "(", ")", "²", "³", "π")
            or tok.isspace()
            or (tok.isalpha() and len(tok) == 1 and (tok not in "aAI" or tok in symbols))
        )
        if is_math:
            span.append(tok)
        else:
            flush()
    flush()
    return [s for s in found if s.strip()]


# ---- context ---------------------------------------------------------------------------------


def _raw_numbers(text: str) -> set[sp.Rational]:
    return {abs(sp.nsimplify(n)) for n in re.findall(r"\d+(?:\.\d+)?", text or "")}


def _solutions(step: ParsedStep) -> tuple[Optional[sp.Symbol], list[sp.Expr]]:
    """Real solutions of a one-variable polynomial/rational equation of degree <= 4 (cheap only)."""
    try:
        if step.kind != "eq" or step.lhs is None or step.rhs is None:
            return None, []
        if isinstance(step.rhs, sp.FiniteSet):
            return (step.lhs if isinstance(step.lhs, sp.Symbol) else None), list(step.rhs)
        syms = (step.lhs - step.rhs).free_symbols
        if len(syms) != 1:
            return None, []
        x = next(iter(syms))
        num, _den = sp.fraction(sp.together(step.lhs - step.rhs))
        poly = sp.Poly(sp.expand(num), x)
        if poly.degree() < 1 or poly.degree() > 4:
            return x, []
        sols = [r for r in sp.solve(poly.as_expr(), x) if r.is_real]
        return x, sols
    except Exception:
        return None, []


def _unevaluated_parts(raw: str) -> tuple[list[tuple[str, sp.Expr, sp.Expr]], set[sp.Expr], set[sp.Rational], set[str]]:
    rels: list[tuple[str, sp.Expr, sp.Expr]] = []
    exprs: set[sp.Expr] = set()
    nums: set[sp.Rational] = set()
    syms: set[str] = set()
    for sn in mathx.parse_snippet(raw):
        for side in sn.raw_sides:
            exprs.update(sp.preorder_traversal(side))
            nums |= mathx.numbers_in(side)
            syms |= {str(s) for s in side.free_symbols}
        for side in sn.sides:
            syms |= {str(s) for s in side.free_symbols}
        if sn.rel is not None:
            rels.append((sn.rel, sn.raw_sides[0], sn.raw_sides[1]))
    return rels, exprs, nums, syms


def build_context(*, problem: Optional[str], prev: ParsedStep, nxt: ParsedStep,
                  diagnosis: ErrorDiagnosis) -> GuardContext:
    """Precompute forbidden values and the 'student already wrote this' allow-lists."""
    ctx = GuardContext(prev_raw=prev.raw or prev.latex, nxt_raw=nxt.raw or nxt.latex, diagnosis=diagnosis)
    for raw in {prev.raw, prev.latex, nxt.raw, nxt.latex}:
        if not raw:
            continue
        rels, exprs, nums, syms = _unevaluated_parts(raw)
        ctx.quote_rels += rels
        ctx.quote_exprs |= exprs
        ctx.allowed_numbers |= nums | _raw_numbers(raw)
        ctx.allowed_symbols |= syms
    for st in (prev, nxt):
        ctx.allowed_symbols |= {str(s) for s in st.symbols}
    ctx.allowed_numbers |= _raw_numbers(problem or "") | {sp.Integer(0), sp.Integer(1)}

    if diagnosis.corrected_step_latex:
        ctx.corrected = mathx.parse_full_step(diagnosis.corrected_step_latex)
    c = ctx.corrected
    if c is not None and c.lhs is not None:
        if c.kind == "expr" or c.rhs is None:
            ctx.forbidden_values.append(c.lhs)
        else:
            n_l = nxt.lhs if nxt.kind in ("eq", "ineq") else None
            n_r = nxt.rhs if nxt.kind in ("eq", "ineq") else None
            for side, student in ((c.lhs, n_l), (c.rhs, n_r)):
                if isinstance(side, sp.FiniteSet):
                    ctx.forbidden_values.extend(side)
                elif student is None or not mathx.equivalent(side, student):
                    if not isinstance(side, sp.Symbol):
                        ctx.forbidden_values.append(side)
    for src in (c, prev):
        if src is None:
            continue
        x, sols = _solutions(src)
        if sols:
            ctx.solve_symbol, ctx.solutions = x, sols
            break
    ctx.forbidden_values.extend(s for s in ctx.solutions if s not in ctx.forbidden_values)
    return ctx


# ---- checks ----------------------------------------------------------------------------------


def _squash(s: str) -> str:
    return re.sub(r"[\s$\\{}]", "", s).lower()


def _contains_verbatim(corrected: str, text: str) -> bool:
    """The corrected step appears in the text as a whole token run (spacing / $ / braces ignored).

    Token boundaries matter: the corrected ``2x=1`` must not match inside the student's own ``2x=11``
    or ``12x=1``. Anything that is not a verbatim hit is still checked with sympy by the snippet rules.
    """
    sq = _squash(corrected)
    body = r"[\s$\\{}]*".join(re.escape(ch) for ch in sq)
    return re.search(r"(?<![0-9a-z.])" + body + r"(?![0-9a-z^]|\.\d)", text.lower()) is not None


def _is_quote_rel(ctx: GuardContext, rel: str, a: sp.Expr, b: sp.Expr) -> bool:
    flip = {"<": ">", ">": "<", "<=": ">=", ">=": "<=", "=": "="}
    for qr, qa, qb in ctx.quote_rels:
        if qr == rel and a == qa and b == qb:
            return True
        if flip.get(qr) == rel and a == qb and b == qa:
            return True
    return False


def _bare_check(ctx: GuardContext, ev: sp.Expr, raw: sp.Expr) -> GuardResult:
    if raw in ctx.quote_exprs or ev in ctx.quote_exprs:
        return GuardResult(True)
    if isinstance(ev, sp.Number) and abs(ev) in ctx.allowed_numbers:
        return GuardResult(True)
    for f in ctx.forbidden_values:
        if mathx.equivalent(ev, f) and mathx.complexity(raw) <= mathx.complexity(f):
            return GuardResult(False, "leak", f"reveals a value from the corrected step or the answer ({ev})")
    nums = mathx.numbers_in(raw)
    syms = {str(s) for s in raw.free_symbols}
    if not nums <= ctx.allowed_numbers or not syms <= ctx.allowed_symbols:
        return GuardResult(False, "new_math", f"introduces math not in the student's lines ({raw})")
    return GuardResult(True)


def _rel_check(ctx: GuardContext, sn: mathx.Snippet) -> GuardResult:
    a, b = sn.raw_sides
    if _is_quote_rel(ctx, sn.rel or "=", a, b):
        return GuardResult(True)
    ea, eb = sn.sides
    c = ctx.corrected
    if c is not None and c.kind in ("eq", "ineq") and c.rhs is not None and not isinstance(c.rhs, sp.FiniteSet):
        k = mathx.proportional(ea - eb, c.lhs - c.rhs)
        if k is not None:
            same = sn.rel == c.rel or sn.rel == "=" or c.rel == "="
            flipped = {"<": ">", ">": "<", "<=": ">=", ">=": "<="}.get(c.rel or "") == sn.rel
            if (same and (k > 0 or sn.rel == "=")) or (flipped and k < 0):
                return GuardResult(False, "leak", "states the corrected step (or an equivalent form)")
        if mathx.equivalent(ea, c.lhs) and mathx.equivalent(eb, c.rhs) and sn.rel == c.rel:
            return GuardResult(False, "leak", "states the corrected step")
    if ctx.solve_symbol is not None and sn.rel == "=":
        for var, val in ((ea, eb), (eb, ea)):
            if var == ctx.solve_symbol and any(mathx.equivalent(val, s) for s in ctx.solutions):
                return GuardResult(False, "leak", "states the solved final value")
    for ev, raw in zip(sn.sides, sn.raw_sides):
        r = _bare_check(ctx, ev, raw)
        if not r.ok:
            return r
    return GuardResult(False, "new_math", f"states a relation that is not in the student's lines ({sn.text})")


def _consistent(ctx: GuardContext, text: str) -> GuardResult:
    low = text.lower()
    if _SAYS_CORRECT.search(text):
        return GuardResult(False, "inconsistent", "says the step is correct, but it was verified wrong")
    et = ctx.diagnosis.error_type if ctx.diagnosis.error_type in _FAMILY else "other"
    own = _FAMILY[et]
    diag_text = f"{ctx.diagnosis.title} {ctx.diagnosis.explanation}".lower()
    others = [t for t in _DISTINCTIVE if t != et and any(w in low for w in _FAMILY[t])]
    if not others:
        return GuardResult(True)
    if any(w in low for w in own):
        return GuardResult(True)
    if any(any(w in diag_text and w in low for w in _FAMILY[t]) for t in others):
        return GuardResult(True)  # the diagnosis itself uses that vocabulary
    return GuardResult(False, "inconsistent", f"talks about a different kind of mistake ({others[0]})")


def check_hint(text: str, ctx: GuardContext, *, check_consistency: bool = True) -> GuardResult:
    """Run every level-1/2 check on a hint. Never raises (internal errors reject the hint)."""
    try:
        if _PHRASE_LEAKS.search(text):
            return GuardResult(False, "leak", "uses an answer-giving phrase")
        corr = ctx.diagnosis.corrected_step_latex
        if corr and len(_squash(corr)) >= 3 and _contains_verbatim(corr, text):
            return GuardResult(False, "leak", "contains the corrected step verbatim")
        symbols = ctx.allowed_symbols | ({str(ctx.solve_symbol)} if ctx.solve_symbol else set())
        for snippet in extract_snippets(text, symbols):
            if mathx.has_huge_power(snippet):  # 9^9^9 would block the server while sympy evaluates it
                return GuardResult(False, "format", "contains a number too large to check")
            for sn in mathx.parse_snippet(snippet):
                r = _rel_check(ctx, sn) if sn.rel else _bare_check(ctx, sn.sides[0], sn.raw_sides[0])
                if not r.ok:
                    return r
        if check_consistency:
            return _consistent(ctx, text)
        return GuardResult(True)
    except Exception as exc:  # defensive: an unexpected sympy failure must not let a hint through
        log.warning("leak guard error: %s", exc)
        return GuardResult(False, "format", "guard could not check this hint")
