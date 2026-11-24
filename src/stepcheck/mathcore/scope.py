"""Page-level scope check: is this page one chain of single-variable algebra steps that StepCheck can judge?

Why: the parser decides scope one line at a time, so a page that is out of scope as a WHOLE can still look like
an algebra chain once it is read line by line. The evaluation found confident verdicts on a system of two
equations solved by elimination, on two chalkboards of topology notes and on a whiteboard with `1+1=3-1` and a
scribbled number (docs/EVALUATION.md, known issue 5). `classify_scope` looks at all the lines of a page
together, after transcription and before any step is checked, and says "out of scope" with a reason code and a
plain-language message that fits the `unsupported_problem_type` error (or `too_few_steps` / `no_math_found`).

Pure: no I/O, no model calls; it only parses the lines (`mathcore.parse.parse_step`, cheap).

Direction of errors: a wrong "out of scope" is an abstention (safe); a wrong "in scope" lets the checker give a
verdict on a page it does not understand. The rules are tuned to reject out-of-scope pages but to keep the
false-reject rate on in-scope synthetic reads at or below ~2% (numbers in docs/devlog/robustness-fixes.md).

Rules, first match wins (codes in `ScopeCode`):
  * `no_math_lines` / `single_line`: fewer than two math lines (nothing to check step by step); with prose
    around them (>= 6 words on >= 2 lines) it is `text_dominated` instead (a word problem).
  * `system_of_equations`: a brace / cases layout (`\\begin{cases}`, `\\left\\{`, a cleaned environment that held
    two relations), a line with several equations, two or more equations in the same TWO unknowns where each
    unknown is also worked on alone somewhere, or answers for two different unknowns (`x = 1` and `y = 4/3`)
    on a page where some line uses both.
  * `advanced_math`: at least 2 math lines, and >= 40% of them, use notation outside school algebra (calculus,
    trig, logs, matrices, sets, geometry symbols, function notation, subscripts, primes, Greek letters).
  * `diagram_or_geometry`: at least 2 math lines, and >= 40% of them, are written in capital-letter variables
    (points A, B, C; spaces X, Y; maps F, G), which school algebra working does not use.
  * `text_dominated`: words outnumber math: >= 12 prose words outside headers, on at least as many lines as there
    are math lines.
  * `no_progression`: at least two consecutive pairs of readable lines and NONE of them can be a step (an
    equation followed by an equation, or an expression followed by an expression, not two bare numbers):
    a number sentence followed by scribbled numbers is not working to check.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Literal, Optional, Sequence

from stepcheck.mathcore import parse as mparse
from stepcheck.mathcore.types import ParsedStep
from stepcheck.transcribe.normalize import is_problem_label, prose_words

__all__ = [
    "ScopeCode",
    "ScopeDecision",
    "ScopeLine",
    "approximate_step_indices",
    "approximate_step_message",
    "classify_scope",
]

ScopeCode = Literal[
    "in_scope",
    "no_math_lines",
    "single_line",
    "system_of_equations",
    "advanced_math",
    "diagram_or_geometry",
    "text_dominated",
    "no_progression",
]

ADVANCED_SHARE = 0.4  # share of math lines with advanced notation / capital-letter variables to reject a page
MIN_FLAGGED_LINES = 2
TEXT_MIN_WORDS = 12
TEXT_MIN_WORDS_ONE_LINE = 6  # a page with one math line and this many prose words is a word problem

_ACTION_SCOPE = (
    "StepCheck checks one chain of algebra steps: arithmetic, simplifying, linear and quadratic equations, "
    "inequalities, exponents and radicals, one unknown at a time. Try a problem like that."
)
_MESSAGES: dict[str, tuple[str, str, Optional[str]]] = {
    # code: (message, user_action, error code for the report)
    "in_scope": ("", "", None),
    "no_math_lines": ("I couldn't find any lines of math in this photo.",
                      "Check that the photo shows your working, then retake it or type your steps instead.",
                      "no_math_found"),
    "single_line": ("There is only one line of math here, so there are no steps to check.",
                    "Add the next line of your working, then check again.", "too_few_steps"),
    "system_of_equations": ("This looks like a system of equations: several unknowns solved together. "
                            "StepCheck checks one equation in one unknown at a time, so it can't check this page.",
                            "Check one equation with one unknown at a time, for example after you have found y.",
                            "unsupported_problem_type"),
    "advanced_math": ("This page uses math beyond school algebra (like calculus, trigonometry, logarithms, sets "
                      "or function notation), which StepCheck can't check.", _ACTION_SCOPE,
                      "unsupported_problem_type"),
    "diagram_or_geometry": ("This looks like geometry, a diagram or lecture notes rather than a line-by-line "
                            "algebra solution, so StepCheck can't check it.", _ACTION_SCOPE,
                            "unsupported_problem_type"),
    "text_dominated": ("This page is mostly words, not math steps, so there is no working for StepCheck to check.",
                       "Write the equation you set up and the steps after it, one per line, then check again.",
                       "unsupported_problem_type"),
    "no_progression": ("These lines don't look like steps of one solution (each step should rewrite the line "
                       "above it), so StepCheck can't check them.",
                       "Write your working one step per line, each line following from the one above, then "
                       "check again.", "unsupported_problem_type"),
}

_ADVANCED_REASONS = (
    mparse.R_TRIG, mparse.R_LOG, mparse.R_CALC, mparse.R_MATRIX, mparse.R_GREEK, mparse.R_SETS, mparse.R_GEOM,
    mparse.R_FUNC_NOTATION, mparse.R_OTHER_FUNC, mparse.R_SUBSCRIPT, mparse.R_PRIME, mparse.R_FACTORIAL,
    mparse.R_NORM,
)
_ADVANCED_PREFIXES = tuple(r.split("{", 1)[0] for r in _ADVANCED_REASONS)
_SYSTEM_PREFIX = mparse.R_SYSTEM
_TOO_MANY_PREFIX = mparse.R_TOO_MANY_VARS.split("{", 1)[0]
_WORDS_PREFIX = mparse.R_WORDS.split("{", 1)[0]

_BRACE_RE = re.compile(
    r"\\begin\{(?:cases|array|aligned|align\*?|eqnarray\*?|gathered|split)\}|\\left\\\{|\\lbrace|^\s*\\\{"
)
_RELATION_RE = re.compile(r"(?<![<>!])=(?!=)|[<>≤≥]|\\(?:le|ge|leq|geq|lt|gt)(?![A-Za-z])")
_LINE_BREAK_RE = re.compile(r"\\\\|\n")
_CAPITAL_VAR_RE = re.compile(r"(?<![\\A-Za-z])[A-Z](?![A-Za-z])")
_LATEX_CMD_RE = re.compile(r"\\[A-Za-z]+")
_HEADER_WORDS = frozenset(
    "name date period class solve simplify expand factor factorise factorize evaluate find answer check show "
    "work problem question homework given step for the and".split()
)


@dataclass(frozen=True)
class ScopeLine:
    """One transcribed (or typed) line. `notes` are the transcriber's notes (e.g. "removed LaTeX environment")."""

    text: str
    is_math: bool = True
    notes: str = ""


@dataclass(frozen=True)
class ScopeDecision:
    in_scope: bool
    code: ScopeCode
    message: str  # plain language, for AppError.message ("" when in scope)
    user_action: str  # for AppError.user_action ("" when in scope)
    error_code: Optional[Literal["unsupported_problem_type", "too_few_steps", "no_math_found"]]
    evidence: tuple[int, ...] = ()  # indices (into the input) of the lines behind the decision


def _as_line(item: Any) -> Optional[ScopeLine]:
    """Accept a str, a ScopeLine or anything with `.text` (e.g. transcribe.TranscribedLine); skip failed lines."""
    if isinstance(item, ScopeLine):
        return item
    if isinstance(item, str):
        return ScopeLine(item)
    text = getattr(item, "text", None)
    if not isinstance(text, str):
        return None
    notes = str(getattr(item, "notes", "") or "")
    if notes.startswith(("transcription failed", "skipped:")):
        return None
    return ScopeLine(text, bool(getattr(item, "is_math", True)), notes)


def _decision(code: ScopeCode, evidence: Sequence[int] = ()) -> ScopeDecision:
    message, action, error = _MESSAGES[code]
    return ScopeDecision(code == "in_scope", code, message, action, error, tuple(evidence))  # type: ignore[arg-type]


def _is_header(line: ScopeLine, p: ParsedStep) -> bool:
    """A problem label ('6)', 'Q22') or an instruction / name line the model called math."""
    t = line.text.strip()
    if not line.is_math or is_problem_label(t):
        return True
    if p.kind == "unsupported" and p.reason.startswith(_WORDS_PREFIX):
        words = [w.lower() for w in prose_words(t)]
        return bool(words) and all(w in _HEADER_WORDS for w in words)
    return False


def _is_bare_number(p: ParsedStep) -> bool:
    return p.kind == "expr" and p.lhs is not None and not p.symbols and bool(getattr(p.lhs, "is_Number", False))


def _is_answer(p: ParsedStep) -> Optional[str]:
    """'x = 3' / 'y = 4/3': the variable solved for, else None."""
    if p.kind != "eq" or p.lhs is None or p.rhs is None:
        return None
    if getattr(p.lhs, "is_Symbol", False) and not p.rhs.free_symbols:
        return str(p.lhs)
    if getattr(p.rhs, "is_Symbol", False) and not p.lhs.free_symbols:
        return str(p.rhs)
    return None


def _uses_capital_variables(text: str) -> bool:
    return len(_CAPITAL_VAR_RE.findall(_LATEX_CMD_RE.sub(" ", text))) >= 1


def classify_scope(lines: Sequence[Any], *, parsed: Optional[Sequence[Optional[ParsedStep]]] = None) -> ScopeDecision:
    """Decide whether a page is in scope from its lines (all of them, headers and non-math lines included).

    `lines`: strings (typed steps), `ScopeLine`s, or `TranscribedLine`-like objects with `.text`, `.is_math` and
    `.notes` (failed / skipped lines are ignored). `parsed`: optional `parse_step` results aligned with `lines`
    (re-parsed when missing). Never raises for expected input.
    """
    items: list[tuple[int, ScopeLine, ParsedStep]] = []
    for i, raw in enumerate(lines or ()):
        line = _as_line(raw)
        if line is None or not line.text.strip():
            continue
        p = parsed[i] if parsed is not None and i < len(parsed) and parsed[i] is not None else None
        items.append((i, line, p if p is not None else mparse.parse_step(line.text)))

    text_items = [(i, ln, p) for i, ln, p in items if _is_header(ln, p)]
    math = [(i, ln, p) for i, ln, p in items if not _is_header(ln, p)]

    # --- braces / cases layouts and several equations on one line: a system, whatever else the page has
    brace = [i for i, ln, _ in items
             if _BRACE_RE.search(ln.text) and len(_RELATION_RE.findall(ln.text)) >= 1
             or ("removed LaTeX environment" in ln.notes and len(_RELATION_RE.findall(ln.text)) >= 2)
             or (_LINE_BREAK_RE.search(ln.text) and len(_RELATION_RE.findall(ln.text)) >= 2)]
    several = [i for i, _, p in math if p.kind == "unsupported" and p.reason.startswith(_SYSTEM_PREFIX)]
    if brace or several:
        return _decision("system_of_equations", brace or several)

    if not math:
        return _decision("text_dominated" if _prose_count(text_items) >= TEXT_MIN_WORDS else "no_math_lines",
                         [i for i, _, _ in text_items])
    if len(math) == 1:
        if _prose_count(text_items) >= TEXT_MIN_WORDS_ONE_LINE and len(text_items) >= 2:
            return _decision("text_dominated", [i for i, _, _ in text_items])
        return _decision("single_line", [math[0][0]])

    # --- two unknowns solved together
    pairs: dict[tuple[str, ...], list[int]] = {}
    for i, _, p in math:
        if p.kind == "eq" and len(p.symbols) == 2:
            pairs.setdefault(tuple(sorted(str(s) for s in p.symbols)), []).append(i)
    alone = {str(p.symbols[0]) for _, _, p in math if p.kind != "unsupported" and len(p.symbols) == 1}
    for key, idx in pairs.items():
        # each unknown is also worked on by itself somewhere (12y = 16 ... x = 1): a digit misread as a letter
        # (`-4x` read as `-ux` twice) gives two-letter lines but never a line in the misread letter alone
        if len(idx) >= 2 and set(key) <= alone:
            return _decision("system_of_equations", idx)
    answers: dict[str, int] = {}
    for i, _, p in math:
        v = _is_answer(p)
        if v is not None:
            answers.setdefault(v, i)
    if len(answers) >= 2:
        names = set(answers)
        both = [i for i, _, p in math if len(names & {str(s) for s in p.symbols}) >= 2]
        if both:
            return _decision("system_of_equations", sorted(set(answers.values()) | set(both)))

    # --- notation beyond school algebra, capital-letter variables (diagrams, geometry, lecture notes)
    n = len(math)
    advanced = [i for i, _, p in math if p.kind == "unsupported" and p.reason.startswith(_ADVANCED_PREFIXES)]
    if len(advanced) >= MIN_FLAGGED_LINES and len(advanced) >= ADVANCED_SHARE * n:
        return _decision("advanced_math", advanced)
    capitals = [i for i, ln, p in math
                if _uses_capital_variables(ln.text)
                and ("uppercase_variable" in p.warnings or p.reason.startswith(_TOO_MANY_PREFIX)
                     or p.kind == "unsupported")]
    if len(capitals) >= MIN_FLAGGED_LINES and len(capitals) >= ADVANCED_SHARE * n:
        return _decision("diagram_or_geometry", capitals)

    # --- mostly words
    prose = _prose_count(text_items) + sum(len(prose_words(ln.text)) for _, ln, _ in math)
    if prose >= TEXT_MIN_WORDS and len(text_items) >= len(math):
        return _decision("text_dominated", [i for i, _, _ in text_items])

    # --- lines that cannot be steps of one another
    readable = [(i, p) for i, _, p in math if p.kind != "unsupported"]
    links = list(zip(readable, readable[1:]))
    if len(links) >= 2 and not any(_can_be_step(a, b) for (_, a), (_, b) in links):
        return _decision("no_progression", [i for i, _ in readable])

    return _decision("in_scope")


def _prose_count(items: Sequence[tuple[int, ScopeLine, ParsedStep]]) -> int:
    return sum(len([w for w in prose_words(ln.text) if w.lower() not in _HEADER_WORDS]) for _, ln, _ in items)


def _can_be_step(a: ParsedStep, b: ParsedStep) -> bool:
    """`b` could be a rewrite of `a`: same kind of statement, and not two bare numbers."""
    rel_a, rel_b = a.kind in ("eq", "ineq"), b.kind in ("eq", "ineq")
    if rel_a != rel_b:
        return False
    return not (_is_bare_number(a) and _is_bare_number(b))


# ---------------------------------------------------------------------------------------------
# approximate steps (eval known issue 2)
# ---------------------------------------------------------------------------------------------


def approximate_step_indices(steps: Sequence[Any]) -> list[int]:
    """Indices of steps that state an approximate relation (≈, \\approx, ~=, ...).

    Such a step is never checked (the parser refuses it with `R_APPROX`), and a page that contains one must not be
    reported `verified_correct`: an unchecked approximate answer can hide a wrong value (`x ≈ 21` for x = 11).
    The pipeline can add the warning code `approximate_step` with `approximate_step_message(i)`.
    """
    out = []
    for i, item in enumerate(steps):
        text = item if isinstance(item, str) else getattr(item, "text", None)
        if isinstance(text, str) and mparse.has_approximation(text):
            out.append(i)
    return out


def approximate_step_message(index: int) -> str:
    """Warning text for code `approximate_step` (0-based index in, 1-based step number out)."""
    return (f"Step {index + 1} uses '≈' (approximately equal), so it wasn't checked and the page can't be "
            f"marked correct. Write it with '=' if it is exact.")
