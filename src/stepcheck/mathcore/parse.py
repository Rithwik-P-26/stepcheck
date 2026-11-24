"""Read one step of student math (LaTeX-ish, unicode or ASCII) into sympy objects.

This is the front door of the verifier. The input is whatever a small vision model *thinks* it
read from handwriting, or what the student typed, so it is noisy. Policy: accept what is
unambiguous, repair a few well-known OCR slips (each one recorded in ``warnings``), and otherwise
return ``kind="unsupported"`` with a student-friendly ``reason``. :func:`parse_step` never raises.

Security
    No ``eval``/``exec``/``sympify``/``parse_expr`` is ever applied to the input. A hand-written
    tokenizer accepts an allowlist of tokens, a recursive-descent parser builds a small AST, and
    sympy objects are constructed directly from that AST with ``evaluate=False``. Input length
    (500 chars), token count (200), nesting depth, number length (30 digits), exponent size
    (|n| <= 100) and numeric magnitude (1e300) are bounded, so ``9^9^9``, 10k nested brackets or
    ``__import__('os')`` are rejected in microseconds and nothing is ever evaluated.

Dialects
    * LaTeX subset: ``\\frac \\dfrac \\tfrac \\cfrac`` (``\\frac12`` = 1/2), ``\\sqrt{}``,
      ``\\sqrt[n]{}``, ``^{}``, ``\\cdot \\times \\ast \\div``, ``\\left \\right \\big``, ``\\pi``,
      ``\\le \\leq \\ge \\geq \\lt \\gt``, ``\\pm``, ``|x|``/``\\lvert``, ``\\text{or}``,
      spacing (``\\, \\; \\! \\quad ~``), ``\\boxed{}``, and ``$``/``\\(``/``\\[`` delimiters.
    * Unicode: ``× · ÷ − – — ² ³ ⁻¹ ⁿ √ ∛ π ≤ ≥ ± ½ ¼ …`` and full-width forms.
    * ASCII: ``x^2 x**2 sqrt(x) abs(x) 3(x-2) 2x 1/2 |x| <= >= +/-``.

Reading rules (documented decisions)
    * Implicit multiplication binds like ``*``: ``2x``, ``3(x+1)``, ``(x+1)(x-1)``, ``2(3)``,
      ``xy`` -> x*y (letters are single-letter variables). ``1/2x`` is read with standard
      left-to-right precedence as (1/2)*x and warned ``ambiguous_fraction``.
    * A number may not directly follow a variable or a closing bracket: ``x2``, ``(x+1)2`` and
      ``2 3`` are ``unsupported`` (likely a lost exponent or a misread), never guessed.
    * ``^`` is right-associative (``2^3^2`` = 2^9); unary minus binds looser than ``^``
      (``-x^2`` = -(x^2)); ``x^-1`` is allowed.
    * Numbers are exact: ``0.5`` -> 1/2, ``1/2`` -> Rational(1, 2), ``n%`` -> n/100 (warned).
      ``2\\frac{1}{2}`` / ``2½`` is a mixed number (warned ``mixed_number``).
    * ``e`` and ``i`` are ordinary variables (warned ``e_is_variable`` / ``i_is_variable``);
      ``pi``/``π``/``\\pi`` is sympy.pi. Uppercase letters are distinct variables (warned). Every
      variable is a plain ``sympy.Symbol(name)`` so equal names give equal symbols across steps.
    * Odd roots of negative literals are real (``\\sqrt[3]{-8}`` -> -8^(1/3) real branch).
    * Unbraced roots must be unambiguous: ``√2x`` / ``\\sqrt2 x`` is unsupported.

Structure (for the diagnosis module)
    Objects are built with ``evaluate=False`` and never simplified: ``2(x+3)`` stays
    ``Mul(2, Add(x, 3))``, ``x+x`` stays ``Add(x, x)``, ``6/3`` stays ``Mul(6, Pow(3, -1))``
    (only an integer fraction already in lowest terms becomes a ``Rational`` atom), ``a-b`` is
    ``Add(a, Mul(-1, b))`` with a leading numeric coefficient folded (``-2x`` = ``Mul(-2, x)``).
    Redundant brackets are not representable in sympy and are dropped.

Relations and solution lists
    One top-level relation gives ``eq`` (=) or ``ineq`` (< <= > >=); none gives ``expr``.
    Chained relations (``a=b=c``, ``1<x<3``), ``≠``, ``≈`` are unsupported. Answer lists
    (``x=2 or x=-3``, ``x=2, -3``, ``x=\\pm 3``, ``x=1 \\text{ or } x=4``, ``x \\in \\{2,-3\\}``)
    give ``kind="eq"``, ``lhs=Symbol``, ``rhs=FiniteSet(...)`` and the warning ``solution_set``.

Margin notes
    A note copied onto the end of the line is stripped when unambiguous (``2x=4 (÷2)``,
    ``2x+3=7 | -3``; warned ``stripped_note``). A signed bracket after a relation
    (``2x+3=7 (-3)``) could be a note or a product, so it is ``unsupported``.

Out of scope (``unsupported`` with a reason)
    Words/units, trig, log/ln/exp, calculus (d/dx, ∫, lim, Σ, ∞, primes), matrices/vectors,
    systems (several relations joined by ``,``/``;``/newlines), function notation ``f(x)``,
    subscripts, factorials, Greek letters other than π, sets/logic, geometry symbols, ratios
    ``a:b`` (a ``:`` between numbers in an arithmetic line is read as division, see
    ``_colon_division_context``), ``±`` anywhere except an answer ``x = a ± b``, more than one ``±``, and more than
    two distinct variables.

``latex`` is rendered from the parsed AST (not from sympy), so it keeps the student's structure:
``2\\left(x+3\\right)=14`` -> ``2(x+3)=14``. ``normalized`` is an explicit ASCII form whose sides
sympify to the same value (``2*(x+3)=14``; answer lists as ``x=FiniteSet(2, -3)``).
"""

from __future__ import annotations

import logging
import math
import re
import unicodedata
from dataclasses import dataclass
from fractions import Fraction
from typing import Optional

import sympy as sp

from stepcheck.mathcore.types import ParsedStep

logger = logging.getLogger(__name__)

MAX_INPUT_CHARS = 500
MAX_TOKENS = 200
MAX_DEPTH = 20  # bracket nesting
MAX_FRAMES = 120  # parser recursion frames (unary chains, exponent towers, groups)
MAX_NUMBER_DIGITS = 30
MAX_EXPONENT = 100
MAX_MAGNITUDE = 1e300
MAX_VARIABLES = 2

Node = tuple  # AST node: (tag, *children); tags documented in _Parser

# ---------------------------------------------------------------------------------------------
# Student-facing reasons (kind, short, no jargon)
# ---------------------------------------------------------------------------------------------
R_EMPTY = "There is no math on this line."
R_TOO_LONG = "This line is too long to be a single step."
R_TOO_DEEP = "This line has too many nested brackets to check."
R_INTERNAL = "Something went wrong while reading this line. Try rewriting it more simply."
R_NOT_TEXT = "This step is not text."
R_MULTI_LINE = "This looks like several lines. Enter one step per line."
R_SEVERAL_STEPS = (
    "This line seems to hold more than one step (an arrow or 'therefore' in the middle). "
    "Put each step on its own line."
)
R_CHAINED = (
    "This line has more than one '=' or inequality sign (like a = b = c). "
    "Write one relation per line."
)
R_SYSTEM = "This line has several equations (a system). StepCheck checks one equation per line."
R_LIST = "Commas are only understood in answer lists like x = 2, -3."
R_COMPOUND_INEQ = "Combined inequalities like 'x < 2 or x > 5' aren't supported yet."
R_LEADING_EQ = "This line starts with '='. Write the full equation or expression."
R_TRAILING_EQ = "This line ends with '=' with nothing after it."
R_SEP_EDGE = "This line starts or ends with a comma or 'or'."
R_WORDS = "This line contains words ('{w}'). Keep only the math on this line."
R_TRIG = "Trigonometry (sin, cos, tan, ...) isn't supported yet."
R_LOG = "Logarithms and exponential functions (log, ln, exp) aren't supported yet."
R_CALC = "Calculus (derivatives, integrals, limits, sums, infinity) isn't supported."
R_MATRIX = "Matrices, vectors and aligned layouts aren't supported."
R_GREEK = "Greek letters other than π usually mean trigonometry or geometry, which isn't supported."
R_NEQ = "'≠' (not equal to) statements can't be checked step by step."
R_APPROX = (
    "This step uses '≈' (approximately equal), so it can't be checked exactly. Check this answer yourself, "
    "or write it with '=' if it is exact."
)
R_SETS = "Set and logic notation isn't supported (answers like x = 2 or x = -3 are)."
R_GEOM = "Angles and geometry symbols aren't supported."
R_FUNC_NOTATION = "Function notation like f(x) isn't supported yet; write the expression itself."
R_OTHER_FUNC = "The function '{w}' isn't supported."
R_SUBSCRIPT = "Subscripts like x_1 aren't supported."
R_FACTORIAL = "Factorials (!) aren't supported."
R_PRIME = "Primes like f'(x) (derivatives) aren't supported."
R_COLON = "Ratios or labels with ':' in the middle of a line aren't supported."
R_COLON_LABEL = (
    "Is the number before ':' a problem number or a division (÷)? Write ÷ for division, or leave out the "
    "problem number."
)
R_COLON_AMBIGUOUS = (
    "Is ':' here a division sign (÷) or an equals sign (=)? Both readings make sense, so please write ÷ or =."
)
R_MONEY = "Money amounts aren't supported; write just the numbers."
R_DOTS = "Patterns with '...' can't be checked."
R_NORM = "Double bars (norms) aren't supported."
R_DECORATION = "Accents or crossed-out marks (bars, arrows, cancel) can't be read as math."
R_UNKNOWN_CMD = "The LaTeX command '\\{w}' isn't supported."
R_UNEXPECTED = "Couldn't read the symbol '{w}' here."
R_STRAY_DOT = "A '.' here isn't part of a number. Use · or × for multiplication."
R_ENDS_EARLY = "The line ends too early: something is missing at the end."
R_MISSING_BEFORE = "Something is missing before '{w}'."
R_MISSING_OPERAND = "Two operators in a row near '{w}': a number or letter seems to be missing."
R_UNMATCHED_CLOSE = "There's a '{w}' without a matching opening bracket."
R_BRACKETS = "The brackets don't match up."
R_BRACES = "The { } groups don't match up."
R_EMPTY_BRACKETS = "There are empty brackets on this line."
R_COORDS = "Commas inside brackets (points or intervals) aren't supported."
R_ABS_BARS = "The absolute value bars | | don't match up."
R_LETTER_DIGIT = "'{w}' is unclear: did you mean an exponent (like x^2) or a product (like 2x)? Please rewrite it."
R_PAREN_DIGIT = (
    "A number right after a bracket, like '(x+1)2', is unclear (it may be a lost exponent). "
    "Write (x+1)^2 or 2(x+1)."
)
R_TWO_NUMBERS = "Two numbers next to each other ('{w}') are unclear. Use × or · to multiply."
R_NUMBER_AFTER = "A number can't follow here without an operator. Use × or · to multiply."
R_SQRT_SCOPE = (
    "It's unclear how much the root covers here. Use brackets, like √(2x) or √(2)·x."
)
R_ROOT_INDEX = "Only roots with a whole-number index from 2 to 100 (or a letter) are supported."
R_ROOT_EMPTY = "A square root sign is missing what it applies to."
R_FRAC_PARTS = "A fraction needs a top and a bottom, like \\frac{1}{2}."
R_MIXED = "A whole number next to a fraction like 2\\frac{3}{2} is unclear. Use + or · between them."
R_EXPONENT_MISSING = "An exponent '^' is missing its power."
R_EXP_TOO_BIG = "An exponent here is too large to check (the limit is 100)."
R_TOO_BIG = "The numbers here are too large to check."
R_NUMBER_TOO_LONG = "A number here has too many digits to check."
R_DIV_ZERO = "This line divides by zero, so it can't be checked."
R_THOUSANDS = "Is '{w}' one number with a thousands comma, or a list? Please write it without the comma."
R_PM_PLACE = "± is only supported in answers like x = ±3 or x = 2 ± √5."
R_PM_MANY = "Only one ± per line is supported."
R_PM_ASCII = "'+-' here is unclear: plus-or-minus (±) or plus a negative? Write ± or + (-3)."
R_NOTE = (
    "The bracket at the end looks like a note about what you did, like (-3). "
    "Keep only the math on this line."
)
R_SOLUTION_SELF = "An answer in this list still contains the variable it is solving for."
R_DISJ_VARS = "Each part of an 'or' line must use the same single variable."
R_DISJ_HARD = "Only simple linear or quadratic parts can be combined in an 'or' line."
R_DISJ_NO_VAR = "One part of this 'or' line has no variable to solve for (or is always true)."
R_DISJ_COMPLEX = "One part of this 'or' line has no real solutions, so it can't be read as a list of answers."
R_TOO_MANY_VARS = (
    "This line uses {n} different letters as variables ({w}). "
    "StepCheck checks work with one or two variables."
)

_WARN_TEXT = {
    "solution_set": "Read as a list of answers (a solution set).",
    "from_disjunction": "Solved each part of the 'or' line and combined the answers.",
    "ambiguous_fraction": "Read a/bc as (a/b)·c; add brackets if you meant a/(bc).",
    "ambiguous_exponent": "Read x^1/2 as (x^1)/2; write x^{1/2} for a power of one half.",
    "added_closing_paren": "Added a missing closing bracket.",
    "mismatched_brackets": "Treated mismatched brackets like ( ] as a pair.",
    "doubled_operator": "Read a doubled sign like ++ as a single sign.",
    "double_minus": "Read -- as minus a negative.",
    "doubled_equals": "Read == as =.",
    "reversed_relation": "Read =< as ≤.",
    "x_as_times": "Read 'x' between two numbers as ×.",
    "ocr_digit_repair": "Read a letter O or l inside a number as the digit 0 or 1.",
    "stray_backslash": "Ignored a stray backslash.",
    "dash_as_minus": "Read a dash as a minus sign.",
    "middle_dot_between_digits": "Read · between digits as multiplication, not a decimal point.",
    "mixed_number": "Read a whole number followed by a fraction as a mixed number (2½ = 2 + 1/2).",
    "percent": "Read n% as n/100.",
    "ascii_plus_minus": "Read +- as ±.",
    "ambiguous_comma": "Read a comma between numbers as separating answers, not as a decimal comma.",
    "frac_without_braces": "Read \\frac12 as \\frac{1}{2}.",
    "real_odd_root": "Took the real root of a negative number.",
    "odd_root": "This step takes an odd root of an expression that may be negative.",
    "e_is_variable": "Treated e as a variable, not Euler's number.",
    "i_is_variable": "Treated i as a variable, not the imaginary unit.",
    "uppercase_variable": "Capital letters are treated as variables separate from lowercase ones.",
    "stripped_label": "Ignored a label like (a) at the start of the line.",
    "stripped_note": "Ignored a note about the step, like (÷2) or | -3, at the end of the line.",
    "colon_as_division": "Read ':' between numbers as division (÷).",
}


class _Unsupported(Exception):
    """Internal: the line cannot be read safely; ``reason`` is shown to the student."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class _Ctx:
    """Per-call state: warnings plus any rendering produced before a late scope failure."""

    __slots__ = ("warnings", "latex", "normalized")

    def __init__(self) -> None:
        self.warnings: list[str] = []
        self.latex = ""
        self.normalized = ""

    def warn(self, code: str) -> None:
        if code not in self.warnings:
            self.warnings.append(code)


# ---------------------------------------------------------------------------------------------
# Stage 1: character map (unicode -> ASCII / LaTeX) and decoration stripping
# ---------------------------------------------------------------------------------------------
_DIGITS = frozenset("0123456789")
_SUPERSCRIPTS = dict(zip("⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁽⁾ⁿⁱˣʸ", "0123456789+-()nixy"))
_SUBSCRIPTS = dict(zip("₀₁₂₃₄₅₆₇₈₉₊₋ₓₐₑₙᵢ", "0123456789+-xaeni"))
_VULGAR = "½⅓⅔¼¾⅕⅖⅗⅘⅙⅚⅐⅛⅜⅝⅞⅑⅒"
_DASHES = frozenset("\u2010\u2011\u2012\u2013\u2014\u2015\ufe63\u2796")
_CHAR_MAP = {
    "\u2212": "-",
    "\u00d7": "*", "\u2715": "*", "\u2716": "*", "\u22c5": "*", "\u2219": "*", "\u2217": "*",
    "\u00b7": "*", "\u2022": "*", "\u2062": "*",
    "\u00f7": "/", "\u2215": "/", "\u2044": "/", "\u2797": "/",
    "\u2264": "<=", "\u2266": "<=", "\u2a7d": "<=",
    "\u2265": ">=", "\u2267": ">=", "\u2a7e": ">=",
    "\u00b1": "\\pm ", "\u2213": "\\mp ",
    "\u03c0": "\\pi ", "\u221a": "\\sqrt ", "\u221b": "\\sqrt[3]", "\u221c": "\\sqrt[4]",
    "\u2260": "\\neq ", "\u2248": "\\approx ", "\u2261": "\\equiv ", "\u221d": "\\propto ",
    "\u2243": "\\approx ", "\u2245": "\\approx ", "\u2252": "\\approx ", "\u224a": "\\approx ",
    "\u221e": "\\infty ", "\u222b": "\\int ", "\u2211": "\\sum ", "\u220f": "\\prod ",
    "\u03a3": "\\sum ", "\u03a0": "\\prod ",
    "\u2202": "\\partial ", "\u2207": "\\nabla ",
    "\u2208": "\\in ", "\u2209": "\\notin ", "\u2205": "\\emptyset ", "\u222a": "\\cup ",
    "\u2229": "\\cap ", "\u2282": "\\subset ", "\u2200": "\\forall ", "\u2203": "\\exists ",
    "\u2234": "\\therefore ", "\u2235": "\\because ",
    "\u00b0": "\\circ ", "\u2220": "\\angle ", "\u25b3": "\\triangle ", "\u2206": "\\triangle ",
    "\u22a5": "\\perp ", "\u2225": "\\parallel ",
    "\u21d2": "\\Rightarrow ", "\u27f9": "\\Rightarrow ", "\u2192": "\\to ", "\u27f6": "\\to ",
    "\u21d4": "\\iff ", "\u2026": "\\ldots ", "\u22ef": "\\cdots ",
    "\u2032": "'", "\u2033": "'", "\u2016": "\\|",
    "\u2223": "|", "\u2758": "|", "\u01c0": "|",
    "\u00a0": " ", "\u2009": " ", "\u200a": " ", "\u202f": " ", "\u2002": " ", "\u2003": " ",
    "\u2005": " ", "\u2006": " ", "\u3000": " ", "\t": " ",
    "\u200b": "", "\u200c": "", "\u200d": "", "\ufeff": "", "\u2061": "", "\u2063": "",
}


def _vulgar_latex(ch: str) -> str:
    frac = Fraction(unicodedata.numeric(ch)).limit_denominator(12)
    return f"\\frac{{{frac.numerator}}}{{{frac.denominator}}}"


def _map_chars(text: str, ctx: _Ctx) -> str:
    """Map unicode math to the ASCII/LaTeX the tokenizer understands; superscript runs -> ^{..}."""
    out: list[str] = []
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if "\uff01" <= ch <= "\uff5e":  # full-width ASCII
            ch = chr(ord(ch) - 0xFEE0)
        if ch in _SUPERSCRIPTS or ch in _SUBSCRIPTS:
            table, mark = (_SUPERSCRIPTS, "^") if ch in _SUPERSCRIPTS else (_SUBSCRIPTS, "_")
            j = i
            while j < n and text[j] in table:
                j += 1
            out.append(mark + "{" + "".join(table[c] for c in text[i:j]) + "}")
            i = j
            continue
        if ch in _VULGAR:
            out.append(_vulgar_latex(ch))
        elif ch in _DASHES:
            ctx.warn("dash_as_minus")
            out.append("-")
        else:
            if ch == "\u00b7" and 0 < i < n - 1 and text[i - 1] in _DIGITS and text[i + 1] in _DIGITS:
                ctx.warn("middle_dot_between_digits")
            out.append(_CHAR_MAP.get(ch, ch))
        i += 1
    return "".join(out)


_DELIM_RE = re.compile(r"\\[()\[\]]")
_TAG_RE = re.compile(r"\\tag\*?\s*\{[^{}]*\}")
_UNWRAP_RE = re.compile(r"\\(?:boxed|fbox|underline|framebox)\s*\{")
_TRAIL_RE = re.compile(
    r"(?:\s|[.,;:]|\\\\|\\(?:quad|qquad|checkmark|square|blacksquare|Box|qed|[,;!])(?![A-Za-z])|[✓✔☑∎□■])+$"
)
_LEAD_RES: tuple[tuple[re.Pattern[str], Optional[str]], ...] = tuple(
    (re.compile(p, re.IGNORECASE), w)
    for p, w in (
        (r"^\s*[*•◦▪●]\s+(?=\S)", None),
        (
            r"^\s*(?:step|line|eqn?|equation|q|question|ex|example|part|problem|no)\s*\.?\s*#?\s*"
            r"\d{1,2}[a-z]?\s*[:.)\-]\s*",
            None,
        ),
        (r"^\s*(?:step|line)\s*\d{1,2}\s+", None),
        (r"^\s*\(\s*(?:[a-h]|ii|iii|iv|vi|vii|viii|ix)\s*\)\s+(?=[^\s+\-*/^=)<>])", "stripped_label"),
        (r"^\s*(?:[a-h]|\d{1,2})\s*\)\s*(?=\S)", None),
        (r"^\s*\d{1,2}\s*[.:]\s+(?=[^\d\s.])", None),
        (r"^\s*[a-h]\s*:\s+", None),
        (r"^\s*(?:final\s+answer|answer|ans|solution|sol|given|check|result)(?![A-Za-z])\s*[:.\-]?\s*", None),
        (r"^\s*(?:so|thus|hence|then|therefore|giving|gives|we\s+get|i\.e\.)(?![A-Za-z])\s*[,:]?\s*", None),
        (
            r"^\s*(?:\\therefore|\\Rightarrow|\\implies|\\Longrightarrow|\\longrightarrow|"
            r"\\rightarrow|\\to(?![A-Za-z])|=>|-->|->)\s*",
            None,
        ),
        (
            r"^\s*(?:solve|simplify|expand|factori[sz]e|factor|evaluate|calculate|compute|"
            r"work\s+out|find)(?![A-Za-z])(?:\s+for\s+[a-zA-Z](?![A-Za-z])|\s+[a-zA-Z]\s*(?=:))?"
            r"\s*[:.]?\s*",
            None,
        ),
    )
)


# Margin notes a reader may copy onto the line: "2x = 4 (÷2)", "2x+3 = 7 | -3", "2x+3=7 (-3)".
_NOTE_OP = r"(?:[*/:]|\\div|\\times|\\cdot)"
_NOTE_PAREN_RE = re.compile(r"\s+\(\s*" + _NOTE_OP + r"[^()]*\)\s*$")
_NOTE_BAR_RE = re.compile(r"^([^|]*[=<>][^|]*)\|\s*(?:[-+]|" + _NOTE_OP + r")[^|]*$")
# A signed bracket after an operand (2x+3=7 (-3)) may be a note; after an operator (x = 3 + (-2)) it is math.
_NOTE_SIGNED_RE = re.compile(
    r"[=<>].*[^\s+\-*/×÷·−^(](?<!\\cdot)(?<!\\times)(?<!\\div)(?<!\\ast)\s+\(\s*[-+][^()]*\)\s*$"
)


def _unwrap_commands(s: str) -> str:
    """Replace ``\\boxed{X}`` (and friends) with ``X``; bounded loop."""
    for _ in range(8):
        m = _UNWRAP_RE.search(s)
        if m is None:
            return s
        depth, j = 1, m.end()
        while j < len(s) and depth:
            depth += {"{": 1, "}": -1}.get(s[j], 0)
            j += 1
        if depth:
            raise _Unsupported(R_BRACES)
        s = s[: m.start()] + " " + s[m.end() : j - 1] + " " + s[j:]
    return s


# ASCII spellings of "approximately equal": `x ~= 3.3`, `x =~ 3.3`, `x ~~ 3.3`. A `~` that is LaTeX spacing
# (`x~=~3`) is used on both sides of the `=`, so a line with any other `~` is not read as approximate.
_ASCII_APPROX_RE = re.compile(r"~=|=~|~~")


def has_approximation(text: str) -> bool:
    """True when the text states an approximate relation (≈, \\approx, \\simeq, ~=, ...)."""
    if not isinstance(text, str):
        return False
    s = _map_chars(text, _Ctx())
    if re.search(r"\\(?:approx|simeq|sim|cong|doteq|thickapprox|thicksim|backsim|eqsim)(?![A-Za-z])", s):
        return True
    return _ascii_approx(s)


def _ascii_approx(s: str) -> bool:
    """`~=` / `=~` / `~~` and no other `~` on the line (other tildes mean LaTeX spacing)."""
    found = _ASCII_APPROX_RE.findall(s)
    return bool(found) and s.count("~") == sum(m.count("~") for m in found)


def _clean(raw: str, ctx: _Ctx) -> str:
    """Unicode map, delimiters, single-line check, harmless leading/trailing decoration."""
    s = _map_chars(raw, ctx)
    if _ascii_approx(s):
        raise _Unsupported(R_APPROX)
    label = _NUM_COLON_LABEL_RE.match(s)
    if label and _colon_division_context(s) and not _COLON_RELATION_RE.search(s[label.end():]) and not (
        _COLON_LETTERS_RE.search(_LATEX_CMD_RE.sub(" ", s[label.end():]))
    ):
        # "48 : (2+4)" (division) or "6: (7-3)^2 \\div 2" (problem 6)? Both readings give a different step.
        raise _Unsupported(R_COLON_LABEL)
    if "\\$" in s:
        raise _Unsupported(R_MONEY)
    s = _DELIM_RE.sub(" ", s.replace("$", " "))
    lines = [ln for ln in re.split(r"[\r\n\v\f\u2028\u2029]+", s) if ln.strip()]
    if len(lines) > 1:
        raise _Unsupported(R_MULTI_LINE)
    s = lines[0] if lines else ""
    s = _TAG_RE.sub(" ", _unwrap_commands(s))
    for _ in range(5):
        before = s
        s = _TRAIL_RE.sub("", s)
        for pattern, code in _LEAD_RES:
            s2 = pattern.sub("", s, count=1)
            if s2 != s:
                if code:
                    ctx.warn(code)
                s = s2
        if s == before:
            break
    m = _NOTE_PAREN_RE.search(s)
    if m is not None:
        ctx.warn("stripped_note")
        s = s[: m.start()]
    m = _NOTE_BAR_RE.match(s)
    if m is not None:
        ctx.warn("stripped_note")
        s = m.group(1)
    if _NOTE_SIGNED_RE.search(s):
        raise _Unsupported(R_NOTE)
    return s.strip()


# ---------------------------------------------------------------------------------------------
# Stage 2: tokenizer (allowlist)
# ---------------------------------------------------------------------------------------------
@dataclass(slots=True)
class _Tok:
    kind: str  # num sym pi op rel sep pm lpar rpar lbrace rbrace bar frac sqrt func in setl setr
    text: str
    pos: int
    space: bool = False  # whitespace directly before this token


_CMD_RE = re.compile(r"\\([A-Za-z]+)")
_RUN_RE = re.compile(r"[A-Za-z]+")

_CMD_OPS = {"cdot": "*", "times": "*", "ast": "*", "div": "/"}
_CMD_RELS = {
    "le": "<=", "leq": "<=", "leqslant": "<=", "leqq": "<=",
    "ge": ">=", "geq": ">=", "geqslant": ">=", "geqq": ">=",
    "lt": "<", "gt": ">",
}
_CMD_SKIP = frozenset(
    "left right big Big bigg Bigg bigl bigr Bigl Bigr biggl biggr Biggl Biggr middle displaystyle "
    "textstyle scriptstyle limits nolimits mathstrut strut".split()
)
_CMD_SPACE = frozenset("quad qquad enspace thinspace medspace thickspace space negthinspace".split())
_CMD_TEXT = frozenset("text textrm textit textbf textsf texttt textnormal mbox".split())
_CMD_MATHFONT = frozenset("mathrm mathit mathbf mathsf mathtt mathnormal operatorname boldsymbol bm".split())
_CMD_FRAC = frozenset("frac dfrac tfrac cfrac".split())
_CMD_BAR = frozenset("vert lvert rvert".split())
_GREEK = frozenset(
    "alpha beta gamma delta epsilon varepsilon zeta eta theta vartheta iota kappa lambda mu nu xi "
    "omicron rho varrho sigma varsigma tau upsilon phi varphi chi psi omega Gamma Delta Theta "
    "Lambda Xi Sigma Upsilon Phi Psi Omega".split()
)
_TRIG = frozenset(
    "sin cos tan sec csc cosec cot arcsin arccos arctan asin acos atan sinh cosh tanh sech csch "
    "coth arccot cis".split()
)
_LOGS = frozenset("log ln lg exp".split())
_CALC_CMDS = frozenset(
    "int iint iiint oint sum prod lim limsup liminf partial nabla infty Pi coprod".split()
)
_CMD_REASONS: dict[str, str] = {
    **{name: R_TRIG for name in _TRIG},
    **{name: R_LOG for name in _LOGS},
    **{name: R_CALC for name in _CALC_CMDS},
    **{name: R_GREEK for name in _GREEK},
    **{name: R_MATRIX for name in "begin end matrix pmatrix bmatrix vmatrix cases array substack hline vec overrightarrow".split()},
    **{name: R_NEQ for name in "ne neq".split()},
    **{name: R_APPROX for name in "approx sim simeq cong equiv propto doteq".split()},
    **{name: R_SETS for name in "notin cup cap subset subseteq supset supseteq setminus emptyset varnothing mathbb forall exists neg lnot land wedge mid colon".split()},
    **{name: R_GEOM for name in "angle triangle circ degree perp parallel measuredangle".split()},
    **{name: R_SEVERAL_STEPS for name in "Rightarrow rightarrow implies Longrightarrow longrightarrow to iff Leftrightarrow therefore because Leftarrow impliedby mapsto".split()},
    **{name: R_DECORATION for name in "overline bar hat dot ddot tilde widehat widetilde overbrace underbrace cancel bcancel xcancel sout".split()},
    **{name: R_DOTS for name in "cdots ldots dots vdots ddots".split()},
    "mp": R_PM_PLACE,
    "binom": R_OTHER_FUNC.format(w="binom"),
    "choose": R_OTHER_FUNC.format(w="choose"),
    "Vert": R_NORM,
}
_FUNC_WORDS = frozenset("max min floor ceil mod gcd lcm det sgn sign round root arg".split())
_CALC_WORDS = frozenset("lim int integral sum prod diff deriv dx dy dt du dv inf infty infinity".split())
_WORDS2 = frozenset(
    "am an as at be by do go he if in is it me my no of on so to up us we ok cm mm km kg mg ml ft "
    "yd mi lb oz hr pm st nd rd th eq re im".split()
)
_WORDS3 = frozenset(
    "the and for let not all but are can has its one two six ten use get see yes now sub add mul "
    "ans sol eqn hrs mph per lbs kgs box end why how who was had too off out way set any few new "
    "old big try top put nan deg rad".split()
)
_FUNC_PREFIXES = tuple(sorted(_TRIG | _LOGS, key=len, reverse=True))


def _classify_run(run: str) -> list[tuple[str, str]]:
    """Turn a run of ASCII letters into tokens, or raise for words / unsupported functions."""
    low = run.lower()
    if low == "sqrt":
        return [("sqrt", "")]
    if low == "cbrt":
        return [("sqrt", "3")]
    if low == "abs":
        return [("func", "abs")]
    if low == "pi":
        return [("pi", "pi")]
    if low in ("or", "and"):
        return [("sep", low)]
    if low.startswith("sqrt") and len(low) <= 6:
        return [("sqrt", "")] + _classify_run(run[4:])
    for name in _FUNC_PREFIXES:  # exact name, or name + one letter ("sinx", "lnx")
        if low == name or (low.startswith(name) and len(low) == len(name) + 1):
            raise _Unsupported(R_TRIG if name in _TRIG else R_LOG)
    if low in _CALC_WORDS:
        raise _Unsupported(R_CALC)
    if low in _FUNC_WORDS:
        raise _Unsupported(R_OTHER_FUNC.format(w=run))
    if len(run) == 1:
        return [("sym", run)]
    if (len(run) == 2 and low in _WORDS2) or (len(run) == 3 and low in _WORDS3) or len(run) >= 4:
        raise _Unsupported(R_WORDS.format(w=run[:30]))
    return [("sym", ch) for ch in run]


def _read_braced(s: str, i: int) -> tuple[Optional[str], int]:
    """If ``s[i:]`` (after spaces) starts with ``{``, return (content, index after ``}``)."""
    j = i
    while j < len(s) and s[j] == " ":
        j += 1
    if j >= len(s) or s[j] != "{":
        return None, i
    depth, k = 1, j + 1
    while k < len(s) and depth:
        depth += {"{": 1, "}": -1}.get(s[k], 0)
        k += 1
    if depth:
        raise _Unsupported(R_BRACES)
    return s[j + 1 : k - 1], k


def _scan_number(s: str, i: int, ctx: _Ctx) -> tuple[str, int]:
    """Digits with optional decimal part; repairs O/o/l/I sandwiched in digits and a trailing O."""
    n = len(s)
    buf: list[str] = []
    j = i
    while j < n and s[j] in _DIGITS:
        buf.append(s[j])
        j += 1
    while buf and j + 1 < n and s[j] in "OolI" and s[j + 1] in _DIGITS:
        buf.append("0" if s[j] in "Oo" else "1")
        ctx.warn("ocr_digit_repair")
        j += 1
        while j < n and s[j] in _DIGITS:
            buf.append(s[j])
            j += 1
    if buf and j < n and s[j] == "O" and (j + 1 == n or not s[j + 1].isalnum()):
        buf.append("0")
        ctx.warn("ocr_digit_repair")
        j += 1
    if j + 1 < n and s[j] == "." and s[j + 1] in _DIGITS:
        buf.append("." if buf else "0.")
        j += 1
        while j < n and s[j] in _DIGITS:
            buf.append(s[j])
            j += 1
    text = "".join(buf)
    if sum(c in _DIGITS for c in text) > MAX_NUMBER_DIGITS:
        raise _Unsupported(R_NUMBER_TOO_LONG)
    return text, j


_NUM_COLON_LABEL_RE = re.compile(r"^\s*\d{1,2}\s*:\s+(?=[^\d\s.])")  # same shape as the label rule
_COLON_OTHER_OP_RE = re.compile(r"[=<>+\-*/^]|\\(?:div|times|cdot|frac|sqrt|le|ge|leq|geq|lt|gt)(?![A-Za-z])")
_COLON_RELATION_RE = re.compile(r"[=<>]|\\(?:le|ge|leq|geq|lt|gt)(?![A-Za-z])")
_COLON_LETTERS_RE = re.compile(r"(?<!\\)\b[A-Za-z]|(?<=[0-9)}])[A-Za-z]")
_LATEX_CMD_RE = re.compile(r"\\[A-Za-z]+")


def _colon_division_context(s: str) -> bool:
    """Whether a ':' on this line may be read as division (÷), as many countries write it and as the vision
    model transcribes a handwritten '÷' (seen on 3 of 6 arithmetic pages of the seen test split:
    `(7-3)^{2} : 2+10`).

    Decided by the whole line, never by the colon alone:
      * the line has a digit and no '::' / '\\colon';
      * the line has another arithmetic operator or a relation besides the colon (`12:4=3`, `16 : 2 + 10`);
        a bare `2:3` or `10:30` stays a ratio / time (unsupported);
      * a line with letters needs a relation elsewhere (`x:2 = 5`). Without one, `2x+3 : 7` could be a misread
        `2x+3 = 7`, and reading it as a division would invent a different step, so it stays unsupported.
    Labels like `Q1:` / `a:` are stripped before this (`_LEAD_RES`); `x: 2x=4` is refused in the tokenizer.
    """
    if "::" in s or "\\colon" in s or not re.search(r"\d", s):
        return False
    rest = s.replace(":", " ")
    if not _COLON_OTHER_OP_RE.search(rest):
        return False
    letters = bool(_COLON_LETTERS_RE.search(_LATEX_CMD_RE.sub(" ", rest)))
    return not letters or bool(_COLON_RELATION_RE.search(rest))


class _Tokenizer:
    def __init__(self, s: str, ctx: _Ctx) -> None:
        self.s = s
        self.ctx = ctx
        self.toks: list[_Tok] = []
        self.space = False
        self.colon_div = ":" in s and _colon_division_context(s)

    def add(self, kind: str, text: str, pos: int) -> None:
        self.toks.append(_Tok(kind, text, pos, self.space))
        self.space = False
        if len(self.toks) > MAX_TOKENS:
            raise _Unsupported(R_TOO_LONG)

    def run(self) -> list[_Tok]:
        s, n = self.s, len(self.s)
        i = 0
        while i < n:
            ch = s[i]
            if ch.isspace() or ch == "~":
                self.space = True
                i += 1
            elif ch == "\\":
                i = self._backslash(i)
            elif ch in _DIGITS or (ch == "." and s[i + 1 : i + 2] in _DIGITS and i + 1 < n):
                text, j = _scan_number(s, i, self.ctx)
                self.add("num", text, i)
                i = j
            elif ch.isascii() and ch.isalpha():
                i = self._letters(i)
            else:
                i = self._symbol(i)
        return self.toks

    def _letters(self, i: int) -> int:
        s = self.s
        m = _RUN_RE.match(s, i)
        assert m is not None
        run = m.group(0)
        end = m.end()
        if (
            run in ("x", "X")
            and self.toks
            and self.toks[-1].kind == "num"
            and self.space
            and end < len(s)
            and s[end] == " "
            and s[end:].lstrip(" ")[:1] in _DIGITS
        ):
            self.ctx.warn("x_as_times")
            self.add("op", "*", i)
            return end
        for k, (kind, text) in enumerate(_classify_run(run)):
            self.add(kind, text, i + k)
        return end

    def _backslash(self, i: int) -> int:
        s = self.s
        m = _CMD_RE.match(s, i)
        if m is None:
            nxt = s[i + 1 : i + 2]
            if nxt in (",", ";", ":", "!", " ", ">", ""):
                self.space = True
                return i + 2
            if nxt == "{":
                self.add("setl", "{", i)
                return i + 2
            if nxt == "}":
                self.add("setr", "}", i)
                return i + 2
            if nxt == "%":
                self.add("op", "%", i)
                return i + 2
            if nxt == "\\":
                raise _Unsupported(R_MULTI_LINE)
            if nxt == "|":
                raise _Unsupported(R_NORM)
            self.ctx.warn("stray_backslash")
            return i + 1
        name, end = m.group(1), m.end()
        if name in _CMD_SKIP:
            if name in ("left", "right") and s[end : end + 1] == ".":
                return end + 1
            return end
        if name in _CMD_SPACE:
            self.space = True
            return end
        if name in _CMD_FRAC:
            self.add("frac", name, i)
            return end
        if name == "sqrt":
            self.add("sqrt", "", i)
            return end
        if name in _CMD_OPS:
            self.add("op", _CMD_OPS[name], i)
            return end
        if name in _CMD_RELS:
            self.add("rel", _CMD_RELS[name], i)
            return end
        if name in _CMD_BAR:
            self.add("bar", "|", i)
            return end
        if name == "pi":
            self.add("pi", "pi", i)
            return end
        if name == "pm":
            self.add("pm", "±", i)
            return end
        if name == "in":
            self.add("in", "in", i)
            return end
        if name in ("lbrace", "lbrack"):
            self.add("setl" if name == "lbrace" else "lpar", "{" if name == "lbrace" else "[", i)
            return end
        if name in ("rbrace", "rbrack"):
            self.add("setr" if name == "rbrace" else "rpar", "}" if name == "rbrace" else "]", i)
            return end
        if name in ("lor", "vee"):
            self.add("sep", "or", i)
            return end
        if name in _CMD_TEXT or name in _CMD_MATHFONT:
            return self._text(name, end)
        if name in ("hspace", "vspace", "phantom", "hphantom", "vphantom", "color"):
            _, j = _read_braced(s, end)
            self.space = True
            return j
        reason = _CMD_REASONS.get(name)
        if reason is not None:
            raise _Unsupported(reason)
        if len(name) == 1:  # stray backslash before a single letter, e.g. "\x"
            self.ctx.warn("stray_backslash")
            return i + 1
        raise _Unsupported(R_UNKNOWN_CMD.format(w=name[:20]))

    def _colon_is_division(self, i: int) -> bool:
        """':' at ``i`` sits between two operands on a line where ':' means division."""
        if not self.colon_div or not self.toks or self.toks[-1].kind not in ("num", "sym", "pi", "rpar", "rbrace"):
            return False
        rest = self.s[i + 1 :]
        after = rest.lstrip(" ~")
        if not after:
            return False
        if len(self.toks) == 1 and not self.space and rest[:1] in (" ", "~"):
            return False  # "x: 2x = 4" -- a label, not a division
        if after[0].isdigit() or (after[0].isascii() and after[0].isalpha()) or after[0] in "([{":
            return True
        if after[0] == "." and after[1:2].isdigit():
            return True
        return bool(re.match(r"\\(?:frac|dfrac|tfrac|sqrt|pi|left)(?![A-Za-z])", after))

    def _text(self, name: str, end: int) -> int:
        content, j = _read_braced(self.s, end)
        if content is None:
            return end
        stripped = content.strip()
        low = stripped.lower()
        if low not in (",", ";"):
            low = low.rstrip(",:").strip()
        if not stripped:
            self.space = True
        elif low in ("or", "and", ",", ";"):
            self.add("sep", low, end)
        elif name in _CMD_MATHFONT and re.fullmatch(r"[A-Za-z]+", stripped):
            for kind, text in _classify_run(stripped):
                self.add(kind, text, end)
        elif name in _CMD_MATHFONT and re.fullmatch(r"\d+(?:\.\d+)?", stripped):
            self.add("num", stripped, end)
        else:
            words = re.sub(r"\s+", " ", stripped)[:30]
            low_words = words.lower()
            if any(w in _TRIG for w in re.findall(r"[a-z]+", low_words)):
                raise _Unsupported(R_TRIG)
            if any(w in _LOGS for w in re.findall(r"[a-z]+", low_words)):
                raise _Unsupported(R_LOG)
            raise _Unsupported(R_WORDS.format(w=words))
        return j

    def _symbol(self, i: int) -> int:
        s = self.s
        ch = s[i]
        nxt = s[i + 1 : i + 2]
        if ch == "*":
            if nxt == "*":
                self.add("op", "^", i)
                return i + 2
            self.add("op", "*", i)
            return i + 1
        if ch == "^":
            self.add("op", "^", i)
            return i + 1
        if ch == "+":
            if s.startswith("+/-", i):
                self.add("pm", "±", i)
                return i + 3
            self.add("op", "+", i)
            return i + 1
        if ch == "-":
            if nxt == ">":
                raise _Unsupported(R_SEVERAL_STEPS)
            self.add("op", "-", i)
            return i + 1
        if ch == "/":
            if nxt == "/":
                raise _Unsupported(R_UNEXPECTED.format(w="//"))
            self.add("op", "/", i)
            return i + 1
        if ch == "=":
            if nxt == "=":
                self.ctx.warn("doubled_equals")
                j = i
                while j < len(s) and s[j] == "=":
                    j += 1
                self.add("rel", "=", i)
                return j
            if nxt == "<":
                self.ctx.warn("reversed_relation")
                self.add("rel", "<=", i)
                return i + 2
            if nxt == ">":
                raise _Unsupported(R_SEVERAL_STEPS)
            self.add("rel", "=", i)
            return i + 1
        if ch in "<>":
            if nxt == "=":
                self.add("rel", ch + "=", i)
                return i + 2
            if nxt and nxt in "<>":
                raise _Unsupported(R_NEQ if ch + nxt == "<>" else R_UNEXPECTED.format(w=ch + nxt))
            self.add("rel", ch, i)
            return i + 1
        if ch == "!":
            raise _Unsupported(R_NEQ if nxt == "=" else R_FACTORIAL)
        if ch in "([":
            self.add("lpar", ch, i)
            return i + 1
        if ch in ")]":
            self.add("rpar", ch, i)
            return i + 1
        if ch == "{":
            self.add("lbrace", ch, i)
            return i + 1
        if ch == "}":
            self.add("rbrace", ch, i)
            return i + 1
        if ch == "|":
            if nxt == "|" and self.toks and self.toks[-1].kind in ("op", "rel", "lpar", "sep"):
                raise _Unsupported(R_NORM)
            self.add("bar", "|", i)
            return i + 1
        if ch in ",;":
            self.add("sep", ch, i)
            return i + 1
        if ch == "%":
            self.add("op", "%", i)
            return i + 1
        if ch in "'\"`":
            raise _Unsupported(R_PRIME)
        if ch == "_":
            raise _Unsupported(R_SUBSCRIPT)
        if ch == "&":
            raise _Unsupported(R_MATRIX)
        if ch == ":":
            if self._colon_is_division(i):
                self.ctx.warn("colon_as_division")
                self.add("op", "/", i)
                return i + 1
            raise _Unsupported(R_COLON)
        if ch == ".":
            raise _Unsupported(R_STRAY_DOT)
        if not ch.isascii() and "GREEK" in unicodedata.name(ch, ""):
            raise _Unsupported(R_GREEK)
        shown = ch if ch.isprintable() else repr(ch)
        raise _Unsupported(R_UNEXPECTED.format(w=shown))


def _postprocess(toks: list[_Tok], ctx: _Ctx) -> list[_Tok]:
    """Resolve doubled operators, ASCII ``+-``, and LaTeX ``\\frac12`` digit splitting."""
    out: list[_Tok] = []
    for idx, t in enumerate(toks):
        prev = out[-1] if out else None
        if prev is not None and prev.kind == "op" and t.kind == "op":
            pair = prev.text + t.text
            if pair in ("++", "-+"):
                ctx.warn("doubled_operator")
                continue
            if pair == "+-" and not t.space:
                before = out[-2] if len(out) >= 2 else None
                if before is None or before.kind in ("rel", "lpar", "lbrace", "sep", "setl"):
                    ctx.warn("ascii_plus_minus")
                    out[-1] = _Tok("pm", "±", prev.pos, prev.space)
                    continue
                raise _Unsupported(R_PM_ASCII)
            if pair == "--":
                ctx.warn("double_minus")
        if t.kind == "num" and prev is not None and prev.kind == "frac":
            if len(t.text) == 2 and t.text.isdigit():
                ctx.warn("frac_without_braces")
                out.append(_Tok("num", t.text[0], t.pos, t.space))
                out.append(_Tok("num", t.text[1], t.pos + 1, False))
                continue
            if len(t.text) > 2:
                raise _Unsupported(R_FRAC_PARTS)
        out.append(t)
    depth = max_depth = 0
    for t in out:
        if t.kind in ("lpar", "lbrace", "setl"):
            depth += 1
            max_depth = max(max_depth, depth)
        elif t.kind in ("rpar", "rbrace", "setr"):
            depth -= 1
    if max_depth > MAX_DEPTH:
        raise _Unsupported(R_TOO_DEEP)
    return out


# ---------------------------------------------------------------------------------------------
# Stage 3: recursive-descent parser -> AST
#   ("num", text) ("sym", name) ("pi",) ("group", n) ("add", ((sign, n), ...)) sign in + - ±
#   ("mul", (n, ...)) ("div", num, den, src) src in "/" "frac" ("pow", base, exp) ("neg", n)
#   ("pmu", n) ("sqrt", radicand, index|None) ("abs", n) ("mixed", whole, p, q) ("pct", n)
# ---------------------------------------------------------------------------------------------
_ATOM_START = frozenset({"num", "sym", "pi", "lpar", "lbrace", "frac", "sqrt", "func", "bar"})


@dataclass
class _Item:
    sides: list[Node]
    rels: list[str]
    members: Optional[list[Node]] = None  # for "x \in {a, b}"
    sep: str = ""  # separator before this item ("," ";" "or" "and"); "" for the first item


def _mul(left: Node, right: Node) -> Node:
    if left[0] == "mul":
        return ("mul", left[1] + (right,))
    return ("mul", (left, right))


def _strip_group(node: Node) -> Node:
    while node[0] == "group":
        node = node[1]
    return node


class _Parser:
    def __init__(self, toks: list[_Tok], ctx: _Ctx) -> None:
        self.t = toks
        self.i = 0
        self.ctx = ctx
        self.frames = 0
        self.abs_depth = 0
        self.autoclosed = 0
        self.unbraced_root_end = -1

    # -- helpers ------------------------------------------------------------------------------
    def peek(self, k: int = 0) -> Optional[_Tok]:
        j = self.i + k
        return self.t[j] if j < len(self.t) else None

    def take(self) -> _Tok:
        tok = self.t[self.i]
        self.i += 1
        return tok

    def at(self, kind: str, text: Optional[str] = None) -> bool:
        tok = self.peek()
        return tok is not None and tok.kind == kind and (text is None or tok.text == text)

    def enter(self) -> None:
        self.frames += 1
        if self.frames > MAX_FRAMES:
            raise _Unsupported(R_TOO_DEEP)

    def leave(self) -> None:
        self.frames -= 1

    def _missing(self, tok: Optional[_Tok]) -> str:
        if tok is None:
            return R_ENDS_EARLY
        if tok.kind == "rel":
            return R_MISSING_BEFORE.format(w=tok.text)
        if tok.kind in ("rpar", "rbrace", "setr"):
            return R_UNMATCHED_CLOSE.format(w=tok.text)
        if tok.kind == "op":
            return R_MISSING_OPERAND.format(w=tok.text)
        if tok.kind == "sep":
            return R_SEP_EDGE
        if tok.kind == "bar":
            return R_ABS_BARS
        if tok.kind == "in" or tok.kind == "setl":
            return R_SETS
        return R_UNEXPECTED.format(w=tok.text)

    # -- grammar ------------------------------------------------------------------------------
    def line(self) -> list[_Item]:
        items = [self.item()]
        while self.at("sep"):
            sep = self.take()
            sep_text = sep.text
            while self.at("sep"):  # "x = 2, or x = 3"
                extra = self.take()
                sep_text = "or" if "or" in (sep_text, extra.text) else sep_text
            nxt = self.peek()
            prev = self.t[self.i - 2] if self.i >= 2 else None
            if sep.text == "," and nxt is not None and prev is not None:
                if prev.kind == "num" and nxt.kind == "num" and not nxt.space and not sep.space:
                    if len(nxt.text) == 3 and nxt.text.isdigit():
                        raise _Unsupported(R_THOUSANDS.format(w=f"{prev.text},{nxt.text}"))
                    self.ctx.warn("ambiguous_comma")
            item = self.item()
            item.sep = sep_text
            items.append(item)
        if self.peek() is not None:
            raise _Unsupported(self._missing(self.peek()))
        return items

    def item(self) -> _Item:
        sides = [self.expr()]
        rels: list[str] = []
        while self.at("rel"):
            rels.append(self.take().text)
            sides.append(self.expr())
        if self.at("in"):
            self.take()
            if rels or not (self.at("setl") or self.at("lbrace")):
                raise _Unsupported(R_SETS)
            self.take()
            members = [self.expr()]
            while self.at("sep") and self.peek().text in (",", ";", "or"):  # type: ignore[union-attr]
                self.take()
                members.append(self.expr())
            if not (self.at("setr") or self.at("rbrace")):
                raise _Unsupported(R_SETS)
            self.take()
            return _Item(sides, ["in"], members)
        return _Item(sides, rels)

    def expr(self) -> Node:
        self.enter()
        tok = self.peek()
        if tok is None or tok.kind in ("rel", "sep", "rpar", "rbrace", "setr", "in", "setl"):
            raise _Unsupported(self._missing(tok))
        terms: list[tuple[str, Node]] = [("+", self.term())]
        while True:
            tok = self.peek()
            if tok is not None and tok.kind == "op" and tok.text in "+-":
                self.take()
                terms.append((tok.text, self.term()))
            elif tok is not None and tok.kind == "pm":
                self.take()
                terms.append(("±", self.term()))
            else:
                break
        self.leave()
        if len(terms) == 1:
            return terms[0][1]
        return ("add", tuple(terms))

    def term(self) -> Node:
        left = self.unary()
        while True:
            tok = self.peek()
            if tok is None:
                break
            if tok.kind == "op" and tok.text in "*/":
                self.take()
                nxt = self.peek()
                if nxt is None or nxt.kind in ("rel", "sep", "rpar", "rbrace") or (
                    nxt.kind == "op" and nxt.text in "*/^%"
                ):
                    raise _Unsupported(self._missing(nxt) if nxt is None else R_MISSING_OPERAND.format(w=tok.text))
                right = self.unary()
                if tok.text == "*":
                    left = _mul(left, right)
                else:
                    if left[0] == "pow" and left[2][0] == "num" and not tok.space:
                        self.ctx.warn("ambiguous_exponent")
                    left = ("div", left, right, "/")
                continue
            if tok.kind in _ATOM_START:
                if tok.kind == "bar" and self.abs_depth > 0:
                    break
                self._check_implicit(tok)
                if left[0] == "div" and left[3] == "/":
                    self.ctx.warn("ambiguous_fraction")
                left = _mul(left, self.power())
                continue
            break
        return left

    def _check_implicit(self, tok: _Tok) -> None:
        if self.i == self.unbraced_root_end:
            raise _Unsupported(R_SQRT_SCOPE)
        if tok.kind != "num":
            return
        prev = self.t[self.i - 1]
        if prev.kind == "num":
            raise _Unsupported(R_TWO_NUMBERS.format(w=f"{prev.text} {tok.text}"))
        if prev.kind == "sym":
            raise _Unsupported(R_LETTER_DIGIT.format(w=f"{prev.text}{tok.text}"))
        if prev.kind in ("rpar", "bar", "rbrace"):
            raise _Unsupported(R_PAREN_DIGIT)
        raise _Unsupported(R_NUMBER_AFTER)

    def unary(self) -> Node:
        tok = self.peek()
        if tok is not None and (tok.kind == "pm" or (tok.kind == "op" and tok.text in "+-")):
            self.take()
            self.enter()
            operand = self.unary()
            self.leave()
            if tok.kind == "pm":
                return ("pmu", operand)
            return operand if tok.text == "+" else ("neg", operand)
        return self.power()

    def power(self) -> Node:
        base = self.postfix()
        if self.at("op", "^"):
            if self.i == self.unbraced_root_end:
                raise _Unsupported(R_SQRT_SCOPE)
            self.take()
            self.enter()
            exp = self.exponent()
            self.leave()
            return ("pow", base, exp)
        return base

    def exponent(self) -> Node:
        tok = self.peek()
        if tok is not None and tok.kind == "op" and tok.text in "+-":
            self.take()
            self.enter()
            e = self.exponent()
            self.leave()
            return e if tok.text == "+" else ("neg", e)
        if tok is None or tok.kind not in _ATOM_START:
            raise _Unsupported(R_EXPONENT_MISSING)
        return self.power()

    def postfix(self) -> Node:
        node = self.atom()
        if self.at("op", "%"):
            self.take()
            self.ctx.warn("percent")
            node = ("pct", node)
        return node

    def atom(self) -> Node:
        tok = self.peek()
        if tok is None:
            raise _Unsupported(R_ENDS_EARLY)
        kind = tok.kind
        if kind == "num":
            self.take()
            if self.at("frac") and tok.text.isdigit():
                mixed = self._mixed_fraction()
                if mixed is not None:
                    p, q, end = mixed
                    if 0 < int(p) < int(q):
                        self.i = end
                        self.ctx.warn("mixed_number")
                        return ("mixed", tok.text, p, q)
                    raise _Unsupported(R_MIXED)
            return ("num", tok.text)
        if kind == "sym":
            self.take()
            nxt = self.peek()
            if tok.text in "fgh" and nxt is not None and nxt.kind == "lpar" and not nxt.space:
                raise _Unsupported(R_FUNC_NOTATION)
            return ("sym", tok.text)
        if kind == "pi":
            self.take()
            return ("pi",)
        if kind == "lpar":
            return self.group()
        if kind == "lbrace":
            return self.brace()
        if kind == "bar":
            return self.abs_bars()
        if kind == "frac":
            self.take()
            self.enter()
            num = self.frac_arg()
            den = self.frac_arg()
            self.leave()
            return ("div", num, den, "frac")
        if kind == "sqrt":
            return self.root()
        if kind == "func":
            self.take()
            if self.at("lpar"):
                inner = self.group()
            elif self.at("lbrace"):
                inner = self.brace()
            else:
                raise _Unsupported(R_ENDS_EARLY if self.peek() is None else R_BRACKETS)
            return ("abs", _strip_group(inner))
        raise _Unsupported(self._missing(tok))

    def _mixed_fraction(self) -> Optional[tuple[str, str, int]]:
        t = self.t

        def int_arg(j: int) -> Optional[tuple[str, int]]:
            if j < len(t) and t[j].kind == "num" and t[j].text.isdigit() and len(t[j].text) == 1:
                return t[j].text, j + 1
            if (
                j + 2 < len(t)
                and t[j].kind == "lbrace"
                and t[j + 1].kind == "num"
                and t[j + 1].text.isdigit()
                and t[j + 2].kind == "rbrace"
            ):
                return t[j + 1].text, j + 3
            return None

        a = int_arg(self.i + 1)
        b = int_arg(a[1]) if a else None
        if a is None or b is None:
            return None
        return a[0], b[0], b[1]

    def group(self) -> Node:
        open_tok = self.take()
        self.enter()
        saved, self.abs_depth = self.abs_depth, 0
        if self.at("rpar"):
            raise _Unsupported(R_EMPTY_BRACKETS)
        inner = self.expr()
        tok = self.peek()
        if tok is not None and tok.kind == "rpar":
            self.take()
            if open_tok.text + tok.text not in ("()", "[]"):
                self.ctx.warn("mismatched_brackets")
        elif tok is not None and tok.kind == "sep":
            raise _Unsupported(R_COORDS)
        elif (tok is None or tok.kind == "rel") and self.autoclosed == 0:
            self.autoclosed = 1
            self.ctx.warn("added_closing_paren")
        else:
            raise _Unsupported(R_BRACKETS)
        self.abs_depth = saved
        self.leave()
        return ("group", inner)

    def brace(self) -> Node:
        self.take()
        self.enter()
        saved, self.abs_depth = self.abs_depth, 0
        if self.at("rbrace"):
            raise _Unsupported(R_EMPTY_BRACKETS)
        inner = self.expr()
        if not self.at("rbrace"):
            raise _Unsupported(R_COORDS if self.at("sep") else R_BRACES)
        self.take()
        self.abs_depth = saved
        self.leave()
        return ("group", inner)

    def abs_bars(self) -> Node:
        self.take()
        self.enter()
        self.abs_depth += 1
        inner = self.expr()
        if not self.at("bar"):
            raise _Unsupported(R_ABS_BARS)
        self.take()
        self.abs_depth -= 1
        self.leave()
        return ("abs", inner)

    def frac_arg(self) -> Node:
        tok = self.peek()
        if tok is None:
            raise _Unsupported(R_FRAC_PARTS)
        if tok.kind == "lbrace":
            return self.brace()
        if tok.kind == "num" and len(tok.text) == 1:
            self.take()
            return ("num", tok.text)
        if tok.kind in ("sym", "pi"):
            return self.atom()
        raise _Unsupported(R_FRAC_PARTS)

    def root(self) -> Node:
        tok = self.take()
        self.enter()
        index: Optional[Node] = ("num", tok.text) if tok.text else None
        if index is None and self.at("lpar", "["):
            self.take()
            if self.at("rpar"):
                raise _Unsupported(R_ROOT_INDEX)
            index = self.expr()
            if not self.at("rpar", "]"):
                raise _Unsupported(R_ROOT_INDEX)
            self.take()
        nxt = self.peek()
        if nxt is None:
            raise _Unsupported(R_ROOT_EMPTY)
        if nxt.kind == "lbrace":
            arg = self.brace()
        elif nxt.kind == "lpar":
            arg = self.group()
        elif nxt.kind in ("num", "sym", "pi", "sqrt"):
            arg = self.root() if nxt.kind == "sqrt" else self.atom()
            self.unbraced_root_end = self.i
        else:
            raise _Unsupported(R_ROOT_EMPTY)
        self.leave()
        return ("sqrt", _strip_group(arg), index)


# ---------------------------------------------------------------------------------------------
# Stage 4: AST -> sympy (evaluate=False, structure preserving, bounded)
# ---------------------------------------------------------------------------------------------
def _fold(node: Node) -> Node:
    """Fold a unary minus into a positive numeric literal or a leading numeric coefficient."""
    tag = node[0]
    if tag in ("num", "sym", "pi", "mixed"):
        return node
    if tag == "neg":
        inner = _fold(node[1])
        if inner[0] == "num" and not inner[1].startswith("-"):
            return ("num", "-" + inner[1])
        if inner[0] == "mul" and inner[1][0][0] == "num" and not inner[1][0][1].startswith("-"):
            return ("mul", (("num", "-" + inner[1][0][1]),) + inner[1][1:])
        if inner[0] == "div":
            numer = _strip_group(inner[1])
            if numer[0] == "num" and not numer[1].startswith("-"):
                return ("div", ("num", "-" + numer[1]), inner[2], inner[3])
        return ("neg", inner)
    if tag == "add":
        return ("add", tuple((s, _fold(t)) for s, t in node[1]))
    if tag == "mul":
        return ("mul", tuple(_fold(f) for f in node[1]))
    if tag == "div":
        return ("div", _fold(node[1]), _fold(node[2]), node[3])
    if tag == "pow":
        return ("pow", _fold(node[1]), _fold(node[2]))
    if tag == "sqrt":
        return ("sqrt", _fold(node[1]), None if node[2] is None else _fold(node[2]))
    return (tag, _fold(node[1]))  # group abs pct pmu


def _count_pm(node: Node) -> int:
    tag = node[0]
    if tag in ("num", "sym", "pi", "mixed"):
        return 0
    if tag == "add":
        return sum((s == "±") + _count_pm(t) for s, t in node[1])
    if tag == "mul":
        return sum(_count_pm(f) for f in node[1])
    if tag in ("div", "pow"):
        return _count_pm(node[1]) + _count_pm(node[2])
    if tag == "sqrt":
        return _count_pm(node[1]) + (0 if node[2] is None else _count_pm(node[2]))
    return (tag == "pmu") + _count_pm(node[1])


def _num_value(node: Node) -> Optional[float]:
    """Float magnitude estimate of a purely numeric subtree (None if it has variables)."""
    tag = node[0]
    try:
        if tag == "num":
            return float(node[1])
        if tag == "pi":
            return math.pi
        if tag == "sym":
            return None
        if tag == "mixed":
            return int(node[1]) + int(node[2]) / int(node[3])
        if tag == "add":
            vals = [_num_value(t) for _, t in node[1]]
            if any(v is None for v in vals):
                return None
            return sum((-v if s == "-" else v) for (s, _), v in zip(node[1], vals))  # type: ignore[operator]
        if tag == "mul":
            vals = [_num_value(f) for f in node[1]]
            if any(v is None for v in vals):
                return None
            return math.prod(vals)  # type: ignore[arg-type]
        if tag == "div":
            a, b = _num_value(node[1]), _num_value(node[2])
            if a is None or b is None:
                return None
            return a / b if b else math.inf
        if tag == "pow":
            a, b = _num_value(node[1]), _num_value(node[2])
            if a is None or b is None:
                return None
            return math.pow(abs(a), b)
        if tag == "sqrt":
            a = _num_value(node[1])
            k = 2.0 if node[2] is None else _num_value(node[2])
            if a is None or k is None:
                return None
            return math.pow(abs(a), 1.0 / k) if k else math.inf
        if tag == "pct":
            v = _num_value(node[1])
            return None if v is None else v / 100
        v = _num_value(node[1])  # group abs neg pmu
        return None if v is None else (-v if tag == "neg" else v)
    except (OverflowError, ValueError, ZeroDivisionError):
        return math.inf


def _is_int_literal(node: Node) -> bool:
    return node[0] == "num" and node[1].lstrip("-").isdigit()


def _number(text: str) -> sp.Rational:
    return sp.Rational(text) if "." in text else sp.Integer(text)


class _Builder:
    def __init__(self, ctx: _Ctx, pm: str = "+") -> None:
        self.ctx = ctx
        self.pm = pm

    def build(self, node: Node) -> sp.Basic:
        tag = node[0]
        if tag == "num":
            return _number(node[1])
        if tag == "sym":
            return sp.Symbol(node[1])
        if tag == "pi":
            return sp.pi
        if tag == "group":
            return self.build(node[1])
        if tag == "add":
            terms = []
            for sign, t in node[1]:
                s = self.pm if sign == "±" else sign
                terms.append(self.build(t) if s == "+" else self.build(_fold(("neg", t))))
            return sp.Add(*terms, evaluate=False)
        if tag == "mul":
            factors: list[sp.Basic] = []
            for f in node[1]:
                b = self.build(f)
                if f[0] in ("mul", "neg", "div") and isinstance(b, sp.Mul):
                    factors.extend(b.args)
                else:
                    factors.append(b)
            return sp.Mul(*factors, evaluate=False)
        if tag == "neg":
            return sp.Mul(sp.Integer(-1), self.build(node[1]), evaluate=False)
        if tag == "pmu":
            return self.build(node[1]) if self.pm == "+" else self.build(_fold(("neg", node[1])))
        if tag == "div":
            return self._div(node[1], node[2])
        if tag == "pow":
            self._check_power(node[1], node[2])
            return sp.Pow(self.build(node[1]), self.build(node[2]), evaluate=False)
        if tag == "sqrt":
            return self._root(node[1], node[2])
        if tag == "abs":
            return sp.Abs(self.build(node[1]), evaluate=False)
        if tag == "mixed":
            return sp.Add(sp.Integer(node[1]), sp.Rational(int(node[2]), int(node[3])), evaluate=False)
        if tag == "pct":
            return sp.Mul(self.build(node[1]), sp.Pow(sp.Integer(100), -1, evaluate=False), evaluate=False)
        raise _Unsupported(R_INTERNAL)

    def _div(self, num: Node, den: Node) -> sp.Basic:
        dv = _num_value(den)
        if dv == 0:
            raise _Unsupported(R_DIV_ZERO)
        lit_num, lit_den = _strip_group(num), _strip_group(den)
        if _is_int_literal(lit_num) and _is_int_literal(lit_den) and not lit_den[1].startswith("-"):
            p, q = int(lit_num[1]), int(lit_den[1])
            if q != 1 and math.gcd(p, q) == 1:
                return sp.Rational(p, q)
        a, b = self.build(num), self.build(den)
        inv = sp.Pow(b, -1, evaluate=False)
        if lit_num == ("num", "1"):
            return inv
        if isinstance(a, sp.Mul) and num[0] in ("mul", "neg", "div"):
            return sp.Mul(*a.args, inv, evaluate=False)
        return sp.Mul(a, inv, evaluate=False)

    def _check_power(self, base: Node, exp: Node) -> None:
        ev = _num_value(exp)
        if ev is None:
            return
        if not math.isfinite(ev) or abs(ev) > MAX_EXPONENT:
            raise _Unsupported(R_EXP_TOO_BIG)
        bv = _num_value(base)
        if bv is None:
            return
        if bv == 0 and ev < 0:
            raise _Unsupported(R_DIV_ZERO)
        try:
            mag = math.pow(abs(bv), ev)
        except (OverflowError, ValueError, ZeroDivisionError):
            mag = math.inf
        if not math.isfinite(mag) or mag > MAX_MAGNITUDE:
            raise _Unsupported(R_TOO_BIG)

    def _root(self, radicand: Node, index: Optional[Node]) -> sp.Basic:
        rv = _num_value(radicand)
        if rv is not None and (not math.isfinite(rv) or abs(rv) > MAX_MAGNITUDE):
            raise _Unsupported(R_TOO_BIG)
        idx = None if index is None else _strip_group(index)
        if idx is None or idx == ("num", "2"):
            return sp.Pow(self.build(radicand), sp.S.Half, evaluate=False)
        if idx[0] == "num" and idx[1].isdigit():
            n = int(idx[1])
            if n < 2 or n > MAX_EXPONENT:
                raise _Unsupported(R_ROOT_INDEX)
            if n % 2:
                if radicand[0] == "num" and radicand[1].startswith("-"):
                    self.ctx.warn("real_odd_root")
                    inner = sp.Pow(_number(radicand[1][1:]), sp.Rational(1, n), evaluate=False)
                    return sp.Mul(sp.Integer(-1), inner, evaluate=False)
                if rv is None:
                    self.ctx.warn("odd_root")
            return sp.Pow(self.build(radicand), sp.Rational(1, n), evaluate=False)
        if idx[0] == "sym":
            return sp.Pow(self.build(radicand), sp.Pow(sp.Symbol(idx[1]), -1, evaluate=False), evaluate=False)
        raise _Unsupported(R_ROOT_INDEX)


# ---------------------------------------------------------------------------------------------
# Stage 5: renderers (pretty LaTeX for display, explicit ASCII for `normalized`)
# ---------------------------------------------------------------------------------------------
P_ADD, P_MUL, P_POW, P_ATOM = 1, 2, 3, 4
_SYMPY_NAMES = frozenset("EINOQS")
_REL_TEX = {"=": "=", "<": "<", ">": ">", "<=": "\\le ", ">=": "\\ge "}


def _paren_tex(s: str) -> str:
    return f"\\left({s}\\right)" if "\\frac" in s else f"({s})"


def _tex(node: Node) -> tuple[str, int]:
    tag = node[0]
    if tag == "num":
        return node[1], (P_MUL if node[1].startswith("-") else P_ATOM)
    if tag == "sym":
        return node[1], P_ATOM
    if tag == "pi":
        return "\\pi", P_ATOM
    if tag == "group":
        return _tex(node[1])
    if tag == "add":
        out: list[str] = []
        for k, (sign, t) in enumerate(node[1]):
            s, p = _tex(t)
            if k == 0 and sign == "+":
                out.append(s)
                continue
            if (p <= P_ADD and _strip_group(t)[0] != "mixed") or s.startswith("-") or s.startswith("\\pm"):
                s = _paren_tex(s)
            out.append({"+": "+", "-": "-", "±": "\\pm "}[sign] + s)
        return "".join(out), P_ADD
    if tag == "mul":
        parts: list[str] = []
        prev = ""
        for k, f in enumerate(node[1]):
            s, p = _tex(f)
            if p < P_MUL or (k > 0 and (s.startswith("-") or s.startswith("\\pm"))):
                s = _paren_tex(s)
            if k > 0:
                if s[0] in _DIGITS or s[0] == ".":
                    parts.append(" \\cdot ")
                elif (s.startswith("\\frac") or s.startswith("\\left(\\frac")) and prev[-1] in _DIGITS:
                    parts.append(" \\cdot ")
                elif re.search(r"\\[A-Za-z]+$", prev) and s[0].isalpha():
                    parts.append(" ")
            parts.append(s)
            prev = s
        return "".join(parts), P_MUL
    if tag == "div":
        num, den = _strip_group(node[1]), node[2]
        if num[0] == "num" and num[1].startswith("-"):
            return f"-\\frac{{{num[1][1:]}}}{{{_tex(den)[0]}}}", P_MUL
        return f"\\frac{{{_tex(num)[0]}}}{{{_tex(den)[0]}}}", P_ATOM
    if tag == "pow":
        b, bp = _tex(node[1])
        if bp < P_ATOM or b.startswith("-") or _strip_group(node[1])[0] in ("pow", "div", "sqrt", "pct", "mixed"):
            b = _paren_tex(b)
        return f"{b}^{{{_tex(node[2])[0]}}}", P_POW
    if tag in ("neg", "pmu"):
        s, p = _tex(node[1])
        child = node[1]
        if (
            p <= P_ADD
            or s.startswith("-")
            or s.startswith("\\pm")
            or (child[0] == "group" and _strip_group(child)[0] in ("num", "neg"))
        ):
            s = _paren_tex(s)
        return ("-" if tag == "neg" else "\\pm ") + s, P_MUL
    if tag == "sqrt":
        a = _tex(node[1])[0]
        if node[2] is None:
            return f"\\sqrt{{{a}}}", P_ATOM
        return f"\\sqrt[{_tex(node[2])[0]}]{{{a}}}", P_ATOM
    if tag == "abs":
        return f"|{_tex(node[1])[0]}|", P_ATOM
    if tag == "mixed":
        return f"{node[1]}\\frac{{{node[2]}}}{{{node[3]}}}", P_ADD
    if tag == "pct":
        s, p = _tex(node[1])
        return (s if p == P_ATOM else _paren_tex(s)) + "\\%", P_ATOM
    raise _Unsupported(R_INTERNAL)


def _asc(node: Node, pm: str = "+") -> tuple[str, int]:
    tag = node[0]
    if tag == "num":
        t = node[1]
        neg = t.startswith("-")
        body = t.lstrip("-")
        if "." in body:
            fr = Fraction(body)
            body = str(fr.numerator) if fr.denominator == 1 else f"({fr.numerator}/{fr.denominator})"
        return ("-" + body, P_MUL) if neg else (body, P_ATOM)
    if tag == "sym":
        name = node[1]
        return (f"Symbol('{name}')" if name in _SYMPY_NAMES else name), P_ATOM
    if tag == "pi":
        return "pi", P_ATOM
    if tag == "group":
        return _asc(node[1], pm)
    if tag == "add":
        out: list[str] = []
        for k, (sign, t) in enumerate(node[1]):
            s, p = _asc(t, pm)
            sign = pm if sign == "±" else sign
            if k == 0 and sign == "+":
                out.append(s)
                continue
            if p <= P_ADD or s.startswith("-"):
                s = f"({s})"
            out.append(sign + s)
        return "".join(out), P_ADD
    if tag == "mul":
        parts = []
        for k, f in enumerate(node[1]):
            s, p = _asc(f, pm)
            if p < P_MUL or (k > 0 and s.startswith("-")):
                s = f"({s})"
            parts.append(s)
        return "*".join(parts), P_MUL
    if tag == "div":
        a, ap = _asc(node[1], pm)
        b, bp = _asc(node[2], pm)
        if ap < P_MUL:
            a = f"({a})"
        if bp <= P_MUL or b.startswith("-"):
            b = f"({b})"
        return f"{a}/{b}", P_MUL
    if tag == "pow":
        b, bp = _asc(node[1], pm)
        e, ep = _asc(node[2], pm)
        if bp < P_ATOM or b.startswith("-"):
            b = f"({b})"
        if ep < P_ATOM or e.startswith("-"):
            e = f"({e})"
        return f"{b}**{e}", P_POW
    if tag in ("neg", "pmu"):
        if tag == "pmu" and pm == "+":
            return _asc(node[1], pm)
        s, p = _asc(node[1], pm)
        if p <= P_ADD or s.startswith("-"):
            s = f"({s})"
        return "-" + s, P_MUL
    if tag == "sqrt":
        a = _asc(node[1], pm)[0]
        idx = None if node[2] is None else _strip_group(node[2])
        if idx is None or idx == ("num", "2"):
            return f"sqrt({a})", P_ATOM
        n = _asc(idx, pm)[0]
        rad = node[1]
        if rad[0] == "num" and rad[1].startswith("-") and idx[0] == "num" and int(idx[1]) % 2:
            return f"-root({rad[1][1:]}, {n})", P_MUL
        return f"root({a}, {n})", P_ATOM
    if tag == "abs":
        return f"Abs({_asc(node[1], pm)[0]})", P_ATOM
    if tag == "mixed":
        return f"({node[1]}+{node[2]}/{node[3]})", P_ATOM
    if tag == "pct":
        return f"({_asc(node[1], pm)[0]}/100)", P_ATOM
    raise _Unsupported(R_INTERNAL)


# ---------------------------------------------------------------------------------------------
# Stage 6: assemble ParsedStep
# ---------------------------------------------------------------------------------------------
def _sym_name(node: Node) -> Optional[str]:
    node = _strip_group(node)
    return node[1] if node[0] == "sym" else None


def _expand_pm(node: Node, ctx: _Ctx) -> list[tuple[sp.Basic, str]]:
    """Build a value; a ``±`` inside it yields two (value, ascii) branches."""
    folded = _fold(node)
    if _count_pm(folded) == 0:
        return [(_Builder(ctx).build(folded), _asc(folded)[0])]
    return [(_Builder(ctx, pm).build(folded), _asc(folded, pm)[0]) for pm in ("+", "-")]


def _solution_set(var: str, value_nodes: list[Node], ctx: _Ctx, tex_values: list[str]) -> tuple:
    if sum(_count_pm(v) for v in value_nodes) > 1:
        raise _Unsupported(R_PM_MANY)
    symbol = sp.Symbol(var)
    values: list[sp.Basic] = []
    ascii_values: list[str] = []
    for node in value_nodes:
        for value, text in _expand_pm(node, ctx):
            values.append(value)
            ascii_values.append(text)
    lhs_ascii = _asc(("sym", var))[0]
    ctx.latex = " \\text{ or } ".join(f"{var}={tv}" for tv in tex_values)
    ctx.normalized = f"{lhs_ascii}=FiniteSet({', '.join(ascii_values)})"
    if any(symbol in v.free_symbols for v in values):
        raise _Unsupported(R_SOLUTION_SELF)
    ctx.warn("solution_set")
    return "eq", symbol, sp.FiniteSet(*values), "="


def _degree_bound(node: Node, var: str) -> Optional[int]:
    """Upper bound on the polynomial degree of ``node`` in ``var`` (None: not a polynomial)."""
    tag = node[0]
    if tag in ("num", "pi", "mixed"):
        return 0
    if tag == "sym":
        return 1 if node[1] == var else 0
    if tag in ("add", "mul"):
        children = [t for _, t in node[1]] if tag == "add" else list(node[1])
        degs = [_degree_bound(c, var) for c in children]
        if any(d is None for d in degs):
            return None
        return max(degs) if tag == "add" else sum(degs)  # type: ignore[type-var,arg-type]
    if tag == "div":
        num, den = _degree_bound(node[1], var), _degree_bound(node[2], var)
        return num if den == 0 else None
    if tag == "pow":
        base, exp = _degree_bound(node[1], var), _strip_group(node[2])
        if base == 0 and _degree_bound(exp, var) == 0:
            return 0
        if base is not None and exp[0] == "num" and exp[1].isdigit():
            return base * int(exp[1])
        return None
    if tag in ("sqrt", "abs"):
        inner = _degree_bound(node[1], var)
        index_ok = tag == "abs" or node[2] is None or _degree_bound(node[2], var) == 0
        return 0 if inner == 0 and index_ok else None
    return _degree_bound(node[1], var)  # group neg pmu pct


def _disjunction(items: list[_Item], ctx: _Ctx) -> tuple:
    """``x+4=0 or x+2=0``: solve each small polynomial piece, return the union as a FiniteSet."""
    pieces = []
    for it in items:
        if sum(_count_pm(side) for side in it.sides):
            raise _Unsupported(R_PM_PLACE)
        pieces.append((_fold(it.sides[0]), _fold(it.sides[1])))
    ctx.latex = " \\text{ or } ".join(_tex(lhs)[0] + "=" + _tex(rhs)[0] for lhs, rhs in pieces)
    builder = _Builder(ctx)
    built = [(builder.build(lhs), builder.build(rhs)) for lhs, rhs in pieces]
    free: set[sp.Basic] = set()
    for lhs, rhs in built:
        free |= lhs.free_symbols | rhs.free_symbols
    if len(free) != 1:
        raise _Unsupported(R_DISJ_VARS)
    var = free.pop()
    values: list[sp.Basic] = []
    for (lnode, rnode), (lhs, rhs) in zip(pieces, built):
        degs = (_degree_bound(lnode, var.name), _degree_bound(rnode, var.name))
        if any(d is None or d > 4 for d in degs):
            raise _Unsupported(R_DISJ_HARD)
        poly = sp.Poly(lhs - rhs, var)
        if poly.degree() < 1:
            raise _Unsupported(R_DISJ_NO_VAR)
        if poly.degree() > 2:
            raise _Unsupported(R_DISJ_HARD)
        for root in sp.roots(poly, multiple=True):
            if root.is_real is not True:
                raise _Unsupported(R_DISJ_COMPLEX)
            values.append(root)
    unique = list(dict.fromkeys(values))
    ctx.normalized = f"{_asc(('sym', var.name))[0]}=FiniteSet({', '.join(sp.sstr(v) for v in unique)})"
    ctx.warn("solution_set")
    ctx.warn("from_disjunction")
    return "eq", var, sp.FiniteSet(*values), "="


def _is_disjunction(items: list[_Item]) -> bool:
    """All parts are '=' equations joined only by 'or', and not already a plain ``x = value`` list."""
    if not all(it.rels == ["="] for it in items) or any(it.sep != "or" for it in items[1:]):
        return False
    var = _sym_name(items[0].sides[0])
    return var is None or any(_sym_name(it.sides[0]) != var for it in items)


def _assemble(items: list[_Item], ctx: _Ctx) -> tuple:
    """Return (kind, lhs, rhs, rel); fills ctx.latex / ctx.normalized."""
    if len(items) == 1:
        it = items[0]
        if it.rels == ["in"]:
            var = _sym_name(it.sides[0])
            if var is None or not it.members:
                raise _Unsupported(R_SETS)
            return _solution_set(var, it.members, ctx, [_tex(_fold(m))[0] for m in it.members])
        if len(it.rels) > 1:
            raise _Unsupported(R_CHAINED)
        pm_total = sum(_count_pm(s) for s in it.sides)
        if not it.rels:
            if pm_total:
                raise _Unsupported(R_PM_PLACE)
            node = _fold(it.sides[0])
            ctx.latex = _tex(node)[0]
            ctx.normalized = _asc(node)[0]
            return "expr", _Builder(ctx).build(node), None, None
        rel = it.rels[0]
        if pm_total:
            var = _sym_name(it.sides[0])
            if rel != "=" or var is None:
                raise _Unsupported(R_PM_PLACE)
            return _solution_set(var, [it.sides[1]], ctx, [_tex(_fold(it.sides[1]))[0]])
        lnode, rnode = _fold(it.sides[0]), _fold(it.sides[1])
        ctx.latex = _tex(lnode)[0] + _REL_TEX[rel] + _tex(rnode)[0]
        ctx.normalized = _asc(lnode)[0] + rel + _asc(rnode)[0]
        builder = _Builder(ctx)
        kind = "eq" if rel == "=" else "ineq"
        return kind, builder.build(lnode), builder.build(rnode), rel

    first = items[0]
    has_ineq = any(r in ("<", ">", "<=", ">=") for it in items for r in it.rels)
    if any(it.rels == ["in"] for it in items):
        raise _Unsupported(R_SETS)
    if _is_disjunction(items):
        return _disjunction(items, ctx)
    var = _sym_name(first.sides[0]) if first.rels == ["="] else None
    if var is None:
        if has_ineq:
            raise _Unsupported(R_COMPOUND_INEQ)
        if all(not it.rels for it in items):
            raise _Unsupported(R_LIST)
        raise _Unsupported(R_SYSTEM)
    value_nodes = [first.sides[1]]
    for it in items[1:]:
        if not it.rels:
            value_nodes.append(it.sides[0])
        elif it.rels == ["="] and _sym_name(it.sides[0]) == var:
            value_nodes.append(it.sides[1])
        elif has_ineq:
            raise _Unsupported(R_COMPOUND_INEQ)
        else:
            raise _Unsupported(R_SYSTEM)
    return _solution_set(var, value_nodes, ctx, [_tex(_fold(v))[0] for v in value_nodes])


def _colon_reads_as_true_equation(cleaned: str) -> bool:
    """`8+4 : 12` is either 8+4÷12 or a misread `8+4 = 12`; when the '=' reading is a true number sentence, the
    line is ambiguous (reading it as a division would invent a step the student never wrote)."""
    if cleaned.count(":") != 1:
        return False
    alt = _parse(cleaned.replace(":", "="))
    if alt.kind != "eq" or alt.symbols or alt.lhs is None or alt.rhs is None:
        return False
    try:
        return bool(sp.simplify(alt.lhs - alt.rhs) == 0)
    except Exception:  # noqa: BLE001 - a failed check only means "not ambiguous"
        return False


def _parse(raw: str) -> ParsedStep:
    ctx = _Ctx()
    try:
        if len(raw) > MAX_INPUT_CHARS:
            raise _Unsupported(R_TOO_LONG)
        cleaned = _clean(raw, ctx)
        toks = _postprocess(_Tokenizer(cleaned, ctx).run(), ctx)
        if not toks:
            raise _Unsupported(R_EMPTY)
        if toks[0].kind == "rel":
            raise _Unsupported(R_LEADING_EQ if toks[0].text == "=" else R_MISSING_BEFORE.format(w=toks[0].text))
        if toks[-1].kind == "rel":
            raise _Unsupported(R_TRAILING_EQ if toks[-1].text == "=" else R_ENDS_EARLY)
        if toks[0].kind == "sep" or toks[-1].kind == "sep":
            raise _Unsupported(R_SEP_EDGE)
        items = _Parser(toks, ctx).line()
        kind, lhs, rhs, rel = _assemble(items, ctx)
        if "colon_as_division" in ctx.warnings and kind == "expr" and _colon_reads_as_true_equation(cleaned):
            raise _Unsupported(R_COLON_AMBIGUOUS)
        free = set(lhs.free_symbols) | (set(rhs.free_symbols) if rhs is not None else set())
        symbols = tuple(sorted(free, key=lambda s: s.name))
        names = [s.name for s in symbols]
        if "e" in names:
            ctx.warn("e_is_variable")
        if "i" in names:
            ctx.warn("i_is_variable")
        if any(n.isupper() for n in names):
            ctx.warn("uppercase_variable")
        if len(symbols) > MAX_VARIABLES:
            raise _Unsupported(R_TOO_MANY_VARS.format(n=len(symbols), w=", ".join(names)))
        reason = " ".join(_WARN_TEXT[w] for w in ctx.warnings if w in _WARN_TEXT)
        return ParsedStep(
            raw=raw,
            normalized=ctx.normalized,
            kind=kind,
            lhs=lhs,
            rhs=rhs,
            rel=rel,
            symbols=symbols,
            latex=ctx.latex,
            reason=reason,
            warnings=list(ctx.warnings),
        )
    except _Unsupported as exc:
        return ParsedStep(
            raw=raw,
            normalized=ctx.normalized,
            kind="unsupported",
            latex=ctx.latex,
            reason=exc.reason,
            warnings=list(ctx.warnings),
        )


def parse_step(text: str) -> ParsedStep:
    """Parse one step. Never raises: failures give ``kind="unsupported"`` with a ``reason``."""
    if not isinstance(text, str):
        return ParsedStep(raw=repr(text)[:200], normalized="", kind="unsupported", reason=R_NOT_TEXT)
    try:
        return _parse(text)
    except Exception:  # noqa: BLE001 - contract: parse_step never raises
        logger.exception("parse_step failed unexpectedly (input length %d)", len(text))
        return ParsedStep(raw=text, normalized="", kind="unsupported", reason=R_INTERNAL)


def normalize_math_text(text: str) -> str:
    """LaTeX/unicode/ASCII -> explicit sympy-parsable ASCII (``""`` if it cannot be read).

    Equations keep their relation (``2*(x+3)=14``); each side sympifies to the parsed value.
    Answer lists render as ``x=FiniteSet(2, -3)``.
    """
    return parse_step(text).normalized
