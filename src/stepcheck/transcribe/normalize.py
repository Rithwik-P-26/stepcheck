"""Post-processing of raw model transcriptions into the step text format (LaTeX-ish, no `$`).

The vision model is asked for bare LaTeX, but it sometimes wraps it in delimiters, code fences,
`aligned` environments, "Step 1:" labels or a trailing period, writes unicode (`±`, `√2`) instead of
LaTeX, or wraps commands in `\text{}`. `clean_transcription` removes that packaging without changing
the math itself and reports what it did, so the caller can put the reasons in `TranscribedLine.notes`
and lower confidence when the cleanup was drastic. `repair_json_escapes` is a second line of
defence behind `providers.base.parse_json_reply` for LaTeX backslashes lost in JSON.

`compare_key` is a canonical form for *scoring* transcriptions (exact match / edit distance); it
is not used in the product path.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

_FENCE_RE = re.compile(r"^\s*```[A-Za-z]*\s*(.*?)\s*```\s*$", re.DOTALL)
_DELIM_PAIRS = (("$$", "$$"), ("\\[", "\\]"), ("\\(", "\\)"), ("$", "$"))
_ENV_RE = re.compile(r"\\(?:begin|end)\{[A-Za-z*]+\}(?:\{[^{}]*\})?")
_STEP_LABEL_RE = re.compile(r"^\s*(?:step|line|eq(?:uation)?)\s*\d{1,2}\s*[:.)\-]\s*", re.IGNORECASE)
# "1. 2x+3=7" (number, dot, whitespace) -- "1.5x" has no whitespace after the dot and is kept.
_NUM_DOT_LABEL_RE = re.compile(r"^\s*(\d{1,2})\.\s+(?=\S)")
# "a) ..." / "2) ..." / "(b) ..." -- only stripped when the closing paren is unbalanced or the
# whole label is parenthesised and followed by whitespace.
_PAREN_LABEL_RE = re.compile(r"^\s*(\(?)([a-hA-H]|\d{1,2})\)\s+(?=\S)")
# A short text prefix ending in a colon, e.g. "Solve:", "Answer:", "Check:".
_TEXT_PREFIX_RE = re.compile(r"^\s*([A-Za-z][A-Za-z ]{1,29}):\s*(?=\S)")
_SPACING_CMDS_RE = re.compile(r"\\(?:displaystyle|textstyle|qquad|quad|[,;:! ])")
_LEFT_RIGHT_RE = re.compile(r"\\(?:left|right|big|Big|bigg|Bigg)(?:\.|(?=[^A-Za-z]))")
_TRAILING_PUNCT_RE = re.compile(r"[\s.,;:]+$")
_WORD_RE = re.compile(r"(?<![\\A-Za-z])([A-Za-z]{3,})")
_TEXT_CMD_RE = re.compile(r"\\(?:text|mathrm|textrm|mbox|operatorname)\{([^{}]*)\}")
_MATH_FUNCS = {"sin", "cos", "tan", "cot", "sec", "csc", "log", "exp", "sqrt", "frac", "cdot", "times", "div",
               "leq", "geq", "neq", "pm", "mp", "pi", "infty", "lim", "max", "min", "abs"}
_CONNECTORS = {"or", "and"}
_MATH_SIGNAL_RE = re.compile(r"[0-9=<>+\-*/^]|\\(?:frac|sqrt|cdot|times|div|le|ge|pm)")
# Characters that occur in transcriptions of in-scope school algebra. Anything else is suspicious.
_ALLOWED_CHARS = set(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    " +-*/=<>()[]{}^_.,|!\\'×÷−·²³√π≤≥≠±"
)


# A model that forgets to double a LaTeX backslash inside a JSON string produces a valid JSON
# escape instead: "\frac" arrives as form feed + "rac", "\text" as tab + "ext", "\bullet" as
# backspace + "ullet". Map those control characters back to the backslash command.
_CONTROL_ESCAPES = {"\t": "t", "\b": "b", "\f": "f", "\r": "r"}
_NEWLINE_CMD_RE = re.compile(r"\n(abla|geq|leq|eq|ot|e)(?![A-Za-z])")  # \nabla \ngeq \neq \not \ne
# A drawn raised dot is multiplication, whatever symbol the model picked for it.
_DOT_RE = re.compile(r"\\(?:bullet|centerdot|cdotp)(?![A-Za-z])|\\text\{\s*[.·•]\s*\}|[·•∙⋅]")


def repair_json_escapes(text: str) -> tuple[str, bool]:
    """Undo LaTeX backslashes that were eaten as JSON escapes (see `_CONTROL_ESCAPES`)."""
    s = text.replace("\r\n", "\n")
    s = _NEWLINE_CMD_RE.sub(lambda m: "\\n" + m.group(1), s)
    for ctrl, letter in _CONTROL_ESCAPES.items():
        s = s.replace(ctrl, "\\" + letter)
    return s, s != text.replace("\r\n", "\n")


@dataclass
class CleanResult:
    text: str
    notes: list[str] = field(default_factory=list)
    drastic: bool = False  # cleanup changed the content beyond packaging (multi-line, prose, ...)


def _strip_delimiters(s: str) -> tuple[str, bool]:
    changed = False
    for _ in range(3):  # nested packaging like ```$$ ... $$```
        before = s
        fence = _FENCE_RE.match(s)
        if fence:
            s = fence.group(1).strip()
        for left, right in _DELIM_PAIRS:
            if s.startswith(left) and s.endswith(right) and len(s) >= len(left) + len(right):
                s = s[len(left) : len(s) - len(right)].strip()
        if s == before:
            break
        changed = True
    if "$" in s:
        s = s.replace("$", " ")
        changed = True
    for token in ("\\(", "\\)", "\\[", "\\]"):
        if token in s:
            s = s.replace(token, " ")
            changed = True
    return s, changed


_TEXT_OPEN_RE = re.compile(r"\\(?:text|mathrm|textrm|mbox|operatorname)\{")
# Unicode math the model sometimes emits instead of LaTeX (same math, LaTeX spelling).
_UNICODE_LATEX = {"±": "\\pm ", "∓": "\\mp ", "≤": "\\le ", "≥": "\\ge ", "≠": "\\neq ", "×": "\\times ",
                  "÷": "\\div ", "−": "-", "–": "-", "π": "\\pi ", "²": "^{2}", "³": "^{3}", "∞": "\\infty "}
_UNICODE_SQRT_RE = re.compile(r"√\s*(?:\(([^()]*)\)|\{([^{}]*)\}|(\d+(?:\.\d+)?|[A-Za-z]))")


def _unwrap_text_cmds(s: str) -> str:
    """`\\text{ or }` stays (solution-list connector); other `\\text{...}` are unwrapped, nested braces included
    (seen live: `3\\text{\\sqrt{4}}`)."""
    out: list[str] = []
    i = 0
    while (m := _TEXT_OPEN_RE.search(s, i)) is not None:
        out.append(s[i : m.start()])
        depth, j = 1, m.end()
        while j < len(s) and depth:
            depth += {"{": 1, "}": -1}.get(s[j], 0)
            j += 1
        inner = s[m.end() : j - 1] if depth == 0 else s[m.end() :]
        if inner.strip().lower() in _CONNECTORS:
            out.append(f"\\text{{ {inner.strip().lower()} }}")
        else:
            out.append(_unwrap_text_cmds(inner))
        i = j
    out.append(s[i:])
    return "".join(out)


def _unicode_to_latex(s: str) -> str:
    s = _UNICODE_SQRT_RE.sub(lambda m: "\\sqrt{" + next(g for g in m.groups() if g is not None) + "}", s)
    s = s.replace("√", "\\sqrt ")
    for char, latex in _UNICODE_LATEX.items():
        s = s.replace(char, latex)
    return s


def prose_words(text: str) -> list[str]:
    """English-looking words (>= 3 letters) that are not LaTeX commands or math function names."""
    stripped = _TEXT_CMD_RE.sub(lambda m: m.group(1) if m.group(1).strip().lower() in _CONNECTORS else " ", text)
    return [w for w in _WORD_RE.findall(stripped) if w.lower() not in _MATH_FUNCS]


def looks_like_math(text: str) -> bool:
    """True when the text has digits, a relation or an operator (a cheap signal, not a parse)."""
    return bool(_MATH_SIGNAL_RE.search(text))


_RELATION_RE = re.compile(r"=|<|>|\\(?:le|ge|leq|geq|neq|ne)(?![A-Za-z])|[≤≥≠]")


def has_relation(text: str) -> bool:
    """True when the text contains =, <, >, <=, >= or != in any of the accepted spellings."""
    return bool(_RELATION_RE.search(text))


_LABEL_RES = (
    re.compile(r"^\(?\d{1,3}[a-z]?\)$"),  # 2)  (3)  4b)
    re.compile(r"^(?:Q|#|No\.?\s*|Ex\.?\s*|Problem\s*|Question\s*|HW\s*\d+\s*#\s*)\d{1,3}[a-z]?\)?$", re.IGNORECASE),
)


def is_problem_label(text: str) -> bool:
    """A header like "2)", "Q22", "#3", "Problem 4", "HW 3 #2" (a bare number such as "59" is NOT a label:
    it can be a final answer)."""
    t = text.strip()
    return any(r.match(t) for r in _LABEL_RES)


_KNOWN_COMMANDS = frozenset({
    "frac", "sqrt", "cdot", "times", "div", "pm", "mp", "le", "ge", "leq", "geq", "lt", "gt", "neq", "ne",
    "text", "pi", "infty", "left", "right", "Rightarrow", "implies", "quad", "qquad",
})
_COMMAND_NAME_RE = re.compile(r"\\([A-Za-z]+)")


def odd_chars(text: str) -> set[str]:
    """Characters outside the charset expected for in-scope school algebra, plus LaTeX commands
    that never occur in it (seen on dev: `\\boxed{...}` for a square root, `\\gamma` for a 1)."""
    odd = {c for c in text if c not in _ALLOWED_CHARS}
    odd.update("\\" + name for name in _COMMAND_NAME_RE.findall(text) if name not in _KNOWN_COMMANDS)
    return odd


def clean_transcription(raw: str) -> CleanResult:
    """Strip packaging (delimiters, fences, environments, labels, trailing punctuation) from `raw`."""
    notes: list[str] = []
    drastic = False
    s, repaired = repair_json_escapes(raw)
    if repaired:
        notes.append("repaired backslashes lost in JSON")
    s = s.strip()

    s, changed = _strip_delimiters(s)
    if changed:
        notes.append("removed math delimiters")

    if _ENV_RE.search(s):
        s = _ENV_RE.sub(" ", s)
        notes.append("removed LaTeX environment")
    # Line breaks inside one crop: the crop probably holds two lines (segmentation merge).
    parts = [p.strip() for p in re.split(r"\\\\|\n", s) if p.strip()]
    if len(parts) > 1:
        s = " ".join(parts)
        notes.append(f"model saw {len(parts)} lines in one crop; joined them")
        drastic = True
    elif parts:
        s = parts[0]
    if "&" in s:
        s = s.replace("&", "")

    s = re.sub(r"\\[dt]frac", r"\\frac", s)
    s = _DOT_RE.sub(r"\\cdot ", s)
    s = _unicode_to_latex(s)
    s = s.replace("\\ast", "*")
    s = _LEFT_RIGHT_RE.sub("", s)
    s = _SPACING_CMDS_RE.sub(" ", s)
    s = _unwrap_text_cmds(s)
    s = re.sub(r"\s+", " ", s).strip()

    label = _STEP_LABEL_RE.match(s)
    if label:
        notes.append(f"removed label '{label.group(0).strip()}'")
        s = s[label.end() :]
    else:
        num = _NUM_DOT_LABEL_RE.match(s)
        paren = _PAREN_LABEL_RE.match(s)
        if num and looks_like_math(s[num.end() :]):
            notes.append(f"removed label '{num.group(0).strip()}'")
            s = s[num.end() :]
        elif paren and looks_like_math(s[paren.end() :]):
            rest = s[paren.end() :]
            # "a) 2x=4" (unbalanced paren) or "(a) 2x=4" is a label; "(a) (b+c)" may be a product.
            if not (paren.group(1) and rest.startswith("(")):
                notes.append(f"removed label '{paren.group(0).strip()}'")
                s = rest
    prefix = _TEXT_PREFIX_RE.match(s)
    if prefix and looks_like_math(s[prefix.end() :]) and not prose_words(s[prefix.end() :]):
        notes.append(f"removed text prefix '{prefix.group(1).strip()}:'")
        s = s[prefix.end() :]

    s = _TRAILING_PUNCT_RE.sub("", s)  # a sentence-final period/comma after math is packaging
    s = re.sub(r"\s+", " ", s).strip()
    return CleanResult(text=s, notes=notes, drastic=drastic)


_KEY_REPLACEMENTS = (
    ("\\dfrac", "\\frac"),
    ("\\tfrac", "\\frac"),
    ("\\leqslant", "\\le"),
    ("\\geqslant", "\\ge"),
    ("\\leq", "\\le"),
    ("\\geq", "\\ge"),
    ("≤", "\\le"),
    ("≥", "\\ge"),
    ("−", "-"),
    ("×", "\\times"),
    ("÷", "\\div"),
    ("·", "\\cdot"),
    ("\\ast", "*"),
)


def compare_key(text: str) -> str:
    """Canonical string for scoring: whitespace, delimiters and single-char braces do not matter."""
    s = clean_transcription(text).text
    for old, new in _KEY_REPLACEMENTS:
        s = s.replace(old, new)
    s = re.sub(r"\\text\{\s*(or|and)\s*\}", r"\1", s)
    s = s.replace(" ", "")
    # x^{2} == x^2, \sqrt{x} == \sqrt x, \frac{1}{2} == \frac12 -- brace a lone char consistently.
    s = re.sub(r"([\^_])([A-Za-z0-9])", r"\1{\2}", s)
    s = re.sub(r"\\sqrt([A-Za-z0-9])", r"\\sqrt{\1}", s)
    return s


def edit_distance(a: str, b: str) -> int:
    """Plain Levenshtein distance."""
    if a == b:
        return 0
    if not a or not b:
        return max(len(a), len(b))
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def normalized_edit_distance(pred: str, truth: str) -> float:
    """Levenshtein distance between compare keys divided by the longer key length (0 = identical)."""
    a, b = compare_key(pred), compare_key(truth)
    if not a and not b:
        return 0.0
    return edit_distance(a, b) / max(len(a), len(b))
