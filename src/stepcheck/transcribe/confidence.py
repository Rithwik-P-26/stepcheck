"""Transcription confidence in [0, 1] without token logprobs.

Ollama does not give us per-token probabilities for vision calls, so confidence is a small rule
set over signals we can observe. The constants were set on the dev split; the reliability table
behind them is in docs/experiments/transcription/LOG.md. In practice the score has three levels:
0.9 (no red flag), ~0.5 (one red flag) and <= 0.3 (parser rejects the line). It is a misread
detector, not a calibrated probability: the model set "uncertain" on 4 of 925 dev reads, and
digit-for-digit swaps (7 read as 2) carry no red flag at all.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from stepcheck.transcribe.normalize import odd_chars, prose_words

CERTAIN = 0.9  # model did not flag the line
UNCERTAIN = 0.45  # model set "uncertain": true
PARSE_FAIL_CAP = 0.3  # the math parser could not read the LaTeX
FULL_IMAGE_CAP = 0.7  # whole-image mode: no per-line crop, so line boundaries are unchecked
DRASTIC_FACTOR = 0.6  # cleanup had to join lines / strip prose
ODD_CHAR_FACTOR = 0.6  # characters / LaTeX commands outside the school-algebra set
PROSE_FACTOR = 0.6  # English words inside a line marked as math
LONG_FACTOR = 0.85  # unusually long for one handwritten line
LONG_LINE_CHARS = 60
SUSPECT_PARSE_FACTOR = 0.6  # the parser had to guess (typical misread signatures, see below)
# ParsedStep.warnings that usually mean a misread rather than what the student wrote: a capital
# letter among lowercase variables (5 read as S), a letter inside a number (0 read as O),
# doubled operators/relations, unbalanced brackets, stray backslashes.
SUSPECT_PARSE_WARNINGS = frozenset({
    "uppercase_variable", "ocr_digit_repair", "doubled_operator", "doubled_equals", "double_minus",
    "stray_backslash", "mismatched_brackets", "added_closing_paren", "e_is_variable", "i_is_variable",
})
FOREIGN_LETTER_FACTOR = 0.6  # a letter that appears in no other line of the page (5 read as S, 1 as l)
MIN_LINES_FOR_PAGE_CHECK = 3
_WORD_SPAN_RE = re.compile(r"[A-Za-z]{3,}")
_COMMAND_RE = re.compile(r"\\(?:text|mathrm|operatorname)\{[^{}]*\}|\\[A-Za-z]+")


@dataclass(frozen=True)
class ConfidenceSignals:
    text: str
    is_math: bool
    uncertain: bool
    parse_ok: bool | None  # None: parser unavailable or not applicable (non-math line)
    parse_warnings: tuple[str, ...] = ()
    drastic_cleanup: bool = False
    full_image: bool = False


def line_confidence(sig: ConfidenceSignals) -> tuple[float, list[str]]:
    """Return (confidence, reasons). Reasons are short phrases for `TranscribedLine.notes`."""
    if not sig.text.strip():
        return 0.0, ["empty transcription"]
    reasons: list[str] = []
    conf = UNCERTAIN if sig.uncertain else CERTAIN
    if sig.uncertain:
        reasons.append("model unsure")
    if sig.drastic_cleanup:
        conf *= DRASTIC_FACTOR
    if sig.is_math:
        odd = odd_chars(sig.text)
        if odd:
            conf *= ODD_CHAR_FACTOR
            reasons.append("unusual symbols " + " ".join(sorted(odd)))
        if prose_words(sig.text) and not (sig.parse_ok and leading_instruction_only(sig.text)):
            conf *= PROSE_FACTOR
            reasons.append("contains words")
        if len(sig.text.replace(" ", "")) > LONG_LINE_CHARS:
            conf *= LONG_FACTOR
            reasons.append("unusually long line")
        suspects = sorted(SUSPECT_PARSE_WARNINGS.intersection(sig.parse_warnings))
        if suspects and sig.parse_ok:
            conf *= SUSPECT_PARSE_FACTOR
            reasons.append("parser guessed: " + ", ".join(suspects))
        if sig.parse_ok is False:
            conf = min(conf, PARSE_FAIL_CAP)
            reasons.append("math parser could not read it")
    if sig.full_image:
        conf = min(conf, FULL_IMAGE_CAP)
    return round(max(0.0, min(1.0, conf)), 3), reasons


_PREFIX_RE = re.compile(r"[A-Za-z\s:,.]*")


def leading_instruction_only(text: str) -> bool:
    """'Solve 2(x+3)=14', 'Simplify: ...': every word is in a leading instruction, the rest is math.

    Such words are what the student wrote, not a misreading, so they are not a red flag when the parser
    reads the rest of the line.
    """
    words = list(_WORD_SPAN_RE.finditer(text))
    if not words or not prose_words(text):
        return False
    last = max((m for m in words if prose_words(m.group(0))), key=lambda m: m.end(), default=None)
    return last is not None and bool(_PREFIX_RE.fullmatch(text[: last.end()])) and not prose_words(text[last.end():])


def variable_letters(text: str) -> set[str]:
    """Letters used as symbols: LaTeX commands, \\text{...} and English words (already their own red flag,
    or a leading instruction such as 'Solve') are ignored."""
    bare = _COMMAND_RE.sub(" ", text)
    words = {w.lower() for w in prose_words(bare)}
    bare = _WORD_SPAN_RE.sub(lambda m: " " if m.group(0).lower() in words else m.group(0), bare)
    return set(re.findall(r"[A-Za-z]", bare))


def page_foreign_letters(texts: list[str]) -> list[set[str]]:
    """For each math line of one page, the letters that occur in no other line.

    In the dev ground truth only the word "or" (inside \\text{}) ever introduced a page-unique letter,
    so a page-unique letter in a transcription is a strong misread signal. Pages with fewer than
    MIN_LINES_FOR_PAGE_CHECK lines are not checked.
    """
    if len(texts) < MIN_LINES_FOR_PAGE_CHECK:
        return [set() for _ in texts]
    letters = [variable_letters(t) for t in texts]
    out = []
    for i, own in enumerate(letters):
        others = set().union(*(letters[:i] + letters[i + 1 :]))
        # Also when no other line has letters: a lone letter on an arithmetic page is usually a
        # misread digit (seen on dev: 59 read as 5q). A page of unrelated one-line exercises can
        # trip this; the cost is only a "please check" flag.
        out.append(own - others)
    return out
