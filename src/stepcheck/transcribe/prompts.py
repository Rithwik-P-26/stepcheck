"""Prompts and JSON schemas for the vision model. Chosen on the dev split; see
docs/experiments/transcription/LOG.md for the variants that were tried and rejected."""

from __future__ import annotations

LINE_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "latex": {"type": "string"},
        "is_math": {"type": "boolean"},
        "uncertain": {"type": "boolean"},
    },
    "required": ["latex", "is_math", "uncertain"],
}

FULL_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "lines": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"latex": {"type": "string"}, "is_math": {"type": "boolean"}},
                "required": ["latex", "is_math"],
            },
        }
    },
    "required": ["lines"],
}

_RULES = """\
Rules for "latex":
- Copy EXACTLY what is written, symbol by symbol. The student may have made mistakes: keep them.
  Never correct, simplify, solve, finish or rearrange anything, even if it is obviously wrong.
- Plain LaTeX without $ signs or \\( \\) delimiters.
- A horizontal fraction bar is \\frac{top}{bottom}; a slash that is actually drawn stays a /.
- Exponents as x^{2}; square roots as \\sqrt{...}; keep every parenthesis that is drawn.
- Multiplication: write \\cdot or \\times only if a dot or cross is drawn; otherwise put the
  factors next to each other, like 2x or 3(x+1).
- Relations as written: =, <, >, \\le, \\ge. Use \\text{ or } only if "or" is written.
- Leave out anything that is crossed out.
Set "is_math" to false when the line is words rather than math: a title, a name, an instruction
such as "Solve for x", a date or a page number. A solution line like x=2 \\text{ or } x=-3 is math."""
_UNCERTAIN_RULE = 'Set "uncertain" to true when any symbol is smudged, cut off, ambiguous, or you are guessing.'


LINE_SYSTEM_V1 = (
    "You read ONE line of a student's handwritten math homework from a cropped photo and transcribe "
    "it into LaTeX. You are a transcriber, not a teacher.\n" + _RULES + "\n" + _UNCERTAIN_RULE + "\nReply with JSON only."
)

LINE_PROMPT = "Transcribe the handwritten line in this image."

# Text-only format exemplars (no images): show the output shape and that mistakes are kept.
FEWSHOT_TEXT = """\
Examples of correct replies (they are NOT about this image):
{"latex": "3(x-2)=12", "is_math": true, "uncertain": false}
{"latex": "\\\\frac{x+1}{2}=5", "is_math": true, "uncertain": false}
{"latex": "x=5", "is_math": true, "uncertain": false}   (kept as written, even when 2x=8 came before it)
{"latex": "Solve for x", "is_math": false, "uncertain": false}"""

LINE_SYSTEM_V2 = LINE_SYSTEM_V1 + "\n\n" + FEWSHOT_TEXT

# v3: stronger wording for crossed-out symbols (v1 kept struck digits in 3 of 4 dev screening lines).
LINE_SYSTEM_V3 = LINE_SYSTEM_V1.replace(
    "- Leave out anything that is crossed out.",
    "- Students cross out their slips. A symbol with a line or scribble drawn through it is NOT part of\n"
    "  the line: leave it out completely and write only what is not crossed out.",
)

LINE_SYSTEMS: dict[str, str] = {"v1": LINE_SYSTEM_V1, "v2_fewshot": LINE_SYSTEM_V2, "v3_strike": LINE_SYSTEM_V3}
DEFAULT_LINE_SYSTEM = "v3_strike"  # dev screening: 0.93 exact vs 0.92 (v1), 0.91 (v2); see LOG.md

LINE_RETRY_SUFFIX = (
    "\nYour previous reply could not be used. Reply with exactly one JSON object with the keys "
    '"latex", "is_math" and "uncertain", nothing else.'
)

FULL_SYSTEM = (
    "You read a photo of a student's handwritten math homework and transcribe every line, top to "
    "bottom, one entry per written line. You are a transcriber, not a teacher.\n"
    + _RULES
    + "\nReply with JSON only: {\"lines\": [{\"latex\": ..., \"is_math\": ...}, ...]}."
)

FULL_PROMPT = "Transcribe every handwritten line in this image, top to bottom."
FULL_RETRY_SUFFIX = '\nYour previous reply could not be used. Reply with exactly one JSON object {"lines": [...]}.'
