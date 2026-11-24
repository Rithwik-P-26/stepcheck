"""Prompts and answer parsing for the LLM-only baseline (no symbolic verification).

This is the baseline StepCheck claims to beat, so it is written to be fair: the model gets the same
typed steps the verifier gets, the same definition of "wrong step" the ground truth uses (a step
that changes the value / solution set compared with the step before it), explicit permission to
ignore style and skipped steps, structured JSON output, and one retry on an unusable answer.
`direct` answers immediately; `cot` writes a short line-by-line check *before* the answer field
(the JSON schema orders `reasoning` first) and may additionally use the model's thinking mode.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Literal

Variant = Literal["direct", "cot"]

SYSTEM_PROMPT = (
    "You are a careful, precise math teacher. You check a student's worked solution one line at a "
    "time and you never guess: you verify each line against the line before it."
)

_TASK = """A student solved a math problem step by step. Each line should be mathematically equivalent \
to the line before it: an expression must keep the same value for every value of the variables; an \
equation or inequality must keep exactly the same solution set (losing or gaining solutions is a \
mistake, and so is flipping or failing to flip an inequality sign). Step 0 is the problem as given and \
is never wrong. A line such as `x=2 \\text{{ or }} x=-3` lists all solutions.

Steps:
{steps}

Find the FIRST step (index 1 or higher) that does not follow correctly from the step before it. \
Judge mathematical correctness only: ignore notation, style, skipped intermediate work, and whether \
the solution is finished. A step that combines several valid moves is correct. If every step is \
correct, the answer is null."""

_DIRECT_TAIL = """

Reply with JSON only, no other text: {{"first_error_index": <integer or null>}}"""

_COT_TAIL = """

First check every step against the step before it, briefly (one short line per step, e.g. \
"1: subtracted 3 from both sides, ok"). Then give the answer. Reply with JSON only: \
{{"reasoning": "<your brief line-by-line check>", "first_error_index": <integer or null>}}"""

SCHEMA_DIRECT: dict = {
    "type": "object",
    "properties": {"first_error_index": {"type": ["integer", "null"]}},
    "required": ["first_error_index"],
}

SCHEMA_COT: dict = {
    "type": "object",
    "properties": {
        "reasoning": {"type": "string"},
        "first_error_index": {"type": ["integer", "null"]},
    },
    "required": ["reasoning", "first_error_index"],
}

RETRY_SUFFIX = (
    "\n\nYour previous reply could not be read. Reply again with ONLY the JSON object described above."
)


def format_steps(steps: list[str]) -> str:
    return "\n".join(f"{i}: {s}" for i, s in enumerate(steps))


def build_prompt(steps: list[str], variant: Variant) -> str:
    tail = _DIRECT_TAIL if variant == "direct" else _COT_TAIL
    return (_TASK + tail).format(steps=format_steps(steps))


def schema_for(variant: Variant) -> dict:
    return SCHEMA_DIRECT if variant == "direct" else SCHEMA_COT


def prompt_templates() -> dict[str, str]:
    """Exact templates (with a `{steps}` placeholder) for the run metadata and the report."""
    return {
        "system": SYSTEM_PROMPT,
        "direct": _TASK + _DIRECT_TAIL,
        "cot": _TASK + _COT_TAIL,
        "retry_suffix": RETRY_SUFFIX,
    }


@dataclass(frozen=True)
class ParsedAnswer:
    valid: bool
    first_error_index: int | None  # meaningful only when valid
    reason: str = ""  # why invalid


_JSON_OBJ = re.compile(r"\{.*\}", re.DOTALL)
_KEY_VALUE = re.compile(r'"?first_error_index"?\s*[:=]\s*(null|none|-?\d+)', re.IGNORECASE)


def _from_obj(obj: object) -> tuple[bool, int | None, str]:
    if not isinstance(obj, dict) or "first_error_index" not in obj:
        return (False, None, "missing first_error_index")
    v = obj["first_error_index"]
    if v is None:
        return (True, None, "")
    if isinstance(v, bool):
        return (False, None, "boolean index")
    if isinstance(v, int):
        return (True, v, "")
    if isinstance(v, float) and v.is_integer():
        return (True, int(v), "")
    if isinstance(v, str):
        s = v.strip().lower()
        if s in ("null", "none", ""):
            return (True, None, "")
        if re.fullmatch(r"-?\d+", s):
            return (True, int(s), "")
    return (False, None, f"unusable index value {v!r}")


def parse_answer(text: str, parsed: dict | list | None, n_steps: int) -> ParsedAnswer:
    """Read the model's answer; valid indices are None or 1..n_steps-1."""
    ok, idx, why = (False, None, "no parsed json")
    if parsed is not None:
        ok, idx, why = _from_obj(parsed)
    if not ok:
        m = _JSON_OBJ.search(text or "")
        if m:
            try:
                ok, idx, why = _from_obj(json.loads(m.group(0)))
            except json.JSONDecodeError:
                ok, why = False, "invalid json"
    if not ok:
        kv = _KEY_VALUE.search(text or "")
        if kv:
            raw = kv.group(1).lower()
            ok, idx, why = (True, None if raw in ("null", "none") else int(raw), "")
    if not ok:
        return ParsedAnswer(False, None, why)
    if idx is not None and not 1 <= idx <= n_steps - 1:
        return ParsedAnswer(False, None, f"index {idx} out of range 1..{n_steps - 1}")
    return ParsedAnswer(True, idx)
