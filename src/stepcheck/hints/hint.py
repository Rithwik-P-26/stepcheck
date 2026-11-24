"""Graded hints for the first wrong step: LLM phrasing, deterministic leak guard, template fallback.

Design: the symbolic engine has already *verified* which step is wrong and why (``ErrorDiagnosis``).
The LLM is only asked to phrase that diagnosis as a short Socratic hint. Every LLM hint passes a
sympy-based leak guard (``guard.py``); on a leak / bad output we retry once with a stricter
instruction, then fall back to a hand-written template. Level 3 reveals the corrected step, but that
text is always templated from ``diagnosis.corrected_step_latex`` (never written by the LLM).
``generate_hint`` never raises and never waits longer than ``settings.llm_timeout_s``.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any, Optional

from stepcheck.config import get_settings
from stepcheck.hints import guard, templates
from stepcheck.mathcore.types import ParsedStep
from stepcheck.schemas import ErrorDiagnosis, Hint

log = logging.getLogger(__name__)

MAX_SENTENCES = 2
MAX_CHARS = 280
HINT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"hint": {"type": "string"}},
    "required": ["hint"],
}

SYSTEM_PROMPT = (
    "You write hints for StepCheck, a tool that helps students find and fix their own mistakes in "
    "algebra. A verified symbolic math engine has already found the student's first wrong step and "
    "diagnosed it. Your only job is to phrase that diagnosis as a hint so the student can fix the "
    "step themselves.\n"
    "Rules:\n"
    "- At most 2 short sentences, kind and encouraging, speaking to the student as 'you'.\n"
    "- Be Socratic: point and ask, do not tell. Refer to the student's own line.\n"
    "- Never write the corrected step, the result of any calculation, or the final answer.\n"
    "- Do not add any numbers, expressions or math claims that are not in the student's lines or "
    "the diagnosis. If you quote the student's math, copy it exactly inside $...$.\n"
    "- Do not say the step is correct; the engine verified it is wrong.\n"
    'Reply with JSON only: {"hint": "..."}'
)

LEVEL_INSTRUCTIONS = {
    1: "Level 1 (where to look): point the student to their line and the part or operation to look "
       "at. Do not name the rule or the type of mistake.",
    2: "Level 2 (which idea to re-check): name the rule or concept the student should re-check, as "
       "a nudge or question. Still do not give the corrected step or any result.",
    3: "Level 2 style, ONE sentence: name the rule or concept that this step broke. Do not write the "
       "corrected step; it will be shown to the student separately.",
}

STRICT_SUFFIX = (
    "\nYour previous hint was rejected because it {reason}. Write a new hint that contains NO numbers "
    "and NO math at all, except copying the student's own line exactly. Talk about the idea, not the "
    "result."
)


@dataclass
class HintAttempt:
    """One LLM attempt, kept for evaluation/debugging (how often the guard fired, and why)."""

    text: str
    ok: bool
    kind: str
    reason: str = ""


@dataclass
class HintOutcome:
    hint: Hint
    attempts: list[HintAttempt] = field(default_factory=list)
    fallback_reason: str = ""  # why the template was used ("" when the LLM hint was kept)
    latency_s: float = 0.0


def _clamp_level(level: int) -> int:
    try:
        return min(3, max(1, int(level)))
    except (TypeError, ValueError):
        return 1


def build_prompt(*, problem: Optional[str], prev: ParsedStep, nxt: ParsedStep,
                 diagnosis: ErrorDiagnosis, level: int, strict_reason: str = "") -> str:
    """User prompt for the text model. The corrected step is deliberately NOT included."""
    lines = []
    if problem:
        lines.append(f"Problem: {problem.strip()[:300]}")
    lines += [
        f"Previous line (correct): {templates.math_inline(prev.raw or prev.latex) or '(not available)'}",
        f"Student's line (first wrong step): {templates.math_inline(nxt.raw or nxt.latex) or '(not available)'}",
        f"Verified diagnosis: type={diagnosis.error_type}; title={diagnosis.title}; "
        f"explanation={diagnosis.explanation}",
        LEVEL_INSTRUCTIONS[level],
    ]
    prompt = "\n".join(lines)
    if strict_reason:
        prompt += STRICT_SUFFIX.format(reason=strict_reason)
    return prompt


# Models often write LaTeX inside JSON strings with a single backslash. "\times", "\frac", "\neq",
# "\right", "\beta" then decode as the JSON escapes \t \f \n \r \b (seen live: "$x^3 \times x^2$"
# arrived as "x^3 <TAB>imes x^2"). Double the backslash for these commands before decoding.
_LATEX_IN_JSON = re.compile(
    r"(?<!\\)\\(?=(?:times|text|tfrac|theta|tau|tan|to|frac|forall|neq|ne|nu|not|right|rangle|rho|"
    r"beta|binom|bar|boxed|big|bigl|bigr|underline|uparrow)(?![a-zA-Z]))"
)


def _decode_json_object(raw: str) -> Optional[dict]:
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip())
    repaired = _LATEX_IN_JSON.sub(r"\\\\", raw)
    for candidate in (repaired, *re.findall(r"\{.*\}", repaired, re.S), raw):
        try:
            obj = json.loads(candidate)
        except (ValueError, TypeError):
            continue
        if isinstance(obj, dict):
            return obj
    return None


def _extract_hint_text(result: Any) -> Optional[str]:
    raw = str(getattr(result, "text", "") or "")
    parsed = _decode_json_object(raw) if raw else None
    if parsed is None:
        parsed = getattr(result, "parsed", None)
    if not isinstance(parsed, dict):
        return None
    text = parsed.get("hint")
    return text if isinstance(text, str) and text.strip() else None


def _clean(text: str) -> tuple[Optional[str], str]:
    """Collapse whitespace, keep at most MAX_SENTENCES sentences; (None, reason) if unusable."""
    t = re.sub(r"\s+", " ", text).strip().strip('"').strip()
    sentences = [s for s in re.split(r"(?<=[.!?])\s+(?=[A-Z$\\])", t) if s]
    t = " ".join(sentences[:MAX_SENTENCES])
    if len(t) > MAX_CHARS:
        return None, f"is too long ({len(t)} characters)"
    if sum(c.isalpha() for c in t) < 10:
        return None, "is too short"
    return t, ""


async def _ask_llm(provider: Any, *, problem: Optional[str], prev: ParsedStep, nxt: ParsedStep,
                   diagnosis: ErrorDiagnosis, level: int, ctx: guard.GuardContext,
                   deadline: float, attempts: list[HintAttempt]) -> tuple[Optional[str], str]:
    """Up to 2 attempts (second one stricter). Returns (accepted text or None, failure reason)."""
    reason = ""
    for attempt in range(2):
        remaining = deadline - time.monotonic()
        if remaining <= 0.05:
            return None, "timeout"
        prompt = build_prompt(problem=problem, prev=prev, nxt=nxt, diagnosis=diagnosis, level=level,
                              strict_reason=reason if attempt else "")
        try:
            result = await provider.generate(prompt, system=SYSTEM_PROMPT, json_schema=HINT_SCHEMA,
                                             temperature=0.2, timeout_s=remaining, think=False)
        except Exception as exc:  # ProviderError or anything else: never propagate
            code = getattr(exc, "code", "") or type(exc).__name__
            attempts.append(HintAttempt("", False, "provider_error", str(code)))
            if code == "model_bad_output":
                reason = "was not valid JSON with a 'hint' field"
                continue
            return None, f"provider_error:{code}"
        text = _extract_hint_text(result)
        if text is None:
            reason = "was not valid JSON with a 'hint' field"
            attempts.append(HintAttempt(str(getattr(result, "text", ""))[:300], False, "bad_output", reason))
            continue
        cleaned, why = _clean(text)
        if cleaned is None:
            reason = why
            attempts.append(HintAttempt(text[:300], False, "format", why))
            continue
        verdict = guard.check_hint(cleaned, ctx)
        attempts.append(HintAttempt(cleaned, verdict.ok, verdict.kind, verdict.reason))
        if verdict.ok:
            return cleaned, ""
        reason = verdict.reason
    return None, f"rejected:{reason}"


def _template_hint(diagnosis: ErrorDiagnosis, prev: ParsedStep, nxt: ParsedStep, level: int,
                   ctx: Optional[guard.GuardContext]) -> tuple[str, bool]:
    """Template text plus whether it passed the guard (falls back to a math-free generic line)."""
    text = templates.render_template(diagnosis, prev, nxt, level)
    if ctx is None:
        return text, True
    if level <= 2 or not diagnosis.corrected_step_latex:
        checked = text.replace(templates.NO_CORRECTED, "")
        if not guard.check_hint(checked, ctx, check_consistency=False).ok:
            generic = templates.GENERIC_L1 if level == 1 else templates.GENERIC_L2
            text = generic if level <= 2 else f"{generic} {templates.NO_CORRECTED}"
            ok = guard.check_hint(generic, ctx, check_consistency=False).ok
            return text, ok
    return text, True


def _finish_level3(llm_text: str, diagnosis: ErrorDiagnosis, nxt: ParsedStep) -> str:
    corrected = templates.math_inline(diagnosis.corrected_step_latex or "")
    if not corrected:
        return f"{llm_text} {templates.NO_CORRECTED}"
    step = templates.math_inline(nxt.raw or nxt.latex)
    return f"{llm_text} {templates.corrected_sentence(corrected, step)}"


async def generate_hint_detailed(*, problem: Optional[str], prev: ParsedStep, nxt: ParsedStep,
                                 diagnosis: ErrorDiagnosis, level: int = 1,
                                 provider: Any = None) -> HintOutcome:
    """Like ``generate_hint`` but also returns the attempt log (used by tests and evals)."""
    start = time.monotonic()
    level = _clamp_level(level)
    settings = get_settings()
    deadline = start + max(0.1, settings.llm_timeout_s)
    attempts: list[HintAttempt] = []
    ctx: Optional[guard.GuardContext]
    try:
        ctx = guard.build_context(problem=problem, prev=prev, nxt=nxt, diagnosis=diagnosis)
    except Exception:
        log.warning("hint guard context failed; using template only", exc_info=True)
        ctx = None

    fallback_reason = "no_guard_context"
    if ctx is not None:
        try:
            if provider is None:
                from stepcheck.providers.registry import get_provider

                provider = get_provider("text")
            budget = max(0.05, deadline - time.monotonic())
            llm_text, fallback_reason = await asyncio.wait_for(
                _ask_llm(provider, problem=problem, prev=prev, nxt=nxt, diagnosis=diagnosis,
                         level=level, ctx=ctx, deadline=deadline, attempts=attempts),
                timeout=budget,
            )
        except (asyncio.TimeoutError, TimeoutError):
            llm_text, fallback_reason = None, "timeout"
        except Exception as exc:
            log.warning("hint provider unavailable: %s", exc)
            llm_text, fallback_reason = None, f"provider_error:{getattr(exc, 'code', type(exc).__name__)}"
        if llm_text is not None:
            text = _finish_level3(llm_text, diagnosis, nxt) if level == 3 else llm_text
            hint = Hint(text=text, level=level, source="llm", leak_check_passed=True)
            return HintOutcome(hint, attempts, "", time.monotonic() - start)

    text, ok = _template_hint(diagnosis, prev, nxt, level, ctx)
    log.info("hint fell back to template (%s)", fallback_reason)
    hint = Hint(text=text, level=level, source="template", leak_check_passed=ok)
    return HintOutcome(hint, attempts, fallback_reason, time.monotonic() - start)


async def generate_hint(*, problem: str | None, prev: ParsedStep, nxt: ParsedStep,
                        diagnosis: ErrorDiagnosis, level: int = 1,
                        provider: Any = None) -> Hint:
    """Graded hint for the first wrong step (see module docstring). Never raises."""
    try:
        return (await generate_hint_detailed(problem=problem, prev=prev, nxt=nxt, diagnosis=diagnosis,
                                             level=level, provider=provider)).hint
    except Exception:  # last-resort safety net: the hint must never break a report
        log.exception("generate_hint failed unexpectedly")
        lvl = _clamp_level(level)
        return Hint(text=templates.GENERIC_L1 if lvl == 1 else templates.GENERIC_L2, level=lvl,
                    source="template", leak_check_passed=True)
