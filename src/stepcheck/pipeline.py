"""End-to-end pipeline (SPEC section 2): typed steps or a photo in, a `Report` out.

`verify_steps` parses every step, checks each one against its *anchor* (the nearest earlier step that
parsed and was checked: `unknown` steps never advance it), diagnoses the first wrong step and asks for a
leak-guarded hint. After the first error, later steps are checked against the student's OWN latest line,
so the UI can say "follows from your step N" (the mistake carries through) or flag a further slip.

`analyze_image` runs load -> quality gate -> line segmentation -> transcription -> page scope check
(`mathcore.scope`) -> `verify_steps`. On a photo every would-be error first passes the accusation gate
(`stepcheck.gate`): a step whose disagreement could come from a misreading becomes `unknown`
("possible_misread") instead of `error`, and a surviving accusation is
double-checked against a whole-page reading of the two lines before it is reported.
Expected conditions never raise: they become `cannot_verify` / `unreadable` reports that still carry the
steps (and the photo) so the student can fix things. The only exceptions are the model errors the API
maps to 503: `model_unavailable` on the first transcription call, and every line failing to transcribe.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections import Counter
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Literal

from stepcheck import gate
from stepcheck.config import Settings, get_settings
from stepcheck.errors import StepCheckError
from stepcheck.hints import templates as hint_templates
from stepcheck.hints.hint import generate_hint_detailed
from stepcheck.mathcore import equivalence
from stepcheck.mathcore import parse as mparse
from stepcheck.mathcore.diagnose import diagnose
from stepcheck.mathcore.scope import approximate_step_indices, approximate_step_message, classify_scope
from stepcheck.mathcore.types import EquivalenceResult, ParsedStep
from stepcheck.providers.base import ProviderError
from stepcheck.providers.registry import get_provider
from stepcheck.schemas import (
    AppError,
    ErrorCode,
    ErrorDiagnosis,
    Hint,
    ImageInfo,
    ModelInfo,
    Report,
    ReportWarning,
    StepIn,
    StepResult,
)
from stepcheck.transcribe.normalize import compare_key, prose_words
from stepcheck.transcribe.transcribe import TranscribedLine, transcribe_full_image, transcribe_lines
from stepcheck.vision.preprocess import LoadedImage, load_image
from stepcheck.vision.quality import assess_quality
from stepcheck.vision.segment import segment_lines

log = logging.getLogger(__name__)

__all__ = ["analyze_image", "shutdown", "startup", "verify_steps"]

READ_FAIL = "I couldn't read this line."
HINT_GRACE_S = 5.0  # on top of settings.llm_timeout_s, which generate_hint already enforces itself
WORD_PROBLEM_MIN_WORDS = 4  # prose words on non-math lines before a page with no working counts as a word problem
UNREADABLE_IMAGE_CODES = {"image_unreadable", "image_too_small", "image_too_blurry", "image_too_dark"}

# Parser reasons that mean "outside StepCheck's scope" (-> unsupported_problem_type); every other
# parser reason is a reading problem (-> parse_failed). Templated reasons are matched up to their "{".
_SCOPE_REASONS = (
    mparse.R_WORDS, mparse.R_TRIG, mparse.R_LOG, mparse.R_CALC, mparse.R_MATRIX, mparse.R_GREEK,
    mparse.R_SYSTEM, mparse.R_COMPOUND_INEQ, mparse.R_NEQ, mparse.R_APPROX, mparse.R_SETS, mparse.R_GEOM,
    mparse.R_FUNC_NOTATION, mparse.R_OTHER_FUNC, mparse.R_SUBSCRIPT, mparse.R_FACTORIAL, mparse.R_PRIME,
    mparse.R_COLON, mparse.R_MONEY, mparse.R_DOTS, mparse.R_NORM, mparse.R_TOO_MANY_VARS,
)
_SCOPE_PREFIXES = tuple(r.split("{", 1)[0] for r in _SCOPE_REASONS)
_WORDS_PREFIX = mparse.R_WORDS.split("{", 1)[0]
# Parser warnings worth telling the student about (the parser guessed); `reason` holds their text.
_ASSUMPTION_WARNINGS = frozenset({
    "ambiguous_fraction", "ambiguous_exponent", "ambiguous_comma", "added_closing_paren", "mismatched_brackets",
    "ocr_digit_repair", "x_as_times", "mixed_number", "uppercase_variable", "doubled_operator",
})

SCOPE_ACTION = (
    "StepCheck checks algebra: arithmetic, simplifying, linear and quadratic equations, inequalities, "
    "exponents and radicals. Try a problem like that."
)
_QUALITY_MESSAGES: dict[str, tuple[str, str]] = {
    "image_too_small": ("The photo is too small to read the writing.",
                        "Move closer so your working fills the photo, or upload a larger image."),
    "image_too_dark": ("The photo is too dark to read the writing.",
                       "Turn on a light or move near a window, then retake the photo."),
    "image_too_blurry": ("The photo is too blurry to read the handwriting.",
                         "Hold the phone steady, tap to focus, and retake the photo."),
}
_MODEL_FAILURE_MESSAGES: dict[str, tuple[str, str]] = {
    "model_unavailable": ("The AI model that reads photos isn't running.",
                          "Start Ollama and try again, or type your steps instead."),
    "model_timeout": ("The AI model took too long to read your photo.",
                      "Try again in a moment, or type your steps instead."),
    "model_bad_output": ("The AI model couldn't read your photo in a usable way.",
                         "Try again or retake the photo, or type your steps instead."),
}
_HINT_FALLBACK_TEXT = {
    "timeout": "the AI model took too long",
    "provider_error:model_unavailable": "the AI model isn't running",
    "provider_error:model_timeout": "the AI model took too long",
    "provider_error:model_bad_output": "the AI model's answer couldn't be used",
    "rejected:bad_output": "the AI model's answer couldn't be used",
    "rejected:format": "the AI hint wasn't in a usable form",
    "rejected:leak": "the AI hint gave too much away",
    "rejected:new_math": "the AI hint added math that isn't in your work",
    "rejected:inconsistent": "the AI hint didn't match the mistake",
    "no_guard_context": "the hint checker couldn't read these lines",
}
# hints' rejection reasons -> a short kind (the reason text itself can quote leaked math: never shown)
_REJECTION_KINDS = (
    ("not valid JSON", "bad_output"), ("is too long", "format"), ("is too short", "format"),
    ("too large to check", "format"),
    ("introduces math", "new_math"), ("relation that is not", "new_math"),
    ("says the step is correct", "inconsistent"), ("different kind of mistake", "inconsistent"),
)


# ---------------------------------------------------------------------------------------------
# lifecycle
# ---------------------------------------------------------------------------------------------


async def startup() -> None:
    """Warm the equivalence worker process (~2 s), which is longer than the per-step time cap."""
    ready = await asyncio.to_thread(equivalence.warm_up)
    log.info("equivalence worker warm-up %s", "done" if ready else "failed (hard steps may time out)")


async def shutdown() -> None:
    """Stop the equivalence worker processes."""
    await asyncio.to_thread(equivalence.shutdown)


# ---------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 1)


def is_scope_reason(reason: str) -> bool:
    """True when a parser reason means the math is out of scope (not a reading problem)."""
    return reason.startswith(_SCOPE_PREFIXES)


def _steps_phrase(indices: list[int]) -> str:
    """'step 3' / 'steps 3 and 4' / 'steps 3, 4 and 5' (1-based for display)."""
    nums = [str(i + 1) for i in indices]
    if len(nums) == 1:
        return f"step {nums[0]}"
    return f"steps {', '.join(nums[:-1])} and {nums[-1]}"


def _relabel(detail: str, anchor: int, index: int, own: bool = False) -> str:
    """Point the checker's 'the line above' at the real anchor when it is not the line just above."""
    name = f"your step {anchor + 1}" if own else f"step {anchor + 1}"
    if anchor == index - 1:
        return detail if not own else detail.replace("the line above", name)
    skipped = list(range(anchor + 1, index))
    return (f"Compared with step {anchor + 1}, because {_steps_phrase(skipped)} couldn't be checked. "
            + detail.replace("the line above", name))


def _scope_error(reason: str) -> AppError:
    if reason.startswith(_WORDS_PREFIX):
        return AppError(
            code="unsupported_problem_type",
            message="This looks like a word problem. StepCheck can only check steps written as algebra.",
            user_action="Write the equation you set up as the first line, then check the steps from there.",
        )
    return AppError(code="unsupported_problem_type", message=reason, user_action=SCOPE_ACTION)


# ---------------------------------------------------------------------------------------------
# verification core (sync, CPU-bound: runs in a worker thread)
# ---------------------------------------------------------------------------------------------


@dataclass
class _Checked:
    status: Literal["verified_correct", "error_found", "cannot_verify"]
    steps: list[StepResult]
    parsed: list[ParsedStep | None]
    first_error: int | None = None
    error_anchor: int | None = None
    diagnosis: ErrorDiagnosis | None = None
    error: AppError | None = None
    gated: list[tuple[int, int, str]] = field(default_factory=list)  # (step, anchor, gate reason)


_GATE_DETAIL = {
    "island": "This line doesn't follow from {anchor}, but a later line of yours does, so I may have misread this line.",
    "shaky_step": "This line doesn't seem to follow from {anchor}, but I may have misread this line.",
    "shaky_anchor": "This line doesn't seem to follow from {anchor}, but I may have misread {anchor}.",
    "fragment": "This line doesn't seem to follow from {anchor}, but it may be part of a fraction that I read "
                "as two lines.",
    "unread_tail": "This line doesn't seem to follow from {anchor}, but I couldn't read the lines after it, so "
                   "I may have misread this part of the photo.",
    "after_gate": "This line doesn't seem to follow from {anchor}, but I may have misread a line above it.",
    "page_unread": "This line doesn't seem to follow from {anchor}, but I couldn't read most of this page, so I "
                   "may have misread it.",
}
GATE_ACTION = "Check what I read, fix it if needed, then re-check."


def _gate_detail(reason: str, anchor: int) -> str:
    return f"{_GATE_DETAIL[reason].format(anchor=f'step {anchor + 1}')} {GATE_ACTION}"


def _gated_error(gated: list[tuple[int, int, str]]) -> AppError:
    steps = _steps_phrase([k for k, _, _ in gated])
    return AppError(code="parse_failed",
                    message=f"{steps.capitalize()} may not follow from the line above, but I may have misread it, "
                            f"so I won't call it a mistake.",
                    user_action="Check the lines marked 'I may have misread this line', fix them if needed, "
                                "then re-check.")


def _base_fields(i: int, step: StepIn, p: ParsedStep | None, threshold: float) -> dict:
    parse_ok = p is not None and p.kind != "unsupported"
    return {
        "index": i,
        "raw": step.text,
        "latex": (p.latex if p is not None and p.latex else step.text),
        "parse_ok": parse_ok,
        "bbox": step.bbox,
        "confidence": step.confidence,
        "low_confidence": step.confidence is not None and step.confidence < threshold,
    }


def _unreadable_detail(p: ParsedStep | None) -> str:
    return READ_FAIL if p is None else (p.reason or READ_FAIL)


def _not_checked(steps: list[StepIn], parsed: list[ParsedStep | None], threshold: float,
                 detail: str) -> list[StepResult]:
    """All steps returned unchecked (step 0 "given"), so a cannot_verify report stays editable."""
    out = []
    for i, (step, p) in enumerate(zip(steps, parsed)):
        base = _base_fields(i, step, p, threshold)
        if i == 0:
            out.append(StepResult(status="given", detail="" if base["parse_ok"] else _unreadable_detail(p), **base))
        else:
            out.append(StepResult(status="unknown", method="not_checked",
                                  detail=detail if base["parse_ok"] else _unreadable_detail(p), **base))
    return out


def _cannot_verify_error(steps: list[StepResult], parsed: list[ParsedStep | None]) -> AppError:
    """Pick parse_failed or unsupported_problem_type from why the unknown steps could not be checked."""
    causes: Counter[str] = Counter()
    scope_reasons: Counter[str] = Counter()
    for r in steps[1:]:
        if r.status != "unknown":
            continue
        p = parsed[r.index]
        if p is None:
            causes["empty"] += 1
        elif p.kind == "unsupported":
            if is_scope_reason(p.reason):
                causes["scope"] += 1
                scope_reasons[p.reason] += 1
            else:
                causes["unparsable"] += 1
        else:
            causes["undecided"] += 1
    if not causes:  # e.g. no pair checked at all for another reason
        causes["undecided"] = 1
    top = max(causes, key=lambda k: (causes[k], k == "scope"))
    if top == "scope":
        reason = scope_reasons.most_common(1)[0][0]
        if reason.startswith(_WORDS_PREFIX):
            return AppError(code="unsupported_problem_type", message=reason,
                            user_action="Remove the words from the marked lines, keep only the math, then re-check.")
        return AppError(code="unsupported_problem_type", message=reason, user_action=SCOPE_ACTION)
    if top == "empty":
        return AppError(code="parse_failed", message="I couldn't read enough of the lines to check your working.",
                        user_action="Type in the lines marked 'Couldn't check' (or retake the photo), then re-check.")
    if top == "unparsable":
        return AppError(code="parse_failed", message="Too many lines couldn't be read as math to check your working.",
                        user_action="Fix the lines marked 'Couldn't check' (each one says why), then re-check.")
    return AppError(code="parse_failed", message="I couldn't check enough of these steps to give a verdict.",
                    user_action="Try breaking big steps into smaller ones, then re-check.")


@dataclass
class _Walk:
    results: list[StepResult]
    first_error: int | None = None
    error_anchor: int | None = None
    error_eq: EquivalenceResult | None = None
    gated: list[tuple[int, int, str]] = field(default_factory=list)


def _walk(steps: list[StepIn], parsed: list[ParsedStep | None], threshold: float, *, accuse: bool) -> _Walk:
    """Check every step against its anchor. With `accuse=False` no step may become an error (they are gated)."""
    texts = [s.text for s in steps]
    confidences = [s.confidence for s in steps]
    w = _Walk([])
    results = w.results
    anchor: int | None = None
    for i, (step, p) in enumerate(zip(steps, parsed)):
        base = _base_fields(i, step, p, threshold)
        if i == 0:
            results.append(StepResult(status="given", detail="" if base["parse_ok"] else _unreadable_detail(p),
                                      **base))
            if base["parse_ok"]:
                anchor = 0
            continue
        if p is None:
            results.append(StepResult(status="unknown", method="empty", detail=READ_FAIL, **base))
            continue
        if p.kind == "unsupported":
            results.append(StepResult(status="unknown", method="unparsable", detail=_unreadable_detail(p), **base))
            continue
        if anchor is None:  # nothing readable above: checking starts from this line
            results.append(StepResult(
                status="unknown", method="no_previous_line",
                detail="Not checked: no line above it could be read, so checking starts from this line.", **base))
            anchor = i
            continue
        prev = parsed[anchor]
        assert prev is not None
        eq = equivalence.check_step(prev, p)
        after_error = w.first_error is not None
        if eq.status == "unknown":
            results.append(StepResult(status="unknown", relation=eq.relation, method=eq.method,
                                      detail=_relabel(eq.detail, anchor, i, own=after_error), **base))
            continue  # unknown steps never become the anchor
        if not after_error:
            if eq.status == "error":
                reason = ""
                if not accuse:
                    reason = "page_unread"
                elif w.gated and gate.CONFIG.gated_blocks_later_error:
                    reason = "after_gate"
                else:
                    decision = gate.assess(i, anchor, texts, confidences, parsed, equivalence.check_step)
                    reason = "" if decision.accuse else decision.reason
                if reason:  # maybe a misreading: never an error, never the anchor
                    w.gated.append((i, anchor, reason))
                    results.append(StepResult(
                        status="unknown", relation=eq.relation, method="possible_misread",
                        detail=_gate_detail(reason, anchor), **{**base, "low_confidence": True}))
                    continue
                w.first_error, w.error_anchor, w.error_eq = i, anchor, eq
            detail = _relabel(eq.detail, anchor, i)
        elif eq.status == "ok":
            first = w.first_error
            assert first is not None
            carried = ("that step's mistake carries through to here" if anchor == first
                       else f"the mistake from step {first + 1} carries through to here")
            detail = f"Follows from your step {anchor + 1}, so {carried}."
            if anchor != i - 1:
                detail = f"{detail} ({_steps_phrase(list(range(anchor + 1, i))).capitalize()} couldn't be checked.)"
        else:
            detail = f"Another slip: this doesn't follow from your step {anchor + 1} either. " + _relabel(
                eq.detail, anchor, i, own=True)
        results.append(StepResult(status=eq.status, relation=eq.relation, method=eq.method, detail=detail, **base))
        anchor = i  # ok and error steps (the student's own line) become the anchor
    return w


def _mostly_unread(w: _Walk, pairs: int) -> bool:
    """A photo page where at least half the steps could not be checked."""
    unknown = sum(1 for r in w.results[1:] if r.status == "unknown")
    return 2 * unknown >= pairs and any(gate.machine_read(r.confidence) for r in w.results)


def _check_all(steps: list[StepIn], settings: Settings) -> _Checked:
    """Parse, anchor-check, classify and diagnose. Pure sync; never raises for expected input."""
    threshold = settings.low_confidence_threshold
    parsed: list[ParsedStep | None] = [mparse.parse_step(s.text) if s.text.strip() else None for s in steps]
    n = len(steps)

    p0 = parsed[0] if n else None
    if p0 is not None and p0.kind == "unsupported" and is_scope_reason(p0.reason):
        detail = "Not checked: the first line is outside what StepCheck can check."
        return _Checked("cannot_verify", _not_checked(steps, parsed, threshold, detail), parsed,
                        error=_scope_error(p0.reason))
    if n < 2:
        return _Checked(
            "cannot_verify", _not_checked(steps, parsed, threshold, ""), parsed,
            error=AppError(code="too_few_steps",
                           message="I need the starting line and at least one more step to check.",
                           user_action="Add the next line of your working, then check again."),
        )

    walk = _walk(steps, parsed, threshold, accuse=True)
    pairs = n - 1
    if walk.first_error is not None and gate.CONFIG.error_needs_half_checked and _mostly_unread(walk, pairs):
        walk = _walk(steps, parsed, threshold, accuse=False)  # most of a photo page unread: no verdict on it
    results, first_error, gated = walk.results, walk.first_error, walk.gated
    checked = _Checked("cannot_verify", results, parsed, gated=gated)
    unknown = sum(1 for r in results[1:] if r.status == "unknown")
    if first_error is not None:
        assert walk.error_anchor is not None and walk.error_eq is not None
        checked.status, checked.first_error, checked.error_anchor = "error_found", first_error, walk.error_anchor
        prev, nxt = parsed[walk.error_anchor], parsed[first_error]
        assert prev is not None and nxt is not None
        checked.diagnosis = diagnose(prev, nxt, walk.error_eq)
    elif gated:  # a step that may be wrong can't be passed as correct either
        checked.error = _gated_error(gated)
    elif pairs - unknown >= 1 and 2 * unknown < pairs:
        approx = approximate_step_indices(steps)
        if gate.CONFIG.final_step_must_be_checked and results[-1].status == "unknown":
            # the answer line itself was not checked (e.g. "x ≈ 21", or misread): never pass the page as correct
            checked.error = _unchecked_final_error(results[-1])
        elif approx:  # an approximate value anywhere is unchecked and can hide a wrong one
            checked.error = AppError(code="parse_failed", message=approximate_step_message(approx[0]),
                                     user_action="Write the marked step with '=' and an exact value, then re-check.")
        elif (unknown and gate.CONFIG.unchecked_step_blocks_correct
              and any(gate.machine_read(r.confidence) for r in results)):
            # v2.1: on a photo page a line nobody compared (misread, or the starting line unreadable) can hide the
            # one wrong step: say so instead of "correct". Typed pages keep the warning-only behaviour.
            checked.error = _unchecked_step_error([r.index for r in results[1:] if r.status == "unknown"])
        else:
            checked.status = "verified_correct"
    else:
        checked.error = _cannot_verify_error(results, parsed)
    return checked


def _unchecked_step_error(indices: list[int]) -> AppError:
    return AppError(code="parse_failed",
                    message=f"I couldn't check {_steps_phrase(indices)}, so I can't say whether your working is "
                            f"right. A mistake could be hiding there.",
                    user_action="Check what I read for the marked lines (fix them if needed), then re-check.")


def _unchecked_final_error(last: StepResult) -> AppError:
    return AppError(code="parse_failed",
                    message=f"I couldn't check your last line (step {last.index + 1}), so I can't say whether "
                            f"your answer is right. {last.detail}".strip(),
                    user_action="Check what I read for the last line, write it as an exact value if you can "
                                "(like x = 21, not x ≈ 21), then re-check.")


def _step_warnings(steps: list[StepResult], parsed: list[ParsedStep | None], status: str) -> list[ReportWarning]:
    out: list[ReportWarning] = []
    for i in approximate_step_indices([r.raw for r in steps]):
        out.append(ReportWarning(code="approximate_step", message=approximate_step_message(i), step_index=i))
    for r in steps:
        if r.method == "possible_misread":
            out.append(ReportWarning(
                code="possible_misread",
                message=f"Step {r.index + 1} doesn't seem to follow from the line above, but I may have misread "
                        f"it, so it isn't marked wrong. Check what I read and re-check.",
                step_index=r.index))
        elif r.low_confidence:
            out.append(ReportWarning(
                code="low_confidence_step",
                message=f"I wasn't sure I read step {r.index + 1} correctly. Check it and fix it if needed.",
                step_index=r.index))
        if r.status == "ok" and r.relation == "gains_solutions":
            out.append(ReportWarning(
                code="may_add_solutions",
                message=f"Step {r.index + 1} can add solutions that don't work in the original problem, "
                        f"so check your final answers in it.",
                step_index=r.index))
        p = parsed[r.index]
        if p is not None and p.kind != "unsupported" and _ASSUMPTION_WARNINGS.intersection(p.warnings) and p.reason:
            out.append(ReportWarning(code="read_assumption", message=f"Step {r.index + 1}: {p.reason}",
                                     step_index=r.index))
    first_error = next((r for r in steps if r.status == "error"), None)
    if first_error is not None and first_error.low_confidence:
        out.append(ReportWarning(
            code="error_may_be_misread",
            message=f"Step {first_error.index + 1} is marked wrong, but I may have misread it. "
                    f"Check what I read before fixing the math.",
            step_index=first_error.index))
    unknown = [r.index for r in steps if r.status == "unknown" or (r.index == 0 and not r.parse_ok)]
    if unknown and status in ("verified_correct", "error_found"):  # an unread starting line counts too
        out.append(ReportWarning(
            code="steps_not_checked",
            message=f"{_steps_phrase(unknown).capitalize()} couldn't be checked, so the result covers the other steps only."))
    return out


# ---------------------------------------------------------------------------------------------
# hint
# ---------------------------------------------------------------------------------------------


def _fallback_kind(reason: str) -> str:
    """A safe, short code for why the template hint was used (rejections default to 'leak')."""
    if not reason.startswith("rejected"):
        return reason
    return "rejected:" + next((kind for text, kind in _REJECTION_KINDS if text in reason), "leak")


def _fallback_warning(reason: str) -> ReportWarning:
    code = _fallback_kind(reason)
    text = _HINT_FALLBACK_TEXT.get(code, "the AI hint wasn't available")
    return ReportWarning(code="hint_fallback_template", message=f"Showing a standard hint because {text} ({code}).")


async def _make_hint(problem: str | None, prev: ParsedStep, nxt: ParsedStep, diagnosis: ErrorDiagnosis,
                     level: int, settings: Settings) -> tuple[Hint, ReportWarning | None, ModelInfo | None]:
    """LLM hint (leak-guarded) or a template; never raises, never loses the verification result."""
    provider = None
    try:
        provider = get_provider("text")
    except Exception:  # noqa: BLE001 - generate_hint then falls back to a template on its own
        log.warning("text provider unavailable for hints", exc_info=True)
    try:
        outcome = await asyncio.wait_for(
            generate_hint_detailed(problem=problem, prev=prev, nxt=nxt, diagnosis=diagnosis, level=level,
                                   provider=provider),
            timeout=max(0.1, settings.llm_timeout_s) + HINT_GRACE_S,
        )
    except Exception as exc:  # noqa: BLE001 - incl. TimeoutError: keep the report, use a safe template
        log.warning("hint generation failed: %s", type(exc).__name__)
        lvl = min(3, max(1, int(level)))
        text = hint_templates.GENERIC_L1 if lvl == 1 else hint_templates.GENERIC_L2
        if lvl == 3:
            text = f"{text} {hint_templates.NO_CORRECTED}"
        reason = "timeout" if isinstance(exc, TimeoutError) else "error"
        return Hint(text=text, level=lvl, source="template"), _fallback_warning(reason), None
    model = None
    if outcome.attempts and provider is not None:
        model = ModelInfo(role="text", provider=str(getattr(provider, "name", "unknown")),
                          model=str(getattr(provider, "model", "")), latency_s=round(outcome.latency_s, 3))
    warning = _fallback_warning(outcome.fallback_reason) if outcome.hint.source == "template" else None
    return outcome.hint, warning, model


# ---------------------------------------------------------------------------------------------
# public: typed steps
# ---------------------------------------------------------------------------------------------


async def verify_steps(steps: list[StepIn], *, problem: str | None = None, want_hint: bool = True,
                       hint_level: int = 1) -> Report:
    """Check typed (or transcribed / edited) steps. Expected conditions never raise."""
    settings = get_settings()
    warnings: list[ReportWarning] = []
    steps = list(steps)
    if len(steps) > settings.max_steps:
        warnings.append(ReportWarning(
            code="too_many_steps",
            message=f"Only the first {settings.max_steps} of {len(steps)} steps were checked."))
        steps = steps[: settings.max_steps]

    t0 = time.perf_counter()
    checked = await asyncio.to_thread(_check_all, steps, settings)
    timings = {"verify": _ms(t0)}
    report = Report(
        status=checked.status,
        steps=checked.steps,
        first_error_index=checked.first_error,
        diagnosis=checked.diagnosis,
        problem_text=problem if problem else ((steps[0].text or None) if steps else None),
        warnings=warnings + _step_warnings(checked.steps, checked.parsed, checked.status),
        error=checked.error,
        timings_ms=timings,
    )
    if want_hint and checked.first_error is not None and checked.diagnosis is not None:
        assert checked.error_anchor is not None
        prev, nxt = checked.parsed[checked.error_anchor], checked.parsed[checked.first_error]
        assert prev is not None and nxt is not None
        t1 = time.perf_counter()
        hint, warning, model = await _make_hint(problem, prev, nxt, checked.diagnosis, hint_level, settings)
        report.hint = hint
        report.timings_ms["hint"] = _ms(t1)
        if warning is not None:
            report.warnings.append(warning)
        if model is not None:
            report.models.append(model)
    log.info("verify_steps: %d steps -> %s (first error %s) in %.0f ms", len(steps), report.status,
             report.first_error_index, timings["verify"])
    return report


# ---------------------------------------------------------------------------------------------
# public: photo
# ---------------------------------------------------------------------------------------------


def _is_failed(line: TranscribedLine) -> bool:
    return line.notes.startswith("transcription failed")


def _is_skipped(line: TranscribedLine) -> bool:
    return line.notes.startswith("skipped:")


def _failure_code(lines: list[TranscribedLine]) -> str:
    """The model error behind failed lines: the most common cause (ties: unavailable > timeout > bad output)."""
    counts: Counter[str] = Counter()
    for ln in lines:
        note = ln.notes
        if "model_unavailable" in note:
            counts["model_unavailable"] += 1
        elif "timeout" in note:
            counts["model_timeout"] += 1
        else:
            counts["model_bad_output"] += 1
    rank = {"model_unavailable": 3, "model_timeout": 2, "model_bad_output": 1}
    return max(counts, key=lambda c: (counts[c], rank[c]))


def _is_header_text(text: str) -> bool:
    """'Name: Sam  Date: 8/12', 'Simplify', 'Find x', 'Solve for x': an instruction or label, not a step."""
    p = mparse.parse_step(text)
    words = bool(prose_words(text))
    if p.kind == "unsupported":
        return words or p.reason == mparse.R_EMPTY
    bare_symbol = p.kind == "expr" and p.lhs is not None and p.lhs.is_Symbol
    return words and bare_symbol  # "Find x" parses to just x once the instruction is stripped


def _leading_headers(kept: list[TranscribedLine]) -> int:
    """How many leading lines are headers the model called math; 0 unless >= 2 readable steps follow.

    Photo flow only: a typed first line with words stays a (word-problem) starting line.
    """
    n = 0
    while n < len(kept) and not _is_failed(kept[n]) and _is_header_text(kept[n].text):
        n += 1
    rest = [ln for ln in kept[n:] if not _is_failed(ln)]
    readable = sum(1 for ln in rest if mparse.parse_step(ln.text).kind != "unsupported")
    return n if n and readable >= 2 else 0


DISAGREE_CONFIDENCE = 0.3  # a line whose second reading says something else: as shaky as a line the parser rejects
MAX_SECOND_READ_ROUNDS = 2  # accusations double-checked per photo (the page is read at most once)
# One try, capped: a whole-page reading usually takes 11-15 s (EVALUATION.md 4.2 b); on some pages the model
# loops until the 90 s limit (dev qfo-0007__notebook: twice, 180 s). Without a reading the accusation stands.
SECOND_READ_TIMEOUT_S = 45.0


def _anchor_of(report: Report, k: int) -> int | None:
    """The line step k was compared with: the nearest earlier step that was checked (or the start line)."""
    for i in range(k - 1, -1, -1):
        s = report.steps[i]
        if s.status == "ok" or (i == 0 and s.parse_ok) or s.method == "no_previous_line":
            return i
    return None


def _align_reads(ours: list[str], theirs: list[str], min_sim: float = 0.5) -> dict[int, int]:
    """Order-preserving match of two readings of the same page (index in ours -> index in theirs)."""
    a = [compare_key(t) for t in ours]
    b = [compare_key(t) for t in theirs]
    n, m = len(a), len(b)
    best = [[0.0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            sim = SequenceMatcher(None, a[i], b[j]).ratio()
            take = best[i + 1][j + 1] + sim if sim >= min_sim else -1.0
            best[i][j] = max(take, best[i + 1][j], best[i][j + 1])
    out: dict[int, int] = {}
    i = j = 0
    while i < n and j < m:
        sim = SequenceMatcher(None, a[i], b[j]).ratio()
        if sim >= min_sim and best[i][j] == best[i + 1][j + 1] + sim:
            out[i] = j
            i, j = i + 1, j + 1
        elif best[i][j] == best[i + 1][j]:
            i += 1
        else:
            j += 1
    return out


async def _page_reading(img: LoadedImage, step_ins: list[StepIn], provider: object) -> dict[int, str]:
    """A whole-page reading of the photo, matched to our lines: {step index: that line as read on the page}."""
    try:
        lines = await transcribe_full_image(
            img, provider=provider, timeout_s=SECOND_READ_TIMEOUT_S, retries=0)  # type: ignore[arg-type]
    except StepCheckError as exc:
        log.warning("whole-page second read failed: %s", exc.code)
        return {}
    theirs = [ln.text for ln in lines if ln.is_math and ln.text.strip()]
    return {i: theirs[j] for i, j in _align_reads([s.text for s in step_ins], theirs).items()}


async def _second_read(img: LoadedImage, step_ins: list[StepIn], report: Report,
                       provider: object) -> tuple[list[StepIn], Report, int]:
    """Before a photo step is called wrong, compare it and its anchor with a whole-page reading of the photo.

    The per-line crops and one whole-page call misread different lines (the v1 evaluation: different misses
    in each mode). The accusation stands when the page reading of the two lines also gives a mistake, or adds
    nothing (same text, or the lines could not be matched). Otherwise each line whose two readings differ gets
    DISAGREE_CONFIDENCE and the page is checked again, so the gate turns the accusation into "I may have
    misread this line". A whole-page reading can also "correct" a student's real slip (transcription LOG 2d);
    then a real mistake becomes "possibly misread": a missed detection, never a false one. One extra model
    call per photo, only when a step is about to be called wrong. Returns (steps, report, model calls made).
    """
    rounds = calls = 0
    seen: set[int] = set()
    page: dict[int, str] | None = None
    while report.status == "error_found" and rounds < MAX_SECOND_READ_ROUNDS:
        k = report.first_error_index
        a = _anchor_of(report, k) if k is not None else None
        if k is None or a is None or k in seen:
            break
        seen.add(k)
        rounds += 1
        if not (gate.machine_read(step_ins[a].confidence) or gate.machine_read(step_ins[k].confidence)):
            break
        if page is None:
            page = await _page_reading(img, step_ins, provider)
            calls += 1
        texts = {i: page.get(i, step_ins[i].text) if gate.machine_read(step_ins[i].confidence) else step_ins[i].text
                 for i in (a, k)}
        differs = [i for i in (a, k) if compare_key(texts[i]) != compare_key(step_ins[i].text)]
        if not differs:
            break  # the same reading twice (or no second reading): the accusation stands
        pa, pk = await asyncio.to_thread(lambda: (mparse.parse_step(texts[a]), mparse.parse_step(texts[k])))
        if pa.kind != "unsupported" and pk.kind != "unsupported":
            second = await asyncio.to_thread(equivalence.check_step, pa, pk)
            if second.status == "error":
                break  # both readings show a mistake here
        step_ins = [s.model_copy(update={"confidence": min(s.confidence or 0.0, DISAGREE_CONFIDENCE)})
                    if i in differs else s for i, s in enumerate(step_ins)]
        log.info("second reading disagrees on step(s) %s: re-checking with them marked as shaky", differs)
        report = await verify_steps(step_ins, problem=None, want_hint=False)
    return step_ins, report, calls


def _model_error(exc: StepCheckError) -> StepCheckError:
    """Model errors always carry a student-safe message and a next action (the API shows both)."""
    if exc.code not in _MODEL_FAILURE_MESSAGES or (exc.message and exc.user_action):
        return exc
    message, action = _MODEL_FAILURE_MESSAGES[exc.code]
    return ProviderError(exc.code, exc.message or message, user_action=exc.user_action or action)  # type: ignore[arg-type]


def _quote(texts: list[str], limit: int = 3) -> str:
    shown = ", ".join(f"'{t[:40]}'" for t in texts[:limit])
    return shown + (f" and {len(texts) - limit} more" if len(texts) > limit else "")


def _unreadable(code: ErrorCode, message: str, user_action: str, *, image: ImageInfo | None,
                timings: dict[str, float], models: list[ModelInfo] | None = None,
                warnings: list[ReportWarning] | None = None) -> Report:
    return Report(status="unreadable", error=AppError(code=code, message=message, user_action=user_action),
                  image=image, timings_ms=timings, models=models or [], warnings=warnings or [])


async def analyze_image(data: bytes, *, mode: Literal["lines", "full"] = "lines", want_hint: bool = True) -> Report:
    """Photo of handwritten working -> Report (image + per-step results + first error + hint)."""
    timings: dict[str, float] = {}
    t0 = time.perf_counter()
    try:
        img = await asyncio.to_thread(load_image, data)
    except StepCheckError as exc:
        if exc.code not in UNREADABLE_IMAGE_CODES:
            raise
        timings["preprocess"] = _ms(t0)
        return Report(status="unreadable", error=exc.to_app_error(), timings_ms=timings)
    quality = await asyncio.to_thread(assess_quality, img)
    image = ImageInfo(width=img.width, height=img.height, data_url=await asyncio.to_thread(img.to_jpeg_data_url, 85),
                      quality=quality)
    timings["preprocess"] = _ms(t0)
    if quality.issues:
        code = quality.issues[0]
        message, action = _QUALITY_MESSAGES.get(code, ("This photo can't be read.", "Retake the photo."))
        extra = [ReportWarning(code=c, message=_QUALITY_MESSAGES.get(c, (c, ""))[0]) for c in quality.issues[1:]]
        return _unreadable(code, message, action, image=image, timings=timings, warnings=extra)

    t1 = time.perf_counter()
    crops = await asyncio.to_thread(segment_lines, img)
    timings["segment"] = _ms(t1)
    if not crops:
        return _unreadable("no_math_found", "I couldn't find any writing in this photo.",
                           "Make sure the page with your working fills the photo, then retake it.",
                           image=image, timings=timings)

    provider = get_provider("vision")
    t2 = time.perf_counter()
    try:
        if mode == "full":
            lines = await transcribe_full_image(img, provider=provider)  # raises model_* (no partial result)
            if len(lines) == len(crops):  # same line count: borrow the segmenter's boxes for the overlay
                for ln, crop in zip(lines, crops):
                    ln.bbox = crop.bbox
        else:
            lines = await transcribe_lines(crops, provider=provider)  # raises model_unavailable on the first call
    except StepCheckError as exc:
        raise _model_error(exc) from None
    timings["transcribe"] = _ms(t2)
    models = [ModelInfo(role="vision", provider=str(getattr(provider, "name", "unknown")),
                        model=str(getattr(provider, "model", "")), latency_s=round(timings["transcribe"] / 1000, 3))]

    attempted = [ln for ln in lines if not _is_skipped(ln)]
    failed = [ln for ln in attempted if _is_failed(ln)]
    if attempted and len(failed) == len(attempted):
        code = _failure_code(failed)
        message, action = _MODEL_FAILURE_MESSAGES[code]
        raise ProviderError(code, message, user_action=action)  # type: ignore[arg-type]

    kept = [ln for ln in lines if _is_failed(ln) or (ln.is_math and ln.text.strip())]
    non_math = [ln.text.strip() for ln in lines if not _is_failed(ln) and not ln.is_math and ln.text.strip()]
    headers = _leading_headers(kept)
    if headers:
        non_math = [ln.text.strip() for ln in kept[:headers]] + non_math
        kept = kept[headers:]
    unread = [ln for ln in attempted if not _is_failed(ln) and not ln.text.strip()]
    warnings: list[ReportWarning] = []
    if non_math:
        warnings.append(ReportWarning(code="non_math_lines_skipped",
                                      message=f"Skipped {len(non_math)} line(s) that don't look like math steps: "
                                              f"{_quote(non_math)}."))
    if unread:
        warnings.append(ReportWarning(code="lines_not_read",
                                      message=f"Found writing on {len(unread)} line(s) but couldn't read any math "
                                              f"there, so they were left out."))

    math_lines = [ln for ln in kept if not _is_failed(ln)]
    words_per_line = [len(prose_words(t)) for t in non_math]
    looks_like_prose = sum(words_per_line) >= WORD_PROBLEM_MIN_WORDS and max(words_per_line, default=0) >= 3
    if len(math_lines) < 2 and looks_like_prose:
        steps_out = [StepResult(index=i, raw=t, latex=t, status="given" if i == 0 else "unknown",
                                method="" if i == 0 else "not_checked", parse_ok=False,
                                detail="This line is words, not math.") for i, t in enumerate(non_math)]
        return Report(status="cannot_verify", steps=steps_out, image=image, models=models, timings_ms=timings,
                      warnings=[w for w in warnings if w.code != "non_math_lines_skipped"],  # they ARE the steps
                      problem_text=non_math[0],
                      error=AppError(code="unsupported_problem_type",
                                     message="This looks like a word problem. StepCheck can only check steps "
                                             "written as algebra.",
                                     user_action="Write out the equation you set up and the steps after it, "
                                                 "then check again."))
    if not kept:
        return _unreadable("no_math_found", "I couldn't find any lines of math in this photo.",
                           "Check that the photo shows your working, then retake it or type your steps instead.",
                           image=image, timings=timings, models=models, warnings=warnings)

    step_ins = [StepIn(text=ln.text, bbox=ln.bbox, confidence=ln.confidence) for ln in kept]
    scope = await asyncio.to_thread(classify_scope, lines)  # the whole page, headers and words included
    if not scope.in_scope and scope.error_code is not None:
        settings = get_settings()
        shown = step_ins[: settings.max_steps]
        parsed = await asyncio.to_thread(lambda: [mparse.parse_step(s.text) if s.text.strip() else None
                                                  for s in shown])
        detail = "Not checked: this page is outside what StepCheck can check."
        return Report(status="cannot_verify",
                      steps=_not_checked(shown, parsed, settings.low_confidence_threshold, detail),
                      image=image, models=models, timings_ms=timings, problem_text=step_ins[0].text or None,
                      warnings=warnings + [ReportWarning(code="out_of_scope_page",
                                                         message=f"Page-level check: {scope.code}.")],
                      error=AppError(code=scope.error_code, message=scope.message, user_action=scope.user_action))
    report = await verify_steps(step_ins, problem=None, want_hint=False)
    if report.status == "error_found" and mode == "lines" and gate.CONFIG.second_read:
        t3 = time.perf_counter()
        step_ins, report, calls = await _second_read(img, step_ins, report, provider)
        timings["second_read"] = _ms(t3)
        if calls:
            models.append(ModelInfo(role="vision", provider=models[0].provider, model=models[0].model,
                                    latency_s=round(timings["second_read"] / 1000, 3)))
    if want_hint and report.status == "error_found":  # the hint is written for the final verdict only
        report = await verify_steps(step_ins, problem=None, want_hint=True, hint_level=1)
    for pos, ln in enumerate(kept[: len(report.steps)]):  # verify_steps may have capped the step count
        if _is_failed(ln):
            report.warnings.append(ReportWarning(
                code="line_transcription_failed",
                message=f"The AI model couldn't read step {pos + 1}. Type it in, then re-check.",
                step_index=pos))
    report.image = image
    report.models = models + report.models
    report.warnings = warnings + report.warnings
    report.timings_ms = {**timings, **report.timings_ms}
    return report
