"""Read handwritten math lines with the local vision model (SPEC section 2).

`transcribe_lines` sends one line crop per request, strictly one request at a time, and turns the
JSON reply into a `TranscribedLine` with a rule-based confidence. A line that fails (timeout, bad
JSON after one retry) becomes an empty, zero-confidence line and the rest continue; only a
`model_unavailable` on the very first call is raised, so the pipeline can tell the student the
model is down. `transcribe_full_image` is the one-call whole-page fallback / ablation baseline.
"""

from __future__ import annotations

import asyncio
import base64
import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from stepcheck.config import get_settings
from stepcheck.errors import StepCheckError
from stepcheck.schemas import BBox
from stepcheck.transcribe import prompts
from stepcheck.transcribe.confidence import (
    FOREIGN_LETTER_FACTOR,
    ConfidenceSignals,
    line_confidence,
    page_foreign_letters,
)
from stepcheck.transcribe.image_prep import DEFAULT_PREP, PrepMode, prepare_line_image
from stepcheck.transcribe.normalize import (
    clean_transcription,
    has_relation,
    is_problem_label,
    looks_like_math,
    prose_words,
)

if TYPE_CHECKING:
    from stepcheck.providers.base import LLMProvider, LLMResult
    from stepcheck.vision.preprocess import LoadedImage
    from stepcheck.vision.segment import LineCrop

log = logging.getLogger(__name__)

MIN_INK_RATIO = 0.002  # crops with less ink than this are blank paper / specks: no model call
LINE_TIMEOUT_CAP_S = 45.0  # per-line timeout after the first call (the first may include model load)
LINE_RETRIES = 1
MAX_CONSECUTIVE_TIMEOUTS = 2  # then the remaining lines are failed without more calls
MAX_FULL_IMAGE_LINES = 50  # guard against a model that loops in whole-image mode
_GRACE_S = 5.0  # extra wall-clock on top of the provider's own timeout


@dataclass
class TranscribedLine:
    index: int
    text: str
    confidence: float
    is_math: bool
    bbox: BBox | None
    notes: str = ""


class _LineFailed(Exception):
    def __init__(self, code: str, reason: str, error: StepCheckError | None = None) -> None:
        super().__init__(reason)
        self.code = code
        self.reason = reason
        self.error = error


def _get_vision_provider() -> LLMProvider:
    from stepcheck.providers.registry import get_provider

    return get_provider("vision")


def _payload(result: LLMResult, schema: dict) -> Any:
    """The parsed JSON reply; providers fill `parsed`, otherwise parse the text the same way."""
    from stepcheck.providers.base import parse_json_reply

    return result.parsed if result.parsed is not None else parse_json_reply(result.text or "", schema)


def _as_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().lower() in {"true", "false"}:
        return value.strip().lower() == "true"
    return None


def _parse_check(text: str) -> tuple[bool | None, tuple[str, ...]]:
    """(does the math parser accept `text`?, its warnings). (None, ()) when the parser is not available."""
    try:
        from stepcheck.mathcore.parse import parse_step
    except ImportError:
        return None, ()
    try:
        parsed = parse_step(text)
    except Exception:  # parse_step must never raise; treat a crash as "could not parse"
        log.exception("parse_step raised on %r", text)
        return False, ()
    return parsed.kind != "unsupported", tuple(parsed.warnings)


async def _generate(
    provider: LLMProvider, *, prompt: str, system: str, image: bytes, schema: dict, timeout_s: float
) -> LLMResult:
    return await asyncio.wait_for(
        provider.generate(
            prompt,
            system=system,
            images=[image],
            json_schema=schema,
            temperature=0.0,
            timeout_s=timeout_s,
            think=False,
        ),
        timeout=timeout_s + _GRACE_S,
    )


def _build_line(
    index: int, bbox: BBox | None, latex: str, is_math: bool, uncertain: bool, *, full_image: bool = False
) -> TranscribedLine:
    cleaned = clean_transcription(latex)
    text = cleaned.text
    notes = list(cleaned.notes)
    if is_math and is_problem_label(text):
        is_math = False
        notes.append("problem label, not a step")
    elif is_math and text and not looks_like_math(text) and len(prose_words(text)) >= 2:
        is_math = False
        notes.append("looks like words, not math")
    elif not is_math and has_relation(text) and not prose_words(text):
        is_math = True  # e.g. "x=2 \text{ or } x=3": the model took the word "or" for prose
        notes.append("has a relation and no words: treated as math")
    if not text:
        is_math = False
    parse_ok, parse_warnings = _parse_check(text) if is_math and text else (None, ())
    confidence, reasons = line_confidence(
        ConfidenceSignals(
            text=text,
            is_math=is_math,
            uncertain=uncertain,
            parse_ok=parse_ok,
            parse_warnings=parse_warnings,
            drastic_cleanup=cleaned.drastic,
            full_image=full_image,
        )
    )
    notes.extend(reasons)
    return TranscribedLine(index=index, text=text, confidence=confidence, is_math=is_math, bbox=bbox,
                           notes="; ".join(notes))


async def _transcribe_crop(
    crop: LineCrop, provider: LLMProvider, *, system: str, prep: PrepMode, timeout_s: float
) -> TranscribedLine:
    image = prepare_line_image(crop.png, prep)
    last = _LineFailed("model_bad_output", "no attempt made")
    for attempt in range(1 + LINE_RETRIES):
        prompt = prompts.LINE_PROMPT + (prompts.LINE_RETRY_SUFFIX if attempt else "")
        try:
            result = await _generate(provider, prompt=prompt, system=system, image=image,
                                     schema=prompts.LINE_SCHEMA, timeout_s=timeout_s)
        except StepCheckError as exc:
            if exc.code == "model_unavailable":
                raise _LineFailed(exc.code, f"{exc.code}: {exc.message}", exc) from exc
            last = _LineFailed(exc.code, f"{exc.code}: {exc.message}", exc)
            continue
        except TimeoutError:
            last = _LineFailed("model_timeout", f"model_timeout: no reply within {timeout_s:.0f}s")
            continue
        payload = _payload(result, prompts.LINE_SCHEMA)
        latex = payload.get("latex") if isinstance(payload, dict) else None
        if not isinstance(latex, str):
            last = _LineFailed("model_bad_output", "model_bad_output: reply was not the expected JSON")
            continue
        is_math = _as_bool(payload.get("is_math"))
        uncertain = _as_bool(payload.get("uncertain"))
        line = _build_line(crop.index, crop.bbox, latex,
                           is_math=True if is_math is None else is_math,
                           uncertain=True if uncertain is None else uncertain)
        log.debug("line %d read %r conf=%.2f in %.2fs", crop.index, line.text, line.confidence, result.latency_s)
        return line
    raise last


def _failed_line(crop: LineCrop, reason: str) -> TranscribedLine:
    return TranscribedLine(index=crop.index, text="", confidence=0.0, is_math=False, bbox=crop.bbox,
                           notes=f"transcription failed: {reason}")


async def transcribe_lines(
    crops: list[LineCrop],
    provider: LLMProvider | None = None,
    *,
    system: str | None = None,
    prep: PrepMode = DEFAULT_PREP,
) -> list[TranscribedLine]:
    """Transcribe each line crop, one model request at a time, preserving partial results.

    Raises the provider's `model_unavailable` error only if the first model call hits it.
    `system` / `prep` exist for the dev-split experiments; the product uses the defaults.
    """
    settings = get_settings()
    system_prompt = system or prompts.LINE_SYSTEMS[prompts.DEFAULT_LINE_SYSTEM]
    lines: list[TranscribedLine] = []
    called = False
    abort_reason: str | None = None
    consecutive_timeouts = 0
    for crop in crops:
        if abort_reason:
            lines.append(_failed_line(crop, abort_reason))
            continue
        if crop.ink_ratio < MIN_INK_RATIO:
            lines.append(TranscribedLine(index=crop.index, text="", confidence=0.0, is_math=False, bbox=crop.bbox,
                                         notes=f"skipped: almost no ink (ink ratio {crop.ink_ratio:.4f})"))
            continue
        if provider is None:
            provider = _get_vision_provider()
        timeout_s = settings.llm_timeout_s if not called else min(settings.llm_timeout_s, LINE_TIMEOUT_CAP_S)
        try:
            line = await _transcribe_crop(crop, provider, system=system_prompt, prep=prep, timeout_s=timeout_s)
            consecutive_timeouts = 0
        except _LineFailed as failure:
            if failure.code == "model_unavailable":
                if not called and failure.error is not None:
                    raise failure.error from None
                abort_reason = failure.reason
            consecutive_timeouts = consecutive_timeouts + 1 if failure.code == "model_timeout" else 0
            if consecutive_timeouts >= MAX_CONSECUTIVE_TIMEOUTS:
                abort_reason = "skipped after repeated model timeouts"
            log.warning("line %d not transcribed: %s", crop.index, failure.reason)
            line = _failed_line(crop, failure.reason)
        called = True
        lines.append(line)
    _apply_page_check(lines)
    return lines


def _apply_page_check(lines: list[TranscribedLine]) -> None:
    """Lower confidence of math lines that use a letter no other line on the page uses."""
    math_lines = [ln for ln in lines if ln.is_math and ln.text]
    for line, foreign in zip(math_lines, page_foreign_letters([ln.text for ln in math_lines])):
        if foreign:
            line.confidence = round(line.confidence * FOREIGN_LETTER_FACTOR, 3)
            note = f"letter {', '.join(sorted(foreign))} appears in no other line"
            line.notes = f"{line.notes}; {note}" if line.notes else note


def _jpeg_bytes(img: LoadedImage) -> bytes:
    url = img.to_jpeg_data_url(quality=90)
    return base64.b64decode(url.split(",", 1)[1])


def _full_image_lines(payload: Any) -> list[dict] | None:
    entries = payload.get("lines") if isinstance(payload, dict) else payload
    if not isinstance(entries, list):
        return None
    return [e for e in entries if isinstance(e, dict) and isinstance(e.get("latex"), str)]


async def transcribe_full_image(img: LoadedImage, provider: LLMProvider | None = None, *,
                                timeout_s: float | None = None, retries: int = LINE_RETRIES) -> list[TranscribedLine]:
    """One call for the whole page; lines come back top to bottom without bboxes.

    Raises StepCheckError (model_unavailable / model_timeout / model_bad_output) when the call
    fails after `retries` retries, because there is no partial result to keep. `timeout_s` (default: the
    model timeout setting) bounds each attempt; the photo pipeline's second reading uses a shorter one.
    """
    settings = get_settings()
    provider = provider or _get_vision_provider()
    image = _jpeg_bytes(img)
    per_call = settings.llm_timeout_s if timeout_s is None else min(timeout_s, settings.llm_timeout_s)
    last: StepCheckError = StepCheckError("model_bad_output", "The model's answer could not be used.")
    for attempt in range(1 + max(0, retries)):
        prompt = prompts.FULL_PROMPT + (prompts.FULL_RETRY_SUFFIX if attempt else "")
        try:
            result = await _generate(provider, prompt=prompt, system=prompts.FULL_SYSTEM, image=image,
                                     schema=prompts.FULL_SCHEMA, timeout_s=per_call)
        except StepCheckError as exc:
            if exc.code == "model_unavailable":
                raise
            last = exc
            continue
        except TimeoutError:
            last = StepCheckError("model_timeout", "The model took too long to read the photo.",
                                  user_action="Try again, or type your steps instead.")
            continue
        entries = _full_image_lines(_payload(result, prompts.FULL_SCHEMA))
        if entries is None:
            last = StepCheckError("model_bad_output", "The model's answer could not be used.",
                                  user_action="Try again, or type your steps instead.")
            continue
        out: list[TranscribedLine] = []
        for entry in entries:
            is_math = _as_bool(entry.get("is_math"))
            # A multi-line entry ("a \\ b") is split: in this mode each written line is one step.
            for part in entry["latex"].replace("\\\\", "\n").split("\n"):
                line = _build_line(len(out), None, part, is_math=True if is_math is None else is_math,
                                   uncertain=False, full_image=True)
                if line.text:
                    out.append(line)
        if len(out) > MAX_FULL_IMAGE_LINES:
            log.warning("whole-image transcription returned %d lines; keeping %d", len(out), MAX_FULL_IMAGE_LINES)
            out = out[:MAX_FULL_IMAGE_LINES]
        _apply_page_check(out)
        return out
    raise last
