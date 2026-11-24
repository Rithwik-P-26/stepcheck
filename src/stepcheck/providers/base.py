"""LLM provider interface shared by the real Ollama client and the scripted FakeProvider."""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Literal

from stepcheck.errors import StepCheckError

ProviderErrorCode = Literal["model_unavailable", "model_timeout", "model_bad_output"]

JSON_REPAIR_PROMPT = (
    "Your previous reply was not valid JSON in the required format. "
    "Reply again with ONLY the JSON value that matches the schema: no explanation, no code fences."
)


class ProviderError(StepCheckError):
    """An expected LLM failure. `message`/`user_action` are safe to show to a student."""

    def __init__(
        self,
        code: ProviderErrorCode,
        message: str,
        *,
        recoverable: bool = True,
        user_action: str = "",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(code, message, recoverable=recoverable, user_action=user_action, details=details)


@dataclass
class LLMResult:
    text: str
    model: str
    provider: str
    latency_s: float
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    parsed: dict | list | None = None  # filled when JSON output was requested and valid


@dataclass
class ProviderHealth:
    available: bool
    model: str
    detail: str = ""


class LLMProvider(ABC):
    name: str
    model: str

    @abstractmethod
    async def generate(
        self,
        prompt: str,
        *,
        system: str | None = None,
        images: list[bytes] | None = None,
        json_schema: dict | None = None,
        temperature: float = 0.0,
        timeout_s: float | None = None,
        think: bool = False,
    ) -> LLMResult:
        """Run one generation. Raises ProviderError for every expected failure."""

    @abstractmethod
    async def health(self) -> ProviderHealth:
        """Cheap availability probe. Never raises."""


_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL | re.IGNORECASE)
# Keep the escapes JSON really needs (\\ \" \/ \uXXXX); every other backslash is treated as LaTeX.
_JSON_ESCAPE_RE = re.compile(r'\\(\\|"|/|u[0-9a-fA-F]{4})|\\')


def repair_latex_escapes(text: str) -> str:
    """Double every backslash that is not a deliberate JSON escape.

    Models write LaTeX such as `\\times`, `\\frac`, `\\neq`, `\\right` inside JSON strings with a single
    backslash. A strict JSON parser then silently turns `\\t`, `\\f`, `\\n`, `\\r`, `\\b` into control
    characters ("\\times" -> TAB + "imes") or rejects `\\s`, `\\l`, ... as invalid. Our JSON strings
    only ever carry math and short prose, never intended newlines or tabs, so reading a lone backslash
    as a literal backslash is the right call. Already-correct `\\\\frac` is left untouched.
    """
    return _JSON_ESCAPE_RE.sub(lambda m: m.group(0) if m.group(1) else "\\\\", text)


def parse_json_reply(text: str, schema: dict | None) -> dict | list | None:
    """Parse a model reply as JSON and check it against the top level of `schema`.

    Returns the parsed value, or None when the reply is not usable. Tolerates a ```json fence and
    leading/trailing prose around a single JSON object/array. Only the top-level type and the
    top-level `required` keys are checked (enough to catch a model that ignored the format).
    """
    candidate = text.strip()
    fence = _FENCE_RE.match(candidate)
    if fence:
        candidate = fence.group(1)
    candidate = repair_latex_escapes(candidate)
    value: Any
    try:
        value = json.loads(candidate)
    except (json.JSONDecodeError, ValueError):
        value = _extract_json(candidate)
        if value is None:
            return None
    if not isinstance(value, (dict, list)):
        return None
    if schema:
        expected = schema.get("type")
        if expected == "object" and not isinstance(value, dict):
            return None
        if expected == "array" and not isinstance(value, list):
            return None
        if isinstance(value, dict):
            required = schema.get("required") or []
            if any(key not in value for key in required):
                return None
    return value


def _extract_json(text: str) -> Any:
    """Return the first decodable JSON object/array embedded in `text`, else None."""
    decoder = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch in "{[":
            try:
                value, _ = decoder.raw_decode(text[i:])
            except (json.JSONDecodeError, ValueError):
                continue
            return value
    return None
