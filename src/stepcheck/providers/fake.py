"""Scripted LLM provider for tests and offline evals. Never touches the network."""

from __future__ import annotations

import asyncio
import inspect
import json
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any, Union

from stepcheck.providers.base import LLMProvider, LLMResult, ProviderError, ProviderHealth, parse_json_reply

# A scripted reply: text, a dict/list (JSON-dumped), an exception to raise, or a callable
# (prompt, images[, system]) -> str | dict | list (may be async).
Script = Union[str, dict, list, BaseException, type[BaseException], Callable[..., Any]]


@dataclass
class FakeCall:
    prompt: str
    system: str | None
    images: list[bytes]
    kwargs: dict[str, Any] = field(default_factory=dict)  # json_schema, temperature, timeout_s, think
    repair: bool = False  # True for the automatic JSON repair re-ask

    @property
    def n_images(self) -> int:
        return len(self.images)


class FakeProvider(LLMProvider):
    """Returns scripted responses in order and records every call.

    - `responses`: consumed one per generation; when exhausted, `default` is used (if given),
      otherwise an AssertionError tells the test it under-scripted.
    - JSON: when `json_schema` is passed the reply is parsed like OllamaProvider does and `parsed`
      is filled. Invalid JSON raises ProviderError("model_bad_output") immediately, unless
      `json_repair=True`, in which case the next scripted response is used as the repair reply.
    - `latency_s`: simulated generation time; if it exceeds the call's `timeout_s`, raises
      ProviderError("model_timeout") after `timeout_s`, like the real provider.
    """

    name = "fake"

    def __init__(
        self,
        responses: Iterable[Script] | None = None,
        *,
        default: Script | None = None,
        model: str = "fake-model",
        latency_s: float = 0.0,
        json_repair: bool = False,
        healthy: bool = True,
        health_detail: str = "",
    ) -> None:
        self.model = model
        self._responses: list[Script] = list(responses or [])
        self.default = default
        self.latency_s = latency_s
        self.json_repair = json_repair
        self.healthy = healthy
        self.health_detail = health_detail
        self.calls: list[FakeCall] = []

    def add(self, *responses: Script) -> None:
        """Append more scripted responses."""
        self._responses.extend(responses)

    @property
    def remaining(self) -> int:
        return len(self._responses)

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
        start = time.monotonic()
        imgs = list(images or [])
        kwargs = {"json_schema": json_schema, "temperature": temperature, "timeout_s": timeout_s, "think": think}
        self.calls.append(FakeCall(prompt, system, imgs, kwargs))
        text = await self._reply(prompt, imgs, system, timeout_s)
        parsed: dict | list | None = None
        if json_schema is not None:
            parsed = parse_json_reply(text, json_schema)
            if parsed is None and self.json_repair:
                self.calls.append(FakeCall(prompt, system, imgs, kwargs, repair=True))
                text = await self._reply(prompt, imgs, system, timeout_s)
                parsed = parse_json_reply(text, json_schema)
            if parsed is None:
                raise ProviderError(
                    "model_bad_output",
                    "The AI model's answer wasn't in the format StepCheck needs.",
                    user_action="Try again. If it keeps happening, type your steps instead.",
                    details={"reply_preview": text[:200]},
                )
        return LLMResult(
            text=text,
            model=self.model,
            provider=self.name,
            latency_s=time.monotonic() - start,
            prompt_tokens=len(prompt.split()),
            completion_tokens=len(text.split()),
            parsed=parsed,
        )

    async def _reply(self, prompt: str, images: list[bytes], system: str | None, timeout_s: float | None) -> str:
        if self.latency_s > 0:
            if timeout_s is not None and 0 < timeout_s < self.latency_s:
                await asyncio.sleep(timeout_s)
                raise ProviderError(
                    "model_timeout",
                    "The AI model took too long to answer.",
                    user_action="Try again in a moment.",
                    details={"timeout_s": timeout_s},
                )
            await asyncio.sleep(self.latency_s)
        if self._responses:
            item = self._responses.pop(0)
        elif self.default is not None:
            item = self.default
        else:
            raise AssertionError(f"FakeProvider ran out of scripted responses (call #{len(self.calls)})")
        if isinstance(item, BaseException) or (isinstance(item, type) and issubclass(item, BaseException)):
            raise item
        if callable(item):
            item = _call_script(item, prompt, images, system)
            if inspect.isawaitable(item):
                item = await item
        if isinstance(item, (dict, list)):
            return json.dumps(item)
        return str(item)

    async def health(self) -> ProviderHealth:
        return ProviderHealth(self.healthy, self.model, self.health_detail or ("ready" if self.healthy else "down"))


def _call_script(fn: Callable[..., Any], prompt: str, images: list[bytes], system: str | None) -> Any:
    """Call fn(prompt, images, system) or fn(prompt, images), whichever it accepts."""
    try:
        params = inspect.signature(fn).parameters.values()
        accepts_system = any(p.kind is p.VAR_POSITIONAL for p in params) or len(
            [p for p in params if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
        ) >= 3
    except (TypeError, ValueError):
        accepts_system = False
    return fn(prompt, images, system) if accepts_system else fn(prompt, images)
