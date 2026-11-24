"""Ollama `/api/chat` client (local, free). One generation in flight per Ollama host by default.

Timeouts: `timeout_s` caps each HTTP attempt *after* the request has left the queue, so time spent
waiting behind another generation is not counted. Waiting in the queue has its own cap
(STEPCHECK_LLM_QUEUE_TIMEOUT_S, default 600 s). Worst case per `generate` call is therefore bounded:
queue cap + (1 + llm_retries) attempts (+ 1 JSON repair attempt) x timeout_s + short backoffs.
"""

from __future__ import annotations

import asyncio
import base64
import logging
import os
import time
import weakref
from typing import Any

import httpx

from stepcheck.config import get_settings
from stepcheck.providers.base import (
    JSON_REPAIR_PROMPT,
    LLMProvider,
    LLMResult,
    ProviderError,
    ProviderHealth,
    parse_json_reply,
)

log = logging.getLogger(__name__)

DEFAULT_QUEUE_TIMEOUT_S = 600.0
HEALTH_TIMEOUT_S = 3.0

# loop -> {(host, limit): semaphore}. Keyed by loop because an asyncio.Semaphore must not be shared
# across event loops (pytest creates one loop per test; uvicorn uses one for the whole process).
_SEMAPHORES: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, dict[tuple[str, int], asyncio.Semaphore]] = (
    weakref.WeakKeyDictionary()
)


def concurrency_limit() -> int:
    """Max generations in flight per Ollama host (env STEPCHECK_LLM_CONCURRENCY, default 1)."""
    try:
        return max(1, int(os.environ.get("STEPCHECK_LLM_CONCURRENCY", "1")))
    except ValueError:
        return 1


def queue_timeout_s() -> float:
    """Max seconds a request may wait for its turn (env STEPCHECK_LLM_QUEUE_TIMEOUT_S)."""
    try:
        return max(0.1, float(os.environ.get("STEPCHECK_LLM_QUEUE_TIMEOUT_S", DEFAULT_QUEUE_TIMEOUT_S)))
    except ValueError:
        return DEFAULT_QUEUE_TIMEOUT_S


def host_semaphore(host: str) -> asyncio.Semaphore:
    """The process-wide (per event loop) FIFO semaphore guarding generations on `host`."""
    loop = asyncio.get_running_loop()
    per_loop = _SEMAPHORES.setdefault(loop, {})
    key = (host, concurrency_limit())
    sem = per_loop.get(key)
    if sem is None:
        sem = per_loop[key] = asyncio.Semaphore(key[1])
    return sem


def _normalize_model_name(name: str) -> str:
    name = name.strip()
    for prefix in ("registry.ollama.ai/library/", "registry.ollama.ai/"):
        if name.startswith(prefix):
            name = name[len(prefix):]
    if ":" not in name.rsplit("/", 1)[-1]:
        name += ":latest"
    return name


def model_matches(wanted: str, installed: str) -> bool:
    """Tag-aware match: `gemma4:12b` matches `gemma4:12b` and `gemma4:12b-q4_K_M`; no tag means `latest`."""
    w, i = _normalize_model_name(wanted), _normalize_model_name(installed)
    return i == w or i.startswith(w + "-")


class _Transient(Exception):
    """Internal: a failure worth retrying (5xx, connection reset)."""

    def __init__(self, detail: str) -> None:
        super().__init__(detail)
        self.detail = detail


def _unavailable_not_running() -> ProviderError:
    return ProviderError(
        "model_unavailable",
        "The AI model isn't running on this computer (Ollama isn't running).",
        user_action="Start it with `ollama serve`, then try again. You can also type your steps instead.",
    )


def _timeout_error(timeout_s: float) -> ProviderError:
    return ProviderError(
        "model_timeout",
        "The AI model took too long to answer.",
        user_action="Try again in a moment. A clearer, tighter photo of just your working is faster to read.",
        details={"timeout_s": timeout_s},
    )


class OllamaProvider(LLMProvider):
    name = "ollama"

    def __init__(
        self,
        model: str,
        host: str | None = None,
        *,
        timeout_s: float | None = None,
        retries: int | None = None,
        num_ctx: int = 8192,
        num_predict: int = 1024,
        think_extra_predict: int = 3072,
        keep_alive: str = "30m",
        connect_timeout_s: float = 5.0,
        backoff_s: float = 0.5,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.model = model
        self.host = (host or get_settings().ollama_host).rstrip("/")
        self._timeout_s = timeout_s
        self._retries = retries
        # One fixed context size for text AND image calls: a different num_ctx makes Ollama reload
        # the model (measured: ~3 s extra load on the next call), and other processes share it.
        self.num_ctx = num_ctx
        self.num_predict = num_predict
        self.think_extra_predict = think_extra_predict
        self.keep_alive = keep_alive
        self.connect_timeout_s = connect_timeout_s
        self.backoff_s = backoff_s
        self._transport = transport

    # -- settings resolved per call so env changes apply without rebuilding the provider --------
    def _default_timeout(self) -> float:
        return self._timeout_s if self._timeout_s is not None else get_settings().llm_timeout_s

    def _retry_count(self) -> int:
        return max(0, self._retries if self._retries is not None else get_settings().llm_retries)

    def _client(self, timeout_s: float) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            base_url=self.host,
            transport=self._transport,
            timeout=httpx.Timeout(timeout_s, connect=min(self.connect_timeout_s, timeout_s)),
        )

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
        timeout = timeout_s if timeout_s and timeout_s > 0 else self._default_timeout()
        messages: list[dict[str, Any]] = []
        if system:
            messages.append({"role": "system", "content": system})
        user: dict[str, Any] = {"role": "user", "content": prompt}
        if images:
            user["images"] = [base64.b64encode(img).decode("ascii") for img in images]
        messages.append(user)
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "think": think,
            "keep_alive": self.keep_alive,
            "options": {
                "temperature": temperature,
                "num_ctx": self.num_ctx,
                "num_predict": self.num_predict + (self.think_extra_predict if think else 0),
            },
        }
        if json_schema is not None:
            payload["format"] = json_schema if json_schema else "json"

        data, latency = await self._chat(payload, timeout)
        text = _content(data)
        prompt_tokens, completion_tokens = data.get("prompt_eval_count"), data.get("eval_count")
        parsed: dict | list | None = None
        if json_schema is not None:
            parsed = parse_json_reply(text, json_schema)
            if parsed is None:
                log.warning("ollama %s: reply was not valid JSON for the schema; asking once more", self.model)
                repair = dict(payload)
                repair["messages"] = [
                    *messages,
                    {"role": "assistant", "content": text},
                    {"role": "user", "content": JSON_REPAIR_PROMPT},
                ]
                data, extra = await self._chat(repair, timeout)
                latency += extra
                text = _content(data)
                prompt_tokens = _add(prompt_tokens, data.get("prompt_eval_count"))
                completion_tokens = _add(completion_tokens, data.get("eval_count"))
                parsed = parse_json_reply(text, json_schema)
                if parsed is None:
                    raise ProviderError(
                        "model_bad_output",
                        "The AI model's answer wasn't in the format StepCheck needs.",
                        user_action="Try again. If it keeps happening, type your steps instead.",
                        details={"reply_preview": text[:200], "done_reason": data.get("done_reason")},
                    )
        return LLMResult(
            text=text,
            model=self.model,
            provider=self.name,
            latency_s=latency,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            parsed=parsed,
        )

    async def _chat(self, payload: dict[str, Any], timeout_s: float) -> tuple[dict[str, Any], float]:
        """POST /api/chat with transient-failure retries. Returns (response json, generation seconds)."""
        attempts = 1 + self._retry_count()
        last = ""
        for attempt in range(attempts):
            try:
                return await self._post_once("/api/chat", payload, timeout_s)
            except _Transient as exc:
                last = exc.detail
                log.warning("ollama transient failure (attempt %d/%d): %s", attempt + 1, attempts, exc.detail)
                if attempt + 1 < attempts:
                    await asyncio.sleep(self.backoff_s * (2**attempt))
        raise ProviderError(
            "model_unavailable",
            "The AI model ran into a problem and couldn't answer.",
            user_action="Wait a moment and try again. If it keeps failing, restart Ollama.",
            details={"last_error": last[:300]},
        )

    async def _post_once(self, path: str, payload: dict[str, Any], timeout_s: float) -> tuple[dict[str, Any], float]:
        sem = host_semaphore(self.host)
        queued = time.monotonic()
        try:
            async with asyncio.timeout(queue_timeout_s()):
                await sem.acquire()
        except TimeoutError:
            raise ProviderError(
                "model_timeout",
                "The AI model is busy with other work right now.",
                user_action="Try again in a minute.",
            ) from None
        try:
            start = time.monotonic()
            if start - queued > 0.05:
                log.debug("ollama: waited %.2fs in queue", start - queued)
            try:
                async with asyncio.timeout(timeout_s):
                    async with self._client(timeout_s) as client:
                        resp = await client.post(path, json=payload)
            except TimeoutError:
                raise _timeout_error(timeout_s) from None
            except httpx.ConnectTimeout:
                raise _unavailable_not_running() from None
            except httpx.TimeoutException:
                raise _timeout_error(timeout_s) from None
            except httpx.ConnectError:
                raise _unavailable_not_running() from None
            except (httpx.RemoteProtocolError, httpx.ReadError, httpx.WriteError) as exc:
                raise _Transient(f"connection problem: {type(exc).__name__}") from None
            except httpx.HTTPError as exc:
                raise ProviderError(
                    "model_unavailable",
                    "StepCheck couldn't talk to the AI model.",
                    user_action="Check that Ollama is running (`ollama serve`), then try again.",
                    details={"error": type(exc).__name__},
                ) from None
            latency = time.monotonic() - start
        finally:
            sem.release()
        return self._handle_response(resp), latency

    def _handle_response(self, resp: httpx.Response) -> dict[str, Any]:
        detail = _error_text(resp)
        if resp.status_code == 404:
            raise ProviderError(
                "model_unavailable",
                f"The AI model `{self.model}` isn't installed.",
                user_action=f"Download it with `ollama pull {self.model}`, then try again.",
                details={"status": 404, "error": detail},
            )
        if resp.status_code in (401, 403):
            raise ProviderError(
                "model_unavailable",
                f"The AI model `{self.model}` needs an online account, which StepCheck doesn't use.",
                user_action="Use the local model instead (STEPCHECK_VISION_MODEL / STEPCHECK_TEXT_MODEL=gemma4:12b).",
                details={"status": resp.status_code, "error": detail},
            )
        if resp.status_code >= 500:
            raise _Transient(f"HTTP {resp.status_code}: {detail}")
        if resp.status_code >= 400:
            raise ProviderError(
                "model_bad_output",
                "The AI model couldn't process this request.",
                recoverable=False,
                user_action="Try a different photo, or type your steps instead.",
                details={"status": resp.status_code, "error": detail},
            )
        try:
            data = resp.json()
        except ValueError:
            raise _Transient("response was not JSON") from None
        if not isinstance(data, dict):
            raise _Transient("response JSON was not an object")
        if data.get("error"):
            raise _Transient(f"error in body: {str(data['error'])[:200]}")
        return data

    async def health(self) -> ProviderHealth:
        try:
            async with self._client(HEALTH_TIMEOUT_S) as client:
                resp = await client.get("/api/tags")
            resp.raise_for_status()
            names = [m.get("name") or m.get("model") or "" for m in resp.json().get("models", [])]
        except (httpx.ConnectError, httpx.ConnectTimeout):
            return ProviderHealth(False, self.model, "Ollama isn't running: start it with `ollama serve`.")
        except Exception as exc:  # health must never raise
            return ProviderHealth(False, self.model, f"Ollama didn't answer the health check ({type(exc).__name__}).")
        if any(model_matches(self.model, n) for n in names):
            return ProviderHealth(True, self.model, "ready")
        return ProviderHealth(False, self.model, f"Model not installed: run `ollama pull {self.model}`.")

    async def warmup(self, timeout_s: float | None = None) -> float:
        """Load the model into memory without generating. Returns seconds taken; raises ProviderError."""
        payload = {"model": self.model, "messages": [], "stream": False, "keep_alive": self.keep_alive}
        _, latency = await self._post_once("/api/chat", payload, timeout_s or self._default_timeout())
        return latency


def _content(data: dict[str, Any]) -> str:
    message = data.get("message") or {}
    return str(message.get("content") or "")


def _add(a: int | None, b: int | None) -> int | None:
    return None if a is None and b is None else (a or 0) + (b or 0)


def _error_text(resp: httpx.Response) -> str:
    if resp.status_code < 400:
        return ""
    try:
        body = resp.json()
        return str(body.get("error", ""))[:300] if isinstance(body, dict) else ""
    except ValueError:
        return resp.text[:300]
