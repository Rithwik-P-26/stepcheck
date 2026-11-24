"""OllamaProvider against httpx.MockTransport (no live model)."""

from __future__ import annotations

import asyncio
import base64
import json
from collections.abc import Callable
from typing import Any

import httpx
import pytest

from stepcheck.providers import OllamaProvider, ProviderError, model_matches, parse_json_reply
from stepcheck.providers.base import JSON_REPAIR_PROMPT

HOST = "http://ollama.test:11434"
SCHEMA = {
    "type": "object",
    "properties": {"text": {"type": "string"}, "confidence": {"type": "number"}},
    "required": ["text", "confidence"],
}


def chat_reply(content: str, **extra: Any) -> httpx.Response:
    body = {
        "model": "gemma4:12b",
        "message": {"role": "assistant", "content": content},
        "done": True,
        "done_reason": "stop",
        "prompt_eval_count": 11,
        "eval_count": 5,
        **extra,
    }
    return httpx.Response(200, json=body)


class Recorder:
    """MockTransport handler that replays a script of responses/exceptions and records requests."""

    def __init__(self, *script: httpx.Response | Exception | Callable[[httpx.Request], Any]) -> None:
        self.script = list(script)
        self.requests: list[httpx.Request] = []

    @property
    def bodies(self) -> list[dict[str, Any]]:
        return [json.loads(r.content) for r in self.requests]

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        item = self.script.pop(0) if len(self.script) > 1 else self.script[0]
        if isinstance(item, Exception):
            raise item
        if callable(item):
            item = item(request)
            if asyncio.iscoroutine(item):
                item = await item
        return item


def make(handler: Recorder, **kw: Any) -> OllamaProvider:
    kw.setdefault("timeout_s", 5.0)
    kw.setdefault("retries", 1)
    kw.setdefault("backoff_s", 0.0)
    return OllamaProvider("gemma4:12b", HOST, transport=httpx.MockTransport(handler), **kw)


async def test_success_payload_and_result() -> None:
    rec = Recorder(chat_reply("x = 2"))
    result = await make(rec).generate("Solve", system="Be brief", temperature=0.2)
    assert result.text == "x = 2"
    assert (result.model, result.provider) == ("gemma4:12b", "ollama")
    assert (result.prompt_tokens, result.completion_tokens) == (11, 5)
    assert result.parsed is None and result.latency_s >= 0
    req = rec.requests[0]
    assert req.method == "POST" and str(req.url) == f"{HOST}/api/chat"
    body = rec.bodies[0]
    assert body["stream"] is False and body["think"] is False and body["keep_alive"] == "30m"
    assert body["messages"] == [{"role": "system", "content": "Be brief"}, {"role": "user", "content": "Solve"}]
    assert body["options"] == {"temperature": 0.2, "num_ctx": 8192, "num_predict": 1024}
    assert "format" not in body


async def test_images_are_base64_and_context_is_stable() -> None:
    rec = Recorder(chat_reply("2x+3=7"))
    imgs = [b"\x89PNG fake one", b"second"]
    await make(rec).generate("Read this", images=imgs)
    body = rec.bodies[0]
    user = body["messages"][-1]
    assert user["images"] == [base64.b64encode(i).decode() for i in imgs]
    assert body["options"]["num_ctx"] == 8192  # same as text calls: no model reload


async def test_think_true_is_forwarded_with_bigger_budget() -> None:
    rec = Recorder(chat_reply("ok"))
    await make(rec).generate("hi", think=True)
    assert rec.bodies[0]["think"] is True
    assert rec.bodies[0]["options"]["num_predict"] == 1024 + 3072


async def test_json_schema_path_fills_parsed() -> None:
    rec = Recorder(chat_reply('{"text": "x=2", "confidence": 0.9}'))
    result = await make(rec).generate("Read", json_schema=SCHEMA)
    assert result.parsed == {"text": "x=2", "confidence": 0.9}
    assert rec.bodies[0]["format"] == SCHEMA
    assert len(rec.requests) == 1


async def test_empty_schema_means_plain_json_mode() -> None:
    rec = Recorder(chat_reply("[1, 2]"))
    result = await make(rec).generate("List", json_schema={})
    assert rec.bodies[0]["format"] == "json"
    assert result.parsed == [1, 2]


async def test_json_repair_retry_succeeds() -> None:
    rec = Recorder(chat_reply("Sure! The line says x=2"), chat_reply('{"text": "x=2", "confidence": 0.8}'))
    result = await make(rec).generate("Read", json_schema=SCHEMA)
    assert result.parsed == {"text": "x=2", "confidence": 0.8}
    assert len(rec.requests) == 2
    repair_msgs = rec.bodies[1]["messages"]
    assert repair_msgs[-2] == {"role": "assistant", "content": "Sure! The line says x=2"}
    assert repair_msgs[-1] == {"role": "user", "content": JSON_REPAIR_PROMPT}
    assert result.completion_tokens == 10  # both attempts counted


async def test_json_bad_output_after_one_repair() -> None:
    rec = Recorder(chat_reply("not json"), chat_reply('{"text": "missing confidence"}'))
    with pytest.raises(ProviderError) as ei:
        await make(rec).generate("Read", json_schema=SCHEMA)
    assert ei.value.code == "model_bad_output"
    assert len(rec.requests) == 2  # exactly one repair, no more


async def test_404_model_not_found() -> None:
    rec = Recorder(httpx.Response(404, json={"error": "model 'gemma4:12b' not found"}))
    with pytest.raises(ProviderError) as ei:
        await make(rec).generate("hi")
    err = ei.value
    assert err.code == "model_unavailable"
    assert "ollama pull gemma4:12b" in err.user_action
    assert len(rec.requests) == 1  # not retried


async def test_connection_refused_mock() -> None:
    rec = Recorder(httpx.ConnectError("[Errno 61] Connection refused"))
    with pytest.raises(ProviderError) as ei:
        await make(rec).generate("hi")
    assert ei.value.code == "model_unavailable"
    assert "ollama serve" in ei.value.user_action
    assert len(rec.requests) == 1


async def test_connection_refused_real_socket() -> None:
    provider = OllamaProvider("gemma4:12b", "http://127.0.0.1:9", timeout_s=3.0, retries=0)
    with pytest.raises(ProviderError) as ei:
        await provider.generate("hi")
    assert ei.value.code == "model_unavailable"


async def test_timeout_is_model_timeout_and_bounded() -> None:
    async def slow(_: httpx.Request) -> httpx.Response:
        await asyncio.sleep(5)
        return chat_reply("late")

    rec = Recorder(slow)
    loop = asyncio.get_running_loop()
    start = loop.time()
    with pytest.raises(ProviderError) as ei:
        await make(rec).generate("hi", timeout_s=0.2)
    assert ei.value.code == "model_timeout"
    assert loop.time() - start < 1.0
    assert len(rec.requests) == 1  # timeouts are not retried


async def test_httpx_read_timeout_maps_to_model_timeout() -> None:
    rec = Recorder(httpx.ReadTimeout("timed out"))
    with pytest.raises(ProviderError) as ei:
        await make(rec).generate("hi")
    assert ei.value.code == "model_timeout"


@pytest.mark.parametrize(
    "first",
    [httpx.Response(503, json={"error": "server busy"}), httpx.ReadError("connection reset by peer")],
    ids=["http-503", "conn-reset"],
)
async def test_transient_failure_retried_then_ok(first: Any) -> None:
    rec = Recorder(first, chat_reply("fine"))
    result = await make(rec, retries=1).generate("hi")
    assert result.text == "fine"
    assert len(rec.requests) == 2


async def test_transient_failure_exhausts_retries() -> None:
    rec = Recorder(httpx.Response(500, json={"error": "llama runner process has terminated"}))
    with pytest.raises(ProviderError) as ei:
        await make(rec, retries=2).generate("hi")
    assert ei.value.code == "model_unavailable"
    assert len(rec.requests) == 3


async def test_retries_default_from_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STEPCHECK_LLM_RETRIES", "0")
    rec = Recorder(httpx.Response(502, text="bad gateway"))
    provider = OllamaProvider("gemma4:12b", HOST, transport=httpx.MockTransport(rec), backoff_s=0.0)
    with pytest.raises(ProviderError):
        await provider.generate("hi")
    assert len(rec.requests) == 1


async def test_other_4xx_is_bad_output_not_retried() -> None:
    rec = Recorder(httpx.Response(400, json={"error": "invalid image"}))
    with pytest.raises(ProviderError) as ei:
        await make(rec).generate("hi", images=[b"x"])
    assert ei.value.code == "model_bad_output"
    assert len(rec.requests) == 1


async def test_401_cloud_model_needs_account() -> None:
    rec = Recorder(httpx.Response(401, json={"error": "unauthorized"}))
    with pytest.raises(ProviderError) as ei:
        await make(rec).generate("hi")
    assert ei.value.code == "model_unavailable"


@pytest.mark.parametrize(
    "item",
    [
        httpx.ConnectError("refused"),
        httpx.Response(404, json={"error": "model not found"}),
        httpx.Response(500, json={"error": "boom"}),
        httpx.Response(400, json={"error": "bad"}),
        httpx.ReadTimeout("t"),
    ],
)
async def test_error_messages_are_student_safe(item: Any) -> None:
    with pytest.raises(ProviderError) as ei:
        await make(Recorder(item), retries=0).generate("hi")
    err = ei.value
    for text in (err.message, err.user_action):
        assert text and "Traceback" not in text and "http://" not in text and "ollama.test" not in text
    assert err.to_app_error().code == err.code


async def test_semaphore_serialises_generations() -> None:
    active = 0
    peak = 0

    async def tracked(_: httpx.Request) -> httpx.Response:
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.05)
        active -= 1
        return chat_reply("ok")

    provider = make(Recorder(tracked))
    other = make(Recorder(tracked))  # different instance, same host -> same semaphore
    results = await asyncio.gather(*(p.generate(f"q{i}") for i, p in enumerate([provider, other, provider])))
    assert [r.text for r in results] == ["ok"] * 3
    assert peak == 1


async def test_concurrency_limit_is_configurable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STEPCHECK_LLM_CONCURRENCY", "2")
    active = 0
    peak = 0

    async def tracked(_: httpx.Request) -> httpx.Response:
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.05)
        active -= 1
        return chat_reply("ok")

    provider = make(Recorder(tracked))
    await asyncio.gather(*(provider.generate("q") for _ in range(4)))
    assert peak == 2


async def test_queue_order_is_fifo() -> None:
    order: list[str] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        order.append(json.loads(request.content)["messages"][-1]["content"])
        await asyncio.sleep(0.01)
        return chat_reply("ok")

    provider = make(Recorder(handler))
    tasks = []
    for i in range(5):
        tasks.append(asyncio.create_task(provider.generate(f"q{i}")))
        await asyncio.sleep(0)  # make sure each task reaches the queue in order
    await asyncio.gather(*tasks)
    assert order == [f"q{i}" for i in range(5)]


async def test_timeout_excludes_queue_wait() -> None:
    async def slowish(_: httpx.Request) -> httpx.Response:
        await asyncio.sleep(0.15)
        return chat_reply("ok")

    provider = make(Recorder(slowish))
    # Second call waits ~0.15 s in the queue, then generates for 0.15 s: total 0.3 s > timeout 0.25 s.
    results = await asyncio.gather(provider.generate("a", timeout_s=0.25), provider.generate("b", timeout_s=0.25))
    assert [r.text for r in results] == ["ok", "ok"]


async def test_queue_wait_is_capped(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STEPCHECK_LLM_QUEUE_TIMEOUT_S", "0.1")

    async def slow(_: httpx.Request) -> httpx.Response:
        await asyncio.sleep(0.4)
        return chat_reply("ok")

    provider = make(Recorder(slow))
    first, second = await asyncio.gather(provider.generate("a"), provider.generate("b"), return_exceptions=True)
    assert getattr(first, "text", None) == "ok"
    assert isinstance(second, ProviderError) and second.code == "model_timeout"


async def test_semaphore_released_after_errors() -> None:
    rec = Recorder(httpx.ConnectError("refused"), chat_reply("ok"))
    provider = make(rec, retries=0)
    with pytest.raises(ProviderError):
        await provider.generate("a")
    assert (await asyncio.wait_for(provider.generate("b"), 2)).text == "ok"


def tags_handler(*names: str) -> Recorder:
    return Recorder(httpx.Response(200, json={"models": [{"name": n, "model": n} for n in names]}))


@pytest.mark.parametrize(
    ("wanted", "installed", "ok"),
    [
        ("gemma4:12b", ["gemma4:12b"], True),
        ("gemma4:12b", ["gemma4:12b-q4_K_M"], True),
        ("gemma4:12b", ["gemma4:31b-cloud", "llama3:8b"], False),
        ("gemma4:12b", ["gemma4:120b"], False),
        ("gemma4", ["gemma4:latest"], True),
        ("gemma4:latest", ["gemma4"], True),
        ("gemma4:31b-cloud", ["gemma4:12b", "gemma4:31b-cloud"], True),
        ("gemma4:12b", [], False),
    ],
)
async def test_health_tag_matching(wanted: str, installed: list[str], ok: bool) -> None:
    rec = tags_handler(*installed)
    provider = OllamaProvider(wanted, HOST, transport=httpx.MockTransport(rec))
    health = await provider.health()
    assert health.available is ok and health.model == wanted
    assert str(rec.requests[0].url) == f"{HOST}/api/tags"
    if not ok:
        assert f"ollama pull {wanted}" in health.detail


@pytest.mark.parametrize(
    "item",
    [httpx.ConnectError("refused"), httpx.ReadTimeout("t"), httpx.Response(500, text="x"), httpx.Response(200, text="<html>")],
)
async def test_health_never_raises(item: Any) -> None:
    provider = OllamaProvider("gemma4:12b", HOST, transport=httpx.MockTransport(Recorder(item)))
    health = await provider.health()
    assert health.available is False and health.detail


async def test_health_real_refused_socket() -> None:
    health = await OllamaProvider("gemma4:12b", "http://127.0.0.1:9").health()
    assert health.available is False and "ollama serve" in health.detail


async def test_warmup_loads_without_prompt() -> None:
    rec = Recorder(httpx.Response(200, json={"model": "gemma4:12b", "done": True, "done_reason": "load"}))
    seconds = await make(rec).warmup()
    assert seconds >= 0
    assert rec.bodies[0]["messages"] == [] and rec.bodies[0]["keep_alive"] == "30m"


def test_model_matches_ignores_registry_prefix() -> None:
    assert model_matches("gemma4:12b", "registry.ollama.ai/library/gemma4:12b")


@pytest.mark.parametrize(
    ("text", "schema", "expected"),
    [
        ('{"a": 1}', None, {"a": 1}),
        ('```json\n{"a": 1}\n```', None, {"a": 1}),
        ('Here you go: {"a": 1} hope it helps', None, {"a": 1}),
        ("[1,2]", {"type": "object"}, None),
        ('{"a": 1}', {"type": "array"}, None),
        ('{"a": 1}', {"type": "object", "required": ["a", "b"]}, None),
        ("42", None, None),
        ("", None, None),
        ("no json here", None, None),
    ],
)
def test_parse_json_reply(text: str, schema: dict | None, expected: Any) -> None:
    assert parse_json_reply(text, schema) == expected
