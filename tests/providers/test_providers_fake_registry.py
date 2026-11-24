"""FakeProvider behaviours and registry caching/overrides."""

from __future__ import annotations

import asyncio

import pytest

from stepcheck.providers import (
    FakeProvider,
    LLMProvider,
    OllamaProvider,
    ProviderError,
    get_provider,
    set_provider_override,
)

SCHEMA = {"type": "object", "required": ["text"]}


async def test_fake_scripted_sequence_and_recording() -> None:
    fake = FakeProvider(["first", {"text": "x=2"}, [1, 2]])
    r1 = await fake.generate("p1", system="sys", temperature=0.3)
    r2 = await fake.generate("p2", images=[b"a", b"b"], json_schema=SCHEMA, timeout_s=9)
    r3 = await fake.generate("p3", json_schema={})
    assert r1.text == "first" and r1.parsed is None and r1.provider == "fake"
    assert r2.parsed == {"text": "x=2"} and r2.text == '{"text": "x=2"}'
    assert r3.parsed == [1, 2]
    assert [c.prompt for c in fake.calls] == ["p1", "p2", "p3"]
    assert fake.calls[0].system == "sys" and fake.calls[0].kwargs["temperature"] == 0.3
    assert fake.calls[1].n_images == 2 and fake.calls[1].images == [b"a", b"b"]
    assert fake.calls[1].kwargs == {"json_schema": SCHEMA, "temperature": 0.0, "timeout_s": 9, "think": False}
    assert fake.remaining == 0


@pytest.mark.parametrize(
    "exc",
    [ProviderError("model_unavailable", "down"), ProviderError("model_timeout", "slow"), TimeoutError],
)
async def test_fake_raises_scripted_exceptions(exc: BaseException | type[BaseException]) -> None:
    fake = FakeProvider([exc])
    with pytest.raises(exc if isinstance(exc, type) else type(exc)):
        await fake.generate("p")
    assert len(fake.calls) == 1


async def test_fake_callables_two_and_three_args_and_async() -> None:
    async def async_reply(prompt: str, images: list[bytes]) -> dict:
        return {"text": prompt.upper()}

    fake = FakeProvider(
        [
            lambda prompt, images: f"{prompt}:{len(images)}",
            lambda prompt, images, system: f"{system}|{prompt}",
            async_reply,
        ]
    )
    assert (await fake.generate("a", images=[b"1"])).text == "a:1"
    assert (await fake.generate("b", system="S")).text == "S|b"
    assert (await fake.generate("c", json_schema=SCHEMA)).parsed == {"text": "C"}


async def test_fake_default_and_exhaustion() -> None:
    fake = FakeProvider(["one"], default="again")
    assert [(await fake.generate("x")).text for _ in range(3)] == ["one", "again", "again"]
    with pytest.raises(AssertionError, match="ran out"):
        await FakeProvider().generate("x")


async def test_fake_bad_json_raises_without_repair() -> None:
    fake = FakeProvider(["nope", '{"text": "ok"}'])
    with pytest.raises(ProviderError) as ei:
        await fake.generate("p", json_schema=SCHEMA)
    assert ei.value.code == "model_bad_output"
    assert fake.remaining == 1


async def test_fake_json_repair_consumes_next_reply() -> None:
    fake = FakeProvider(["nope", '{"text": "ok"}'], json_repair=True)
    result = await fake.generate("p", json_schema=SCHEMA)
    assert result.parsed == {"text": "ok"}
    assert [c.repair for c in fake.calls] == [False, True]
    fake.add("bad", "still bad")
    with pytest.raises(ProviderError):
        await fake.generate("p", json_schema=SCHEMA)


async def test_fake_latency_and_timeout() -> None:
    fake = FakeProvider(default="ok", latency_s=0.05)
    result = await fake.generate("p")
    assert result.latency_s >= 0.04
    with pytest.raises(ProviderError) as ei:
        await fake.generate("p", timeout_s=0.01)
    assert ei.value.code == "model_timeout"


async def test_fake_health() -> None:
    assert (await FakeProvider().health()).available is True
    down = await FakeProvider(healthy=False, health_detail="Ollama isn't running").health()
    assert down.available is False and down.detail == "Ollama isn't running"


def test_registry_builds_ollama_from_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STEPCHECK_VISION_MODEL", "gemma4:12b")
    monkeypatch.setenv("STEPCHECK_TEXT_MODEL", "gemma4:31b-cloud")
    monkeypatch.setenv("OLLAMA_HOST", "127.0.0.1:11999")
    vision, text = get_provider("vision"), get_provider("text")
    assert isinstance(vision, OllamaProvider) and isinstance(text, OllamaProvider)
    assert (vision.model, text.model) == ("gemma4:12b", "gemma4:31b-cloud")
    assert vision.host == "http://127.0.0.1:11999"
    assert get_provider("vision") is vision  # cached


def test_registry_rebuilds_on_env_change(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STEPCHECK_TEXT_MODEL", "gemma4:12b")
    first = get_provider("text")
    monkeypatch.setenv("STEPCHECK_TEXT_MODEL", "gemma4:31b-cloud")
    second = get_provider("text")
    assert second is not first and second.model == "gemma4:31b-cloud"
    monkeypatch.setenv("OLLAMA_HOST", "http://other.test:1")
    assert get_provider("text") is not second
    monkeypatch.setenv("OLLAMA_HOST", "http://localhost:11434")
    monkeypatch.setenv("STEPCHECK_TEXT_MODEL", "gemma4:12b")
    assert get_provider("text") is first


def test_registry_same_model_different_roles_are_separate(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STEPCHECK_VISION_MODEL", "gemma4:12b")
    monkeypatch.setenv("STEPCHECK_TEXT_MODEL", "gemma4:12b")
    assert get_provider("vision") is not get_provider("text")


def test_registry_override_and_clear() -> None:
    fake = FakeProvider()
    set_provider_override("vision", fake)
    assert get_provider("vision") is fake
    assert isinstance(get_provider("text"), OllamaProvider)
    set_provider_override("vision", None)
    assert isinstance(get_provider("vision"), OllamaProvider)
    set_provider_override("vision", None)  # removing twice is fine


def test_registry_rejects_unknown_role() -> None:
    with pytest.raises(ValueError):
        get_provider("audio")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        set_provider_override("audio", FakeProvider())  # type: ignore[arg-type]


async def test_fake_is_an_llm_provider_and_concurrency_safe() -> None:
    fake = FakeProvider(default="ok", latency_s=0.01)
    assert isinstance(fake, LLMProvider)
    results = await asyncio.gather(*(fake.generate(str(i)) for i in range(5)))
    assert len(results) == 5 and len(fake.calls) == 5
