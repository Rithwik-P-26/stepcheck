"""Opt-in smoke test against the real local model: `STEPCHECK_LIVE=1 uv run pytest tests/providers -m live -s`.

Exactly two generations (one text, one vision). Prints latency and whether thinking tokens came back.
"""

from __future__ import annotations

import io
import json
import os
import time

import httpx
import pytest

from stepcheck.config import get_settings
from stepcheck.providers import OllamaProvider

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(os.environ.get("STEPCHECK_LIVE") != "1", reason="live model test; set STEPCHECK_LIVE=1"),
]

LIVE_TIMEOUT_S = 300.0


class RecordingTransport(httpx.AsyncHTTPTransport):
    """Real transport that keeps the raw /api/chat JSON bodies so the test can inspect `thinking`."""

    def __init__(self) -> None:
        super().__init__()
        self.bodies: list[dict] = []

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        response = await super().handle_async_request(request)
        if request.url.path == "/api/chat":
            await response.aread()
            self.bodies.append(json.loads(response.content))
        return response


def equation_png(text: str = "2x+3=7") -> bytes:
    from PIL import Image, ImageDraw, ImageFont

    img = Image.new("RGB", (200, 80), "white")
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.load_default(size=40)
    except TypeError:
        font = ImageFont.load_default()
    draw.text((20, 15), text, fill="black", font=font)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _thinking(body: dict) -> str:
    return str((body.get("message") or {}).get("thinking") or "")


async def test_live_text_and_vision_smoke() -> None:
    settings = get_settings()
    transport = RecordingTransport()
    provider = OllamaProvider(settings.vision_model, settings.ollama_host, transport=transport, retries=0)

    health = await provider.health()
    assert health.available, health.detail
    async with httpx.AsyncClient(base_url=settings.ollama_host, timeout=3) as client:
        loaded = [m.get("name") for m in (await client.get("/api/ps")).json().get("models", [])]
    was_loaded = any(provider.model == n for n in loaded)

    t0 = time.monotonic()
    text = await provider.generate(
        "What is 2+3? Reply as JSON.",
        json_schema={"type": "object", "properties": {"answer": {"type": "integer"}}, "required": ["answer"]},
        timeout_s=LIVE_TIMEOUT_S,
    )
    t_text = time.monotonic() - t0

    t1 = time.monotonic()
    vision = await provider.generate(
        "Transcribe the math in this image exactly, as plain text. Reply as JSON.",
        images=[equation_png()],
        json_schema={"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
        timeout_s=LIVE_TIMEOUT_S,
    )
    t_vision = time.monotonic() - t1

    raw_text, raw_vision = transport.bodies[0], transport.bodies[-1]
    print(
        "\nLIVE model=%s loaded_before=%s\n"
        "  text:   wall=%.2fs gen=%.2fs load=%.2fs eval_tokens=%s thinking_chars=%d parsed=%s\n"
        "  vision: wall=%.2fs gen=%.2fs load=%.2fs eval_tokens=%s thinking_chars=%d parsed=%s"
        % (
            provider.model,
            was_loaded,
            t_text,
            text.latency_s,
            raw_text.get("load_duration", 0) / 1e9,
            raw_text.get("eval_count"),
            len(_thinking(raw_text)),
            text.parsed,
            t_vision,
            vision.latency_s,
            raw_vision.get("load_duration", 0) / 1e9,
            raw_vision.get("eval_count"),
            len(_thinking(raw_vision)),
            vision.parsed,
        )
    )
    assert text.parsed == {"answer": 5}
    assert isinstance(vision.parsed, dict) and "=7" in vision.parsed["text"].replace(" ", "")
    assert _thinking(raw_text) == "" and _thinking(raw_vision) == ""  # think=False really disables thinking
    assert len(transport.bodies) == 2  # no repair retries were needed
