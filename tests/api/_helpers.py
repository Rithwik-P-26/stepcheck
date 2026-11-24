"""Helpers shared by the API tests (fake provider registry, sample bytes, upload helper)."""

from __future__ import annotations

import asyncio
import types
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 64
JPEG = (FIXTURES / "sample_homework.jpg").read_bytes()


class FakeHealth:
    def __init__(self, available: bool, model: str, detail: str = "") -> None:
        self.available, self.model, self.detail = available, model, detail


class FakeProv:
    """Minimal stand-in with the LLMProvider health() surface."""

    def __init__(self, model: str = "fake-model", behaviour: str = "ok") -> None:
        self.model, self.behaviour = model, behaviour

    async def health(self) -> FakeHealth:
        if self.behaviour == "raise":
            raise RuntimeError("connection refused")
        if self.behaviour == "hang":
            await asyncio.sleep(30)
        return FakeHealth(self.behaviour == "ok", self.model, "ready" if self.behaviour == "ok" else "down")


def fake_registry(**by_role: FakeProv) -> types.SimpleNamespace:
    def get_provider(role: str) -> FakeProv:
        if role not in by_role:
            raise KeyError(role)
        return by_role[role]

    return types.SimpleNamespace(get_provider=get_provider)


def upload(client: TestClient, data: bytes, *, filename: str = "photo.jpg", ctype: str = "image/jpeg", **params: Any):
    """POST bytes to /api/analyze/image as multipart field `file`."""
    return client.post("/api/analyze/image", files={"file": (filename, data, ctype)}, params=params)
