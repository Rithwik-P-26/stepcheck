"""Shared fixtures for API tests. No test here talks to Ollama or the real pipeline."""

from __future__ import annotations

import sys
import types
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from stepcheck.api import deps
from stepcheck.api.app import create_app
from tests.api._helpers import FakeProv, fake_registry


@pytest.fixture(autouse=True)
def _isolate(monkeypatch: pytest.MonkeyPatch) -> None:
    """Deterministic env + a fake registry so health never makes a live call."""
    for var in ("STEPCHECK_MOCK", "STEPCHECK_CSP", "STEPCHECK_MAX_IMAGE_BYTES", "STEPCHECK_MAX_STEPS"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("STEPCHECK_MOCK_DELAY_MS", "0")
    monkeypatch.setattr(deps, "load_registry", lambda: fake_registry(vision=FakeProv(), text=FakeProv()))


@pytest.fixture
def make_client(monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[..., TestClient]]:
    """Factory: make_client(STEPCHECK_MOCK="1", web_dir=...) -> TestClient with that env applied."""
    clients: list[TestClient] = []

    def factory(web_dir: Path | None = None, **env: str) -> TestClient:
        for k, v in env.items():
            monkeypatch.setenv(k, v)
        client = TestClient(create_app(web_dir=web_dir))
        clients.append(client)
        return client

    yield factory
    for c in clients:
        c.close()


@pytest.fixture
def fake_pipeline(monkeypatch: pytest.MonkeyPatch) -> Callable[..., types.ModuleType]:
    """Install a fake `stepcheck.pipeline` module built from the given coroutine functions."""

    def install(**funcs: Any) -> types.ModuleType:
        mod = types.ModuleType("stepcheck.pipeline")
        for name, fn in funcs.items():
            setattr(mod, name, fn)
        monkeypatch.setitem(sys.modules, "stepcheck.pipeline", mod)
        return mod

    return install
