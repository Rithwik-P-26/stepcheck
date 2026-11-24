"""Shared fixtures for hint tests. No live model calls: everything uses FakeProvider."""

from __future__ import annotations

import pytest

from stepcheck.providers.base import ProviderError
from stepcheck.providers.fake import FakeProvider
from stepcheck.providers.registry import set_provider_override


@pytest.fixture(autouse=True)
def _isolate(monkeypatch: pytest.MonkeyPatch):
    """Route the registry's text role to a fake that is 'down', so no test can reach the real model."""
    monkeypatch.setenv("STEPCHECK_LLM_TIMEOUT_S", "5")
    set_provider_override("text", FakeProvider(default=ProviderError("model_unavailable", "down (test)")))
    yield
    set_provider_override("text", None)
