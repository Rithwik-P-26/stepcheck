"""Provider test setup: the opt-in `live` marker and registry isolation."""

from __future__ import annotations

import pytest

from stepcheck.providers.registry import clear_provider_cache


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "live: calls the real local Ollama model; runs only with STEPCHECK_LIVE=1")


@pytest.fixture(autouse=True)
def _isolate_registry():
    clear_provider_cache()
    yield
    clear_provider_cache()
