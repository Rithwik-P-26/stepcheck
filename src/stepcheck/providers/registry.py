"""Picks the provider for a role from settings (read on every call) with test/eval overrides."""

from __future__ import annotations

from typing import Literal

from stepcheck.config import get_settings
from stepcheck.providers.base import LLMProvider
from stepcheck.providers.ollama import OllamaProvider

Role = Literal["vision", "text"]

_cache: dict[tuple[str, str, str], LLMProvider] = {}
_overrides: dict[str, LLMProvider] = {}


def get_provider(role: Role) -> LLMProvider:
    """Override for `role` if set, else a cached OllamaProvider for (role, host, model) from settings."""
    if role not in ("vision", "text"):
        raise ValueError(f"unknown provider role: {role!r}")
    override = _overrides.get(role)
    if override is not None:
        return override
    settings = get_settings()
    model = settings.vision_model if role == "vision" else settings.text_model
    key = (role, settings.ollama_host, model)
    provider = _cache.get(key)
    if provider is None:
        provider = _cache[key] = OllamaProvider(model, settings.ollama_host)
    return provider


def set_provider_override(role: Role, provider: LLMProvider | None) -> None:
    """Force `role` to use `provider` (tests / eval); None removes the override."""
    if role not in ("vision", "text"):
        raise ValueError(f"unknown provider role: {role!r}")
    if provider is None:
        _overrides.pop(role, None)
    else:
        _overrides[role] = provider


def clear_provider_cache() -> None:
    """Drop cached providers and all overrides (test isolation)."""
    _cache.clear()
    _overrides.clear()
