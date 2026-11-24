"""LLM access layer: local Ollama provider, scripted FakeProvider, and the role registry."""

from stepcheck.providers.base import LLMProvider, LLMResult, ProviderError, ProviderHealth, parse_json_reply
from stepcheck.providers.fake import FakeCall, FakeProvider
from stepcheck.providers.ollama import OllamaProvider, model_matches
from stepcheck.providers.registry import clear_provider_cache, get_provider, set_provider_override

__all__ = [
    "FakeCall",
    "FakeProvider",
    "LLMProvider",
    "LLMResult",
    "OllamaProvider",
    "ProviderError",
    "ProviderHealth",
    "clear_provider_cache",
    "get_provider",
    "model_matches",
    "parse_json_reply",
    "set_provider_override",
]
