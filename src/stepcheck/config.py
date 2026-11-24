"""Runtime settings, read from environment on every get_settings() call. Owned by the lead.

Default models are free and local (Ollama). Nothing in this project may require a paid service.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field


def _ollama_host() -> str:
    host = os.environ.get("OLLAMA_HOST", "http://localhost:11434").strip()
    if not host.startswith(("http://", "https://")):
        host = "http://" + host
    return host.rstrip("/")


def _f(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


def _i(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    ollama_host: str = field(default_factory=_ollama_host)
    vision_model: str = field(default_factory=lambda: os.environ.get("STEPCHECK_VISION_MODEL", "gemma4:12b"))
    text_model: str = field(default_factory=lambda: os.environ.get("STEPCHECK_TEXT_MODEL", "gemma4:12b"))
    llm_timeout_s: float = field(default_factory=lambda: _f("STEPCHECK_LLM_TIMEOUT_S", 90.0))
    llm_retries: int = field(default_factory=lambda: _i("STEPCHECK_LLM_RETRIES", 1))
    max_image_bytes: int = field(default_factory=lambda: _i("STEPCHECK_MAX_IMAGE_BYTES", 12 * 1024 * 1024))
    max_image_side: int = field(default_factory=lambda: _i("STEPCHECK_MAX_IMAGE_SIDE", 1600))
    max_steps: int = field(default_factory=lambda: _i("STEPCHECK_MAX_STEPS", 25))
    step_check_timeout_s: float = field(default_factory=lambda: _f("STEPCHECK_STEP_TIMEOUT_S", 2.0))
    low_confidence_threshold: float = field(default_factory=lambda: _f("STEPCHECK_LOW_CONF", 0.6))
    mock: bool = field(default_factory=lambda: os.environ.get("STEPCHECK_MOCK") == "1")
    host: str = field(default_factory=lambda: os.environ.get("STEPCHECK_HOST", "127.0.0.1"))
    port: int = field(default_factory=lambda: _i("STEPCHECK_PORT", 8000))


def get_settings() -> Settings:
    return Settings()
