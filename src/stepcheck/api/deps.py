"""Thin adapters to modules other agents own (pipeline, provider registry), imported lazily.

The API must import and serve health/mock today, before `stepcheck.pipeline` and
`stepcheck.providers.registry` exist. Everything here degrades to a clean AppError instead of crashing.
"""

from __future__ import annotations

import asyncio
import importlib
import logging
import os
from types import ModuleType
from typing import Any, Literal

from stepcheck.api.errors import HTTPAppError
from stepcheck.schemas import Report, StepIn

logger = logging.getLogger("stepcheck.api")

Role = Literal["vision", "text"]
ROLES: tuple[Role, ...] = ("vision", "text")


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


def health_timeout_s() -> float:
    """Per-provider health probe timeout (env STEPCHECK_HEALTH_TIMEOUT_S, default 3 s)."""
    return _env_float("STEPCHECK_HEALTH_TIMEOUT_S", 3.0)


def request_timeout_s() -> float:
    """Overall cap for one analysis request (env STEPCHECK_REQUEST_TIMEOUT_S, default 600 s)."""
    return _env_float("STEPCHECK_REQUEST_TIMEOUT_S", 600.0)


def _pipeline_missing() -> HTTPAppError:
    return HTTPAppError(
        503,
        "internal_error",
        "The checking engine is not available on this server yet.",
        user_action="Try again later.",
    )


def load_pipeline() -> ModuleType:
    """Import `stepcheck.pipeline` or raise a 503 internal_error."""
    try:
        return importlib.import_module("stepcheck.pipeline")
    except Exception as exc:  # noqa: BLE001 - ImportError or any import-time failure in the pipeline
        logger.warning("pipeline import failed: %s: %s", type(exc).__name__, exc)
        raise _pipeline_missing() from None


def _coerce_report(result: Any) -> Report:
    if isinstance(result, Report):
        return result
    if isinstance(result, dict):
        return Report.model_validate(result)
    raise TypeError(f"pipeline returned {type(result).__name__}, expected Report")


async def _call(name: str, *args: Any, **kwargs: Any) -> Report:
    func = getattr(load_pipeline(), name, None)
    if func is None:
        logger.warning("pipeline has no attribute %s", name)
        raise _pipeline_missing()
    try:
        result = await asyncio.wait_for(func(*args, **kwargs), timeout=request_timeout_s())
    except TimeoutError:
        raise HTTPAppError(
            503,
            "model_timeout",
            "Checking took too long and was stopped.",
            user_action="Try again, or type your steps instead of using a photo.",
        ) from None
    return _coerce_report(result)


async def run_verify_steps(
    steps: list[StepIn], *, problem: str | None, want_hint: bool, hint_level: int
) -> Report:
    """Call `pipeline.verify_steps` (lazy import)."""
    return await _call("verify_steps", steps, problem=problem, want_hint=want_hint, hint_level=hint_level)


async def run_analyze_image(data: bytes, *, mode: Literal["lines", "full"], want_hint: bool) -> Report:
    """Call `pipeline.analyze_image` (lazy import)."""
    return await _call("analyze_image", data, mode=mode, want_hint=want_hint)


def load_registry() -> ModuleType | None:
    """Import `stepcheck.providers.registry`, or None if it is missing/broken."""
    try:
        return importlib.import_module("stepcheck.providers.registry")
    except Exception as exc:  # noqa: BLE001
        logger.warning("provider registry import failed: %s: %s", type(exc).__name__, exc)
        return None


def _short(exc: BaseException) -> str:
    text = str(exc).splitlines()[0] if str(exc) else ""
    return f"{type(exc).__name__}: {text}"[:160] if text else type(exc).__name__


async def _probe(registry: ModuleType, role: Role, timeout: float) -> dict[str, Any]:
    model = ""
    try:
        provider = registry.get_provider(role)
        model = str(getattr(provider, "model", ""))
        health = await asyncio.wait_for(provider.health(), timeout=timeout)
        return {
            "available": bool(getattr(health, "available", False)),
            "model": str(getattr(health, "model", "") or model),
            "detail": str(getattr(health, "detail", ""))[:200],
        }
    except TimeoutError:
        return {"available": False, "model": model, "detail": f"health check timed out after {timeout:g} s"}
    except Exception as exc:  # noqa: BLE001 - health must never fail
        return {"available": False, "model": model, "detail": _short(exc)}


async def probe_providers() -> dict[str, dict[str, Any]]:
    """Probe every provider role concurrently. Never raises."""
    registry = load_registry()
    if registry is None:
        return {
            role: {"available": False, "model": "", "detail": "provider registry not available"} for role in ROLES
        }
    timeout = health_timeout_s()
    results = await asyncio.gather(*(_probe(registry, role, timeout) for role in ROLES))
    return dict(zip(ROLES, results, strict=True))
