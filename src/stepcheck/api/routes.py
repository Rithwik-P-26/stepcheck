"""HTTP routes (SPEC section 3). Domain outcomes are 200 Reports; request problems are `{"error": AppError}`."""

from __future__ import annotations

import asyncio
import logging
import math
import time
from collections.abc import Awaitable
from typing import Literal

from fastapi import APIRouter, Query, Request

from stepcheck import __version__
from stepcheck.api import deps, mock
from stepcheck.api.errors import HTTPAppError
from stepcheck.api.uploads import read_image_upload, sniff_image
from stepcheck.config import get_settings
from stepcheck.errors import StepCheckError
from stepcheck.schemas import HealthResponse, Report, StepResult, StepsRequest

logger = logging.getLogger("stepcheck.api")
router = APIRouter(prefix="/api")

MAX_STEP_CHARS = 400
MAX_PROBLEM_CHARS = 1000
# Codes that describe the student's input, not a server failure: reported inside a 200 Report.
UNREADABLE_CODES = {"image_unreadable", "image_too_small", "image_too_blurry", "image_too_dark", "no_math_found"}
CANNOT_VERIFY_CODES = {"unsupported_problem_type", "too_few_steps", "parse_failed"}

_IMAGE_BODY_DOC = {
    "requestBody": {
        "required": True,
        "content": {
            "multipart/form-data": {
                "schema": {
                    "type": "object",
                    "required": ["file"],
                    "properties": {"file": {"type": "string", "format": "binary"}},
                }
            }
        },
    }
}


def _rid(request: Request) -> str:
    return str(request.scope.get("state", {}).get("request_id", "-"))


def _invalid(message: str) -> HTTPAppError:
    return HTTPAppError(422, "request_invalid", message, user_action="Fix the highlighted input and try again.")


def validate_steps_request(req: StepsRequest, max_steps: int) -> None:
    """Enforce limits the schema cannot express. Raises 422 request_invalid."""
    if not req.steps:
        raise _invalid("Add at least one step.")
    if len(req.steps) > max_steps:
        raise _invalid(f"Too many steps ({len(req.steps)}); the limit is {max_steps}.")
    if not 1 <= req.hint_level <= 3:
        raise _invalid("hint_level must be 1, 2 or 3.")
    if req.problem is not None and len(req.problem) > MAX_PROBLEM_CHARS:
        raise _invalid(f"The problem text is too long (limit {MAX_PROBLEM_CHARS} characters).")
    for i, step in enumerate(req.steps):
        if len(step.text) > MAX_STEP_CHARS:
            raise _invalid(f"Step {i + 1} is too long (limit {MAX_STEP_CHARS} characters).")
        if step.confidence is not None and not (math.isfinite(step.confidence) and 0 <= step.confidence <= 1):
            raise _invalid(f"Step {i + 1} has an invalid confidence value.")
        if step.bbox is not None and not all(
            math.isfinite(v) for v in (step.bbox.x, step.bbox.y, step.bbox.w, step.bbox.h)
        ):
            raise _invalid(f"Step {i + 1} has an invalid box.")


def _echo_steps(req: StepsRequest) -> list[StepResult]:
    """Steps as received, so a cannot_verify report still lets the student edit them."""
    return [
        StepResult(
            index=i,
            raw=s.text,
            latex=s.text,
            status="given" if i == 0 else "unknown",
            bbox=s.bbox,
            confidence=s.confidence,
        )
        for i, s in enumerate(req.steps)
    ]


DISCONNECT_POLL_S = 0.5


async def _unless_disconnected(request: Request, work: Awaitable[Report]) -> Report:
    """Run one analysis, but stop it when the client goes away (e.g. the student pressed Stop).

    Without this a cancelled photo check kept the analysis lock and the local model busy for its full
    run (tens of seconds), so the student's next attempt queued behind work nobody would see.
    """
    if await request.is_disconnected():  # gave up while queued behind another analysis: skip the work
        if asyncio.iscoroutine(work):
            work.close()
        raise HTTPAppError(503, "internal_error", "The check was stopped because the connection closed.",
                           user_action="Try again.")
    task = asyncio.ensure_future(work)
    try:
        while True:
            done, _ = await asyncio.wait({task}, timeout=DISCONNECT_POLL_S)
            if done:
                return task.result()
            if await request.is_disconnected():
                logger.info("rid=%s client disconnected; analysis stopped", _rid(request))
                task.cancel()
                await asyncio.wait({task}, timeout=2.0)  # let it unwind (provider queue, timers)
                raise HTTPAppError(503, "internal_error", "The check was stopped because the connection closed.",
                                   user_action="Try again.")
    finally:
        if not task.done():
            task.cancel()


def _domain_report(exc: StepCheckError, steps: list[StepResult] | None = None) -> Report | None:
    """Turn a domain StepCheckError into a Report, or None if it is a real failure."""
    if exc.code in UNREADABLE_CODES:
        return Report(status="unreadable", error=exc.to_app_error(), steps=steps or [])
    if exc.code in CANNOT_VERIFY_CODES:
        return Report(status="cannot_verify", error=exc.to_app_error(), steps=steps or [])
    return None


@router.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    """Liveness + provider availability. Never fails: problems show up as status "degraded"."""
    try:
        providers = await deps.probe_providers()
    except Exception as exc:  # noqa: BLE001 - belt and braces; probe_providers should not raise
        logger.warning("provider probe failed: %s", type(exc).__name__)
        providers = {}
    ok = bool(providers) and all(p.get("available") for p in providers.values())
    return HealthResponse(
        status="ok" if ok else "degraded", version=__version__, mock=get_settings().mock, providers=providers
    )


@router.post("/analyze/image", response_model=Report, openapi_extra=_IMAGE_BODY_DOC)
async def analyze_image(
    request: Request,
    mode: Literal["lines", "full"] = Query("lines"),
    want_hint: bool = Query(True),
) -> Report:
    """Analyze a photo of handwritten working (multipart field `file`)."""
    settings = get_settings()
    started = time.perf_counter()
    data = await read_image_upload(request, settings.max_image_bytes)
    kind = sniff_image(data)
    logger.info("rid=%s image upload kind=%s bytes=%d mode=%s", _rid(request), kind, len(data), mode)
    if settings.mock:
        await mock.mock_pause()
        return mock.load_fixture(mock.IMAGE_FIXTURE)
    async with request.app.state.analysis_lock:
        try:
            report = await _unless_disconnected(
                request, deps.run_analyze_image(data, mode=mode, want_hint=want_hint))
        except StepCheckError as exc:
            domain = _domain_report(exc)
            if domain is None:
                raise
            report = domain
    logger.info(
        "rid=%s image analyzed status=%s in %.0f ms",
        _rid(request),
        report.status,
        (time.perf_counter() - started) * 1000,
    )
    return report


@router.post("/analyze/steps", response_model=Report)
async def analyze_steps(request: Request, body: StepsRequest) -> Report:
    """Verify typed (or edited) steps. Bboxes pass through unchanged."""
    settings = get_settings()
    validate_steps_request(body, settings.max_steps)
    started = time.perf_counter()
    logger.info("rid=%s steps request n=%d hint=%s", _rid(request), len(body.steps), body.want_hint)
    if settings.mock:
        await mock.mock_pause()
        return mock.load_fixture(mock.fixture_for_steps(body))
    async with request.app.state.analysis_lock:
        try:
            report = await _unless_disconnected(request, deps.run_verify_steps(
                body.steps, problem=body.problem, want_hint=body.want_hint, hint_level=body.hint_level
            ))
        except StepCheckError as exc:
            domain = _domain_report(exc, _echo_steps(body))
            if domain is None:
                raise
            report = domain
    logger.info(
        "rid=%s steps verified status=%s in %.0f ms",
        _rid(request),
        report.status,
        (time.perf_counter() - started) * 1000,
    )
    return report


@router.get("/mock/{name}", response_model=Report)
async def mock_report(name: str) -> Report:
    """Return fixture `tests/fixtures/report_<name>.json` (mock mode only)."""
    if not get_settings().mock:
        raise HTTPAppError(404, "request_invalid", "Mock reports are only available when STEPCHECK_MOCK=1.")
    return mock.load_fixture(name)


@router.api_route("/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE"], include_in_schema=False)
async def api_not_found(path: str) -> None:
    """Unknown /api/* paths get a JSON 404 instead of falling through to the static site."""
    raise HTTPAppError(404, "request_invalid", "That API endpoint does not exist.")


def new_analysis_lock() -> asyncio.Semaphore:
    """One analysis at a time: the local model is a single shared resource."""
    return asyncio.Semaphore(1)
