"""Error -> HTTP mapping. Every error body is `{"error": AppError}`; no handler ever includes a traceback."""

from __future__ import annotations

import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from stepcheck.errors import StepCheckError
from stepcheck.schemas import AppError, ErrorCode

logger = logging.getLogger("stepcheck.api")

# HTTP status for a StepCheckError that escapes to the API layer. Domain outcomes (image / scope problems)
# are normally turned into a 200 Report by the routes before they get here; this table is the fallback.
STATUS_BY_CODE: dict[str, int] = {
    "request_invalid": 422,
    "image_unreadable": 422,
    "image_too_small": 422,
    "image_too_blurry": 422,
    "image_too_dark": 422,
    "no_math_found": 422,
    "unsupported_problem_type": 422,
    "too_few_steps": 422,
    "parse_failed": 422,
    "model_unavailable": 503,
    "model_timeout": 503,
    "model_bad_output": 503,
    "internal_error": 500,
}

GENERIC_INTERNAL = AppError(
    code="internal_error",
    message="Something went wrong on our side while checking your work.",
    recoverable=True,
    user_action="Try again in a moment. If it keeps happening, type your steps instead.",
)


class HTTPAppError(StarletteHTTPException):
    """An AppError with an explicit HTTP status, raised by the API layer itself.

    Subclasses Starlette's HTTPException so FastAPI's body reader re-raises it unchanged (it wraps any
    other exception raised while reading the body into a generic 400).
    """

    def __init__(
        self,
        status_code: int,
        code: ErrorCode,
        message: str,
        *,
        user_action: str = "",
        recoverable: bool = True,
    ) -> None:
        super().__init__(status_code=status_code, detail=message)
        self.app_error = AppError(code=code, message=message, user_action=user_action, recoverable=recoverable)


def error_response(status_code: int, err: AppError, headers: dict[str, str] | None = None) -> JSONResponse:
    """Build the standard `{"error": AppError}` JSON response."""
    return JSONResponse(status_code=status_code, content={"error": err.model_dump(mode="json")}, headers=headers)


async def _http_app_error(_: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, HTTPAppError)
    return error_response(exc.status_code, exc.app_error)


async def _stepcheck_error(_: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, StepCheckError)
    status = STATUS_BY_CODE.get(exc.code, 500)
    logger.info("StepCheckError code=%s status=%d", exc.code, status)
    return error_response(status, exc.to_app_error())


async def _validation_error(_: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, RequestValidationError)
    # Describe *where* the problem is, never echo the submitted input back.
    parts: list[str] = []
    for item in exc.errors()[:3]:
        loc = ".".join(str(p) for p in item.get("loc", ()) if p != "body")
        parts.append(f"{loc or 'body'}: {item.get('msg', 'invalid')}")
    message = "The request was not in the expected format (" + "; ".join(parts) + ")."
    return error_response(
        422,
        AppError(code="request_invalid", message=message[:500], user_action="Check the input and try again."),
    )


async def _http_exception(_: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, StarletteHTTPException)
    if exc.status_code == 404:
        msg = "That page or endpoint does not exist."
    elif exc.status_code == 405:
        msg = "That method is not allowed here."
    elif exc.status_code < 500:
        msg = "The request could not be handled."
    else:
        return error_response(exc.status_code, GENERIC_INTERNAL)
    return error_response(
        exc.status_code, AppError(code="request_invalid", message=msg), headers=getattr(exc, "headers", None)
    )


async def _unhandled(_: Request, exc: Exception) -> JSONResponse:
    logger.error("unhandled exception: %s", type(exc).__name__, exc_info=exc)
    return error_response(500, GENERIC_INTERNAL)


def install_error_handlers(app: FastAPI) -> None:
    """Register all exception handlers on `app`."""
    app.add_exception_handler(HTTPAppError, _http_app_error)
    app.add_exception_handler(StepCheckError, _stepcheck_error)
    app.add_exception_handler(RequestValidationError, _validation_error)
    app.add_exception_handler(StarletteHTTPException, _http_exception)
    app.add_exception_handler(Exception, _unhandled)
