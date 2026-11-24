"""Security headers and request-size guard (pure ASGI middleware, no BaseHTTPMiddleware)."""

from __future__ import annotations

import os

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from stepcheck.api.errors import HTTPAppError, error_response
from stepcheck.config import get_settings
from stepcheck.schemas import AppError

# The ONE place the Content-Security-Policy lives. Override the whole value with env STEPCHECK_CSP.
# Same-origin only: no remote hosts, no inline scripts. Inline styles are allowed (KaTeX sets style attributes);
# data:/blob: images cover the server's data-URL previews and client-side object URLs.
DEFAULT_CSP = (
    "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; "
    "font-src 'self' data:; media-src 'self' blob:; connect-src 'self'; worker-src 'self' blob:; "
    "object-src 'none'; base-uri 'self'; frame-ancestors 'none'"
)

# Non-upload requests are small JSON bodies (<= 25 steps x 400 chars + bboxes).
JSON_BODY_LIMIT = 1024 * 1024
# Multipart framing (boundaries, part headers) on top of the image itself.
MULTIPART_OVERHEAD = 64 * 1024
IMAGE_PATH = "/api/analyze/image"


def content_security_policy() -> str:
    """CSP header value: env STEPCHECK_CSP if set (non-empty), else DEFAULT_CSP."""
    return os.environ.get("STEPCHECK_CSP", "").strip() or DEFAULT_CSP


class SecurityHeadersMiddleware:
    """Adds security headers to every HTTP response and `Cache-Control: no-store` to /api responses."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app
        self.csp = content_security_policy()

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        is_api = scope.get("path", "").startswith("/api/")

        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = list(message.get("headers", []))
                present = {k.lower() for k, _ in headers}
                extra = {
                    b"x-content-type-options": b"nosniff",
                    b"content-security-policy": self.csp.encode("latin-1"),
                    b"x-frame-options": b"DENY",
                    b"referrer-policy": b"no-referrer",
                    b"cross-origin-opener-policy": b"same-origin",
                    b"cross-origin-resource-policy": b"same-origin",
                    b"permissions-policy": b"camera=(self), microphone=(), geolocation=()",
                }
                if is_api:
                    extra[b"cache-control"] = b"no-store"
                headers.extend((k, v) for k, v in extra.items() if k not in present)
                message["headers"] = headers
            await send(message)

        await self.app(scope, receive, send_with_headers)


def body_limit_for(path: str) -> int:
    """Maximum accepted request-body size in bytes for `path`."""
    if path == IMAGE_PATH:
        return get_settings().max_image_bytes + MULTIPART_OVERHEAD
    return JSON_BODY_LIMIT


def _too_large_error(limit: int, path: str = IMAGE_PATH) -> AppError:
    if path != IMAGE_PATH:  # a JSON body (typed steps): talking about photos would mislead
        return AppError(code="request_invalid", message="The request is too large.",
                        user_action="Send fewer or shorter steps.")
    return AppError(
        code="image_unreadable",
        message=f"The upload is too large (limit is about {max(1, limit // (1024 * 1024))} MB).",
        user_action="Use a smaller photo, or crop it to just your working.",
    )


class BodySizeLimitMiddleware:
    """Rejects oversized bodies with 413: up front via Content-Length, and while streaming (chunked uploads)."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        limit = body_limit_for(scope.get("path", ""))
        for key, value in scope.get("headers", []):
            if key == b"content-length":
                try:
                    declared = int(value)
                except ValueError:
                    declared = -1
                if declared < 0 or declared > limit:
                    status = 413 if declared > limit else 400
                    err = _too_large_error(limit, scope.get("path", "")) if status == 413 else AppError(
                        code="request_invalid", message="Invalid Content-Length header."
                    )
                    await error_response(status, err)(scope, receive, send)
                    return
        seen = 0

        async def limited_receive() -> Message:
            nonlocal seen
            message = await receive()
            if message["type"] == "http.request":
                seen += len(message.get("body", b""))
                if seen > limit:
                    err = _too_large_error(limit, scope.get("path", ""))
                    raise HTTPAppError(413, err.code, err.message, user_action=err.user_action)
            return message

        await self.app(scope, limited_receive, send)
