"""Request id, timing log, and the last-resort catch-all that turns any escaped exception into JSON."""

from __future__ import annotations

import logging
import time
import uuid

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from stepcheck.api.errors import GENERIC_INTERNAL, error_response

logger = logging.getLogger("stepcheck.api")


class RequestContextMiddleware:
    """Assigns a request id (X-Request-ID), logs method/path/status/duration, and catches anything that escapes.

    Only the path is logged (never bodies, image bytes, or step text). If an exception escapes the
    exception handlers, a generic `internal_error` JSON body is sent (no traceback) when the response has
    not started yet; the traceback goes to the server log only.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        request_id = uuid.uuid4().hex[:12]
        scope.setdefault("state", {})["request_id"] = request_id
        started = time.perf_counter()
        status_holder = {"status": 0, "started": False}

        async def send_wrapper(message: Message) -> None:
            if message["type"] == "http.response.start":
                status_holder["status"] = message["status"]
                status_holder["started"] = True
                message["headers"] = [*message.get("headers", []), (b"x-request-id", request_id.encode())]
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        except Exception as exc:  # noqa: BLE001 - last-resort boundary by design
            logger.error("rid=%s unhandled %s", request_id, type(exc).__name__, exc_info=exc)
            if not status_holder["started"]:
                await error_response(500, GENERIC_INTERNAL, headers={"x-request-id": request_id})(
                    scope, receive, send
                )
                status_holder["status"] = 500
        finally:
            elapsed_ms = (time.perf_counter() - started) * 1000
            logger.info(
                "rid=%s %s %s -> %s in %.1f ms",
                request_id,
                scope.get("method", "?"),
                scope.get("path", "?"),
                status_holder["status"],
                elapsed_ms,
            )
