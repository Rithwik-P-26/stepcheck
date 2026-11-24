"""FastAPI application factory. `uvicorn stepcheck.api.app:app` or `python -m stepcheck`."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import PlainTextResponse
from fastapi.staticfiles import StaticFiles

from stepcheck import __version__
from stepcheck.api import deps
from stepcheck.api.errors import install_error_handlers
from stepcheck.api.middleware import RequestContextMiddleware
from stepcheck.api.routes import new_analysis_lock, router
from stepcheck.api.security import BodySizeLimitMiddleware, SecurityHeadersMiddleware
from stepcheck.config import get_settings

logger = logging.getLogger("stepcheck.api")

WEB_DIR = Path(__file__).resolve().parents[3] / "web"


async def _pipeline_hook(name: str) -> None:
    """Run `stepcheck.pipeline.<name>()` (startup/shutdown) if present; failures are logged, never fatal."""
    if get_settings().mock:
        return
    try:
        hook = getattr(deps.load_pipeline(), name, None)
        if hook is not None:
            await hook()
    except Exception as exc:  # noqa: BLE001 - the API must start (health, mock, static) even without a pipeline
        logger.warning("pipeline %s failed: %s", name, type(exc).__name__)


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    """Warm the equivalence worker at start-up (its ~2 s start exceeds the per-step cap); stop it at exit."""
    await _pipeline_hook("startup")
    try:
        yield
    finally:
        await _pipeline_hook("shutdown")


def create_app(web_dir: Path | None = None) -> FastAPI:
    """Build the app: API routes first, then the static frontend at `/` (tolerates a missing/partial web/)."""
    app = FastAPI(
        title="StepCheck",
        version=__version__,
        description="Finds the first wrong step in math working: a vision model reads it, sympy checks it.",
        docs_url="/api/docs",
        redoc_url=None,
        openapi_url="/api/openapi.json",
        lifespan=lifespan,
    )
    app.state.analysis_lock = new_analysis_lock()
    install_error_handlers(app)
    app.include_router(router)

    static_dir = web_dir if web_dir is not None else WEB_DIR
    if static_dir.is_dir():
        app.mount("/", StaticFiles(directory=static_dir, html=True), name="web")
    else:
        logger.warning("web directory not found; serving API only")

        @app.get("/", include_in_schema=False)
        async def no_frontend() -> PlainTextResponse:
            return PlainTextResponse("StepCheck API is running; the web frontend is not installed.")

    # Last added = outermost: SecurityHeaders -> RequestContext (id, timing, catch-all) -> BodySizeLimit.
    app.add_middleware(BodySizeLimitMiddleware)
    app.add_middleware(RequestContextMiddleware)
    app.add_middleware(SecurityHeadersMiddleware)
    return app


app = create_app()
