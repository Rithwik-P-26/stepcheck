"""`python -m stepcheck`: run the web app with uvicorn on STEPCHECK_HOST:STEPCHECK_PORT."""

from __future__ import annotations

import logging
import os

import uvicorn

from stepcheck.config import get_settings


def main() -> None:
    """Configure logging and start uvicorn."""
    level = os.environ.get("STEPCHECK_LOG_LEVEL", "info").lower()
    if level not in {"critical", "error", "warning", "info", "debug"}:
        level = "info"
    logging.basicConfig(level=level.upper(), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    settings = get_settings()
    logging.getLogger("stepcheck").info(
        "starting StepCheck on http://%s:%d (mock=%s)", settings.host, settings.port, settings.mock
    )
    uvicorn.run(
        "stepcheck.api.app:app",
        host=settings.host,
        port=settings.port,
        log_level=level,
        server_header=False,
        proxy_headers=False,
    )


if __name__ == "__main__":
    main()
