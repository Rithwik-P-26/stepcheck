"""Mock mode (STEPCHECK_MOCK=1): serve fixture reports so the frontend can be built without the pipeline."""

from __future__ import annotations

import asyncio
import os
import re
from functools import lru_cache
from pathlib import Path

from stepcheck.api.errors import HTTPAppError
from stepcheck.schemas import Report, StepsRequest

REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURES_DIR = REPO_ROOT / "tests" / "fixtures"
_NAME_RE = re.compile(r"^[a-z0-9_]{1,64}$")

IMAGE_FIXTURE = "error_photo"
STEPS_FIXTURE = "correct_typed"
WORD_FIXTURE = "cannot_verify_word_problem"


def mock_delay_s() -> float:
    """Artificial latency for mocked analyze calls (env STEPCHECK_MOCK_DELAY_MS, default 600 ms)."""
    try:
        return max(0.0, float(os.environ.get("STEPCHECK_MOCK_DELAY_MS", 600)) / 1000.0)
    except ValueError:
        return 0.6


@lru_cache(maxsize=32)
def _load(path: str, mtime_ns: int) -> Report:  # mtime in the key so edited fixtures reload
    return Report.model_validate_json(Path(path).read_bytes())


def load_fixture(name: str, fixtures_dir: Path = FIXTURES_DIR) -> Report:
    """Load and validate `report_<name>.json`; 404 if the name is invalid or absent."""
    if not _NAME_RE.fullmatch(name):
        raise HTTPAppError(404, "request_invalid", "Unknown mock report name.")
    path = fixtures_dir / f"report_{name}.json"
    if not path.is_file():
        raise HTTPAppError(404, "request_invalid", "Unknown mock report name.")
    return _load(str(path), path.stat().st_mtime_ns)


def fixture_for_steps(req: StepsRequest) -> str:
    """`cannot_verify_word_problem` if any text mentions 'word'/'WORD', else `correct_typed`."""
    texts = [s.text for s in req.steps] + ([req.problem] if req.problem else [])
    return WORD_FIXTURE if any("word" in t or "WORD" in t for t in texts) else STEPS_FIXTURE


async def mock_pause() -> None:
    """Sleep for the configured mock delay."""
    delay = mock_delay_s()
    if delay:
        await asyncio.sleep(delay)
