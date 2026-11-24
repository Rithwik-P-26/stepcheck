"""Shared fixtures for transcription tests. FakeProvider only: no network, no live model."""

from __future__ import annotations

import io
from collections.abc import Callable
from dataclasses import dataclass

import pytest
from PIL import Image

from stepcheck.schemas import BBox
from stepcheck.transcribe import transcribe as tr


@dataclass
class Crop:
    """Duck-typed stand-in for stepcheck.vision.segment.LineCrop."""

    index: int
    bbox: BBox
    png: bytes
    ink_ratio: float


def _png() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (120, 30), (255, 255, 255)).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def make_crop() -> Callable[..., Crop]:
    png = _png()

    def factory(index: int, ink_ratio: float = 0.05) -> Crop:
        return Crop(index=index, bbox=BBox(x=0.1, y=0.1 * index, w=0.8, h=0.08), png=png, ink_ratio=ink_ratio)

    return factory


@pytest.fixture(autouse=True)
def deterministic_parser(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make confidence independent of whether/how mathcore.parse is implemented.

    Treats a line as parsable unless it contains the marker 'UNPARSABLE'. Tests of the real parser
    integration undo this explicitly.
    """
    monkeypatch.setattr(tr, "_parse_check", lambda text: ("UNPARSABLE" not in text, ()))


@pytest.fixture(autouse=True)
def fast_timeouts(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STEPCHECK_LLM_TIMEOUT_S", "2")
