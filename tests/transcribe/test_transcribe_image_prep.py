"""Line-crop reshaping before the vision call."""

from __future__ import annotations

import io

import pytest
from PIL import Image

from stepcheck.transcribe.image_prep import PREP_MODES, prepare_line_image


def _png(w: int, h: int) -> bytes:
    buf = io.BytesIO()
    Image.new("L", (w, h), 255).save(buf, format="PNG")
    return buf.getvalue()


def _size(data: bytes) -> tuple[int, int]:
    return Image.open(io.BytesIO(data)).size


def test_asis_returns_the_same_bytes() -> None:
    data = _png(300, 80)
    assert prepare_line_image(data, "asis") is data


@pytest.mark.parametrize(("mode", "height"), [("h200", 200), ("h300", 300)])
def test_upscale_to_height_keeps_aspect(mode: str, height: int) -> None:
    w, h = _size(prepare_line_image(_png(300, 80), mode))  # type: ignore[arg-type]
    assert h == height
    assert w == pytest.approx(300 * height / 80, abs=1)


def test_never_downscales_tall_crops_and_caps_long_side() -> None:
    assert _size(prepare_line_image(_png(500, 400), "h300")) == (500, 400)
    w, h = _size(prepare_line_image(_png(2400, 100), "h300"))
    assert max(w, h) <= 3000


def test_pad4_limits_aspect_ratio() -> None:
    w, h = _size(prepare_line_image(_png(800, 80), "pad4"))
    assert w / h <= 4.0 + 1e-6


@pytest.mark.parametrize("mode", [m for m in PREP_MODES if m != "asis"])
def test_undecodable_crop_is_sent_unchanged(mode: str) -> None:
    assert prepare_line_image(b"not a png", mode) == b"not a png"  # type: ignore[arg-type]
