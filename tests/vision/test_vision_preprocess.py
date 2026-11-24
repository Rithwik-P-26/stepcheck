"""load_image: safe decoding, EXIF orientation, size limits, normalization."""

from __future__ import annotations

import base64
import io

import cv2
import numpy as np
import pytest
from PIL import Image, ImageOps

from stepcheck.errors import StepCheckError
from stepcheck.vision import synth
from stepcheck.vision.preprocess import LoadedImage, load_image


def _asymmetric_rgb(w: int = 300, h: int = 200) -> np.ndarray:
    """Upright test image whose orientation is unambiguous: coloured blocks in three corners."""
    a = np.full((h, w, 3), 230, np.uint8)
    a[: h // 3, : w // 3] = (220, 30, 30)  # top-left red
    a[: h // 3, -w // 4 :] = (30, 200, 30)  # top-right green
    a[-h // 4 :, : w // 5] = (30, 30, 220)  # bottom-left blue
    return a


def _encode(img: Image.Image, fmt: str, **kw: object) -> bytes:
    buf = io.BytesIO()
    img.save(buf, fmt, **kw)
    return buf.getvalue()


@pytest.mark.parametrize("fmt", ["JPEG", "PNG", "WEBP", "BMP", "TIFF"])
def test_decodes_common_formats_to_bgr_uint8(fmt: str) -> None:
    rgb = _asymmetric_rgb()
    img = load_image(_encode(Image.fromarray(rgb), fmt))
    assert isinstance(img, LoadedImage)
    assert img.array.dtype == np.uint8 and img.array.shape == (200, 300, 3)
    assert (img.width, img.height) == (300, 200)
    # BGR order: the top-left block is red in RGB, so channel 2 is the large one
    b, g, r = img.array[10, 10].astype(int)
    assert r > 150 and b < 100


@pytest.mark.parametrize("orientation", [1, 2, 3, 4, 5, 6, 7, 8])
def test_exif_orientation_is_applied(orientation: int) -> None:
    upright = _asymmetric_rgb()
    data = synth.encode(upright, "JPEG", 95, exif_orientation=orientation)
    img = load_image(data)
    expected = cv2.cvtColor(upright, cv2.COLOR_RGB2BGR)
    assert img.array.shape == expected.shape
    assert np.abs(img.array.astype(int) - expected.astype(int)).mean() < 6
    # and agrees with Pillow's own EXIF handling
    pil = np.asarray(ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB"))
    assert np.abs(img.array[..., ::-1].astype(int) - pil.astype(int)).mean() < 3
    assert (img.original_width, img.original_height) == (300, 200)


def test_downscales_longest_side_to_setting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STEPCHECK_MAX_IMAGE_SIDE", "1600")
    img = load_image(_encode(Image.fromarray(np.full((2000, 3000, 3), 200, np.uint8)), "JPEG"))
    assert max(img.width, img.height) == 1600
    assert img.width / img.height == pytest.approx(1.5, abs=0.01)
    assert (img.original_width, img.original_height) == (3000, 2000)


def test_small_image_is_not_upscaled() -> None:
    img = load_image(_encode(Image.fromarray(_asymmetric_rgb(120, 90)), "PNG"))
    assert (img.width, img.height) == (120, 90)


def test_transparent_png_is_composited_on_white() -> None:
    rgba = np.zeros((50, 80, 4), np.uint8)  # fully transparent black ...
    rgba[20:30, 10:70] = (0, 0, 0, 255)  # ... with an opaque black stroke
    img = load_image(_encode(Image.fromarray(rgba, "RGBA"), "PNG"))
    assert img.array[5, 5].min() == 255  # background white, not black
    assert img.array[25, 40].max() < 10


@pytest.mark.parametrize("mode", ["L", "P", "I;16", "CMYK"])
def test_other_pixel_modes(mode: str) -> None:
    base = Image.fromarray(_asymmetric_rgb())
    im = base.convert("L").convert(mode) if mode == "I;16" else base.convert(mode)
    fmt = "TIFF" if mode == "CMYK" else "PNG"
    img = load_image(_encode(im, fmt))
    assert img.array.shape == (200, 300, 3) and img.array.dtype == np.uint8


def test_gif_first_frame() -> None:
    img = load_image(_encode(Image.fromarray(_asymmetric_rgb()), "GIF"))
    assert img.array.shape == (200, 300, 3)


def _reason(exc: pytest.ExceptionInfo[StepCheckError]) -> str:
    return str(exc.value.details.get("reason"))


@pytest.mark.parametrize(
    ("data", "reason"),
    [
        (b"", "empty"),
        (b"this is just some text, not a photo", "not_an_image"),
        (b"\xff\xd8\xff\xe0" + b"\x00" * 50, "not_an_image"),  # JPEG magic, garbage after
        (b"\x00\x00\x00\x18ftypheic\x00\x00\x00\x00mif1heic", "unsupported_format"),
    ],
)
def test_rejects_unreadable_bytes(data: bytes, reason: str) -> None:
    with pytest.raises(StepCheckError) as exc:
        load_image(data)
    assert exc.value.code == "image_unreadable"
    assert _reason(exc) == reason
    assert exc.value.message and exc.value.user_action  # student-facing text + next step


def test_truncated_jpeg_is_unreadable() -> None:
    data = synth.encode(_asymmetric_rgb(), "JPEG", 90)
    for cut in (20, 200):
        with pytest.raises(StepCheckError) as exc:
            load_image(data[:cut])
        assert exc.value.code == "image_unreadable"


def test_rejects_files_over_byte_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STEPCHECK_MAX_IMAGE_BYTES", "1000")
    data = synth.encode((np.random.default_rng(0).random((200, 200, 3)) * 255).astype(np.uint8), "PNG")
    with pytest.raises(StepCheckError) as exc:
        load_image(data)
    assert exc.value.code == "image_unreadable" and _reason(exc) == "too_large"
    assert "MB" in exc.value.message


def test_rejects_decompression_bomb() -> None:
    data = _encode(Image.new("1", (9000, 9000)), "PNG")  # 81 MP in a tiny file
    assert len(data) < 200_000
    with pytest.raises(StepCheckError) as exc:
        load_image(data)
    assert exc.value.code == "image_unreadable" and _reason(exc) == "too_many_pixels"


def test_rejects_absurd_aspect_ratio() -> None:
    with pytest.raises(StepCheckError) as exc:
        load_image(_encode(Image.new("RGB", (5000, 100), "white"), "PNG"))
    assert _reason(exc) == "bad_aspect"


def test_jpeg_data_url_roundtrip() -> None:
    img = load_image(_encode(Image.fromarray(_asymmetric_rgb()), "PNG"))
    url = img.to_jpeg_data_url(quality=80)
    assert url.startswith("data:image/jpeg;base64,")
    back = cv2.imdecode(np.frombuffer(base64.b64decode(url.split(",", 1)[1]), np.uint8), cv2.IMREAD_COLOR)
    assert back.shape == img.array.shape


def test_large_jpeg_uses_reduced_decode_and_stays_accurate() -> None:
    page = synth.preset("clean", seed=3)
    big = cv2.resize(page.rgb, (3600, 4628), interpolation=cv2.INTER_CUBIC)
    img = load_image(synth.encode(big, "JPEG", 90))
    assert max(img.width, img.height) == 1600
    ref = cv2.resize(cv2.cvtColor(big, cv2.COLOR_RGB2BGR), (img.width, img.height), interpolation=cv2.INTER_AREA)
    assert np.abs(img.array.astype(int) - ref.astype(int)).mean() < 4
