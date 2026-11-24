"""Safe image decoding and normalization for uploaded photos.

`load_image` turns untrusted upload bytes into a `LoadedImage`: uint8 BGR, EXIF orientation applied,
downscaled so the longest side is <= `settings.max_image_side`. Every expected failure raises
`StepCheckError("image_unreadable", ...)` with a message a student can act on.

Safety measures:
* byte-size cap (`settings.max_image_bytes`) checked before any decoding;
* the header is parsed by Pillow restricted to an allowlist of raster formats (no EPS/PDF/PSD plugins,
  which can shell out or are rarely needed) and the pixel count is checked *before* decoding
  (decompression-bomb guard, `MAX_PIXELS`), plus a cap on absurd sides / aspect ratios;
* large JPEGs are decoded at a reduced scale by libjpeg (`IMREAD_REDUCED_COLOR_*`), so a 48 MP photo never
  materialises at full size;
* images with transparency are composited on white (a transparent PNG would otherwise turn black).
"""

from __future__ import annotations

import base64
import io
import logging
import warnings
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

from stepcheck.config import get_settings
from stepcheck.errors import StepCheckError

log = logging.getLogger(__name__)

MAX_PIXELS = 64_000_000  # covers 48-50 MP phone sensors; anything larger is treated as a decompression bomb
MAX_SIDE_PX = 20_000
MAX_ASPECT = 25.0
ALLOWED_FORMATS = ("JPEG", "MPO", "PNG", "WEBP", "BMP", "TIFF", "GIF")
_CV2_FORMATS = {"JPEG", "MPO", "PNG", "WEBP", "BMP", "TIFF"}
_EXIF_ORIENTATION = 0x0112
_HEIF_BRANDS = (b"heic", b"heix", b"hevc", b"hevx", b"heim", b"heis", b"mif1", b"msf1", b"avif")

_RETAKE = "Take the photo again, or save it as a JPG or PNG and upload that."


@dataclass
class LoadedImage:
    """A decoded, upright, size-normalized image. All bounding boxes refer to this image."""

    array: np.ndarray  # uint8 BGR, shape (height, width, 3)
    width: int
    height: int
    original_bytes: int
    original_width: int = 0  # upright size before downscaling (0 if unknown)
    original_height: int = 0

    def to_jpeg_data_url(self, quality: int = 85) -> str:
        """Encode as a base64 `data:image/jpeg` URL (for the frontend preview)."""
        q = int(min(100, max(1, quality)))
        ok, buf = cv2.imencode(".jpg", self.array, [cv2.IMWRITE_JPEG_QUALITY, q])
        if not ok:  # pragma: no cover - cv2 only fails on invalid arrays
            raise StepCheckError("internal_error", "Could not encode the image preview.")
        return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _unreadable(message: str, reason: str, user_action: str = _RETAKE, **details: object) -> StepCheckError:
    return StepCheckError("image_unreadable", message, user_action=user_action, details={"reason": reason, **details})


def _allowed_formats() -> list[str]:
    """Allowlisted formats that this Pillow build registers (plugins load lazily, so init first)."""
    Image.init()
    return [f for f in ALLOWED_FORMATS if f in Image.OPEN]


def _looks_like_heif(data: bytes) -> bool:
    return len(data) >= 12 and data[4:8] == b"ftyp" and data[8:12] in _HEIF_BRANDS


def _apply_orientation(arr: np.ndarray, orientation: int) -> np.ndarray:
    """Apply an EXIF orientation tag (1..8) so the image is upright, matching PIL's `exif_transpose`."""
    if orientation == 2:
        return cv2.flip(arr, 1)
    if orientation == 3:
        return cv2.rotate(arr, cv2.ROTATE_180)
    if orientation == 4:
        return cv2.flip(arr, 0)
    if orientation == 5:
        return np.ascontiguousarray(arr.transpose(1, 0, 2))
    if orientation == 6:
        return cv2.rotate(arr, cv2.ROTATE_90_CLOCKWISE)
    if orientation == 7:
        return cv2.rotate(np.ascontiguousarray(arr.transpose(1, 0, 2)), cv2.ROTATE_180)
    if orientation == 8:
        return cv2.rotate(arr, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return arr


def _read_orientation(pil: Image.Image) -> int:
    try:
        value = int(pil.getexif().get(_EXIF_ORIENTATION, 1))
    except Exception:  # corrupt EXIF must never block an otherwise fine photo
        return 1
    return value if 1 <= value <= 8 else 1


def _has_alpha(pil: Image.Image) -> bool:
    return pil.mode in ("RGBA", "LA", "PA", "RGBa", "La") or (pil.mode == "P" and "transparency" in pil.info)


def _decode_with_pil(pil: Image.Image) -> np.ndarray:
    """Decode via Pillow (fallback path; handles alpha, palettes, CMYK, 16-bit, GIF first frame)."""
    pil.seek(0)
    if _has_alpha(pil):
        rgba = pil.convert("RGBA")
        canvas = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        canvas.alpha_composite(rgba)
        rgb = canvas.convert("RGB")
    else:
        rgb = pil.convert("RGB")
    return cv2.cvtColor(np.asarray(rgb, dtype=np.uint8), cv2.COLOR_RGB2BGR)


def _reduced_flag(longest: int, target: int) -> int:
    """Largest libjpeg reduction (1/2, 1/4, 1/8) that still leaves at least `target` pixels."""
    for factor, flag in ((8, cv2.IMREAD_REDUCED_COLOR_8), (4, cv2.IMREAD_REDUCED_COLOR_4), (2, cv2.IMREAD_REDUCED_COLOR_2)):
        if longest // factor >= target:
            return flag
    return cv2.IMREAD_COLOR


def load_image(data: bytes) -> LoadedImage:
    """Decode upload bytes into an upright BGR image with longest side <= settings.max_image_side."""
    settings = get_settings()
    if not isinstance(data, (bytes, bytearray, memoryview)) or len(data) == 0:
        raise _unreadable("The upload was empty.", "empty", "Choose a photo of your work and try again.")
    data = bytes(data)
    n_bytes = len(data)
    if n_bytes > settings.max_image_bytes:
        limit_mb = settings.max_image_bytes / (1024 * 1024)
        raise _unreadable(
            f"This photo file is too large (limit {limit_mb:.0f} MB).",
            "too_large",
            "Use a lower camera resolution, or crop the photo to just your working, and upload again.",
            bytes=n_bytes,
            limit=settings.max_image_bytes,
        )
    if _looks_like_heif(data):
        raise _unreadable(
            "This looks like a HEIC/HEIF photo, which we can't open yet.",
            "unsupported_format",
            "Export it as JPG (on iPhone: Settings > Camera > Formats > Most Compatible), or use the camera button.",
        )

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            pil = Image.open(io.BytesIO(data), formats=_allowed_formats())
            width0, height0 = pil.size
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise _unreadable("This image has far too many pixels to process.", "too_many_pixels") from exc
    except Exception as exc:  # UnidentifiedImageError, OSError, SyntaxError, ... : untrusted bytes
        raise _unreadable(
            "We couldn't open that file as a photo.", "not_an_image", "Upload a JPG or PNG photo of your work."
        ) from exc

    if width0 < 1 or height0 < 1 or width0 > MAX_SIDE_PX or height0 > MAX_SIDE_PX or width0 * height0 > MAX_PIXELS:
        raise _unreadable(
            "This image is far too large to process.", "too_many_pixels", width=width0, height=height0
        )
    if max(width0, height0) / min(width0, height0) > MAX_ASPECT:
        raise _unreadable(
            "This image has an unusual shape (a very thin strip).",
            "bad_aspect",
            "Take a normal photo that shows your working.",
            width=width0,
            height=height0,
        )

    orientation = _read_orientation(pil)
    arr: np.ndarray | None = None
    if pil.format in _CV2_FORMATS and not _has_alpha(pil):
        flags = cv2.IMREAD_IGNORE_ORIENTATION | _reduced_flag(max(width0, height0), settings.max_image_side)
        arr = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), flags)
    if arr is None:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", Image.DecompressionBombWarning)
                arr = _decode_with_pil(pil)
        except Exception as exc:
            raise _unreadable(
                "The photo file seems to be damaged or incomplete.", "corrupt", "Take the photo again and re-upload it."
            ) from exc
    if arr.ndim == 2:
        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    if arr.dtype != np.uint8:  # pragma: no cover - IMREAD_COLOR always yields uint8
        arr = cv2.convertScaleAbs(arr)

    arr = _apply_orientation(arr, orientation)
    up_w, up_h = (height0, width0) if orientation in (5, 6, 7, 8) else (width0, height0)
    h, w = arr.shape[:2]
    longest = max(h, w)
    if longest > settings.max_image_side:
        scale = settings.max_image_side / longest
        new_size = (max(1, round(w * scale)), max(1, round(h * scale)))
        arr = cv2.resize(arr, new_size, interpolation=cv2.INTER_AREA)
    arr = np.ascontiguousarray(arr)
    h, w = arr.shape[:2]
    log.debug("loaded image %dx%d (upright original %dx%d, orientation %d)", w, h, up_w, up_h, orientation)
    return LoadedImage(
        array=arr, width=w, height=h, original_bytes=n_bytes, original_width=up_w, original_height=up_h
    )
