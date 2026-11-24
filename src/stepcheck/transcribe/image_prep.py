"""Optional reshaping of a line crop before it is sent to the vision model.

Measured with gemma4:12b through Ollama: the number of image tokens grows with the image area
(a 331x153 crop costs ~52 tokens, 649x300 ~86, 1298x600 ~266), so a small line crop is seen at a
very low effective resolution (e.g. a handwritten 5 read as S). Upscaling short crops to a fixed
height gives the encoder more tokens per glyph. Padding to a squarer aspect ratio and contrast
stretching were also tried. The default mode was chosen on the dev split
(docs/experiments/transcription/LOG.md).
"""

from __future__ import annotations

import io
import logging
from typing import Literal

from PIL import Image, ImageOps

log = logging.getLogger(__name__)

PrepMode = Literal["asis", "pad4", "enhance", "h200", "h300"]
DEFAULT_PREP: PrepMode = "h300"  # dev screening: exact 0.92 vs 0.89 as-is, same latency
PREP_MODES: tuple[str, ...] = ("asis", "pad4", "enhance", "h200", "h300")
_MIN_HEIGHT = 48
_MAX_SIDE = 3000


def _pad_to_aspect(im: Image.Image, max_aspect: float) -> Image.Image:
    w, h = im.size
    if w <= max_aspect * h:
        return im
    new_h = round(w / max_aspect)
    canvas = Image.new("RGB", (w, new_h), (255, 255, 255))
    canvas.paste(im, (0, (new_h - h) // 2))
    return canvas


def prepare_line_image(png: bytes, mode: PrepMode = DEFAULT_PREP) -> bytes:
    """Return the image bytes to send for one line crop. Falls back to the input on any error."""
    if mode == "asis":
        return png
    try:
        im = Image.open(io.BytesIO(png)).convert("RGB")
        w, h = im.size
        target_h = {"h200": 200, "h300": 300}.get(mode, _MIN_HEIGHT)
        if h < target_h:
            scale = target_h / h
            im = im.resize((max(1, int(w * scale)), target_h), Image.Resampling.LANCZOS)
        if mode == "pad4":
            im = _pad_to_aspect(im, 4.0)
        elif mode == "enhance":
            im = ImageOps.autocontrast(ImageOps.grayscale(im), cutoff=1).convert("RGB")
        if max(im.size) > _MAX_SIDE:
            im.thumbnail((_MAX_SIDE, _MAX_SIDE), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        return buf.getvalue()
    except (OSError, ValueError) as exc:  # undecodable crop: send it unchanged
        log.warning("could not reshape line crop (%s); sending as-is", exc)
        return png
