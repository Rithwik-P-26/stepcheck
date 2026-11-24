"""Registry of the free (OFL-1.1) handwriting fonts used to synthesize SYNTHETIC homework pages.

Fonts and licences live in `evals/data/fonts/`; provenance is recorded in `sources.json` there.
Every font is normalized by its measured digit height and natural stroke width so that one
"hand" can switch fonts without changing apparent size or pen thickness.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT_DIR = Path(__file__).resolve().parents[1] / "data" / "fonts"
_REF_SIZE = 200


@dataclass(frozen=True)
class FontInfo:
    """One handwriting font plus metrics measured at a reference size."""

    name: str
    path: Path
    pool: str  # "main" (all styles) or "scrawl" (messy style only)
    digit_h_ref: float  # mean ink height of the digits 0-9 at _REF_SIZE px
    stroke_ref: float  # estimated stroke width (px) at _REF_SIZE px
    missing: frozenset[str]  # characters the font has no glyph for

    def size_for_digit_height(self, digit_h: float) -> int:
        """Font pixel size that makes digits `digit_h` px tall."""
        return max(4, int(round(_REF_SIZE * digit_h / self.digit_h_ref)))

    def stroke_at(self, size_px: int) -> float:
        """Natural stroke width at a given font size."""
        return self.stroke_ref * size_px / _REF_SIZE


def _render_mask(font: ImageFont.FreeTypeFont, text: str) -> np.ndarray:
    l, t, r, b = font.getbbox(text, anchor="ls")
    w, h = max(1, r - l + 4), max(1, b - t + 4)
    im = Image.new("L", (w, h), 0)
    ImageDraw.Draw(im).text((2 - l, 2 - t), text, font=font, fill=255, anchor="ls")
    return np.asarray(im)


def _stroke_width(mask: np.ndarray) -> float:
    """Approximate stroke width as 2 * area / perimeter (good for thin monoline strokes)."""
    binary = (mask > 127).astype(np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    perim = sum(cv2.arcLength(c, True) for c in contours)
    area = float(binary.sum())
    return 2.0 * area / perim if perim > 0 else 1.0


def _missing_chars(font: ImageFont.FreeTypeFont, chars: str) -> frozenset[str]:
    notdef = bytes(font.getmask("\U000f0000"))
    out = set()
    for c in chars:
        m = font.getmask(c)
        if m.size[0] == 0 or bytes(m) == notdef:
            out.add(c)
    return frozenset(out)


_PROBE = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ+-=()[]<>/.,:|!?'×÷±·π"


@lru_cache(maxsize=None)
def load_fonts() -> tuple[FontInfo, ...]:
    """Load and measure every font listed in `sources.json` (cached)."""
    meta = json.loads((FONT_DIR / "sources.json").read_text())
    infos = []
    for entry in meta["fonts"]:
        path = FONT_DIR / entry["file"]
        if not path.exists() or not (FONT_DIR / entry["licence"]).exists():
            continue
        font = ImageFont.truetype(str(path), _REF_SIZE)
        heights = []
        for d in "0123456789":
            l, t, r, b = font.getbbox(d, anchor="ls")
            heights.append(b - t)
        digit_h = float(np.mean(heights))
        stroke = _stroke_width(_render_mask(font, "0123456789"))
        infos.append(
            FontInfo(
                name=entry["name"],
                path=path,
                pool=entry.get("pool", "main"),
                digit_h_ref=digit_h,
                stroke_ref=stroke,
                missing=_missing_chars(font, _PROBE),
            )
        )
    if not infos:
        raise FileNotFoundError(f"no handwriting fonts found under {FONT_DIR}")
    return tuple(infos)


def fonts_in_pool(pool: str) -> list[FontInfo]:
    """Fonts of one pool, sorted by name for deterministic selection."""
    return sorted((f for f in load_fonts() if f.pool == pool), key=lambda f: f.name)


def font_by_name(name: str) -> FontInfo:
    for f in load_fonts():
        if f.name == name:
            return f
    raise KeyError(name)


@lru_cache(maxsize=64)
def truetype(path: str, size: int) -> ImageFont.FreeTypeFont:
    """Cached PIL font object."""
    return ImageFont.truetype(path, size)


@lru_cache(maxsize=8192)
def glyph_mask(path: str, size: int, char: str) -> tuple[np.ndarray, int, int]:
    """Ink mask of one character: (uint8 mask, left x, top y) relative to the pen origin on the baseline."""
    font = truetype(path, size)
    l, t, r, b = font.getbbox(char, anchor="ls")
    pad = 2
    w, h = max(1, r - l + 2 * pad), max(1, b - t + 2 * pad)
    im = Image.new("L", (w, h), 0)
    ImageDraw.Draw(im).text((pad - l, pad - t), char, font=font, fill=255, anchor="ls")
    arr = np.asarray(im)
    ys, xs = np.nonzero(arr > 8)
    if len(xs) == 0:
        return np.zeros((1, 1), np.uint8), 0, 0
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    crop = np.ascontiguousarray(arr[y0:y1, x0:x1])
    return crop, int(x0 - pad + l), int(y0 - pad + t)
