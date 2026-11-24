"""Composes SYNTHETIC handwritten homework pages in four styles with exact ground-truth line boxes.

Styles: `clean` (scan-like white paper, dark ink), `messy` (pencil, strong jitter, uneven spacing, rare
strike-throughs, eraser smudges), `notebook` (ruled paper with margin line, slight skew), `photo` (notebook
plus phone-photo effects: perspective, desk background, uneven light and shadow, blur, noise, JPEG).
Line boxes are measured from each line's own ink mask after every geometric transform.
"""

from __future__ import annotations

import dataclasses
import io
import math
from dataclasses import dataclass, field

import cv2
import numpy as np
from PIL import Image

from evals.render.fonts import FontInfo, fonts_in_pool
from evals.render.hand import INK_THRESHOLD, Hand, LineInk, render_math_line, render_text_line

STYLES: tuple[str, ...] = ("clean", "messy", "notebook", "photo")


@dataclass(frozen=True)
class PageLine:
    kind: str  # "header" | "math" | "prose"
    text: str


@dataclass
class RenderResult:
    image: np.ndarray  # uint8 RGB
    boxes: list[dict[str, float]]  # normalized {x, y, w, h}, one per line, top to bottom
    kinds: list[str]
    texts: list[str]
    meta: dict = field(default_factory=dict)
    jpeg_quality: int = 88

    def jpeg_bytes(self) -> bytes:
        buf = io.BytesIO()
        Image.fromarray(self.image).save(buf, format="JPEG", quality=self.jpeg_quality, optimize=True)
        return buf.getvalue()


class LayoutError(RuntimeError):
    """The page could not be laid out within the retry budget."""


# ---- writer sampling --------------------------------------------------------------------------


def sample_hand(case_rng: np.random.Generator, style: str, style_rng: np.random.Generator,
                font: FontInfo | None = None) -> Hand:
    """Writer for one case. Font and personal traits come from the case seed; the style adds its own."""
    pool = fonts_in_pool("main")
    base_font = font or pool[int(case_rng.integers(0, len(pool)))]
    slant = float(case_rng.normal(0.06, 0.07))
    spacing = float(case_rng.uniform(0.85, 1.25))
    pen = float(case_rng.uniform(0.06, 0.095))
    if style == "messy":
        scrawl = fonts_in_pool("scrawl")
        if scrawl and style_rng.random() < 0.25:
            base_font = scrawl[0]
        return Hand(font=base_font, digit_h=float(style_rng.uniform(42, 62)), slant=slant + float(style_rng.normal(0, 0.05)),
                    rot_sigma=3.0, scale_sigma=0.07, shear_sigma=0.05, elastic=0.03, baseline_sigma=0.05,
                    baseline_wave=0.06, line_slope_sigma=0.9, line_scale_sigma=0.07, spacing=spacing,
                    spacing_sigma=0.45, pen_ratio=pen, wobble=0.035, pressure_min=0.55, pencil=True,
                    frac_scale=float(style_rng.uniform(0.8, 0.95)))
    digit_h = float(style_rng.uniform(44, 64))
    return Hand(font=base_font, digit_h=digit_h, slant=slant, rot_sigma=2.2, scale_sigma=0.045, shear_sigma=0.035,
                elastic=0.022, baseline_sigma=0.035, baseline_wave=0.035, line_slope_sigma=0.5,
                line_scale_sigma=0.035, spacing=spacing, spacing_sigma=0.22, pen_ratio=pen, wobble=0.022,
                pressure_min=0.72, pencil=False, frac_scale=float(style_rng.uniform(0.82, 0.95)))


# ---- paper ------------------------------------------------------------------------------------


def _smooth_noise(rng: np.random.Generator, h: int, w: int, cell: int, amp: float) -> np.ndarray:
    g = rng.normal(0, 1, (max(2, h // cell), max(2, w // cell))).astype(np.float32)
    return cv2.resize(g, (w, h), interpolation=cv2.INTER_CUBIC) * amp


def make_paper(rng: np.random.Generator, h: int, w: int, tint: tuple[float, float, float]) -> np.ndarray:
    """Off-white paper with fibre-scale grain and low-frequency unevenness (float32 RGB 0..255)."""
    base = np.empty((h, w, 3), np.float32)
    base[:] = tint
    lum = _smooth_noise(rng, h, w, 120, 2.0) + _smooth_noise(rng, h, w, 6, 1.0)
    lum += rng.normal(0, 1.2, (h, w)).astype(np.float32)
    return np.clip(base + lum[..., None], 0, 255)


@dataclass
class Ruling:
    spacing: float
    first_y: float
    margin_x: float | None
    color: tuple[float, float, float]
    alpha: float


def draw_ruling(paper: np.ndarray, rng: np.random.Generator, r: Ruling) -> None:
    """Blue horizontal rules and a red margin line, slightly uneven like printed notebook paper."""
    h, w = paper.shape[:2]
    layer = np.zeros((h * 2, w * 2), np.uint8)
    y = r.first_y
    while y < h:
        yy = int(round(y * 2))
        cv2.line(layer, (0, yy), (w * 2, yy + int(rng.normal(0, 1))), 255, 2, cv2.LINE_AA)
        y += r.spacing
    ink = cv2.resize(layer, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    ink *= r.alpha * (0.85 + 0.15 * rng.random((h, w)).astype(np.float32))
    col = np.array(r.color, np.float32)
    paper[:] = paper * (1 - ink[..., None]) + col * ink[..., None]
    if r.margin_x is not None:
        layer = np.zeros((h, w * 2), np.uint8)
        xx = int(round(r.margin_x * 2))
        cv2.line(layer, (xx, 0), (xx + int(rng.normal(0, 2)), h), 255, 3, cv2.LINE_AA)
        m = cv2.resize(layer, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0 * 0.55
        red = np.array((222.0, 110.0, 120.0), np.float32)
        paper[:] = paper * (1 - m[..., None]) + red * m[..., None]


def draw_holes(paper: np.ndarray, rng: np.random.Generator, x: float) -> None:
    """Binder holes along the left edge (they show the desk/shadow through the paper)."""
    h, w = paper.shape[:2]
    r = int(rng.uniform(14, 20))
    for frac in (0.12, 0.5, 0.88):
        cy = int(h * frac + rng.normal(0, 6))
        if 0 < cy < h:
            cv2.circle(paper, (int(x), cy), r, (150, 148, 145), -1, cv2.LINE_AA)
            cv2.circle(paper, (int(x) + 2, cy + 2), r - 3, (110, 108, 105), -1, cv2.LINE_AA)


# ---- page layout ------------------------------------------------------------------------------


@dataclass
class Placed:
    ink: LineInk
    x: int  # top-left of ink.cov in page px
    y: int
    kind: str
    text: str


def _render_lines(lines: list[PageLine], hand: Hand, rng: np.random.Generator, messy: bool,
                  strike_line: int | None, mark: tuple[int, str] | None) -> list[LineInk]:
    out = []
    for i, ln in enumerate(lines):
        scale = 1.0 + float(rng.normal(0, hand.line_scale_sigma))
        if ln.kind == "math":
            out.append(render_math_line(ln.text, hand, rng, messy=messy, strike=(i == strike_line), scale=scale,
                                        mark=mark[1] if mark and mark[0] == i else None))
        else:
            out.append(render_text_line(ln.text, hand, rng, messy=messy, scale=scale * (0.92 if ln.kind == "header" else 1.0)))
    return out


def layout_page(lines: list[PageLine], hand: Hand, rng: np.random.Generator, style: str, width: int,
                ruling: Ruling | None) -> tuple[list[Placed], int, int | None, tuple[int, str] | None]:
    """Place rendered lines. Returns placements, needed height, struck-through line, answer mark."""
    messy = style == "messy"
    strike_line = None
    math_idx = [i for i, ln in enumerate(lines) if ln.kind == "math"]
    if messy and len(math_idx) > 1 and rng.random() < 0.18:
        strike_line = math_idx[1 + int(rng.integers(0, len(math_idx) - 1))]
    mark = None
    if len(math_idx) > 1 and rng.random() < 0.15:
        mark = (math_idx[-1], "box" if rng.random() < 0.65 else "underline")
    inks = _render_lines(lines, hand, rng, messy, strike_line, mark)
    H = hand.digit_h
    if ruling is not None:
        left = ruling.margin_x + rng.uniform(14, 50) if ruling.margin_x is not None else rng.uniform(50, 120)
    else:
        left = rng.uniform(55, 190)
    align_eq = (not messy) and rng.random() < 0.35
    anchors = [ink.anchor_x for ln, ink in zip(lines, inks) if ln.kind == "math" and ink.anchor_x is not None]
    eq_col = left + max(anchors) if (align_eq and anchors) else None
    placed: list[Placed] = []
    prev_bottom = -1e9
    prev_base = None
    rule_idx = int(rng.integers(1, 3)) if ruling is not None else 0
    top_margin = rng.uniform(45, 150)
    min_gap = max(0.28 * H, 12.0)
    for i, (ln, ink) in enumerate(zip(lines, inks)):
        top, bottom = ink.top, ink.bottom
        if ruling is not None:
            # baseline on a rule: skip rules until the ink clears the previous line
            while True:
                base = ruling.first_y + rule_idx * ruling.spacing + rng.normal(0, 0.04) * H - 0.05 * H
                if base + top >= prev_bottom + min_gap:
                    break
                rule_idx += 1
            rule_idx += 1
            if messy is False and rng.random() < 0.12:
                rule_idx += 1  # a skipped rule now and then
        else:
            if prev_base is None:
                base = top_margin - top
            else:
                lead = rng.uniform(1.25, 3.4) if messy else rng.uniform(1.55, 2.4)
                base = max(prev_base + lead * H, prev_bottom + min_gap - top)
        x = left + rng.normal(0, 22 if messy else 7)
        if messy and rng.random() < 0.2:
            x += rng.uniform(20, 90)
        if ln.kind == "header" and rng.random() < 0.3:
            x -= rng.uniform(0, 0.5) * (left - 20)
        if eq_col is not None and ln.kind == "math" and ink.anchor_x is not None:
            x = eq_col - ink.anchor_x + rng.normal(0, 4)
        if x + ink.ink_x0 < 20:
            x = 20 - ink.ink_x0
        px = int(round(x - ink.origin_x))
        py = int(round(base - ink.origin_y))
        placed.append(Placed(ink, px, py, ln.kind, ln.text))
        prev_bottom = base + bottom
        prev_base = base
    max_right = max(p.x + p.ink.cov.shape[1] for p in placed)
    if max_right > width - 15:
        raise LayoutError(f"line too wide: {max_right} > {width}")
    return placed, int(prev_bottom), strike_line, mark


# ---- compositing and effects ------------------------------------------------------------------


def _ink_layer(placed: list[Placed], h: int, w: int) -> np.ndarray:
    cov = np.zeros((h, w), np.float32)
    for p in placed:
        ch, cw = p.ink.cov.shape
        y0, x0 = max(0, p.y), max(0, p.x)
        y1, x1 = min(h, p.y + ch), min(w, p.x + cw)
        if y1 <= y0 or x1 <= x0:
            continue
        sub = p.ink.cov[y0 - p.y:y1 - p.y, x0 - p.x:x1 - p.x]
        np.maximum(cov[y0:y1, x0:x1], sub, out=cov[y0:y1, x0:x1])
    return cov


def _line_masks(placed: list[Placed], h: int, w: int) -> list[np.ndarray]:
    masks = []
    for p in placed:
        m = np.zeros((h, w), np.uint8)
        ch, cw = p.ink.cov.shape
        y0, x0 = max(0, p.y), max(0, p.x)
        y1, x1 = min(h, p.y + ch), min(w, p.x + cw)
        if y1 > y0 and x1 > x0:
            m[y0:y1, x0:x1] = (p.ink.cov[y0 - p.y:y1 - p.y, x0 - p.x:x1 - p.x] * 255).astype(np.uint8)
        masks.append(m)
    return masks


def _boxes_from_masks(masks: list[np.ndarray]) -> list[tuple[int, int, int, int]] | None:
    """Tight ink boxes (x0, y0, x1, y1) exclusive; None if a line vanished."""
    out = []
    thr = int(INK_THRESHOLD * 255)
    for m in masks:
        rows = np.nonzero((m >= thr).any(axis=1))[0]
        cols = np.nonzero((m >= thr).any(axis=0))[0]
        if len(rows) == 0:
            return None
        out.append((int(cols.min()), int(rows.min()), int(cols.max()) + 1, int(rows.max()) + 1))
    return out


def _valid_boxes(boxes: list[tuple[int, int, int, int]] | None, h: int, w: int, border: int = 3) -> bool:
    if boxes is None:
        return False
    for i, (x0, y0, x1, y1) in enumerate(boxes):
        if x0 < border or y0 < border or x1 > w - border or y1 > h - border:
            return False
        if i and boxes[i - 1][3] > y0:  # strictly separated, top to bottom
            return False
    return True


def _rotation_homography(w: int, h: int, deg: float) -> np.ndarray:
    M = cv2.getRotationMatrix2D((w / 2, h / 2), deg, 1.0)
    return np.vstack([M, [0, 0, 1]])


def _desk(rng: np.random.Generator, h: int, w: int, kind: int | None = None) -> np.ndarray:
    """Desk / table background behind a photographed page (0 wood, 1 grey laminate, 2 dark mat)."""
    kind = int(rng.integers(0, 3)) if kind is None else kind
    if kind == 0:  # wood
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        warp = _smooth_noise(rng, h, w, 400, 1.2) + 0.8 * np.sin(yy * rng.uniform(0.003, 0.008))
        freq = rng.uniform(0.03, 0.06)
        grain = np.sin(xx * freq + warp) * 0.5 + 0.5
        streak = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), sigmaX=0.7, sigmaY=30)
        streak /= streak.std() + 1e-6
        base = np.array(rng.choice([(120, 82, 50), (150, 108, 70), (95, 65, 42)]), np.float32)
        img = base * (0.85 + 0.18 * grain[..., None] + 0.07 * streak[..., None])
    elif kind == 1:  # grey laminate
        g = float(rng.uniform(70, 150))
        img = np.full((h, w, 3), g, np.float32) + _smooth_noise(rng, h, w, 60, 8.0)[..., None]
    else:  # dark fabric / desk mat
        img = np.full((h, w, 3), (45, 52, 62), np.float32) * rng.uniform(0.7, 1.3)
        img += _smooth_noise(rng, h, w, 3, 6.0)[..., None]
    img += rng.normal(0, 3, (h, w, 1)).astype(np.float32)
    return np.clip(img, 0, 255)


def _lighting(rng: np.random.Generator, h: int, w: int) -> np.ndarray:
    """Multiplicative light field: directional gradient, vignette, optional soft shadow."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    a = rng.uniform(0, 2 * math.pi)
    d = ((xx - w / 2) * math.cos(a) + (yy - h / 2) * math.sin(a)) / max(w, h)
    light = 1.0 - rng.uniform(0.08, 0.3) * (d + 0.5)
    r = np.hypot((xx - w / 2) / w, (yy - h / 2) / h)
    light *= 1.0 - rng.uniform(0.05, 0.22) * (r / 0.7) ** 2
    if rng.random() < 0.55:  # soft shadow of the phone / hand from one side
        mask = np.zeros((h, w), np.uint8)
        side = rng.integers(0, 4)
        depth = rng.uniform(0.12, 0.35)
        pts = {
            0: [(0, 0), (int(w * depth), 0), (int(w * depth * rng.uniform(0.5, 1.5)), h), (0, h)],
            1: [(w, 0), (w - int(w * depth), 0), (w - int(w * depth * rng.uniform(0.5, 1.5)), h), (w, h)],
            2: [(0, h), (0, h - int(h * depth)), (w, h - int(h * depth * rng.uniform(0.5, 1.5))), (w, h)],
            3: [(0, 0), (w, 0), (w, int(h * depth * 0.6)), (0, int(h * depth * rng.uniform(0.3, 0.9)))],
        }[int(side)]
        cv2.fillPoly(mask, [np.array(pts, np.int32)], 255)
        soft = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (0, 0), max(h, w) * rng.uniform(0.04, 0.09))
        light *= 1.0 - rng.uniform(0.15, 0.38) * soft
    return light.astype(np.float32)


def _finish_photo(rgb: np.ndarray, rng: np.random.Generator, blur: bool = True) -> np.ndarray:
    """Phone-camera look: light field, colour cast, optional glare, lens/shake blur, noise, JPEG."""
    h, w = rgb.shape[:2]
    out = rgb * _lighting(rng, h, w)[..., None]
    cast = np.array([1 + rng.normal(0.01, 0.02), 1 + rng.normal(0, 0.01), 1 + rng.normal(-0.015, 0.025)], np.float32)
    out = out * cast * rng.uniform(0.9, 1.04)
    if rng.random() < 0.2:  # soft glare from a lamp / window
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        cx, cy, r = rng.uniform(0.2, 0.8) * w, rng.uniform(0.2, 0.8) * h, rng.uniform(0.12, 0.3) * max(h, w)
        glare = np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * r * r))) * rng.uniform(0.15, 0.35)
        out = out + (255.0 - out) * glare[..., None]
    sigma = rng.uniform(0.55, 1.25)
    if blur:
        out = cv2.GaussianBlur(out, (0, 0), sigma)
    if blur and rng.random() < 0.25:  # slight hand-shake blur
        k = int(rng.integers(3, 6))
        ker = np.zeros((k, k), np.float32)
        ker[k // 2, :] = 1.0 / k
        rot = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), rng.uniform(0, 180), 1.0)
        ker = cv2.warpAffine(ker, rot, (k, k))
        ker /= ker.sum()
        out = cv2.filter2D(out, -1, ker)
    lum = out.mean(axis=2, keepdims=True)
    noise = rng.normal(0, 1, (h, w, 1)).astype(np.float32) * rng.uniform(2.5, 6.0) * (0.6 + 0.4 * lum / 255.0)
    noise = noise + rng.normal(0, 1.2, (h, w, 3)).astype(np.float32)
    out = np.clip(out + noise, 0, 255).astype(np.uint8)
    # in-camera JPEG pass (the final save compresses again)
    buf = io.BytesIO()
    Image.fromarray(out).save(buf, format="JPEG", quality=int(rng.integers(70, 90)))
    return np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB")).copy()


def _ink_color(style: str, rng: np.random.Generator) -> tuple[np.ndarray, float]:
    if style == "messy":
        g = rng.uniform(50, 90)
        return np.array([g, g + 2, g + 8], np.float32), float(rng.uniform(0.85, 0.95))
    if style == "clean":
        if rng.random() < 0.7:
            return np.array(rng.uniform(15, 40, 3), np.float32), 0.97
        return np.array([20, 30, rng.uniform(80, 110)], np.float32), 0.97
    if rng.random() < 0.6:  # blue ballpoint
        return np.array([rng.uniform(15, 40), rng.uniform(35, 60), rng.uniform(120, 165)], np.float32), 0.93
    return np.array(rng.uniform(20, 45, 3), np.float32), 0.95


def _smudges(paper: np.ndarray, rng: np.random.Generator, placed: list[Placed]) -> None:
    """Faint eraser smudges near some lines (well below the ink threshold)."""
    h, w = paper.shape[:2]
    for _ in range(int(rng.integers(1, 3))):
        p = placed[int(rng.integers(0, len(placed)))]
        cx = p.x + rng.uniform(0.1, 0.9) * p.ink.cov.shape[1]
        cy = p.y + rng.uniform(0.2, 0.8) * p.ink.cov.shape[0]
        m = np.zeros((h, w), np.float32)
        cv2.ellipse(m, (int(cx), int(cy)), (int(rng.uniform(40, 110)), int(rng.uniform(12, 30))),
                    rng.uniform(-20, 20), 0, 360, 1.0, -1)
        m = cv2.GaussianBlur(m, (0, 0), 12) * rng.uniform(0.04, 0.08)
        paper *= (1 - m[..., None] * 0.9)


def render_page(lines: list[PageLine], style: str, case_seed: int, style_seed: int,
                max_attempts: int = 8) -> RenderResult:
    """Render one SYNTHETIC page. Deterministic for (lines, style, case_seed, style_seed)."""
    if style not in STYLES:
        raise ValueError(f"unknown style {style!r}")
    last_err: Exception | None = None
    shrink = 1.0
    for attempt in range(max_attempts):
        case_rng = np.random.default_rng([case_seed, 0])
        rng = np.random.default_rng([style_seed, attempt])
        hand = sample_hand(case_rng, style, rng)
        if shrink != 1.0:
            hand = dataclasses.replace(hand, digit_h=hand.digit_h * shrink)
        try:
            return _render_attempt(lines, style, hand, rng, geo_scale=1.0 / (1 + attempt))
        except LayoutError as e:
            last_err = e
            shrink *= 0.88
    raise LayoutError(f"could not lay out page after {max_attempts} attempts: {last_err}")


def _render_attempt(lines: list[PageLine], style: str, hand: Hand, rng: np.random.Generator,
                    geo_scale: float) -> RenderResult:
    width = int(rng.uniform(1050, 1300))
    ruling = None
    if style in ("notebook", "photo"):
        spacing = hand.digit_h / rng.uniform(0.58, 0.74)
        ruling = Ruling(spacing=spacing, first_y=rng.uniform(1.4, 2.4) * spacing,
                        margin_x=width * rng.uniform(0.1, 0.15),
                        color=(float(rng.uniform(110, 150)), float(rng.uniform(160, 190)), float(rng.uniform(215, 235))),
                        alpha=float(rng.uniform(0.45, 0.7)))
    placed, content_bottom, strike_line, mark = layout_page(lines, hand, rng, style, width, ruling)
    min_h, max_h = int(width * rng.uniform(0.6, 1.3)), int(width * 1.45)
    height = max(min_h, content_bottom + int(rng.uniform(70, 420)))
    if height > max_h:
        raise LayoutError("page too tall")
    if style == "clean":
        paper = make_paper(rng, height, width, tuple(rng.uniform(246, 254, 1).repeat(3)))
    elif style == "messy":
        t = rng.uniform(238, 250)
        paper = make_paper(rng, height, width, (t, t, t - rng.uniform(0, 6)))
        if rng.random() < 0.5:
            _smudges(paper, rng, placed)
    else:
        t = rng.uniform(240, 252)
        paper = make_paper(rng, height, width, (t, t - 1, t - rng.uniform(3, 10)))
        assert ruling is not None
        draw_ruling(paper, rng, ruling)
        if rng.random() < 0.35:
            draw_holes(paper, rng, x=rng.uniform(22, 40))
    ink_rgb, opacity = _ink_color(style, rng)
    cov = _ink_layer(placed, height, width) * opacity
    page = paper * (1 - cov[..., None]) + ink_rgb * cov[..., None]
    masks = _line_masks(placed, height, width)
    if style == "photo":
        img, boxes = _photo_geometry(page, masks, rng, geo_scale)
        img = _finish_photo(img, rng)
        quality = int(rng.integers(60, 82))
    else:
        deg = {"clean": 0.4, "messy": 0.9, "notebook": 1.2}[style] * geo_scale
        Hm = _rotation_homography(width, height, float(rng.uniform(-deg, deg)))
        img = cv2.warpPerspective(page, Hm, (width, height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        boxes = _boxes_from_masks([cv2.warpPerspective(m, Hm, (width, height), flags=cv2.INTER_LINEAR) for m in masks])
        if not _valid_boxes(boxes, height, width):
            raise LayoutError("boxes overlap or leave the page after rotation")
        if style == "clean":
            img = cv2.GaussianBlur(img, (0, 0), 0.45) + rng.normal(0, 1.5, img.shape).astype(np.float32)
        else:
            img = cv2.GaussianBlur(img, (0, 0), 0.4)
        img = np.clip(img, 0, 255).astype(np.uint8)
        quality = {"clean": 90, "messy": 87, "notebook": 86}[style]
    assert boxes is not None
    h, w = img.shape[:2]
    norm = [{"x": x0 / w, "y": y0 / h, "w": (x1 - x0) / w, "h": (y1 - y0) / h} for x0, y0, x1, y1 in boxes]
    meta = {"font": hand.font.name, "digit_h": round(hand.digit_h, 1), "width": w, "height": h,
            "strikethrough_line": strike_line, "answer_mark": None if mark is None else {"line": mark[0], "kind": mark[1]}}
    return RenderResult(image=img, boxes=norm, kinds=[p.kind for p in placed], texts=[p.text for p in placed],
                        meta=meta, jpeg_quality=quality)


def _photo_geometry(page: np.ndarray, masks: list[np.ndarray], rng: np.random.Generator,
                    geo_scale: float) -> tuple[np.ndarray, list[tuple[int, int, int, int]]]:
    """Place the page on a desk with a perspective homography; returns the frame and line boxes."""
    ph, pw = page.shape[:2]
    for _ in range(6):
        portrait = ph >= pw * 0.9
        fw, fh = (1200, 1600) if portrait else (1600, 1200)
        fill = rng.uniform(0.86, 1.06)
        s = min(fw / pw, fh / ph) * fill
        cx, cy = fw / 2 + rng.normal(0, 0.03) * fw, fh / 2 + rng.normal(0, 0.03) * fh
        deg = float(np.clip(rng.normal(0, 1.4), -2.8, 2.8)) * geo_scale
        th = math.radians(deg)
        src = np.array([[0, 0], [pw, 0], [pw, ph], [0, ph]], np.float32)
        dst = []
        for x, y in src:
            dx, dy = (x - pw / 2) * s, (y - ph / 2) * s
            dst.append([cx + dx * math.cos(th) - dy * math.sin(th), cy + dx * math.sin(th) + dy * math.cos(th)])
        dst = np.array(dst, np.float32)
        persp = rng.normal(0, 0.022 * geo_scale, (4, 2)) * np.array([fw, fh])
        # keystone: top edge narrower or wider (phone tilted)
        k = rng.normal(0, 0.03 * geo_scale) * fw
        persp[0, 0] += k
        persp[1, 0] -= k
        dst = (dst + persp).astype(np.float32)
        Hm = cv2.getPerspectiveTransform(src, dst)
        mx, my = _bend_maps(rng, fw, fh, geo_scale)
        warped_masks = [cv2.remap(cv2.warpPerspective(m, Hm, (fw, fh), flags=cv2.INTER_LINEAR), mx, my,
                                  cv2.INTER_LINEAR) for m in masks]
        boxes = _boxes_from_masks(warped_masks)
        if _valid_boxes(boxes, fh, fw, border=8):
            break
        geo_scale *= 0.6
    else:
        raise LayoutError("photo warp kept cutting or overlapping lines")
    assert boxes is not None
    desk = _desk(rng, fh, fw)
    paper = cv2.warpPerspective(page, Hm, (fw, fh), flags=cv2.INTER_LINEAR)
    pmask = cv2.warpPerspective(np.ones((ph, pw), np.float32), Hm, (fw, fh), flags=cv2.INTER_LINEAR)
    shadow = cv2.GaussianBlur(np.roll(pmask, (int(rng.uniform(4, 14)), int(rng.uniform(-8, 8))), axis=(0, 1)),
                              (0, 0), 9)
    desk *= (1 - 0.45 * shadow[..., None])
    frame = desk * (1 - pmask[..., None]) + paper * pmask[..., None]
    frame = cv2.remap(frame.astype(np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return frame, boxes


def _bend_maps(rng: np.random.Generator, w: int, h: int, geo_scale: float) -> tuple[np.ndarray, np.ndarray]:
    """Remap fields for a gently curved (not perfectly flat) page."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u, v = (xx - w / 2) / (w / 2), (yy - h / 2) / (h / 2)
    a, b = rng.normal(0, 7) * geo_scale, rng.normal(0, 5) * geo_scale
    return xx + b * (v ** 2 - 0.33), yy + a * (u ** 2 - 0.33)
