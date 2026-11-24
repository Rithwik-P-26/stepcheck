"""Synthetic notebook pages with known line boxes (SYNTHETIC data, for calibration and tests only).

Renders math lines from a tiny LaTeX-like markup with Pillow onto plain / ruled / graph paper, then applies
graded, photo-like degradations. Every line is rendered into its own mask, and geometric transforms are applied
to the masks too, so the ground-truth box of each line is exact (axis-aligned box of that line's ink).

Markup: plain characters, `\\frac{a}{b}`, `^{..}` / `^c`, `_{..}` / `_c`, `\\sqrt{..}`, `\\big(` / `\\big)`
(parentheses as tall as the line), `\\gap` (a wide blank, as when a student leaves space).
"""

from __future__ import annotations

import io
import random
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

Draw = Callable[[ImageDraw.ImageDraw, float, float], None]

_HANDWRITING_FONT_NAMES = (
    "Bradley Hand Bold.ttf", "Chalkboard.ttc", "ChalkboardSE.ttc", "Noteworthy.ttc", "MarkerFelt.ttc",
    "Comic Sans MS.ttf",
)
_FONT_DIRS = ("/System/Library/Fonts/Supplemental", "/System/Library/Fonts", "/Library/Fonts", "/usr/share/fonts")

SAMPLE_LINES: tuple[str, ...] = (
    r"2(x+3)=14",
    r"2x+6=14",
    r"x^{2}-5x+6=0",
    r"\frac{x+1}{2}=\frac{3}{4}",
    r"\sqrt{x+9}=5",
    r"3\gap x+2=11",
    r"\big(\frac{a}{b}\big)^{2}=\frac{a^{2}}{b^{2}}",
    r"2i+3=7i-1",
    r"x=\frac{11}{2}",
    r"y_{1}=4x^{3}-x",
)


# --------------------------------------------------------------------------------------------- fonts


def find_fonts(extra_dirs: tuple[str, ...] = ()) -> list[str | None]:
    """Font choices: None (Pillow's built-in scalable font) plus any handwriting-like fonts found locally."""
    found: list[str | None] = [None]
    for d in extra_dirs:  # e.g. evals/data/fonts: every font file in it
        p = Path(d)
        if p.is_dir():
            found.extend(str(f) for f in sorted(p.rglob("*")) if f.suffix.lower() in (".ttf", ".otf"))
    for d in _FONT_DIRS:  # system dirs: only known handwriting-like fonts
        for name in _HANDWRITING_FONT_NAMES:
            f = Path(d) / name
            if f.is_file() and str(f) not in found:
                found.append(str(f))
    return found


def _font(path: str | None, size: float) -> ImageFont.FreeTypeFont:
    size = max(6, int(round(size)))
    if path is None:
        return ImageFont.load_default(size=size)  # type: ignore[return-value]
    return ImageFont.truetype(path, size=size)


# --------------------------------------------------------------------------------------------- layout


@dataclass
class _Box:
    w: float
    asc: float  # extent above the baseline
    desc: float  # extent below the baseline
    draw: Draw
    tall: str = ""  # "(" or ")" for \big parens, sized after the rest of the line is laid out


_SYMBOLS = {r"\pm": "±", r"\cdot": "·", r"\times": "×", r"\div": "÷", r"\le": "≤", r"\ge": "≥", r"\pi": "π"}


def _parse(s: str, i: int = 0, stop: str = "") -> tuple[list, int]:
    """Parse markup into a nested token list: str | ("frac", a, b) | ("sup", a) | ("sub", a) | ("sqrt", a) ..."""
    out: list = []
    while i < len(s):
        c = s[i]
        if stop and c == stop:
            return out, i + 1
        if s.startswith(r"\frac", i):
            a, i = _group(s, i + 5)
            b, i = _group(s, i)
            out.append(("frac", a, b))
        elif s.startswith(r"\sqrt", i):
            a, i = _group(s, i + 5)
            out.append(("sqrt", a))
        elif s.startswith(r"\big(", i) or s.startswith(r"\big)", i):
            out.append(("big", s[i + 4]))
            i += 5
        elif s.startswith(r"\gap", i):
            out.append(("gap",))
            i += 4
        elif c == "\\" and (sym := next((k for k in _SYMBOLS if s.startswith(k, i)), None)):
            out.append(_SYMBOLS[sym])
            i += len(sym)
        elif c in "^_":
            if i + 1 < len(s) and s[i + 1] == "{":
                a, i = _group(s, i + 1)
            else:
                a, i = [s[i + 1]], i + 2
            out.append(("sup" if c == "^" else "sub", a))
        else:
            out.append(c)
            i += 1
    return out, i


def _group(s: str, i: int) -> tuple[list, int]:
    if i < len(s) and s[i] == "{":
        return _parse(s, i + 1, "}")
    return [s[i]], i + 1


@dataclass
class InkStyle:
    """How the 'student' writes."""

    font: str | None = None
    size: float = 56.0  # font size in px at page scale
    weight: int = 1  # extra stroke width in px
    jitter: float = 0.04  # per-character baseline jitter, fraction of size
    seed: int = 0


class _Layout:
    def __init__(self, style: InkStyle) -> None:
        self.style = style
        self.rng = random.Random(style.seed)
        self.thick = max(2, int(round(style.size * 0.055)) + style.weight)

    def text(self, ch: str, size: float) -> _Box:
        f = _font(self.style.font, size * (1 + self.rng.uniform(-0.05, 0.05)))
        l, t, r, b = f.getbbox(ch, anchor="ls")
        dy = self.rng.uniform(-self.style.jitter, self.style.jitter) * size
        adv = f.getlength(ch) + self.rng.uniform(0.0, 0.08) * size
        weight = self.style.weight

        def draw(d: ImageDraw.ImageDraw, x: float, y: float) -> None:
            d.text((x, y + dy), ch, font=f, fill=255, anchor="ls", stroke_width=weight, stroke_fill=255)

        return _Box(max(adv, r), max(0.0, -t - dy) + weight, max(0.0, b + dy) + weight, draw)

    def seq(self, toks: list, size: float) -> _Box:
        boxes = [self.tok(t, size) for t in toks]
        boxes = [b for b in boxes if b is not None]
        asc = max([b.asc for b in boxes if not b.tall] or [size * 0.7])
        desc = max([b.desc for b in boxes if not b.tall] or [size * 0.2])
        for i, b in enumerate(boxes):  # tall parens span the whole sequence
            if b.tall:
                boxes[i] = self.paren(b.tall, asc + size * 0.05, desc + size * 0.05, size)
        w = sum(b.w for b in boxes)

        def draw(d: ImageDraw.ImageDraw, x: float, y: float) -> None:
            for b in boxes:
                b.draw(d, x, y)
                x += b.w

        return _Box(w, max(b.asc for b in boxes) if boxes else asc, max(b.desc for b in boxes) if boxes else desc, draw)

    def paren(self, kind: str, asc: float, desc: float, size: float) -> _Box:
        w = size * 0.38
        th = self.thick

        def draw(d: ImageDraw.ImageDraw, x: float, y: float) -> None:
            box = [x + w * 0.15, y - asc, x + w * 0.15 + w * 1.4, y + desc]
            if kind == ")":
                box = [x - w * 0.55, y - asc, x - w * 0.55 + w * 1.4, y + desc]
                d.arc(box, -65, 65, fill=255, width=th)
            else:
                d.arc(box, 115, 245, fill=255, width=th)

        return _Box(w, asc, desc, draw)

    def tok(self, t: object, size: float) -> _Box | None:
        if isinstance(t, str):
            if t == " ":
                return _Box(size * 0.3, 0, 0, lambda d, x, y: None)
            return self.text(t, size)
        kind = t[0]  # type: ignore[index]
        if kind == "gap":
            return _Box(size * 3.5, 0, 0, lambda d, x, y: None)
        if kind == "big":
            return _Box(0, 0, 0, lambda d, x, y: None, tall=t[1])  # type: ignore[index]
        if kind in ("sup", "sub"):
            inner = self.seq(t[1], size * 0.62)  # type: ignore[index]
            shift = -size * 0.42 if kind == "sup" else size * 0.18

            def draw_s(d: ImageDraw.ImageDraw, x: float, y: float, inner: _Box = inner, shift: float = shift) -> None:
                inner.draw(d, x + size * 0.03, y + shift)

            return _Box(inner.w + size * 0.08, max(0.0, inner.asc - shift), max(0.0, inner.desc + shift), draw_s)
        if kind == "frac":
            num = self.seq(t[1], size * 0.9)  # type: ignore[index]
            den = self.seq(t[2], size * 0.9)  # type: ignore[index]
            pad, gap, axis, th = size * 0.12, size * 0.13, size * 0.28, self.thick
            w = max(num.w, den.w) + 2 * pad

            def draw_f(d: ImageDraw.ImageDraw, x: float, y: float) -> None:
                bar = y - axis
                d.line([(x + pad * 0.3, bar), (x + w - pad * 0.3, bar)], fill=255, width=th)
                num.draw(d, x + (w - num.w) / 2, bar - gap - num.desc)
                den.draw(d, x + (w - den.w) / 2, bar + gap + den.asc)

            return _Box(w + size * 0.1, axis + gap + num.desc + num.asc, gap + den.asc + den.desc - axis, draw_f)
        if kind == "sqrt":
            inner = self.seq(t[1], size)  # type: ignore[index]
            th = self.thick
            lead = size * 0.55

            def draw_r(d: ImageDraw.ImageDraw, x: float, y: float) -> None:
                top = y - inner.asc - size * 0.12
                pts = [
                    (x, y - size * 0.22), (x + size * 0.12, y - size * 0.3), (x + size * 0.3, y + inner.desc + size * 0.05),
                    (x + lead, top), (x + lead + inner.w + size * 0.12, top),
                ]
                d.line(pts, fill=255, width=th, joint="curve")
                inner.draw(d, x + lead + size * 0.06, y)

            return _Box(lead + inner.w + size * 0.2, inner.asc + size * 0.15, inner.desc + size * 0.08, draw_r)
        raise ValueError(f"unknown token {t!r}")


# --------------------------------------------------------------------------------------------- pages


@dataclass
class PageSpec:
    lines: tuple[str, ...] = SAMPLE_LINES[:5]
    width: int = 1400
    height: int = 1800
    paper: str = "plain"  # plain | ruled | graph
    margin_line: bool = False
    ink: tuple[int, int, int] = (25, 30, 40)  # RGB; pencil ~ (110,110,115), blue pen ~ (30,45,140)
    pencil: bool = False
    style: InkStyle = field(default_factory=InkStyle)
    left: int = 170
    top: int = 160
    line_gap: float = 0.75  # gap between lines, in units of font size (ignored on ruled paper unless tight)
    rule_spacing: int = 0  # 0 = derived from font size
    seed: int = 0


@dataclass
class SynthPage:
    """An RGB page (H, W, 3) uint8 plus one boolean ink mask per line (same geometry)."""

    rgb: np.ndarray
    masks: list[np.ndarray]
    spec: PageSpec

    def line_boxes(self) -> list[tuple[float, float, float, float]]:
        """Normalized (x, y, w, h) axis-aligned boxes of each line's ink."""
        h, w = self.rgb.shape[:2]
        out = []
        for m in self.masks:
            ys, xs = np.nonzero(m)
            if len(xs) == 0:
                continue
            out.append((xs.min() / w, ys.min() / h, (xs.max() + 1 - xs.min()) / w, (ys.max() + 1 - ys.min()) / h))
        return out


def render_page(spec: PageSpec) -> SynthPage:
    rng = np.random.default_rng(spec.seed)
    W, H = spec.width, spec.height
    S = spec.style.size
    paper_rgb = np.array([250, 248, 240], np.float32) - rng.uniform(0, 8, 3).astype(np.float32)
    paper = Image.new("RGB", (W, H), tuple(int(v) for v in paper_rgb))
    pd = ImageDraw.Draw(paper)
    spacing = spec.rule_spacing or int(round(S * 1.25))
    if spec.paper == "ruled":
        for y in range(spec.top - spacing // 2, H, spacing):
            pd.line([(0, y), (W, y)], fill=(165, 190, 230), width=2)
    elif spec.paper == "graph":
        step = max(12, spacing // 2)
        for y in range(0, H, step):
            pd.line([(0, y), (W, y)], fill=(170, 200, 215), width=1)
        for x in range(0, W, step):
            pd.line([(x, 0), (x, H)], fill=(170, 200, 215), width=1)
    if spec.margin_line:
        mx = max(20, spec.left - int(S * 0.6))
        pd.line([(mx, 0), (mx, H)], fill=(225, 120, 125), width=2)

    layout = _Layout(spec.style)
    masks: list[np.ndarray] = []
    y_prev_bottom = float(spec.top)
    for k, line in enumerate(spec.lines):
        toks, _ = _parse(line)
        box = layout.seq(toks, S)
        baseline = y_prev_bottom + (0 if k == 0 else spec.line_gap * S) + box.asc
        if spec.paper == "ruled":  # sit on the next rule line (students write on the lines)
            first_rule = spec.top - spacing // 2
            n = int(np.ceil((baseline - first_rule) / spacing))
            baseline = first_rule + n * spacing - 3
        if baseline + box.desc > H - 20:
            break
        m = Image.new("L", (W, H), 0)
        x0 = spec.left + rng.uniform(-0.3, 0.6) * S
        box.draw(ImageDraw.Draw(m), x0, baseline)
        masks.append(np.asarray(m, np.uint8))
        y_prev_bottom = baseline + box.desc

    alpha = np.zeros((H, W), np.float32)
    for m in masks:
        alpha = np.maximum(alpha, m.astype(np.float32) / 255.0)
    if spec.pencil:  # graphite is grainy and never fully opaque
        grain = rng.uniform(0.55, 1.0, (H, W)).astype(np.float32)
        alpha *= cv2.GaussianBlur(grain, (0, 0), 0.8)
    base = np.asarray(paper, np.float32)
    ink = np.array(spec.ink, np.float32)
    rgb = base * (1 - alpha[..., None]) + ink * alpha[..., None]
    out_masks = [m > 96 for m in masks]
    return SynthPage(np.clip(rgb, 0, 255).astype(np.uint8), out_masks, spec)


# --------------------------------------------------------------------------------------------- degradations


def rotate(page: SynthPage, degrees: float) -> SynthPage:
    """Rotate counter-clockwise by `degrees` about the centre (paper colour fills the corners)."""
    h, w = page.rgb.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), degrees, 1.0)
    fill = tuple(int(v) for v in np.median(page.rgb.reshape(-1, 3), axis=0))
    rgb = cv2.warpAffine(page.rgb, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=fill)
    masks = [cv2.warpAffine(m.astype(np.uint8) * 255, M, (w, h), flags=cv2.INTER_LINEAR) > 127 for m in page.masks]
    return replace(page, rgb=rgb, masks=masks)


def curl(page: SynthPage, amplitude_px: float) -> SynthPage:
    """Page curl: rows bend by up to `amplitude_px` (a half sine across the width)."""
    h, w = page.rgb.shape[:2]
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    map_y = ys - amplitude_px * np.sin(np.pi * xs / w)
    fill = tuple(int(v) for v in np.median(page.rgb.reshape(-1, 3), axis=0))
    rgb = cv2.remap(page.rgb, xs, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=fill)
    masks = [cv2.remap(m.astype(np.uint8) * 255, xs, map_y, cv2.INTER_LINEAR) > 127 for m in page.masks]
    return replace(page, rgb=rgb, masks=masks)


def shadow(page: SynthPage, strength: float = 0.45, finger: bool = True, seed: int = 0) -> SynthPage:
    """Uneven light: a diagonal falloff plus (optionally) a soft finger/phone shadow near an edge."""
    rng = np.random.default_rng(seed)
    h, w = page.rgb.shape[:2]
    xs, ys = np.meshgrid(np.linspace(0, 1, w, dtype=np.float32), np.linspace(0, 1, h, dtype=np.float32))
    light = 1.0 - strength * np.clip(0.6 * xs + 0.4 * ys, 0, 1) ** 1.5
    if finger:
        blob = np.zeros((h, w), np.float32)
        cx, cy = int(w * rng.uniform(0.75, 0.95)), int(h * rng.uniform(0.8, 1.0))
        cv2.ellipse(blob, (cx, cy), (int(w * 0.12), int(h * 0.2)), rng.uniform(-30, 30), 0, 360, 1.0, -1)
        blob = cv2.GaussianBlur(blob, (0, 0), w * 0.04)
        light *= 1.0 - 0.45 * blob
    rgb = page.rgb.astype(np.float32) * light[..., None]
    return replace(page, rgb=np.clip(rgb, 0, 255).astype(np.uint8))


def on_desk(page: SynthPage, seed: int = 0, margin: float = 0.12, jitter: float = 0.05) -> SynthPage:
    """Phone-photo framing: the page sits on a dark textured desk, seen with a perspective warp."""
    rng = np.random.default_rng(seed)
    h, w = page.rgb.shape[:2]
    W, H = int(w * (1 + 2 * margin)), int(h * (1 + 2 * margin))
    mx, my = w * margin, h * margin
    src = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32)
    dst = np.array([[mx, my], [mx + w, my], [mx + w, my + h], [mx, my + h]], np.float32)
    dst += rng.uniform(-jitter, jitter, (4, 2)).astype(np.float32) * np.array([w, h], np.float32)
    M = cv2.getPerspectiveTransform(src, dst)
    tex = cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 3.0)
    desk = np.clip(np.array([55, 42, 34], np.float32) + 18 * tex[..., None], 0, 255)
    warped = cv2.warpPerspective(page.rgb, M, (W, H), flags=cv2.INTER_LINEAR).astype(np.float32)
    inside = cv2.warpPerspective(np.ones((h, w), np.float32), M, (W, H), flags=cv2.INTER_LINEAR)[..., None]
    rgb = np.clip(warped * inside + desk * (1 - inside), 0, 255).astype(np.uint8)
    masks = [cv2.warpPerspective(m.astype(np.uint8) * 255, M, (W, H), flags=cv2.INTER_LINEAR) > 127 for m in page.masks]
    return replace(page, rgb=rgb, masks=masks)


def exposure(page: SynthPage, factor: float, noise_sigma: float = 2.0, seed: int = 0) -> SynthPage:
    """Under/over-exposure: scale intensities, then add sensor noise (in 8-bit levels)."""
    rng = np.random.default_rng(seed)
    rgb = page.rgb.astype(np.float32) * factor + rng.normal(0, noise_sigma, page.rgb.shape).astype(np.float32)
    return replace(page, rgb=np.clip(rgb, 0, 255).astype(np.uint8))


def blur(page: SynthPage, sigma: float) -> SynthPage:
    if sigma <= 0:
        return page
    return replace(page, rgb=cv2.GaussianBlur(page.rgb, (0, 0), sigma))


def noise(page: SynthPage, sigma: float, seed: int = 0) -> SynthPage:
    return exposure(page, 1.0, sigma, seed)


def speckle(page: SynthPage, density: float = 0.0006, seed: int = 0) -> SynthPage:
    """Random dark specks of 1-3 px (dust, paper texture, sensor hot pixels)."""
    rng = np.random.default_rng(seed)
    h, w = page.rgb.shape[:2]
    rgb = page.rgb.copy()
    n = int(density * h * w)
    for x, y, r, v in zip(rng.integers(0, w, n), rng.integers(0, h, n), rng.integers(1, 3, n), rng.integers(30, 120, n)):
        cv2.circle(rgb, (int(x), int(y)), int(r) - 1 if r > 1 else 0, (int(v),) * 3, -1)
    return replace(page, rgb=rgb)


def scale(page: SynthPage, factor: float) -> SynthPage:
    h, w = page.rgb.shape[:2]
    size = (max(1, round(w * factor)), max(1, round(h * factor)))
    rgb = cv2.resize(page.rgb, size, interpolation=cv2.INTER_AREA)
    masks = [cv2.resize(m.astype(np.uint8) * 255, size, interpolation=cv2.INTER_AREA) > 96 for m in page.masks]
    return replace(page, rgb=rgb, masks=masks)


def jpeg_roundtrip(page: SynthPage, quality: int) -> SynthPage:
    data = encode(page.rgb, "JPEG", quality)
    rgb = np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))
    return replace(page, rgb=rgb)


_INVERSE_TRANSPOSE = {
    2: Image.Transpose.FLIP_LEFT_RIGHT,
    3: Image.Transpose.ROTATE_180,
    4: Image.Transpose.FLIP_TOP_BOTTOM,
    5: Image.Transpose.TRANSPOSE,
    6: Image.Transpose.ROTATE_90,
    7: Image.Transpose.TRANSVERSE,
    8: Image.Transpose.ROTATE_270,
}


def encode(rgb: np.ndarray, fmt: str = "JPEG", quality: int = 92, exif_orientation: int | None = None) -> bytes:
    """Encode an upright RGB array. With `exif_orientation`, pixels are stored rotated and tagged so that a
    viewer honouring EXIF shows them upright again (what phone cameras do)."""
    im = Image.fromarray(rgb)
    kwargs: dict = {}
    if exif_orientation and exif_orientation != 1:
        im = im.transpose(_INVERSE_TRANSPOSE[exif_orientation])
        exif = Image.Exif()
        exif[0x0112] = exif_orientation
        kwargs["exif"] = exif.tobytes()
    buf = io.BytesIO()
    if fmt == "JPEG":
        im.save(buf, "JPEG", quality=quality, **kwargs)
    else:
        im.save(buf, fmt, **kwargs)
    return buf.getvalue()


# --------------------------------------------------------------------------------------------- presets


def preset(name: str, seed: int = 0, lines: tuple[str, ...] | None = None) -> SynthPage:
    """Named test pages: clean | ruled | graph | skewed | shadow | speckle | tight | hard | pencil."""
    rng = random.Random(seed)
    chosen = lines or tuple(rng.sample(SAMPLE_LINES, 5))
    style = InkStyle(size=rng.uniform(46, 62), weight=rng.choice((0, 1, 1, 2)), seed=seed)
    base = PageSpec(lines=chosen, style=style, seed=seed)
    if name == "clean":
        return render_page(base)
    if name == "ruled":
        return render_page(replace(base, paper="ruled", margin_line=True, ink=(30, 45, 140)))
    if name == "graph":
        return render_page(replace(base, paper="graph", ink=(100, 100, 108), pencil=True))
    if name == "pencil":
        return render_page(replace(base, ink=(120, 120, 126), pencil=True, style=replace(style, weight=0)))
    if name == "skewed":
        page = render_page(replace(base, paper="ruled", margin_line=True))
        return rotate(page, rng.choice((-1, 1)) * rng.uniform(3.0, 8.0))
    if name == "shadow":
        page = render_page(replace(base, ink=(105, 105, 112), pencil=True, paper="ruled"))
        return shadow(page, strength=rng.uniform(0.35, 0.55), seed=seed)
    if name == "speckle":
        page = render_page(base)
        return jpeg_roundtrip(noise(speckle(page, seed=seed), 4.0, seed), 40)
    if name == "tight":
        return render_page(replace(base, line_gap=0.12))
    if name == "hard":
        hard = (
            r"\frac{x+1}{x-1}",
            r"x^{2}+y^{2}=r^{2}",
            r"\sqrt{\frac{x}{4}}=3",
            r"\big(\frac{2}{3}\big)^{2}=\frac{4}{9}",
            r"5\gap\gap y=20",
            r"2i=6",
        )
        return render_page(replace(base, lines=lines or hard, line_gap=0.35))
    raise ValueError(f"unknown preset {name!r}")


PRESETS = ("clean", "ruled", "graph", "pencil", "skewed", "shadow", "speckle", "tight", "hard")
