"""A small "handwriting" engine: lays out the LaTeX-subset tree and draws it as SYNTHETIC handwriting.

Font glyphs (OFL handwriting fonts) are re-inked to one pen width and individually jittered (rotation,
scale, slant, elastic bending, baseline wobble, spacing). Equals signs, minus signs, fraction bars,
radicals and other math symbols are drawn as wobbly pen strokes. Everything is drawn on a 3x supersampled
canvas and downsampled, and each line returns its exact ink coverage so callers know the true bbox.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache

import cv2
import numpy as np

from evals.render.fonts import FontInfo, font_by_name, glyph_mask
from evals.render.mathparse import (
    Char,
    Cmd,
    Delim,
    Frac,
    Group,
    Node,
    Script,
    Space,
    Sqrt,
    Sym,
    Text,
    parse_latex,
)

SS = 3  # supersampling factor
AXIS = 0.47  # math axis height (centre of '=' and fraction bars) as a fraction of digit height
INK_THRESHOLD = 0.15  # coverage at or above this counts as ink for ground-truth boxes
_FALLBACK_FONT = "patrickhand"  # has every glyph we need


@dataclass(frozen=True)
class Hand:
    """Parameters of one synthetic writer (all lengths relative to digit height unless noted)."""

    font: FontInfo
    digit_h: float  # final-image pixels
    slant: float = 0.08  # shear; positive leans right
    rot_sigma: float = 2.5  # degrees, per glyph
    scale_sigma: float = 0.05
    shear_sigma: float = 0.04
    elastic: float = 0.025  # elastic bend amplitude, fraction of glyph height
    baseline_sigma: float = 0.04
    baseline_wave: float = 0.04
    line_slope_sigma: float = 0.6  # degrees
    line_scale_sigma: float = 0.04
    spacing: float = 1.0
    spacing_sigma: float = 0.25
    pen_ratio: float = 0.09  # stroke width / digit height
    wobble: float = 0.025  # drawn-stroke wobble amplitude
    pressure_min: float = 0.75
    pencil: bool = False
    frac_scale: float = 0.85
    exp_scale: float = 0.62


@dataclass
class Stroke:
    pts: np.ndarray  # (N, 2) supersampled px, relative to the owning box origin
    radii: np.ndarray  # (N,)


@dataclass
class Box:
    """Laid-out ink: glyph bitmaps and pen strokes relative to an origin on the baseline (y down)."""

    glyphs: list[tuple[np.ndarray, float, float]] = field(default_factory=list)  # (mask, x, y) top-left
    strokes: list[Stroke] = field(default_factory=list)
    x0: float = math.inf
    x1: float = -math.inf
    top: float = math.inf
    bottom: float = -math.inf
    kind: str = "ord"
    anchor: float | None = None  # x of the first relation symbol (for aligning '=' columns)

    @property
    def empty(self) -> bool:
        return self.x0 == math.inf

    @property
    def w(self) -> float:
        return 0.0 if self.empty else self.x1 - self.x0

    def _grow(self, x0: float, x1: float, t: float, b: float) -> None:
        self.x0, self.x1 = min(self.x0, x0), max(self.x1, x1)
        self.top, self.bottom = min(self.top, t), max(self.bottom, b)

    def add_glyph(self, mask: np.ndarray, x: float, y: float) -> None:
        self.glyphs.append((mask, x, y))
        self._grow(x, x + mask.shape[1], y, y + mask.shape[0])

    def add_stroke(self, stroke: Stroke) -> None:
        self.strokes.append(stroke)
        r = float(stroke.radii.max())
        p = stroke.pts
        self._grow(p[:, 0].min() - r, p[:, 0].max() + r, p[:, 1].min() - r, p[:, 1].max() + r)

    def add_box(self, other: Box, dx: float, dy: float) -> None:
        for m, x, y in other.glyphs:
            self.add_glyph(m, x + dx, y + dy)
        for s in other.strokes:
            self.add_stroke(Stroke(s.pts + np.array([dx, dy]), s.radii))
        if other.anchor is not None and self.anchor is None:
            self.anchor = other.anchor + dx


class Writer:
    """Turns parse trees into Boxes for one Hand, using one random generator."""

    def __init__(self, hand: Hand, rng: np.random.Generator, messy: bool = False) -> None:
        self.hand = hand
        self.rng = rng
        self.messy = messy
        self.H = hand.digit_h * SS  # supersampled digit height at scale 1
        self.pen = max(1.6 * SS, hand.pen_ratio * hand.digit_h * SS)
        self.fallback = font_by_name(_FALLBACK_FONT)

    # ---- primitives -------------------------------------------------------------------------

    def stroke(self, ctrl: list[tuple[float, float]], width: float | None = None, wobble: float | None = None,
               taper: bool = True) -> Stroke:
        """A wobbly pen stroke through control points (supersampled px)."""
        rng = self.rng
        w = (width or self.pen) * rng.uniform(0.9, 1.1)
        c = np.asarray(ctrl, float)
        seg = np.hypot(*np.diff(c, axis=0).T)
        total = float(seg.sum())
        if total < 1e-6:
            return Stroke(c[:1].copy(), np.array([w / 2]))
        n = max(3, int(total / (0.8 * SS)))
        t = np.linspace(0.0, total, n)
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        x, y = np.interp(t, cum, c[:, 0]), np.interp(t, cum, c[:, 1])
        if len(c) > 2:  # round the corners a little
            k = max(1, n // 40)
            kernel = np.ones(2 * k + 1) / (2 * k + 1)
            x = np.convolve(np.pad(x, k, mode="edge"), kernel, mode="valid")
            y = np.convolve(np.pad(y, k, mode="edge"), kernel, mode="valid")
        tx, ty = np.gradient(x), np.gradient(y)
        norm = np.hypot(tx, ty) + 1e-9
        nx, ny = -ty / norm, tx / norm
        amp = (self.hand.wobble if wobble is None else wobble) * self.H
        u = t / total
        f = rng.uniform(0.4, 1.3, 2)
        ph = rng.uniform(0, 2 * math.pi, 2)
        d = amp * (0.65 * np.sin(2 * math.pi * f[0] * u + ph[0]) + 0.35 * np.sin(2 * math.pi * 2.7 * f[1] * u + ph[1]))
        d *= np.clip(total / (0.8 * self.H), 0.3, 1.0)  # short strokes wobble less
        x, y = x + nx * d, y + ny * d
        prof = np.ones_like(u)
        if taper:
            ends = rng.uniform(0.45, 0.75, 2)
            prof = np.minimum(1.0, np.minimum(ends[0] + (1 - ends[0]) * u / 0.15, ends[1] + (1 - ends[1]) * (1 - u) / 0.15))
        prof *= 1 + 0.08 * np.sin(2 * math.pi * rng.uniform(1, 3) * u + rng.uniform(0, 6.28))
        return Stroke(np.stack([x, y], axis=1), w / 2 * prof)

    def _font_for(self, ch: str) -> FontInfo:
        return self.fallback if ch in self.hand.font.missing else self.hand.font

    def glyph(self, ch: str, scale: float, kind: str = "ord") -> Box:
        """One jittered font glyph as a Box."""
        rng, hand = self.rng, self.hand
        font = self._font_for(ch)
        size = font.size_for_digit_height(self.H * scale)
        r = (self.pen - font.stroke_at(size)) / 2.0
        r = max(r, -0.3 * font.stroke_at(size))
        mask, ox, oy = _pen_glyph(str(font.path), size, ch, int(round(r)))
        mult = 1.8 if self.messy else 1.0
        mask, ox, oy = _distort(
            mask, ox, oy, rng,
            rot=rng.normal(0, hand.rot_sigma * mult),
            sx=1 + rng.normal(0, hand.scale_sigma * mult),
            sy_rel=1 + rng.normal(0, hand.scale_sigma * 0.5 * mult),
            shear=hand.slant + rng.normal(0, hand.shear_sigma * mult),
            elastic=hand.elastic * mult,
        )
        dy = rng.normal(0, hand.baseline_sigma * mult) * self.H * scale
        b = Box(kind=kind)
        b.add_glyph(mask, 0.0, oy + dy)
        return b

    # ---- symbols drawn as strokes -----------------------------------------------------------

    def _hline(self, b: Box, x: float, y: float, length: float, tilt_sigma: float = 0.04) -> None:
        rng = self.rng
        tilt = rng.normal(0, tilt_sigma) * length
        bow = rng.normal(0, 0.03) * length
        b.add_stroke(self.stroke([(x, y), (x + length / 2, y + tilt / 2 + bow), (x + length, y + tilt)]))

    def _dot(self, b: Box, x: float, y: float, scale: float = 1.0) -> None:
        r = self.pen * self.rng.uniform(0.55, 0.8) * scale
        a = self.rng.uniform(0, math.pi)
        d = r * 0.5
        b.add_stroke(Stroke(np.array([[x - d * math.cos(a), y - d * math.sin(a)], [x, y],
                                      [x + d * math.cos(a), y + d * math.sin(a)]]), np.full(3, r)))

    def symbol(self, name: str, scale: float) -> Box:
        """Hand-drawn math symbols; falls back to font glyphs where a font looks natural."""
        rng, H = self.rng, self.H * scale
        ax = -AXIS * H + rng.normal(0, 0.03) * H
        b = Box()
        if name == "=":
            b.kind = "rel"
            gap = H * rng.uniform(0.22, 0.34)
            l1, l2 = H * rng.uniform(0.5, 0.75), H * rng.uniform(0.5, 0.75)
            self._hline(b, rng.normal(0, 0.04) * H, ax - gap / 2, l1)
            self._hline(b, rng.normal(0, 0.06) * H, ax + gap / 2, l2)
        elif name == "-":
            b.kind = "bin"
            self._hline(b, 0.0, ax, H * rng.uniform(0.42, 0.62))
        elif name in ("pm", "mp"):
            b.kind = "bin"
            L = H * rng.uniform(0.48, 0.62)
            cy = ax - (0.12 * H if name == "pm" else -0.12 * H)
            self._hline(b, 0.0, cy, L)
            b.add_stroke(self.stroke([(L / 2 + rng.normal(0, 0.03) * H, cy - L / 2), (L / 2, cy + L / 2)]))
            self._hline(b, 0.0, cy + (0.42 * H if name == "pm" else -0.42 * H), L)
        elif name == "times":
            b.kind = "bin"
            L = H * rng.uniform(0.32, 0.42)
            b.add_stroke(self.stroke([(0, ax - L / 2), (L, ax + L / 2)]))
            b.add_stroke(self.stroke([(L, ax - L / 2 + rng.normal(0, 0.03) * H), (0, ax + L / 2)]))
        elif name == "cdot":
            b.kind = "bin"
            self._dot(b, 0.0, ax)
        elif name == "div":
            b.kind = "bin"
            L = H * rng.uniform(0.45, 0.6)
            self._hline(b, 0.0, ax, L)
            self._dot(b, L / 2, ax - 0.25 * H)
            self._dot(b, L / 2, ax + 0.25 * H)
        elif name in ("<", ">", "le", "ge"):
            b.kind = "rel"
            L, half = H * rng.uniform(0.4, 0.55), H * rng.uniform(0.26, 0.36)
            cy = ax - (0.13 * H if name in ("le", "ge") else 0.0)
            tip, back = (0.0, L) if name in ("<", "le") else (L, 0.0)
            b.add_stroke(self.stroke([(back, cy - half), (tip, cy + rng.normal(0, 0.03) * H),
                                      (back + rng.normal(0, 0.04) * H, cy + half)]))
            if name in ("le", "ge"):
                self._hline(b, rng.normal(0, 0.03) * H, cy + half + H * rng.uniform(0.12, 0.2), L, tilt_sigma=0.08)
        elif name == "neq":
            b.kind = "rel"
            eq = self.symbol("=", scale)
            b.add_box(eq, 0.0, 0.0)
            mid = (eq.x0 + eq.x1) / 2
            b.add_stroke(self.stroke([(mid - 0.12 * H, ax + 0.35 * H), (mid + 0.14 * H, ax - 0.38 * H)]))
        elif name == "approx":
            b.kind = "rel"
            L = H * rng.uniform(0.5, 0.65)
            for dy in (-0.13 * H, 0.13 * H):
                xs = np.linspace(0, L, 9)
                b.add_stroke(self.stroke([(x, ax + dy - 0.08 * H * math.sin(2 * math.pi * x / L)) for x in xs]))
        elif name == "implies":
            b.kind = "rel"
            L = H * rng.uniform(0.75, 0.95)
            gap = 0.24 * H
            self._hline(b, 0.0, ax - gap / 2, L * 0.92)
            self._hline(b, 0.0, ax + gap / 2, L * 0.92)
            b.add_stroke(self.stroke([(L * 0.72, ax - 0.33 * H), (L, ax), (L * 0.72, ax + 0.33 * H)]))
        elif name == "therefore":
            b.kind = "rel"
            for dx, dy in ((0.2, -0.6), (0.0, -0.1), (0.4, -0.1)):
                self._dot(b, dx * H, dy * H)
        elif name == "pi":
            b.kind = "letter"
            w = H * rng.uniform(0.5, 0.62)
            top = -0.62 * H
            self._hline(b, -0.05 * H, top, w + 0.1 * H, tilt_sigma=0.05)
            b.add_stroke(self.stroke([(0.12 * w, top), (0.08 * w, -0.25 * H), (0.0, 0.0)]))
            b.add_stroke(self.stroke([(0.78 * w, top), (0.76 * w, -0.2 * H), (0.95 * w, 0.0)]))
        elif name == "infty":
            b.kind = "letter"
            w, h = H * 0.85, H * 0.36
            ts = np.linspace(0, 2 * math.pi, 40)
            b.add_stroke(self.stroke([(w / 2 + w / 2 * math.sin(t), ax + h * math.sin(t) * math.cos(t)) for t in ts],
                                     taper=False))
        elif name == "|":
            b.kind = "bar"
            b.add_stroke(self.stroke([(0.0, -1.0 * H), (rng.normal(0, 0.04) * H, 0.12 * H)]))
        else:  # plain font character for anything else (':', '%' ...)
            return self.glyph(name[0], scale)
        return b

    # ---- composite layout -------------------------------------------------------------------

    def gap(self, prev: str, nxt: str, unary: bool, scale: float) -> float:
        """Horizontal ink-to-ink gap between two neighbouring items (supersampled px)."""
        rng, hand = self.rng, self.hand
        if prev == "rel" or nxt == "rel":
            lo, hi = (0.08, 0.85) if self.messy else (0.18, 0.5)
        elif nxt == "bin" and unary:
            lo, hi = (0.04, 0.14)
        elif prev == "bin" and unary:
            lo, hi = (0.02, 0.12)
        elif prev == "bin" or nxt == "bin":
            lo, hi = (0.05, 0.55) if self.messy else (0.1, 0.35)
        elif prev == "open" or nxt == "close":
            lo, hi = (0.0, 0.08)
        elif nxt in ("punct", "dot") or prev == "dot":
            lo, hi = (0.0, 0.06)
        elif prev == "punct":
            lo, hi = (0.2, 0.45)
        elif prev == "text" or nxt == "text":
            lo, hi = (0.25, 0.5)
        elif prev in ("frac", "sqrt") or nxt in ("frac", "sqrt"):
            lo, hi = (0.08, 0.2)
        elif prev == "letter" and nxt == "letter":
            lo, hi = (0.04, 0.14)
        else:
            lo, hi = (0.03, 0.14)
        g = rng.uniform(lo, hi) * hand.spacing
        g *= max(0.2, 1 + rng.normal(0, hand.spacing_sigma))
        return g * self.H * scale

    @staticmethod
    def char_kind(ch: str) -> str:
        if ch.isdigit():
            return "digit"
        if ch.isalpha():
            return "letter"
        return {"+": "bin", "-": "bin", "*": "bin", "=": "rel", "<": "rel", ">": "rel", "(": "open",
                "[": "open", ")": "close", "]": "close", ",": "punct", ";": "punct", ".": "dot",
                "/": "slash", "|": "bar", "!": "close", "'": "close"}.get(ch, "ord")

    def node(self, n: Node, scale: float) -> Box:
        if isinstance(n, Char):
            ch = n.c
            if ch in "=-<>":
                return self.symbol(ch, scale)
            if ch == "*":
                return self.symbol("cdot", scale)
            if ch == "|":
                return self.symbol("|", scale)
            return self.glyph(ch, scale, kind=self.char_kind(ch))
        if isinstance(n, Sym):
            return self.symbol(n.name, scale)
        if isinstance(n, Group):
            b = self.row(n.children, scale)
            b.kind = "inner"
            return b
        if isinstance(n, Frac):
            return self.frac(n, scale)
        if isinstance(n, Sqrt):
            return self.sqrt(n, scale)
        if isinstance(n, Script):
            return self.script(n, scale)
        if isinstance(n, Delim):
            return self.delim(n, scale)
        if isinstance(n, Text):
            return self.text(n.s, scale)
        if isinstance(n, Cmd):
            return self.text(n.name, scale)
        return Box()

    def row(self, children: list[Node], scale: float, drift: tuple[float, float, float, float] | None = None,
            strike_at: int | None = None) -> Box:
        """Lay out siblings left to right with handwriting-like ink spacing.

        drift = (slope, wave_amp, wave_len, phase) applies a line-level baseline drift (top level only).
        strike_at = index of a child digit run to precede by a crossed-out wrong attempt.
        """
        children = _promote_parens(children)
        out = Box(kind="inner")
        x = 0.0
        prev_kind = ""
        last_unary = False
        pending_space = 0.0
        for i, child in enumerate(children):
            if isinstance(child, Space):
                pending_space += child.em * self.H * scale * self.rng.uniform(0.7, 1.3)
                continue
            if strike_at is not None and i == strike_at:
                struck = self.struck_attempt(children, i, scale)
                if not struck.empty:
                    g = self.gap(prev_kind, "digit", False, scale) if prev_kind else 0.0
                    dx = (x + g if prev_kind else 0.0) - struck.x0
                    out.add_box(struck, dx, self._drift_y(drift, x))
                    x = dx + struck.x1
                    prev_kind = "punct"
            b = self.node(child, scale)
            if b.empty:
                continue
            kind = b.kind
            unary = kind == "bin" and prev_kind in ("", "rel", "open", "punct", "bin", "text")
            if prev_kind:
                x += self.gap(prev_kind, kind, unary or (prev_kind == "bin" and last_unary), scale) + pending_space
            else:
                x += pending_space
            pending_space = 0.0
            dx = x - b.x0
            dy = self._drift_y(drift, x + b.w / 2)
            if kind == "rel" and out.anchor is None:
                out.anchor = dx + (b.x0 + b.x1) / 2
            out.add_box(b, dx, dy)
            x = dx + b.x1
            prev_kind = kind
            last_unary = unary
        return out

    def _drift_y(self, drift: tuple[float, float, float, float] | None, x: float) -> float:
        if drift is None:
            return 0.0
        slope, amp, wl, ph = drift
        return slope * x + amp * math.sin(2 * math.pi * x / wl + ph)

    def struck_attempt(self, children: list[Node], i: int, scale: float) -> Box:
        """A wrong digit string crossed out (written before the correct one)."""
        rng = self.rng
        n = 0
        while i + n < len(children) and isinstance(children[i + n], Char) and children[i + n].c.isdigit():
            n += 1
        n = max(1, min(n, 3))
        digits = "".join(str(d) for d in rng.integers(0, 10, n))
        b = self.row([Char(d) for d in digits], scale)
        if b.empty:
            return b
        y0, y1 = b.top, b.bottom
        x0, x1 = b.x0 - 0.1 * self.H, b.x1 + 0.1 * self.H
        if rng.random() < 0.5:
            midy = (y0 + y1) / 2
            b.add_stroke(self.stroke([(x0, midy + rng.normal(0, 0.05) * self.H), (x1, midy - rng.uniform(0, 0.15) * self.H)]))
        else:
            b.add_stroke(self.stroke([(x0, y1), (x1, y0)]))
            if rng.random() < 0.6:
                b.add_stroke(self.stroke([(x0, y0), (x1, y1)]))
        return b

    def frac(self, n: Frac, scale: float) -> Box:
        rng, H = self.rng, self.H * scale
        s = scale * self.hand.frac_scale
        num, den = self.row(n.num.children, s), self.row(n.den.children, s)
        b = Box(kind="frac")
        if num.empty and den.empty:
            return b
        pad = H * rng.uniform(0.06, 0.2)
        width = max(num.w, den.w) + 2 * pad
        bar_y = -AXIS * H + rng.normal(0, 0.03) * H
        gap_n, gap_d = H * rng.uniform(0.1, 0.22), H * rng.uniform(0.1, 0.24)
        if not num.empty:
            b.add_box(num, (width - num.w) / 2 - num.x0 + rng.normal(0, 0.05) * H, bar_y - gap_n - num.bottom)
        if not den.empty:
            b.add_box(den, (width - den.w) / 2 - den.x0 + rng.normal(0, 0.05) * H, bar_y + gap_d - den.top)
        over = rng.normal(0, 0.05, 2) * H
        self._hline(b, over[0], bar_y, width + over[1] - over[0], tilt_sigma=0.025)
        b.anchor = None
        return b

    def sqrt(self, n: Sqrt, scale: float) -> Box:
        rng, H = self.rng, self.H * scale
        body = self.row(n.body.children, scale)
        b = Box(kind="sqrt")
        if body.empty:
            body.add_glyph(np.zeros((1, 1), np.uint8), 0, -0.6 * H)
        top = min(body.top, -0.75 * H) - H * rng.uniform(0.15, 0.26)
        bot = max(body.bottom, 0.0) + H * rng.uniform(0.0, 0.08)
        hook = H * rng.uniform(0.42, 0.6)
        lead = 0.0
        if n.index is not None:
            idx = self.row(n.index.children, scale * 0.55)
            if not idx.empty:
                lead = max(0.0, idx.w - 0.2 * H)
                b.add_box(idx, -idx.x0, -0.42 * H - idx.bottom)
        x0 = lead
        pts = [(x0, -0.32 * H), (x0 + 0.12 * H, -0.4 * H), (x0 + 0.3 * hook, bot), (x0 + hook, top)]
        body_x = x0 + hook + H * rng.uniform(0.06, 0.16)
        end = body_x + body.w + H * rng.uniform(0.05, 0.2)
        pts.append((end, top + rng.normal(0, 0.04) * H))
        if rng.random() < 0.35:
            pts.append((end + 0.02 * H, top + 0.15 * H))
        b.add_stroke(self.stroke(pts, wobble=self.hand.wobble * 0.7))
        b.add_box(body, body_x - body.x0, 0.0)
        b.anchor = None
        return b

    def script(self, n: Script, scale: float) -> Box:
        rng, H = self.rng, self.H * scale
        base = self.node(n.base, scale)
        b = Box(kind=base.kind if base.kind not in ("rel", "bin") else "ord")
        if not base.empty:
            b.add_box(base, -base.x0, 0.0)
        x = 0.0 if base.empty else b.x1
        hs = H * self.hand.exp_scale
        base_top = base.top if not base.empty else -H
        right = x
        if n.sup is not None:
            sup = self.row(n.sup.children, scale * self.hand.exp_scale)
            if not sup.empty:
                y = min(base_top + rng.uniform(0.3, 0.55) * hs, -0.45 * H)
                dx = x + rng.uniform(0.0, 0.08) * H - sup.x0
                b.add_box(sup, dx, y - sup.bottom + 0.0 * hs)
                right = max(right, dx + sup.x1)
        if n.sub is not None:
            sub = self.row(n.sub.children, scale * self.hand.exp_scale)
            if not sub.empty:
                b.add_box(sub, x + 0.02 * H - sub.x0, 0.28 * H - sub.bottom + 0.5 * hs)
        b.anchor = None
        return b

    def delim(self, n: Delim, scale: float) -> Box:
        rng, H = self.rng, self.H * scale
        body = self.row(n.body.children, scale)
        b = Box(kind="inner")
        if body.empty:
            body.add_glyph(np.zeros((1, 1), np.uint8), 0, -0.5 * H)
        top = min(body.top, -0.95 * H) - 0.06 * H
        bot = max(body.bottom, 0.2 * H) + 0.06 * H
        tall = (bot - top) > 1.45 * H
        x = 0.0

        def draw(ch: str, x: float, flip: bool) -> float:
            if not ch:
                return x
            if not tall:
                g = self.glyph(ch, scale, kind="open" if not flip else "close")
                b.add_box(g, x - g.x0, 0.0)
                return x + g.w
            w = 0.22 * (bot - top) ** 0.5 * (H ** 0.5) * 0.5
            if ch in "()":
                ts = np.linspace(0, 1, 14)
                bow = np.sin(np.pi * ts)
                xs = (w * bow) if ch == ")" else (w * (1 - bow))
                b.add_stroke(self.stroke([(x + xx, top + t * (bot - top)) for xx, t in zip(xs, ts)], taper=False))
            elif ch in "[]":
                xi, xo = (x, x + w) if ch == "[" else (x + w, x)
                b.add_stroke(self.stroke([(xo, top), (xi, top), (xi, bot), (xo, bot)]))
            else:
                b.add_stroke(self.stroke([(x + w / 2, top), (x + w / 2, bot)]))
            return x + w

        x = draw(n.left, x, False)
        x += rng.uniform(0.02, 0.1) * H
        b.add_box(body, x - body.x0, 0.0)
        x += body.w + rng.uniform(0.02, 0.1) * H
        draw(n.right, x, True)
        return b

    def text(self, s: str, scale: float) -> Box:
        """Words written in the same hand; runs of '_' become a drawn blank line."""
        rng, H = self.rng, self.H * scale
        b = Box(kind="text")
        x = 0.0
        started = False
        i = 0
        while i < len(s):
            ch = s[i]
            if ch == " ":
                x += H * rng.uniform(0.3, 0.55) * self.hand.spacing if started else 0.0
                i += 1
                continue
            if ch == "_":
                j = i
                while j < len(s) and s[j] == "_":
                    j += 1
                L = (j - i) * H * rng.uniform(0.35, 0.5)
                self._hline(b, x, 0.12 * H, L, tilt_sigma=0.01)
                x += L
                started = True
                i = j
                continue
            g = self.glyph(ch, scale, kind="letter")
            if started:
                x += H * rng.uniform(0.02, 0.1) * self.hand.spacing
            b.add_box(g, x - g.x0, 0.0)
            x = x + g.w
            started = True
            i += 1
        return b


def _promote_parens(children: list[Node]) -> list[Node]:
    """Turn '(' ... ')' around fractions into Delim nodes so the parentheses stretch."""
    out: list[Node] = []
    stack: list[int] = []
    for ch in children:
        if isinstance(ch, Char) and ch.c == "(":
            stack.append(len(out))
            out.append(ch)
        elif isinstance(ch, Char) and ch.c == ")" and stack:
            start = stack.pop()
            inner = out[start + 1:]
            if any(_has_frac(n) for n in inner):
                del out[start:]
                out.append(Delim("(", Group(inner), ")"))
            else:
                out.append(ch)
        else:
            out.append(ch)
    return out


def _has_frac(n: Node) -> bool:
    if isinstance(n, Frac):
        return True
    if isinstance(n, Group):
        return any(_has_frac(c) for c in n.children)
    if isinstance(n, (Sqrt, Delim)):
        return _has_frac(n.body)
    if isinstance(n, Script):
        return _has_frac(n.base)
    return False


@lru_cache(maxsize=8192)
def _pen_glyph(path: str, size: int, ch: str, r: int) -> tuple[np.ndarray, int, int]:
    """Font glyph re-inked to the pen width (dilated or eroded by r supersampled px)."""
    mask, ox, oy = glyph_mask(path, size, ch)
    if r == 0:
        return mask, ox, oy
    pad = abs(r) + 1
    m = cv2.copyMakeBorder(mask, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * abs(r) + 1, 2 * abs(r) + 1))
    m = cv2.dilate(m, k) if r > 0 else cv2.erode(m, k)
    ys, xs = np.nonzero(m > 8)
    if len(xs) == 0:
        return mask, ox, oy
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    return np.ascontiguousarray(m[y0:y1, x0:x1]), ox - pad + int(x0), oy - pad + int(y0)


def _distort(mask: np.ndarray, ox: int, oy: int, rng: np.random.Generator, *, rot: float, sx: float,
             sy_rel: float, shear: float, elastic: float) -> tuple[np.ndarray, float, float]:
    """Rotate/scale/shear a glyph about its baseline centre and bend it with a smooth random field."""
    h, w = mask.shape
    pad = int(0.35 * max(h, w)) + 3
    src = cv2.copyMakeBorder(mask, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    H, W = src.shape
    cx, cy = pad + w / 2.0, pad - oy
    th = math.radians(rot)
    R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    M = R @ np.array([[1.0, -shear], [0.0, 1.0]]) @ np.diag([sx, sx * sy_rel])
    c = np.array([cx, cy])
    A = np.hstack([M, (c - M @ c)[:, None]]).astype(np.float32)
    out = cv2.warpAffine(src, A, (W, H), flags=cv2.INTER_LINEAR)
    if elastic > 0:
        amp = elastic * h
        g = 4
        dx = cv2.resize(rng.normal(0, amp, (g, g)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
        dy = cv2.resize(rng.normal(0, amp, (g, g)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
        gx, gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
        out = cv2.remap(out, gx + dx, gy + dy, cv2.INTER_LINEAR)
    ys, xs = np.nonzero(out > 8)
    if len(xs) == 0:
        return mask, float(ox), float(oy)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    return np.ascontiguousarray(out[y0:y1, x0:x1]), float(ox - pad + x0), float(oy - pad + y0)


@dataclass
class LineInk:
    """One rendered line: ink coverage in final pixels plus where its baseline origin sits."""

    cov: np.ndarray  # float32 (h, w) in [0, 1]
    origin_x: float  # x of the layout origin inside cov
    origin_y: float  # y of the baseline inside cov
    anchor_x: float | None  # x of the first relation symbol, relative to the origin
    ink_x0: float  # left ink edge relative to the origin

    @property
    def top(self) -> float:
        """Ink top relative to the baseline (negative = above)."""
        ys = np.nonzero((self.cov >= INK_THRESHOLD).any(axis=1))[0]
        return float(ys.min() - self.origin_y) if len(ys) else 0.0

    @property
    def bottom(self) -> float:
        ys = np.nonzero((self.cov >= INK_THRESHOLD).any(axis=1))[0]
        return float(ys.max() + 1 - self.origin_y) if len(ys) else 0.0

    @property
    def width(self) -> float:
        xs = np.nonzero((self.cov >= INK_THRESHOLD).any(axis=0))[0]
        return float(xs.max() + 1 - xs.min()) if len(xs) else 0.0


def rasterize(box: Box, hand: Hand, rng: np.random.Generator) -> LineInk:
    """Draw a laid-out Box: paste glyphs, draw strokes, add pen pressure / pencil grain, downsample."""
    pad = int(4 * SS + 2 * hand.pen_ratio * hand.digit_h * SS)
    ox, oy = box.x0 - pad, box.top - pad
    w = int(math.ceil((box.x1 - ox + pad) / SS)) * SS
    h = int(math.ceil((box.bottom - oy + pad) / SS)) * SS
    canvas = np.zeros((h, w), np.uint8)
    for mask, x, y in box.glyphs:
        xi, yi = int(round(x - ox)), int(round(y - oy))
        mh, mw = mask.shape
        region = canvas[yi:yi + mh, xi:xi + mw]
        np.maximum(region, mask[: region.shape[0], : region.shape[1]], out=region)
    for s in box.strokes:
        for (px, py), r in zip(s.pts, s.radii):
            cv2.circle(canvas, (int(round((px - ox) * 16)), int(round((py - oy) * 16))), max(8, int(round(r * 16))),
                       255, -1, cv2.LINE_8, 4)
    cov = canvas.astype(np.float32) / 255.0
    # pen pressure: smooth multiplicative field
    gh, gw = max(2, h // (12 * SS)), max(2, w // (12 * SS))
    field_ = rng.uniform(hand.pressure_min, 1.0, (gh, gw)).astype(np.float32)
    cov *= cv2.resize(field_, (w, h), interpolation=cv2.INTER_CUBIC).clip(hand.pressure_min * 0.9, 1.0)
    if hand.pencil:
        grain = rng.random((h, w)).astype(np.float32)
        grain = cv2.GaussianBlur(grain, (0, 0), 0.8)
        cov *= (0.65 + 0.6 * grain).clip(0, 1)
    small = cv2.resize(cov, (w // SS, h // SS), interpolation=cv2.INTER_AREA)
    if not hand.pencil:
        small = cv2.GaussianBlur(small, (0, 0), 0.35)
    return LineInk(
        cov=small.clip(0, 1),
        origin_x=-ox / SS,
        origin_y=-oy / SS,
        anchor_x=None if box.anchor is None else box.anchor / SS,
        ink_x0=box.x0 / SS,
    )


def render_math_line(latex: str, hand: Hand, rng: np.random.Generator, *, messy: bool = False,
                     strike: bool = False, scale: float = 1.0, mark: str | None = None) -> LineInk:
    """Parse and draw one step string as a synthetic handwritten line.

    mark="box" draws a box around the line (a boxed final answer); mark="underline" double-underlines it.
    """
    writer = Writer(hand, rng, messy=messy)
    tree = parse_latex(latex)
    drift = _line_drift(hand, rng, writer.H, messy)
    strike_at = None
    if strike:
        runs = [i for i, c in enumerate(tree.children)
                if isinstance(c, Char) and c.c.isdigit()
                and (i == 0 or not (isinstance(tree.children[i - 1], Char) and tree.children[i - 1].c.isdigit()))]
        if runs:
            strike_at = runs[int(rng.integers(0, len(runs)))]
    box = writer.row(tree.children, scale, drift=drift, strike_at=strike_at)
    if box.empty:
        box.add_glyph(np.zeros((1, 1), np.uint8), 0, 0)
    if mark:
        _answer_mark(writer, box, mark)
    return rasterize(box, hand, rng)


def _answer_mark(writer: Writer, box: Box, mark: str) -> None:
    """Hand-drawn box or double underline around a final answer (part of that line's ink)."""
    rng, H = writer.rng, writer.H
    pad = H * rng.uniform(0.15, 0.3)
    x0, x1 = box.x0 - pad, box.x1 + pad
    y0, y1 = box.top - pad * 0.8, box.bottom + pad * 0.8
    if mark == "box":
        j = lambda: rng.normal(0, 0.05) * H  # noqa: E731
        pts = [(x0 + j(), y0 + j()), (x1 + j(), y0 + j()), (x1 + j(), y1 + j()), (x0 + j(), y1 + j()),
               (x0 + j(), y0 + 0.15 * H)]
        box.add_stroke(writer.stroke(pts, wobble=writer.hand.wobble * 0.6))
    else:
        for k in range(2):
            writer._hline(box, x0 + rng.normal(0, 0.1) * H, y1 + k * H * rng.uniform(0.14, 0.2),
                          (x1 - x0) * rng.uniform(0.9, 1.05), tilt_sigma=0.02)


def render_text_line(text: str, hand: Hand, rng: np.random.Generator, *, messy: bool = False,
                     scale: float = 1.0) -> LineInk:
    """Draw a non-math line (header, prose) in the same hand."""
    writer = Writer(hand, rng, messy=messy)
    box = Box()
    words = text.split(" ")
    drift = _line_drift(hand, rng, writer.H, messy)
    x = 0.0
    for k, word in enumerate(words):
        if not word:
            continue
        wb = writer.text(word, scale)
        if wb.empty:
            continue
        if k:
            x += writer.H * scale * rng.uniform(0.35, 0.6) * hand.spacing
        box.add_box(wb, x - wb.x0, writer._drift_y(drift, x))
        x = x - wb.x0 + wb.x1
    if box.empty:
        box.add_glyph(np.zeros((1, 1), np.uint8), 0, 0)
    return rasterize(box, hand, rng)


def _line_drift(hand: Hand, rng: np.random.Generator, H: float, messy: bool) -> tuple[float, float, float, float]:
    mult = 1.8 if messy else 1.0
    slope = math.tan(math.radians(rng.normal(0, hand.line_slope_sigma * mult)))
    amp = hand.baseline_wave * mult * H * rng.uniform(0.3, 1.0)
    return slope, amp, H * rng.uniform(4, 10), rng.uniform(0, 2 * math.pi)
