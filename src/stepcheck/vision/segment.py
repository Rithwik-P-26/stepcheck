"""Classical (OpenCV + numpy, no ML) segmentation of a photo of handwritten math into per-line crops.

Why: reading one line at a time makes the vision model more accurate, and every line gets a box we can use to
highlight the wrong step on the student's own photo (SPEC rubric A2).

Pipeline (all sizes are relative to the image, the measured stroke width `sw` or the median character
height `hc`, so nothing depends on camera resolution):

0. **Paper.** On the text-free background estimate, find the sheet when the desk is visible around it
   (`find_paper`: bright Otsu region whose boundary is a sharp step; soft shadows are not mistaken for an
   edge). If its outline is a clean quadrilateral the page is warped to an upright rectangle (homography);
   otherwise everything outside the paper mask is ignored. Ink near any sharp background step (page edge,
   desk strip, hole) and within 1.2% of the rectified page border is ignored.
1. **Ink map.** Work on 0.75*max(B,G,R) + 0.25*luma: light-blue / red ruling and margin lines are bright in the
   max channel, while pencil, black and blue pen stay dark. Estimate the paper background with a morphological
   closing on a ~400 px copy (removes strokes, keeps shadows and gradients) and divide by it:
   `darkness = 1 - gray / background`, so shadows and uneven light cancel out.
2. **Threshold** with hysteresis: low threshold from the paper noise level and the ink level (99th percentile)
   of this photo; each connected component must contain clearly dark pixels (drops erased-pencil ghosts and
   faint ruling). Pages with almost no clearly dark ink, or mostly mid-gray texture, return [] at once.
3. **Deskew**: the angle (within +-10 deg) that maximises the energy of the derivative of the horizontal
   projection profile; the darkness map is rotated onto an expanded canvas so no ink is cut off.
4. **Ruling removal**: straight horizontal / vertical lines (level after deskew, or tilted up to 4 deg via a
   shear-projection search) that span >= 45% of the page and reach both page edges (or >= 60% and one edge)
   are ruled / grid / margin lines or page edges. They are searched in a sensitive mask where faint ruling is
   continuous and removed except where pixels are strong ink. Fraction bars, minus signs and underlines do not
   qualify (they do not reach the page edges).
5. **Component cleanup**: drop specks (area < 0.5*sw^2), solid blobs (finger shadows, punched holes: thickness
   > ~3 strokes), huge components and thin slivers hugging the frame border.
6. **Lines**: rows covered by the boxes of character-sized components form bands. Bars = flat components
   plus thin horizontal runs found by a morphological opening (catches a handwritten bar glued to its
   numerator; radical overbars and the base stroke of a single '2' / 'z' are excluded). Then
   (a) a band with >= 85% of its ink directly over / under the bars at the edge of a neighbouring band is
   merged into it (stacked fractions are ONE line), (b) small bands (exponents written high, i-dots,
   underlines) join the nearest band, (c) bands taller than 2*hc are split at a near-empty row of their pixel
   projection, never inside a fraction structure (numerator..denominator, '=' strokes excluded), (d) dots /
   small marks attach to the nearest line or are dropped, (e) lines whose tallest symbol is < 0.7% of the
   image's long side are dropped, and at most `settings.max_steps + 5` lines are kept (most ink).
7. **Crops**: each line's own ink (other lines, ruling and noise are painted white), padded by 12% of the line
   height, background normalized to white and ink to near-black, scaled so the crop is 80-160 px tall (never
   upscaled by more than 2x), encoded as grayscale PNG.

Coordinate mapping: crops are cut from the final (rectified + deskewed) frame, where lines are straight. Every
`BBox` is the axis-aligned box of that line's ink pixels mapped back through the inverse of
(rotation o paper homography), with perspective division, into the frame of the normalized `LoadedImage`,
padded by 5% of the line height and normalized to 0..1. So boxes overlay the photo the student sees, even
when the page was tilted or photographed at an angle on a desk.

Measured (SYNTHETIC eval dev split, `python -m stepcheck.vision.eval_segmentation --split dev`): line-count
accuracy clean 1.00, messy 0.88, notebook 1.00, photo 0.83; mean IoU 0.88-0.89 for every style. Known gaps:
lines whose boxes touch (no gap at all), strong page curl combined with large rotation, two-column layouts.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy import ndimage

from stepcheck.config import get_settings
from stepcheck.schemas import BBox
from stepcheck.vision.preprocess import LoadedImage

log = logging.getLogger(__name__)

MAX_SKEW_DEG = 10.0
CROP_PAD = 0.12  # crop padding, fraction of line height
BBOX_PAD = 0.05  # bbox padding, fraction of line height
CROP_MIN_H, CROP_MAX_H, MAX_UPSCALE = 80, 160, 2.0
CROP_INK_PCT = 90.0  # this percentile of the line's ink darkness is drawn pure black in the crop
CROP_NEAR_PX = 5  # the crop keeps pixels within this (elliptic, px) dilation of the line's own ink
EXTRA_LINES = 5  # line cap = settings.max_steps + EXTRA_LINES
FRACTION_SHARE = 0.85  # share of a band's ink that must sit right over/under bars to merge
MIN_STRONG_INK = 0.0003  # share of page pixels that must be clearly dark ink (one short line is ~0.08%)
MIN_CHAR_FRAC = 0.007  # a line needs a symbol at least this tall (fraction of the image's long side)
MAX_INK_FRACTION = 0.25  # more "ink" than this is not a page of handwriting (photo, texture, dark scene)


@dataclass
class LineCrop:
    index: int
    bbox: BBox
    png: bytes
    ink_ratio: float  # fraction of the (unscaled, padded) crop covered by this line's ink


@dataclass
class _Band:
    y0: int
    y1: int  # inclusive
    comps: set[int] = field(default_factory=set)
    split_below: bool = False  # this band is the lower part of a band that `_split` cut


@dataclass
class PageAnalysis:
    """Segmentation result plus the measurements behind it (for debugging, tests and evals)."""

    crops: list[LineCrop]
    skew_deg: float = 0.0
    stroke_width: float = 0.0
    char_height: float = 0.0
    thresholds: tuple[float, float] = (0.0, 0.0)
    reason: str = ""  # why no lines were returned, if so


# ------------------------------------------------------------------------------------ ink map


def _ink_gray(bgr: np.ndarray) -> np.ndarray:
    b, g, r = cv2.split(bgr)
    v = cv2.max(cv2.max(b, g), r)
    luma = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return cv2.addWeighted(v.astype(np.float32), 0.75, luma.astype(np.float32), 0.25, 0.0)


def _small_background(gray: np.ndarray) -> tuple[np.ndarray, float]:
    """Paper brightness at ~400 px scale (morphological closing removes the writing) and the scale factor."""
    h, w = gray.shape
    f = max(1.0, max(h, w) / 400.0)
    small = cv2.resize(gray, (max(1, round(w / f)), max(1, round(h / f))), interpolation=cv2.INTER_AREA)
    k = max(5, int(round(max(small.shape) / 25)) | 1)
    return cv2.morphologyEx(small, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))), f


def _darkness(gray: np.ndarray, small_bg: np.ndarray) -> np.ndarray:
    h, w = gray.shape
    bg = cv2.resize(small_bg, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.clip(1.0 - gray / np.maximum(bg, 8.0), 0.0, 1.0)


def darkness_map(bgr: np.ndarray) -> np.ndarray:
    """Per-pixel ink darkness in 0..1 relative to the local paper background (shadow-invariant)."""
    gray = _ink_gray(bgr)
    return _darkness(gray, _small_background(gray)[0])


# ------------------------------------------------------------------------------------ paper (photo of a page on a desk)

PAPER_MIN_CONTRAST = 30.0  # paper vs desk brightness (8-bit levels)
PAPER_EDGE_MARGIN = 0.012  # ignore ink this close to the detected paper edge (fraction of the page's long side)
PAPER_MIN_EDGE_GRADIENT = 10.0  # levels / px at ~400 px scale. Measured: desk edges 27-69, soft shadows <= 2.4


def find_paper(small_bg: np.ndarray) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Locate the sheet of paper when the photo shows the desk around it.

    Works on the text-free background estimate: Otsu splits bright paper from the darker surroundings, and the
    split only counts as paper-vs-desk when the boundary is a sharp step (a soft shadow on the page is not).
    Returns (quad, mask) in small-scale coordinates: `quad` (4x2, tl/tr/br/bl) when the paper outline is a
    clean quadrilateral, else None; `mask` (bool) of the paper region, or None when there is no visible desk.
    """
    u8 = np.clip(small_bg, 0, 255).astype(np.uint8)
    hs, ws = u8.shape
    if min(hs, ws) < 32:
        return None, None
    _, bright = cv2.threshold(cv2.GaussianBlur(u8, (5, 5), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bright = bright > 0
    frac = float(bright.mean())
    if not 0.15 <= frac <= 0.97 or float(u8[bright].mean()) - float(u8[~bright].mean()) < PAPER_MIN_CONTRAST:
        return None, None
    opened = cv2.morphologyEx(bright.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(opened, connectivity=4)
    if n < 2:
        return None, None
    best = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    if st[best, cv2.CC_STAT_AREA] < 0.15 * hs * ws:
        return None, None
    contours, _ = cv2.findContours((lab == best).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contour = max(contours, key=cv2.contourArea)
    pts = contour[:, 0, :]
    inner = (pts[:, 0] > 2) & (pts[:, 0] < ws - 3) & (pts[:, 1] > 2) & (pts[:, 1] < hs - 3)
    if inner.sum() < 20:
        return None, None  # paper fills the frame
    g = np.hypot(cv2.Sobel(u8, cv2.CV_32F, 1, 0), cv2.Sobel(u8, cv2.CV_32F, 0, 1)) / 8.0
    g = cv2.dilate(g, np.ones((3, 3), np.uint8))
    if float(np.median(g[pts[inner, 1], pts[inner, 0]])) < PAPER_MIN_EDGE_GRADIENT:
        return None, None  # soft boundary: a shadow on the page, not the edge of the page
    hull = cv2.convexHull(contour)
    mask = np.zeros((hs, ws), np.uint8)
    cv2.fillPoly(mask, [hull[:, 0, :]], 1)
    peri = cv2.arcLength(hull, True)
    quad = None
    for eps in (0.01, 0.02, 0.03, 0.05, 0.08):
        approx = cv2.approxPolyDP(hull, eps * peri, True)
        if len(approx) == 4:
            q = approx[:, 0, :].astype(np.float32)
            if cv2.isContourConvex(approx) and cv2.contourArea(approx) >= 0.92 * cv2.contourArea(hull):
                quad = _order_quad(q)
            break
    return quad, mask > 0


def _edge_band(small_bg: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Full-res mask of pixels near a sharp step in the paper background (page edges, desk strips, holes).

    Dividing by the background leaves a thin line of false 'ink' along such steps; soft shadows have no
    sharp step and are unaffected.
    """
    u8 = np.clip(small_bg, 0, 255).astype(np.uint8)
    g = np.hypot(cv2.Sobel(u8, cv2.CV_32F, 1, 0), cv2.Sobel(u8, cv2.CV_32F, 0, 1)) / 8.0
    band = cv2.dilate((g > PAPER_MIN_EDGE_GRADIENT).astype(np.uint8), np.ones((5, 5), np.uint8))
    return cv2.resize(band, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST) > 0


def _order_quad(q: np.ndarray) -> np.ndarray:
    s, d = q.sum(axis=1), q[:, 0] - q[:, 1]
    return np.array([q[np.argmin(s)], q[np.argmax(d)], q[np.argmax(s)], q[np.argmin(d)]], np.float32)


def _paper_homography(quad: np.ndarray) -> tuple[np.ndarray, int, int]:
    """Homography mapping the paper quad (full-res image coords) onto an upright rectangle of similar size."""
    tl, tr, br, bl = quad
    w = int(round(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))))
    h = int(round(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))))
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32)
    return cv2.getPerspectiveTransform(quad.astype(np.float32), dst), w, h


def ink_thresholds(dark: np.ndarray) -> tuple[float, float, float] | None:
    """(low, high, ink_level) hysteresis thresholds, or None when there is no ink at all."""
    sample = dark[::3, ::3]
    paper = sample[sample <= np.percentile(sample, 70)]
    med = float(np.median(paper))
    mad = 1.4826 * float(np.median(np.abs(paper - med)))
    t0 = max(0.08, med + 5.0 * mad + 0.02)
    cand = sample[sample > t0]
    if cand.size < max(20, 1e-4 * sample.size):
        return None
    # 99th percentile: ink is often < 0.5% of pixels while faint grid/ruling can be 5-10% (a 95th percentile
    # landed on graph-paper grid lines and let them through the threshold).
    ink = float(np.percentile(cand, 99))
    t_low = max(t0, min(0.4 * ink, 0.35))
    t_high = max(t_low + 0.04, 0.6 * ink)
    if t_high > ink:  # ink barely above the noise floor
        return None
    return t_low, t_high, ink


def _hysteresis(dark: np.ndarray, t_low: float, t_high: float) -> np.ndarray:
    weak = (dark > t_low).astype(np.uint8)
    n, lab = cv2.connectedComponents(weak, connectivity=8)
    strong = np.bincount(lab[dark > t_high], minlength=n) > 0
    strong[0] = False
    return strong[lab]


# ------------------------------------------------------------------------------------ skew


def estimate_skew(mask: np.ndarray, max_deg: float = MAX_SKEW_DEG) -> float:
    """Rotation (degrees, OpenCV convention: positive = counter-clockwise) that makes text lines horizontal.

    Maximises the energy of the *derivative* of the horizontal projection profile (sharp line boundaries).
    Measured on synthetic pages rotated by random angles in [-9, 9] deg (30 pages): mean abs error 0.2 deg,
    max 2.3 deg; plain profile energy had mean 1.1 deg and failed (8.7 deg) on short, compact lines.
    """
    ys, xs = np.nonzero(mask)
    if xs.size < 30:
        return 0.0
    mask = mask[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    h, w = mask.shape
    f = min(1.0, 700.0 / max(h, w))
    small = cv2.resize(mask.astype(np.float32), (max(8, int(w * f)), max(8, int(h * f))), interpolation=cv2.INTER_AREA)
    hs, ws = small.shape
    side = int(np.ceil(np.hypot(hs, ws))) + 4
    canvas = np.zeros((side, side), np.float32)
    oy, ox = (side - hs) // 2, (side - ws) // 2
    canvas[oy : oy + hs, ox : ox + ws] = small
    center = (side / 2, side / 2)

    def score(a: float) -> float:
        r = cv2.warpAffine(canvas, cv2.getRotationMatrix2D(center, a, 1.0), (side, side), flags=cv2.INTER_LINEAR)
        d = np.diff(r.sum(axis=1))
        return float(np.dot(d, d))

    coarse = np.arange(-max_deg, max_deg + 1e-6, 0.5)
    scores = [score(a) for a in coarse]
    best = float(coarse[int(np.argmax(scores))])
    fine = np.arange(best - 0.5, best + 0.5 + 1e-6, 0.1)
    fine_scores = [score(a) for a in fine]
    best = float(fine[int(np.argmax(fine_scores))])
    if abs(best) < 0.25 or max(fine_scores) < 1.01 * score(0.0):
        return 0.0
    return best


def _rotation(w: int, h: int, angle: float) -> tuple[np.ndarray, int, int]:
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(np.ceil(h * sin + w * cos)), int(np.ceil(h * cos + w * sin))
    M[0, 2] += nw / 2 - w / 2
    M[1, 2] += nh / 2 - h / 2
    return M, nw, nh


# ------------------------------------------------------------------------------------ ruling


LINE_GAP = 0.025  # max gap inside a ruled line, fraction of page width (wider gaps let '=' + a bar chain up)
LINE_EDGE_TOL = 0.06  # a ruled line ends within this fraction of the page width from a page edge


def _is_page_line(x0: int, x1: int, left: int, right: int, frac: float) -> bool:
    """A run from x0 to x1 on a page spanning left..right is ruling-like: it spans >= frac of the page and
    reaches both edges, or spans >= 0.6 of it and reaches one edge (fraction bars reach neither)."""
    width = right - left + 1
    tol = max(4, LINE_EDGE_TOL * width)
    near_left, near_right = x0 - left <= tol, right - x1 <= tol
    span = (x1 - x0 + 1) / width
    return (span >= frac and near_left and near_right) or (span >= max(frac, 0.6) and (near_left or near_right))


def _long_lines(mask: np.ndarray, valid: np.ndarray, frac: float = 0.45) -> np.ndarray:
    """Pixels of straight horizontal lines that chain across >= `frac` of the page and reach a page edge."""
    h, w = mask.shape
    m = mask.astype(np.uint8)
    run_len = max(15, int(0.15 * w))
    tol = cv2.dilate(m, np.ones((3, 1), np.uint8))
    tol = cv2.morphologyEx(tol, cv2.MORPH_CLOSE, np.ones((1, 5), np.uint8))
    runs = cv2.morphologyEx(tol, cv2.MORPH_OPEN, np.ones((1, run_len), np.uint8))
    if not runs.any():
        return np.zeros_like(mask, dtype=bool)
    gap = max(5, int(LINE_GAP * w))
    chains = cv2.dilate(runs, np.ones((5, gap), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(chains, connectivity=8)
    cols = np.arange(w)
    keep = np.zeros(n, bool)
    for i in range(1, n):
        x, y, cw, ch, _ = st[i]
        x0, x1 = x + gap // 2, x + cw - 1 - gap // 2
        yc = min(h - 1, y + ch // 2)
        row_valid = cols[valid[yc]]
        if row_valid.size:
            keep[i] = _is_page_line(x0, x1, int(row_valid[0]), int(row_valid[-1]), frac)
    sel = (keep[lab] & (runs > 0)).astype(np.uint8)
    return (cv2.dilate(sel, np.ones((5, 1), np.uint8)) > 0) & mask


def _straight_lines(mask: np.ndarray, valid: np.ndarray, frac: float = 0.45, max_deg: float = 4.0) -> np.ndarray:
    """Band (+-3 px) around straight horizontal lines at any angle within +-`max_deg` that have ink on
    >= `frac` of the page width and reach a page edge.

    Complements `_long_lines` (which needs the line to be level after deskewing): margin and grid lines
    can be tilted relative to the text by perspective or curl. Works on a 2x max-pooled copy: shear by each
    candidate angle and look for rows with enough ink. Text cannot reach 45% support along one straight row.
    """
    h, w = mask.shape
    hs, ws = h // 2, w // 2
    if hs < 8 or ws < 8:
        return np.zeros_like(mask, dtype=bool)
    pooled = (cv2.resize(mask[: hs * 2, : ws * 2].astype(np.uint8), (ws, hs), interpolation=cv2.INTER_AREA) > 0)
    pooled = cv2.dilate(pooled.astype(np.uint8), np.ones((2, 1), np.uint8))
    vpool = valid[: hs * 2 : 2, : ws * 2 : 2]
    width = np.maximum(1, vpool.sum(axis=1))
    out = np.zeros((h, w), np.uint8)
    cx = ws / 2
    found = []
    for a in np.arange(-max_deg, max_deg + 1e-6, 0.25):
        t = float(np.tan(np.radians(a)))
        S = np.array([[1, 0, 0], [-t, 1, t * cx]], np.float32)  # y' = y - t (x - cx)
        sheared = cv2.warpAffine(pooled, S, (ws, hs), flags=cv2.INTER_NEAREST)
        support = sheared.sum(axis=1) / width
        for y in np.nonzero(support >= frac)[0]:
            found.append((float(support[y]), float(a), int(y), sheared[y]))
    found.sort(key=lambda f: -f[0])
    taken: list[tuple[float, int]] = []
    max_gap = max(3, int(LINE_GAP * ws))
    for _, a, y, row in found:
        if any(abs(y - ty) <= 3 and abs(a - ta) <= 1.0 for ta, ty in taken):
            continue
        xs = np.nonzero(row)[0]
        vx = np.nonzero(vpool[min(hs - 1, y)])[0]
        if xs.size == 0 or vx.size == 0:
            continue
        breaks = np.nonzero(np.diff(xs) > max_gap)[0]  # longest stretch with only small gaps
        starts, ends = np.r_[0, breaks + 1], np.r_[breaks, xs.size - 1]
        k = int(np.argmax(xs[ends] - xs[starts]))
        if not _is_page_line(int(xs[starts[k]]), int(xs[ends[k]]), int(vx[0]), int(vx[-1]), frac):
            continue
        taken.append((a, y))
        t = float(np.tan(np.radians(a)))
        y_full0 = 2 * (y + t * (0 - cx))
        y_full1 = 2 * (y + t * (ws - cx))
        cv2.line(out, (0, int(round(y_full0))), (w - 1, int(round(y_full1))), 1, thickness=7)
    return (out > 0) & mask


def _lines_hv(mask: np.ndarray, valid: np.ndarray) -> np.ndarray:
    horiz = _long_lines(mask, valid) | _straight_lines(mask, valid)
    mt, vt = mask.T.copy(), valid.T.copy()
    vert = (_long_lines(mt, vt) | _straight_lines(mt, vt)).T
    return horiz | vert


def remove_ruling(mask: np.ndarray, dark: np.ndarray, valid: np.ndarray, t_sens: float, t_high: float) -> np.ndarray:
    """Remove ruled lines, grid lines, margin lines and page edges (long straight lines) from a binary mask.

    Faint ruling is only partly above the ink threshold, so its fragments would survive a search in the ink
    mask and glue onto letters that sit on the line. Lines are therefore also searched in a more sensitive
    mask (`dark > t_sens`, where they are continuous), and those pixels are removed unless they are strong ink
    (strokes crossing a ruled line keep their dark core).
    """
    faint = _lines_hv(dark > t_sens, valid) & (dark < t_high)
    return mask & ~faint & ~_lines_hv(mask, valid)


# ------------------------------------------------------------------------------------ analysis


def _empty(reason: str, **kw: object) -> PageAnalysis:
    log.info("segmentation found no lines: %s", reason)
    return PageAnalysis(crops=[], reason=reason, **kw)  # type: ignore[arg-type]


def analyze_page(img: LoadedImage) -> PageAnalysis:
    """Full segmentation with diagnostics. `segment_lines` returns only `.crops`."""
    bgr = img.array
    H0, W0 = bgr.shape[:2]
    if min(H0, W0) < 16:
        return _empty("image too small")
    gray0 = _ink_gray(bgr)
    small_bg0, f0 = _small_background(gray0)
    quad, paper_small = find_paper(small_bg0)
    T_paper = np.eye(3)
    if quad is not None:  # photo of a page on a desk: rectify the page, drop everything outside it
        T_paper, Wp, Hp = _paper_homography(quad * f0)
        page = cv2.warpPerspective(bgr, T_paper, (Wp, Hp), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        gray_p = _ink_gray(page)
        small_bg_p = _small_background(gray_p)[0]
        dark0 = _darkness(gray_p, small_bg_p)
        valid0 = ~_edge_band(small_bg_p, (Hp, Wp))
        edge = max(4, int(round(PAPER_EDGE_MARGIN * max(Wp, Hp))))
        valid0[:edge], valid0[-edge:], valid0[:, :edge], valid0[:, -edge:] = False, False, False, False
    else:
        dark0 = _darkness(gray0, small_bg0)
        valid0 = ~_edge_band(small_bg0, (H0, W0))
        if paper_small is not None:  # desk visible but the outline is not a clean quadrilateral: mask only
            erode = max(3, int(round(PAPER_EDGE_MARGIN * max(paper_small.shape))) * 2 + 1)
            paper = cv2.erode(paper_small.astype(np.uint8), np.ones((erode, erode), np.uint8))
            valid0 &= cv2.resize(paper, (W0, H0), interpolation=cv2.INTER_NEAREST) > 0
    dark0 = np.where(valid0, dark0, 0.0).astype(np.float32)
    Hd, Wd = dark0.shape
    th = ink_thresholds(dark0)
    if th is None:
        return _empty("no ink")
    t_low, t_high, _ = th
    n_valid = max(1, int(valid0.sum()))
    strong = float((dark0 > t_high).sum()) / n_valid
    weak = float(((dark0 > 0.08) & (dark0 <= t_low)).sum()) / n_valid
    # writing = paper + a little clearly dark ink; a desk / fabric texture is mostly mid-gray "almost ink"
    if strong < MIN_STRONG_INK or (weak > 0.3 and strong < 0.002):
        return _empty("no clearly dark ink (blank page or texture)", thresholds=(t_low, t_high))
    mask0 = _hysteresis(dark0, t_low, t_high)
    if mask0.mean() > 0.4:
        return _empty("not a page of writing (too much dark area)", thresholds=(t_low, t_high))

    skew = estimate_skew(mask0)
    if skew:
        M, W, H = _rotation(Wd, Hd, skew)
        dark = cv2.warpAffine(dark0, M, (W, H), flags=cv2.INTER_LINEAR, borderValue=0.0)
        valid = cv2.warpAffine(valid0.astype(np.uint8), M, (W, H), flags=cv2.INTER_NEAREST) > 0
        mask = _hysteresis(dark, t_low, t_high)
    else:
        M, W, H = cv2.getRotationMatrix2D((0, 0), 0, 1.0), Wd, Hd
        dark, valid, mask = dark0, valid0, mask0
    # final frame <- original normalized image: rotation after paper homography; crops are cut in the final
    # frame, boxes are mapped back through the inverse (with perspective division)
    T_inv = np.linalg.inv(np.vstack([M, [0.0, 0.0, 1.0]]) @ T_paper)

    mask = remove_ruling(mask, dark, valid, max(0.06, 0.5 * t_low), t_high)
    m8 = mask.astype(np.uint8)
    dt = cv2.distanceTransform(m8, cv2.DIST_L2, 3)
    ink_dt = dt[mask]
    if ink_dt.size == 0:
        return _empty("no ink after removing ruled lines", skew_deg=skew, thresholds=(t_low, t_high))
    sw = float(max(1.0, 4.0 * (ink_dt.mean() - 0.5)))

    n, lab, st, _ = cv2.connectedComponentsWithStats(m8, connectivity=8)
    if n > 20000:
        return _empty("texture, not writing", skew_deg=skew, thresholds=(t_low, t_high))
    idx = np.arange(1, n)
    xs, ys, cws, chs, areas = (st[1:, k] for k in range(5))
    max_dt = np.asarray(ndimage.maximum(dt, lab, idx)) if n > 1 else np.zeros(0)
    keep = areas >= max(3.0, 0.5 * sw * sw)
    keep &= max_dt <= 1.5 * sw + 2.0  # solid blobs: shadows, fingers, objects
    keep &= (chs <= 0.5 * H) & (cws <= 0.9 * W)
    touches = (xs <= 1) | (ys <= 1) | (xs + cws >= W - 1) | (ys + chs >= H - 1)
    thin_edge = touches & (((cws > 0.3 * W) & (chs < 3 * sw)) | ((chs > 0.3 * H) & (cws < 3 * sw)))
    keep &= ~thin_edge
    if not keep.any():
        return _empty("no character-like ink", skew_deg=skew, stroke_width=sw, thresholds=(t_low, t_high))
    if areas[keep].sum() > MAX_INK_FRACTION * max(1, int(valid.sum())):
        return _empty("not a page of writing (too much ink)", skew_deg=skew, stroke_width=sw)

    char_like = keep & (chs >= max(2 * sw, 6)) & (cws <= 4 * chs)
    hc = float(np.median(chs[char_like])) if char_like.any() else float(np.median(chs[keep]))
    hc = max(hc, 4.0)
    # slivers along the frame border: leftovers of a page edge, a strip of desk, a punched-hole rim
    thin, long_ = np.minimum(cws, chs), np.maximum(cws, chs)
    mx, my = 0.04 * W, 0.02 * H
    vert_edge = ((xs <= mx) | (xs + cws >= W - mx)) & (chs >= 4 * cws) & (cws <= 0.4 * hc)
    horiz_edge = ((ys <= my) | (ys + chs >= H - my)) & (cws >= 4 * chs) & (chs <= 0.4 * hc) & (long_ >= 2 * hc)
    keep &= ~(vert_edge | horiz_edge) | (thin > 0.4 * hc)
    keep &= ~_hole_like(xs, ys, cws, chs, areas, max_dt, keep, sw, hc, W, H)
    if not keep.any():
        return _empty("no character-like ink", skew_deg=skew, stroke_width=sw, thresholds=(t_low, t_high))

    comp = _Comps(xs, ys, cws, chs, areas, keep, hc, sw, lab)
    bands = _initial_bands(comp, H)
    bands = _merge_fractions(bands, comp)
    bands = _merge_minor(bands, comp)
    bands = [b for band in bands for b in _split(band, comp, lab)]
    bands = _remerge_split_numerators(bands, comp)
    bands = _attach_small(bands, comp)
    min_char = MIN_CHAR_FRAC * max(H0, W0)
    bands = [b for b in bands if _is_real_line(b, comp, min_char)]
    bands.sort(key=lambda b: (b.y0 + b.y1) / 2)

    cap = get_settings().max_steps + EXTRA_LINES
    if len(bands) > cap:
        log.warning("segmentation found %d lines; keeping the %d with the most ink", len(bands), cap)
        bands = sorted(bands, key=lambda b: -sum(int(comp.area[c]) for c in b.comps))[:cap]
        bands.sort(key=lambda b: (b.y0 + b.y1) / 2)

    crops = []
    for i, band in enumerate(bands):
        crop = _make_crop(i, band, dark, lab, T_inv, (W0, H0))
        if crop is not None:
            crops.append(crop)
    for i, c in enumerate(crops):
        c.index = i
    return PageAnalysis(crops=crops, skew_deg=skew, stroke_width=sw, char_height=hc, thresholds=(t_low, t_high))


def segment_lines(img: LoadedImage) -> list[LineCrop]:
    """Per-line crops, top to bottom; [] when there is no usable ink (blank page, not handwriting)."""
    return analyze_page(img).crops


# ------------------------------------------------------------------------------------ binder holes

HOLE_MARGIN_X = 0.15  # a binder hole sits within this fraction of the page width from the left / right edge
HOLE_MARGIN_Y = 0.10  # ... or within this fraction of the page height from the top / bottom (top-bound pads)
HOLE_ISOLATION = 1.5  # no other ink within this many character heights on the same rows


def _hole_like(xs: np.ndarray, ys: np.ndarray, cws: np.ndarray, chs: np.ndarray, areas: np.ndarray,
               max_dt: np.ndarray, keep: np.ndarray, sw: float, hc: float, W: int, H: int) -> np.ndarray:
    """Components that are binder holes (or similar punched / ink blobs), not writing.

    Seen on the eval split: a hole-punch in the margin (a filled grey disc, a bit too small for the 'solid
    blob' rule above) was cropped as its own line and read by the vision model as `\\frac{1}{2}`, which then
    became the problem line. A component counts as a hole when ALL of these hold:
      * round: width / height in 0.45..2.2 (a hole at the page edge can be cut in half);
      * filled: area >= 65% of its box (a disc is 79%; bold glyphs measured <= 60%) and its thickest point
        >= 38% of its diameter (a disc: 50%; a bold glyph: ~40% of its *width* at most, a written '0' / 'o' is a
        ring: half a stroke) and >= 1.4x that of a typical character;
      * small but bigger than a dot: diameter between 1.75 typical stroke widths and 1.5 character heights;
      * at the edge of the page (HOLE_MARGIN_X / HOLE_MARGIN_Y);
      * isolated: no other kept ink within HOLE_ISOLATION character heights to the left or right on its rows,
        so a filled-in mark that is part of a line of writing is kept.
    Also dropped: an isolated thin upright stroke in the side margin that is taller than 1.6 character heights
    (a leftover piece of the red margin line; seen on a photo page, where it was read as `\\frac{1}{2}` too).
    """
    out = np.zeros(xs.size, bool)
    d = np.maximum(cws, chs).astype(np.float64)
    mn = np.minimum(cws, chs).astype(np.float64)
    aspect = cws / np.maximum(1, chs)
    # typical half stroke width = thickest point of a character (`sw` is a mean-based estimate that runs high on
    # thick, blurred photo strokes)
    chars = keep & (chs >= 0.5 * hc)
    half = float(np.median(max_dt[chars])) if chars.any() else 0.5 * sw
    cand = (
        keep
        & (aspect >= 0.45) & (aspect <= 2.2)
        & (areas >= 0.65 * cws * chs)
        & (max_dt >= 0.38 * mn) & (max_dt >= 1.4 * half)
        & (d >= 3.5 * half) & (d <= 1.5 * hc)
    )
    cx, cy = xs + cws / 2.0, ys + chs / 2.0
    side = (cx <= HOLE_MARGIN_X * W) | (cx >= (1 - HOLE_MARGIN_X) * W)
    cand &= side | (cy <= HOLE_MARGIN_Y * H) | (cy >= (1 - HOLE_MARGIN_Y) * H)
    # a short piece of a vertical margin line / page edge that survived ruling removal (too short to reach
    # the page edges): one thin upright stroke, taller than any digit, alone in the side margin
    cand |= keep & side & (cws <= 2.5 * sw) & (chs >= 1.6 * hc) & (chs >= 4 * cws)
    if not cand.any():
        return out
    others = np.nonzero(keep)[0]
    reach = HOLE_ISOLATION * hc
    for i in np.nonzero(cand)[0]:
        o = others[others != i]
        rows = (ys[o] <= ys[i] + chs[i] + 0.5 * hc) & (ys[o] + chs[o] >= ys[i] - 0.5 * hc)
        gap = np.maximum(xs[o] - (xs[i] + cws[i]), xs[i] - (xs[o] + cws[o]))
        same_rule = (gap < 0) & (cws[o] <= 2.5 * sw) & (chs[o] >= 2 * cws[o])  # other pieces of one upright line
        if not (rows & (gap <= reach) & ~same_rule).any():
            out[i] = True
    if out.any():
        log.info("segmentation dropped %d hole-like blob(s)", int(out.sum()))
    return out


# ------------------------------------------------------------------------------------ line building


class _Comps:
    """Component table (ids are 1-based to match the label image) plus horizontal bar segments."""

    def __init__(self, xs, ys, cws, chs, areas, keep, hc: float, sw: float, lab: np.ndarray) -> None:  # noqa: ANN001
        pad = np.zeros(1, dtype=np.int64)
        self.x0 = np.concatenate([pad, xs])
        self.y0 = np.concatenate([pad, ys])
        self.w = np.concatenate([pad, cws])
        self.h = np.concatenate([pad, chs])
        self.area = np.concatenate([pad, areas])
        self.keep = np.concatenate([[False], keep])
        self.x1 = self.x0 + self.w - 1
        self.y1 = self.y0 + self.h - 1
        self.hc, self.sw = hc, sw
        self.anchor = self.keep & ((self.h >= 0.35 * hc) | (self.w >= 0.8 * hc))
        thin = (self.area <= (2 * sw + 1) * self.w) & (self.h <= max(3 * sw, 0.3 * hc) + 0.12 * self.w)
        self.flat = self.anchor & (self.w >= np.maximum(3 * self.h, 0.5 * hc)) & thin  # slanted / wavy bars too
        segs = [(self.x0[i], self.y0[i], self.x1[i], self.y1[i]) for i in np.nonzero(self.flat)[0]]
        self.bars = np.array(segs + self._bar_runs(lab), dtype=np.int64).reshape(-1, 4)  # x0, y0, x1, y1

    def xc(self, i: int) -> float:
        return (self.x0[i] + self.x1[i]) / 2

    def _bar_runs(self, lab: np.ndarray) -> list[tuple[int, int, int, int]]:
        """Thin horizontal strokes >= 0.9 hc long, wherever they are, even when glued to other symbols.

        A handwritten fraction bar often touches the numerator or denominator (e.g. the closing parenthesis),
        so it is not a separate component; a horizontal opening still finds it (slants up to ~7 degrees).
        The overbar of a radical sign is skipped (top of a taller component whose ink starts left of it).
        """
        hc, sw = self.hc, self.sw
        mask = self.keep[lab].astype(np.uint8)
        length = max(8, int(round(0.9 * hc)))
        tol = cv2.dilate(mask, np.ones((3, 1), np.uint8))
        runs = cv2.morphologyEx(tol, cv2.MORPH_OPEN, np.ones((1, length), np.uint8))
        if not runs.any():
            return []
        _, rlab, st, _ = cv2.connectedComponentsWithStats(runs, connectivity=8)
        max_thick = 2 * sw + 3  # mean thickness (area / width); the 3-px dilation adds 2
        out = []
        for k, (x, y, w, h, a) in enumerate(st[1:], start=1):
            if a / w > max_thick or h > max_thick + 0.12 * w:  # not thin / too slanted
                continue
            sub = lab[y : y + h, x : x + w]
            owners = sub[(rlab[y : y + h, x : x + w] == k) & (mask[y : y + h, x : x + w] > 0)]
            if owners.size and self._is_radical_top(int(np.bincount(owners).argmax()), x, y + h - 1, w, lab):
                continue
            out.append((int(x), int(y), int(x + w - 1), int(y + h - 1)))
        return out

    def _is_radical_top(self, o: int, x: int, y_bottom: int, w: int, lab: np.ndarray) -> bool:
        """The run is the overbar of a radical: its component's ink below the run is only the tick at the left."""
        if self.y0[o] < y_bottom - 0.5 * self.hc or self.y1[o] - y_bottom < 0.5 * self.hc:
            return False
        ys, xs = np.nonzero(lab[y_bottom + 2 : self.y1[o] + 1, self.x0[o] : self.x1[o] + 1] == o)
        if xs.size == 0:
            return False
        return float(np.mean(xs + self.x0[o] < x + 0.15 * w)) >= 0.8


def _initial_bands(c: _Comps, H: int) -> list[_Band]:
    ids = np.nonzero(c.anchor)[0]
    diff = np.zeros(H + 1, np.int64)
    np.add.at(diff, c.y0[ids], 1)
    np.add.at(diff, c.y1[ids] + 1, -1)
    covered = np.cumsum(diff)[:H] > 0
    bands: list[_Band] = []
    row_band = np.full(H, -1)
    y = 0
    while y < H:
        if covered[y]:
            y1 = y
            while y1 + 1 < H and covered[y1 + 1]:
                y1 += 1
            row_band[y : y1 + 1] = len(bands)
            bands.append(_Band(y, y1))
            y = y1 + 1
        else:
            y += 1
    for i in ids:
        bands[row_band[c.y0[i]]].comps.add(int(i))
    return bands


def _band_bars(band: _Band, c: _Comps) -> np.ndarray:
    """Bar segments whose vertical centre lies inside the band."""
    if c.bars.size == 0:
        return c.bars
    yc = (c.bars[:, 1] + c.bars[:, 3]) / 2
    return c.bars[(yc >= band.y0) & (yc <= band.y1)]


def _bars_at_edge(band: _Band, c: _Comps, edge: str) -> list[np.ndarray]:
    """Bar segments with nothing of their own band above (edge='top') / below (edge='bottom') them."""
    out = []
    for bx0, by0, bx1, by1 in _band_bars(band, c):
        blocked = False
        for o in band.comps:
            if c.x1[o] < bx0 or c.x0[o] > bx1:
                continue
            if (edge == "top" and c.y1[o] < by0 - 1) or (edge == "bottom" and c.y0[o] > by1 + 1):
                blocked = True
                break
        if not blocked:
            out.append(np.array([bx0, by0, bx1, by1]))
    return out


def _split_equals_half(o: int, other: _Band, c: _Comps, partner_below: bool) -> bool:
    """`o` is one stroke of an '=' whose other stroke lies outside `other`, on the bar band's side.

    In tightly written fraction lines the top stroke of '=' can land in the numerator band (seen on dev:
    `x = 1/12`, messy pencil); it belongs to the line with the fraction bar, not to the numerator.
    """
    if not c.flat[o]:
        return False
    p = np.nonzero(c.keep & (c.h <= max(3 * c.sw, 0.3 * c.hc)) & (c.w >= 2 * c.h))[0]
    p = p[p != o]
    overlap = np.minimum(c.x1[p], c.x1[o]) - np.maximum(c.x0[p], c.x0[o]) + 1
    ratio = c.w[p] / max(1, int(c.w[o]))
    gap = (c.y0[p] - c.y1[o]) if partner_below else (c.y0[o] - c.y1[p])
    outside = (c.y0[p] > other.y1) if partner_below else (c.y1[p] < other.y0)
    ok = (overlap >= 0.5 * np.minimum(c.w[p], c.w[o])) & (ratio >= 0.5) & (ratio <= 2.0)
    return bool((ok & (gap >= 0) & (gap <= 0.45 * c.hc) & outside).any())


def _share_over_bars(other: _Band, bars: list[np.ndarray], c: _Comps, partner_below: bool) -> float:
    """Share of `other`'s ink centred over / under `bars` (or belonging to an '=' split across the bands)."""
    total = sum(int(c.area[o]) for o in other.comps)
    if total == 0 or not bars:
        return 0.0
    inside = 0
    for o in other.comps:
        xc = c.xc(o)
        for bx0, _, bx1, _ in bars:
            margin = 0.2 * (bx1 - bx0 + 1)
            if bx0 - margin <= xc <= bx1 + margin:
                inside += int(c.area[o])
                break
        else:
            if _split_equals_half(o, other, c, partner_below):
                inside += int(c.area[o])
    return inside / total


def _merge_fractions(bands: list[_Band], c: _Comps) -> list[_Band]:
    """Merge numerator / denominator bands into the band holding their fraction bar."""
    changed = True
    while changed and len(bands) > 1:
        changed = False
        for i in range(len(bands) - 1):
            a, b = bands[i], bands[i + 1]
            if b.y0 - a.y1 - 1 > 0.7 * c.hc:
                continue
            if _share_over_bars(a, _bars_at_edge(b, c, "top"), c, True) >= FRACTION_SHARE or _share_over_bars(
                b, _bars_at_edge(a, c, "bottom"), c, False
            ) >= FRACTION_SHARE or _fraction_halves(a, b, c):
                bands[i] = _Band(a.y0, b.y1, a.comps | b.comps)
                del bands[i + 1]
                changed = True
                break
    return bands


def _fraction_halves(a: _Band, b: _Band, c: _Comps) -> bool:
    """Two fractions on one line with their bars at different heights (seen on dev, lbs-0001 messy:
    `5x/5 = -10/5`): one bar ends up at the bottom edge of the upper band (its denominator below, in `b`) and the
    other at the top edge of the lower band (its numerator above, in `a`), so neither band alone is >= 85% over
    the other's bars. Merge when BOTH edges have a bar and BOTH bands are >= 85% fraction material: ink centred
    over / under one of those bars (or the bars themselves).

    An underlined answer does not qualify: the next line would need a bar at its very top with nothing of its
    own above it, i.e. a fraction whose numerator is in the band above, in which case merging is right.
    """
    bottom_a, top_b = _bars_at_edge(a, c, "bottom"), _bars_at_edge(b, c, "top")
    if not bottom_a or not top_b:
        return False
    bars = bottom_a + top_b
    return (_share_over_bars(a, bars, c, True) >= FRACTION_SHARE
            and _share_over_bars(b, bars, c, False) >= FRACTION_SHARE)


def _remerge_split_numerators(bands: list[_Band], c: _Comps) -> list[_Band]:
    """Give a fraction back the numerator that `_split` cut off it.

    When a numerator touches the line above, it starts in that line's band, away from its own bar, and `_split`
    then cuts it off as a line of its own (seen on the seen test split, rat-0014: `\\frac{x+2}{x+6}` read as two
    lines). Only the LOWER piece of such a cut can rejoin the band below, and only when the merged band holds a
    fraction structure (`_fraction_spans`: ink centred over AND under one bar that is about as wide as both) that
    crosses the boundary between the two. A plain underlined answer is never a `_split` piece unless it touched
    the line above, so it does not rejoin the next line here.
    """
    i = 0
    while i < len(bands) - 1:
        a, b = bands[i], bands[i + 1]
        # symbols that straddle the cut stay in both pieces; they belong to the line above, not the numerator
        core = _Band(a.y0, a.y1, {o for o in a.comps if c.y0[o] >= a.y0})
        if (
            a.split_below
            and core.comps
            and b.y0 - a.y1 - 1 <= 0.7 * c.hc
            and a.y1 - a.y0 + 1 <= 1.5 * c.hc
            and _share_over_bars(core, _bars_at_edge(b, c, "top"), c, True) >= FRACTION_SHARE
        ):
            merged = _Band(a.y0, b.y1, core.comps | b.comps, b.split_below)
            if any(s0 <= a.y1 < b.y0 <= s1 for s0, s1 in _fraction_spans(merged, c)):
                bands[i] = merged
                del bands[i + 1]
                continue
        i += 1
    return bands


def _hgap(a: _Band, b: _Band, c: _Comps) -> float:
    ax0, ax1 = min(c.x0[i] for i in a.comps), max(c.x1[i] for i in a.comps)
    bx0, bx1 = min(c.x0[i] for i in b.comps), max(c.x1[i] for i in b.comps)
    return float(max(0, max(ax0, bx0) - min(ax1, bx1)))


def _merge_minor(bands: list[_Band], c: _Comps) -> list[_Band]:
    """Small bands (exponents written high, accents, underlines) join the nearest neighbouring band."""
    i = 0
    while i < len(bands) and len(bands) > 1:
        band = bands[i]
        tallest = max(int(c.h[k]) for k in band.comps)
        if tallest >= 0.55 * c.hc or (band.y1 - band.y0 + 1) >= 0.6 * c.hc:
            i += 1
            continue
        best, best_score = None, np.inf
        for j, bias in ((i - 1, 1.0), (i + 1, 0.85)):  # slight preference for the line below (dots, exponents)
            if 0 <= j < len(bands):
                other = bands[j]
                vgap = max(0, (other.y0 - band.y1 - 1) if j > i else (band.y0 - other.y1 - 1))
                if vgap > 0.8 * c.hc:
                    continue
                s = bias * (vgap + 0.3 * _hgap(band, other, c))
                if s < best_score:
                    best, best_score = j, s
        if best is None:
            i += 1
            continue
        other = bands[best]
        bands[best] = _Band(min(band.y0, other.y0), max(band.y1, other.y1), band.comps | other.comps)
        del bands[i]
        i = 0 if best < i else i
    return bands


def _is_equals_partner(bar: np.ndarray, o: int, c: _Comps) -> bool:
    """`o` is the other stroke of an '=' (or similar) drawn with this bar, or the bar itself."""
    if not c.flat[o]:
        return False
    bx0, by0, bx1, by1 = bar
    ratio = c.w[o] / max(1, bx1 - bx0 + 1)
    vgap = max(c.y0[o] - by1, by0 - c.y1[o])
    return 0.5 <= ratio <= 2.0 and vgap <= 0.45 * c.hc


def _glyph_stroke(bar: np.ndarray, group: list[int], c: _Comps) -> bool:
    """The 'bar' is the base / top stroke of the one narrow symbol in `group` (a '2', 'z', '7', 'T'),
    not a fraction bar with a separate numerator or denominator."""
    if len(group) != 1:
        return False
    o = group[0]
    bx0, by0, bx1, by1 = bar
    inside = c.x0[o] <= (bx0 + bx1) / 2 <= c.x1[o] and c.y0[o] <= (by0 + by1) / 2 <= c.y1[o]
    return bool(inside and c.w[o] < 1.5 * c.hc)


def _join_bar_pieces(bars: np.ndarray) -> list[np.ndarray]:
    """Merge bar segments that overlap both horizontally and vertically (one slanted bar is often found as
    two shorter runs; seen on dev: a quadratic-formula bar found as 298-422 and 404-480, so the width test
    failed and the denominator was split off as its own line)."""
    joined: list[np.ndarray] = []
    for bar in sorted((np.asarray(b) for b in bars), key=lambda b: int(b[0])):
        last = joined[-1] if joined else None
        if last is not None and bar[0] <= last[2] and (
            (bar[1] <= last[3] and bar[3] >= last[1]) or _slant_continues(last, bar)
        ):
            joined[-1] = np.array([last[0], min(last[1], bar[1]), max(last[2], bar[2]), max(last[3], bar[3])])
        else:
            joined.append(bar)
    return joined


def _slant_continues(a: np.ndarray, b: np.ndarray) -> bool:
    """`b` continues the slanted bar `a` (seen on the seen test split, rat-0014: runs 129-179 at y 436-441 and
    163-240 at y 443-449): the pieces overlap for less than half of the shorter one and are at most 3 px apart
    vertically. The two strokes of an '=' overlap almost fully and are a stroke width or more apart."""
    overlap = min(int(a[2]), int(b[2])) - max(int(a[0]), int(b[0])) + 1
    shorter = min(int(a[2] - a[0]), int(b[2] - b[0])) + 1
    vgap = max(int(b[1] - a[3]), int(a[1] - b[3])) - 1
    return 0 < overlap < 0.5 * shorter and vgap <= 3


def _fraction_spans(band: _Band, c: _Comps) -> list[tuple[int, int]]:
    """Row spans (numerator top .. denominator bottom) of fraction structures inside a band.

    A bar counts as a fraction bar when there is ink right above AND right below it (possibly glued to it),
    centred within its extent, and the bar is at least ~70% as wide as both groups. The second stroke of an '='
    does not count, otherwise every '=' in tightly spaced lines (previous line above, partner stroke below)
    looked like a fraction.
    """
    spans = []
    reach, slack = 0.5 * c.hc, 0.3 * c.hc
    raw = _band_bars(band, c)
    joined = _join_bar_pieces(raw)
    # the joined bars, plus the raw pieces that were joined into something else: a flat component that is a bar
    # glued to a denominator's '(' is as tall as the denominator, and joining a thin run to it hid the run
    # (seen on the seen test split, rat-0010: numerator split off its fraction)
    known = {tuple(int(v) for v in b) for b in joined}
    candidates = joined + [b for b in raw if tuple(int(v) for v in b) not in known]
    for bar in candidates:
        bx0, by0, bx1, by1 = (int(v) for v in bar)
        bw = bx1 - bx0 + 1
        lo, hi = bx0 - 0.15 * bw, bx1 + 0.15 * bw
        near = [o for o in band.comps if lo <= c.xc(o) <= hi and not _is_equals_partner(bar, o, c)]
        above = [o for o in near if c.y0[o] <= by0 - slack and by0 - reach <= c.y1[o] <= by1 + slack]
        below = [o for o in near if c.y1[o] >= by1 + slack and by0 - slack <= c.y0[o] <= by1 + reach]
        if not above or not below or _glyph_stroke(bar, above, c) or _glyph_stroke(bar, below, c):
            continue
        w_above = max(c.x1[o] for o in above) - min(c.x0[o] for o in above) + 1
        w_below = max(c.x1[o] for o in below) - min(c.x0[o] for o in below) + 1
        if bw >= 0.7 * max(w_above, w_below):
            # each part counts for at most 1.3 character heights: a denominator glued onto the next line
            # (touching lines) must not protect that line too
            lim = 1.3 * c.hc
            top = min(int(max(c.y0[o], c.y1[o] - lim)) for o in above)
            bottom = max(int(min(c.y1[o], c.y0[o] + lim)) for o in below)
            spans.append((top, bottom))
    return spans


def _split(band: _Band, c: _Comps, lab: np.ndarray, depth: int = 0) -> list[_Band]:
    """Split a band that holds several touching lines at its emptiest row (never inside a fraction)."""
    height = band.y1 - band.y0 + 1
    if height <= 2.0 * c.hc or depth > 6 or len(band.comps) < 2:
        return [band]
    ids = np.fromiter(band.comps, dtype=np.int64)
    x0, x1 = int(c.x0[ids].min()), int(c.x1[ids].max())
    region = np.isin(lab[band.y0 : band.y1 + 1, x0 : x1 + 1], ids)
    prof = np.convolve(region.sum(axis=1).astype(np.float32), np.ones(3, np.float32) / 3, mode="same")
    nz = prof[prof > 0]
    if nz.size == 0:
        return [band]
    low = prof <= max(1.0, 0.35 * float(np.median(nz)))
    margin = int(0.6 * c.hc)
    low[:margin] = False
    low[height - margin :] = False
    for s0, s1 in _fraction_spans(band, c):  # a cut at row r keeps rows < r above: r in (s0, s1] splits it
        low[max(0, s0 - band.y0 + 1) : max(0, s1 - band.y0 + 1)] = False
    if not low.any():
        return [band]
    cand = np.nonzero(low)[0]
    best = cand[np.argmin(prof[cand] + 1e-3 * np.abs(cand - height / 2))]
    cut = band.y0 + int(best)
    upper = {int(i) for i in ids if c.y0[i] < cut}
    lower = {int(i) for i in ids if c.y1[i] >= cut}
    tall_up = any(c.h[i] >= 0.6 * c.hc and c.y1[i] < cut for i in upper)
    tall_lo = any(c.h[i] >= 0.6 * c.hc and c.y0[i] >= cut for i in lower)
    if not (tall_up and tall_lo):
        return [band]
    up = _Band(band.y0, cut - 1, upper, band.split_below)
    lo_band = _Band(cut, band.y1, lower, True)
    return _split(up, c, lab, depth + 1) + _split(lo_band, c, lab, depth + 1)


def _attach_small(bands: list[_Band], c: _Comps) -> list[_Band]:
    """Attach dots, decimal points and other small marks to the nearest line; drop isolated specks."""
    if not bands:
        return bands
    small = np.nonzero(c.keep & ~c.anchor)[0]
    if small.size == 0:
        return bands
    spans = []
    for b in bands:
        ids = list(b.comps)
        spans.append((min(c.x0[i] for i in ids), max(c.x1[i] for i in ids)))
    centers_y = np.array([(b.y0 + b.y1) / 2 for b in bands])
    for s in small:
        cy, cx = (c.y0[s] + c.y1[s]) / 2, c.xc(s)
        best, best_d = -1, np.inf
        for j in np.argsort(np.abs(centers_y - cy))[:3]:
            b = bands[j]
            dy = max(0.0, b.y0 - cy, cy - b.y1)
            dx = max(0.0, spans[j][0] - cx, cx - spans[j][1])
            if dy <= 0.8 * c.hc and dx <= 1.5 * c.hc and dy + 0.3 * dx < best_d:
                best, best_d = int(j), dy + 0.3 * dx
        if best >= 0:
            b = bands[best]
            b.comps.add(int(s))
            b.y0, b.y1 = min(b.y0, int(c.y0[s])), max(b.y1, int(c.y1[s]))
    return bands


def _is_real_line(band: _Band, c: _Comps, min_char: float) -> bool:
    if not band.comps:
        return False
    ids = list(band.comps)
    tallest = max(int(c.h[i]) for i in ids)
    ink = sum(int(c.area[i]) for i in ids)
    if tallest < min_char:
        return False  # too small to be writing anyone could read (paper texture, ruling remnants)
    if tallest < 0.45 * c.hc and ink < 3 * c.hc * c.sw:
        return False  # only specks / short dashes
    if all(c.flat[i] for i in ids) and (band.y1 - band.y0 + 1) < 0.5 * c.hc and len(ids) <= 2:
        return False  # a lone dash or ruling remnant
    return True


# ------------------------------------------------------------------------------------ crops


def _make_crop(
    index: int, band: _Band, dark: np.ndarray, lab: np.ndarray, T_inv: np.ndarray, size0: tuple[int, int]
) -> LineCrop | None:
    H, W = dark.shape
    ids = np.fromiter(band.comps, dtype=np.int64)
    rows = lab[band.y0 : band.y1 + 1]
    own_rows = np.isin(rows, ids)
    ys, xs = np.nonzero(own_rows)
    if xs.size == 0:
        return None
    ys = ys + band.y0
    lx0, lx1, ly0, ly1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
    line_h = ly1 - ly0 + 1
    pad = max(3, int(round(CROP_PAD * line_h)))
    rx0, rx1 = max(0, lx0 - pad), min(W, lx1 + pad + 1)
    ry0, ry1 = max(0, ly0 - pad), min(H, ly1 + pad + 1)
    own = np.zeros((ry1 - ry0, rx1 - rx0), bool)
    own[ys - ry0, xs - rx0] = True
    sub = dark[ry0:ry1, rx0:rx1]
    ref = max(0.05, float(np.percentile(sub[own], CROP_INK_PCT)))
    gray = 255.0 * (1.0 - np.clip(sub / ref, 0.0, 1.0))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (CROP_NEAR_PX, CROP_NEAR_PX))
    near = cv2.dilate(own.astype(np.uint8), kernel) > 0
    gray[~near] = 255.0
    crop = gray.astype(np.uint8)

    ch = crop.shape[0]
    if ch > CROP_MAX_H:
        s = CROP_MAX_H / ch
    elif ch < CROP_MIN_H:
        s = min(CROP_MIN_H / ch, MAX_UPSCALE)
    else:
        s = 1.0
    if s != 1.0:
        new = (max(1, round(crop.shape[1] * s)), max(1, round(ch * s)))
        crop = cv2.resize(crop, new, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    ok, buf = cv2.imencode(".png", crop)
    if not ok:  # pragma: no cover
        return None

    pts = np.stack([xs.astype(np.float64), ys.astype(np.float64), np.ones(xs.size)], axis=0)
    ox, oy, ow = T_inv @ pts
    ox, oy = ox / ow, oy / ow
    W0, H0 = size0
    bpad = max(2.0, BBOX_PAD * line_h)
    bx0, bx1 = max(0.0, ox.min() - bpad), min(float(W0), ox.max() + 1 + bpad)
    by0, by1 = max(0.0, oy.min() - bpad), min(float(H0), oy.max() + 1 + bpad)
    bbox = BBox(x=bx0 / W0, y=by0 / H0, w=(bx1 - bx0) / W0, h=(by1 - by0) / H0)
    return LineCrop(index=index, bbox=bbox, png=buf.tobytes(), ink_ratio=float(own.mean()))


# ------------------------------------------------------------------------------------ debugging


def debug_overlay(img: LoadedImage | np.ndarray, crops: list[LineCrop]) -> np.ndarray:
    """BGR copy of the image with each line box drawn and numbered (for eyeballing segmentation)."""
    arr = img.array if isinstance(img, LoadedImage) else img
    out = arr.copy() if arr.ndim == 3 else cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    h, w = out.shape[:2]
    colors = ((0, 160, 0), (200, 80, 0), (0, 90, 220), (160, 0, 160), (0, 150, 150))
    thick = max(1, round(max(h, w) / 600))
    for c in crops:
        col = colors[c.index % len(colors)]
        p0 = (int(c.bbox.x * w), int(c.bbox.y * h))
        p1 = (int((c.bbox.x + c.bbox.w) * w), int((c.bbox.y + c.bbox.h) * h))
        cv2.rectangle(out, p0, p1, col, thick)
        cv2.putText(out, str(c.index), (p0[0], max(12, p0[1] - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.4 * thick + 0.2, col, thick)
    return out
