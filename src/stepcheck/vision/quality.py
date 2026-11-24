"""Photo quality checks (blur, darkness, size) before we spend a slow vision-model call.

Measurements (on a grayscale copy resized so the long side is `NORM_SIDE` px):

* `blur_score`: **edge sharpness**, not the global variance of the Laplacian. Global Laplacian variance mostly
  measures how much of the page is covered by writing: sharp but sparse synthetic pages scored as low as 10
  while blank paper scored 88, so no fixed threshold works. Instead we look only at the strongest edges
  (stroke boundaries) and measure each edge's width as local contrast / peak gradient, which is contrast
  invariant (pencil == pen) and coverage invariant (empty paper is ignored). For an edge blurred by a Gaussian
  of sigma s px, the width is about 2.5*sqrt(s^2 + 1) px (a 1 px pre-smoothing suppresses sensor noise).
  `blur_score = 100 / median edge width`, so higher = sharper (sharp phone photo ~ 30-45, heavy blur < 8).
  An image with no real edges at all (blank page) gets a high score: it is not blurry, it is empty, and the
  segmentation step reports `no_math_found` for it.
* `brightness`: mean gray level; darkness is judged on the *paper level* (90th percentile of gray), since a
  page that is mostly dark desk or shadow can still have readable, well-lit writing.
* `contrast`: standard deviation of gray (reported, not used for a decision: sparse pages have low contrast).

Thresholds were calibrated with `python -m stepcheck.vision.calibrate` on SYNTHETIC pages (and checked against
the synthetic eval dev split + failure images); measured accept / reject rates are in that module's
docstring. Summary (SYNTHETIC): blur 57/57 readable accepted, 27/39 unreadable rejected; darkness 60/60 and
24/24; size 42/42 and 36/39; JPEG down to quality 10 never flagged; all 75 eval dev pages pass (lowest
blur_score 17.2, photo style). They err toward accepting: a rejected photo is a frustrated student, while a mediocre photo
that reaches the vision model can still be read, and the student can edit the transcript.
"""

from __future__ import annotations

import logging

import cv2
import numpy as np

from stepcheck.schemas import ErrorCode, ImageQuality
from stepcheck.vision.preprocess import LoadedImage

log = logging.getLogger(__name__)

NORM_SIDE = 1024
# Calibrated thresholds (see stepcheck.vision.calibrate).
MIN_BLUR_SCORE = 9.0  # median edge width 11 px at 1024 px ~ Gaussian sigma 4.4 px there (~7 px at 1600)
MIN_PAPER_LEVEL = 30.0  # 90th-percentile gray; ~ exposure 12% of a normal photo
MIN_SIDE = 160  # px, shorter side of the uploaded image
MIN_PIXELS = 100_000  # e.g. 400x250
MIN_EDGE_CONTRAST = 12.0  # gray levels; weaker 'edges' are noise / paper texture, not strokes
MIN_EDGE_PIXELS = 40


def _normalized_gray(img: LoadedImage) -> np.ndarray:
    gray = cv2.cvtColor(img.array, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    s = NORM_SIDE / max(h, w)
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR
    return cv2.resize(gray, (max(1, round(w * s)), max(1, round(h * s))), interpolation=interp)


def flatten_lighting(gray: np.ndarray) -> np.ndarray:
    """Divide out the paper background (closing at a scale far above stroke width) so lighting gradients,
    vignetting and shadows are not mistaken for soft edges; paper becomes ~255."""
    h, w = gray.shape
    f = max(1.0, max(h, w) / 256.0)
    small = cv2.resize(gray, (max(1, round(w / f)), max(1, round(h / f))), interpolation=cv2.INTER_AREA)
    k = max(5, int(round(max(small.shape) / 12)) | 1)
    bg = cv2.morphologyEx(small, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    bg = cv2.resize(bg, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    return np.clip(255.0 * gray.astype(np.float32) / np.maximum(bg, 8.0), 0, 255)


def edge_width(gray: np.ndarray) -> float | None:
    """Median width (px) of the strongest edges, contrast invariant; None if there are no real edges."""
    g = cv2.GaussianBlur(flatten_lighting(gray), (0, 0), 1.0)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    mag = cv2.magnitude(gx, gy)
    k = np.ones((31, 31), np.uint8)  # wider than the blur we want to detect (sigma ~ 7 px spans ~30 px)
    local_range = cv2.dilate(g, k) - cv2.erode(g, k)
    # an edge pixel: a local maximum of the gradient with real contrast around it
    peak = mag >= cv2.dilate(mag, np.ones((3, 3), np.uint8))
    cand = peak & (local_range >= MIN_EDGE_CONTRAST) & (mag > 0.5)
    if int(cand.sum()) < MIN_EDGE_PIXELS:
        return None
    m = mag[cand]
    strong = m >= np.percentile(m, 80)  # the cleanest edges: stroke boundaries, not texture
    widths = local_range[cand][strong] / m[strong]
    return float(np.median(widths))


def assess_quality(img: LoadedImage) -> ImageQuality:
    """Measure the photo and list problems that would make reading it unreliable."""
    gray = _normalized_gray(img)
    brightness = float(gray.mean())
    contrast = float(gray.std())
    paper_level = float(np.percentile(gray, 90))
    ew = edge_width(gray)
    blur_score = 100.0 / ew if ew else 100.0

    issues: list[ErrorCode] = []
    if min(img.width, img.height) < MIN_SIDE or img.width * img.height < MIN_PIXELS:
        issues.append("image_too_small")
    if paper_level < MIN_PAPER_LEVEL:
        issues.append("image_too_dark")
    elif blur_score < MIN_BLUR_SCORE:  # in a very dark photo, "blurry" is a symptom; report the cause only
        issues.append("image_too_blurry")
    log.debug("quality: blur %.1f paper %.0f bright %.0f contrast %.1f issues %s",
              blur_score, paper_level, brightness, contrast, issues)
    return ImageQuality(
        blur_score=round(blur_score, 2),
        brightness=round(brightness, 2),
        contrast=round(contrast, 2),
        width=img.width,
        height=img.height,
        ok=not issues,
        issues=issues,
    )
