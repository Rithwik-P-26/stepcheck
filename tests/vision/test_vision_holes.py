"""Binder holes and other margin blobs must not become lines (robustness fix, eval known issue 3).

Synthetic pages (stepcheck.vision.synth) with hole-punches drawn the way the eval renderer draws them (a grey disc
with a darker inner disc in the left margin), plus the three seen eval pages where a hole / margin fragment was
cropped as a line and read as `\\frac{1}{2}`.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont
from vision_helpers import boxes, load, mean_iou

from stepcheck.vision import synth
from stepcheck.vision.preprocess import load_image
from stepcheck.vision.segment import _hole_like, segment_lines

SEEDS = (0, 1, 2, 3)
ROOT = Path(__file__).resolve().parents[2]


def _with_holes(page: synth.SynthPage, x: float, r: int, fracs: tuple[float, ...] = (0.12, 0.5, 0.88)) -> synth.SynthPage:
    """Draw binder holes like evals/render/page.py (grey disc + darker, offset inner disc)."""
    rgb = page.rgb.copy()
    h = rgb.shape[0]
    for f in fracs:
        cy = int(h * f)
        cv2.circle(rgb, (int(x), cy), r, (150, 148, 145), -1, cv2.LINE_AA)
        cv2.circle(rgb, (int(x) + 2, cy + 2), r - 3, (110, 108, 105), -1, cv2.LINE_AA)
    return synth.SynthPage(rgb, page.masks, page.spec)


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("r", [11, 14, 19])
def test_binder_holes_in_margin_are_not_lines(seed: int, r: int) -> None:
    page = _with_holes(synth.preset("ruled", seed=seed), x=30 + 2 * seed, r=r)
    crops = segment_lines(load(page))
    assert len(crops) == len(page.masks), (seed, r, [c.bbox for c in crops])
    assert mean_iou(page.line_boxes(), boxes(crops)) >= 0.7
    assert all(c.bbox.x > 0.05 for c in crops)  # nothing cropped from the hole column


@pytest.mark.parametrize("seed", SEEDS)
def test_binder_holes_on_a_photographed_page(seed: int) -> None:
    page = synth.on_desk(_with_holes(synth.preset("clean", seed=seed), x=34, r=15), seed=seed)
    crops = segment_lines(load(page))
    assert len(crops) == len(page.masks)


def test_holes_at_the_right_edge_and_top_of_a_pad() -> None:
    page = synth.preset("clean", seed=5)
    w = page.rgb.shape[1]
    page = _with_holes(page, x=w - 32, r=15)
    rgb = page.rgb.copy()
    for x in (300, 700, 1100):  # top-bound pad
        cv2.circle(rgb, (x, 40), 15, (110, 108, 105), -1, cv2.LINE_AA)
    page = synth.SynthPage(rgb, page.masks, page.spec)
    assert len(segment_lines(load(page))) == len(page.masks)


def _page(draw) -> list:  # noqa: ANN001
    im = Image.new("L", (900, 700), 255)
    d = ImageDraw.Draw(im)
    draw(d, ImageFont.load_default(size=56))
    rgb = cv2.cvtColor(np.asarray(im), cv2.COLOR_GRAY2RGB)
    return segment_lines(load_image(synth.encode(rgb, "PNG")))


def test_written_zero_alone_in_the_margin_is_still_a_line() -> None:
    """A ring ('0', 'o') is not a hole, even alone at the left edge."""
    def draw(d, f):  # noqa: ANN001, ANN202
        d.text((120, 200), "x+3=3", font=f, fill=0, anchor="ls", stroke_width=1)
        d.ellipse((30, 300, 62, 345), outline=0, width=5)  # a lone handwritten 0 at the margin
    crops = _page(draw)
    assert len(crops) == 2
    assert crops[1].bbox.x < 70 / 900


def test_filled_dot_that_is_part_of_a_line_is_kept() -> None:
    """A big filled mark right next to writing (a heavy bullet / dot) stays with its line."""
    def draw(d, f):  # noqa: ANN001, ANN202
        d.ellipse((40, 174, 60, 194), fill=0)  # filled disc in the margin ...
        d.text((72, 205), "2x=4", font=f, fill=0, anchor="ls", stroke_width=1)  # ... but text right beside it
        d.text((80, 330), "x=2", font=f, fill=0, anchor="ls", stroke_width=1)
    crops = _page(draw)
    assert len(crops) == 2
    assert crops[0].bbox.x < 42 / 900  # the dot is inside the first line's box


def test_isolated_filled_disc_in_margin_is_dropped() -> None:
    def draw(d, f):  # noqa: ANN001, ANN202
        d.ellipse((20, 80, 50, 110), fill=90)
        d.text((200, 205), "2x=4", font=f, fill=0, anchor="ls", stroke_width=1)
        d.text((200, 330), "x=2", font=f, fill=0, anchor="ls", stroke_width=1)
    assert len(_page(draw)) == 2


def test_hole_like_unit_rules() -> None:
    """Direct checks of the component rule: disc in margin yes; ring, small dot, mid-page disc, crowded disc no."""
    #          disc-margin ring-margin dot-margin disc-middle disc-beside-text + 6 characters of text
    xs = np.array([10, 10, 10, 500, 10] + [60, 110, 160, 210, 260, 310])
    ys = np.array([150, 300, 500, 600, 700] + [700] * 6)
    cws = np.array([30, 30, 6, 30, 30] + [40] * 6)
    chs = np.array([30, 30, 6, 30, 30] + [50] * 6)
    areas = np.array([700, 250, 30, 700, 700] + [500] * 6)
    max_dt = np.array([14.0, 3.0, 3.0, 14.0, 14.0] + [3.0] * 6)
    keep = np.ones(xs.size, bool)
    out = _hole_like(xs, ys, cws, chs, areas, max_dt, keep, sw=6.0, hc=50.0, W=1000, H=1200)
    assert out.tolist() == [True] + [False] * 10


def test_margin_line_fragment_is_dropped() -> None:
    xs, ys = np.array([100, 300, 340]), np.array([60, 400, 400])
    cws, chs = np.array([8, 40, 40]), np.array([95, 50, 50])
    out = _hole_like(xs, ys, cws, chs, np.array([150, 500, 500]), np.array([1.4, 3.0, 3.0]), np.ones(3, bool),
                     sw=5.0, hc=49.0, W=1235, H=1224)
    assert out.tolist() == [True, False, False]


@pytest.mark.parametrize(
    ("name", "n_lines"),
    [("fac-0011__notebook", 4), ("ls1-0015__photo", 3), ("ls2-0021__photo", 5)],
)
def test_seen_eval_pages_with_margin_blobs(name: str, n_lines: int) -> None:
    """Seen (old test split, now development data) pages where a hole / margin fragment was read as \\frac{1}{2}."""
    path = ROOT / "evals" / "data" / "images" / f"{name}.jpg"
    if not path.exists():
        pytest.skip("eval images not present")
    crops = segment_lines(load_image(path.read_bytes()))
    assert len(crops) == n_lines
    assert all(c.bbox.x > 0.1 for c in crops)
