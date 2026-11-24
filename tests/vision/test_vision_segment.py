"""segment_lines on SYNTHETIC pages with known line boxes (stepcheck.vision.synth)."""

from __future__ import annotations

import time

import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont
from vision_helpers import boxes, decode_png, iou, load, mean_iou, save_overlay

from stepcheck.vision import synth
from stepcheck.vision.preprocess import load_image
from stepcheck.vision.segment import CROP_MAX_H, CROP_MIN_H, analyze_page, darkness_map, debug_overlay, segment_lines

SEEDS = (0, 1, 2, 3)


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("name", synth.PRESETS)
def test_presets_line_count_and_iou(name: str, seed: int) -> None:
    page = synth.preset(name, seed=seed)
    img = load(page)
    crops = segment_lines(img)
    if seed == 0:
        save_overlay(f"overlay_{name}", img, crops)
    assert len(crops) == len(page.masks)
    assert mean_iou(page.line_boxes(), boxes(crops)) >= 0.7


@pytest.mark.parametrize("seed", SEEDS)
def test_photo_of_page_on_desk_with_perspective(seed: int) -> None:
    page = synth.on_desk(synth.preset("ruled", seed=seed), seed=seed)
    img = load(page)
    crops = segment_lines(img)
    if seed == 0:
        save_overlay("overlay_desk", img, crops)
    assert len(crops) == len(page.masks)
    assert mean_iou(page.line_boxes(), boxes(crops)) >= 0.7  # boxes are in the photo's frame, not the warped page


@pytest.mark.parametrize(
    "lines",
    [
        (r"\frac{x+1}{x-1}", r"x=2"),  # a line that is only a fraction
        (r"\frac{3}{4}+\frac{5}{6}", r"\frac{19}{12}"),  # several fractions, no '=' to glue them
        (r"x=\frac{11}{2}", r"\frac{a^{2}}{b_{1}}=1"),  # fraction next to other symbols, exponent + subscript
        (r"\sqrt{\frac{x}{4}}=3", r"\big(\frac{2}{3}\big)^{2}=\frac{4}{9}"),  # radical / tall parens around fractions
    ],
)
def test_stacked_fractions_stay_one_line(lines: tuple[str, ...]) -> None:
    for seed in SEEDS:
        page = synth.render_page(synth.PageSpec(lines=lines, line_gap=0.45, style=synth.InkStyle(size=54, seed=seed)))
        crops = segment_lines(load(page))
        assert len(crops) == len(lines), (seed, lines)
        assert mean_iou(page.line_boxes(), boxes(crops)) >= 0.7


def test_fraction_bar_touching_numerator_stays_one_line() -> None:
    """Handwritten bars often touch the numerator (here: the closing parenthesis)."""
    W, H = 900, 500
    im = Image.new("L", (W, H), 255)
    d = ImageDraw.Draw(im)
    f = ImageFont.load_default(size=56)
    d.text((120, 170), "3(x+6)", font=f, fill=0, anchor="ls", stroke_width=1)
    d.line([(105, 186), (350, 178)], fill=0, width=4)  # slanted bar up to the ')'
    d.line([(342, 178), (334, 160)], fill=0, width=4)  # ...glued onto the ')'
    d.text((150, 245), "x-2", font=f, fill=0, anchor="ls", stroke_width=1)
    d.text((120, 380), "x=5", font=f, fill=0, anchor="ls", stroke_width=1)
    rgb = cv2.cvtColor(np.asarray(im), cv2.COLOR_GRAY2RGB)
    crops = segment_lines(load_image(synth.encode(rgb, "PNG")))
    assert len(crops) == 2
    assert crops[0].bbox.y < 120 / H and crops[0].bbox.y + crops[0].bbox.h > 240 / H


def test_hard_symbols_dont_create_extra_lines() -> None:
    """Exponents, subscripts, i-dots, '=' strokes, radicals, tall parens and a big horizontal gap."""
    lines = (r"x^{2}+y^{2}=r^{2}", r"y_{1}=2i+3", r"\sqrt{x+9}=5", r"\big(\frac{a}{b}\big)^{2}", r"3\gap\gap x+2=11")
    for seed in SEEDS:
        page = synth.render_page(synth.PageSpec(lines=lines, line_gap=0.5, style=synth.InkStyle(size=50, seed=seed)))
        crops = segment_lines(load(page))
        assert len(crops) == len(lines)
        gap_line = crops[-1].bbox  # the coefficient and the variable far apart are still one box
        assert gap_line.w > 0.2


def test_tightly_spaced_lines_are_separated() -> None:
    for seed in SEEDS:
        page = synth.render_page(synth.PageSpec(lines=synth.SAMPLE_LINES[:8], line_gap=0.1,
                                                style=synth.InkStyle(size=48, seed=seed), seed=seed))
        crops = segment_lines(load(page))
        assert len(crops) == len(page.masks)
        assert mean_iou(page.line_boxes(), boxes(crops)) >= 0.7


@pytest.mark.parametrize("angle", [-9.0, -4.0, 2.5, 7.0])
def test_skew_estimate_and_box_mapping(angle: float) -> None:
    page = synth.rotate(synth.preset("clean", seed=1), angle)
    analysis = analyze_page(load(page))
    assert analysis.skew_deg == pytest.approx(-angle, abs=1.0)
    assert len(analysis.crops) == len(page.masks)
    assert mean_iou(page.line_boxes(), boxes(analysis.crops)) >= 0.7


def test_exif_rotated_upload_end_to_end() -> None:
    page = synth.preset("ruled", seed=2)
    img = load(page, exif_orientation=6)  # stored sideways, tagged
    crops = segment_lines(img)
    assert (img.width, img.height) == (page.rgb.shape[1] * 1600 // page.rgb.shape[0], 1600)
    assert mean_iou(page.line_boxes(), boxes(crops)) >= 0.7


def test_curled_page() -> None:
    page = synth.curl(synth.preset("ruled", seed=4), 12)
    crops = segment_lines(load(page))
    assert len(crops) == len(page.masks)
    assert mean_iou(page.line_boxes(), boxes(crops)) >= 0.7


def test_crops_are_clean_sized_pngs_in_order() -> None:
    page = synth.preset("shadow", seed=1)
    crops = segment_lines(load(page))
    assert [c.index for c in crops] == list(range(len(crops)))
    ys = [c.bbox.y for c in crops]
    assert ys == sorted(ys)
    for c in crops:
        arr = decode_png(c.png)
        assert arr.ndim == 2 and arr.dtype == np.uint8  # grayscale
        assert CROP_MIN_H <= arr.shape[0] <= CROP_MAX_H
        assert np.median(arr) >= 245  # background normalized to white (even inside the shadow)
        assert arr.min() <= 60  # ink dark
        assert 0.0 < c.ink_ratio < 0.6
        b = c.bbox
        assert 0 <= b.x and 0 <= b.y and b.x + b.w <= 1.0001 and b.y + b.h <= 1.0001


def test_tiny_line_is_upscaled_at_most_2x() -> None:
    page = synth.render_page(synth.PageSpec(lines=("x=2",), width=500, height=300, top=100, left=60,
                                            style=synth.InkStyle(size=22)))
    crops = segment_lines(load(page))
    assert len(crops) == 1
    h = decode_png(crops[0].png).shape[0]
    assert h <= CROP_MIN_H


@pytest.mark.parametrize("paper", ["plain", "ruled", "graph"])
def test_blank_page_returns_no_lines(paper: str) -> None:
    page = synth.render_page(synth.PageSpec(lines=(), paper=paper, margin_line=True))
    page = synth.shadow(page, 0.4, seed=1)
    assert segment_lines(load(synth.noise(page, 3.0))) == []


def test_desk_texture_and_dark_scene_return_no_lines() -> None:
    rng = np.random.default_rng(0)
    tex = cv2.GaussianBlur(rng.normal(0, 1, (900, 1200)).astype(np.float32), (0, 0), 2.0)
    desk = np.clip(np.array([90, 70, 55], np.float32) + 40 * tex[..., None], 0, 255).astype(np.uint8)
    assert segment_lines(load_image(synth.encode(desk, "JPEG", 85))) == []
    dark = np.clip(rng.normal(12, 4, (900, 1200, 3)), 0, 255).astype(np.uint8)
    assert segment_lines(load_image(synth.encode(dark, "JPEG", 85))) == []


def test_line_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STEPCHECK_MAX_STEPS", "3")
    page = synth.render_page(synth.PageSpec(lines=synth.SAMPLE_LINES[:10], line_gap=0.4, height=2400,
                                            style=synth.InkStyle(size=40)))
    crops = segment_lines(load(page))
    assert len(crops) == 3 + 5
    assert [c.index for c in crops] == list(range(8))


def test_debug_overlay_draws_boxes() -> None:
    img = load(synth.preset("clean", seed=0))
    crops = segment_lines(img)
    out = debug_overlay(img, crops)
    assert out.shape == img.array.shape and out.dtype == np.uint8
    assert not np.array_equal(out, img.array)
    assert np.array_equal(debug_overlay(img, []), img.array)


def test_boxes_overlap_ground_truth_one_to_one() -> None:
    page = synth.preset("ruled", seed=5)
    pred = boxes(segment_lines(load(page)))
    for g in page.line_boxes():  # every true line is matched by exactly one predicted box
        assert sum(iou(g, p) > 0.3 for p in pred) == 1


def test_performance_under_one_second_at_1600px() -> None:
    page = synth.preset("ruled", seed=7)
    img = load(synth.shadow(page, 0.4, seed=7))
    assert max(img.width, img.height) == 1600
    best = min(_timed(img) for _ in range(3))  # min of 3: other processes share the machine
    assert best < 1.0


def _timed(img: object) -> float:
    t = time.perf_counter()
    segment_lines(img)  # type: ignore[arg-type]
    return time.perf_counter() - t


def test_darkness_map_cancels_shadows() -> None:
    """Dividing by the estimated paper background: paper is ~0 darkness even under a strong shadow."""
    page = synth.shadow(synth.preset("pencil", seed=2), 0.55, seed=2)
    dark = darkness_map(load(page).array)
    ink = cv2.resize(np.any(page.masks, axis=0).astype(np.uint8), dark.shape[::-1]) > 0
    paper = ~cv2.dilate(ink.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    assert np.percentile(dark[paper], 99) < 0.12
    assert np.median(dark[ink]) > 0.25


def test_equals_stroke_level_with_numerator_stays_one_line() -> None:
    """Dev-split regression (messy pencil `x = 1/12`): the top stroke of '=' sits level with the numerator,
    the bottom stroke is short. Without the split-'=' rule the numerator band was cut off as its own line."""
    im = Image.new("L", (600, 450), 255)
    d = ImageDraw.Draw(im)
    d.line([(119, 268), (143, 289)], fill=0, width=4)  # x
    d.line([(143, 268), (119, 289)], fill=0, width=4)
    d.line([(201, 258), (234, 258)], fill=0, width=5)  # '=' top stroke, level with the numerator
    d.line([(202, 271), (229, 271)], fill=0, width=5)  # '=' bottom stroke (short)
    d.line([(268, 225), (268, 261)], fill=0, width=4)  # numerator 1
    d.line([(268, 225), (259, 233)], fill=0, width=4)
    d.line([(242, 272), (304, 272)], fill=0, width=6)  # fraction bar
    d.line([(255, 283), (255, 332)], fill=0, width=4)  # denominator 12
    d.line([(273, 305), (283, 300), (291, 308), (274, 331), (293, 331)], fill=0, width=4)
    rgb = cv2.cvtColor(np.asarray(im), cv2.COLOR_GRAY2RGB)
    crops = segment_lines(load_image(synth.encode(rgb, "PNG")))
    assert len(crops) == 1
    assert crops[0].bbox.y < 225 / 450 and crops[0].bbox.y + crops[0].bbox.h > 332 / 450


def test_pieces_of_one_slanted_bar_are_joined() -> None:
    """Dev-split regression (quadratic formula): one slanted bar found as two overlapping runs."""
    from stepcheck.vision.segment import _join_bar_pieces

    joined = _join_bar_pieces(np.array([[404, 1112, 480, 1118], [298, 1106, 422, 1115]]))
    assert [b.tolist() for b in joined] == [[298, 1106, 480, 1118]]
    # the two strokes of an '=' (no vertical overlap) and bars side by side stay separate
    eq = _join_bar_pieces(np.array([[200, 100, 240, 104], [201, 112, 238, 116], [300, 100, 340, 104]]))
    assert len(eq) == 3
