"""assess_quality: every issue code, and no false alarms on normal (SYNTHETIC) pages."""

from __future__ import annotations

import numpy as np
import pytest
from vision_helpers import load

from stepcheck.schemas import ImageQuality
from stepcheck.vision import quality, synth
from stepcheck.vision.preprocess import load_image
from stepcheck.vision.segment import segment_lines


def _page(name: str = "clean", seed: int = 0) -> synth.SynthPage:
    return synth.preset(name, seed=seed)


@pytest.mark.parametrize("name", ["clean", "ruled", "graph", "pencil", "shadow", "skewed", "speckle", "hard"])
def test_normal_pages_pass(name: str) -> None:
    for seed in (0, 1):
        q = quality.assess_quality(load(_page(name, seed)))
        assert q.ok and q.issues == [], (name, seed, q)


def test_sparse_sharp_page_is_not_blurry() -> None:
    """Global Laplacian variance calls sparse pages blurry; the edge-width score must not."""
    page = synth.render_page(synth.PageSpec(lines=("x=2",), style=synth.InkStyle(size=40), width=1500, height=2000))
    q = quality.assess_quality(load(page))
    assert q.ok, q


def test_light_pencil_on_ruled_paper_passes() -> None:
    spec = synth.PageSpec(paper="ruled", margin_line=True, ink=(150, 150, 158), pencil=True,
                          style=synth.InkStyle(size=44, weight=0))
    assert quality.assess_quality(load(synth.render_page(spec))).ok


@pytest.mark.parametrize(
    ("degrade", "code"),
    [
        (lambda p: synth.blur(p, 0.3 * p.spec.style.size), "image_too_blurry"),
        (lambda p: synth.exposure(p, 0.05, 2.5), "image_too_dark"),
        (lambda p: synth.scale(p, 120 / max(p.rgb.shape[:2])), "image_too_small"),
    ],
)
def test_issue_codes(degrade, code: str) -> None:  # noqa: ANN001
    q = quality.assess_quality(load(degrade(_page("ruled", 2))))
    assert code in q.issues and not q.ok


def test_moderate_degradations_still_pass() -> None:
    p = _page("pencil", 3)
    for deg in (synth.blur(p, 0.05 * p.spec.style.size), synth.exposure(p, 0.3, 2.5),
                synth.scale(p, 700 / max(p.rgb.shape[:2])), synth.jpeg_roundtrip(p, 15)):
        q = quality.assess_quality(load(deg))
        assert q.ok, q


def test_blank_page_is_not_called_blurry_and_has_no_lines() -> None:
    """A blank page must end up as 'no_math_found' (segmentation), not as a blur problem."""
    page = synth.noise(synth.shadow(synth.render_page(synth.PageSpec(lines=())), 0.35, seed=2), 3.0)
    img = load(page)
    q = quality.assess_quality(img)
    assert "image_too_blurry" not in q.issues
    assert segment_lines(img) == []


def test_dark_photo_reports_darkness_not_blur() -> None:
    q = quality.assess_quality(load(synth.blur(synth.exposure(_page(), 0.03, 2.0), 6)))
    assert q.issues == ["image_too_dark"]


def test_fields_are_filled() -> None:
    img = load(_page())
    q = quality.assess_quality(img)
    assert isinstance(q, ImageQuality)
    assert (q.width, q.height) == (img.width, img.height)
    assert 200 < q.brightness <= 255 and q.contrast > 0 and q.blur_score > quality.MIN_BLUR_SCORE


def test_tiny_and_uniform_images_do_not_crash() -> None:
    for arr in (np.full((1, 1, 3), 128, np.uint8), np.zeros((40, 60, 3), np.uint8), np.full((300, 400, 3), 255, np.uint8)):
        q = quality.assess_quality(load_image(synth.encode(arr, "PNG")))
        assert q.width == arr.shape[1]


def test_edge_width_tracks_blur() -> None:
    gray = load(_page("clean", 4)).array[..., 1]
    widths = [quality.edge_width(synth.blur(_page("clean", 4), s).rgb[..., 1]) for s in (0, 3, 6, 10)]
    assert all(w is not None for w in widths)
    assert widths == sorted(widths)  # monotone: more blur, wider edges
    assert quality.edge_width(np.full_like(gray, 240)) is None
