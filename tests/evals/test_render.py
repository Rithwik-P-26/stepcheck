"""Tests for the SYNTHETIC handwriting renderer (evals/render)."""

from __future__ import annotations

import io
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from evals.render.__main__ import main as render_main
from evals.render.dataset import (
    DEFAULT_CASES,
    DEFAULT_MANIFEST,
    DEMO_CASES,
    REPO_ROOT,
    assign_styles,
    load_cases,
    plan_jobs,
    render_case,
    select_style_study,
)
from evals.render.failures import generate_failures, measure
from evals.render.fonts import load_fonts
from evals.render.mathparse import Frac, Script, Sqrt, parse_latex, unknown_commands
from evals.render.page import STYLES

PARSE_CASES = [
    (r"2(x+3)=14", None),
    (r"x=\frac{11}{2}", Frac),
    (r"\sqrt{12}=2\sqrt{3}", Sqrt),
    (r"x=2 \text{ or } x=-3", None),
    (r"x^{2}-5x+6=0", Script),
    (r"\sqrt[3]{27}=3", Sqrt),
    (r"-3x+5\le 11", None),
    (r"x=\pm 3", None),
    (r"\left(\frac{1}{2}\right)^{2}=\frac{1}{4}", None),
    (r"3\cdot 4 \times 2 \div 6 \neq 5", None),
    ("x² − 4 ≥ 0", Script),
    (r"\dfrac12 + \tfrac{1}{3}", Frac),
]


def _decode(data: bytes) -> np.ndarray:
    arr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    assert arr is not None
    return arr


@pytest.mark.parametrize("text,node_type", PARSE_CASES)
def test_parser_handles_step_syntax(text: str, node_type: type | None) -> None:
    tree = parse_latex(text)
    assert unknown_commands(tree) == []
    assert tree.children
    if node_type is not None:
        assert any(isinstance(c, node_type) for c in tree.children)


def test_unknown_command_is_reported() -> None:
    assert unknown_commands(parse_latex(r"\foo{x}+1")) == ["foo"]


def test_fonts_have_licences_and_core_glyphs() -> None:
    fonts = load_fonts()
    assert len(fonts) >= 6
    for f in fonts:
        assert (f.path.parent / "OFL.txt").exists()
        assert not (set("0123456789xyab+-=()/.,") & f.missing), f.name


@pytest.mark.parametrize("style", STYLES)
def test_render_is_deterministic(style: str) -> None:
    a = render_case(DEMO_CASES[1], style, seed=7)
    b = render_case(DEMO_CASES[1], style, seed=7)
    c = render_case(DEMO_CASES[1], style, seed=8)
    assert np.array_equal(a.image, b.image)
    assert a.boxes == b.boxes and a.kinds == b.kinds
    assert a.jpeg_bytes() == b.jpeg_bytes()
    assert a.image.shape != c.image.shape or not np.array_equal(a.image, c.image)


@pytest.mark.parametrize("case", DEMO_CASES, ids=[c["id"] for c in DEMO_CASES])
@pytest.mark.parametrize("style", STYLES)
def test_boxes_inside_page_and_ordered(case: dict, style: str) -> None:
    r = render_case(case, style, seed=3)
    assert len(r.boxes) == len(r.kinds) == len(r.texts)
    assert r.kinds.count("math") == len(case["steps"])
    assert [t for t, k in zip(r.texts, r.kinds) if k == "math"] == case["steps"]
    first_math = r.kinds.index("math")
    assert all(k == "header" for k in r.kinds[:first_math]) and all(k == "math" for k in r.kinds[first_math:])
    for i, b in enumerate(r.boxes):
        assert 0 <= b["x"] and 0 <= b["y"] and b["w"] > 0 and b["h"] > 0
        assert b["x"] + b["w"] <= 1 and b["y"] + b["h"] <= 1
        if i:
            prev = r.boxes[i - 1]
            assert prev["y"] + prev["h"] <= b["y"] + 1e-9, "line boxes must not overlap, top to bottom"


@pytest.mark.parametrize("case", DEMO_CASES[:4], ids=[c["id"] for c in DEMO_CASES[:4]])
def test_boxes_cover_all_ink_on_clean_pages(case: dict) -> None:
    r = render_case(case, "clean", seed=11)
    gray = cv2.cvtColor(r.image, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    inside = np.zeros_like(gray, bool)
    for b in r.boxes:
        x0, y0 = int(b["x"] * w), int(b["y"] * h)
        x1, y1 = int(round((b["x"] + b["w"]) * w)), int(round((b["y"] + b["h"]) * h))
        assert (gray[y0:y1, x0:x1] < 120).sum() > 20, "each box must contain ink"
        inside[max(0, y0 - 3):y1 + 3, max(0, x0 - 3):x1 + 3] = True
    dark_outside = ((gray < 150) & ~inside).sum()
    assert dark_outside < 30, f"{dark_outside} dark pixels outside the ground-truth boxes"


@pytest.mark.parametrize("style", STYLES)
def test_every_style_gives_decodable_jpeg(style: str) -> None:
    r = render_case(DEMO_CASES[4], style, seed=5)
    data = r.jpeg_bytes()
    arr = _decode(data)
    assert arr.shape[:2] == (r.meta["height"], r.meta["width"])
    assert Image.open(io.BytesIO(data)).format == "JPEG"
    assert max(arr.shape[:2]) <= 1600


def _ink_marks(rgb: np.ndarray) -> int:
    """Pixels much darker than their surroundings, ignoring full-width rules and the margin line."""
    g = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32), (0, 0), 1.5)
    dev = g - cv2.GaussianBlur(g, (0, 0), 15)
    dev = dev - np.median(dev, axis=1, keepdims=True)
    dev = dev - np.median(dev, axis=0, keepdims=True)
    return int((dev < -30).sum())


def _fake_cases(n_per_cat: int = 5) -> list[dict]:
    cats = ["linear_equation", "quadratic_equation", "radicals", "rational_equation"]
    out = []
    for split in ("dev", "test"):
        for cat in cats:
            for k in range(n_per_cat):
                out.append({"id": f"{cat[:4]}-{split}-{k}", "split": split, "category": cat,
                            "difficulty": 1 + k % 3, "steps": ["x+1=2", "x=1"], "image": True})
    return out


def test_style_assignment_is_stratified_and_deterministic() -> None:
    cases = _fake_cases()
    a, b = assign_styles(cases, 1), assign_styles(cases, 1)
    assert a == b and set(a) == {c["id"] for c in cases}
    for split in ("dev", "test"):
        counts = Counter(a[c["id"]] for c in cases if c["split"] == split)
        assert set(counts) == set(STYLES) and max(counts.values()) - min(counts.values()) <= 1
        for cat in {c["category"] for c in cases}:
            per_cat = Counter(a[c["id"]] for c in cases if c["split"] == split and c["category"] == cat)
            assert len(per_cat) == 4 and max(per_cat.values()) - min(per_cat.values()) <= 1


def test_style_study_picks_ten_per_split_across_categories() -> None:
    cases = _fake_cases()
    study = select_style_study(cases, 1)
    assert study == select_style_study(cases, 1)
    for split in ("dev", "test"):
        chosen = [c for c in cases if c["id"] in study and c["split"] == split]
        assert len(chosen) == 10
        assert len({c["category"] for c in chosen}) == 4
    jobs = plan_jobs(cases, 1)
    assert sum(j.primary for j in jobs) == len(cases)
    assert len(jobs) == len(cases) + 3 * 20


def test_cli_demo_run_writes_aligned_manifest(tmp_path: Path) -> None:
    rc = render_main(["--demo", "--out", str(tmp_path), "--workers", "1", "--no-failures", "--limit", "3"])
    assert rc == 0
    rows = [json.loads(line) for line in (tmp_path / "images_manifest.jsonl").read_text().splitlines()]
    by_id = {c["id"]: c for c in DEMO_CASES}
    expected = sorted(DEMO_CASES, key=lambda c: (c["split"], c["id"]))[:3]
    assert {r["id"] for r in rows if r["primary"]} == {c["id"] for c in expected}
    for r in rows:
        assert Path(r["path"]).name == f"{r['id']}__{r['style']}.jpg"
        assert (tmp_path / Path(r["path"]).name).exists()
        assert len(r["line_boxes"]) == len(r["line_kinds"])
        math_texts = [t for t, k in zip(r["line_texts"], r["line_kinds"]) if k == "math"]
        assert math_texts == by_id[r["id"]]["steps"]
        assert r["synthetic"] is True
    assert (tmp_path / "preview_sheet.jpg").exists()


@pytest.mark.skipif(not (DEFAULT_MANIFEST.exists() and DEFAULT_CASES.exists()), reason="dataset not rendered yet")
def test_committed_manifest_matches_cases() -> None:
    cases = {c["id"]: c for c in load_cases(DEFAULT_CASES)}
    rows = load_cases(DEFAULT_MANIFEST)
    img_ids = {i for i, c in cases.items() if c.get("image")}
    primaries = Counter(r["id"] for r in rows if r["primary"])
    assert set(primaries) == img_ids and set(primaries.values()) == {1}
    study = Counter(r["id"] for r in rows if r["style_study"])
    assert all(v == 4 for v in study.values())
    for r in rows:
        case = cases[r["id"]]
        assert r["split"] == case["split"]
        assert (REPO_ROOT / r["path"]).exists()
        assert [t for t, k in zip(r["line_texts"], r["line_kinds"]) if k == "math"] == case["steps"]
        assert len(r["line_boxes"]) == len(r["line_kinds"])
        for i, b in enumerate(r["line_boxes"]):
            assert 0 <= b["x"] and 0 <= b["y"] and b["x"] + b["w"] <= 1.0001 and b["y"] + b["h"] <= 1.0001
            if i:
                assert r["line_boxes"][i - 1]["y"] + r["line_boxes"][i - 1]["h"] <= b["y"] + 1e-4


def test_failure_images_have_expected_properties(tmp_path: Path) -> None:
    rows = generate_failures(tmp_path, seed=1)
    by_name = {Path(r["path"]).name: r for r in rows}
    normal = measure(render_case(DEMO_CASES[1], "notebook", seed=1).image)

    def load(name: str) -> np.ndarray:
        return np.asarray(Image.open(tmp_path / name).convert("RGB"))

    blurry = measure(load("blurry_heavy.jpg"))
    assert blurry["blur_score"] < 3 and blurry["blur_score"] < normal["blur_score"] / 10
    assert measure(load("very_dark.jpg"))["brightness"] < 35
    tiny = load("tiny_120x90.jpg")
    assert tiny.shape[:2] == (90, 120)
    for name in ("blank_white.jpg", "blank_ruled.jpg"):
        assert _ink_marks(load(name)) == 0, f"{name} must have no ink-like marks"
    for name in ("doodles.jpg", "word_problem.jpg"):
        assert _ink_marks(load(name)) > 5000, f"{name} must contain ink"
    assert by_name["word_problem.jpg"]["expected_code"] == "unsupported_problem_type"
    for name in ("truncated.jpg", "corrupt_header.jpg", "not_an_image.jpg"):
        data = (tmp_path / name).read_bytes()
        assert cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) is None
        with pytest.raises(Exception):
            Image.open(io.BytesIO(data)).load()
        assert by_name[name]["expected_code"] == "image_unreadable"
    codes = {r["expected_code"] for r in rows}
    assert codes == {"image_too_blurry", "image_too_dark", "image_too_small", "no_math_found",
                     "unsupported_problem_type", "image_unreadable"}
    assert (tmp_path / "failures_manifest.jsonl").exists()
