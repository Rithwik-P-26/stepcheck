"""SYNTHETIC failure images for the reliability (R3) evidence, with the error code each should produce.

Written to `evals/data/images/failures/` with `failures_manifest.jsonl`:
`{"path", "expected_code", "description", "decodable", "measured": {...}}`. `measured` holds the
blur score (variance of the Laplacian, same definition as `ImageQuality.blur_score`), mean brightness
and size, so the expected property can be checked without trusting this generator.
"""

from __future__ import annotations

import io
import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from evals.render.dataset import DEMO_CASES, rel_path, render_case, stable_seed
from evals.render.hand import Writer
from evals.render.page import PageLine, Ruling, _desk, _finish_photo, draw_ruling, make_paper, render_page, sample_hand

WORD_PROBLEM = [
    "A bakery sells muffins for 2 dollars each",
    "and cookies for 1 dollar each. Jo spent",
    "14 dollars and bought 9 items in total.",
    "How many muffins did Jo buy?",
]


def measure(img_rgb: np.ndarray) -> dict:
    """Quality numbers computed the same way the app reports them."""
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    return {
        "blur_score": round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 2),
        "brightness": round(float(gray.mean()), 2),
        "contrast": round(float(gray.std()), 2),
        "width": int(img_rgb.shape[1]),
        "height": int(img_rgb.shape[0]),
    }


def _jpeg(img: np.ndarray, quality: int = 88) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def _base_page(seed: int, style: str = "notebook") -> np.ndarray:
    return render_case(DEMO_CASES[1], style, seed).image


def _doodles(seed: int) -> np.ndarray:
    """Pen doodles (spirals, stars, wavy lines) on paper: ink, but no math."""
    rng = np.random.default_rng(stable_seed(seed, "doodles"))
    h, w = 1500, 1150
    paper = make_paper(rng, h, w, (248, 247, 242))
    hand = sample_hand(np.random.default_rng(1), "notebook", rng)
    writer = Writer(hand, rng)
    canvas = np.zeros((h * 3, w * 3), np.uint8)
    for _ in range(14):
        cx, cy = rng.uniform(150, w - 150) * 3, rng.uniform(150, h - 150) * 3
        r = rng.uniform(40, 110) * 3
        kind = rng.integers(0, 3)
        if kind == 0:
            ts = np.linspace(0, 6 * math.pi, 120)
            pts = [(cx + r * t / (6 * math.pi) * math.cos(t), cy + r * t / (6 * math.pi) * math.sin(t)) for t in ts]
        elif kind == 1:
            pts = [(cx + r * (1 if k % 2 == 0 else 0.4) * math.cos(k * math.pi / 5),
                    cy + r * (1 if k % 2 == 0 else 0.4) * math.sin(k * math.pi / 5)) for k in range(11)]
        else:
            xs = np.linspace(-r * 2, r * 2, 60)
            pts = [(cx + x, cy + r * 0.3 * math.sin(x / r * 3)) for x in xs]
        s = writer.stroke(pts, width=hand.pen_ratio * hand.digit_h * 3, taper=False)
        for (px, py), rad in zip(s.pts, s.radii):
            cv2.circle(canvas, (int(px * 16), int(py * 16)), max(8, int(rad * 16)), 255, -1, cv2.LINE_8, 4)
    cov = cv2.resize(canvas.astype(np.float32) / 255.0, (w, h), interpolation=cv2.INTER_AREA)
    ink = np.array([25, 45, 140], np.float32)
    return paper * (1 - cov[..., None]) + ink * cov[..., None]


def generate_failures(out_dir: Path, seed: int) -> list[dict]:
    """Write all failure images and their manifest; returns the manifest rows."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []

    def add(name: str, data: bytes, code: str, desc: str, img: np.ndarray | None) -> None:
        path = out_dir / name
        path.write_bytes(data)
        row = {"path": rel_path(path), "expected_code": code, "description": desc, "decodable": img is not None,
               "synthetic": True}
        if img is not None:
            dec = np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))
            row["measured"] = measure(dec)
        rows.append(row)

    rng = np.random.default_rng(stable_seed(seed, "failures"))
    page = _base_page(seed)
    blurry = cv2.GaussianBlur(page.astype(np.float32), (0, 0), 9.0)
    add("blurry_heavy.jpg", _jpeg(blurry), "image_too_blurry",
        "Synthetic notebook page with heavy Gaussian blur (sigma 9 px); text is not legible.", blurry)
    dark = page.astype(np.float32) * 0.09 + rng.normal(0, 2.0, page.shape)
    add("very_dark.jpg", _jpeg(dark), "image_too_dark",
        "Synthetic notebook page darkened to about 9% brightness, like a photo taken with the light off.", dark)
    h, w = page.shape[:2]
    crop = page[int(h * 0.05):int(h * 0.05) + int(w * 0.75), :]
    tiny = cv2.resize(crop, (120, 90), interpolation=cv2.INTER_AREA)
    add("tiny_120x90.jpg", _jpeg(tiny), "image_too_small", "Synthetic page downscaled to 120x90 pixels.", tiny)
    blank = _finish_photo(make_paper(rng, 1500, 1150, (250, 250, 248)), rng)
    add("blank_white.jpg", _jpeg(blank), "no_math_found",
        "Phone-style photo of blank white paper (lighting gradient, sensor noise), no writing.", blank)
    ruled = make_paper(rng, 1500, 1150, (248, 247, 240))
    draw_ruling(ruled, rng, Ruling(spacing=64, first_y=120, margin_x=150, color=(130, 175, 225), alpha=0.6))
    ruled = _finish_photo(ruled, rng)
    add("blank_ruled.jpg", _jpeg(ruled), "no_math_found", "Phone-style photo of a blank ruled notebook page.", ruled)
    wood = _finish_photo(_desk(np.random.default_rng(stable_seed(seed, "wood")), 1200, 1600, kind=0), rng, blur=False)
    add("texture_desk.jpg", _jpeg(wood, 80), "no_math_found", "Phone-style photo of a desk surface texture, no paper or writing.", wood)
    doodle = _doodles(seed)
    add("doodles.jpg", _jpeg(doodle), "no_math_found", "Pen doodles (spirals, stars, wavy lines) on paper; ink but no math.", doodle)
    prose = render_page([PageLine("prose", t) for t in WORD_PROBLEM], "notebook",
                        case_seed=stable_seed(seed, "prose"), style_seed=stable_seed(seed, "prose-style")).image
    add("word_problem.jpg", _jpeg(prose), "unsupported_problem_type",
        "Handwritten word problem written as prose (no working); word problems are out of scope.", prose)
    good = _jpeg(page)
    add("truncated.jpg", good[:400], "image_unreadable",
        "Valid JPEG cut off after 400 bytes (headers only, no image data).", None)
    corrupt = bytearray(good)
    corrupt[2:600] = rng.integers(0, 256, 598, dtype=np.uint8).tobytes()
    add("corrupt_header.jpg", bytes(corrupt), "image_unreadable",
        "JPEG whose header segments were overwritten with random bytes.", None)
    add("not_an_image.jpg", b"This is a plain text file with a .jpg name, not an image.\n", "image_unreadable",
        "Plain text file renamed to .jpg.", None)
    with open(out_dir / "failures_manifest.jsonl", "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, separators=(",", ":")) + "\n")
    return rows
