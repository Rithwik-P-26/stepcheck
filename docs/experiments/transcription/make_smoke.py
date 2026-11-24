"""Render a small SYNTHETIC smoke set of handwritten-font math lines (own images, not the eval set).

Used to smoke-test the transcription prompt before the eval-set images existed, and to probe the
autocorrection failure mode with deliberately wrong lines. Output: docs/experiments/transcription/
smoke/<font>/<nn>.png plus smoke/truth.jsonl. Run: uv run python docs/experiments/transcription/make_smoke.py
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent / "smoke"
FONTS = {
    "kalam": ROOT / "evals/data/fonts/kalam/Kalam-Regular.ttf",
    "indieflower": ROOT / "evals/data/fonts/indieflower/IndieFlower-Regular.ttf",
}

# (latex truth, note). "trap" lines contain a student mistake that a helpful model might "fix".
LINES: list[tuple[str, str]] = [
    ("2(x+3)=14", ""),
    ("2x+3=14", "trap: distribution error after 2(x+3)=14"),
    ("2x=11", ""),
    ("x=\\frac{11}{2}", ""),
    ("3x-7=2x+5", ""),
    ("x^{2}-5x+6=0", ""),
    ("(x-2)(x-3)=0", ""),
    ("x=2 \\text{ or } x=3", ""),
    ("\\frac{x+1}{2}=\\frac{3}{4}", ""),
    ("5-2x>9", ""),
    ("x>-2", "trap: inequality direction not flipped"),
    ("Solve for x", "non-math"),
    ("\\sqrt{x+4}=3", ""),
    ("x^{3}\\cdot x^{2}=x^{6}", "trap: exponent rule"),
    ("4+3\\cdot 2=14", "trap: order of operations"),
    ("\\frac{1}{2}+\\frac{1}{3}=\\frac{2}{5}", "trap: fraction addition"),
]

_TOKEN = re.compile(r"\\frac\{([^{}]*)\}\{([^{}]*)\}|\\sqrt\{([^{}]*)\}|\^\{([^{}]*)\}|\\text\{([^{}]*)\}|\\cdot|[^\\^]")


def _plain(s: str) -> str:
    return s.replace("\\cdot", "·")


def _layout(latex: str, font: ImageFont.FreeTypeFont, small: ImageFont.FreeTypeFont, draw: ImageDraw.ImageDraw,
            x0: int, base: int) -> int:
    """Draw `latex` with baseline `base` starting at x0; return the end x."""
    x = x0
    size = font.size
    for m in _TOKEN.finditer(latex):
        tok = m.group(0)
        if m.group(1) is not None:  # fraction
            num, den = _plain(m.group(1)), _plain(m.group(2))
            wn, wd = draw.textlength(num, font=small), draw.textlength(den, font=small)
            w = max(wn, wd) + size * 0.3
            bar_y = base - size * 0.3
            draw.line([(x, bar_y), (x + w, bar_y)], fill=(25, 30, 60), width=max(2, size // 22))
            draw.text((x + (w - wn) / 2, bar_y - size * 0.12), num, font=small, fill=(25, 30, 60), anchor="ls")
            draw.text((x + (w - wd) / 2, bar_y + size * 0.62), den, font=small, fill=(25, 30, 60), anchor="ls")
            x += int(w + size * 0.15)
        elif m.group(3) is not None:  # sqrt
            inner = _plain(m.group(3))
            wi = draw.textlength(inner, font=font)
            top = base - size * 0.95
            pts = [(x, base - size * 0.35), (x + size * 0.12, base - size * 0.42), (x + size * 0.25, base + size * 0.05),
                   (x + size * 0.45, top), (x + size * 0.55 + wi, top)]
            draw.line(pts, fill=(25, 30, 60), width=max(2, size // 22))
            draw.text((x + size * 0.5, base), inner, font=font, fill=(25, 30, 60), anchor="ls")
            x += int(size * 0.6 + wi)
        elif m.group(4) is not None:  # superscript
            sup = _plain(m.group(4))
            draw.text((x, base - size * 0.45), sup, font=small, fill=(25, 30, 60), anchor="ls")
            x += int(draw.textlength(sup, font=small) + 2)
        elif m.group(5) is not None:  # \text{...}
            txt = m.group(5)
            draw.text((x, base), txt, font=font, fill=(25, 30, 60), anchor="ls")
            x += int(draw.textlength(txt, font=font))
        else:
            ch = "·" if tok == "\\cdot" else tok
            if ch == " ":
                x += size // 4
                continue
            draw.text((x, base), ch, font=font, fill=(25, 30, 60), anchor="ls")
            x += int(draw.textlength(ch, font=font) + random.uniform(-1, 2))
    return x


def render_line(latex: str, font_path: Path, size: int = 64) -> Image.Image:
    font = ImageFont.truetype(str(font_path), size)
    small = ImageFont.truetype(str(font_path), int(size * 0.7))
    canvas = Image.new("RGB", (size * 16, int(size * 2.4)), (250, 248, 240))
    draw = ImageDraw.Draw(canvas)
    end = _layout(latex, font, small, draw, x0=size // 2, base=int(size * 1.45))
    canvas = canvas.crop((0, 0, min(canvas.width, end + size // 2), canvas.height))
    return canvas.rotate(random.uniform(-1.2, 1.2), fillcolor=(250, 248, 240), resample=Image.Resampling.BICUBIC)


# Whole pages (for the full-image mode): sequences that contain a deliberate mistake.
PAGES: list[list[int]] = [[0, 1, 2, 3], [9, 10], [5, 6, 7], [13, 14, 15]]


def compose_page(lines: list[Image.Image]) -> Image.Image:
    width = max(im.width for im in lines) + 80
    page = Image.new("RGB", (max(width, 900), sum(im.height for im in lines) + 120), (250, 248, 240))
    y = 60
    for im in lines:
        page.paste(im, (60, y))
        y += im.height
    return page


def main() -> None:
    random.seed(7)
    rows = []
    for fname, fpath in FONTS.items():
        (OUT / fname).mkdir(parents=True, exist_ok=True)
        for i, (latex, note) in enumerate(LINES):
            path = OUT / fname / f"{i:02d}.png"
            render_line(latex, fpath).save(path)
            rows.append({"id": f"{fname}-{i:02d}", "font": fname, "path": str(path.relative_to(ROOT)),
                         "truth": latex, "is_math": note != "non-math", "note": note})
    (OUT / "truth.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    pages = []
    for fname in FONTS:
        for p, idxs in enumerate(PAGES):
            path = OUT / fname / f"page{p}.png"
            compose_page([Image.open(OUT / fname / f"{i:02d}.png") for i in idxs]).save(path)
            pages.append({"id": f"{fname}-page{p}", "path": str(path.relative_to(ROOT)),
                          "truth": [LINES[i][0] for i in idxs],
                          "trap_index": next((k for k, i in enumerate(idxs) if LINES[i][1].startswith("trap")), None)})
    (OUT / "pages.jsonl").write_text("".join(json.dumps(r) + "\n" for r in pages))


if __name__ == "__main__":
    main()
