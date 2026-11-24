"""Offline (no model calls) comparison of segmenter crops vs ground-truth-box crops on dev pages.

For every ground-truth line of the screening subset it measures how the product segmenter's crop
differs from a plain crop of the true box: box coverage (is the start/end of the line, an exponent
or a descender cut off?), merges, crop height, and how much of the visible ink the crop keeps.
It joins those measurements with the saved reads of both crop types and writes side-by-side images
of the lines that only the segmenter crop got wrong.

  uv run python docs/experiments/transcription/diagnose_seg.py [--seg-run NAME] [--gt-run NAME]
"""

from __future__ import annotations

import argparse
import io
import json
import statistics
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import run_dev

from stepcheck.transcribe.image_prep import prepare_line_image
from stepcheck.vision.preprocess import load_image
from stepcheck.vision.segment import segment_lines

OUT = HERE / "seg_diag"


def _gray(png: bytes) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(png)).convert("L"))


def _ink(gray: np.ndarray) -> int:
    """Dark pixels (Otsu) in a grayscale crop."""
    if gray.size == 0 or gray.min() == gray.max():
        return 0
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return int((binary > 0).sum())


def _cut_box(page: np.ndarray, box: dict, pad: float = 0.0) -> np.ndarray:
    h, w = page.shape[:2]
    bx, by, bw, bh = box["x"] * w, box["y"] * h, box["w"] * w, box["h"] * h
    p = pad * bh
    x0, x1 = int(max(0, bx - p)), int(min(w, bx + bw + p))
    y0, y1 = int(max(0, by - p)), int(min(h, by + bh + p))
    return cv2.cvtColor(page[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)


def _cover(a0: float, a1: float, b0: float, b1: float) -> float:
    """Share of [a0, a1] covered by [b0, b1]."""
    return max(0.0, min(a1, b1) - max(a0, b0)) / max(1e-9, a1 - a0)


def measure(limit_every: int = 2) -> list[dict]:
    run_dev.PAGE_FILTER.update(primary=True, every=limit_every)
    rows = []
    for m, _case in run_dev._dev_manifest(None):
        page_path = run_dev.ROOT / m["path"]
        data = page_path.read_bytes()
        img = load_image(data)
        page = img.array
        crops = segment_lines(img)
        matched = run_dev._segment_crops(data, m["line_boxes"])
        uses: dict[int, int] = {}
        for c in matched:
            if c is not None:
                uses[c.index] = uses.get(c.index, 0) + 1
        for i, (box, kind, truth) in enumerate(zip(m["line_boxes"], m["line_kinds"], m["line_texts"])):
            c = matched[i]
            row = {"id": f"{m['id']}__{m['style']}#{i}", "style": m["style"], "kind": kind, "truth": truth,
                   "n_seg": len(crops), "n_gt": len(m["line_boxes"])}
            if c is None:
                rows.append({**row, "missed": True})
                continue
            sb = c.bbox
            seg_gray = _gray(c.png)
            # Ink kept: dark pixels in the segmenter crop vs in a plain cut of the same (segmenter) box,
            # compared at the same scale.
            raw = _cut_box(page, sb.model_dump())
            scale = (seg_gray.shape[0] / raw.shape[0]) if raw.shape[0] else 1.0
            raw_ink = _ink(raw) * scale * scale
            row.update(
                missed=False,
                merged=uses[c.index] > 1,
                h_cover=round(_cover(box["x"], box["x"] + box["w"], sb.x, sb.x + sb.w), 3),
                v_cover=round(_cover(box["y"], box["y"] + box["h"], sb.y, sb.y + sb.h), 3),
                seg_h=int(seg_gray.shape[0]),
                gt_h=int(run_dev._cut(page, box).shape[0]),
                ink_kept=round(_ink(seg_gray) / raw_ink, 3) if raw_ink else None,
                seg_png=c.png,
                gt_png=run_dev._png(run_dev._cut(page, box)),
            )
            rows.append(row)
    return rows


def side_by_side(gt_png: bytes, seg_png: bytes, label: str, path: Path) -> None:
    a = Image.open(io.BytesIO(prepare_line_image(gt_png, "h300"))).convert("L")
    b = Image.open(io.BytesIO(prepare_line_image(seg_png, "h300"))).convert("L")
    for im in (a, b):
        im.thumbnail((900, 300))
    w = max(a.width, b.width)
    canvas = Image.new("L", (w, a.height + b.height + 10), 200)
    canvas.paste(a, (0, 0))
    canvas.paste(b, (0, a.height + 10))
    canvas.save(path)
    (path.with_suffix(".txt")).write_text(label + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seg-run", default="screen_v3_strike_h300_seg")
    ap.add_argument("--gt-run", default="screen_v3_strike_h300")
    ap.add_argument("--images", type=int, default=8, help="side-by-side images to write")
    args = ap.parse_args()
    rows = measure()
    seg = {r["id"]: r for r in run_dev.load_rows(run_dev.RESULTS / f"{args.seg_run}.jsonl")}
    gt = {r["id"]: r for r in run_dev.load_rows(run_dev.RESULTS / f"{args.gt_run}.jsonl")}
    math = [r for r in rows if r["kind"] == "math" and not r["missed"]]
    print(f"lines: {len(rows)} (math {sum(r['kind'] == 'math' for r in rows)}), missed {sum(r['missed'] for r in rows)}, "
          f"merged {sum(r.get('merged', False) for r in rows)}, pages with a line-count mismatch "
          f"{len({r['id'].split('#')[0] for r in rows if r['n_seg'] != r['n_gt']})}")
    for key in ("h_cover", "v_cover", "ink_kept", "seg_h", "gt_h"):
        vals = [r[key] for r in math if r.get(key) is not None]
        print(f"{key:9s} min {min(vals):.3f}  median {statistics.median(vals):.3f}  mean {statistics.mean(vals):.3f}")
    print("lines with h_cover < 0.97:", [(r["id"], r["h_cover"]) for r in math if r["h_cover"] < 0.97])
    print("lines with v_cover < 0.95:", [(r["id"], r["v_cover"]) for r in math if r["v_cover"] < 0.95])
    print("ink kept by style (median):", {st: statistics.median([r["ink_kept"] for r in math if r["style"] == st])
                                          for st in sorted({r["style"] for r in math})})
    only_seg_wrong = [r for r in math if r["id"] in seg and r["id"] in gt and gt[r["id"]]["exact"]
                      and not seg[r["id"]]["exact"]]
    right_both = [r for r in math if r["id"] in seg and r["id"] in gt and gt[r["id"]]["exact"] and seg[r["id"]]["exact"]]
    for name, group in (("wrong only with segmenter crop", only_seg_wrong), ("right with both", right_both)):
        if group:
            print(f"{name}: n={len(group)} ink_kept median {statistics.median(r['ink_kept'] for r in group):.3f}, "
                  f"h_cover min {min(r['h_cover'] for r in group):.3f}, v_cover min {min(r['v_cover'] for r in group):.3f}, "
                  f"seg_h median {statistics.median(r['seg_h'] for r in group)}")
    OUT.mkdir(exist_ok=True)
    for old in [*OUT.glob("*.png"), *OUT.glob("*.txt")]:
        old.unlink()
    for r in sorted(only_seg_wrong, key=lambda r: r["ink_kept"])[: args.images]:
        label = (f"{r['id']}  truth {r['truth']!r}\n top: ground-truth-box crop -> {gt[r['id']]['pred']!r}\n"
                 f" bottom: segmenter crop -> {seg[r['id']]['pred']!r}\n ink_kept {r['ink_kept']} "
                 f"h_cover {r['h_cover']} v_cover {r['v_cover']}")
        print(label)
        side_by_side(r["gt_png"], r["seg_png"], label, OUT / f"{r['id'].replace('#', '_')}.png")
    (OUT / "measurements.jsonl").write_text("".join(
        json.dumps({k: v for k, v in r.items() if not k.endswith("_png")}) + "\n" for r in rows))


if __name__ == "__main__":
    main()
