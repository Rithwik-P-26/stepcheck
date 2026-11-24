"""Calibrate the photo-quality thresholds in `stepcheck.vision.quality` on SYNTHETIC pages.

    uv run python -m stepcheck.vision.calibrate [--pages N] [--no-seg] [--out PATH]

Renders synthetic handwritten-math pages (`stepcheck.vision.synth`; Pillow's built-in font plus any
handwriting-like fonts found locally or in evals/data/fonts), applies graded degradations, and labels each
degraded image readable / unreadable from the degradation strength relative to the writing size
(font size S px, x-height ~ 0.5 S), with an ambiguous band in between that is not scored:

* blur, Gaussian sigma s:      readable s <= 0.08 S (x-height / 6),  unreadable s >= 0.16 S (x-height / 3)
* darkness, exposure factor k (then sensor noise sigma 2.5 levels, JPEG q85):
                               readable k >= 0.15,                    unreadable k <= 0.05
* downscale to x-height h px:  readable h >= 8,                        unreadable h <= 4
* JPEG quality q:              readable q >= 15 (never rejected for compression)

It reports, for each threshold candidate, the share of readable images accepted and unreadable images
rejected, plus whether line segmentation still recovers every line (count + IoU >= 0.5), which is an
objective check on the readable label. If the synthetic eval set exists (evals/data/images_manifest.jsonl),
dev-split pages are scored as sharp references and evals/data/images/failures/* as known cases.

Measured run (default `--pages 12`, 2026-11-22, SYNTHETIC data, copied from the script output; re-run and update
when thresholds change). Chosen: MIN_BLUR_SCORE = 9, MIN_PAPER_LEVEL = 30, MIN_SIDE = 160, MIN_PIXELS = 100k.

    family  readable accepted   unreadable rejected   notes
    blur    57/57 (100%)        27/39 (69%)           sweep: t=10 -> 100% / 82%, t=12 -> 98% / 92%, t=15 -> 89% / 95%
    dark    60/60 (100%)        24/24 (100%)          exposure 0.15 accepted; 0.10 (ambiguous band) flagged
    small   42/42 (100%)        36/39 (92%)           long side 400 accepted, 320 flagged
    jpeg    48/48 (100%)        -                     blur_score 31.7 at q95 -> 30.8 at q10

    median blur_score by Gaussian sigma (px at ~1400-1800 px page): 0: 31.5, 2: 23.9, 4: 16.3, 6: 12.3,
    8: 9.8, 10: 8.3, 12: 7.3, 16: 6.0.  Line segmentation still recovers every line on 100% of pages down to
    exposure 0.15 and on 83-100% down to a 400 px long side, which supports the readable labels there.

    Synthetic eval set: all 75 dev pages pass (blur_score min 17.2, median 29.6); failures/: blurry_heavy ->
    image_too_blurry (6.6), very_dark -> image_too_dark, tiny_120x90 -> image_too_small (+ blurry), blank_white /
    blank_ruled / texture_desk -> no quality issue and 0 lines (=> no_math_found), corrupt / truncated /
    not_an_image -> image_unreadable from load_image.

The threshold is set at 9 rather than at the better-separating 10-12 on purpose: erring toward accepting
costs a vision-model call on a mediocre photo; erring toward rejecting costs a frustrated student. The
ambiguous band (between the readable and unreadable labels) is not scored at all.

Over-exposure: no separate `issues` code (the contract has none). Washed-out photos are handled by
segmentation, which divides by the paper background, so faint writing is still found; a fully blown-out
page has no ink and returns 0 lines (=> no_math_found). A dedicated code (e.g. `image_overexposed`) would
need a schema change.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from stepcheck.errors import StepCheckError
from stepcheck.vision import synth
from stepcheck.vision.preprocess import load_image
from stepcheck.vision.quality import assess_quality
from stepcheck.vision.segment import segment_lines

log = logging.getLogger(__name__)

BLUR_SIGMAS = (0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 16)
EXPOSURES = (1.0, 0.6, 0.4, 0.25, 0.15, 0.1, 0.07, 0.05, 0.03)
LONG_SIDES = (1600, 1000, 700, 500, 400, 320, 240, 180, 120)
JPEG_QUALITIES = (95, 70, 40, 20, 10)
LINES = synth.SAMPLE_LINES + (r"3x^{2}+12x-15=3(x^{2}+4x-5)", r"x=\frac{4\pm\sqrt{24}}{2}", r"-3x+7\le 22")


def _iou(a: tuple, b: tuple) -> float:
    ix = max(0.0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union else 0.0


def base_pages(n: int, seed: int = 7) -> list[synth.SynthPage]:
    """Varied clean pages: fonts, writing size, ink (pen / pencil), paper, sparse and dense pages."""
    fonts = synth.find_fonts(("evals/data/fonts",))
    rng = random.Random(seed)
    pages = []
    for i in range(n):
        size = (34.0, 48.0, 60.0, 80.0)[i % 4]
        n_lines = 1 + i % 2 if i % 6 == 5 else rng.randint(3, 7)  # every 6th page is sparse (1-2 lines)
        ink = rng.choice(((25, 30, 40), (30, 45, 140), (115, 115, 122)))
        spec = synth.PageSpec(
            lines=tuple(rng.choice(LINES) for _ in range(n_lines)),
            style=synth.InkStyle(font=rng.choice(fonts), size=size, weight=rng.choice((0, 1, 1, 2)), seed=seed + i),
            paper=rng.choice(("plain", "ruled", "graph")), margin_line=rng.random() < 0.4, ink=ink,
            pencil=ink[0] > 100, seed=seed + i, line_gap=rng.choice((0.4, 0.8)),
        )
        pages.append(synth.render_page(spec))
    return pages


def _label(family: str, level: float, size: float) -> str | None:
    """'ok' (readable), 'bad' (unreadable) or None (ambiguous: not scored)."""
    if family == "blur":
        return "ok" if level <= 0.08 * size else "bad" if level >= 0.16 * size else None
    if family == "dark":
        return "ok" if level >= 0.15 else "bad" if level <= 0.05 else None
    if family == "small":
        return "ok" if level >= 8 else "bad" if level <= 4 else None
    return "ok" if level >= 15 else None  # jpeg


def degrade(page: synth.SynthPage, family: str, level: float, seed: int) -> synth.SynthPage:
    if family == "blur":
        return synth.jpeg_roundtrip(synth.noise(synth.blur(page, level), 1.5, seed), 90)
    if family == "dark":
        return synth.jpeg_roundtrip(synth.exposure(page, level, 2.5, seed), 85)
    if family == "small":
        h, w = page.rgb.shape[:2]
        return synth.scale(page, level / max(h, w))
    return synth.jpeg_roundtrip(page, int(level))


def run(n_pages: int, with_seg: bool) -> dict:
    records = []
    for pi, page in enumerate(base_pages(n_pages)):
        size = page.spec.style.size
        h, w = page.rgb.shape[:2]
        plan = [("blur", s) for s in BLUR_SIGMAS] + [("dark", k) for k in EXPOSURES]
        plan += [("small", L) for L in LONG_SIDES] + [("jpeg", q) for q in JPEG_QUALITIES]
        for family, level in plan:
            deg = degrade(page, family, level, pi)
            label_level = 0.5 * size * level / max(h, w) if family == "small" else level
            img = load_image(synth.encode(deg.rgb, "JPEG", 95))
            q = assess_quality(img)
            rec = {"page": pi, "font_size": size, "family": family, "level": level,
                   "label": _label(family, label_level, size), "blur_score": q.blur_score,
                   "brightness": q.brightness, "issues": q.issues, "width": q.width, "height": q.height}
            if with_seg:
                gt = deg.line_boxes()
                pred = [(c.bbox.x, c.bbox.y, c.bbox.w, c.bbox.h) for c in segment_lines(img)]
                rec["seg_ok"] = len(pred) == len(gt) and all(_iou(a, b) >= 0.5 for a, b in zip(gt, pred))
            records.append(rec)
    return {"records": records}


def _rates(records: list[dict], family: str, code: str) -> dict:
    fam = [r for r in records if r["family"] == family and r["label"]]
    ok = [r for r in fam if r["label"] == "ok"]
    bad = [r for r in fam if r["label"] == "bad"]
    acc = sum(1 for r in ok if code not in r["issues"]) / len(ok) if ok else None
    rej = sum(1 for r in bad if code in r["issues"]) / len(bad) if bad else None
    any_issue = sum(1 for r in ok if r["issues"]) / len(ok) if ok else None
    return {"readable": len(ok), "unreadable": len(bad), "accepted_readable": acc, "rejected_unreadable": rej,
            "readable_with_any_issue": any_issue}


def sweep(records: list[dict], family: str, key: str, candidates: list[float], higher_is_better: bool = True) -> list:
    fam = [r for r in records if r["family"] == family and r["label"]]
    out = []
    for t in candidates:
        def rejected(r: dict) -> bool:
            return r[key] < t if higher_is_better else r[key] > t
        ok = [r for r in fam if r["label"] == "ok"]
        bad = [r for r in fam if r["label"] == "bad"]
        out.append({"threshold": t,
                    "accepted_readable": round(sum(not rejected(r) for r in ok) / max(1, len(ok)), 3),
                    "rejected_unreadable": round(sum(rejected(r) for r in bad) / max(1, len(bad)), 3)})
    return out


def eval_set_check() -> dict:
    """Quality verdicts on the synthetic eval dev pages (all should pass) and the failure images."""
    out: dict = {}
    manifest = Path("evals/data/images_manifest.jsonl")
    if manifest.is_file():
        rows = [json.loads(x) for x in manifest.read_text().splitlines() if x.strip()]
        dev = [r for r in rows if r.get("split") == "dev"]
        flagged, scores = [], []
        for r in dev:
            q = assess_quality(load_image(Path(r["path"]).read_bytes()))
            scores.append(q.blur_score)
            if q.issues:
                flagged.append({"id": r["id"], "style": r["style"], "issues": q.issues, "blur": q.blur_score})
        out["dev_pages"] = len(dev)
        out["dev_flagged"] = flagged
        out["dev_blur_min"] = min(scores) if scores else None
        out["dev_blur_median"] = float(np.median(scores)) if scores else None
    fail_dir = Path("evals/data/images/failures")
    if fail_dir.is_dir():
        res = []
        for p in sorted(fail_dir.glob("*.jpg")):
            try:
                img = load_image(p.read_bytes())
            except StepCheckError as exc:
                res.append({"file": p.name, "verdict": exc.code})
                continue
            q = assess_quality(img)
            res.append({"file": p.name, "issues": q.issues, "blur": q.blur_score, "lines": len(segment_lines(img))})
        out["failures"] = res
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Calibrate photo-quality thresholds on synthetic pages.")
    ap.add_argument("--pages", type=int, default=12)
    ap.add_argument("--no-seg", action="store_true", help="skip the segmentation cross-check (faster)")
    ap.add_argument("--out", type=Path, default=Path("tests/vision/_artifacts/calibration.json"))
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING)
    result = run(args.pages, not args.no_seg)
    recs = result["records"]
    result["rates"] = {
        "blur": _rates(recs, "blur", "image_too_blurry"),
        "dark": _rates(recs, "dark", "image_too_dark"),
        "small": _rates(recs, "small", "image_too_small"),
        "jpeg": _rates(recs, "jpeg", "image_too_blurry"),
    }
    result["sweeps"] = {
        "blur_score": sweep(recs, "blur", "blur_score", [3, 4, 5, 6, 7, 8, 9, 10, 12, 15]),
        "brightness": sweep(recs, "dark", "brightness", [10, 15, 20, 25, 30, 40, 50]),
    }
    per_level = {}
    for fam in ("blur", "dark", "small", "jpeg"):
        rows = []
        levels = sorted({r["level"] for r in recs if r["family"] == fam}, reverse=fam != "blur")
        for lv in levels:
            rs = [r for r in recs if r["family"] == fam and r["level"] == lv]
            rows.append({"level": lv, "n": len(rs), "blur_median": float(np.median([r["blur_score"] for r in rs])),
                         "flagged": round(sum(1 for r in rs if r["issues"]) / len(rs), 3),
                         "seg_ok": round(sum(1 for r in rs if r.get("seg_ok")) / len(rs), 3) if args.no_seg is False else None})
        per_level[fam] = rows
    result["per_level"] = per_level
    result["eval_set"] = eval_set_check()
    del result["records"]
    lines = ["SYNTHETIC calibration of photo-quality thresholds", json.dumps(result["rates"], indent=1)]
    for fam, rows in per_level.items():
        lines.append(f"[{fam}] level: median blur_score / share flagged / segmentation ok")
        lines.extend(f"  {r['level']:>7}: {r['blur_median']:6.1f}  {r['flagged']:.2f}  {r['seg_ok']}" for r in rows)
    lines.append("blur_score threshold sweep: " + json.dumps(result["sweeps"]["blur_score"]))
    lines.append("eval set: " + json.dumps(result["eval_set"], indent=1))
    sys.stdout.write("\n".join(lines) + "\n")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
