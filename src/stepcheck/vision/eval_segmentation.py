"""Evaluate line segmentation against the SYNTHETIC rendered eval pages (`evals/data/images_manifest.jsonl`).

    uv run python -m stepcheck.vision.eval_segmentation [--split dev|test] [--limit N] [--style S] [--out PATH]

Reports per style: line-count accuracy (pages where the number of predicted lines equals the number of
ground-truth lines), mean / median IoU over ground-truth lines (one-to-one matching: in order when the counts
agree, otherwise greedy by IoU; unmatched lines count as IoU 0), the mean IoU on pages whose count is right,
and segmentation time. Exits cleanly if the manifest does not exist yet. `test` is held out: report it, never
tune on it.
"""

from __future__ import annotations

import argparse
import json
import logging
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

from stepcheck.errors import StepCheckError
from stepcheck.schemas import BBox
from stepcheck.vision.preprocess import load_image
from stepcheck.vision.segment import segment_lines

MANIFEST = Path("evals/data/images_manifest.jsonl")
log = logging.getLogger(__name__)


def iou(a: BBox, b: BBox) -> float:
    ix = max(0.0, min(a.x + a.w, b.x + b.w) - max(a.x, b.x))
    iy = max(0.0, min(a.y + a.h, b.y + b.h) - max(a.y, b.y))
    inter = ix * iy
    union = a.w * a.h + b.w * b.h - inter
    return inter / union if union > 0 else 0.0


def match_ious(gt: list[BBox], pred: list[BBox]) -> list[float]:
    """IoU per ground-truth line under a one-to-one matching (0 for unmatched lines)."""
    if len(gt) == len(pred):
        return [iou(g, p) for g, p in zip(gt, pred)]
    pairs = sorted(((iou(g, p), i, j) for i, g in enumerate(gt) for j, p in enumerate(pred)), reverse=True)
    out = [0.0] * len(gt)
    used_g: set[int] = set()
    used_p: set[int] = set()
    for v, i, j in pairs:
        if v <= 0 or i in used_g or j in used_p:
            continue
        out[i] = v
        used_g.add(i)
        used_p.add(j)
    return out


def evaluate(rows: list[dict], root: Path) -> dict:
    per_style: dict[str, dict] = defaultdict(lambda: {"pages": 0, "count_ok": 0, "ious": [], "ious_count_ok": [],
                                                      "over": 0, "under": 0, "errors": 0, "times": []})
    pages = []
    for row in rows:
        s = per_style[row["style"]]
        s["pages"] += 1
        gt = [BBox(**b) for b in row["line_boxes"]]
        try:
            img = load_image((root / row["path"]).read_bytes())
            t0 = time.perf_counter()
            crops = segment_lines(img)
            dt = time.perf_counter() - t0
        except (OSError, StepCheckError) as exc:
            log.warning("%s: %s", row["path"], exc)
            s["errors"] += 1
            s["ious"].extend([0.0] * len(gt))
            continue
        pred = [c.bbox for c in crops]
        ious = match_ious(gt, pred)
        s["ious"].extend(ious)
        s["times"].append(dt)
        if len(pred) == len(gt):
            s["count_ok"] += 1
            s["ious_count_ok"].extend(ious)
        elif len(pred) > len(gt):
            s["over"] += 1
        else:
            s["under"] += 1
        pages.append({"id": row["id"], "style": row["style"], "n_gt": len(gt), "n_pred": len(pred),
                      "mean_iou": round(statistics.fmean(ious), 4) if ious else None, "seconds": round(dt, 4)})

    def summarize(s: dict) -> dict:
        ious, ok = s["ious"], s["ious_count_ok"]
        return {
            "pages": s["pages"],
            "line_count_accuracy": round(s["count_ok"] / s["pages"], 4) if s["pages"] else None,
            "over_segmented_pages": s["over"],
            "under_segmented_pages": s["under"],
            "load_errors": s["errors"],
            "gt_lines": len(ious),
            "mean_iou": round(statistics.fmean(ious), 4) if ious else None,
            "median_iou": round(statistics.median(ious), 4) if ious else None,
            "mean_iou_count_ok_pages": round(statistics.fmean(ok), 4) if ok else None,
            "max_seconds": round(max(s["times"]), 3) if s["times"] else None,
            "mean_seconds": round(statistics.fmean(s["times"]), 3) if s["times"] else None,
        }

    total = {"pages": 0, "count_ok": 0, "ious": [], "ious_count_ok": [], "over": 0, "under": 0, "errors": 0,
             "times": []}
    for s in per_style.values():
        for k in total:
            total[k] += s[k]
    return {
        "synthetic": True,
        "per_style": {k: summarize(v) for k, v in sorted(per_style.items())},
        "overall": summarize(total),
        "pages": pages,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--split", choices=("dev", "test"), default="dev")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--style", default=None, help="only this style (clean / messy / notebook / photo)")
    ap.add_argument("--manifest", type=Path, default=MANIFEST)
    ap.add_argument("--out", type=Path, default=None, help="write the JSON result here")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")

    if not args.manifest.is_file():
        sys.stdout.write(f"No manifest at {args.manifest} yet (the handwriting-render step creates it). Nothing to do.\n")
        return 0
    rows = [json.loads(line) for line in args.manifest.read_text().splitlines() if line.strip()]
    rows = [r for r in rows if r.get("split") == args.split and (args.style is None or r.get("style") == args.style)]
    if args.limit:
        rows = rows[: args.limit]
    if not rows:
        sys.stdout.write("No matching manifest rows.\n")
        return 0
    result = evaluate(rows, Path("."))
    result["split"] = args.split
    lines = [f"Line segmentation on SYNTHETIC pages, split={args.split}",
             f"{'style':10s} {'pages':>5s} {'count_acc':>9s} {'over':>4s} {'under':>5s} {'meanIoU':>7s} "
             f"{'medIoU':>6s} {'IoU|ok':>6s} {'max_s':>6s}"]
    for name, s in [*result["per_style"].items(), ("ALL", result["overall"])]:
        lines.append(f"{name:10s} {s['pages']:5d} {s['line_count_accuracy']:9.3f} {s['over_segmented_pages']:4d} "
                     f"{s['under_segmented_pages']:5d} {s['mean_iou'] or 0:7.3f} {s['median_iou'] or 0:6.3f} "
                     f"{s['mean_iou_count_ok_pages'] or 0:6.3f} {s['max_seconds'] or 0:6.3f}")
    sys.stdout.write("\n".join(lines) + "\n")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2))
        sys.stdout.write(f"wrote {args.out}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
