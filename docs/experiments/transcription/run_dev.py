"""Reproduce the transcription tuning numbers (dev split only; never `test`).

Each line is sent through the product code path (`transcribe_lines`, one crop per call, live
model, one request at a time) and scored against ground truth with `compare_key`
(exact match) and normalized edit distance. Latency is wall-clock per line.

  uv run python docs/experiments/transcription/run_dev.py --set dev --system v1 --prep asis
  uv run python docs/experiments/transcription/run_dev.py --set smoke            # own images
  uv run python docs/experiments/transcription/run_dev.py --report               # summarise saved runs

Sets:
  dev    SYNTHETIC handwritten pages (evals/data/images_manifest.jsonl, split=dev in cases.jsonl);
         crops cut from the ground-truth line boxes (isolates reading from segmentation), or from
         stepcheck.vision.segment with --crops segment.
  smoke  own SYNTHETIC line images from make_smoke.py (includes deliberate-mistake "trap" lines).
Per-line results go to results/<run>.jsonl; --report prints accuracy, edit distance, latency and
confidence reliability for every saved run.
"""

from __future__ import annotations

import argparse
import asyncio
import io
import itertools
import json
import logging
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from stepcheck.schemas import BBox
from stepcheck.transcribe import prompts
from stepcheck.transcribe.image_prep import DEFAULT_PREP, PREP_MODES
from stepcheck.transcribe.normalize import clean_transcription, compare_key, normalized_edit_distance
from stepcheck.transcribe.transcribe import transcribe_full_image, transcribe_lines

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
CASES = ROOT / "evals/data/cases.jsonl"
MANIFEST = ROOT / "evals/data/images_manifest.jsonl"
BINS = [0.0, 0.3, 0.5, 0.7, 0.85, 1.01]
log = logging.getLogger("run_dev")


@dataclass
class Crop:
    index: int
    bbox: BBox
    png: bytes
    ink_ratio: float


@dataclass
class Item:
    id: str
    truth: str
    is_math: bool
    crop: Crop
    tags: dict


def _png(img: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(img[:, :, ::-1] if img.ndim == 3 else img).save(buf, format="PNG")
    return buf.getvalue()


def _ink_ratio(img: np.ndarray) -> float:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return float((binary > 0).mean())


def _cut(page: np.ndarray, box: dict) -> np.ndarray:
    """Ground-truth line crop shaped like the product segmenter's: 12% padding, grayscale, 80-160 px tall."""
    h, w = page.shape[:2]
    bx, by, bw, bh = box["x"] * w, box["y"] * h, box["w"] * w, box["h"] * h
    pad = max(3.0, PAGE_FILTER.get("gt_pad", 0.12) * bh)
    x0, x1 = int(max(0, bx - pad)), int(min(w, bx + bw + pad))
    y0, y1 = int(max(0, by - pad)), int(min(h, by + bh + pad))
    crop = cv2.cvtColor(page[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    ch = crop.shape[0]
    s = 160 / ch if ch > 160 else min(80 / ch, 2.0) if ch < 80 else 1.0
    if s != 1.0:
        crop = cv2.resize(crop, (max(1, round(crop.shape[1] * s)), max(1, round(ch * s))),
                          interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    return crop


def load_smoke() -> list[Item]:
    items = []
    for i, row in enumerate(json.loads(line) for line in (HERE / "smoke/truth.jsonl").read_text().splitlines()):
        img = cv2.imread(str(ROOT / row["path"]))
        crop = Crop(i, BBox(x=0, y=0, w=1, h=1), _png(img), _ink_ratio(img))
        items.append(Item(row["id"], row["truth"], row["is_math"], crop,
                          {"font": row["font"], "trap": row["note"].startswith("trap")}))
    return items


def _segment_crops(page_bytes: bytes, boxes: list[dict]) -> list[Crop | None]:
    """Crops from the product segmenter, matched to ground-truth boxes by vertical overlap."""
    from stepcheck.vision.preprocess import load_image
    from stepcheck.vision.segment import segment_lines

    crops = segment_lines(load_image(page_bytes))
    out: list[Crop | None] = []
    for box in boxes:
        best, best_iou = None, 0.0
        for c in crops:
            top, bot = max(box["y"], c.bbox.y), min(box["y"] + box["h"], c.bbox.y + c.bbox.h)
            inter = max(0.0, bot - top)
            union = box["h"] + c.bbox.h - inter
            iou = inter / union if union else 0.0
            if iou > best_iou:
                best, best_iou = c, iou
        out.append(best if best_iou >= 0.3 else None)
    return out


PAGE_FILTER: dict = {"primary": False, "every": 1}


def _dev_manifest(limit_pages: int | None) -> list[tuple[dict, dict]]:
    """(manifest row, case) for every dev page; held-out test pages are never touched.

    PAGE_FILTER (set from --primary / --every) narrows this to a deterministic subset for screening."""
    cases = {c["id"]: c for c in (json.loads(x) for x in CASES.read_text().splitlines() if x.strip())}
    out = []
    for line in MANIFEST.read_text().splitlines():
        if not line.strip():
            continue
        m = json.loads(line)
        case = cases.get(m["id"])
        if case is None or case["split"] != "dev" or m.get("split", "dev") != "dev":
            continue
        if PAGE_FILTER["primary"] and not m.get("primary", True):
            continue
        out.append((m, case))
    return out[:: PAGE_FILTER["every"]][:limit_pages]


def load_dev(crops_mode: str, limit_pages: int | None) -> list[Item]:
    """Every written line of every dev page (headers included: they should come back is_math=false)."""
    items: list[Item] = []
    for m, case in _dev_manifest(limit_pages):
        page_path = ROOT / m["path"]
        page = cv2.imread(str(page_path))
        boxes, kinds, texts = m["line_boxes"], m["line_kinds"], m["line_texts"]
        seg = _segment_crops(page_path.read_bytes(), boxes) if crops_mode.startswith("segment") else None
        first_err = (case.get("label") or {}).get("first_error_index")
        math_k = -1
        for i, (box, kind, truth) in enumerate(zip(boxes, kinds, texts)):
            math_k += kind == "math"
            if seg is not None:
                found = seg[i]
                if found is None:
                    crop = Crop(i, BBox(**box), b"", 0.0)
                elif crops_mode == "segment_raw":  # the segmenter's box, but a plain cut of the page
                    img = _cut(page, found.bbox.model_dump())
                    crop = Crop(i, found.bbox, _png(img), _ink_ratio(img))
                else:
                    crop = Crop(i, found.bbox, found.png, found.ink_ratio)
            else:
                img = _cut(page, box)
                crop = Crop(i, BBox(**box), _png(img), _ink_ratio(img))
            items.append(Item(f"{m['id']}__{m['style']}#{i}", truth, kind == "math", crop,
                              {"style": m["style"], "category": case["category"], "difficulty": case["difficulty"],
                               "kind": kind, "trap": kind == "math" and first_err == math_k,
                               "strike": m.get("strikethrough_line") == i}))
    return items


def load_pages(which: str, limit_pages: int | None) -> list[dict]:
    """Whole pages with their ground-truth line list (for --mode full)."""
    if which == "smoke":
        pages = [json.loads(line) for line in (HERE / "smoke/pages.jsonl").read_text().splitlines()]
        return [{**p, "tags": {"trap_index": p["trap_index"]}} for p in pages][:limit_pages]
    pages = []
    for m, case in _dev_manifest(limit_pages):
        pages.append({"id": f"{m['id']}__{m['style']}", "path": m["path"], "truth": case["steps"],
                      "tags": {"style": m["style"], "category": case["category"], "difficulty": case["difficulty"],
                               "trap_index": (case.get("label") or {}).get("first_error_index")}})
    return pages[:limit_pages]


def align(truths: list[str], preds: list[str]) -> list[str]:
    """Monotone alignment of predicted lines to truth lines (edit distance, NED as match cost)."""
    n, m = len(truths), len(preds)
    cost = [[0.0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        cost[i][0] = float(i)
    for j in range(1, m + 1):
        cost[0][j] = float(j)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost[i][j] = min(cost[i - 1][j] + 1, cost[i][j - 1] + 1,
                             cost[i - 1][j - 1] + normalized_edit_distance(preds[j - 1], truths[i - 1]))
    out = [""] * n
    i, j = n, m
    while i > 0 and j > 0:
        if cost[i][j] == cost[i - 1][j - 1] + normalized_edit_distance(preds[j - 1], truths[i - 1]):
            out[i - 1] = preds[j - 1]
            i, j = i - 1, j - 1
        elif cost[i][j] == cost[i - 1][j] + 1:
            i -= 1
        else:
            j -= 1
    return out


async def run_full(pages: list[dict], run_name: str) -> Path:
    from stepcheck.errors import StepCheckError
    from stepcheck.providers.registry import get_provider
    from stepcheck.vision.preprocess import load_image

    provider = get_provider("vision")
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / f"{run_name}.jsonl"
    with out.open("w") as fh:
        for n, page in enumerate(pages, 1):
            start = time.monotonic()
            try:
                buf = io.BytesIO()  # pages are sent as JPEG, like a phone photo
                Image.open(ROOT / page["path"]).convert("RGB").save(buf, format="JPEG", quality=92)
                lines = await transcribe_full_image(load_image(buf.getvalue()), provider)
                error = ""
            except StepCheckError as exc:
                lines, error = [], exc.code
            latency = time.monotonic() - start
            preds = [ln.text for ln in lines if ln.is_math]
            confs = {ln.text: ln.confidence for ln in lines}
            matched = align(page["truth"], preds)
            for i, (truth, pred) in enumerate(zip(page["truth"], matched)):
                tags = dict(page["tags"])
                row = {"id": f"{page['id']}#{i}", "truth": truth, "pred": pred,
                       "exact": compare_key(pred) == compare_key(truth),
                       "ned": round(normalized_edit_distance(pred, truth), 4),
                       "latency_s": round(latency / len(page["truth"]), 3), "confidence": confs.get(pred, 0.0),
                       "is_math_pred": bool(pred), "is_math_true": True, "notes": error, "mode": "full",
                       "trap": tags.pop("trap_index") == i, "n_pred_lines": len(preds), **tags}
                fh.write(json.dumps(row) + "\n")
            fh.flush()
            log.info("[%d/%d] %.1fs page %s: %d truth lines, %d predicted %s", n, len(pages), latency, page["id"],
                         len(page["truth"]), len(preds), error)
    return out


async def run(items: list[Item], system_key: str, prep: str, run_name: str) -> Path:
    from stepcheck.providers.registry import get_provider

    provider = get_provider("vision")
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / f"{run_name}.jsonl"
    with out.open("w") as fh:
        for n, item in enumerate(items, 1):
            start = time.monotonic()
            if item.crop.png:
                [line] = await transcribe_lines([item.crop], provider, system=prompts.LINE_SYSTEMS[system_key],
                                                prep=prep)  # type: ignore[arg-type]
                pred, conf, is_math, notes = line.text, line.confidence, line.is_math, line.notes
            else:
                pred, conf, is_math, notes = "", 0.0, False, "segmenter missed this line"
            latency = time.monotonic() - start
            row = {"id": item.id, "truth": item.truth, "pred": pred, "exact": compare_key(pred) == compare_key(item.truth),
                   "ned": round(normalized_edit_distance(pred, item.truth), 4), "latency_s": round(latency, 3),
                   "confidence": conf, "is_math_pred": is_math, "is_math_true": item.is_math, "notes": notes,
                   **item.tags}
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            log.info("[%d/%d] %.1fs %s %r -> %r", n, len(items), latency, "OK " if row["exact"] else "BAD",
                         item.truth, pred)
    return out


def _verifier_form(text: str) -> str | None:
    """What the verifier sees: mathcore's sympy-parsable form (None if mathcore is unavailable)."""
    try:
        from stepcheck.mathcore.parse import normalize_math_text
    except ImportError:
        return None
    return normalize_math_text(text) if text else ""


def recompute_confidence(rows: list[dict]) -> None:
    """Re-run the CURRENT post-processing + confidence rules on the saved reads (no model calls), so
    rules and constants can be tuned offline. Recorded values are kept as *_recorded."""
    from stepcheck.transcribe import transcribe as tr

    for r in rows:
        r.setdefault("confidence_recorded", r["confidence"])
        notes = r.get("notes") or ""
        if not r["pred"] or notes.startswith(("transcription failed", "skipped", "segmenter")):
            r["confidence"] = 0.0
            continue
        line = tr._build_line(0, None, r["pred"], is_math=r["is_math_pred"], uncertain="model unsure" in notes,
                              full_image=r.get("mode") == "full")
        r["pred"], r["is_math_pred"], r["confidence"], r["notes"] = line.text, line.is_math, line.confidence, line.notes
    pages: dict[str, list] = {}
    for r in rows:
        if "#" in r["id"]:
            pages.setdefault(r["id"].rsplit("#", 1)[0], []).append(r)
    for page_rows in pages.values():
        lines = [tr.TranscribedLine(0, r["pred"], r["confidence"], r["is_math_pred"], None, r["notes"]) for r in page_rows]
        tr._apply_page_check(lines)
        for r, line in zip(page_rows, lines):
            r["confidence"], r["notes"] = line.confidence, line.notes


def load_rows(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    recompute_confidence(rows)
    for r in rows:  # re-score with the current normalisation (confidence stays as recorded)
        r["exact"] = compare_key(r["pred"]) == compare_key(r["truth"])
        r["ned"] = normalized_edit_distance(r["pred"], r["truth"])
        truth_form = _verifier_form(r["truth"])
        r["verifier_equal"] = (None if truth_form is None else
                               bool(truth_form) and _verifier_form(clean_transcription(r["pred"]).text) == truth_form)
    return rows


def _acc(rows: list[dict]) -> str:
    return f"{sum(r['exact'] for r in rows)}/{len(rows)}={sum(r['exact'] for r in rows) / len(rows):.2f}" if rows else "-"


def summarize(path: Path) -> str:
    rows = load_rows(path)
    math_rows = [r for r in rows if r["is_math_true"]]
    if not math_rows:
        return f"{path.stem}: no rows"
    exact = sum(r["exact"] for r in math_rows) / len(math_rows)
    ned = statistics.mean(r["ned"] for r in math_rows)
    lat = [r["latency_s"] for r in rows]
    traps = [r for r in math_rows if r.get("trap")]
    trap_txt = f", trap lines verbatim {sum(r['exact'] for r in traps)}/{len(traps)}" if traps else ""
    nonmath = [r for r in rows if not r["is_math_true"]]
    nm_txt = f", non-math flagged {sum(not r['is_math_pred'] for r in nonmath)}/{len(nonmath)}" if nonmath else ""
    fa = sum(not r["is_math_pred"] for r in math_rows)
    veq = [r["verifier_equal"] for r in math_rows if r["verifier_equal"] is not None]
    veq_txt = f" verifier-equal={sum(veq) / len(veq):.3f}" if veq else ""
    lines = [(f"{path.stem}: n={len(math_rows)} exact={exact:.3f}{veq_txt} NED={ned:.3f} "
              f"latency mean={statistics.mean(lat):.2f}s median={statistics.median(lat):.2f}s{trap_txt}{nm_txt}"
              f", math lines marked non-math {fa}")]
    styles = sorted({r["style"] for r in math_rows if r.get("style")})
    if styles:
        lines.append("  by style: " + "; ".join(f"{st} {_acc([r for r in math_rows if r.get('style') == st])}"
                                                for st in styles))
    autocorrected = autocorrections(math_rows)
    if autocorrected is not None:
        lines.append(f"  trap lines misread as a CORRECT step (autocorrection): {autocorrected}")
    cats = sorted({r["category"] for r in math_rows if r.get("category")})
    if len(cats) > 1:
        lines.append("  by category: " + "; ".join(f"{c} {_acc([r for r in math_rows if r.get('category') == c])}"
                                                   for c in cats))
    strikes = [r for r in math_rows if r.get("strike")]
    if strikes:
        lines.append(f"  struck-through lines: {_acc(strikes)}")
    lines.append("  reliability: " + reliability(math_rows))
    lines.append("  flagging wrong reads: " + flagging(math_rows))
    return "\n".join(lines)


def autocorrections(math_rows: list[dict]) -> str | None:
    """Among misread first-error lines: how many came back as a step that is equivalent to the line
    before it, i.e. the model silently fixed the student's mistake. None if mathcore is not available."""
    try:
        from stepcheck.mathcore.equivalence import check_step
        from stepcheck.mathcore.parse import parse_step
    except ImportError:
        return None
    by_id = {r["id"]: r for r in math_rows}
    wrong_traps = [r for r in math_rows if r.get("trap") and not r["exact"] and "#" in r["id"]]
    fixed = []
    for r in wrong_traps:
        page, idx = r["id"].rsplit("#", 1)
        prev = next((by_id[f"{page}#{j}"] for j in range(int(idx) - 1, -1, -1) if f"{page}#{j}" in by_id), None)
        if prev is None or not r["pred"]:
            continue
        if check_step(parse_step(prev["truth"]), parse_step(r["pred"])).status == "ok":
            fixed.append(f"{r['truth']!r}->{r['pred']!r}")
    return f"{len(fixed)} of {len(wrong_traps)} misread trap lines" + (f" ({'; '.join(fixed)})" if fixed else "")


def reliability(rows: list[dict]) -> str:
    parts = []
    for lo, hi in itertools.pairwise(BINS):
        b = [r for r in rows if lo <= r["confidence"] < hi]
        if b:
            parts.append(f"[{lo:.2f},{min(hi, 1.0):.2f}) n={len(b)} acc={sum(r['exact'] for r in b) / len(b):.2f}")
    return "; ".join(parts)


def flagging(rows: list[dict], thresholds: tuple[float, ...] = (0.35, 0.5, 0.6, 0.75, 0.88)) -> str:
    """At each threshold: share of wrong reads flagged (recall) and share of flags that were wrong (precision)."""
    wrong = [r for r in rows if not r["exact"]]
    parts = []
    for t in thresholds:
        flagged = [r for r in rows if r["confidence"] < t]
        hit = sum(not r["exact"] for r in flagged)
        rec = hit / len(wrong) if wrong else float("nan")
        prec = hit / len(flagged) if flagged else float("nan")
        parts.append(f"<{t}: flags {len(flagged)}, recall {rec:.2f}, precision {prec:.2f}")
    return "; ".join(parts)


def agreement(primary: Path, other: Path) -> str:
    """Would 'two variants disagree' be a useful extra low-confidence signal for `primary`?"""
    a = {r["id"]: r for r in load_rows(primary) if r["is_math_true"]}
    b = {r["id"]: r for r in load_rows(other) if r["is_math_true"]}
    ids = sorted(a.keys() & b.keys())
    if not ids:
        return "no common lines"
    disagree = [i for i in ids if compare_key(a[i]["pred"]) != compare_key(b[i]["pred"])]
    wrong = [i for i in ids if not a[i]["exact"]]
    caught = [i for i in disagree if not a[i]["exact"]]
    # Errors that the existing confidence (< 0.6) already flags vs the ones only disagreement adds.
    new = [i for i in caught if a[i]["confidence"] >= 0.6]
    either = sum(not a[i]["exact"] for i in ids if a[i]["confidence"] < 0.6 or i in disagree)
    return (f"{primary.stem} vs {other.stem}: n={len(ids)}, disagree {len(disagree)}, primary wrong {len(wrong)}, "
            f"wrong among disagreements {len(caught)}/{len(disagree)}, errors caught only by disagreement {len(new)}, "
            f"recall conf<0.6 alone {sum(not a[i]['exact'] for i in ids if a[i]['confidence'] < 0.6)}/{len(wrong)} "
            f"-> with disagreement {either}/{len(wrong)} (flags {sum(1 for i in ids if a[i]['confidence'] < 0.6 or i in disagree)})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", choices=["dev", "smoke"], default="dev")
    ap.add_argument("--system", choices=sorted(prompts.LINE_SYSTEMS), default=prompts.DEFAULT_LINE_SYSTEM)
    ap.add_argument("--prep", choices=list(PREP_MODES), default=DEFAULT_PREP)
    ap.add_argument("--crops", choices=["gt", "segment", "segment_raw"], default="gt",
                    help="gt: plain cut of the true box; segment: product segmenter crop; "
                         "segment_raw: plain cut of the segmenter's box")
    ap.add_argument("--seg-render", nargs=2, type=float, metavar=("INK_PCT", "NEAR_PX"), default=None,
                    help="override segment.CROP_INK_PCT / CROP_NEAR_PX for this run (crop rendering experiment)")
    ap.add_argument("--mode", choices=["lines", "full"], default="lines", help="per-line crops or one whole-page call")
    ap.add_argument("--limit-pages", type=int, default=None)
    ap.add_argument("--primary", action="store_true", help="only each case's primary-style page (no style study)")
    ap.add_argument("--every", type=int, default=1, help="take every k-th dev page (screening subset)")
    ap.add_argument("--strike-only", action="store_true", help="only the struck-through dev lines")
    ap.add_argument("--gt-pad", type=float, default=0.12,
                    help="padding of ground-truth-box crops, fraction of box height (sensitivity check)")
    ap.add_argument("--skip-done", metavar="RUN", default=None,
                    help="skip lines already scored in results/RUN.jsonl (same settings), to complete a run")
    ap.add_argument("--name", default=None, help="run name (default: derived from options)")
    ap.add_argument("--report", action="store_true", help="only summarise saved runs")
    ap.add_argument("--agree", nargs=2, metavar=("PRIMARY", "OTHER"), help="disagreement analysis of two saved runs")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    PAGE_FILTER.update(primary=args.primary, every=args.every, gt_pad=args.gt_pad)
    if args.agree:
        print(agreement(RESULTS / f"{args.agree[0]}.jsonl", RESULTS / f"{args.agree[1]}.jsonl"))
        return
    if not args.report and args.mode == "full":
        asyncio.run(run_full(load_pages(args.set, args.limit_pages), args.name or f"{args.set}_full"))
    elif not args.report:
        if args.seg_render:
            from stepcheck.vision import segment

            segment.CROP_INK_PCT, segment.CROP_NEAR_PX = args.seg_render[0], int(args.seg_render[1])
        items = load_smoke() if args.set == "smoke" else load_dev(args.crops, args.limit_pages)
        if args.strike_only:
            items = [it for it in items if it.tags.get("strike")]
        if args.skip_done:
            done = {r["id"] for r in load_rows(RESULTS / f"{args.skip_done}.jsonl")}
            items = [it for it in items if it.id not in done]
        name = args.name or f"{args.set}_{args.system}_{args.prep}" + {"gt": ""}.get(args.crops, f"_{args.crops}")
        asyncio.run(run(items, args.system, args.prep, name))
    for path in sorted(RESULTS.glob("*.jsonl")):
        print(summarize(path))


if __name__ == "__main__":
    main()
