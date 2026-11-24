"""Contact sheet of rendered SYNTHETIC pages (for eyeballing realism; optionally with GT boxes)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from evals.render.dataset import REPO_ROOT
from evals.render.page import STYLES


def pick_varied(entries: list[dict], n: int = 12) -> list[dict]:
    """Round-robin over styles, then difficulty, preferring different categories (deterministic)."""
    by_style: dict[str, list[dict]] = {s: [] for s in STYLES}
    for e in sorted(entries, key=lambda e: (-(e.get("difficulty") or 0), e["id"])):
        by_style.setdefault(e["style"], []).append(e)
    chosen: list[dict] = []
    seen_cats: set[tuple[str, str]] = set()
    seen_ids: set[str] = set()
    while len(chosen) < n and any(by_style.values()):
        for s in STYLES:
            lst = by_style.get(s, [])
            if not lst or len(chosen) >= n:
                continue
            idx = next((i for i, e in enumerate(lst)
                        if (s, str(e.get("category"))) not in seen_cats and e["id"] not in seen_ids),
                       next((i for i, e in enumerate(lst) if e["id"] not in seen_ids), 0))
            e = lst.pop(idx)
            seen_cats.add((s, str(e.get("category"))))
            seen_ids.add(e["id"])
            chosen.append(e)
    return chosen


def contact_sheet(entries: list[dict], out_path: Path, n: int = 12, cols: int = 4, thumb_w: int = 420,
                  draw_boxes: bool = False) -> Path:
    """Grid of `n` varied pages labelled `id / style`; written as JPEG."""
    picks = pick_varied(entries, n)
    thumbs = []
    font = ImageFont.load_default()
    for e in picks:
        img = np.asarray(Image.open(REPO_ROOT / e["path"]).convert("RGB")).copy()
        h, w = img.shape[:2]
        if draw_boxes:
            for b, k in zip(e["line_boxes"], e["line_kinds"]):
                color = (220, 30, 30) if k == "math" else (20, 150, 40)
                cv2.rectangle(img, (int(b["x"] * w), int(b["y"] * h)),
                              (int((b["x"] + b["w"]) * w), int((b["y"] + b["h"]) * h)), color, 2)
        th = cv2.resize(img, (thumb_w, int(thumb_w * h / w)), interpolation=cv2.INTER_AREA)
        label = Image.new("RGB", (thumb_w, 18), (255, 255, 255))
        ImageDraw.Draw(label).text((4, 3), f"{e['id']} / {e['style']} (synthetic)", fill=(0, 0, 0), font=font)
        thumbs.append(np.concatenate([np.asarray(label), th], axis=0))
    if not thumbs:
        raise ValueError("no entries to preview")
    cell_h = max(t.shape[0] for t in thumbs)
    rows = []
    for i in range(0, len(thumbs), cols):
        row = [np.pad(t, ((0, cell_h - t.shape[0]), (4, 4), (0, 0)), constant_values=255) for t in thumbs[i:i + cols]]
        while len(row) < cols:
            row.append(np.full((cell_h, thumb_w + 8, 3), 255, np.uint8))
        rows.append(np.pad(np.concatenate(row, axis=1), ((4, 4), (0, 0), (0, 0)), constant_values=255))
    sheet = np.concatenate(rows, axis=0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(sheet).save(out_path, format="JPEG", quality=85)
    return out_path
