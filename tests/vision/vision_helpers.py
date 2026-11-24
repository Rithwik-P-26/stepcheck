"""Shared helpers for the vision tests (all pages are SYNTHETIC, rendered by stepcheck.vision.synth)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from stepcheck.vision import synth
from stepcheck.vision.preprocess import LoadedImage, load_image
from stepcheck.vision.segment import LineCrop, debug_overlay

ARTIFACTS = Path(__file__).parent / "_artifacts"


def iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix = max(0.0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union else 0.0


def boxes(crops: list[LineCrop]) -> list[tuple[float, float, float, float]]:
    return [(c.bbox.x, c.bbox.y, c.bbox.w, c.bbox.h) for c in crops]


def mean_iou(gt: list[tuple], pred: list[tuple]) -> float:
    assert len(gt) == len(pred), f"line count {len(pred)} != {len(gt)}"
    return float(np.mean([iou(g, p) for g, p in zip(gt, pred)]))


def load(page: synth.SynthPage, quality: int = 90, **kw: object) -> LoadedImage:
    return load_image(synth.encode(page.rgb, "JPEG", quality, **kw))  # type: ignore[arg-type]


def save_overlay(name: str, img: LoadedImage, crops: list[LineCrop]) -> None:
    ARTIFACTS.mkdir(exist_ok=True)
    cv2.imwrite(str(ARTIFACTS / f"{name}.jpg"), debug_overlay(img, crops))


def decode_png(data: bytes) -> np.ndarray:
    arr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    assert arr is not None
    return arr
