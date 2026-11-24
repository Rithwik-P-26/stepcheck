"""eval_segmentation CLI, calibrate script and synth generator (fast smoke tests on SYNTHETIC data)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from stepcheck.schemas import BBox
from stepcheck.vision import calibrate, eval_segmentation, synth


def test_match_ious_in_order_and_greedy() -> None:
    a, b = BBox(x=0, y=0, w=0.5, h=0.1), BBox(x=0, y=0.5, w=0.5, h=0.1)
    assert eval_segmentation.match_ious([a, b], [a, b]) == pytest.approx([1.0, 1.0])
    assert eval_segmentation.match_ious([a, b], [b]) == pytest.approx([0.0, 1.0])  # unmatched line scores 0
    assert eval_segmentation.match_ious([a], [b, a]) == pytest.approx([1.0])


def test_eval_on_small_synthetic_manifest(tmp_path: Path) -> None:
    rows = []
    for i, name in enumerate(["clean", "ruled"]):
        page = synth.preset(name, seed=i)
        img_path = tmp_path / f"p{i}.jpg"
        img_path.write_bytes(synth.encode(page.rgb, "JPEG", 90))
        rows.append({"id": f"p{i}", "style": name, "split": "dev", "path": str(img_path),
                     "line_boxes": [dict(zip("xywh", b)) for b in page.line_boxes()]})
    manifest = tmp_path / "m.jsonl"
    manifest.write_text("\n".join(json.dumps(r) for r in rows))
    out = tmp_path / "res.json"
    assert eval_segmentation.main(["--manifest", str(manifest), "--out", str(out)]) == 0
    res = json.loads(out.read_text())
    assert res["synthetic"] is True
    assert res["overall"]["line_count_accuracy"] == 1.0
    assert res["overall"]["mean_iou"] >= 0.7
    assert set(res["per_style"]) == {"clean", "ruled"}


def test_eval_exits_cleanly_without_manifest(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert eval_segmentation.main(["--manifest", str(tmp_path / "missing.jsonl")]) == 0
    assert "No manifest" in capsys.readouterr().out


def test_calibration_labels_and_smoke_run() -> None:
    assert calibrate._label("blur", 2, 50) == "ok" and calibrate._label("blur", 9, 50) == "bad"
    assert calibrate._label("blur", 6, 50) is None  # ambiguous band is not scored
    assert calibrate._label("dark", 0.03, 0) == "bad" and calibrate._label("small", 10, 0) == "ok"
    res = calibrate.run(1, with_seg=False)
    fams = {r["family"] for r in res["records"]}
    assert fams == {"blur", "dark", "small", "jpeg"}
    rates = calibrate._rates(res["records"], "jpeg", "image_too_blurry")
    assert rates["accepted_readable"] == 1.0  # compression alone never triggers a blur rejection


def test_synth_boxes_follow_geometry() -> None:
    page = synth.preset("clean", seed=0)
    rot = synth.rotate(page, 8)
    assert len(rot.line_boxes()) == len(page.line_boxes())
    assert all(r[3] > p[3] for r, p in zip(rot.line_boxes(), page.line_boxes()))  # slanted lines are taller
    desk = synth.on_desk(page, seed=1)
    assert desk.rgb.shape[0] > page.rgb.shape[0]
    assert all(0 <= v <= 1 for b in desk.line_boxes() for v in b)
