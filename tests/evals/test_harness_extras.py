"""Evaluator additions: real failure set, repeat isolation, cluster bootstrap, latency, hints, reference, summary."""

from __future__ import annotations

import asyncio
import json
import shutil
from pathlib import Path

import pytest

from evals.harness import hint_quality, latency, reference, summary
from evals.harness.cli import main
from evals.harness.data import DEFAULT_DATA_DIR, Case, load_failure_items, load_image_items, select_cases
from evals.harness.metrics import bootstrap_ratio_ci, cluster_bootstrap_ratio_ci
from evals.harness.report import build_report
from evals.harness.standins import write_synthetic_data
from evals.harness.suites import _classify_failure


@pytest.fixture(scope="module")
def synth(tmp_path_factory: pytest.TempPathFactory) -> Path:
    d = tmp_path_factory.mktemp("synth") / "data"
    write_synthetic_data(d)
    real_fail = d / "real" / "failures"
    real_fail.mkdir(parents=True)
    src = next((d / "images" / "failures").glob("*.png"), None) or next((d / "images" / "failures").iterdir())
    shutil.copyfile(src, real_fail / "real-fail-01.jpg")
    (real_fail / "failures_manifest.jsonl").write_text(json.dumps(
        {"path": "real-fail-01.jpg", "expected_code": "image_too_blurry",
         "also_acceptable": ["unsupported_problem_type"], "description": "test"}) + "\n")
    return d


def _rows(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


# ---- failures: real set -------------------------------------------------------------------------


def test_classify_failure_alternative_codes() -> None:
    assert _classify_failure("a", "unreadable", "a", True) == ("pass", True)
    assert _classify_failure("a", "unreadable", "b", True, ("b",)) == ("pass_alternative", True)
    assert _classify_failure("a", "unreadable", "c", True, ("b",)) == ("wrong_code", True)
    assert _classify_failure("a", "error_found", None, False, ("b",)) == ("no_error_reported", False)


def test_real_failure_set_loads_and_runs(synth: Path, tmp_path: Path) -> None:
    items = load_failure_items(synth, "real")
    assert [(i.key, i.expected_code, i.also_acceptable, i.failure_set) for i in items] == [
        ("real-fail-01", "image_too_blurry", ("unsupported_problem_type",), "real")]
    assert all(i.failure_set == "synthetic" for i in load_failure_items(synth))
    out = tmp_path / "rf.jsonl"
    assert main(["run", "--suite", "failures", "--failures-set", "real", "--dry-run", "--data-dir", str(synth),
                 "--out", str(out)]) == 0
    rows = _rows(out)
    assert len(rows) == 1 and rows[0]["failure_set"] == "real"
    assert rows[0]["also_acceptable"] == ["unsupported_problem_type"]
    meta = json.loads(out.with_name("rf.meta.json").read_text())
    assert "--failures-set real" in meta["command"] and meta["failures_set"] == "real"


def test_real_failures_manifest_in_repo_is_complete() -> None:
    items = load_failure_items(DEFAULT_DATA_DIR, "real")
    assert len(items) == 13 and all(i.expected_code for i in items)


def test_images_study_option_selects_only_rerenders(synth: Path, tmp_path: Path) -> None:
    out = tmp_path / "st.jsonl"
    assert main(["run", "--suite", "image_lines", "--split", "dev", "--images", "study", "--dry-run",
                 "--data-dir", str(synth), "--out", str(out)]) == 0
    rows = _rows(out)
    assert rows and all(r["primary"] is False for r in rows)


# ---- report: repeat runs never replace one-shot rows ------------------------------------------


def _vrow(key: str, verdict: str, ts: str, repeat: int = 0) -> dict:
    from evals.harness.metrics import Judgement, case_correct, outcome

    j = Judgement(False, None, verdict, 1 if verdict == "error" else None)  # type: ignore[arg-type]
    return {"suite": "verifier", "key": key, "repeat": repeat, "case_id": key.split("#")[0], "split": "test",
            "category": "c", "difficulty": 1, "gold_has_error": False, "gold_first_error": None,
            "gold_error_type": None, "verdict": verdict, "pred_first_error": j.pred_index, "outcome": outcome(j),
            "case_correct": case_correct(j), "latency_s": 0.1, "ts": ts, "dry_run": False}


def test_repeat_run_does_not_replace_one_shot_row(tmp_path: Path) -> None:
    res = tmp_path / "r"
    res.mkdir()
    (res / "a.jsonl").write_text(json.dumps(_vrow("c1", "correct", "2026-11-22T00:00:00+00:00")) + "\n")
    rep = [_vrow("c1#r0", "error", "2026-11-22T05:00:00+00:00", 0),
           _vrow("c1#r1", "error", "2026-11-22T05:00:01+00:00", 1)]
    (res / "b.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rep))
    build_report(res, res / "R.md", n_boot=50, data_dir=tmp_path)
    md = (res / "R.md").read_text()
    line = next(ln for ln in md.splitlines() if ln.startswith("| verifier [sympy] | test |"))
    assert "| 1 (0/1) | 100.0" in line  # the one-shot 'correct' row, not the later repeat-run 'error' rows
    assert "| verifier | sympy | 1 | 1 | 100.0 |" in md  # the two repeat runs agree with each other


# ---- metrics: cluster bootstrap --------------------------------------------------------------


def test_cluster_bootstrap_point_and_width() -> None:
    num = [1, 1, 1, 0, 0, 0]
    den = [1] * 6
    clusters = ["a", "a", "a", "b", "b", "b"]
    p, lo, hi = cluster_bootstrap_ratio_ci(num, den, clusters, n_boot=500)
    assert p == pytest.approx(0.5)
    assert lo == 0.0 and hi == 1.0  # two perfectly correlated clusters: the interval must be wide
    _, lo2, hi2 = bootstrap_ratio_ci(num, den, n_boot=500)
    assert hi2 - lo2 < hi - lo
    assert cluster_bootstrap_ratio_ci([], [], [])[0] != cluster_bootstrap_ratio_ci([], [], [])[0]  # NaN


# ---- latency ----------------------------------------------------------------------------------


def test_latency_plan_and_dry_run(synth: Path, tmp_path: Path) -> None:
    p = latency.plan(synth, 1)
    assert p.warm_typed.has_error and all(c.has_error and c.split == "dev" for c in p.typed)
    assert len({p.warm_photo.key, p.photos[0].key, p.cold_photo.key}) == 3
    out = tmp_path / "lat.jsonl"
    assert latency.main(["--dry-run", "--n", "1", "--data-dir", str(synth), "--out", str(out)]) == 0
    rows = _rows(out)
    assert [r["kind"] for r in rows] == ["warmup_typed", "typed", "warmup_photo", "photo"]
    assert all(r["latency_s"] > 0 and "verify" in r["timings_ms"] for r in rows)
    assert "transcribe" in rows[-1]["timings_ms"]


# ---- hints --------------------------------------------------------------------------------------


def test_hint_containment_check() -> None:
    assert hint_quality.contains("Try writing $x = 5$ next.", "x=5") is True
    assert hint_quality.contains("Check the sign when you move 3.", "x=5") is False
    assert hint_quality.contains("anything", "5") is None  # too short to look for
    assert hint_quality.norm_math("2 \\cdot x − 1") == "2*x-1"


def test_hint_reference_solution_rebuilds_dev_case() -> None:
    errs = [c for c in select_cases("dev") if c.has_error and c.category == "linear_two_step"]
    ref = hint_quality.reference_solution(errs[0])
    assert ref["ref_available"] and ref["ref_final_answer"]
    k = errs[0].first_error_index
    assert ref["ref_corrected_step"] != errs[0].steps[k]
    case = Case("x", "dev", "c", 1, "2x=4", ["2x=4", "x=3"], True, 1, "arithmetic_error")
    lf = hint_quality.leak_fields("so x=2", case, {"ref_corrected_step": "x=2", "ref_final_answer": "x=2"}, "x=2")
    assert lf["contains_ref_corrected"] and lf["contains_ref_final"] and lf["contains_product_corrected"]


def test_hint_selection_orders() -> None:
    rr = hint_quality.selection("dev", DEFAULT_DATA_DIR)
    first = [c.category for c in rr[:15]]
    assert len(set(first)) == 15  # round-robin: one error case per category before any repeats
    ids = hint_quality.selection("dev", DEFAULT_DATA_DIR, "id")
    assert [c.id for c in ids] == sorted(c.id for c in ids) and sorted(c.id for c in rr) == [c.id for c in ids]


def test_hint_quality_dry_run(synth: Path, tmp_path: Path) -> None:
    out = tmp_path / "h.jsonl"
    assert hint_quality.main(["--dry-run", "--split", "dev", "--n", "2", "--data-dir", str(synth),
                              "--out", str(out)]) == 0
    rows = [r for r in _rows(out) if r.get("used")]
    assert {r["level"] for r in rows} == {1, 2}
    assert len({r["case_id"] for r in rows}) == 2
    assert all(r["hint_text"] for r in rows)


# ---- reference reader -------------------------------------------------------------------------


def test_reference_subset_is_balanced_and_deterministic() -> None:
    items = reference.subset(DEFAULT_DATA_DIR)
    assert len(items) == 40 and items == reference.subset(DEFAULT_DATA_DIR)
    for style in reference.STYLES:
        st = [it for it in items if it.style == style]
        n_err = sum(it.case.has_error for it in st)
        assert len(st) == 10 and 3 <= n_err <= 7  # styles are confounded with labels in the rendered set
    assert sum(it.case.has_error for it in items) == 20
    assert len({it.key for it in items}) == 40
    assert all(it.case.split == "test" and it.primary for it in items)


def test_reference_blind_copy_and_score(synth: Path, tmp_path: Path) -> None:
    items = [it for it in load_image_items("dev", synth) if it.primary][:3]
    m = reference.blind_copy(items, tmp_path / "blind", batch=2)
    assert len(m["files"]) == 3 and set(m["batches"]) == {"batch-1", "batch-2"}
    for name, key in m["files"].items():
        assert key.split("__")[0] not in name
    err = next(it for it in load_image_items("dev", synth) if it.case.has_error)
    k = err.case.first_error_index
    ans = {"lines": [{"text": s, "is_math": True} for s in err.case.steps], "first_wrong": k}
    row = asyncio.run(reference.score_one(err, ans, "test-reader"))
    assert row["outcome"] == "exact" and row["sympy"]["verdict"] in ("error", "abstain")
    assert all(s["key_match"] for s in row["per_step"])
    none = asyncio.run(reference.score_one(err, None, "test-reader"))
    assert none["verdict"] == "abstain" and not none["answered"]


# ---- summary ------------------------------------------------------------------------------------


def test_summary_records_have_n_and_ci(synth: Path, tmp_path: Path) -> None:
    res = tmp_path / "res"
    res.mkdir()
    assert main(["run", "--suite", "verifier", "--split", "all", "--data-dir", str(synth),
                 "--out", str(res / "verifier__all.jsonl")]) == 0
    lat = [{"suite": "latency_idle", "key": f"typed:{i}", "kind": "typed", "latency_s": 1.0 + i,
            "timings_ms": {"verify": 10.0, "hint": 900.0}, "dry_run": False, "ts": "2026-11-22T00:00:00+00:00"}
           for i in range(3)]
    (res / "latency__idle.jsonl").write_text("".join(json.dumps(r) + "\n" for r in lat))
    s = summary.build_summary(res, synth)
    recs = s["records"]
    fa = [r for r in recs if r["metric"] == "false_alarm_rate" and r["suite"] == "verifier"]
    assert fa and all(r["n"] and r["ci95_lo"] is not None and r["result_files"] for r in fa)
    p50 = next(r for r in recs if r["metric"] == "latency_p50_s" and r["suite"] == "latency_idle")
    assert p50["value"] == pytest.approx(2.0) and p50["n"] == 3
    assert any(r["metric"] == "stage_hint_p50_s" for r in recs)
    assert summary.main(["--results-dir", str(res), "--data-dir", str(synth)]) == 0
    assert json.loads((res / "summary.json").read_text())["records"]
    # runs not listed as trusted keep their accuracy numbers but lose their wall-clock latencies
    s2 = summary.build_summary(res, synth, trusted_latency=set())
    assert not any(r["metric"] == "latency_p50_s" and r["suite"] == "verifier" for r in s2["records"])
    assert any(r["metric"] == "latency_p50_s" and r["suite"] == "latency_idle" for r in s2["records"])
    assert any(r["metric"] == "false_alarm_rate" and r["suite"] == "verifier" for r in s2["records"])


def test_summary_includes_transcription_suite(synth: Path, tmp_path: Path) -> None:
    res = tmp_path / "res"
    res.mkdir()
    assert main(["run", "--suite", "transcription", "--split", "dev", "--dry-run", "--data-dir", str(synth),
                 "--out", str(res / "t.jsonl")]) == 0
    rows = _rows(res / "t.jsonl")
    for r in rows:
        r["dry_run"] = False  # the summary ignores dry-run rows; relabel to exercise the section
    (res / "t.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    recs = summary.build_summary(res, synth)["records"]
    assert any(r["suite"] == "transcription" and r["metric"] == "transcription_normalized_exact" for r in recs)
