"""Dry run end to end with fakes: every suite -> JSONL -> REPORT.md with charts."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from evals.harness.cli import main
from evals.harness.standins import write_synthetic_data
from evals.harness.suites import FAULT_SCENARIOS, SUITES


@pytest.fixture(scope="module")
def dry_run_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("e2e")
    data = root / "data"
    write_synthetic_data(data)
    res = root / "results"
    for suite in SUITES:
        assert main(["run", "--suite", suite, "--split", "all", "--dry-run", "--data-dir", str(data),
                     "--out", str(res / f"{suite}.jsonl")]) == 0, suite
    assert main(["run", "--suite", "failures", "--inject-faults", "--dry-run", "--data-dir", str(data),
                 "--out", str(res / "faults.jsonl")]) == 0
    assert main(["run", "--suite", "verifier", "--split", "dev", "--repeats", "2", "--dry-run", "--data-dir",
                 str(data), "--out", str(res / "verifier_rep.jsonl")]) == 0
    assert main(["report", "--results-dir", str(res), "--n-boot", "200", "--data-dir", str(data)]) == 0
    return res


def _rows(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def test_every_suite_wrote_rows(dry_run_dir: Path) -> None:
    for suite in SUITES:
        rows = _rows(dry_run_dir / f"{suite}.jsonl")
        assert rows, suite
        assert all(r["suite"] == suite and r["dry_run"] for r in rows)
    assert len(_rows(dry_run_dir / "verifier.jsonl")) == 12
    assert len(_rows(dry_run_dir / "image_lines.jsonl")) == 12  # primary renders only by default
    assert len(_rows(dry_run_dir / "segmentation.jsonl")) == 14  # segmentation also scores the style study
    assert len(_rows(dry_run_dir / "failures.jsonl")) == 2


def test_llm_only_rows_store_exact_prompts(dry_run_dir: Path) -> None:
    for suite in ("llm_only_direct", "llm_only_cot"):
        rows = _rows(dry_run_dir / f"{suite}.jsonl")
        for r in rows:
            assert r["prompt"]["system"] and "0: " + r["prompt"]["user"].split("0: ", 1)[1][:3] in r["prompt"]["user"]
            assert r["verdict"] in ("correct", "error", "abstain")
        assert any(r["error_code"] == "model_bad_output" for r in rows) or all(r["verdict"] != "abstain" for r in rows)
    meta = json.loads((dry_run_dir / "llm_only_cot.meta.json").read_text())
    assert "{steps}" in meta["prompt_templates"]["cot"]


def test_image_rows_carry_alignment(dry_run_dir: Path) -> None:
    rows = _rows(dry_run_dir / "image_lines.jsonl")
    assert all("alignment" in r and r["synthetic_image"] and r["primary"] for r in rows)
    assert any(r["gold_page_kinds"][0] == "header" for r in rows)
    trans = _rows(dry_run_dir / "transcription.jsonl")
    assert all("n_header_lines_read" in r for r in trans)


def test_injected_faults_cover_every_scenario(dry_run_dir: Path) -> None:
    rows = _rows(dry_run_dir / "faults.jsonl")
    assert [r["scenario"] for r in rows] == [s.key for s in FAULT_SCENARIOS]
    by = {r["scenario"]: r for r in rows}
    assert by["vision_unavailable"]["passed"] and by["vision_unavailable"]["got_code"] == "model_unavailable"
    assert by["hint_unavailable"]["passed"]  # error_found kept, template hint


def test_report_generated_with_charts_and_banner(dry_run_dir: Path) -> None:
    md = (dry_run_dir / "REPORT.md").read_text()
    assert "DRY RUN: these numbers are NOT measurements" in md
    assert "synthetic" in md
    for heading in ("## 1. Headline results", "## 2. Paired comparisons", "## 4. Breakdowns", "## 7. Repeat",
                    "## 8. Case table", "## 9a. Line segmentation", "## 9b. Transcription", "## 9c. Failure handling",
                    "## 9d. Where it fails", "## 10. Metric definitions", "## 11. Reproduction"):
        assert heading in md, heading
    assert "uv run python -m evals.harness run --suite verifier" in md
    assert "### Verdict accuracy by handwriting style (image suites)" in md and "| typed |" in md
    figs = dry_run_dir / "figures"
    for name in ("fig_accuracy_test", "fig_category_test", "fig_error_type_test", "fig_latency_test"):
        assert (figs / f"{name}.png").stat().st_size > 1000
        assert (figs / f"{name}.csv").read_text().count("\n") >= 2
        assert f"figures/{name}.png" in md
    assert "/Users/" not in md and "/home/" not in md  # no absolute home paths
