"""Runner behaviour: resume, existing-file guard, timeouts, crashes, Ctrl-C, held-out warning, real split."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from evals.harness import suites
from evals.harness.cli import main, round_robin_limit
from evals.harness.data import load_cases
from evals.harness.runner import load_done_keys, meta_path, run_items
from evals.harness.standins import write_synthetic_data


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    d = tmp_path / "data"
    write_synthetic_data(d, with_images=False)
    return d


def _rows(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def _run(data_dir: Path, out: Path, *extra: str) -> int:
    return main(["run", "--suite", "verifier", "--split", "all", "--dry-run", "--data-dir", str(data_dir),
                 "--out", str(out), *extra])


def test_resume_skips_done_items_and_survives_a_torn_line(data_dir: Path, tmp_path: Path) -> None:
    out = tmp_path / "res" / "verifier.jsonl"
    assert _run(data_dir, out, "--limit", "6") == 0
    rows = _rows(out)
    assert len(rows) == 6
    # Simulate an interruption: keep 2 rows plus half of a third line.
    lines = out.read_text().splitlines()
    out.write_text(lines[0] + "\n" + lines[1] + "\n" + lines[2][:25])
    assert load_done_keys(out) == {rows[0]["key"], rows[1]["key"]}
    assert _run(data_dir, out, "--limit", "6", "--resume") == 0
    keys = [r["key"] for r in _rows_tolerant(out)]
    assert sorted(keys) == sorted(r["key"] for r in rows)  # all 6, no duplicates
    meta = json.loads(meta_path(out).read_text())
    assert len(meta["sessions"]) == 2 and meta["sessions"][-1]["skipped_existing"] == 2


def _rows_tolerant(path: Path) -> list[dict]:
    out = []
    for line in path.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def test_existing_output_requires_resume_or_overwrite(data_dir: Path, tmp_path: Path) -> None:
    out = tmp_path / "v.jsonl"
    assert _run(data_dir, out, "--limit", "2") == 0
    assert _run(data_dir, out, "--limit", "2") == 2
    assert _run(data_dir, out, "--limit", "3", "--overwrite") == 0
    assert len(_rows(out)) == 3


def test_rows_record_split_and_provenance(data_dir: Path, tmp_path: Path) -> None:
    out = tmp_path / "v.jsonl"
    assert main(["run", "--suite", "verifier", "--split", "test", "--dry-run", "--data-dir", str(data_dir),
                 "--out", str(out)]) == 0
    rows = _rows(out)
    assert rows and all(r["split"] == "test" and r["requested_split"] == "test" for r in rows)
    assert all(r["dry_run"] is True and "pipeline" in r["impl"] for r in rows)
    assert [r["key"] for r in rows] == sorted(r["key"] for r in rows)  # deterministic order


def test_heldout_tuning_warning(data_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture,
                                monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STEPCHECK_TEXT_MODEL", "gemma4:12b")
    monkeypatch.setenv("STEPCHECK_VISION_MODEL", "gemma4:12b")
    out = tmp_path / "j.jsonl"
    assert main(["run", "--suite", "llm_only_direct", "--split", "test", "--model", "other-model", "--dry-run",
                 "--data-dir", str(data_dir), "--out", str(out)]) == 0
    assert "HELD OUT" in capsys.readouterr().err
    assert json.loads(meta_path(out).read_text())["tuning_flags_on_heldout"] is True
    out2 = tmp_path / "j2.jsonl"
    assert main(["run", "--suite", "llm_only_direct", "--split", "dev", "--model", "other-model", "--dry-run",
                 "--data-dir", str(data_dir), "--out", str(out2)]) == 0
    assert "HELD OUT" not in capsys.readouterr().err


def test_real_split_without_labels_exits_cleanly(data_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    assert main(["run", "--suite", "image_lines", "--split", "real", "--dry-run", "--data-dir", str(data_dir),
                 "--out", str(tmp_path / "r.jsonl")]) == 0
    assert "no real photos" in capsys.readouterr().err
    assert not (tmp_path / "r.jsonl").exists()


def test_missing_data_is_an_error(tmp_path: Path) -> None:
    assert main(["run", "--suite", "verifier", "--dry-run", "--data-dir", str(tmp_path / "nope"),
                 "--out", str(tmp_path / "x.jsonl")]) == 2


def test_round_robin_limit_is_deterministic_and_mixed(data_dir: Path) -> None:
    cases = load_cases(data_dir)
    sub = round_robin_limit(cases, 5, lambda c: c.category)
    assert [c.category for c in sub] == ["exponents", "linear_equation", "quadratic_equation", "simplify", "exponents"]
    assert round_robin_limit(cases, 5, lambda c: c.category) == sub


async def test_timeout_crash_and_interrupt_rows(data_dir: Path, tmp_path: Path) -> None:
    cases = load_cases(data_dir)[:4]
    ctx = suites.Ctx(suite="verifier", split="all", dry_run=True)

    async def runner(case, _ctx):  # noqa: ANN001
        if case.id == cases[1].id:
            await asyncio.sleep(5)
        if case.id == cases[2].id:
            raise RuntimeError("boom")
        if case.id == cases[3].id:
            raise KeyboardInterrupt
        return {**suites.gold_fields(case), **suites.scored(case, "correct", None), "latency_s": 0.0}

    out = tmp_path / "t.jsonl"
    items = [(c.id, 0, c) for c in cases]
    with pytest.raises(KeyboardInterrupt):
        await run_items(items, runner, ctx, out, common={}, timeout_s=0.2, resume=False)
    rows = _rows(out)
    assert [r["key"] for r in rows] == [c.id for c in cases[:3]]  # finished rows were flushed before Ctrl-C
    assert rows[1]["error_code"] == "harness_timeout" and rows[1]["verdict"] == "abstain"
    assert rows[2]["error_code"] == "harness_exception" and "boom" in rows[2]["error_detail"]
