"""Report generation on a tiny hand-made (non-dry-run) result set."""

from __future__ import annotations

import json
from pathlib import Path

from evals.harness.report import build_report, dedupe


def _row(suite: str, cid: str, *, has_err: bool, gold: int | None, verdict: str, pred: int | None,
         model: str | None = None, ts: str = "2026-11-22T00:00:00+00:00", dry: bool = False, **kw: object) -> dict:
    from evals.harness.metrics import Judgement, case_correct, outcome

    j = Judgement(has_err, gold, verdict, pred)  # type: ignore[arg-type]
    return {"suite": suite, "key": cid, "repeat": 0, "case_id": cid, "split": "test", "category": "linear_equation",
            "difficulty": 1 if cid.endswith(("1", "2")) else 3, "gold_has_error": has_err, "gold_first_error": gold,
            "gold_error_type": "sign_error" if has_err else None, "verdict": verdict, "pred_first_error": pred,
            "outcome": outcome(j), "case_correct": case_correct(j), "latency_s": 0.5, "model": model, "ts": ts,
            "dry_run": dry, "impl": {"pipeline": "real"}, **kw}


def _write(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def _fixture(tmp_path: Path) -> Path:
    res = tmp_path / "results"
    res.mkdir()
    ver = [
        _row("verifier", "c1", has_err=False, gold=None, verdict="correct", pred=None),
        _row("verifier", "c2", has_err=True, gold=1, verdict="error", pred=1),
        _row("verifier", "c3", has_err=True, gold=2, verdict="error", pred=2),
        _row("verifier", "c4", has_err=False, gold=None, verdict="abstain", pred=None, error_code="parse_failed"),
    ]
    llm = [
        _row("llm_only_direct", "c1", has_err=False, gold=None, verdict="error", pred=1, model="m1"),
        _row("llm_only_direct", "c2", has_err=True, gold=1, verdict="error", pred=1, model="m1"),
        _row("llm_only_direct", "c3", has_err=True, gold=2, verdict="error", pred=1, model="m1"),
        _row("llm_only_direct", "c4", has_err=False, gold=None, verdict="correct", pred=None, model="m1"),
    ]
    _write(res / "verifier__test.jsonl", ver)
    _write(res / "llm_only_direct__test.jsonl", llm)
    _write(res / "dry.jsonl", [_row("verifier", "c9", has_err=False, gold=None, verdict="correct", pred=None,
                                    dry=True)])
    (res / "verifier__test.meta.json").write_text(json.dumps({
        "suite": "verifier", "split": "test", "command": "uv run python -m evals.harness run --suite verifier "
        "--split test --out evals/results/verifier__test.jsonl", "dry_run": False, "settings": {}, "sessions": [],
        "data_dir": "evals/data", "data_hashes": {}, "harness_version": "abc"}))
    return res


def test_report_numbers_and_sections(tmp_path: Path) -> None:
    res = _fixture(tmp_path)
    out = res / "REPORT.md"
    build_report(res, out, n_boot=300, data_dir=tmp_path / "data")
    md = out.read_text()
    assert "DRY RUN" not in md  # dry-run rows are excluded when real rows exist
    assert "1 dry-run rows were excluded" in md
    ver_line = next(ln for ln in md.splitlines() if ln.startswith("| verifier [sympy] | test |"))
    cells = [c.strip() for c in ver_line.split("|")[1:-1]]
    assert cells[1] == "test" and cells[2] == "4 (2/2)"
    assert cells[3].startswith("75.0")  # verdict accuracy: c1, c2, c3 right; c4 abstained
    assert cells[4].startswith("100.0")  # first-error accuracy
    assert cells[7].startswith("0.0")  # false alarm
    assert cells[8].startswith("25.0")  # abstain
    llm_line = next(ln for ln in md.splitlines() if ln.startswith("| llm_only_direct [m1] | test"))
    llm_cells = [c.strip() for c in llm_line.split("|")[1:-1]]
    assert llm_cells[3].startswith("50.0") and llm_cells[7].startswith("50.0")
    # McNemar: verifier right & llm wrong on c1, c3; llm right & verifier wrong on c4 -> b=2, c=1, p=1
    mc = next(ln for ln in md.splitlines() if ln.startswith("| verifier [sympy] | llm_only_direct [m1]"))
    assert [c.strip() for c in mc.split("|")[1:-1]][-3:] == ["2", "1", "1"]
    assert "parse_failed: 1" in md
    assert "| c1 | ordinary |" in md and "| c3 | demanding |" in md
    assert "uv run python -m evals.harness run --suite verifier --split test" in md
    assert (res / "figures" / "fig_accuracy_test.png").exists()
    assert (res / "figures" / "fig_accuracy_test.csv").exists()
    assert "Where it fails" in md and "false_alarm" in md


def test_dedupe_keeps_latest_row() -> None:
    a = _row("verifier", "c1", has_err=False, gold=None, verdict="error", pred=1, ts="2026-11-22T00:00:00+00:00")
    b = _row("verifier", "c1", has_err=False, gold=None, verdict="correct", pred=None, ts="2026-11-22T01:00:00+00:00")
    assert [r["verdict"] for r in dedupe([b, a])] == ["correct"]


def test_case_ids_option_and_include_dry_run(tmp_path: Path) -> None:
    res = _fixture(tmp_path)
    out = tmp_path / "R.md"
    build_report(res, out, n_boot=100, include_dry_run=True, case_ids=["c4"], data_dir=tmp_path / "data")
    md = out.read_text()
    assert "| c4 | requested |" in md
    assert "verifier [dry-run]" in md


def test_repeat_rows_do_not_double_count(tmp_path: Path) -> None:
    res = tmp_path / "r"
    res.mkdir()
    single = [_row("verifier", "c1", has_err=False, gold=None, verdict="correct", pred=None)]
    rep = [{**_row("verifier", "c1", has_err=False, gold=None, verdict="correct", pred=None,
                   ts="2026-11-22T02:00:00+00:00"), "key": "c1#r0", "repeat": 0},
           {**_row("verifier", "c1", has_err=False, gold=None, verdict="error", pred=1,
                   ts="2026-11-22T02:00:01+00:00"), "key": "c1#r1", "repeat": 1}]
    _write(res / "a.jsonl", single)
    _write(res / "b.jsonl", rep)
    build_report(res, res / "R.md", n_boot=50, data_dir=tmp_path)
    md = (res / "R.md").read_text()
    assert "| verifier [sympy] | test | 1 (0/1) |" in md
    assert "| verifier | sympy | 1 | 0 | 0.0 |" in md  # repeat disagreed with itself
