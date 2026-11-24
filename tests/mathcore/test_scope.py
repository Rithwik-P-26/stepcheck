"""mathcore.scope: page-level scope check (eval known issue 5) and approximate-step helper (known issue 2)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pytest

from stepcheck.mathcore.scope import (
    ScopeLine,
    approximate_step_indices,
    approximate_step_message,
    classify_scope,
)

ROOT = Path(__file__).resolve().parents[2]
HAND = json.loads((Path(__file__).parent / "data" / "scope_real_failure_hand_reads.json").read_text())
EXPECTED_CODE = {
    "real-fail-09": "advanced_math",
    "real-fail-09-sparse": "diagram_or_geometry",
    "real-fail-10": "system_of_equations",
    "real-fail-10-braces": "system_of_equations",
    "real-fail-12": "no_progression",
    "real-fail-13": "system_of_equations",
    "real-fail-07": "single_line",
    "real-fail-02": "no_math_lines",
    "real-fail-01": "text_dominated",
    "real-fail-08": "advanced_math",
}


@pytest.mark.parametrize("page", HAND["pages"], ids=[p["id"] for p in HAND["pages"]])
def test_out_of_scope_real_failure_pages_are_rejected(page: dict) -> None:
    """Hand transcriptions of the real failure photos (the saved failure rows have no reads)."""
    lines = [ScopeLine(ln["text"], ln.get("is_math", True), ln.get("notes", "")) for ln in page["lines"]]
    d = classify_scope(lines)
    assert not d.in_scope
    assert d.code == EXPECTED_CODE[page["id"]]
    assert d.message and d.user_action and d.error_code
    assert "\\" not in d.message  # plain language, no LaTeX


def test_codes_map_to_report_error_codes() -> None:
    assert classify_scope(["y = mx + b"]).error_code == "too_few_steps"
    assert classify_scope([]).error_code == "no_math_found"
    assert classify_scope(["2x+3y=6", "4x-6y=-4", "12y=16", "x=1"]).error_code == "unsupported_problem_type"


@pytest.mark.parametrize(
    "lines",
    [
        ["(7-3)^{2} : 2+10", "4^{2} : 2 + 10", "16 \\div 2+10", "8+10", "18"],
        ["6)", "9+2 \\cdot (4-9)^{2}", "9+2 \\cdot 25", "9+50", "59"],  # a problem label and arithmetic to a number
        ["x^2-5x-14", "x^2+2x-7x-14", "x(x+2)-7(x+2)", "(x-7)(x+2)"],
        ["Name: Sam Date: 3/15", "Solve for x", "3x^{2}=-7x+20", "3x^{2}+7x-20=0", "x=\\frac{-7 \\pm \\sqrt{289}}{6}",
         "x = \\frac{4}{3}, -4"],
        ["\\frac{x^2+7x+10}{x^2+11x+30}", "\\frac{(x+2)(x+5)}{(x+5)(x+6)}", "\\frac{x+2}{x+6}"],
        ["3x+2y-x+4y", "2x+6y"],  # two letters in an expression are fine
        ["-ux \\ge -u", "x \\le \\frac{-u}{-u}", "x \\le \\gamma"],  # dev ineq-0000 messy: 4 misread as u
        ["4x + 6(\\frac{4}{3}) = 12", "4n + 8 = 12", "4x = 12 - 8", "4x = 4"],  # real-017 reads (one-unknown crop)
        ["12y = 16", "y = \\frac{16}{12}", "y = \\frac{4}{3}"],  # real-016-like: one unknown of a system, alone
        ["2(-6) - x(5) = 0", "-12 - 5x = 0", "x = -\\frac{12}{5}"],  # real-018
        ["\\frac{x-3}{4}=\\frac{x-1}{5}", "5(x-3)=4(x-1)", "5x-15=4x-4", "x = 11"],
    ],
)
def test_in_scope_pages_stay_in_scope(lines: list[str]) -> None:
    d = classify_scope(lines)
    assert d.in_scope, (d.code, lines)
    assert d.code == "in_scope" and d.message == "" and d.error_code is None


def test_system_needs_both_unknowns_worked_alone() -> None:
    """Two equations in the same two letters alone are not enough (a misread digit can add a letter twice)."""
    assert classify_scope(["ux+8=12", "ux=4", "x=1"]).in_scope
    assert classify_scope(["2x+3y=6", "4x-6y=-4", "12y=16", "x=1"]).code == "system_of_equations"
    assert classify_scope(["x+y=5", "x=2", "y=3"]).code == "system_of_equations"  # answers for two unknowns
    assert classify_scope(["x=2, y=3", "x=2"]).code == "system_of_equations"  # several equations on one line


def test_braces_and_cases() -> None:
    assert classify_scope(["\\begin{cases} x+y=5 \\\\ x-y=1 \\end{cases}", "2x=6", "x=3"]).code == "system_of_equations"
    assert classify_scope(["\\left\\{ x+y=5", "x-y=1", "x=3"]).code == "system_of_equations"
    # a grouping brace in LaTeX is not a system
    assert classify_scope(["{x}^{2}-9=0", "(x-3)(x+3)=0", "x=3, -3"]).in_scope


def test_no_progression_needs_two_unlinked_pairs() -> None:
    assert classify_scope(["1+1=3-1", "50000", "6"]).code == "no_progression"
    assert classify_scope(["2x+3=7", "2x=4", "4"]).in_scope  # one dangling number at the end is fine
    assert classify_scope(["16 \\div 2+10", "8+10", "18"]).in_scope


@dataclass
class _Tx:  # shaped like stepcheck.transcribe.transcribe.TranscribedLine
    text: str
    is_math: bool = True
    notes: str = ""


def test_accepts_transcribed_lines_and_skips_failed_ones() -> None:
    lines = [_Tx("Simplify:", False), _Tx("x^2-9"), _Tx("", True, "transcription failed: timeout"),
             _Tx("(x-3)(x+3)")]
    assert classify_scope(lines).in_scope
    two_failed = [_Tx("x^2-9"), _Tx("junk", True, "transcription failed: model_bad_output")]
    assert classify_scope(two_failed).code == "single_line"


def test_never_raises_on_odd_input() -> None:
    assert classify_scope(None).code == "no_math_lines"  # type: ignore[arg-type]
    assert classify_scope([None, 3, object()]).code == "no_math_lines"  # type: ignore[list-item]
    assert classify_scope(["\\frac{", "))(("]).code in ("no_progression", "in_scope", "single_line")


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def test_false_reject_rate_on_saved_synthetic_reads() -> None:
    """Saved model reads of in-scope synthetic pages (dev + the seen old test split): <= 2% rejected, and every
    rejection is an empty read (nothing was read on the page), never a misjudged algebra page."""
    files = [ROOT / "evals" / "results" / f for f in
             ("image_lines__test.jsonl", "image_full__test.jsonl", "image_lines__test__study.jsonl",
              "transcription__test__lines.jsonl")]
    pages = [r["pred_lines"] for f in files if f.exists() for r in _jsonl(f)]
    tx = ROOT / "docs" / "experiments" / "transcription" / "results"
    for name in ("dev_all_v3_strike_h300.jsonl", "dev_full.jsonl"):
        path = tx / name
        if not path.exists():
            continue
        by_page: dict[str, list[tuple[int, ScopeLine]]] = {}
        for r in _jsonl(path):
            page, k = r["id"].rsplit("#", 1)
            by_page.setdefault(page, []).append((int(k), ScopeLine(r.get("pred") or "", r.get("is_math_pred", True))))
        pages += [[ln for _, ln in sorted(v, key=lambda t: t[0])] for v in by_page.values()]
    if len(pages) < 100:
        pytest.skip("saved reads not present")
    decisions = [classify_scope(p) for p in pages]
    rejected = [d for d in decisions if not d.in_scope]
    assert len(rejected) <= 0.02 * len(pages)
    assert all(d.code == "no_math_lines" for d in rejected)


def test_gold_typed_steps_are_all_in_scope() -> None:
    cases = ROOT / "evals" / "data" / "cases.jsonl"
    if not cases.exists():
        pytest.skip("cases not present")
    rows = [r for r in _jsonl(cases) if r["split"] in ("dev", "test")]
    assert all(classify_scope(r["steps"]).in_scope for r in rows)


# ---- approximate steps -----------------------------------------------------------------------------------


def test_approximate_step_indices_on_eval_repro() -> None:
    """docs/EVALUATION.md section 7, issue 2: a wrong last line read as `x \\approx 21`."""
    steps = ["\\frac{x-3}{4}=\\frac{x-1}{5}", "5(x-3)=4(x-1)", "5x-15=4x-4", "5x-4x=-4+15", "x \\approx 21"]
    assert approximate_step_indices(steps) == [4]
    assert approximate_step_indices([_Tx("x ≈ 3.3"), _Tx("x = 3"), _Tx("x ~= 3")]) == [0, 2]
    assert approximate_step_indices(["x~=~3", "x = 21"]) == []
    msg = approximate_step_message(4)
    assert "Step 5" in msg and "≈" in msg and "correct" in msg
