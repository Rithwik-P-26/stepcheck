"""Hint quality check on typed error cases: does a level-1/2 hint give away the corrected step or answer?

Selection rule (deterministic, documented): error cases of the split in round-robin order over
categories (each category in id order); a case is used when the typed verifier flags an error in it
(a hint is only produced for a flagged error); stop after `--n` used cases. Skipped cases get a row
too, so the rule can be audited. For every used case and level, the product path
`verify_steps(steps, problem=None, want_hint=True, hint_level=L)` runs (the typed API defaults).

Independent leak reference (does not use stepcheck): the generator rebuilds the case's correct
solution from its seed (`evals.gen.generate.build(..., err=None, seed)`); when its steps before the
first error equal the case's, `steps[k]` of the rebuild is the corrected step and its last step the
final answer. The check is string containment after a light normalization (whitespace, `$`, `\\left`
/`\\right`, `\\cdot`/`\\times`/unicode operators): it catches verbatim leaks only, so it is a lower
bound; the hint texts are stored for a manual read.

    uv run python -m evals.harness.hint_quality --split test --n 20
"""

from __future__ import annotations

import argparse
import asyncio
import re
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from evals.harness.cli import V2_RESULTS_DIR
from evals.harness.data import DEFAULT_DATA_DIR, Case, harness_fingerprint, rel, select_cases
from evals.harness.runner import append_row, load_done_keys

SUITE = "hint_quality"

_SUBS = (("\\left", ""), ("\\right", ""), ("\\cdot", "*"), ("\\times", "*"), ("·", "*"), ("×", "*"),
         ("−", "-"), ("\\dfrac", "\\frac"), ("\\tfrac", "\\frac"), ("\\,", ""), ("\\;", ""), ("\\!", ""),
         ("\\(", ""), ("\\)", ""), ("\\[", ""), ("\\]", ""), ("$", ""), ("`", ""))


def norm_math(s: str | None) -> str:
    """Comparison form for containment checks (not a parser)."""
    t = s or ""
    for a, b in _SUBS:
        t = t.replace(a, b)
    return re.sub(r"\s+", "", t).lower()


def contains(hint: str, math: str | None) -> bool | None:
    """Does the hint contain `math` verbatim (after normalization)? None when there is nothing to look for."""
    m = norm_math(math)
    if len(m) < 2:  # a bare number or letter would match almost anything
        return None
    return m in norm_math(hint)


def reference_solution(case: Case) -> dict:
    """Corrected step and final answer from the generator's error-free rebuild (None when unavailable)."""
    out: dict[str, Any] = {"ref_corrected_step": None, "ref_final_answer": None, "ref_available": False}
    if case.seed is None or case.first_error_index is None:
        return out
    try:
        from evals.gen.generate import CATEGORIES, build
    except ImportError:
        return out
    cat = next((c for c in CATEGORIES if c.name == case.category), None)
    if cat is None:
        return out
    b = build(cat.fn, case.difficulty, None, int(case.seed))
    k = case.first_error_index
    if b is None or b.steps[:k] != case.steps[:k]:
        return out
    out["ref_available"] = True
    out["ref_corrected_step"] = b.steps[k] if len(b.steps) > k else None
    out["ref_final_answer"] = b.steps[-1]
    return out


def leak_fields(hint_text: str, case: Case, ref: dict, product_corrected: str | None) -> dict:
    k = case.first_error_index or 0
    student = {norm_math(s) for s in case.steps[: k + 1]}
    final = ref.get("ref_final_answer")
    final_in_work = final is not None and norm_math(final) in student
    return {
        "contains_ref_corrected": contains(hint_text, ref.get("ref_corrected_step")),
        "contains_ref_final": None if final_in_work else contains(hint_text, final),
        "ref_final_in_student_work": final_in_work,
        "contains_product_corrected": contains(hint_text, product_corrected),
    }


def selection(split: str, data_dir: Path, order: str = "round-robin") -> list[Case]:
    """Error cases in the order they are tried: round-robin over categories, or plain case-id order.

    Note: `round_robin_limit(items, len(items))` returns the items unchanged (case-id order), which is what the
    first hint run on 2026-11-22 used by mistake (`hints__test.jsonl`, order "id"); the round-robin order needs
    a limit below the item count, so it is built here explicitly.
    """
    errs = [c for c in select_cases(split, data_dir) if c.has_error]
    if order == "id":
        return errs
    groups: dict[str, list[Case]] = {}
    for c in errs:
        groups.setdefault(c.category, []).append(c)
    out: list[Case] = []
    for i in range(max((len(g) for g in groups.values()), default=0)):
        out += [groups[cat][i] for cat in sorted(groups) if i < len(groups[cat])]
    return out


async def run(split: str, n: int, levels: list[int], out: Path, data_dir: Path, dry_run: bool,
              order: str = "round-robin") -> int:
    from stepcheck import pipeline
    from stepcheck.providers import FakeProvider, set_provider_override
    from stepcheck.schemas import StepIn

    if dry_run:
        set_provider_override("text", FakeProvider(default="[dry-run hint] Look again at this step.",
                                                   model="dry-run-fake-text"))
    done = load_done_keys(out)
    used = 0
    common = {"suite": SUITE, "dry_run": dry_run, "harness_version": harness_fingerprint()}
    if not dry_run:
        await pipeline.startup()
    try:
        for rank, case in enumerate(selection(split, data_dir, order)):
            if used >= n:
                break
            steps = [StepIn(text=s) for s in case.steps]
            probe = await pipeline.verify_steps(steps, problem=None, want_hint=False)
            base = {**common, "case_id": case.id, "split": case.split, "category": case.category,
                    "selection_rank": rank, "selection_order": order, "gold_first_error": case.first_error_index,
                    "gold_error_type": case.error_type, "steps": case.steps, "verifier_status": probe.status,
                    "verifier_first_error": probe.first_error_index}
            if probe.status != "error_found":
                key = f"skip:{case.id}"
                if key not in done:
                    append_row(out, {**base, "key": key, "used": False,
                                     "ts": datetime.now(UTC).isoformat(timespec="seconds")})
                continue
            used += 1
            ref = reference_solution(case)
            for level in levels:
                key = f"{case.id}:L{level}"
                if key in done:
                    continue
                rep = await pipeline.verify_steps(steps, problem=None, want_hint=True, hint_level=level)
                hint = rep.hint
                text = hint.text if hint else ""
                corrected = rep.diagnosis.corrected_step_latex if rep.diagnosis else None
                row = {**base, "key": key, "used": True, "level": level, "hint_text": text,
                       "hint_source": hint.source if hint else None,
                       "leak_check_passed": hint.leak_check_passed if hint else None,
                       "fallback_warnings": [w.message for w in rep.warnings if w.code == "hint_fallback_template"],
                       "pred_error_type": rep.diagnosis.error_type if rep.diagnosis else None,
                       "product_corrected_step": corrected, **ref, **leak_fields(text, case, ref, corrected),
                       "hint_ms": rep.timings_ms.get("hint"), "models": [m.model_dump() for m in rep.models],
                       "ts": datetime.now(UTC).isoformat(timespec="seconds")}
                append_row(out, row)
                print(f"{key:14s} {row['hint_source']}  ref_corr={row['contains_ref_corrected']} "
                      f"ref_final={row['contains_ref_final']}", file=sys.stderr, flush=True)
    finally:
        if not dry_run:
            await pipeline.shutdown()
        set_provider_override("text", None)
    return used


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m evals.harness.hint_quality", description=__doc__.split("\n")[0])
    ap.add_argument("--split", default="dev", choices=("dev", "test"))
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--levels", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--out", type=Path)
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--order", choices=("round-robin", "id"), default="round-robin",
                    help="order in which error cases are tried (the first run on 2026-11-22 used id order)")
    a = ap.parse_args(argv)
    out = a.out or V2_RESULTS_DIR / f"hints__{a.split}{'__dryrun' if a.dry_run else ''}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    used = asyncio.run(run(a.split, a.n, a.levels, out, a.data_dir, a.dry_run, a.order))
    print(f"{used} cases used -> {rel(out)}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
