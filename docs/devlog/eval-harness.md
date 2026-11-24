# Dev log: eval-harness (wave 1)

**Produced by the AI:** `evals/harness/` (CLI `run`/`report`, metrics, alignment rule, LLM-only prompts, suites, serial resumable runner, dry-run stand-ins, report + charts) and `tests/evals/test_harness_{metrics,align,runner,e2e,report}.py`.

**How it was checked (real outcomes):**
- `uv run pytest tests/evals/test_harness*.py -q`: 69 passed. Metrics are tested on hand-computed examples (exact McNemar p = 2·0.5^5, bootstrap width close to the normal approximation, false alarms ignore abstentions), plus the alignment rule, resume after a torn line, timeout/crash/Ctrl-C rows, and a dry run end to end.
- Full `--dry-run` of all 8 suites, injected faults and `--repeats 2` on the real data (360 cases, 195 rendered images, 11 failure files); `report` wrote REPORT.md + 4 PNG/CSV pairs.
- 4 live model calls in total (llm_only_direct ×2, llm_only_cot ×1, whole-image transcription ×1): valid JSON every time; the transcription was exact on 1 typed page.

**What the checks found and what changed:**
- Rows from the `--repeats` run were counted twice (dev showed n=240 for 120 cases). Fixed: dedupe now keys on (suite, config, item, repeat), with a regression test.
- With the real parser, "parsed-equal" called `2x+3=7` and `3+2x=7` different. Changed it to compare trees with sum/product terms in sorted order. Rejected sympy evaluation, because it would equate `24-6\cdot 8` with `-24`.
- Render's pages have header lines and a style study. Alignment now targets the manifest's `line_texts`/`line_kinds`; headline image numbers use primary renders only, and the style study gets its own by-style table.
- The dry-run fake reader invented header lines that the real segmenter never saw. Header simulation is now limited to the stand-in pipeline.
- Dry-run verifier rows were labelled `[sympy]` although the stand-in ran; they are now labelled "dry-run stand-in". Charts are stamped DRY RUN. IoU float overshoot is clamped. Heatmap label contrast was raised.
- Rejected a harness-level retry for malformed JSON: the provider already re-asks once, and a second layer would allow up to 4 calls per case.

**Real measurement seen (no model involved):** segmentation using the real `stepcheck.vision` on 195 synthetic images. The photo style found the exact line count on only 11-14% of images (mean IoU 0.41-0.50); clean, messy and notebook scored IoU 0.87-0.89.

**Not verified:** the verifier, image_lines/image_full, failures and fault suites against the real `stepcheck.pipeline` (wave 2, not written yet). They ran only against the stand-in.
