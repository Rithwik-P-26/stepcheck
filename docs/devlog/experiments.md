# Devlog: independent evaluation (experiments role)

Written by the evaluating agent (Claude), which did not build StepCheck and did not see its tuning. Times are UTC,
2026-11-22 and 2026-11-23. Every number in docs/EVALUATION.md traces to a file in `evals/results/`.

## What was run, in order

1. Read SPEC.md, README.md, docs/ARCHITECTURE.md, the data READMEs and the harness code and `--help`. Did NOT read
   `docs/experiments/**` or `docs/devlog/**` (other than this file) during the evaluation.
2. Pre-flight: Ollama idle (`/api/ps` empty), ports 8000/8010 free, `ollama --version` 0.33.2, model digests,
   `ollama show gemma4:12b` (Apache-2.0, 11.9B, Q4_K_M, 7.6 GB). Code-freeze manifest checked: 45/45 OK, no unlisted
   files under `src/`.
3. `gemma4:31b-cloud`: one one-line text prompt through Ollama returned HTTP 402 "Add usage credits or subscribe"
   (`evals/results/cloud_model_check.txt`). Not available without payment or sign-up; not tried again, no arm.
4. Harness additions (all under `evals/`, tested in `tests/evals/test_harness_extras.py`), made BEFORE any test run:
   - `--failures-set real` for the 13 real failure photos (with the manifest's `also_acceptable` codes);
   - report fix: rows of a `--repeats` run no longer replace the one-shot row of the same item in headline numbers
     (before, `dedupe` keyed on the item id without the `#r<k>` suffix, so a later consistency run silently
     overwrote reported one-shot results);
   - the harness now calls `stepcheck.pipeline.startup()` before real runs, as the API server does at boot;
   - transcription-by-style table in the report; images that produced no transcription now count as all steps
     missing instead of being dropped from the transcription numbers;
   - `--images study` (only the style-study re-renders);
   - new scripts: `evals/harness/latency.py`, `hint_quality.py`, `reference.py` (blind reference reader),
     `summary.py` (writes `evals/results/summary.json`); `cluster_bootstrap_ratio_ci` in `metrics.py`.
5. 13:15-13:27 Idle-model latency (dev split only): one cold photo call with the model unloaded, then the warm phase
   (`evals/results/latency__idle.jsonl`). The power log shows the machine awake and nothing else using Ollama.
6. Blind reference reader: 40 test-split synthetic pages copied under random names, 4 fresh Claude subagents
   (10 pages each), answers scored by `evals/harness/reference.py`. While choosing this subset I found that in the
   test split's primary renders the handwriting style is confounded with the label (clean 18 correct / 4 wrong,
   messy 4/18, notebook 20/3, photo 3/20; dev is balanced). The first selection rule (5 correct + 5 wrong per
   style) could only fill 34 pages, so the rule was changed before any reader saw an image: 10 pages per style,
   the scarcer label taking min(5, available). The 18 real photos were NOT sent to Claude: their labels were
   written by Claude, so a Claude reader scored against them is not an independent check.
7. 13:28-13:39 Dev smokes (`evals/results/dev_smoke/`): llm_only_direct 5 (about 2 s/case), llm_only_cot 5
   (about 5 s/case), image_lines 3 (about 25 s/image), image_full 3 (about 12 s/image), hint_quality 3 cases.
   `llm_only_cot --think`: 5/5 dev cases hit the product's 90 s per-call timeout (`model_timeout`); with
   `STEPCHECK_LLM_TIMEOUT_S=300` the first dev case also timed out at 300 s (run stopped by hand after that
   row); one direct streaming call (`dev_smoke/think_probe.py`) produced about 3,000 thinking chunks in 400 s
   and no answer. At 9 minutes or more per case the full 240-case arm was not feasible.
8. 13:52 onward: test runs, one serial script, after the freeze check (`FREEZE_CHECK_before.txt`: 45/45 OK):
   verifier, segmentation, image_lines (90), image_full (90), llm_only_direct (240), llm_only_cot (240),
   failures (synthetic 11, real 13), image_lines on the 18 real photos, hint_quality (20), repeats x3 (verifier,
   llm_only_direct, image_lines; same 10 items), image_lines on the 30 style-study re-renders.
9. **Infrastructure: the laptop slept.** The macOS power log shows clamshell (lid-closed) sleep and dark-wake periods
   during image_full, llm_only_direct, llm_only_cot, the hint run, the repeats and overnight (22 Nov 14:41 UTC to
   23 Nov 05:04 UTC, with gaps). Runs paused and resumed by themselves; none crashed, nothing was re-run. One
   image_full page ended in `model_timeout` while the machine was in a lid-closed dark wake; it is reported as an
   abstention, not re-run. Wall-clock latencies are reported only from runs the power log shows fully awake
   (latency__idle, verifier, image_lines, failures, image_lines real, and the 23 Nov runs if awake); the summary
   leaves the others out (`summary.py --trusted-latency`).
10. 23 Nov, after a cut-off and the lead's request: the remaining runs were put in a second script before any
   test-case output was read: transcription suite on test (`--mode lines`, then `--mode full`) and the think
   variant on 15 cases with a 600 s per-call limit. At 05:27 UTC the transcription (lines) run started; the owner
   then paused everything for about 25 minutes (laptop overheating) and the lead killed all processes with 59 of 90
   transcription rows written. Nothing else of that script had started (no think rows, no `--mode full` rows).
   After the pause the transcription run was finished with `--resume` on the same file (the machine also slept
   10:28-10:38 local during it); `--mode full` was dropped (whole-image reading numbers already come from the
   `image_full` run). The size of the think run was chosen by the owner, not by me: `llm_only_cot --split test
   --think --limit 60` (first 60 items of the round-robin over categories, 4 per category; the verifier ran on all
   of them, so the McNemar pairing is automatic), with the product's own settings (90 s per call, no override).
   Timeouts are kept as abstention rows, never re-run.
11. Failure analysis (reading individual test cases) started on 23 Nov only after every verdict arm and the repeat
   and style-study runs were final. The transcription run then still running had a fixed configuration; the think
   run's size was set later by the owner, and nothing I read changed its settings (product defaults).
12. Bug in my own code, found while reading the hint results: `hint_quality.selection` called
   `round_robin_limit(errs, len(errs))`, which returns the list unchanged, so the first hint run used the first 20
   error cases in case-id order (9 arithmetic, 9 combine-like-terms, 2 expand), not the documented round-robin.
   Fixed (`--order`, test added); the as-run file `hints__test.jsonl` is kept and reported as what it is. A second
   run in the documented round-robin order was queued (it would add equation-solving cases, where an answer leak
   such as `x = ...` is most likely) but was stopped before it started when the lead paused model use, and was not
   run. The hint check therefore covers only arithmetic, combine-like-terms and expand cases.
13. Injected-fault scenarios (`failures --inject-faults`, fake model, no Ollama): 8/8 passed.
14. `summary.py` changed after the runs (post-processing only): transcription-suite and style-study records,
   `--trusted-latency`, 6-significant-digit values so small p-values survive, hint share record.

15. Before resuming after the pause, every result file was checked for a torn last line (all rows valid JSON, all
   files end in a newline) and the freeze manifest re-checked (45/45 OK).
16. Thinking-mode run (06:47-08:14 UTC, `llm_only_cot__test__think__limit60.jsonl`): 54/60 `model_timeout` at 90 s,
   6 answered, all 6 right. While scoring it I found that the 60 cases are all correct solutions: `--limit N` on the
   typed test split takes each category's cases in id order and the correct cases come first, so N <= 105 gives no
   case with a mistake. This also applies to the `--limit 10` repeat items. Reported as a limitation, not fixed and
   not re-run.
17. 08:14 UTC: model unloaded by the run script (`ollama stop gemma4:12b`; `/api/ps` then empty). Freeze check after
   the last run: `FREEZE_CHECK_after.txt`, 45/45 OK, no unlisted files. Then `make eval-report` (REPORT.md + figures),
   `uv run python -m evals.harness.summary --trusted-latency ...` (summary.json, 284 records), and
   `uv run pytest tests`: exit 0, 2478 passed, 1 skipped.

## Deviations from the brief, and why

- `gemma4:31b-cloud` arm: not run (HTTP 402, payment required).
- Thinking-mode baseline: not on all 240 cases; 60 cases at the owner's choice, product 90 s limit; the subset has no
  error cases (harness ordering), so its detection ability is unmeasured.
- Whole-image transcription suite (`--mode full`): not run; reading numbers for whole-image mode come from `image_full`.
- Blind Claude reader: synthetic pages only; the real photos were not sent (their labels were written by Claude).
- Hint check: 20 cases in case-id order (my selection bug), no equation-solving cases; the corrective round-robin
  run was not done.
- Latency: only from runs the power log shows fully awake; the laptop slept during several runs.
- `docs/experiments/**` and the builders' devlogs were not read at all, so EVALUATION.md does not describe the
  builders' tuning history.
