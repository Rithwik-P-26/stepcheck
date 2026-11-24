# Devlog: v2 independent evaluation (fresh held-out split `heldout2`)

Written by the v2 evaluating agent (Claude), which did not build StepCheck, did not build the photo fix and did not
tune anything. Times are UTC, 2026-11-23. Every v2 number traces to a file in `evals/results/v2/`.

## Before any test run

1. Read `docs/EVALUATION.md` (v1), `docs/devlog/experiments.md` (the v1 evaluator's devlog), `evals/results/REPORT.md`
   (skimmed), `SPEC.md`, `README.md`, `docs/ARCHITECTURE.md`, `evals/data/CASES_README.md`,
   `evals/data/heldout2/README.md`, `docs/submission/PLACEHOLDERS.md`, the harness `--help` output and the harness
   code that selects items (`cli.py`, `select.py`, `hint_quality.py`, parts of `suites.py`, `summary.py`).
   Did NOT read `docs/experiments/**` or any `docs/devlog/**` file other than `experiments.md` until every run was
   final. Noted (not opened): `evals/results/dev_v2/` holds the photo fixer's runs, including
   `image_lines__test__v2gate.jsonl` and `image_lines__test__v2sr-page.jsonl` on the **v1 test split**; so the v1 test
   split was used during the fix and is SEEN/TUNED-ON for v2.
2. 11:39 Pre-flight: Ollama 0.33.2 idle (`/api/ps` empty), `caffeinate -i -m` running (started by the lead), battery
   80% discharging, no other harness process.
3. 11:39 Freeze check before any run (`FREEZE_CHECK_before.txt`): 47/47 OK, no unlisted files under `src/`.
4. 11:39-11:42 Dev smokes on `heldout2` dev only (`evals/results/v2/dev_smoke/`): verifier 5 cases, hint_quality
   dry-run 2 cases (checks that the generator's leak reference rebuilds on heldout2: `ref_available` true), injected
   faults dry-run (8/8), live image_lines 3 pages (23-32 s/page), live llm_only_cot 3 cases (7-20 s/case), live
   hint_quality 1 case (LLM hint accepted at L1 and L2). Tooling works on `--data-dir evals/data/heldout2`; no
   harness change was needed, so no harness code was edited in v2.
5. Fixed rules chosen before any test output existed:
   - Demanding photo case (`{{V2: demanding_photo_case}}`): the lowest-id difficulty-3 test page whose primary render
     is in the `messy` style (v1's hardest style). Computed from the manifest only: `clt-0014__messy`.
   - `ari-0012` (v1's "ordinary case 1") exists in heldout2 only as a different, typed-only problem (same id, new
     content, no image), so `{{V2: ordinary1_photo_result}}` is "not in v2 data".
   - Repeat items: harness default `--limit 10` (stratified). Typed: exr-0020, clt-0013, rad-0020, ls1-0008,
     lpa-0016, ls2-0016, rat-0014, ari-0023, qfa-0014, lbs-0015 (6 with a mistake, 4 correct). Images:
     ari-0008__clean, exp-0015__notebook, lfr-0012__photo, lbs-0018__messy, fac-0014__notebook, ls1-0017__clean,
     rat-0013__messy, ineq-0018__photo, rad-0010__notebook, clt-0023__clean (5 / 5). The typed and image items are
     different cases (the selection runs on different pools).
   - Not run, by the brief: the thinking-mode arm, the cloud model, a separate transcription suite, the blind
     Claude reference reader.

## Runs (driver `evals/results/v2/run_all.sh`, log `run_all.log`, per-step logs in `logs/`)

6. 11:43 driver started (pid 46600). a verifier 11:43-11:44, b segmentation 11:44-11:45, c image_lines (product,
   90 fresh pages) 11:45:32-12:48:34. Power log (local time = UTC+4): fully awake from 11:33:13 to 12:49:15 UTC, so
   run c did not overlap a sleep; no other agent's jobs were running then (per the lead), so its latencies are
   idle-clean (one request at a time).
7. 12:16 battery at 59% and falling about 34%/hour; heads-up sent to the lead.
8. e1 failures (synthetic) 12:48:34-12:52:53; a clamshell (lid-closed) sleep 12:49:15-12:51:35 overlapped it, so its
   latencies are not reported (accuracy unaffected).
9. e2 failures (real, SEEN) session 1 started 12:52:58 and wrote **no row**. A clamshell sleep 12:53:26-13:00:33 began
   30 s into the first photo; the machine was then awake on battery 13:00:33-14:24:44 UTC (battery 41% -> 24%) and
   asleep (lid closed) from 14:24:44 until the charger was plugged in at 17:08 UTC. The session has no `finished`
   stamp and the driver log has no END line, so the process ended without its normal shutdown (not by me; I did not
   kill anything). I cannot tell from the logs whether the first photo hung for ~84 awake minutes (the per-item
   limit is 600 s) or the processes were stopped earlier; recorded as an open infrastructure observation, not as a
   product finding. The lead restarted the same driver at 17:24 UTC on AC power; it skipped a, b, c, e1 (stamps) and
   resumed e2 with `--resume` (no rows to skip). From here on three CPU-light, non-model jobs of other agents ran in
   parallel (per the lead), so latencies of the remaining suites are "under light parallel load", not idle-clean.
10. Remaining steps, all exit 0 (from `run_all.log`): e2 17:24-17:30, e3 (fake model) 17:30-17:31, d image_full
    17:31-17:55, f1 llm_only_direct 17:55-18:06, f2 llm_only_cot 18:06-18:47, g hints 18:47-18:52, h1-h3 repeats
    18:52-19:10, i image_lines real 19:10-19:18; then `ollama stop gemma4:12b` (`/api/ps` empty). Power log: no sleep
    after 17:09 UTC. Step times include up to 60 s of watchdog polling.
11. Model time (driver wall-clock of model-using steps): c 63 min, e1 4, e2 6 (+ the aborted session 1, unknown),
    d 24, f1 11, f2 41, g 5, h2 1, h3 16, i 8 = about 179 min, plus about 3 min of dev smokes.
12. 19:2x Freeze check after (`FREEZE_CHECK_after.txt`): 47/47 OK, no unlisted files.
13. Report and summary. First built with `--data-dir evals/data/heldout2`; then noticed that `summary.py` takes the
    real-photo source clusters from `--data-dir` (`real/labels.jsonl`), so the real-photo CIs were bootstrapped over
    18 "clusters" instead of the 8 source photos. Rebuilt both with the default data folder (the synthetic rows do
    not use it); no code changed. `REPORT.md` (`evals/results/v2/REPORT.md`) prints real-photo CIs as a plain
    bootstrap; use `summary.json` (cluster) for those. Other harness cosmetics, not fixed: the report's provenance
    line calls `real` "the owner's own photos"; its R2 case table picks typed cases.
14. `uv run pytest tests`: exit 0. My first run piped through `tail -4`, which cut off the count line, so I ran it a
    second time to get the counts (see item 17).
15. After all result files were final: failure analysis of the fresh product run (`docs/EVALUATION.md` A3.6), the
    hint texts read by hand (40 hints, none gives the answer away), the reference-reader pairing (other agent's
    `evals/results/v2_reference/`, not edited), and only then `docs/devlog/photo-fix.md`, `robustness-fixes.md` and
    `eval-hygiene.md` for the v1 -> v2 change list and the tuned-on table.
16. Product findings (not fixed): an unchecked non-final step can hide a mistake behind `verified_correct`
    (`ari-0023__photo`); split fractions and phantom lines still cause 3 of the 6 wrong verdicts on fresh pages;
    confident misreads pass the gate; whole page beats per-line on fresh pages too (p = 0.017).

## Deviations from the brief

- e2 (real failures) ran in two sessions: the first ended without rows during the battery/lid pause (item 9); the
  lead restarted the driver; the second session ran all 13 photos. Not a re-run for a better number (no rows existed).
- Latency: only the product run (c) and the no-model runs (a, b) are idle-clean; the rest are labelled "light
  parallel load" (other agents' CPU jobs) or not reported (e1 overlapped a lid-closed sleep).
- pytest was run twice (item 14), only to read the count line.
- Not run, per the brief: think arm, cloud model, separate transcription suite, Claude reader (done by another agent),
  style-study renders through the model, idle `latency.py`.
17. pytest counts: both runs of `uv run pytest tests -q` exited 0 (no failure, no error); `pyproject.toml` already
    sets `addopts = "-q"`, so my extra `-q` (= `-qq`) suppressed the "N passed" line both times. Collection:
    `uv run pytest tests --co` -> 2646 tests collected. Skip count not recorded (v1: 1 skipped, live-model tests).

## Post-run note (lead): v2.1 patch

After all runs and both freeze checks (47/47 OK on evals/results/CODE_FREEZE_v2.txt) the owner asked for a patch for the one missed mistake (`ari-0023__photo`). `src/stepcheck/gate.py` and `src/stepcheck/pipeline.py` were changed (a photo page with any unchecked step is not `verified_correct`); evals/results/CODE_FREEZE_v2_1.txt holds the new hashes. Nothing in this folder was re-run: the effect was computed by replaying stored per-step statuses (docs/EVALUATION.md Part A, A7b). All measured numbers in this folder are for the v2 code.
