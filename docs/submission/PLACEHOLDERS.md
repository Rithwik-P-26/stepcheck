# Placeholders to fill

**Status (2026-11-23): every V2 marker (double curly braces around `V2: name`) is filled.** A search for the marker
in `docs/submission/` finds only the evaluator's `V2_NUMBERS.md` title line. Marker names below are written without
the braces so that the search stays clean. The values come from
`docs/submission/V2_NUMBERS.md` (written by the independent v2 evaluator, one row per marker, with CI, source file and
FRESH / SEEN label), cross-checked against `docs/EVALUATION.md` Part A, `evals/results/v2/summary.json` and
`evals/results/v2_reference/REFERENCE_V2.md`. Text markers were written from the rules in the table below:
`fixes_made` / `fixes_made_files` from `docs/devlog/photo-fix.md` and `docs/devlog/robustness-fixes.md`;
`lines_vs_full_decision` from the photo-fix devlog (per-line crops kept for the box on the photo, whole-page reading
only as a second opinion before an accusation, the whole-page-everywhere hybrid simulated and dropped) together with
the fresh comparison, which still favours the whole page; `demanding_photo_case*` from the rule fixed before any v2
run (lowest-id difficulty-3 test page in the messy style: `clt-0014__messy`, result reported as it came out).
`ordinary1_photo_result` is "not re-run" (`ari-0012` in the fresh split is a different problem).

Beyond the markers, the text around them was brought in line with v2: the typed-path, hint and blind-reader numbers
in `ANSWERS.md` and the video slide now quote the fresh split (`evals/results/v2/summary.json`) with the v1 value
named as v1; references to `docs/EVALUATION.md` say Part A (v2) or Part B (v1); the three bugs the fresh run found
are in `ANSWERS.md` Q5. The remaining `[OWNER: ...]` markers are listed with file and line in `OWNER_TODO.md`.

The rest of this file is the original instruction, kept for the record.

Two kinds of placeholder are used in `docs/submission/`:

- `V2: name`: a photo-path number or fact that the v2 re-test replaces. Filled by the lead, mechanically, from
  the v2 results. The v1 value next to each marker in the text stays as the "before" number.
- `[OWNER: ...]`: something only the owner can truthfully write. Never filled by an AI.

Before submitting, both searches must return nothing: the V2 marker search (done) and
`grep -rn "\[OWNER" docs/submission` (except inside this file and the instructions at the top of `ANSWERS.md`).

## How to read the "fill from" column

v1 numbers come from `evals/results/summary.json` records, identified by `suite` / `config` / `split` / `subset` /
`metric`, and written as `num/n` (or `value` for p-values and seconds). The v2 file names and split name were not
known when this was written. The column gives the **v1 record**; the lead fills the marker from the **same suite and
metric in the v2 run** (expected: same harness, a new split or result-file suffix for the fresh data). If v2 changes
the product's default photo mode (per-line vs whole page), fill the "product" markers from whichever suite is the
product in v2, and say so in the text.

Format to use when filling: `num/n (pct%, CI lo-hi)` like the v1 text, plus "(v2, <data description>)" the first
time v2 data appears in each answer.

## `V2` markers

| Marker | Metric | Appears in | v1 value already in the text | Fill from (v1 record → same in v2) |
|---|---|---|---|---|
| `V2: fixes_made` | text: one-line list of the v1 problems fixed in v2 and how | ANSWERS Q2 table, Q3 A3 "What v1 found", Q5 "Unknown can hide a mistake" | the five v1 causes, `docs/EVALUATION.md` section 7 items 1-5 | the lead's v2 change log / devlogs of the fixing agents; one short clause per fix, matched to the v1 items |
| `V2: fixes_made_files` | text: where the v2 fixes live | ANSWERS Q2 table | — | file paths of the v2 changes |
| `V2: photo_latency_p50` | photo end-to-end latency, median (and p95) on an idle machine | ANSWERS Q3 A1; VIDEO_SCRIPT 0:25 label | 25.1 s p50, 37.8 s p95 (n=10, dev) | `latency_idle` / `photo` / `dev` / `latency_p50_s`, `latency_p95_s`. If v2 did not re-time, replace the marker with "unchanged (not re-timed)" only if the photo path's model calls did not change; otherwise "not re-measured" |
| `V2: photo_synth_steps_read_exactly` | lines read exactly, product, synthetic test | ANSWERS Q3 A1 | 338/379 (89.2%) | `image_lines` / `gemma4:12b` / `test` / subset `style=all` / `transcription_normalized_exact` |
| `V2: product_vs_perfect_reader` | product vs blind Claude reader + sympy, same pages | ANSWERS Q3 A1 | 30/40 vs 40/40, McNemar p = 0.002 | `image_lines` subset `reference subset (40 test pages)` / `verdict_accuracy`, and `mcnemar_p__verdict_accuracy` vs `reference_reader:claude-opus-subagent`. If v2 did not re-run on these 40 pages, write "not re-run in v2" |
| `V2: lines_vs_full_decision` | text: what was decided about per-line vs whole-page reading after v1 | ANSWERS Q3 A2 (2) | v1 result: whole page 79/90 vs per-line 66/90, p = 0.015 | the lead's decision (kept per-line with fixes / switched / hybrid) and its reason |
| `V2: lines_vs_full_comparison` | paired comparison per-line vs whole page | ANSWERS Q3 A2 (2) | 66/90 vs 79/90, p = 0.015 | `image_lines` and `image_full` / `test` / `verdict_accuracy`; `image_lines [gemma4:12b] vs image_full [gemma4:12b]` / `mcnemar_p__verdict_accuracy` |
| `V2: photo_synth_false_alarms` | correct pages flagged as wrong, product, synthetic test | ANSWERS Q3 A3 table | 7/45 (15.6%, CI 5.7-26.3) | `image_lines` / `test` / `false_alarm_rate` |
| `V2: photo_synth_case_accuracy` | whole-case right, product, synthetic test | ANSWERS Q3 A3 table | 66/90 (73.3%, CI 64.4-82.2) | `image_lines` / `test` / `verdict_accuracy` |
| `V2: photo_real_false_alarms` | correct real photos flagged as wrong | ANSWERS Q3 A3 table; VIDEO_SCRIPT 2:38 label | 8/15 (53.3%, cluster CI 33.3-84.6) | `image_lines` / `real` / `false_alarm_rate`. Add "labels checked by the owner" or "AI-labelled, unverified" per REVIEW.md |
| `V2: photo_real_case_accuracy` | whole-case right, real photos | ANSWERS Q3 A3 table | 1/18 | `image_lines` / `real` / `verdict_accuracy` |
| `V2: photo_real_abstain` | no verdict, real photos | ANSWERS Q3 A3 table | 9/18 | `image_lines` / `real` / `abstain_rate` |
| `V2: photo_real_steps_read_exactly` | lines read exactly, real photos | ANSWERS Q3 A3 "When you can rely on it" | 12/85 (14.1%) | `image_lines` / `real` / subset `style=all` / `transcription_normalized_exact` |
| `V2: ordinary1_photo_result` | `ari-0012` photo verdict | ANSWERS Q4 R2 table | v1 "correct" (true negative) | per-item row for `ari-0012` in the v2 product photo result file, if `ari-0012` is in the v2 data; else "not in v2 data" |
| `V2: photo_repeat_consistency` | same verdict on 3 repeats, photo | ANSWERS Q4 R2 table | 10/10 identical | `image_lines` / `test` / `repeat_identical_answer`. Prefer a v2 repeat set that includes cases with a mistake (v1's 10 were all correct solutions) |
| `V2: demanding_photo_case` | input of the demanding photo case | ANSWERS Q4 R2 table | none | pick by a fixed rule, not by outcome (for example: the lowest-id difficulty-3 synthetic page in the hardest style); state the rule |
| `V2: demanding_photo_case_expected` | what should happen | ANSWERS Q4 R2 table | none | the label (correct, or first error at step k) |
| `V2: demanding_photo_case_actual` | what happened | ANSWERS Q4 R2 table | none | the per-item result row |
| `V2: demanding_photo_case_evidence` | evidence pointer | ANSWERS Q4 R2 table | none | result file + item id, and a screenshot path if taken |
| `V2: real_out_of_scope_safe_refusals` | real out-of-scope photos refused safely | ANSWERS Q5 "Where it still fails" | 10/13 safe, 3/13 confident wrong verdict | `failures` / set `real` / `failure_safe_refusal` (and `failure_exact_code`) |
| `V2: one_sentence_v2_result` | one spoken sentence with the headline v2 photo result | VIDEO_SCRIPT 2:38-2:55 | none | write after filling the rows above, e.g. the v2 false-alarm rate on fresh synthetic pages and on the real photos, with n |

v1 photo numbers that appear in the text **without** a marker, on purpose (they are history, not current claims):
the dev-split trap-line counts (3 of 7 vs 0 of 4, `docs/devlog/transcription.md`), the v1 cause list, the v1
per-style notes, the live sample-photo run in `docs/devlog/pipeline.md`.

## `[OWNER: ...]` placeholders

| File | Section | What to write |
|---|---|---|
| ANSWERS.md | Q1 "The situation" | your own or a classmate's real experience of the need, or a source you have read (V1 evidence) |
| ANSWERS.md | Q1 comparison table | one solver app you have used, with a link to its own page; or delete the row |
| ANSWERS.md | Q2 | confirm the project is new; what (if anything) existed before Nov 21 |
| ANSWERS.md | Q2 | the design kit's licence, once checked |
| ANSWERS.md | Q2 "Who did what" | what you personally decided, wrote or reviewed |
| ANSWERS.md | Q3 A3 | REVIEW.md status sentence after ticking |
| ANSWERS.md | Q3 "The human check" | the A4 summary from `A4_HUMAN_REVIEW.md` |
| ANSWERS.md | Q4 Access | DONE: the GitHub URL is filled in (repo still private; make it public before submitting) |
| ANSWERS.md | Q5 "What is next" | keep only plans you actually intend |
| VIDEO_SCRIPT.md | 3:15-3:35 | the one specific thing you checked and what you decided |
| VIDEO_SCRIPT.md | 3:35 | DONE: GitHub URL label filled in |
| AI_DISCLOSURE.md | (b) | exact Claude model name(s) from your session |
| AI_DISCLOSURE.md | (b) "Checked by the owner" | what you actually reviewed |
| AI_DISCLOSURE.md | (b) "Submission text" | that you reviewed and edited these drafts |
| A4_HUMAN_REVIEW.md | all tables + summary | your real review |
