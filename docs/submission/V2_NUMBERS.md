# V2 numbers for the Devpost placeholders (all filled)

Written by the v2 evaluator after every v2 run was final. One row per marker in `PLACEHOLDERS.md`. Labels:
**FRESH** = `evals/data/heldout2` test split, generated after the code freeze, never tuned on, **synthetic** pages
(generated problems, handwriting rendered from fonts; not a student's real photo). **SEEN** = data the v2 photo fix
was tuned on (v1 dev/test splits, 18 real photos, 13 real failure photos). CIs: 95% percentile bootstrap (2,000
resamples, seed 0); real photos: cluster bootstrap over the 8 source photos. All paths are under `evals/results/v2/`
unless stated. Full context: `docs/EVALUATION.md` Part A. The product is still the per-line photo path (code frozen).

| Marker | Value to fill | CI | Source | Label |
|---|---|---|---|---|
| `fixes_made` | `:` read as division when the line means it (v1 issue 1); an unchecked last line or an approximate step no longer gives "correct" (issue 2); binder-hole blobs dropped by the segmenter (issue 3); more stacked-fraction layouts kept on one line (issue 4); a page-level scope check refuses systems, notes and scribbles (issue 5); a misread gate turns a possible misreading into "I may have misread this line" instead of an accusation, with one whole-page re-read before any photo accusation | — | `docs/devlog/photo-fix.md`, `docs/devlog/robustness-fixes.md` | text |
| `fixes_made_files` | `src/stepcheck/gate.py` (new), `src/stepcheck/pipeline.py`, `src/stepcheck/mathcore/parse.py`, `src/stepcheck/mathcore/scope.py` (new), `src/stepcheck/vision/segment.py`, `src/stepcheck/transcribe/confidence.py`, `src/stepcheck/transcribe/transcribe.py` | — | same devlogs | text |
| `photo_latency_p50` | not re-measured with the idle latency script; harness timing of the product run on 90 fresh pages (machine idle and awake, hint off): p50 37.5 s, p95 76.1 s (48 pages with the whole-page re-read: 48.2 / 87.5 s; 42 without: 30.6 / 47.3 s). Add about 6 s for a hint on pages with a mistake (v1 measurement) | — | `image_lines__test__heldout2.jsonl` | FRESH |
| `photo_synth_steps_read_exactly` | 337/387 (87.1%) | 83.7-90.2 | `image_lines__test__heldout2.jsonl`; summary `transcription_normalized_exact`, style=all | FRESH |
| `product_vs_perfect_reader` | on the same 40 fresh pages: product 26/40 vs Claude reads + sympy 40/40, McNemar p = 0.0001 (0 vs 14 discordant); Claude read 166/166 lines exactly; benchmark only, Claude is not part of StepCheck | — | `evals/results/v2_reference/reference_reader__test__heldout2.jsonl` paired with `image_lines__test__heldout2.jsonl` by key (`mapping.json`) | FRESH |
| `lines_vs_full_decision` | for the lead to write. Evidence: the product kept per-line crops (they give each step its own box on the photo); on fresh pages the whole-page read is still more accurate (next row) | — | — | text |
| `lines_vs_full_comparison` | per-line 67/90 (74.4%) vs whole page 79/90 (87.8%), McNemar p = 0.017 (5 vs 17 discordant) | 64.4-83.3 / 81.1-94.4 | `image_lines__test__heldout2.jsonl`, `image_full__test__heldout2.jsonl` | FRESH |
| `photo_synth_false_alarms` | 3/44 (6.8%) | 0.0-15.7 | `image_lines__test__heldout2.jsonl`, `false_alarm_rate` | FRESH |
| `photo_synth_case_accuracy` | 67/90 (74.4%) | 64.4-83.3 | same, `verdict_accuracy` | FRESH |
| `photo_real_false_alarms` | 0/15 (0.0%), AI-labelled, unverified | cluster 0.0-0.0 | `image_lines__real.jsonl` | SEEN |
| `photo_real_case_accuracy` | 2/18 (11.1%) | cluster 0.0-27.3 | same | SEEN |
| `photo_real_abstain` | 16/18 (88.9%) | cluster 72.7-100 | same, `abstain_rate` | SEEN |
| `photo_real_steps_read_exactly` | 13/85 (15.3%) | 8.2-22.4 | same, `transcription_normalized_exact` | SEEN |
| `own_photos_result` | the owner has no own-handwriting photos; no run. Drop this marker and its row | — | — | — |
| `ordinary1_photo_result` | not in v2 data (`ari-0012` in `heldout2` is a different, typed-only problem) | — | `evals/data/heldout2/cases.jsonl` | — |
| `photo_repeat_consistency` | 10/10 pages gave the same verdict and step on all 3 runs (5 pages with a mistake, 5 correct); 18 of the 30 runs were right (one correct page was a false alarm all 3 times) | — | `image_lines__test__heldout2__limit10__x3.jsonl` | FRESH |
| `demanding_photo_case` | `clt-0014__messy`: combine like terms with two variables, difficulty 3, messy synthetic handwriting. Rule fixed before any run: the lowest-id difficulty-3 test page whose primary render is in the messy style (v1's hardest style) | — | `evals/data/heldout2/images/clt-0014__messy.jpg` | FRESH |
| `demanding_photo_case_expected` | correct solution (no mistake) | — | `evals/data/heldout2/cases.jsonl` | FRESH |
| `demanding_photo_case_actual` | `verified_correct`, all 3 lines read correctly (true negative) | — | `image_lines__test__heldout2.jsonl`, key `clt-0014__messy` | FRESH |
| `demanding_photo_case_evidence` | `evals/results/v2/image_lines__test__heldout2.jsonl`, item `clt-0014__messy`; no screenshot taken | — | — | — |
| `real_out_of_scope_safe_refusals` | 13/13 refused safely (no verdict), 9/13 with the exact expected code (v1: 10/13 safe, 3 confident wrong verdicts) | — | `failures__real-failures.jsonl` | SEEN |
| `one_sentence_v2_result` | suggestion: "On 90 fresh synthetic pages, StepCheck flagged 3 of 44 correct pages as wrong and gave no verdict on 17 of 90; on real photos it now says 'I may have misread this' instead of accusing." | — | rows above | FRESH + SEEN |

Notes for the lead:

- v1 and v2 photo numbers are on different splits (v1: old test split; v2: `heldout2`); say "on a fresh split"
  wherever they appear side by side. Whole-case accuracy did not improve (73.3% v1 vs 74.4% v2); false alarms went
  down (15.6% -> 6.8%, overlapping CIs) and abstentions went up (6.7% -> 18.9%).
- Messy synthetic handwriting is the weak spot: 10 of 23 messy pages got no verdict.
