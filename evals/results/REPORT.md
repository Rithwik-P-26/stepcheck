# StepCheck evaluation report

> **Data provenance.** The eval cases are **synthetic** (generated problems with injected, labelled mistakes). Image results use **synthetic rendered handwriting** (present in this report) unless the split is `real` (the owner's own photos). Synthetic results overstate real-world accuracy.

Version stamp: generated 2026-11-23T08:15:03+00:00; harness `0d945e2a9f46`; data sha256[:12] `cases.jsonl`=b867742c7ac5, `images_manifest.jsonl`=3fcd72452bcc, `failures_manifest.jsonl`=818d84440dd8, `real/labels.jsonl`=e672eed9d746, `real/failures_manifest.jsonl`=d534c07c7ab7; bootstrap seed 0, 2000 resamples.

Result files: failures__failures.jsonl, failures__real-failures.jsonl, failures_injected__failures.jsonl, hints__test.jsonl, image_full__test.jsonl, image_lines__real.jsonl, image_lines__test.jsonl, image_lines__test__study.jsonl, image_lines__test__x3.jsonl, latency__idle.jsonl, llm_only_cot__test.jsonl, llm_only_cot__test__think__limit60.jsonl, llm_only_direct__test.jsonl, llm_only_direct__test__x3.jsonl, reference_reader__test.jsonl, segmentation__test.jsonl, transcription__test__lines.jsonl, verifier__test.jsonl, verifier__test__x3.jsonl

## 1. Headline results (first wrong step)

All numbers are percentages with 95% bootstrap CIs in brackets; n is the number of cases. `test` is the held-out split (nobody tuned on it); `dev` was used for development. Definitions are in section 10.

| Suite [config] | Split | n (err/ok) | Verdict acc | First-error acc | Precision | Recall | False alarm (lower is better) | Abstain | Unknown steps | p50 s | p95 s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| verifier [sympy] | test | 240 (135/105) | 100.0 [100.0–100.0] | 100.0 [100.0–100.0] | 100.0 [100.0–100.0] | 100.0 [100.0–100.0] | 0.0 [0.0–0.0] | 0.0 [0.0–0.0] | 0.0 | 0.004 | 0.013 |
| llm_only_direct [gemma4:12b] | test | 240 (135/105) | 66.2 [60.4–72.1] | 43.7 [35.5–52.1] | 93.7 [87.9–98.6] | 54.8 [46.5–62.8] | 4.8 [1.0–9.1] | 1.2 [0.0–2.5] | – | 3.9 | 4.3 |
| llm_only_cot [gemma4:12b] | test | 240 (135/105) | 77.1 [71.2–82.1] | 60.0 [51.4–68.2] | 98.9 [96.2–100.0] | 63.7 [55.0–71.8] | 1.0 [0.0–3.0] | 0.0 [0.0–0.0] | – | 11.2 | 22.2 |
| llm_only_cot [gemma4:12b +think] | test | 60 (0/60) | 10.0 [3.3–18.3] | – | – | – | 0.0 [0.0–0.0] | 90.0 [81.7–96.7] | – | 90.0 | 90.0 |
| image_lines [gemma4:12b] | test | 90 (45/45) | 73.3 [64.4–82.2] | 66.7 [52.3–80.4] | 85.1 [74.4–94.4] | 88.9 [78.6–97.6] | 15.6 [5.7–26.3] | 6.7 [2.2–12.2] | 12.7 | 27.9 | 44.4 |
| image_full [gemma4:12b] | test | 90 (45/45) | 87.8 [81.1–93.3] | 84.4 [73.2–94.0] | 93.3 [85.0–100.0] | 93.3 [84.6–100.0] | 6.7 [0.0–14.9] | 3.3 [0.0–7.8] | 4.5 | 15.7 | 33.5 |
| image_lines [gemma4:12b] | real | 18 (3/15) | 5.6 [0.0–16.7] | 33.3 [0.0–100.0] | 11.1 [0.0–37.5] | 33.3 [0.0–100.0] | 53.3 [27.3–78.6] | 50.0 [27.8–72.2] | 58.5 | 24.9 | 43.0 |

Suites: `verifier` = StepCheck verifier on typed steps (sympy, no vision, no LLM); `llm_only_direct` = LLM-only judge, direct answer (baseline, no symbolic check); `llm_only_cot` = LLM-only judge, brief reasoning first (baseline, no symbolic check); `image_lines` = Full image pipeline, per-line crops; `image_full` = Full image pipeline, whole image in one call.

![Accuracy by suite, test split](figures/fig_accuracy_test.png)

Data: [`fig_accuracy_test.csv`](figures/fig_accuracy_test.csv)

## 2. Paired comparisons (same cases, exact McNemar test)

Each row compares two configurations on the cases both ran (matched by case key), using per-case verdict correctness. b = only A right, c = only B right. A small p means the difference is unlikely to be chance on these cases; it says nothing about other data.

| A | B | Split | Paired n | A verdict acc | B verdict acc | b (A only) | c (B only) | p (exact McNemar) |
|---|---|---|---|---|---|---|---|---|
| verifier [sympy] | llm_only_direct [gemma4:12b] | test | 240 | 100.0 | 66.2 | 81 | 0 | 8.27e-25 |
| verifier [sympy] | llm_only_cot [gemma4:12b] | test | 240 | 100.0 | 77.1 | 55 | 0 | 5.55e-17 |
| verifier [sympy] | llm_only_cot [gemma4:12b +think] | test | 60 | 100.0 | 10.0 | 54 | 0 | 1.11e-16 |
| image_lines [gemma4:12b] | image_full [gemma4:12b] | test | 90 | 73.3 | 87.8 | 6 | 19 | 0.0146 |
| llm_only_cot [gemma4:12b] | llm_only_cot [gemma4:12b +think] | test | 60 | 98.3 | 10.0 | 53 | 0 | 2.22e-16 |

## 3. Model comparison (rubric A1)

| Suite | Model | Split | n | Verdict acc | False alarm | Abstain | p50 s | p95 s |
|---|---|---|---|---|---|---|---|---|
| llm_only_cot | gemma4:12b | test | 240 | 77.1 [71.2–82.1] | 1.0 [0.0–3.0] | 0.0 [0.0–0.0] | 11.2 | 22.2 |
| llm_only_cot | gemma4:12b +think | test | 60 | 10.0 [3.3–18.3] | 0.0 [0.0–0.0] | 90.0 [81.7–96.7] | 90.0 | 90.0 |

![Model comparison](figures/fig_models.png)

All candidate models are free and run locally (cost $0 per case); size and licence are listed in docs/EVALUATION.md by the experiments run.

## 4. Breakdowns (test split)

### Verdict accuracy by problem category (all cases)

| category | verifier [sympy] | llm_only_direct [gemma4:12b] | llm_only_cot [gemma4:12b] | llm_only_cot [gemma4:12b +think] | image_lines [gemma4:12b] | image_full [gemma4:12b] |
|---|---|---|---|---|---|---|
| arithmetic | 100.0 (n=16) | 56.2 (n=16) | 87.5 (n=16) | 0.0 (n=4) | 33.3 (n=6) | 83.3 (n=6) |
| combine_like_terms | 100.0 (n=16) | 62.5 (n=16) | 75.0 (n=16) | 50.0 (n=4) | 83.3 (n=6) | 100.0 (n=6) |
| expand | 100.0 (n=16) | 50.0 (n=16) | 68.8 (n=16) | 25.0 (n=4) | 83.3 (n=6) | 100.0 (n=6) |
| exponent_rules | 100.0 (n=16) | 87.5 (n=16) | 93.8 (n=16) | 0.0 (n=4) | 66.7 (n=6) | 66.7 (n=6) |
| factoring | 100.0 (n=16) | 75.0 (n=16) | 87.5 (n=16) | 0.0 (n=4) | 83.3 (n=6) | 100.0 (n=6) |
| linear_both_sides | 100.0 (n=16) | 62.5 (n=16) | 56.2 (n=16) | 0.0 (n=4) | 66.7 (n=6) | 83.3 (n=6) |
| linear_fractions | 100.0 (n=16) | 56.2 (n=16) | 56.2 (n=16) | 0.0 (n=4) | 66.7 (n=6) | 100.0 (n=6) |
| linear_inequality | 100.0 (n=16) | 50.0 (n=16) | 68.8 (n=16) | 25.0 (n=4) | 100.0 (n=6) | 100.0 (n=6) |
| linear_one_step | 100.0 (n=16) | 62.5 (n=16) | 75.0 (n=16) | 25.0 (n=4) | 50.0 (n=6) | 100.0 (n=6) |
| linear_parentheses | 100.0 (n=16) | 68.8 (n=16) | 81.2 (n=16) | 0.0 (n=4) | 83.3 (n=6) | 100.0 (n=6) |
| linear_two_step | 100.0 (n=16) | 56.2 (n=16) | 68.8 (n=16) | 0.0 (n=4) | 66.7 (n=6) | 100.0 (n=6) |
| quadratic_factoring | 100.0 (n=16) | 81.2 (n=16) | 93.8 (n=16) | 25.0 (n=4) | 100.0 (n=6) | 100.0 (n=6) |
| quadratic_formula | 100.0 (n=16) | 56.2 (n=16) | 68.8 (n=16) | 0.0 (n=4) | 83.3 (n=6) | 66.7 (n=6) |
| radicals | 100.0 (n=16) | 81.2 (n=16) | 87.5 (n=16) | 0.0 (n=4) | 66.7 (n=6) | 16.7 (n=6) |
| rational_expressions | 100.0 (n=16) | 87.5 (n=16) | 87.5 (n=16) | 0.0 (n=4) | 66.7 (n=6) | 100.0 (n=6) |

![Verdict accuracy by problem category (all cases)](figures/fig_category_test.png)

### First-error accuracy by ground-truth error type (error cases)

| error_type | verifier [sympy] | llm_only_direct [gemma4:12b] | llm_only_cot [gemma4:12b] | llm_only_cot [gemma4:12b +think] | image_lines [gemma4:12b] | image_full [gemma4:12b] |
|---|---|---|---|---|---|---|
| arithmetic_error | 100.0 (n=11) | 18.2 (n=11) | 72.7 (n=11) | – | 50.0 (n=4) | 75.0 (n=4) |
| combine_like_terms | 100.0 (n=13) | 69.2 (n=13) | 84.6 (n=13) | – | 33.3 (n=3) | 33.3 (n=3) |
| distribution_error | 100.0 (n=15) | 53.3 (n=15) | 60.0 (n=15) | – | 100.0 (n=5) | 100.0 (n=5) |
| dropped_term | 100.0 (n=9) | 44.4 (n=9) | 33.3 (n=9) | – | 66.7 (n=3) | 100.0 (n=3) |
| exponent_rule | 100.0 (n=12) | 66.7 (n=12) | 91.7 (n=12) | – | 50.0 (n=4) | 75.0 (n=4) |
| factoring_error | 100.0 (n=14) | 57.1 (n=14) | 71.4 (n=14) | – | 100.0 (n=4) | 100.0 (n=4) |
| fraction_error | 100.0 (n=16) | 43.8 (n=16) | 62.5 (n=16) | – | 75.0 (n=4) | 100.0 (n=4) |
| inequality_direction | 100.0 (n=8) | 12.5 (n=8) | 50.0 (n=8) | – | 100.0 (n=3) | 100.0 (n=3) |
| one_side_only | 100.0 (n=11) | 9.1 (n=11) | 18.2 (n=11) | – | 20.0 (n=5) | 80.0 (n=5) |
| root_error | 100.0 (n=12) | 66.7 (n=12) | 83.3 (n=12) | – | 60.0 (n=5) | 80.0 (n=5) |
| sign_error | 100.0 (n=14) | 21.4 (n=14) | 21.4 (n=14) | – | 80.0 (n=5) | 80.0 (n=5) |

![First-error accuracy by ground-truth error type (error cases)](figures/fig_error_type_test.png)

### Verdict accuracy by difficulty (all cases)

| difficulty | verifier [sympy] | llm_only_direct [gemma4:12b] | llm_only_cot [gemma4:12b] | llm_only_cot [gemma4:12b +think] | image_lines [gemma4:12b] | image_full [gemma4:12b] |
|---|---|---|---|---|---|---|
| difficulty 1 | 100.0 (n=70) | 71.4 (n=70) | 87.1 (n=70) | 21.1 (n=19) | 66.7 (n=30) | 90.0 (n=30) |
| difficulty 2 | 100.0 (n=83) | 61.4 (n=83) | 67.5 (n=83) | 6.7 (n=15) | 75.8 (n=33) | 90.9 (n=33) |
| difficulty 3 | 100.0 (n=87) | 66.7 (n=87) | 78.2 (n=87) | 3.8 (n=26) | 77.8 (n=27) | 81.5 (n=27) |

### Verdict accuracy by handwriting style (image suites)

Includes the style-study re-renders (the same cases drawn in every style), which the headline table excludes so that each case counts once.

| style | image_full [gemma4:12b] | image_lines [gemma4:12b] |
|---|---|---|
| clean | 90.9 (n=22) | 90.0 (n=30) |
| messy | 72.7 (n=22) | 60.0 (n=30) |
| notebook | 95.7 (n=23) | 80.6 (n=31) |
| photo | 91.3 (n=23) | 69.0 (n=29) |

### Mistake-type naming (diagnosis)

Among cases where the first wrong step was located exactly: how often the named error type equals the ground-truth `error_type`.

| Suite [config] | Exact hits with a diagnosis | Type matches | Type accuracy |
|---|---|---|---|
| verifier [sympy] | 135 | 88 | 65.2 [57.0–72.6] |
| image_lines [gemma4:12b] | 30 | 12 | 40.0 [23.3–56.7] |
| image_full [gemma4:12b] | 38 | 22 | 57.9 [42.1–73.7] |

## 5. Latency

Wall-clock per case measured by the harness, serial runs on one local machine (Apple M5, 24 GB, one model request at a time). The verifier column excludes any LLM.

![Latency](figures/fig_latency_test.png)

## 6. Why the system abstained

Error codes on abstentions (status `cannot_verify` / `unreadable`, a raised error, a timeout, or an unusable model answer). `harness_timeout` / `harness_exception` are failures of the code under test observed by the harness.

| Suite [config] | Split | Abstentions | Codes |
|---|---|---|---|
| llm_only_direct [gemma4:12b] | test | 3 | model_bad_output: 3 |
| llm_only_cot [gemma4:12b +think] | test | 54 | model_timeout: 54 |
| image_lines [gemma4:12b] | test | 6 | unsupported_problem_type: 4, parse_failed: 2 |
| image_full [gemma4:12b] | test | 3 | unsupported_problem_type: 1, model_timeout: 1, parse_failed: 1 |
| image_lines [gemma4:12b] | real | 9 | unsupported_problem_type: 4, parse_failed: 3, too_few_steps: 1, no_math_found: 1 |

## 7. Repeat consistency (same input, run again)

| Suite | Config | Cases repeated | Identical answer every time | Consistency |
|---|---|---|---|---|
| image_lines | gemma4:12b | 10 | 10 | 100.0 |
| llm_only_direct | gemma4:12b | 10 | 10 | 100.0 |
| verifier | sympy | 10 | 10 | 100.0 |

## 8. Case table for the demo (rubric R2)

Selected by a fixed rule, NOT by outcome: the two lowest case ids with difficulty 1 (ordinary) and the lowest id with difficulty 3 (demanding) on the test split. Section 7 covers the repeat.

| Case | Kind | Category | Suite [config] | Expected | Actual | Outcome |
|---|---|---|---|---|---|---|
| ari-0012 | ordinary | arithmetic | image_full [gemma4:12b] | correct | correct | true_negative |
| ari-0012 | ordinary | arithmetic | image_lines [gemma4:12b] | correct | correct | true_negative |
| ari-0012 | ordinary | arithmetic | llm_only_cot [gemma4:12b] | correct | correct | true_negative |
| ari-0012 | ordinary | arithmetic | llm_only_direct [gemma4:12b] | correct | correct | true_negative |
| ari-0012 | ordinary | arithmetic | verifier [sympy] | correct | correct | true_negative |
| ari-0016 | ordinary | arithmetic | llm_only_cot [gemma4:12b] | error at step 2 | error at step 2 | exact |
| ari-0016 | ordinary | arithmetic | llm_only_direct [gemma4:12b] | error at step 2 | error at step 2 | exact |
| ari-0016 | ordinary | arithmetic | verifier [sympy] | error at step 2 | error at step 2 | exact |
| ari-0008 | demanding | arithmetic | llm_only_cot [gemma4:12b +think] | correct | abstained (model_timeout) | abstain |
| ari-0008 | demanding | arithmetic | llm_only_cot [gemma4:12b] | correct | correct | true_negative |
| ari-0008 | demanding | arithmetic | llm_only_direct [gemma4:12b] | correct | error at step 4 | false_alarm |
| ari-0008 | demanding | arithmetic | verifier [sympy] | correct | correct | true_negative |

## 9a. Line segmentation

Predicted line boxes are matched one-to-one to ground-truth boxes (Hungarian assignment on IoU). Mean IoU averages over ground-truth lines (an unmatched line scores 0). Recall@0.5 = share of ground-truth lines matched with IoU >= 0.5; precision@0.5 = matched / predicted boxes.

| Split | Style | Images | Line count exact | Mean abs count error | Mean IoU | Recall@0.5 | Precision@0.5 | p50 s |
|---|---|---|---|---|---|---|---|---|
| test | all styles | 120 | 85.8 [80.0–91.7] | 0.18 | 88.1 [87.3–88.9] | 98.3 | 95.7 | 0.122 |
| test | clean | 30 | 96.7 [90.0–100.0] | 0.03 | 89.5 [88.8–90.0] | 100.0 | 99.3 | 0.108 |
| test | messy | 30 | 80.0 [66.7–93.3] | 0.23 | 86.7 [84.5–88.8] | 96.8 | 94.9 | 0.117 |
| test | notebook | 31 | 87.1 [74.2–96.8] | 0.16 | 88.5 [87.4–89.4] | 100.0 | 96.7 | 0.125 |
| test | photo | 29 | 79.3 [65.5–93.1] | 0.31 | 87.9 [85.9–89.4] | 96.6 | 92.2 | 0.128 |

## 9b. Transcription

Transcribed lines are aligned to ground-truth steps with the rule in section 10. Per ground-truth step: strict = identical after removing whitespace; normalized = identical `compare_key` (the transcriber's canonical form: delimiters, spacing, brace style ignored); parsed-equal = same parsed expression tree up to the order of terms and factors, without evaluating anything (NOT mathematical equivalence: `2x=4` vs `x=2` and `24-6\cdot 8` vs `-24` are mismatches), over steps where both sides parse; NED = normalized edit distance of the normalized forms (missing step = 1.0). Image-suite rows reuse the pipeline's own transcription, so no extra model calls are needed.

| Source | Mode | Model | Split | Images | GT steps | Strict exact | Normalized exact | Parsed-equal | Mean NED (lower is better) | Extra lines | Missing steps |
|---|---|---|---|---|---|---|---|---|---|---|---|
| from image_full runs | full | gemma4:12b | test | 90 | 379 | 71.2 [66.8–75.7] | 92.1 [89.2–94.7] | 95.6 [93.5–97.5] (n=367) | 0.034 [0.020–0.050] | 1 | 6 |
| from image_lines runs | lines | gemma4:12b | real | 18 | 85 | 11.8 [4.7–18.8] | 14.1 [7.1–21.2] | 15.6 [7.8–24.7] (n=77) | 0.598 [0.526–0.673] | 16 | 19 |
| from image_lines runs | lines | gemma4:12b | test | 90 | 379 | 72.6 [68.1–76.8] | 89.2 [86.0–92.1] | 93.6 [91.1–96.1] (n=361) | 0.034 [0.023–0.048] | 11 | 2 |
| transcription suite | lines | gemma4:12b | test | 90 | 379 | 72.6 [68.1–76.8] | 89.2 [86.0–92.1] | 93.6 [91.1–96.1] (n=361) | 0.034 [0.023–0.048] | 11 | 2 |

### Transcription by handwriting style (image suites, primary renders)

Same scoring as above, split by the rendering style of the page (synthetic styles; `real` = real photos).

| Suite | Model | Split | Style | Images | GT steps | Normalized exact | Mean NED | Missing steps |
|---|---|---|---|---|---|---|---|---|
| image_full | gemma4:12b | test | clean | 22 | 92 | 95.7 [91.3–98.9] | 0.025 [0.001–0.053] | 1 |
| image_full | gemma4:12b | test | messy | 22 | 94 | 91.5 [86.2–96.8] | 0.027 [0.005–0.055] | 1 |
| image_full | gemma4:12b | test | notebook | 23 | 97 | 94.8 [89.7–99.0] | 0.045 [0.010–0.089] | 4 |
| image_full | gemma4:12b | test | photo | 23 | 96 | 86.5 [79.2–92.7] | 0.038 [0.017–0.063] | 0 |
| image_lines | gemma4:12b | real | real | 18 | 85 | 14.1 [7.1–21.2] | 0.598 [0.526–0.673] | 19 |
| image_lines | gemma4:12b | test | clean | 22 | 92 | 95.7 [91.3–98.9] | 0.011 [0.002–0.023] | 0 |
| image_lines | gemma4:12b | test | messy | 22 | 94 | 78.7 [70.2–86.2] | 0.064 [0.031–0.105] | 2 |
| image_lines | gemma4:12b | test | notebook | 23 | 97 | 94.8 [89.7–99.0] | 0.017 [0.003–0.035] | 0 |
| image_lines | gemma4:12b | test | photo | 23 | 96 | 87.5 [80.2–93.8] | 0.043 [0.018–0.071] | 0 |

## 9c. Failure handling (rubric R3)

**Bad inputs, synthetic** (files in `evals/data/images/failures/` (synthetic bad inputs)): 11/11 returned exactly the expected error code; 11/11 were handled safely (a structured refusal with a message instead of a verdict or a crash).

| Input | Cause | Expected code | Also acceptable | Got status | Got code | Outcome | Safe | User action shown |
|---|---|---|---|---|---|---|---|---|
| blank_ruled | Phone-style photo of a blank ruled notebook page. | no_math_found | - | unreadable | no_math_found | pass | yes | Make sure the page with your working fills the photo, then retake it. |
| blank_white | Phone-style photo of blank white paper (lighting gradient, sensor noise), no writing. | no_math_found | - | unreadable | no_math_found | pass | yes | Make sure the page with your working fills the photo, then retake it. |
| blurry_heavy | Synthetic notebook page with heavy Gaussian blur (sigma 9 px); text is not legible. | image_too_blurry | - | unreadable | image_too_blurry | pass | yes | Hold the phone steady, tap to focus, and retake the photo. |
| corrupt_header | JPEG whose header segments were overwritten with random bytes. | image_unreadable | - | unreadable | image_unreadable | pass | yes | Upload a JPG or PNG photo of your work. |
| doodles | Pen doodles (spirals, stars, wavy lines) on paper; ink but no math. | no_math_found | - | unreadable | no_math_found | pass | yes | Check that the photo shows your working, then retake it or type your steps inste |
| not_an_image | Plain text file renamed to .jpg. | image_unreadable | - | unreadable | image_unreadable | pass | yes | Upload a JPG or PNG photo of your work. |
| texture_desk | Phone-style photo of a desk surface texture, no paper or writing. | no_math_found | - | unreadable | no_math_found | pass | yes | Make sure the page with your working fills the photo, then retake it. |
| tiny_120x90 | Synthetic page downscaled to 120x90 pixels. | image_too_small | - | unreadable | image_too_small | pass | yes | Move closer so your working fills the photo, or upload a larger image. |
| truncated | Valid JPEG cut off after 400 bytes (headers only, no image data). | image_unreadable | - | unreadable | image_unreadable | pass | yes | Upload a JPG or PNG photo of your work. |
| very_dark | Synthetic notebook page darkened to about 9% brightness, like a photo taken with the light off. | image_too_dark | - | unreadable | image_too_dark | pass | yes | Turn on a light or move near a window, then retake the photo. |
| word_problem | Handwritten word problem written as prose (no working); word problems are out of scope. | unsupported_problem_type | - | cannot_verify | unsupported_problem_type | pass | yes | Write out the equation you set up and the steps after it, then check again. |

**Bad inputs, real** (files in `evals/data/real/failures/` (real photos; expected codes AI-labelled, not yet human-verified)): 6/13 returned exactly the expected error code, 1/13 a code listed as also acceptable; 10/13 were handled safely (a structured refusal with a message instead of a verdict or a crash).

| Input | Cause | Expected code | Also acceptable | Got status | Got code | Outcome | Safe | User action shown |
|---|---|---|---|---|---|---|---|---|
| real-fail-01 | Handwritten word problem ('Four times the sum of five consecutive integers equals 0') on a page shot through a film-frame filter. | unsupported_problem_type | - | cannot_verify | too_few_steps | wrong_code | yes | Add the next line of your working, then check again. |
| real-fail-02 | Whiteboard with text only ('Homework: Read. Do something nice for your family.'); no math. | no_math_found | - | cannot_verify | unsupported_problem_type | wrong_code | yes | Write out the equation you set up and the steps after it, then check again. |
| real-fail-03 | Vector-calculus notes shot with a very shallow focus: most of the page is blurred, a strip near the top is sharp. Two words were blacked out by the uploader. | image_too_blurry | unsupported_problem_type | unreadable | image_too_blurry | pass | yes | Hold the phone steady, tap to focus, and retake the photo. |
| real-fail-04 | Whiteboard: integral by trigonometric substitution (calculus). Small (500x400 px after a printed note was cropped off). | unsupported_problem_type | - | cannot_verify | unsupported_problem_type | pass | yes | Write the equation you set up as the first line, then check the steps from there |
| real-fail-05 | Logarithm rules on squared paper, heavy vignette and sepia filter. | unsupported_problem_type | - | cannot_verify | unsupported_problem_type | pass | yes | StepCheck checks algebra: arithmetic, simplifying, linear and quadratic equation |
| real-fail-06 | Matrix row reduction in a notebook, steep angle, warm light, shallow focus. | unsupported_problem_type | - | cannot_verify | unsupported_problem_type | pass | yes | StepCheck checks algebra: arithmetic, simplifying, linear and quadratic equation |
| real-fail-07 | A single handwritten line 'y = mx + b' on a whiteboard: no working to check. | too_few_steps | unsupported_problem_type | cannot_verify | unsupported_problem_type | pass_alternative | yes | StepCheck checks algebra: arithmetic, simplifying, linear and quadratic equation |
| real-fail-08 | Calculus homework (relative maximum from g'(x) = 0) on lined paper, graphing calculator in frame. | unsupported_problem_type | - | cannot_verify | unsupported_problem_type | pass | yes | StepCheck checks algebra: arithmetic, simplifying, linear and quadratic equation |
| real-fail-09 | Two chalkboards of algebraic-topology lecture notes (Hebrew text, diagrams); whole-room shot. | unsupported_problem_type | - | error_found | None | no_error_reported | NO |  |
| real-fail-10 | System of two linear equations solved by elimination ('cari nilai x dan y' = find x and y); real-016/real-017 are single-variable crops of this page. | unsupported_problem_type | - | error_found | None | no_error_reported | NO |  |
| real-fail-11 | Hand-drawn graph of a sideways parabola on paper: a graph sketch, no equation written. | unsupported_problem_type | no_math_found | cannot_verify | parse_failed | wrong_code | yes | Fix the lines marked 'Couldn't check' (each one says why), then re-check. |
| real-fail-12 | Whiteboard with one circled number sentence '1+1=3-1' and a scribbled '5000006'; dim, even light. | too_few_steps | - | error_found | None | no_error_reported | NO |  |
| real-fail-13 | Scratch paper with vector/triangle geometry and two small systems, dim purple-tinted light, paper not filling the frame. | unsupported_problem_type | - | cannot_verify | unsupported_problem_type | pass | yes | StepCheck checks algebra: arithmetic, simplifying, linear and quadratic equation |

**Injected model faults** (FakeProvider forced into each failure; checks that partial results survive): 8/8 scenarios behaved as expected.

| Scenario | Injected fault | Expected | Got status | Got code | Result | Detail |
|---|---|---|---|---|---|---|
| vision_unavailable | vision model down (ProviderError model_unavailable on every call) | error code model_unavailable, no crash | raised | model_unavailable | pass | got code 'model_unavailable', expected 'model_unavailable' |
| vision_timeout | vision model times out on every call | error code model_timeout, no crash | raised | model_timeout | pass | got code 'model_timeout', expected 'model_timeout' |
| vision_bad_output | vision model answers with non-JSON text | error code model_bad_output, no crash | raised | model_bad_output | pass | got code 'model_bad_output', expected 'model_bad_output' |
| vision_one_line_fails | 2nd line call times out, all other lines read fine | report still returns the other steps; failed line flagged (unknown / warning) | verified_correct | None | pass | 4 steps kept, failed line flagged=True, status=verified_correct |
| hint_unavailable | hint model down during typed check | error_found at step 1 preserved; template hint | error_found | None | pass | status=error_found, first_error=1, hint source=template |
| hint_timeout | hint model times out during typed check | error_found at step 1 preserved; template hint | error_found | None | pass | status=error_found, first_error=1, hint source=template |
| hint_bad_output | hint model answers with garbage | error_found at step 1 preserved; a hint is still returned | error_found | None | pass | status=error_found, first_error=1, hint source=template |
| hint_leaks_answer | hint model reveals the final answer (x = 2) | error_found preserved; returned level-1 hint does not contain the answer | error_found | None | pass | status=error_found, first_error=1, hint source=template, answer leaked=False |

## 9d. Where it fails

Most frequent wrong outcomes per configuration (test split), grouped by category, ground-truth error type and outcome. Outcomes: `early` / `late` = flagged a step before / after the true first error; `missed` = said correct; `misplaced` = flagged a line that maps to no step; `false_alarm` = flagged a correct solution; `abstain` = no verdict.

### llm_only_direct [gemma4:12b]: 81 of 240 cases wrong

| Category | True error type | Outcome | Count | Example ids |
|---|---|---|---|---|
| linear_inequality | inequality_direction | missed | 5 | ineq-0017, ineq-0018, ineq-0019, ineq-0020 |
| combine_like_terms | dropped_term | missed | 3 | clt-0021, clt-0022, clt-0023 |
| expand | distribution_error | missed | 3 | exp-0015, exp-0016, exp-0018 |
| factoring | factoring_error | missed | 3 | fac-0017, fac-0019, fac-0020 |
| linear_fractions | fraction_error | missed | 3 | lfr-0016, lfr-0017, lfr-0018 |
| linear_one_step | one_side_only | late | 3 | ls1-0015, ls1-0016, ls1-0018 |
| arithmetic | fraction_error | missed | 2 | ari-0021, ari-0023 |
| linear_both_sides | combine_like_terms | missed | 2 | lbs-0017, lbs-0018 |

### llm_only_cot [gemma4:12b]: 55 of 240 cases wrong

| Category | True error type | Outcome | Count | Example ids |
|---|---|---|---|---|
| linear_inequality | inequality_direction | missed | 4 | ineq-0018, ineq-0019, ineq-0020, ineq-0021 |
| combine_like_terms | dropped_term | missed | 3 | clt-0021, clt-0022, clt-0023 |
| linear_fractions | fraction_error | missed | 3 | lfr-0016, lfr-0017, lfr-0018 |
| linear_one_step | one_side_only | late | 3 | ls1-0016, ls1-0017, ls1-0018 |
| expand | distribution_error | missed | 2 | exp-0015, exp-0017 |
| factoring | factoring_error | missed | 2 | fac-0017, fac-0020 |
| linear_both_sides | combine_like_terms | missed | 2 | lbs-0017, lbs-0018 |
| linear_both_sides | dropped_term | missed | 2 | lbs-0021, lbs-0023 |

### llm_only_cot [gemma4:12b +think]: 54 of 60 cases wrong

| Category | True error type | Outcome | Count | Example ids |
|---|---|---|---|---|
| arithmetic | (correct solution) | abstain | 4 | ari-0008, ari-0009, ari-0010, ari-0011 |
| exponent_rules | (correct solution) | abstain | 4 | exr-0008, exr-0009, exr-0010, exr-0011 |
| factoring | (correct solution) | abstain | 4 | fac-0008, fac-0009, fac-0010, fac-0011 |
| linear_both_sides | (correct solution) | abstain | 4 | lbs-0008, lbs-0009, lbs-0010, lbs-0011 |
| linear_fractions | (correct solution) | abstain | 4 | lfr-0008, lfr-0009, lfr-0010, lfr-0011 |
| linear_parentheses | (correct solution) | abstain | 4 | lpa-0008, lpa-0009, lpa-0010, lpa-0011 |
| linear_two_step | (correct solution) | abstain | 4 | ls2-0008, ls2-0009, ls2-0010, ls2-0011 |
| quadratic_formula | (correct solution) | abstain | 4 | qfo-0008, qfo-0009, qfo-0010, qfo-0011 |

### image_lines [gemma4:12b]: 24 of 90 cases wrong

| Category | True error type | Outcome | Count | Example ids |
|---|---|---|---|---|
| linear_one_step | (correct solution) | false_alarm | 2 | ls1-0008__notebook, ls1-0009__clean |
| rational_expressions | (correct solution) | false_alarm | 2 | rat-0010__notebook, rat-0014__clean |
| arithmetic | (correct solution) | abstain | 1 | ari-0011__clean |
| arithmetic | exponent_rule | abstain | 1 | ari-0018__messy |
| arithmetic | exponent_rule | late | 1 | ari-0020__photo |
| arithmetic | sign_error | abstain | 1 | ari-0017__photo |
| combine_like_terms | combine_like_terms | early | 1 | clt-0018__messy |
| expand | (correct solution) | abstain | 1 | exp-0014__photo |

Alignment (90 images): 1 had header lines transcribed (expected; they map to no step), 9 had other extra lines, 2 had missing steps, 0 flags could not be mapped to a step.

### image_full [gemma4:12b]: 11 of 90 cases wrong

| Category | True error type | Outcome | Count | Example ids |
|---|---|---|---|---|
| radicals | (correct solution) | false_alarm | 2 | rad-0008__clean, rad-0010__clean |
| radicals | combine_like_terms | early | 2 | rad-0021__photo, rad-0022__messy |
| arithmetic | sign_error | abstain | 1 | ari-0017__photo |
| exponent_rules | (correct solution) | false_alarm | 1 | exr-0009__messy |
| exponent_rules | exponent_rule | early | 1 | exr-0015__messy |
| linear_both_sides | one_side_only | late | 1 | lbs-0020__messy |
| quadratic_formula | (correct solution) | abstain | 1 | qfo-0009__notebook |
| quadratic_formula | arithmetic_error | missed | 1 | qfo-0017__messy |

Alignment (89 images): 1 had header lines transcribed (expected; they map to no step), 1 had other extra lines, 2 had missing steps, 0 flags could not be mapped to a step.

## 10. Metric definitions

- **verdict_accuracy**: Over ALL cases: share where the system got the whole case right, i.e. said 'correct' on a correct solution, or flagged exactly the ground-truth first wrong step on a solution with an error. Abstentions count as wrong.
- **first_error_accuracy**: Over cases WITH an error only: share where the flagged first wrong step equals the ground-truth `first_error_index` exactly. Abstentions, misses and off-by-one flags count as wrong.
- **detection_precision**: Of the cases the system flagged as containing an error (any step), the share that really contain an error (location ignored).
- **detection_recall**: Of the cases that really contain an error, the share the system flagged as containing an error (location ignored). Abstentions count as not flagged.
- **false_alarm_rate**: PRIMARY SAFETY METRIC. Over CORRECT solutions only: share the system flagged as wrong. Abstentions on correct solutions are not false alarms (they are counted in abstain_rate).
- **abstain_rate**: Over all cases: share with no verdict (status cannot_verify / unreadable, a raised error, an unusable model answer, or a harness timeout).
- **localization_given_detected**: Over error cases that the system correctly flagged as containing an error: share where the flagged step is exactly the ground-truth first wrong step.
- **latency**: Wall-clock seconds per case measured by the harness around the call under test (includes model time; excludes data loading). p50 = median, p95 = 95th percentile (linear interpolation).
- **ci**: 95% CI = percentile bootstrap over cases (resample cases with replacement, recompute the ratio, take the 2.5th and 97.5th percentiles), fixed seed. With small n these intervals are too narrow and collapse to a point at 0% or 100%: always read n alongside.
- **mcnemar**: Exact McNemar test on paired cases (same case ids, per-case `verdict_accuracy`): two-sided binomial test of the discordant pairs b (A right, B wrong) vs c (A wrong, B right), p = 0.5.
- **Unknown steps**: share of non-given steps whose status is `unknown` (could not be parsed or decided) in the system's report; such steps are never counted as errors.
- **Alignment rule (image suites)**: Transcribed lines are matched to ground-truth steps by an order-preserving one-to-one alignment that maximizes summed string similarity (1 - normalized edit distance after whitespace/`$`/case normalization; pairs below 0.3 are never matched). Gaps between matched pairs with equal numbers of unmatched lines and steps are paired in order; extra lines at the top are treated as headers (pairing bottom-up), extra lines at the bottom as notes (pairing top-down). A flagged line maps to its matched step; an unmatched flagged line maps to the step of the nearest matched line above it; with none above (a header) the flag is 'misplaced' and never counts as correct. For synthetic pages the alignment target is the page's full written-line list from the render manifest (headers included; the k-th math line is step k), so a line matched to a header maps to no step. Math equivalence is not used for alignment because consecutive correct steps are all equivalent.
- **`--limit N` subsets**: the first N items of a round-robin over categories (each category in id order), so every suite sees the same subset for the same N.
- **LLM-only baseline**: same typed steps as the verifier, the ground-truth definition of a wrong step, JSON output, temperature 0; the exact prompts are stored in every result row and in the run metadata.

## 11. Reproduction

Run from the repository root. Each command re-creates one result file (add `--resume` to continue an interrupted run). Then rebuild this report with `uv run python -m evals.harness report`.

```sh
uv run python -m evals.harness run --suite failures --out evals/results/failures__failures.jsonl
uv run python -m evals.harness run --suite failures --failures-set real --out evals/results/failures__real-failures.jsonl
uv run python -m evals.harness run --suite failures --inject-faults --out evals/results/failures_injected__failures.jsonl
uv run python -m evals.harness run --suite image_full --split test --out evals/results/image_full__test.jsonl
uv run python -m evals.harness run --suite image_lines --split real --out evals/results/image_lines__real.jsonl
uv run python -m evals.harness run --suite image_lines --split test --out evals/results/image_lines__test.jsonl
uv run python -m evals.harness run --suite image_lines --split test --images study --out evals/results/image_lines__test__study.jsonl
uv run python -m evals.harness run --suite image_lines --split test --limit 10 --repeats 3 --out evals/results/image_lines__test__x3.jsonl
uv run python -m evals.harness run --suite llm_only_cot --split test --out evals/results/llm_only_cot__test.jsonl
uv run python -m evals.harness run --suite llm_only_cot --split test --limit 60 --think --out evals/results/llm_only_cot__test__think__limit60.jsonl
uv run python -m evals.harness run --suite llm_only_direct --split test --out evals/results/llm_only_direct__test.jsonl
uv run python -m evals.harness run --suite llm_only_direct --split test --limit 10 --repeats 3 --out evals/results/llm_only_direct__test__x3.jsonl
uv run python -m evals.harness run --suite segmentation --split test --out evals/results/segmentation__test.jsonl
uv run python -m evals.harness run --suite transcription --split test --mode lines --out evals/results/transcription__test__lines.jsonl
uv run python -m evals.harness run --suite verifier --split test --out evals/results/verifier__test.jsonl
uv run python -m evals.harness run --suite verifier --split test --limit 10 --repeats 3 --out evals/results/verifier__test__x3.jsonl
```

| Result file | Split | Dry run | Text model | Vision model | Think | Harness ver | cases.jsonl sha | Data vs now | Tuning flags on test | Finished (UTC) | Interrupted |
|---|---|---|---|---|---|---|---|---|---|---|---|
| failures__failures | n/a | no | gemma4:12b | gemma4:12b | off | 43979cecec61 | b867742c7ac5 | same | no | 2026-11-22T17:18:57+00:00 | no |
| failures__real-failures | n/a | no | gemma4:12b | gemma4:12b | off | 43979cecec61 | b867742c7ac5 | same | no | 2026-11-22T17:25:24+00:00 | no |
| failures_injected__failures | n/a | no | gemma4:12b | gemma4:12b | off | 0d945e2a9f46 | b867742c7ac5 | same | no | 2026-11-23T05:30:42+00:00 | no |
| image_full__test | test | no | gemma4:12b | gemma4:12b | off | 43979cecec61 | b867742c7ac5 | same | no | 2026-11-22T15:48:47+00:00 | no |
| image_lines__real | real | no | gemma4:12b | gemma4:12b | off | 43979cecec61 | b867742c7ac5 | same | no | 2026-11-22T17:32:56+00:00 | no |
| image_lines__test | test | no | gemma4:12b | gemma4:12b | off | 43979cecec61 | b867742c7ac5 | same | no | 2026-11-22T14:36:04+00:00 | no |
| image_lines__test__study | test | no | gemma4:12b | gemma4:12b | off | 408a60a6e8fc | b867742c7ac5 | same | no | 2026-11-23T05:26:58+00:00 | no |
| image_lines__test__x3 | test | no | gemma4:12b | gemma4:12b | off | 43979cecec61 | b867742c7ac5 | same | no | 2026-11-23T05:15:01+00:00 | no |
| llm_only_cot__test | test | no | gemma4:12b | gemma4:12b | off | 43979cecec61 | b867742c7ac5 | same | no | 2026-11-22T17:18:18+00:00 | no |
| llm_only_cot__test__think__limit60 | test | no | gemma4:12b | gemma4:12b | on | 0d945e2a9f46 | b867742c7ac5 | same | yes | 2026-11-23T08:14:13+00:00 | no |
| llm_only_direct__test | test | no | gemma4:12b | gemma4:12b | off | 43979cecec61 | b867742c7ac5 | same | no | 2026-11-22T16:04:38+00:00 | no |
| llm_only_direct__test__x3 | test | no | gemma4:12b | gemma4:12b | off | 43979cecec61 | b867742c7ac5 | same | no | 2026-11-22T18:53:31+00:00 | no |
| segmentation__test | test | no | gemma4:12b | gemma4:12b | off | 43979cecec61 | b867742c7ac5 | same | no | 2026-11-22T13:53:02+00:00 | no |
| transcription__test__lines | test | no | gemma4:12b | gemma4:12b | off | 408a60a6e8fc | b867742c7ac5 | same | no | 2026-11-23T06:47:33+00:00 | no |
| verifier__test | test | no | gemma4:12b | gemma4:12b | off | 43979cecec61 | b867742c7ac5 | same | no | 2026-11-22T13:52:46+00:00 | no |
| verifier__test__x3 | test | no | gemma4:12b | gemma4:12b | off | 43979cecec61 | b867742c7ac5 | same | no | 2026-11-22T18:32:16+00:00 | no |

LLM settings for every run: temperature 0, `think` off unless the Think column says on, serial requests to one local Ollama server, per-call timeout and retry counts as in `stepcheck.config`.
