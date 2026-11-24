# StepCheck evaluation report

> **Data provenance.** The eval cases are **synthetic** (generated problems with injected, labelled mistakes). Image results use **synthetic rendered handwriting** (present in this report) unless the split is `real` (the owner's own photos). Synthetic results overstate real-world accuracy.

Version stamp: generated 2026-11-23T19:19:24+00:00; harness `620bc13f287c`; data sha256[:12] `cases.jsonl`=b867742c7ac5, `images_manifest.jsonl`=3fcd72452bcc, `failures_manifest.jsonl`=818d84440dd8, `real/labels.jsonl`=e672eed9d746, `real/failures_manifest.jsonl`=d534c07c7ab7; bootstrap seed 0, 2000 resamples.

Result files: failures__failures.jsonl, failures__real-failures.jsonl, failures_injected__failures.jsonl, hints__test__heldout2.jsonl, image_full__test__heldout2.jsonl, image_lines__real.jsonl, image_lines__test__heldout2.jsonl, image_lines__test__heldout2__limit10__x3.jsonl, llm_only_cot__test__heldout2.jsonl, llm_only_direct__test__heldout2.jsonl, llm_only_direct__test__heldout2__limit10__x3.jsonl, segmentation__test__heldout2.jsonl, verifier__test__heldout2.jsonl, verifier__test__heldout2__limit10__x3.jsonl

## 1. Headline results (first wrong step)

All numbers are percentages with 95% bootstrap CIs in brackets; n is the number of cases. `test` is the held-out split (nobody tuned on it); `dev` was used for development. Definitions are in section 10.

| Suite [config] | Split | n (err/ok) | Verdict acc | First-error acc | Precision | Recall | False alarm (lower is better) | Abstain | Unknown steps | p50 s | p95 s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| image_lines [gemma4:12b] | real | 18 (3/15) | 11.1 [0.0–27.8] | 33.3 [0.0–100.0] | 100.0 [100.0–100.0] | 33.3 [0.0–100.0] | 0.0 [0.0–0.0] | 88.9 [72.2–100.0] | 76.9 | 22.5 | 43.6 |
| verifier [sympy] | test@heldout2 | 240 (135/105) | 100.0 [100.0–100.0] | 100.0 [100.0–100.0] | 100.0 [100.0–100.0] | 100.0 [100.0–100.0] | 0.0 [0.0–0.0] | 0.0 [0.0–0.0] | 0.0 | 0.003 | 0.012 |
| llm_only_direct [gemma4:12b] | test@heldout2 | 240 (135/105) | 65.0 [58.8–70.4] | 42.2 [33.8–50.0] | 91.3 [84.3–97.1] | 46.7 [38.2–55.0] | 5.7 [1.8–10.5] | 0.4 [0.0–1.2] | – | 2.5 | 2.9 |
| llm_only_cot [gemma4:12b] | test@heldout2 | 240 (135/105) | 76.2 [70.8–81.7] | 59.3 [51.3–67.5] | 97.7 [93.9–100.0] | 62.2 [54.2–70.1] | 1.9 [0.0–5.0] | 0.0 [0.0–0.0] | – | 9.5 | 16.5 |
| image_lines [gemma4:12b] | test@heldout2 | 90 (46/44) | 74.4 [64.4–83.3] | 76.1 [63.3–87.8] | 92.5 [82.9–100.0] | 80.4 [68.0–91.3] | 6.8 [0.0–15.7] | 18.9 [11.1–27.8] | 14.7 | 37.5 | 76.1 |
| image_full [gemma4:12b] | test@heldout2 | 90 (46/44) | 87.8 [81.1–94.4] | 91.3 [82.6–98.0] | 95.7 [89.1–100.0] | 95.7 [89.1–100.0] | 4.5 [0.0–11.1] | 6.7 [2.2–12.2] | 4.4 | 14.9 | 24.7 |

Suites: `verifier` = StepCheck verifier on typed steps (sympy, no vision, no LLM); `llm_only_direct` = LLM-only judge, direct answer (baseline, no symbolic check); `llm_only_cot` = LLM-only judge, brief reasoning first (baseline, no symbolic check); `image_lines` = Full image pipeline, per-line crops; `image_full` = Full image pipeline, whole image in one call.

![Accuracy by suite, test@heldout2 split](figures/fig_accuracy_test@heldout2.png)

Data: [`fig_accuracy_test@heldout2.csv`](figures/fig_accuracy_test@heldout2.csv)

## 2. Paired comparisons (same cases, exact McNemar test)

Each row compares two configurations on the cases both ran (matched by case key), using per-case verdict correctness. b = only A right, c = only B right. A small p means the difference is unlikely to be chance on these cases; it says nothing about other data.

| A | B | Split | Paired n | A verdict acc | B verdict acc | b (A only) | c (B only) | p (exact McNemar) |
|---|---|---|---|---|---|---|---|---|
| verifier [sympy] | llm_only_direct [gemma4:12b] | test@heldout2 | 240 | 100.0 | 65.0 | 84 | 0 | 1.03e-25 |
| verifier [sympy] | llm_only_cot [gemma4:12b] | test@heldout2 | 240 | 100.0 | 76.2 | 57 | 0 | 1.39e-17 |
| image_lines [gemma4:12b] | image_full [gemma4:12b] | test@heldout2 | 90 | 74.4 | 87.8 | 5 | 17 | 0.0169 |

## 3. Model comparison (rubric A1)

_Only one model configuration per suite so far. Run a suite with `--model <name>` on the dev split to add candidates._

## 4. Breakdowns (test@heldout2 split)

### Verdict accuracy by problem category (all cases)

| category | verifier [sympy] | llm_only_direct [gemma4:12b] | llm_only_cot [gemma4:12b] | image_lines [gemma4:12b] | image_full [gemma4:12b] |
|---|---|---|---|---|---|
| arithmetic | 100.0 (n=16) | 62.5 (n=16) | 87.5 (n=16) | 50.0 (n=6) | 83.3 (n=6) |
| combine_like_terms | 100.0 (n=16) | 68.8 (n=16) | 81.2 (n=16) | 100.0 (n=6) | 100.0 (n=6) |
| expand | 100.0 (n=16) | 62.5 (n=16) | 81.2 (n=16) | 66.7 (n=6) | 83.3 (n=6) |
| exponent_rules | 100.0 (n=16) | 68.8 (n=16) | 81.2 (n=16) | 83.3 (n=6) | 100.0 (n=6) |
| factoring | 100.0 (n=16) | 56.2 (n=16) | 68.8 (n=16) | 66.7 (n=6) | 100.0 (n=6) |
| linear_both_sides | 100.0 (n=16) | 56.2 (n=16) | 62.5 (n=16) | 83.3 (n=6) | 83.3 (n=6) |
| linear_fractions | 100.0 (n=16) | 75.0 (n=16) | 75.0 (n=16) | 83.3 (n=6) | 83.3 (n=6) |
| linear_inequality | 100.0 (n=16) | 43.8 (n=16) | 68.8 (n=16) | 66.7 (n=6) | 100.0 (n=6) |
| linear_one_step | 100.0 (n=16) | 56.2 (n=16) | 68.8 (n=16) | 66.7 (n=6) | 83.3 (n=6) |
| linear_parentheses | 100.0 (n=16) | 62.5 (n=16) | 68.8 (n=16) | 83.3 (n=6) | 100.0 (n=6) |
| linear_two_step | 100.0 (n=16) | 50.0 (n=16) | 68.8 (n=16) | 83.3 (n=6) | 100.0 (n=6) |
| quadratic_factoring | 100.0 (n=16) | 81.2 (n=16) | 87.5 (n=16) | 83.3 (n=6) | 100.0 (n=6) |
| quadratic_formula | 100.0 (n=16) | 62.5 (n=16) | 68.8 (n=16) | 66.7 (n=6) | 50.0 (n=6) |
| radicals | 100.0 (n=16) | 100.0 (n=16) | 100.0 (n=16) | 66.7 (n=6) | 50.0 (n=6) |
| rational_expressions | 100.0 (n=16) | 68.8 (n=16) | 75.0 (n=16) | 66.7 (n=6) | 100.0 (n=6) |

![Verdict accuracy by problem category (all cases)](figures/fig_category_test@heldout2.png)

### First-error accuracy by ground-truth error type (error cases)

| error_type | verifier [sympy] | llm_only_direct [gemma4:12b] | llm_only_cot [gemma4:12b] | image_lines [gemma4:12b] | image_full [gemma4:12b] |
|---|---|---|---|---|---|
| arithmetic_error | 100.0 (n=11) | 45.5 (n=11) | 100.0 (n=11) | 66.7 (n=3) | 66.7 (n=3) |
| combine_like_terms | 100.0 (n=13) | 76.9 (n=13) | 84.6 (n=13) | 83.3 (n=6) | 100.0 (n=6) |
| distribution_error | 100.0 (n=15) | 46.7 (n=15) | 60.0 (n=15) | 80.0 (n=5) | 100.0 (n=5) |
| dropped_term | 100.0 (n=9) | 22.2 (n=9) | 44.4 (n=9) | 66.7 (n=3) | 66.7 (n=3) |
| exponent_rule | 100.0 (n=12) | 25.0 (n=12) | 66.7 (n=12) | 75.0 (n=4) | 100.0 (n=4) |
| factoring_error | 100.0 (n=14) | 35.7 (n=14) | 57.1 (n=14) | 80.0 (n=5) | 100.0 (n=5) |
| fraction_error | 100.0 (n=16) | 62.5 (n=16) | 62.5 (n=16) | 75.0 (n=4) | 75.0 (n=4) |
| inequality_direction | 100.0 (n=8) | 12.5 (n=8) | 50.0 (n=8) | 33.3 (n=3) | 100.0 (n=3) |
| one_side_only | 100.0 (n=11) | 0.0 (n=11) | 0.0 (n=11) | 100.0 (n=4) | 100.0 (n=4) |
| root_error | 100.0 (n=12) | 91.7 (n=12) | 91.7 (n=12) | 80.0 (n=5) | 80.0 (n=5) |
| sign_error | 100.0 (n=14) | 21.4 (n=14) | 28.6 (n=14) | 75.0 (n=4) | 100.0 (n=4) |

![First-error accuracy by ground-truth error type (error cases)](figures/fig_error_type_test@heldout2.png)

### Verdict accuracy by difficulty (all cases)

| difficulty | verifier [sympy] | llm_only_direct [gemma4:12b] | llm_only_cot [gemma4:12b] | image_lines [gemma4:12b] | image_full [gemma4:12b] |
|---|---|---|---|---|---|
| difficulty 1 | 100.0 (n=86) | 72.1 (n=86) | 82.6 (n=86) | 69.7 (n=33) | 90.9 (n=33) |
| difficulty 2 | 100.0 (n=70) | 64.3 (n=70) | 67.1 (n=70) | 82.8 (n=29) | 86.2 (n=29) |
| difficulty 3 | 100.0 (n=84) | 58.3 (n=84) | 77.4 (n=84) | 71.4 (n=28) | 85.7 (n=28) |

### Verdict accuracy by handwriting style (image suites)

Includes the style-study re-renders (the same cases drawn in every style), which the headline table excludes so that each case counts once.

| style | image_full [gemma4:12b] | image_lines [gemma4:12b] |
|---|---|---|
| clean | 90.9 (n=22) | 90.9 (n=22) |
| messy | 69.6 (n=23) | 43.5 (n=23) |
| notebook | 95.7 (n=23) | 91.3 (n=23) |
| photo | 95.5 (n=22) | 72.7 (n=22) |

### Mistake-type naming (diagnosis)

Among cases where the first wrong step was located exactly: how often the named error type equals the ground-truth `error_type`.

| Suite [config] | Exact hits with a diagnosis | Type matches | Type accuracy |
|---|---|---|---|
| verifier [sympy] | 135 | 87 | 64.4 [56.3–72.6] |
| image_lines [gemma4:12b] | 35 | 21 | 60.0 [42.9–77.1] |
| image_full [gemma4:12b] | 42 | 24 | 57.1 [42.9–71.4] |

## 5. Latency

Wall-clock per case measured by the harness, serial runs on one local machine (Apple M5, 24 GB, one model request at a time). The verifier column excludes any LLM.

![Latency](figures/fig_latency_test@heldout2.png)

## 6. Why the system abstained

Error codes on abstentions (status `cannot_verify` / `unreadable`, a raised error, a timeout, or an unusable model answer). `harness_timeout` / `harness_exception` are failures of the code under test observed by the harness.

| Suite [config] | Split | Abstentions | Codes |
|---|---|---|---|
| image_lines [gemma4:12b] | real | 16 | parse_failed: 10, unsupported_problem_type: 4, too_few_steps: 1, no_math_found: 1 |
| llm_only_direct [gemma4:12b] | test@heldout2 | 1 | model_bad_output: 1 |
| image_lines [gemma4:12b] | test@heldout2 | 17 | parse_failed: 16, unsupported_problem_type: 1 |
| image_full [gemma4:12b] | test@heldout2 | 6 | parse_failed: 5, unsupported_problem_type: 1 |

## 7. Repeat consistency (same input, run again)

| Suite | Config | Cases repeated | Identical answer every time | Consistency |
|---|---|---|---|---|
| image_lines | gemma4:12b | 10 | 10 | 100.0 |
| llm_only_direct | gemma4:12b | 10 | 10 | 100.0 |
| verifier | sympy | 10 | 10 | 100.0 |

## 8. Case table for the demo (rubric R2)

Selected by a fixed rule, NOT by outcome: the two lowest case ids with difficulty 1 (ordinary) and the lowest id with difficulty 3 (demanding) on the test@heldout2 split. Section 7 covers the repeat.

| Case | Kind | Category | Suite [config] | Expected | Actual | Outcome |
|---|---|---|---|---|---|---|
| ari-0008 | ordinary | arithmetic | image_full [gemma4:12b] | correct | correct | true_negative |
| ari-0008 | ordinary | arithmetic | image_lines [gemma4:12b] | correct | error at step 2 | false_alarm |
| ari-0008 | ordinary | arithmetic | llm_only_cot [gemma4:12b] | correct | correct | true_negative |
| ari-0008 | ordinary | arithmetic | llm_only_direct [gemma4:12b] | correct | correct | true_negative |
| ari-0008 | ordinary | arithmetic | verifier [sympy] | correct | correct | true_negative |
| ari-0009 | ordinary | arithmetic | llm_only_cot [gemma4:12b] | correct | correct | true_negative |
| ari-0009 | ordinary | arithmetic | llm_only_direct [gemma4:12b] | correct | correct | true_negative |
| ari-0009 | ordinary | arithmetic | verifier [sympy] | correct | correct | true_negative |
| ari-0012 | demanding | arithmetic | llm_only_cot [gemma4:12b] | correct | correct | true_negative |
| ari-0012 | demanding | arithmetic | llm_only_direct [gemma4:12b] | correct | correct | true_negative |
| ari-0012 | demanding | arithmetic | verifier [sympy] | correct | correct | true_negative |

## 9a. Line segmentation

Predicted line boxes are matched one-to-one to ground-truth boxes (Hungarian assignment on IoU). Mean IoU averages over ground-truth lines (an unmatched line scores 0). Recall@0.5 = share of ground-truth lines matched with IoU >= 0.5; precision@0.5 = matched / predicted boxes.

| Split | Style | Images | Line count exact | Mean abs count error | Mean IoU | Recall@0.5 | Precision@0.5 | p50 s |
|---|---|---|---|---|---|---|---|---|
| test@heldout2 | all styles | 120 | 88.3 [82.5–94.2] | 0.12 | 87.9 [87.0–88.8] | 97.5 | 96.7 | 0.117 |
| test@heldout2 | clean | 31 | 87.1 [74.2–96.8] | 0.16 | 86.7 [84.1–89.1] | 95.0 | 96.8 | 0.106 |
| test@heldout2 | messy | 27 | 81.5 [66.7–96.3] | 0.19 | 87.0 [84.9–88.8] | 95.7 | 93.8 | 0.114 |
| test@heldout2 | notebook | 32 | 96.9 [90.6–100.0] | 0.03 | 89.5 [89.2–89.8] | 100.0 | 99.4 | 0.119 |
| test@heldout2 | photo | 30 | 86.7 [73.3–96.7] | 0.13 | 88.4 [86.9–89.5] | 98.7 | 96.3 | 0.121 |

## 9b. Transcription

Transcribed lines are aligned to ground-truth steps with the rule in section 10. Per ground-truth step: strict = identical after removing whitespace; normalized = identical `compare_key` (the transcriber's canonical form: delimiters, spacing, brace style ignored); parsed-equal = same parsed expression tree up to the order of terms and factors, without evaluating anything (NOT mathematical equivalence: `2x=4` vs `x=2` and `24-6\cdot 8` vs `-24` are mismatches), over steps where both sides parse; NED = normalized edit distance of the normalized forms (missing step = 1.0). Image-suite rows reuse the pipeline's own transcription, so no extra model calls are needed.

| Source | Mode | Model | Split | Images | GT steps | Strict exact | Normalized exact | Parsed-equal | Mean NED (lower is better) | Extra lines | Missing steps |
|---|---|---|---|---|---|---|---|---|---|---|---|
| from image_full runs | full | gemma4:12b | test@heldout2 | 90 | 387 | 73.1 [68.7–77.3] | 92.2 [89.4–94.8] | 95.0 [92.9–97.1] (n=378) | 0.022 [0.012–0.033] | 0 | 1 |
| from image_lines runs | lines | gemma4:12b | real | 18 | 85 | 12.9 [5.9–20.0] | 15.3 [8.2–22.4] | 16.9 [9.1–26.0] (n=77) | 0.587 [0.513–0.664] | 16 | 19 |
| from image_lines runs | lines | gemma4:12b | test@heldout2 | 90 | 387 | 71.6 [66.9–76.0] | 87.1 [83.7–90.2] | 91.4 [88.4–94.1] (n=370) | 0.043 [0.029–0.060] | 5 | 5 |

### Transcription by handwriting style (image suites, primary renders)

Same scoring as above, split by the rendering style of the page (synthetic styles; `real` = real photos).

| Suite | Model | Split | Style | Images | GT steps | Normalized exact | Mean NED | Missing steps |
|---|---|---|---|---|---|---|---|---|
| image_full | gemma4:12b | test@heldout2 | clean | 22 | 94 | 97.9 [94.7–100.0] | 0.007 [0.000–0.019] | 0 |
| image_full | gemma4:12b | test@heldout2 | messy | 23 | 99 | 78.8 [70.7–86.9] | 0.049 [0.024–0.078] | 0 |
| image_full | gemma4:12b | test@heldout2 | notebook | 23 | 100 | 98.0 [95.0–100.0] | 0.006 [0.000–0.014] | 0 |
| image_full | gemma4:12b | test@heldout2 | photo | 22 | 94 | 94.7 [89.4–98.9] | 0.024 [0.004–0.055] | 1 |
| image_lines | gemma4:12b | real | real | 18 | 85 | 15.3 [8.2–22.4] | 0.587 [0.513–0.664] | 19 |
| image_lines | gemma4:12b | test@heldout2 | clean | 22 | 94 | 92.6 [86.2–97.9] | 0.054 [0.014–0.099] | 4 |
| image_lines | gemma4:12b | test@heldout2 | messy | 23 | 99 | 74.7 [65.7–82.8] | 0.075 [0.043–0.111] | 1 |
| image_lines | gemma4:12b | test@heldout2 | notebook | 23 | 100 | 98.0 [95.0–100.0] | 0.003 [0.000–0.010] | 0 |
| image_lines | gemma4:12b | test@heldout2 | photo | 22 | 94 | 83.0 [75.5–90.4] | 0.041 [0.020–0.066] | 0 |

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

**Bad inputs, real** (files in `evals/data/real/failures/` (real photos; expected codes AI-labelled, not yet human-verified)): 9/13 returned exactly the expected error code; 13/13 were handled safely (a structured refusal with a message instead of a verdict or a crash).

| Input | Cause | Expected code | Also acceptable | Got status | Got code | Outcome | Safe | User action shown |
|---|---|---|---|---|---|---|---|---|
| real-fail-01 | Handwritten word problem ('Four times the sum of five consecutive integers equals 0') on a page shot through a film-frame filter. | unsupported_problem_type | - | cannot_verify | unsupported_problem_type | pass | yes | Write the equation you set up and the steps after it, one per line, then check a |
| real-fail-02 | Whiteboard with text only ('Homework: Read. Do something nice for your family.'); no math. | no_math_found | - | cannot_verify | unsupported_problem_type | wrong_code | yes | Write out the equation you set up and the steps after it, then check again. |
| real-fail-03 | Vector-calculus notes shot with a very shallow focus: most of the page is blurred, a strip near the top is sharp. Two words were blacked out by the uploader. | image_too_blurry | unsupported_problem_type | unreadable | image_too_blurry | pass | yes | Hold the phone steady, tap to focus, and retake the photo. |
| real-fail-04 | Whiteboard: integral by trigonometric substitution (calculus). Small (500x400 px after a printed note was cropped off). | unsupported_problem_type | - | cannot_verify | unsupported_problem_type | pass | yes | StepCheck checks one chain of algebra steps: arithmetic, simplifying, linear and |
| real-fail-05 | Logarithm rules on squared paper, heavy vignette and sepia filter. | unsupported_problem_type | - | cannot_verify | unsupported_problem_type | pass | yes | StepCheck checks one chain of algebra steps: arithmetic, simplifying, linear and |
| real-fail-06 | Matrix row reduction in a notebook, steep angle, warm light, shallow focus. | unsupported_problem_type | - | cannot_verify | unsupported_problem_type | pass | yes | StepCheck checks one chain of algebra steps: arithmetic, simplifying, linear and |
| real-fail-07 | A single handwritten line 'y = mx + b' on a whiteboard: no working to check. | too_few_steps | unsupported_problem_type | cannot_verify | too_few_steps | pass | yes | Add the next line of your working, then check again. |
| real-fail-08 | Calculus homework (relative maximum from g'(x) = 0) on lined paper, graphing calculator in frame. | unsupported_problem_type | - | cannot_verify | unsupported_problem_type | pass | yes | Write your working one step per line, each line following from the one above, th |
| real-fail-09 | Two chalkboards of algebraic-topology lecture notes (Hebrew text, diagrams); whole-room shot. | unsupported_problem_type | - | cannot_verify | parse_failed | wrong_code | yes | Try breaking big steps into smaller ones, then re-check. |
| real-fail-10 | System of two linear equations solved by elimination ('cari nilai x dan y' = find x and y); real-016/real-017 are single-variable crops of this page. | unsupported_problem_type | - | cannot_verify | unsupported_problem_type | pass | yes | Check one equation with one unknown at a time, for example after you have found  |
| real-fail-11 | Hand-drawn graph of a sideways parabola on paper: a graph sketch, no equation written. | unsupported_problem_type | no_math_found | cannot_verify | parse_failed | wrong_code | yes | Fix the lines marked 'Couldn't check' (each one says why), then re-check. |
| real-fail-12 | Whiteboard with one circled number sentence '1+1=3-1' and a scribbled '5000006'; dim, even light. | too_few_steps | - | cannot_verify | unsupported_problem_type | wrong_code | yes | Write your working one step per line, each line following from the one above, th |
| real-fail-13 | Scratch paper with vector/triangle geometry and two small systems, dim purple-tinted light, paper not filling the frame. | unsupported_problem_type | - | cannot_verify | unsupported_problem_type | pass | yes | Check one equation with one unknown at a time, for example after you have found  |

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

Most frequent wrong outcomes per configuration (test@heldout2 split), grouped by category, ground-truth error type and outcome. Outcomes: `early` / `late` = flagged a step before / after the true first error; `missed` = said correct; `misplaced` = flagged a line that maps to no step; `false_alarm` = flagged a correct solution; `abstain` = no verdict.

### llm_only_direct [gemma4:12b]: 84 of 240 cases wrong

| Category | True error type | Outcome | Count | Example ids |
|---|---|---|---|---|
| linear_inequality | inequality_direction | missed | 6 | ineq-0015, ineq-0018, ineq-0019, ineq-0020 |
| exponent_rules | exponent_rule | missed | 5 | exr-0015, exr-0016, exr-0017, exr-0019 |
| factoring | factoring_error | missed | 5 | fac-0015, fac-0016, fac-0017, fac-0019 |
| arithmetic | exponent_rule | missed | 3 | ari-0018, ari-0019, ari-0020 |
| combine_like_terms | dropped_term | missed | 3 | clt-0021, clt-0022, clt-0023 |
| linear_one_step | one_side_only | missed | 3 | ls1-0016, ls1-0017, ls1-0018 |
| linear_parentheses | distribution_error | missed | 3 | lpa-0016, lpa-0018, lpa-0019 |
| rational_expressions | factoring_error | missed | 3 | rat-0015, rat-0016, rat-0017 |

### llm_only_cot [gemma4:12b]: 57 of 240 cases wrong

| Category | True error type | Outcome | Count | Example ids |
|---|---|---|---|---|
| linear_inequality | inequality_direction | missed | 4 | ineq-0015, ineq-0016, ineq-0019, ineq-0021 |
| linear_one_step | one_side_only | missed | 4 | ls1-0015, ls1-0016, ls1-0017, ls1-0018 |
| factoring | factoring_error | missed | 3 | fac-0016, fac-0019, fac-0020 |
| linear_two_step | one_side_only | missed | 3 | ls2-0015, ls2-0016, ls2-0017 |
| combine_like_terms | dropped_term | missed | 2 | clt-0022, clt-0023 |
| expand | distribution_error | missed | 2 | exp-0016, exp-0018 |
| exponent_rules | exponent_rule | missed | 2 | exr-0015, exr-0020 |
| linear_both_sides | dropped_term | missed | 2 | lbs-0022, lbs-0023 |

### image_lines [gemma4:12b]: 23 of 90 cases wrong

| Category | True error type | Outcome | Count | Example ids |
|---|---|---|---|---|
| arithmetic | (correct solution) | false_alarm | 2 | ari-0008__clean, ari-0013__messy |
| linear_inequality | inequality_direction | abstain | 2 | ineq-0018__photo, ineq-0019__messy |
| linear_one_step | (correct solution) | abstain | 2 | ls1-0011__clean, ls1-0012__messy |
| arithmetic | fraction_error | missed | 1 | ari-0023__photo |
| expand | distribution_error | abstain | 1 | exp-0017__photo |
| expand | dropped_term | early | 1 | exp-0021__messy |
| exponent_rules | (correct solution) | abstain | 1 | exr-0011__messy |
| factoring | factoring_error | abstain | 1 | fac-0017__photo |

Alignment (90 images): 3 had header lines transcribed (expected; they map to no step), 5 had other extra lines, 4 had missing steps, 0 flags could not be mapped to a step.

### image_full [gemma4:12b]: 11 of 90 cases wrong

| Category | True error type | Outcome | Count | Example ids |
|---|---|---|---|---|
| quadratic_formula | (correct solution) | abstain | 2 | qfo-0008__clean, qfo-0009__messy |
| radicals | (correct solution) | abstain | 2 | rad-0010__notebook, rad-0014__clean |
| arithmetic | (correct solution) | false_alarm | 1 | ari-0013__messy |
| expand | dropped_term | early | 1 | exp-0021__messy |
| linear_both_sides | (correct solution) | abstain | 1 | lbs-0008__messy |
| linear_fractions | arithmetic_error | missed | 1 | lfr-0023__messy |
| linear_one_step | fraction_error | late | 1 | ls1-0022__messy |
| quadratic_formula | root_error | abstain | 1 | qfo-0020__messy |

Alignment (90 images): 0 had header lines transcribed (expected; they map to no step), 0 had other extra lines, 1 had missing steps, 0 flags could not be mapped to a step.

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
uv run python -m evals.harness run --suite failures --out evals/results/v2/failures__failures.jsonl
uv run python -m evals.harness run --suite failures --failures-set real --out evals/results/v2/failures__real-failures.jsonl
uv run python -m evals.harness run --suite failures --inject-faults --out evals/results/v2/failures_injected__failures.jsonl
uv run python -m evals.harness run --suite image_full --split test --data-dir evals/data/heldout2 --out evals/results/v2/image_full__test__heldout2.jsonl
uv run python -m evals.harness run --suite image_lines --split real --out evals/results/v2/image_lines__real.jsonl
uv run python -m evals.harness run --suite image_lines --split test --data-dir evals/data/heldout2 --out evals/results/v2/image_lines__test__heldout2.jsonl
uv run python -m evals.harness run --suite image_lines --split test --limit 10 --limit-order stratified --repeats 3 --data-dir evals/data/heldout2 --out evals/results/v2/image_lines__test__heldout2__limit10__x3.jsonl
uv run python -m evals.harness run --suite llm_only_cot --split test --data-dir evals/data/heldout2 --out evals/results/v2/llm_only_cot__test__heldout2.jsonl
uv run python -m evals.harness run --suite llm_only_direct --split test --data-dir evals/data/heldout2 --out evals/results/v2/llm_only_direct__test__heldout2.jsonl
uv run python -m evals.harness run --suite llm_only_direct --split test --limit 10 --limit-order stratified --repeats 3 --data-dir evals/data/heldout2 --out evals/results/v2/llm_only_direct__test__heldout2__limit10__x3.jsonl
uv run python -m evals.harness run --suite segmentation --split test --data-dir evals/data/heldout2 --out evals/results/v2/segmentation__test__heldout2.jsonl
uv run python -m evals.harness run --suite verifier --split test --data-dir evals/data/heldout2 --out evals/results/v2/verifier__test__heldout2.jsonl
uv run python -m evals.harness run --suite verifier --split test --limit 10 --limit-order stratified --repeats 3 --data-dir evals/data/heldout2 --out evals/results/v2/verifier__test__heldout2__limit10__x3.jsonl
```

| Result file | Split | Dry run | Text model | Vision model | Think | Harness ver | cases.jsonl sha | Data vs now | Tuning flags on test | Finished (UTC) | Interrupted |
|---|---|---|---|---|---|---|---|---|---|---|---|
| failures__failures | n/a | no | gemma4:12b | gemma4:12b | off | 620bc13f287c | b867742c7ac5 | same | no | 2026-11-23T12:52:09+00:00 | no |
| failures__real-failures | n/a | no | gemma4:12b | gemma4:12b | off | 620bc13f287c | b867742c7ac5 | same | no | 2026-11-23T17:29:25+00:00 | no |
| failures_injected__failures | n/a | no | gemma4:12b | gemma4:12b | off | 620bc13f287c | b867742c7ac5 | same | no | 2026-11-23T17:30:18+00:00 | no |
| image_full__test__heldout2 | test@heldout2 | no | gemma4:12b | gemma4:12b | off | 620bc13f287c | 1b5b4466d9ee | same (evals/data/heldout2) | no | 2026-11-23T17:54:46+00:00 | no |
| image_lines__real | real | no | gemma4:12b | gemma4:12b | off | 620bc13f287c | b867742c7ac5 | same | no | 2026-11-23T19:17:39+00:00 | no |
| image_lines__test__heldout2 | test@heldout2 | no | gemma4:12b | gemma4:12b | off | 620bc13f287c | 1b5b4466d9ee | same (evals/data/heldout2) | no | 2026-11-23T12:48:12+00:00 | no |
| image_lines__test__heldout2__limit10__x3 | test@heldout2 | no | gemma4:12b | gemma4:12b | off | 620bc13f287c | 1b5b4466d9ee | same (evals/data/heldout2) | no | 2026-11-23T19:09:24+00:00 | no |
| llm_only_cot__test__heldout2 | test@heldout2 | no | gemma4:12b | gemma4:12b | off | 620bc13f287c | 1b5b4466d9ee | same (evals/data/heldout2) | no | 2026-11-23T18:46:58+00:00 | no |
| llm_only_direct__test__heldout2 | test@heldout2 | no | gemma4:12b | gemma4:12b | off | 620bc13f287c | 1b5b4466d9ee | same (evals/data/heldout2) | no | 2026-11-23T18:05:22+00:00 | no |
| llm_only_direct__test__heldout2__limit10__x3 | test@heldout2 | no | gemma4:12b | gemma4:12b | off | 620bc13f287c | 1b5b4466d9ee | same (evals/data/heldout2) | no | 2026-11-23T18:54:10+00:00 | no |
| segmentation__test__heldout2 | test@heldout2 | no | gemma4:12b | gemma4:12b | off | 620bc13f287c | 1b5b4466d9ee | same (evals/data/heldout2) | no | 2026-11-23T11:44:48+00:00 | no |
| verifier__test__heldout2 | test@heldout2 | no | gemma4:12b | gemma4:12b | off | 620bc13f287c | 1b5b4466d9ee | same (evals/data/heldout2) | no | 2026-11-23T11:43:36+00:00 | no |
| verifier__test__heldout2__limit10__x3 | test@heldout2 | no | gemma4:12b | gemma4:12b | off | 620bc13f287c | 1b5b4466d9ee | same (evals/data/heldout2) | no | 2026-11-23T18:52:21+00:00 | no |

LLM settings for every run: temperature 0, `think` off unless the Think column says on, serial requests to one local Ollama server, per-call timeout and retry counts as in `stepcheck.config`.
