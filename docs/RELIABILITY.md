# Reliability: what happens when things go wrong

StepCheck is used by a student who is probably tired and possibly wrong. Two failures matter most:

1. **A false accusation:** telling the student that a correct step is wrong. This is the worst thing the product can
   do, so the checker abstains ("couldn't check this step") whenever it is not sure.
2. **Losing work or hanging:** a broken model, photo or input must give a clear message and a next step, and must
   keep whatever was already done (the photo, the lines that were read, a verified error).

Everything below was run with `uv run pytest tests/hardening` (FakeProvider models, real images, the real
pipeline and the real HTTP app). No row is a projection: each "what actually happened" is what the named test
asserts and what we saw when it ran. Test files are in `tests/hardening/`.

## 1. False accusations (a correct step reported as wrong)

| Check | Size | Result | Test |
|---|---|---|---|
| Hand-written corpus of valid moves in 17 styles (moving terms, scaling both sides, swapping sides, expand/factor, completing the square, radicals, exponent rules, rational expressions, inequalities with sign flips, decimal/fraction, answer lists in different spellings, absolute values, exponential equations, implicit multiplication, OCR-style noise). Written for this review, not taken from the eval generator. | 529 step pairs | **0 judged wrong**; 526 confirmed, 3 not checked (two use three letters, one is `(x+1)2`, which the parser refuses on purpose) | `test_hardening_false_accusations.py::test_no_valid_move_is_judged_an_error` |
| The same valid moves as 20 whole solutions through `verify_steps` | 20 solutions | all `verified_correct` | `test_valid_chains_never_come_back_error_found` |
| Differential fuzzing: random expressions, equations and inequalities, rewritten (valid) or perturbed (one changed number, root or sign), printed in 3 styles (sympy ASCII, sympy LaTeX, student shorthand). Ground truth from an independent oracle (40-digit mpmath evaluation at 40 random points; brute-force truth tables at every real root, beside each root and at 30 random points). | 7,500 cases, seed 20261122 (2,500 each kind) | see the next table | `differential_fuzz.py` (by hand), fixed-seed slice in `test_hardening_fuzz.py` |

Fuzzing results after the fixes in section 3 (7,500 cases, under 3 minutes; every generated line parsed; identical counts on a repeat run). **0 false accusations in 4,087 equivalent pairs**; 0 silent passes in 3,413 non-equivalent pairs:

| Kind | Equivalent pairs: ok / unknown / **error** | Non-equivalent pairs: error / unknown / **ok** |
|---|---|---|
| Expressions | 1,249 / 1 / **0** | 1,244 / 6 / **0** |
| Equations | 1,407 / 0 / **0** | 1,085 / 7 / **1** (with a warning, see below) |
| Inequalities | 1,430 / 0 / **0** | 1,068 / 2 / **0** |

The one non-equivalent equation accepted as "ok" is accepted *with* the warning that the step "can add solutions":
`-x^2 + x - 4/3 = -4/3` followed by `-4/3 = -x^3 + x - 4/3`. The engine allows a new solution when the new equation
is a multiple of the old one (as when both sides are multiplied by `x + 1`). That is a missed mistake, not an
accusation; it is listed as a known gap below.

Before the fixes, the same run found **1 false accusation in 4,087 equivalent pairs** (`3 x 3 x (2 - 3x)`: one `x` was
read as a times sign), and 222 harder hand-written probe pairs found 8 more: 5 rounded or cut-off decimals and 3 lines with `1/2x` (section 3). After the fixes the probes' only `error` verdicts are the 2 probe pairs that really are wrong (a lost negative root; two inequalities that differ at x = 1).

## 2. Failure injection (R3: failures of different causes, handled safely)

| Case | Cause | What should happen | What actually happened | Test |
|---|---|---|---|---|
| Model down | Ollama not reachable (the real HTTP client pointed at a closed port) | Clear message + next step, no stack trace; typed checking still works | Photo: 503 `model_unavailable`, action "Start it with `ollama serve`". Health: `degraded`. Typed steps: 200 `error_found` with a template hint | `test_hardening_failures.py::test_model_down_real_client_closed_port` |
| Model slow | Every vision call takes 5 s, timeout set to 0.3 s | Give up quickly instead of hanging | 503 `model_timeout` after 4 calls (2 lines x 1 retry), the other lines skipped; about 1.4 s | `test_model_slow_every_line_times_out` |
| Bad model output | The model answers with non-JSON text every time | Clear error | 503 `model_bad_output` with a next step | `test_model_bad_output_on_every_call` |
| One line unreadable | One line's model call fails twice | Keep the rest | 200 `error_found`; the failed line is an editable empty step with a warning; the other lines are checked across it | `test_one_line_unreadable_keeps_the_rest` |
| Model dies mid-page | The model goes down after 2 of 4 lines | Keep what was verified | 200 `error_found` at step 2 kept; steps 3-4 `unknown` | `test_model_dies_mid_page_keeps_verified_error` |
| Hint model fails | Down, bad JSON, leaks the answer, or writes `9^9^9` | Keep the verified result, use a safe hint | 200 `error_found` in every case; template hint; warning `hint_fallback_template`; the corrected step never appears | `test_hint_failures_keep_the_verified_result[down,bad_output,leak,power_tower]` |
| Blurry / dark / tiny photo | Photo quality | Say what is wrong and how to retake | 200 `unreadable` with `image_too_blurry` / `image_too_dark` / `image_too_small`; the photo is returned for display; no model call | `test_bad_photos_get_a_clear_unreadable_answer[...]` |
| Blank page, desk texture, doodles | No math on the page | Say no math was found | 200 `unreadable`, `no_math_found` | same test |
| Corrupt / truncated / not an image | Broken file | Clean refusal | Truncated JPEG: 200 `unreadable`, `image_unreadable`. Corrupt header, text file renamed `.jpg`, PDF: 415 `image_unreadable` | same test, `test_empty_and_non_image_uploads` |
| GIF upload | Format accepted by the upload check | Decode it like any photo (first frame, on white); a broken GIF is a clean refusal | Still, animated and transparent GIFs are read; header-only and garbage GIFs: 200 `unreadable`, `image_unreadable` | `test_gif_upload_is_decoded_like_any_photo`, `test_broken_gif_is_a_clean_image_unreadable` |
| Oversized upload | 400 KB against a 100 KB limit | Refuse before decoding | 413 `image_unreadable` | `test_oversized_upload_is_413_before_decoding` |
| Upload cut off / interrupted | Body ends before the file's closing boundary; client disconnects mid-upload | Refuse, do not analyse half a photo | 400 "cut off" / 400 "interrupted" (before the fix: half a JPEG was analysed; a disconnect was an unhandled 500 with a logged traceback) | `test_cut_off_upload_is_rejected_not_analysed`, `test_upload_interrupted_by_the_client_is_a_clean_400` |
| 100 steps | Abuse / paste error | Refuse or cap | API: 422 `request_invalid`. Pipeline called directly: first 25 checked, warning `too_many_steps` | `test_too_many_steps`, `test_pipeline_caps_steps_when_called_directly` |
| 10,000-character step | Abuse | Refuse quickly | API: 422. Pipeline directly: that step "couldn't be checked" in under 2 s | `test_ten_thousand_character_step*` |
| Unicode and injection garbage | RTL marks, emoji, NUL bytes, `__import__(...)`, `{{7*7}}`, `<script>`, `\input{...}`, `9^9^9^9` | Never crash, never evaluate | 200 for all 16 pairs, no stack trace; the parser never evaluates input | `test_unicode_and_injection_garbage_never_500s` |
| Pathological algebra | A degree-150 equation sympy cannot finish | Stop at the time cap, never "wrong" | Both steps `unknown` (method `timeout`), report `cannot_verify`, 2.0 s with a 1 s cap; the stuck worker process is killed | `test_pathological_algebra_is_cut_off_by_the_step_timeout` |
| Concurrent requests | 3 photo checks at once | One model request at a time | All 200; at most 1 model call in flight | `test_concurrent_photo_requests_are_serialised` |
| Student presses Stop | Client disconnects during a 30 s model call | Stop the work, free the model | Analysis stopped in about 0.5 s; the next request runs at once (before the fix the whole run continued and later requests queued behind it; the test fails on the old code) | `test_client_disconnect_stops_the_analysis_and_frees_the_lock` |
| Shutdown / Ctrl-C | App lifespan ends; a real uvicorn process gets SIGINT | No leftover processes | All equivalence worker processes exit; no traceback | `test_app_lifespan_shutdown_stops_equivalence_workers`, `test_server_ctrl_c_leaves_no_worker_processes` |

## 3. Bugs this review found and fixed

| Severity | Bug | Fix | Regression test |
|---|---|---|---|
| High (false accusation) | Rounded or cut-off decimals were called wrong: `x = 2/3` then `x = 0.666`; `x/3 = 1` then `0.33x = 1` | `equivalence.py`: an answer cut off after its decimals, or a newly rounded coefficient within rounding size, is "unknown (may be rounded)"; `x = 3.6` for 3.5 and the lost root in `x = 1.414` are still errors | `test_rounded_or_cut_off_decimals_are_not_errors`, `test_real_decimal_mistakes_are_still_errors` |
| High (false accusation) | An error could rest on the parser's guess between two readings: `1/2x` (as (1/2)x), `x = 2,5` (as a list), `3 x 3 x (2-3x)` (an x as ×) | `equivalence.py`: such an error becomes "unknown" with a message asking the student to rewrite the line | `test_errors_resting_on_an_ambiguous_reading_become_unknown` |
| High (server hang) | The hint guard evaluated math in the model's hint with sympy inside the event loop; `9^9^9` or `10^10^10` blocked the whole server (killed after 20 s in a probe) | `hints/mathx.py` + `guard.py`: power towers and exponents over 1000 are rejected before any evaluation (under 1 ms) | `test_power_towers_are_rejected_without_evaluating_them` |
| Medium | A cancelled photo check kept the lock and the model busy for its full run | `api/routes.py`: the analysis is cancelled when the client disconnects (polled every 0.5 s, and checked before queued work starts) | `test_client_disconnect_stops_the_analysis_and_frees_the_lock` |
| Medium | A multipart body cut off mid-file was accepted and half a JPEG analysed; a mid-upload disconnect was an unhandled 500 | `api/uploads.py`: require the file part's closing boundary; map `ClientDisconnect` to 400 | `test_cut_off_upload_is_rejected_not_analysed`, `test_upload_interrupted_by_the_client_is_a_clean_400` |
| Medium | Real roots that sympy returns scaled (`2*CRootOf(...)`) crashed the checker into "internal error" | `equivalence.py`: evaluate them numerically | `test_scaled_cubic_roots_do_not_crash_the_checker` |
| Medium (usability) | `x = 3 + (-2)` was refused as a "margin note" | `parse.py`: a signed bracket after an operator is math; after an operand (`2x+3=7 (-3)`) it is still treated as a possible note | `test_signed_bracket_after_an_operator_is_math_not_a_note` |
| Low | Verbatim leak check matched `2x=1` inside `2x=11`, rejecting every hint that quoted the student's line (safe direction, but hints fell back to a generic sentence) | `guard.py`: token-boundary match; the sympy checks still catch real leaks | `test_hardening_guard_boundaries.py` |
| Low | Report said "correct" without mentioning that the starting line was unreadable; failed-line warnings could point past the step cap; oversized JSON was described as "a photo"; level-3 fallback hint text; empty `problem_text`; a shutdown-time warning in logs | small patches in `pipeline.py`, `api/security.py`, `equivalence.py` | `test_unread_starting_line_is_reported_as_not_checked`, `test_failed_line_warnings_only_point_at_reported_steps`, `test_oversized_json_body_is_not_described_as_a_photo` |

## 4. Known limits (not fixed)

- **Missed mistakes are possible by design.** When the engine is unsure it says "couldn't check this step" instead of
  "wrong". A step that gains a solution in a way that could come from multiplying both sides by an expression is
  accepted with a warning (see section 1).
- **Rounding:** abstaining on rounded values means a real slip that happens to be within rounding size of the right
  value (for example `x/4 = 2` then `0.24x = 2`) is "unknown", not "wrong".
- **Ambiguous lines:** `1/2x`, `x = 2,5` and `x^1/2` are read one way and flagged; a real mistake on such a line is
  "unknown" until the student rewrites it.
- **Typed `1. 2x+3=7`** (a problem number with a full stop) is refused in typed mode; the photo path strips it.
- **The hint guard is conservative:** it rejects some honest hints (any math it cannot parse or that is not in the
  student's lines); the fallback is always a template.
- **Waiting requests:** one analysis runs at a time. A queued request waits for the one ahead of it (each capped at
  600 s by `STEPCHECK_REQUEST_TIMEOUT_S`); a queued request whose client has left is skipped when its turn comes.
- **All failure tests use a scripted fake model.** The live model's own failure modes (for example a confident
  misreading) are measured in the evaluation, not here.

## 5. Photo path v2: misreadings are not accusations (photo-fix, 2026-11-23)

The v1 evaluation found that photos, not the checker, caused false accusations (EVALUATION.md section 0: 7 of 45
correct synthetic pages and 8 of 15 correct real photos flagged). Every one of them came from a misread line or a
bad line crop. Photo v2 adds an accusation gate (`src/stepcheck/gate.py`, design in ARCHITECTURE.md): a step read
from a photo is only called wrong when the disagreement cannot be explained by a misreading. Otherwise it is
shown as "I may have misread this line" with a "Fix this line" button, and the page gets no verdict.

| Check | Result | Test |
|---|---|---|
| Each v1 false-alarm pattern (misread digit, letter for a digit, split stacked fraction, hole punch read as `\frac{1}{2}`, misread exponent) | gated: `unknown` / `possible_misread`, never `error`, page not `verified_correct` | `tests/test_photo_gate.py` |
| Real slips on clean reads (wrong last line; a slip that carries through) | still `error_found` at the right step | same file |
| Typed steps and lines the student edited | never gated (the typed path is unchanged) | `test_typed_steps_are_never_gated`, `test_lines_the_student_confirmed_are_never_gated` |
| A clean-looking misreading that a whole-page reading does not share (v1: `\frac{x}{6}` read as `\frac{x}{66}`) | the accusation becomes "possibly misread" | `tests/test_pipeline_image.py::test_second_reading_that_disagrees_turns_an_accusation_into_possible_misread` |
| The whole-page reading agrees, or fails | the accusation stands (no lost detection from a failed call) | `test_second_reading_with_the_same_mistake_keeps_the_accusation`, `test_second_reading_that_fails_keeps_the_accusation` |
| An unchecked last line (`x ≈ 21`) or an approximate step anywhere | `cannot_verify`, never `verified_correct`; warning `approximate_step` | `test_unchecked_last_line_blocks_verified_correct`, `test_approximate_step_in_the_middle_is_unknown_and_blocks_a_correct_verdict` |
| A page that is not one chain of single-variable algebra (system of equations read line by line) | `cannot_verify` / `unsupported_problem_type`, steps shown unchecked | `test_out_of_scope_page_gets_no_verdict_even_when_each_line_parses` |

Measured trade-off (TUNED-ON data only, all of it seen while building v2; CIs in `docs/devlog/photo-fix.md`):

| Photo set | Correct pages flagged as wrong, v1 -> v2 | Pages with no verdict, v1 -> v2 | First wrong step found exactly, v1 -> v2 |
|---|---|---|---|
| dev split, 45 synthetic pages | 7/22 -> 0/22 | 3/45 -> 11/45 | 22/23 -> 20/23 |
| old test split, 90 synthetic pages (seen) | 7/45 -> 0/45 (and correct steps flagged before the real mistake 9/45 -> 0/45) | 6/90 -> 12/90 | 30/45 -> 37/45 |
| 18 real photos (AI-labelled, unverified) | 8/15 -> 0/15 | 9/18 -> 16/18 | 1/3 -> 1/3 |
| 13 real photos that must be refused | confident verdicts 3/13 -> 0/13 | | |

A fresh held-out split, generated after the freeze, is the honest check of these numbers.

Known limits of v2:

- **A misreading that both reads share is not caught.** Before an accusation stands, the accused line and its
  anchor are compared with one whole-page reading of the photo. When both readings make the same mistake (a
  messy `4` that looks like `9` in both), or the page reading cannot be matched to the lines, the accusation
  stands. When the line the accused step is compared with is misread cleanly, the student's later lines agree
  with the accused line, which is exactly what a real slip looks like, so only the second reading can catch it.
- **The whole-page reading can "correct" a real slip** (it sees the lines around it). Then a real mistake is
  shown as "I may have misread this line" instead of wrong: a missed detection, never a false one.
- **Extra time on pages with a mistake:** one more model call (about 12-15 s on the test machine) before a
  photo step is called wrong; pages where nothing is wrong pay nothing extra.
- **More "can't check" answers on photos.** A real mistake on a line that was read with a red flag, or whose
  later lines could not be read, is now "I may have misread this line" instead of "wrong" (a missed detection,
  never a false one). The student can fix the line and re-check without the model.
- **Gate signals are heuristics** chosen on development data (the dev split, the old test split and the real
  photos, all seen). The fresh held-out split is the honest check.
