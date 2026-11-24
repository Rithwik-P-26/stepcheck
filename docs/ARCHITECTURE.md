# Architecture

StepCheck turns a photo (or typed copy) of handwritten algebra into a `Report`: every step with a status, the first
wrong step, a diagnosis, and a hint. The core rule: **a model reads, sympy checks.** The language model transcribes
handwriting and phrases hints; it never decides whether a step is correct.

## Module map

| Module | Files | Job | Uses a model? |
|---|---|---|---|
| API | `src/stepcheck/api/`, `src/stepcheck/__main__.py` | FastAPI app, HTTP errors, mock mode, serves `web/` | no |
| Pipeline | `src/stepcheck/pipeline.py`, `src/stepcheck/gate.py` | `analyze_image()` and `verify_steps()`: runs the stages, keeps partial results; the accusation gate for photo steps | no (one whole-page re-read via Transcribe before a photo accusation) |
| Vision | `src/stepcheck/vision/` | `load_image` (decode, EXIF rotate, downscale), `assess_quality` (blur, brightness, size), `segment_lines` (one crop per line, fractions kept together) | no (OpenCV) |
| Transcribe | `src/stepcheck/transcribe/` | `transcribe_lines` (one call per crop) and `transcribe_full_image` (one call, fallback and baseline) | yes, vision |
| Math core | `src/stepcheck/mathcore/` | `parse_step` (LaTeX/unicode/ASCII to sympy), `check_step` (equivalence with a time cap), `diagnose` (error type by rules) | no (sympy) |
| Hints | `src/stepcheck/hints/` | `generate_hint` at levels 1 to 3, leak guard, template fallback | yes, text |
| Providers | `src/stepcheck/providers/` | `LLMProvider` interface, Ollama client, `FakeProvider` for tests, registry | it is the model client |
| Contracts | `src/stepcheck/schemas.py`, `errors.py`, `config.py`, `mathcore/types.py` | wire types, error type, settings, internal math types | no |
| Frontend | `web/` | upload/camera, editable transcript, results view with highlight overlay, KaTeX | no |
| Evals | `evals/gen`, `evals/render`, `evals/harness` | generate labelled solutions, render synthetic handwriting, measure | harness calls the pipeline and baselines |

The exact function signatures are listed in `SPEC.md` section 2.

## Data flow

```mermaid
flowchart TD
    subgraph Browser["Browser (web/)"]
        U1[Photo upload / camera]
        U2[Typed steps]
        U3[Edit a misread line]
        R[Results view:<br/>overlay, step list, diagnosis, hint]
    end

    U1 -->|POST /api/analyze/image| L[vision.load_image]
    L --> Q[vision.assess_quality]
    Q -->|too blurry / dark / small| UNR[Report status=unreadable]
    Q --> S[vision.segment_lines<br/>line crops + bboxes]
    S --> T["transcribe.transcribe_lines<br/>(vision model, one call per line)"]
    S -.->|no lines / ablation| TF["transcribe.transcribe_full_image<br/>(one call, no bboxes)"]
    T --> SC[mathcore.scope.classify_scope<br/>whole page in scope?]
    SC -->|system, notes, scribbles| OOS[Report status=cannot_verify<br/>steps shown, editable]
    SC --> V
    TF --> V

    U2 -->|POST /api/analyze/steps| V
    U3 -->|POST /api/analyze/steps<br/>edited text + original bboxes,<br/>no vision re-run| V

    subgraph Verify["pipeline.verify_steps (no model)"]
        V[mathcore.parse_step per line] --> C["mathcore.check_step<br/>step i vs nearest earlier parsed, non-error step"]
        C --> G["gate.assess (photo lines only)<br/>could it be a misreading?"]
        G -->|yes| PM[step unknown: possible_misread]
        G -->|no| SR["second reading (whole page)<br/>still a mistake?"]
        SR --> D[mathcore.diagnose<br/>first error only]
    end

    D --> H["hints.generate_hint<br/>(text model) + sympy leak guard"]
    H -->|LLM fails or leaks| HT[template hint + warning]
    H --> REP[Report]
    HT --> REP
    C -->|no error| REP
    UNR --> R
    OOS --> R
    REP --> R
```

## Contracts

- **Wire types:** `src/stepcheck/schemas.py`. `Report` is the single response shape for both endpoints and every
  domain outcome. `StepResult.status` is `given` (step 0), `ok`, `error` or `unknown`. `Report.status` is
  `verified_correct`, `error_found`, `cannot_verify` or `unreadable`. `BBox` is normalized 0..1 against the
  downscaled image returned in `Report.image`.
- **Errors:** `src/stepcheck/errors.py`. Every expected failure is a `StepCheckError(code, message, user_action=...)`;
  the codes are the `ErrorCode` literal in `schemas.py`, and the frontend switches on them.
- **Internal math types:** `src/stepcheck/mathcore/types.py` (`ParsedStep`, `EquivalenceResult`).
- **Settings:** `src/stepcheck/config.py`, table in [SETUP.md](SETUP.md#5-settings-environment-variables).
- **HTTP API:** `GET /api/health`, `POST /api/analyze/image`, `POST /api/analyze/steps`, `GET /api/mock/{name}`
  (mock mode only). Domain outcomes, including `cannot_verify` and `unreadable`, return 200 with a `Report`.

Step rules (from `SPEC.md`): step 0 is the problem line. Each later step is compared with the nearest earlier step that
parsed and was not an error. The first `error` wins. `unknown` steps never become errors. `verified_correct` needs at
least one checked pair, no error, and fewer than half the pairs unknown.

## Design decisions and trade-offs

**Verifier before LLM.** Correctness is decided by sympy: symbolic simplification, numeric sampling at random points,
and solution-set comparison for equations and inequalities. The model is never asked "is this right?". Benefit: no
confident wrong verdicts from a model, and every verdict has a reason (`method`, `detail`). Cost: only the supported
scope can be checked; anything else returns `cannot_verify`. The eval harness runs an LLM-only judge as a baseline to
measure the difference. Result on 240 fresh typed cases (FRESH split `heldout2`, synthetic; `docs/EVALUATION.md`
A3.2):

| Who decides | Whole case right | First wrong step found (of 135) | Correct work flagged as wrong (of 105) |
|---|---|---|---|
| sympy verifier (product, typed) | 240/240 (100%) | 135 | 0 |
| `gemma4:12b` judging alone, direct answer | 156/240 (65.0% [58.8-70.4]) | 57 | 6 |
| `gemma4:12b` judging alone, short reasoning first | 183/240 (76.2% [70.8-81.7]) | 80 | 2 |

Paired McNemar on whole case: p = 1.0e-25 (direct) and 1.4e-17 (reasoning). The gain is in finding and locating
mistakes; the model judge was already cautious about accusing correct work. Caveat: the typed cases are templated
algebra that sympy can check by construction, so 100% is a ceiling for this kind of input, not a real-world rate.

**Per-line crops instead of the whole image.** The page is segmented with OpenCV and each line is sent to the vision
model separately. Benefits: each transcribed step comes with its own bounding box, so the error can be highlighted on
the photo; the model reads a small focused image; one bad line does not spoil the rest. Costs: one model call per line
(slower), and segmentation can split or merge lines (stacked fractions are the hard case). Whole-image transcription
(`mode=full`) is kept as a fallback and as an ablation baseline. Measured on the same 90 fresh synthetic pages
(FRESH split `heldout2`; `docs/EVALUATION.md` A3.1):

| Mode | Whole case right | First wrong step exact (of 46) | False alarms (of 44) | No verdict | Steps read exactly | Latency p50 / p95 |
|---|---|---|---|---|---|---|
| per-line crops + gate (**product**) | 67/90 (74.4% [64.4-83.3]) | 35 | 3 | 17/90 | 337/387 (87.1%) | 37.5 / 76.1 s (idle machine) |
| whole page in one call (`mode=full`) | 79/90 (87.8% [81.1-94.4]) | 42 | 2 | 6/90 | 357/387 (92.2%) | 14.9 / 24.7 s (light parallel load) |

**The measured trade-off goes against this choice on accuracy:** the whole-page read was right more often (paired
McNemar p = 0.017, as in v1 with p = 0.015), read more steps exactly and was faster (the latencies were taken under
different load, so compare them loosely). The product still uses per-line crops because they give each step its own
box on the photo, which the whole-page mode does not reliably have, and the code was frozen before this fresh run.
The whole-page read is used as the second reading before any photo accusation (below).

**Verdict gating on photos (photo path v2).** On a photo, sympy compares the model's *reading* of two lines,
not the student's writing, and a misread line looks exactly like a wrong step. The v1 evaluation traced every
photo false alarm to a misreading or a bad line crop, never to sympy. So `src/stepcheck/gate.py` sits between
the checker and the verdict: before a step that was read from a photo is marked `error`, it asks whether the
disagreement could come from a misreading, and if so the step becomes `unknown` (`method="possible_misread"`,
`low_confidence=True`, warning `possible_misread`), it never becomes the anchor, and the page cannot be
`verified_correct` either (`cannot_verify`, code `parse_failed`, with "check what I read" as the next action).
The signals, all cheap and all from what is already on the page: a later line of the student's follows from the
anchor but not from the accused line ("island"); the accused line or its anchor was read with a red flag
(confidence < 0.6); the line below looks like half of a split stacked fraction; every line after it is
unreadable. If the next line follows from the accused line as read, that outweighs a shaky read of it and the
fragment rule. An accusation that survives the gate is double-checked once against a whole-page reading of
the photo (one extra model call, only on pages where a step is about to be called wrong): if that reading of
the accused line or its anchor differs and no longer shows a mistake, the differing line is marked shaky and
the gate runs again. A whole-page reading can "correct" a real slip, which then becomes "possibly misread":
a missed detection, never a false one. Typed steps (no confidence) and lines the student edited (the web app
sends confidence 1) are never gated, so the typed path is unchanged. Separately, an unchecked last line (for
example `x ≈ 21`) or an approximate step anywhere can no longer produce `verified_correct`, and before any
step is checked the whole page goes through a scope check (`mathcore/scope.py`: systems of equations,
lecture notes, number sentences with scribbles) so an out-of-scope page is refused instead of judged. Cost:
more photo pages end with "I may have misread this line" instead of a verdict; the tuning-time trade-off and the
designs that were tried and dropped (a second read from a plain crop of the two lines, whole-image
agree-or-flag on every page) are in `docs/devlog/photo-fix.md`. On the 90 fresh synthetic pages
(`docs/EVALUATION.md` A3.6) the gate caused 10 of the 17 no-verdict pages, and the gated line was in fact misread
every time; 6 of those 10 pages had a real mistake that then got no verdict. Gaps the fresh run found: an unchecked
step that is not the last line let a page with a mistake pass as `verified_correct` (1 of 46 pages with a mistake;
**patched in v2.1, after the held-out run**: on a photo page any unchecked step now blocks `verified_correct`,
switch `gate.CONFIG.unchecked_step_blocks_correct`; typed pages keep the warning-only behaviour; the held-out numbers
are for v2, and a replay of the stored step statuses says the patch turns 3 of the 33 fresh "correct" verdicts into
"no verdict"); split fractions and phantom fraction lines caused 3 of the 6 wrong verdicts (not fixed); confident
digit misreads (no red flag) are invisible to the gate and caused 2 (not fixed).

**Leak-guarded hints.** Hint levels 1 (where to look) and 2 (which rule) must not give away the answer. After the model
writes a hint, a guard uses sympy to check whether the hint contains the corrected step or the final answer. If it
does, or the model fails, a template hint written from the diagnosis is used instead (`Hint.source = "template"`,
`leak_check_passed` recorded). Level 3 is the explicit "show me the corrected step".

**Error type by rules, not by the model.** `diagnose` compares the two parsed steps (for example, the next step matches
the previous one with a sign flipped, or with distribution applied to only the first term) and returns an `ErrorType`
with a short title and explanation. The model only rewords this into a hint.

**Local model.** Gemma 4 12B in Ollama: free, no account, private (photos stay on the machine), works offline, one
model for both vision and text. Costs: about 7.6 GB download, needs enough RAM, slower than hosted models, the first
request includes model load time, and a small model misreads more.

| Model | Runs | Licence, size | Cost | Measured |
|---|---|---|---|---|
| `gemma4:12b` (**product**) | locally in Ollama, offline | Apache-2.0; 11.9B parameters, Q4_K_M, 7.6 GB on disk; vision and text | $0 | typed (sympy decides): 240/240; photo, FRESH synthetic: 67/90 whole case, 3/44 false alarms, p50 37.5 s / p95 76.1 s per page (Apple M5, 24 GB, idle, hint off) |
| `gemma4:31b-cloud` | Ollama's cloud | 32.7B, BF16 (per Ollama) | needs payment | not measured: one test request returned HTTP 402; photos would leave the machine |
| Claude (Opus, blind subagents) | Anthropic's servers | proprietary | paid API | benchmark reader only, never in the product: 166/166 fresh synthetic lines read exactly; sympy on its lines 40/40 pages right vs 26/40 for the product on the same pages (McNemar p = 0.0001) |

There is no measured comparison between two product candidates: the only other candidate (the cloud model) needed
payment. The Claude benchmark says the verifier is not the bottleneck (with a perfect reading it made no mistake);
the reader is. A stronger reader would mean a paid service and photos leaving the machine, which the project rules
out. Sources: `docs/EVALUATION.md` sections 4.1, A2, A3.3.

**Timeouts and partial results.** Every model call has a hard timeout (`STEPCHECK_LLM_TIMEOUT_S`) and limited retries.
Each sympy check has a wall-clock cap (`STEPCHECK_STEP_TIMEOUT_S`); over the cap the step is `unknown`. If one line
fails to transcribe it is marked and the rest continue. If the hint fails, the report still comes back with a template
hint and a warning. `cannot_verify` reports still include the steps so the student can edit and re-check.

**Editable transcript.** The student can fix a misread line and re-check. The re-check sends the edited text plus the
original bounding boxes to `/api/analyze/steps`, so the highlight still lands on the photo and the vision model is not
run again.

## Failure handling

Checked on 2026-11-23 against `src/stepcheck/pipeline.py`, `src/stepcheck/api/routes.py`, `api/uploads.py`,
`api/errors.py` and `api/deps.py`. A domain outcome is HTTP 200 with a `Report` whose `error` is an `AppError`; a
request or server problem is an HTTP error with the body `{"error": AppError}`. The frontend (`web/js/api.js`) shows
`AppError.message` and `AppError.user_action` in both cases (with a fallback message per HTTP status if the body has
none), so there is always a next step. The tests named below are the R3 cases (failures of different causes); the
measured results are in [RELIABILITY.md](RELIABILITY.md) section 2.

| Error code | Typical cause | What the user sees | Tests |
|---|---|---|---|
| `image_unreadable` | bytes are not a JPEG, PNG, WebP or GIF (HEIC gets its own message); empty file; larger than `STEPCHECK_MAX_IMAGE_BYTES`; a known format that will not decode (truncated, corrupt, too many pixels, absurd shape) | not an image: HTTP 415; empty: HTTP 400; too large: HTTP 413, before decoding (all `{"error": ...}`). Decoding fails: report `unreadable`. Every message asks for a JPEG or PNG photo, or a smaller one | `tests/api/test_api_upload.py`; `tests/hardening/test_hardening_failures.py` (`test_empty_and_non_image_uploads`, `test_oversized_upload_is_413_before_decoding`, `test_broken_gif_is_a_clean_image_unreadable`); `tests/vision/test_vision_preprocess.py` (`test_truncated_jpeg_is_unreadable`, `test_rejects_decompression_bomb`) |
| `image_too_small` / `image_too_blurry` / `image_too_dark` | quality check failed (`vision/quality.py`) | report `unreadable`, the photo returned for display, no model call: retake closer, steadier or in better light. Further issues are listed as warnings | `tests/vision/test_vision_quality.py`; `tests/hardening/test_hardening_failures.py::test_bad_photos_get_a_clear_unreadable_answer`; `tests/test_pipeline_image.py::test_api_blurry_upload_is_200_unreadable` |
| `no_math_found` | no line crops found, or nothing read as math | report `unreadable`: retake the photo, or type the steps. (When the page-level scope check finds no math line among what was read, the same code comes with `cannot_verify` and the lines shown.) | `tests/test_pipeline_image.py` (`test_doodles_with_nothing_read_is_no_math_found`, `test_doodles_read_as_squiggles_is_no_math_found`); `test_bad_photos_get_a_clear_unreadable_answer` |
| `unsupported_problem_type` | typed: the first line is out of scope (trig, calculus, ...) or most lines are; photo: mostly words (a word problem), or the page check (`mathcore/scope.py`) finds a system of equations, lecture notes or similar | report `cannot_verify` with the steps still shown and editable; no step is marked wrong | `tests/test_pipeline.py` (`test_cannot_verify_cases_return_steps`, `test_many_out_of_scope_lines_is_unsupported`); `tests/test_pipeline_image.py` (`test_word_problem_photo_is_unsupported`, `test_api_word_problem_is_200_cannot_verify`, `test_out_of_scope_page_gets_no_verdict_even_when_each_line_parses`); `tests/mathcore/test_scope.py` |
| `too_few_steps` | only one line (typed, or one math line on a photo) | report `cannot_verify`: add the next line of working | `tests/test_pipeline.py::test_cannot_verify_cases_return_steps`; `tests/test_pipeline_image.py::test_single_math_line_is_too_few_steps` |
| `parse_failed` | too many lines could not be read as math; half or more of the pairs `unknown`; the last line or an approximate step could not be checked; on a photo, a step that may be a misreading (`gate.py`) | report `cannot_verify`; the affected lines are flagged with a reason so the student can fix them and re-check | `tests/test_pipeline.py` (`test_many_unparsable_lines_is_parse_failed_with_reasons`, `test_exactly_half_unknown_is_not_verified`); `tests/test_photo_gate.py`; `tests/mathcore/test_parse_colon_approx.py` |
| `model_unavailable` | Ollama not running or model not pulled | typed steps: normal report, template hint, warning `hint_fallback_template` (also seen live on 2026-11-23 with Ollama unreachable). Photo: HTTP 503 with "start Ollama" or "type the steps"; if the model goes down mid-page, the lines already read are kept and the rest are marked. `/api/health` says `degraded` | `tests/hardening/test_hardening_failures.py` (`test_model_down_real_client_closed_port`, `test_model_dies_mid_page_keeps_verified_error`, `test_hint_failures_keep_the_verified_result`); `tests/test_pipeline_image.py` (`test_api_vision_down_is_503`, `test_model_going_down_mid_page_keeps_partial_result`) |
| `model_timeout` | model too slow (first load, low memory) | one line: that line becomes an empty editable step with warning `line_transcription_failed`, the rest are checked; every line: HTTP 503; hint: template hint and a warning; whole request over `STEPCHECK_REQUEST_TIMEOUT_S` (600 s): HTTP 503. Whole-page mode (`mode=full`) has no partial result: HTTP 503 | `tests/hardening/test_hardening_failures.py::test_model_slow_every_line_times_out`; `tests/test_pipeline_image.py::test_one_line_failing_keeps_the_rest`; `tests/test_pipeline.py::test_slow_hint_times_out_and_keeps_result`; `tests/api/test_api_pipeline.py::test_pipeline_timeout_is_503` |
| `model_bad_output` | model answered in the wrong shape after a retry | as for `model_timeout` | `tests/hardening/test_hardening_failures.py` (`test_model_bad_output_on_every_call`, `test_one_line_unreadable_keeps_the_rest`) |
| `request_invalid` | malformed or abusive request | `{"error": ...}` with HTTP 400 (malformed, cut-off or interrupted upload, no `file` field), 404 (unknown `/api/` path; `/api/mock/*` outside mock mode), 415 (not `multipart/form-data`) or 422 (bad JSON, too many or too long steps, bad `hint_level` or `mode`) | `tests/api/test_api_upload.py`; `tests/api/test_api_pipeline.py` (`test_bad_steps_request_is_422`, `test_invalid_json_is_422`); `tests/hardening/test_hardening_failures.py` (`test_too_many_steps`, `test_cut_off_upload_is_rejected_not_analysed`) |
| `internal_error` | a bug; the pipeline cannot be loaded; the client disconnected | HTTP 500 with a generic message and never a stack trace; HTTP 503 when the pipeline module is missing or the check was stopped because the connection closed | `tests/api/test_api_pipeline.py` (`test_pipeline_exception_becomes_internal_error_without_trace`, `test_pipeline_missing_is_503`); `tests/hardening/test_hardening_failures.py::test_unicode_and_injection_garbage_never_500s` |

A step that sympy cannot decide in time is not an error code: it gets status `unknown` (method `timeout`) with a plain
`detail`, and never `error` (`tests/hardening/test_hardening_failures.py::test_pathological_algebra_is_cut_off_by_the_step_timeout`).

## How to extend

**Add a math category** (for example, systems of equations):

1. `mathcore/parse.py`: make `parse_step` recognise the new form (or return `kind="unsupported"` with a reason).
2. `mathcore/equivalence.py`: add a `check_step` method for it, keeping the time cap and "unknown, never error" when
   undecidable.
3. `mathcore/diagnose.py`: add detection rules. New error types need a change to `ErrorType` in `schemas.py`, which is
   a contract change for the frontend too.
4. Remove it from the "unsupported" list so it no longer returns `unsupported_problem_type`.
5. `evals/gen/`: add a generator for the category with known first errors, then run `make eval-dev`.
6. Add table-driven tests in `tests/mathcore/`.

**Add a model provider** (for example, another local runtime):

1. Subclass `LLMProvider` in `src/stepcheck/providers/` and implement `generate()` (prompt, optional images and JSON
   schema, hard timeout) and `health()`. Raise `ProviderError` with `model_unavailable`, `model_timeout` or
   `model_bad_output`.
2. Register it in `providers/registry.py` so `get_provider(role)` can return it from settings.
3. Test it with recorded responses; unit tests elsewhere keep using `FakeProvider`.
4. Keep the project rule: it must be free and need no account or key.
