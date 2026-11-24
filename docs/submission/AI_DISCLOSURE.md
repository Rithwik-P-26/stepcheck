# AI disclosure

The Devpost rules ask every entry to disclose its use of AI accurately and to separate the team's own work from
pre-existing tools and services. StepCheck used AI in three separate ways, kept apart here.

| | (a) Inside the product | (b) To build the product | (c) Only to benchmark it |
|---|---|---|---|
| What | Gemma 4 12B (`gemma4:12b`) through Ollama | Claude Code (Anthropic) and its subagents | Claude subagents as a blind reader; one attempted call to `gemma4:31b-cloud` |
| Runs where | on the student's computer, offline | on the developer's machine, calling Anthropic's service | developer's machine / Anthropic's service / Ollama's cloud (refused) |
| Cost to the user | $0 | none (development only) | none |
| Ships with StepCheck | yes (downloaded by the user) | no | no |

## (a) AI inside the product

- **Model:** Gemma 4 12B, Ollama tag `gemma4:12b`, digest `4eb23ef187e2…`, 11.9B parameters, Q4_K_M, 7.6 GB on disk,
  licence Apache-2.0 (from `ollama show gemma4:12b`, recorded in `docs/EVALUATION.md` Part B section 1).
- **Runtime:** Ollama on the user's own machine at `http://localhost:11434`. Free, no account, no API key, works
  offline after the one-time download.
- **Its two jobs:**
  1. Transcribe each line crop of the photo (or the whole page in the fallback mode) into math text. Since v2, when
     a photo step looks wrong, the model also reads the whole page once as a second opinion before the step may be
     called wrong (`src/stepcheck/gate.py`); it still does not judge the math.
  2. Word a hint from a diagnosis that the rule-based code already produced.
- **What it does not do:** decide whether a step is right or wrong (sympy does), choose the mistake type
  (hand-written rules do), or write the level-3 corrected step (always from a template)
  (`docs/ARCHITECTURE.md`, `docs/devlog/hints.md`).
- **Settings:** temperature 0, `think` off, `num_ctx` 8192, 90 s timeout per call, 1 retry on transient errors
  (`docs/EVALUATION.md` Part B section 1; unchanged in v2, Part A section A2).
- **Guard on its output:** levels 1 and 2 of every hint pass a sympy leak check; a hint that contains the corrected
  step or the answer, or fails in any other way, is replaced with a template hint (`src/stepcheck/hints/guard.py`).
- **Claude is never part of StepCheck.** No Claude model, API or key is used at run time.
- **One opt-in exception the user would have to choose:** Ollama also offers cloud models (names ending in `-cloud`).
  If a user sets `STEPCHECK_VISION_MODEL` or `STEPCHECK_TEXT_MODEL` to one, their images or steps go to Ollama's
  servers. The defaults are local (`README.md` "Cost and privacy").

## (b) AI used to build StepCheck

**Tool.** Claude Code (Anthropic's coding agent), using parallel subagents. Model: [OWNER: confirm the exact Claude
model name(s) shown in your Claude Code session, for example in `/model` or `/status`].

**How it was organised.** A lead session wrote the build contract (`SPEC.md`: data types, function signatures,
file ownership, honesty rules), then one subagent per module built its part in parallel (wave 1), and later agents
integrated, reviewed and evaluated (wave 2). Roles from `SPEC.md` section 6:

| Role | What the AI produced | Its log |
|---|---|---|
| core-api | FastAPI server, upload handling, security headers, mock mode | `docs/devlog/core-api.md` |
| math-parse | text/LaTeX → sympy parser (no `eval`) | `docs/devlog/math-parse.md` |
| math-equiv | step-equivalence checker with a time cap | `docs/devlog/math-equiv.md` |
| error-diagnosis | rule-based mistake naming | `docs/devlog/error-diagnosis.md` |
| vision-segment | image loading, quality checks, line segmentation (OpenCV, no ML) | `docs/devlog/vision-segment.md` |
| providers | Ollama client, fake model for tests | `docs/devlog/providers.md` |
| transcription | line-reading prompts and clean-up | `docs/devlog/transcription.md` |
| hints | hint generation, leak guard, templates | `docs/devlog/hints.md` |
| frontend-core, frontend-results | web page, tool, results view | `docs/devlog/frontend-core.md`, `frontend-results.md` |
| problem-gen | 360 synthetic solutions with labelled mistakes + independent validator | `docs/devlog/problem-gen.md` |
| handwriting-render | synthetic handwriting pages from open-licence fonts | `docs/devlog/handwriting-render.md` |
| eval-harness | evaluation harness and metrics | `docs/devlog/eval-harness.md` |
| docs-setup | README, setup and architecture docs, run script | `docs/devlog/docs-setup.md` |
| real-photos | the 18 real-photo test crops, 13 real failure photos, and their labels | `docs/devlog/real-photos.md` |
| pipeline | wiring all modules together | `docs/devlog/pipeline.md` |
| hardening-review | failure-injection, fuzzing, bug fixes, `docs/RELIABILITY.md` | `docs/devlog/hardening-review.md` |
| ui-polish | design fixes after browser checks | `docs/devlog/ui-polish.md` |
| experiments | the independent v1 evaluation, `docs/EVALUATION.md` Part B | `docs/devlog/experiments.md` |
| photo-fix (after v1) | the misread gate and whole-page second reading, tuned on seen data | `docs/devlog/photo-fix.md` |
| robustness-fixes (after v1) | `:` as division, binder holes, stacked fractions, page scope check | `docs/devlog/robustness-fixes.md` |
| eval-hygiene (after v1) | stratified sampling, the fresh-split generator, side-by-side reports | `docs/devlog/eval-hygiene.md` |
| second evaluation (v2) | the independent re-test on the fresh split `heldout2`, `docs/EVALUATION.md` Part A; it built neither the product nor the fix | `evals/results/v2/DEVLOG_v2.md` |
| submission | this folder (`docs/submission/`): drafts of the Devpost text, video script, checklists | this file |

**Skills and tools the agents used** (from the devlogs):

- `design-taste-frontend`: page structure, palette and type deal, design tokens, and its browser checks
  (`copy-lint`, `layout/check`, `consistency`, `perf`, `gate`) run in a local Chrome for Testing
  (`docs/devlog/frontend-core.md`, `docs/devlog/ui-polish.md`). Its kit was copied into `web/assets/`.
- `code-review`: run on `src/stepcheck/api` and `pipeline.py`. The `security-review` skill needs a git branch diff, so
  the security review was done by hand instead (`docs/devlog/hardening-review.md`).
- Built-in browser tools to drive the UI in mock and real mode and take the screenshots in `docs/media/ui/`.

**What was generated vs what a person reviewed.**

- **Generated by AI:** almost all code under `src/`, `web/` (except the third-party kit, fonts and KaTeX), `evals/`
  and `tests/`; all docs including this file; the synthetic data (by AI-written generator and renderer code); the
  real-photo labels (see below).
- **Checked by AI (not a human check):** every agent ran tests and logged real outcomes, and separate agents reviewed
  and evaluated others' work. These logs are evidence of testing, but they are not the human review the A4 rubric item
  asks for.
- **Checked by the owner:** [OWNER: list what you actually reviewed, from `A4_HUMAN_REVIEW.md`. If a part was not
  reviewed by you, say so. Do not claim a review that did not happen.]
- **Owner decisions recorded in the repo:** the owner chose the size of the "thinking mode" baseline run and paused
  all model work for about 25 minutes when the laptop overheated (`docs/EVALUATION.md` Part B sections 3 and 4.2).

**Submission text.** The drafts of the Devpost answers and the video script in this folder were written by a Claude
agent from the repo's own files. [OWNER: say that you reviewed and edited them, once you have.]

## (c) AI used only for benchmarking (not in the product, not to build it)

- **Blind reference reader.** To separate "reading" errors from "checking" errors, 40 held-out synthetic pages were
  copied under random names and given to 4 fresh Claude subagents (10 each) with no labels, case ids or project
  description. Their transcriptions were scored with StepCheck's own scorer and checker
  (`evals/results/reference_reader/`, `docs/EVALUATION.md` Part B section 4.3). The same was done again for v2 on 40
  fresh pages of `heldout2` with 4 new subagents, told not to judge the math this time
  (`evals/results/v2_reference/REFERENCE_V2.md`, `docs/EVALUATION.md` Part A, A3.3). This is an upper bound for
  reading tidy synthetic pages only.
  The real photos were **not** sent, because their labels were written by Claude, so a Claude reader would not be an
  independent check.
- **Cloud model check.** One one-line request to `gemma4:31b-cloud` through Ollama returned **HTTP 402** ("add usage
  credits or subscribe"). It was not retried, no account was created, nothing was paid, and no comparison arm exists
  (`evals/results/cloud_model_check.txt`).

## What AI labelled, and its status

- **Real-photo labels:** the transcription and verdict for all 18 real test crops, and the expected outcome for all
  13 real failure photos, were written by Claude from looking at the photos. A plain-sympy script confirmed the
  labels are internally consistent (`uv run python -m evals.real.verify_labels`: 18 rows, all consistent), but that
  only checks the math in the labels, not whether the transcription matches the photo.
  **They are unverified until the owner ticks `evals/data/real/REVIEW.md`** (currently 0 of 31 boxes ticked). Every
  real-photo number in the submission must say "AI-labelled, not human-verified" until then. The v2 photo fix was
  also tuned on these photos, so their v2 numbers are development numbers, not estimates.
- **The photo selection** (20 sources kept from about 650 thumbnails screened) and licence checks were also done by
  the AI; attribution is in `evals/data/real/ATTRIBUTION.md`.
- **Synthetic labels** come from the generator itself (it injects one known mistake) and, for the first set, were
  re-checked by an independent validator that does not import StepCheck: 360 cases, 0 invalid
  (`docs/devlog/problem-gen.md`). The fresh v2 set (`evals/data/heldout2`, 360 cases) comes from the same generator
  with a new seed (`evals/data/heldout2/README.md`). These are not AI judgements, but the generator code was
  AI-written.

## Third-party, non-AI parts (for the team-contribution question)

Listed with licences in `README.md` "Credits and licences" and, file by file, in `docs/LICENSES.md`: Ollama, SymPy,
FastAPI/Starlette/Uvicorn, Pydantic, HTTPX, python-multipart, OpenCV, NumPy, SciPy, Pillow, Matplotlib, KaTeX,
pytest and friends, the OFL handwriting fonts (synthetic data only), the Funnel Display, Funnel Sans and DM Mono
interface fonts (OFL), six Lucide icons (ISC), and the design-taste-frontend kit copied into `web/assets/`. **The
kit has no licence file in the repo and its redistribution rights are unclear** (`docs/LICENSES.md`, red flag 1):
the owner decides before publishing. See `SUBMISSION_CHECKLIST.md` and `OWNER_TODO.md`.

## Sponsor tools

None of the sponsor tools listed on the Devpost page (Adaption, AoPS, Dealkata, Prune, Active IT Prep, Momen) was
used to build, test or run StepCheck. See `SPONSOR_NOTES.md`.
