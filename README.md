# StepCheck

StepCheck is for students who work through algebra homework by hand and want to know whether their working holds
up. Most homework apps solve the problem and show the answer. That tells you *that* you were wrong, not *where*, and
it takes away the chance to fix the mistake yourself. StepCheck reads a photo (or typed copy) of your own working,
checks every step against the one before it, marks the first wrong step on your photo, names the kind of mistake,
and gives a hint instead of the answer. It runs on your own computer, costs nothing, and does not upload your work.

**[OWNER: TODO(submission) add the demo video link and the Devpost link here, plus 1-2 screenshots of a highlighted
error.]**

## How it works

A vision model reads, sympy checks: **the language model never decides whether math is right.**

1. The photo is cleaned up (rotation, size, contrast) and checked for blur, darkness and size.
2. The page is split into one crop per line of working.
3. A local vision model (Gemma 4 12B through Ollama) transcribes each line crop into math text. Lines it is unsure
   about are marked so you can check them.
4. You can correct any misread line, then re-check. Re-checking does not run the vision model again.
5. [sympy](https://www.sympy.org) checks that each step is equivalent to the step before it (same expression value,
   or same solution set for equations and inequalities). If it cannot decide in time, the step is "unknown", never
   "wrong".
   **Photo path v2:** on a photo, sympy compares what the model *read*, so before a photo step is called wrong
   StepCheck checks that the disagreement cannot be a misreading (for example, your next line agrees with the line
   above it, or the line was read with a red flag, or a fraction looks split in two). If it could be, the line is
   marked "I may have misread this line" and the page gets no verdict until you check it. An accusation that survives
   these checks is double-checked once against a second reading of the whole page before it is shown. A page that is not one
   chain of algebra in one unknown (a system of equations, lecture notes) is refused instead of judged.
6. The first wrong step is classified (sign error, distribution error, exponent rule, ...) by rules, not by the model.
7. The model writes a hint. Before it is shown, a sympy-based guard rejects hints that contain the corrected step or
   the final answer, and falls back to a template hint.

```mermaid
flowchart LR
    A[Photo] --> B[Preprocess and<br/>quality check]
    B --> C[Split into<br/>line crops]
    C --> D["Read each line<br/>(Gemma 4 vision, local)"]
    D --> E[Editable transcript]
    T[Typed steps] --> E
    E --> F["Parse to sympy"]
    F --> G["Check each step vs the previous one<br/>(sympy, no LLM)"]
    G --> H[First wrong step +<br/>rule-based diagnosis]
    H --> I["Hint<br/>(Gemma 4, leak-guarded)"]
    I --> J[Report: highlight on photo,<br/>diagnosis, hint]
```

More detail: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Quickstart

Prerequisites: macOS or Linux, [uv](https://docs.astral.sh/uv/) (installs the right Python for you), and
[Ollama](https://ollama.com). About 8 GB of free disk for the model. Developed and tested on an Apple Silicon Mac
with 24 GB RAM; other setups are untested. Step-by-step install and troubleshooting: [docs/SETUP.md](docs/SETUP.md).

**[OWNER: TODO(submission) replace `<repo-url>` below with the public GitHub URL.]**

```sh
# 1. get the code
git clone <repo-url> stepcheck && cd stepcheck

# 2. install the local model (about 7.6 GB) and make sure Ollama is running
ollama pull gemma4:12b

# 3. install Python dependencies
uv sync

# 4. start the app (or: scripts/run.sh, which checks Ollama and the model first)
uv run python -m stepcheck
```

Then open http://127.0.0.1:8000.

`make help` lists shortcuts for all of these (`make setup`, `make run`, `make test`, ...).

**[OWNER: TODO(submission) run the fresh-clone test with the real model (`docs/submission/SUBMISSION_CHECKLIST.md`
step 9), then delete this note. So far only checked on 2026-11-23 in the working copy, without the model:
`scripts/run.sh --check` passes in mock mode and `python -m stepcheck` serves the page and the API; steps 1-3 (clone,
model pull, `uv sync` from scratch) were not run.]**

## Try it in 30 seconds

**Typed steps (sympy does the checking; works even without the model, with a template hint).**
Open the **Type steps** tab and enter one step per line:

```text
2(x+3)=14
2x+3=14
2x=11
x=11/2
```

The second line is wrong (the 2 was not multiplied into the 3), so StepCheck marks it as the first error and names
it a distribution error.
The same check from the command line, with the app running:

```sh
curl -s http://127.0.0.1:8000/api/analyze/steps \
  -H 'Content-Type: application/json' \
  -d '{"steps":[{"text":"2(x+3)=14"},{"text":"2x+3=14"},{"text":"2x=11"},{"text":"x=11/2"}]}'
```

Result: `"status": "error_found"` and `"first_error_index": 1` (step indexes start at 0, the problem line), with
`"error_type": "distribution_error"` in `diagnosis`. The two lines after it (indexes 2 and 3) are `ok`: each follows
from the line before it.
The verdict comes from sympy alone, so it does not depend on the model. Without Ollama the hint is a standard one
(`"source": "template"`, with a `hint_fallback_template` warning); with it, the model writes the hint.

**Photo.** Open the **Photo** tab and upload `tests/fixtures/sample_homework.jpg` (a generated image of the same four
lines), or a photo of your own working. Or from the command line:

```sh
curl -s -F "file=@tests/fixtures/sample_homework.jpg" "http://127.0.0.1:8000/api/analyze/image?mode=lines"
```

The first photo after starting can be slow while Ollama loads the model into memory.

On 2026-11-24, on the final code with `gemma4:12b` (mock mode off), this photo returned `error_found` at the second
line (index 1), `distribution_error`, with a model-written level-1 hint that passed the leak guard. It took about 27 s:
about 16 s reading the lines, 8 s for the whole-page second read, 3 s for the hint. The same run is in the demo video
([docs/devlog/demo-video.md](docs/devlog/demo-video.md)). The earlier development run gave the same verdict
([docs/devlog/pipeline.md](docs/devlog/pipeline.md)). The typed result above was observed on 2026-11-23 with Ollama
unreachable (template hint).

![StepCheck result for the synthetic sample photo: step 2 boxed in red, "Distribution applied to one term only"](docs/media/ui/real-run-sample-photo-result-dark-1440.png)

## Mock mode (no model, no pipeline)

```sh
STEPCHECK_MOCK=1 uv run python -m stepcheck     # or: make mock
```

Checks return fixed example reports from `tests/fixtures/` instead of running the pipeline: any photo gets the
"error found" example, typed steps get the "correct" example, and typed steps containing the word `word` get the
"unsupported word problem" example. `GET /api/mock/<name>` returns any fixture by name (for example
`unreadable_blurry`). Useful for looking at the interface on a machine without Ollama.
Regenerate the fixtures with `make fixtures`.

## Tests

```sh
uv run pytest               # or: make test
make test-fast              # pure-logic modules only, stops at first failure
```

Unit tests use a scripted fake model, so they do not need Ollama. Tests that call the real local model are skipped
unless you opt in, for example `STEPCHECK_LIVE=1 uv run pytest tests/providers -m live -s`.

## Evaluation

The eval set is a generated set of algebra solutions with a known first wrong step (or none). A stratified subset is
rendered as **synthetic** handwritten pages with handwriting fonts. It is split into `dev` (for tuning) and `test`
(held out: only used for final numbers).

```sh
uv run python -m evals.harness run --suite verifier --split dev     # or: make eval-dev SUITE=verifier
make eval-test CONFIRM=1                       # held-out test split, final numbers only
```

The harness compares three set-ups: an LLM-only judge (the model is given the typed steps and asked which is first
wrong), the StepCheck verifier on typed steps, and the full photo pipeline (`lines` and `full` modes). Metrics:
first-error accuracy, error-detection precision and recall, false-alarm rate on correct solutions, abstain rate,
line-segmentation IoU, transcription accuracy, latency, per category, with bootstrap 95% confidence intervals.

### Results (v2, final code)

Measured by an evaluating agent that did not build StepCheck or tune it, on the frozen code. **FRESH** = a held-out
split (`evals/data/heldout2`, test) generated after the code freeze and never tuned on; it is **synthetic** (generated
problems, handwriting rendered from fonts). **SEEN** = data the photo fix was tuned on, so those numbers are
development numbers, not estimates. Brackets are 95% bootstrap confidence intervals.

| Input | Data | Label | Correct work flagged as wrong | Whole case right | Also |
|---|---|---|---|---|---|
| Typed steps (sympy verifier) | 240 generated cases | FRESH, synthetic | 0 of 105 | 240/240 (100%) | the model judging the same steps alone: 156/240 (65.0%), or 183/240 (76.2%) with short reasoning first |
| Photo, per-line crops + misread gate (the product) | 90 pages of synthetic handwriting | FRESH, synthetic | 3 of 44 (6.8% [0.0-15.7]) | 67/90 (74.4% [64.4-83.3]) | first wrong step found exactly 35/46; no verdict on 17/90 (18.9%); right when it gave a verdict 67/73 |
| Photo, the product | 18 crops of 8 licensed public photos | SEEN; labels written by AI, not checked by a person | 0 of 15 | 2/18 | no verdict on 16/18; lines read exactly 13/85 |

What the photo numbers say:

- **Not better than v1 on fresh data.** Whole-case accuracy is level with v1 (74.4% vs 73.3%; v1 was measured on the
  old test split, so this is not a paired comparison). False alarms on correct pages fell from 7/45 (15.6%) to 3/44
  (6.8%), but the intervals overlap; pages with no verdict rose from 6/90 to 17/90. On the split the fix was tuned on,
  the same code scored 77/90 with 0/45 false alarms; that gain did not fully carry over to fresh pages.
- **By handwriting style** (whole case right): clean 20/22, notebook 21/23, photo-style 16/22, messy 10/23 (10 of the
  23 messy pages got no verdict).
- **Reading is the bottleneck, not checking.** On 40 of the fresh pages, a blind Claude reader (a benchmark only,
  never part of StepCheck) with StepCheck's sympy verifier got 40/40 right; the product got 26/40 on the same pages.
- **Whole page vs per-line.** Reading the whole page in one model call was right on 79/90 fresh pages vs 67/90 for
  per-line crops (paired McNemar p = 0.017). The product keeps per-line crops because they give each step its own
  box on the photo ([docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)).
- **Speed** (Apple M5, 24 GB, idle machine, hint off): a photo page takes p50 37.5 s / p95 76.1 s on the fresh pages.
  Checking typed steps needs no model call; only the hint does.
- **Refusals:** 13 of 13 real photos that should be refused (for example a system of equations, lecture notes, a
  graph sketch; SEEN) got no verdict instead of a wrong one.

Full report, with what was not run and the known issues: [docs/EVALUATION.md](docs/EVALUATION.md) (Part A).
Machine-readable numbers: [evals/results/v2/summary.json](evals/results/v2/summary.json); tables and charts:
[evals/results/v2/REPORT.md](evals/results/v2/REPORT.md). The v1 results are kept in
[evals/results/REPORT.md](evals/results/REPORT.md) and Part B of `docs/EVALUATION.md`. To reproduce the v2 runs, see
`docs/EVALUATION.md` section A8 (the `make eval-*` targets above run the original dev and test splits).

## Repository layout

```text
src/stepcheck/
  api/          FastAPI app: /api/health, /api/analyze/image, /api/analyze/steps, serves web/
  vision/       image loading, quality check, line segmentation
  transcribe/   line crops -> math text with the vision model
  mathcore/     parse (text -> sympy), equivalence (step checking), diagnose (error type)
  hints/        hint generation with the leak guard and template fallback
  providers/    model clients: Ollama, and a scripted fake for tests
  pipeline.py   wires the modules into one Report
  schemas.py    the data contract shared by backend, frontend and evals
  config.py     settings from environment variables
web/            the interface: plain HTML, CSS and ES modules, no build step, KaTeX vendored
evals/          gen/ (problem generator), render/ (synthetic handwriting), harness/ (metrics), data/, results/
tests/          unit tests per module; fixtures/ holds mock reports and a sample image
scripts/        run.sh (pre-flight checks + start), make_fixtures.py
docs/           SETUP, ARCHITECTURE, devlog/ (how AI-written code was checked)
```

## Cost and privacy

- Free: no paid APIs, no accounts, no API keys.
- Local: the model runs in Ollama on your machine (`http://localhost:11434`). Photos and steps are processed on your
  computer and are not uploaded anywhere. The interface loads no scripts or fonts from the internet: the
  server's Content-Security-Policy only allows the page to load files from and talk to the app itself.
- Works offline once the model is downloaded.
- One exception you would have to choose yourself: Ollama also offers cloud models (names ending in `-cloud`). If you
  point `STEPCHECK_VISION_MODEL` or `STEPCHECK_TEXT_MODEL` at one, your images or steps go to Ollama's servers. The
  defaults are local.

## What it can check, and its limits

Supported: arithmetic; simplifying, expanding and factoring expressions; linear equations; quadratic equations;
rational expressions and equations; exponent and radical rules; linear (and simple quadratic) inequalities; one or two
variables.

Not supported (you get a clear "can't check this" message, and your transcribed steps are still shown so you can edit
them): word problems, geometry and diagrams, systems of equations, trigonometry, calculus, matrices, proofs, graph
sketches.

Known limits:

- It checks that each step follows from the one before. It does not check that you answered the question that was
  asked, or that you finished: a correct but incomplete solution is not flagged.
- It reports the first wrong step. Later steps that build on that mistake are not diagnosed separately.
- If sympy cannot decide a step within its time limit, the step is marked "unknown" rather than wrong. This avoids
  false alarms but can miss real mistakes.
- The vision model is small and runs locally. It can misread handwriting, especially messy writing, stacked
  fractions and exponents. Low-confidence lines are marked so you can fix them. A misread line is usually shown as
  "I may have misread this line" rather than as a mistake, but a misread line that looks perfectly clean can still
  cause a wrong verdict until you correct it (2 of the 6 wrong verdicts on the 90 fresh synthetic pages were
  confident digit misreads).
- Messy handwriting often gets no verdict: 10 of 23 messy synthetic pages.
- A stacked fraction can still be split across two lines, and a stray mark can be read as an extra fraction line
  (3 of the 6 wrong verdicts on the fresh pages).
- A mistake could hide behind "correct" when a step in the middle of a photo page could not be checked (for example
  because the problem line was misread): in the fresh run that happened on 1 of 46 pages with a mistake. **Patch
  v2.1, made after the held-out run:** a photo page with any unchecked step now gets no verdict instead of
  "correct". By replaying the stored step statuses this would have turned that page and 2 correct pages into "no
  verdict" (67/90 right would become 65/90); it was not re-run through the model and the held-out numbers above are
  for the code before the patch. Typed pages are unchanged: they still show "correct" with a "step not checked"
  warning when a minority of steps is unknown.
- Most of the eval handwriting is synthetic (rendered with fonts). A small set of 18 licensed public photos is also
  evaluated (their labels were written by AI and not yet checked by a person, and the photo fix was tuned on them).
  On those the app mostly declines to give a verdict ("I may have misread this line") rather than guess, because the
  small local reader reads real handwriting less reliably than the synthetic pages: it gave a verdict on 2 of 18
  (both right), flagged none of the 15 correct ones as wrong, and read 13 of 85 lines exactly; see `docs/EVALUATION.md` section A5.
- The first request after starting is slow while the model loads into memory.

## AI disclosure

### AI inside the product

- **Gemma 4 12B** (`gemma4:12b`, run locally through Ollama) does two jobs: it transcribes each line image into math
  text, and it writes the wording of hints.
- It does **not** decide whether a step is right or wrong, and it does not choose the error type. Those come from
  sympy and hand-written rules.
- Hints shown at levels 1 and 2 pass a sympy check that they do not contain the corrected step or the final answer;
  otherwise a template hint is used. Level 3 ("show me the corrected step") shows the corrected step on purpose.

**Why this model.** The product model had to be free, need no account or key, run offline on a laptop, and read
images. Models that were considered:

| Model | Where it runs | Licence, size | Result |
|---|---|---|---|
| `gemma4:12b` (**ships**) | your computer, through Ollama | Apache-2.0; 11.9B parameters, Q4_K_M, 7.6 GB on disk; vision and text | every measured number above; $0 per check; a photo page p50 37.5 s / p95 76.1 s on an Apple M5 with 24 GB |
| `gemma4:31b-cloud` | Ollama's cloud | 32.7B, BF16 (per Ollama) | not usable: one test request returned HTTP 402 (payment required), so it was not compared; it would also send photos off the machine |
| Claude (Opus, run as blind subagents) | Anthropic's servers | proprietary | **benchmark reader only, never part of StepCheck**: read 166/166 fresh synthetic lines exactly; with StepCheck's verifier 40/40 pages right, vs 26/40 for the product |

So there is no measured head-to-head between two free product models. What was measured is the design around the
model: the local model judging typed steps alone got 156/240 (65.0%) or 183/240 (76.2%) with short reasoning, while
the same model only reading and sympy checking got 240/240. The Claude benchmark shows that a stronger reader would
lift photo accuracy; the price would be a paid API and photos leaving the machine, so the local model stays.

### AI used to build it

- Most of the code, tests and docs were written by Claude agents (Claude Code), working in parallel on separate
  modules under the owner's direction, against a written contract (`SPEC.md`).
- Each agent recorded what it produced, which commands and tests it ran, what those checks found, and what it kept or
  changed, in [docs/devlog/](docs/devlog/). **[OWNER: after your own review, say in one sentence what you checked
  yourself and where it is recorded (for example your review notes), or delete this line; do not claim a review that
  has not happened.]**

- Both evaluations were run by Claude agents that did not build the product and did not tune it
  ([docs/devlog/experiments.md](docs/devlog/experiments.md) for v1, `evals/results/v2/DEVLOG_v2.md` for v2). The
  issues they found are listed in [docs/EVALUATION.md](docs/EVALUATION.md) (sections 7 and A7); section A1 says which
  v1 issues the v2 changes addressed.

**[OWNER: TODO(submission) name the Claude model(s) used (as shown by `/model` or `/status` in Claude Code), what you
reviewed by hand and what you found, and notable AI mistakes you caught. Source: `docs/submission/AI_DISCLOSURE.md`
and `docs/submission/A4_HUMAN_REVIEW.md`.]**

## Credits and licences

StepCheck is released under the [MIT License](LICENSE).

It builds on:

| Component | Use | Licence |
|---|---|---|
| [Gemma 4](https://ai.google.dev/gemma) (`gemma4:12b`) | vision transcription, hint wording | Apache-2.0 (as shown by `ollama show gemma4:12b`) |
| [Ollama](https://ollama.com) | runs the model locally | MIT |
| [SymPy](https://www.sympy.org) | step checking | BSD-3-Clause |
| [FastAPI](https://fastapi.tiangolo.com), Starlette, [Uvicorn](https://www.uvicorn.org) | web server | MIT, BSD-3-Clause, BSD-3-Clause |
| [Pydantic](https://docs.pydantic.dev) | data contract | MIT |
| [HTTPX](https://www.python-httpx.org) | Ollama client | BSD-3-Clause |
| python-multipart | photo uploads | Apache-2.0 |
| [OpenCV](https://opencv.org) (`opencv-python-headless`) | image cleanup and line segmentation | Apache-2.0 |
| [NumPy](https://numpy.org), [SciPy](https://scipy.org) | numerics | BSD-3-Clause |
| [Pillow](https://python-pillow.org) | image I/O, rendering synthetic pages | MIT-CMU |
| [Matplotlib](https://matplotlib.org) | eval charts | Matplotlib licence (PSF-based) |
| pytest, pytest-asyncio, pytest-cov, Hypothesis | tests (development only) | MIT, Apache-2.0, MIT, MPL-2.0 |
| [KaTeX](https://katex.org) 0.19.1 | math rendering in the browser, vendored in `web/vendor/katex/` with its `LICENSE` | MIT |
| [Funnel Display](https://github.com/Dicotype/Funnel), [Funnel Sans](https://github.com/Dicotype/Funnel) (Funnel Project Authors), [DM Mono](https://github.com/googlefonts/dm-mono) (DM Mono Project Authors) | interface fonts, in `web/assets/fonts/` with their `OFL-*.txt` files | SIL Open Font License 1.1 |
| [Lucide](https://lucide.dev) icons (6) | interface icons, `web/assets/icons/ui-*.svg` | ISC (`web/assets/icons/LICENSE-lucide.txt`) |
| Ollama and Python logos from [gilbarbara/logos](https://github.com/gilbarbara/logos) | "how it works" diagram, `web/assets/icons/` | CC0 drawings; the logos are trademarks of their owners |
| design-taste-frontend kit (tasteskill 2.5.1) | page styles, layout and motion, `web/assets/` | see [docs/LICENSES.md](docs/LICENSES.md) |

**[OWNER: TODO(submission) decide on the design kit's redistribution rights (`docs/LICENSES.md`, red flag 1), then
update the kit row above to name its licence, or replace the kit.]**

Handwriting fonts used only to render the **synthetic** eval pages, committed with their licence files in
`evals/data/fonts/`, all under the SIL Open Font License 1.1: Architects Daughter, Caveat, Covered By Your Grace,
Gaegu, Handlee, Indie Flower, Kalam, Nanum Pen Script, Patrick Hand, Reenie Beanie, Shadows Into Light.

The real photos of handwritten math in `evals/data/real/` come from Wikimedia Commons and Flickr under CC0, CC BY and
CC BY-SA; they keep those licences (not the project licence), with credits in
[evals/data/real/ATTRIBUTION.md](evals/data/real/ATTRIBUTION.md).

Every third-party file in the repository, where it ships and its licence: [docs/LICENSES.md](docs/LICENSES.md).
