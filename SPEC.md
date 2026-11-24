# StepCheck: build contract (read fully before writing code)

StepCheck: a student photographs (or types) their handwritten math working. A vision model **reads** each line,
**sympy verifies** that every step is equivalent to the step before it, the app **highlights the first wrong step on
the photo**, names the kind of mistake, and gives a **hint, not the answer**.

Entry for the Global AI Builder's Challenge (Devpost). Deadline **Nov 28 2026, 3pm PST**. Solo builder, **zero budget**.

## 0. How this gets judged (design every decision around it)

Rubric (100 pts) is a checklist scored from the **demo video + written description**; judges normally do **not** run the
code. So every feature should leave behind *evidence a judge can read*:

| Pts | Item | What our evidence will be |
|---|---|---|
| V (20) | need, comparison with existing approach, realistic use | student feedback gap vs answer-giving apps; free, local, private, works offline |
| A1 (6) | justified model choice | measured comparison of candidate free models on our eval set (accuracy, latency, size, cost = $0) |
| A2 (10) | project-specific AI design choice with measured benefit | **"LLM reads, sympy verifies"** vs LLM-only judge; per-line crops vs whole image; leak-guarded hints |
| A3 (8) | AI quality checked vs a reference + stated limits | held-out eval set with ground-truth first-error index; per-category results; known failure modes |
| A4 (6) | AI-assisted development checked by a person | `docs/devlog/*.md` (+ the owner's own review notes) |
| R1 (6) | full main flow works | photo in, first error highlighted on the photo, hint out |
| R2 (16) | 2 ordinary cases, a repeat, 1 demanding case | table of cases with expected vs actual (screenshots) |
| R3 (8) | 2 failures of *different causes* handled safely | blurry photo, word problem (unsupported), model down, unparsable line, etc. |
| D (20) | emphasis, consistency, less user effort, grouped info + visible relationships | clean UI, editable transcript, highlighted step next to corrected step |

Therefore: **measure everything, label synthetic data as synthetic, never invent numbers, never hide limitations.**

## 1. Hard constraints

1. **Free only.** No paid APIs, no keys, no sign-ups. Product AI = local Ollama at `http://localhost:11434`.
   Installed: `gemma4:12b` (vision + text, Apache-2.0, ~7.6 GB, default for everything) and `gemma4:31b-cloud`
   (Ollama cloud; only for optional comparison experiments, only if calls succeed with no payment prompt; never
   create accounts). Machine: Apple M5, 24 GB RAM.
2. **The local model is ONE shared resource** and ~14 agents will run at once. Unit tests must use `FakeProvider`.
   Live model calls: always a hard timeout, **never more than 1 concurrent request**, and keep them few (the
   `transcription` and `providers` agents may use it for tuning/smoke tests; everyone else: <= 5 live calls total).
   Ollama option `think: false` unless you have measured that thinking helps.
3. **Python 3.13 via uv.** Always `uv run ...` (venv already synced). **Do not edit** `pyproject.toml`, `uv.lock`,
   `SPEC.md`, `src/stepcheck/{schemas,errors,config}.py`, `src/stepcheck/mathcore/types.py`, `scripts/make_fixtures.py`.
   Need a new dependency or a schema change? Do **not** work around it silently: implement with what exists, and put the
   exact request in your final report. Allowed deps: fastapi, uvicorn, pydantic, httpx, sympy, numpy, opencv-python-headless,
   pillow, matplotlib, scipy, pytest(+asyncio, cov), hypothesis, and the stdlib.
4. Only touch files you own (table in section 3). Never `git init/commit/push`. Never leave servers running; kill
   anything you start. Ports: core-api 8001, frontend-core 8002, frontend-results 8003, ui-qa 8010; everyone else
   should not bind ports.
5. **Never put secrets, personal data, or absolute home paths in code/docs.** Use repo-relative paths.
6. Honesty: report what you actually ran and saw. If a check fails or you are unsure, say so.
7. **Dev log (rubric A4).** When you finish, write `docs/devlog/<your-role>.md` (<= 25 lines): what the AI (you) produced,
   how it was checked (exact commands/tests and their real outcomes), what the checks found, and what you **kept /
   changed / rejected** because of it. Facts only. A human will add their own review on top.

## 2. Data contract (already written; import, do not redefine)

* Wire types: `stepcheck/schemas.py` (`Report`, `StepResult`, `StepIn`, `StepsRequest`, `ErrorDiagnosis`, `Hint`,
  `BBox`, `AppError`, `ImageInfo`, `ImageQuality`, `ModelInfo`, `HealthResponse`, codes/literals). Read it.
* Errors: raise `StepCheckError(code, message, user_action=...)` (`stepcheck/errors.py`) for any expected failure.
* Math internals: `stepcheck/mathcore/types.py` (`ParsedStep`, `EquivalenceResult`).
* Settings: `stepcheck.config.get_settings()`.
* Step text format: **LaTeX-ish math with no `$` delimiters, one step per string.** The parser must also accept
  unicode (`× ÷ − ² ³ √ π ≤ ≥`) and ASCII (`x^2`, `sqrt(x)`, `3(x-2)`, `2x`, `1/2`, `**`). The VLM is *asked* for LaTeX.
* Step 0 = starting line ("given"). A step is compared with the **nearest earlier step that parsed and was not "error"**.
  First `error` wins. `unknown` steps (unparsable / undecidable / timeout) never become errors; they are flagged.
* Report status: `verified_correct` (>= 1 adjacent pair checked, no error, fewer than half the pairs unknown),
  `error_found`, `cannot_verify` (unsupported scope / too many unknown / too few steps; **still return the steps** so
  the student can edit them), `unreadable` (image problems).
* Partial results are preserved: if the hint LLM fails, return the report with a template hint + warning; if one line
  fails to transcribe, mark it and continue.

### Supported math scope (v1, state limits honestly)

In: arithmetic; simplify / expand / factor expressions; linear equations; quadratic equations; rational expressions and
equations; exponent and radical rules; linear (and simple quadratic) inequalities; one or two variables.
Out (clean `cannot_verify` with `unsupported_problem_type`): word problems, geometry/diagrams, systems of equations,
trig, calculus, matrices, proofs, graph sketches. (Stretch, only if time: derivatives/integrals, systems.)

### Module signatures (implement exactly; sync math is CPU-bound, LLM calls are async)

```python
# stepcheck/mathcore/parse.py
def normalize_math_text(text: str) -> str            # LaTeX/unicode/ASCII -> sympy-parsable ASCII ("" if hopeless)
def parse_step(text: str) -> ParsedStep               # NEVER raises. kind="unsupported" + reason on failure

# stepcheck/mathcore/equivalence.py
def check_step(prev: ParsedStep, nxt: ParsedStep) -> EquivalenceResult   # NEVER raises; hard wall-clock cap
                                                      # settings.step_check_timeout_s -> status "unknown", method "timeout"

# stepcheck/mathcore/diagnose.py
def diagnose(prev: ParsedStep, nxt: ParsedStep, eq: EquivalenceResult) -> ErrorDiagnosis

# stepcheck/providers/base.py
class ProviderError(StepCheckError)                   # codes: model_unavailable | model_timeout | model_bad_output
@dataclass
class LLMResult: text: str; model: str; provider: str; latency_s: float
                 prompt_tokens: int | None = None; completion_tokens: int | None = None
                 parsed: dict | list | None = None    # filled when json output was requested and valid
@dataclass
class ProviderHealth: available: bool; model: str; detail: str = ""
class LLMProvider(ABC):
    name: str; model: str
    async def generate(self, prompt: str, *, system: str | None = None, images: list[bytes] | None = None,
                       json_schema: dict | None = None, temperature: float = 0.0, timeout_s: float | None = None,
                       think: bool = False) -> LLMResult
    async def health(self) -> ProviderHealth
# stepcheck/providers/registry.py
def get_provider(role: Literal["vision", "text"]) -> LLMProvider        # from settings; cached per (role, model)
def set_provider_override(role, provider | None) -> None                # for tests / eval
# stepcheck/providers/fake.py
class FakeProvider(LLMProvider)   # scripted: list of str | dict | Exception | Callable(prompt, images)->str

# stepcheck/vision/preprocess.py
@dataclass
class LoadedImage: array: "np.ndarray"  # uint8 BGR, EXIF-rotated, downscaled to <= settings.max_image_side
                   width: int; height: int; original_bytes: int
                   def to_jpeg_data_url(self, quality: int = 85) -> str
def load_image(data: bytes) -> LoadedImage              # raises StepCheckError(image_unreadable) (also: too large)
# stepcheck/vision/quality.py
def assess_quality(img: LoadedImage) -> ImageQuality    # fills `issues` with image_too_blurry/too_dark/too_small
# stepcheck/vision/segment.py
@dataclass
class LineCrop: index: int; bbox: BBox; png: bytes; ink_ratio: float   # padded, contrast-enhanced crop
def segment_lines(img: LoadedImage) -> list[LineCrop]   # top->bottom; [] if no ink; merges/splits sensibly
                                                        # (fraction bars + stacked fractions must stay ONE line)

# stepcheck/transcribe/transcribe.py
@dataclass
class TranscribedLine: index: int; text: str; confidence: float; is_math: bool; bbox: BBox | None; notes: str = ""
async def transcribe_lines(crops: list[LineCrop], provider: LLMProvider | None = None) -> list[TranscribedLine]
async def transcribe_full_image(img: LoadedImage, provider: LLMProvider | None = None) -> list[TranscribedLine]
    # one-shot whole-image fallback / ablation baseline (no bboxes)

# stepcheck/hints/hint.py
async def generate_hint(*, problem: str | None, prev: ParsedStep, nxt: ParsedStep,
                        diagnosis: ErrorDiagnosis, level: int = 1,
                        provider: LLMProvider | None = None) -> Hint
    # levels 1-2 must NOT contain the corrected step or the final answer (leak guard, checked with sympy);
    # on any LLM failure/leak -> template hint (source="template"). Level 3 may show corrected step only.

# stepcheck/pipeline.py   (written in wave 2)
async def verify_steps(steps: list[StepIn], *, problem: str | None = None, want_hint: bool = True,
                       hint_level: int = 1) -> Report
async def analyze_image(data: bytes, *, mode: Literal["lines", "full"] = "lines", want_hint: bool = True) -> Report
```

## 3. HTTP API (FastAPI, `stepcheck.api.app:app`, serves `web/` at `/`)

| Method + path | Body | Returns |
|---|---|---|
| `GET /api/health` | | `HealthResponse` (probes providers; never 500s) |
| `POST /api/analyze/image` | multipart `file`; query `mode=lines\|full`, `want_hint=true` | `Report` (200 for every *domain* outcome incl. `cannot_verify`/`unreadable`) |
| `POST /api/analyze/steps` | `StepsRequest` | `Report` (typed mode + re-check after the student edits the transcript; bboxes pass through) |
| `GET /api/mock/{name}` | | fixture report (`tests/fixtures/report_<name>.json`), only when `STEPCHECK_MOCK=1` |

Status codes: 200 domain outcomes; 400/422 malformed request (`{"error": AppError}` with `request_invalid`); 413 too large;
503 `{"error": AppError}` only when nothing useful can be returned (model down *and* no partial result); never leak a stack
trace. In mock mode (`STEPCHECK_MOCK=1`) `/api/analyze/*` returns fixtures instead (image => `error_photo`; steps =>
`correct_typed` unless text contains `word`/`WORD` => `cannot_verify_word_problem`) so the frontend can be built without the pipeline.
Run: `uv run python -m stepcheck` (uvicorn on `STEPCHECK_HOST:STEPCHECK_PORT`).

## 4. Frontend contract (`web/`, no build step, plain ES modules, no CDN at runtime: vendor KaTeX into `web/vendor/`)

* `web/index.html` (frontend-core) is the app shell + all non-result UI: tabs **Photo** / **Type steps**, drag-drop + file +
  mobile camera capture, image preview with quality warning, "Check my work", loading stages, error banners per `AppError`
  (show `message` + `user_action`; always give a next action), editable transcript list (student fixes a misread line, then
  "Re-check" calls `/api/analyze/steps` with the edited text + original bboxes: **no vision re-run**), health badge.
* `web/js/results.js` (frontend-results) exports `renderReport(container: HTMLElement, report: Report, ctx: {imageUrl?: string,
  onRecheck(steps), onHintLevel(level)}) -> {destroy()}` and **owns everything inside `container`**: verdict banner, image with
  bbox overlay (ok = green, first error = red, unknown = grey, low confidence = dashed amber), step list with KaTeX,
  diagnosis card, hint card with "Another hint" (levels 1 to 3, level 3 labelled "Show me the corrected step"), a side-by-side
  "your step / what it should be" view, plain-language `detail` per step, empty/unknown/low-confidence states.
  `web/js/api.js` (frontend-core) exports `analyzeImage(file, opts)`, `analyzeSteps(req)`, `health()`.
* **Design mandate (owner's words: "ui must be top notch", use the `design-taste-frontend` skill).** The front end is a
  **software-kind page built with that skill** (kit at `~/.claude/skills/design-taste-frontend`, copied into `web/assets/`):
  dealt hero + palette + type pairing (run its `deal`/`start.mjs` commands, take the first result, never violet), its
  `system.css` tokens and motion layer, real icons via `icons.mjs`, one dealt moment, and its finish gate
  (`scripts/gate.mjs`) must end `GATE: PASS` or `GATE: OPEN`. Page structure of `web/index.html`: nav -> hero (h1 names the
  category and the buyer; one hard TRUE fact such as "free, runs on your own computer, nothing uploaded"; main action
  "Check my work" scrolls to the tool; the hero shows the REAL results UI by rendering a bundled sample report in an
  `app-frame`) -> **the live tool inside an `app-frame`** (Photo / Type steps, editable transcript, results) -> "How it works"
  (diagram card: photo -> read each line -> sympy checks each step -> first wrong step + hint) -> "Why you can trust it"
  (what is and is not checked; **measured numbers only once real ones exist in `docs/EVALUATION.md`, otherwise no numbers**)
  -> privacy/free/local -> honest limits -> footer. House rules of the skill apply (no captions under visuals, equal edges,
  one section per screen, no invented figures or quotes). Owner of the skill's deal, kit copy and gate: **frontend-core**
  (frontend-results consumes its tokens and never runs the deal or the gate). Highlight is never colour-only; light + dark
  via tokens; AA contrast; keyboard accessible; 375 px to 1440 px; copy short and kind (the student is probably tired and
  wrong); no emoji as icons. frontend-core additionally owns `web/assets/**`, `web/data/**`, `web/img/**`, `.taste-skill/**`.

## 5. Eval data format (`evals/`, run as `uv run python -m evals.<pkg> ...`)

`evals/data/cases.jsonl`, one JSON per line:
`{"id":"lin-0007","split":"dev"|"test","category":"linear_equation","difficulty":1|2|3,"problem":"2x+3=7",
"steps":["2x+3=7","2x=7-3","2x=4","x=2"],"label":{"has_error":false,"first_error_index":null,"error_type":null},
"seed":123,"image":true|false}`
(`steps` are LaTeX-ish strings; `steps[0]` is the problem; `image:true` marks the stratified subset that gets rendered to a
synthetic handwritten page, because live vision runs are slow. Solution lists are written like `x=2 \text{ or } x=-3`.)
Solution-list convention shared by parser + equivalence: a line like `x=2 or x=-3`, `x=2,-3`, `x=\pm 3` parses to
`kind="eq", rel="=", lhs=<Symbol>, rhs=sympy.FiniteSet(...)` with warning `"solution_set"`. `dev` is for tuning; **`test` is held out: nobody tunes on it.**
`evals/data/images_manifest.jsonl`: `{"id","style","path","line_boxes":[BBox...ground truth...],"difficulty"}`; images in
`evals/data/images/<id>__<style>.jpg` (**synthetic**; must always be described as synthetic). Real photos the owner takes later
go in `evals/data/real/` with `labels.jsonl` in the same schema as cases.jsonl (+ `image` filename).
Results: `evals/results/*.json|csv|png`, summary `evals/results/REPORT.md`. Metrics: first-error exact-match accuracy,
error-detection precision/recall, **false-alarm rate on correct solutions**, unknown/abstain rate, line-segmentation IoU,
transcription exact-match + normalized edit distance, latency; per-category; bootstrap 95% CIs.
Baselines the harness must support: (a) **LLM-only judge** (give the model the typed steps, ask which step is first wrong),
(b) **StepCheck verifier on typed steps** (no vision), (c) **full image pipeline** (`lines` and `full` modes).

## 6. Role -> owned files (disjoint; wave 1 = parallel build, wave 2 = integrate/verify)

| Role | Wave | Owns |
|---|---|---|
| core-api | 1 | `src/stepcheck/api/**`, `src/stepcheck/__main__.py`, `tests/api/**` |
| math-parse | 1 | `src/stepcheck/mathcore/parse.py`, `tests/mathcore/test_parse*.py` |
| math-equiv | 1 | `src/stepcheck/mathcore/equivalence.py`, `tests/mathcore/test_equivalence*.py` |
| error-diagnosis | 1 | `src/stepcheck/mathcore/diagnose.py`, `tests/mathcore/test_diagnose*.py` |
| vision-segment | 1 | `src/stepcheck/vision/**`, `tests/vision/**` |
| providers | 1 | `src/stepcheck/providers/**`, `tests/providers/**` |
| transcription | 1 | `src/stepcheck/transcribe/**`, `tests/transcribe/**`, `docs/experiments/transcription/**` |
| hints | 1 | `src/stepcheck/hints/**`, `tests/hints/**` |
| frontend-core | 1 | `web/index.html`, `web/css/app.css`, `web/js/{app,api,capture,transcript}.js` |
| frontend-results | 1 | `web/js/{results,overlay}.js`, `web/css/results.css`, `web/vendor/**`, `web/dev/**` (fixture test page) |
| problem-gen | 1 | `evals/gen/**`, `evals/data/cases.jsonl`, `tests/evals/test_gen*.py` |
| handwriting-render | 1 | `evals/render/**`, `evals/data/images/**`, `evals/data/images_manifest.jsonl`, `evals/data/fonts/**`, `tests/evals/test_render*.py` |
| eval-harness | 1 | `evals/harness/**`, `evals/__init__.py`, `tests/evals/test_harness*.py` |
| docs-setup | 1 | `README.md`, `docs/ARCHITECTURE.md`, `docs/SETUP.md`, `Makefile`, `scripts/run.sh`, `.env.example`, `.gitignore`, `LICENSE` |
| pipeline | 2 | `src/stepcheck/pipeline.py`, `tests/test_pipeline*.py` |
| experiments | 2 | `evals/results/**`, `docs/EVALUATION.md` |
| hardening-review | 2 | `tests/**` (new files), failure-injection + property tests, adversarial code review (math false pos/neg, security, hygiene); minimal bug-fix patches anywhere (logged) |
| ui-polish | 2 | no owned files; runs the design-taste-frontend checks (CHROME_PATH needed), drives the UI in a browser, fixes frontend bugs and design gaps (logged) |
| real-photos | 1b | `evals/data/real/**`, `evals/real/**` (real, licensed handwritten-math photos from the internet + labels + attribution; held out, never tuned on) |
| submission | 2 | `docs/submission/**` |

Wave-2 agents may patch any file, but: smallest possible diff, re-run that area's tests, and log the change in your devlog.

## 7. Conventions

* Type hints everywhere, short docstrings, no dead code, no print debugging, `logging` not `print` in library code.
* Tests: `uv run pytest tests/<area> -q` must pass before you report. Prefer table-driven tests.
* Performance budget: `verify_steps` for <= 10 steps in < 3 s excluding LLM; `segment_lines` < 1 s on 1600 px.
* Final report to the lead (<= 300 words): files written, how verified (commands + real results), interface deviations or
  requests, known gaps. No marketing language.
