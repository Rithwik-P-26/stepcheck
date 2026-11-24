# StepCheck demo video: script and shot list

Target length **3:45** (hard limits from the Devpost page: 2 to 4 minutes). Voiceover is about 490 words, roughly
3:30 at a calm 140 words per minute, which leaves about 15 s for pauses on the result screens. Plain screen recording is enough; the page says production budget and fancy
editing earn nothing, but skipped waiting periods and sped-up footage **must be labelled** on screen.

What the Devpost page asks the video to cover: who it is for, the main task from start to result (most of the
time), where AI contributes (product and development), what was made during the event, and the limits and special
conditions. Detailed numbers belong in the description; the video shows them briefly.

All numbers below are the v2 results from `docs/submission/V2_NUMBERS.md` / `docs/EVALUATION.md` Part A (fresh,
synthetic held-out split, unless a line says otherwise). Every photo shown is synthetic: the demo uses the
synthetic sample page and typed steps. Say "synthetic" on screen when the photo appears.

---

## Recording checklist (do this before pressing record)

**Setup**

- [ ] Real pipeline, **not** mock mode. Start with `uv run python -m stepcheck` (no `STEPCHECK_MOCK`). The badge in the
      app's top-right corner must **not** say "Demo mode". Mock mode cannot count as a working main flow (R1).
- [ ] Local model only: `gemma4:12b` in Ollama. Do not point `STEPCHECK_VISION_MODEL` / `STEPCHECK_TEXT_MODEL` at any
      `-cloud` model.
- [ ] Warm the model first (run one typed check and one photo before recording) so the cold start does not eat
      screen time. Say in the video that the first photo after starting is slower.
- [ ] Close other heavy apps; the laptop overheated once during evaluation (`docs/EVALUATION.md` Part B section 3).
- [ ] Browser window at **1440 x 900** (one of the sizes the design checks used), zoom 100%, dark theme for the main flow
      (matches the hero screenshots); show light theme for 2 seconds in the design section.
- [ ] One extra short recording at **390 px wide** (phone layout) for the design section, or skip it.

**Example files (all in the repo, none contain personal data)**

| Use | File | Expected result (from repo evidence) |
|---|---|---|
| Main photo flow | `tests/fixtures/sample_homework.jpg` (generated image, **synthetic**; say so) | sample: `error_found` at the second line, `distribution_error`, hint from the model. **Done 2026-11-24 on the final code** (`gemma4:12b`, mock off): `error_found`, step 2, `distribution_error`, model-written hint, 27 s (`docs/devlog/demo-video.md`). The finished video is built from that run (`demo-video/`, git-ignored; `demo-video/NOTES.md` has the scene table and sources) |
| Typed flow | the README example: `2(x+3)=14`, `2x+3=14`, `2x=11`, `x=11/2` | second line flagged (`README.md`, `docs/devlog/hardening-review.md`) |
| Unreadable photo | `evals/data/images/failures/blurry_heavy.jpg` | "I couldn't read this photo", `image_too_blurry` (`evals/results/failures__failures.jsonl`) |
| Out of scope | `evals/data/images/failures/word_problem.jpg` | "can't check this", `unsupported_problem_type`, transcribed lines stay editable |
| Model down | restart the app with `OLLAMA_HOST=http://localhost:1 uv run python -m stepcheck`, then use the sample photo | banner "The local AI model isn't running" + "Type the steps instead"; typed steps still checked (`docs/RELIABILITY.md` section 2) |
| Honest limit (optional) | `evals/data/heldout2/images/ari-0008__clean.jpg` (synthetic, fresh split) | the last line `\frac{5}{3}` is split into two crops and a correct page is flagged as wrong (`docs/EVALUATION.md` Part A, A3.6); only show it as a recorded result or a still, it is a known failure |
| Evidence slide | a plain slide with the table from ANSWERS.md Q3 A2(1) (v2 numbers), or a chart from `evals/results/v2/figures/` | |

**Privacy**

- [ ] No real name, email, school, username or home folder visible: use a fresh browser profile, hide the bookmarks
      bar, close other tabs, and do not show a terminal prompt that contains your user name (set a plain prompt or
      crop it out). The app runs at `http://127.0.0.1:8000`, which is fine to show.
- [ ] Do not show the real-photo set from `evals/data/real/` at length: those photos are licensed public photos with
      attribution in `evals/data/real/ATTRIBUTION.md`; if one appears on screen, show the credit line too.
- [ ] `docs/media/ui/result-real-photo-*.png` and `mobile-result-real-photo-dark.png` show the **synthetic** page
      `evals/data/images/exp-0004__notebook.jpg`, not a real photo, despite the file names (`docs/LICENSES.md`). If
      you use them, call them synthetic, and check for the "Demo mode" badge: a mock-mode screenshot must not be
      presented as the working product.

**After recording**

- [ ] Length between 2:00 and 4:00. Every cut that skips waiting has an on-screen label ("model reading: 20 s
      skipped").
- [ ] Upload to YouTube or Vimeo, **embedding enabled**, and open the link in a private window (not signed in) to
      check it plays.

---

## Script

Timestamps are targets. "VO" = voiceover. "SCREEN" = what is visible. "LABEL" = on-screen text overlay.

### 0:00-0:15 The problem and the user

SCREEN: the sample algebra page `tests/fixtures/sample_homework.jpg` (LABEL: "Synthetic sample page"), then the
StepCheck hero ("Algebra step checker
for students", badge "$0, no account / Runs on your computer").

VO: "You've finished your algebra homework. The answer in the back of the book doesn't match. You know you went
wrong somewhere, but not where. An answer key can't tell you that. StepCheck finds the first step
where your working goes wrong, and gives you a hint instead of the answer."

### 0:15-0:25 What it is

SCREEN: scroll from the hero to the tool ("Check your math working"). Hover the "Photo" and "Type steps" tabs.

VO: "It's free, it runs on your own computer, and your photo never leaves it. Take a photo of your working, or type
it."

### 0:25-1:10 Main flow: photo to first wrong step (R1, D1, D4)

SCREEN: Photo tab → choose the file (the synthetic sample page) → preview with size line → press "Check my work" →
loading stages.

LABEL during the wait: "Local model reading each line: median 37.5 s per photo on our test laptop. N s skipped."
(fill N with the real cut; 37.5 s is the v2 median on 90 fresh synthetic pages, `docs/EVALUATION.md` Part A.)

SCREEN: result. Pause on the verdict "Step 2 is where it goes wrong" with the "Read the hint" button. Then move the
mouse over the red box on the photo, and the matching row in "Your steps" lights up.

VO: "A local model, Gemma 4, reads each line. Then a math engine, not the AI, checks every line against the one
before it. This is a synthetic sample page. Step 2 is wrong: it's boxed in red on the photo, and it says what kind
of mistake it is: the 2 wasn't multiplied into every term."

### 1:10-1:30 The hint, not the answer (A2 hint guard, D4)

SCREEN: press "Read the hint" → hint card "1 of 3" → "Another hint" → level 2 → stop before level 3, then show that
level 3 is labelled "Show me the corrected step".

VO: "The hint points me at the right place without giving the answer. The AI writes it, but a checker makes sure
it doesn't contain the corrected step or the answer; if it does, I get a safe written hint instead. Only the third
level shows the fix."

### 1:30-1:45 Fixing a misread line (D3)

SCREEN: in "What I read", point at a line marked as unsure (amber), edit one character, press "Re-check". The result
updates; the photo stays; the photo is not read again.

VO: "If the model misreads a line, I don't retake the photo. I fix the line here and press Re-check. The photo isn't
read again, and the highlight stays on the photo."

(If no line is marked as unsure on your page, edit a line anyway and say "if it misreads a line".)

### 1:45-2:15 Why "the AI reads, the math engine decides" (A2, A3, A1)

SCREEN: a plain slide or the chart, showing three bars or rows:

| On 240 fresh held-out, synthetic typed solutions | First wrong step found | Correct work flagged |
|---|---|---|
| StepCheck checker | 135 / 135 | 0 / 105 |
| Same AI model judging alone | 57 / 135 (80 with reasoning) | 6 / 105 (2 with reasoning) |

LABEL: "Synthetic test data, generated after the code was frozen. Full method and limits in the project description."

VO: "Why not just ask the AI whether my working is right? We tested that. On 240 held-out solutions, the same model
judging alone found the first wrong step 42 to 59 percent of the time. The math checker found all of them and never
called correct work wrong. So the AI only reads and words hints, and it's a free model that runs offline, so work
stays private."

### 2:15-2:55 When things go wrong (R3, A3)

SCREEN 1 (2:15-2:25): upload `blurry_heavy.jpg` → "I couldn't read this photo" + "Retake the photo".

VO: "A blurry photo gets a clear 'I couldn't read this' and how to retake it, never a guess."

SCREEN 2 (2:25-2:38): app restarted with the model unreachable → photo → banner "The local AI model isn't running"
→ click "Type the steps instead" → typed steps → result with a template hint.

VO: "If the AI model isn't running, it says so, and typed steps still get fully checked."

SCREEN 3 (2:38-2:55): the honest limit. Either the word problem (`word_problem.jpg` → "can't check this", lines still
shown), or a still of a known misread on a synthetic page: `evals/data/heldout2/images/ari-0008__clean.jpg` (fresh
split; a fraction split across two lines made a correct page look wrong).

LABEL: "Fresh synthetic pages (v2): 3 of 44 correct pages flagged as wrong, no verdict on 17 of 90. 18 public real
photos (AI-labelled, used for tuning): 0 of 15 correct photos flagged as wrong, no verdict on 16 of 18."

VO: "The weak spot is reading. Our first version sometimes called correct work wrong because it misread a line. We
added a check that says 'I may have misread this line' instead of accusing, and re-tested on fresh pages: on 90 new
synthetic pages it flagged 3 of 44 correct pages as wrong and gave no verdict on 17. Overall accuracy stayed about
the same as the first version, and messy handwriting is still hard. That's why every line it reads is shown and
editable."

### 2:55-3:15 Design (D1-D4)

SCREEN: quick tour: verdict first; red box on the photo linked to the step row; "your step / step 2 should be"
ledger with the changed part underlined; toggle light theme for 2 s; optional 2 s of the 390 px phone layout.

VO: "The design keeps one thing in front: where it goes wrong, marked on your photo and lined up with the step
before it. It works in light and dark, on a phone, and by keyboard."

### 3:15-3:35 What was built, and how AI helped build it (event contribution, A4)

SCREEN: the repo tree (`src/stepcheck/`, `web/`, `evals/`, `docs/devlog/`), then one devlog file, then
`docs/submission/A4_HUMAN_REVIEW.md` (your filled-in review).

VO: "I built StepCheck during the hackathon, as a solo entry, with Claude Code agents writing most of the code against
a written spec. Each agent logged how its work was tested. I then checked [OWNER: one specific thing you checked, in
a few words] and [OWNER: what you found and kept, changed or rejected]. Claude is only a development tool; it is not
inside StepCheck."

### 3:35-3:45 Limits and close

SCREEN: the hero again, with the repo link as a label.

VO: "It covers one- and two-variable algebra, not word problems, geometry or calculus, and it needs a laptop that
can run the model. Photos take about 40 seconds. It's free, offline, and the code and full evaluation are on
GitHub."

LABEL: "github.com/Rithwik-P-26/stepcheck"

(If you are over 4:00, cut the phone layout and shorten 1:45-2:15. Never cut 2:15-2:55: it carries R3 and the honest
limit.)

---

## Where each rubric item is shown

| Rubric item | In the video | In the description (`ANSWERS.md`) |
|---|---|---|
| V1 need, use example | 0:00-0:25 | Q1 |
| V2 comparison | 0:00-0:15 (briefly), 1:45-2:15 | Q1 table |
| V3 realistic use | 0:15-0:25, 3:35 (needs a laptop) | Q1 "Can students actually use it", Q4 Access |
| A1 model choice | 1:45-2:15 (last sentence) | Q3 A1 |
| A2 design choices | 1:10-1:30 (hint guard), 1:45-2:15 (reads vs decides) | Q3 A2 (three measured choices) |
| A3 quality check and limits | 2:38-2:55 | Q3 A3 |
| A4 checked AI-assisted development | 3:15-3:35 | Q3 "AI used during development", `A4_HUMAN_REVIEW.md` |
| R1 full main flow | 0:25-1:30 | Q4 |
| R2 two ordinary, repeat, demanding | 0:25-1:10 (one ordinary case live); rest in the table | Q4 cases table |
| R3 two different failure causes | 2:15-2:38 (bad photo, model down) | Q5 table |
| D1 emphasis | 0:25-1:10 (verdict first) | Q4 design list |
| D2 consistency | 2:55-3:15 | Q4 design list |
| D3 less effort | 1:30-1:45 (edit and re-check) | Q4 design list |
| D4 grouping, visible relationship | 0:55-1:10, 2:55-3:15 (box on photo linked to step; side-by-side ledger) | Q4 design list |
