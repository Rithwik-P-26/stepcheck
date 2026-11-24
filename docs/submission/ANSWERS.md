# StepCheck: Devpost project description (draft)

How to use this file:

- The five sections below follow the five questions on the Devpost overview page (section "Project description"),
  in the same order. The public pages state **no character limit**; the submission form itself was not opened
  (it needs a sign-in). If the form turns out to have a limit, cut the "Evidence" sub-bullets first, not the limits.
- **Which numbers are which.** "v2" numbers come from the second, independent evaluation on a **fresh** held-out
  split (`evals/data/heldout2`, synthetic, generated after the v2 code freeze, never tuned on), copied from
  `docs/submission/V2_NUMBERS.md` and `docs/EVALUATION.md` Part A. "v1" numbers come from the first evaluation on the
  old test split (`docs/EVALUATION.md` Part B). v1 and v2 are on **different splits**, so v1 → v2 is not a paired
  comparison. Real-photo numbers are on data the v2 fix was tuned on. All V2 placeholders are filled.
- `[OWNER: ...]` = something only the owner can write (own experience, own review, links). Never fill these with
  made-up content. Delete the bracket if you have nothing true to put there, and drop the sentence with it. The
  full list with line numbers is in `OWNER_TODO.md`.
- Every number has its source in brackets, for the lead's check. Before pasting into Devpost, either keep the source
  tags (judges like them) or move them into a "Sources" line at the end of each answer.
- Repo links: write them as `https://github.com/Rithwik-P-26/stepcheck/blob/main/<path>` (the repo URL is final; it must be public before submitting).

---

## Q1. Who it is for, and why they would use it

**Rubric coverage: V1 (need + use example), V2 (comparison with the current approach), V3 (realistic use).**

**Who.** Students who do algebra homework by hand: linear and quadratic equations, simplifying, expanding and
factoring, fractions, exponents and radicals, simple inequalities.

**The situation.** It is evening, the worksheet is done, and the answer at the back of the book does not match.
The student knows *that* something is wrong but not *where*.

[OWNER: one or two true sentences from your own experience or a classmate's (V1 asks for "credible evidence" of the
need: a firsthand experience, an observation, or a published source you have actually read). If you cite a source,
give its title and link.]

**What StepCheck does about it.** The student photographs (or types) their own working. StepCheck reads each line,
checks every step against the step before it, draws a red box around the **first wrong step on the photo**, names the
kind of mistake ("the 2 wasn't multiplied into every term"), and gives a **hint, not the answer**. Two more hint
levels are there if needed; only the last one shows the corrected step. If it may have misread a line, it says so
("I may have misread this line") instead of calling the step wrong.

**Compared with what students do now (V2).**

| Current approach | What it tells the student | Source |
|---|---|---|
| Answer key at the back of the book | Only whether the final answer matches; not which step went wrong | how answer keys work |
| A step-by-step solver app | Its own full solution, which gives the answer away and still leaves the student to find where their working differs | [OWNER: name one app you have used and link its own page describing what it shows; delete this row if you cannot source it] |
| Asking an AI model "where is my mistake?" | We tested this ourselves (below): the model often misses or misplaces the mistake | `docs/EVALUATION.md` Part A, A3.2 |

Our own test of the third approach: the same local model (Gemma 4 12B) was given the typed steps of 240 held-out
synthetic solutions (a fresh set generated after our code was frozen) and asked which step is the first wrong one.
It found the right step in **57 of 135** mistakes when answering directly and **80 of 135** when asked to reason
first. StepCheck's checker found **135 of 135** on the same cases, with **0 of 105** correct solutions flagged as
wrong [`evals/results/v2/summary.json`: suites `verifier` / `llm_only_direct` / `llm_only_cot`, split
`test@heldout2`, metrics `first_error_accuracy`, `false_alarm_rate`]. Our first evaluation, on a different set, gave
almost the same picture (59 and 81 of 135). Caveat: this was a 12B local model, not a large commercial chatbot, and
the cases are synthetic.

So the benefit is specific: the student finds out **where** they went wrong, on their own page, and still gets to
fix it themselves. It costs nothing and the photo never leaves their computer.

**Can students actually use it (V3)?** What it needs:

- A computer that can run a 7.6 GB local model through Ollama (free). We developed and tested on one machine only:
  an Apple Silicon laptop with 24 GB of memory. Other machines are untested [`docs/EVALUATION.md` Part A, A2;
  `README.md`].
- One-time downloads: Ollama, the model (about 7.6 GB), and the Python packages (via `uv`). After that it works
  offline. No account, no API key, no payment [`README.md` "Cost and privacy"].
- Typed steps work even without the model: the checking is done by sympy, and the hint falls back to a written
  template [`docs/RELIABILITY.md` section 2, "Model down"].
- Patience for photos: a photo takes about 40 seconds on our laptop (median 37.5 s; see Q3 A1).
- The main blocker is hardware: a student without a capable computer cannot run the photo path. A workable route
  is a family or school computer set up once. Typed checking needs no model at all (template hints).

---

## Q2. What was built during the hackathon

**Rubric coverage: event contribution (eligibility), A4 (who did what), supports R1.**

**New project.** StepCheck was started during the event; there was no earlier version.
[OWNER: confirm this. If anything existed before Nov 21, say what it was.]

**Built during the event (all in the public repo):**

| Part | What it does | Where |
|---|---|---|
| Line reader | Cleans the photo, checks blur/darkness/size, splits the page into one crop per line, asks the local model to transcribe each line | `src/stepcheck/vision/`, `src/stepcheck/transcribe/` |
| Step checker | Parses each line into math and decides with sympy whether each step is equivalent to the one before (same value, or same solution set). Unsure means "unknown", never "wrong" | `src/stepcheck/mathcore/` |
| Mistake namer | Names the kind of mistake with hand-written rules (sign error, distribution error, ...), not with the model | `src/stepcheck/mathcore/diagnose.py` |
| Hint writer + leak guard | The model words a hint; a sympy guard rejects any level-1/2 hint that contains the corrected step or the final answer and uses a template instead | `src/stepcheck/hints/` |
| Web app | Photo or typed input, editable transcript, highlight on the photo, step list, diagnosis, three hint levels, light and dark | `web/` |
| Evaluation kit | 360 generated algebra solutions with known first mistakes, a second fresh set of 360 (`heldout2`) generated after the v2 code freeze for the re-test, synthetic handwriting renderer, test harness, results | `evals/` |
| Failure tests | Injected faults, fuzzing, abuse inputs | `tests/hardening/`, `docs/RELIABILITY.md` |
| v2 photo fixes (after the first evaluation) | `:` read as division when the line means it; an unchecked last line or an approximate step no longer gives "correct"; binder-hole blobs dropped by the segmenter; more stacked-fraction layouts kept on one line; a page-level scope check refuses systems of equations, notes and scribbles; a misread gate turns a possible misreading into "I may have misread this line" instead of an accusation, with one whole-page re-read before any photo accusation [`docs/devlog/photo-fix.md`, `docs/devlog/robustness-fixes.md`] | `src/stepcheck/gate.py` (new), `src/stepcheck/pipeline.py`, `src/stepcheck/mathcore/parse.py`, `src/stepcheck/mathcore/scope.py` (new), `src/stepcheck/vision/segment.py`, `src/stepcheck/transcribe/confidence.py`, `src/stepcheck/transcribe/transcribe.py` |

**Third-party parts we did not build:** the Gemma 4 12B model and Ollama (run the model), SymPy (math), OpenCV
(image processing), FastAPI (web server), KaTeX (math display), the design-taste-frontend kit copied into
`web/assets/` (page layout, tokens, motion), Lucide icons, and open-licence fonts. Full list with licences:
`README.md` "Credits and licences" and `docs/LICENSES.md`. [OWNER: add the licence of the design kit once checked;
see `SUBMISSION_CHECKLIST.md`.]

**Who did what.** Solo entry. Most of the code, tests and docs were written by Claude Code agents, each working on
one module against a written contract (`SPEC.md`), under the owner's direction. Each agent logged what it produced,
how it was checked and what it changed in `docs/devlog/`. The evaluation was run twice by agents that did not build
the product, each time on frozen code: v1, then v2 on a fresh split generated after the v2 freeze. [OWNER: one or
two sentences on what you personally decided, wrote or reviewed.]

**Where to see it in the demo:** the whole flow at 0:25-1:45, the evidence at 1:45-2:15, failure handling at
2:15-2:55 (timestamps from `VIDEO_SCRIPT.md`; update after recording).

---

## Q3. How AI is used

**Rubric coverage: A1 (model choice), A2 (design choices with measured effect), A3 (quality check + limits),
A4 (AI-assisted development checked by a person).**

### AI in the finished project

**Model and jobs.** One local model, **Gemma 4 12B** (`gemma4:12b`, Apache-2.0, 11.9B parameters, 4-bit, 7.6 GB),
run by Ollama on the student's own computer. It has exactly two jobs:

1. **Read**: transcribe each handwritten line into math text (and, on a photo where a step looks wrong, read the
   whole page once more as a second opinion).
2. **Word the hint**: turn an already-verified diagnosis into a short question for the student.

It never decides whether a step is right or wrong, and it does not choose the mistake type. sympy and hand-written
rules do that. [`docs/ARCHITECTURE.md` "Design decisions"; model facts from `docs/EVALUATION.md` Part B section 1.]

#### A1. Why this model

- **Fits the user's situation:** free, no account, runs on the student's own laptop, works offline, and the photo of
  their homework is never uploaded. One model handles both images and text, so there is one download.
- **Cost:** $0 per check.
- **Speed:** typed steps with a mistake 3.5 s median (5.8 s p95) on an idle laptop, almost all of it the hint; a
  correct typed solution needs no model call (0.004 s median) [v1: `evals/results/summary.json` suite
  `latency_idle`, config `typed`; suite `verifier`, metric `latency_p50_s`]. A photo takes longer. In v2 the median
  was **37.5 s** (p95 76.1 s), timed by the test harness on 90 fresh pages with the machine idle and the hint off;
  pages where the whole-page second reading ran (48 of 90) took 48.2 s median, the others 30.6 s. A hint adds about
  6 s on a page with a mistake. v1 took 25.1 s median (37.8 s p95) with the separate idle-latency script, or
  27.9 / 44.4 s in the same harness timing; the second reading is most of the increase
  [`evals/results/v2/image_lines__test__heldout2.jsonl`; `docs/EVALUATION.md` Part A, A3.1 and A6].
- **Good enough at the job, on synthetic handwriting:** on the fresh split it read **337 of 387 lines exactly**
  (87.1%, CI 83.7-90.2) from line crops (v2, fresh synthetic split; v1 on the old split: 338 of 379, 89.2%). Messy
  handwriting is the weak spot: 74 of 99 lines [`evals/results/v2/summary.json`: suite `image_lines`, split
  `test@heldout2`, metric `transcription_normalized_exact`].
- **What we compared it with, honestly:**
  - The only other free candidate, `gemma4:31b-cloud`, answered our one test request with HTTP 402 (payment
    required), so we could not run it [`evals/results/cloud_model_check.txt`]. There is **no head-to-head between free
    models**.
  - As a benchmark only, fresh Claude subagents read held-out synthetic pages blind: 40 pages in v1 (175 of 175
    lines exactly) and 40 fresh pages in v2 (166 of 166 lines exactly). Fed through StepCheck's own checker, their
    readings gave 40/40 right verdicts both times. Our product on the same pages: 30/40 in v1 (McNemar p = 0.002);
    in v2 **26/40 vs 40/40, McNemar p = 0.0001** (0 vs 14 discordant pages)
    [`evals/results/v2_reference/reference_reader__test__heldout2.jsonl` paired with
    `evals/results/v2/image_lines__test__heldout2.jsonl` by case key; `docs/EVALUATION.md` Part A, A3.3]. Claude is a
    paid cloud service and would mean uploading the student's photo, so it does not fit the brief (free, private,
    offline). It shows how much better reading would help, and that the checker is not the weak part.

#### A2. Three design choices, each measured

**(1) "The model reads, sympy decides."** Instead of asking the model whether the math is right, every step is
checked by sympy.

| Same 240 typed, held-out, synthetic cases (v2, fresh split) | Right verdict | First wrong step found | Correct work flagged as wrong |
|---|---|---|---|
| StepCheck checker (sympy) | **240/240** | **135/135** | **0/105** |
| Model alone, direct answer | 156/240 (65.0%) | 57/135 | 6/105 |
| Model alone, reasoning first | 183/240 (76.2%) | 80/135 | 2/105 |
| Model alone, "thinking" mode (v1 only, 60-case subset; not re-run in v2) | 6/60 (54 timed out at the 90 s limit) | not measured (subset had no mistakes) | 0/60 |

Paired McNemar tests, whole case: p = 1.0e-25 (direct) and 1.4e-17 (reasoning); correct work flagged as wrong:
0 vs 6, p = 0.031 (direct), 0 vs 2, p = 0.5 (reasoning) [`evals/results/v2/summary.json`: suites `verifier`,
`llm_only_direct`, `llm_only_cot`, split `test@heldout2`, metrics `verdict_accuracy`, `first_error_accuracy`,
`false_alarm_rate`, `mcnemar_p__verdict_accuracy`; thinking mode: `evals/results/summary.json`, config
`gemma4:12b +think`]. On the fresh split the checker caught all 11 mistakes where a student did something to one side
of an equation only; the model alone caught none of them [`docs/EVALUATION.md` Part A, A3.2]. A worked example from
v1: a student subtracted 48 on the left side only; the model said "subtracted 48 from both sides, correct",
describing what should have happened [`docs/EVALUATION.md` Part B section 5, item 7]. Limit: the typed cases are
clean and in scope by construction, so 100% is a ceiling, not a real-world rate.

**(2) Per-line crops instead of the whole page in one call.** We read each line separately for two reasons: every
step gets its own box, so the error can be drawn on the photo; and on the dev split, whole-page reading silently
"corrected" 3 of 7 misread wrong lines (hiding the student's mistake), while per-line reading did that 0 of 4 times
[`docs/devlog/transcription.md`]. The held-out v1 test then went **against** us on overall accuracy: whole-page
79/90 vs per-line 66/90 (p = 0.015), mostly on messy and notebook pages [`evals/results/summary.json`:
`image_lines [gemma4:12b] vs image_full [gemma4:12b]`, metric `mcnemar_p__verdict_accuracy`]. We report this
rather than hide it. What we did about it: the product keeps per-line crops as the reading, because they give each
line its own box on the photo, and uses one whole-page reading only as a second opinion before it accuses a step on
a photo (one extra model call, only on pages with an accusation). Reading the whole page on every photo and treating
every disagreeing line as uncertain (a hybrid) was simulated on the old split and dropped: it removed every false
alarm but found the first wrong step exactly on only 27 of 45 mistakes, gave no verdict on 24 of 90 pages, and costs
an extra call on every photo [`docs/devlog/photo-fix.md` section 2, designs b and c]. v2 result on the fresh split:
the whole page in one call is **still more accurate**: whole case 79/90 (87.8%, CI 81.1-94.4) vs per-line 67/90
(74.4%, CI 64.4-83.3), McNemar p = 0.017 (5 vs 17 discordant pages); first wrong step 42/46 vs 35/46; correct pages
flagged as wrong 2/44 vs 3/44 [`evals/results/v2/image_lines__test__heldout2.jsonl`,
`evals/results/v2/image_full__test__heldout2.jsonl`; `docs/EVALUATION.md` Part A, A3.1]. So this choice is
justified by the box on the photo, not by accuracy, and on fresh pages the "silent correction" worry did not
outweigh the accuracy gap.

**(3) Hints with a leak guard.** Hints at levels 1 and 2 must not give away the corrected step or the answer. A
sympy guard checks every model hint and swaps a leaking one for a template. On 20 fresh error cases covering all 15
problem categories (8 of them equation or inequality solving): the guard accepted 18/20 model hints at level 1 and
18/20 at level 2 (the other 2, both exponent-rule cases, became templates); **0/18** accepted hints contained the
corrected step or the final answer at either level; read by hand, **0 of 20** at each level gave the answer away
[`evals/results/v2/summary.json`: suite `hint_quality`, metrics `hint_from_llm_passed_guard`,
`hint_contains_corrected_step`; `docs/EVALUATION.md` Part A, A3.5]. In fault tests, a model hint that leaked
"x = 2" was replaced and the leaked text never shown [`docs/RELIABILITY.md` section 2]. Limit: the automatic check
matches text verbatim, so it is a lower bound; the hand reading covers only these 20 cases. (In v1 the 20 cases were
arithmetic, combine-like-terms and expand only, a selection bug in our own evaluation script; fixed for v2.)

#### A3. How quality was checked, and when to trust it

**Method.** Ground truth comes from a generator that injects exactly one labelled mistake (or none) into each
solution; for the first set, an independent sympy validator that does not import StepCheck re-checked all 360
labels. The headline numbers come from a second, **fresh** held-out split (`heldout2`: 240 typed test cases and 90
synthetic handwriting pages), generated with a new seed after the v2 code was frozen, so nothing was tuned on it.
The code was hashed before the first run and re-checked after the last (47/47 files unchanged). Each configuration
ran once. A separate evaluating agent that built neither the product nor the photo fix ran everything; rates come
with n and 95% bootstrap intervals; paired comparisons use exact McNemar tests [`docs/EVALUATION.md` Part A, A2].

**Results (photo numbers are v1 → v2; v1 and v2 are on different splits, so this is not a paired comparison).**

| Input | Data | Correct work flagged as wrong | Whole case right |
|---|---|---|---|
| Typed steps | synthetic, fresh test split | 0/105 | 240/240 |
| Photo (product) | synthetic handwriting; v1 old test split, v2 fresh split | v1: 7/45 (15.6%, CI 5.7-26.3); v2: **3/44 (6.8%, CI 0.0-15.7)** | v1: 66/90 (73.3%, CI 64.4-82.2); v2: **67/90 (74.4%, CI 64.4-83.3)** |
| Photo (product) | 18 real photos (crops of 8 licensed public photos), labels written by AI, not yet checked by a person; v2 was tuned on them | v1: 8/15; v2: 0/15 (cluster CI 0.0-0.0) | v1: 1/18 (9/18 got no verdict); v2: 2/18 (11.1%, cluster CI 0.0-27.3), 16/18 (88.9%) no verdict |

[`evals/results/v2/summary.json`: suites `verifier` and `image_lines`, splits `test@heldout2` / `real`, metrics
`false_alarm_rate`, `verdict_accuracy`, `abstain_rate`; v1 from `evals/results/summary.json`.] More on the v2
photo result (fresh split): the first wrong step was found exactly on 35 of 46 pages with a mistake (2 flagged too
early, 1 missed); no verdict on 17 of 90 pages (v1: 6 of 90); **right 67 of 73 times when it gave a verdict**. By
handwriting style: clean 20/22, notebook 21/23, photo-style 16/22, messy 10/23 (10 messy pages got no verdict)
[`docs/EVALUATION.md` Part A, A3.1]. Naming the mistake type (rules, no model) matched the ground truth in 87/135
typed cases (64.4%) [`evals/results/v2/REPORT.md` section 4].

**Reading the v1 → v2 change honestly.** The v2 changes do what they were designed to do: fewer false accusations,
more "I may have misread this line". They did **not** make the photo path more accurate on fresh pages: whole case
74.4% vs 73.3% in v1, and the false-alarm intervals overlap. On the old split that the fix was tuned on, the same v2
code looked better (0/45 false alarms, 77/90 right); on fresh pages it scored 3/44 and 67/90, so part of that gain
was fitted to the pages we had seen [`docs/EVALUATION.md` Part A, A6]. We report the fresh numbers as the result.

**What v1 found, and what we changed.** The blind reference reader showed the checker made no mistake when the lines
were read correctly (40/40), so photo errors were reading errors. The v1 test traced them to five causes: a `÷` read
as `:` (in-scope page refused), a hole-punch read as `\frac{1}{2}`, stacked fractions split across two crops, an
unreadable last line letting a wrong page pass as correct, and out-of-scope real photos (a system of equations, a
topology board) getting a confident verdict [`docs/EVALUATION.md` Part B section 7]. v2 fixes: `:` is read as
division when the line means it; an unchecked last line or an approximate step no longer gives "correct"; binder-hole
blobs are dropped by the segmenter; more stacked-fraction layouts are kept on one line; a page-level scope check
refuses systems, notes and scribbles; and a misread gate turns a possible misreading into "I may have misread this
line" instead of an accusation, with one whole-page re-read before any photo accusation [`docs/devlog/photo-fix.md`,
`docs/devlog/robustness-fixes.md`]. The fresh test found that three problems remain (Q5).

**When you can rely on it.**

- **Typed steps, in scope:** in the final tests the checker never called a correct step wrong: 0 of 105 correct test
  solutions (in both evaluations), 0 of 529 hand-written valid step pairs, and 0 of 4,087 equivalent pairs in a
  7,500-case fuzz test with an independent oracle (before the fixes listed under A4, these tests found 9 such errors)
  [`docs/RELIABILITY.md` sections 1 and 3]. When it is unsure it says "couldn't check this step" instead.
- **Photos:** only as good as the reading. On fresh synthetic pages it was right 67 of 73 times when it gave a
  verdict, but it gave no verdict on about 1 page in 5, and on 10 of 23 messy pages. Always look at "What I read"
  first; lines the model was unsure about are marked, and you can fix any line and re-check without a new photo.
- **Real photos:** on 18 crops of licensed public photos (mostly teachers' chalkboards) the model read 13 of 85
  lines exactly (15.3%, CI 8.2-22.4; v1: 12 of 85), so StepCheck gave no verdict on 16 of 18 and flagged 0 of 15
  correct photos as wrong (v1: 8 of 15). These photos were used to tune v2 and their labels are AI-written, so these
  are development numbers, not estimates [`evals/results/v2/image_lines__real.jsonl`; `docs/EVALUATION.md` Part A,
  A5].
- **Not checked at all:** word problems, geometry, systems of equations, trigonometry, calculus, matrices, proofs.
  These should get "can't check this", not a verdict.

**What the numbers do not show.** Real-world accuracy on students' own photos (the test pages are generated, one tidy
mistake each, fonts instead of handwriting); performance with several mistakes or skipped steps; whether hints help
students learn (we counted leaks only); speed on other computers; a comparison between free models. The real-photo
set is small (18 crops of 8 public photos, mostly teachers' boards), v2 was tuned on it, and its labels were written
by an AI and are not yet checked by a person [`evals/data/real/REVIEW.md`]. [OWNER: once you tick REVIEW.md, change
this sentence to "checked by the owner on <date>, N labels corrected".]

### AI used during development (A4)

**Tools.** Claude Code (Anthropic) with parallel subagents, one per module, against the written contract in `SPEC.md`.
Skills used: `design-taste-frontend` (page design and its browser checks), `code-review` (on the API and pipeline).
Full list: `AI_DISCLOSURE.md`.

**AI checking AI (supporting evidence, not the human check).** Every agent logged its tests and what they changed
(`docs/devlog/`). Four examples where a check changed the work or the claims:

- A review agent's fuzz test and hand-written probes found the checker calling 9 correct steps wrong (rounded
  decimals, `1/2x`, an `x` read as `×`). Fixed, each with a regression test; 0 of 4,087 equivalent fuzz pairs after
  the fix [`docs/RELIABILITY.md` sections 1 and 3].
- A live hint run showed `\times` arriving as a TAB character (`\t` inside JSON), so a good hint was wrongly rejected.
  Fixed, with a regression test [`docs/devlog/hints.md`].
- The first evaluating agent found a bug in its own hint-check script (wrong case order), fixed it with a test, and
  reported the as-run results with the gap stated [`docs/devlog/experiments.md` item 12].
- The second evaluating agent, on fresh pages, showed that the photo fix's gain on the pages it was tuned on
  (77/90) did not carry over (67/90) and found three remaining bugs. We report those numbers instead of the tuned-on
  ones, and the bugs are listed in Q5 [`docs/EVALUATION.md` Part A, A6-A7].

**The human check (owner).** [OWNER: fill from `A4_HUMAN_REVIEW.md`: name ONE specific AI contribution you
checked, how (what you ran or read, against what known result or requirement), what you found, and whether you
kept, changed or rejected it and why. Then a second one if you have it. This is the part A4 scores; do not leave it
generic.]

---

## Q4. How to access and use it, and what it achieves

**Rubric coverage: R1 (main flow), R2 (two ordinary cases, a repeat, a demanding case), D1-D4 (design),
V3 (requirements).**

**Access.** Public repo: https://github.com/Rithwik-P-26/stepcheck. No hosted version (it runs on the student's own computer by design).

- Needs: macOS or Linux, about 8 GB free disk, Ollama, `uv`. Tested only on an Apple Silicon laptop with 24 GB.
- Internet: only for the one-time download. No account, no key, no cost.
- Steps: `ollama pull gemma4:12b`, `uv sync`, `uv run python -m stepcheck`, open `http://127.0.0.1:8000`
  [`README.md` "Quickstart"; troubleshooting in `docs/SETUP.md`].
- Mock mode (`STEPCHECK_MOCK=1`) shows fixed example reports without the model, for looking at the interface only.
  It is labelled "Demo mode" in the app. The demo video does **not** use it.

**Main task and what counts as success.** Photo or typed steps in → the report says either "correct", or marks the
**first** wrong step (on the photo too), names the mistake, and gives a level-1 hint that does not contain the
corrected step or the answer. Anything it cannot check, including a line it may have misread, must come back as a
clear "can't check this" or "I may have misread this line" with a next step, never a guess.

**Cases (R2).** Ordinary cases and the demanding typed case were picked by a fixed rule (lowest test ids at difficulty
1 and 3), not by outcome [`evals/results/REPORT.md` section 8]. The demanding photo case was picked by a rule fixed
before any v2 run: the lowest-id difficulty-3 test page whose page is rendered in the messy style (v1's hardest
style) [`docs/submission/V2_NUMBERS.md`]. All photo cases are synthetic handwriting.

| Case | Input | Should happen | Actually happened | Evidence |
|---|---|---|---|---|
| Ordinary 1 | `ari-0012`: `\frac{3}{4}+\frac{11}{8}` → `\frac{6}{8}+\frac{11}{8}` → `\frac{17}{8}` (correct), typed and as a synthetic handwritten photo | "correct" | "correct" in both in v1 (typed verifier; photo per-line). v2: not re-run on this page (`ari-0012` in the fresh split is a different, typed-only problem) | `REPORT.md` section 8 |
| Ordinary 2 | `ari-0016`: `9\cdot 2-2\cdot 8` → `18-2\cdot 8` → `18-17` → `1` (mistake at step 2: 2·8 is 16), typed | first error at step 2 | step 2 flagged | `REPORT.md` section 8 |
| Ordinary 3 (live) | the README example `2(x+3)=14`, `2x+3=14`, ... as a synthetic photo | step 1 (the second line) flagged as a distribution error, hint without the answer | `error_found` at step 1, `distribution_error`, model hint passed the guard (live run with the v1 code; re-shown with v2 in the demo) | `docs/devlog/pipeline.md`; demo 0:25-1:10 |
| Repeat | 10 cases run 3 times each (typed and photo) | same verdict every time | Typed: 10/10 identical (v1 and v2). Photo v1: 10/10 identical, all 10 correct solutions, 2 of them the same false alarm every time. Photo v2 on 10 fresh pages (5 with a mistake, 5 correct): 10/10 gave the same verdict and step on all 3 runs, but only 18 of the 30 runs were right (one correct page, `ari-0008__clean`, was a false alarm all 3 times; 3 pages got no verdict all 3 times). Consistent is not the same as right | `evals/results/v2/image_lines__test__heldout2__limit10__x3.jsonl`; `docs/EVALUATION.md` Part A, A3.4 |
| Demanding (typed) | `ari-0008`, difficulty 3: `2^2-4(3-4)^3 \div 4` worked down to `5` in 5 steps (negative powers, division, double negatives; correct) | "correct" | "correct" (the model-alone baseline flagged a false error at step 4) | `REPORT.md` section 8 |
| Demanding (photo) | `clt-0014__messy` (fresh split): combine like terms in two variables, difficulty 3, messy synthetic handwriting: `-2x-3y-9+8x^2-3y-8` → `-2x-3y-3y-9-8+8x^2` → `-2x-6y-17+8x^2` | "correct" (no mistake) | `verified_correct`, all 3 lines read correctly (true negative). One page only: messy is the style where the product most often gives no verdict (10 of 23) | `evals/results/v2/image_lines__test__heldout2.jsonl`, item `clt-0014__messy`; image `evals/data/heldout2/images/clt-0014__messy.jpg`; no screenshot taken |

**Design choices that save the student effort (D1-D4).** Screens: `docs/media/ui/` (the photo in
`result-real-photo-*.png` is a synthetic page, `exp-0004__notebook`, despite the file name).

- **The verdict comes first (D1).** The result opens with one sentence ("Step 2 is where it goes wrong") and one main
  button ("Read the hint"); details sit below it.
- **The mistake is shown where it was made (D4).** The wrong line is boxed in red on the student's own photo, linked to
  the same row in the step list: hovering one lights up the other, and arrow keys move between them. A "your step / step 2 should be"
  ledger puts the previous line, the student's line and (on request) the corrected line on aligned rows, with the
  changed part underlined [`docs/devlog/frontend-results.md`].
- **Fix a misread line without retaking the photo (D3).** "What I read" is editable. Change one line and press
  Re-check: the steps are checked again, the highlight stays on the photo, and the photo is not read again
  [`docs/ARCHITECTURE.md` "Editable transcript"; `docs/devlog/frontend-core.md`].
- **Hints in steps, answer last (D4).** "Another hint" goes 1 → 2 → 3; only level 3 shows the corrected step.
- **One consistent system (D2).** Same tokens, type and status colours across results, warnings and error states, in
  light and dark; status is never shown by colour alone (icon + word); status colours measured at 5.18:1 contrast or
  more; full keyboard use; checked at widths from 375 to 1440 px [`docs/devlog/frontend-results.md`,
  `docs/devlog/ui-polish.md`].

---

## Q5. Limits, and what happens when something goes wrong

**Rubric coverage: R3 (two different failure causes handled safely), A3 (limits), honesty about unfinished work.**

**Failures of different causes, and how they are handled (R3).**

| Cause | Example | What the student sees | Evidence |
|---|---|---|---|
| Bad photo | blurry, too dark, too small, blank page, corrupt file | "I couldn't read this photo", the reason, and how to retake it; no verdict | 11/11 synthetic bad inputs (including the word problem below) got exactly the expected code [`evals/results/v2/summary.json` suite `failures`, set `synthetic`, metric `failure_exact_code`] |
| Model not running | Ollama stopped | Photo: "The local AI model isn't running" with how to start it, plus "Type the steps instead". Typed steps still get a full check with a template hint | `docs/RELIABILITY.md` section 2; screenshot `docs/media/ui/model-down-dark.png` |
| Model gives bad output or leaks the answer in a hint | garbage JSON, timeout, a hint with "x = 2" | The verified result is kept; a template hint replaces the model's; the leak is never shown | 8/8 injected-fault scenarios [`evals/results/v2/failures_injected__failures.jsonl`; `docs/EVALUATION.md` Part A, A4] |
| A line it may have misread | a photo step looks wrong, but the page suggests a misreading (the next line follows from the line above, a red-flag read, half of a split fraction) | "I may have misread this line"; no step is called wrong until the student checks the line | 10 of 17 no-verdict pages on the fresh split; the gated line was in fact misread all 10 times [`docs/EVALUATION.md` Part A, A3.6] |
| Out of scope | a word problem; on a photo, a system of equations or lecture notes | "Can't check this kind of problem"; the transcribed lines stay on screen and editable | synthetic word problem → `unsupported_problem_type` [`docs/EVALUATION.md` Part B 4.6]; page scope check: `src/stepcheck/mathcore/scope.py` |
| One line unreadable | one line's model call fails | The other lines are still checked; the failed line becomes an empty editable step with a warning | `docs/RELIABILITY.md` section 2 |
| Math sympy cannot finish | a degree-150 equation | Stops at the per-step time cap (2 s by default); "couldn't check this step", never "wrong" | `docs/RELIABILITY.md` section 2 |

**Where it still fails (honest).**

- **Photo accuracy did not improve on fresh pages.** Whole case right: 74.4% in v2 vs 73.3% in v1 (different
  splits). The v2 changes mainly turned wrong verdicts into "no verdict" (17 of 90 pages, v1: 6 of 90). Reading the
  whole page in one call is more accurate than our per-line product (79/90 vs 67/90, p = 0.017) [Q3 A2 (2)].
- **Messy handwriting:** 10 of 23 messy synthetic pages got no verdict [`docs/EVALUATION.md` Part A, A3.1].
- **Real photos:** on 18 real photos the model read 13 of 85 lines exactly (15.3%), so StepCheck gave no verdict on
  16 of 18 and got 2 of 18 right; it flagged 0 of 15 correct photos as wrong (v1: 8 of 15). The photos were used to
  tune v2 and their labels were written by an AI and are not yet checked by a person
  [`evals/results/v2/image_lines__real.jsonl`].
- **Real out-of-scope photos:** in v1, 10 of 13 real photos that should be refused were refused safely; 3 got a
  confident verdict (a system of equations had 8 of 12 steps marked wrong) [`evals/results/summary.json` suite
  `failures`, set `real`, metric `failure_safe_refusal`]. v2: 13 of 13 refused safely (no verdict), 9 of 13 with the
  exact expected code [`evals/results/v2/failures__real-failures.jsonl`]. v2 was tuned on these 13 photos, so this
  is a development number. Expected outcomes for these photos were written by an AI and are not yet checked by a
  person.
- **Three bugs found by the fresh test** (the code was frozen before the run, so they were not fixed in v2; the first was patched afterwards, labelled as made after the held-out run; a further patch, if one is
  made later, will be labelled as made after the held-out run) [`docs/EVALUATION.md` Part A, A7]:
  1. **"Unknown" can hide a mistake.** When a line cannot be checked, StepCheck says so instead of calling it wrong.
     In v1 one wrong final line that could not be read let a page come out "correct" (with a "step not checked"
     warning) [`docs/EVALUATION.md` Part B section 7, item 2]. v2 fixed that case: an unchecked last line or an
     approximate step no longer gives "correct". But the same thing still happens when the unchecked step is **not**
     the last line: on the fresh split, a misread problem line left the wrong step unchecked and the page passed as
     "correct" with a warning (1 of 46 pages with a mistake, `ari-0023__photo`). **Patched afterwards (v2.1, made
     after the held-out run):** on a photo page any unchecked step now blocks "correct" and gives no verdict. We did
     not re-run the model for it; replaying the stored step statuses says it would turn that page and 2 correct
     pages into "no verdict" (67/90 right would be 65/90), so the measured numbers in this answer are for v2
     [`docs/EVALUATION.md` Part A, A7b].
  2. **Split fractions and phantom lines still happen** on fresh pages: a stacked fraction split into two crops, or
     an extra `\frac{1}{2}` / `\frac{5}{1}` line, caused 3 of the 6 wrong verdicts.
  3. **Confident digit misreads get past the gate**, for example `(1+8)` read as `(4+8)` or `-2x` read as `-1x`
     with no sign of doubt: 2 of the 6 wrong verdicts.
- **Only the first mistake** is diagnosed; later steps are checked against the student's own line.
- **It checks that each step follows, not that the problem is finished** or that the right question was answered.
- **Speed:** a photo takes 37.5 s median on our laptop, and 76.1 s at the 95th percentile.
- **One machine:** all timings and tests are from one Apple Silicon laptop.
- **Scope:** one- or two-variable algebra only (list in Q3).

**Simulated or special conditions.** All test pages and the demo photo are synthetic (generated problems,
handwriting rendered from fonts); the real-photo set is the 18 licensed public photos above. Mock mode ("Demo mode"
badge) shows fixed example reports and is for interface work only; every result in the video and in the tables above
comes from the real pipeline. All failure-injection tests use a scripted fake model; the live model's own mistakes
are measured in the evaluation instead.

**What is next (planned, not built).** [OWNER/lead: keep only items you actually intend; suggestions from the v2
findings:] fix the three bugs above and re-test on another fresh split, labelled as made after this held-out run;
try whole-page reading as the main reading while keeping per-line boxes on the photo, since it was more accurate;
test on many more real student photos with human-checked labels; try a smaller model so it runs on 8-16 GB laptops,
measured the same way.
