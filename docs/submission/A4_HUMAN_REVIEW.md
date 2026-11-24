# Owner's review of AI-written work (rubric A4)

**For the owner to fill in. Nothing below has been filled in by an AI, and nothing may be.**

## Why this file exists

Rubric item A4 (6 points) asks for two things:

1. Evidence that **a person** checked a **specific** AI contribution (for example, generated code tested against a
   known result, or generated material checked against the project's requirements). 3 points.
2. What that check **found**, and the resulting decision to **keep, change or reject** the AI's work, supported by
   what the check found. 3 points.

The devlogs in `docs/devlog/` show AI agents testing their own and each other's work. That is useful, but it is not
a person checking. This file is the person. A review that finds nothing wrong still counts, as long as it is real and
specific.

## How to write a good entry

- **Name the exact thing.** A file, a function, a screen, a number. Not "the backend".
- **Say what you compared it with.** A known answer you worked out by hand, a requirement in `SPEC.md`, the photo
  itself, a rule you know from class.
- **Write what you actually saw,** including "it was fine". Copy the real output or take a screenshot and save it
  under `docs/submission/review/` (create the folder).
- **Say what you decided and why.** Kept (because ...), changed (what, and the file), or rejected (and what replaced it).
- **Keep it short.** Three to six lines per item is plenty. Judges read this.
- **Never write a check you did not do.** If you skipped an item, write "not reviewed". An empty, honest table is
  better than a full, invented one.

Pattern for one entry (replace every `<...>`):

> I did `<what you ran or opened>` with `<input>`. I expected `<result>` because `<reason>`. I got `<result>`.
> So I `<kept / changed / rejected>` `<the AI's work>`: `<one-line reason>`.

Reviewer: [OWNER: name or initials, as on Devpost]. Dates: fill per item.

---

## 1. The step checker's equivalence logic (most important)

**AI work:** `src/stepcheck/mathcore/equivalence.py` (decides whether a step follows from the step before) and
`src/stepcheck/mathcore/parse.py` (turns text into math). Rule in `SPEC.md`: a step is only "wrong" when the checker
has proof; when unsure it must say "unknown", never "wrong".

Suggested checks (pick at least three, use the **Type steps** tab with the real app running):

- 3 short solutions you write yourself that are **correct** but use different moves (move a term, divide both sides,
  factor, square root with ±). Expected: "correct" every time.
- 3 solutions with **one deliberate mistake** you choose (sign slip, wrong distribution, dropped ± root). Expected: the
  first wrong line flagged, nothing earlier.
- One **rounded** answer (`x = 2/3` then `x = 0.67`). Expected: not called wrong (`docs/RELIABILITY.md` section 3).
- Read the start of `equivalence.py` and `docs/devlog/math-equiv.md` ("An `error` is only returned with a verified
  counterexample") and say whether the code you read matches that rule.

| | |
|---|---|
| Date | |
| What I checked | |
| What I found | |
| What I changed (or kept / rejected, and why) | |
| Evidence (screenshot / output file) | |

## 2. The hint leak guard

**AI work:** `src/stepcheck/hints/guard.py` and `hint.py`. Requirement (`SPEC.md`): hint levels 1 and 2 must not
contain the corrected step or the final answer. The v1 evaluation could only test arithmetic, combine-like-terms and
expand cases (`docs/EVALUATION.md` Part B 4.2 c). The v2 evaluation covered all 15 categories, 8 of 20 cases equation
or inequality solving, with 0 leaks found (Part A, A3.5), but its automatic check matches text verbatim only. Your
check, by a person, on equations you choose yourself, is still the independent one.

Suggested checks:

- Type 3 equation solutions with a mistake (for example `3x+5=20`, `3x=25`, `x=25/3`). Read hint level 1 and level 2.
  Does either one state the right next line or `x = 5`? Does it still point at the right place?
- Note whether the hint says "Written by the local model" or is a template.

| | |
|---|---|
| Date | |
| What I checked | |
| What I found | |
| What I changed (or kept / rejected, and why) | |
| Evidence | |

## 3. Privacy scrub before the repo goes public

**AI work:** the agents were told never to write personal data or absolute home paths, and the hardening agent
scrubbed some (`docs/devlog/hardening-review.md`, "Scrub"). The real photos were re-encoded without metadata
(`docs/devlog/real-photos.md`). The app is meant to load nothing from the internet (`src/stepcheck/api/security.py`,
the Content-Security-Policy).

Suggested checks (from the repo root):

- Search for home-folder paths, your user name, your email and your real name:
  `grep -rIn --exclude-dir=.venv --exclude-dir=node_modules -e "/Users/" -e "<your user name>" -e "<your email>" .`
  Expected: no hits outside places you are happy to publish.
- Look at `git status` / the file list that will be pushed: no `.env`, no screenshots with your desktop, no
  `.taste-skill` reports with absolute paths.
- Open the app with the browser's network panel open and run one check. Expected: requests only to `127.0.0.1`.
- Open two real photos from `evals/data/real/images/` and confirm no people's names or faces are visible.

| | |
|---|---|
| Date | |
| What I checked | |
| What I found | |
| What I changed (or kept / rejected, and why) | |
| Evidence | |

## 4. The interface

**AI work:** everything under `web/` except the third-party kit, fonts and KaTeX. Requirements: `SPEC.md` section 4
(highlight never colour-only, light and dark, keyboard, 375 to 1440 px, short kind copy).

Suggested checks:

- Do the main flow once with the mouse and once with only the keyboard (Tab, Enter, arrows).
- Read every message on the error screens (blurry photo, model not running, word problem). Would a tired student
  know what to do next?
- Open it on your phone-sized window (about 390 px). Anything cut off or overlapping?

| | |
|---|---|
| Date | |
| What I checked | |
| What I found | |
| What I changed (or kept / rejected, and why) | |
| Evidence | |

## 5. The evaluation method and its labels

**AI work:** `docs/EVALUATION.md`, `evals/` (generator, renderer, harness), and the real-photo labels.

Suggested checks:

- Read the top of `docs/EVALUATION.md` ("Which numbers are which", the headline) and Part A sections A6 and A7. Is
  anything claimed that the data cannot support?
- Open 5 synthetic test images from `evals/data/heldout2/images/` and compare each with its case in
  `evals/data/heldout2/cases.jsonl` (same lines? is the labelled first wrong step really wrong?).
- Pick 3 rows from `evals/results/v2/image_lines__test__heldout2.jsonl` and check that the recorded verdict matches
  the image (for example `clt-0014__messy`, the demanding case in `ANSWERS.md` Q4, and `ari-0023__photo`, the page
  that passed as correct with a hidden mistake).
- **Real-photo labels:** go through `evals/data/real/REVIEW.md` and tick each row you agree with (about 10 minutes).
  Fix wrong labels in `labels.jsonl` and re-run `uv run python -m evals.real.verify_labels`. Write here how many you
  ticked and how many you changed.

| | |
|---|---|
| Date | |
| What I checked | |
| What I found | |
| What I changed (or kept / rejected, and why) | |
| REVIEW.md: rows ticked / rows corrected | |
| Evidence | |

## 6. The claims in the Devpost text and the video

**AI work:** `docs/submission/ANSWERS.md` and `VIDEO_SCRIPT.md` (drafted by a Claude agent).

Suggested checks:

- For 5 numbers in `ANSWERS.md`, open the cited file and find the number yourself (`docs/submission/V2_NUMBERS.md`
  lists the source file of every v2 number).
- Read every sentence that describes you, your experience or your review. Is it true? Delete anything that is not.
- Every `[OWNER: ...]` marker is gone before submitting (the V2 number placeholders are already filled;
  `OWNER_TODO.md` lists what is left).

| | |
|---|---|
| Date | |
| What I checked | |
| What I found | |
| What I changed (or kept / rejected, and why) | |
| Evidence | |

---

## Summary for the Devpost answer (Q3, "AI used during development")

Write this last, from the entries above. Two or three sentences. Name **one** specific AI contribution, the check,
the finding, and the decision.

[OWNER: ]
