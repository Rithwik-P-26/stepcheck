# Submission checklist

## The deadline

**Saturday, Nov 28, 2026, 3:00 pm PST** (America/Los_Angeles, UTC-8 at that date)
= **Nov 28, 23:00 UTC**
= **Sunday, Nov 29, 03:00 in the owner's local time (UTC+4)**.

Plan to press Submit by **Nov 28, 12:00 pm PST = 20:00 UTC = Nov 29, 00:00 local (UTC+4)**, leaving a 3-hour buffer
for upload or page problems. If the form lets you edit after submitting, use the buffer to improve; do not count on it.

What Devpost requires (from the rules page): project description answering the five questions, a 2-4 minute video,
public GitHub access to all code with setup instructions and third-party services named, the full team roster, a
development disclosure and an AI disclosure, and one private contact form per person.

"Owner" = the human entrant. "Lead" = the lead Claude Code session. Deadlines below are in the owner's local time
(UTC+4) with UTC in brackets.

## Steps, in order

Everything only the owner can do, with file and line, is collected in `OWNER_TODO.md`.

| # | Step | Who | Done by (local, UTC+4) | Done |
|---|---|---|---|---|
| 1 | **v2 fixes and v2 re-test** land; `docs/EVALUATION.md` and `evals/results/summary.json` updated with v2 numbers on fresh data. Done 2026-11-23: fixes in `docs/devlog/photo-fix.md` and `robustness-fixes.md`; re-test on the fresh split `heldout2` in `docs/EVALUATION.md` Part A, numbers in `evals/results/v2/summary.json` (the v1 `evals/results/summary.json` is kept as the before record) | Lead | Nov 25, 23:59 (19:59 UTC) | [x] |
| 2 | ~~Own handwritten photos~~: dropped, the owner has none. The evaluation uses the synthetic fresh split plus the licensed public real photos | n/a | n/a | [x] |
| 3 | **Tick `evals/data/real/REVIEW.md`** (31 rows, about 10 minutes; 0 ticked today). Fix wrong labels in `labels.jsonl`, run `uv run python -m evals.real.verify_labels`. The v2 real-photo run has already used the unchecked labels: if you correct any label, tell the lead so the real-photo numbers can be re-scored (no model run needed) | Owner | Nov 25, 18:00 (14:00 UTC) | [ ] |
| 4 | **Licence check for the design kit** copied into `web/assets/` (from the design-taste-frontend skill). The repo has no licence file for it. Find the skill's own licence or terms (in the skill's folder or where you got it). If it allows redistribution, copy that licence into `web/assets/` and add the kit to `README.md` "Credits and licences". If it does not, or you cannot find one, ask the lead before publishing (options: get permission, or replace the kit files). Also add the Funnel Display, Funnel Sans and DM Mono fonts (OFL, in `web/assets/fonts/`) to the README credits | Owner (decision), Lead (edits) | Nov 25, 23:59 (19:59 UTC) | [ ] |
| 5 | **Fill the V2 number placeholders** in `docs/submission/` from `PLACEHOLDERS.md`; search until there are no hits. Done 2026-11-23 from `V2_NUMBERS.md`. Owner items left: `OWNER_TODO.md` | Lead | Nov 26, 12:00 (08:00 UTC) | [x] |
| 6 | **Close the README / ARCHITECTURE TODOs** (15 `TODO(submission)` comments: repo URL, video link, results table, model comparison, Claude model names, review notes, credits re-check) | Lead, owner supplies URLs | Nov 27, 18:00 (14:00 UTC) | [ ] |
| 7 | **A4 human review**: fill `docs/submission/A4_HUMAN_REVIEW.md` for real (at least items 1, 2 and 3), then write its summary into `ANSWERS.md` Q3 | Owner | Nov 26, 23:59 (19:59 UTC) | [ ] |
| 8 | **Privacy scrub and public GitHub repo.** Item 3 of `A4_HUMAN_REVIEW.md` first. Then create a public repo, `git init` (none exists yet), check `.gitignore` covers `.venv/` (it does) and `.env`, commit, push. The repo is about 54 MB without `.venv` (most of it `evals/`) and has no file over 20 MB, so it stays under GitHub's per-file limit. Check the README renders and the licence file is there | Owner | Nov 27, 12:00 (08:00 UTC) | [ ] |
| 9 | **Fresh-clone test**: clone the public repo into a new folder and follow the README Quickstart once (typed example + sample photo) | Owner | Nov 27, 14:00 (10:00 UTC) | [ ] |
| 10 | **Record the video** with `VIDEO_SCRIPT.md` (real mode, not "Demo mode"; local model only; no personal data on screen). 2:00-4:00, label skipped waits | Owner | Nov 27, 20:00 (16:00 UTC) | [ ] |
| 11 | **Upload the video** to YouTube or Vimeo, enable embedding, open the link in a private window (signed out) and check it plays | Owner | Nov 27, 23:59 (19:59 UTC) | [ ] |
| 12 | **Devpost project page**: create the project, list the team (solo: only you), paste the five answers from `ANSWERS.md`, add the video URL and GitHub URL, add 3-5 screenshots from `docs/media/ui/` (the photo in `result-real-photo-*` is a synthetic page despite the name; call it synthetic, and do not use a screenshot that shows the "Demo mode" badge as the working product; see `VIDEO_SCRIPT.md`), include the AI disclosure (`AI_DISCLOSURE.md`, shortened) and the development disclosure (ANSWERS Q2). Do **not** select Best Use of Prune or Best Use of Momen | Owner | Nov 28, 12:00 (08:00 UTC) | [ ] |
| 13 | **Participant Contact & Sponsor Opt-In form**: your certificate name and your own contact email; sponsor opt-ins optional (`SPONSOR_NOTES.md`) | Owner | Nov 28, 12:00 (08:00 UTC) | [ ] |
| 14 | **Final read-through**: every number in the Devpost text matches `docs/EVALUATION.md` / `evals/results/v2/summary.json` / `V2_NUMBERS.md`; no `[OWNER:` left (V2 placeholders already gone); real-photo numbers say whether labels are human-checked; links open signed out; video plays | Owner | Nov 28, 22:00 (18:00 UTC) | [ ] |
| 15 | **Submit** on Devpost | Owner | **Nov 29, 00:00 local (Nov 28, 20:00 UTC; 12:00 pm PST)**, hard limit Nov 29, 03:00 local | [ ] |

## Things that must stay true in everything submitted

- Synthetic data is called synthetic every time.
- v1 → v2 photo numbers are on different splits and are never presented as a paired comparison; numbers on data the
  fix was tuned on (old test split, real photos, real failure photos) are labelled as such.
- The three known v2 bugs (`ANSWERS.md` Q5) stay in the limits answer; a later patch is labelled as made after the
  held-out run.
- Real-photo numbers carry "labels written by an AI, not human-verified" until step 3 is done; after it, "checked by
  the owner".
- No invented numbers, quotes, users or reviews. A claim without a source file gets deleted.
- Claude is described as a development and benchmarking tool only, never as part of StepCheck.
- No passwords, keys, personal emails or home-folder paths in the repo, the video or the Devpost text.
- Mock mode ("Demo mode") is never presented as the working product.
