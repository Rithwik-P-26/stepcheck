# Owner to-do before submitting

Only the owner (the human entrant) can do or decide the items below. Nothing here has been filled in by an AI, and
nothing may be. Line numbers are as of 2026-11-23; if a file changes, search for `[OWNER` instead.

**Deadline: Saturday Nov 28, 2026, 3:00 pm PST = Nov 28, 23:00 UTC = Sunday Nov 29, 03:00 local (UTC+4).** Plan to
press Submit by Nov 29, 00:00 local (Nov 28, 20:00 UTC) to keep a 3-hour buffer (`SUBMISSION_CHECKLIST.md`).

## 1. `[OWNER: ...]` markers to fill (or delete with their sentence)

| # | What it needs | Where |
|---|---|---|
| 1 | One or two true sentences on the need, from your own or a classmate's experience, or a source you have read (title + link). Rubric V1 | `ANSWERS.md:32` (Q1 "The situation") |
| 2 | One solver app you have used, with a link to its own page describing what it shows; or delete the row | `ANSWERS.md:47` (Q1 comparison table) |
| 3 | Confirm the project is new; say what existed before Nov 21, if anything | `ANSWERS.md:82` (Q2) |
| 4 | The design kit's licence once you have decided (see section 2) | `ANSWERS.md:100` (Q2 third-party parts) |
| 5 | One or two sentences on what you personally decided, wrote or reviewed | `ANSWERS.md:106` (Q2 "Who did what") |
| 6 | After ticking `evals/data/real/REVIEW.md`: replace the sentence with "checked by the owner on <date>, N labels corrected" | `ANSWERS.md:277` (Q3 "What the numbers do not show") |
| 7 | The A4 human check: one specific AI contribution, how you checked it, what you found, keep/change/reject and why (from `A4_HUMAN_REVIEW.md`) | `ANSWERS.md:300` (Q3 "The human check") |
| 8 | ~~The public GitHub URL~~ DONE 2026-11-24: `https://github.com/Rithwik-P-26/stepcheck` (the repo must be made public before submitting) | `ANSWERS.md:312` (Q4 Access) |
| 9 | Keep only the "what is next" plans you actually intend | `ANSWERS.md:416` (Q5) |
| 10 | The one specific thing you checked, and what you found and decided, in a few spoken words | `VIDEO_SCRIPT.md:174-175` (3:15-3:35) |
| 11 | ~~GitHub URL as the closing label~~ DONE 2026-11-24 (script text only; the video itself says "link in the description") | `VIDEO_SCRIPT.md:186` (3:35) |
| 12 | The exact Claude model name(s) shown in your Claude Code session (`/model` or `/status`) | `AI_DISCLOSURE.md:38` |
| 13 | What you actually reviewed (from `A4_HUMAN_REVIEW.md`); say so where you did not review | `AI_DISCLOSURE.md:88` |
| 14 | That you reviewed and edited the submission drafts, once you have | `AI_DISCLOSURE.md:94` |
| 15 | Reviewer name or initials, as on Devpost | `A4_HUMAN_REVIEW.md:35` |
| 16 | Your real review in the tables of items 1-6 (at least 1, 2 and 3), "not reviewed" where you skipped | `A4_HUMAN_REVIEW.md` sections 1-6 |
| 17 | The two- or three-sentence summary for Devpost Q3 | `A4_HUMAN_REVIEW.md:183` |

## 2. Decisions and checks only the owner can make

| # | Item | What to do | Where |
|---|---|---|---|
| A | **Licence and copyright name** | The repo is under MIT with "Copyright (c) 2026 StepCheck contributors". Confirm MIT is what you want and whether the copyright line should carry your name instead | `LICENSE`, `README.md` "Credits and licences" |
| B | **Design kit redistribution rights** | The kit copied into `web/assets/` (design-taste-frontend, tasteskill 2.5.1) has no licence file; nothing found grants or refuses redistribution. Get the licence or written permission and copy it into `web/assets/`, or ask the lead to replace the kit with own CSS/JS before the repo goes public. Same question for `web/.taste-skill/*.json` | `docs/LICENSES.md` red flag 1 |
| C | **Unused brand icons** | `web/assets/ui/icons/` holds 31 files including third-party brand marks (Visa, Mastercard, GitHub, Slack, ...) that the page never uses. Recommendation: delete `web/assets/ui/icons/` and the unused fragment folders, keep `web/assets/ui/ui.js` and `base.css` (imported by `layout.js`), then check the page in a browser. Nothing has been deleted yet | `docs/LICENSES.md` red flag 2 |
| D | **Spot-check the 8 Flickr / Openverse licences** | Open the 8 Flickr pages listed and confirm each still shows the listed licence; if not, replace that file with a link-only row | `docs/LICENSES.md` red flag 4 and the per-file table; `evals/data/real/ATTRIBUTION.md` |
| E | **Tick `evals/data/real/REVIEW.md`** | 31 rows, 0 ticked. The real-photo labels and the expected codes of the failure photos were written by an AI. Tick the rows you agree with, fix wrong ones in `labels.jsonl`, run `uv run python -m evals.real.verify_labels`, and tell the lead if anything changed (the v2 real-photo numbers used the unchecked labels and would need re-scoring) | `evals/data/real/REVIEW.md` |
| F | **A4 genuine human review** | Do the checks in `A4_HUMAN_REVIEW.md` for real; this is the only human check in the submission and rubric A4 scores it | `A4_HUMAN_REVIEW.md` |
| G | **Public repo URL** | Create the public GitHub repo (privacy scrub first, `A4_HUMAN_REVIEW.md` item 3) and give the URL to the lead; it goes into `ANSWERS.md`, `VIDEO_SCRIPT.md` and the README `TODO(submission)` comments (6 left in `README.md`) | `SUBMISSION_CHECKLIST.md` steps 6, 8, 9 |
| H | **Demo video and Devpost links** | Record (real mode, local model, synthetic sample page, no personal data on screen), upload to YouTube or Vimeo with embedding on, check it plays signed out, then give the video and Devpost links to the lead for the README | `VIDEO_SCRIPT.md`; `SUBMISSION_CHECKLIST.md` steps 10-11 |
| I | **Devpost project form** | Create the project, team roster (solo), paste the five answers, video and GitHub URLs, 3-5 screenshots (the `result-real-photo-*` screenshots show a synthetic page), AI disclosure and development disclosure. Do not select Best Use of Prune or Best Use of Momen | `SUBMISSION_CHECKLIST.md` step 12; `SPONSOR_NOTES.md` |
| J | **Participant Contact & Sponsor Opt-In form** | One per person: your certificate name and contact email; sponsor opt-ins optional, no payment card anywhere | `SUBMISSION_CHECKLIST.md` step 13; `SPONSOR_NOTES.md` |
| K | **Submit** | Before Nov 28, 3:00 pm PST (Nov 29, 03:00 local, UTC+4); target Nov 29, 00:00 local | `SUBMISSION_CHECKLIST.md` step 15 |

## Note: v2.1 patch

The lead patched the one missed-mistake bug AFTER the held-out run, as the owner asked (src/stepcheck/gate.py, src/stepcheck/pipeline.py, hashes in evals/results/CODE_FREEZE_v2_1.txt). All measured numbers in the drafts are for v2; the replayed effect of the patch is in docs/EVALUATION.md A7b. Before the final read-through, check that no draft claims the bug is still open, and that the repo owner is told the held-out numbers do not describe v2.1 exactly.
