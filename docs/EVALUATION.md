# StepCheck evaluation (v2 re-test on a fresh held-out split, then the v1 report)

This file has two parts. **Part A (v2)** was written on 2026-11-23 by a second evaluating agent that did not build
StepCheck, did not build the photo fix and tuned nothing. It evaluates the frozen v2 code on a fresh held-out split.
**Part B (v1)** is the first evaluation, kept word for word as the "before" record.

## Which numbers are which (read this first)

| Label | What it means | Where |
|---|---|---|
| **FRESH** | `evals/data/heldout2`, test split (240 typed cases, 90 page images), generated after the v2 code freeze; nobody tuned anything on it; each configuration run once. **Synthetic**: generated problems and handwriting rendered from fonts, not photos of a student's writing. | Part A, results in `evals/results/v2/*__test__heldout2*` |
| **SEEN / TUNED-ON** | Data the v2 photo fix was diagnosed and tuned on: the v1 dev and test splits, the 18 real photos and the 13 real failure photos (`docs/devlog/photo-fix.md`). Numbers on these are development numbers, not estimates. | Part A sections A6-A7, `photo-fix.md` |
| **v1** | The v1 code on the v1 test split (held out at that time). There is no snapshot of the v1 code, so v1 could not be re-run on the fresh split. | Part B |

**Before and after are on different splits.** v1 numbers come from the old test split; v2 FRESH numbers come from
`heldout2`. Both are synthetic pages from the same generator and renderer, but they have different problems and a
different style mix: in v1 the handwriting style was confounded with the label (for example 20 of 23 `photo` pages had
a mistake), in `heldout2` every style has 11 correct pages and 11-12 with a mistake. A v1-to-v2 difference therefore
mixes a code change with a data change. Treat the comparison as a rough indication, not a paired test.

### Headline (FRESH, synthetic handwriting, 90 test pages, product path = per-line crops + misread gate)

| | v2 on FRESH `heldout2` | 95% CI | Result file |
|---|---|---|---|
| Correct pages flagged as wrong (false alarm) | **3 of 44 (6.8%)** | 0.0-15.7 | `evals/results/v2/image_lines__test__heldout2.jsonl` |
| Whole case right | **67 of 90 (74.4%)** | 64.4-83.3 | same |
| First wrong step found exactly | 35 of 46 (76.1%) | 63.3-87.8 | same |
| No verdict (abstain) | 17 of 90 (18.9%) | 11.1-27.8 | same |
| Right when it gave a verdict | 67 of 73 (91.8%) | 84.9-97.3 | same |
| Latency per page, p50 / p95 (idle machine, hint off) | 37.5 s / 76.1 s | | same |

In plain words: on fresh synthetic pages, the photo path now flags about 1 correct page in 15 as wrong (v1: about
1 in 6, on another split), and it gives no verdict on about 1 page in 5 (v1: 1 in 15). Whole-case accuracy is
**not** better than v1 (74.4% vs 73.3%): the v2 changes turned most wrong verdicts into "I may have misread this"
instead of into right verdicts. On the split the fix was tuned on, the same code scores 85.6% whole case and 0 false
alarms (`docs/devlog/photo-fix.md`); the fresh split shows that part of that gain was fitted to the seen pages.
Synthetic handwriting is not a student's real photo; on real photos (seen, 18 photos) StepCheck abstains on 16.

## A1. What changed from v1 to v2 (from the builders' devlogs, read after all v2 runs were final)

| v1 issue (Part B, section 7) | v2 change | Where |
|---|---|---|
| 1. `:` for division made a page "unsupported" | the parser reads `:` as division when the line clearly means it; ambiguous cases are refused as reading problems | `src/stepcheck/mathcore/parse.py` (`docs/devlog/robustness-fixes.md` 1) |
| 2. an unreadable wrong last line gave `verified_correct` | an unchecked last line or an approximate step can no longer give `verified_correct` | `src/stepcheck/pipeline.py`, `parse.py` (photo-fix 2, robustness-fixes 2) |
| 3. binder holes became lines | the segmenter drops round filled blobs at the page edge | `src/stepcheck/vision/segment.py` (robustness-fixes 3) |
| 4. stacked fractions split across crops | more fraction layouts kept on one line ("fixed for the cases seen") | `segment.py` (robustness-fixes 4) |
| 5. out-of-scope real photos judged | a page-level scope check refuses systems, notes and scribbles before checking | `src/stepcheck/mathcore/scope.py`, `pipeline.py` |
| photo false alarms in general (all traced to misreads) | **misread gate**: before a photo step is called wrong, signals on the page (a later line follows the anchor, a red-flag read, a fraction fragment, an unread tail) turn it into "possibly misread"; a surviving accusation is re-checked once against a whole-page reading | `src/stepcheck/gate.py` (new), `pipeline.py`, `transcribe/confidence.py`, `transcribe/transcribe.py` |
| evaluation hygiene | stratified `--limit`, style assigned independently of the label, the fresh split generator, side-by-side reports | `evals/` (`docs/devlog/eval-hygiene.md`) |

All of these were designed and measured on SEEN data (v1 dev, v1 test, real photos). The code was then frozen
(`evals/results/CODE_FREEZE_v2.txt`, 47 files) and `heldout2` was generated afterwards.

## A2. Setup and method (v2)

- Same machine, runtime and model as v1 (Apple M5 24 GB, Ollama 0.33.2, `gemma4:12b`, temperature 0, think off,
  90 s per call). No paid or cloud model (`gemma4:31b-cloud` returns HTTP 402; not retried).
- **Freeze:** `FREEZE_CHECK_before.txt` (11:39 UTC, before any run) and `FREEZE_CHECK_after.txt` (after the last run):
  47/47 OK, no unlisted files under `src/`. No file under `src/`, `pyproject.toml` or `uv.lock` was edited, and no
  harness code was changed in v2.
- **One run per configuration** on the `heldout2` test split, from one serial resumable script
  (`evals/results/v2/run_all.sh`, log `run_all.log`). Dev-split smoke checks only on `heldout2` dev (3-5 cases,
  `evals/results/v2/dev_smoke/`). No test output was read until every run was final.
- Scoring, alignment, bootstrap CIs (2,000 resamples, seed 0; real photos: cluster bootstrap over the 8 source photos)
  and exact McNemar tests are the same as v1 (Part B section 3). Tables: `evals/results/v2/REPORT.md`; machine-readable:
  `evals/results/v2/summary.json`; counts: `evals/results/v2/analyze_v2.py`.
- **Interruptions and latency.** The laptop ran on battery; it slept with the lid closed during the synthetic-failure
  run and at the start of the real-failure run, which was later restarted on AC power with `--resume` (details in
  `evals/results/v2/DEVLOG_v2.md`). The product run (`image_lines`, 11:45-12:48 UTC) was fully awake in the power log
  and nothing else ran on the machine, so **its latencies are idle-clean**. The later runs (image_full, LLM-only,
  hints, repeats, real photos) ran with light CPU load from other agents' non-model jobs, partly on AC power: their
  timings are labelled "light parallel load" and are not used as headline latency.

## A3. Results on the FRESH split

### A3.1 Photo path: per-line crops (product) vs whole page in one call (FRESH, synthetic)

| Configuration | Whole case | First wrong step exact (of 46) | False alarms (of 44) | Early / late / missed | Abstain | Steps read exactly | Latency p50 / p95 |
|---|---|---|---|---|---|---|---|
| per-line crops + gate (**product**) | 67/90, 74.4% [64.4-83.3] | 35, 76.1% [63.3-87.8] | 3, 6.8% [0.0-15.7] | 2 / 0 / 1 | 17/90, 18.9% [11.1-27.8] | 337/387, 87.1% [83.7-90.2] | 37.5 / 76.1 s (idle) |
| whole page in one call (`image_full`, ablation) | 79/90, 87.8% [81.1-94.4] | 42, 91.3% [82.6-98.0] | 2, 4.5% [0.0-11.1] | 1 / 1 / 1 | 6/90, 6.7% [2.2-12.2] | 357/387, 92.2% [89.4-94.8] | 14.9 / 24.7 s (light load) |

Paired exact McNemar, whole case: per-line only right on 5 pages, whole page only right on 17, **p = 0.017**; first
wrong step p = 0.039; false alarms 3 vs 2, p = 1.0. **Outcome: as in v1, reading the whole page in one call beat
per-line crops on fresh pages** (v1: p = 0.015). The product still uses per-line crops (code frozen); per-line crops
give each step its own box on the photo, which the whole-page mode does not reliably have. The pages where the
second reading ran (48 of 90) took p50 48.2 s / p95 87.5 s; the other 42 took 30.6 / 47.3 s (second reading median
15.5 s).

**By handwriting style (product; FRESH; styles balanced, 11 correct pages each).**

| Style | Whole case | False alarms | Abstain | Steps read exactly | Whole page (ablation): whole case |
|---|---|---|---|---|---|
| clean | 20/22 | 1/11 | 1 | 87/94, 92.6% [86.2-97.9] | 20/22 |
| messy | **10/23** | 1/11 | **10** | 74/99, 74.7% [65.7-82.8] | 16/23 |
| notebook | 21/23 | 1/11 | 1 | 98/100, 98.0% [95.0-100] | 22/23 |
| photo | 16/22 | 0/11 | 5 | 78/94, 83.0% [75.5-90.4] | 21/22 |

Messy handwriting is where the product breaks: 10 of its 23 pages get no verdict.

**By category (product, n = 6 each):** combine_like_terms 6/6; 13 categories 4/6 or 5/6; arithmetic 3/6 (2 of the 3
false alarms). Full tables (by category, error type, difficulty): `evals/results/v2/REPORT.md` section 4.

**Segmentation (no model, 120 test renders incl. 30 style-study re-renders):** line count right on 88.3%
[82.5-94.2], mean IoU 0.879 [0.870-0.888], 97.5% of lines matched at IoU >= 0.5 (`segmentation__test__heldout2.jsonl`).

### A3.2 Typed steps: sympy verifier vs the LLM judging alone (FRESH, synthetic, 240 cases)

| Configuration | Whole case | First wrong step (of 135) | False alarms (of 105) | Abstain | Result file |
|---|---|---|---|---|---|
| sympy verifier (product, typed) | 240/240, 100% [100-100] | 135/135 | 0/105 | 0 | `verifier__test__heldout2.jsonl` |
| LLM only, direct answer (gemma4:12b) | 156/240, 65.0% [58.8-70.4] | 57, 42.2% [33.8-50.0] | 6, 5.7% [1.8-10.5] | 1 | `llm_only_direct__test__heldout2.jsonl` |
| LLM only, short reasoning first | 183/240, 76.2% [70.8-81.7] | 80, 59.3% [51.3-67.5] | 2, 1.9% [0.0-5.0] | 0 | `llm_only_cot__test__heldout2.jsonl` |

Paired McNemar, whole case: verifier vs direct 84 vs 0 discordant, p = 1.0e-25; vs reasoning 57 vs 0, p = 1.4e-17.
False alarms: 0 vs 6, p = 0.031; 0 vs 2, p = 0.5. The LLM judges found 0 of 11 `one_side_only` mistakes and 3-4 of
14 sign errors. The parser change (`:` as division, approximate relations refused) did not change the typed result:
100% again, as on the v1 split. Caveat as in v1: the typed cases are clean templated algebra that sympy can check by
construction, so 100% is a ceiling for this kind of input. The thinking-mode arm was **not re-run** (v1: 54 of 60
calls timed out at 90 s; Part B 4.2).

### A3.3 Blind reference reader (benchmark, not the product; run by another agent)

40 fresh test pages (10 per style, 5 correct + 5 with a mistake each), read blind by 4 Claude subagents
(`evals/results/v2_reference/REFERENCE_V2.md`): Claude read 166/166 lines exactly, and StepCheck's sympy verifier on
Claude's lines got 40/40 pages right with 0/20 false alarms. Paired with the v2 runs on the same 40 pages (case keys
from `mapping.json`): **product 26/40** (2/20 false alarms, 10 abstentions), McNemar 0 vs 14 discordant, **p = 0.0001**;
whole page 34/40, p = 0.031. With a perfect reader the verifier made no mistake, so the product's misses are reading
misses. Claude is never part of StepCheck; these synthetic pages are too easy to rank styles for this reader.

### A3.4 Consistency (repeat x3, FRESH, stratified items that include mistakes)

| Configuration | Items (with mistake / correct) | Same verdict and step all 3 times | Right (of 30 runs) | File |
|---|---|---|---|---|
| verifier (typed) | 10 (6 / 4) | 10/10 | 30/30 | `verifier__test__heldout2__limit10__x3.jsonl` |
| LLM only direct (typed) | 10 (6 / 4) | 10/10 | 12/30 | `llm_only_direct__test__heldout2__limit10__x3.jsonl` |
| per-line photo (product) | 10 (5 / 5) | 10/10 | 18/30 | `image_lines__test__heldout2__limit10__x3.jsonl` |

The typed and photo items are different cases (the selection runs on different pools). Consistent is not right: one
photo page (`ari-0008__clean`) was a false alarm all 3 times and 3 pages got no verdict all 3 times.

### A3.5 Hints (FRESH, 20 error cases, documented round-robin, all 15 categories)

The v1 selection bug is fixed: the 20 cases cover every category, 8 of them equation or inequality solving.

| Level | LLM hint accepted by the guard (rest: template) | Contains the corrected step | Contains the final answer | Read by hand: gives the answer away |
|---|---|---|---|---|
| 1 | 18/20 | 0/18 | 0/18 | 0/20 |
| 2 | 18/20 | 0/18 | 0/18 | 0/20 |

(`hints__test__heldout2.jsonl`; the 2 template hints are both exponent-rule cases.) By hand, the closest call is
`lbs-0015` (student wrote `x=-6` from `-5x=-30`): "Is there a reason the sign changed when you divided by -5?" points
at the sign without stating `x=6`. Automatic containment check is verbatim only, so it is a lower bound.

### A3.6 Failure analysis (FRESH, product; read after all runs were final)

**Wrong verdicts (6 of 90).**

| Page | Outcome | What happened |
|---|---|---|
| `ari-0008__clean` (correct) | false alarm | last line `\frac{5}{3}` split into two crops, read `\overline{5}` (red flag) and `3`; `3` was flagged. Same on all 3 repeats. |
| `ari-0013__messy` (correct) | false alarm | problem line `(1+8)` read `(4+8)` with no red flag; the correct next line was flagged. |
| `rat-0008__notebook` (correct) | false alarm | an extra line read as `\frac{1}{2}` after the last line (the v1 phantom, now at the bottom); it was flagged. |
| `fac-0021__messy` | flag before the real mistake | a phantom first line read as `\frac{5}{1}` became the problem line. |
| `exp-0021__messy` | flag before the real mistake | `-2x` read `-1x` (no red flag). |
| `ari-0023__photo` | **missed: said correct** | problem `5 \div \frac{3}{5}+...` read with `:` and a red flag; the step with the mistake became unchecked, the other 2 pairs checked, so the page passed as `verified_correct` with a "step not checked" warning. |

**Abstentions (17 of 90; 9 on correct pages, 8 on pages with a mistake).** Every one traces to a misread line or
crop; none to image quality or model errors.

| Trigger | Count | Examples |
|---|---|---|
| misread gate (`possible_misread`) | 10 | `rad-0010` `49 \cdot 6` read `49.6`; `ls2-0009` `41-20` read `4/-20`; `ineq-0019` problem `(x-1)` read `(x-11)` |
| unreadable or unparsable read, no gate (`parse_failed`) | 6 | `=` read as `\approx` (2), `x = = 6`, an empty fraction, `x-3` read `x=-3`, a garbled page |
| scope refusal (`unsupported_problem_type`) | 1 | `x=8 \cdot 2` read `x = 8 \cdot \theta z` |

On the 10 gate abstentions the gated line was in fact misread every time, so the gate fired for the right reason;
the cost is that 6 of them were pages with a real mistake that got no verdict.

**The three most common failure modes:** (1) misread lines in messy handwriting end as "no verdict" (10 of 23 messy
pages); (2) segmentation artefacts (a split fraction, phantom `\frac{1}{2}` / `\frac{5}{1}` lines) cause 3 of the 6
wrong verdicts, so v1 issues 3 and 4 are reduced but not gone on fresh pages; (3) confident digit misreads (no red
flag) that the gate cannot see cause 2 wrong verdicts. **New finding:** v1 issue 2 survives in another form: an
unchecked step that is *not* the last line (here, because the problem line was misread) can still let a page with a
mistake pass as `verified_correct`.

## A4. Failures of different causes (rubric R3)

| Set | Label | Result | File |
|---|---|---|---|
| 11 synthetic bad inputs (blank, blurry, dark, tiny, corrupt, not an image, word problem) | SEEN (v1 set) | 11/11 exact code, 11/11 safe | `failures__failures.jsonl` |
| 8 injected model faults (fake model) | no data | 8/8 as expected | `failures_injected__failures.jsonl` |
| 13 real photos that should be refused (expected codes AI-labelled) | SEEN / TUNED-ON | **13/13 safe** (no verdict), 9/13 exact code (v1: 10/13 safe, 6/13 exact) | `failures__real-failures.jsonl` |

The 4 inexact codes are still refusals: text-only whiteboard -> `unsupported_problem_type` (expected `no_math_found`),
topology boards and a graph sketch -> `parse_failed`, `1+1=3-1` with a scribble -> `unsupported_problem_type`
(expected `too_few_steps`).

## A5. Real photos (SEEN / TUNED-ON, AI-labelled, not human-verified)

18 crops of 8 public photos (mostly teachers' chalkboards), labels written by an AI; the photo fix was tuned on them.
Product path, cluster CIs over the 8 source photos (`image_lines__real.jsonl`).

| Measure | v2 | v1 |
|---|---|---|
| False alarms on correct photos | 0/15 (CI 0.0-0.0) | 8/15 |
| Whole case right | 2/18, 11.1% (CI 0.0-27.3) | 1/18 |
| Mistakes found at the right step | 1/3 | 1/3 |
| No verdict | 16/18, 88.9% (CI 72.7-100): `parse_failed` 10 (5 by the misread gate), `unsupported_problem_type` 4, `too_few_steps` 1, `no_math_found` 1 | 9/18 |
| Lines read exactly | 13/85, 15.3% (CI 8.2-22.4) | 12/85 |
| Latency p50 / p95 (light parallel load) | 22.5 / 43.6 s | 24.9 / 43.0 s |

The local model still cannot read most of these photos (15% of lines right); v2 now reports that as "no verdict"
instead of accusing correct work. The set is small, clustered and was used for tuning, so these are not estimates.

## A6. v1 -> v2 (different splits; see "Which numbers are which" at the top)

| Photo path, per-line crops (product) | v1 code, v1 test split (held out then) | v2 code, v1 test split (SEEN / TUNED-ON, `photo-fix.md`) | v2 code, FRESH `heldout2` |
|---|---|---|---|
| False alarms on correct pages | 7/45, 15.6% [5.7-26.3] | 0/45 | **3/44, 6.8% [0.0-15.7]** |
| Flag before the real mistake | 9/45 | 0/45 | 2/46 |
| First wrong step exact | 30/45, 66.7% | 37/45, 82.2% | 35/46, 76.1% [63.3-87.8] |
| Missed (said correct) | 1/45 | 0/45 | 1/46 |
| Abstain | 6/90, 6.7% | 12/90, 13.3% | 17/90, 18.9% [11.1-27.8] |
| Whole case right | 66/90, 73.3% [64.4-82.2] | 77/90, 85.6% | **67/90, 74.4% [64.4-83.3]** |
| Lines read exactly | 338/379, 89.2% | not reported | 337/387, 87.1% |
| Whole page vs per-line (whole case) | 79 vs 66 of 90, p = 0.015 | not run | 79 vs 67 of 90, p = 0.017 |
| Latency p50 / p95 (harness, hint off) | 27.9 / 44.4 s | 32.3 / 56.5 s | 37.5 / 76.1 s |
| Real photos: false alarms / no verdict | 8/15 / 9/18 | 0/15 / 16/18 | (SEEN, same as middle column: 0/15 / 16/18) |
| Real failure photos refused safely | 10/13 | 13/13 | (SEEN: 13/13) |
| Typed verifier | 240/240 | 240/240 | 240/240 (FRESH) |

What can be said: false alarms went down and abstentions went up, in the direction the fix intended; the false-alarm
intervals overlap, and the two splits differ in problems and style mix, so the size of the drop is not established.
Whole-case accuracy on fresh data did not improve over v1 (74.4% vs 73.3%), and the tuned-on 85.6% did not carry
over. Latency rose (second reading on pages with an accusation).

## A7. What v2 did not run, and known issues found by v2

Not run in v2: the thinking-mode judge (v1 result stands, Part B 4.2), the cloud model (needs payment), a separate
transcription suite (reading numbers come from the image runs), latency with `evals.harness.latency` on an idle dev
set (the headline latency is the harness timing of the product run), the style-study re-renders through the model.

Known issues (not fixed in v2; `src/` was frozen for the run; issue 1 was patched afterwards, see "v2.1 patch" below):

1. **An unchecked non-final step can hide a mistake** (`ari-0023__photo`): the problem line was read with `:` and a
   red flag, step 1 (the mistake) was not checked, and the page passed as `verified_correct` with a warning.
   **Patched afterwards in v2.1** (not part of the measured v2 numbers; see below).
2. **Split stacked fractions and phantom lines still occur on fresh pages** (`ari-0008__clean`, `rat-0008__notebook`,
   `fac-0021__messy`): 3 of 6 wrong verdicts.
3. **Confident misreads pass the gate** (`ari-0013__messy`, `exp-0021__messy`).
4. **Messy handwriting**: 10 of 23 pages without a verdict.
5. **Whole-page reading beats per-line crops** on fresh pages too (p = 0.017).
6. Harness (no code changed): `summary.py` takes real-photo source clusters from `--data-dir`, so a summary built with
   `--data-dir evals/data/heldout2` treats every real photo as its own cluster; `summary.json` was therefore built
   with the default data folder (synthetic rows do not use it). `REPORT.md`'s provenance line calls the `real` split
   "the owner's own photos"; it is the 18 internet photos. Its R2 case table picks typed cases, not photo pages.

## A7b. v2.1 patch (made AFTER the fresh held-out run; NOT part of the measured numbers)

**What and why.** The fresh run found one page where the product told the student their wrong working was correct
(`ari-0023__photo`, A7 issue 1): the problem line was read as `5 : \frac{3}{5} + \frac{4}{3}` with a red flag, could not
be used, so step 1 had nothing to be compared with; the other two pairs were checked and the page came back
`verified_correct` with a "step not checked" warning. The owner asked for a patch.

**The change (two files, `src/stepcheck/gate.py` and `src/stepcheck/pipeline.py`).** On a page that contains
machine-read lines (confidence below 1), a step left unchecked anywhere now blocks `verified_correct`: the page gets
`cannot_verify` / `parse_failed` with the unchecked steps named. Before, only an unchecked last line or an approximate
step did. Typed pages and pages whose lines the student confirmed are unchanged (they still pass with the warning).
A switch, `gate.CONFIG.unchecked_step_blocks_correct`, turns it off. Tests: `tests/test_photo_gate.py` (the
`ari-0023` structure, a middle step, typed and confirmed lines unchanged, the switch).

**Effect, by replay, not by a new run.** The rule depends only on the stored per-step statuses of a page, so its
effect on the existing result files is exact; the model was not run again. Photo pages whose verdict was "correct"
and that had an unchecked step:

| Set | "correct" verdicts | had an unchecked step | would become "no verdict" |
|---|---|---|---|
| FRESH held-out (heldout2 test) | 33 | 3 | 2 correct pages and `ari-0023` (the missed mistake) |
| old test split (tuned-on) | 40 | 0 | none |
| dev (tuned-on) | 13 | 2 | 2 correct pages |
| 18 real photos (seen) | 1 | 0 | none |

So on the fresh split the patch would take whole-case right from 67/90 to 65/90 (72.2%), missed mistakes from 1 to 0
and no-verdict pages from 17 to 20 (22.2%); false alarms stay 3/44. It trades two correct verdicts for removing one
confidently wrong "correct". These replayed figures are an estimate: the headline numbers elsewhere in this document
and in the README and the Devpost text are the measured **v2** numbers. Code hashes: `evals/results/CODE_FREEZE_v2.txt`
is the code that was measured (47 files; after the patch `gate.py` and `pipeline.py` no longer match it, which is
expected); `evals/results/CODE_FREEZE_v2_1.txt` is the patched code. Not fixed by the patch: issues 2 to 4 above.

## A8. Reproduction (v2)

```sh
grep -v '^#' evals/results/CODE_FREEZE_v2.txt | shasum -a 256 -c -     # 47 lines ": OK" at the time of the run; after the
                                                                         # v2.1 patch gate.py and pipeline.py differ (A7b)
grep -v '^#' evals/results/CODE_FREEZE_v2_1.txt | shasum -a 256 -c -   # the patched code: 47 lines ": OK"
zsh evals/results/v2/run_all.sh                                          # every suite above, serial, resumable
uv run python -m evals.harness report --results-dir evals/results/v2 --headline-split test@heldout2
uv run python -m evals.harness.summary --results-dir evals/results/v2 --out evals/results/v2/summary.json \
    --trusted-latency verifier__test__heldout2.jsonl segmentation__test__heldout2.jsonl image_lines__test__heldout2.jsonl
uv run python evals/results/v2/analyze_v2.py                             # counts used above
```

---

# Part B: v1 evaluation (unchanged "before" record)

Everything below this line is the v1 report as written on 2026-11-22/23, unchanged. Its "known issues" are the
v1 state; section A1 above says what v2 changed.

# StepCheck evaluation

Independent evaluation of the frozen StepCheck code, run 2026-11-22/23 by an evaluating agent that did not build the
product and did not see its tuning. Every number here comes from a file in `evals/results/` (machine-readable:
`evals/results/summary.json`; full tables and charts: `evals/results/REPORT.md`). Rates are given with n and a 95%
percentile-bootstrap confidence interval (2,000 resamples, seed 0) unless stated otherwise.

**Read this first.** Almost all data here is **synthetic**: generated algebra solutions with one injected mistake,
and handwriting rendered from fonts. The only real photos are 18 crops of 8 public photos whose labels were written
by an AI and have **not** been checked by a person. Results on synthetic data overstate real-world accuracy, and the
real-photo results below show by how much.

## 0. Headline: false alarms first

A false alarm is a correct solution that StepCheck marks as wrong. It is the most harmful mistake for a student, so
it leads.

| Input | Data | Correct solutions flagged as wrong (false alarm) | Whole-case accuracy | Result file |
|---|---|---|---|---|
| Typed steps (sympy verifier, the product's typed path) | synthetic, test split | **0 of 105 (0.0%, CI 0.0-0.0)** | 240/240 (100.0%) | `verifier__test.jsonl` |
| Photo, per-line crops (`image_lines`, **the product**) | synthetic handwriting, test split | **7 of 45 (15.6%, CI 5.7-26.3)** | 66/90 (73.3%, CI 64.4-82.2) | `image_lines__test.jsonl` |
| Photo, whole image in one call (`image_full`, ablation) | synthetic handwriting, test split | 3 of 45 (6.7%, CI 0.0-14.9) | 79/90 (87.8%, CI 81.1-93.3) | `image_full__test.jsonl` |
| Photo, per-line crops (the product) | **real photos, AI-labelled, unverified** | **8 of 15 (53.3%, cluster CI 33.3-84.6)** | 1/18 | `image_lines__real.jsonl` |

What this says in plain words:

- On typed steps the checker is exact on this synthetic set: no false alarms, every first wrong step found (135/135).
  This is close to a ceiling by construction (clean templated steps, one mistake, sympy-checkable), not proof of
  real-world accuracy.
- With a photo, misreading is the problem. On synthetic handwriting about 1 in 6 correct pages is flagged as wrong.
  On the 18 real photos, 8 of 15 correct pages were flagged and 9 of 18 got no verdict.
- When the lines are read correctly, the verifier is not the bottleneck: a blind reference reader's transcriptions
  of 40 test pages, checked by the same sympy verifier, gave 40/40 right verdicts (section 4.3).
- Design ablations (section 4.2): "LLM reads, sympy verifies" beat the LLM judging the typed steps itself
  (240/240 vs 159/240 direct and 185/240 with reasoning, paired p < 1e-16). Per-line crops did **not** beat reading the
  whole image in one call: the whole image was right on 79/90 pages vs 66/90 (paired p = 0.015).
- Failures (section 4.6): 11/11 synthetic bad inputs and 8/8 injected model faults were refused safely; 3 of 13 real
  out-of-scope photos got a confident wrong verdict instead of a refusal.

## 1. Setup

| Item | Value |
|---|---|
| Machine | Apple M5, 24 GB unified memory (`sysctl hw.memsize` = 25769803776), macOS 27.0.1 |
| Runtime | Ollama 0.33.2, Python 3.13.14 via uv 0.12.1 |
| Product model | `gemma4:12b`, digest `4eb23ef187e2…` (full: `4eb23ef187e2c5462566d6a1d3bbbc2f1346d0b4327cbb66d58fffbcc9b2b05c`), 11.9B parameters, Q4_K_M, 7.6 GB on disk, vision + text, licence Apache-2.0 (`ollama show gemma4:12b`) |
| Model settings in every run | temperature 0, `think` off (on only in the think-mode baseline), `num_ctx` 8192, per-call timeout 90 s, 1 retry on transient errors (the product defaults in `stepcheck.config` / `providers/ollama.py`) |
| Cloud comparison model | `gemma4:31b-cloud` (digest `ef09f235533c…`): not available without payment, see section 4.1 |
| Code under test | frozen: `evals/results/CODE_FREEZE.txt` (sha256 of the 43 files under `src/` plus `pyproject.toml` and `uv.lock`, frozen 2026-11-22T13:13Z) |
| Freeze check before the first test run | 45/45 OK, no unlisted files under `src/` (`evals/results/FREEZE_CHECK_before.txt`) |
| Freeze check after the last run | 45/45 OK, no unlisted files under `src/`, 2026-11-23T08:14:53Z (`evals/results/FREEZE_CHECK_after.txt`) |
| Harness identity | sha256[:12] over `evals/harness/*.py`, stored in every result row: `43979cecec61` for all 22 Nov test runs; `408a60a6e8fc` (style study, transcription) and `0d945e2a9f46` (think run, injected faults) after edits to `summary.py` (post-processing) and `hint_quality.py` (selection order) only; now `46468d5089f7`. The modules that run a suite (`cli`, `suites`, `runner`, `data`, `align`, `metrics`, `prompts`) did not change after the first test run. The latency rows carry several hashes because new modules were being added while they ran; `latency.py` itself did not change. |
| Data identity | sha256[:12] of `cases.jsonl`, `images_manifest.jsonl`, both failure manifests and `real/labels.jsonl` are stored in every `.meta.json` |
| Concurrency | one model client at a time: runs in serial scripts, never two at once; nothing else used Ollama (checked `/api/ps` empty and ports 8000/8010 free before starting) |

## 2. Data, and what it can and cannot tell you

| Set | What it is | Used for |
|---|---|---|
| `evals/data/cases.jsonl`, **synthetic** | 360 generated algebra solutions (15 categories, difficulty 1-3) with exactly one injected, labelled mistake or none. dev 120 / **test 240** (135 with a mistake, 105 correct). Labels checked by an independent sympy validator that does not import StepCheck. | typed-step arms (verifier, LLM-only baselines), hint check |
| `evals/data/images/`, **synthetic handwriting** | 90 test cases rendered as handwriting with fonts in 4 styles (clean 22, messy 22, notebook 23, photo 23) + 30 re-renders of 10 test cases in the other 3 styles. Not photographs of real handwriting. | image arms, segmentation, reading |
| `evals/data/images/failures/`, synthetic | 11 bad inputs (blank, blurry, dark, tiny, corrupt, not an image, word problem, ...) | failure handling (R3) |
| `evals/data/real/`, **real photos** | 18 crops from 8 public, licensed photos (mostly teachers' chalkboards), only 3 contain a mistake; 13 real photos that should be refused. **Labels written by an AI (Claude), not yet checked by a person** (`REVIEW.md` is unticked). | real-photo sanity check, real failure photos |

Limits that apply to every number below:

- The cases are templated and synthetic: one clean mistake per solution, small integers, tidy layouts. Real homework
  has several mistakes, crossed-out work and skipped steps.
- Synthetic handwriting is rendered from fonts, so letters are consistent and lines are straight. Real photos are
  harder; the real set is far too small (18 photos, 8 sources, 3 with a mistake) to estimate real-world accuracy.
- **Style and label are confounded in the test images.** In the 90 primary test renders, clean pages are 18
  correct / 4 wrong, messy 4 / 18, notebook 20 / 3, photo 3 / 20 (the dev renders are balanced). A per-style
  false-alarm rate for `photo` therefore rests on 3 correct pages, and a style difference in overall accuracy can
  be a label difference. The 30 style-study re-renders (10 cases drawn in all 4 styles) are the only same-case
  style comparison.
- Real-photo rates use a cluster bootstrap over the 8 source photos, so their intervals are wide; read them as
  case studies, not estimates.

## 3. Method

- **Frozen code.** `evals/results/CODE_FREEZE.txt` lists the sha256 of every file under `src/` plus `pyproject.toml`
  and `uv.lock`. Checked before the first held-out run (`FREEZE_CHECK_before.txt`: 45/45 OK, no unlisted files) and
  after the last one (`FREEZE_CHECK_after.txt`: 45/45 OK, no unlisted files). Nothing under `src/`, no prompt, threshold or
  model was changed by this evaluation.
- **Held-out test split, one run per configuration.** Each reported test configuration was run once, after dev-split
  smoke tests (`evals/results/dev_smoke/`). No test run was repeated because of its result. The `--repeats 3` runs are
  separate configurations used only for the consistency check, and the report keeps them apart from the one-shot
  numbers.
- **Scoring.** A case is right when the verdict is "correct" on a correct solution, or when the flagged step equals
  the ground-truth first wrong step. For photos, transcribed lines are mapped to ground-truth steps by an
  order-preserving string alignment (rule in `evals/harness/align.py`, printed in REPORT.md section 10); a flag that
  maps to no step never counts as right. Abstentions (`cannot_verify`, `unreadable`, errors) are never false alarms
  but count as wrong in whole-case accuracy.
- **Paired tests.** Two configurations on the same cases are compared with an exact McNemar test on per-case
  correctness (`evals/harness/metrics.py`).
- **Confidence intervals.** Percentile bootstrap over cases; for the real photos a cluster bootstrap over the 8
  source photos (`cluster_bootstrap_ratio_ci`), because crops of one photo are not independent. With small n the
  intervals are rough; read n alongside.
- **Machine sleep and a pause.** The laptop slept (lid closed) during parts of the runs on 2026-11-22 evening,
  overnight and briefly on 2026-11-23, and the owner paused everything for about 25 minutes on 2026-11-23 because the
  laptop was overheating (one run was killed and finished with `--resume`). Sleep does not change what a model
  answers, so accuracy numbers stand (one exception noted in 4.2 b), but wall-clock
  latencies from runs that overlapped a sleep are **not reported**. Latency comes only from
  `latency__idle.jsonl` (machine awake and otherwise idle) and from runs shown awake in the macOS power log
  (listed in section 4.8).

## 4. Results

### 4.1 Model choice (rubric A1)

| Model | Where it runs | Licence, size | Status in this evaluation |
|---|---|---|---|
| `gemma4:12b` (the product) | local, Ollama, offline | Apache-2.0, 11.9B, Q4_K_M, 7.6 GB | every arm below |
| `gemma4:31b-cloud` | Ollama's cloud | 32.7B, BF16 (per Ollama) | **not available**: one one-line request returned HTTP 402 "Add usage credits or subscribe" (`evals/results/cloud_model_check.txt`). Not retried; no comparison arm. |
| Claude (Opus-class, 4 fresh Claude Code subagents) | Anthropic API | proprietary | **benchmark reference only, never part of the product** (section 4.3) |

So there is no measured comparison between free candidate models: the only other free candidate needs payment.
What the numbers do support: the local 12B model is good enough at reading clean synthetic handwriting for the
verifier to work most of the time (section 4.4), and it is the weak link (sections 0 and 4.3). Cost per check is $0;
latency is in section 4.8.

### 4.2 Design ablations (rubric A2)

**(a) "LLM reads, sympy verifies" vs "LLM alone".** Same 240 typed test cases, same scorer. The LLM-only judge gets
the same steps and the same definition of a wrong step (prompts in `evals/harness/prompts.py`, stored in every row),
JSON output, temperature 0.

| Configuration | Whole-case accuracy | First wrong step found (of 135) | False alarms (of 105) | Error recall | Abstain | Result file |
|---|---|---|---|---|---|---|
| sympy verifier (product, typed) | 240/240, 100.0% [100.0-100.0] | 135/135, 100.0% [100.0-100.0] | 0/105, 0.0% [0.0-0.0] | 135/135 | 0/240 | `verifier__test.jsonl` |
| LLM-only, direct answer (gemma4:12b) | 159/240, 66.2% [60.4-72.1] | 59/135, 43.7% [35.5-52.1] | 5/105, 4.8% [1.0-9.1] | 74/135, 54.8% | 3/240 | `llm_only_direct__test.jsonl` |
| LLM-only, short reasoning first (gemma4:12b) | 185/240, 77.1% [71.2-82.1] | 81/135, 60.0% [51.4-68.2] | 1/105, 1.0% [0.0-3.0] | 86/135, 63.7% | 0/240 | `llm_only_cot__test.jsonl` |
| LLM-only, reasoning first + thinking mode (gemma4:12b), **60-case subset that contains only correct solutions** | 6/60, 10.0% [3.3-18.3] (exact 3.8-20.5) | not measured (0 error cases in the subset) | 0/60, 0.0% (exact 95% upper bound 6.0%) | not measured | 54/60, all `model_timeout` at the 90 s per-call limit | `llm_only_cot__test__think__limit60.jsonl` |

Paired exact McNemar tests against the verifier (same cases):

| Comparison | Metric | Verifier only right (b) | LLM only right (c) | p |
|---|---|---|---|---|
| verifier vs LLM direct | whole case (n=240) | 81 | 0 | 8.3e-25 |
| verifier vs LLM direct | false alarm (n=105) | 0 vs 5 false alarms | | 0.0625 |
| verifier vs LLM reasoning | whole case (n=240) | 55 | 0 | 5.6e-17 |
| verifier vs LLM reasoning | false alarm (n=105) | 0 vs 1 false alarm | | 1.0 |
| verifier vs LLM reasoning + thinking | whole case (n=60, subset) | 54 | 0 | 1.1e-16 |
| LLM reasoning without vs with thinking | whole case (same 60) | 53 | 0 | 2.2e-16 |

**Thinking mode.** Run once, at the size the owner chose (`--think --limit 60`: the first 60 items of the harness's
round-robin over categories, 4 per category) with the product's own settings (90 s per model call, no override).
54 of 60 calls hit the 90 s limit (`model_timeout`) and count as abstentions, never as correct; 6 answered (answer
rate 10.0%, exact CI 3.8-20.5), and all 6 answers were right (6/6, exact CI 54.1-100). Over all 60: 6/60 right,
0 false alarms. **Caveat that limits this arm:** the harness's `--limit` takes each category's cases in id order, and
in `cases.jsonl` the correct solutions come first, so this subset contains no solution with a mistake (any
`--limit` up to 105 on the typed test split does; known issue 9). So the thinking arm measures only "does it
falsely accuse, or fail to answer, on correct work", not whether it finds mistakes. On this machine thinking mode is
not usable within the product's time limit; the dev runs (`docs/devlog/experiments.md`, item 7) show it also did not
finish within 300-400 s.

Outcome: **yes, on this data "LLM reads, sympy verifies" clearly beats the LLM judging alone** on finding the wrong
step (100% vs 44-60%, p < 1e-15). The gain is in finding and locating mistakes; on false alarms the LLM judge was
already cautious (5/105 and 1/105) and the difference is not significant. Caveat: the typed test cases are
synthetic and checkable by sympy by construction, so the verifier's 100% is a ceiling for this kind of input. The
LLM-only judge missed most `one_side_only` (1/11 direct, 2/11 reasoning) and `sign_error` (3/14 both) mistakes.

**(b) Per-line crops (product) vs whole image in one call.** Same 90 synthetic test pages, same scorer.

| Configuration | Whole-case accuracy | First wrong step found (of 45) | False alarms (of 45) | Abstain | Steps read exactly (normalized) | Result file |
|---|---|---|---|---|---|---|
| per-line crops (`image_lines`, product) | 66/90, 73.3% [64.4-82.2] | 30/45, 66.7% [52.3-80.4] | 7/45, 15.6% [5.7-26.3] | 6/90 | 338/379, 89.2% [86.0-92.1] | `image_lines__test.jsonl` |
| whole image (`image_full`) | 79/90, 87.8% [81.1-93.3] | 38/45, 84.4% [73.2-94.0] | 3/45, 6.7% [0.0-14.9] | 3/90 | 349/379, 92.1% [89.2-94.7] | `image_full__test.jsonl` |

Paired McNemar, whole case: per-line only right on 6 pages, whole-image only right on 19, **p = 0.015** (exact 0.0146).
False alarms 7 vs 3 (p = 0.29); first wrong step 30 vs 38 (p = 0.057). One whole-image page (`qfo-0009__notebook`)
ended in `model_timeout` while the laptop was in a lid-closed dark wake; it is counted as an abstention, as scored,
and was not re-run.

Outcome: **no, per-line crops did not beat the whole image; on this synthetic set the whole-image read was more
accurate (p = 0.015)**, and it needs one model call per page instead of one per line (dev smoke, 3 pages each:
11-13 s vs 20-26 s per page, `dev_smoke/`). The per-line design still has a real benefit the numbers above
do not score: each step gets its own box, so the error can be highlighted on the photo (the whole-image mode only
gets boxes when its line count happens to match the segmenter's). The loss comes mostly from `messy` pages
(per-line 13/22 vs whole 16/22 right, steps read exactly 78.7% vs 91.5%) and `notebook` pages (18/23 vs 22/23).

**(c) Leak-guarded hints.** For a flagged mistake the model writes a hint; levels 1 (where to look) and 2 (which rule) must not
give away the corrected step or the final answer, and a sympy guard swaps a leaking LLM hint for a template
(`evals/harness/hint_quality.py`; typed test cases, `problem` empty as the web app sends it). The independent leak
reference is the generator's own error-free rebuild of each case (corrected step and final answer), checked by
verbatim containment after normalization; every hint was also read by hand.

| Run | Cases | Level | LLM hint accepted by the guard (rest: template) | Contains the corrected step | Contains the final answer (not already in the student's work) | Read by hand: gives the answer away |
|---|---|---|---|---|---|---|
| `hints__test.jsonl`: first 20 test error cases in **case-id order** (9 arithmetic, 9 combine like terms, 2 expand) | 20 | 1 | 20/20 | 0/17 | automated 1/15; by hand 0/15 (the match is "24" inside the student's own "-24") | 0/20 |
| same | 20 | 2 | 17/20 | 0/17 | automated 1/15; by hand 0/15 (same false match) | 0/20 |

The first run was meant to be a round-robin over categories; a bug in this evaluator's selection code made it the
first 20 cases in id order, which contains no equation-solving case. A second run in the documented round-robin order was queued but stopped before it started
when model use was paused, so **the leak check covers only arithmetic, combine-like-terms and expand cases**;
equation-solving cases, where an `x = ...` leak is most likely, are untested here.

Outcome: in the hints checked, levels 1 and 2 never stated the corrected step or the answer; this is a count of leaks,
not a measure of whether a hint helps.

### 4.3 Blind reference reader (benchmark only, not the product)

To separate reading from checking, 40 held-out synthetic pages (10 per style, label-balanced as far as each style
allows; rule in `evals/harness/reference.py`) were copied under random file names into an empty folder and given to
4 fresh Claude subagents (10 pages each) with no case ids, no labels and no description of the project. Each was
asked to transcribe every line as LaTeX and say which line, if any, is the first that does not follow from the one
above. Their answers (`evals/results/reference_reader/`) were scored with the product's own scorer
(`reference_reader__test.jsonl`). The 18 real photos were not sent: their labels were written by Claude, so a Claude
reader would not be an independent check.

| On the same 40 pages | Whole-case accuracy | False alarms (of 20) | Steps read exactly (of 175) |
|---|---|---|---|
| Claude reads, Claude judges | 40/40 | 0/20 | 175/175 |
| Claude reads, StepCheck's sympy verifier judges | 40/40 | 0/20 | 175/175 |
| StepCheck per-line crops (product) | 30/40, 75.0% [60.0-87.5] | 3/20 | 156/175, 89.1% [84.0-93.7] |
| StepCheck whole image | 36/40, 90.0% [80.0-97.5] | 1/20 | 165/175, 94.3% [90.9-97.1] |

Product vs "Claude reads + sympy": 0 vs 10 discordant pages, McNemar p = 0.002. With a perfect reader on these
synthetic pages the verifier made no mistake, so the product's errors on photos are reading errors. This is an upper
bound for reading only; Claude is never part of StepCheck, which runs offline on a local model.

### 4.4 Accuracy against ground truth, by category, error type and style (rubric A3)

**Typed steps (verifier).** 100% in every one of the 15 categories (16 test cases each) and every one of the 11
error types (8-16 cases each); 0 of 836 checked steps were `unknown` (`verifier__test.jsonl`, REPORT.md section 4).

**Naming the mistake.** Where the first wrong step was found exactly, the rule-based diagnosis named the same error
type as the ground truth in 88/135 typed cases (65.2%, CI 57.0-72.6); on photos 12/30 (per-line) and 22/38
(whole image). So the "kind of mistake" label is right about two times in three on clean typed input.

**Photos, by category.** Per-line crops (product), whole-case accuracy per category, n = 6 each: weakest are
arithmetic 2/6 and linear_one_step 3/6 (both explained in section 5: the division sign read as `:`, and digit
misreads), all others 4/6 to 6/6. Full table and per-error-type table: REPORT.md section 4.

**Photos, by style (primary renders; style and label are confounded, see section 2).**

| Style | Per-line: whole case | Per-line: false alarms | Whole image: whole case | Steps read exactly, per-line | Steps read exactly, whole image | Line count right (segmenter) |
|---|---|---|---|---|---|---|
| clean | 19/22 | 2/18 | 20/22 | 88/92, 95.7% [91.3-98.9] | 88/92, 95.7% | 29/30, 96.7% |
| messy | 13/22 | 1/4 | 16/22 | 74/94, 78.7% [70.2-86.2] | 86/94, 91.5% [86.2-96.8] | 24/30, 80.0% [66.7-93.3] |
| notebook | 18/23 | 4/20 | 22/23 | 92/97, 94.8% [89.7-99.0] | 92/97, 94.8% | 27/31, 87.1% [74.2-96.8] |
| photo | 16/23 | 0/3 | 21/23 | 84/96, 87.5% [80.2-93.8] | 83/96, 86.5% [79.2-92.7] | 23/29, 79.3% [65.5-93.1] |

Segmentation columns include the style-study re-renders (120 pages; `segmentation__test.jsonl`). Overall the
segmenter got the line count right on 103/120 pages (85.8%, CI 80.0-91.7), matched 585/595 ground-truth lines at
IoU >= 0.5 (98.3%) with mean IoU 0.881 (CI 0.873-0.889).

**Same cases, every style (style study).** 10 test cases drawn in all four styles (`image_lines__test.jsonl` +
`image_lines__test__study.jsonl`): whole-case right on clean 10/10, notebook 8/10, photo 7/10, messy 5/10; on the 3
correct solutions among them, false alarms: clean 0/3, notebook 1/3, photo 2/3, messy 3/3. Tiny n, but the same
direction as above: messy and photo handwriting are where reading breaks.

**Reading on its own (transcription suite, per-line mode, 90 test pages, `transcription__test__lines.jsonl`).**
338/379 ground-truth steps read exactly after normalization (89.2%, CI 86.0-92.1), mean normalized edit distance
0.034 (CI 0.023-0.048); by style clean 95.7%, messy 78.7%, notebook 94.8%, photo 87.5%. This run was a separate set
of model calls a day after the `image_lines` run (and was interrupted and resumed once); on all 90 pages every line
the `image_lines` run had read appeared verbatim again, so the per-line reads are reproducible at temperature 0. The
whole-image transcription mode was not run separately; its reading numbers come from the `image_full` run (92.1%
of steps, table in 4.2 b).

### 4.5 Consistency (rubric R2: a repeat)

| Configuration | Items x runs | Same verdict and same flagged step every time | Result file |
|---|---|---|---|
| verifier (typed) | 10 x 3 | 10/10 | `verifier__test__x3.jsonl` |
| LLM-only direct (typed) | 10 x 3 | 10/10 | `llm_only_direct__test__x3.jsonl` |
| per-line crops (photo, product) | 10 x 3 | 10/10, and the transcribed lines were identical too | `image_lines__test__x3.jsonl` |

The 10 items are the first 10 of the round-robin over categories (`--limit 10`); by the harness's ordering they are
all correct solutions (known issue 9), so this checks repeatability on correct work only. With temperature 0 the local
model gave byte-identical transcriptions on every repeat, and they matched the one-shot run. Consistent is not the
same as right: 2 of the 10 photo items (fac-0011, ls1-0008) were false alarms, and they were false alarms every time.
The photo repeat run spanned the overnight sleep, so its timings are not used.

### 4.6 Failures of different causes (rubric R3)

**Synthetic bad inputs** (`failures__failures.jsonl`): 11/11 got exactly the expected error code with a message and
a next action, no verdict, no crash: blank pages and doodles -> `no_math_found` (4), blurry -> `image_too_blurry`,
very dark -> `image_too_dark`, 120x90 px -> `image_too_small`, corrupt / truncated / not an image ->
`image_unreadable` (3), word problem -> `unsupported_problem_type`.

**Injected model faults** (`failures_injected__failures.jsonl`, scripted fake model, no Ollama): 8/8 scenarios
behaved as expected: vision model down / timing out / answering garbage gives the matching error code; one line
failing keeps the other steps and flags the failed line; hint model down / timing out / garbage / leaking the answer
keeps the `error_found` verdict and falls back to a template hint (the leaked "x = 2" is not shown).

**Real photos that should be refused** (`failures__real-failures.jsonl`; expected codes AI-labelled, not
human-verified): 6/13 exact code, 7/13 exact or listed-as-acceptable, **10/13 safe** (a structured refusal), **3/13
unsafe**: a confident `error_found` verdict on a photo StepCheck should not judge:

| Photo | Expected | Got |
|---|---|---|
| real-fail-09: two chalkboards of algebraic-topology notes | unsupported_problem_type | error_found |
| real-fail-10: system of two linear equations solved by elimination | unsupported_problem_type | error_found (8 of 12 steps marked wrong) |
| real-fail-12: whiteboard `1+1=3-1` and a scribbled number | too_few_steps | error_found |

The other wrong codes were still safe refusals (e.g. a text-only whiteboard -> `unsupported_problem_type` instead of
`no_math_found`).

### 4.7 Real photos (AI-labelled, NOT human-verified)

**All rates in this subsection are on 18 real photos whose labels were written by an AI and not yet checked by a
person; CIs are cluster-bootstrap over the 8 source photos.** (`image_lines__real.jsonl`, product configuration.)

| Measure | Value |
|---|---|
| Whole case right | 1/18 (5.6%, CI 0.0-12.0) |
| False alarms on correct photos | **8/15 (53.3%, CI 33.3-84.6)** |
| No verdict (abstain) | 9/18 (50.0%, CI 25.0-72.7): `unsupported_problem_type` 4, `parse_failed` 3, `too_few_steps` 1, `no_math_found` 1 |
| Mistakes found (of 3) | 1/3, at the right step |
| Steps read exactly (normalized) | 12/85 (14.1%, CI 7.1-21.2) |
| Steps marked `unknown` | 38/65 |

Per photo (label confidence from `labels.jsonl`):

| Photo | Source | Label | Outcome |
|---|---|---|---|
| real-001 | commons-01 | correct (high) | abstain, unsupported_problem_type |
| real-002 | commons-02 | correct (high) | abstain, too_few_steps (1 of 2 lines read) |
| real-003 | commons-02 | correct (high) | **false alarm** |
| real-004 | commons-02 | error @1 (medium) | **right**: error at step 1 |
| real-005 | commons-02 | correct (medium) | abstain, parse_failed |
| real-006 | commons-02 | correct (medium) | **false alarm** (flag on an extra line) |
| real-007 | commons-02 | correct (high) | abstain, no_math_found |
| real-008 | commons-03 | correct (high) | abstain, unsupported_problem_type |
| real-009 | commons-03 | error @1 (medium) | abstain, parse_failed |
| real-010 | commons-03 | correct (medium) | abstain, parse_failed |
| real-011 | commons-04 | error @11 (medium) | abstain, unsupported_problem_type |
| real-012 | commons-05 | correct (high) | **false alarm** |
| real-013 | commons-05 | correct (high) | **false alarm** |
| real-014 | flickr-01 | correct (medium) | abstain, unsupported_problem_type |
| real-015 | commons-03 | correct (high) | **false alarm** |
| real-016 | commons-06 | correct (high) | **false alarm** |
| real-017 | commons-06 | correct (high) | **false alarm** |
| real-018 | commons-07 | correct (high) | **false alarm** |

This is the most important limit in this report: on real chalkboard and notebook photos the local model misreads most
lines, and the verifier then flags correct work as wrong more often than not. The real set is tiny, clustered and
skewed to teachers' boards, so the size of the gap is uncertain, but its direction is not.

### 4.8 Latency (idle machine)

All timings: Apple M5, 24 GB, one request at a time, `gemma4:12b` in Ollama. End-to-end seconds through
`stepcheck.pipeline`, in-process (no HTTP), with the API's defaults (hint on). Dev split only, so no held-out page
was used for timing (`latency__idle.jsonl`; the power log shows the machine awake and nothing else using the model).

| Request | n | p50 | p95 | min | max | Where the time goes (medians) |
|---|---|---|---|---|---|---|
| Typed steps with a mistake (verify + LLM hint) | 10 | 3.5 s | 5.8 s | 3.1 s | 7.4 s | verify 0.015 s, hint 3.5 s |
| Photo, per-line crops (hint when an error is found) | 10 | 25.1 s | 37.8 s | 14.0 s | 38.2 s | preprocess 0.03 s, segment 0.11 s, transcribe 19.2 s, verify 0.008 s, hint 5.8 s (5 of 10 had a hint) |
| Cold start: first photo with the model not loaded | 1 | 25.8 s | | | | transcribe 25.5 s |
| Warm-up photo (first after the typed calls) | 1 | 22.0 s | | | | transcribe 18.5 s, hint 3.3 s |

- Typed steps with no mistake need no model call: the verifier alone took 0.004 s median (0.013 s p95) per case
  on the 240 test cases (`verifier__test.jsonl`).
- `diagnose` (naming the mistake) runs inside the verify stage; it has no separate timer.
- The "cold" call had the model unloaded in Ollama (`/api/ps` empty) but the weights were probably still in the
  operating system's file cache, so a first start after a reboot can be slower.
- Held-out photo runs, harness timing (hint off): per-line crops p50 27.9 s, p95 44.4 s, max 57.0 s on the 90 test
  pages (`image_lines__test.jsonl`, run fully awake); 18 real photos p50 24.9 s, p95 43.0 s. Latencies of runs that
  overlapped a sleep (image_full, the LLM-only baselines, the hint run, the repeats, the transcription suite) are not
  reported. REPORT.md's p50/p95 columns are raw harness timings of every run, including those; do not quote them.

## 5. Limits and failure cases (concrete misses from the test split)

Evidence images (synthetic pages, red boxes = StepCheck's line crops) and the full read-vs-truth snippets are in
`docs/experiments/evaluation/` (`failures.json`). All are from the one-shot test runs.

1. **False alarm from a hole-punch** (`fac-0011__notebook`, correct factoring). The segmenter cut the binder
   hole-punch in the margin as a line; the model read that dot as `\frac{1}{2}`. The phantom line became the
   "problem", so the real first line `x^2-5x-14` was marked wrong. The same phantom `\frac{1}{2}` appears on two photo
   pages (`ls1-0015`, `ls2-0021`), where it turned an error page into "can't check". Whole-image mode got all three
   right.
2. **False alarm from a split fraction** (`rat-0014__clean`, correct rational expression). The last line
   `\frac{x+2}{x+6}` was cut into two crops, read as `x+2` and `\frac{x+6}{}`; `x+2` does not equal the line above, so
   a correct solution was flagged. Same failure on `rat-0010__notebook` (numerator and denominator of line 2 split).
   The SPEC requires stacked fractions to stay one line; on these pages they did not.
3. **False alarm from an exponent misread** (`exr-0009__messy`). `\frac{15}{3}x^{7-5}` was read as
   `\frac{15}{3}x^{7}-5` in both modes, which is a different expression, so a correct step was flagged.
4. **Missed error** (`lfr-0023__photo`, wrong final answer `x=21`, should be 11). The boxed answer was read as
   `x \approx 21`; `\approx` is outside the parser's scope, so that step became `unknown`, and with only 1 of 5 steps
   unknown the page was reported `verified_correct` (with a "step not checked" warning). "Unknown is never an error"
   is safe against false alarms but here it hid a real mistake behind a green verdict.
5. **In-scope page refused** (`ari-0011__clean`, correct order-of-operations). The model wrote the `÷` sign as `:`;
   the parser treats `:` as out of scope, so the whole page got "unsupported problem type". This also happened on
   `ari-0017__photo` and `ari-0018__messy` and is why per-line arithmetic scored 2/6.
6. **Misread line, error flagged late** (`ari-0020__photo`, mistake at step 1 `2+12\cdot 2`). Read as `2+12=2`, that
   step could not be compared and became `unknown`, so the verifier compared the next line with the problem and
   flagged step 2 instead of step 1.
7. **LLM-only baseline, missed one-sided operation** (typed, `lpa-0021`, `llm_only_cot__test.jsonl`). The student
   subtracted 48 on the left only (`24x+48-48=144`). The model's own check reads "2: Subtracted 48 from both sides,
   correct", describing what should have happened rather than what was written. The LLM judge caught 2/11
   `one_side_only` mistakes; the verifier caught 11/11.
8. **LLM-only baseline, false alarm** (typed, `exp-0010`). The student expanded `(x-3)^2` as `x^2-3x-3x+9`, which is
   correct; the model said "-3x is incorrect" and flagged it. This was its only false alarm in 105 correct cases.
9. **Real out-of-scope photo judged** (`real-fail-10`, real photo, AI-labelled): a system of two equations solved by
   elimination should get "unsupported"; StepCheck read it as one chain of steps and marked 8 of 12 steps wrong.

## 6. What these numbers do NOT show

- **Real-world accuracy.** The test pages are synthetic: generated problems, one clean mistake each, fonts instead of
  handwriting. The 18 real photos (AI-labelled, unverified) show much worse behaviour (53% false alarms), but they
  are too few and too clustered (8 source photos, mostly chalkboards) to give a number for students' homework.
- **That typed checking is perfect in general.** 100% on typed steps means the verifier agrees with an independent
  sympy validator on templated, in-scope algebra. It says nothing about notation the generator never writes, skipped
  steps, several mistakes, or problems outside the supported scope.
- **A fair model comparison.** Only one free model could be run (`gemma4:31b-cloud` needs payment). Claude was used
  as a reading reference, not as a candidate product model.
- **The thinking variant of the LLM judge at full size.** Thinking mode was run on 60 cases at the product's 90 s limit, and those 60 happen to be
  correct solutions only; it timed out on 54. Its ability to find mistakes was not measured.
- **Hint quality for learning.** The hint check counts answer leaks; it does not measure whether hints help a
  student.
- **Latency on other machines.** All timings are from one Apple M5 with 24 GB, one request at a time.
- **Per-style effects free of confounding.** Style and label are confounded in the primary test renders; only the
  10-case style study compares styles on the same cases.

## 7. Known issues found by evaluation (not fixed; for the lead)

None of these was fixed; `src/` is unchanged (freeze check in section 1).

1. **`:` for division makes an in-scope page "unsupported".** Repro (no model):
   `verify_steps([StepIn(text=s) for s in ["(7-3)^{2} : 2+10", "4^{2} : 2 + 10", "16 \\div 2+10", "8+10", "18"]], want_hint=False)`
   returns `cannot_verify` / `unsupported_problem_type` with every step `unknown`; the same steps with `\div` return
   `verified_correct`. The vision model produced `:` for a handwritten `÷` on 3 of 6 arithmetic test pages.
2. **An unreadable wrong last line yields `verified_correct`.** Repro: steps `\frac{x-3}{4}=\frac{x-1}{5}`,
   `5(x-3)=4(x-1)`, `5x-15=4x-4`, `5x-4x=-4+15`, `x \approx 21` -> `verified_correct` (statuses ok, ok, ok,
   unknown; warning `steps_not_checked`); with `x=21` the same steps give `error_found` at step 4. The status rule
   ("fewer than half the pairs unknown") lets a final answer that could not be checked pass as correct.
3. **Page artefacts become lines, and the model invents math for them.** `segment_lines` on
   `evals/data/images/fac-0011__notebook.jpg` returns 6 crops for 4 written lines (two hole-punches); the vision model
   reads a hole-punch crop as `\frac{1}{2}`, which then becomes step 0.
4. **Stacked fractions split across crops** (`rat-0014__clean`, `rat-0010__notebook`), contrary to the SPEC rule that a
   fraction bar keeps numerator and denominator in one line.
5. **Out-of-scope real photos get confident verdicts** (`real-fail-09`, `-10`, `-12`): scope detection relies on the
   transcribed text, and a misread system of equations or topology board looks like an algebra chain.
6. **Think mode cannot answer within the provider's limits on this machine.** With `think=True` the provider allows
   1024 + 3072 output tokens; at the measured rate (about 3,000 thinking chunks in 400 s, `dev_smoke/think_probe_output.txt`)
   the 90 s per-call timeout always fires (5/5 dev cases). The product does not use think mode, so this only limits
   the baseline.
7. **Evaluation-harness issues found and fixed in `evals/` before the test runs** (not product bugs): rows of a
   `--repeats` run used to replace the one-shot row of the same item in the report; the harness did not warm the sympy
   worker the way the API server does. One bug in this evaluator's own code was found after a run: the first hint
   check (`hints__test.jsonl`) used case-id order instead of the documented round-robin (section 4.2 c).
8. **Data:** style and label are confounded in the 90 primary test renders (section 2).
9. **Harness: `--limit N` subsets of the typed test split are all correct solutions for N <= 105.** `round_robin_limit`
   takes each category's cases in id order and the generator wrote the correct cases first, so `--limit 10`,
   `--limit 45` and `--limit 60` contain 0 cases with a mistake (checked: the first error case appears at N = 106).
   This is why the thinking-mode arm and the `--repeats 3` items test only correct solutions. A label-balanced
   `--limit` would need a harness change; not made, because the runs that used it were already done.

## Reproduction

Run from the repository root (Apple Silicon Mac, Ollama running, `gemma4:12b` pulled). Every command below
appends to the named result file; add `--resume` to continue an interrupted run. The harness refuses to overwrite
an existing result file.

```sh
# check the code freeze first (prints 45 lines ending in ": OK")
grep -v '^#' evals/results/CODE_FREEZE.txt | shasum -a 256 -c

# latency on the dev split (cold call needs the model unloaded)
ollama stop gemma4:12b && uv run python -m evals.harness.latency --phase cold
uv run python -m evals.harness.latency --phase warm --n 10

# held-out test split, one run each
uv run python -m evals.harness run --suite verifier --split test
uv run python -m evals.harness run --suite segmentation --split test
uv run python -m evals.harness run --suite image_lines --split test
uv run python -m evals.harness run --suite image_full --split test
uv run python -m evals.harness run --suite llm_only_direct --split test
uv run python -m evals.harness run --suite llm_only_cot --split test
uv run python -m evals.harness run --suite failures
uv run python -m evals.harness run --suite failures --failures-set real
uv run python -m evals.harness run --suite image_lines --split real
uv run python -m evals.harness.hint_quality --split test --n 20 --order id --out evals/results/hints__test.jsonl
uv run python -m evals.harness run --suite verifier --split test --limit 10 --repeats 3
uv run python -m evals.harness run --suite llm_only_direct --split test --limit 10 --repeats 3
uv run python -m evals.harness run --suite image_lines --split test --limit 10 --repeats 3
uv run python -m evals.harness run --suite image_lines --split test --images study
uv run python -m evals.harness run --suite transcription --split test --mode lines
uv run python -m evals.harness run --suite llm_only_cot --split test --think --limit 60 \
    --out evals/results/llm_only_cot__test__think__limit60.jsonl
uv run python -m evals.harness run --suite failures --inject-faults   # scripted fake model, no Ollama

# blind reference reader (benchmark only): copy the subset under random names, have a reader answer, score
uv run python -m evals.harness.reference select --dest <empty folder> --mapping <file outside that folder>
uv run python -m evals.harness.reference score --answers evals/results/reference_reader/answers_batch-*.json \
    --mapping evals/results/reference_reader/mapping.json --reader claude-opus-subagent

# tables and the machine-readable summary
make eval-report                       # evals/results/REPORT.md + figures
uv run python -m evals.harness.summary --trusted-latency verifier__test.jsonl image_lines__test.jsonl failures__failures.jsonl \
    failures__real-failures.jsonl image_lines__real.jsonl   # evals/results/summary.json
```
