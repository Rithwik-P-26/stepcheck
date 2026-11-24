# Dev log: robustness fixes for the photo path (AI-written)

**Scope.** Deterministic fixes for the bugs the independent evaluation found in the frozen v1 photo path
(`docs/EVALUATION.md` section 7, issues 1-5). No model calls were made: everything below was measured on SAVED
reads (`evals/results/*.jsonl`, `docs/experiments/transcription/results/*.jsonl`) and saved images. All numbers are
on development data: the dev split, the OLD test split (now seen, tuned on), the 18 real photos and the 13 real
failure photos. A fresh held-out split was not generated or looked at.

**Files changed:** `src/stepcheck/mathcore/parse.py`, `src/stepcheck/vision/segment.py`, new
`src/stepcheck/mathcore/scope.py`. New tests: `tests/mathcore/test_parse_colon_approx.py`,
`tests/mathcore/test_scope.py` (+ `tests/mathcore/data/scope_real_failure_hand_reads.json`),
`tests/vision/test_vision_holes.py`. Experiment outputs: `docs/experiments/robustness-fixes/`.
Not touched: `pipeline.py`, `transcribe/*` other than reading, `confidence.py`, `evals/`, `web/`, schemas, config.

## 1. ':' for division (issue 1): fixed in the parser

The vision model writes a handwritten `÷` as `:` (3 of 6 arithmetic pages of the seen test split), and the
parser refused every `:`, so in-scope pages became "unsupported". `parse.py` now reads `:` as division only when
the whole line says so (`_colon_division_context` + `_Tokenizer._colon_is_division`):

* the line has a digit and another operator or a relation (`16 : 2 + 10`, `12:4=3`); a bare `2:3` / `10:30`
  stays a ratio / time (unsupported, `R_COLON`, as before);
* a line with letters needs a relation elsewhere (`x:2=5`); `2x+3 : 7` could be a misread `2x+3 = 7`, so it stays
  unsupported;
* the colon sits between two operands (not before a sign: `x : -12/5` is refused, seen as a `=` look-alike on a
  real photo's handwriting);
* labels are unchanged: `Q1:`, `a:`, `x: 2x=4`, `Name: ... Date: ...` (words) are not divisions;
* two new refusals (reading problems, so a page gets `parse_failed`, not `unsupported`): `R_COLON_AMBIGUOUS` when
  the `=` reading is a true number sentence (`8+4 : 12`: either 8+4÷12 or a misread `8+4 = 12`), and
  `R_COLON_LABEL` for `48 : (2+4)` / `6: (7-3)^2 \div 2`, where the old parser silently dropped the leading
  number as a label (a different step either way, so neither reading is safe).
* every division read this way carries the parse warning `colon_as_division` ("Read ':' between numbers as
  division (÷).").

Effect on the saved reads of the three seen pages (re-verified offline through `verify_steps`, typed path, no
confidences): `ari-0011__clean` abstain -> verified_correct (right); `ari-0017__photo` abstain -> error at step 4
(right step); `ari-0018__messy` abstain -> error at step 1, but the gold error is at step 2: that read also has
two digit misreads (`8-11` for `8-1`, `62` for `12`), so the flag lands on a misread line. On the photo path the
photo-fixer's misread gate (pipeline) is what has to catch that; the `:` lines still carry a low confidence
(`:` is not in `normalize._ALLOWED_CHARS`, left that way on purpose so these reads stay flagged).

Tests: `test_parse_colon_approx.py::test_colon_between_numbers_in_arithmetic_is_division`,
`::test_colon_division_with_a_relation`, `::test_colon_that_is_not_division_stays_unsupported`,
`::test_labels_are_still_stripped`, `::test_colon_that_could_be_equals_is_ambiguous`,
`::test_number_label_or_division_is_ambiguous_in_arithmetic`, `::test_colon_reasons_are_reading_problems_not_scope`,
`::test_eval_repro_colon_page_is_checked` (the EVALUATION repro now returns `verified_correct`).

## 2. Approximate steps (issue 2): parser part fixed; page status is the pipeline's

* `R_APPROX` now says what to do: "This step uses '≈' (approximately equal), so it can't be checked exactly.
  Check this answer yourself, or write it with '=' if it is exact."
* More spellings are refused as approximate instead of being read as something else: unicode `≃ ≅ ≒ ≊`, and the
  ASCII `~=`, `=~`, `~~`. Before, `x ~= 21` parsed as the EXACT equation `x = 21` (`~` is LaTeX spacing), so a
  rounded answer like `x ~= 3.33` for 10/3 would have been compared exactly and could have been flagged wrong. A
  `~` used as LaTeX spacing (`x~=~3`) is still spacing.
* `parse.has_approximation(text)` and `scope.approximate_step_indices(steps)` / `approximate_step_message(i)` give
  the pipeline what it needs for the warning code `approximate_step`.
* The page-level rule ("a page with an approximate step is never `verified_correct`") lives in `pipeline.py`,
  which this agent does not own. The photo-fixer's current pipeline already refuses `verified_correct` when the
  LAST step is unchecked (the EVALUATION repro now gives `cannot_verify` / `parse_failed`), which covers the
  reported case. An approximate step in the MIDDLE of a page is not covered by that rule; integration suggested to
  the photo-fixer: after `_check_all`, if `approximate_step_indices(steps)` is non-empty and the status is
  `verified_correct`, make it `cannot_verify` (`parse_failed`) and add one `approximate_step` warning per index.
  No rounding tolerance was added (the simple, safe behaviour).

Tests: `test_parse_colon_approx.py::test_approximate_relation_is_never_an_exact_equation` (9 spellings),
`::test_approx_reason_is_plain_language`, `::test_latex_tilde_spacing_is_not_approximate`,
`::test_approx_is_still_a_scope_reason`; `test_scope.py::test_approximate_step_indices_on_eval_repro`.

## 3. Binder holes and margin blobs (issue 3): fixed in the segmenter

`segment._hole_like` drops a component before line building when ALL of these hold: round (w/h 0.45-2.2, a hole
at the page edge can be cut in half), filled (>= 65% of its box; its thickest point >= 38% of its diameter and
>= 1.4x a typical character's, so a written `0` / `o` ring and bold glyphs are kept), between 1.75 typical
stroke widths and 1.5 character heights across, in the side margin (15% of the width) or top / bottom (10% of
the height), and isolated (no other ink within 1.5 character heights on its rows). Also dropped: an isolated thin
upright stroke taller than 1.6 character heights in the side margin (a leftover piece of the red margin line; it
was the phantom line on `ls2-0021__photo`). The reference stroke is the median thickest point of the characters,
not `sw`, which runs high on blurred photo strokes (the hole on `rat-0022__photo` was missed with `sw`).

The earlier vision devlog rejected a "margin mark" filter because it dropped a real line on dev; this one drops no
line on dev or the old test split (line-count accuracy only went up, see the table below).

Tests (`tests/vision/test_vision_holes.py`): synthetic pages with holes drawn like the eval renderer, 3 radii x 4
seeds (`test_binder_holes_in_margin_are_not_lines`), on a photographed page (`..._on_a_photographed_page`), at the
right edge and the top of a pad, a written `0` alone in the margin kept (`test_written_zero_alone_in_the_margin_
is_still_a_line`), a filled dot right beside text kept, an isolated filled disc dropped, two unit tests of the
rule, and the three seen eval pages (`test_seen_eval_pages_with_margin_blobs`: `fac-0011__notebook` 6 -> 4 lines,
`ls1-0015__photo` 5 -> 3, `ls2-0021__photo` 6 -> 5, all now equal to the gold count).

Real photos: none of the 31 real photos has binder holes (checked by eye). The blob filter changed crop counts
on 3 of 31 (real-004 8 -> 9, real-006 7 -> 6, real-015 5 -> 6), all chalkboard photos that were already badly
segmented before (chalk smudges, tiny crops); no line of writing was lost on the notebook / whiteboard photos.
(With the fraction fixes of section 4 two more changed: real-018 5 -> 4, its `-12/5` denominator is no longer a
separate crop, which matches the label; real-fail-09 3 -> 2 crops.)

## 4. Stacked fractions split across crops (issue 4): fixed for the cases seen

Mechanisms 1 and 2 of `docs/experiments/transcription/LOG.md` 2f were fixed before. Fixed now:

* **Two fractions on one line with bars at different heights** (mechanism 3, dev `lbs-0001__messy`,
  `5x/5 = -10/5`): `_fraction_halves` merges two adjacent bands only when BOTH facing edges hold a bar (the upper
  band's bottom-edge bar with its denominator below, the lower band's top-edge bar with its numerator above) and
  both bands are >= 85% fraction material. An underlined answer cannot qualify: the next line would need a bar at
  its very top with nothing of its own above it.
* **Numerator glued to the line above** (seen test `rat-0014__clean`): the numerator started in the previous
  line's band, `_split` cut it off as its own line, and nothing merged it back. `_remerge_split_numerators` lets
  only the LOWER piece of a `_split` cut rejoin the band below, only when its own ink (symbols straddling the cut
  stay with the line above) is >= 85% over the lower band's top-edge bar, and only when the merged band holds a
  fraction structure (`_fraction_spans`) across the boundary.
* **Bar hidden by a glued bracket** (seen test `rat-0010__notebook`): a bar glued to the denominator's `(` is a
  flat component as tall as the denominator; joining the thin bar run to it hid the run, so the fraction was not
  protected and `_split` cut off the numerator. `_fraction_spans` now also tries the raw pieces.
* **Slanted bar found as two runs 2 px apart vertically** (`rat-0014`): `_slant_continues` joins pieces that overlap
  for less than half the shorter piece and are <= 3 px apart (the strokes of an `=` overlap almost fully and are a
  stroke width apart; the existing `=` test still passes).

Not fixed / limits: a fraction whose numerator touches the line above AND whose bar band also holds other ink
under the bar that is not centred on it; touching lines with no gap at all (old known gap). Underline safety rests
on the geometric arguments above plus the existing tests (`tests/vision`, all pass); there is no dedicated
"underlined answer above a close next line" regression page in the eval data.

## 5. Page-level scope check (issue 5, detection half): `mathcore/scope.py`

```python
classify_scope(lines, *, parsed=None) -> ScopeDecision
# lines: str | ScopeLine(text, is_math=True, notes="") | any object with .text/.is_math/.notes
#        (TranscribedLine works as is; lines whose notes start "transcription failed"/"skipped:" are ignored)
# parsed: optional parse_step results aligned with lines (re-parsed when missing)
ScopeDecision(in_scope: bool, code: ScopeCode, message: str, user_action: str,
              error_code: "unsupported_problem_type" | "too_few_steps" | "no_math_found" | None,
              evidence: tuple[int, ...])
ScopeCode = in_scope | no_math_lines | single_line | system_of_equations | advanced_math
          | diagram_or_geometry | text_dominated | no_progression
```

Pass ALL the page's lines (headers and non-math lines too: `text_dominated` needs them). Rules and thresholds are
in the module docstring. `pipeline.py` is not changed; the photo-fixer integrates it (suggested: right after
transcription, before `verify_steps`, return `cannot_verify` with `AppError(code=d.error_code, message=d.message,
user_action=d.user_action)` when `not d.in_scope`).

Rates (`docs/experiments/robustness-fixes/scope_eval.py`, output in `scope_eval__output.txt`):

| set (all in scope) | n | rejected |
|---|---|---|
| saved MODEL reads, dev (per-line GT crops 75, whole-page 75, segmenter crops 23) | 173 | 1 |
| saved MODEL reads, old test split (image_lines 90, image_full 90, style study 30, transcription suite 90) | 300 | 1 |
| **all saved model reads of in-scope synthetic pages** | **473** | **2 (0.4%)** |
| gold typed steps, dev + old test | 360 | 0 |
| gold page lines incl. headers, every dev + old-test render | 195 | 0 |

Both rejections are whole-page reads that came back EMPTY (`qfo-0007__notebook` dev, `qfo-0009__notebook` test):
`no_math_lines`, which is the right call for an empty read. No in-scope page with readable math was rejected.

Out of scope: **10 / 10 rejected**, but on HAND transcriptions (`tests/mathcore/data/scope_real_failure_hand_reads.json`),
not model reads: the saved failure rows (`failures__real-failures.jsonl`) store only step statuses, and this agent
makes no model calls. real-fail-09 (topology, full and a sparse 3-line variant) -> advanced_math /
diagram_or_geometry; real-fail-10 (system by elimination, and a braces variant) -> system_of_equations;
real-fail-12 (`1+1=3-1` + scribbled numbers) -> no_progression; real-fail-13 -> system_of_equations; real-fail-07
-> single_line; real-fail-02 -> no_math_lines; real-fail-01 -> text_dominated; real-fail-08 -> advanced_math.
The hand reads were written by the same agent that wrote the rules, so this rate is optimistic; it must be
re-measured on real model reads of these photos (the photo-fixer can save them).

For information, on the 18 real in-scope photos' saved model reads: 15 in scope, real-002 single_line (1 line
read), real-007 no_math_lines (nothing read), real-008 system_of_equations (the read has a line with several
`\frac{1}{2}` equations joined by commas, a hallucinated read of a board).

Tests (`tests/mathcore/test_scope.py`): one per hand-read page with its code, 11 in-scope pages (incl. the dev
`-4x` read as `-ux` page that first tripped the system rule, and the real-016/017/018 single-unknown crops of the
real-fail-10 page), system / brace / no-progression edge cases, TranscribedLine-like input, odd input, the
saved-reads false-reject rate (<= 2%, and every rejection is an empty read), and gold typed steps all in scope.

## Regression checks (no model)

* Typed verifier, `uv run python -m evals.harness run --suite verifier --split {dev,test} --out
  docs/experiments/robustness-fixes/verifier__{dev,test}__after.jsonl`: dev 120/120 right (60 exact, 60 true
  negatives), old test 240/240 right (135 exact, 105 true negatives); 0 false alarms on both.
* Segmentation, `--suite segmentation --images all` (my "before" run equals `evals/results/segmentation__test.jsonl`
  row for row):

| split (n) | line-count accuracy before -> after | mean IoU before -> after |
|---|---|---|
| dev (75) | 0.960 -> **0.987** | 0.8915 -> 0.8922 |
| old test, seen (120 = 90 primary + 30 style study) | 0.858 -> **0.958** | 0.8806 -> 0.8868 |
| old test by style: clean / messy / notebook / photo | 0.967 / 0.80 / 0.871 / 0.793 -> 1.00 / 0.90 / 1.00 / 0.931 | |

  Pages changed: dev `clt-0004__photo` 7 -> 6, `lbs-0001__messy` 7 -> 6; old test `fac-0011__notebook`,
  `ls1-0015__photo`, `ls2-0021__photo`, `rat-0022__photo`, `exp-0012__notebook`, `exp-0014__photo` (holes /
  margin blobs), `rat-0010__notebook`, `rat-0014__clean`, `qfo-0017__messy`, `lbs-0021__messy`, `lfr-0012__messy`,
  `ls2-0008__notebook` (fractions), `ari-0020__photo`, `lpa-0008__photo` (IoU only). Every changed count moved to
  the gold count; no page got worse. These are TUNED-ON numbers (the old test split is seen).
* `uv run pytest tests`: 2634 passed, 1 skipped (the suite also contains other agents' new tests).

## Not fixed / open

* Page status for an approximate step in the middle of a page (pipeline; integration described in section 2).
* Scope check integration into the pipeline (photo-fixer), and its out-of-scope rate on real MODEL reads.
* `ari-0018`-type pages: the colon is now read, so digit misreads elsewhere on the line can produce an error at
  the wrong step; that is the misread gate's job.
* `t = 3:45`-style times inside an equation would be read as division (no such line in any data seen).
