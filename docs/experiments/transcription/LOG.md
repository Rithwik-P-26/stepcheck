# Transcription experiments (gemma4:12b via local Ollama)

All images here are SYNTHETIC (handwriting fonts). Tuning uses the dev split only; the test split was
never loaded by these scripts (`run_dev.py` filters `split == "dev"` in both cases.jsonl and the manifest).

Scoring: `compare_key` (whitespace, `$`, `\dfrac`/`\frac`, `\leq`/`\le`, `x^2`/`x^{2}` do not matter;
everything else does) for exact match; normalized Levenshtein distance on the same keys; wall-clock
latency per line through the product code path (`transcribe_lines`, one crop per request, temperature 0,
`think: false`, JSON schema output). Reproduce: `uv run python docs/experiments/transcription/run_dev.py --help`.

## 1. Smoke set (own images, before the eval images existed)

`make_smoke.py`: 16 lines x 2 fonts (Kalam, Indie Flower), 5 of them deliberate student mistakes
("trap" lines: `2x+3=14` after `2(x+3)=14`, `x>-2` after `5-2x>9`, `x^{3}\cdot x^{2}=x^{6}`,
`4+3\cdot 2=14`, `\frac{1}{2}+\frac{1}{3}=\frac{2}{5}`), plus one non-math line ("Solve for x").

| run | math lines | exact | NED | latency/line | trap lines verbatim |
|---|---|---|---|---|---|
| v1 prompt, crop as-is (first run, before the JSON-escape fix) | 30 | 0.80 raw / 0.87 re-scored | 0.034 | 3.42 s | 7/10 |
| v1 prompt, crop upscaled to 300 px tall (`h300`) | 30 | 0.93 | 0.012 | 3.30 s | 9/10 |
| whole page, one call (`--mode full`, 8 pages) | 24 | 0.96 | 0.042 | 2.15 s (page time / lines) | 6/6 |

Findings that changed the code:
* **JSON escape bug.** The model often writes LaTeX with ONE backslash inside the JSON string. With
  Ollama's schema-constrained decoding, `\t`, `\b`, `\f`, `\n`, `\r` are legal JSON escapes, so `\text{.}`
  arrived as TAB + `ext{.}` and `\bullet` as BACKSPACE + `ullet` (3 of the 6 first-run misreads). Fixed twice:
  the providers agent's `parse_json_reply` now doubles lone backslashes before `json.loads`, and
  `normalize.repair_json_escapes` maps leftover control characters back to commands. **Numbers recorded
  before that fix are marked as such above**; the first run was re-scored offline with the repair.
* A drawn raised dot came back as `\text{.}` or `\bullet`; both are now normalized to `\cdot`.
* `x=2 \text{ or } x=3` came back with `is_math: false` (both fonts). Prompt now says a solution line is math,
  and a line with a relation and no prose words is treated as math regardless of the flag.
* **Image tokens scale with crop area.** Measured `prompt_eval_count` with and without the image:
  331x153 crop ~52 image tokens, 649x300 ~86, 1298x600 ~266 (latency 3.5 s -> 4.2 s). The product
  segmenter emits crops 80-160 px tall, i.e. very few tokens; a handwritten `5` was read as `S` at native
  size and correctly when upscaled 2x. Hence the `h200`/`h300` prep modes.
* No trap line came back "corrected" in any smoke run; the only trap misread was `x>-2` -> `x>>-2`
  (Indie Flower's `>` followed by a minus), a reading error, not an autocorrection.
* Timing breakdown of one call (Ollama fields): prompt eval 1.7 s for 365 tokens (incl. image),
  generation 1.8 s for 27 tokens. The JSON wrapper is ~15 of those tokens.

## 2. Dev split (SYNTHETIC handwritten pages from evals/render)

All dev-split runs below were made after the `parse_json_reply` single-backslash fix landed; only the
first smoke run in section 1 predates it. `--report` re-applies the current post-processing and
confidence rules to every saved read (no model calls), so all rows are scored with the same code.

Data: 75 dev pages (45 cases in their primary style + a 10-case style study in all four styles:
clean, messy, notebook, photo), 373 written lines = 310 math lines + 63 header lines ("Q22.", "2)",
"Name ___ Date ___", "Simplify:"). Header lines are scored only on `is_math=false`.
Crops: cut from the ground-truth line boxes and shaped like the product segmenter's crops (12% padding,
grayscale, 80-160 px tall), so reading is measured separately from segmentation. Product-path crops
(`--crops segment`) are reported separately.
"Trap" lines = the first wrong step of a case with an error (the line a helpful model might "fix").
Autocorrection check: a misread trap line counts as autocorrected if mathcore's `check_step` says it is
equivalent to the true previous line (the student's error vanished).

Screening subset (`--primary --every 2`): 23 pages, 119 lines (100 math), all 15 categories, all styles.

### 2a. Screening (23 pages, 100 math lines; latency includes queueing behind other agents' calls)

| variant | exact | NED | latency/line | messy | trap lines verbatim | headers -> is_math=false |
|---|---|---|---|---|---|---|
| v1 prompt, `h300` crops | 0.92 | 0.013 | 5.8 s | 26/33 | 10/10 | 19/19 |
| v1 prompt, crops as-is | 0.89 | 0.021 | 5.8 s | 22/33 | 10/10 | 19/19 |
| v2 = v1 + 4 text-only format exemplars, `h300` | 0.91 | 0.025 | 6.6 s | 25/33 | 10/10 | 19/19 |
| **v3 = v1 with stronger crossed-out wording, `h300` (kept)** | **0.93** | **0.011** | 5.2 s | 27/33 | 10/10 | 19/19 |

* Few-shot exemplars (v2) did not help (0.91 vs 0.92, worse NED: one line came back as `x \fallingdotseq -1`)
  and the longer prompt costs ~0.8 s/line. Rejected.
* Upscaling (`h300`) vs as-is: +3 lines, mostly messy pencil (`5x`->`6x`, `6x`->`6k`, `x=6`->`x=b`,
  a dropped leading `2(`); one photo line went the other way. NED 0.013 vs 0.021. Kept `h300`.
* Struck-through lines are the main remaining failure (v1: 1/4 in screening). The model keeps the
  crossed-out symbol next to its replacement (`x=-2` -> `x = -3 2`, `2x^2-12x` -> `2x^{2}-1012x`).
  Stronger wording (v3) on all 6 dev struck lines: 3/6 vs 2/6 for v1 (one line fixed; tiny sample).
* Two-variant agreement (h300 vs as-is, both already run, so measured offline): for the h300 reads,
  disagreement would catch 1 more of 8 errors (recall at conf < 0.6: 5/8 -> 6/8) while doubling latency
  (one extra call per line) and doubling the flags (5 -> 10; 4 of the 5 extra flags are on correct reads).
  Rejected as a confidence signal.
* The model almost never sets `"uncertain": true`: 2 of 400 screening reads (as-is and v2 runs), both
  wrong and both already rejected by the parser.
* v3 vs v1 on the same 100 lines: they disagree on 2 lines (v3 right on one struck line, both wrong on
  the other). v3 is kept because it is never worse and targets a real failure mode, but the measured gain
  is 1 line in 100 (plus 3/6 vs 2/6 on the struck lines): within noise.
* Latency differences between rows are mostly queueing: other agents were calling the same Ollama
  server during these runs (the warm, uncontended single-call figure is ~3.3-3.7 s, section 1).

### 2b. Final per-line configuration on the whole dev split (v3 prompt, `h300`, ground-truth-box crops)

`results/dev_all_v3_strike_h300.jsonl` = the v3 screening run + the remaining 254 lines (`--skip-done`).
Reproduce: `run_dev.py --set dev --system v3_strike --prep h300` (one pass over all 75 pages).

| metric | value |
|---|---|
| math lines | 310 (75 pages) |
| exact match (`compare_key`) | **0.932** (289/310); identical when scored on mathcore's parsed form ("verifier-equal") |
| mean normalized edit distance | 0.016 |
| latency per line (wall, through `transcribe_lines`, shared server) | mean 5.16 s, median 5.03 s |
| by style | clean 81/85, messy 56/69, notebook 81/82, photo 71/74 |
| header lines returned as non-math | 63/63; math lines returned as non-math: 0/310 |
| trap lines (first wrong step) verbatim | 31/35 |
| **autocorrection**: misread trap lines that became a correct step | **0 of 4** (checked with `check_step` and by hand: `x=32`->`x=3_{2}`, `x=1`->`x=-1`, `(x-6)`->`(x-4)`, `3(x-2)(x-6)`->`\frac{...}{}`; none is the right next step) |
| struck-through lines | 3/6 |

Weakest categories: linear_inequality 17/21 (a handwritten `4` read as `u` on every line of one page),
radicals 9/11, exponent_rules 17/19 (superscripts flattened on a clean page: `x^{-7}y^3` -> `x-7y^3`).

The 21 wrong reads: 7 digit swaps (`17`->`12`, `-10`->`-60`, `1`->`7`, `6`->`4`, `4`->`u` x3), 3 struck-through
leftovers, 2 lost superscripts, 2 letter/sign swaps (`4x`->`4k`, `x=1`->`x=-1`), 7 garbled symbols (`\boxed`, `\gamma`, `ℚ`,
empty `\frac{..}{}`, `x = -(`, `x = -- = -1`, `3_{2}`).

### 2c. Confidence: formula and reliability (dev, 310 math lines of 2b)

Final formula (`confidence.py`): start at 0.9 (0.45 if the model says `uncertain`); x0.6 for each red flag:
unknown symbol or LaTeX command, English words in a math line, a mathcore parse warning that is a
typical misread signature (`uppercase_variable`, `ocr_digit_repair`, doubled operators, unbalanced
brackets, ...), cleanup had to join lines, a letter that no other line of the page uses (pages with
>= 3 math lines); x0.85 for a line over 60 characters; capped at 0.3 when `parse_step` rejects the line;
capped at 0.7 in whole-image mode. Failed / blank lines are 0.

| confidence bin | lines | exact-match accuracy |
|---|---|---|
| >= 0.85 | 298 | 0.97 (9 wrong) |
| 0.5-0.7 | 3 | 0.00 |
| 0.3-0.5 | 9 | 0.00 |

Flagging at `confidence < 0.6`: 12 flags, all 12 are wrong reads (precision 1.00), 12 of 21 wrong reads
caught (recall 0.57). Flags came from: parse failure 8, page-unique letter 3, unknown symbol/command 3,
misread-signature parse warning 1 (some lines have two). Any threshold between 0.55 and 0.85 gives the
same split, so **`settings.low_confidence_threshold` = 0.6 (the current default) is kept**.

Honest limits: this is a three-level red-flag detector, not a calibrated probability. The model's own
`uncertain` flag was set on 4 of 925 per-line reads across all runs (all 4 wrong, all 4 also rejected by
the parser), and on none of the 310 reads in 2b. The 9 unflagged errors are
digit swaps (`17`->`12`, `-10`->`-60`, a `4` read as `u` on every line of one page), lost superscripts
and a sign flip: nothing in a single read reveals them. The unknown-LaTeX-command rule was added after looking
at these dev results, so the dev recall is optimistic; the held-out test split is the honest check.
Known false-positive case of the page check: a page of unrelated one-line exercises where only one line
has a variable (my smoke page 3); it costs a "please check" flag, nothing more.
Two-variant agreement was the only signal that could catch some silent swaps; it was rejected (2a).

### 2d. Per-line crops vs one whole-page call (`--mode full`, same 75 dev pages, same model)

`transcribe_full_image` sends the whole page once and gets `{"lines": [...]}` back. Predicted math lines are
aligned to the ground-truth steps by edit distance before scoring.

| | per-line crops (2b) | whole page |
|---|---|---|
| exact match | **0.932** | 0.884 |
| mean normalized edit distance | **0.016** | 0.046 |
| latency per line (whole page: page time / lines) | 5.16 s | **4.32 s** (median 3.50 s) |
| trap lines verbatim | **31/35** | 28/35 |
| **misread trap lines that became the correct step (autocorrection)** | **0 of 4** | **3 of 7** |
| math lines dropped / returned as non-math | 0 | 5 (one page timed out: all 5 lines lost) |
| weakest categories | linear_inequality 0.81, radicals 0.82 | quadratic_formula 0.50, linear_inequality 0.52 |

The autocorrections are exactly the failure the product must avoid: `x=32` after `2x=60` came back as
`x=30` (two styles of the same case) and `x=1` after `x=4-2` came back as `x=2`. With the whole page in
view the model "fixes" the student's arithmetic; reading each line without its neighbours cannot.
Whole-page mode is also all-or-nothing: one timeout (2 x 90 s) lost a whole page, where per-line mode
loses one line. It is faster per line, so it stays as the fallback / ablation baseline, not the default.

### 2e. Product path: crops from `stepcheck.vision.segment` instead of ground-truth boxes

`run_dev.py --set dev --primary --every 2 --system v3_strike --prep h300 --crops segment` (the 23-page
screening subset; each ground-truth line is matched to the segmenter crop with the best vertical IoU).

| same 100 math lines | ground-truth-box crops (v3 screening) | segmenter crops |
|---|---|---|
| lines the segmenter missed | - | 0 |
| exact match | 0.93 | **0.85** |
| mean normalized edit distance | 0.011 | 0.026 |
| messy style | 27/33 | 22/33 |
| trap lines verbatim / autocorrected | 10/10 / 0 | 9/10 / 0 of 1 |
| flags at < 0.6 (precision, recall) | 5 (1.00, 0.71) | 10 (1.00, 0.67) |
| latency per line (shared server) | 5.2 s | 7.2 s |

The segmenter finds every line, but its crops (own-ink mask, contrast-normalized, 80-160 px) read about
8 points worse than plain crops of the same boxes: more digit/letter swaps (`5`->`s`, `7`->`5`, `12`->`2`,
`x`->`k`) and two fractions whose denominator came back empty. Confidence flagging held up on these
crops (no correct line flagged). Diagnosis and fix: 2f.

### 2f. Closing the segmenter-crop gap (diagnosis first, then one segmenter fix)

Offline diagnosis (`diagnose_seg.py`, no model calls; side-by-side crops of the worst misses and per-line
measurements in `seg_diag/`, made with the segmenter as it was BEFORE the fix below; top = plain crop,
bottom = segmenter crop). For the 100 math lines of the subset:
* Horizontal coverage of the true line by the segmenter box: min 0.994 (no clipped line starts/ends,
  exponents or minus signs). No merged lines, no missed lines. Crop height after the segmenter: median 89.5 px
  vs 88 px for the plain crops, so `h300` upscales both the same way.
* Vertical coverage < 0.95 on exactly 3 lines, all stacked fractions that the segmenter had **split into two
  "lines"** (the numerator or denominator became its own crop), on the 3 pages whose line count was wrong.
  Three different mechanisms, found by tracing the band stages:
  1. `x = 1/12` (messy): the top stroke of `=` sat level with the numerator, so only 65% of the numerator
     band's ink was over the fraction bar (merge needs 85%).
  2. `x = (8 ± 4√2)/2` (photo): the slanted bar was found as two overlapping runs (298-422, 404-480); each was
     narrower than 70% of the numerator, so the fraction was not protected and the denominator was split off.
  3. `5x/5 = -10/5` (messy): two fractions on one line with their bars at different heights (one bar in each
     band). Not fixed: a general rule would also merge an underlined answer with a close next line.
* The other 7 lines that only the segmenter crop got wrong have full coverage; the difference is rendering
  (the segmenter draws the line's own ink black on pure white). Ink kept vs a plain cut was the same for
  right and wrong reads (median 0.80), so no single crop parameter stands out.

Change (in `src/stepcheck/vision/segment.py`, smallest that fixes mechanisms 1 and 2): an `=` stroke whose
partner stroke lies outside the numerator band, on the bar's side, counts as part of the fraction line
(`_split_equals_half`), and overlapping pieces of one bar are joined before the fraction width test
(`_join_bar_pieces`). Two regression tests in `tests/vision/test_vision_segment.py`. Also two named
constants for the crop rendering (`CROP_INK_PCT`, `CROP_NEAR_PX`; defaults unchanged).

Segmentation on the dev split, before -> after (`python -m stepcheck.vision.eval_segmentation --split dev`,
`seg_diag/seg_iou_dev_{before,after}.json`): line-count accuracy 0.933 -> 0.960 (over-segmented pages
5 -> 3; messy 2 -> 1, photo 3 -> 2), mean IoU 0.891 -> 0.892, mean IoU on correctly counted pages 0.893 ->
0.893. Segmentation time unchanged within noise (same-process A/B: mean 0.19 s vs 0.19 s per page).

Reads on the same 23 pages / 100 math lines (v3 prompt, `h300`, temperature 0):

| crops | exact | clean (22) | messy (33) | notebook (21) | photo (24) |
|---|---|---|---|---|---|
| segmenter, before | 0.85 | 20 | 22 | 21 | 22 |
| **segmenter, after the fraction fix** | **0.87** | 20 | 23 | 21 | 23 |
| after + softer rendering (ink 99th pct, keep radius 9 px) | 0.88 | 20 | 24 | 21 | 23 |
| plain cut of the (old) segmenter box | 0.87 | 22 | 21 | 21 | 23 |
| ground-truth box, 12% padding (2e) | 0.93 | 22 | 27 | 21 | 23 |
| ground-truth box, 20% padding | 0.90 | 22 | 24 | 21 | 23 |

* The fix changed exactly the 2 split lines; both now read correctly; no other read changed (reads of
  identical crops are deterministic at temperature 0).
* Softer rendering: +2 / -1 lines. That is noise, so it was not adopted.
* Changing only the padding of the ground-truth crops from 12% to 20% loses 3 messy lines (3 right only at
  12%, 0 right only at 20%). So the 0.93 reference is itself sensitive to crop details on messy pencil
  lines. The remaining gap (0.87 vs 0.90-0.93) is the size of that sensitivity, plus mechanism 3.
  It is a known limit, not something a crop parameter fixes. Real photos (not synthetic) may behave
  differently.
