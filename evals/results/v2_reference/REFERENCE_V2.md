# Blind reference reader on the fresh split `heldout2` (benchmark only, not the product)

**What this is.** A strong vision reader (Claude Opus, as 4 fresh subagents) transcribed 40 fresh **synthetic**
handwriting pages from `evals/data/heldout2` (test split, primary renders). Its lines were scored against the
generator's ground truth with the harness's own scorer and then run through StepCheck's sympy verifier
(`verify_steps`, no model, hints off). It is a reading benchmark: Claude is never part of StepCheck, which runs offline
on `gemma4:12b`.

**Why it is independent.** The page labels (correct / one mistake, and which step) and the gold lines come from the
generator (`python -m evals.gen.fresh`, seed 1701705186), not from Claude. The readers saw only 10 images each, under
random file names, with no case ids, labels, project description or file access beyond those 10 paths. The pages are
synthetic font renders, so this is an upper bound for reading tidy pages, not a measure on real handwriting.

## Selection and blinding

- 40 pages: 10 per style (clean, messy, notebook, photo); the scarcer label of each style gives min(5, available).
  `heldout2` is label-balanced by style, so every style has exactly 5 correct + 5 with a mistake (20 / 20 overall).
- Within each (style, label) cell: `random.Random(20261123).sample` over the cell sorted by case key, cells visited in
  style order x (correct, with mistake), one shared RNG; the first draw was used. Selection was done before any model
  output was looked at, and no results for `heldout2` (`evals/results/v2/`) were read.
- Images copied with `evals.harness.reference.blind_copy` (random names `img-<8 hex>.jpg`, batches of 10) into a
  scratch folder outside the repo; the name -> case mapping (`mapping.json`) was kept away from the readers.
- Reader instructions: `reader_instructions.txt` (identical for all 4 readers). Unlike the v1 run, the readers were
  told **not** to judge the math (`first_wrong` always null), so only "Claude reads, sympy judges" is measured here.

## Results (v2 = `heldout2`, this run; v1 = old test split, `evals/results/reference_reader__test.jsonl`)

"Steps read exactly" = the harness's normalized exact match (`key_match`: delimiters, spacing and brace style
ignored), the same metric as "steps read exactly" in docs/EVALUATION.md section 4.3. CIs are exact Clopper-Pearson
95% intervals (the bootstrap interval collapses to [100-100] at 100%).

| Style | v2 steps read exactly | v2 pages fully exact | v2 verdict right (sympy on Claude's lines) | v2 false alarms | v1 steps read exactly | v1 verdict right |
|---|---|---|---|---|---|---|
| clean | 42/42 (100%, CI 91.6-100) | 10/10 | 10/10 | 0/5 | 42/42 | 10/10 |
| messy | 38/38 (100%, CI 90.7-100) | 10/10 | 10/10 | 0/5 | 43/43 | 10/10 |
| notebook | 46/46 (100%, CI 92.3-100) | 10/10 | 10/10 | 0/5 | 46/46 | 10/10 |
| photo | 40/40 (100%, CI 91.2-100) | 10/10 | 10/10 | 0/5 | 44/44 | 10/10 |
| **all** | **166/166 (100%, CI 97.8-100)** | **40/40** | **40/40 (100%, CI 91.2-100)** | **0/20** | 175/175 (CI 97.9-100) | 40/40 (CI 91.2-100) |

- Verdict right = whole-case accuracy: correct pages verified correct, and on pages with a mistake the verifier
  flagged exactly the generator's first wrong step (20/20 on v2). No abstentions, no `[unclear]` lines, no missing or
  extra math lines; the one heading line per page was marked non-math by the reader every time (40/40).
- Parsed-equal (same parsed expression tree): 166/166. Strict character match (whitespace removed but braces kept):
  115/166; all 51 differences are notation only (e.g. `x^2` written `x^{2}`, `\cdot 1` vs `\cdot1`).
- v1 label mix differs (v1 test pages are style/label confounded: 20 correct + 20 wrong overall but e.g. photo 3/7);
  v2 is balanced 5/5 in every style.
- For v1, docs/EVALUATION.md section 4.3 has the product on the same 40 pages: per-line crops (product) 30/40 cases
  and 156/175 steps (89.1%), whole image 36/40 and 165/175. The v2 product numbers are not in this folder on purpose
  (the independent evaluation in `evals/results/v2/` was not read); they can be paired by case key from
  `mapping.json` (`keys`) once that evaluation is done.

## Odd things

- None of the 40 pages was unreadable. One reader noted on `img-042481a4.jpg` (`rad-0022__messy`) a stray mark
  before a line and some doubt about the last line (`10\sqrt{11}`); the reading was nevertheless exact.
- Claude makes no reading mistakes on these pages in either split, so this benchmark cannot separate styles: the
  synthetic pages are too easy for this reader. It says that the product's errors on the same kind of page are its
  reader's, not the verifier's; it says nothing about real handwriting.

## Files and commands

Files here: `reference_reader__test__heldout2.jsonl` (scored rows, harness fingerprint `620bc13f287c`),
`answers_batch-{1..4}.json` (raw reader answers), `mapping.json` (blind name -> case key, rule, seed),
`reader_instructions.txt`, `select_v2.py` (seeded selection), `summarize.py` (this table).

```
PYTHONPATH=. uv run python evals/results/v2_reference/select_v2.py evals/data/heldout2 <scratch>/blind_pack_v2 <scratch>/mapping_v2.json
# 4 fresh Claude Opus subagents, 10 images each, instructions in reader_instructions.txt
uv run python -m evals.harness.reference score --answers <scratch>/answers_v2/answers_batch-{1,2,3,4}.json \
    --mapping <scratch>/mapping_v2.json --reader claude-opus-subagent --data-dir evals/data/heldout2 \
    --out evals/results/v2_reference/reference_reader__test__heldout2.jsonl
PYTHONPATH=. uv run python evals/results/v2_reference/summarize.py \
    evals/results/v2_reference/reference_reader__test__heldout2.jsonl evals/results/reference_reader__test.jsonl
```

(The selection was originally run from the scratch copy of `select_v2.py`; the copy here is identical.)
