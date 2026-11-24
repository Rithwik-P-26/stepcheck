# Devlog: problem-gen (synthetic eval cases)

**What the AI produced:** the generator `evals/gen/` (`core.py` builder and formatting; templates in `linear.py`, `arith.py`,
`algebra.py`, `quadratic.py`; `generate.py` for planning, split and image subset; `__main__.py` CLI), the independent
checker `evals/gen/validate.py`, `evals/data/cases.jsonl` (360 cases), `stats.json`, `CASES_README.md` and
`tests/evals/test_gen.py`.

**How it was checked:**
- `uv run python -m evals.gen --out evals/data/cases.jsonl --seed 20261122`: 360 cases (165 correct, 195 with one
  mistake; dev 120 / test 240; 135 images). The independent validator found 0 invalid.
- `uv run python -m evals.gen.validate evals/data/cases.jsonl`: "validated 360 cases ... 0 invalid".
- Ran it twice in separate processes: identical sha1 (determinism).
- `uv run pytest tests/evals/test_gen*.py -q`: 27 passed. The tests cover determinism, schema, counts, balance,
  stratified images, no dev/test leakage, a 16-row equivalence table, and 5 deliberately corrupted cases that must be rejected.
- Read about 150 cases by hand (one per category x error type, plus a random 60).

**What the checks found, and what changed:**
- The validator's numeric cross-check took symbols from `a-b`, which is empty when the two sides are identical, so it
  rejected every correct combine-like-terms case. Fixed to use the union of free symbols.
- The validator caught injected slips that left the solution set unchanged (e.g. merging unlike terms when x=1, or a sign
  slip inside a square). These are now rejected and regenerated, and the bias is documented in CASES_README.
- Reading cases by hand found: arithmetic evaluated `3^2` after the brackets were done (fixed: PEMDAS priority); `\frac{-1x}{-1}`
  (fixed); an arithmetic slip leaving `80\sqrt{4}` unsimplified (fixed: wrong radicands are now square-free);
  `\sqrt{a}+\sqrt{b}=\sqrt{a+b}` cases with only 2 steps (an explicit `\sqrt{a+b}` line was added); a "cancel the x terms"
  slip that happened to give the right answer, `(kx+kp)/(mx+mp) -> k/m` (removed).
- Kept: a difficulty fallback for mistake types that only exist at some levels (recorded in `difficulty`), and the
  42% share of first errors at step 1 (short solutions). Both are stated as limits.
- Informational: the product parser currently marks 17 of 1605 steps as unsupported. All of them are zero-product lines
  `x+4=0 \text{ or } x+2=0`. I kept them because students write them; this is reported to the lead.
