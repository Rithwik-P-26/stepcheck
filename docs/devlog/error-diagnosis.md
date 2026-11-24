# Devlog: error-diagnosis (wave 1)

**What the AI produced.** `src/stepcheck/mathcore/diagnose.py`: `diagnose(prev, nxt, eq) -> ErrorDiagnosis`, a deterministic (no LLM) hypothesis search. Forward: apply one known misconception at one node of the previous step's unevaluated tree (distribution, exponent, fraction, root, combine-terms, sign/drop), or do one equation move wrongly (sign when moving a term, one side only, divide only part, missed term when clearing fractions, wrong inverse operation). Backward: repair the next step with one edit (flip a sign, change one number) and test it. Special checks: factoring, flipped/lost solutions, inequality direction. Matching uses numeric fingerprints at 4 fixed points; equations match up to a constant factor. Tests: `tests/mathcore/test_diagnose.py` (81 hand cases, each run with a local sympy helper and with the real `parse_step`; safety and speed tests) and `tests/mathcore/test_diagnose_mutations.py` (a random mutation generator plus a double-slip check).

**How it was checked.** `uv run pytest tests/mathcore/test_diagnose*.py -q` gives 187 passed. On my own mutation generator (504 cases, 11 types), 503 are labelled correctly (99.8%). The one miss is `2(x+9)+9 -> 2x+18`, which really is ambiguous. On 84 double-slip steps, 86.9% come back as "other" with mean confidence 0.26. Latency: median 4 ms, max 23 ms. The tests also check that each explanation contains no number missing from both lines and does not contain the corrected step.

**Honesty caveat.** I wrote both the generator and the hand cases, and I changed the code until they passed. So these figures are an optimistic upper bound, not an evaluation. The independent number comes from the eval set's own injector, which I did not read.

**What the checks found, and what changed.**
- In a one-variable linear equation, two lines match up to a constant factor whenever they have the same solution. So many slips matched (`5x=2x+9 -> 5x-2x=2x+9` was labelled a distribution error). Added a fit penalty: side-by-side matches beat matches of the whole equation only. Removed "divide by 1/2" scalars.
- The tree tidier reduced `3/9` to `1/3`, which hid the student's unreduced fraction. Unreduced fractions are now kept.
- Printing `x·(1/2)` brought in a number that was not in either line, which tripped the leak guard. Fixed the printer.
- `x^2=4x -> x=4` was labelled `root_error`. Now `root_error` needs a "square = constant" form; otherwise the step is reported as a lost solution.
- A `FiniteSet` right-hand side crashed `match()`. The crash was caught, but the generic fallback hid it. Fixed.
- `4y+y -> 4y` matched "multiplied the coefficients" (1×4). That mutation is skipped when a coefficient is ±1.
- When parse.py arrived, its trees turned out to be unevaluated and its LaTeX compact (`2x+6=10`). Values are now evaluated internally, and corrected LaTeX copies its style.

**Rejected.** Labelling `-(x-3) -> -x-3` as distribution_error. It is reported as sign_error (minus sign before brackets). Arbitrary; noted.
