# Dev log: math-equiv (`check_step`)

**What the AI produced.** `src/stepcheck/mathcore/equivalence.py`: `check_step(prev, nxt)` plus `warm_up()`, `shutdown()` and `clear_cache()`. Tests: `tests/mathcore/test_equivalence.py` (287 table cases: 145 valid, 113 mistakes, 9 must-abstain, plus relation, witness and wording tests), `test_equivalence_engine.py` (timeout, threads, process leaks, speed, cache), `test_equivalence_properties.py` (hypothesis, counts false positives and false negatives), `test_equivalence_parse.py` (40 pairs run through the real `parse_step`) and the helper `test_equivalence_helpers.py`.

**How it decides.** Expressions are evaluated at 48 or more sample points by an exact-Fraction / 50-digit private-mpmath evaluator. For rational functions of one variable, agreement at deg+1 points is a proof. Equations and inequalities are compared as real solution sets:
- one variable, rational: exact critical points;
- one variable, otherwise: solveset in a worker, cross-checked by direct evaluation;
- several variables: solve for one variable at random values of the others, then test each point in the other line.

An `error` is only returned with a verified counterexample. Risky sympy work runs in killable worker subprocesses.

**How it was checked (real results).**
- `uv run pytest tests/mathcore/test_equivalence*.py -q`: 369 passed in about 35 s.
- `EQUIV_PROPERTY_EXAMPLES=1000` on the property file: 6000 valid rewrites (5218 distinct) gave 0 false accusations and 0 unknown. 6000 one-coefficient perturbations (5801 distinct) gave 0 judged ok.
- One-off script on the **dev** split of `evals/data/cases.jsonl` (120 synthetic cases; test split not touched), going through `parse_step`: 0 false alarms on 60 correct solutions, 60/60 first errors at the exact index, 0 unknown, median 0.5 ms per step.
- 52 tricky valid steps through `parse_step`: 0 flagged. Two lines came back unparsable from the parser.

**What the checks found → kept / changed / rejected.**
- My first manual run hung. Cause: `_points(0)` looped forever. Fixed.
- A table case (`x^2-2=0 → x=±√2`) failed. mpmath `man_exp` drops the sign, so test points for negative irrational roots were wrong. Fixed: use `_mpf_`. Also skip intervals narrower than 1e-15.
- `|x-1|=3 → x=4 or x=2` was judged ok by a blanket rule ("radical present → extra solutions are fine"). Changed: an extra solution needs |L|=|R|, a domain point, or polynomial divisibility.
- Hypothesis found `x^2=0 → x=0 or x=-1` judged ok, because the divisibility excuse was applied to answer lists. Changed: answer lists cannot use it.
- Review found false accusations on rounded answers: `2^x=10 → x=3.32` (sampling shortcut) and `x/3 → 0.33x`. Changed: rounding is now judged on the exact path; otherwise these cases abstain.
- Rejected: leaving worker start-up time out of the 2 s cap. Start-up measured 1.5–2.8 s on the loaded machine. Kept the cap hard and added `warm_up()` plus a background pre-start instead.
- Kept on purpose: `sqrt(x^2) → x` and dividing by a variable with several variables return `unknown`, not `error`.
