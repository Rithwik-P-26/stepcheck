# StepCheck eval cases (`cases.jsonl`): synthetic

All 360 cases are **synthetic**. A program wrote them (`evals/gen`) from templates with random
coefficients. No real student wrote any of them. Describe them as synthetic wherever results are reported.

Regenerate (deterministic, byte-identical for the same seed):

```
uv run python -m evals.gen --out evals/data/cases.jsonl --seed 20261122   # also writes evals/data/stats.json
uv run python -m evals.gen.validate evals/data/cases.jsonl                 # independent label check
uv run pytest tests/evals/test_gen*.py -q
```

## Schema (one JSON object per line, SPEC section 5)

`id` (`<prefix>-NNNN`), `split` (`dev`|`test`), `category`, `difficulty` (1-3), `problem` (= `steps[0]`),
`steps` (3-8 LaTeX-ish strings, no `$`), `label` = `{has_error, first_error_index, error_type}`
(`first_error_index` indexes `steps` and is >= 1; both are null for correct cases), `seed` (rebuilds exactly this case:
`evals.gen.generate.build(category_fn, difficulty, error_type, seed)`), `image` (true = in the subset rendered to a
synthetic handwritten page). Notation: `\frac{a}{b}`, `\sqrt{n}`, `x^{10}`, `\cdot`/`\times`/`\div`, `\le`/`\ge`,
`\pm`, and solution lists `x=2 \text{ or } x=-3`.

## Counts

| | cases | correct | one mistake | image (correct) |
|---|---|---|---|---|
| dev | 120 | 60 | 60 | 45 (22) |
| test | 240 | 105 | 135 | 90 (45) |
| all | 360 | 165 (45.8%) | 195 (54.2%) | 135 (67) |

Every category has 24 cases: 8 dev and 16 test, 11 correct and 13 with one mistake, and 9 images (3 dev, 6 test).
Difficulty: dev 46/38/36, test 70/83/87 (levels 1/2/3). Step counts: 3:123, 4:82, 5:75, 6:42, 7:23, 8:15.
Position of the first error: index 1: 81, 2: 51, 3: 29, 4: 21, 5: 8, 6: 5. In 57 cases the mistake is in the last step.

| category | mistake types (count) |
|---|---|
| arithmetic (order of operations, negatives, powers, fractions) | arithmetic 3, exponent_rule 4, fraction 4, sign 2 |
| combine_like_terms | combine_like_terms 6, dropped_term 4, sign 2, arithmetic 1 |
| expand (distribute, FOIL, squares) | distribution 5, dropped_term 3, combine_like_terms 2, sign 2, exponent_rule 1 |
| linear_one_step | one_side_only 5, arithmetic 3, fraction 3, sign 2 |
| linear_two_step | one_side_only 4, distribution 3, arithmetic 2, fraction 2, sign 2 |
| linear_both_sides | combine_like_terms 4, dropped_term 4, one_side_only 3, sign 2 |
| linear_parentheses | distribution 6, combine_like_terms 2, one_side_only 2, sign 2, arithmetic 1 |
| linear_fractions | fraction 5, distribution 4, one_side_only 2, arithmetic 2 |
| linear_inequality (incl. sign flip) | inequality_direction 10, sign 2, one_side_only 1 |
| quadratic_factoring | factoring 6, root 5, sign 2 |
| quadratic_formula | root 4, fraction 3, arithmetic 2, exponent_rule 2, sign 2 |
| exponent_rules | exponent_rule 9, arithmetic 2, sign 2 |
| radicals | root 7, combine_like_terms 4, arithmetic 2 |
| rational_expressions | fraction 6, factoring 5, distribution 2 |
| factoring | factoring 7, sign 2, arithmetic 2, dropped_term 2 |

By error type (dev / test / image): arithmetic_error 9/11/7, combine_like_terms 5/13/6, distribution_error 5/15/7,
dropped_term 4/9/5, exponent_rule 4/12/6, factoring_error 4/14/6, fraction_error 7/16/7, inequality_direction 2/8/4,
one_side_only 6/11/7, root_error 4/12/7, sign_error 10/14/6. `other` is never used. Full counts are in `stats.json`.

What the labels mean here (the generator's definitions): `sign_error` = a sign slips (moving a term, distributing a
negative, `-b` in the formula, `3-8=5`); `distribution_error` = a factor multiplies only part of a bracket (also the
LCD not applied to every term, dividing only the x term); `one_side_only` = an operation written on one side only;
`dropped_term` = a term disappears; `combine_like_terms` = unlike terms merged (`3x+4 -> 7x`, `2\sqrt{3}+3\sqrt{2} -> 5\sqrt{5}`);
`exponent_rule` = wrong power rule (`x^3 x^4 = x^{12}`, `(2x^3)^2 = 2x^6`, `2^3 = 6`, `(x+3)^2 = x^2+9`);
`fraction_error` = wrong fraction step (adding numerators and denominators, inverted division, cancelling terms not
factors, dividing only part of a numerator); `factoring_error` = a wrong factorisation; `root_error` = a lost root
or a wrong square root (`x^2=16 -> x=4`, dividing by x, `\sqrt{36\cdot2} = 36\sqrt{2}`, `\sqrt{a}+\sqrt{b} = \sqrt{a+b}`);
`inequality_direction` = the sign is not flipped when dividing by a negative; `arithmetic_error` = a wrong number.

## How the labels are guaranteed

1. The generator writes the solution the way a student would: intermediate lines such as `2x+3-3=7-3`, `2x=7-3`,
   `\frac{2x}{2}=\frac{4}{2}`, FOIL lines and `x-4=0 \text{ or } x+3=0`, with different styles chosen at random. For a
   case with a mistake, the template counts the places where that type of mistake could happen, picks one at random,
   writes the wrong line there, and then **keeps solving correctly from the wrong line**, so the mistake carries forward.
2. `evals/gen/validate.py` checks every case with plain sympy and **nothing from `stepcheck.mathcore`**, so the eval
   does not grade the product with its own code. Expressions count as equivalent when `simplify(a-b)==0` and random
   numeric sampling agrees (if the two checks disagree, the case fails). Equations and solution lists are compared by
   their real solution sets, and inequalities by their solution intervals. Correct cases need every adjacent pair to be
   equivalent. Cases with a mistake need: every pair before k equivalent, step k NOT equivalent to step k-1, and every
   later step equivalent to the step before it. The generator rejects and regenerates any case that fails (one attempt
   in the final run). The full file is then validated again before it is written: **0 invalid of 360.**
3. Problems are unique across the whole file. `test` therefore shares no problem with `dev`.

## Dev / test rule

`dev` (120) is for tuning prompts, thresholds and parsers. `test` (240) is held out: run it for final numbers only,
and do not change anything because of individual test cases. The split is stratified: per category, 4 correct cases
and 4 mistake cases (with as many mistake types as possible) go to dev.

## Known biases and limits (state these with any result)

* Synthetic and templated: 15 template families, small integer coefficients, tidy layouts. Real homework is messier
  (crossed-out work, skipped steps, notes in the margin, several mistakes, mistakes that cancel out).
* Every mistake is injected cleanly: exactly one per solution, always visible as a change in value or solution set.
  Real mistakes are often subtler, or come with notation that cannot be parsed.
* A mistake that leaves the solution set unchanged (e.g. a slip that happens to keep `x=1`) is rejected, because under
  solution-set semantics it is not an error. Such cases are therefore missing from the set.
* Rational expressions count as equivalent when they simplify to the same thing; domain restrictions such as `x != -2`
  are ignored, as in typical school practice.
* The first error is at step 1 in 42% of mistake cases, because many solutions are short (3-4 steps).
* Some mistake types only occur at some levels (e.g. `exponent_rule` in `expand` needs `(x+a)^2`, level 3). For those,
  the generator falls back to another level, so per-type difficulty is uneven. The `difficulty` field always records
  the level that was actually used.
* `inequality_direction` exists only in one category (10 cases), so its per-type numbers have wide confidence intervals.
* Some formatting is unusual but valid, e.g. `x=\frac{13}{-2}` before `x=-\frac{13}{2}`.
