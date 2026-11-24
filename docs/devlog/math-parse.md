# Devlog: math-parse (wave 1)
**Produced by the AI:** `src/stepcheck/mathcore/parse.py` (`parse_step`, `normalize_math_text`),
`tests/mathcore/test_parse_cases.py` (table-driven), `tests/mathcore/test_parse_properties.py` (fuzz, round-trip, perf).
Design: allowlist tokenizer, then recursive-descent AST, then sympy built directly with `evaluate=False`. No
`eval`/`sympify`/`parse_expr` touches input. LaTeX and normalized text are rendered from the AST, so student structure is kept.

**Checks run (real outcomes):**
- `uv run pytest tests/mathcore/test_parse*.py`: 777 passed (3.1 s). Hypothesis: 400 arbitrary-text, 600 math-alphabet,
  300 `sympy.latex` round-trip, 150 relation round-trip, 200 fixed-point examples, 0 failures. `uv run pytest tests/mathcore`: 964 passed.
- All 1605 steps of `evals/data/cases.jsonl`: first run 17 unsupported (all zero-product lines like `x+4=0 \text{ or } x+2=0`).
  Final run 0 unsupported, worst warm parse 0.8 ms. `expand`/`simplify`/`solveset` on every parsed equation: 0 exceptions.

**What the checks found, and what changed:**
- Tests caught 3 bugs, now fixed: `\text{, }` was rejected as words; `Σ` gave a "Greek" reason; `\frac{3}{4}` was not a `Rational` atom.
- Self-review caught regex bugs, now fixed and tested: "Solve x + 2 = 5" lost its `x`; label `sol` matched inside "solve";
  "since" was rejected as trig.
- Probing found that a copied margin note `2x+3=7 (−3)` silently read as 7·(−3). Now: clear notes (`(÷2)`, `| −3`) are
  stripped with warning `stripped_note`; a trailing signed bracket after a relation is unsupported.
- Coordinator request: 'or'-joined one-variable equations are solved (pieces must be polynomials of degree <= 2 with real roots)
  into a `FiniteSet`, warned `solution_set` + `from_disjunction`. `latex` keeps the student's wording.
- My first security list wrongly included `{{7*7}}` (plain arithmetic). Moved to its own test.

**Kept / rejected:** rejected `parse_expr` with transformations (security risk; sympy names `I E S N` collide with variables).
Rejected guessing `x2`, `(x+1)2`, `2 3`, `√2x`: unsupported with a reason. Rejected folding uppercase to lowercase (it warns
instead). Known risk kept: `x=2,5` is read as the list {2, 5}, not 2.5, and warned `ambiguous_comma`.
