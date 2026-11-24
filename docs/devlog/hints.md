# Devlog: hints (wave 1)

**What the AI wrote.** `src/stepcheck/hints/`: `hint.py` (`generate_hint`, plus `generate_hint_detailed` with an attempt log for evals), `guard.py` (a deterministic sympy leak guard and consistency check), `templates.py` (12 ErrorTypes x 3 levels), `mathx.py` (safe snippet parser; swap points for `mathcore.parse`). Tests are in `tests/hints/` (FakeProvider only).
**Design.** The LLM only phrases the verified diagnosis. The prompt never contains the corrected step. Each LLM hint goes through the guard; if it fails, one stricter retry, then the template. Level 3 adds the corrected step, always from a template (never written by the LLM). The whole call is capped at `settings.llm_timeout_s` by `asyncio.wait_for`, even if a provider ignores its timeout.
**Guard rules (levels 1-2, conservative).** A hint is rejected when it has any of these:
- the corrected step, or a relation proportional to it (`4 = 2x`, `2x-4=0`)
- `var = solution`
- a bare value equal to a new side of the corrected step or a solution, written as a result (`4`, not `7 - 3`)
- an answer-giving phrase
- an equation or number not in the student's own lines
- "your step is correct", or words about a clearly different mistake type

Quotes of the student's lines count only when they match literally (unevaluated parse). `3x+6` is a leak even though it is equivalent to the student's `3(x+2)`.

**Checks run.** `uv run pytest tests/hints -q`: 389 passed (~3 s). Covered: 9 leak styles x levels 1-2; retry then keep; bad JSON; provider errors; timeouts (including a provider that ignores timeouts); level 3 with and without a corrected step; length limits; clamping; all 12x3 templates over 9 cases; two hypothesis property tests (templates never leak; generated leaks are always caught); parser swap fallback.
**What the checks changed.**
- The first property-test failure came from my oracle, not the code: the oracle flagged the quoted previous line as "equivalent to the corrected step". I fixed the oracle to skip literal quotes and kept the guard as it was. A sympy probe showed `3(x+2)` evaluates to `3x+6`. Because of that, quote matching now uses unevaluated parses; with evaluated parses this leak would have got through.

**Live run (5 calls, one at a time, gemma4:12b, think=false).** Outputs verbatim:
1. arithmetic, L1, 3.8 s, kept: "Take another look at the calculation on the right side of $2x+3=7$. When you moved the 3, did the subtraction result in 10?" (good; it points at the previous line more than the student's own line)
2. distribution, L2, 3.2 s, kept: "Take another look at the expression $3(x+2)$. Should the $3$ be multiplied by every term inside the parentheses?" (good)
3. inequality, L2, 4.1 s, kept: "When you divide both sides of the inequality by $-2$, what happens to the direction of the inequality sign? Take a closer look at how negative numbers affect the symbol in your step $x>-3$." (fine, close to giving the rule away, which level 2 allows)
4. exponent, L3, 2 calls, wrongly rejected and fell back to the template: "When multiplying terms with the same base, like $x^3 \times x^2$, what rule applies to the exponents?" **Bug found:** single-backslash LaTeX inside JSON decodes as escape sequences: `\t` in `\times` became a TAB, so `imes` was read as variables. **Fix:** repair known LaTeX commands before decoding; a regression test replays the exact reply. No live calls were left to re-run this case live.

**Kept/rejected.** I kept the strict "no new numbers" rule: it may reject some honest hints, but the fallback is a safe template. I rejected a solveset-based check because it was too slow to bound, and used proportionality plus `var = solution` instead.
