# Devlog: hardening-review (wave 2)

**What the AI produced:** `tests/hardening/` (hand-written corpus of 529 valid moves in 17 styles + 20 valid solutions; a differential fuzzer with an independent mpmath / brute-force oracle; 41 failure-injection tests across the real pipeline and HTTP app; leak-guard and repo-hygiene tests) and `docs/RELIABILITY.md`. Zero live model calls.

**How it was checked (real outcomes):**
- Start: `uv run pytest tests` gave 2372 passed, 1 skipped, 1 failed (`test_property_templates_never_leak`, as reported). End: see the final report (all green).
- Corpus through `parse_step` + `check_step`: 0 `error` on 529 valid pairs (526 ok, 3 refused by the parser on purpose).
- 222 harder probe pairs found 8 false accusations: 5 rounded or cut-off decimals (`x=2/3` -> `x=0.666`, `x/3=1` -> `0.33x=1`) and 3 on `1/2x`. Fuzzing 7,500 cases found 1 more (`3 x 3 x (2-3x)`, an x read as ×) and 2 "internal error" crashes (`2*CRootOf(...)` roots). After the fixes: 0 false accusations in 4,087 equivalent pairs, 0 silent passes in 3,413 non-equivalent ones.
- Eval verifier suite on dev (synthetic) and on the real-photo labels, written to a scratch directory: 120/120 and 18/18 before and after the fixes (test split not run).
- A probe killed after 20 s showed the hint guard evaluating `9^9^9` in the event loop. A scripted check showed a disconnected client's analysis running to the end. The disconnect test fails on the old code (TimeoutError).
- Smoke: `scripts/run.sh --check` gave all `[ok]`. `make mock` (port 8000) gave health, steps, fixture, upload and `/` all 200, then the PIDs I started were killed. The real server with Ollama unreachable ran the README typed example: `error_found`, first error 1, template hint, photo 503 `model_unavailable`. After SIGINT, server and worker gone.
- The `code-review` skill ran on `src/stepcheck/api` and `pipeline.py` with path targets (no git needed). The `security-review` skill needs a branch diff, so the security review was done by hand (uploads, CSP, parser, guard, mock paths, binding).

**Kept / changed / rejected:**
- Changed: the hints property test (substring -> token-boundary match). The guard's verbatim check got the same fix; the sympy checks still catch leaks. The flaky "leak equals the student's own previous line" draw is skipped.
- Changed (small patches, each with a regression test): `equivalence.py` (rounding / truncation -> unknown, ambiguous-reading guard, scaled CRootOf, quiet shutdown log), `parse.py` (signed bracket after an operator), `hints/mathx.py` + `guard.py` (power-tower cap), `api/routes.py` (cancel on disconnect), `api/uploads.py` (cut-off body, ClientDisconnect), `api/security.py` (JSON 413 text), `pipeline.py` (unread start line warned, warning indices, level-3 fallback, empty problem text).
- Scrub: `web/.taste-skill/gate.json` absolute paths made relative; consistency-check reports and screenshots added to `.gitignore`; "scratchpad" wording in `docs/devlog/pipeline.md`.
- Rejected from review: header stripping eating "Solve for x: 2x+3=7" (it parses as an equation, checked). Blank-step and bbox-range validation are nits. A step gaining roots through polynomial divisibility is still accepted with a warning: changing it risks false accusations.
