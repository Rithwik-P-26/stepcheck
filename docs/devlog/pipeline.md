# Devlog: pipeline (wave 2)

**Produced by the AI:** `src/stepcheck/pipeline.py` (`verify_steps`, `analyze_image`, `startup`, `shutdown`), `tests/test_pipeline.py` (typed, 40 tests) and `tests/test_pipeline_image.py` (photo, faults, HTTP wiring, 46 tests; FakeProvider only, real images: `tests/fixtures/sample_homework.jpg`, 4 SYNTHETIC manifest pages, all 11 failure files).
**Logged patch outside my files:** `src/stepcheck/api/app.py` got a FastAPI lifespan that awaits `pipeline.startup()` / `shutdown()` (skipped in mock mode; a failure is logged, never fatal). `api/deps.py` already called the SPEC signatures, so it was not changed.

**Checks run (real outcomes):**
- `uv run pytest tests/test_pipeline.py tests/test_pipeline_image.py`: 86 passed (~25 s). Whole repo `uv run pytest tests`: 2367 passed, 1 skipped, 1 failed. The failure is `tests/hints/test_hints_templates_guard.py::test_property_templates_never_leak`, a hypothesis example where the corrected step `2x=1` is a substring of the student's quoted `2x=11`. That is an oracle false positive in the hints tests, not a pipeline fault. It passed on an earlier full run. Not edited.
- Harness against the real pipeline, output written to a scratch directory outside the repo (never `evals/results`): `--suite verifier --split dev` 120/120 correct (60 exact, 60 true negatives, 0 false alarms, 0 abstentions; SYNTHETIC cases). `--suite failures --inject-faults` 8/8 passed. `--suite failures --dry-run` 10/11: `word_problem` gets `no_math_found` only because the dry-run fake reads every line as "". `image_lines`/`image_full --dry-run`: 41/45. All 4 misses are the harness's simulated misreads of the last line (x->y, extra digit).
- Live (gemma4:12b, one request at a time): `word_problem.jpg` through `analyze_image`: 4 calls, 35.4 s, `unsupported_problem_type`. Real server on port 8001 (lifespan warm-up logged "done"), curl: sample photo 200 `error_found` at step 1, `distribution_error`, LLM hint kept by the leak guard, 52.6 s total (transcribe 40.9 s for 4 lines, hint 11.5 s). Typed wrong steps 200 in 7.2 s (hint 7.1 s). Typed correct 200 in 7 ms. Server killed by PID; port free, no worker left running.
- 10-step `verify_steps`: 3 ms warm / 0.32 s cold (budget 3 s).

**What the checks found → changed:**
- Dry-run image suite: 10 pages with "Name: … Date: …" / "Simplify" / "Find x" headers that the reader called math became "word problem" (step 0 has words). Added header stripping for the photo flow only: leading word/no-math lines are dropped when >= 2 readable steps follow. Typed input stays strict.
- A hint that is bad JSON was reported as "gave too much away". Rejections are now mapped to a short kind (`bad_output` / `format` / `leak` / `new_math` / `inconsistent`). The rejected text is never echoed, because it can quote the leaked answer.
- A misread last line (`x=4Q`) became a confident `error`. Added the warning `error_may_be_misread` for a first error on a low-confidence line.
- Injected faults raised without `user_action`. Model errors now always carry a message and a next action.
- Exactly half unknown is not covered by SPEC. I treat it as `cannot_verify`, and a verified error outranks unknowns.
- Kept: an unreadable step 0 that is not out of scope does not end the check; the next readable line becomes the start. Steps after the first error are checked against the student's own latest line ("Follows from your step N…" / "Another slip…").
- Honest note: `vision_one_line_fails` passes only through the `lines_not_read` warning. The transcriber's retry recovered the injected timeout, with shifted fake content.
