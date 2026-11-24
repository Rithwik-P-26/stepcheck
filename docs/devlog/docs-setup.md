# Devlog: docs-setup (wave 1)

**Produced (by a Claude agent):** README.md, docs/SETUP.md, docs/ARCHITECTURE.md, Makefile, scripts/run.sh (pre-flight checks + start, `--check`, `--mock`, `--no-model`), .env.example, .gitignore, LICENSE (MIT, "StepCheck contributors").

**How it was checked (commands actually run, real outcomes):**
- `bash -n scripts/run.sh` and `zsh -n scripts/run.sh`: no syntax errors.
- `scripts/run.sh --check` under bash and zsh: first run failed on "app entry point missing" (core-api had not written `__main__.py` yet); after it appeared, all checks `[ok]`, "Ready.", exit 0.
- Failure paths: `STEPCHECK_VISION_MODEL=nonexistent:1b` gives "not pulled" + pull command, exit 1; `OLLAMA_HOST=localhost:1 --mock` gives "not answering" + start advice and a mock-mode warning; unknown flag exits 2.
- `make -n` for every target; `make eval-test` without `CONFIRM=1` prints the held-out warning and stops (exit 2).
- `make test-fast`: 156 passed, 1 skipped (tests/providers, tests/transcribe, tests/api as they stood).
- `uv run python -c "import stepcheck"`: imports (0.1.0, Python 3.13.14).
- Mock mode via FastAPI TestClient in-process (no port bound): health 200 `ok`, steps 200 `verified_correct`, image 200 `error_found` with `first_error_index` 1. `/` returned 404 because `web/index.html` did not exist yet.
- Non-mock typed check returned 503 "checking engine not available" because `pipeline.py` is wave 2. The typed example in the README is therefore **expected, not observed**, and marked TODO.
- .gitignore tested with `git check-ignore` in a scratch repo: `.env`, caches, `tests/vision/_artifacts/`, `evals/results/{cache,raw}/` ignored; `.env.example`, `evals/results/REPORT.md`, small result files kept.
- Env var table: read from `config.py`; `grep` for `os.environ` found 7 more variables read in other modules, added as a second table.
- Licences: read from installed package metadata, `ollama show gemma4:12b` (Apache 2.0), `web/vendor/katex/VERSION.txt` (KaTeX 0.19.1, MIT), and each `evals/data/fonts/*/OFL.txt` (all OFL 1.1).

**Kept / changed / rejected because of the checks:**
- Changed: removed `-q` from the Makefile pytest calls (pyproject already adds `-q`; the double flag hid the pass/fail summary line).
- Changed: `ollama --version` prints connection warnings when the server is down; the script now extracts only "version is X".
- Changed: privacy claim "no files loaded from the internet" now cites the server's CSP (`api/security.py`), which I read, instead of the unfinished frontend.
- Not run: `make fixtures` (would overwrite fixtures other agents use), `make setup`, `make run`/`mock` (start a server), the eval targets (harness not written yet). No eval numbers written anywhere; all are `TODO(submission)` placeholders.
