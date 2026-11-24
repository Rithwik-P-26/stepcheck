# StepCheck developer commands. Run `make help` for the list.
# Every target is a thin wrapper around a `uv run ...` command you can also run by hand.

.DEFAULT_GOAL := help
.PHONY: help setup check run mock test test-fast fixtures eval-dev eval-test eval-report clean

UV ?= uv
MODEL ?= gemma4:12b
# Which eval suite to run: verifier, llm_only_direct, llm_only_cot, image_lines, image_full, failures,
# segmentation or transcription. Example: make eval-dev SUITE=image_lines
SUITE ?= verifier
# Extra arguments for the eval harness, e.g. make eval-dev EVAL_ARGS="--limit 20 --resume"
EVAL_ARGS ?=
# Unit tests for the pure-logic modules (no image processing, no eval data generation).
FAST_TEST_DIRS := $(wildcard tests/mathcore tests/hints tests/providers tests/transcribe tests/api)

help:  ## List targets
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-10s %s\n", $$1, $$2}'

setup:  ## Install Python deps with uv and pull the local model
	$(UV) sync
	@command -v ollama >/dev/null 2>&1 || { echo "Ollama is not installed: brew install ollama (or https://ollama.com/download)"; exit 1; }
	ollama pull $(MODEL)

check:  ## Check uv, Ollama, the model and the port without starting the app
	scripts/run.sh --check

run:  ## Check dependencies, then start the app on http://127.0.0.1:8000
	scripts/run.sh

mock:  ## Start the app in mock mode (fixed example reports, no model needed)
	STEPCHECK_MOCK=1 $(UV) run python -m stepcheck

test:  ## Run the full test suite (uses a fake model; Ollama not needed)
	$(UV) run pytest tests

test-fast:  ## Run the pure-logic unit tests and stop at the first failure
	$(UV) run pytest $(if $(FAST_TEST_DIRS),$(FAST_TEST_DIRS),tests) -x

fixtures:  ## Regenerate the mock report fixtures and sample image in tests/fixtures/
	$(UV) run python scripts/make_fixtures.py

eval-dev:  ## Run one eval suite (SUITE=...) on the dev split
	$(UV) run python -m evals.harness run --suite $(SUITE) --split dev $(EVAL_ARGS)

eval-test:  ## Run the eval harness on the held-out test split (needs CONFIRM=1)
	@echo "WARNING: the test split is held out. Run it only for final reported numbers,"
	@echo "never while tuning prompts, thresholds or code. Re-run with: make eval-test CONFIRM=1"
	@test "$(CONFIRM)" = "1" || exit 1
	$(UV) run python -m evals.harness run --suite $(SUITE) --split test $(EVAL_ARGS)

eval-report:  ## Merge all result files in evals/results into REPORT.md with charts
	$(UV) run python -m evals.harness report --out evals/results/REPORT.md

clean:  ## Remove caches and test debug output (keeps eval data and results)
	find . -type d -name __pycache__ -not -path './.venv/*' -prune -exec rm -rf {} +
	rm -rf .pytest_cache .hypothesis .coverage htmlcov tests/vision/_artifacts
