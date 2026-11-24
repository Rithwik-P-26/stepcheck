#!/usr/bin/env bash
# Start StepCheck after checking that its local dependencies are ready.
#
#   scripts/run.sh            check, then start the app
#   scripts/run.sh --check    only run the checks (exit 0 = ready, 1 = something is missing)
#   scripts/run.sh --mock     start in mock mode (fixed example reports, no model needed)
#   scripts/run.sh --no-model start even if Ollama is missing (typed steps still get checked;
#                             reading photos and model-written hints will not work)
#
# Works with macOS bash 3.2, newer bash and zsh (`zsh scripts/run.sh`).

set -u

cd "$(dirname "$0")/.." || exit 1

MODE="run"
ALLOW_NO_MODEL=0
for arg in "$@"; do
  case "$arg" in
    --check) MODE="check" ;;
    --mock) export STEPCHECK_MOCK=1 ;;
    --no-model) ALLOW_NO_MODEL=1 ;;
    -h|--help)
      sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *)
      echo "Unknown option: $arg (try --help)" >&2
      exit 2
      ;;
  esac
done

# Optional local settings. Values in .env override the current shell.
if [ -f .env ]; then
  set -a
  . ./.env
  set +a
fi

OLLAMA_URL="${OLLAMA_HOST:-http://localhost:11434}"
case "$OLLAMA_URL" in
  http://*|https://*) ;;
  *) OLLAMA_URL="http://$OLLAMA_URL" ;;
esac
OLLAMA_URL="${OLLAMA_URL%/}"
VISION_MODEL="${STEPCHECK_VISION_MODEL:-gemma4:12b}"
TEXT_MODEL="${STEPCHECK_TEXT_MODEL:-gemma4:12b}"
APP_HOST="${STEPCHECK_HOST:-127.0.0.1}"
APP_PORT="${STEPCHECK_PORT:-8000}"
MOCK="${STEPCHECK_MOCK:-0}"

FAILED=0       # a check that blocks starting the app
MODEL_FAILED=0 # a check that only matters for the model-backed features

ok()   { printf '  [ok]   %s\n' "$1"; }
warn() { printf '  [warn] %s\n' "$1"; }
fail() { printf '  [fail] %s\n' "$1"; }
tip()  { printf '         %s\n' "$1"; }

echo "StepCheck pre-flight checks"

# 1. uv and the Python environment
if command -v uv >/dev/null 2>&1; then
  ok "uv found ($(uv --version 2>/dev/null))"
  if uv run python -c "import stepcheck" >/dev/null 2>&1; then
    ok "Python package 'stepcheck' imports"
  else
    fail "Python package 'stepcheck' does not import"
    tip "Run: uv sync"
    FAILED=1
  fi
else
  fail "uv is not installed"
  tip "Install it: brew install uv   (or see https://docs.astral.sh/uv/)"
  FAILED=1
fi

# 2. Ollama installed, serving, and the models pulled
model_pulled() {
  # $1 = model name; Ollama lists untagged names as name:latest
  want="$1"
  case "$want" in *:*) ;; *) want="$want:latest" ;; esac
  printf '%s' "$TAGS" | grep -F "\"name\":\"$want\"" >/dev/null 2>&1
}

if command -v ollama >/dev/null 2>&1; then
  ok "ollama found ($(ollama --version 2>&1 | grep -o 'version is [^ ]*' | tail -n 1))"
  if TAGS="$(curl -fsS -m 5 "$OLLAMA_URL/api/tags" 2>/dev/null)"; then
    ok "Ollama is serving at $OLLAMA_URL"
    MODELS="$VISION_MODEL"
    [ "$TEXT_MODEL" != "$VISION_MODEL" ] && MODELS="$MODELS $TEXT_MODEL"
    for m in $MODELS; do
      if model_pulled "$m"; then
        ok "model $m is pulled"
      else
        fail "model $m is not pulled"
        tip "Run: ollama pull $m   (gemma4:12b is about 7.6 GB)"
        MODEL_FAILED=1
      fi
    done
  else
    fail "Ollama is not answering at $OLLAMA_URL"
    tip "Start it: open the Ollama app, or run 'ollama serve' in another terminal,"
    tip "or 'brew services start ollama'. Then run this script again."
    MODEL_FAILED=1
  fi
else
  fail "ollama is not installed"
  tip "Install it: brew install ollama   (or download from https://ollama.com/download)"
  MODEL_FAILED=1
fi

# 3. The app entry point exists
if [ -f src/stepcheck/__main__.py ]; then
  ok "app entry point src/stepcheck/__main__.py exists"
else
  fail "app entry point src/stepcheck/__main__.py is missing"
  FAILED=1
fi

# 4. The port is free
if command -v lsof >/dev/null 2>&1; then
  if lsof -nP -iTCP:"$APP_PORT" -sTCP:LISTEN >/dev/null 2>&1; then
    fail "port $APP_PORT is already in use"
    tip "Stop the other program, or pick another port: STEPCHECK_PORT=8080 scripts/run.sh"
    FAILED=1
  else
    ok "port $APP_PORT is free"
  fi
else
  warn "lsof not found; skipped the port check"
fi

if [ "$MODEL_FAILED" = 1 ]; then
  if [ "$MOCK" = 1 ]; then
    warn "mock mode is on, so the app can start without the model"
  elif [ "$ALLOW_NO_MODEL" = 1 ]; then
    warn "--no-model given: starting without the model. Photo reading will fail with a clear message;"
    tip "typed steps are still checked by sympy, with template hints."
  else
    echo
    tip "To try the app without a model: scripts/run.sh --mock"
    tip "To check typed steps without a model: scripts/run.sh --no-model"
    FAILED=1
  fi
fi

if [ "$MODE" = "check" ]; then
  if [ "$FAILED" = 1 ]; then
    echo "Not ready. Fix the [fail] items above."
    exit 1
  fi
  echo "Ready."
  exit 0
fi

if [ "$FAILED" = 1 ]; then
  echo "Not starting. Fix the [fail] items above."
  exit 1
fi

echo
echo "Starting StepCheck on http://$APP_HOST:$APP_PORT  (Ctrl+C to stop)"
if [ "$MOCK" = 1 ]; then
  echo "Mock mode: every check returns a fixed example report."
else
  echo "The first photo can take longer while Ollama loads the model into memory."
fi
exec uv run python -m stepcheck
