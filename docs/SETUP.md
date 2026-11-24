# Setup

This page covers a full install, first-run checks, settings, and fixes for common problems. The short version is in
the [README](../README.md#quickstart).

Tested on macOS (Apple Silicon, 24 GB RAM). The Linux instructions follow the upstream installers and have not been
tested by us.

## 1. Install the tools

### macOS (Homebrew)

```sh
brew install uv ollama
```

Or install Ollama from https://ollama.com/download (the desktop app starts the server for you and shows an icon in
the menu bar).

### Linux

```sh
curl -LsSf https://astral.sh/uv/install.sh | sh        # uv (see https://docs.astral.sh/uv/)
curl -fsSL https://ollama.com/install.sh | sh          # Ollama (see https://ollama.com/download/linux)
```

You do not need to install Python yourself: uv reads `.python-version` (3.13) and downloads that Python if needed.

## 2. Start Ollama and pull the model

Ollama must be running in the background. Pick one:

```sh
brew services start ollama     # macOS, Homebrew install, starts at login
ollama serve                   # any OS, in its own terminal window
```

(The Ollama desktop app does this for you.)

Then download the model, about 7.6 GB:

```sh
ollama pull gemma4:12b
```

## 3. Install StepCheck

```sh
git clone https://github.com/Rithwik-P-26/stepcheck.git stepcheck && cd stepcheck
uv sync
```

`uv sync` creates `.venv/` and installs the exact versions in `uv.lock`, including the test tools.

`make setup` runs `uv sync` and `ollama pull gemma4:12b` in one go.

## 4. First-run checks

```sh
scripts/run.sh --check          # or: make check
```

This checks, without starting anything: uv is installed and `stepcheck` imports, `ollama` is installed, the Ollama
server answers, the model(s) are pulled, the app entry point exists, and the port is free. Each failing line prints
the command that fixes it. Exit code 0 means ready.

The same checks by hand:

```sh
uv run python -c "import stepcheck; print(stepcheck.__version__)"   # Python env OK
ollama list                                                          # gemma4:12b listed?
curl -s http://localhost:11434/api/tags                              # Ollama server answering?
```

Then start the app and check its health endpoint from another terminal:

```sh
scripts/run.sh                   # or: uv run python -m stepcheck
curl -s http://127.0.0.1:8000/api/health
```

`/api/health` returns `"status": "ok"` when the models are reachable and `"degraded"` when not, with an entry per role
(`vision`, `text`) giving `available`, `model` and `detail`. Stop the app with Ctrl+C.

## 5. Settings (environment variables)

All settings are optional. Defaults come from `src/stepcheck/config.py`, which reads the environment each time
`get_settings()` is called. Copy `.env.example` to `.env` to keep your own values; `scripts/run.sh` loads `.env` if it exists (values in
`.env` win over the shell). `uv run python -m stepcheck` does not read `.env` by itself.

| Variable | Default | Meaning |
|---|---|---|
| `OLLAMA_HOST` | `http://localhost:11434` | Ollama server address. `http://` is added if missing; trailing `/` removed. Also used by the `ollama` CLI. |
| `STEPCHECK_VISION_MODEL` | `gemma4:12b` | Model that reads photos. Must support images. |
| `STEPCHECK_TEXT_MODEL` | `gemma4:12b` | Model that writes hints. |
| `STEPCHECK_LLM_TIMEOUT_S` | `90.0` | Hard timeout per model request, in seconds. |
| `STEPCHECK_LLM_RETRIES` | `1` | Extra attempts after a failed or badly shaped model answer. |
| `STEPCHECK_MAX_IMAGE_BYTES` | `12582912` (12 MiB) | Largest accepted upload. |
| `STEPCHECK_MAX_IMAGE_SIDE` | `1600` | Photos are downscaled so the longest side is at most this many pixels. |
| `STEPCHECK_MAX_STEPS` | `25` | Most steps checked per request. |
| `STEPCHECK_STEP_TIMEOUT_S` | `2.0` | Time cap for checking one pair of steps; over the cap the step is "unknown". |
| `STEPCHECK_LOW_CONF` | `0.6` | Lines transcribed with lower confidence are marked for the student to check. |
| `STEPCHECK_MOCK` | off | `1` turns on mock mode (fixed example reports). Any other value is off. |
| `STEPCHECK_HOST` | `127.0.0.1` | Address the web app binds to. |
| `STEPCHECK_PORT` | `8000` | Port the web app listens on. |

Number settings that cannot be parsed fall back to their default.

A few more variables are read directly by individual modules rather than `config.py`. Most people never need them:

| Variable | Default | Read by | Meaning |
|---|---|---|---|
| `STEPCHECK_LOG_LEVEL` | `info` | `src/stepcheck/__main__.py` | `critical`, `error`, `warning`, `info` or `debug`. |
| `STEPCHECK_LLM_CONCURRENCY` | `1` | `providers/ollama.py` | Most model requests in flight at once per Ollama server; extra requests queue. |
| `STEPCHECK_LLM_QUEUE_TIMEOUT_S` | `600.0` | `providers/ollama.py` | Longest a request waits in that queue. |
| `STEPCHECK_HEALTH_TIMEOUT_S` | `3.0` | `api/deps.py` | Timeout for each model probe in `/api/health`. |
| `STEPCHECK_REQUEST_TIMEOUT_S` | `600.0` | `api/deps.py` | Overall cap for one analysis request. |
| `STEPCHECK_MOCK_DELAY_MS` | `600` | `api/mock.py` | Artificial delay for mock responses, so loading states are visible. |
| `STEPCHECK_CSP` | built-in policy (same-origin only) | `api/security.py` | Override the Content-Security-Policy header. |

## 6. Running without Ollama

Two options, both useful on a machine that cannot run the model:

- **Mock mode** shows the full interface with fixed example reports. No model and no math pipeline run.

  ```sh
  STEPCHECK_MOCK=1 uv run python -m stepcheck     # or: make mock, or: scripts/run.sh --mock
  ```

- **Typed mode without a model.** Step checking and error diagnosis use sympy and rules only, so typed steps are still
  checked. Hints fall back to fixed templates, and the report carries a warning saying so. Photo analysis cannot work
  without the vision model and returns a "model unavailable" error with a next step.

  ```sh
  scripts/run.sh --no-model
  ```

<!-- TODO(submission): confirm typed mode with Ollama stopped once src/stepcheck/pipeline.py exists. -->

## 7. Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `[fail] Ollama is not answering` / health shows `model_unavailable` | Ollama server not running | Open the Ollama app, or `brew services start ollama`, or `ollama serve` in another terminal. Check with `curl -s http://localhost:11434/api/tags`. |
| `[fail] model gemma4:12b is not pulled` | Model not downloaded, or a different model name in your settings | `ollama pull gemma4:12b`, or fix `STEPCHECK_VISION_MODEL` / `STEPCHECK_TEXT_MODEL`. `ollama list` shows what you have. |
| `ollama: command not found` | Ollama not installed or not on `PATH` | `brew install ollama` or the installer from https://ollama.com/download. |
| `[fail] port 8000 is already in use` / `address already in use` | Another program (or an earlier StepCheck) holds the port | Find it: `lsof -nP -iTCP:8000 -sTCP:LISTEN`. Stop it, or use another port: `STEPCHECK_PORT=8080 scripts/run.sh`. |
| First photo takes much longer than later ones | Ollama loads the model into memory on the first request (about 7.6 GB from disk) | Wait; later requests are faster while the model stays loaded. Ollama unloads idle models after a few minutes (its `OLLAMA_KEEP_ALIVE` setting). If the first request hits the timeout, raise `STEPCHECK_LLM_TIMEOUT_S`. |
| `model_timeout` on every photo | Machine too slow or low on memory for the model | Close other large apps, raise `STEPCHECK_LLM_TIMEOUT_S`, or use typed mode. |
| Camera does not open | Browser has no camera permission | Allow the camera when the browser asks. On macOS also check System Settings > Privacy & Security > Camera for your browser. Uploading a photo file always works. |
| Camera does not open when using a phone on the same network | Browsers only allow live camera access on `https://` pages or on `localhost` | Use the file picker (on phones it offers "Take photo"). Note that setting `STEPCHECK_HOST=0.0.0.0` exposes the app to everyone on your network. |
| `uv: command not found` | uv not installed | `brew install uv` or https://docs.astral.sh/uv/. |
| `ModuleNotFoundError: stepcheck` | Dependencies not installed, or running `python` outside uv | Run `uv sync`, then always use `uv run ...`. |
| "Photo is too blurry / too dark / too small" | Image quality check failed | Retake in good light, hold the camera steady, fill the frame with the working. |
| "Can't check this kind of problem" | Outside the supported scope (word problems, trig, calculus, systems, ...) | See the supported list in the README. Your transcribed steps are still shown. |
