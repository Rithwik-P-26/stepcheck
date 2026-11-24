# core-api devlog (wave 1)

**What the AI produced:** the FastAPI backend in `src/stepcheck/api/`. `app.py` is the factory plus the static mount, added after the API routes. `routes.py` has health, analyze/image, analyze/steps, mock, and a JSON 404 for unknown `/api/*` paths. `deps.py` imports the pipeline and provider registry lazily and probes health. `uploads.py` streams multipart into memory and checks magic bytes. `security.py` holds the CSP constant (one place, env `STEPCHECK_CSP`), the security headers and the body-size guard. `middleware.py` adds a request id, a timing log and a catch-all. `errors.py` maps errors to `{"error": AppError}`. `mock.py` serves the fixtures. Also `src/stepcheck/__main__.py` and 90 tests in `tests/api/`.

**How it was checked:**
- `uv run pytest tests/api -q` gives 90 passed. Every test uses a fake provider registry and a fake `stepcheck.pipeline` module, so no test makes a live model call.
- Smoke test: started `STEPCHECK_MOCK=1 STEPCHECK_PORT=8001 uv run python -m stepcheck` and curled each endpoint. Health returned 200 with `mock: true`. All 4 `/api/mock/*` fixtures returned 200. The image upload returned 200 after about 0.60 s (the mock delay). A text file uploaded as an image got 415 `image_unreadable`. Typed steps returned `verified_correct`, and steps containing "word" returned `cannot_verify`. An empty steps list got 422 `request_invalid`. An unknown `/api/nope` got a JSON 404. `/` returned 404 because `web/index.html` does not exist yet. After the run the server was killed and port 8001 was free.
- In that smoke run, health probed the real Ollama `/api/tags`, which is not a generation call. It reported both roles as available.

**What the checks found, and what changed because of them:**
- Starlette's form parser writes file parts over 1 MB to a temporary file on disk, which the brief forbids. I rejected `UploadFile` and parse with python-multipart callbacks into memory instead. `test_uploads_never_touch_disk` patches the `tempfile` constructors to raise and sends a 3 MB upload.
- FastAPI wraps any exception raised while it reads a JSON body into a generic 400. The streaming size guard's error therefore had to subclass Starlette's `HTTPException`, so the 413 gets through unchanged.
- A pipeline exception is caught by an outermost ASGI catch-all, not by Starlette's `ServerErrorMiddleware`, which re-raises after responding. The tests run the default `TestClient`, which would fail if an exception escaped. They also assert that the body contains no `Traceback`, no `.py` and no exception text.

**Decisions kept:**
- Domain `StepCheckError`s raised by the pipeline become a 200 Report: image and no-math codes become `unreadable`, scope and parse codes become `cannot_verify`. For the steps endpoint, the typed steps are echoed back so the student can edit them.
- Model errors return 503. Rejections made by the API itself return 415, 413 or 400 (see the final report).
- Only one analysis runs at a time (an `asyncio.Semaphore(1)`), because the local model is shared.
