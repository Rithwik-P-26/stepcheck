# Devlog: providers (wave 1)

**What the AI produced.** `src/stepcheck/providers/`: `base.py` (ProviderError, LLMResult, ProviderHealth, LLMProvider ABC, `parse_json_reply`), `ollama.py` (httpx `/api/chat`, `stream:false`, base64 images, `format`=JSON schema, `think` flag, `keep_alive:"30m"`, error mapping, transient retries, per-host FIFO semaphore, `health()` via `/api/tags`, `warmup()`), `fake.py` (scripted FakeProvider that records calls), `registry.py` (cached per role/host/model, overrides). Tests in `tests/providers/` (httpx.MockTransport only, plus one opt-in live test).

**How it was checked.**
- `uv run pytest tests/providers -q`: 68 passed, 1 skipped (live). The suite covers success payload, image base64, JSON schema, one repair retry then `model_bad_output`, 404, connection refused (mock and a real closed port), timeout (bounded under 1 s), 503 and connection-reset retries, retry exhaustion, student-safe messages, semaphore serialisation (peak = 1 across two instances), configurable limit (peak = 2), FIFO order, timeout excluding queue wait, queue-wait cap, health tag matching, registry cache/override, and FakeProvider behaviours.
- `STEPCHECK_LIVE=1 uv run pytest tests/providers/test_providers_live.py -s`, run once, with 2 generations on `gemma4:12b` (model not loaded beforehand):
  text JSON call 4.77 s wall (3.45 s of it was model load, 11 output tokens) -> `{"answer": 5}`;
  vision call on a 200x80 PIL PNG of `2x+3=7` took 4.99 s wall (3.22 s load, 12 tokens) -> `{"text": "2x+3=7"}`.
  `think:false`: the `message.thinking` field was empty on both calls, and the answer came back in `message.content`.

**What the checks found, and what I kept, changed or rejected.**
- Changed: the second (vision) call reloaded the model for about 3 s even though it was already loaded. The likely cause is that I had sent `num_ctx` 4096 for text and 8192 for images, and changing `num_ctx` makes Ollama reload. I now use one fixed `num_ctx=8192` for every call. I did not re-measure, to stay inside the 2-call budget, so a truly warm latency is still unmeasured. Without the load time, generation took about 1.3 s for text and 1.7 s for vision.
- Kept: the timeout applies to each HTTP attempt after the request leaves the queue. Queue wait has its own cap (`STEPCHECK_LLM_QUEUE_TIMEOUT_S`, default 600 s), so every path is bounded.
- Kept: a timeout is never retried (the model is just slow). Connection refused and 404 fail fast. 5xx errors, connection resets and non-JSON bodies are retried `llm_retries` times with backoff of 0.5 s and up.
- Rejected: a cross-process lock. The semaphore only serialises calls inside one process, so other processes still queue inside Ollama itself.
