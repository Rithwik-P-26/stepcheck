// StepCheck HTTP client. Every failure becomes an ApiError carrying an AppError-shaped object,
// so the UI never has to look at raw responses.
//
// Mock switches (page URL):
//   ?mock=1            use the server's /api/mock/<name> fixtures (server must run with STEPCHECK_MOCK=1)
//   ?mock=static       dev shim: read ../tests/fixtures/report_<name>.json from a plain static server
//   &fixture=<name>    force one fixture for every analyze call (e.g. unreadable_blurry)
//   &delay=<ms>        artificial latency in mock mode so the loading stages are visible

const params = new URLSearchParams(location.search);
const MOCK = params.get("mock"); // "1" | "static" | null
const FIXTURE = params.get("fixture");
const MOCK_DELAY = Number(params.get("delay") ?? "") || null;

export const isMock = Boolean(MOCK);

/** Error thrown by every API call. `kind`: "app" | "network" | "aborted". */
export class ApiError extends Error {
  constructor(appError, { kind = "app", status = 0 } = {}) {
    super(appError.message);
    this.name = "ApiError";
    this.kind = kind;
    this.status = status;
    this.appError = appError;
  }
}

const NETWORK_ERROR = {
  code: "network",
  message: "StepCheck isn’t responding.",
  recoverable: true,
  user_action: "Make sure the app is still running on this computer, then try again.",
};

function statusFallback(status) {
  if (status === 413) {
    return { code: "request_invalid", message: "That photo is too large to check.", recoverable: true,
      user_action: "Try a smaller photo, or crop it to just your working." };
  }
  if (status === 400 || status === 422) {
    return { code: "request_invalid", message: "Something in that request didn’t look right.", recoverable: true,
      user_action: "Check your input and try again." };
  }
  if (status === 503) {
    return { code: "model_unavailable", message: "The local AI model isn’t available right now.", recoverable: true,
      user_action: "Start Ollama, or type your steps instead." };
  }
  return { code: "internal_error", message: "Something went wrong on our side.", recoverable: true,
    user_action: "Try again. If it keeps happening, restart the app." };
}

async function request(url, init = {}) {
  let res;
  try {
    res = await fetch(url, { ...init, headers: { Accept: "application/json", ...(init.headers || {}) } });
  } catch (err) {
    if (err?.name === "AbortError") throw new ApiError({ code: "aborted", message: "Stopped." }, { kind: "aborted" });
    throw new ApiError(NETWORK_ERROR, { kind: "network" });
  }
  let body = null;
  try {
    body = await res.json();
  } catch (err) {
    if (err?.name === "AbortError") throw new ApiError({ code: "aborted", message: "Stopped." }, { kind: "aborted" });
    body = null;
  }
  if (res.ok && body && typeof body === "object") return body;
  const appError = body?.error && typeof body.error.message === "string" ? body.error : statusFallback(res.status);
  throw new ApiError(appError, { kind: "app", status: res.status });
}

function wait(ms, signal) {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) return reject(new ApiError({ code: "aborted", message: "Stopped." }, { kind: "aborted" }));
    const t = setTimeout(resolve, ms);
    signal?.addEventListener("abort", () => {
      clearTimeout(t);
      reject(new ApiError({ code: "aborted", message: "Stopped." }, { kind: "aborted" }));
    }, { once: true });
  });
}

async function mockReport(name, signal, defaultDelay) {
  await wait(MOCK_DELAY ?? defaultDelay, signal);
  const fixture = FIXTURE || name;
  const url = MOCK === "static"
    ? `../tests/fixtures/report_${encodeURIComponent(fixture)}.json`
    : `/api/mock/${encodeURIComponent(fixture)}`;
  return request(url, { signal });
}

/**
 * Analyze a photo of handwritten working.
 * @param {Blob} file  image (already downscaled by capture.js)
 * @param {{mode?: "lines"|"full", wantHint?: boolean, signal?: AbortSignal}} opts
 * @returns {Promise<object>} Report
 */
export async function analyzeImage(file, { mode = "lines", wantHint = true, signal } = {}) {
  if (MOCK) return mockReport("error_photo", signal, 2600);
  const form = new FormData();
  form.append("file", file, file.name || "photo.jpg");
  const q = new URLSearchParams({ mode, want_hint: String(wantHint) });
  return request(`/api/analyze/image?${q}`, { method: "POST", body: form, signal });
}

/**
 * Check typed (or edited) steps. Bboxes pass through untouched; no vision call happens.
 * @param {{steps: {text: string, bbox?: object|null, confidence?: number|null}[], problem?: string|null,
 *          hintLevel?: number, wantHint?: boolean}} req
 * @param {{signal?: AbortSignal}} opts
 * @returns {Promise<object>} Report
 */
export async function analyzeSteps({ steps, problem = null, hintLevel = 1, wantHint = true }, { signal } = {}) {
  if (MOCK) {
    const wordy = steps.some((s) => /word/i.test(s.text));
    return mockReport(wordy ? "cannot_verify_word_problem" : "correct_typed", signal, 900);
  }
  const body = JSON.stringify({ steps, problem, hint_level: hintLevel, want_hint: wantHint });
  return request("/api/analyze/steps", {
    method: "POST",
    body,
    signal,
    headers: { "Content-Type": "application/json" },
  });
}

/** @returns {Promise<object>} HealthResponse; throws ApiError(kind "network") when the app is unreachable. */
export async function health({ signal } = {}) {
  if (MOCK === "static") {
    return { status: "ok", version: "dev", mock: true,
      providers: { vision: { available: true, model: "fixtures" }, text: { available: true, model: "fixtures" } } };
  }
  return request("/api/health", { signal });
}
