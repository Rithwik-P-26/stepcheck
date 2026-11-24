// StepCheck app shell: input (photo / typed), loading stages, error banners, the editable transcript,
// re-check, hint levels and the health badge. Results are drawn by results.js (renderReport); if that
// module is missing or throws, a plain fallback keeps the page usable.

import { analyzeImage, analyzeSteps, health, ApiError, isMock } from "./api.js";
import { preparePhoto, setupCapture, fetchPhoto, formatBytes, PhotoError } from "./capture.js";
import { createStepEditor, icon } from "./transcript.js";

const $ = (id) => document.getElementById(id);
const reduceMotion = () => matchMedia("(prefers-reduced-motion: reduce)").matches;
const coarse = () => matchMedia("(pointer: coarse)").matches;

const EXAMPLES = {
  mistake: ["2(x+3)=14", "2x+3=14", "2x=11", "x=11/2"],
  correct: ["3x-5=10", "3x=15", "x=5"],
};

// Stage labels are estimates by elapsed time: the API answers in one request. Timings measured on the
// live pipeline (a laptop, local Gemma): a 4-line photo ~53 s (reading ~41 s, hint ~11 s); typed steps
// with a wrong line ~7 s (the hint); typed correct steps under 1 s.
const STAGE_PLAN = {
  image: [["Reading your handwriting", 0], ["Checking each step", 38], ["Writing a hint", 41]],
  steps: [["Checking each step", 0], ["Writing a hint", 1]],
};
const LOADING_NOTE = {
  image: "Reading a photo can take a minute on a laptop. The steps shown are estimates.",
  steps: "A hint can take a few seconds. The steps shown are estimates.",
};
const STAGE_SCALE = isMock ? 0.12 : 1;

const state = {
  tab: "photo",
  photo: null, // {file, url, width, height, bytes, originalBytes, warnings}
  busy: false,
  controller: null,
  last: null, // {kind: "image"|"steps", source: "photo"|"typed", payload}
  report: null,
  source: null,
  originalImage: null, // ImageInfo from the first photo report, reused on re-checks
  imageUrl: null,
  lastSteps: null,
  handle: null,
};

/* ------------------------------------------------------------------ results module */

let resultsModule;
async function resultsApi() {
  if (resultsModule !== undefined) return resultsModule;
  try {
    const m = await import("./results.js");
    resultsModule = typeof m.renderReport === "function" ? m : null;
  } catch {
    resultsModule = null;
  }
  return resultsModule;
}

function el(tag, cls, text) {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text !== undefined) n.textContent = text;
  return n;
}

const STATUS_WORD = { given: "Start", ok: "Checks out", error: "First wrong step", unknown: "Not checked" };

/** Minimal result view used only when results.js is unavailable. */
function fallbackRender(container, report) {
  container.replaceChildren();
  const box = el("div", "sc-fallback");
  let verdict = "Result";
  if (report.status === "verified_correct") verdict = "Every step checks out";
  else if (report.status === "error_found" && report.first_error_index != null) verdict = `Step ${report.first_error_index + 1} is the first wrong step`;
  else if (report.error) verdict = report.error.message;
  box.append(el("p", `sc-fallback__verdict is-${report.status}`, verdict));
  if (report.error?.user_action) box.append(el("p", "", report.error.user_action));
  if (report.steps?.length) {
    const ol = el("ol", "sc-fallback__steps");
    for (const s of report.steps) {
      const li = el("li", `is-${s.status}`);
      li.append(el("code", "", s.raw), el("span", "sc-fallback__tag", STATUS_WORD[s.status] || s.status));
      if (s.detail) li.append(el("span", "sc-fallback__detail", s.detail));
      ol.append(li);
    }
    box.append(ol);
  }
  if (report.diagnosis) box.append(el("p", "sc-fallback__diag", report.diagnosis.title));
  if (report.hint) box.append(el("p", "sc-fallback__hint", `Hint: ${report.hint.text}`));
  container.append(box);
  return { destroy() { container.replaceChildren(); } };
}

async function draw(container, report, ctx) {
  const api = await resultsApi();
  if (api) {
    try {
      return api.renderReport(container, report, ctx) || { destroy() { container.replaceChildren(); } };
    } catch {
      // fall through to the plain view so the student still sees the result
    }
  }
  return fallbackRender(container, report);
}

/* ------------------------------------------------------------------ editors */

const typedEditor = createStepEditor($("typed-steps"), {
  kind: "typed",
  onChange: () => setInline(""),
  onSubmit: () => check(),
});
typedEditor.setSteps([]);

const trEditor = createStepEditor($("transcript-steps"), {
  kind: "transcript",
  preview: true,
  onChange: updateButtons,
  onSubmit: () => recheck(),
  placeholderFirst: "The problem",
  placeholderNext: "A step",
});

/* ------------------------------------------------------------------ tabs */

const tabs = [$("tab-photo"), $("tab-type")];
function switchTab(name, { focus = false } = {}) {
  state.tab = name;
  for (const t of tabs) {
    const on = t.id === `tab-${name}`;
    t.setAttribute("aria-selected", String(on));
    t.tabIndex = on ? 0 : -1;
    $(t.getAttribute("aria-controls")).hidden = !on;
    if (on && focus) t.focus();
  }
  setInline("");
}
tabs.forEach((t, i) => {
  t.addEventListener("click", () => switchTab(i === 0 ? "photo" : "type"));
  t.addEventListener("keydown", (e) => {
    if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(e.key)) return;
    e.preventDefault();
    const next = e.key === "Home" ? 0 : e.key === "End" ? 1 : (i + 1) % 2;
    switchTab(next === 0 ? "photo" : "type", { focus: true });
  });
});

/* ------------------------------------------------------------------ photo */

async function setPhoto(file) {
  hideBanner();
  setInline("");
  try {
    const p = await preparePhoto(file);
    if (state.photo?.url) URL.revokeObjectURL(state.photo.url);
    state.photo = p;
    $("preview-img").src = p.url;
    $("preview-img").width = p.width;
    $("preview-img").height = p.height;
    const shrunk = p.originalBytes > p.bytes ? ` (from ${formatBytes(p.originalBytes)})` : "";
    $("preview-meta").textContent = `${p.width} × ${p.height} · ${formatBytes(p.bytes)}${shrunk}`;
    const warn = $("preview-warn");
    warn.replaceChildren(...p.warnings.map((w) => el("li", "", w)));
    warn.hidden = !p.warnings.length;
    $("drop-empty").hidden = true;
    $("preview").hidden = false;
    switchTab("photo");
  } catch (err) {
    if (err instanceof PhotoError) showBanner({ code: "image_unreadable", message: err.message, user_action: err.userAction }, "photo");
    else showBanner({ code: "image_unreadable", message: "Couldn’t open that photo.", user_action: "Try another photo." }, "photo");
  }
}

function removePhoto() {
  if (state.photo?.url) URL.revokeObjectURL(state.photo.url);
  state.photo = null;
  $("preview").hidden = true;
  $("drop-empty").hidden = false;
  $("preview-img").removeAttribute("src");
  $("file-input").focus();
}

setupCapture({
  dropzone: $("dropzone"),
  inputs: [$("file-input"), $("camera-input"), $("replace-input")],
  onFile: setPhoto,
  acceptPaste: () => !document.activeElement?.matches?.("input.step__input"),
});
$("remove-photo").addEventListener("click", removePhoto);

/* ------------------------------------------------------------------ status line, buttons */

function setInline(text) {
  $("inline-msg").textContent = text;
}

function announce(text) {
  const a = $("announce");
  a.textContent = "";
  requestAnimationFrame(() => { a.textContent = text; });
}

function updateButtons() {
  const trShown = !$("transcript").hidden;
  const editing = trShown && trEditor.isDirty();
  $("recheck-btn").hidden = !trShown;
  $("recheck-btn").className = `btn ${editing ? "btn--primary" : "btn--secondary"}`;
  $("check-btn").className = `btn ${editing ? "btn--secondary" : "btn--primary"} sc-check`;
  $("recheck-btn").textContent = editing ? "Re-check my edits" : "Re-check";
}

function setBusy(on) {
  state.busy = on;
  for (const b of [$("check-btn"), $("recheck-btn"), ...document.querySelectorAll("[data-example]")]) b.disabled = on;
  $("app").setAttribute("aria-busy", String(on));
}

/* ------------------------------------------------------------------ loading stages */

let stageTimer = null;
function startStages(kind) {
  const plan = STAGE_PLAN[kind];
  const list = $("stages");
  list.replaceChildren(...plan.map(([t]) => el("li", "sc-stage", t)));
  $("loading").hidden = false;
  $("submit-row").hidden = true;
  $("result-empty").hidden = true;
  $("result-working").hidden = false;
  $("report").classList.add("is-stale");
  $("loading-note").textContent = LOADING_NOTE[kind];
  const t0 = performance.now();
  const tick = () => {
    const s = (performance.now() - t0) / 1000;
    $("elapsed").textContent = String(Math.floor(s));
    let current = 0;
    plan.forEach(([, at], i) => { if (s >= at * STAGE_SCALE) current = i; });
    [...list.children].forEach((li, i) => {
      li.classList.toggle("is-done", i < current);
      li.classList.toggle("is-now", i === current);
      if (i === current) li.setAttribute("aria-current", "step"); else li.removeAttribute("aria-current");
    });
    $("working-text").textContent = `${plan[current][0]}…`;
    if (s > 75) $("loading-note").textContent = "Still working. The first check after Ollama starts is slower while the model loads. You can stop at any time.";
  };
  tick();
  stageTimer = setInterval(tick, 250);
  announce(`${plan[0][0]}.`);
}

function stopStages() {
  clearInterval(stageTimer);
  $("loading").hidden = true;
  $("submit-row").hidden = false;
  $("result-working").hidden = true;
  $("report").classList.remove("is-stale");
  if (!state.report) $("result-empty").hidden = false;
}

/* ------------------------------------------------------------------ banners */

const OLLAMA_STEPS = [
  ["Install Ollama from ollama.com, if it isn’t installed yet.", null],
  ["Start it in a terminal:", "ollama serve"],
  ["Get the reading model once (about 7.6 GB):", "ollama pull gemma4:12b"],
];

const ACTIONS = {
  image_unreadable: ["choose", "type"],
  image_too_small: ["retake", "type"],
  image_too_blurry: ["retake", "type"],
  image_too_dark: ["retake", "type"],
  no_math_found: ["retake", "type"],
  unsupported_problem_type: ["edit", "type"],
  too_few_steps: ["addline"],
  parse_failed: ["edit", "type"],
  model_unavailable: ["ollama", "type", "retry"],
  model_timeout: ["retry", "type"],
  model_bad_output: ["retry", "type"],
  request_invalid: ["edit", "retry"],
  internal_error: ["retry"],
  network: ["retry"],
};

const ACTION_LABEL = {
  choose: "Choose another photo",
  retake: "Retake the photo",
  type: "Type the steps instead",
  edit: "Edit the lines",
  addline: "Add a line",
  retry: "Try again",
  ollama: "How to start Ollama",
};

function ollamaHelp() {
  const box = el("div", "sc-help");
  const ol = el("ol", "sc-help__list");
  for (const [text, cmd] of OLLAMA_STEPS) {
    const li = el("li", "", text);
    if (cmd) li.append(el("code", "sc-code", cmd));
    ol.append(li);
  }
  box.append(ol, el("p", "sc-help__note", "Typed steps work without it: sympy checks them on its own."));
  return box;
}

function runAction(name, source) {
  if (name === "retry") return retry();
  if (name === "choose") return $("file-input").click();
  if (name === "retake") return (coarse() ? $("camera-input") : $("file-input")).click();
  if (name === "type") {
    const lines = !$("transcript").hidden ? trEditor.getSteps() : [];
    if (lines.length) typedEditor.setSteps(lines.map((s) => ({ text: s.text })));
    switchTab("type");
    hideBanner();
    typedEditor.focusLine(0);
    return;
  }
  if (name === "edit") {
    if (source === "photo" && !$("transcript").hidden) return trEditor.focusLine(0);
    switchTab("type");
    return typedEditor.focusLine(0);
  }
  if (name === "addline") {
    if (source === "photo" && !$("transcript").hidden) return trEditor.addLine();
    switchTab("type");
    return typedEditor.addLine();
  }
}

/**
 * Show a calm banner for an AppError-shaped object.
 * @param {{code: string, message: string, user_action?: string}} err
 * @param {"photo"|"typed"} source
 */
function showBanner(err, source = state.tab === "photo" ? "photo" : "typed") {
  const b = $("banner");
  b.replaceChildren();
  b.dataset.code = err.code;
  const kind = err.code === "network" || err.code.startsWith("model_") ? "warn" : err.code === "unsupported_problem_type" ? "info" : "err";
  b.className = `sc-banner sc-banner--${kind}`;
  const glyph = kind === "info"
    ? icon(["M8 2.5a5.5 5.5 0 1 0 0 11 5.5 5.5 0 0 0 0-11z", "M8 7.2v3.6", "M8 5.2v.1"], 20)
    : icon(["M8 2.5l6 11H2z", "M8 6.5v3", "M8 11.6v.1"], 20);
  glyph.classList.add("sc-banner__icon");
  const text = el("div", "sc-banner__text");
  text.append(el("p", "sc-banner__title", err.message || "Something went wrong."));
  if (err.user_action) text.append(el("p", "sc-banner__action", err.user_action));
  const row = el("div", "sc-banner__row");
  let actions = ACTIONS[err.code] || ["retry"];
  if (source === "typed") actions = actions.filter((a) => !["retake", "choose", "type"].includes(a));
  if (!state.last) actions = actions.filter((a) => a !== "retry");
  if (!actions.length) actions = source === "typed" ? ["edit"] : ["choose"];
  let help = null;
  actions.forEach((a, i) => {
    const btn = el("button", i === 0 ? "btn btn--secondary sc-banner__btn" : "sc-textbtn", ACTION_LABEL[a]);
    btn.type = "button";
    if (a === "ollama") {
      help = ollamaHelp();
      help.id = "ollama-help";
      help.hidden = true;
      btn.setAttribute("aria-expanded", "false");
      btn.setAttribute("aria-controls", "ollama-help");
      btn.addEventListener("click", () => {
        const open = help.hidden;
        help.hidden = !open;
        btn.setAttribute("aria-expanded", String(open));
      });
    } else {
      btn.addEventListener("click", () => runAction(a, source));
    }
    row.append(btn);
  });
  text.append(row);
  if (help) text.append(help);
  b.append(glyph, text);
  b.hidden = false;
  $("result-empty").hidden = true;
  $("result").scrollTop = 0;
  if (innerWidth < 1024) b.scrollIntoView({ behavior: reduceMotion() ? "instant" : "smooth", block: "center" });
  b.focus({ preventScroll: true });
}

function hideBanner() {
  $("banner").hidden = true;
  $("banner").replaceChildren();
  if (!state.report && !state.busy) $("result-empty").hidden = false;
}

/* ------------------------------------------------------------------ running a check */

async function run(kind, source, payload, { recheck: isRecheck = false } = {}) {
  if (state.busy) return;
  state.controller?.abort();
  const controller = new AbortController();
  state.controller = controller;
  state.last = { kind, source, payload, recheck: isRecheck };
  hideBanner();
  setInline("");
  setBusy(true);
  startStages(kind);
  try {
    const report = kind === "image"
      ? await analyzeImage(payload.file, { mode: "lines", wantHint: true, signal: controller.signal })
      : await analyzeSteps(payload, { signal: controller.signal });
    stopStages();
    await handleReport(report, { source, sentSteps: kind === "steps" ? payload.steps : null, isRecheck });
  } catch (err) {
    stopStages();
    handleError(err, source);
  } finally {
    setBusy(false);
    if (state.controller === controller) state.controller = null;
  }
}

function retry() {
  const l = state.last;
  if (!l) return;
  state.last = null;
  run(l.kind, l.source, l.payload, { recheck: l.recheck });
}

function check() {
  if (state.busy) return;
  if (state.tab === "photo") {
    if (!state.photo) {
      setInline("Add a photo first, or try one of the three above.");
      $("file-input").focus();
      return;
    }
    state.originalImage = null;
    run("image", "photo", { file: state.photo.file });
    return;
  }
  const steps = typedEditor.getSteps().map((s) => ({ text: s.text }));
  if (steps.length < 2) {
    setInline("Add the problem and at least one step, one per line.");
    typedEditor.focusLine(steps.length);
    return;
  }
  state.originalImage = null;
  run("steps", "typed", { steps, hintLevel: 1, wantHint: true });
}

function recheck(steps) {
  if (state.busy) return;
  const list = steps || trEditor.getSteps();
  if (list.length < 2) {
    setInline("Keep the problem and at least one step.");
    trEditor.focusLine(0);
    return;
  }
  return run("steps", state.source || "photo", { steps: list, hintLevel: 1, wantHint: true }, { recheck: true });
}

function normalizeSteps(steps) {
  return (steps || []).map((s) => (typeof s === "string" ? { text: s } : { text: s.text ?? s.raw ?? "", bbox: s.bbox ?? null, confidence: s.confidence ?? null }))
    .filter((s) => s.text.trim());
}

async function changeHintLevel(level) {
  if (state.busy || !state.lastSteps) return;
  const pane = $("result");
  const box = $("report");
  const paneTop = pane.scrollTop;
  const winTop = window.scrollY;
  box.style.minHeight = `${box.offsetHeight}px`;
  box.setAttribute("aria-busy", "true");
  const controller = new AbortController();
  state.controller = controller;
  setBusy(true);
  try {
    let report = await analyzeSteps({ steps: state.lastSteps, hintLevel: level, wantHint: true }, { signal: controller.signal });
    if (!report.image && state.originalImage) report = { ...report, image: state.originalImage };
    state.report = report;
    state.handle?.destroy?.();
    state.handle = await draw(box, report, contextFor());
    pane.scrollTop = paneTop;
    window.scrollTo({ top: winTop, behavior: "instant" });
    if (report.hint) announce(`Hint ${report.hint.level}: ${report.hint.text}`);
  } catch (err) {
    handleError(err, state.source || "typed");
  } finally {
    box.removeAttribute("aria-busy");
    requestAnimationFrame(() => { box.style.minHeight = ""; });
    setBusy(false);
    if (state.controller === controller) state.controller = null;
  }
}

function contextFor() {
  return {
    imageUrl: state.imageUrl || undefined,
    onRecheck: (steps) => {
      const list = normalizeSteps(steps);
      if (state.source === "photo") trEditor.setSteps(list);
      else typedEditor.setSteps(list);
      return recheck(list);
    },
    onHintLevel: (level) => changeHintLevel(level),
    onStartOver: (reason) => startOver(reason),
    headingLevel: 3,
  };
}

function startOver(reason) {
  if (state.busy) return;
  if (reason === "retake" && state.source === "photo") {
    runAction("retake", "photo");
    return;
  }
  const pane = $("app");
  if (state.source === "photo") {
    removePhoto();
    switchTab("photo");
  } else {
    typedEditor.clear();
    switchTab("type");
    typedEditor.focusLine(0);
  }
  if (innerWidth < 1024) pane.scrollIntoView({ behavior: reduceMotion() ? "instant" : "smooth", block: "start" });
}

function verdictText(report) {
  if (report.status === "verified_correct") return "Every step checks out.";
  if (report.status === "error_found" && report.first_error_index != null) return `Step ${report.first_error_index + 1} is the first wrong step.`;
  return report.error?.message || "Result ready.";
}

async function handleReport(incoming, { source, sentSteps, isRecheck }) {
  let report = incoming;
  state.source = source;
  if (source === "photo") {
    if (!isRecheck && report.image) state.originalImage = report.image;
    if (!report.image && state.originalImage) report = { ...report, image: state.originalImage };
    state.imageUrl = state.originalImage?.data_url || state.photo?.url || null;
  } else {
    state.imageUrl = null;
  }
  state.report = report;
  state.lastSteps = sentSteps || report.steps.map((s) => ({ text: s.raw, bbox: s.bbox ?? null, confidence: s.confidence ?? null }));

  $("result-empty").hidden = true;
  state.handle?.destroy?.();
  state.handle = await draw($("report"), report, contextFor());
  const model = report.models?.map((m) => m.model).filter((v, i, a) => a.indexOf(v) === i).join(", ");
  $("result-meta").textContent = model ? `Read by ${model}` : report.status === "verified_correct" || report.status === "error_found" ? "Checked by sympy" : "";

  const fe = report.first_error_index ?? null;
  const hasSteps = report.steps?.length > 0;
  if (source === "photo" && hasSteps) {
    if (!isRecheck) trEditor.setSteps(report.steps, { firstErrorIndex: fe });
    else trEditor.setSteps(report.steps.map((s, i) => ({ ...s, text: s.raw, low_confidence: s.low_confidence })), { firstErrorIndex: fe });
    $("transcript").hidden = false;
    $("tr-h").textContent = "What I read";
    const low = trEditor.lowCount();
    $("tr-low").hidden = !low;
    $("tr-low").textContent = low === 1 ? "I wasn’t sure about 1 line. It’s marked: check it first." : `I wasn’t sure about ${low} lines. They’re marked: check them first.`;
    $("app").classList.add("has-transcript");
    const body = $("transcript").closest(".sc-pane__body");
    if (body && innerWidth >= 1024) body.scrollTop += $("transcript").getBoundingClientRect().top - body.getBoundingClientRect().top - 16;
  } else if (source === "typed" && hasSteps) {
    typedEditor.setSteps(report.steps.map((s) => ({ text: s.raw })), { firstErrorIndex: fe });
    $("transcript").hidden = true;
    $("app").classList.remove("has-transcript");
  } else {
    $("transcript").hidden = true;
    $("app").classList.remove("has-transcript");
  }
  updateButtons();

  // A domain outcome (unreadable, cannot_verify) is explained by results.js itself, with its own next
  // action (onStartOver / edit), so no second banner here.

  announce(verdictText(report));
  const pane = $("result");
  if (innerWidth < 1024) {
    pane.scrollIntoView({ behavior: reduceMotion() ? "instant" : "smooth", block: "start" });
  } else {
    pane.scrollTop = 0;
  }
  if (!(source === "photo" && trEditor.focusFirstLow())) pane.focus({ preventScroll: true });
}

function handleError(err, source) {
  if (err instanceof ApiError && err.kind === "aborted") {
    setInline("Stopped. Nothing was changed.");
    return;
  }
  if (err instanceof ApiError) {
    showBanner(err.appError, source);
    if (err.appError.code === "model_unavailable" || err.kind === "network") refreshHealth();
    return;
  }
  showBanner({ code: "internal_error", message: "Something went wrong in the page.", user_action: "Try again. If it keeps happening, reload the page." }, source);
}

/* ------------------------------------------------------------------ wiring */

$("check-btn").addEventListener("click", check);
$("recheck-btn").addEventListener("click", () => recheck());
$("cancel-btn").addEventListener("click", () => state.controller?.abort());
$("typed-add").addEventListener("click", () => typedEditor.addLine());
$("tr-add").addEventListener("click", () => trEditor.addLine());
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && state.busy) state.controller?.abort();
});

for (const b of document.querySelectorAll("[data-example]")) {
  b.addEventListener("click", async () => {
    if (state.busy) return;
    const name = b.dataset.example;
    if (name === "photo") {
      try {
        await setPhoto(await fetchPhoto("img/sample-homework.jpg"));
      } catch (err) {
        showBanner({ code: "image_unreadable", message: err.message, user_action: err.userAction || "Use your own photo instead." }, "photo");
        return;
      }
      switchTab("photo");
      check();
      return;
    }
    typedEditor.setSteps(EXAMPLES[name].map((text) => ({ text })));
    switchTab("type");
    check();
  });
}

/* ------------------------------------------------------------------ health badge */

let healthTimer = null;
function healthPanel(kind, data) {
  const p = $("health-panel");
  p.replaceChildren();
  const vision = data?.providers?.vision;
  const text = data?.providers?.text;
  if (kind === "ready") {
    p.append(el("p", "sc-help__title", "The model is running on this computer."));
    const ul = el("ul", "sc-help__facts");
    if (vision?.model) ul.append(el("li", "", `Reading: ${vision.model}`));
    if (text?.model) ul.append(el("li", "", `Hints: ${text.model}`));
    ul.append(el("li", "", "Checking: sympy"));
    p.append(ul);
  } else if (kind === "mock") {
    p.append(el("p", "sc-help__title", "Demo mode: results come from saved samples, not from your input."));
    p.append(el("p", "", "Remove ?mock from the address to check your own work."));
  } else if (kind === "down") {
    p.append(el("p", "sc-help__title", "Photo reading needs Ollama, which isn’t running."), ollamaHelp());
  } else {
    p.append(el("p", "sc-help__title", "The page can’t reach the StepCheck app."));
    p.append(el("p", "", "Start it again from a terminal in the project folder: uv run python -m stepcheck"));
  }
  const again = el("button", "sc-textbtn", "Check again");
  again.type = "button";
  again.addEventListener("click", refreshHealth);
  p.append(again);
}

async function refreshHealth() {
  clearTimeout(healthTimer);
  const btn = $("health");
  let kind = "offline";
  let data = null;
  try {
    data = await health();
    const vOk = data.providers?.vision?.available !== false;
    kind = data.mock ? "mock" : vOk ? "ready" : "down";
  } catch {
    kind = "offline";
  }
  const label = { ready: "Model ready", mock: "Demo mode", down: "Ollama isn’t running", offline: "App not reachable" }[kind];
  btn.dataset.state = kind;
  $("health-text").textContent = label;
  btn.setAttribute("aria-label", `Status: ${label}. Show details`);
  healthPanel(kind, data);
  if (kind === "down" || kind === "offline") healthTimer = setTimeout(refreshHealth, 15000);
}

function setHealthOpen(open, { focusChip = false } = {}) {
  $("health-panel").hidden = !open;
  $("health").setAttribute("aria-expanded", String(open));
  if (!open && focusChip) $("health").focus();
}
$("health").addEventListener("click", () => setHealthOpen($("health-panel").hidden));
// the details float over the panes: Escape or a click elsewhere closes them
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && !$("health-panel").hidden && !state.busy) setHealthOpen(false, { focusChip: $("health-panel").contains(document.activeElement) });
});
document.addEventListener("click", (e) => {
  if (!$("health-panel").hidden && !$("health-panel").contains(e.target) && !$("health").contains(e.target)) setHealthOpen(false);
});

/* ------------------------------------------------------------------ the bundled samples (hero, scope) */

async function drawSample(containerId, url) {
  const box = $(containerId);
  if (!box) return;
  try {
    const res = await fetch(url);
    if (!res.ok) return;
    const report = await res.json();
    await draw(box, report, { imageUrl: report.image?.data_url, headingLevel: 3 });
  } catch {
    // a missing sample leaves the lit frame empty; the live tool is unaffected
  }
}

drawSample("hero-report", "data/sample-report.json");
drawSample("scope-report", "data/sample-cannot-verify.json");
refreshHealth();
updateButtons();
