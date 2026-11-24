// One editable list of steps, one line per step. Used for "Type steps" and for the transcript of a
// photo (where each line keeps its bbox and confidence, so a re-check never needs the vision model).
//
// Keys: Enter splits the line (new step below), Backspace at the start of a line joins it to the one
// above, Up/Down move between lines, Ctrl/Cmd+Enter submits. Pasting several lines makes several steps.

const SVG_NS = "http://www.w3.org/2000/svg";

function icon(paths, size = 16) {
  const svg = document.createElementNS(SVG_NS, "svg");
  svg.setAttribute("viewBox", "0 0 16 16");
  svg.setAttribute("width", String(size));
  svg.setAttribute("height", String(size));
  svg.setAttribute("aria-hidden", "true");
  svg.setAttribute("focusable", "false");
  for (const d of paths) {
    const p = document.createElementNS(SVG_NS, "path");
    p.setAttribute("d", d);
    svg.append(p);
  }
  return svg;
}

const ICON_X = ["M4.5 4.5l7 7M11.5 4.5l-7 7"];
const ICON_FLAG = ["M8 2.5l6 11H2z", "M8 6.5v3", "M8 11.6v.1"];

let katexPromise = null;
/** Load the vendored KaTeX once (classic script, same origin). Resolves to window.katex or null. */
export function loadKatex() {
  if (window.katex) return Promise.resolve(window.katex);
  if (!katexPromise) {
    katexPromise = new Promise((resolve) => {
      if (!document.querySelector('link[data-katex]')) {
        const css = document.createElement("link");
        css.rel = "stylesheet";
        css.href = "vendor/katex/katex.min.css";
        css.dataset.katex = "";
        document.head.append(css);
      }
      const src = new URL("vendor/katex/katex.min.js", document.baseURI).href;
      const existing = [...document.scripts].find((x) => x.src === src);
      const s = existing || document.createElement("script");
      s.addEventListener("load", () => resolve(window.katex || null));
      s.addEventListener("error", () => resolve(null));
      if (!existing) {
        s.src = src;
        document.head.append(s);
      }
    });
  }
  return katexPromise;
}

/** Light LaTeX-ish clean-up so plain ASCII renders sensibly in KaTeX. */
function toTex(text) {
  return text
    .replace(/\*\*/g, "^")
    .replace(/sqrt\(([^()]*)\)/g, "\\sqrt{$1}")
    .replace(/(?<![\\a-zA-Z])\*(?!\*)/g, "\\cdot ")
    .replace(/<=|≤/g, "\\le ")
    .replace(/>=|≥/g, "\\ge ");
}

/** (ui-polish) The reader answers in LaTeX; show the student a line they can edit without knowing it.
 *  Only rewrites that keep the math the same and that the parser reads (SPEC section 2: ASCII and unicode). */
function friendly(text) {
  return text
    .replace(/\\left\s*([([|])/g, "$1")
    .replace(/\\right\s*([)\]|])/g, "$1")
    .replace(/\^\{([A-Za-z0-9])\}/g, "^$1")
    .replace(/(?<![A-Za-z0-9)}\]/^])\\frac\{([A-Za-z0-9.]+)\}\{([A-Za-z0-9.]+)\}(?![A-Za-z0-9({\[\\^])/g, "$1/$2")
    .replace(/\s*\\cdot\s*/g, "*")
    .replace(/\s*\\times\s*/g, "×")
    .replace(/\s*\\div\s*/g, "÷")
    .replace(/\\leq?(?![A-Za-z])/g, "≤")
    .replace(/\\geq?(?![A-Za-z])/g, "≥");
}

/**
 * @param {HTMLElement} root  an empty <ol> (or <div>) to render rows into
 * @param {{kind: "typed"|"transcript", onChange?: () => void, onSubmit?: () => void,
 *          placeholderFirst?: string, placeholderNext?: string, preview?: boolean}} opts
 */
export function createStepEditor(root, opts) {
  const { kind, onChange = () => {}, onSubmit = () => {}, preview = false } = opts;
  const placeholderFirst = opts.placeholderFirst || "The problem, e.g. 2(x+3)=14";
  const placeholderNext = opts.placeholderNext || "Next step";
  /** @type {{text: string, bbox: object|null, confidence: number|null, low: boolean, original: string|null, status: string|null}[]} */
  let rows = [{ text: "", bbox: null, confidence: null, low: false, original: null, status: null }];
  let katex = null;
  let dirty = false;

  if (preview) loadKatex().then((k) => { katex = k; renderPreviews(); });

  function inputs() {
    return [...root.querySelectorAll("input.step__input")];
  }

  function emit() {
    dirty = true;
    onChange();
  }

  function renderPreview(row, el) {
    if (!katex || !el) return;
    const text = row.text.trim();
    el.hidden = !text;
    if (!text) return;
    try {
      katex.render(toTex(text), el, { throwOnError: false, displayMode: false, output: "html", strict: "ignore" });
    } catch {
      el.textContent = text;
    }
  }

  function renderPreviews() {
    if (!katex) return;
    root.querySelectorAll(".step").forEach((li, i) => renderPreview(rows[i], li.querySelector(".step__preview")));
  }

  function render(focusIndex = null, caret = null) {
    root.replaceChildren();
    rows.forEach((row, i) => {
      const li = document.createElement("li");
      li.className = "step";
      if (row.low) li.classList.add("is-low");
      if (row.status === "error") li.classList.add("is-error");
      if (row.original !== null && row.text !== row.original) li.classList.add("is-edited");

      const num = document.createElement("span");
      num.className = "step__num";
      num.textContent = String(i + 1);
      num.setAttribute("aria-hidden", "true");

      const field = document.createElement("div");
      field.className = "step__field";
      const input = document.createElement("input");
      input.type = "text";
      input.className = "step__input";
      input.value = row.text;
      input.spellcheck = false;
      input.autocomplete = "off";
      input.setAttribute("autocapitalize", "off");
      input.setAttribute("autocorrect", "off");
      input.setAttribute("enterkeyhint", "next");
      input.placeholder = i === 0 ? placeholderFirst : placeholderNext;
      const labelBits = [`Line ${i + 1}`];
      if (i === 0) labelBits.push("the problem");
      if (row.low) labelBits.push("please check: I wasn’t sure I read it right");
      if (row.status === "error") labelBits.push("first wrong step");
      input.setAttribute("aria-label", labelBits.join(", "));
      field.append(input);

      if (preview) {
        const pv = document.createElement("div");
        pv.className = "step__preview";
        pv.setAttribute("aria-hidden", "true");
        pv.hidden = true;
        field.append(pv);
        renderPreview(row, pv);
      }

      const tags = document.createElement("span");
      tags.className = "step__tags";
      if (row.low) {
        const t = document.createElement("span");
        t.className = "tag tag--warn";
        t.append(icon(ICON_FLAG, 14), document.createTextNode("Check this line"));
        tags.append(t);
      }
      if (row.status === "error") {
        const t = document.createElement("span");
        t.className = "tag tag--err";
        t.textContent = "First wrong step";
        tags.append(t);
      }
      if (row.original !== null && row.text !== row.original) {
        const t = document.createElement("span");
        t.className = "tag";
        t.textContent = "Edited";
        tags.append(t);
      }
      if (tags.childNodes.length) field.append(tags);

      const del = document.createElement("button");
      del.type = "button";
      del.className = "step__del";
      del.setAttribute("aria-label", `Delete line ${i + 1}`);
      del.append(icon(ICON_X));
      del.disabled = rows.length === 1 && !row.text;

      li.append(num, field, del);
      root.append(li);

      input.addEventListener("input", () => {
        row.text = input.value;
        li.classList.toggle("is-edited", row.original !== null && row.text !== row.original);
        if (preview) renderPreview(row, li.querySelector(".step__preview"));
        del.disabled = rows.length === 1 && !row.text;
        emit();
      });
      input.addEventListener("keydown", (e) => onKey(e, i, input));
      input.addEventListener("paste", (e) => onPaste(e, i, input));
      del.addEventListener("click", () => removeRow(i));
    });
    if (focusIndex !== null) {
      const el = inputs()[Math.max(0, Math.min(focusIndex, rows.length - 1))];
      if (el) {
        el.focus({ preventScroll: false });
        const pos = caret === null ? el.value.length : caret;
        el.setSelectionRange(pos, pos);
      }
    }
  }

  function blank() {
    return { text: "", bbox: null, confidence: null, low: false, original: null, status: null };
  }

  function removeRow(i) {
    if (rows.length === 1) {
      rows[0] = blank();
      render(0);
    } else {
      rows.splice(i, 1);
      render(Math.max(0, i - 1));
    }
    emit();
  }

  function onKey(e, i, input) {
    if (e.isComposing) return;
    if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) {
      e.preventDefault();
      onSubmit();
      return;
    }
    if (e.key === "Enter") {
      e.preventDefault();
      const at = input.selectionStart ?? input.value.length;
      const before = input.value.slice(0, at);
      const after = input.value.slice(input.selectionEnd ?? at);
      rows[i].text = before;
      rows.splice(i + 1, 0, { ...blank(), text: after });
      render(i + 1, 0);
      emit();
      return;
    }
    if (e.key === "Backspace" && input.selectionStart === 0 && input.selectionEnd === 0 && i > 0) {
      e.preventDefault();
      const prev = rows[i - 1];
      const join = prev.text.length;
      prev.text += rows[i].text;
      rows.splice(i, 1);
      render(i - 1, join);
      emit();
      return;
    }
    if (e.key === "ArrowUp" && i > 0) {
      e.preventDefault();
      const at = input.selectionStart ?? 0;
      render(i - 1, Math.min(at, rows[i - 1].text.length));
      return;
    }
    if (e.key === "ArrowDown" && i < rows.length - 1) {
      e.preventDefault();
      const at = input.selectionStart ?? 0;
      render(i + 1, Math.min(at, rows[i + 1].text.length));
    }
  }

  function onPaste(e, i, input) {
    const text = e.clipboardData?.getData("text/plain") || "";
    if (!/\r?\n/.test(text)) return;
    e.preventDefault();
    const lines = text.split(/\r?\n/).map((s) => s.trim()).filter(Boolean);
    if (!lines.length) return;
    const at = input.selectionStart ?? input.value.length;
    const before = input.value.slice(0, at);
    const after = input.value.slice(input.selectionEnd ?? at);
    rows[i].text = before + lines[0];
    const extra = lines.slice(1).map((t) => ({ ...blank(), text: t }));
    if (extra.length) extra[extra.length - 1].text += after;
    else rows[i].text += after;
    rows.splice(i + 1, 0, ...extra);
    render(i + extra.length);
    emit();
  }

  return {
    kind,
    /** Replace all rows. Accepts StepIn-like objects or report StepResults. */
    setSteps(steps, { firstErrorIndex = null } = {}) {
      rows = steps.length
        ? steps.map((s, i) => {
          const raw = s.text ?? s.raw ?? "";
          const text = kind === "transcript" ? friendly(raw) : raw;
          return {
            text,
            bbox: s.bbox ?? null,
            confidence: s.confidence ?? null,
            low: Boolean(s.low_confidence),
            original: kind === "transcript" ? text : null,
            status: firstErrorIndex !== null && i === firstErrorIndex ? "error" : null,
          };
        })
        : [blank()];
      dirty = false;
      render();
    },
    /** Non-empty steps as StepIn objects. Transcript lines keep their bbox; a line the student typed or
     *  edited is sent with confidence 1 (their own reading), an untouched line keeps the model's. */
    getSteps() {
      return rows
        .filter((r) => r.text.trim())
        .map((r) => {
          const edited = kind === "transcript" && (r.original === null || r.text.trim() !== r.original.trim());
          return { text: r.text.trim(), bbox: r.bbox, confidence: edited ? 1 : r.confidence };
        });
    },
    count() {
      return rows.filter((r) => r.text.trim()).length;
    },
    /** True once the student changed anything since the last setSteps(). */
    isDirty() {
      return dirty;
    },
    lowCount() {
      return rows.filter((r) => r.low).length;
    },
    /** Move focus to the first low-confidence line without jumping the page. Returns true if one exists. */
    focusFirstLow() {
      const i = rows.findIndex((r) => r.low);
      if (i < 0) return false;
      const el = inputs()[i];
      el?.focus({ preventScroll: true });
      el?.select();
      return true;
    },
    focusLine(i = 0) {
      const el = inputs()[Math.max(0, Math.min(i, rows.length - 1))];
      el?.focus();
    },
    addLine() {
      rows.push(blank());
      render(rows.length - 1);
      emit();
    },
    clear() {
      rows = [blank()];
      dirty = false;
      render();
    },
  };
}

export { icon };
