// StepCheck results view (owned by frontend-results).
//
// renderReport(container, report, ctx) -> { destroy() }
//   report: the Report JSON from /api/analyze/* (src/stepcheck/schemas.py)
//   ctx.imageUrl          fallback photo URL when report.image is absent
//   ctx.onRecheck(steps, info)   steps: StepIn[] ({text, bbox, confidence}); info: {edited: number[]}
//   ctx.onHintLevel(level)       level: 1..3 (the next hint level asked for)
//   ctx.onStartOver(reason)      optional; reason: "retake" | "new"  (adds a "Retake the photo" /
//                                "Check another problem" action)
//   ctx.headingLevel      optional, 2 (default) or 3: level of the verdict heading
//   ctx.revealCorrection  optional, show the corrected step without the reveal click
//
// Safety: every string from the report goes in through textContent; the only HTML written is
// KaTeX's own output for the step LaTeX.

import { createOverlay, icon, stepKind, prefersReducedMotion } from './overlay.js';

const KATEX_JS = new URL('../vendor/katex/katex.min.js', import.meta.url).href;
const KATEX_CSS = new URL('../vendor/katex/katex.min.css', import.meta.url).href;
const RESULTS_CSS = new URL('../css/results.css', import.meta.url).href;

// ------------------------------------------------------------------ assets

let katexPromise = null;

function ensureStylesheet(href) {
  const has = [...document.querySelectorAll('link[rel="stylesheet"]')].some((l) => l.href === href);
  if (has) return;
  const link = document.createElement('link');
  link.rel = 'stylesheet';
  link.href = href;
  document.head.appendChild(link);
}

/** Load the vendored KaTeX once (no CDN). Resolves to window.katex or null. */
export function loadKatex() {
  if (window.katex) return Promise.resolve(window.katex);
  if (!katexPromise) {
    katexPromise = new Promise((resolve) => {
      const existing = [...document.scripts].find((s) => s.src === KATEX_JS);
      const script = existing || document.createElement('script');
      script.addEventListener('load', () => resolve(window.katex || null));
      script.addEventListener('error', () => resolve(null));
      if (!existing) {
        script.src = KATEX_JS;
        script.async = true;
        document.head.appendChild(script);
      }
    });
  }
  return katexPromise;
}

// ------------------------------------------------------------------ small helpers

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text != null && text !== '') node.textContent = text;
  return node;
}

let uid = 0;
const nextId = (p) => `${p}-${++uid}`;

const stepNo = (index) => index + 1;

const STATUS_LABEL = {
  given: 'Starting line',
  ok: 'Follows',
  error: 'Goes wrong here',
  unknown: 'Couldn’t check',
};
const STATUS_GLYPH = { given: 'dot', ok: 'check', error: 'alert', unknown: 'question' };

// A photo step the checker would not accuse because it may be a misreading (method "possible_misread"):
// it is unchecked, never wrong, and the student is asked to check the reading, not the math.
const isMisread = (step) => Boolean(step) && step.status === 'unknown' && step.method === 'possible_misread';
const statusLabel = (step) => (isMisread(step) ? 'Check my reading' : STATUS_LABEL[stepKind(step)]);

// Plain words for the report's notes (report.warnings). The server's messages are kept for codes not listed
// here, minus a leading "Step N" (the note's own step button says it) and any trailing "(machine_code)".
// A code is never shown as it is.
const NOTE_TEXT = {
  possible_misread: 'I couldn’t read this line reliably, so I haven’t marked it wrong. Check what I read, fix it if needed, then re-check.',
  low_confidence_step: 'I wasn’t sure I read this line correctly. Check it and fix it if needed.',
  error_may_be_misread: 'This line is marked wrong, but I may have misread it. Check what I read before you change the math.',
  approximate_step: 'This line uses ≈, so I didn’t check it and can’t mark the page correct. If the value is exact, write it with =.',
  line_transcription_failed: 'The model couldn’t read this line. Type it in, then re-check.',
  out_of_scope_page: 'I didn’t check any line on this page, so nothing here is marked right or wrong.',
};

function noteText(w, withStep) {
  if (NOTE_TEXT[w.code] && (withStep || !Number.isInteger(w.step_index))) return NOTE_TEXT[w.code];
  let text = String(w.message || '').trim();
  if (withStep) {
    text = text.replace(/^step\s+\d+\s*:?\s*/i, '');
    if (text) text = text[0].toUpperCase() + text.slice(1);
  }
  text = w.code === 'hint_fallback_template'
    ? text.replace(/\s*\([^()]*\)(?=\.?$)/, '')        // "... because the AI model took too long (timeout)."
    : text.replace(/\s*\([a-z]+(?:[_:][a-z]+)+\)(?=\.?$)/, '');
  // a bare slug, or a "Label: slug." line, is machine text: say it plainly instead
  if (!text || /^[a-z0-9_]+\.?$/.test(text) || /^[\w -]+:\s*[a-z0-9_]+\.?$/.test(text)) {
    return withStep ? 'Check this line, then re-check.' : 'Some of this result needs a second look.';
  }
  return text;
}

const RELATION_LABEL = {
  equivalent: 'Equivalent',
  gains_solutions: 'Gains solutions',
  loses_solutions: 'Loses solutions',
  different: 'Not equivalent',
};
const RELATION_TITLE = {
  equivalent: 'Same solutions (or same value) as the line before.',
  gains_solutions: 'This line allows answers the line before did not.',
  loses_solutions: 'This line lost an answer the line before had.',
  different: 'This line does not mean the same thing as the line before.',
};

const STAGE_LABEL = {
  preprocess: 'Preparing the photo',
  segment: 'Finding the lines',
  transcribe: 'Reading the lines',
  verify: 'Checking the steps',
  diagnose: 'Naming the mistake',
  hint: 'Writing the hint',
};
const ROLE_LABEL = { vision: 'Reading the handwriting', text: 'Writing the hint' };

function formatMs(ms) {
  const n = Number(ms) || 0;
  if (n < 1000) return `${Math.round(n)} ms`;
  return `${(n / 1000).toFixed(1)} s`;
}

function confidenceWord(c) {
  const v = Number(c);
  if (!(v >= 0)) return 'medium';
  if (v >= 0.75) return 'high';
  if (v >= 0.5) return 'medium';
  return 'low';
}

// ------------------------------------------------------------------ LaTeX handling

/** Split LaTeX into tokens: control words, escaped chars, single chars. */
function tokenize(src) {
  return src.match(/\\[a-zA-Z]+|\\.|[\s\S]/g) || [];
}

function balanced(tokens) {
  let depth = 0;
  for (const t of tokens) {
    if (t === '{') depth += 1;
    else if (t === '}') { depth -= 1; if (depth < 0) return false; }
  }
  return depth === 0;
}

const isDigit = (t) => /^[0-9.]$/.test(t || '');

/**
 * Find the part where two LaTeX lines differ (common prefix/suffix by token).
 * Returns {pre, a, b, post} as token arrays, or null when a safe, useful highlight is not possible.
 */
export function latexDiff(aSrc, bSrc) {
  const a = tokenize(aSrc || '');
  const b = tokenize(bSrc || '');
  if (!a.length || !b.length || aSrc === bSrc) return null;
  let p = 0;
  while (p < a.length && p < b.length && a[p] === b[p]) p += 1;
  let s = 0;
  while (s < a.length - p && s < b.length - p && a[a.length - 1 - s] === b[b.length - 1 - s]) s += 1;
  // Never split a number: widen to whole digit runs.
  while (p > 0 && isDigit(a[p - 1]) && (isDigit(a[p]) || isDigit(b[p]))) p -= 1;
  while (s > 0 && isDigit(a[a.length - s]) && (isDigit(a[a.length - s - 1]) || isDigit(b[b.length - s - 1]))) s -= 1;
  const pre = a.slice(0, p);
  const midA = a.slice(p, a.length - s);
  const midB = b.slice(p, b.length - s);
  const post = a.slice(a.length - s);
  const last = pre[pre.length - 1] || '';
  if (/^\\[a-zA-Z]+$/.test(last) || last === '^' || last === '_') return null;
  for (const mid of [midA, midB]) {
    if (!balanced(mid)) return null;
    if (mid[0] === '^' || mid[0] === '_') return null;
    if (mid.length && /^\\[a-zA-Z]+$/.test(mid[mid.length - 1]) && post[0] === '{') return null;
  }
  // A highlight over most of the line says nothing.
  if (midA.length > 0.7 * a.length && midB.length > 0.7 * b.length) return null;
  return { pre, a: midA, b: midB, post };
}

function withHighlight(pre, mid, post) {
  if (!mid.length) return null;
  return `${pre.join('')}\\htmlClass{scr-diff}{${mid.join('')}}${post.join('')}`;
}

const RELATIONS = ['\\leq', '\\geq', '\\le', '\\ge', '\\neq', '\\ne', '\\lt', '\\gt', '=', '<', '>'];

/** Split "lhs = rhs" at its single top-level relation; null when there is not exactly one. */
export function splitRelation(src) {
  const tokens = tokenize(src || '');
  let depth = 0;
  let at = -1;
  for (let i = 0; i < tokens.length; i += 1) {
    const t = tokens[i];
    if (t === '{' || t === '\\left') depth += 1;
    else if (t === '}' || t === '\\right') depth -= 1;
    else if (depth === 0 && RELATIONS.includes(t)) {
      if (at !== -1) return null;
      at = i;
    }
  }
  if (at <= 0 || at >= tokens.length - 1) return null;
  return { lhs: tokens.slice(0, at).join(''), rel: tokens[at], rhs: tokens.slice(at + 1).join('') };
}

// ------------------------------------------------------------------ main

export function renderReport(container, report, ctx = {}) {
  if (!container) throw new Error('renderReport: container is required');
  ensureStylesheet(KATEX_CSS);
  ensureStylesheet(RESULTS_CSS);

  const r = report || {};
  const steps = Array.isArray(r.steps) ? r.steps : [];
  const status = r.status || 'cannot_verify';
  const firstError = Number.isInteger(r.first_error_index) ? r.first_error_index : null;
  const errStep = firstError != null ? steps.find((s) => s.index === firstError) || null : null;
  const H = Math.min(5, Math.max(2, Number(ctx.headingLevel) || 2));
  const imageUrl = (r.image && r.image.data_url) || ctx.imageUrl || '';
  const canEdit = typeof ctx.onRecheck === 'function' && steps.length > 0;
  const canHint = typeof ctx.onHintLevel === 'function';
  const canStartOver = typeof ctx.onStartOver === 'function';

  let destroyed = false;
  let selected = null;
  let revealed = Boolean(ctx.revealCorrection) || (r.hint && r.hint.level >= 3);
  const timers = new Set();
  const mathSlots = [];
  const rows = new Map();
  let overlay = null;
  let katex = window.katex || null;

  const root = el('div', 'scr');
  root.dataset.status = status;
  const usesKit = getComputedStyle(document.documentElement).getPropertyValue('--s-5').trim() !== '';
  root.classList.add(usesKit ? 'scr--kit' : 'scr--standalone');

  // ---------------------------------------------------------------- math rendering

  function paintMath(slot) {
    const { node, latex, raw, highlighted } = slot;
    node.textContent = '';
    node.classList.remove('is-raw', 'is-pending');
    const src = (latex || '').trim();
    if (!src) {
      node.textContent = raw || '';
      node.classList.add('is-raw');
      return;
    }
    if (!katex) {
      node.textContent = src;
      node.classList.add('is-pending');
      return;
    }
    const opts = {
      throwOnError: true,
      displayMode: false,
      output: 'htmlAndMathml',
      strict: 'ignore',
      trust: (t) => t.command === '\\htmlClass' && t.class === 'scr-diff',
    };
    for (const candidate of [highlighted, src]) {
      if (!candidate) continue;
      try {
        katex.render(candidate, node, opts);
        return;
      } catch (_) {
        node.textContent = '';
      }
    }
    node.textContent = raw || src;
    node.classList.add('is-raw');
  }

  /** A span that shows LaTeX with KaTeX, or the raw text in monospace when it cannot. */
  function math(latex, raw, { className = '', highlighted = null, inline = false } = {}) {
    const node = el('span', `scr-math ${inline ? 'scr-math--inline ' : ''}${className}`.trim());
    const slot = { node, latex, raw, highlighted };
    mathSlots.push(slot);
    paintMath(slot);
    return node;
  }

  /** Prose that may hold inline math as $...$ or \(...\): text via textContent, math via KaTeX. */
  function richText(tag, className, text) {
    const node = el(tag, className);
    const src = String(text || '');
    const re = /\$([^$\n]+?)\$|\\\(([\s\S]+?)\\\)/g;
    let last = 0;
    let m;
    while ((m = re.exec(src))) {
      if (m.index > last) node.appendChild(document.createTextNode(src.slice(last, m.index)));
      const tex = (m[1] ?? m[2] ?? '').trim();
      node.appendChild(math(tex, tex, { inline: true }));
      last = re.lastIndex;
    }
    if (last < src.length) node.appendChild(document.createTextNode(src.slice(last)));
    return node;
  }

  if (!katex) {
    loadKatex().then((k) => {
      if (destroyed || !k) return;
      katex = k;
      mathSlots.forEach(paintMath);
    });
  }

  // ---------------------------------------------------------------- verdict

  const verdict = el('section', 'scr-verdict');
  const verdictId = nextId('scr-verdict');
  verdict.setAttribute('aria-labelledby', verdictId);
  const kindIcon = {
    verified_correct: ['ok', 'check'],
    error_found: ['error', 'alert'],
    cannot_verify: ['neutral', 'question'],
    unreadable: ['warn', 'camera'],
  }[status] || ['neutral', 'question'];
  const disc = el('span', `scr-disc scr-disc--${kindIcon[0]}`);
  disc.appendChild(icon(kindIcon[1]));
  verdict.appendChild(disc);

  const verdictText = el('div', 'scr-verdict__text');
  const live = el('div', 'scr-verdict__live');
  live.setAttribute('role', 'status');
  live.setAttribute('aria-live', 'polite');
  verdictText.appendChild(live);
  verdict.appendChild(verdictText);

  const checked = steps.filter((s) => s.status === 'ok' || s.status === 'error').length;
  const unknownCount = steps.filter((s) => s.status === 'unknown').length;
  const pairs = Math.max(0, steps.length - 1);
  const misreadSteps = steps.filter(isMisread);

  let headline = '';
  const lines = [];
  if (status === 'verified_correct') {
    headline = 'No mistakes found in the steps I could check';
    lines.push('Each line follows from the one before it. That doesn’t prove your final answer solves the question, so read your last line against it.');
    if (unknownCount) lines.push(`I couldn’t check ${unknownCount === 1 ? 'one line' : `${unknownCount} lines`}; ${unknownCount === 1 ? 'it’s' : 'they’re'} marked below.`);
  } else if (status === 'error_found') {
    headline = firstError != null ? `Step ${stepNo(firstError)} is where it goes wrong` : 'One of the steps goes wrong';
    const earlierUnknown = steps.some((s) => firstError != null && s.index < firstError && s.status === 'unknown');
    lines.push(earlierUnknown
      ? 'The lines before it that I could check are fine. Try the hint before you look at the fix.'
      : 'Everything before it checks out. Try the hint before you look at the fix.');
  } else if (status === 'unreadable') {
    headline = 'I couldn’t read this photo';
    lines.push((r.error && r.error.message) || 'The handwriting wasn’t clear enough to read.');
  } else if (misreadSteps.length) {
    // not a verdict: the math may be fine, the reading may not be
    headline = misreadSteps.length === 1
      ? `I may have misread step ${stepNo(misreadSteps[0].index)}`
      : 'I may have misread some lines';
    lines.push((r.error && r.error.message) || 'A line doesn’t seem to follow from the one above, but I may have read it wrong, so I haven’t marked it as a mistake.');
  } else {
    headline = 'I couldn’t check this one';
    lines.push((r.error && r.error.message) || 'These steps are outside what I can check.');
  }
  const action = r.error && r.error.user_action && (status === 'unreadable' || status === 'cannot_verify')
    ? r.error.user_action : '';

  const hTag = `h${H}`;
  const hEl = el(hTag, 'scr-verdict__title');
  hEl.id = verdictId;
  hEl.tabIndex = -1;
  const subEls = lines.map((t) => el('p', 'scr-verdict__sub', t));
  const actionEl = action ? el('p', 'scr-verdict__action', action) : null;
  if (status === 'verified_correct' && pairs > 0) {
    const meta = el('p', 'scr-verdict__meta', `Checked ${checked} of ${pairs} ${pairs === 1 ? 'step' : 'steps'}`);
    verdictText.insertBefore(meta, live);
  }
  // Fill the live region after it is in the document, so screen readers announce the verdict.
  const fillLive = () => {
    if (destroyed) return;
    hEl.textContent = headline;
    live.append(hEl, ...subEls);
    if (actionEl) live.appendChild(actionEl);
  };

  const actions = el('div', 'btn-row scr-verdict__actions');
  verdictText.appendChild(actions);

  // ---------------------------------------------------------------- layout

  const layout = el('div', 'scr-layout');
  const hasImage = Boolean(imageUrl);
  const isError = status === 'error_found';
  root.classList.add(hasImage ? 'scr--image' : 'scr--no-image');
  if (isError) root.classList.add('scr--feedback');
  if (!steps.length) root.classList.add('scr--no-steps');

  // Photo
  let photoArea = null;
  if (hasImage) {
    photoArea = el('section', 'scr-area scr-area--photo');
    photoArea.setAttribute('aria-label', 'Your photo');
    overlay = createOverlay({
      imageUrl,
      aspect: r.image && r.image.width && r.image.height ? r.image.width / r.image.height : 0,
      steps: status === 'unreadable' ? [] : steps,
      firstErrorIndex: firstError,
      describe: describeStep,
      onHover: (i) => setHot(i),
      onSelect: (i) => select(i, { from: 'photo' }),
      onImageError: () => {
        if (photoArea) photoArea.hidden = true;
        root.classList.replace('scr--image', 'scr--no-image');
      },
    });
    photoArea.appendChild(overlay.el);
  }

  // Feedback: comparison + diagnosis, then hint
  let compareCard = null;
  let hintCard = null;
  let hintTitle = null;
  if (isError) {
    compareCard = buildDiagnosis();
    hintCard = buildHint();
  }

  // Steps
  let stepsCard = null;
  if (steps.length) stepsCard = buildSteps();

  // Extras: warnings, how it was checked, copy
  const extras = buildExtras();

  // DOM order is the phone's reading order; the wide grid places the areas.
  if (photoArea) layout.appendChild(photoArea);
  if (compareCard || hintCard) {
    const feedback = el('div', 'scr-area scr-area--feedback');
    if (compareCard) feedback.appendChild(compareCard);
    if (hintCard) feedback.appendChild(hintCard);
    layout.appendChild(feedback);
  }
  if (stepsCard) layout.appendChild(stepsCard);
  if (extras) layout.appendChild(extras);

  root.append(verdict, layout);

  // Verdict actions (one filled button per view)
  buildVerdictActions();

  container.textContent = '';
  container.appendChild(root);
  const raf = requestAnimationFrame(fillLive);

  if (firstError != null) select(firstError, { quiet: true });

  // ---------------------------------------------------------------- builders

  function describeStep(step) {
    const parts = [`Step ${stepNo(step.index)}`, statusLabel(step)];
    if (step.low_confidence) parts.push('I may have misread this line');
    parts.push(step.raw || step.latex || '');
    return parts.filter(Boolean).join('. ');
  }

  function buildVerdictActions() {
    const add = (label, kind, fn) => {
      const b = el('button', `btn btn--${kind}`, label);
      b.type = 'button';
      b.addEventListener('click', fn);
      actions.appendChild(b);
      return b;
    };
    if (status === 'error_found') {
      if (hintCard) add('Read the hint', 'primary', () => focusCard(hintCard, hintTitle));
      if (overlay && overlay.hasBoxes && overlay.has(firstError)) {
        add(`Show step ${stepNo(firstError)} on the photo`, hintCard ? 'secondary' : 'primary', () => {
          select(firstError, { pulse: true });
          overlay.reveal(firstError);
        });
      }
    } else if (status === 'verified_correct') {
      if (canStartOver) add('Check another problem', 'primary', () => ctx.onStartOver('new'));
    } else if (status === 'cannot_verify') {
      if (canEdit) {
        add('Edit my steps', 'primary', () => {
          const target = steps.find((s) => !s.parse_ok || s.status === 'unknown') || steps[0];
          openEditor(target.index);
        });
      }
      if (canStartOver) add('Start again', canEdit ? 'secondary' : 'primary', () => ctx.onStartOver('new'));
    } else if (status === 'unreadable') {
      if (canStartOver) add(hasImage ? 'Retake the photo' : 'Try again', 'primary', () => ctx.onStartOver('retake'));
    }
    if (!actions.childElementCount) actions.remove();
  }

  function focusCard(card, heading) {
    if (!card) return;
    card.scrollIntoView({ block: 'nearest', behavior: prefersReducedMotion() ? 'auto' : 'smooth' });
    (heading || card).focus({ preventScroll: true });
  }

  function previousGoodStep() {
    if (firstError == null) return null;
    const earlier = steps.filter((s) => s.index < firstError && s.parse_ok !== false && s.status !== 'error');
    return earlier.length ? earlier[earlier.length - 1] : null;
  }

  function buildDiagnosis() {
    const d = r.diagnosis || null;
    const card = el('section', 'card m-nolift scr-card scr-diagnosis');
    const titleId = nextId('scr-diag');
    card.setAttribute('aria-labelledby', titleId);

    const head = el('div', 'scr-card__head');
    head.appendChild(el('p', 'scr-label', 'What went wrong'));
    if (d) {
      const word = confidenceWord(d.confidence);
      const sure = el('p', `scr-sure scr-sure--${word}`);
      sure.appendChild(el('span', 'scr-sure__text', `How sure I am: ${word}`));
      const meter = el('span', 'scr-sure__meter');
      meter.setAttribute('aria-hidden', 'true');
      const filled = { low: 1, medium: 2, high: 3 }[word];
      for (let i = 0; i < 3; i += 1) meter.appendChild(el('span', i < filled ? 'is-on' : ''));
      sure.appendChild(meter);
      head.appendChild(sure);
    }
    card.appendChild(head);

    const title = richText(`h${H + 1}`, 'scr-card__title', (d && d.title) || `Step ${stepNo(firstError)} doesn’t follow from the line before`);
    title.id = titleId;
    card.appendChild(title);
    const explanation = (d && d.explanation) || (errStep && errStep.detail) || '';
    if (explanation) card.appendChild(richText('p', 'scr-card__text', explanation));

    // The ledger: previous line -> your line -> what it should be, aligned on the relation sign.
    const prev = previousGoodStep();
    const yours = errStep;
    const fixLatex = d && d.corrected_step_latex ? d.corrected_step_latex : null;
    const yoursLatex = yours ? (yours.latex || yours.raw || '') : '';
    const diff = fixLatex && yoursLatex ? latexDiff(yoursLatex, fixLatex) : null;

    const ledger = el('div', 'scr-ledger');
    ledger.setAttribute('role', 'group');
    ledger.setAttribute('aria-label', `Your step ${stepNo(firstError)} compared with what it should be`);
    const splits = [prev, yours].map((s) => (s ? splitRelation(s.latex || '') : null));
    const fixSplit = fixLatex ? splitRelation(fixLatex) : null;
    const align = splits.every((x, i) => x || ![prev, yours][i]) && (!fixLatex || fixSplit);
    if (align) ledger.classList.add('is-aligned');

    function ledgerRow(kind, label, glyph, latex, raw, highlighted) {
      const row = el('div', `scr-ledger__row scr-ledger__row--${kind}`);
      const lab = el('div', 'scr-ledger__label');
      const mark = el('span', `scr-ledger__mark scr-ledger__mark--${kind}`);
      mark.appendChild(icon(glyph));
      lab.append(mark, el('span', 'scr-ledger__name', label));
      row.appendChild(lab);
      const split = align ? splitRelation(latex || '') : null;
      if (split) {
        const hl = highlighted ? splitHighlighted(highlighted, split) : null;
        row.appendChild(math(split.lhs, raw, { className: 'scr-ledger__lhs', highlighted: hl && hl.lhs }));
        row.appendChild(math(`${split.rel}${split.rhs}`, '', { className: 'scr-ledger__rhs', highlighted: hl && hl.rhs }));
      } else {
        row.appendChild(math(latex, raw, { className: 'scr-ledger__whole', highlighted }));
      }
      return row;
    }

    if (prev) ledger.appendChild(ledgerRow('prev', `Step ${stepNo(prev.index)}`, 'dot', prev.latex, prev.raw));
    if (yours) {
      const hl = diff ? withHighlight(diff.pre, diff.a, diff.post) : null;
      ledger.appendChild(ledgerRow('yours', `Your step ${stepNo(yours.index)}`, 'alert', yours.latex, yours.raw, hl));
    }

    const fixRow = el('div', 'scr-ledger__slot');
    ledger.appendChild(fixRow);
    function paintFix() {
      fixRow.textContent = '';
      if (!fixLatex) {
        const row = el('div', 'scr-ledger__row scr-ledger__row--fix scr-ledger__row--empty');
        const lab = el('div', 'scr-ledger__label');
        const mark = el('span', 'scr-ledger__mark scr-ledger__mark--fix');
        mark.appendChild(icon('check'));
        lab.append(mark, el('span', 'scr-ledger__name', 'Should be'));
        row.append(lab, el('p', 'scr-ledger__note', 'I can’t work out the exact line for this one. The hint can still help.'));
        fixRow.appendChild(row);
        return;
      }
      if (revealed) {
        const hl = diff ? withHighlight(diff.pre, diff.b, diff.post) : null;
        fixRow.appendChild(ledgerRow('fix', `Step ${stepNo(firstError)} should be`, 'check', fixLatex, fixLatex, hl));
        return;
      }
      const row = el('div', 'scr-ledger__row scr-ledger__row--fix scr-ledger__row--hidden');
      const lab = el('div', 'scr-ledger__label');
      const mark = el('span', 'scr-ledger__mark scr-ledger__mark--fix');
      mark.appendChild(icon('check'));
      lab.append(mark, el('span', 'scr-ledger__name', `Step ${stepNo(firstError)} should be`));
      const veil = el('div', 'scr-ledger__veil');
      const btn = el('button', 'btn btn--secondary btn--sm', 'Show the corrected step');
      btn.type = 'button';
      btn.addEventListener('click', () => {
        revealed = true;
        paintFix();
        const shown = fixRow.querySelector('.scr-ledger__row');
        if (shown) { shown.tabIndex = -1; shown.focus({ preventScroll: true }); }
      });
      veil.appendChild(btn);
      const lvl = r.hint ? r.hint.level : 0;
      if (lvl < 3) veil.appendChild(el('span', 'scr-ledger__nudge', 'Try the earlier hints first.'));
      row.append(lab, veil);
      fixRow.appendChild(row);
    }
    paintFix();
    card.appendChild(ledger);
    return card;
  }

  function splitHighlighted(highlighted, split) {
    // Highlight inside one side only; recompute by locating the relation in the highlighted text.
    const s = splitRelation(highlighted);
    if (!s || s.rel !== split.rel) return null;
    return { lhs: s.lhs, rhs: `${s.rel}${s.rhs}` };
  }

  function buildHint() {
    const hint = r.hint || null;
    const card = el('section', 'card m-nolift scr-card scr-hint');
    const titleId = nextId('scr-hint');
    card.setAttribute('aria-labelledby', titleId);
    const level = hint ? Math.min(3, Math.max(1, Number(hint.level) || 1)) : 0;

    const head = el('div', 'scr-card__head');
    hintTitle = el(`h${H + 1}`, 'scr-card__title scr-hint__title', 'Hint');
    hintTitle.id = titleId;
    hintTitle.tabIndex = -1;
    head.appendChild(hintTitle);
    if (hint) {
      const dots = el('p', 'scr-dots');
      const sr = el('span', 'scr-sr', `Hint ${level} of 3`);
      const vis = el('span', 'scr-dots__row');
      vis.setAttribute('aria-hidden', 'true');
      for (let i = 1; i <= 3; i += 1) vis.appendChild(el('span', i <= level ? 'is-on' : ''));
      const txt = el('span', 'scr-dots__text', `${level} of 3`);
      txt.setAttribute('aria-hidden', 'true');
      dots.append(sr, vis, txt);
      head.appendChild(dots);
    }
    card.appendChild(head);

    if (hint) {
      card.appendChild(richText('p', 'scr-hint__text', hint.text));
      card.appendChild(el('p', 'scr-hint__source', hint.source === 'llm' ? 'Written by the local model' : 'Built-in hint'));
    } else {
      card.appendChild(el('p', 'scr-hint__text', 'No hint came back for this one.'));
    }

    if (canHint) {
      const row = el('div', 'scr-hint__actions');
      const next = hint ? level + 1 : 1;
      const label = !hint ? 'Get a hint' : next >= 3 ? 'Show me the corrected step' : 'Another hint';
      const btn = el('button', 'btn btn--secondary', level >= 3 ? 'That’s every hint' : label);
      btn.type = 'button';
      if (level >= 3) btn.disabled = true;
      btn.addEventListener('click', async () => {
        if (btn.disabled) return;
        btn.disabled = true;
        btn.setAttribute('aria-busy', 'true');
        const before = btn.textContent;
        btn.textContent = 'Getting the hint…';
        try {
          await ctx.onHintLevel(Math.min(3, next));
        } catch (_) { /* restored below; the caller shows its own error */ }
        // Normally the caller re-renders with the new hint; if it did not, give the button back.
        if (!destroyed && btn.isConnected) {
          btn.textContent = before;
          btn.disabled = false;
          btn.removeAttribute('aria-busy');
        }
      });
      row.appendChild(btn);
      card.appendChild(row);
    }
    return card;
  }

  function buildSteps() {
    const card = el('section', 'card m-nolift scr-card scr-steps');
    const titleId = nextId('scr-steps');
    card.setAttribute('aria-labelledby', titleId);
    const head = el('div', 'scr-card__head');
    const title = el(`h${H + 1}`, 'scr-card__title', 'Your steps');
    title.id = titleId;
    head.appendChild(title);
    if (steps.length > 1) head.appendChild(el('p', 'scr-label', `${steps.length} lines`));
    card.appendChild(head);

    const list = el('ol', 'scr-steps__list');
    list.setAttribute('aria-label', 'Steps, top to bottom. Use the arrow keys to move between them.');
    for (const step of steps) {
      if (firstError != null && step.index === firstError + 1 && steps.length > firstError + 1) {
        const sep = el('li', 'scr-steps__after');
        sep.setAttribute('role', 'separator');
        const msg = `Lines after step ${stepNo(firstError)} are checked against your own working, so they can look fine and still carry the mistake.`;
        sep.setAttribute('aria-label', msg);
        sep.textContent = msg;
        list.appendChild(sep);
      }
      list.appendChild(buildRow(step));
    }
    list.addEventListener('keydown', onListKey);
    card.appendChild(list);
    // Roving tab stop: the first error, else the first row.
    const start = rows.get(firstError) || rows.values().next().value;
    if (start) start.li.tabIndex = 0;
    return card;
  }

  function buildRow(step) {
    const kind = stepKind(step);
    const li = el('li', `scr-step scr-step--${kind}`);
    li.dataset.index = String(step.index);
    li.tabIndex = -1;
    if (firstError != null && step.index > firstError) li.classList.add('is-after');
    if (step.low_confidence) li.classList.add('is-low');

    const num = el('span', 'scr-step__num', String(stepNo(step.index)));
    num.setAttribute('aria-hidden', 'true');
    const body = el('div', 'scr-step__body');
    const sr = el('span', 'scr-sr', `Step ${stepNo(step.index)}: `);
    body.appendChild(sr);

    const line = el('div', 'scr-step__line');
    line.appendChild(math(step.latex, step.raw, { className: 'scr-step__math' }));
    const chip = el('span', `scr-chip scr-chip--${kind}${isMisread(step) ? ' scr-chip--misread' : ''}`);
    chip.appendChild(icon(STATUS_GLYPH[kind]));
    chip.appendChild(el('span', '', statusLabel(step)));
    line.appendChild(chip);
    body.appendChild(line);

    if (step.detail) body.appendChild(richText('p', 'scr-step__detail', step.detail));

    const meta = el('div', 'scr-step__meta');
    // "Equivalent" on a row already marked "Follows" repeats itself; show the relation when it adds news.
    const relationNews = step.relation && step.relation !== 'equivalent' || (step.relation === 'equivalent' && step.status !== 'ok');
    // A line held back as a possible misreading gets no relation tag: "Not equivalent" there would read as the verdict
    // the checker chose not to give.
    if (relationNews && RELATION_LABEL[step.relation] && step.status !== 'given' && !isMisread(step)) {
      const tag = el('span', `scr-rel scr-rel--${step.relation}`, RELATION_LABEL[step.relation]);
      tag.title = RELATION_TITLE[step.relation];
      meta.appendChild(tag);
    }
    if (step.low_confidence) {
      const low = el('span', 'scr-low');
      low.appendChild(icon('question'));
      low.appendChild(el('span', '', 'I may have misread this line'));
      meta.appendChild(low);
    }
    let editBtn = null;
    if (canEdit) {
      editBtn = el('button', step.low_confidence ? 'btn btn--secondary btn--sm scr-step__edit' : 'scr-iconbtn scr-step__edit');
      editBtn.type = 'button';
      if (step.low_confidence) {
        editBtn.textContent = 'Fix this line';
      } else {
        editBtn.appendChild(icon('pencil'));
        editBtn.setAttribute('aria-label', `Edit step ${stepNo(step.index)}`);
        editBtn.title = 'Edit this line';
      }
      editBtn.addEventListener('click', (ev) => { ev.stopPropagation(); openEditor(step.index); });
      if (step.low_confidence) meta.appendChild(editBtn);
      else line.appendChild(editBtn);
    }
    if (meta.childElementCount) body.appendChild(meta);

    const editorSlot = el('div', 'scr-step__editor');
    editorSlot.hidden = true;
    body.appendChild(editorSlot);

    li.append(num, body);
    li.addEventListener('pointerenter', () => setHot(step.index));
    li.addEventListener('pointerleave', () => setHot(null));
    li.addEventListener('focus', (ev) => { if (ev.target === li) setHot(step.index); });
    li.addEventListener('blur', (ev) => { if (ev.target === li) setHot(null); });
    li.addEventListener('click', (ev) => {
      if (ev.target.closest('button, input, textarea, a, .scr-step__editor')) return;
      select(step.index, { from: 'list' });
    });
    rows.set(step.index, { li, step, editorSlot, editBtn, input: null });
    return li;
  }

  function onListKey(ev) {
    const li = ev.target;
    if (!li.classList || !li.classList.contains('scr-step')) return;
    const order = [...rows.keys()];
    const pos = order.indexOf(Number(li.dataset.index));
    let next = null;
    if (ev.key === 'ArrowDown') next = order[Math.min(order.length - 1, pos + 1)];
    else if (ev.key === 'ArrowUp') next = order[Math.max(0, pos - 1)];
    else if (ev.key === 'Home') next = order[0];
    else if (ev.key === 'End') next = order[order.length - 1];
    else if (ev.key === 'Enter' || ev.key === ' ') {
      ev.preventDefault();
      select(Number(li.dataset.index), { from: 'list', pulse: true });
      return;
    }
    if (next == null) return;
    ev.preventDefault();
    focusRow(next);
  }

  function focusRow(index) {
    const target = rows.get(index);
    if (!target) return;
    for (const { li } of rows.values()) li.tabIndex = -1;
    target.li.tabIndex = 0;
    target.li.focus();
  }

  function openEditor(index) {
    const row = rows.get(index);
    if (!row || !canEdit) return;
    if (row.input) { row.input.focus(); return; }
    const { editorSlot, step } = row;
    editorSlot.textContent = '';
    editorSlot.hidden = false;
    row.li.classList.add('is-editing');
    const id = nextId('scr-edit');
    const label = el('label', 'scr-editor__label', `Step ${stepNo(index)} as it should read`);
    label.htmlFor = id;
    const input = el('input', 'scr-editor__input');
    input.id = id;
    input.type = 'text';
    input.value = step.raw || step.latex || '';
    input.autocomplete = 'off';
    input.spellcheck = false;
    input.setAttribute('autocapitalize', 'off');
    const help = el('p', 'scr-editor__help', 'Type it the way you wrote it, for example 2x+6=14 or x^2-4=0.');
    help.id = `${id}-help`;
    input.setAttribute('aria-describedby', help.id);
    const btns = el('div', 'btn-row scr-editor__actions');
    const go = el('button', 'btn btn--primary btn--sm', 'Re-check');
    go.type = 'button';
    const cancel = el('button', 'btn btn--secondary btn--sm', 'Cancel');
    cancel.type = 'button';
    btns.append(go, cancel);
    const statusLine = el('p', 'scr-editor__status');
    statusLine.setAttribute('role', 'status');
    editorSlot.append(label, input, help, btns, statusLine);
    row.input = input;

    const close = () => {
      editorSlot.textContent = '';
      editorSlot.hidden = true;
      row.input = null;
      row.li.classList.remove('is-editing');
      if (row.editBtn) row.editBtn.focus();
    };
    const submit = async () => {
      const text = input.value.trim();
      if (!text) {
        input.setAttribute('aria-invalid', 'true');
        statusLine.textContent = 'Write the line before re-checking, or press Cancel.';
        input.focus();
        return;
      }
      input.removeAttribute('aria-invalid');
      const edited = [];
      const payload = steps.map((s) => {
        const rr = rows.get(s.index);
        const val = rr && rr.input ? rr.input.value.trim() : null;
        if (val && val !== s.raw) edited.push(s.index);
        return {
          text: val || s.raw || s.latex || '',
          bbox: s.bbox || null,
          // A line the student opened and sent is one they have checked: full confidence.
          confidence: val ? 1 : (s.confidence ?? null),
        };
      });
      go.disabled = true;
      go.setAttribute('aria-busy', 'true');
      statusLine.textContent = 'Checking again…';
      try {
        await ctx.onRecheck(payload, { edited });
      } catch (_) {
        if (destroyed) return;
        statusLine.textContent = 'That didn’t go through. Your edit is still here; try again.';
      }
      if (!destroyed && go.isConnected) {
        go.disabled = false;
        go.removeAttribute('aria-busy');
        if (statusLine.textContent === 'Checking again\u2026') statusLine.textContent = '';
      }
    };
    go.addEventListener('click', submit);
    cancel.addEventListener('click', close);
    input.addEventListener('keydown', (ev) => {
      if (ev.key === 'Enter') { ev.preventDefault(); submit(); }
      else if (ev.key === 'Escape') { ev.preventDefault(); close(); }
    });
    row.li.scrollIntoView({ block: 'nearest', behavior: prefersReducedMotion() ? 'auto' : 'smooth' });
    input.focus({ preventScroll: true });
    input.select();
  }

  function buildExtras() {
    const wrap = el('div', 'scr-extras');
    const warnings = Array.isArray(r.warnings) ? r.warnings : [];
    if (warnings.length) {
      const box = el('section', 'scr-notes');
      const id = nextId('scr-notes');
      box.setAttribute('aria-labelledby', id);
      const list = el('ul', 'scr-notes__list');
      for (const w of warnings) {
        const li = el('li', 'scr-notes__item');
        li.appendChild(icon('alert', 'scr-notes__icon'));
        const text = el('span', 'scr-notes__text');
        if (Number.isInteger(w.step_index) && rows.has(w.step_index)) {
          const jump = el('button', 'scr-notes__step', `Step ${stepNo(w.step_index)}`);
          jump.type = 'button';
          jump.addEventListener('click', () => { select(w.step_index, { pulse: true }); focusRow(w.step_index); });
          text.append(jump, document.createTextNode(`: ${noteText(w, true)}`));
        } else {
          text.textContent = noteText(w, false);
        }
        li.appendChild(text);
        list.appendChild(li);
      }
      const label = warnings.length === 1 ? 'One note' : `${warnings.length} notes`;
      if (warnings.length > 3) {
        const det = el('details', 'scr-disclose');
        const sum = el('summary', 'scr-disclose__summary');
        sum.appendChild(el(`h${H + 1}`, 'scr-disclose__title', label));
        sum.querySelector('h' + (H + 1)).id = id;
        det.append(sum, list);
        box.appendChild(det);
      } else {
        const t = el(`h${H + 1}`, 'scr-notes__title', label);
        t.id = id;
        box.append(t, list);
      }
      wrap.appendChild(box);
    }

    const foot = el('div', 'scr-foot');
    foot.appendChild(buildHowChecked());
    const copyWrap = el('div', 'scr-copy');
    const copyBtn = el('button', 'btn btn--secondary btn--sm scr-copy__btn');
    copyBtn.type = 'button';
    copyBtn.appendChild(icon('copy'));
    copyBtn.appendChild(el('span', '', 'Copy feedback'));
    const copyStatus = el('span', 'scr-copy__status');
    copyStatus.setAttribute('role', 'status');
    copyBtn.addEventListener('click', async () => {
      const ok = await copyText(summaryText());
      if (destroyed) return;
      copyStatus.textContent = ok ? 'Copied as plain text' : 'Couldn’t copy here. Select the text and copy it instead.';
      const t = setTimeout(() => { copyStatus.textContent = ''; timers.delete(t); }, 2400);
      timers.add(t);
    });
    copyWrap.append(copyBtn, copyStatus);
    if (steps.length) foot.appendChild(copyWrap);
    wrap.appendChild(foot);
    return wrap;
  }

  function buildHowChecked() {
    const det = el('details', 'scr-disclose scr-how');
    const sum = el('summary', 'scr-disclose__summary');
    sum.appendChild(el('span', 'scr-disclose__title', 'How was this checked?'));
    det.appendChild(sum);
    const body = el('div', 'scr-how__body');
    const models = Array.isArray(r.models) ? r.models : [];
    const vision = models.find((m) => m.role === 'vision');
    const text = models.find((m) => m.role === 'text');
    const story = [];
    story.push(vision
      ? 'A vision model running on this computer read each line of your photo.'
      : 'You typed the steps, so nothing had to be read from a photo.');
    story.push('Then sympy, a maths library, checked that each line follows from the one before. That is what decides right or wrong, not the AI model.');
    if (text) story.push('The model only wrote the hint, and hints are checked so they don’t give the answer away.');
    story.push('It does not check that you answered the question that was asked.');
    for (const s of story) body.appendChild(el('p', 'scr-how__text', s));

    if (models.length) {
      const dl = el('dl', 'scr-how__list');
      for (const m of models) {
        dl.appendChild(el('dt', '', ROLE_LABEL[m.role] || m.role));
        dl.appendChild(el('dd', '', `${m.model} via ${m.provider}, ${formatMs((Number(m.latency_s) || 0) * 1000)}`));
      }
      body.appendChild(dl);
    }
    const timings = r.timings_ms && typeof r.timings_ms === 'object' ? Object.entries(r.timings_ms) : [];
    if (timings.length) {
      const dl = el('dl', 'scr-how__list scr-how__times');
      let total = 0;
      for (const [k, v] of timings) {
        total += Number(v) || 0;
        dl.appendChild(el('dt', '', STAGE_LABEL[k] || k));
        dl.appendChild(el('dd', '', formatMs(v)));
      }
      if (timings.length > 1) {
        dl.appendChild(el('dt', 'is-total', 'Total'));
        dl.appendChild(el('dd', 'is-total', formatMs(total)));
      }
      body.appendChild(dl);
    }
    det.appendChild(body);
    return det;
  }

  // ---------------------------------------------------------------- interaction

  function setHot(index) {
    if (overlay) overlay.setHot(index);
    for (const [i, { li }] of rows) li.classList.toggle('is-hot', i === index);
  }

  function select(index, { from = '', pulse = false, quiet = false } = {}) {
    selected = index;
    for (const [i, { li }] of rows) {
      const on = i === index;
      li.classList.toggle('is-selected', on);
      if (on) li.setAttribute('aria-current', 'step');
      else li.removeAttribute('aria-current');
    }
    if (overlay) overlay.setSelected(index, { pulse: pulse || from === 'list' });
    if (quiet) return;
    if (from === 'photo') {
      const row = rows.get(index);
      if (row) {
        for (const { li } of rows.values()) li.tabIndex = -1;
        row.li.tabIndex = 0;
        row.li.scrollIntoView({ block: 'nearest', behavior: prefersReducedMotion() ? 'auto' : 'smooth' });
      }
    }
  }

  // ---------------------------------------------------------------- copy

  function plain(text) {
    return String(text || '').replace(/\$([^$\n]+?)\$/g, '$1').replace(/\\\(([\s\S]+?)\\\)/g, '$1');
  }

  function summaryText() {
    const out = ['StepCheck feedback', ''];
    out.push(headline + '.');
    for (const l of lines) out.push(l);
    if (action) out.push(`Next: ${action}`);
    if (steps.length) {
      out.push('', 'Steps:');
      for (const s of steps) {
        const label = statusLabel(s) || s.status;
        const detail = s.detail ? ` (${plain(s.detail)})` : '';
        const low = s.low_confidence ? ' [I may have misread this line]' : '';
        out.push(`  ${stepNo(s.index)}. ${s.raw || s.latex}: ${label}${detail}${low}`);
      }
    }
    if (isError && r.diagnosis) {
      out.push('', `What went wrong: ${plain(r.diagnosis.title)}. ${plain(r.diagnosis.explanation)}`);
      if (revealed && r.diagnosis.corrected_step_latex) out.push(`Step ${stepNo(firstError)} should be: ${r.diagnosis.corrected_step_latex}`);
    }
    if (isError && r.hint) out.push('', `Hint (${r.hint.level} of 3): ${plain(r.hint.text)}`);
    out.push('', 'Checked line by line: each step against the one before. This does not check the final answer against the question.');
    return out.join('\n');
  }

  async function copyText(text) {
    try {
      if (navigator.clipboard && window.isSecureContext) {
        await navigator.clipboard.writeText(text);
        return true;
      }
    } catch (_) { /* fall through */ }
    try {
      const ta = document.createElement('textarea');
      ta.value = text;
      ta.setAttribute('readonly', '');
      ta.style.position = 'fixed';
      ta.style.opacity = '0';
      document.body.appendChild(ta);
      ta.select();
      const ok = document.execCommand('copy');
      ta.remove();
      return ok;
    } catch (_) {
      return false;
    }
  }

  // ---------------------------------------------------------------- teardown

  return {
    /** Remove everything this view added to the container. */
    destroy() {
      if (destroyed) return;
      destroyed = true;
      cancelAnimationFrame(raf);
      timers.forEach(clearTimeout);
      timers.clear();
      if (overlay) overlay.destroy();
      rows.clear();
      mathSlots.length = 0;
      if (root.parentNode === container) container.removeChild(root);
    },
    /** The step currently selected (index into report.steps), or null. */
    get selected() { return selected; },
  };
}
