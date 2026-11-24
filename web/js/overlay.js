// StepCheck: the photo with one box per transcribed line (owned by frontend-results).
//
// Boxes are positioned in percentages of a wrapper that shrink-wraps the <img>, so they stay
// aligned at every size. A ResizeObserver only switches the badges to a compact form when the
// displayed photo is small. Each box is a real <button> (one tab stop for the group, arrow keys
// move between boxes) and never relies on colour alone: every status has a glyph, ok boxes are
// solid, unknown dotted, low-confidence dashed with a "Check my reading" tag.

const SVG_NS = 'http://www.w3.org/2000/svg';

/** Glyph paths on a 16x16 grid, stroked. */
export const GLYPHS = {
  check: 'M3.5 8.5l3 3 6-7',
  alert: 'M8 3.5v5.5M8 12.2v.3',
  question: 'M6 6.2a2 2 0 1 1 2.9 1.8c-.6.3-.9.8-.9 1.4v.4M8 12.2v.3',
  dot: 'M8 8h.01',
  camera: 'M2.5 5.5h2.2l1.2-1.8h4.2l1.2 1.8h2.2v7h-11zM8 10.8a1.9 1.9 0 1 0 0-3.8 1.9 1.9 0 0 0 0 3.8z',
  pencil: 'M10.5 3.2l2.3 2.3-7.3 7.3H3.2v-2.3z',
  copy: 'M5.5 5.5h7v7h-7zM3.5 10.5v-7h7',
};

/** Build a small inline SVG icon (decorative). */
export function icon(name, className = '') {
  const svg = document.createElementNS(SVG_NS, 'svg');
  svg.setAttribute('viewBox', '0 0 16 16');
  svg.setAttribute('aria-hidden', 'true');
  svg.setAttribute('focusable', 'false');
  if (className) svg.setAttribute('class', className);
  const path = document.createElementNS(SVG_NS, 'path');
  path.setAttribute('d', GLYPHS[name] || GLYPHS.dot);
  svg.appendChild(path);
  return svg;
}

/** Visual kind of a step, shared by the overlay and the list. */
export function stepKind(step) {
  if (step.status === 'error') return 'error';
  if (step.status === 'given') return 'given';
  if (step.status === 'unknown') return 'unknown';
  return 'ok';
}

const GLYPH_FOR = { ok: 'check', error: 'alert', unknown: 'question', given: null };

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text != null) node.textContent = text;
  return node;
}

const clamp01 = (v) => Math.min(1, Math.max(0, Number(v) || 0));

/**
 * Create the photo + overlay.
 * @param {object} opts
 * @param {string} opts.imageUrl
 * @param {Array} opts.steps            StepResult[]
 * @param {number|null} opts.firstErrorIndex
 * @param {(step) => string} opts.describe   accessible label for a box
 * @param {(index: number|null) => void} opts.onHover
 * @param {(index: number) => void} opts.onSelect
 * @param {() => void} [opts.onImageError]
 * @param {number} [opts.aspect]       width / height of the photo, if known before it loads
 */
export function createOverlay(opts) {
  const { imageUrl, steps, firstErrorIndex, describe, onHover, onSelect, onImageError, aspect } = opts;
  const root = el('div', 'scr-photo');
  const stage = el('div', 'scr-photo__stage');
  root.appendChild(stage);

  const boxed = steps.filter((s) => s && s.bbox);
  const boxes = new Map();
  let layer = null;
  let current = null; // the box holding tabindex=0

  // (ui-polish) A phone photo of a page often holds the working in a small part of it. Show the part
  // with the lines (plus a margin) instead of the whole page, so the handwriting is large enough to
  // read. Needs the photo's aspect up front; the window is an SVG viewBox, so the picture's box is
  // exactly what shows, and each box is placed in the window's own percentages.
  let crop = null;
  if (boxed.length && aspect > 0) {
    const xs = boxed.map((s) => clamp01(s.bbox.x));
    const ys = boxed.map((s) => clamp01(s.bbox.y));
    const xe = boxed.map((s) => clamp01(s.bbox.x + s.bbox.w));
    const ye = boxed.map((s) => clamp01(s.bbox.y + s.bbox.h));
    const fit = (lo, hi, pad, least) => {
      let a = Math.max(0, lo - pad);
      let b = Math.min(1, hi + pad);
      if (b - a < least) { const mid = (a + b) / 2; a = Math.max(0, Math.min(1 - least, mid - least / 2)); b = a + least; }
      return [a, b];
    };
    const [x0, x1] = fit(Math.min(...xs), Math.max(...xe), 0.09, 0.45);
    const [y0, y1] = fit(Math.min(...ys), Math.max(...ye), 0.07, 0.3);
    if ((x1 - x0) * (y1 - y0) < 0.7) crop = { x: x0, y: y0, w: x1 - x0, h: y1 - y0 };
  }
  let img;
  if (crop) {
    root.classList.add('is-cropped');
    root.style.setProperty('--ratio', String((aspect * crop.w) / crop.h));
    const W = 1000 * aspect;
    const H = 1000;
    img = document.createElementNS(SVG_NS, 'svg');
    img.setAttribute('class', 'scr-photo__img');
    img.setAttribute('viewBox', `${crop.x * W} ${crop.y * H} ${crop.w * W} ${crop.h * H}`);
    img.setAttribute('role', 'img');
    img.setAttribute('aria-label', 'Your photo of the working, zoomed to the lines I read');
    const pic = document.createElementNS(SVG_NS, 'image');
    pic.setAttribute('href', imageUrl);
    pic.setAttribute('width', String(W));
    pic.setAttribute('height', String(H));
    pic.setAttribute('preserveAspectRatio', 'none');
    pic.addEventListener('error', () => { if (onImageError) onImageError(); });
    img.appendChild(pic);
  } else {
    img = el('img', 'scr-photo__img');
    img.alt = 'Your photo of the working';
    img.decoding = 'async';
    img.src = imageUrl;
    if (aspect > 0) root.style.setProperty('--ratio', String(aspect));
    img.addEventListener('load', () => {
      if (img.naturalWidth && img.naturalHeight) root.style.setProperty('--ratio', String(img.naturalWidth / img.naturalHeight));
    });
    img.addEventListener('error', () => { if (onImageError) onImageError(); });
  }
  stage.appendChild(img);
  // box positions in the shown window's percentages (the whole photo when it is not cropped)
  const vx = (v) => (crop ? (v - crop.x) / crop.w : v);
  const vy = (v) => (crop ? (v - crop.y) / crop.h : v);

  if (boxed.length) {
    layer = el('div', 'scr-photo__boxes');
    layer.setAttribute('role', 'group');
    layer.setAttribute('aria-label', 'Lines found on your photo. Use the arrow keys to move between them.');
    for (const step of boxed) {
      const kind = stepKind(step);
      const b = step.bbox;
      // Pad the line box a little so the outline sits around the ink, not on it.
      const padX = 0.012;
      const padY = 0.01;
      const x = clamp01(b.x - padX);
      const y = clamp01(b.y - padY);
      const w = Math.min(1 - x, clamp01(b.w) + 2 * padX);
      const h = Math.min(1 - y, clamp01(b.h) + 2 * padY);

      const box = el('button', `scr-box scr-box--${kind}`);
      box.type = 'button';
      box.dataset.index = String(step.index);
      if (step.low_confidence) box.classList.add('is-low');
      if (firstErrorIndex != null && step.index > firstErrorIndex) box.classList.add('is-after');
      // The number pill sits in the margin left of the line; at the photo's (or the crop's) edge it sits on the corner.
      if (vx(x) < 0.08) box.classList.add('is-edge');
      box.style.left = `${vx(x) * 100}%`;
      box.style.top = `${vy(y) * 100}%`;
      box.style.width = `${(crop ? w / crop.w : w) * 100}%`;
      box.style.height = `${(crop ? h / crop.h : h) * 100}%`;
      box.tabIndex = -1;
      box.setAttribute('aria-label', describe(step));

      const pill = el('span', 'scr-box__pill');
      pill.setAttribute('aria-hidden', 'true');
      pill.appendChild(el('span', 'scr-box__num', String(step.index + 1)));
      const glyph = step.low_confidence && kind === 'ok' ? 'check' : GLYPH_FOR[kind];
      if (glyph) pill.appendChild(icon(glyph, 'scr-box__glyph'));
      box.appendChild(pill);

      if (step.low_confidence) {
        const tag = el('span', 'scr-box__tag', 'Check my reading');
        tag.setAttribute('aria-hidden', 'true');
        box.appendChild(tag);
      }
      box.addEventListener('pointerenter', () => onHover(step.index));
      box.addEventListener('pointerleave', () => onHover(null));
      box.addEventListener('focus', () => onHover(step.index));
      box.addEventListener('blur', () => onHover(null));
      box.addEventListener('click', () => onSelect(step.index));
      box.addEventListener('animationend', () => box.classList.remove('is-pulsing'));
      layer.appendChild(box);
      boxes.set(step.index, box);
    }
    stage.appendChild(layer);

    const order = [...boxes.keys()];
    layer.addEventListener('keydown', (ev) => {
      const idx = Number(ev.target?.dataset?.index);
      if (!boxes.has(idx)) return;
      const pos = order.indexOf(idx);
      let next = null;
      if (ev.key === 'ArrowDown' || ev.key === 'ArrowRight') next = order[Math.min(order.length - 1, pos + 1)];
      else if (ev.key === 'ArrowUp' || ev.key === 'ArrowLeft') next = order[Math.max(0, pos - 1)];
      else if (ev.key === 'Home') next = order[0];
      else if (ev.key === 'End') next = order[order.length - 1];
      if (next == null) return;
      ev.preventDefault();
      setRoving(next);
      boxes.get(next).focus();
    });
    const start = firstErrorIndex != null && boxes.has(firstErrorIndex) ? firstErrorIndex : order[0];
    setRoving(start);
    const errBox = boxes.get(firstErrorIndex);
    if (errBox) errBox.classList.add('is-pulsing');
  }

  function setRoving(index) {
    const box = boxes.get(index);
    if (!box) return;
    if (current && current !== box) current.tabIndex = -1;
    box.tabIndex = 0;
    current = box;
  }

  // Compact badges when the displayed photo is narrow (a phone, or the hero's small frame).
  let ro = null;
  if (typeof ResizeObserver === 'function') {
    ro = new ResizeObserver((entries) => {
      for (const entry of entries) {
        const width = entry.contentRect.width;
        root.classList.toggle('is-compact', width > 0 && width < 400);
      }
    });
    ro.observe(stage);
  }

  return {
    el: root,
    hasBoxes: boxes.size > 0,
    /** Highlight a box from outside (list hover). */
    setHot(index) {
      for (const [i, box] of boxes) box.classList.toggle('is-hot', i === index);
    },
    /** Mark the selected box; pulse it once if it is the first error. */
    setSelected(index, { pulse = false } = {}) {
      for (const [i, box] of boxes) {
        const on = i === index;
        box.classList.toggle('is-selected', on);
        box.setAttribute('aria-pressed', on ? 'true' : 'false');
      }
      if (boxes.has(index)) setRoving(index);
      const box = boxes.get(index);
      if (pulse && box && box.classList.contains('scr-box--error')) {
        box.classList.remove('is-pulsing');
        void box.offsetWidth; // restart the one-shot animation
        box.classList.add('is-pulsing');
      }
    },
    has(index) { return boxes.has(index); },
    /** Bring a box into view (used by "Show step N on the photo"). */
    reveal(index) {
      const box = boxes.get(index);
      if (!box) return;
      root.scrollIntoView({ block: 'nearest', behavior: prefersReducedMotion() ? 'auto' : 'smooth' });
      box.focus({ preventScroll: true });
    },
    destroy() {
      if (ro) ro.disconnect();
      ro = null;
      boxes.clear();
    },
  };
}

export function prefersReducedMotion() {
  return typeof matchMedia === 'function' && matchMedia('(prefers-reduced-motion: reduce)').matches;
}
