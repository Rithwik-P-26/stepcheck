// Dev page for the results view: renders tests/fixtures/report_*.json with renderReport().
// Serve the repo root (python3 -m http.server 8003) and open /web/dev/results.html.
// Query params: ?f=<fixture>&theme=light|dark&w=375|520|768|1100|1440&kit=1
// The callbacks below are simulated: there is no backend on this page.

import { renderReport } from '../js/results.js';

const $ = (id) => document.getElementById(id);
const params = new URLSearchParams(location.search);
const fixtureSel = $('dev-fixture');
const themeSel = $('dev-theme');
const widthSel = $('dev-width');
const kitBox = $('dev-kit');
const frame = $('dev-frame');
const container = $('results');
const logEl = $('dev-log');

const cache = new Map();
let view = null;
let current = null;

function log(line) {
  const stamp = new Date().toLocaleTimeString();
  logEl.textContent = `${stamp}  ${line}\n${logEl.textContent}`.slice(0, 6000);
}

async function loadFixture(name) {
  if (!cache.has(name)) {
    const res = await fetch(`../../tests/fixtures/report_${name}.json`);
    if (!res.ok) throw new Error(`fixture ${name}: HTTP ${res.status}`);
    cache.set(name, await res.json());
  }
  return structuredClone(cache.get(name));
}

// Simulated hint levels for the dev page only (the real ones come from /api/analyze/steps).
const SIM_HINTS = {
  2: 'Which rule tells you how a number outside brackets multiplies what is inside them?',
  3: 'Multiply the 2 into both terms in the brackets: step 2 should be 2x+6=14.',
};

function render(report) {
  if (view) view.destroy();
  current = report;
  view = renderReport(container, report, {
    onRecheck: (steps, info) => {
      log(`onRecheck(${JSON.stringify(steps)}, ${JSON.stringify(info)})`);
      return new Promise((resolve) => setTimeout(() => {
        log('dev page: no backend, re-rendered the same report');
        render(structuredClone(current));
        resolve();
      }, 500));
    },
    onHintLevel: (level) => {
      log(`onHintLevel(${level})`);
      return new Promise((resolve) => setTimeout(() => {
        const next = structuredClone(current);
        next.hint = { text: SIM_HINTS[level] || 'Simulated hint.', level, source: 'template', leak_check_passed: true };
        log(`dev page: simulated hint level ${level}`);
        render(next);
        resolve();
      }, 400));
    },
    onStartOver: (reason) => log(`onStartOver(${JSON.stringify(reason)})`),
  });
}

async function show() {
  const name = fixtureSel.value;
  try {
    render(await loadFixture(name));
    log(`rendered ${name}`);
  } catch (err) {
    log(String(err));
  }
  syncUrl();
}

function applyTheme() {
  const t = themeSel.value;
  if (t) document.documentElement.dataset.theme = t;
  else delete document.documentElement.dataset.theme;
}

function applyWidth() {
  const w = widthSel.value;
  frame.style.maxWidth = w ? `${w}px` : '';
  if (w) frame.dataset.w = w; else delete frame.dataset.w;
}

function applyKit() {
  const want = kitBox.checked;
  const hrefs = ['../assets/system.css', '../css/app.css'];
  for (const href of hrefs) {
    const id = `dev-kit-${href.replace(/\W/g, '')}`;
    const existing = document.getElementById(id);
    if (want && !existing) {
      const link = document.createElement('link');
      link.rel = 'stylesheet';
      link.href = href;
      link.id = id;
      link.addEventListener('error', () => log(`page CSS not found: ${href}`));
      document.head.insertBefore(link, document.head.querySelector('link'));
    } else if (!want && existing) {
      existing.remove();
    }
  }
  // The view picks kit or standalone styling at render time.
  setTimeout(() => current && render(structuredClone(current)), 150);
}

function syncUrl() {
  const p = new URLSearchParams();
  p.set('f', fixtureSel.value);
  if (themeSel.value) p.set('theme', themeSel.value);
  if (widthSel.value) p.set('w', widthSel.value);
  if (kitBox.checked) p.set('kit', '1');
  history.replaceState(null, '', `?${p}`);
}

fixtureSel.value = params.get('f') || 'error_photo';
themeSel.value = params.get('theme') || '';
widthSel.value = params.get('w') || '';
kitBox.checked = params.get('kit') === '1';
applyTheme();
applyWidth();
if (kitBox.checked) applyKit();

fixtureSel.addEventListener('change', show);
themeSel.addEventListener('change', () => { applyTheme(); syncUrl(); });
widthSel.addEventListener('change', () => { applyWidth(); syncUrl(); });
kitBox.addEventListener('change', () => { applyKit(); syncUrl(); });
$('dev-rerender').addEventListener('click', show);

window.__results = { render, get report() { return current; } };
show();
