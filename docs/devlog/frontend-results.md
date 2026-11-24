# Devlog: frontend-results

**What the AI produced.** `web/js/results.js` (`renderReport(container, report, ctx) -> {destroy}`), `web/js/overlay.js` (photo plus normalised-bbox boxes), `web/css/results.css`, a KaTeX 0.19.1 vendor copy in `web/vendor/katex/` (from `npm pack katex` in a scratch dir: min js, min css with only woff2 `src`, 20 woff2 fonts, LICENSE, VERSION.txt), and the dev page `web/dev/results.html` + `harness.js`, which renders the 4 fixtures with theme and width switches and simulated callbacks.

**How it was checked** (static server `python3 -m http.server 8003`, built-in browser tools, killed afterwards):
- `node --check` on all three JS modules: passes.
- Screenshots of all 4 fixtures at 1440 and at 375 (mobile preset), in light and dark: no console errors (the only 404 was the browser's favicon request, now silenced).
- Overlay alignment measured in JS at frame widths 375/520/900/1100/1440/fluid: box offset from the expected bbox position was 0.00 to 0.01 px every time; compact badges switch on below 400 px.
- Interactions driven in JS: box hover lights the row and vice versa; arrow keys move between rows and between boxes; click and Enter select; hint 1 -> 2 -> 3 calls `onHintLevel(2)`, then `(3)`; level 3 reveals the corrected line and disables the button; the inline edit sends `onRecheck(StepIn[], {edited})` with the original bboxes.
- Edge cases: broken LaTeX shows the raw text in monospace; inline `$..$` and `\(..\)` in hints render with KaTeX; an `<img onerror>` string stays text; `{}`, `null` and inconsistent reports render without throwing.
- Contrast computed in the page: every status colour is 5.18:1 or more on cards in both themes. White text on the amber overlay pill was 3.3:1, so I darkened that pill.
- Also checked inside frontend-core's `index.html` (browsed their 8002 mock server; I did not bind it) at 1440 light and dark and at 390.

**What the checks changed.**
- Overlay number pills covered the first handwritten characters on phones, so I moved them into the margin left of each line.
- The "Check my reading" tag ran off the photo's left edge, so it is now anchored left.
- The unreadable layout broke because grid-area rules leaked into it. Fixed.
- The `=` split lost KaTeX's relation space, so I added a thick-space pad.
- The kit's `.card > p` rule overrode my hint-source label, and my margin reset outranked my own rules. Both specificity problems are fixed.
- The hero's centred text leaked into the verdict buttons, so the results now pin `text-align: start`.
- The hero passes no-op callbacks, which left the hint button stuck, so it now gives itself back after the callback resolves.
- Removed the "Equivalent" tag on rows already marked "Follows" because it repeated the same information.

**Rejected:** a literal three-column side-by-side for the comparison. Long lines wrapped at 520 px, so I used a ledger instead: the previous line, your line and the corrected line on separate rows, aligned on `=`, with the changed part underlined.
