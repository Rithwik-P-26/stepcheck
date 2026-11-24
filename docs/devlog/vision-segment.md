# Dev log: vision-segment (AI-written, wave 1)

**Produced (by the AI agent):** `src/stepcheck/vision/{preprocess,quality,segment,synth,calibrate,eval_segmentation}.py` and `tests/vision/*` (119 tests). The work is classical OpenCV + numpy, with no ML model.
- preprocess: allowlisted decode, EXIF orientation, size/pixel/aspect caps, downscale.
- quality: blur / dark / small checks.
- segment: paper detection plus homography, ink map, deskew, ruling removal, fraction-aware line bands, clean crops.
- synth: SYNTHETIC test pages with exact per-line boxes.

**How it was checked (commands actually run, real outcomes):**
- `uv run pytest tests/vision -q`: 119 passed, about 36 s.
- `uv run python -m stepcheck.vision.eval_segmentation --split dev`. This is SYNTHETIC data, and I tuned on dev only. Line-count accuracy and mean IoU, first run → final:
  - clean: 0.86 → 1.00, IoU 0.88 → 0.89
  - messy: 0.69 → 0.88, IoU 0.87 → 0.88
  - notebook: 0.85 → 1.00, IoU 0.88 → 0.89
  - photo: 0.28 → 0.83, IoU 0.63 → 0.89
- `--split test`, run once at the end and not tuned on: clean 0.97, messy 0.83, notebook 0.90, photo 0.76; mean IoU 0.87-0.90.
- `uv run python -m stepcheck.vision.calibrate`: graded synthetic degradations. Blur: 57/57 readable accepted, 27/39 unreadable rejected. Dark: 60/60 and 24/24. Small: 42/42 and 36/39. All 75 dev pages pass the quality check, and every image in `failures/` gets its expected code.
- I looked at overlays and crop sheets by eye (`tests/vision/_artifacts/`). I also ran a 60-page scratch stress set (18 fonts, curl, rotation, shadows): 51/60 exact line counts.

**What the checks found → kept / changed / rejected:**
- Projection-energy deskew failed on short lines (8.7° error). Changed to derivative energy: mean error 0.2°.
- The ink level was taken from the 95th percentile, which landed on graph-paper grid lines. Changed to the 99th percentile.
- Faint ruling glued onto letters and split fractions. Lines are now also searched in a sensitive mask and removed unless the pixels are strong ink.
- A `=` sign followed by a long fraction bar was erased as a "ruled line". Ruling now has to reach both page edges (or one edge with ≥60% span), with gaps of at most 2.5%.
- In tight layouts, `=` signs, radical overbars and the base of a handwritten `2` looked like fraction bars. I excluded each case and verified the fix on failing pages.
- Photo pages (desk and page edges creating ink) were the main gap. Added paper-quad detection with a homography warp, plus an edge band and frame-sliver filters. Boxes are mapped back through the inverse transform.
- Global Laplacian variance flagged sparse sharp pages as blurry. Rejected it in favour of an edge-width score measured on the lighting-flattened image (`blank_white` 10.3 → no edges → not flagged).
- Rejected: a "margin mark" filter for punched holes. It dropped a real line on dev, so I reverted it.

**Known gaps:** lines whose boxes touch (no gap at all), page curl combined with more than 8° rotation, two-column work, and messy layouts where `x =` sits below the fraction axis. All numbers above are from synthetic images only.
