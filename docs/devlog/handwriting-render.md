# Devlog: handwriting-render (wave 1)

**Produced (by the AI agent):** `evals/render/` (LaTeX-subset parser, glyph-jitter "hand" engine, 4 page styles, failure set, contact sheet, CLI), 11 OFL handwriting fonts in `evals/data/fonts/` (provenance in `sources.json`), 195 SYNTHETIC page images (135 `image:true` cases, one stratified style each, plus 20 style-study cases x 4 styles) with `evals/data/images_manifest.jsonl`, 11 failure images + `failures_manifest.jsonl`, `tests/evals/test_render.py`. Nothing here is real handwriting.

**How it works:** font glyphs are re-inked to one pen width, then each glyph gets random rotation/scale/slant, an elastic bend and baseline jitter; `=`, `-`, `<`, `>`, `\le`, fraction bars, radicals, `\pm`, `\times`, `\cdot`, `\div` are drawn as wobbly pen strokes. Line boxes are measured from each line's own ink mask after every transform (rotation, perspective, page bend).

**Checks run (real outcomes):**
- `uv run pytest tests/evals/test_render.py -q`: 64 passed (determinism, boxes inside page and strictly ordered, no dark pixels outside boxes on clean pages, manifest matches `cases.jsonl`, every style decodes, failure-image properties).
- `uv run python -m evals.render --workers 3`: 195 images in 35 s, all `image:true` cases rendered; no unknown LaTeX commands in `cases.jsonl` (sha1 4d54ab0c).
- Re-render with `PYTHONHASHSEED=123 --workers 1 --split dev --limit 12`: 24/24 files byte-identical to the committed ones.
- Looked at the contact sheet and full-resolution crops with GT boxes drawn (Read tool), about 8 review rounds.

**What review found, and what I changed:**
- Rejected Gochi Hand (its lowercase x is a small capital X). Reenie Beanie kept only as a 25% "scrawl" font in `messy` (7 images; very hard to read, by design).
- Fixed: header said "Solve for f" (took `f` from `\frac`); `=` alignment pushed lines across the margin; wood desk texture looked like marble; one font's `<` looked like `(` (inequality signs now hand-drawn); pencil too faint; exponents touched radical overlines.
- Blank-page test was too strict (lighting shadows are dark but not ink); replaced with a local-contrast ink detector.
- Finding for vision: global Laplacian blur score of *sharp* synthetic pages goes as low as 10.5 (messy pencil, p10 19) and 17.5 (photo); the heavy-blur failure image scores 0.47. A fixed global threshold above ~5 would reject sharp sparse pages.

**Known realism gaps (honest):** letterforms come from 11 fonts, so shapes repeat per font; no cursive joins or stroke-order dynamics; jitter is affine + elastic only; no crossed-out whole lines, arrows, side work or other problems on the page; no creases, strong curl or hard glare; photos always contain the full text; one ink colour per page. Results on these images measure the pipeline on synthetic data only and need confirming on real photos (`evals/data/real/`).
