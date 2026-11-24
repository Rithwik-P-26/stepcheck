# Devlog: real-photos (wave 1b)
**What the AI (Claude) produced.** A held-out set of real, licensed handwritten-math photos: 18 labelled images
(`evals/data/real/images/`, `labels.jsonl`) cut from 8 source photos, 13 failure photos (`failures/` + manifest),
`sources.json`, `ATTRIBUTION.md`, `README.md`, `REVIEW.md`; code in `evals/real/` (`api.py` Commons/Openverse clients,
`fetch.py` safe download + metadata-free re-encode, `build.py` reproducible build from `picks.json`, `verify_labels.py`
plain-sympy label check). Every transcription and verdict was written by the AI from looking at the photos.

**How it was checked (commands run, real outcomes).**
- `uv run python -m evals.real.verify_labels` -> `18 rows checked (3 with a mistake, 15 correct): ALL CONSISTENT`.
- Checker self-test on all 360 rows of `evals/data/cases.jsonl`: 0 disagreements. Negative test with 3 wrong labels: 3 FAILED, exit 1.
- Every kept file: sha256 matches `sources.json`, JPEG, longest side <= 1600 px, <= 2 MB, no EXIF/ICC/XMP (31/31, 6.08 MB).
- Licences re-checked at build time on each file's own page (Commons extmetadata; Openverse record + licence in the
  Flickr page's JSON-LD, mismatch = reject): 20/20 kept sources passed.
- Harness: `load_image_items('real')` reads 18 rows, all paths exist; a `--suite verifier --split real --dry-run` run
  to a scratch file wrote 18 rows, 0 harness errors (scores not used for anything).

**What the checks found and what changed.** The checker first disagreed on decimals (0.8 vs 4/5: added `rationalize`),
`[ ]` brackets and number sentences like `0=0` (now handled); its image check hid the math check (fixed). Crops were
viewed after building and three were re-cut (clipped digits). Wikimedia rate-limited original downloads (HTTP 429), so
later files use the host's 1920 px rendition (stated per file in `ATTRIBUTION.md`).

**Kept / rejected.** About 650 thumbnails screened, 38 inspected at full size, 20 kept. Rejected: students' names on a
board, typeset/screenshot images, lists of separate facts, side work interleaved or chain cut off by the frame, labels
that would be guesses (single-line run-on `=` with mixed numbers), and one failure photo with an ambiguous expected
outcome. No faces kept. Not verified by a human yet: see `evals/data/real/REVIEW.md`.
