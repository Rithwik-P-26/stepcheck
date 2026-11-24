# Real handwritten-math photos (held-out, final reporting only)

Everything else in `evals/data/` is **synthetic** (rendered pages). This folder holds **real photos** of handwritten
math taken by real people with real phones and cameras, collected from Wikimedia Commons and Openverse (Flickr) under
CC0 / CC BY / CC BY-SA. Credits and licences: `ATTRIBUTION.md`; machine-readable provenance (source page, direct file
URL, original size, sha256 of every kept file): `sources.json`.

## Rule: held out, nobody tunes on it

Use this set **only for final reporting** (`--split real`). Do not change prompts, thresholds, parsers or models
because of a result on these photos, and do not look at per-photo outputs while developing. If a change is
needed, make it on `dev`, then re-run `real` once and report both numbers.

## What is here

| Path | What |
|---|---|
| `images/real-NNN.jpg` | 18 labelled photos (8 source photos; several are crops of one problem each from the same board or page) |
| `labels.jsonl` | one row per labelled photo, same schema as `../cases.jsonl` plus the fields below |
| `failures/real-fail-NN.jpg` + `failures/failures_manifest.jsonl` | 13 real photos StepCheck should refuse safely (out-of-scope problem, no math, blur, single line) |
| `REVIEW.md` | checklist for the owner to confirm the AI-written labels (~10 minutes) |
| `sources.json`, `ATTRIBUTION.md` | provenance and credits |

Extra fields in `labels.jsonl` (beyond `cases.jsonl`):
`image` (path relative to this folder, e.g. `images/real-001.jpg`; this is the field the harness reads),
`line_kinds` (`"header"` / `"math"` per physical line, top to bottom), `header_lines` (text of the header lines),
`steps_per_line` (only when one physical line holds several `=`-chained steps), `label_confidence`
(`high`/`medium`/`low`), `labeler`, `source_id` (key into `sources.json`; rows sharing it come from one photo),
`notes` (what is unusual: notation conventions, cancellation marks, layout).
Transcription conventions: steps never start with `=`; `:` for division is written `\div`; decimal commas are written
as points; cancellation marks, ticks and units are not transcribed (noted in `notes`).

`failures_manifest.jsonl` rows: `{"path", "expected_code", "description", "source_id"}` (+ optional
`also_acceptable`), `path` relative to `failures/`, codes from `ErrorCode` in `src/stepcheck/schemas.py`.

Check the labels with plain sympy (does not import `stepcheck.mathcore`):

```
uv run python -m evals.real.verify_labels
```

## Honest limits (read before quoting any number)

- **Small N, clustered.** 18 labelled photos from 8 source photos (11 from one teacher's chalkboards); only 3 contain a
  mistake. Per-photo results are not independent, so confidence intervals from a plain bootstrap are too narrow;
  resample by `source_id` if you report one.
- **Not our target user.** Mostly teachers' chalkboards and tidy notebooks, not a tired student's homework page.
  Internet photos skew neat and skew correct; real mistakes are rare in them.
- **Not a random sample.** Picked by hand from roughly 650 search thumbnails (about 38 inspected at full size),
  for being in scope, readable, licence-clean and free of personal data.
- **Crops.** Most labelled images are crops of one problem from a larger photo (stated per file in
  `ATTRIBUTION.md`); a full-page photo with several problems is harder than these crops.
- **Labels written by an AI** (Claude), checked only for internal consistency with sympy, **not yet by a human**.
  `REVIEW.md` lists the least certain ones first; three verdicts hinge on reading one glyph or on a judgement call
  (real-004 teacher shorthand, real-009 "2661", real-011 "9+33").
- **Failure set gaps.** No real photo in the pool was dark or small enough to trip the `image_too_dark` /
  `image_too_small` checks; those causes are covered only by synthetic images.

## Adding your own photos (recommended)

Your own photos are the most valuable evaluation data. Put them in `evals/data/real/mine/` with a
`mine/labels.jsonl` in exactly the schema above (`image` relative to `evals/data/real/`, e.g. `mine/IMG_0001.jpg`,
`labeler` = your name or "owner", `source_id` = `mine-NN`). Strip location metadata first (most phones embed GPS),
keep faces, names and school details out of the frame, then check them with
`uv run python -m evals.real.verify_labels --labels evals/data/real/mine/labels.jsonl`.
To score them, append the rows to `labels.jsonl` (the harness reads only that file) or point the harness at a copy.

## Rebuilding

`uv run python -m evals.real.build` re-downloads the files listed in `evals/real/picks.json` (licence re-checked on
each file's own page), re-crops, strips metadata and rewrites `sources.json` / `ATTRIBUTION.md`;
`--review` rewrites `REVIEW.md`; `--clean` deletes the scratch download folder. Hosts may serve slightly different
bytes later, so compare against the sha256 values in `sources.json`.
