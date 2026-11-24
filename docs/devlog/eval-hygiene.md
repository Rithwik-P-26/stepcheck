# Eval hygiene (harness v2)

An independent review of the v1 evaluation found flaws in the evaluation tooling itself (EVALUATION.md, known
issues 8 and 9). This change fixes the tooling and prepares two new tests: a fresh held-out split and the owner's
own handwritten photos. No model was called. Every harness test uses `--dry-run` (FakeProviders). No file under
`evals/data/` or directly in `evals/results/` was changed.

## What changed and why

### 1. `--limit` subsets are stratified (`evals/harness/select.py`, `cli.py`)

**Problem.** `--limit N` interleaved categories and took each category's cases in id order. The generator writes
the correct cases first, so on the v1 typed test split every N <= 105 contained no case with a mistake. The
thinking-mode arm (`--limit 60`) and the `--repeats 3` runs (`--limit 10`) therefore measured nothing about
finding mistakes.

**Fix.** The default is now `--limit-order stratified`:

- Correct and wrong solutions get largest-remainder quotas in proportion to the split, with each label present
  whenever N >= 2.
- Within each label, every pick is the item that least increases the counts of its facets. The facets are style,
  then category, then error type for images; category, then error type, then difficulty for typed cases. Ties are
  broken by a fixed hash of the item key, never by id order.
- The order of the picks interleaves the labels, so an interrupted run is still mixed.

On the v1 test split, `--limit 10` now gives 6 wrong and 4 correct cases, and `--limit 60` gives 34 wrong. For
images, `--limit 10` gives 5 of each, spread over all 4 styles. On the v1 renders the styles can only be as even
as the data allows, because there are only 3 correct `photo` pages.

`--limit-order legacy` reproduces the v1 behaviour exactly. Each result's `.meta.json` now records
`limit_order`, `results_version` and `data_tag`, plus a `selection` block: the mode, N, counts with and without a
mistake, counts by style, by style and label, and by category, and a hash of the selected keys. The reproduction
command in the meta includes `--limit-order` whenever `--limit` is set.

**Legacy check.** Re-running the four v1 limited configurations with `--limit-order legacy --dry-run` selects
exactly the item keys, in the same order, as the saved v1 files: `verifier__test__x3`,
`llm_only_direct__test__x3`, `image_lines__test__x3` and `llm_only_cot__test__think__limit60`. This is tested in
`test_legacy_flag_reproduces_v1_selection` and `test_legacy_dry_run_writes_the_v1_keys_and_records_the_mode`.

### 2. Handwriting style is assigned independently of the label (`evals/render/dataset.py`)

**Problem.** `assign_styles` cycled the styles over the cases sorted by category, difficulty and id. Since correct
cases come first within a category, style tracked the label. In the 90 v1 test renders, `photo` had 3 correct and
20 wrong pages, and `notebook` had 20 correct and 3 wrong.

**Fix.** There is a new `balanced` allocation. Within each split, the correct cases are cycled over the styles
ordered by category, difficulty and id. The wrong cases are cycled ordered by error type first, then category,
difficulty and id, each label group starting from a seeded offset. Each style then gets within one of the same
number of correct and of wrong pages, and every error type is spread over the styles. On the v1 cases, balanced
would give test correct 11/11/11/12 and test wrong 12/11/11/11.

The `legacy` allocation is kept and reproduces the v1 manifest exactly. The `python -m evals.render` CLI has
`--style-allocation auto|balanced|legacy`. `auto` means legacy for the v1 folder `evals/data/images` and
balanced everywhere else. A non-legacy render into the v1 folder is refused.

### 3. Fresh held-out split (`evals/gen/fresh.py`, `generate.py`, `gen/__main__.py`)

`python -m evals.gen.fresh --seed S --name NAME` generates 360 cases (120 dev and 240 test; 165 correct and 195
with one mistake) and renders 135 image cases plus the 60 style-study renders. It writes them into a **new**
folder, `evals/data/<NAME>/`, containing `cases.jsonl`, `stats.json` (with the style balance and the generator
version), `images/`, `images_manifest.jsonl` (paths relative to the folder), `preview_sheet.jpg` and
`README.md` (seed, generator version, command, counts and style table).

Safeguards:

- The target must not exist, or must be empty. It may not be `evals/data` itself, a folder that contains it, or
  one of the v1 subfolders (`images`, `real`, `fonts`), or `evals/results`.
- Output is written to a temporary sibling folder, which is renamed into place only when complete and removed on
  failure.
- By default, no problem line from `evals/data/cases.jsonl` or `evals/data/real/labels.jsonl` (378 lines) may
  reappear, so the new split is held out from everything used so far. `generate(seed, exclude_problems)` pre-seeds
  the duplicate check. With no exclusions the v1 `cases.jsonl` is still reproduced byte for byte (checked).
- `--check` generates, validates, plans the renders and prints the label/style balance. It writes nothing and
  confirms the target is free.
- `python -m evals.gen` now also has `--check`, and it refuses to replace an existing output file that has
  different content unless `--force` is given. The documented v1 regeneration is identical, so it still works.

Generator robustness fixes, found while testing seeds. Both only change seeds that used to crash, so the v1 output
is unchanged:

- A generated step the label validator could not even tokenize (seed 11: `TokenError`) crashed the whole run. It
  is now rejected and retried like any invalid case.
- `mark_images` crashed when a category/split had too few 3-6-step cases. It now falls back to longer cases.

A scan of 40 seeds (30 random and 1-10) with the v1 exclusion produced 360 valid cases, 135 images, balanced
styles and zero overlap for every seed. If a seed ever fails, `fresh` stops without writing anything and asks for
another seed.

### 4. Other data folders, result folders and side-by-side reports (`data.py`, `cli.py`, `report.py`, `summary.py`)

- `--data-dir` already selected the data folder. Any split name (`dev`, `test`, `all`) works on a fresh folder.
  Rows now carry `data_tag`, which is the folder name below `evals/data` (for example `heldout2`), `own` for
  `--split own`, or a value set with `--data-tag`. A folder outside the repo gets no tag unless one is given,
  because its name may be personal.
- For any non-default folder, `.meta.json` `data_hashes` add `stats.json`, the labels file and an `image_files`
  hash over every image's name and bytes. Its `data_dir` is repo-relative, or `(folder outside the repo)`.
- **Results convention.** New runs write to `evals/results/v2/` by default (`--results-dir` changes this). The
  file name adds the data tag and the limit, for example `image_lines__test__heldout2.jsonl` or
  `llm_only_cot__test__think__limit60.jsonl`. The v1 files directly in `evals/results/` are frozen. Nothing writes
  there by default any more, including the latency, hint and reference-reader tools, which now default to
  `evals/results/v2/` as well.
- **Reports.** `report` and `summary` read only the `*.jsonl` files directly in `--results-dir` (not subfolders),
  so the v1 report is unchanged. `--also DIR` (repeatable) adds another folder side by side. Rows on other data are
  labelled `<split>@<data tag>` (for example `test@heldout2`), and v2 rows on the v1 data are labelled
  `<split>@v2`. Deduplication now includes this label, so reused case ids like `ari-0003` never merge across data
  sets. The default output of a side-by-side run is `<first --also DIR>/REPORT_side_by_side.md` (and
  `summary_side_by_side.json`), so the v1 `REPORT.md` and `summary.json` are not overwritten.
  `--headline-split test@heldout2` picks the split used for the breakdown sections. The reproduction table checks
  a fresh folder's hashes against that folder.

### 5. The owner's own photos (`docs/OWN_PHOTOS.md`, `scripts/validate_own_photos.py`, `evals/own_labels.py`)

- `docs/OWN_PHOTOS.md` is a plain-language protocol for the owner. It covers 15-20 pages, half correct and half
  with one deliberate mistake, at least 4 supported problem types, and 3-8 lines per page. It adds 3-4 bad photos
  (blurry, dark, off-topic, optionally a word problem) and asks for no personal data on the pages. It also covers
  how to photograph (flat page, whole page, daylight, JPEG rather than HEIC), the `labels.csv` template with every
  field explained, the run commands, a privacy checklist, and a time estimate of 1.5-2 hours.
- `evals/own_labels.py` (standard library only) parses both the owner template (CSV or JSONL; `steps` separated
  by `|`; `first_error_step` as a 1-based line number with the problem as line 1, or `none`) and the harness's
  real-photo format. It gives a plain-language error for each bad row. Bad photos map to expected codes:
  blurry→`image_too_blurry`, dark→`image_too_dark`, off_topic→`no_math_found`,
  word_problem→`unsupported_problem_type`, each with acceptable alternatives.
- `scripts/validate_own_photos.py <folder>` uses only Pillow and the standard library, and works offline.
  - It refuses folders inside the repo, checks every row, and checks that each photo exists and opens. HEIC gets
    explicit advice.
  - It reports sizes, metadata and GPS counts, and warns on small photos, unlisted files, too few photos or bad
    photos, an unbalanced correct/wrong mix, or fewer than 3 problem types.
  - When there are no problems, it writes `<folder>/clean/`: upright, pixel-only JPEG copies (metadata removal
    is verified after writing), `labels.jsonl` in harness format and `VALIDATION.txt`. `--init` writes a template
    `labels.csv`.
- **Harness.** `--split own --data-dir <folder>` reads either the raw folder (owner `labels.csv`) or the
  `clean/` folder.
  - Solution rows become cases and image items (style `own`, not synthetic), so `verifier`, `llm_only_*`,
    `image_lines`, `image_full` and `transcription` all work.
  - Bad photos become failure items: `--suite failures --split own`, or `--failures-set own`.
  - Rows and meta never contain the folder name. The reproduction command shows `<data-folder>`.
  - The summary labels these numbers "the owner's own handwritten photos, labelled by the owner".

## Tests

`tests/evals/test_eval_hygiene.py` (27 tests) covers:

- quotas, and the determinism, proportionality and balance of the stratified subset
- the v1 bug (legacy N <= 105 has no mistakes) against the stratified fix on the v1 split
- legacy reproducing the four v1 limited result files: their keys, then two of them as actual `--dry-run` runs
- meta and selection records, and default output names and data tags
- balanced styles against label and error type, legacy reproducing the v1 manifest, and the render CLI refusing
  to write into the v1 folder
- generator exclusion, `gen --check` and the overwrite guard
- `fresh` refusing v1/existing folders, `--check` writing nothing, and a small fresh split (`--image-limit 4`)
  run through the harness with hashes in the meta
- v1 and v2 side by side in report and summary
- the own-photo fixture: 2 synthetic page images (one with GPS EXIF and an orientation flag, one PNG) plus 1 dark
  bad photo, generated at test time. Its tests cover template parsing and errors, validator cleaning, validator
  errors and refusal inside the repo, `--init`, and `image_lines`, `verifier`, `failures` and `report` on both
  the raw and the clean folder.

Full suite (`uv run pytest tests`): all pass. The count rose from 2503 to about 2570, because other agents added
tests to `src/` in parallel. During one run, 3 pipeline tests failed while another agent was editing
`src/stepcheck/pipeline.py`; they passed on the next run.

Side observation: `python -m evals.harness.summary` on the v1 results now gives slightly different
`transcription_parse_equal` values than the committed `summary.json`. That metric calls the product's math parser,
which is being changed in `src/` in parallel; the selection and labelling code in this change does not touch it.

## How to generate the fresh split (lead, after the code freeze)

Use a seed nobody has seen. The first command is optional; the second takes about 40 s with 4 workers and needs
no model:

```
uv run python -m evals.gen.fresh --seed <SECRET_SEED> --name heldout2 --check
uv run python -m evals.gen.fresh --seed <SECRET_SEED> --name heldout2 --workers 4
```

This writes `evals/data/heldout2/`. Read its `README.md` (seed, generator version, style table). Do not look at
individual cases before the runs below.

## How to run each suite on it

Each suite is one run, serial, against the local model. Results go to `evals/results/v2/*__test__heldout2*.jsonl`.
Add `--resume` after an interruption.

```
D="--split test --data-dir evals/data/heldout2"
uv run python -m evals.harness run --suite verifier        $D
uv run python -m evals.harness run --suite llm_only_direct $D
uv run python -m evals.harness run --suite llm_only_cot    $D
uv run python -m evals.harness run --suite image_lines     $D
uv run python -m evals.harness run --suite image_full      $D
uv run python -m evals.harness run --suite transcription   $D --mode lines
uv run python -m evals.harness run --suite segmentation    $D
uv run python -m evals.harness run --suite image_lines     $D --images study
uv run python -m evals.harness run --suite llm_only_cot    $D --think --limit 60          # now 34 wrong / 26 correct
uv run python -m evals.harness run --suite image_lines     $D --limit 10 --repeats 3      # now 5 wrong / 5 correct
uv run python -m evals.harness report --results-dir evals/results/v2 --headline-split test@heldout2
uv run python -m evals.harness report --also evals/results/v2          # v1 and v2 side by side
uv run python -m evals.harness.summary --also evals/results/v2
```

The `--think` run on test prints the held-out warning. That is expected, and the run is flagged in its meta. The
failures suites are not part of the fresh split: its folder has no `images/failures/`. Re-run them on the v1 data
if needed, with the output going to `evals/results/v2/`.

## Own photos

When the owner has a folder, use the commands in `docs/OWN_PHOTOS.md` sections 4-5: run
`validate_own_photos.py`, then `image_lines`, `failures` and `verifier` with `--split own --data-dir
<folder>/clean`, then `report --results-dir evals/results/v2 --headline-split own`.
