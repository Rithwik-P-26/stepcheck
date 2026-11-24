"""StepCheck evaluation harness: `uv run python -m evals.harness {run,report} --help`.

Typical use (dev split for any selection; run the chosen configuration on test once):
    uv run python -m evals.harness run --suite verifier --split dev
    uv run python -m evals.harness run --suite llm_only_direct --split dev --limit 60
    uv run python -m evals.harness run --suite image_lines --split test --resume
    uv run python -m evals.harness run --suite image_lines --split test --data-dir evals/data/heldout2
    uv run python -m evals.harness run --suite image_lines --split own --data-dir <own-photo folder>/clean
    uv run python -m evals.harness report --results-dir evals/results/v2
    uv run python -m evals.harness report --also evals/results/v2      # v1 and v2 side by side
Add `--dry-run` to exercise everything without a live model (FakeProviders + stand-ins).

Results convention (harness v2, docs/devlog/eval-hygiene.md): new runs write to evals/results/v2/ by default; the
v1 files directly in evals/results/ are frozen and never written by default. Rows carry `results_version` and,
on data other than evals/data, `data_tag` (e.g. `heldout2`, `own`); reports label such rows `<split>@<tag>`.
`--limit` is stratified by label (and by handwriting style for images); `--limit-order legacy` reproduces the
v1 subsets.
"""
