"""CLI: render SYNTHETIC handwritten pages for the eval set.

    uv run python -m evals.render --split dev|test|all [--limit N] [--out evals/data/images]
        [--style-allocation auto|balanced|legacy]

Style allocation `auto` (default): `legacy` when writing the v1 image folder evals/data/images (that is the
allocation those files were rendered with, so a re-render reproduces them), `balanced` (style independent of
label) anywhere else. A fresh held-out split is made with `python -m evals.gen.fresh` (cases + images).

Writes `<out>/<id>__<style>.jpg`, the manifest (default `evals/data/images_manifest.jsonl` when --out is the
default directory, else `<out>/images_manifest.jsonl`), failure images in `<out>/failures/` and
`<out>/preview_sheet.jpg`. A full run (split all, no limit) rewrites the manifest and deletes stale page
images; partial runs merge into the existing manifest.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

from evals.render.dataset import (
    DEFAULT_CASES,
    DEFAULT_MANIFEST,
    DEFAULT_OUT,
    DEFAULT_SEED,
    DEMO_CASES,
    STYLE_ALLOCATIONS,
    load_cases,
    plan_jobs,
    render_jobs,
    write_manifest,
)
from evals.render.failures import generate_failures
from evals.render.mathparse import parse_latex, unknown_commands
from evals.render.preview import contact_sheet

log = logging.getLogger("evals.render")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m evals.render", description=__doc__.split("\n")[0])
    ap.add_argument("--split", choices=["dev", "test", "all"], default="all")
    ap.add_argument("--limit", type=int, default=None, help="render at most N image cases (in id order)")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    ap.add_argument("--manifest", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--demo", action="store_true", help="use the built-in demo cases instead of --cases")
    ap.add_argument("--no-failures", action="store_true")
    ap.add_argument("--no-preview", action="store_true")
    ap.add_argument("--style-allocation", choices=("auto", *STYLE_ALLOCATIONS), default="auto",
                    help="auto: legacy for the v1 folder evals/data/images, balanced elsewhere")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    if args.demo:
        cases = DEMO_CASES
    elif args.cases.exists():
        cases = load_cases(args.cases)
    else:
        log.error("cases file %s not found (use --demo to render built-in examples)", args.cases)
        return 2
    out: Path = args.out
    manifest = args.manifest or (DEFAULT_MANIFEST if out.resolve() == DEFAULT_OUT.resolve() else out / "images_manifest.jsonl")

    bad = {c["id"]: unknown_commands(parse_latex(s)) for c in cases if c.get("image") for s in c["steps"]}
    bad = {k: v for k, v in bad.items() if v}
    if bad:
        log.warning("unknown LaTeX commands (rendered as plain letters): %s", bad)

    allocation = args.style_allocation
    if allocation == "auto":
        allocation = "legacy" if out.resolve() == DEFAULT_OUT.resolve() else "balanced"
    if out.resolve() == DEFAULT_OUT.resolve() and allocation != "legacy":
        log.error("evals/data/images holds the v1 renders (legacy allocation); a %s render would overwrite them. "
                  "Use --out for a new folder, or python -m evals.gen.fresh for a fresh split.", allocation)
        return 2
    log.info("style allocation: %s", allocation)
    jobs = plan_jobs(cases, args.seed, split=args.split, limit=args.limit, allocation=allocation)
    t0 = time.time()
    entries = render_jobs(jobs, out, args.seed, workers=args.workers)
    full = args.split == "all" and args.limit is None
    rows = write_manifest(entries, manifest, merge=not full)
    if full:
        keep = {Path(e["path"]).name for e in rows}
        for p in out.glob("*__*.jpg"):
            if p.name not in keep:
                p.unlink()
    log.info("rendered %d images (%d cases) in %.1fs -> %s", len(entries), sum(j.primary for j in jobs),
             time.time() - t0, manifest)
    if not args.no_failures:
        fails = generate_failures(out / "failures", args.seed)
        log.info("wrote %d failure images -> %s", len(fails), out / "failures")
    if not args.no_preview and rows:
        sheet = contact_sheet(rows, out / "preview_sheet.jpg")
        log.info("contact sheet -> %s", sheet)
    return 0


if __name__ == "__main__":
    sys.exit(main())
