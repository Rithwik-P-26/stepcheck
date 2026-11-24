"""Command line: `uv run python -m evals.harness {run,report} ...` (see `--help`)."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import shlex
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from evals.harness import suites
from evals.harness.data import (
    DEFAULT_DATA_DIR,
    FAILURE_SETS,
    REPO_ROOT,
    SPLITS,
    Case,
    DataMissing,
    ImageItem,
    data_tag_for,
    is_default_data_dir,
    load_failure_items,
    load_image_items,
    rel,
    select_cases,
)
from evals.harness.runner import (
    base_meta,
    check_model,
    install_dry_run_providers,
    meta_path,
    resolve,
    run_items,
    write_meta,
)
from evals.harness.select import LIMIT_ORDERS, round_robin_limit, selection_summary, stratified_limit

__all__ = ["main", "round_robin_limit", "stratified_limit", "load_items", "default_out", "build_parser"]

log = logging.getLogger("evals.harness")

DEFAULT_RESULTS_DIR = REPO_ROOT / "evals" / "results"  # v1 result files (frozen; `report` reads this by default)
V2_RESULTS_DIR = DEFAULT_RESULTS_DIR / "v2"  # where `run` writes new result files by default (harness v2)
RESULTS_VERSION = "v2"

HELDOUT_WARNING = """
!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
!!  WARNING: --split {split} with {flags}.
!!  The test split is HELD OUT. Choosing a model or prompt setting by looking at test
!!  results is tuning on the test set and invalidates the A1/A2/A3 numbers.
!!  Select on --split dev, then run the chosen configuration on test exactly once.
!!  (This run is allowed but is flagged in the result metadata.)
!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
"""


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m evals.harness", description="StepCheck evaluation harness")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run one suite and append per-case rows to a JSONL file")
    r.add_argument("--suite", required=True, choices=suites.SUITES)
    r.add_argument("--split", default="dev", choices=SPLITS)
    r.add_argument("--limit", type=int,
                   help="run a deterministic subset of N items (see --limit-order)")
    r.add_argument("--limit-order", choices=LIMIT_ORDERS, default="stratified",
                   help="stratified (default): keeps the split's share of correct / wrong solutions and spreads "
                        "styles, categories and error types; legacy: the v1 round-robin over categories in id "
                        "order (reproduces the v1 result files; on the v1 test split it picks only correct "
                        "solutions for N <= 105)")
    r.add_argument("--model", help="model name for this run (sets STEPCHECK_TEXT_MODEL and STEPCHECK_VISION_MODEL)")
    r.add_argument("--out", type=Path,
                   help="result file (default <results-dir>/<suite>__<split>[__<data tag>][...].jsonl)")
    r.add_argument("--results-dir", type=Path, default=V2_RESULTS_DIR,
                   help="folder for the default --out (default evals/results/v2; the v1 files in evals/results "
                        "are never written by default)")
    r.add_argument("--resume", action="store_true", help="skip items already in --out")
    r.add_argument("--overwrite", action="store_true", help="delete an existing --out first")
    r.add_argument("--dry-run", action="store_true", help="no live model: FakeProviders + stand-ins where needed")
    r.add_argument("--synthetic-data", action="store_true",
                   help="use the harness's tiny built-in synthetic data set (written to a temp dir)")
    r.add_argument("--inject-faults", action="store_true", help="failures suite: injected model faults instead")
    r.add_argument("--failures-set", choices=FAILURE_SETS, default="synthetic",
                   help="failures suite: synthetic bad inputs (images/failures) or the real photos in real/failures")
    r.add_argument("--mode", choices=("lines", "full"), default="lines", help="transcription suite mode")
    r.add_argument("--think", action="store_true", help="llm_only_cot: enable the model's thinking mode")
    r.add_argument("--want-hint", action="store_true", help="image suites: also generate hints (slower)")
    r.add_argument("--images", choices=("primary", "all", "study"),
                   help="synthetic images: one primary render per case, also the style-study re-renders (all), or "
                        "only the re-renders (study) (default: primary for model-backed suites, all for segmentation)")
    r.add_argument("--repeats", type=int, default=1, help="run every item N times (consistency check)")
    r.add_argument("--case-timeout", type=float, help="per-item wall-clock limit in seconds")
    r.add_argument("--seed", type=int, default=0, help="seed for dry-run stand-in noise")
    r.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR,
                   help="data folder: evals/data (default), a fresh split such as evals/data/heldout2, or, with "
                        "--split own, the owner's own-photo folder (docs/OWN_PHOTOS.md)")
    r.add_argument("--data-tag", help="label for the data in result rows and file names (default: the folder name "
                                      "below evals/data, 'own' for --split own, none for evals/data)")
    r.add_argument("-v", "--verbose", action="store_true")

    rep = sub.add_parser("report", help="merge result files into REPORT.md with tables and charts")
    rep.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    rep.add_argument("--also", type=Path, action="append", default=[], metavar="DIR",
                     help="also read the result files in DIR (e.g. evals/results/v2) and show them side by side: "
                          "their split is labelled <split>@<data tag>, or <split>@<DIR name> on the default data")
    rep.add_argument("--headline-split", help="split label for the breakdown sections (default: test, dev, ...)")
    rep.add_argument("--out", type=Path,
                     help="default: <results-dir>/REPORT.md, or <first --also DIR>/REPORT_side_by_side.md")
    rep.add_argument("--seed", type=int, default=0, help="bootstrap seed")
    rep.add_argument("--n-boot", type=int, default=2000)
    rep.add_argument("--include-dry-run", action="store_true", help="also include dry-run rows next to real ones")
    rep.add_argument("--case-ids", help="comma-separated case ids for the R2 case table")
    rep.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    rep.add_argument("-v", "--verbose", action="store_true")
    return p


def _slug(s: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-." else "-" for ch in s).strip("-")


def default_out(args: argparse.Namespace, suite_name: str) -> Path:
    failure_set = getattr(args, "failures_set", "synthetic")
    if suite_name.startswith("failures"):
        parts = [suite_name, f"{failure_set}-failures" if failure_set != "synthetic" and suite_name == "failures"
                 else "failures"]
    else:
        parts = [suite_name, args.split]
    tag = getattr(args, "data_tag_resolved", None)
    if tag and tag != args.split and tag not in parts[1]:
        parts.append(_slug(tag))
    if args.model:
        parts.append(_slug(args.model))
    if args.think:
        parts.append("think")
    if suite_name == "transcription":
        parts.append(args.mode)
    if args.images == "study":
        parts.append("study")
    if args.limit is not None and not suite_name.startswith("failures"):
        parts.append(f"limit{args.limit}" + ("-legacy" if getattr(args, "limit_order", "") == "legacy" else ""))
    if args.repeats > 1:
        parts.append(f"x{args.repeats}")
    if args.dry_run:
        parts.append("dryrun")
    return Path(getattr(args, "results_dir", None) or V2_RESULTS_DIR) / ("__".join(parts) + ".jsonl")


def limit_cases(items: list[Case], limit: int | None, order: str = "stratified") -> list[Case]:
    """`--limit` on typed cases: stratified by label over category, error type, difficulty (or legacy)."""
    if order == "legacy":
        return round_robin_limit(items, limit, lambda c: c.category)
    return stratified_limit(items, limit, key=lambda c: c.id, label=lambda c: c.has_error,
                            facets=(lambda c: c.category, lambda c: c.error_type or "", lambda c: c.difficulty))


def limit_images(items: list[ImageItem], limit: int | None, order: str = "stratified") -> list[ImageItem]:
    """`--limit` on images: stratified by label over handwriting style, category, error type (or legacy)."""
    if order == "legacy":
        return round_robin_limit(items, limit, lambda it: it.case.category)
    return stratified_limit(items, limit, key=lambda it: it.key, label=lambda it: it.case.has_error,
                            facets=(lambda it: it.style, lambda it: it.case.category,
                                    lambda it: it.case.error_type or ""))


def describe_selection(items: list[Any], args: argparse.Namespace) -> dict:
    """Selection record for the result's .meta.json (mode, counts by label / style / category, key hash)."""
    mode = getattr(args, "limit_order", "stratified")
    if items and isinstance(items[0], Case):
        return selection_summary(items, mode=mode, limit=args.limit, key=lambda c: c.id,
                                 has_error=lambda c: c.has_error, category=lambda c: c.category)
    if items and isinstance(items[0], ImageItem):
        return selection_summary(items, mode=mode, limit=args.limit, key=lambda it: it.key,
                                 has_error=lambda it: it.case.has_error, style=lambda it: it.style,
                                 category=lambda it: it.case.category)
    return selection_summary(items, mode="first-n" if args.limit is not None else mode, limit=args.limit,
                             key=lambda it: str(getattr(it, "key", it)))


def load_items(suite_name: str, args: argparse.Namespace, data_dir: Path) -> list[Any]:
    order = getattr(args, "limit_order", "stratified")
    if suite_name in ("verifier", "llm_only_direct", "llm_only_cot"):
        items: list[Any] = select_cases(args.split, data_dir)
        return limit_cases(items, args.limit, order)
    if suite_name in ("image_lines", "image_full", "segmentation", "transcription"):
        items = load_image_items(args.split, data_dir)
        which = args.images or ("all" if suite_name == "segmentation" else "primary")
        if which == "primary":
            items = [it for it in items if it.primary]
        elif which == "study":  # only the style-study re-renders (same cases drawn in other styles)
            items = [it for it in items if not it.primary]
        return limit_images(items, args.limit, order)
    if suite_name == "failures":
        items = load_failure_items(data_dir, getattr(args, "failures_set", "synthetic"))
        return items[: args.limit] if args.limit else items
    if suite_name == suites.INJECTED_SUITE:
        return list(suites.FAULT_SCENARIOS)
    raise ValueError(suite_name)


def repro_command(args: argparse.Namespace, out: Path) -> str:
    parts = ["uv", "run", "python", "-m", "evals.harness", "run", "--suite", args.suite]
    if args.suite != "failures":
        parts += ["--split", args.split]
    for flag, val in (("--limit", args.limit), ("--model", args.model), ("--case-timeout", args.case_timeout)):
        if val is not None:
            parts += [flag, str(val)]
    if args.limit is not None and args.suite != "failures":
        parts += ["--limit-order", getattr(args, "limit_order", "stratified")]
    if args.suite == "transcription":
        parts += ["--mode", args.mode]
    if args.suite == "failures" and getattr(args, "failures_set", "synthetic") != "synthetic":
        parts += ["--failures-set", args.failures_set]
    if args.images:
        parts += ["--images", args.images]
    if args.repeats != 1:
        parts += ["--repeats", str(args.repeats)]
    if args.seed:
        parts += ["--seed", str(args.seed)]
    for flag, on in (("--think", args.think), ("--want-hint", args.want_hint), ("--inject-faults", args.inject_faults),
                     ("--dry-run", args.dry_run), ("--synthetic-data", args.synthetic_data)):
        if on:
            parts.append(flag)
    if not args.synthetic_data and not is_default_data_dir(args.data_dir):
        try:
            parts += ["--data-dir", Path(args.data_dir).resolve().relative_to(REPO_ROOT).as_posix()]
        except ValueError:
            parts += ["--data-dir", "<data-folder>"]  # a folder outside the repo (e.g. the owner's photos)
    if getattr(args, "data_tag", None):
        parts += ["--data-tag", args.data_tag]
    parts += ["--out", rel(out)]
    return shlex.join(parts)


def _err(msg: str) -> None:
    print(f"error: {msg}", file=sys.stderr)


def cmd_run(args: argparse.Namespace) -> int:
    suite_name = suites.INJECTED_SUITE if args.inject_faults else args.suite
    if args.inject_faults and args.suite != "failures":
        _err("--inject-faults only applies to --suite failures")
        return 2
    if args.repeats < 1:
        _err("--repeats must be >= 1")
        return 2
    if args.limit is not None and args.limit < 1:
        _err("--limit must be >= 1")
        return 2
    if args.suite == "failures" and args.split == "own" and args.failures_set == "synthetic":
        args.failures_set = "own"  # `--suite failures --split own`: the bad photos among the owner's photos
    tuning_flags = [f for f, on in (("--model", args.model), ("--think", args.think)) if on]
    if args.split in ("test", "all") and tuning_flags and suite_name not in ("failures", suites.INJECTED_SUITE):
        print(HELDOUT_WARNING.format(split=args.split, flags=" and ".join(tuning_flags)), file=sys.stderr)
    if args.model:
        os.environ["STEPCHECK_TEXT_MODEL"] = args.model
        os.environ["STEPCHECK_VISION_MODEL"] = args.model

    data_dir = Path(args.data_dir)
    if args.synthetic_data:
        from evals.harness.standins import write_synthetic_data

        data_dir = Path(tempfile.mkdtemp(prefix="stepcheck-synth-"))
        write_synthetic_data(data_dir)
        print(f"using the built-in SYNTHETIC data set ({data_dir.name}, 12 cases)", file=sys.stderr)
    args.data_tag_resolved = None if args.synthetic_data else data_tag_for(data_dir, args.split, args.data_tag)
    try:
        items = load_items(suite_name, args, data_dir)
    except DataMissing as exc:
        if args.split == "real":
            print(f"nothing to do: {exc}", file=sys.stderr)
            return 0
        _err(str(exc))
        return 2
    if not items:
        print(f"nothing to do: no items for suite {suite_name} split {args.split}", file=sys.stderr)
        return 0

    out = Path(args.out) if args.out else default_out(args, suite_name)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and not (args.resume or args.overwrite):
        _err(f"{rel(out)} exists: pass --resume to continue it or --overwrite to start over")
        return 2
    if args.overwrite:
        out.unlink(missing_ok=True)
        meta_path(out).unlink(missing_ok=True)

    try:
        resolved = resolve(suite_name, args.dry_run, model=args.model)
    except suites.HarnessError as exc:
        _err(str(exc))
        return 3

    ctx = suites.Ctx(suite=suite_name, split=args.split, dry_run=args.dry_run, pipeline=resolved.pipeline,
                     impl=resolved.impl, seed=args.seed, think=args.think, want_hint=args.want_hint, mode=args.mode)
    keyed = [(suites.item_key(it) if args.repeats == 1 else f"{suites.item_key(it)}#r{r}", r, it)
             for r in range(args.repeats) for it in items]
    timeout_s = args.case_timeout or suites.DEFAULT_TIMEOUTS_S[suite_name]
    split_label = "n/a" if args.suite == "failures" else args.split
    command = repro_command(args, out)
    mp = meta_path(out)
    meta = json.loads(mp.read_text(encoding="utf-8")) if args.resume and mp.is_file() else base_meta(
        args, suite_name, resolved.impl, data_dir, command)
    meta["split"] = split_label
    session = {"started": datetime.now(UTC).isoformat(timespec="seconds"), "argv": command, "items": len(keyed)}
    meta["sessions"].append(session)
    meta["results_version"] = RESULTS_VERSION
    meta["data_tag"] = args.data_tag_resolved
    meta["limit_order"] = args.limit_order if args.limit is not None else None
    meta["selection"] = describe_selection(items, args)
    common = {"requested_split": split_label, "dry_run": bool(args.dry_run), "impl": resolved.impl,
              "harness_version": meta["harness_version"], "seed": args.seed, "results_version": RESULTS_VERSION}
    if args.data_tag_resolved:
        common["data_tag"] = args.data_tag_resolved
    print(f"suite={suite_name} split={split_label} items={len(keyed)} out={rel(out)} impl={resolved.impl}",
          file=sys.stderr)
    write_meta(out, meta)

    if suite_name == suites.INJECTED_SUITE:
        try:
            image_items = load_image_items("dev", data_dir)
        except DataMissing:
            image_items = []
        img_bytes, lines, source = suites.fault_image(image_items)
        meta["fault_image"] = source

        def runner(sc: Any, c: suites.Ctx) -> Any:
            return suites.run_fault(sc, c, (img_bytes, lines))
    else:
        runner = suites.runner_for(suite_name)

    async def go() -> Any:
        if args.dry_run:
            install_dry_run_providers(suite_name)
        elif suite_name != suites.INJECTED_SUITE:
            session["model_checked"] = await check_model(suite_name)
        # The API server warms the sympy worker at start-up (pipeline.startup); do the same so the first hard
        # step of a run is not checked against a cold worker. Real pipeline only.
        hooks = resolved.pipeline if resolved.impl.get("pipeline") == "real" and not args.dry_run else None
        if hooks is not None and hasattr(hooks, "startup"):
            await hooks.startup()
        try:
            return await run_items(keyed, runner, ctx, out, common=common, timeout_s=timeout_s, resume=args.resume)
        finally:
            if hooks is not None and hasattr(hooks, "shutdown"):
                await hooks.shutdown()

    code = 0
    try:
        stats = asyncio.run(go())
        session.update(done=stats.done, skipped_existing=stats.skipped_existing, outcomes=dict(stats.outcomes))
        print(f"done: {stats.done} new rows, {stats.skipped_existing} already present -> {rel(out)}", file=sys.stderr)
    except suites.HarnessError as exc:
        _err(str(exc))
        session["error"] = str(exc)
        code = 3
    except KeyboardInterrupt:
        session["interrupted"] = True
        print(f"\ninterrupted: finished rows are saved in {rel(out)}; rerun the same command with --resume",
              file=sys.stderr)
        code = 130
    finally:
        session["finished"] = datetime.now(UTC).isoformat(timespec="seconds")
        write_meta(out, meta)
        _clear_overrides()
    return code


def _clear_overrides() -> None:
    try:
        from stepcheck.providers import set_provider_override
    except ImportError:
        return
    set_provider_override("vision", None)
    set_provider_override("text", None)


def cmd_report(args: argparse.Namespace) -> int:
    from evals.harness.report import build_report

    also = [Path(d) for d in args.also]
    if args.out:
        out = Path(args.out)
    else:
        out = (also[0] / "REPORT_side_by_side.md") if also else Path(args.results_dir) / "REPORT.md"
    try:
        build_report(Path(args.results_dir), out, seed=args.seed, n_boot=args.n_boot,
                     include_dry_run=args.include_dry_run,
                     case_ids=[c.strip() for c in args.case_ids.split(",")] if args.case_ids else None,
                     data_dir=Path(args.data_dir), also=also, headline=args.headline_split)
    except FileNotFoundError as exc:
        _err(str(exc))
        return 2
    print(f"wrote {rel(out)}", file=sys.stderr)
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.WARNING,
                        format="%(levelname)s %(name)s: %(message)s")
    return cmd_run(args) if args.cmd == "run" else cmd_report(args)
