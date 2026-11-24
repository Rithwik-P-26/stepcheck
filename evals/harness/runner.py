"""Run loop: serial execution, per-case timeout, one JSONL row appended per case, resumable.

Design rules (SPEC section 1): the local model is one shared resource, so items run strictly one
after another (never concurrent model calls); every finished item is flushed to disk immediately so
an interrupted run loses at most the item in flight; `--resume` skips keys already in the file.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import platform
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TextIO

from evals.harness import prompts, suites
from evals.harness.data import data_fingerprint, harness_fingerprint, rel, rel_data_dir

log = logging.getLogger(__name__)

PIPELINE_SUITES = ("verifier", "image_lines", "image_full", "failures", suites.INJECTED_SUITE)
MODEL_ROLE = {"llm_only_direct": "text", "llm_only_cot": "text", "image_lines": "vision", "image_full": "vision",
              "transcription": "vision"}


@dataclass
class Resolved:
    pipeline: Any
    impl: dict[str, str] = field(default_factory=dict)


def _try_import(name: str) -> tuple[Any, str]:
    import importlib

    try:
        return importlib.import_module(name), ""
    except ImportError as exc:
        return None, f"{type(exc).__name__}: {exc}"


def resolve(suite: str, dry_run: bool, *, model: str | None) -> Resolved:
    """Pick real components where they exist; stand-ins only in dry-run mode."""
    impl: dict[str, str] = {}
    pipeline = None
    if suite in PIPELINE_SUITES:
        mod, why = _try_import("stepcheck.pipeline")
        if mod is not None:
            pipeline, impl["pipeline"] = mod, "real"
        elif dry_run:
            from evals.harness.standins import StandinPipeline

            pipeline, impl["pipeline"] = StandinPipeline(), "standin"
            log.warning("stepcheck.pipeline unavailable (%s): dry run uses the stand-in pipeline", why)
        else:
            raise suites.HarnessError(f"stepcheck.pipeline is not available yet ({why}); it is written in wave 2. "
                                      "Use --dry-run to exercise the harness with stand-ins.")
    if suite in ("segmentation", "transcription"):
        seg, why_v = _try_import("stepcheck.vision.segment")
        pre, why_p = _try_import("stepcheck.vision.preprocess")
        impl["vision"] = "real" if seg is not None and pre is not None else "standin"
        if impl["vision"] == "standin" and not dry_run:
            raise suites.HarnessError(f"stepcheck.vision is not available yet ({why_v or why_p}).")
    if suite == "transcription":
        tr, why_t = _try_import("stepcheck.transcribe.transcribe")
        impl["transcribe"] = "real" if tr is not None else "standin"
        if impl["transcribe"] == "standin" and not dry_run:
            raise suites.HarnessError(f"stepcheck.transcribe is not available yet ({why_t}).")
    if dry_run:
        impl["providers"] = "fake (dry-run, no live model)"
    elif suite in MODEL_ROLE or suite in PIPELINE_SUITES:
        from stepcheck.config import get_settings

        s = get_settings()
        impl["providers"] = f"ollama text={s.text_model} vision={s.vision_model}"
    return Resolved(pipeline, impl)


def install_dry_run_providers(suite: str) -> None:
    """In dry-run mode every model role is a FakeProvider, so nothing can reach Ollama."""
    from stepcheck.providers import FakeProvider, set_provider_override

    from evals.harness import standins

    set_provider_override("vision", standins.dry_run_vision_provider())
    if suite == "llm_only_direct":
        set_provider_override("text", standins.dry_run_judge_provider("direct"))
    elif suite == "llm_only_cot":
        set_provider_override("text", standins.dry_run_judge_provider("cot"))
    else:
        set_provider_override("text", FakeProvider(default="[dry-run hint] Look again at how this step was formed.",
                                                   model="dry-run-fake-text"))


async def check_model(suite: str) -> str:
    """Probe the model this suite needs; raise HarnessError with a clear message when it is down."""
    role = MODEL_ROLE.get(suite)
    if role is None:
        return ""
    from stepcheck.providers import get_provider

    provider = get_provider(role)  # type: ignore[arg-type]
    health = await provider.health()
    if not health.available:
        raise suites.HarnessError(f"{role} model {health.model!r} is not available: {health.detail}")
    return health.model


# ---- result file I/O -------------------------------------------------------------------------


def load_done_keys(path: Path) -> set[str]:
    """Keys already present in a result file; a torn last line (interrupted write) is ignored."""
    done: set[str] = set()
    if not path.is_file():
        return done
    with path.open(encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                done.add(json.loads(line)["key"])
            except (json.JSONDecodeError, KeyError):
                log.warning("%s:%d: unreadable row ignored (interrupted write?)", rel(path), n)
    return done


def _ensure_trailing_newline(path: Path) -> None:
    if path.is_file() and path.stat().st_size > 0:
        with path.open("rb") as fh:
            fh.seek(-1, os.SEEK_END)
            last = fh.read(1)
        if last != b"\n":
            with path.open("a", encoding="utf-8") as fh:
                fh.write("\n")


def append_row(path: Path, row: dict) -> None:
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def meta_path(out: Path) -> Path:
    return out.with_name(out.name.removesuffix(".jsonl") + ".meta.json")


def write_meta(out: Path, meta: dict) -> None:
    p = meta_path(out)
    p.write_text(json.dumps(meta, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")


def base_meta(args: Any, suite_name: str, impl: dict[str, str], data_dir: Path, command: str) -> dict:
    from stepcheck.config import get_settings

    s = get_settings()
    meta = {
        "suite": suite_name,
        "split": args.split,
        "command": command,
        "dry_run": bool(args.dry_run),
        "seed": args.seed,
        "limit": args.limit,
        "limit_order": getattr(args, "limit_order", None) if args.limit is not None else None,
        "repeats": args.repeats,
        "model_override": args.model,
        "think": bool(args.think),
        "want_hint": bool(args.want_hint),
        "mode": args.mode,
        "images": args.images,
        "failures_set": getattr(args, "failures_set", "synthetic") if suite_name == "failures" else None,
        "case_timeout_s": args.case_timeout,
        "impl": impl,
        "settings": {"text_model": s.text_model, "vision_model": s.vision_model, "llm_timeout_s": s.llm_timeout_s,
                     "llm_retries": s.llm_retries, "step_check_timeout_s": s.step_check_timeout_s,
                     "max_image_side": s.max_image_side},
        "data_dir": rel_data_dir(data_dir),
        "data_hashes": data_fingerprint(data_dir),
        "harness_version": harness_fingerprint(),
        "python": platform.python_version(),
        "platform": f"{platform.system()} {platform.machine()}",
        "tuning_flags_on_heldout": args.split in ("test", "all") and bool(args.model or args.think),
        "sessions": [],
    }
    if suite_name.startswith("llm_only"):
        meta["prompt_templates"] = prompts.prompt_templates()
        meta["llm_only_retry_policy"] = ("provider re-asks once on malformed JSON; harness re-asks once on a "
                                         "valid-JSON answer with an out-of-range index")
    return meta


# ---- the loop --------------------------------------------------------------------------------


@dataclass
class RunStats:
    total: int = 0
    skipped_existing: int = 0
    done: int = 0
    outcomes: Counter = field(default_factory=Counter)
    interrupted: bool = False


def _progress_label(row: dict) -> str:
    for k in ("outcome", "passed", "mean_iou"):
        if k in row and row[k] is not None:
            v = row[k]
            return f"{k}={v:.2f}" if isinstance(v, float) else f"{k}={v}"
    return row.get("skipped") or row.get("error_code") or "ok"


async def run_items(
    items: list[tuple[str, int, Any]],
    runner: suites.Runner,
    ctx: suites.Ctx,
    out: Path,
    *,
    common: dict,
    timeout_s: float,
    resume: bool,
    stream: TextIO = sys.stderr,
) -> RunStats:
    """Run (key, repeat, item) triples one at a time and append a row per item to `out`."""
    stats = RunStats(total=len(items))
    done = load_done_keys(out) if resume else set()
    _ensure_trailing_newline(out)
    width = len(str(len(items)))
    for n, (key, repeat, item) in enumerate(items, 1):
        if key in done:
            stats.skipped_existing += 1
            continue
        t0 = time.perf_counter()
        try:
            row = await asyncio.wait_for(runner(item, ctx), timeout=timeout_s)
        except TimeoutError:
            row = suites.timeout_row(item, ctx.suite, timeout_s)
        except (asyncio.CancelledError, KeyboardInterrupt):
            raise
        except Exception as exc:  # a crash in the code under test is a result, not a harness failure
            log.exception("item %s raised", key)
            row = suites.exception_row(item, ctx.suite, exc, time.perf_counter() - t0)
        row = {"suite": ctx.suite, "key": key, "repeat": repeat, **common, **row,
               "ts": datetime.now(UTC).isoformat(timespec="seconds")}
        append_row(out, row)
        stats.done += 1
        label = _progress_label(row)
        stats.outcomes[label] += 1
        lat = row.get("latency_s")
        lat_s = f"{lat:6.2f}s" if isinstance(lat, (int, float)) else "     -"
        print(f"[{n:>{width}}/{len(items)}] {ctx.suite} {key}  {label}  {lat_s}", file=stream, flush=True)
    return stats
