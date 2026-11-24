"""Idle-model latency through the product pipeline (rubric A1/R2 evidence), measured in-process.

`warm` phase: one warm-up typed request, N typed requests (dev error cases, so each includes the
leak-guarded hint call), one warm-up photo request, N photo requests (dev primary images, mode=lines,
want_hint on: the API defaults). `cold` phase: one photo request while the model is NOT loaded in Ollama
(run `ollama stop <model>` first; the script refuses otherwise). Only the dev split is used. Requests run
strictly one after another; every row records which models Ollama had loaded just before the call.

    uv run python -m evals.harness.latency --phase warm --n 10
    ollama stop gemma4:12b && uv run python -m evals.harness.latency --phase cold
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from evals.harness import standins, suites
from evals.harness.cli import V2_RESULTS_DIR, round_robin_limit
from evals.harness.data import DEFAULT_DATA_DIR, Case, ImageItem, harness_fingerprint, load_image_items, rel, select_cases
from evals.harness.runner import append_row

SUITE = "latency_idle"


@dataclass(frozen=True)
class Plan:
    warm_typed: Case
    typed: list[Case]
    warm_photo: ImageItem
    photos: list[ImageItem]
    cold_photo: ImageItem


def plan(data_dir: Path, n: int) -> Plan:
    """Deterministic dev-split picks: round-robin over categories; warm-up and cold items are distinct."""
    errs = [c for c in select_cases("dev", data_dir) if c.has_error]
    typed = round_robin_limit(errs, n + 1, lambda c: c.category)
    imgs = [it for it in load_image_items("dev", data_dir) if it.primary]
    photos = round_robin_limit(imgs, n + 2, lambda it: it.case.category)
    if len(typed) < n + 1 or len(photos) < n + 2:
        raise SystemExit(f"not enough dev items for n={n}")
    return Plan(typed[0], typed[1:], photos[0], photos[1:n + 1], photos[n + 1])


async def loaded_models(host: str) -> list[str] | None:
    """Models Ollama has in memory right now (GET /api/ps); None when Ollama cannot be asked."""
    import httpx

    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            r = await client.get(f"{host}/api/ps")
            return [str(m.get("name")) for m in r.json().get("models", [])]
    except Exception:  # noqa: BLE001 - a probe only
        return None


def _install_dry_run(case: Case, key: str) -> None:
    from stepcheck.providers import FakeProvider, set_provider_override

    standins.set_page(suites.page_for(case, key, 0, simulate_page_noise=False))
    set_provider_override("vision", standins.dry_run_vision_provider())
    set_provider_override("text", FakeProvider(default="[dry-run hint] Look again at this step.",
                                               model="dry-run-fake-text"))


async def one_call(pipeline: Any, kind: str, item: Case | ImageItem, *, dry_run: bool, host: str) -> dict:
    """Run one product request and return its result row."""
    from stepcheck.schemas import StepIn

    case = item if isinstance(item, Case) else item.case
    key = case.id if isinstance(item, Case) else item.key
    if dry_run:
        _install_dry_run(case, key)
    before = None if dry_run else await loaded_models(host)
    t0 = time.perf_counter()
    if isinstance(item, Case):
        rep = await pipeline.verify_steps([StepIn(text=s) for s in case.steps], problem=None, want_hint=True)
    else:
        rep = await pipeline.analyze_image(item.path.read_bytes(), mode="lines", want_hint=True)
    latency = time.perf_counter() - t0
    row = {"suite": SUITE, "key": f"{kind}:{key}", "kind": kind, "case_id": case.id, "split": case.split,
           "category": case.category, "n_steps": len(case.steps), "latency_s": latency,
           "timings_ms": dict(rep.timings_ms), "status": rep.status, "first_error_index": rep.first_error_index,
           "hint_source": rep.hint.source if rep.hint else None,
           "models": [m.model_dump() for m in rep.models], "models_loaded_before": before,
           "dry_run": dry_run, "harness_version": harness_fingerprint(),
           "ts": datetime.now(UTC).isoformat(timespec="seconds")}
    if isinstance(item, ImageItem):
        row.update({"image": rel(item.path), "style": item.style, "n_lines_read": len(rep.steps)})
    return row


async def run(phase: str, n: int, out: Path, data_dir: Path, dry_run: bool) -> list[dict]:
    from stepcheck import pipeline
    from stepcheck.config import get_settings
    from stepcheck.providers import set_provider_override

    s = get_settings()
    p = plan(data_dir, n)
    if phase == "cold" and not dry_run:
        loaded = await loaded_models(s.ollama_host)
        if loaded is None or any(name.split(":")[0] == s.vision_model.split(":")[0] for name in loaded):
            raise SystemExit(f"cold phase needs the model unloaded (Ollama reports {loaded}); run "
                             f"`ollama stop {s.vision_model}` first")
    calls: list[tuple[str, Case | ImageItem]]
    if phase == "warm":
        calls = ([("warmup_typed", p.warm_typed)] + [("typed", c) for c in p.typed]
                 + [("warmup_photo", p.warm_photo)] + [("photo", it) for it in p.photos])
    else:
        calls = [("cold_photo", p.cold_photo)]
    rows = []
    if not dry_run:
        await pipeline.startup()  # the API server does this at boot, before any request
    try:
        for kind, item in calls:
            row = await one_call(pipeline, kind, item, dry_run=dry_run, host=s.ollama_host)
            append_row(out, row)
            rows.append(row)
            print(f"{kind:13s} {row['case_id']:10s} {row['latency_s']:7.2f}s {row['status']} "
                  f"{row['timings_ms']}", file=sys.stderr, flush=True)
    finally:
        if not dry_run:
            await pipeline.shutdown()
        set_provider_override("vision", None)
        set_provider_override("text", None)
        standins.set_page(None)
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m evals.harness.latency", description=__doc__.split("\n")[0])
    ap.add_argument("--phase", choices=("warm", "cold"), default="warm")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--out", type=Path, default=V2_RESULTS_DIR / "latency__idle.jsonl")
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--dry-run", action="store_true", help="FakeProviders instead of Ollama (tests)")
    a = ap.parse_args(argv)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    asyncio.run(run(a.phase, a.n, a.out, a.data_dir, a.dry_run))
    print(f"appended to {rel(a.out)}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
