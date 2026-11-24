"""Photo-path experiments for the photo-fix work: run the real image pipeline over eval photos, with every
vision/text model reply cached on disk so a re-run after a verification-only change costs no model time.

Rows have the same shape as `evals.harness` image/failure rows (the harness's own scoring code is imported
and reused unchanged), plus `model_calls` (live vs cached calls and seconds) and `latency_est_s` (wall time
plus the recorded latency of cached replies, i.e. what a live run would have taken).

Replies at temperature 0 were byte-identical on repeats in the v1 evaluation (EVALUATION.md 4.5), which is
what makes caching sound. The cache key covers model, system prompt, prompt, JSON schema, temperature,
think flag and the exact image bytes, so a changed crop or prompt is always a live call.

Data rules: only dev / old test / real photos (all DEVELOPMENT data for this work; numbers on them are
tuned-on). Output goes to evals/results/dev_v2/ and never overwrites an existing file unless --resume.

    uv run python docs/experiments/photo-fix/run_photo.py --split dev --tag v2
    uv run python docs/experiments/photo-fix/run_photo.py --split real-failures --tag v2
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))  # evals package (read-only use of its loaders and scorers)

from evals.harness import suites  # noqa: E402
from evals.harness.data import DEFAULT_DATA_DIR, load_failure_items, load_image_items, rel  # noqa: E402

OUT_DIR = REPO / "evals" / "results" / "dev_v2"
CACHE = OUT_DIR / "model_cache.jsonl"
BUDGET_LOG = OUT_DIR / "model_time.jsonl"
SPLITS = ("dev", "test", "real", "real-failures")

log = logging.getLogger("photo-fix")


class CachingProvider:
    """Wraps a real provider; replays a cached reply for an identical request, else calls it live."""

    def __init__(self, inner: Any, cache_path: Path, *, offline: bool = False) -> None:
        self.inner = inner
        self.name = getattr(inner, "name", "ollama")
        self.model = getattr(inner, "model", "")
        self.cache_path = cache_path
        self.offline = offline
        self.store: dict[str, dict] = {}
        if cache_path.is_file():
            for line in cache_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    self.store[row["key"]] = row
        self.reset_counts()

    def reset_counts(self) -> None:
        self.live = 0
        self.cached = 0
        self.live_s = 0.0
        self.cached_s = 0.0
        self.misses_offline = 0

    @staticmethod
    def key(model: str, prompt: str, system: str | None, images: list[bytes] | None, schema: dict | None,
            temperature: float, think: bool) -> str:
        h = hashlib.sha256()
        for part in (model, system or "", prompt, json.dumps(schema, sort_keys=True), repr(float(temperature)),
                     repr(bool(think))):
            h.update(part.encode())
            h.update(b"\x00")
        for img in images or []:
            h.update(hashlib.sha256(img).digest())
        return h.hexdigest()

    async def generate(self, prompt: str, *, system: str | None = None, images: list[bytes] | None = None,
                       json_schema: dict | None = None, temperature: float = 0.0, timeout_s: float | None = None,
                       think: bool = False) -> Any:
        from stepcheck.providers.base import LLMResult, ProviderError

        k = self.key(self.model, prompt, system, images, json_schema, temperature, think)
        hit = self.store.get(k)
        if hit is not None:
            self.cached += 1
            self.cached_s += float(hit["latency_s"])
            return LLMResult(text=hit["text"], model=hit["model"], provider=hit["provider"],
                             latency_s=float(hit["latency_s"]), prompt_tokens=hit.get("prompt_tokens"),
                             completion_tokens=hit.get("completion_tokens"), parsed=hit.get("parsed"))
        if self.offline:
            self.misses_offline += 1
            raise ProviderError("model_unavailable", "offline replay: no cached reply for this request")
        t0 = time.perf_counter()
        res = await self.inner.generate(prompt, system=system, images=images, json_schema=json_schema,
                                        temperature=temperature, timeout_s=timeout_s, think=think)
        self.live += 1
        self.live_s += time.perf_counter() - t0
        row = {"key": k, "text": res.text, "model": res.model, "provider": res.provider, "latency_s": res.latency_s,
               "prompt_tokens": res.prompt_tokens, "completion_tokens": res.completion_tokens, "parsed": res.parsed,
               "ts": datetime.now(UTC).isoformat(timespec="seconds")}
        self.store[k] = row
        with self.cache_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")
        return res

    async def health(self) -> Any:
        return await self.inner.health()


def stratified(items: list[Any], n: int, *, has_error: Any, category: Any) -> list[Any]:
    """Deterministic subset with error and correct items in their overall proportion, categories interleaved."""
    if n >= len(items):
        return items
    err = [it for it in items if has_error(it)]
    ok = [it for it in items if not has_error(it)]
    n_err = round(n * len(err) / len(items))

    def rr(group: list[Any], k: int) -> list[Any]:
        by: dict[str, list[Any]] = {}
        for it in group:
            by.setdefault(category(it), []).append(it)
        out: list[Any] = []
        i = 0
        while len(out) < k and any(i < len(v) for v in by.values()):
            for cat in sorted(by):
                if i < len(by[cat]) and len(out) < k:
                    out.append(by[cat][i])
            i += 1
        return out

    return rr(err, n_err) + rr(ok, n - n_err)


def load(split: str, images: str, n: int | None, keys: list[str] | None) -> list[Any]:
    if split == "real-failures":
        items: list[Any] = load_failure_items(DEFAULT_DATA_DIR, "real")
        return [it for it in items if not keys or it.key in keys]
    items = load_image_items(split, DEFAULT_DATA_DIR)
    if images == "primary":
        items = [it for it in items if it.primary]
    elif images == "study":
        items = [it for it in items if not it.primary]
    if keys:
        items = [it for it in items if it.key in keys]
    if n:
        items = stratified(items, n, has_error=lambda it: it.case.has_error, category=lambda it: it.case.category)
    return sorted(items, key=lambda it: it.key)


async def main_async(args: argparse.Namespace) -> int:
    from stepcheck import pipeline
    from stepcheck.providers import registry

    if args.gate:
        import dataclasses

        from stepcheck import gate

        fields = {f.name: f.type for f in dataclasses.fields(gate.GateConfig)}
        updates: dict[str, Any] = {}
        for part in args.gate.split(","):
            name, value = part.split("=", 1)
            kind = str(fields[name])
            updates[name] = (float(value) if "float" in kind else value if "str" in kind
                             else value.lower() in ("1", "true"))
        gate.CONFIG = dataclasses.replace(gate.GateConfig(), **updates)

    out = Path(args.out) if args.out else OUT_DIR / f"{args.suite}__{args.split}__{args.tag}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done: set[str] = set()
    if out.exists():
        if not args.resume:
            print(f"error: {rel(out)} exists (pass --resume)", file=sys.stderr)
            return 2
        done = {json.loads(line)["key"] for line in out.read_text().splitlines() if line.strip()}
    keys = [k.strip() for k in args.keys.split(",")] if args.keys else None
    items = load(args.split, args.images, args.n, keys)
    inner = registry.get_provider("vision")
    cp = CachingProvider(inner, Path(args.cache), offline=args.offline)
    registry.set_provider_override("vision", cp)  # type: ignore[arg-type]
    registry.set_provider_override("text", cp)  # type: ignore[arg-type]
    if not args.offline:
        health = await inner.health()
        if not health.available:
            print(f"error: model not available: {health.detail}", file=sys.stderr)
            return 3
    await pipeline.startup()
    ctx = suites.Ctx(suite=args.suite, split=args.split, dry_run=False, pipeline=pipeline,
                     impl={"pipeline": "real", "providers": f"ollama vision={cp.model} (cached)"}, want_hint=False)
    total = {"live": 0, "cached": 0, "live_s": 0.0, "cached_s": 0.0, "offline_misses": 0}
    t_run = time.perf_counter()
    try:
        for it in items:
            key = it.key
            if key in done:
                continue
            cp.reset_counts()
            t0 = time.perf_counter()
            if args.split == "real-failures":
                row = await suites.run_failure(it, ctx)
            else:
                row = await suites.run_image(it, ctx, args.mode)
            wall = time.perf_counter() - t0
            row = {"suite": f"{args.suite}", "key": key, "tag": args.tag, "gate": args.gate or "",
                   "requested_split": args.split, **row,
                   "model_calls": {"live": cp.live, "cached": cp.cached, "live_s": round(cp.live_s, 2),
                                   "cached_s": round(cp.cached_s, 2), "offline_misses": cp.misses_offline},
                   "latency_est_s": round(wall + cp.cached_s, 2),
                   "ts": datetime.now(UTC).isoformat(timespec="seconds")}
            with out.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row) + "\n")
            for k_, v in (("live", cp.live), ("cached", cp.cached), ("live_s", cp.live_s),
                          ("cached_s", cp.cached_s), ("offline_misses", cp.misses_offline)):
                total[k_] += v
            print(f"{key}: {row.get('outcome', row.get('got_code'))} live={cp.live} cached={cp.cached} "
                  f"live_s={cp.live_s:.1f}", file=sys.stderr, flush=True)
    finally:
        await pipeline.shutdown()
        registry.set_provider_override("vision", None)
        registry.set_provider_override("text", None)
        if total["live"]:
            with BUDGET_LOG.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"ts": datetime.now(UTC).isoformat(timespec="seconds"), "out": rel(out),
                                     "tag": args.tag, "live_calls": total["live"],
                                     "live_model_s": round(total["live_s"], 1),
                                     "run_wall_s": round(time.perf_counter() - t_run, 1)}) + "\n")
    print(f"done -> {rel(out)}: {json.dumps({k: round(v, 1) for k, v in total.items()})}", file=sys.stderr)
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", required=True, choices=SPLITS)
    p.add_argument("--images", choices=("primary", "study", "all"), default="primary")
    p.add_argument("--mode", choices=("lines", "full"), default="lines")
    p.add_argument("--suite", default="image_lines", help="label written into rows / the default file name")
    p.add_argument("--tag", required=True, help="code version label, e.g. v1 or v2; part of the file name")
    p.add_argument("--n", type=int, help="stratified subset size (errors and correct pages in proportion)")
    p.add_argument("--keys", help="comma-separated item keys")
    p.add_argument("--out", help="output JSONL (default evals/results/dev_v2/<suite>__<split>__<tag>.jsonl)")
    p.add_argument("--cache", default=str(CACHE))
    p.add_argument("--gate", help="gate settings for this run, e.g. second_read=1,min_confidence=0.85 (v2 code only)")
    p.add_argument("--offline", action="store_true", help="never call the model; a cache miss fails that line")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    return asyncio.run(main_async(args))


if __name__ == "__main__":
    raise SystemExit(main())
