"""CLI: uv run python -m evals.gen --out evals/data/cases.jsonl --seed 20261122

`--check` generates and validates in memory and writes nothing. An existing output file is only replaced
when the new content is identical (the documented v1 regeneration) or with `--force`, so a different seed
can never silently overwrite evals/data/cases.jsonl. A fresh held-out split (cases + images in a new folder)
is made with `python -m evals.gen.fresh`.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

from evals.gen.generate import generate, stats
from evals.gen.validate import validate_cases


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate the synthetic StepCheck eval cases.")
    ap.add_argument("--out", default="evals/data/cases.jsonl")
    ap.add_argument("--seed", type=int, default=20261122)
    ap.add_argument("--stats", default="evals/data/stats.json")
    ap.add_argument("--check", action="store_true", help="generate and validate only; write nothing")
    ap.add_argument("--force", action="store_true", help="replace an existing, different output file")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    t0 = time.time()
    cases, rejects = generate(args.seed)
    bad = validate_cases(cases)
    for cid, why in bad:
        sys.stderr.write(f"INVALID {cid}: {why}\n")
    if bad:
        sys.stderr.write(f"{len(bad)} invalid cases: nothing written\n")
        return 1
    out = Path(args.out)
    text = "".join(json.dumps(c, ensure_ascii=False) + "\n" for c in cases)
    st = stats(cases, rejects, args.seed)
    st["validator_invalid"] = 0
    if args.check:
        n_err = sum(c["label"]["has_error"] for c in cases)
        logging.info("check only: %d cases (%d correct, %d with one mistake), 0 invalid; nothing written",
                     len(cases), len(cases) - n_err, n_err)
        return 0
    for path, new in ((out, text), (Path(args.stats), json.dumps(st, indent=2) + "\n")):
        if path.exists() and path.read_text() != new and not args.force:
            sys.stderr.write(f"{path} exists with different content: refusing to overwrite it (pass --force, "
                             "or write a fresh split to a new folder with python -m evals.gen.fresh)\n")
            return 2
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    Path(args.stats).write_text(json.dumps(st, indent=2) + "\n")
    n_err = sum(c["label"]["has_error"] for c in cases)
    logging.info(
        "wrote %d cases (%d correct, %d with one mistake; dev %d / test %d; image %d) to %s in %.0fs; "
        "independent validator: 0 invalid",
        len(cases), len(cases) - n_err, n_err, st["dev"]["cases"], st["test"]["cases"],
        st["all"]["image"], out, time.time() - t0,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
