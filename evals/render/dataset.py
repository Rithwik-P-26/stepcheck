"""Turns eval cases into SYNTHETIC handwritten page images plus `images_manifest.jsonl`.

* Each `image: true` case gets one primary style by stratified, deterministic assignment. Two allocations:
  `balanced` (default for new renders): style is assigned independently of the label, i.e. within each split
  the correct solutions and the solutions with a mistake are each cycled over the styles (the wrong ones
  ordered by error type, so every error type is spread over styles too), then by category and difficulty.
  `legacy` (the v1 renders in evals/data/images): cases sorted by split/category/difficulty/id, styles cycled
  from a seeded offset per split. Because the generator wrote correct cases first within a category, legacy
  confounds style with label (v1 test: photo 3 correct / 20 wrong, notebook 20 / 3).
* A "style study" of 10 dev + 10 test cases is additionally rendered in all four styles.
* Manifest `line_boxes` / `line_kinds` / `line_texts` list every written line top to bottom,
  headers included; the k-th line whose kind is "math" is `steps[k]`.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from evals.render.page import STYLES, PageLine, RenderResult, render_page


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CASES = REPO_ROOT / "evals" / "data" / "cases.jsonl"
DEFAULT_OUT = REPO_ROOT / "evals" / "data" / "images"
DEFAULT_MANIFEST = REPO_ROOT / "evals" / "data" / "images_manifest.jsonl"
DEFAULT_SEED = 20261122
STUDY_PER_SPLIT = 10

DEMO_CASES: list[dict] = [
    {"id": "demo-lin-01", "split": "dev", "category": "linear_equation", "difficulty": 1,
     "steps": ["2(x+3)=14", "2x+6=14", "2x=8", "x=4"], "image": True},
    {"id": "demo-lin-02", "split": "dev", "category": "linear_equation", "difficulty": 2,
     "steps": ["2(x+3)=14", "2x+3=14", "2x=11", "x=\\frac{11}{2}"], "image": True},
    {"id": "demo-quad-01", "split": "dev", "category": "quadratic_equation", "difficulty": 2,
     "steps": ["x^{2}-5x+6=0", "(x-2)(x-3)=0", "x=2 \\text{ or } x=3"], "image": True},
    {"id": "demo-rad-01", "split": "test", "category": "radicals", "difficulty": 2,
     "steps": ["\\sqrt{12}+\\sqrt{27}", "2\\sqrt{3}+3\\sqrt{3}", "5\\sqrt{3}"], "image": True},
    {"id": "demo-rat-01", "split": "test", "category": "rational_equation", "difficulty": 3,
     "steps": ["\\frac{x+1}{3}-\\frac{x}{2}=1", "2(x+1)-3x=6", "2x+2-3x=6", "-x=4", "x=-4"], "image": True},
    {"id": "demo-ineq-01", "split": "test", "category": "linear_inequality", "difficulty": 2,
     "steps": ["-3x+5\\le 11", "-3x\\le 6", "x\\le -2"], "image": True},
    {"id": "demo-exp-01", "split": "dev", "category": "exponents", "difficulty": 2,
     "steps": ["\\frac{x^{5}\\cdot x^{3}}{x^{2}}", "\\frac{x^{8}}{x^{2}}", "x^{6}"], "image": True},
    {"id": "demo-quad-02", "split": "test", "category": "quadratic_equation", "difficulty": 3,
     "steps": ["x^{2}=9", "x=\\pm 3"], "image": True},
]


def stable_seed(*parts: object) -> int:
    """Deterministic 63-bit seed from arbitrary parts (independent of PYTHONHASHSEED)."""
    h = hashlib.sha256("|".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(h[:8], "big") >> 1


def load_cases(path: Path) -> list[dict]:
    """Read cases.jsonl (one JSON object per line, blank lines ignored)."""
    out = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def image_cases(cases: list[dict], split: str = "all") -> list[dict]:
    sel = [c for c in cases if c.get("image") and (split == "all" or c.get("split") == split)]
    return sorted(sel, key=lambda c: (c.get("split", ""), c["id"]))


def _strata_order(cases: list[dict]) -> list[dict]:
    return sorted(cases, key=lambda c: (str(c.get("category", "")), int(c.get("difficulty", 0) or 0), c["id"]))


STYLE_ALLOCATIONS = ("balanced", "legacy")


def _has_error(c: dict) -> bool:
    return bool((c.get("label") or {}).get("has_error", False))


def _error_type(c: dict) -> str:
    return str((c.get("label") or {}).get("error_type") or "")


def assign_styles(cases: list[dict], seed: int, allocation: str = "legacy") -> dict[str, str]:
    """Deterministic primary style per image case (see module docstring for the two allocations)."""
    if allocation == "balanced":
        return assign_styles_balanced(cases, seed)
    if allocation != "legacy":
        raise ValueError(f"unknown style allocation {allocation!r}")
    out: dict[str, str] = {}
    by_split: dict[str, list[dict]] = defaultdict(list)
    for c in cases:
        by_split[str(c.get("split", ""))].append(c)
    for split, group in sorted(by_split.items()):
        offset = stable_seed(seed, "style-offset", split) % len(STYLES)
        by_cat: dict[str, list[dict]] = defaultdict(list)
        for c in _strata_order(group):
            by_cat[str(c.get("category", ""))].append(c)
        k = offset
        for cat in sorted(by_cat):
            for c in by_cat[cat]:
                out[c["id"]] = STYLES[k % len(STYLES)]
                k += 1
    return out


def assign_styles_balanced(cases: list[dict], seed: int) -> dict[str, str]:
    """Style independent of label: per split, per label group, cycle styles from a seeded offset.

    Correct cases are ordered by (category, difficulty, id) and wrong ones by (error type, category,
    difficulty, id) before cycling, so each style gets within one of the same number of correct and of wrong
    cases, of every category's correct (and wrong) cases, and of every error type."""
    out: dict[str, str] = {}
    groups: dict[tuple[str, bool], list[dict]] = defaultdict(list)
    for c in cases:
        groups[(str(c.get("split", "")), _has_error(c))].append(c)
    for (split, wrong), group in sorted(groups.items()):
        if wrong:
            group = sorted(group, key=lambda c: (_error_type(c), str(c.get("category", "")),
                                                 int(c.get("difficulty", 0) or 0), c["id"]))
        else:
            group = _strata_order(group)
        k = stable_seed(seed, "style-offset-balanced", split, wrong) % len(STYLES)
        for c in group:
            out[c["id"]] = STYLES[k % len(STYLES)]
            k += 1
    return out


def style_balance(cases: list[dict], styles: dict[str, str]) -> dict:
    """Counts of primary styles by split x label and split x error type (for stats.json and tests)."""
    out: dict = {}
    for c in cases:
        if c["id"] not in styles:
            continue
        sp = out.setdefault(str(c.get("split", "")), {"by_label": {}, "by_error_type": {}})
        lab = "with_mistake" if _has_error(c) else "correct"
        st = styles[c["id"]]
        sp["by_label"].setdefault(lab, {s: 0 for s in STYLES})[st] += 1
        if _has_error(c):
            sp["by_error_type"].setdefault(_error_type(c), {s: 0 for s in STYLES})[st] += 1
    for sp in out.values():
        sp["by_error_type"] = dict(sorted(sp["by_error_type"].items()))
    return dict(sorted(out.items()))


def select_style_study(cases: list[dict], seed: int, per_split: int = STUDY_PER_SPLIT) -> set[str]:
    """Pick `per_split` image cases per split, round-robin over categories, covering difficulties."""
    chosen: set[str] = set()
    by_split: dict[str, list[dict]] = defaultdict(list)
    for c in cases:
        by_split[str(c.get("split", ""))].append(c)
    for split, group in sorted(by_split.items()):
        by_cat: dict[str, list[dict]] = defaultdict(list)
        for c in _strata_order(group):
            by_cat[str(c.get("category", ""))].append(c)
        queues = {}
        for cat, lst in by_cat.items():
            rng = np.random.default_rng(stable_seed(seed, "study", split, cat))
            queues[cat] = [lst[i] for i in rng.permutation(len(lst))]
        picked = 0
        while picked < min(per_split, len(group)):
            for cat in sorted(queues):
                if queues[cat] and picked < per_split:
                    chosen.add(queues[cat].pop(0)["id"])
                    picked += 1
    return chosen


# ---- non-math header lines --------------------------------------------------------------------

_NAMES = ["Sam", "Alex P.", "Jordan", "Maya K.", "Chris", "Lee", "Riya", "Tom B.", "Ana", "Kai"]


def _variable(steps: list[str]) -> str:
    """First single-letter variable in the problem line (LaTeX commands and \\text{} skipped)."""
    src = re.sub(r"\\text\{[^}]*\}", " ", steps[0] if steps else "")
    src = re.sub(r"\\[A-Za-z]+", " ", src)
    for ch in src:
        if ch.isalpha():
            return ch
    return "x"


def _instruction(case: dict, rng: np.random.Generator) -> str:
    """A plausible worksheet instruction for the case's category."""
    cat = str(case.get("category", "")).lower()
    steps = case.get("steps", [])
    first = steps[0] if steps else ""
    has_rel = any(op in first for op in ("=", "<", ">", "\\le", "\\ge"))
    v = _variable(steps)
    if "inequal" in cat:
        return str(rng.choice([f"Solve for {v}:", "Solve the inequality", "Solve:"]))
    if has_rel:
        extra = {"quadratic_factoring": "Solve by factoring", "quadratic_formula": "Use the quadratic formula"}
        opts = [f"Solve for {v}:", f"Solve for {v}", "Solve:", f"Find {v}"]
        if cat in extra:
            opts.append(extra[cat])
        return str(rng.choice(opts))
    if "factor" in cat:
        return str(rng.choice(["Factor:", "Factor completely"]))
    if "expand" in cat:
        return str(rng.choice(["Expand:", "Expand and simplify"]))
    if "arith" in cat:
        return str(rng.choice(["Evaluate:", "Calculate", "Simplify:"]))
    if "combine" in cat:
        return str(rng.choice(["Simplify:", "Combine like terms"]))
    return str(rng.choice(["Simplify:", "Simplify"]))


def header_lines(case: dict, rng: np.random.Generator) -> list[str]:
    """0-2 short non-math header lines (name/date, problem number, instruction)."""
    n = int(rng.choice([0, 1, 1, 2], p=[0.35, 0.25, 0.2, 0.2]))
    if n == 0:
        return []
    num = int(rng.integers(1, 25))
    options = [
        lambda: f"Name: {rng.choice(_NAMES)}   Date: {int(rng.integers(1, 13))}/{int(rng.integers(1, 29))}",
        lambda: "Name ________  Date ______",
        lambda: str(rng.choice([f"Q{num}.", f"#{num}", f"Problem {num}", f"HW {int(rng.integers(2, 9))} #{num}",
                                f"Ex {num}b)", f"{num})"])),
        lambda: _instruction(case, rng),
    ]
    if n == 1:
        return [options[int(rng.choice([2, 3, 3, 0]))]()]
    first = options[int(rng.choice([0, 1, 2]))]()
    return [first, _instruction(case, rng)]


def page_lines(case: dict, seed: int) -> list[PageLine]:
    """Header lines (decided once per case, shared by all styles) followed by one line per step."""
    rng = np.random.default_rng(stable_seed(seed, "headers", case["id"]))
    lines = [PageLine("header", h) for h in header_lines(case, rng)]
    lines += [PageLine("math", s) for s in case["steps"]]
    return lines


# ---- rendering + manifest ---------------------------------------------------------------------


@dataclass(frozen=True)
class Job:
    case: dict
    style: str
    primary: bool
    style_study: bool


def render_case(case: dict, style: str, seed: int) -> RenderResult:
    """Render one case in one style (deterministic in case id, style, seed)."""
    return render_page(page_lines(case, seed), style, case_seed=stable_seed(seed, "case", case["id"]),
                       style_seed=stable_seed(seed, "style", case["id"], style))


def rel_path(p: Path) -> str:
    try:
        return p.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return p.resolve().as_posix()


def manifest_entry(job: Job, result: RenderResult, path: Path, seed: int) -> dict:
    case = job.case
    kinds = result.kinds
    strike = result.meta.get("strikethrough_line")
    return {
        "id": case["id"],
        "style": job.style,
        "path": rel_path(path),
        "split": case.get("split"),
        "line_boxes": [{k: round(v, 5) for k, v in b.items()} for b in result.boxes],
        "line_kinds": kinds,
        "line_texts": result.texts,
        "difficulty": case.get("difficulty"),
        "category": case.get("category"),
        "n_steps": len(case["steps"]),
        "primary": job.primary,
        "style_study": job.style_study,
        "font": result.meta["font"],
        "width": result.meta["width"],
        "height": result.meta["height"],
        "strikethrough_line": strike,
        "answer_mark": result.meta.get("answer_mark"),
        "seed": seed,
        "synthetic": True,
    }


def plan_jobs(cases: list[dict], seed: int, split: str = "all", limit: int | None = None,
              allocation: str = "legacy") -> list[Job]:
    """All (case, style) renders: primary style for every image case + 4 styles for the style study."""
    all_img = image_cases(cases, "all")
    styles = assign_styles(all_img, seed, allocation)
    study = select_style_study(all_img, seed)
    sel = image_cases(cases, split)
    if limit is not None:
        sel = sel[:limit]
    jobs = []
    for c in sel:
        primary = styles[c["id"]]
        jobs.append(Job(c, primary, True, c["id"] in study))
        if c["id"] in study:
            jobs.extend(Job(c, s, False, True) for s in STYLES if s != primary)
    return jobs


def _run_job(args: tuple[Job, str, int]) -> dict:
    job, out_dir, seed = args
    result = render_case(job.case, job.style, seed)
    path = Path(out_dir) / f"{job.case['id']}__{job.style}.jpg"
    path.write_bytes(result.jpeg_bytes())
    return manifest_entry(job, result, path, seed)


def render_jobs(jobs: list[Job], out_dir: Path, seed: int, workers: int = 1) -> list[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    args = [(j, str(out_dir), seed) for j in jobs]
    if workers > 1 and len(jobs) > 1:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(max_workers=workers) as ex:
            entries = list(ex.map(_run_job, args, chunksize=2))
    else:
        entries = [_run_job(a) for a in args]
    return entries


def write_manifest(entries: list[dict], path: Path, merge: bool) -> list[dict]:
    """Write the manifest sorted by (split, id, style); merge=True keeps other existing entries."""
    keyed: dict[tuple[str, str], dict] = {}
    if merge and path.exists():
        for e in load_cases(path):
            keyed[(e["id"], e["style"])] = e
    for e in entries:
        keyed[(e["id"], e["style"])] = e
    rows = sorted(keyed.values(), key=lambda e: (str(e.get("split")), e["id"], STYLES.index(e["style"])))
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for e in rows:
            fh.write(json.dumps(e, separators=(",", ":")) + "\n")
    return rows
