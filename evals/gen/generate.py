"""Plan, generate, validate and split the synthetic eval cases (deterministic from one seed)."""

from __future__ import annotations

import logging
import random
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass

from evals.gen import algebra, arith, linear, quadratic
from evals.gen.core import Builder, GenFail
from evals.gen.validate import LabelError, check_case

log = logging.getLogger(__name__)

Template = Callable[[Builder, int], None]


@dataclass(frozen=True)
class Category:
    name: str
    prefix: str
    fn: Template
    errors: dict[str, int]  # error type -> number of cases with that injected mistake


# 15 categories x 24 cases = 360. Each has 11 fully correct + 13 with one mistake (54% / 46% split
# of the whole set is 195 mistakes / 165 correct). Error mix chosen so every ErrorType (except
# "other") appears where it is realistic for that category, as balanced as the categories allow.
CATEGORIES: list[Category] = [
    Category("arithmetic", "ari", arith.arithmetic,
             {"arithmetic_error": 3, "sign_error": 2, "exponent_rule": 4, "fraction_error": 4}),
    Category("combine_like_terms", "clt", algebra.combine_like_terms,
             {"combine_like_terms": 6, "sign_error": 2, "dropped_term": 4, "arithmetic_error": 1}),
    Category("expand", "exp", algebra.expand,
             {"distribution_error": 5, "sign_error": 2, "combine_like_terms": 2, "dropped_term": 3,
              "exponent_rule": 1}),
    Category("linear_one_step", "ls1", linear.one_step,
             {"one_side_only": 5, "sign_error": 2, "arithmetic_error": 3, "fraction_error": 3}),
    Category("linear_two_step", "ls2", linear.two_step,
             {"one_side_only": 4, "sign_error": 2, "arithmetic_error": 2, "fraction_error": 2,
              "distribution_error": 3}),
    Category("linear_both_sides", "lbs", linear.both_sides,
             {"sign_error": 2, "combine_like_terms": 4, "one_side_only": 3, "dropped_term": 4}),
    Category("linear_parentheses", "lpa", linear.with_parens,
             {"distribution_error": 6, "sign_error": 2, "one_side_only": 2, "combine_like_terms": 2,
              "arithmetic_error": 1}),
    Category("linear_fractions", "lfr", linear.with_fractions,
             {"fraction_error": 5, "distribution_error": 4, "one_side_only": 2, "arithmetic_error": 2}),
    Category("quadratic_factoring", "qfa", quadratic.by_factoring,
             {"factoring_error": 6, "sign_error": 2, "root_error": 5}),
    Category("quadratic_formula", "qfo", quadratic.by_formula,
             {"sign_error": 2, "arithmetic_error": 2, "root_error": 4, "fraction_error": 3,
              "exponent_rule": 2}),
    Category("exponent_rules", "exr", algebra.exponents,
             {"exponent_rule": 9, "arithmetic_error": 2, "sign_error": 2}),
    Category("radicals", "rad", algebra.radicals,
             {"root_error": 7, "arithmetic_error": 2, "combine_like_terms": 4}),
    Category("rational_expressions", "rat", algebra.rational,
             {"factoring_error": 5, "fraction_error": 6, "distribution_error": 2}),
    Category("linear_inequality", "ineq", linear.inequality,
             {"inequality_direction": 10, "sign_error": 2, "one_side_only": 1}),
    Category("factoring", "fac", algebra.factoring,
             {"factoring_error": 7, "sign_error": 2, "arithmetic_error": 2, "dropped_term": 2}),
]

CORRECT_PER_CATEGORY = 11
DEV_CORRECT, DEV_ERROR = 4, 4  # per category -> dev 120, test 240
IMAGE_DEV, IMAGE_TEST = 3, 6  # per category -> 45 dev, 90 test images
MAX_ATTEMPTS = 450
ATTEMPTS_PER_LEVEL = 150


def build(fn: Template, difficulty: int, err: str | None, seed: int) -> Builder | None:
    """Run a template once; with `err`, count the opportunities then inject at a random one."""
    try:
        b = Builder(random.Random(seed), err, None)
        fn(b, difficulty)
        if err is None:
            return b
        if b.count == 0:
            return None
        target = random.Random(seed * 7919 + 1).randrange(b.count)
        b2 = Builder(random.Random(seed), err, target)
        fn(b2, difficulty)
        return b2 if b2.injected and b2.err_index is not None else None
    except (GenFail, ZeroDivisionError):
        return None


def make_case(cat: Category, difficulty: int, err: str | None, base_seed: int, seen: set[str],
              rejects: Counter) -> dict:
    """Generate one validated case; retries with a derived seed until it is valid and unique.

    If a mistake type cannot occur at the planned difficulty (e.g. no squared binomial at level 1),
    the next difficulty level is tried after ATTEMPTS_PER_LEVEL attempts."""
    levels = [difficulty] + [d for d in (1, 2, 3) if d != difficulty]
    for attempt in range(MAX_ATTEMPTS):
        difficulty = levels[min(attempt // ATTEMPTS_PER_LEVEL, 2)]
        seed = base_seed * 1000 + attempt
        b = build(cat.fn, difficulty, err, seed)
        if b is None:
            rejects[f"{cat.name}:{err or 'correct'}:not_producible"] += 1
            continue
        if not (3 <= len(b.steps) <= 8):
            rejects[f"{cat.name}:{err or 'correct'}:length"] += 1
            continue
        if b.steps[0] in seen:
            rejects[f"{cat.name}:{err or 'correct'}:duplicate"] += 1
            continue
        case = {
            "id": "", "split": "test", "category": cat.name, "difficulty": difficulty,
            "problem": b.steps[0], "steps": b.steps,
            "label": {"has_error": err is not None, "first_error_index": b.err_index, "error_type": err},
            "seed": seed, "image": False,
        }
        try:
            check_case(case)
        except LabelError as exc:
            rejects[f"{cat.name}:{err or 'correct'}:validator"] += 1
            log.debug("rejected %s %s: %s %s", cat.name, err, exc, b.steps)
            continue
        except Exception as exc:  # noqa: BLE001  a step the validator cannot even tokenize (seen: seed 11)
            rejects[f"{cat.name}:{err or 'correct'}:unparsable"] += 1
            log.debug("rejected %s %s: %s %s", cat.name, err, exc, b.steps)
            continue
        seen.add(b.steps[0])
        return case
    raise RuntimeError(f"could not generate {cat.name} d={difficulty} err={err}")


def generate(seed: int, exclude_problems: set[str] | frozenset[str] = frozenset()) -> tuple[list[dict], Counter]:
    """All cases, split assigned, image subset marked.

    `exclude_problems`: problem lines (steps[0]) that must not appear, e.g. every problem of the v1 data when a
    fresh held-out split is made. Empty (the default) reproduces the v1 file byte for byte."""
    rng = random.Random(seed)
    seen: set[str] = set(exclude_problems)
    rejects: Counter = Counter()
    cases: list[dict] = []
    for ci, cat in enumerate(CATEGORIES):
        slots: list[str | None] = [None] * CORRECT_PER_CATEGORY
        for etype, n in cat.errors.items():
            slots += [etype] * n
        diffs = [1, 2, 3] * (len(slots) // 3)
        rng.shuffle(diffs)
        cat_cases = []
        for si, (err, diff) in enumerate(zip(slots, diffs)):
            case = make_case(cat, diff, err, seed * 100 + ci * 50 + si, seen, rejects)
            cat_cases.append(case)
        assign_split(cat_cases, rng)
        for i, case in enumerate(sorted(cat_cases, key=lambda c: (c["split"], c["seed"]))):
            case["id"] = f"{cat.prefix}-{i:04d}"
        cases += cat_cases
    mark_images(cases, rng)
    cases.sort(key=lambda c: (c["split"], c["id"]))
    return cases, rejects


def assign_split(cat_cases: list[dict], rng: random.Random) -> None:
    """Stratified: per category 4 correct + 4 mistakes to dev (diverse error types), rest test."""
    correct = [c for c in cat_cases if not c["label"]["has_error"]]
    wrong = [c for c in cat_cases if c["label"]["has_error"]]
    rng.shuffle(correct)
    for c in correct[:DEV_CORRECT]:
        c["split"] = "dev"
    by_type: dict[str, list[dict]] = defaultdict(list)
    for c in wrong:
        by_type[c["label"]["error_type"]].append(c)
    for lst in by_type.values():
        rng.shuffle(lst)
    picked = 0
    types = sorted(by_type, key=lambda t: (-len(by_type[t]), t))
    while picked < DEV_ERROR:
        for t in types:
            if picked < DEV_ERROR and by_type[t]:
                by_type[t].pop()["split"] = "dev"
                picked += 1


def mark_images(cases: list[dict], rng: random.Random) -> None:
    """Stratified image subset: per category and split, balanced correct/mistake, 3-6 steps,
    spreading error types, difficulties and step counts."""
    used_types: Counter = Counter()
    for split, n in (("dev", IMAGE_DEV), ("test", IMAGE_TEST)):
        cats = sorted({c["category"] for c in cases})
        for ci, cat in enumerate(cats):
            pool = [c for c in cases if c["split"] == split and c["category"] == cat and 3 <= len(c["steps"]) <= 6]
            rng.shuffle(pool)
            n_correct = n // 2 + (ci % 2 if n % 2 else 0)
            chosen: list[dict] = []
            for want_err in [False] * n_correct + [True] * (n - n_correct):
                cands = [c for c in pool if c["label"]["has_error"] == want_err and c not in chosen]
                if not cands:
                    cands = [c for c in pool if c not in chosen]
                if not cands:  # fewer short (3-6 step) cases than images wanted: allow longer ones (never in v1)
                    cands = [c for c in cases if c["split"] == split and c["category"] == cat and c not in chosen]
                diffs = Counter(c["difficulty"] for c in chosen)
                lens = Counter(len(c["steps"]) for c in chosen)

                def score(c: dict) -> tuple:
                    return (used_types[c["label"]["error_type"]] if want_err else 0,
                            diffs[c["difficulty"]], lens[len(c["steps"])])

                best = min(cands, key=score)
                chosen.append(best)
                if best["label"]["has_error"]:
                    used_types[best["label"]["error_type"]] += 1
            for c in chosen:
                c["image"] = True


def stats(cases: list[dict], rejects: Counter, seed: int) -> dict:
    def count(f: Callable[[dict], object], subset: list[dict] | None = None) -> dict:
        return dict(sorted(Counter(str(f(c)) for c in (subset if subset is not None else cases)).items()))

    out: dict = {"seed": seed, "total": len(cases), "by_split": count(lambda c: c["split"])}
    for split in ("dev", "test", "all"):
        sub = cases if split == "all" else [c for c in cases if c["split"] == split]
        errs = [c for c in sub if c["label"]["has_error"]]
        out[split] = {
            "cases": len(sub),
            "correct": len(sub) - len(errs),
            "with_mistake": len(errs),
            "image": sum(c["image"] for c in sub),
            "image_correct": sum(c["image"] and not c["label"]["has_error"] for c in sub),
            "by_category": count(lambda c: c["category"], sub),
            "by_difficulty": count(lambda c: c["difficulty"], sub),
            "by_error_type": count(lambda c: c["label"]["error_type"], errs),
            "by_step_count": count(lambda c: len(c["steps"]), sub),
            "by_first_error_index": count(lambda c: c["label"]["first_error_index"], errs),
            "image_by_category": count(lambda c: c["category"], [c for c in sub if c["image"]]),
            "image_by_error_type": count(lambda c: c["label"]["error_type"], [c for c in errs if c["image"]]),
        }
    last = sum(1 for c in cases if c["label"]["has_error"] and c["label"]["first_error_index"] == len(c["steps"]) - 1)
    out["mistake_in_last_step"] = last
    out["rejected_attempts"] = dict(sorted(rejects.items()))
    return out
