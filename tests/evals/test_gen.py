"""Tests for the synthetic eval-case generator (evals/gen) and its independent label validator."""

from __future__ import annotations

import copy
import json
import random
from collections import Counter
from pathlib import Path

import pytest

from evals.gen import validate as V
from evals.gen.core import Builder
from evals.gen.generate import CATEGORIES, build, generate

ROOT = Path(__file__).resolve().parents[2]
CASES_PATH = ROOT / "evals" / "data" / "cases.jsonl"
SEED = 20261122
ERROR_TYPES = V.ERROR_TYPES - {"other"}


@pytest.fixture(scope="module")
def generated() -> list[dict]:
    cases, _ = generate(SEED)
    return cases


@pytest.fixture(scope="module")
def file_cases() -> list[dict]:
    return [json.loads(line) for line in CASES_PATH.read_text().splitlines() if line.strip()]


# ---------------------------------------------------------------- determinism


def test_committed_file_matches_fresh_generation(generated: list[dict], file_cases: list[dict]) -> None:
    """Same seed in a fresh process -> byte-identical cases (and the committed file is up to date)."""
    assert generated == file_cases


def test_single_case_reproducible_from_its_seed(file_cases: list[dict]) -> None:
    by_name = {c.name: c for c in CATEGORIES}
    for case in file_cases[::37]:
        cat = by_name[case["category"]]
        b = build(cat.fn, case["difficulty"], case["label"]["error_type"], case["seed"])
        assert b is not None and b.steps == case["steps"]
        assert b.err_index == case["label"]["first_error_index"]


# ---------------------------------------------------------------- schema / counts / balance


def test_schema(file_cases: list[dict]) -> None:
    keys = {"id", "split", "category", "difficulty", "problem", "steps", "label", "seed", "image"}
    for c in file_cases:
        assert set(c) == keys
        assert set(c["label"]) == {"has_error", "first_error_index", "error_type"}
        assert isinstance(c["image"], bool) and isinstance(c["seed"], int)
        assert c["problem"] == c["steps"][0] and 3 <= len(c["steps"]) <= 8
        assert c["id"].split("-")[1].isdigit()


def test_counts(file_cases: list[dict]) -> None:
    split = Counter(c["split"] for c in file_cases)
    assert len(file_cases) >= 360 and split["dev"] >= 120 and split["test"] >= 240
    assert len({c["category"] for c in file_cases}) >= 12
    assert sum(c["image"] for c in file_cases if c["split"] == "dev") >= 40
    assert sum(c["image"] for c in file_cases if c["split"] == "test") >= 80
    correct = sum(not c["label"]["has_error"] for c in file_cases) / len(file_cases)
    assert 0.40 <= correct <= 0.50


def test_balance(file_cases: list[dict]) -> None:
    errs = [c for c in file_cases if c["label"]["has_error"]]
    types = Counter(c["label"]["error_type"] for c in errs)
    assert set(types) == ERROR_TYPES  # every literal except "other" is used
    assert min(types.values()) >= 10 and max(types.values()) <= 3 * min(types.values())
    diff = Counter(c["difficulty"] for c in file_cases)
    assert all(diff[d] >= 0.25 * len(file_cases) for d in (1, 2, 3))
    for split in ("dev", "test"):
        sub = [c for c in file_cases if c["split"] == split]
        frac = sum(c["label"]["has_error"] for c in sub) / len(sub)
        assert 0.45 <= frac <= 0.60
        cats = Counter(c["category"] for c in sub)
        assert max(cats.values()) == min(cats.values())  # categories equally represented
    # mistakes are not always in the same place
    pos = Counter(c["label"]["first_error_index"] for c in errs)
    assert len(pos) >= 4 and pos[1] < 0.5 * len(errs)
    assert any(c["label"]["first_error_index"] == len(c["steps"]) - 1 for c in errs)
    assert any(c["label"]["first_error_index"] < len(c["steps"]) - 1 for c in errs)


def test_image_subset_is_stratified(file_cases: list[dict]) -> None:
    img = [c for c in file_cases if c["image"]]
    assert all(3 <= len(c["steps"]) <= 6 for c in img)
    per_cat = Counter((c["split"], c["category"]) for c in img)
    assert len(set(per_cat.values())) <= 2  # 3 per category in dev, 6 in test
    frac = sum(c["label"]["has_error"] for c in img) / len(img)
    assert 0.45 <= frac <= 0.55
    assert {c["label"]["error_type"] for c in img if c["label"]["has_error"]} == ERROR_TYPES


def test_no_leakage_between_splits(file_cases: list[dict]) -> None:
    problems = [c["problem"] for c in file_cases]
    assert len(problems) == len(set(problems))
    dev = {c["problem"] for c in file_cases if c["split"] == "dev"}
    test = {c["problem"] for c in file_cases if c["split"] == "test"}
    assert not dev & test
    assert len({c["id"] for c in file_cases}) == len(file_cases)


# ---------------------------------------------------------------- validator


def test_validator_accepts_whole_file(file_cases: list[dict]) -> None:
    assert V.validate_cases(file_cases) == []


def test_validator_does_not_import_product_math() -> None:
    src = (ROOT / "evals" / "gen" / "validate.py").read_text()
    assert "import stepcheck" not in src and "from stepcheck" not in src


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        ("2x+3=7", "2x=7-3", True),
        ("2x+3=7", "2x=7+3", False),
        ("(x-2)(x+3)=0", "x=2 \\text{ or } x=-3", True),
        ("(x-2)(x+3)=0", "x=2", False),
        ("x^2=9", "x=\\pm 3", True),
        ("2x^2+5x-3=0", "x=\\frac{-5\\pm 7}{4}", True),
        ("x^2-8x+4=0", "x=4\\pm 2\\sqrt{3}", True),
        ("-3x<6", "x>-2", True),
        ("-3x<6", "x<-2", False),
        ("2x-4\\le 3x+1", "x\\ge -5", True),
        ("\\sqrt{72}", "6\\sqrt{2}", True),
        ("\\sqrt{12}+\\sqrt{27}", "\\sqrt{39}", False),
        ("(2x^3)^2 \\cdot x^4", "4x^{10}", True),
        ("\\frac{x^2-9}{x^2+5x+6}", "\\frac{x-3}{x+2}", True),
        ("3+4 \\cdot 2^2 \\div 8", "5", True),
        ("3x+2y-x", "2x+2y", True),
    ],
)
def test_equivalence_table(a: str, b: str, expected: bool) -> None:
    assert V.equivalent(a, b) is expected


def _first(cases: list[dict], has_error: bool) -> dict:
    return copy.deepcopy(next(c for c in cases if c["label"]["has_error"] is has_error and len(c["steps"]) >= 4))


def test_validator_catches_corrupted_cases(file_cases: list[dict]) -> None:
    good = _first(file_cases, False)
    bad = _first(file_cases, True)
    V.check_case(good)
    V.check_case(bad)

    corrupted = []
    c = copy.deepcopy(good)  # a later step made wrong but still labelled correct
    c["steps"][2] += "+1"
    corrupted.append(c)
    c = copy.deepcopy(bad)  # error case relabelled as correct
    c["label"] = {"has_error": False, "first_error_index": None, "error_type": None}
    corrupted.append(c)
    c = copy.deepcopy(bad)  # wrong index
    idx = c["label"]["first_error_index"]
    c["label"]["first_error_index"] = idx + 1 if idx + 1 < len(c["steps"]) else idx - 1
    corrupted.append(c)
    c = copy.deepcopy(good)  # missing field
    del c["image"]
    corrupted.append(c)
    c = copy.deepcopy(good)  # problem field disagrees with step 0
    c["problem"] = "1+1"
    corrupted.append(c)
    for case in corrupted:
        with pytest.raises(V.LabelError):
            V.check_case(case)
    dup = [good, copy.deepcopy(good)]
    assert V.validate_cases(dup)  # duplicate id/problem reported


def test_builder_injects_exactly_one_mistake() -> None:
    cat = next(c for c in CATEGORIES if c.name == "linear_two_step")
    b = Builder(random.Random(1), "sign_error", None)
    cat.fn(b, 1)
    assert not b.injected and b.err_index is None
    for seed in range(20):
        built = build(cat.fn, 2, "sign_error", seed)
        if built is not None:
            assert built.injected and built.err_index is not None and built.err_index >= 1
