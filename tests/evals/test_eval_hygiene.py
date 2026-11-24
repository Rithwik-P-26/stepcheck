"""Eval hygiene (harness v2): stratified --limit, label-independent styles, fresh splits, side-by-side
reports and the owner's own-photo split. No model calls: dry runs with FakeProviders only."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest
from PIL import Image

from evals.gen import fresh
from evals.gen.__main__ import main as gen_main
from evals.gen.generate import generate
from evals.harness import summary
from evals.harness.cli import (
    V2_RESULTS_DIR,
    build_parser,
    default_out,
    limit_cases,
    limit_images,
    load_items,
    main,
    round_robin_limit,
)
from evals.harness.data import (
    DEFAULT_DATA_DIR,
    REPO_ROOT,
    data_fingerprint,
    data_tag_for,
    load_cases,
    load_failure_items,
    load_image_items,
    select_cases,
)
from evals.harness.report import dedupe, load_results
from evals.harness.select import proportional_quotas, stratified_limit
from evals.harness.standins import render_page, write_synthetic_data
from evals.own_labels import OwnLabelError, load_own_rows, parse_row
from evals.render.__main__ import main as render_main
from evals.render.dataset import DEFAULT_CASES, DEFAULT_MANIFEST, assign_styles, image_cases, style_balance
from evals.render.dataset import load_cases as load_case_dicts
from evals.render.page import STYLES

V1_RESULTS = REPO_ROOT / "evals" / "results"
HAVE_V1_DATA = (DEFAULT_DATA_DIR / "cases.jsonl").is_file() and (DEFAULT_DATA_DIR / "images_manifest.jsonl").is_file()
needs_v1 = pytest.mark.skipif(not HAVE_V1_DATA, reason="v1 data not present")


def _rows(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def _args(*extra: str):  # noqa: ANN202
    return build_parser().parse_args(["run", "--suite", "verifier", *extra])


# ---- 1. stratified --limit ------------------------------------------------------------------------


def test_proportional_quotas() -> None:
    assert proportional_quotas(10, {False: 105, True: 135}) == {False: 4, True: 6}
    assert proportional_quotas(1, {False: 1, True: 99}) == {False: 0, True: 1}
    assert proportional_quotas(2, {False: 1, True: 99}) == {False: 1, True: 1}  # every label once if possible
    assert sum(proportional_quotas(37, {"a": 5, "b": 50, "c": 7}).values()) == 37


def test_stratified_limit_is_deterministic_proportional_and_balanced() -> None:
    items = [{"k": f"i{n:03d}", "err": n % 3 != 0, "cat": f"c{n % 5}", "sty": STYLES[n % 4]} for n in range(120)]
    kw = {"key": lambda d: d["k"], "label": lambda d: d["err"], "facets": (lambda d: d["sty"], lambda d: d["cat"])}
    a = stratified_limit(items, 24, **kw)
    assert a == stratified_limit(list(reversed(items)), 24, **kw)  # input order does not matter
    assert len(a) == 24 and len({d["k"] for d in a}) == 24
    assert sum(d["err"] for d in a) == 16  # 80 of 120 have a mistake -> 2/3 of 24
    for lab in (True, False):
        c = Counter(d["sty"] for d in a if d["err"] is lab)
        assert max(c.values()) - min(c.values()) <= 1
    assert {d["err"] for d in a[:3]} == {True, False}  # labels interleaved from the start
    assert stratified_limit(items, None, **kw) == items and stratified_limit(items, 500, **kw) == items


@needs_v1
def test_legacy_limit_on_v1_test_split_has_no_mistakes_and_stratified_does() -> None:
    cases = select_cases("test")
    for n in (10, 45, 60, 105):
        assert not any(c.has_error for c in round_robin_limit(cases, n, lambda c: c.category))  # known issue 9
    share = sum(c.has_error for c in cases) / len(cases)
    for n in (10, 45, 60, 105):
        sub = limit_cases(cases, n)
        assert len(sub) == n and abs(sum(c.has_error for c in sub) - share * n) <= 1
        assert len({c.category for c in sub}) == min(n, 15)
    imgs = [it for it in load_image_items("test") if it.primary]
    for n in (8, 10, 20, 40):
        sub = limit_images(imgs, n)
        assert abs(sum(it.case.has_error for it in sub) - n / 2) <= 1
        for lab in (True, False):
            c = Counter(it.style for it in sub if it.case.has_error is lab)
            avail = Counter(it.style for it in imgs if it.case.has_error is lab)
            q = sum(c.values())
            # as even as the data allows (the v1 renders have only 3 correct `photo` pages)
            assert all(c[s] >= min(avail[s], q // 4) for s in STYLES), (n, lab, c)
            if n <= 10:
                assert max(c.values()) - min(c.values()) <= 1 and (len(c) == 4 or set(c.values()) == {1})


V1_LIMITED = ["verifier__test__x3", "llm_only_direct__test__x3", "image_lines__test__x3",
              "llm_only_cot__test__think__limit60"]


@needs_v1
@pytest.mark.parametrize("name", V1_LIMITED)
def test_legacy_flag_reproduces_v1_selection(name: str) -> None:
    res, meta_p = V1_RESULTS / f"{name}.jsonl", V1_RESULTS / f"{name}.meta.json"
    if not res.is_file() or not meta_p.is_file():
        pytest.skip("v1 result file not present")
    meta = json.loads(meta_p.read_text())
    args = build_parser().parse_args(["run", "--suite", meta["suite"], "--split", "test", "--limit",
                                      str(meta["limit"]), "--limit-order", "legacy"])
    items = load_items(meta["suite"], args, DEFAULT_DATA_DIR)
    from evals.harness.suites import item_key

    keys = [f"{item_key(it)}#r{r}" if meta["repeats"] > 1 else item_key(it)
            for r in range(meta["repeats"]) for it in items]
    assert keys == [r["key"] for r in _rows(res)]


@needs_v1
@pytest.mark.parametrize("name", ["llm_only_direct__test__x3", "llm_only_cot__test__think__limit60"])
def test_legacy_dry_run_writes_the_v1_keys_and_records_the_mode(name: str, tmp_path: Path) -> None:
    res = V1_RESULTS / f"{name}.jsonl"
    if not res.is_file():
        pytest.skip("v1 result file not present")
    meta = json.loads((V1_RESULTS / f"{name}.meta.json").read_text())
    out = tmp_path / "r.jsonl"
    argv = ["run", "--suite", meta["suite"], "--split", "test", "--limit", str(meta["limit"]), "--limit-order",
            "legacy", "--repeats", str(meta["repeats"]), "--dry-run", "--out", str(out)]
    assert main(argv + (["--think"] if meta.get("think") else [])) == 0
    assert [r["key"] for r in _rows(out)] == [r["key"] for r in _rows(res)]
    new_meta = json.loads((tmp_path / "r.meta.json").read_text())
    assert new_meta["limit_order"] == "legacy" and new_meta["selection"]["limit_order"] == "legacy"
    assert "--limit-order legacy" in new_meta["command"]


def test_meta_records_stratified_selection_and_results_version(tmp_path: Path) -> None:
    data = tmp_path / "data"
    write_synthetic_data(data)
    out = tmp_path / "res" / "img.jsonl"
    assert main(["run", "--suite", "image_lines", "--split", "all", "--limit", "4", "--dry-run", "--data-dir",
                 str(data), "--out", str(out)]) == 0
    meta = json.loads((tmp_path / "res" / "img.meta.json").read_text())
    sel = meta["selection"]
    assert meta["limit_order"] == "stratified" and sel["n_items"] == 4
    assert sel["n_with_mistake"] >= 1 and sel["n_correct"] >= 1 and "by_style" in sel
    assert meta["results_version"] == "v2" and meta["data_dir"] == "(folder outside the repo)"
    assert all(r["results_version"] == "v2" for r in _rows(out))


def test_default_out_goes_to_v2_folder_with_data_tag_and_limit() -> None:
    a = _args("--split", "test", "--limit", "60", "--limit-order", "legacy")
    a.data_tag_resolved = None
    assert default_out(a, "verifier") == V2_RESULTS_DIR / "verifier__test__limit60-legacy.jsonl"
    a = _args("--split", "test")
    a.data_tag_resolved = "heldout2"
    assert default_out(a, "verifier") == V2_RESULTS_DIR / "verifier__test__heldout2.jsonl"
    a = build_parser().parse_args(["run", "--suite", "failures", "--failures-set", "own"])
    a.data_tag_resolved = "own"
    assert default_out(a, "failures").name == "failures__own-failures.jsonl"
    assert data_tag_for(DEFAULT_DATA_DIR, "test") is None
    assert data_tag_for(DEFAULT_DATA_DIR / "heldout2", "test") == "heldout2"
    assert data_tag_for(Path("/somewhere/else"), "own") == "own"
    assert data_tag_for(Path("/somewhere/else"), "test") is None  # an outside folder name is never recorded


# ---- 2. label-independent style allocation and fresh splits ---------------------------------------


def _fake_labelled_cases() -> list[dict]:
    types = ["sign_error", "dropped_term", "root_error"]
    out = []
    for split, n in (("dev", 24), ("test", 48)):
        for k in range(n):
            wrong = k % 2 == 1
            out.append({"id": f"c{k % 6}-{split}-{k:03d}", "split": split, "category": f"cat{k % 6}",
                        "difficulty": 1 + k % 3, "steps": ["x+1=2", "x=1"], "image": True,
                        "label": {"has_error": wrong, "first_error_index": 1 if wrong else None,
                                  "error_type": types[k % 3] if wrong else None}})
    return out


def test_balanced_styles_are_independent_of_label_and_error_type() -> None:
    cases = _fake_labelled_cases()
    a = assign_styles(cases, 7, "balanced")
    assert a == assign_styles(cases, 7, "balanced") and set(a) == {c["id"] for c in cases}
    bal = style_balance(cases, a)
    for sp in bal.values():
        for counts in [*sp["by_label"].values(), *sp["by_error_type"].values()]:
            assert max(counts.values()) - min(counts.values()) <= 1, counts
    with pytest.raises(ValueError):
        assign_styles(cases, 7, "nope")


@needs_v1
def test_legacy_allocation_reproduces_v1_renders_and_was_confounded() -> None:
    cases = load_case_dicts(DEFAULT_CASES)
    img = image_cases(cases)
    legacy = assign_styles(img, 20261122, "legacy")
    manifest = {r["id"]: r["style"] for r in load_case_dicts(DEFAULT_MANIFEST) if r["primary"]}
    assert legacy == manifest
    test = style_balance(img, legacy)["test"]["by_label"]
    assert test["correct"]["photo"] == 3 and test["with_mistake"]["photo"] == 20  # the documented confound
    balanced = style_balance(img, assign_styles(img, 20261122, "balanced"))
    assert not fresh.balance_problems(balanced) and fresh.balance_problems(style_balance(img, legacy))


def test_render_refuses_a_non_legacy_render_into_the_v1_image_folder(monkeypatch: pytest.MonkeyPatch) -> None:
    import evals.render.__main__ as rm

    def boom(*_a: object, **_k: object) -> None:
        raise AssertionError("must not render into the v1 folder")

    for name in ("render_jobs", "write_manifest", "generate_failures", "contact_sheet"):
        monkeypatch.setattr(rm, name, boom)
    before = DEFAULT_MANIFEST.stat().st_mtime_ns if DEFAULT_MANIFEST.exists() else None
    assert render_main(["--demo", "--style-allocation", "balanced", "--limit", "1", "--no-failures",
                        "--no-preview", "--workers", "1"]) == 2
    assert (DEFAULT_MANIFEST.stat().st_mtime_ns if DEFAULT_MANIFEST.exists() else None) == before


def test_generate_excludes_given_problems() -> None:
    base, _ = generate(11)
    excl = {c["problem"] for c in base[:40]}
    again, _ = generate(11, excl)
    assert not excl & {c["problem"] for c in again} and len(again) == len(base)


def test_gen_check_writes_nothing_and_never_overwrites_a_different_file(tmp_path: Path) -> None:
    out, st = tmp_path / "cases.jsonl", tmp_path / "stats.json"
    assert gen_main(["--seed", "5", "--out", str(out), "--stats", str(st), "--check"]) == 0
    assert not out.exists() and not st.exists()
    assert gen_main(["--seed", "5", "--out", str(out), "--stats", str(st)]) == 0
    first = out.read_text()
    assert gen_main(["--seed", "5", "--out", str(out), "--stats", str(st)]) == 0  # identical: fine
    assert gen_main(["--seed", "6", "--out", str(out), "--stats", str(st)]) == 2  # different: refused
    assert out.read_text() == first


def test_fresh_refuses_existing_or_v1_folders(tmp_path: Path) -> None:
    assert fresh.check_target(DEFAULT_DATA_DIR)
    assert fresh.check_target(DEFAULT_DATA_DIR / "images" / "x")
    assert fresh.check_target(REPO_ROOT / "evals" / "results" / "v9")
    assert fresh.check_target(REPO_ROOT / "evals")  # contains evals/data
    (tmp_path / "full").mkdir()
    (tmp_path / "full" / "a.txt").write_text("x")
    assert fresh.check_target(tmp_path / "full")
    assert fresh.check_target(tmp_path / "new") is None
    assert fresh.check_target(DEFAULT_DATA_DIR / "heldout_does_not_exist") is None
    assert fresh.main(["--seed", "3", "--out-dir", str(DEFAULT_DATA_DIR / "images")]) == 2


def test_fresh_check_mode_writes_nothing(tmp_path: Path) -> None:
    target = tmp_path / "heldout_x"
    assert fresh.main(["--seed", "3", "--name", "heldout_x", "--out-dir", str(target), "--check"]) == 0
    assert not target.exists() and not list(tmp_path.iterdir())


def test_fresh_split_folder_works_with_the_harness(tmp_path: Path) -> None:
    target = tmp_path / "heldout_t"
    assert fresh.main(["--seed", "3", "--name", "heldout_t", "--out-dir", str(target), "--image-limit", "4",
                       "--workers", "1", "--no-preview"]) == 0
    names = {p.name for p in target.iterdir()}
    assert {"cases.jsonl", "stats.json", "images", "images_manifest.jsonl", "README.md"} <= names
    assert not [p for p in tmp_path.iterdir() if p.name.startswith(".")]  # temp folder renamed away
    readme = (target / "README.md").read_text()
    assert "Seed: `3`" in readme and "Generator version" in readme and "/Users/" not in readme
    st = json.loads((target / "stats.json").read_text())
    assert st["style_allocation"] == "balanced" and st["overlap_with_excluded"] == 0
    if HAVE_V1_DATA:
        v1 = {c.problem for c in load_cases(DEFAULT_DATA_DIR)}
        assert not v1 & {json.loads(x)["problem"] for x in (target / "cases.jsonl").read_text().splitlines()}
    man = _rows(target / "images_manifest.jsonl")
    assert man and all(r["path"].startswith("images/") for r in man)
    items = load_image_items("all", target)
    assert items and all(it.path.is_file() for it in items)
    out = tmp_path / "res" / "il.jsonl"
    assert main(["run", "--suite", "image_lines", "--split", "all", "--data-dir", str(target), "--data-tag",
                 "heldout_t", "--dry-run", "--out", str(out)]) == 0
    rows = _rows(out)
    assert rows and all(r["data_tag"] == "heldout_t" for r in rows)
    meta = json.loads((tmp_path / "res" / "il.meta.json").read_text())
    assert meta["data_hashes"]["cases.jsonl"] and meta["data_hashes"]["image_files"]
    assert meta["data_hashes"] == data_fingerprint(target) and meta["data_tag"] == "heldout_t"
    assert "--data-tag heldout_t" in meta["command"]
    # a fresh split is complete on its own: the dev/test split names work as for the v1 data
    assert select_cases("test", target) and all(c.split == "test" for c in select_cases("test", target))


# ---- 3. side-by-side reports ------------------------------------------------------------------------


def _vrow(cid: str, *, tag: str | None = None, verdict: str = "correct", ts: str = "2026-11-22T00:00:00+00:00",
          results_version: str | None = None) -> dict:
    r = {"suite": "verifier", "key": cid, "repeat": 0, "case_id": cid, "split": "test", "category": "linear",
         "difficulty": 1, "gold_has_error": False, "gold_first_error": None, "gold_error_type": None,
         "verdict": verdict, "pred_first_error": None, "outcome": "exact" if verdict == "correct" else "false_alarm",
         "case_correct": verdict == "correct", "latency_s": 0.1, "ts": ts, "dry_run": False,
         "impl": {"pipeline": "real"}}
    if tag:
        r["data_tag"] = tag
    if results_version:
        r["results_version"] = results_version
    return r


def test_report_and_summary_show_v1_and_v2_side_by_side(tmp_path: Path) -> None:
    v1 = tmp_path / "results"
    v2 = v1 / "v2"
    v2.mkdir(parents=True)
    (v1 / "verifier__test.jsonl").write_text("".join(json.dumps(_vrow(f"c{i}")) + "\n" for i in range(4)))
    later = "2026-11-30T00:00:00+00:00"
    (v2 / "verifier__test__heldout2.jsonl").write_text("".join(
        json.dumps(_vrow(f"c{i}", tag="heldout2", verdict="error", ts=later, results_version="v2")) + "\n"
        for i in range(4)))
    (v2 / "verifier__test.jsonl").write_text("".join(
        json.dumps(_vrow(f"c{i}", ts=later, results_version="v2")) + "\n" for i in range(2)))
    # v1 alone: the v2 subfolder is not read
    rows, _ = load_results(v1)
    assert {r["split"] for r in rows} == {"test"} and len(rows) == 4
    # side by side: same case ids on other data are kept apart, and a v2 re-run on v1 data gets its own label
    rows, _ = load_results(v1, [v2])
    d = dedupe(rows)
    assert Counter(r["split"] for r in d) == {"test": 4, "test@heldout2": 4, "test@v2": 2}
    assert all(r["split_base"] == "test" for r in d)
    out = v2 / "REPORT_side_by_side.md"
    assert main(["report", "--results-dir", str(v1), "--also", str(v2), "--n-boot", "50"]) == 0
    md = out.read_text()
    assert "| verifier [sympy] | test |" in md and "| verifier [sympy] | test@heldout2 |" in md
    assert "v2/verifier__test__heldout2.jsonl" in md
    assert not (v1 / "REPORT.md").exists()  # the v1 report is not touched by a side-by-side run
    s = summary.build_summary(v1, also=[v2])
    fa = {r["split"]: r["value"] for r in s["records"] if r["metric"] == "false_alarm_rate"}
    assert fa == {"test": 0.0, "test@heldout2": 1.0, "test@v2": 0.0}
    files = {f for r in s["records"] for f in r["result_files"]}
    assert any(f.endswith("v2/verifier__test__heldout2.jsonl") for f in files)
    assert summary.main(["--results-dir", str(v1), "--also", str(v2)]) == 0
    assert (v2 / "summary_side_by_side.json").is_file() and not (v1 / "summary.json").exists()
    # standalone v2 report with a chosen headline split
    assert main(["report", "--results-dir", str(v2), "--headline-split", "test@heldout2", "--n-boot", "50"]) == 0
    assert "## 4. Breakdowns (test@heldout2 split)" in (v2 / "REPORT.md").read_text()


# ---- 4. the owner's own photos ------------------------------------------------------------------------


OWN_LABELS = [
    {"file": "page01.jpg", "kind": "solution", "problem_type": "linear_equation",
     "steps": "2x + 3 = 11 | 2x = 8 | x = 4", "first_error_step": "none", "error_type": "", "bad_photo": "",
     "notes": ""},
    {"file": "page02.png", "kind": "solution", "problem_type": "expand", "steps": "3(x + 2) | 3x + 2",
     "first_error_step": "2", "error_type": "distribution_error", "bad_photo": "", "notes": "forgot the 2"},
    {"file": "dark01.jpg", "kind": "bad_photo", "problem_type": "", "steps": "", "first_error_step": "",
     "error_type": "", "bad_photo": "dark", "notes": ""},
]


@pytest.fixture
def own_folder(tmp_path: Path) -> Path:
    """2 synthetic page images (typed text, not handwriting) + 1 dark 'bad photo', owner-template labels.csv.
    page01.jpg carries EXIF with a GPS block and orientation 6, to test the cleaning."""
    folder = tmp_path / "my_photos"
    folder.mkdir()
    for row, lines in ((OWN_LABELS[0], ["2x+3=11", "2x=8", "x=4"]), (OWN_LABELS[1], ["3(x+2)", "3x+2"])):
        data, _ = render_page(lines)
        img = Image.open(__import__("io").BytesIO(data)).convert("RGB")
        if row["file"].endswith(".jpg"):
            exif = Image.Exif()
            exif[0x0110] = "TestPhone"
            exif[0x0112] = 6
            exif[0x8825] = {1: "N", 2: (1.0, 2.0, 3.0)}
            img.save(folder / row["file"], format="JPEG", exif=exif)
        else:
            img.save(folder / row["file"], format="PNG")
    Image.new("RGB", (900, 1200), (6, 6, 8)).save(folder / "dark01.jpg", format="JPEG")
    with (folder / "labels.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(OWN_LABELS[0]))
        w.writeheader()
        w.writerows(OWN_LABELS)
    return folder


def test_owner_template_rows_parse_and_reject_mistakes(own_folder: Path) -> None:
    rows = load_own_rows(own_folder)
    assert [r.kind for r in rows] == ["solution", "solution", "bad_photo"]
    assert rows[0].steps == ["2x + 3 = 11", "2x = 8", "x = 4"] and rows[0].first_error_index is None
    assert rows[1].first_error_index == 1 and rows[1].error_type == "distribution_error"
    assert rows[2].expected_code == "image_too_dark"
    for bad, why in (({"file": "a.jpg", "steps": "x=1 | x=1", "first_error_step": "1"}, "line 1 is the problem"),
                     ({"file": "a.jpg", "steps": "x=1 | x=1", "first_error_step": "3"}, "outside"),
                     ({"file": "a.jpg", "steps": "x=1"}, "at least one more line"),
                     ({"file": "a.jpg", "steps": "x=1|x=1", "error_type": "typo"}, "error_type"),
                     ({"file": "a.jpg", "kind": "bad_photo", "bad_photo": "fuzzy"}, "bad_photo must be")):
        with pytest.raises(OwnLabelError, match=why):
            parse_row(bad, 1)
    # the harness's real-photo format is read too
    h = parse_row({"id": "r1", "steps": ["x+1=2", "x=1"], "image": "images/r1.jpg",
                   "label": {"has_error": False, "first_error_index": None, "error_type": None}}, 1)
    assert h.kind == "solution" and h.file == "images/r1.jpg"


def _validator(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "validate_own_photos.py"), *args],
                          capture_output=True, text=True, cwd=REPO_ROOT, timeout=120)


def test_validator_strips_metadata_and_writes_harness_labels(own_folder: Path) -> None:
    with Image.open(own_folder / "page01.jpg") as im:
        assert 34853 in im.getexif()  # the fixture really has GPS
        w0, h0 = im.size
    p = _validator(str(own_folder))
    assert p.returncode == 0, p.stdout + p.stderr
    assert "with a GPS location: 1" in p.stdout and "2 solution" not in p.stderr
    assert str(own_folder) not in p.stdout  # no absolute paths printed
    clean = own_folder / "clean"
    for name in ("page01.jpg", "page02.jpg", "dark01.jpg"):
        with Image.open(clean / "images" / name) as im:
            assert not len(im.getexif()) and "exif" not in im.info
    with Image.open(clean / "images" / "page01.jpg") as im:
        assert im.size == (h0, w0)  # turned upright from EXIF orientation 6
    rows = _rows(clean / "labels.jsonl")
    assert [r["image"] for r in rows] == ["images/page01.jpg", "images/page02.jpg", "images/dark01.jpg"]
    assert rows[1]["label"] == {"has_error": True, "first_error_index": 1, "error_type": "distribution_error"}
    assert (clean / "VALIDATION.txt").is_file()
    assert _validator(str(own_folder)).returncode == 2  # clean folder exists: not overwritten


def test_validator_reports_problems_and_writes_nothing(own_folder: Path) -> None:
    (own_folder / "page02.png").unlink()
    (own_folder / "stray.jpg").write_bytes((own_folder / "dark01.jpg").read_bytes())
    p = _validator(str(own_folder))
    assert p.returncode == 1 and "page02.png not found" in p.stdout and "stray.jpg is in the folder" in p.stdout
    assert not (own_folder / "clean").exists()
    assert _validator(str(REPO_ROOT / "evals")).returncode == 2  # photo folders inside the repo are refused


def test_validator_init_writes_a_template(tmp_path: Path) -> None:
    assert _validator(str(tmp_path), "--init").returncode == 0
    text = (tmp_path / "labels.csv").read_text()
    assert text.startswith("file,kind,problem_type,steps,first_error_step") and load_own_rows(tmp_path) == []


@pytest.mark.parametrize("use_clean", [False, True])
def test_harness_runs_the_own_split(own_folder: Path, tmp_path: Path, use_clean: bool) -> None:
    data = own_folder
    if use_clean:
        assert _validator(str(own_folder)).returncode == 0
        data = own_folder / "clean"
    cases = select_cases("own", data)
    assert [c.has_error for c in cases] == [False, True] and all(c.split == "own" for c in cases)
    res = tmp_path / "res"
    for suite in ("image_lines", "verifier"):
        assert main(["run", "--suite", suite, "--split", "own", "--data-dir", str(data), "--dry-run",
                     "--results-dir", str(res)]) == 0
    rows = _rows(res / "image_lines__own__dryrun.jsonl")
    assert len(rows) == 2 and all(r["split"] == "own" and r["style"] == "own" and not r["synthetic_image"]
                                  for r in rows)
    assert all("my_photos" not in json.dumps(r) for r in rows)  # the folder name is never recorded
    meta = json.loads((res / "image_lines__own__dryrun.meta.json").read_text())
    assert meta["data_dir"] == "(folder outside the repo)" and "<data-folder>" in meta["command"]
    assert meta["data_tag"] == "own" and "my_photos" not in json.dumps(meta)
    fails = load_failure_items(data, "own")
    assert [f.expected_code for f in fails] == ["image_too_dark"]
    assert main(["run", "--suite", "failures", "--split", "own", "--data-dir", str(data), "--dry-run",
                 "--results-dir", str(res)]) == 0
    frows = _rows(res / "failures__own-failures__dryrun.jsonl")
    assert len(frows) == 1 and frows[0]["failure_set"] == "own"
    assert main(["report", "--results-dir", str(res), "--include-dry-run", "--n-boot", "50"]) == 0
    md = (res / "REPORT.md").read_text()
    assert "| own |" in md and "Bad inputs, own" in md


def test_own_split_without_labels_is_a_clear_error(tmp_path: Path) -> None:
    assert main(["run", "--suite", "image_lines", "--split", "own", "--data-dir", str(tmp_path), "--dry-run",
                 "--out", str(tmp_path / "x.jsonl")]) == 2
