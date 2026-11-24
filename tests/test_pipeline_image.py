"""Photo pipeline (`analyze_image`) on real image files with scripted FakeProviders, plus the HTTP wiring.

Images: tests/fixtures/sample_homework.jpg, SYNTHETIC rendered pages from evals/data/images (via the
manifest) and the failure files in evals/data/images/failures (expected codes from its manifest).
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from stepcheck import pipeline
from stepcheck.errors import StepCheckError
from stepcheck.mathcore import equivalence
from stepcheck.providers import FakeProvider, ProviderError, clear_provider_cache, set_provider_override
from stepcheck.schemas import Report
from stepcheck.transcribe import prompts

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "tests" / "fixtures" / "sample_homework.jpg"
SAMPLE_LINES = ["2(x+3)=14", "2x+3=14", "2x=11", "x=11/2"]
FAILURES_DIR = ROOT / "evals" / "data" / "images" / "failures"
HINT = {"hint": "Look at how the 2 multiplies what is inside the brackets in your step."}


@pytest.fixture(autouse=True)
def _isolated(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    for name in ("STEPCHECK_MOCK", "STEPCHECK_LLM_TIMEOUT_S", "STEPCHECK_MAX_STEPS"):
        monkeypatch.delenv(name, raising=False)
    clear_provider_cache()
    yield
    clear_provider_cache()


@pytest.fixture(scope="module", autouse=True)
def _warm_worker() -> None:
    equivalence.warm_up()


def reader(lines: list[Any], page: list[str] | None = None) -> Callable[[str, list[bytes]], Any]:
    """Fake vision model reading `lines` in call order: str (math), dict (raw reply) or an exception.

    A whole-page request (the photo-fix second reading before an accusation) gets `page`, by default the
    same math lines, i.e. a second reading that agrees with the first.
    """
    queue = list(lines)
    page_lines = page if page is not None else [x for x in lines if isinstance(x, str)]

    def reply(prompt: str, images: list[bytes]) -> Any:
        assert images, "the vision model must receive the line image"
        if prompt.startswith(prompts.FULL_PROMPT):
            return {"lines": [{"latex": t, "is_math": True} for t in page_lines]}
        item = queue.pop(0) if queue else ""
        if isinstance(item, BaseException):
            raise item
        if isinstance(item, dict):
            return item
        return {"latex": item, "is_math": True, "uncertain": False}

    return reply


def fakes(vision: Any, text: Any = HINT) -> tuple[FakeProvider, FakeProvider]:
    v = FakeProvider(default=vision, model="fake-vision")
    t = FakeProvider(default=text, model="fake-text")
    set_provider_override("vision", v)
    set_provider_override("text", t)
    return v, t


def line_calls(fake: FakeProvider) -> int:
    """Model calls for line crops (not the whole-page second reading)."""
    return sum(1 for c in fake.calls if not c.prompt.startswith(prompts.FULL_PROMPT))


def valid(report: Report) -> Report:
    return Report.model_validate_json(report.model_dump_json())


async def analyze(path: Path, **kw: Any) -> Report:
    return valid(await pipeline.analyze_image(path.read_bytes(), **kw))


# ---- happy path ------------------------------------------------------------------------------


async def test_sample_photo_end_to_end() -> None:
    vision, text = fakes(reader(SAMPLE_LINES))
    rep = await analyze(SAMPLE)
    assert rep.status == "error_found" and rep.first_error_index == 1
    assert [s.raw for s in rep.steps] == SAMPLE_LINES
    assert [s.status for s in rep.steps] == ["given", "error", "ok", "ok"]
    assert rep.diagnosis is not None and rep.diagnosis.error_type == "distribution_error"
    assert rep.hint is not None and rep.hint.source == "llm"
    assert all(s.bbox is not None and s.confidence is not None for s in rep.steps)
    ys = [s.bbox.y for s in rep.steps if s.bbox]
    assert ys == sorted(ys)  # top to bottom
    assert rep.image is not None and rep.image.data_url.startswith("data:image/jpeg;base64,")
    assert rep.image.quality.ok and (rep.image.width, rep.image.height) == (900, 700)
    # the accusation was double-checked against one whole-page reading (photo-fix), which agreed
    assert [(m.role, m.model) for m in rep.models] == [("vision", "fake-vision"), ("vision", "fake-vision"),
                                                       ("text", "fake-text")]
    assert set(rep.timings_ms) == {"preprocess", "segment", "transcribe", "second_read", "verify", "hint"}
    assert line_calls(vision) == 4 and len(vision.calls) == 5 and len(text.calls) == 1
    assert rep.error is None


async def test_no_hint_when_not_wanted() -> None:
    _, text = fakes(reader(SAMPLE_LINES))
    rep = await analyze(SAMPLE, want_hint=False)
    assert rep.status == "error_found" and rep.hint is None and text.calls == []


def _manifest_items() -> list[tuple[dict, dict]]:
    cases = {}
    for line in (ROOT / "evals" / "data" / "cases.jsonl").read_text(encoding="utf-8").splitlines():
        c = json.loads(line)
        cases[c["id"]] = c
    wanted = {("ari-0004", "notebook"), ("clt-0000", "messy"), ("exp-0007", "clean"), ("ineq-0004", "messy")}
    out = []
    for line in (ROOT / "evals" / "data" / "images_manifest.jsonl").read_text(encoding="utf-8").splitlines():
        m = json.loads(line)
        if (m["id"], m["style"]) in wanted:
            out.append((m, cases[m["id"]]))
    return out


@pytest.mark.parametrize(("item", "case"), _manifest_items(), ids=lambda v: v.get("path", "").rsplit("/", 1)[-1])
async def test_synthetic_pages_with_scripted_reader(item: dict, case: dict) -> None:
    """SYNTHETIC rendered pages: the real segmenter + a reader that returns the ground-truth text."""
    script = [s if k == "math" else {"latex": s, "is_math": False, "uncertain": False}
              for s, k in zip(item["line_texts"], item["line_kinds"])]
    vision, _ = fakes(reader(script))
    rep = await analyze(ROOT / item["path"], want_hint=False)
    assert line_calls(vision) == len(item["line_texts"])  # segmenter found every written line
    assert [s.raw for s in rep.steps] == case["steps"]  # header lines dropped
    label = case["label"]
    if label["has_error"]:
        assert rep.status == "error_found" and rep.first_error_index == label["first_error_index"]
    else:
        assert rep.status == "verified_correct"
    if "header" in item["line_kinds"]:
        assert any(w.code == "non_math_lines_skipped" for w in rep.warnings)


@pytest.mark.parametrize("header", ["Name: Sam   Date: 8/12", "Simplify", "Find x", "Solve for x"])
async def test_header_the_model_calls_math_is_dropped(header: str) -> None:
    fakes(reader([header, *SAMPLE_LINES[:3]]))  # 4 crops on the sample page: header + 3 steps
    rep = await analyze(SAMPLE, want_hint=False)
    assert [s.raw for s in rep.steps] == SAMPLE_LINES[:3]
    assert rep.status == "error_found" and rep.first_error_index == 1
    assert any(w.code == "non_math_lines_skipped" and header.split()[0] in w.message for w in rep.warnings)


async def test_instruction_with_the_equation_is_kept_as_first_step() -> None:
    fakes(reader(["Solve 2(x+3)=14", *SAMPLE_LINES[1:]]))
    rep = await analyze(SAMPLE, want_hint=False)
    assert rep.steps[0].raw == "Solve 2(x+3)=14" and rep.first_error_index == 1


async def test_full_mode_borrows_boxes_when_counts_match() -> None:
    vision, _ = fakes({"lines": [{"latex": s, "is_math": True} for s in SAMPLE_LINES]})
    rep = await analyze(SAMPLE, mode="full", want_hint=False)
    assert rep.status == "error_found" and rep.first_error_index == 1
    assert len(vision.calls) == 1 and all(s.bbox is not None for s in rep.steps)


async def test_full_mode_without_matching_count_has_no_boxes() -> None:
    fakes({"lines": [{"latex": s, "is_math": True} for s in SAMPLE_LINES[:3]]})
    rep = await analyze(SAMPLE, mode="full", want_hint=False)
    assert [s.raw for s in rep.steps] == SAMPLE_LINES[:3] and all(s.bbox is None for s in rep.steps)


async def test_low_confidence_line_is_flagged_on_the_photo() -> None:
    fakes(reader(["2(x+3)=14", "2x+6=14", "2x=8", "x=4Q"]))  # a misread letter on the last line
    rep = await analyze(SAMPLE, want_hint=False)
    last = rep.steps[-1]
    assert last.low_confidence and last.bbox is not None and last.confidence is not None
    # The misread line looks wrong to sympy, but a shaky read is never called a mistake (photo-fix gate):
    # it is "possibly misread", the page gets no verdict, and the student is asked to check the line.
    assert last.status == "unknown" and last.method == "possible_misread"
    assert rep.status == "cannot_verify" and rep.first_error_index is None
    assert any(w.code == "possible_misread" and w.step_index == 3 for w in rep.warnings)


# ---- failure files (R3) ----------------------------------------------------------------------


def _failure_items() -> list[dict]:
    lines = (FAILURES_DIR / "failures_manifest.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(x) for x in lines if x.strip()]


NEEDS_MODEL = {"doodles.jpg", "word_problem.jpg"}  # these pass the quality gate and reach the reader


@pytest.mark.parametrize("item", [i for i in _failure_items() if Path(i["path"]).name not in NEEDS_MODEL],
                         ids=lambda i: Path(i["path"]).name)
async def test_failure_images_are_refused_before_the_model(item: dict) -> None:
    vision, _ = fakes(AssertionError("the vision model must not be called"))
    rep = await analyze(ROOT / item["path"])
    assert rep.status == "unreadable" and rep.error is not None
    assert rep.error.code == item["expected_code"]
    assert rep.error.message and rep.error.user_action
    assert vision.calls == [] and rep.steps == []
    if item.get("decodable", True):
        assert rep.image is not None and rep.image.data_url.startswith("data:image/jpeg")  # UI can show the photo
        assert rep.image.quality.issues == [] or rep.image.quality.issues[0] == item["expected_code"]
    else:
        assert rep.image is None


async def test_doodles_with_nothing_read_is_no_math_found() -> None:
    vision, _ = fakes({"latex": "", "is_math": False, "uncertain": True})
    rep = await analyze(FAILURES_DIR / "doodles.jpg")
    assert rep.status == "unreadable" and rep.error is not None and rep.error.code == "no_math_found"
    assert rep.image is not None and len(vision.calls) >= 1
    assert any(w.code == "lines_not_read" for w in rep.warnings)


async def test_doodles_read_as_squiggles_is_no_math_found() -> None:
    fakes(reader([{"latex": s, "is_math": False, "uncertain": True} for s in ("@", "spiral", "~~~", "star")]))
    rep = await analyze(FAILURES_DIR / "doodles.jpg")
    assert rep.status == "unreadable" and rep.error is not None and rep.error.code == "no_math_found"


WORD_LINES = ["A bakery sells muffins for 2 dollars each", "and cookies for 1 dollar each. Jo spent",
              "14 dollars and bought 9 items in total.", "How many muffins did Jo buy?"]


@pytest.mark.parametrize("is_math", [False, True], ids=["read-as-prose", "read-as-math"])
async def test_word_problem_photo_is_unsupported(is_math: bool) -> None:
    fakes(reader([{"latex": s, "is_math": is_math, "uncertain": False} for s in WORD_LINES]))
    rep = await analyze(FAILURES_DIR / "word_problem.jpg")
    assert rep.status == "cannot_verify" and rep.error is not None
    assert rep.error.code == "unsupported_problem_type" and "word problem" in rep.error.message
    assert rep.steps and rep.steps[0].status == "given" and rep.image is not None


async def test_single_math_line_is_too_few_steps() -> None:
    fakes(reader(["2(x+3)=14", {"latex": "Q1.", "is_math": False}, "", ""]))
    rep = await analyze(SAMPLE)
    assert rep.status == "cannot_verify" and rep.error is not None and rep.error.code == "too_few_steps"
    assert [s.raw for s in rep.steps] == ["2(x+3)=14"] and rep.image is not None


# ---- injected model faults -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("fault", "code"),
    [
        (ProviderError("model_unavailable", "[injected] down", user_action="Start Ollama."), "model_unavailable"),
        (ProviderError("model_timeout", "[injected] slow"), "model_timeout"),
        ("%%% I cannot do that %%%", "model_bad_output"),
    ],
    ids=["unavailable", "timeout", "bad_output"],
)
@pytest.mark.parametrize("mode", ["lines", "full"])
async def test_vision_fault_on_every_call_raises_matching_code(fault: Any, code: str, mode: str) -> None:
    fakes(fault)
    with pytest.raises(StepCheckError) as info:
        await pipeline.analyze_image(SAMPLE.read_bytes(), mode=mode)  # type: ignore[arg-type]
    assert info.value.code == code and info.value.message and info.value.user_action


async def test_one_line_failing_keeps_the_rest() -> None:
    timeout = ProviderError("model_timeout", "[injected] timeout on one line")
    vision, _ = fakes(reader([SAMPLE_LINES[0], timeout, timeout, *SAMPLE_LINES[2:]]))
    rep = await analyze(SAMPLE, want_hint=False)
    assert len(rep.steps) == 4 and line_calls(vision) == 5  # the failed line was retried once
    failed = rep.steps[1]
    assert failed.raw == "" and failed.status == "unknown" and failed.detail == pipeline.READ_FAIL
    assert failed.bbox is not None and failed.low_confidence
    assert [s.raw for s in rep.steps if s.raw] == [SAMPLE_LINES[0], *SAMPLE_LINES[2:]]
    assert any(w.code == "line_transcription_failed" and w.step_index == 1 for w in rep.warnings)
    # 2(x+3)=14 -> 2x=11 is checked across the unreadable line, and the photo is still attached
    assert rep.steps[2].status == "error" and rep.steps[2].detail.startswith("Compared with step 1")
    assert rep.image is not None


async def test_model_going_down_mid_page_keeps_partial_result() -> None:
    down = ProviderError("model_unavailable", "[injected] down")
    fakes(reader([SAMPLE_LINES[0], SAMPLE_LINES[1], down]))
    rep = await analyze(SAMPLE, want_hint=False)
    assert [s.raw for s in rep.steps] == SAMPLE_LINES[:2] + ["", ""]
    assert rep.status == "error_found" and rep.first_error_index == 1  # a verified error outranks unknowns
    assert [s.status for s in rep.steps[2:]] == ["unknown", "unknown"]
    assert sum(w.code == "line_transcription_failed" for w in rep.warnings) == 2


async def test_model_going_down_mid_page_without_error_is_cannot_verify() -> None:
    down = ProviderError("model_unavailable", "[injected] down")
    fakes(reader(["2(x+3)=14", "2x+6=14", down]))
    rep = await analyze(SAMPLE, want_hint=False)
    assert rep.status == "cannot_verify" and rep.error is not None and rep.error.code == "parse_failed"
    assert "Type in" in rep.error.user_action and len(rep.steps) == 4


@pytest.mark.parametrize(
    "hint_fault",
    [ProviderError("model_unavailable", "down"), ProviderError("model_timeout", "slow"), "%%% nope %%%",
     {"hint": "The answer is x = 5.5, so write 2x+6=14."}],
    ids=["unavailable", "timeout", "bad_output", "leak"],
)
async def test_hint_faults_keep_the_photo_result(hint_fault: Any) -> None:
    fakes(reader(SAMPLE_LINES), text=hint_fault)
    rep = await analyze(SAMPLE)
    assert rep.status == "error_found" and rep.first_error_index == 1 and rep.image is not None
    assert rep.hint is not None and rep.hint.source == "template"
    assert "2x+6=14" not in rep.hint.text.replace(" ", "")
    assert any(w.code == "hint_fallback_template" for w in rep.warnings)


# ---- HTTP wiring (lifespan + deps -> real pipeline) ------------------------------------------


@pytest.fixture
def client() -> Iterator[TestClient]:
    from stepcheck.api.app import create_app

    with TestClient(create_app(web_dir=ROOT / "does-not-exist")) as c:  # `with` runs the lifespan hooks
        yield c


def test_api_typed_steps_use_the_real_pipeline(client: TestClient) -> None:
    fakes(AssertionError("no vision call"))
    r = client.post("/api/analyze/steps", json={"steps": [{"text": "2x+3=7"}, {"text": "2x=10"}, {"text": "x=5"}]})
    assert r.status_code == 200
    rep = Report.model_validate(r.json())
    assert rep.status == "error_found" and rep.first_error_index == 1 and rep.hint is not None


def test_api_word_problem_is_200_cannot_verify(client: TestClient) -> None:
    r = client.post("/api/analyze/steps", json={"steps": [{"text": "A train leaves at 3pm"}, {"text": "d=60t"}]})
    assert r.status_code == 200 and r.json()["status"] == "cannot_verify"
    assert r.json()["error"]["code"] == "unsupported_problem_type" and len(r.json()["steps"]) == 2


def test_api_image_upload(client: TestClient) -> None:
    fakes(reader(SAMPLE_LINES))
    files = {"file": ("homework.jpg", SAMPLE.read_bytes(), "image/jpeg")}
    r = client.post("/api/analyze/image?want_hint=false", files=files)
    assert r.status_code == 200
    rep = Report.model_validate(r.json())
    assert rep.status == "error_found" and rep.image is not None and rep.steps[1].bbox is not None


def test_api_blurry_upload_is_200_unreadable(client: TestClient) -> None:
    fakes(AssertionError("no vision call"))
    files = {"file": ("b.jpg", (FAILURES_DIR / "blurry_heavy.jpg").read_bytes(), "image/jpeg")}
    r = client.post("/api/analyze/image", files=files)
    assert r.status_code == 200 and r.json()["status"] == "unreadable"
    assert r.json()["error"]["code"] == "image_too_blurry" and r.json()["image"]["data_url"]


def test_api_vision_down_is_503(client: TestClient) -> None:
    fakes(ProviderError("model_unavailable", "The AI model isn't running.", user_action="Start Ollama."))
    files = {"file": ("homework.jpg", SAMPLE.read_bytes(), "image/jpeg")}
    r = client.post("/api/analyze/image", files=files)
    assert r.status_code == 503
    assert r.json()["error"]["code"] == "model_unavailable" and r.json()["error"]["user_action"]


async def test_out_of_scope_page_gets_no_verdict_even_when_each_line_parses() -> None:
    # photo-fix: page-level scope check (mathcore.scope). A system of equations read line by line looked like
    # an algebra chain to v1 (real-fail-10 got error_found); now the whole page is refused, steps still shown.
    fakes(reader(["2x+3y=6, 4x-6y=-4", "12y=16", "x=1", "y=2"]))
    rep = await analyze(SAMPLE, want_hint=False)
    assert rep.status == "cannot_verify" and rep.error is not None
    assert rep.error.code == "unsupported_problem_type" and "system of equations" in rep.error.message
    assert len(rep.steps) == 4 and all(s.status in ("given", "unknown") for s in rep.steps)
    assert all(s.bbox is not None for s in rep.steps)  # still editable on the photo


async def test_second_reading_that_disagrees_turns_an_accusation_into_possible_misread() -> None:
    # ls1-0008__notebook (seen test, v1 false alarm): the crop of step 1 read 6 as 66; nothing on the page
    # looked shaky, and the next lines agree with the accused one. The whole-page reading says 6.
    lines = ["\\frac{x}{66}=-9", "x=(-9) \\cdot 6", "x=-54", "-54=x"]
    vision, _ = fakes(reader(lines, page=["\\frac{x}{6}=-9", *lines[1:]]))
    rep = await analyze(SAMPLE, want_hint=False)
    assert rep.status == "cannot_verify" and rep.first_error_index is None
    assert rep.steps[1].status == "unknown" and rep.steps[1].method == "possible_misread"
    assert rep.steps[0].low_confidence and "misread step 1" in rep.steps[1].detail
    assert [s.raw for s in rep.steps] == lines  # the student's lines as read are kept for editing
    assert len(vision.calls) == 5 and "second_read" in rep.timings_ms


async def test_second_reading_with_the_same_mistake_keeps_the_accusation() -> None:
    page = ["2(x+3)=14", "2x+3=14", "2x=11", "x=11/2"]
    vision, _ = fakes(reader(["2(x+3)=14", "2x+3=14", "2x=11", "x=11/2"], page=page))
    rep = await analyze(SAMPLE, want_hint=False)
    assert rep.status == "error_found" and rep.first_error_index == 1 and len(vision.calls) == 5


async def test_second_reading_that_fails_keeps_the_accusation() -> None:
    first = reader(SAMPLE_LINES)

    def reply(prompt: str, images: list[bytes]) -> Any:
        if prompt.startswith(prompts.FULL_PROMPT):
            raise ProviderError("model_timeout", "[injected] whole-page reading timed out")
        return first(prompt, images)

    fakes(reply)
    rep = await analyze(SAMPLE, want_hint=False)
    assert rep.status == "error_found" and rep.first_error_index == 1


async def test_no_second_reading_when_nothing_is_accused() -> None:
    vision, _ = fakes(reader(["2(x+3)=14", "2x+6=14", "2x=8", "x=4"]))
    rep = await analyze(SAMPLE, want_hint=False)
    assert rep.status == "verified_correct" and len(vision.calls) == 4 and "second_read" not in rep.timings_ms
