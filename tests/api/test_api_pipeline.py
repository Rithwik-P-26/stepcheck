"""StepsRequest validation, pipeline adapter (missing / returns / raises), error mapping, no stack traces."""

from __future__ import annotations

import logging
import sys

import pytest

from stepcheck.errors import StepCheckError
from stepcheck.schemas import Report, StepResult
from tests.api._helpers import JPEG, upload

TWO_STEPS = {"steps": [{"text": "2x+3=7"}, {"text": "2x=4"}]}
SECRET = "SECRET_INTERNAL_DETAIL /home/someone/stepcheck/pipeline.py line 42"


def _assert_no_trace(text: str) -> None:
    for needle in ("Traceback", 'File "', "SECRET_INTERNAL_DETAIL", "RuntimeError", ".py"):
        assert needle not in text


# ---- request validation -----------------------------------------------------------------------


@pytest.mark.parametrize(
    "body",
    [
        {"steps": []},
        {"steps": [{"text": "x=1"}] * 26},
        {"steps": [{"text": "x" * 401}]},
        {**TWO_STEPS, "hint_level": 0},
        {**TWO_STEPS, "hint_level": 4},
        {"problem": "x"},
        {"steps": "x=1"},
        {"steps": [{"text": 5}]},
        {"steps": [{"text": "x=1", "confidence": 1.5}]},
        {**TWO_STEPS, "problem": "p" * 1001},
        {"steps": [{"text": "x=1", "bbox": {"x": 0, "y": 0}}]},
    ],
    ids=[
        "empty", "too-many", "too-long", "hint0", "hint4", "no-steps", "steps-str", "text-int", "conf",
        "problem-long", "bbox-partial",
    ],
)
def test_bad_steps_request_is_422(make_client, fake_pipeline, body: dict) -> None:
    called = []

    async def verify_steps(*a, **k):
        called.append(1)
        return Report(status="verified_correct")

    fake_pipeline(verify_steps=verify_steps)
    r = make_client().post("/api/analyze/steps", json=body)
    assert r.status_code == 422, r.text
    assert r.json()["error"]["code"] == "request_invalid"
    assert not called


def test_invalid_json_is_422(make_client) -> None:
    r = make_client().post("/api/analyze/steps", content=b"{not json", headers={"content-type": "application/json"})
    assert r.status_code == 422
    assert r.json()["error"]["code"] == "request_invalid"


def test_max_steps_from_settings(make_client, fake_pipeline) -> None:
    async def verify_steps(*a, **k):
        return Report(status="verified_correct")

    fake_pipeline(verify_steps=verify_steps)
    client = make_client(STEPCHECK_MAX_STEPS="3")
    assert client.post("/api/analyze/steps", json={"steps": [{"text": "x=1"}] * 3}).status_code == 200
    assert client.post("/api/analyze/steps", json={"steps": [{"text": "x=1"}] * 4}).status_code == 422


def test_steps_body_over_1mb_is_413(make_client) -> None:
    r = make_client().post("/api/analyze/steps", json={"steps": [{"text": "x"}], "pad": "y" * 1_100_000})
    assert r.status_code == 413


# ---- pipeline missing / present -------------------------------------------------------------


def test_pipeline_missing_is_503(make_client, monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "stepcheck.pipeline", None)  # makes the import fail
    client = make_client()
    for r in (client.post("/api/analyze/steps", json=TWO_STEPS), upload(client, JPEG)):
        assert r.status_code == 503
        assert r.json()["error"]["code"] == "internal_error"
        _assert_no_trace(r.text)


def test_pipeline_missing_function_is_503(make_client, fake_pipeline) -> None:
    fake_pipeline()  # module exists, functions do not
    r = make_client().post("/api/analyze/steps", json=TWO_STEPS)
    assert r.status_code == 503
    assert r.json()["error"]["code"] == "internal_error"


def test_pipeline_report_returned_and_args_passed(make_client, fake_pipeline) -> None:
    seen: dict = {}

    async def verify_steps(steps, *, problem=None, want_hint=True, hint_level=1):
        seen.update(steps=steps, problem=problem, want_hint=want_hint, hint_level=hint_level)
        return Report(
            status="error_found",
            first_error_index=1,
            steps=[
                StepResult(index=i, raw=s.text, latex=s.text, status="given" if i == 0 else "error", bbox=s.bbox)
                for i, s in enumerate(steps)
            ],
        )

    fake_pipeline(verify_steps=verify_steps)
    body = {
        "steps": [
            {"text": "2(x+3)=14", "bbox": {"x": 0.1, "y": 0.1, "w": 0.5, "h": 0.1}, "confidence": 0.9},
            {"text": "2x+3=14"},
        ],
        "problem": "Solve",
        "hint_level": 2,
        "want_hint": False,
    }
    r = make_client().post("/api/analyze/steps", json=body)
    assert r.status_code == 200
    report = Report.model_validate(r.json())
    assert report.status == "error_found" and report.first_error_index == 1
    assert report.steps[0].bbox is not None and report.steps[0].bbox.w == 0.5
    assert seen["problem"] == "Solve" and seen["hint_level"] == 2 and seen["want_hint"] is False
    assert seen["steps"][0].confidence == 0.9


def test_pipeline_may_return_dict(make_client, fake_pipeline) -> None:
    async def verify_steps(*a, **k):
        return {"status": "verified_correct"}

    fake_pipeline(verify_steps=verify_steps)
    r = make_client().post("/api/analyze/steps", json=TWO_STEPS)
    assert r.status_code == 200 and r.json()["status"] == "verified_correct"


# ---- error mapping ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("code", "http", "report_status"),
    [
        ("model_unavailable", 503, None),
        ("model_timeout", 503, None),
        ("model_bad_output", 503, None),
        ("internal_error", 500, None),
        ("request_invalid", 422, None),
        ("image_too_blurry", 200, "unreadable"),
        ("image_unreadable", 200, "unreadable"),
        ("no_math_found", 200, "unreadable"),
        ("unsupported_problem_type", 200, "cannot_verify"),
        ("too_few_steps", 200, "cannot_verify"),
        ("parse_failed", 200, "cannot_verify"),
    ],
)
def test_stepcheck_error_mapping(make_client, fake_pipeline, code: str, http: int, report_status) -> None:
    async def raiser(*a, **k):
        raise StepCheckError(code, "Plain message.", user_action="Do this next.")

    fake_pipeline(verify_steps=raiser, analyze_image=raiser)
    client = make_client()
    for r in (client.post("/api/analyze/steps", json=TWO_STEPS), upload(client, JPEG)):
        assert r.status_code == http, (code, r.text)
        body = r.json()
        if report_status is None:
            assert body["error"] == {
                "code": code, "message": "Plain message.", "recoverable": True, "user_action": "Do this next."
            }
        else:
            assert body["status"] == report_status
            assert body["error"]["code"] == code


def test_cannot_verify_from_steps_echoes_steps_for_editing(make_client, fake_pipeline) -> None:
    async def raiser(*a, **k):
        raise StepCheckError("unsupported_problem_type", "Word problems are not supported yet.")

    fake_pipeline(verify_steps=raiser)
    body = {"steps": [{"text": "a", "bbox": {"x": 0, "y": 0, "w": 1, "h": 0.1}}, {"text": "b"}]}
    report = Report.model_validate(make_client().post("/api/analyze/steps", json=body).json())
    assert [s.raw for s in report.steps] == ["a", "b"]
    assert [s.status for s in report.steps] == ["given", "unknown"]
    assert report.steps[0].bbox is not None


@pytest.mark.parametrize("exc", [RuntimeError(SECRET), ZeroDivisionError(SECRET), KeyError(SECRET)])
def test_pipeline_exception_becomes_internal_error_without_trace(make_client, fake_pipeline, exc, caplog) -> None:
    async def raiser(*a, **k):
        raise exc

    fake_pipeline(verify_steps=raiser, analyze_image=raiser)
    client = make_client()  # default TestClient re-raises server exceptions: proves nothing escapes
    for r in (client.post("/api/analyze/steps", json=TWO_STEPS), upload(client, JPEG)):
        assert r.status_code == 500
        assert r.json()["error"]["code"] == "internal_error"
        assert r.headers["x-request-id"]
        _assert_no_trace(r.text)


def test_pipeline_bad_return_type_is_internal_error(make_client, fake_pipeline) -> None:
    async def verify_steps(*a, **k):
        return "not a report"

    fake_pipeline(verify_steps=verify_steps)
    r = make_client().post("/api/analyze/steps", json=TWO_STEPS)
    assert r.status_code == 500
    assert r.json()["error"]["code"] == "internal_error"
    _assert_no_trace(r.text)


def test_pipeline_timeout_is_503(make_client, fake_pipeline) -> None:
    import asyncio

    async def slow(*a, **k):
        await asyncio.sleep(5)

    fake_pipeline(verify_steps=slow)
    r = make_client(STEPCHECK_REQUEST_TIMEOUT_S="0.1").post("/api/analyze/steps", json=TWO_STEPS)
    assert r.status_code == 503
    assert r.json()["error"]["code"] == "model_timeout"


def test_info_logs_do_not_contain_step_text(make_client, fake_pipeline, caplog) -> None:
    async def verify_steps(*a, **k):
        return Report(status="verified_correct")

    fake_pipeline(verify_steps=verify_steps)
    caplog.set_level(logging.INFO, logger="stepcheck")
    marker = "UNIQUE_STEP_TEXT_7731"
    r = make_client().post("/api/analyze/steps", json={"steps": [{"text": marker}, {"text": "x=1"}]})
    assert r.status_code == 200
    assert "rid=" in caplog.text
    assert marker not in caplog.text
