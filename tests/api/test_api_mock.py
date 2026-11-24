"""Mock mode: fixtures served and validated, routing rules for analyze endpoints, artificial delay."""

from __future__ import annotations

import time

import pytest

from stepcheck.schemas import Report
from tests.api._helpers import FIXTURES, JPEG, upload

FIXTURE_NAMES = sorted(p.stem.removeprefix("report_") for p in FIXTURES.glob("report_*.json"))


def test_fixture_list_not_empty() -> None:
    assert {"error_photo", "correct_typed", "cannot_verify_word_problem", "unreadable_blurry"} <= set(FIXTURE_NAMES)


@pytest.mark.parametrize("name", FIXTURE_NAMES)
def test_mock_endpoint_serves_every_fixture(make_client, name: str) -> None:
    client = make_client(STEPCHECK_MOCK="1")
    r = client.get(f"/api/mock/{name}")
    assert r.status_code == 200
    expected = Report.model_validate_json((FIXTURES / f"report_{name}.json").read_bytes())
    assert Report.model_validate(r.json()) == expected


@pytest.mark.parametrize("name", ["nope", "..%2F..%2Fpyproject", "Error_Photo", "a" * 65])
def test_mock_unknown_or_bad_name_is_404_json(make_client, name: str) -> None:
    r = make_client(STEPCHECK_MOCK="1").get(f"/api/mock/{name}")
    assert r.status_code == 404
    assert r.json()["error"]["code"] == "request_invalid"


def test_mock_endpoint_disabled_without_mock_flag(make_client) -> None:
    r = make_client().get("/api/mock/error_photo")
    assert r.status_code == 404
    assert r.json()["error"]["code"] == "request_invalid"


def test_mock_image_returns_error_photo(make_client) -> None:
    r = upload(make_client(STEPCHECK_MOCK="1"), JPEG)
    assert r.status_code == 200
    assert r.json()["status"] == "error_found"
    assert r.json()["image"]["data_url"].startswith("data:image/jpeg;base64,")


def test_mock_image_still_validates_bytes(make_client) -> None:
    r = upload(make_client(STEPCHECK_MOCK="1"), b"not an image at all")
    assert r.status_code == 415
    assert r.json()["error"]["code"] == "image_unreadable"


@pytest.mark.parametrize(
    ("body", "status"),
    [
        ({"steps": [{"text": "3x-5=10"}, {"text": "3x=15"}]}, "verified_correct"),
        ({"steps": [{"text": "a word problem"}, {"text": "d=60t"}]}, "cannot_verify"),
        ({"steps": [{"text": "x=1"}, {"text": "x=1"}], "problem": "WORD problem"}, "cannot_verify"),
    ],
)
def test_mock_steps_routing(make_client, body: dict, status: str) -> None:
    r = make_client(STEPCHECK_MOCK="1").post("/api/analyze/steps", json=body)
    assert r.status_code == 200
    assert r.json()["status"] == status


def test_mock_delay_is_applied(make_client) -> None:
    client = make_client(STEPCHECK_MOCK="1", STEPCHECK_MOCK_DELAY_MS="200")
    t0 = time.perf_counter()
    r = client.post("/api/analyze/steps", json={"steps": [{"text": "x=1"}]})
    assert r.status_code == 200
    assert time.perf_counter() - t0 >= 0.19
