"""Health probing (never 500), security headers / CSP, static serving, unknown routes."""

from __future__ import annotations

import pytest

from stepcheck.api import deps
from stepcheck.api.security import DEFAULT_CSP
from tests.api._helpers import FakeProv, fake_registry


def test_health_ok_with_fake_registry(make_client) -> None:
    r = make_client().get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["mock"] is False and body["version"]
    assert body["providers"]["vision"] == {"available": True, "model": "fake-model", "detail": "ready"}
    assert set(body["providers"]) == {"vision", "text"}


@pytest.mark.parametrize(
    ("vision", "text", "detail_part"),
    [
        (FakeProv(behaviour="down"), FakeProv(), "down"),
        (FakeProv(behaviour="raise"), FakeProv(), "connection refused"),
        (FakeProv(behaviour="hang"), FakeProv(), "timed out"),
    ],
    ids=["unavailable", "raises", "hangs"],
)
def test_health_degraded(make_client, monkeypatch, vision, text, detail_part: str) -> None:
    monkeypatch.setattr(deps, "load_registry", lambda: fake_registry(vision=vision, text=text))
    r = make_client(STEPCHECK_HEALTH_TIMEOUT_S="0.2").get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "degraded"
    assert body["providers"]["vision"]["available"] is False
    assert detail_part in body["providers"]["vision"]["detail"]
    assert body["providers"]["text"]["available"] is True


def test_health_registry_missing(make_client, monkeypatch) -> None:
    monkeypatch.setattr(deps, "load_registry", lambda: None)
    r = make_client().get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "degraded"
    assert all(p["available"] is False for p in body["providers"].values())


def test_health_get_provider_raises(make_client, monkeypatch) -> None:
    monkeypatch.setattr(deps, "load_registry", lambda: fake_registry())  # KeyError for every role
    r = make_client().get("/api/health")
    assert r.status_code == 200 and r.json()["status"] == "degraded"


def test_health_reports_mock_flag(make_client) -> None:
    assert make_client(STEPCHECK_MOCK="1").get("/api/health").json()["mock"] is True


def test_real_registry_import_failure_is_degraded(make_client, monkeypatch) -> None:
    import sys

    monkeypatch.undo()  # drop the autouse fake registry, keep testing the real lazy import path
    monkeypatch.setenv("STEPCHECK_MOCK_DELAY_MS", "0")
    monkeypatch.setitem(sys.modules, "stepcheck.providers.registry", None)
    r = make_client().get("/api/health")
    assert r.status_code == 200 and r.json()["status"] == "degraded"


def test_security_headers_on_api(make_client) -> None:
    r = make_client().get("/api/health")
    assert r.headers["x-content-type-options"] == "nosniff"
    assert r.headers["content-security-policy"] == DEFAULT_CSP
    assert r.headers["x-frame-options"] == "DENY"
    assert r.headers["cache-control"] == "no-store"
    assert "access-control-allow-origin" not in r.headers  # no CORS: same-origin app
    csp = DEFAULT_CSP
    assert "script-src 'self';" in csp and "unsafe-inline" not in csp.split("script-src")[1].split(";")[0]


def test_security_headers_on_errors(make_client) -> None:
    r = make_client().get("/api/does-not-exist")
    assert r.status_code == 404 and r.json()["error"]["code"] == "request_invalid"
    assert r.headers["content-security-policy"] == DEFAULT_CSP


def test_csp_env_override(make_client) -> None:
    r = make_client(STEPCHECK_CSP="default-src 'none'").get("/api/health")
    assert r.headers["content-security-policy"] == "default-src 'none'"


def test_static_served_after_api(make_client, tmp_path) -> None:
    (tmp_path / "index.html").write_text("<!doctype html><title>t</title>hello")
    (tmp_path / "api").mkdir()
    (tmp_path / "api" / "health").write_text("shadow")  # must NOT shadow the API route
    client = make_client(web_dir=tmp_path)
    r = client.get("/")
    assert r.status_code == 200 and "hello" in r.text
    assert r.headers["content-security-policy"] == DEFAULT_CSP
    assert "cache-control" not in r.headers or r.headers["cache-control"] != "no-store"
    assert client.get("/api/health").json()["status"] == "ok"
    assert client.get("/missing.js").status_code == 404


def test_missing_web_dir_tolerated(make_client, tmp_path) -> None:
    client = make_client(web_dir=tmp_path / "nope")
    assert client.get("/").status_code == 200
    assert client.get("/api/health").status_code == 200


def test_incomplete_web_dir_tolerated(make_client, tmp_path) -> None:
    client = make_client(web_dir=tmp_path)  # exists but no index.html
    r = client.get("/")
    assert r.status_code == 404
    assert "Traceback" not in r.text
