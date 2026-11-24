"""Failure injection across the real pipeline and the real HTTP app (evidence for docs/RELIABILITY.md).

Models are FakeProviders (or the real Ollama client pointed at a closed port); images are real files.
Every case checks the same contract: the student gets a clear message and a next action, nothing leaks
a stack trace, and work that was already done (the photo, readable lines, a verified error) is kept.
"""

from __future__ import annotations

import asyncio
import io
import json
import os
import signal
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from stepcheck import pipeline
from stepcheck.api.app import create_app
from stepcheck.mathcore import equivalence
from stepcheck.providers import FakeProvider, ProviderError, clear_provider_cache, set_provider_override
from stepcheck.schemas import Report, StepIn

ROOT = Path(__file__).resolve().parents[2]
SAMPLE = ROOT / "tests" / "fixtures" / "sample_homework.jpg"
SAMPLE_LINES = ["2(x+3)=14", "2x+3=14", "2x=11", "x=11/2"]
FAILURES = ROOT / "evals" / "data" / "images" / "failures"
HINT = {"hint": "Look at how the 2 multiplies what is inside the brackets in your step."}
NO_WEB = ROOT / "does-not-exist"


@pytest.fixture(autouse=True)
def _isolated(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    for name in ("STEPCHECK_MOCK", "STEPCHECK_LLM_TIMEOUT_S", "STEPCHECK_MAX_STEPS", "STEPCHECK_MAX_IMAGE_BYTES",
                 "OLLAMA_HOST", "STEPCHECK_STEP_TIMEOUT_S"):
        monkeypatch.delenv(name, raising=False)
    clear_provider_cache()
    yield
    clear_provider_cache()


@pytest.fixture(scope="module", autouse=True)
def _warm() -> None:
    equivalence.warm_up()


def reader(lines: list[Any]):
    queue = list(lines)

    def reply(prompt: str, images: list[bytes]) -> Any:
        item = queue.pop(0) if queue else ""
        if isinstance(item, BaseException):
            raise item
        return item if isinstance(item, dict) else {"latex": item, "is_math": True, "uncertain": False}

    return reply


def fakes(vision: Any, text: Any = HINT, **kw: Any) -> tuple[FakeProvider, FakeProvider]:
    v, t = FakeProvider(default=vision, model="fake-vision", **kw), FakeProvider(default=text, model="fake-text")
    set_provider_override("vision", v)
    set_provider_override("text", t)
    return v, t


@pytest.fixture
def client() -> Iterator[TestClient]:
    """No `with`: the lifespan (worker warm-up / shutdown) is tested on its own below, so the equivalence
    worker started by `_warm` survives between tests instead of rebooting for each one."""
    c = TestClient(create_app(web_dir=NO_WEB), raise_server_exceptions=False)
    yield c
    c.close()


def upload(client: TestClient, data: bytes, name: str = "photo.jpg", **params: Any) -> httpx.Response:
    return client.post("/api/analyze/image", files={"file": (name, data, "application/octet-stream")}, params=params)


def no_leak(r: httpx.Response) -> None:
    body = r.text
    assert "Traceback" not in body and ".py" not in body and "File \"" not in body
    if r.status_code != 200:
        err = r.json()["error"]
        assert err["message"] and err["code"]


# ---- 1. the vision model fails -----------------------------------------------------------------


def test_model_down_real_client_closed_port(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    """The real Ollama client against a closed port: 503 with a next action, health says degraded."""
    monkeypatch.setenv("OLLAMA_HOST", "http://127.0.0.1:1")
    clear_provider_cache()
    r = upload(client, SAMPLE.read_bytes())
    assert r.status_code == 503 and r.json()["error"]["code"] == "model_unavailable"
    assert "ollama" in r.json()["error"]["user_action"].lower()
    no_leak(r)
    h = client.get("/api/health")
    assert h.status_code == 200 and h.json()["status"] == "degraded"
    assert not h.json()["providers"]["vision"]["available"]
    # typed steps still work without any model (the hint falls back to a template)
    r2 = client.post("/api/analyze/steps", json={"steps": [{"text": "2x+3=7"}, {"text": "2x=10"}]})
    assert r2.status_code == 200 and r2.json()["status"] == "error_found"
    assert r2.json()["hint"]["source"] == "template"


def test_model_slow_every_line_times_out(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STEPCHECK_LLM_TIMEOUT_S", "0.3")
    vision, _ = fakes(reader(SAMPLE_LINES), latency_s=5.0)
    start = time.monotonic()
    r = upload(client, SAMPLE.read_bytes())
    assert time.monotonic() - start < 15
    assert r.status_code == 503 and r.json()["error"]["code"] == "model_timeout"
    assert len(vision.calls) == 4  # 2 lines x (1 try + 1 retry), then the rest are skipped
    no_leak(r)


def test_model_bad_output_on_every_call(client: TestClient) -> None:
    fakes("%%% I cannot help with that %%%")
    r = upload(client, SAMPLE.read_bytes())
    assert r.status_code == 503 and r.json()["error"]["code"] == "model_bad_output"
    assert r.json()["error"]["user_action"]
    no_leak(r)


def test_one_line_unreadable_keeps_the_rest(client: TestClient) -> None:
    bad = ProviderError("model_bad_output", "[injected]")
    fakes(reader([SAMPLE_LINES[0], bad, bad, *SAMPLE_LINES[2:]]))
    r = upload(client, SAMPLE.read_bytes(), want_hint="false")
    rep = Report.model_validate(r.json())
    assert r.status_code == 200 and rep.status == "error_found" and rep.image is not None
    assert [s.raw for s in rep.steps] == [SAMPLE_LINES[0], "", *SAMPLE_LINES[2:]]
    assert any(w.code == "line_transcription_failed" and w.step_index == 1 for w in rep.warnings)


def test_model_dies_mid_page_keeps_verified_error(client: TestClient) -> None:
    fakes(reader([SAMPLE_LINES[0], SAMPLE_LINES[1], ProviderError("model_unavailable", "[injected] down")]))
    r = upload(client, SAMPLE.read_bytes(), want_hint="false")
    rep = Report.model_validate(r.json())
    assert r.status_code == 200 and rep.status == "error_found" and rep.first_error_index == 1
    assert [s.status for s in rep.steps] == ["given", "error", "unknown", "unknown"]


# ---- 2. the hint model fails or misbehaves --------------------------------------------------------


@pytest.mark.parametrize("fault", [
    ProviderError("model_unavailable", "down"),
    "%%% not json %%%",
    {"hint": "The answer is x = 5.5, so write 2x+6=14."},
    {"hint": "Look at 9^9^9 in your step."},
], ids=["down", "bad_output", "leak", "power_tower"])
def test_hint_failures_keep_the_verified_result(client: TestClient, fault: Any) -> None:
    fakes(reader(SAMPLE_LINES), text=fault)
    start = time.monotonic()
    r = upload(client, SAMPLE.read_bytes())
    assert time.monotonic() - start < 20
    rep = Report.model_validate(r.json())
    assert r.status_code == 200 and rep.status == "error_found" and rep.first_error_index == 1
    assert rep.hint is not None and rep.hint.source == "template"
    assert "2x+6=14" not in rep.hint.text.replace(" ", "")
    assert any(w.code == "hint_fallback_template" for w in rep.warnings)


# ---- 3. bad uploads ------------------------------------------------------------------------------


def _manifest() -> list[dict]:
    rows = (FAILURES / "failures_manifest.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(r) for r in rows if r.strip()]


@pytest.mark.parametrize("item", [i for i in _manifest() if i["expected_code"] != "unsupported_problem_type"],
                         ids=lambda i: Path(i["path"]).name)
def test_bad_photos_get_a_clear_unreadable_answer(client: TestClient, item: dict) -> None:
    fakes({"latex": "", "is_math": False, "uncertain": True})  # a model that reads nothing
    r = upload(client, (ROOT / item["path"]).read_bytes())
    no_leak(r)
    if r.status_code == 415:  # rejected by the magic-byte check before decoding
        assert r.json()["error"]["code"] == "image_unreadable" and item["decodable"] is False
        return
    rep = Report.model_validate(r.json())
    assert r.status_code == 200 and rep.status == "unreadable"
    assert rep.error is not None and rep.error.code == item["expected_code"] and rep.error.user_action


def _gif(frames: int = 1, transparent: bool = False) -> bytes:
    page = Image.open(SAMPLE).convert("RGB")
    imgs = [page.convert("P", palette=Image.Palette.ADAPTIVE)]
    imgs += [Image.new("P", page.size, 0) for _ in range(frames - 1)]
    buf = io.BytesIO()
    kw: dict[str, Any] = {"save_all": frames > 1, "append_images": imgs[1:]} if frames > 1 else {}
    if transparent:
        kw["transparency"] = 0
    imgs[0].save(buf, format="GIF", **kw)
    return buf.getvalue()


@pytest.mark.parametrize("gif", [_gif(), _gif(frames=3), _gif(transparent=True)],
                         ids=["still", "animated-first-frame", "transparent"])
def test_gif_upload_is_decoded_like_any_photo(client: TestClient, gif: bytes) -> None:
    """The upload check accepts GIF, so decoding must accept it too (first frame, on white)."""
    vision, _ = fakes(reader(SAMPLE_LINES))
    r = upload(client, gif, name="work.gif", want_hint="false")
    rep = Report.model_validate(r.json())
    assert r.status_code == 200 and rep.image is not None and len(vision.calls) >= 1
    assert rep.status in ("error_found", "verified_correct", "cannot_verify")


@pytest.mark.parametrize("data", [b"GIF89a" + b"\x00" * 20, b"GIF87a\x10\x00\x10\x00" + os.urandom(64)],
                         ids=["header-only", "garbage-body"])
def test_broken_gif_is_a_clean_image_unreadable(client: TestClient, data: bytes) -> None:
    fakes(AssertionError("the vision model must not be called"))
    r = upload(client, data, name="broken.gif")
    no_leak(r)
    assert r.status_code == 200 and r.json()["status"] == "unreadable"
    assert r.json()["error"]["code"] == "image_unreadable" and r.json()["error"]["user_action"]


def test_oversized_upload_is_413_before_decoding(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STEPCHECK_MAX_IMAGE_BYTES", str(100_000))
    fakes(AssertionError("the vision model must not be called"))
    r = upload(client, SAMPLE.read_bytes() + b"\x00" * 300_000)
    assert r.status_code == 413 and r.json()["error"]["code"] == "image_unreadable"
    no_leak(r)


def test_empty_and_non_image_uploads(client: TestClient) -> None:
    fakes(AssertionError("the vision model must not be called"))
    assert upload(client, b"").status_code == 400
    r = upload(client, b"%PDF-1.7 not a photo")
    assert r.status_code == 415 and r.json()["error"]["code"] == "image_unreadable"
    r = client.post("/api/analyze/image", content=b"x", headers={"content-type": "text/plain"})
    assert r.status_code == 415
    no_leak(r)


# ---- 4. hostile typed input -------------------------------------------------------------------


def test_too_many_steps(client: TestClient) -> None:
    steps = [{"text": f"x={i}"} for i in range(100)]
    r = client.post("/api/analyze/steps", json={"steps": steps})
    assert r.status_code == 422 and r.json()["error"]["code"] == "request_invalid"
    no_leak(r)


async def test_pipeline_caps_steps_when_called_directly() -> None:
    fakes(AssertionError("no vision"), text=ProviderError("model_unavailable", "down"))
    rep = await pipeline.verify_steps([StepIn(text="2x+3=7")] + [StepIn(text="2x=4")] * 99, want_hint=False)
    assert len(rep.steps) == 25 and rep.status == "verified_correct"
    assert any(w.code == "too_many_steps" for w in rep.warnings)


def test_ten_thousand_character_step(client: TestClient) -> None:
    r = client.post("/api/analyze/steps", json={"steps": [{"text": "2x+3=7"}, {"text": "x+" * 5000}]})
    assert r.status_code == 422
    no_leak(r)


async def test_ten_thousand_character_step_in_the_pipeline_is_unknown_fast() -> None:
    fakes(AssertionError("no vision"), text=ProviderError("model_unavailable", "down"))
    start = time.monotonic()
    rep = await pipeline.verify_steps([StepIn(text="2x+3=7"), StepIn(text="x+" * 5000)], want_hint=False)
    assert time.monotonic() - start < 2
    assert rep.status == "cannot_verify" and rep.steps[1].status == "unknown"


GARBAGE = ["\u202e7=3+x2\u202c", "😀 = 🍕", "\x00\x01\x02", "ｘ＝２", "x" * 400, "\\frac{\\frac{\\frac{1}{2}}{3}}{",
           "((((((((((((((((((((((x", "]]]]", "1e999999", "NaN", "Infinity", "9^9^9^9", "x^99999999",
           "__import__('os').system('true')", "{{7*7}}", "<script>alert(1)</script>", "\\input{/etc/passwd}"]


def test_unicode_and_injection_garbage_never_500s(client: TestClient) -> None:
    fakes(AssertionError("no vision"), text=ProviderError("model_unavailable", "down"))
    for i in range(0, len(GARBAGE) - 1):
        steps = [{"text": GARBAGE[i]}, {"text": GARBAGE[i + 1]}, {"text": "x=2"}]
        r = client.post("/api/analyze/steps", json={"steps": steps})
        assert r.status_code == 200, (GARBAGE[i], r.text)
        assert r.json()["status"] in ("cannot_verify", "verified_correct", "error_found")
        no_leak(r)


async def test_pathological_algebra_is_cut_off_by_the_step_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STEPCHECK_STEP_TIMEOUT_S", "1.0")
    fakes(AssertionError("no vision"), text=ProviderError("model_unavailable", "down"))
    # degree ~150 with huge coefficients: sympy cannot finish inside the cap (same input as the engine test)
    steps = ["(3x+1)^50*(x-2)^50*(5x-7)^49 + x^13 - 7 = 0", "x = 1", "x = 1"]
    start = time.monotonic()
    rep = await pipeline.verify_steps([StepIn(text=t) for t in steps], want_hint=False)
    assert time.monotonic() - start < 8
    assert rep.status == "cannot_verify" and [s.method for s in rep.steps[1:]] == ["timeout", "timeout"]
    assert all(s.status != "error" for s in rep.steps)


# ---- 5. concurrency and disconnects -------------------------------------------------------------


async def test_concurrent_photo_requests_are_serialised() -> None:
    active = peak = 0

    async def slow_reader(prompt: str, images: list[bytes]) -> dict:
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.05)
        active -= 1
        return {"latex": "x+1=2", "is_math": True, "uncertain": False}

    fakes(slow_reader)
    app = create_app(web_dir=NO_WEB)
    files = {"file": ("p.jpg", SAMPLE.read_bytes(), "image/jpeg")}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as ac:
        rs = await asyncio.gather(*(ac.post("/api/analyze/image?want_hint=false", files=files) for _ in range(3)))
    assert [r.status_code for r in rs] == [200, 200, 200]
    assert peak == 1  # one model request at a time, across all three requests


async def test_client_disconnect_stops_the_analysis_and_frees_the_lock() -> None:
    calls = 0

    async def very_slow_reader(prompt: str, images: list[bytes]) -> dict:
        nonlocal calls
        calls += 1
        await asyncio.sleep(30)
        return {"latex": "x=1", "is_math": True, "uncertain": False}

    fakes(very_slow_reader)
    app = create_app(web_dir=NO_WEB)
    boundary = "b0undary"
    body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"p.jpg\"\r\n"
            f"Content-Type: image/jpeg\r\n\r\n").encode() + SAMPLE.read_bytes() + f"\r\n--{boundary}--\r\n".encode()
    sent = False
    disconnect_at = time.monotonic() + 0.3
    messages: list[dict] = []

    async def receive() -> dict:
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": body, "more_body": False}
        remaining = disconnect_at - time.monotonic()
        if remaining > 0:
            await asyncio.sleep(remaining)  # a cancelled peek (is_disconnected) ends here early
        return {"type": "http.disconnect"}

    async def send(message: dict) -> None:
        messages.append(message)

    scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST",
             "scheme": "http", "path": "/api/analyze/image", "raw_path": b"/api/analyze/image", "query_string": b"",
             "headers": [(b"content-type", f"multipart/form-data; boundary={boundary}".encode()),
                         (b"content-length", str(len(body)).encode())],
             "client": ("127.0.0.1", 1), "server": ("t", 80), "root_path": ""}
    start = time.monotonic()
    await asyncio.wait_for(app(scope, receive, send), timeout=10)
    assert time.monotonic() - start < 5  # not the 30 s the model call would take
    assert calls == 1
    # the lock is free again: the next request runs at once
    fakes(reader(SAMPLE_LINES))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as ac:
        r = await asyncio.wait_for(ac.post("/api/analyze/steps", json={"steps": [{"text": "x+1=2"}, {"text": "x=1"}]}),
                                   timeout=5)
    assert r.status_code == 200 and r.json()["status"] == "verified_correct"


# ---- 6. shutdown leaves no processes behind ------------------------------------------------------


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    # a zombie still answers kill(0); it has exited but was not reaped yet
    out = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
    return bool(out) and not out.startswith("Z")


def test_app_lifespan_shutdown_stops_equivalence_workers() -> None:
    fakes(AssertionError("no vision"))
    with TestClient(create_app(web_dir=NO_WEB)) as c:
        assert c.post("/api/analyze/steps", json={"steps": [{"text": "x+1=2"}, {"text": "x=1"}]}).status_code == 200
        pids = equivalence._POOL.pids()
        assert pids, "lifespan start-up should have started a worker"
    deadline = time.monotonic() + 5
    while any(_alive(p) for p in pids) and time.monotonic() < deadline:
        time.sleep(0.1)
    assert not any(_alive(p) for p in pids)


def test_server_ctrl_c_leaves_no_worker_processes() -> None:
    """A real uvicorn process (on a Unix socket, no TCP port), stopped with SIGINT like Ctrl-C."""
    import tempfile

    short = tempfile.mkdtemp(prefix="sc-", dir="/tmp")  # AF_UNIX paths must stay under ~104 bytes on macOS
    sock = Path(short) / "s.sock"
    env = {**os.environ, "STEPCHECK_MOCK": "0", "OLLAMA_HOST": "http://127.0.0.1:1", "PYTHONPATH": str(ROOT / "src")}
    proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "stepcheck.api.app:app", "--uds", str(sock),
                             "--log-level", "warning"], cwd=ROOT, env=env, stdout=subprocess.DEVNULL,
                            stderr=subprocess.PIPE)
    try:
        transport = httpx.HTTPTransport(uds=str(sock))
        with httpx.Client(transport=transport, base_url="http://s", timeout=30) as hc:
            deadline = time.monotonic() + 60
            while True:
                try:
                    if hc.get("/api/health").status_code == 200:
                        break
                except httpx.TransportError:
                    pass
                if proc.poll() is not None or time.monotonic() > deadline:
                    pytest.fail("server did not start: " + (proc.stderr.read() if proc.stderr else b"").decode()[-800:])
                time.sleep(0.2)
            r = hc.post("/api/analyze/steps", json={"steps": [{"text": "2x+3=7"}, {"text": "2x=4"}]})
            assert r.status_code == 200 and r.json()["status"] == "verified_correct"
        kids = [int(p) for p in subprocess.run(["pgrep", "-P", str(proc.pid)], capture_output=True,
                                               text=True).stdout.split()]
        assert kids, "the warm-up should have started an equivalence worker"
        proc.send_signal(signal.SIGINT)
        assert proc.wait(timeout=20) is not None
        deadline = time.monotonic() + 5
        while any(_alive(k) for k in kids) and time.monotonic() < deadline:
            time.sleep(0.1)
        assert not any(_alive(k) for k in kids), kids
        assert b"Traceback" not in (proc.stderr.read() if proc.stderr else b"")
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        sock.unlink(missing_ok=True)
        os.rmdir(short)


# ---- 7. upload edge cases found in review -----------------------------------------------------------


def _multipart(data: bytes, boundary: str = "B0UND", close: bool = True) -> tuple[bytes, dict]:
    head = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"p.jpg\"\r\n"
            f"Content-Type: image/jpeg\r\n\r\n").encode()
    tail = f"\r\n--{boundary}--\r\n".encode() if close else b""
    return head + data + tail, {"content-type": f"multipart/form-data; boundary={boundary}"}


def test_cut_off_upload_is_rejected_not_analysed(client: TestClient) -> None:
    """Found by review: a body that ended mid-file was accepted and half a JPEG was analysed."""
    fakes(AssertionError("the vision model must not be called"))
    data = SAMPLE.read_bytes()
    body, headers = _multipart(data[: len(data) // 2], close=False)
    r = client.post("/api/analyze/image", content=body, headers=headers)
    assert r.status_code == 400 and r.json()["error"]["code"] == "request_invalid"
    assert "cut off" in r.json()["error"]["message"]
    no_leak(r)


def test_oversized_json_body_is_not_described_as_a_photo(client: TestClient) -> None:
    r = client.post("/api/analyze/steps", content=b"{" + b" " * (1024 * 1024 + 10) + b"}",
                    headers={"content-type": "application/json"})
    assert r.status_code == 413 and r.json()["error"]["code"] == "request_invalid"
    assert "photo" not in r.json()["error"]["user_action"].lower()


async def test_upload_interrupted_by_the_client_is_a_clean_400() -> None:
    """Found by review: ClientDisconnect mid-upload escaped as an unhandled 500 with a logged traceback."""
    fakes(AssertionError("the vision model must not be called"))
    app = create_app(web_dir=NO_WEB)
    body, headers = _multipart(SAMPLE.read_bytes(), close=False)
    chunks = [{"type": "http.request", "body": body[:4000], "more_body": True}, {"type": "http.disconnect"}]
    sent: list[dict] = []

    async def receive() -> dict:
        return chunks.pop(0) if chunks else {"type": "http.disconnect"}

    async def send(message: dict) -> None:
        sent.append(message)

    scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST", "scheme": "http",
             "path": "/api/analyze/image", "raw_path": b"/api/analyze/image", "query_string": b"",
             "headers": [(k.encode(), v.encode()) for k, v in headers.items()],
             "client": ("127.0.0.1", 1), "server": ("t", 80), "root_path": ""}
    await asyncio.wait_for(app(scope, receive, send), timeout=5)
    start = next(m for m in sent if m["type"] == "http.response.start")
    assert start["status"] == 400


# ---- 8. pipeline edge cases found in review --------------------------------------------------------


async def test_unread_starting_line_is_reported_as_not_checked() -> None:
    """Found by review: with step 1 unreadable the report could say 'correct' without mentioning it."""
    fakes(AssertionError("no vision"), text=ProviderError("model_unavailable", "down"))
    rep = await pipeline.verify_steps([StepIn(text="@@@ ###"), StepIn(text="2x=5"), StepIn(text="x=2.5"),
                                       StepIn(text="x=5/2")], want_hint=False)
    assert rep.status == "verified_correct"
    note = next(w for w in rep.warnings if w.code == "steps_not_checked")
    assert "step 1" in note.message.lower() or "steps 1" in note.message.lower()


async def test_failed_line_warnings_only_point_at_reported_steps(monkeypatch: pytest.MonkeyPatch) -> None:
    """Found by review: after the max-steps cap, a failed later line got a warning for a step not in the report."""
    monkeypatch.setenv("STEPCHECK_MAX_STEPS", "2")
    bad = ProviderError("model_bad_output", "[injected]")
    fakes(reader([*SAMPLE_LINES[:3], bad, bad]))
    rep = await pipeline.analyze_image(SAMPLE.read_bytes(), want_hint=False)
    assert len(rep.steps) <= 2
    assert all(w.step_index is None or w.step_index < len(rep.steps) for w in rep.warnings), rep.warnings
