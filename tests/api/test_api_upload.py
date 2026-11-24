"""Image upload robustness: size limits, magic bytes, content type, no disk writes."""

from __future__ import annotations

import tempfile

import pytest

from stepcheck.schemas import Report
from tests.api._helpers import JPEG, PNG, upload

OK_REPORT = Report(status="verified_correct")


@pytest.fixture
def echo_pipeline(fake_pipeline):
    """Fake pipeline that records what analyze_image received."""
    seen: dict = {}

    async def analyze_image(data: bytes, *, mode: str = "lines", want_hint: bool = True) -> Report:
        seen.update(data=data, mode=mode, want_hint=want_hint)
        return OK_REPORT

    fake_pipeline(analyze_image=analyze_image)
    return seen


@pytest.mark.parametrize(
    "data",
    [
        JPEG,
        PNG,
        b"RIFF\x00\x00\x00\x00WEBPVP8 " + b"\x00" * 32,
        b"GIF89a" + b"\x00" * 32,
        b"GIF87a" + b"\x00" * 32,
    ],
    ids=["jpeg", "png", "webp", "gif89", "gif87"],
)
def test_accepted_formats_reach_pipeline_unchanged(make_client, echo_pipeline, data: bytes) -> None:
    r = upload(make_client(), data, mode="full", want_hint="false")
    assert r.status_code == 200, r.text
    assert echo_pipeline == {"data": data, "mode": "full", "want_hint": False}


@pytest.mark.parametrize(
    "data",
    [b"hello world", b"%PDF-1.7\n...", b"<svg xmlns='http://www.w3.org/2000/svg'/>", b"\x00" * 100, b"BM" + b"\0" * 60],
    ids=["text", "pdf", "svg", "zeros", "bmp"],
)
def test_bad_bytes_rejected(make_client, echo_pipeline, data: bytes) -> None:
    # Declared content type is a lie on purpose: the server must trust bytes, not headers.
    r = upload(make_client(), data, ctype="image/jpeg")
    assert r.status_code == 415
    assert r.json()["error"]["code"] == "image_unreadable"
    assert echo_pipeline == {}


def test_heic_rejected_with_clear_message(make_client, echo_pipeline) -> None:
    heic = b"\x00\x00\x00\x18ftypheic\x00\x00\x00\x00mif1heic" + b"\x00" * 32
    r = upload(make_client(), heic, filename="IMG_0001.HEIC", ctype="image/heic")
    assert r.status_code == 415
    err = r.json()["error"]
    assert err["code"] == "image_unreadable"
    assert "HEIC" in err["message"]
    assert "JPEG" in err["user_action"]


def test_empty_file_rejected(make_client, echo_pipeline) -> None:
    r = upload(make_client(), b"")
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "image_unreadable"


def test_missing_file_field(make_client, echo_pipeline) -> None:
    r = make_client().post("/api/analyze/image", files={"photo": ("a.jpg", JPEG, "image/jpeg")})
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "request_invalid"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"json": {"file": "abc"}},
        {"content": JPEG, "headers": {"content-type": "image/jpeg"}},
        {"content": b"x", "headers": {"content-type": "multipart/form-data"}},  # no boundary
    ],
    ids=["json", "raw-jpeg", "no-boundary"],
)
def test_wrong_request_content_type(make_client, echo_pipeline, kwargs: dict) -> None:
    r = make_client().post("/api/analyze/image", **kwargs)
    assert r.status_code == 415
    assert r.json()["error"]["code"] == "request_invalid"


def test_malformed_multipart(make_client, echo_pipeline) -> None:
    r = make_client().post(
        "/api/analyze/image",
        content=b"--b\r\nthis is not a header line\r\n\r\n",
        headers={"content-type": "multipart/form-data; boundary=b"},
    )
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "request_invalid"
    assert echo_pipeline == {}


def test_invalid_mode_query(make_client, echo_pipeline) -> None:
    r = upload(make_client(), JPEG, mode="bogus")
    assert r.status_code == 422
    assert r.json()["error"]["code"] == "request_invalid"


def test_file_over_limit_is_413(make_client, echo_pipeline) -> None:
    # Body is under the body guard (limit + 64 KB framing) so the streaming reader's own cap fires.
    client = make_client(STEPCHECK_MAX_IMAGE_BYTES="1000")
    r = upload(client, PNG + b"\x00" * 2000)
    assert r.status_code == 413
    assert r.json()["error"]["code"] == "image_unreadable"
    assert echo_pipeline == {}


def test_declared_content_length_over_limit_is_413(make_client, echo_pipeline) -> None:
    client = make_client(STEPCHECK_MAX_IMAGE_BYTES="1000")
    r = upload(client, PNG + b"\x00" * 200_000)
    assert r.status_code == 413
    assert r.json()["error"]["code"] == "image_unreadable"


def test_chunked_body_over_limit_is_413(make_client, echo_pipeline) -> None:
    """No Content-Length: the streaming guard must still stop it."""
    client = make_client(STEPCHECK_MAX_IMAGE_BYTES="1000")

    def body():
        yield b"--b\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a\"\r\n\r\n"
        yield PNG
        for _ in range(50):
            yield b"\x00" * 10_000
        yield b"\r\n--b--\r\n"

    r = client.post(
        "/api/analyze/image", content=body(), headers={"content-type": "multipart/form-data; boundary=b"}
    )
    assert r.status_code == 413
    assert echo_pipeline == {}


def test_file_exactly_at_limit_is_accepted(make_client, echo_pipeline) -> None:
    data = PNG + b"\x00" * (1000 - len(PNG))
    r = upload(make_client(STEPCHECK_MAX_IMAGE_BYTES="1000"), data)
    assert r.status_code == 200
    assert echo_pipeline["data"] == data


def test_uploads_never_touch_disk(make_client, echo_pipeline, monkeypatch) -> None:
    def boom(*a, **k):
        raise AssertionError("upload was spooled to disk")

    for name in ("SpooledTemporaryFile", "NamedTemporaryFile", "TemporaryFile", "mkstemp"):
        monkeypatch.setattr(tempfile, name, boom)
    big = JPEG + b"\x00" * (3 * 1024 * 1024)  # > Starlette's 1 MB spool threshold
    r = upload(make_client(), big)
    assert r.status_code == 200
    assert echo_pipeline["data"] == big


def test_client_filename_ignored(make_client, echo_pipeline) -> None:
    r = upload(make_client(), PNG, filename="../../etc/passwd", ctype="text/plain")
    assert r.status_code == 200
    assert echo_pipeline["data"] == PNG
