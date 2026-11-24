"""In-memory multipart reading with a hard size cap, plus image magic-byte sniffing.

Starlette's own form parser spools files over 1 MB to a temporary file on disk; uploads here must never
touch disk, so the body is streamed through python-multipart and only the `file` part is kept in memory.
The client's filename and declared part content type are ignored: the bytes decide.
"""

from __future__ import annotations

from typing import Literal

from fastapi import Request
from starlette.requests import ClientDisconnect
from python_multipart.exceptions import MultipartParseError
from python_multipart.multipart import MultipartParser, parse_options_header

from stepcheck.api.errors import HTTPAppError

ImageKind = Literal["jpeg", "png", "webp", "gif"]
FILE_FIELD = b"file"
_HEIF_BRANDS = {b"heic", b"heix", b"hevc", b"hevx", b"heim", b"heis", b"mif1", b"msf1"}
_RETAKE = "Upload a JPEG or PNG photo of your working."


def sniff_image(data: bytes) -> ImageKind:
    """Return the image format from magic bytes, or raise HTTPAppError(415, image_unreadable)."""
    if data.startswith(b"\xff\xd8\xff"):
        return "jpeg"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp"
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return "gif"
    if len(data) >= 12 and data[4:8] == b"ftyp":
        brand = data[8:12]
        if brand in _HEIF_BRANDS:
            raise HTTPAppError(
                415,
                "image_unreadable",
                "HEIC/HEIF photos (the iPhone default) are not supported yet.",
                user_action="Export the photo as JPEG (or set Camera > Formats > Most Compatible) and try again.",
            )
        raise HTTPAppError(415, "image_unreadable", "This image format is not supported.", user_action=_RETAKE)
    raise HTTPAppError(
        415, "image_unreadable", "That file does not look like a photo we can read.", user_action=_RETAKE
    )



class _FileCollector:
    """python-multipart callbacks that keep only the first `file` part, in memory, up to `max_bytes`."""

    def __init__(self, max_bytes: int) -> None:
        self.max_bytes = max_bytes
        self.chunks: list[bytes] = []
        self.size = 0
        self.file_parts = 0
        self.file_complete = False  # the kept `file` part reached its closing boundary
        self.too_large = False
        self._field = b""
        self._value = b""
        self._headers: dict[bytes, bytes] = {}
        self._collecting = False

    def callbacks(self) -> dict:
        return {
            "on_part_begin": self._part_begin,
            "on_header_field": self._header_field,
            "on_header_value": self._header_value,
            "on_header_end": self._header_end,
            "on_headers_finished": self._headers_finished,
            "on_part_data": self._part_data,
            "on_part_end": self._part_end,
        }

    def _part_begin(self) -> None:
        self._headers = {}
        self._collecting = False

    def _header_field(self, data: bytes, start: int, end: int) -> None:
        self._field += data[start:end]

    def _header_value(self, data: bytes, start: int, end: int) -> None:
        self._value += data[start:end]

    def _header_end(self) -> None:
        self._headers[self._field.lower()] = self._value
        self._field = b""
        self._value = b""

    def _headers_finished(self) -> None:
        _, disp = parse_options_header(self._headers.get(b"content-disposition", b""))
        is_file_field = disp.get(b"name") == FILE_FIELD
        self._collecting = is_file_field and self.file_parts == 0
        self.file_parts += int(is_file_field)

    def _part_end(self) -> None:
        if self._collecting:
            self.file_complete = True
            self._collecting = False

    def _part_data(self, data: bytes, start: int, end: int) -> None:
        if not self._collecting or self.too_large:
            return
        self.size += end - start
        if self.size > self.max_bytes:
            self.too_large = True
            self.chunks.clear()
            return
        self.chunks.append(data[start:end])


async def read_image_upload(request: Request, max_bytes: int) -> bytes:
    """Stream a multipart/form-data body and return the bytes of its `file` part (<= max_bytes)."""
    ctype, params = parse_options_header(request.headers.get("content-type"))
    boundary = params.get(b"boundary")
    if ctype != b"multipart/form-data" or not boundary:
        raise HTTPAppError(
            415,
            "request_invalid",
            "Send the photo as multipart/form-data with a field named 'file'.",
            user_action="Choose a photo and try again.",
        )

    collector = _FileCollector(max_bytes)
    parser = MultipartParser(boundary, collector.callbacks())
    try:
        async for chunk in request.stream():
            if chunk:
                parser.write(chunk)
            if collector.too_large:
                break
        else:
            parser.finalize()
    except MultipartParseError:
        raise HTTPAppError(
            400, "request_invalid", "The upload was malformed.", user_action="Try uploading again."
        ) from None
    except ClientDisconnect:  # the student closed the page mid-upload: nobody is waiting for an answer
        raise HTTPAppError(400, "request_invalid", "The upload was interrupted.", user_action="Try uploading again.") from None

    if collector.too_large:
        raise HTTPAppError(
            413,
            "image_unreadable",
            f"The photo is too large (limit is {max(1, max_bytes // (1024 * 1024))} MB).",
            user_action="Use a smaller photo, or crop it to just your working.",
        )
    if collector.file_parts == 0:
        raise HTTPAppError(
            400, "request_invalid", "No photo was attached (expected a field named 'file').",
            user_action="Choose a photo and try again.",
        )
    if not collector.file_complete:  # the body ended before the file part's closing boundary
        raise HTTPAppError(
            400, "request_invalid", "The photo upload was cut off before it finished.", user_action="Try uploading again."
        )
    data = b"".join(collector.chunks)
    if not data:
        raise HTTPAppError(400, "image_unreadable", "The photo file is empty.", user_action=_RETAKE)
    return data
