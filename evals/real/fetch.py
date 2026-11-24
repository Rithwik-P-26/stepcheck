"""Download candidate images safely and turn accepted ones into clean, metadata-free eval files.

Images are treated strictly as data: https only, curl with a size cap, magic-byte check, Pillow
verify + reopen, nothing downloaded is ever executed or imported, no archives.
"""

from __future__ import annotations

import hashlib
import io
import subprocess
from pathlib import Path

from PIL import Image, ImageOps

from evals.real.api import USER_AGENT

MAX_DOWNLOAD_BYTES = 15_000_000
MAX_SIDE = 1600
MAX_KEPT_BYTES = 2_000_000
JPEG_QUALITY = 92
_MAGIC = {b"\xff\xd8\xff": "jpeg", b"\x89PNG\r\n\x1a\n": "png", b"RIFF": "webp"}


class RejectedDownload(Exception):
    """The bytes are not a safe, decodable raster image."""


def sniff(data: bytes) -> str | None:
    """Image type from magic bytes (jpeg | png | webp) or None."""
    for magic, kind in _MAGIC.items():
        if data.startswith(magic) and (kind != "webp" or data[8:12] == b"WEBP"):
            return kind
    return None


def safe_download(url: str, dest: Path) -> Path:
    """curl an https image into `dest` (size-capped, https-only redirects), then validate it."""
    if not url.startswith("https://"):
        raise RejectedDownload(f"not https: {url}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["curl", "--silent", "--show-error", "--fail", "--location", "--max-filesize", str(MAX_DOWNLOAD_BYTES),
           "--proto", "=https", "--proto-redir", "=https", "--max-time", "120", "-A", USER_AGENT,
           "-o", str(dest), url]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        dest.unlink(missing_ok=True)
        raise RejectedDownload(f"curl exit {proc.returncode}: {proc.stderr.strip()[:200]}")
    validate_image(dest)
    return dest


def validate_image(path: Path) -> tuple[int, int]:
    """Magic bytes + Pillow verify, then reopen and fully decode; returns (width, height)."""
    data = path.read_bytes()
    if len(data) > MAX_DOWNLOAD_BYTES or sniff(data) is None:
        path.unlink(missing_ok=True)
        raise RejectedDownload(f"{path.name}: not a jpeg/png/webp (or too large)")
    try:
        with Image.open(io.BytesIO(data)) as im:
            im.verify()
        with Image.open(io.BytesIO(data)) as im:
            im.load()
            return im.size
    except Exception as exc:  # any decoder failure means: reject the file
        path.unlink(missing_ok=True)
        raise RejectedDownload(f"{path.name}: undecodable ({exc})") from exc


def clean_copy(src: Path, dest: Path, max_side: int = MAX_SIDE) -> dict:
    """Re-encode `src` as a metadata-free JPEG: EXIF orientation applied, longest side <= max_side,
    quality >= 92, file <= 2 MB (shrinks the pixel size, never the quality, if needed)."""
    with Image.open(src) as im:
        im.load()
        orig_w, orig_h = im.size
        im = ImageOps.exif_transpose(im)
        if im.mode in ("RGBA", "LA", "P"):
            im = im.convert("RGBA")
            bg = Image.new("RGB", im.size, (255, 255, 255))
            bg.paste(im, mask=im.split()[-1])
            im = bg
        elif im.mode != "RGB":
            im = im.convert("RGB")
        side = max_side
        while True:
            out = im.copy()
            if max(out.size) > side:
                out.thumbnail((side, side), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            out.save(buf, "JPEG", quality=JPEG_QUALITY, optimize=True)  # no exif/icc/xmp passed -> stripped
            if buf.tell() <= MAX_KEPT_BYTES or side <= 600:
                break
            side = int(side * 0.85)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(buf.getvalue())
    return {"original_size": [orig_w, orig_h], "kept_size": list(out.size), "bytes": buf.tell(),
            "sha256": hashlib.sha256(buf.getvalue()).hexdigest(), "downscaled": list(out.size) != [orig_w, orig_h]}


def has_metadata(path: Path) -> bool:
    """True if a kept JPEG still carries EXIF / ICC / XMP / comment data."""
    with Image.open(path) as im:
        info = dict(im.info)
        exif = im.getexif()
    return bool(len(exif) or info.get("icc_profile") or info.get("xmp") or info.get("comment") or info.get("exif"))
