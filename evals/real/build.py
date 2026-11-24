"""Build the real-photo eval set from `evals/real/picks.json`.

For every pick: re-verify the licence on the file's own page (Commons extmetadata, or the Openverse
detail record plus the Flickr page's declared licence), download the original into the scratch dir
(`evals/data/real/_incoming/`, reused if already there), validate it, optionally crop to one problem,
then write a clean JPEG (EXIF/GPS stripped, longest side <= 1600 px, quality 92, <= 2 MB) into
`images/` (labelled set) or `failures/` (failure set). Writes `sources.json` and `ATTRIBUTION.md`.

  uv run python -m evals.real.build            # build images + sources.json + ATTRIBUTION.md
  uv run python -m evals.real.build --review   # (re)write REVIEW.md from labels.jsonl + sources.json
  uv run python -m evals.real.build --clean    # delete the scratch download dir
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import logging
import re
import shutil
import sys
import urllib.parse
from pathlib import Path

from PIL import Image, ImageOps

from evals.real import api
from evals.real.fetch import RejectedDownload, clean_copy, has_metadata, safe_download

log = logging.getLogger("evals.real.build")

HERE = Path(__file__).resolve().parent
REAL = HERE.parents[0] / "data" / "real"
INCOMING = REAL / "_incoming"
PICKS = HERE / "picks.json"
LICENCE_URLS = {
    "CC0": "https://creativecommons.org/publicdomain/zero/1.0/",
    "Public domain": "https://en.wikipedia.org/wiki/Public_domain",
}


def _orig_path(pick: dict) -> Path:
    return INCOMING / "orig" / (hashlib.sha1(pick["key"].encode()).hexdigest()[:16] + ".img")


_META_CACHE: dict[str, dict] = {}


def _clean_author(text: str) -> str:
    """Drop wiki signature noise such as '(Talk) No machine-readable author provided...'."""
    return re.split(r"\s*\((?:talk|Talk|discussion)\)", " ".join(text.split()))[0].strip() or "unknown"


def metadata(pick: dict) -> dict:
    """Licence + credit metadata, verified on the file's own page (once per run per file).
    Raises ValueError if the licence is not allowed."""
    if pick["key"] in _META_CACHE:
        return _META_CACHE[pick["key"]]
    if pick["source"] == "wikimedia_commons":
        (info,) = api.commons_imageinfo([pick["key"]])
        lic = info["licence"]
        meta = {"title": info["title"].removeprefix("File:"), "source_page": info["source_page"],
                "file_url": info["file_url"], "author": _clean_author(info["author"] or info["credit"] or "unknown"),
                "licence": lic, "licence_url": info["licence_url"] or LICENCE_URLS.get(lic, ""),
                "original_size": [info["width"], info["height"]], "licence_verified_on": "Commons file page "
                "(extmetadata LicenseShortName/LicenseUrl)"}
    elif pick["source"] == "openverse":
        rec = api.openverse_detail(pick["key"])
        if rec is None:
            raise ValueError("Openverse detail record not found")
        landing = rec.get("foreign_landing_url", "")
        page_lic = api.flickr_page_licence(landing)
        ov_lic = f"CC {rec['license'].upper()} {rec['license_version']}" if rec["license"] not in ("cc0", "pdm") \
            else ("CC0 1.0" if rec["license"] == "cc0" else "Public Domain Mark 1.0")
        page_name = api.cc_url_to_name(page_lic or "")
        if not page_name or page_name.lower() != ov_lic.lower():
            raise ValueError(f"licence mismatch or missing on source page: openverse={ov_lic} page={page_lic}")
        meta = {"title": rec.get("title") or pick["key"], "source_page": landing, "file_url": rec["url"],
                "author": rec.get("creator") or "unknown", "licence": ov_lic, "licence_url": page_lic,
                "original_size": [rec.get("width"), rec.get("height")], "openverse_id": rec["id"],
                "licence_verified_on": "Openverse detail record + licence declared on the Flickr photo page"}
    else:
        raise ValueError(f"unknown source {pick['source']}")
    if not api.licence_ok(meta["licence"]):
        raise ValueError(f"licence not allowed: {meta['licence']!r}")
    _META_CACHE[pick["key"]] = meta
    return meta


def build_one(pick: dict, today: str) -> dict:
    meta = metadata(pick)
    orig = _orig_path(pick)
    fetched = pick.get("fetched", "original")
    if fetched == "commons_thumb_1920":
        name = urllib.parse.quote(pick["key"].removeprefix("File:").replace(" ", "_"))
        orig_w = meta["original_size"][0] or 1920
        # Wikimedia serves fixed thumbnail widths; asking for the full width redirects to the (rate-limited) original
        width = next((b for b in (1920, 1280, 960, 500, 330) if b < orig_w), orig_w)
        download_url = f"https://commons.wikimedia.org/wiki/Special:FilePath/{name}?width={width}"
    else:
        download_url = meta["file_url"]
    if not orig.is_file():
        safe_download(download_url, orig)
    with Image.open(orig) as im:
        downloaded_size = list(ImageOps.exif_transpose(im).size)
    src = orig
    adaptations = []
    if downloaded_size != meta["original_size"]:
        adaptations.append(f"taken from the host's {downloaded_size[0]}x{downloaded_size[1]} px rendition of the "
                           f"{meta['original_size'][0]}x{meta['original_size'][1]} px original")
    if pick.get("crop"):
        x0, y0, x1, y1 = pick["crop"]
        with Image.open(orig) as im:
            im.load()
            cropped = ImageOps.exif_transpose(im).crop((x0, y0, x1, y1))  # crop boxes are in upright pixels
            src = INCOMING / "crop" / (orig.stem + f"_{x0}_{y0}_{x1}_{y1}.png")
            src.parent.mkdir(parents=True, exist_ok=True)
            cropped.save(src, "PNG")
        adaptations.append(f"cropped to the region ({x0},{y0})-({x1},{y1}) of the downloaded image")
    if pick.get("rotate"):
        with Image.open(src) as im:
            im.load()
            rotated = im.rotate(pick["rotate"], expand=True)
        src = INCOMING / "crop" / (orig.stem + f"_rot{pick['rotate']}.png")
        src.parent.mkdir(parents=True, exist_ok=True)
        rotated.save(src, "PNG")
        adaptations.append(f"rotated {pick['rotate']} degrees")
    sub = "images" if pick["kind"] == "labelled" else "failures"
    dest = REAL / sub / pick["out"]
    info = clean_copy(src, dest)
    if has_metadata(dest):
        raise RuntimeError(f"{dest.name}: metadata survived re-encoding")
    if info["downscaled"]:
        adaptations.append(f"downscaled to {info['kept_size'][0]}x{info['kept_size'][1]} px")
    adaptations.append("re-encoded as JPEG (quality 92) with all EXIF/GPS/camera metadata removed")
    return {"source_id": pick["source_id"], "path": f"{sub}/{pick['out']}", "kind": pick["kind"],
            "source": pick["source"], **meta, "downloaded_url": download_url,
            "downloaded_size": downloaded_size, "retrieved": today, "kept_size": info["kept_size"],
            "kept_bytes": info["bytes"], "sha256": info["sha256"], "adaptations": adaptations,
            "share_alike": "BY-SA" in meta["licence"].upper()}


def write_attribution(entries: list[dict]) -> None:
    lines = ["# Attribution for the real photos", "",
             "Every image in `images/` and `failures/` comes from Wikimedia Commons or from Openverse (Flickr), "
             "under CC0, public domain, CC BY or CC BY-SA. The licence was checked on each file's own page on "
             f"the retrieval date. Machine-readable details (direct file URL, original pixel size, sha256): "
             "`sources.json`.", "",
             "**Changes made to every file (adaptations):** EXIF/GPS/camera metadata removed and re-encoded as "
             "JPEG (quality 92); where noted, cropped to one problem and/or downscaled so the longest side is "
             "at most 1600 px. No pixels were edited otherwise: no mistakes were added, removed or retouched.", "",
             "**Share-alike:** files from CC BY-SA originals are adapted works and stay under the same CC BY-SA "
             "licence (version as listed). Anyone reusing them must keep the credit line and the licence.", "",
             "| File | Title (source page) | Author | Licence | Changes |", "|---|---|---|---|---|"]
    for e in entries:
        title = e["title"].replace("|", "/")
        author = " ".join(e["author"].split()).replace("|", "/")[:80]
        lic = f"[{e['licence']}]({e['licence_url']})" if e["licence_url"] else e["licence"]
        lines.append(f"| `{e['path']}` | [{title}]({e['source_page']}) | {author} | {lic} | "
                     f"{'; '.join(e['adaptations'])} |")
    (REAL / "ATTRIBUTION.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_review() -> None:
    rows = [json.loads(x) for x in (REAL / "labels.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    order = {"low": 0, "medium": 1, "high": 2}
    rows.sort(key=lambda r: (order[r["label_confidence"]], not r["label"]["has_error"], r["id"]))
    lines = ["# Owner review of the AI-written labels (about 10 minutes)", "",
             "These labels were written by Claude (an AI) from looking at each photo; no human has checked them "
             "yet. Open each image, compare it with the transcription, and tick the box if both the "
             "transcription and the verdict are right. Least certain labels come first. If one is wrong, fix "
             "`labels.jsonl` and re-run `uv run python -m evals.real.verify_labels`.", "",
             "Verdict: `correct` = no mistake in the working; `error @k (type)` = steps[k] is the first wrong "
             "line (steps[0] is the starting line).", "",
             "| OK? | id | image | transcription (steps, top to bottom) | verdict | confidence | what to check |",
             "|---|---|---|---|---|---|---|"]
    for r in rows:
        lab = r["label"]
        verdict = (f"error @{lab['first_error_index']} ({lab['error_type']})" if lab["has_error"] else "correct")
        steps = "<br>".join(f"{i}: `{s}`" for i, s in enumerate(r["steps"]))
        check = r.get("notes", "").replace("|", "/") if r["label_confidence"] != "high" else ""
        lines.append(f"| [ ] | {r['id']} | [{r['image']}]({r['image']}) | {steps} | {verdict} | "
                     f"{r['label_confidence']} | {check} |")
    manifest = REAL / "failures" / "failures_manifest.jsonl"
    if manifest.is_file():
        lines += ["", "## Failure photos (expected safe outcome)", "",
                  "Tick if the expected error code is the right safe outcome for the photo.", "",
                  "| OK? | image | expected code | also acceptable | description |", "|---|---|---|---|---|"]
        for x in manifest.read_text(encoding="utf-8").splitlines():
            if x.strip():
                f = json.loads(x)
                lines.append(f"| [ ] | [failures/{f['path']}](failures/{f['path']}) | {f['expected_code']} | "
                             f"{', '.join(f.get('also_acceptable', [])) or '-'} | {f['description'].replace('|', '/')} |")
    (REAL / "REVIEW.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--review", action="store_true", help="only (re)write REVIEW.md")
    ap.add_argument("--clean", action="store_true", help="delete the scratch download directory")
    ap.add_argument("--only", nargs="*", help="build only these source_ids (others are kept from sources.json)")
    args = ap.parse_args(argv)
    if args.clean:
        shutil.rmtree(INCOMING, ignore_errors=True)
        return 0
    if args.review:
        write_review()
        return 0
    picks = json.loads(PICKS.read_text(encoding="utf-8"))
    today = dt.date.today().isoformat()
    old = {}
    if (REAL / "sources.json").is_file():
        old = {e["path"]: e for e in json.loads((REAL / "sources.json").read_text(encoding="utf-8"))}
    entries, failed = [], []
    for pick in picks:
        path = f"{'images' if pick['kind'] == 'labelled' else 'failures'}/{pick['out']}"
        if args.only is not None and pick["source_id"] not in args.only and path in old:
            entries.append(old[path])
            continue
        try:
            entries.append(build_one(pick, today))
            log.info("kept %s <- %s", path, pick["key"])
        except (ValueError, RejectedDownload, RuntimeError) as exc:
            failed.append((pick["source_id"], str(exc)))
            log.error("REJECTED %s (%s): %s", pick["source_id"], pick["key"], exc)
    (REAL / "sources.json").write_text(json.dumps(entries, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    write_attribution(entries)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
