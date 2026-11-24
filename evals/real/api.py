"""Tiny, polite clients for the two allowed image sources: Wikimedia Commons and Openverse.

Only metadata (JSON) is fetched here. Image bytes are fetched by `evals.real.fetch` with curl limits.
A generic User-Agent is sent and nothing personal goes into any request.
"""

from __future__ import annotations

import html
import logging
import re
import time

import httpx

log = logging.getLogger(__name__)

USER_AGENT = "StepCheck-research/0.1 (open-source hackathon project)"
COMMONS_API = "https://commons.wikimedia.org/w/api.php"
OPENVERSE_API = "https://api.openverse.org/v1/images/"
_REJECT_MARKERS = ("non-commercial", "noncommercial", "noderiv", "fair use", "copyrighted")
_DELAY_S = 3.0
_MAX_RETRIES = 4


def _get(c: httpx.Client, url: str, params: dict | None = None) -> httpx.Response:
    """GET with a fixed polite delay; on HTTP 429 wait Retry-After (capped) and retry a few times."""
    for attempt in range(_MAX_RETRIES + 1):
        r = c.get(url, params=params)
        time.sleep(_DELAY_S)
        if r.status_code != 429 or attempt == _MAX_RETRIES:
            return r
        wait = min(float(r.headers.get("retry-after", "20") or 20), 90.0)
        log.warning("HTTP 429 from %s, waiting %.0f s", url, wait)
        time.sleep(wait)
    return r


def _client() -> httpx.Client:
    return httpx.Client(headers={"User-Agent": USER_AGENT}, timeout=30.0, follow_redirects=True)


def _strip_html(text: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", "", text or "")).strip()


def licence_ok(short_name: str) -> bool:
    """True only for CC0, public domain, CC BY and CC BY-SA (any version); NC/ND/unknown are rejected."""
    s = (short_name or "").strip().lower()
    if not s:
        return False
    tokens = set(re.split(r"[\s\-_/.]+", s))
    if tokens & {"nc", "nd"} or any(m in s for m in _REJECT_MARKERS):
        return False
    if s in {"cc0", "pdm", "public domain", "pd"} or s.startswith(("cc0", "cc-zero", "public domain", "pd-", "pd ")):
        return True
    return bool(re.match(r"^cc[ -]by(-sa)?([ -]\d(\.\d)?)?([ -][a-z]{2,})?( \d(\.\d)?)?$", s))


def commons_search(query: str, limit: int = 50) -> list[str]:
    """File titles in the File: namespace matching `query` (Commons full-text search)."""
    params = {"action": "query", "list": "search", "srsearch": query, "srnamespace": 6, "srlimit": limit,
              "format": "json", "formatversion": 2}
    with _client() as c:
        r = _get(c, COMMONS_API, params)
        r.raise_for_status()
        return [h["title"] for h in r.json().get("query", {}).get("search", [])]


def commons_category(category: str, limit: int = 200) -> tuple[list[str], list[str]]:
    """(file titles, subcategory titles) of a Commons category."""
    params = {"action": "query", "list": "categorymembers", "cmtitle": category, "cmlimit": limit,
              "cmtype": "file|subcat", "format": "json", "formatversion": 2}
    with _client() as c:
        r = _get(c, COMMONS_API, params)
        r.raise_for_status()
        members = r.json().get("query", {}).get("categorymembers", [])
    files = [m["title"] for m in members if m.get("ns") == 6]
    subs = [m["title"] for m in members if m.get("ns") == 14]
    return files, subs


def _batches(titles: list[str], max_n: int = 50, max_chars: int = 1500) -> list[list[str]]:
    """Split titles so each request stays under the API's title count and URL length limits."""
    out: list[list[str]] = [[]]
    for t in titles:
        if out[-1] and (len(out[-1]) >= max_n or sum(len(x) + 1 for x in out[-1]) + len(t) > max_chars):
            out.append([])
        out[-1].append(t)
    return [b for b in out if b]


def commons_imageinfo(titles: list[str]) -> list[dict]:
    """Licence + file metadata from each file's own page (extmetadata), 50 titles per request."""
    out: list[dict] = []
    with _client() as c:
        for batch in _batches(titles):
            params = {"action": "query", "titles": "|".join(batch), "prop": "imageinfo",
                      "iiprop": "url|size|mime|extmetadata", "format": "json", "formatversion": 2}
            r = _get(c, COMMONS_API, params)
            r.raise_for_status()
            for page in r.json().get("query", {}).get("pages", []):
                info = (page.get("imageinfo") or [{}])[0]
                meta = info.get("extmetadata") or {}

                def m(key: str) -> str:
                    return _strip_html((meta.get(key) or {}).get("value", ""))

                out.append({
                    "source": "wikimedia_commons",
                    "title": page.get("title", ""),
                    "source_page": info.get("descriptionurl", ""),
                    "file_url": info.get("url", ""),
                    "mime": info.get("mime", ""),
                    "width": info.get("width"),
                    "height": info.get("height"),
                    "size_bytes": info.get("size"),
                    "author": m("Artist"),
                    "credit": m("Credit"),
                    "licence": m("LicenseShortName"),
                    "licence_url": m("LicenseUrl"),
                    "usage_terms": m("UsageTerms"),
                    "description": m("ImageDescription")[:400],
                    "categories": m("Categories"),
                    "restrictions": m("Restrictions"),
                })
    return out


def openverse_search(query: str, page_size: int = 20, page: int = 1, category: str | None = None) -> list[dict]:
    """Openverse images with an allowed licence (anonymous, low volume).

    `category="photograph"` is very sparse (most Flickr items carry no category), so it is optional.
    """
    params: dict = {"q": query, "license": "cc0,pdm,by,by-sa", "page_size": page_size, "page": page,
                    "mature": "false"}
    if category:
        params["category"] = category
    with _client() as c:
        r = _get(c, OPENVERSE_API, params)
        if r.status_code != 200:
            log.warning("openverse %s -> HTTP %s", query, r.status_code)
            return []
        return r.json().get("results", [])


def openverse_detail(image_id: str) -> dict | None:
    """The Openverse detail record for one image (used to re-verify the licence)."""
    with _client() as c:
        r = _get(c, f"{OPENVERSE_API}{image_id}/")
        return r.json() if r.status_code == 200 else None


_FLICKR_LD = re.compile(r'"license"\s*:\s*"(https://creativecommons\.org/[^"]+)"')


def flickr_page_licence(page_url: str) -> str | None:
    """The licence URL declared in a Flickr photo page's JSON-LD (the original source), or None."""
    if not page_url.startswith("https://www.flickr.com/photos/"):
        return None
    with _client() as c:
        r = _get(c, page_url)
    if r.status_code != 200:
        return None
    m = _FLICKR_LD.search(r.text)
    return m.group(1) if m else None


def cc_url_to_name(url: str) -> str:
    """'https://creativecommons.org/licenses/by-sa/2.0/' -> 'CC BY-SA 2.0' (publicdomain -> CC0 / PDM)."""
    m = re.search(r"creativecommons\.org/(licenses|publicdomain)/([a-z-]+)/(\d\.\d)", url or "")
    if not m:
        return ""
    kind, code, ver = m.groups()
    if kind == "publicdomain":
        return "CC0 1.0" if code == "zero" else "Public Domain Mark 1.0" if code == "mark" else ""
    return f"CC {code.upper()} {ver}"
