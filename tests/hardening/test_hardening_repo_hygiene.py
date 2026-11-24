"""The repo is public: no absolute home paths, machine names or secret-looking strings in tracked text.

Scans the directories people read (code, tests, docs, eval code, frontend source). Tool state that other
tools rewrite (web/.taste-skill, caches, the venv) and binary files are skipped.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCAN = ["src", "tests", "docs", "evals", "scripts", "web/js", "web/css", "web/index.html", "web/data", "web/dev",
        "README.md", "Makefile", ".env.example", ".gitignore", "pyproject.toml"]
TEXT = {".py", ".md", ".json", ".jsonl", ".js", ".mjs", ".css", ".html", ".txt", ".toml", ".sh", ".yml", ".yaml",
        ".csv", ""}
SKIP_PARTS = {"__pycache__", "_artifacts", "fonts", "images", ".hypothesis", "node_modules"}

# Patterns are assembled from pieces so this file does not match itself.
HOME = re.compile("/" + "Users/[A-Za-z]|/" + "home/(?!someone/)[A-Za-z]|/private/" + "(?:tmp|var)/|" + r"\.claude/"
                  + "projects")
SECRETS = re.compile(r"sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z_\-]{30,}|"
                     "-----BEGIN [A-Z ]*PRIVATE " + "KEY")


def _files() -> list[Path]:
    out: list[Path] = []
    for entry in SCAN:
        path = ROOT / entry
        candidates = [path] if path.is_file() else (p for p in path.rglob("*") if p.is_file())
        for p in candidates:
            if SKIP_PARTS & set(p.relative_to(ROOT).parts) or p.suffix.lower() not in TEXT:
                continue
            out.append(p)
    return out


def test_no_home_paths_or_secrets_in_tracked_text() -> None:
    files = _files()
    assert len(files) > 100
    hits = []
    for p in files:
        try:
            text = p.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for lineno, line in enumerate(text.splitlines(), 1):
            if HOME.search(line) or SECRETS.search(line):
                hits.append(f"{p.relative_to(ROOT)}:{lineno}: {line.strip()[:120]}")
    assert not hits, "\n".join(hits)
