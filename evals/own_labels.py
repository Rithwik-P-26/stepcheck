"""Labels for the owner's OWN handwritten photos (docs/OWN_PHOTOS.md). Standard library only.

The photos and their labels live in a folder OUTSIDE the repository; nothing here stores them. Two label
formats are read, row by row:

1. The owner-facing template (``labels.csv`` or ``labels.jsonl``), one row per photo::

       file,kind,problem_type,steps,first_error_step,error_type,bad_photo,notes
       page01.jpg,solution,linear_equation,2x + 3 = 11 | 2x = 8 | x = 4,none,,,
       page02.jpg,solution,expand,3(x + 2) | 3x + 2,2,distribution_error,,
       page17.jpg,bad_photo,,,,,blurry,

   ``steps`` lists every line written, top to bottom, starting with the problem line, separated by ``|``
   (in JSONL it may also be a list). ``first_error_step`` counts lines from 1 (the problem line is line 1,
   so the first possible mistake is line 2), or ``none``.
2. The harness's real-photo format (as in ``evals/data/real/labels.jsonl``): ``id``, ``steps`` (list),
   ``label`` = ``{has_error, first_error_index, error_type}`` (0-based, index 0 = the problem line) and
   ``image`` (path relative to the folder). Bad photos carry ``kind: "bad_photo"`` and ``expected_code``.

``scripts/validate_own_photos.py`` checks a folder and writes clean copies plus a format-2 ``labels.jsonl``.
"""

from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

LABEL_FILES = ("labels.jsonl", "labels.csv")
TEMPLATE_FIELDS = ("file", "kind", "problem_type", "steps", "first_error_step", "error_type", "bad_photo", "notes")
KINDS = ("solution", "bad_photo")
PROBLEM_TYPES = ("arithmetic", "simplify", "combine_like_terms", "expand", "factoring", "linear_equation",
                 "linear_inequality", "quadratic_equation", "rational_expressions", "exponent_rules", "radicals")
ERROR_TYPES = ("sign_error", "distribution_error", "arithmetic_error", "dropped_term", "combine_like_terms",
               "exponent_rule", "fraction_error", "one_side_only", "factoring_error", "root_error",
               "inequality_direction", "other")
# what StepCheck should answer for each kind of deliberately bad photo: (expected code, also acceptable)
BAD_PHOTO_CODES: dict[str, tuple[str, tuple[str, ...]]] = {
    "blurry": ("image_too_blurry", ("image_unreadable", "no_math_found", "image_too_dark")),
    "dark": ("image_too_dark", ("image_too_blurry", "image_unreadable", "no_math_found")),
    "off_topic": ("no_math_found", ("unsupported_problem_type",)),
    "word_problem": ("unsupported_problem_type", ("no_math_found",)),
}
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif", ".bmp", ".tif", ".tiff")
NONE_WORDS = ("", "none", "no", "n/a", "na", "-", "0", "correct", "null")


class OwnLabelError(ValueError):
    """A label row that cannot be used; the message names the row."""


@dataclass
class OwnRow:
    """One labelled photo, normalised (0-based first_error_index; index 0 = the problem line)."""

    id: str
    file: str  # path relative to the folder
    kind: str  # solution | bad_photo
    category: str = "own"
    steps: list[str] = field(default_factory=list)
    first_error_index: int | None = None
    error_type: str | None = None
    bad_photo: str | None = None
    expected_code: str | None = None
    also_acceptable: tuple[str, ...] = ()
    notes: str = ""
    row: int = 0  # 1-based row number in the labels file (for messages)

    @property
    def has_error(self) -> bool:
        return self.first_error_index is not None

    def to_harness(self) -> dict:
        """Format-2 (harness real-photo) row."""
        if self.kind == "bad_photo":
            return {"id": self.id, "split": "own", "kind": "bad_photo", "image": self.file,
                    "bad_photo": self.bad_photo, "expected_code": self.expected_code,
                    "also_acceptable": list(self.also_acceptable), "description": self.notes or self.bad_photo}
        return {"id": self.id, "split": "own", "kind": "solution", "category": self.category, "difficulty": 0,
                "problem": self.steps[0], "steps": self.steps,
                "label": {"has_error": self.has_error, "first_error_index": self.first_error_index,
                          "error_type": self.error_type},
                "seed": None, "image": self.file, "labeler": "owner (human)", "notes": self.notes}


def find_labels_file(folder: Path) -> Path | None:
    for name in LABEL_FILES:
        if (folder / name).is_file():
            return folder / name
    return None


def read_label_rows(path: Path) -> list[dict]:
    """Raw rows from labels.csv / labels.jsonl (blank lines and `#` comment lines skipped)."""
    if path.suffix == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as fh:
            lines = [ln for ln in fh if ln.strip() and not ln.lstrip().startswith("#")]
        reader = csv.DictReader(lines)
        return [{(k or "").strip().lower(): (v or "").strip() if isinstance(v, str) else v for k, v in r.items()}
                for r in reader]
    rows = []
    for n, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        try:
            d = json.loads(line)
        except json.JSONDecodeError as exc:
            raise OwnLabelError(f"{path.name} line {n}: not valid JSON ({exc.msg})") from exc
        if not isinstance(d, dict):
            raise OwnLabelError(f"{path.name} line {n}: expected a JSON object")
        rows.append(d)
    return rows


def split_steps(value: object) -> list[str]:
    if isinstance(value, list):
        parts = [str(s) for s in value]
    else:
        parts = re.split(r"\s*\|\s*|\n", str(value or ""))
    return [p.strip() for p in parts if p and p.strip()]


def _slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", s).strip("-") or "photo"


def parse_row(d: dict, n: int) -> OwnRow:
    """One raw row (either format) -> OwnRow. Raises OwnLabelError with a plain-language reason."""
    where = f"row {n}"
    if isinstance(d.get("label"), dict) or ("image" in d and "file" not in d):
        return _parse_harness_row(d, n)
    file = str(d.get("file") or "").strip()
    if not file:
        raise OwnLabelError(f"{where}: 'file' is empty (the photo's file name, e.g. page01.jpg)")
    where = f"row {n} ({file})"
    bad = str(d.get("bad_photo") or "").strip().lower().replace(" ", "_").replace("-", "_")
    kind = str(d.get("kind") or "").strip().lower().replace(" ", "_") or ("bad_photo" if bad else "solution")
    if kind not in KINDS:
        raise OwnLabelError(f"{where}: kind must be one of {', '.join(KINDS)}, not {kind!r}")
    notes = str(d.get("notes") or "")
    rid = "own-" + _slug(Path(file).stem)
    if kind == "bad_photo":
        if bad not in BAD_PHOTO_CODES:
            raise OwnLabelError(f"{where}: bad_photo must be one of {', '.join(BAD_PHOTO_CODES)}, not {bad!r}")
        code, also = BAD_PHOTO_CODES[bad]
        return OwnRow(rid, file, "bad_photo", bad_photo=bad, expected_code=code, also_acceptable=also, notes=notes,
                      row=n)
    steps = split_steps(d.get("steps"))
    problem = str(d.get("problem") or "").strip()
    if not steps and problem:
        steps = [problem]
    if len(steps) < 2:
        raise OwnLabelError(f"{where}: 'steps' needs the problem line plus at least one more line, separated by |")
    ptype = str(d.get("problem_type") or d.get("category") or "").strip().lower().replace(" ", "_") or "own"
    if ptype != "own" and ptype not in PROBLEM_TYPES:
        raise OwnLabelError(f"{where}: problem_type must be one of {', '.join(PROBLEM_TYPES)} (or empty), "
                            f"not {ptype!r}")
    fes = str(d.get("first_error_step") if d.get("first_error_step") is not None else "").strip().lower()
    first: int | None = None
    if fes not in NONE_WORDS:
        try:
            line_no = int(fes.removeprefix("line").strip())
        except ValueError as exc:
            raise OwnLabelError(f"{where}: first_error_step must be a line number or 'none', not {fes!r}") from exc
        if line_no == 1:
            raise OwnLabelError(f"{where}: first_error_step is 1, but line 1 is the problem itself; the first "
                                "line that can be wrong is line 2")
        if not 2 <= line_no <= len(steps):
            raise OwnLabelError(f"{where}: first_error_step {line_no} is outside lines 2..{len(steps)}")
        first = line_no - 1
    etype = str(d.get("error_type") or "").strip().lower().replace(" ", "_") or None
    if etype is not None and etype not in ERROR_TYPES:
        raise OwnLabelError(f"{where}: error_type must be one of {', '.join(ERROR_TYPES)} (or empty), not {etype!r}")
    if first is None and etype is not None:
        raise OwnLabelError(f"{where}: error_type is set but first_error_step is 'none'")
    return OwnRow(rid, file, "solution", ptype, steps, first, etype, notes=notes, row=n)


def _parse_harness_row(d: dict, n: int) -> OwnRow:
    image = str(d.get("image") or d.get("file") or "").strip()
    rid = str(d.get("id") or ("own-" + _slug(Path(image).stem)))
    where = f"row {n} ({rid})"
    if not image:
        raise OwnLabelError(f"{where}: 'image' is empty")
    if str(d.get("kind") or "solution") == "bad_photo":
        code = d.get("expected_code")
        bad = d.get("bad_photo")
        if not code and bad in BAD_PHOTO_CODES:
            code = BAD_PHOTO_CODES[bad][0]
        also = d.get("also_acceptable") or (BAD_PHOTO_CODES[bad][1] if bad in BAD_PHOTO_CODES else ())
        return OwnRow(rid, image, "bad_photo", bad_photo=bad, expected_code=code,
                      also_acceptable=(also,) if isinstance(also, str) else tuple(also),
                      notes=str(d.get("description") or d.get("notes") or ""), row=n)
    steps = split_steps(d.get("steps"))
    if len(steps) < 2:
        raise OwnLabelError(f"{where}: needs at least 2 steps")
    label = d.get("label") or {}
    fei = label.get("first_error_index")
    if fei is not None and not 1 <= int(fei) < len(steps):
        raise OwnLabelError(f"{where}: first_error_index {fei} is outside 1..{len(steps) - 1}")
    return OwnRow(rid, image, "solution", str(d.get("category") or "own"), steps,
                  None if fei is None else int(fei), label.get("error_type"), notes=str(d.get("notes") or ""), row=n)


def load_own_rows(folder: Path) -> list[OwnRow]:
    """All rows of the folder's labels file, parsed; raises OwnLabelError on the first unusable row."""
    path = find_labels_file(folder)
    if path is None:
        raise FileNotFoundError(f"no {' or '.join(LABEL_FILES)} in the photo folder")
    rows = [parse_row(d, n) for n, d in enumerate(read_label_rows(path), 1)]
    seen: dict[str, int] = {}
    for r in rows:
        if r.id in seen:
            raise OwnLabelError(f"row {r.row}: {r.file} is labelled twice (also row {seen[r.id]})")
        seen[r.id] = r.row
    return rows
