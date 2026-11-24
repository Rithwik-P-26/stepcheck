"""Loading eval data (SPEC section 5) into small typed records, with deterministic ordering."""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

log = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = REPO_ROOT / "evals" / "data"
SPLITS = ("dev", "test", "real", "all", "own")  # own = the owner's own photos (docs/OWN_PHOTOS.md)


class DataMissing(Exception):
    """A required data file does not exist (yet)."""


@dataclass(frozen=True)
class Case:
    id: str
    split: str
    category: str
    difficulty: int
    problem: str
    steps: list[str]
    has_error: bool
    first_error_index: int | None
    error_type: str | None
    seed: int | None = None
    image: bool = False
    image_file: str | None = None  # real photos only: file name inside evals/data/real/


@dataclass(frozen=True)
class ImageItem:
    """One rendered (synthetic) or real photo with its ground-truth case."""

    key: str  # unique per image: "<case id>__<style>"
    case: Case
    path: Path
    style: str
    line_boxes: list[dict] = field(default_factory=list)  # ground-truth BBox dicts, every written line
    synthetic: bool = True
    line_texts: list[str] = field(default_factory=list)  # every written line, headers included
    line_kinds: list[str] = field(default_factory=list)  # "header" | "math" | "prose"; k-th math = steps[k]
    primary: bool = True  # False for the extra renders of the style study


@dataclass(frozen=True)
class FailureItem:
    key: str
    path: Path | None  # image file, or None for a typed failure case
    expected_code: str | None
    steps: list[str] | None = None
    description: str = ""
    also_acceptable: tuple[str, ...] = ()  # other codes that are also a safe, correct refusal
    failure_set: str = "synthetic"  # "synthetic" (images/failures) or "real" (real/failures, real photos)


def rel(path: Path | str) -> str:
    """Repo-relative POSIX path for output (never an absolute home path)."""
    p = Path(path).resolve()
    try:
        return p.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return p.name


def read_jsonl(path: Path) -> list[dict]:
    """Read a JSONL file, skipping blank lines; a corrupt line raises with its line number."""
    rows: list[dict] = []
    with path.open(encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{rel(path)}:{n}: invalid JSON ({exc.msg})") from exc
    return rows


def file_sha256(path: Path) -> str | None:
    """Short sha256 of a file (12 hex chars) or None if it does not exist."""
    if not path.is_file():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def case_from_dict(d: dict) -> Case:
    label = d.get("label") or {}
    fei = label.get("first_error_index")
    return Case(
        id=str(d["id"]),
        split=str(d.get("split", "dev")),
        category=str(d.get("category", "unknown")),
        difficulty=int(d.get("difficulty", 0) or 0),
        problem=str(d.get("problem") or (d["steps"][0] if d.get("steps") else "")),
        steps=[str(s) for s in d["steps"]],
        has_error=bool(label.get("has_error", fei is not None)),
        first_error_index=None if fei is None else int(fei),
        error_type=label.get("error_type"),
        seed=d.get("seed"),
        image=bool(d.get("image", False)),
        image_file=d.get("image") if isinstance(d.get("image"), str) else None,
    )


def load_cases(data_dir: Path = DEFAULT_DATA_DIR) -> list[Case]:
    path = data_dir / "cases.jsonl"
    if not path.is_file():
        raise DataMissing(f"{rel(path)} not found (problem-gen has not written it yet?)")
    return sorted((case_from_dict(d) for d in read_jsonl(path)), key=lambda c: c.id)


def load_real_cases(data_dir: Path = DEFAULT_DATA_DIR) -> list[Case]:
    path = data_dir / "real" / "labels.jsonl"
    if not path.is_file():
        raise DataMissing(f"{rel(path)} not found: no real photos have been labelled yet")
    out = []
    for d in read_jsonl(path):
        c = case_from_dict(d)
        out.append(Case(**{**c.__dict__, "split": "real"}))
    return sorted(out, key=lambda c: c.id)


def _own_rows(data_dir: Path) -> list:
    """The owner's own-photo label rows (owner template or harness format), see evals/own_labels.py."""
    from evals.own_labels import OwnLabelError, find_labels_file, load_own_rows

    if find_labels_file(data_dir) is None:
        raise DataMissing("no labels.csv or labels.jsonl in the --data-dir folder (see docs/OWN_PHOTOS.md)")
    try:
        return load_own_rows(data_dir)
    except OwnLabelError as exc:
        raise DataMissing(f"own-photo labels: {exc} (run scripts/validate_own_photos.py)") from exc


def load_own_cases(data_dir: Path) -> list[Case]:
    """Solution photos of the own split as cases (bad photos are failure items, see load_failure_items)."""
    out = []
    for r in _own_rows(data_dir):
        if r.kind != "solution":
            continue
        out.append(Case(id=r.id, split="own", category=r.category, difficulty=0, problem=r.steps[0], steps=r.steps,
                        has_error=r.has_error, first_error_index=r.first_error_index, error_type=r.error_type,
                        image=True, image_file=r.file))
    return sorted(out, key=lambda c: c.id)


def select_cases(split: str, data_dir: Path = DEFAULT_DATA_DIR) -> list[Case]:
    """Cases for a split: dev | test | all (dev+test) | real | own."""
    if split == "real":
        return load_real_cases(data_dir)
    if split == "own":
        return load_own_cases(data_dir)
    cases = load_cases(data_dir)
    return cases if split == "all" else [c for c in cases if c.split == split]


def load_image_items(split: str, data_dir: Path = DEFAULT_DATA_DIR) -> list[ImageItem]:
    """Images joined with their cases. Synthetic: images_manifest.jsonl; real: real/labels.jsonl."""
    if split == "real":
        items = []
        for c in load_real_cases(data_dir):
            if not c.image_file:
                continue
            items.append(ImageItem(f"{c.id}__real", c, data_dir / "real" / c.image_file, "real", [], False))
        return items
    if split == "own":
        return [ImageItem(f"{c.id}__own", c, data_dir / str(c.image_file), "own", [], False)
                for c in load_own_cases(data_dir)]
    manifest = data_dir / "images_manifest.jsonl"
    if not manifest.is_file():
        raise DataMissing(f"{rel(manifest)} not found (handwriting-render has not written it yet?)")
    by_id = {c.id: c for c in select_cases(split, data_dir)}
    items = []
    for d in read_jsonl(manifest):
        case = by_id.get(str(d.get("id")))
        if case is None:
            continue  # other split, or a manifest row without a case
        style = str(d.get("style", "default"))
        p = Path(d["path"])
        path = p if p.is_absolute() else (REPO_ROOT / p if (REPO_ROOT / p).exists() else data_dir / p)
        items.append(ImageItem(f"{case.id}__{style}", case, path, style, list(d.get("line_boxes") or []),
                               bool(d.get("synthetic", True)), list(d.get("line_texts") or []),
                               list(d.get("line_kinds") or []), bool(d.get("primary", True))))
    return sorted(items, key=lambda it: it.key)


FAILURE_SETS = ("synthetic", "real", "own")  # own = bad photos among the owner's own photos


def failures_dir(data_dir: Path = DEFAULT_DATA_DIR, failure_set: str = "synthetic") -> Path:
    """images/failures/ (synthetic bad inputs) or real/failures/ (real photos that must be refused)."""
    return data_dir / "real" / "failures" if failure_set == "real" else data_dir / "images" / "failures"


def _also(d: dict) -> tuple[str, ...]:
    v = d.get("also_acceptable") or ()
    return (v,) if isinstance(v, str) else tuple(str(x) for x in v)


def load_failure_items(data_dir: Path = DEFAULT_DATA_DIR, failure_set: str = "synthetic") -> list[FailureItem]:
    """Every file in the failure set's folder (labelled via failures_manifest.jsonl when listed there).

    `own`: the rows of the owner's labels file marked `bad_photo` (blurry, dark, off-topic, word problem)."""
    if failure_set == "own":
        return [FailureItem(r.id, data_dir / r.file, r.expected_code, None, r.notes or str(r.bad_photo),
                            tuple(r.also_acceptable), "own")
                for r in _own_rows(data_dir) if r.kind == "bad_photo"]
    fdir = failures_dir(data_dir, failure_set)
    if not fdir.is_dir():
        raise DataMissing(f"{rel(fdir)} not found (no {failure_set} failure images yet?)")
    manifest = fdir / "failures_manifest.jsonl"
    labelled: dict[str, dict] = {}
    typed: list[FailureItem] = []
    if manifest.is_file():
        for d in read_jsonl(manifest):
            name = d.get("file") or d.get("path") or d.get("image") or d.get("filename")
            desc = str(d.get("description") or d.get("cause") or d.get("note") or "")
            if name:
                labelled[Path(str(name)).name] = d
            elif d.get("steps"):
                key = str(d.get("id") or f"typed-{len(typed)}")
                typed.append(FailureItem(key, None, d.get("expected_code"), list(d["steps"]), desc, _also(d),
                                         failure_set))
    items = []
    for p in sorted(fdir.iterdir()):
        if p.name.startswith(".") or p.name == manifest.name or not p.is_file():
            continue
        d = labelled.get(p.name, {})
        desc = str(d.get("description") or d.get("cause") or d.get("note") or "")
        items.append(FailureItem(str(d.get("id") or p.stem), p, d.get("expected_code"), None, desc, _also(d),
                                 failure_set))
    return items + sorted(typed, key=lambda it: it.key)


def data_fingerprint(data_dir: Path = DEFAULT_DATA_DIR) -> dict[str, str | None]:
    """Hashes of every eval data file a run depends on (the git-less version stamp).

    For a data folder other than the default (a fresh held-out split, the owner's own photos) it also
    hashes the own-photo labels file and every image file (names and bytes), when present."""
    fp = {
        "cases.jsonl": file_sha256(data_dir / "cases.jsonl"),
        "images_manifest.jsonl": file_sha256(data_dir / "images_manifest.jsonl"),
        "failures_manifest.jsonl": file_sha256(failures_dir(data_dir) / "failures_manifest.jsonl"),
        "real/labels.jsonl": file_sha256(data_dir / "real" / "labels.jsonl"),
        "real/failures_manifest.jsonl": file_sha256(failures_dir(data_dir, "real") / "failures_manifest.jsonl"),
    }
    if Path(data_dir).resolve() != DEFAULT_DATA_DIR.resolve():
        for name in ("labels.jsonl", "labels.csv", "stats.json"):
            if (data_dir / name).is_file():
                fp[name] = file_sha256(data_dir / name)
        fp["image_files"] = image_files_sha256(data_dir)
    return fp


IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".heic", ".heif")


def image_files_sha256(data_dir: Path) -> str | None:
    """One short hash over every image file below `data_dir` (relative name + bytes), or None if none."""
    if not Path(data_dir).is_dir():
        return None
    files = sorted(p for p in Path(data_dir).rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
    if not files:
        return None
    h = hashlib.sha256()
    for p in files:
        h.update(p.relative_to(data_dir).as_posix().encode())
        h.update(hashlib.sha256(p.read_bytes()).digest())
    return h.hexdigest()[:12]


def is_default_data_dir(data_dir: Path) -> bool:
    return Path(data_dir).resolve() == DEFAULT_DATA_DIR.resolve()


def data_tag_for(data_dir: Path, split: str, explicit: str | None = None) -> str | None:
    """Short label of the data a run used, written into every row (None = the default v1 data).

    `own` for the owner's photos; the folder's path below evals/data for a folder inside it (e.g. `heldout2`);
    None for any other folder unless `explicit` (`--data-tag`) names it (a folder name outside the repo is never
    recorded: it may be personal)."""
    if explicit:
        return explicit
    if split == "own":
        return "own"
    if is_default_data_dir(data_dir):
        return None
    try:
        return Path(data_dir).resolve().relative_to(DEFAULT_DATA_DIR.resolve()).as_posix().replace("/", "-")
    except ValueError:
        return None


def rel_data_dir(data_dir: Path) -> str:
    """Repo-relative data folder, or a neutral placeholder for a folder outside the repo."""
    p = Path(data_dir).resolve()
    try:
        return p.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return "(folder outside the repo)"


def harness_fingerprint() -> str:
    """Short hash over the harness source files, so results can be tied to a harness version."""
    h = hashlib.sha256()
    for p in sorted(Path(__file__).parent.glob("*.py")):
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:12]
