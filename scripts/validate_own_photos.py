"""Check a folder of the owner's own handwritten photos and make clean, metadata-free copies.

    uv run python scripts/validate_own_photos.py ~/stepcheck-photos            # check + write ~/stepcheck-photos/clean/
    uv run python scripts/validate_own_photos.py ~/stepcheck-photos --no-clean # check only
    uv run python scripts/validate_own_photos.py ~/stepcheck-photos --init     # write a labels.csv template

Offline; standard library + Pillow only. See docs/OWN_PHOTOS.md. The photo folder must be OUTSIDE the
repository. Clean copies: rotated upright from the EXIF orientation, then re-encoded from pixels only, so
EXIF (GPS location, phone model, time), XMP and other metadata are gone; this is checked after writing. The
clean folder also gets `labels.jsonl` in the harness format, ready for
`uv run python -m evals.harness run --suite image_lines --split own --data-dir <folder>/clean`.

Exit code: 0 = usable (warnings may be printed), 1 = problems to fix (no clean copies written), 2 = usage.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from PIL import Image, ImageOps, UnidentifiedImageError  # noqa: E402

from evals.own_labels import (  # noqa: E402
    BAD_PHOTO_CODES,
    ERROR_TYPES,
    IMAGE_EXTS,
    PROBLEM_TYPES,
    TEMPLATE_FIELDS,
    OwnLabelError,
    OwnRow,
    find_labels_file,
    parse_row,
    read_label_rows,
)

GPS_TAG = 34853  # EXIF GPSInfo IFD pointer
MIN_SHORT_SIDE = 800
MAX_BYTES = 25 * 1024 * 1024
TEMPLATE = (
    ",".join(TEMPLATE_FIELDS) + "\n"
    "# One row per photo. Lines starting with # are ignored: delete these example rows when you fill it in.\n"
    "# steps: every line you wrote, top to bottom, starting with the problem, separated by |\n"
    "# first_error_step: the line number of the FIRST wrong line (the problem is line 1), or none\n"
    f"# problem_type: {' / '.join(PROBLEM_TYPES)}\n"
    f"# error_type (optional): {' / '.join(ERROR_TYPES)}\n"
    f"# kind: solution, or bad_photo with bad_photo = {' / '.join(BAD_PHOTO_CODES)}\n"
    "# page01.jpg,solution,linear_equation,2x + 3 = 11 | 2x = 8 | x = 4,none,,,\n"
    "# page02.jpg,solution,expand,3(x + 2) - 4 | 3x + 2 - 4 | 3x - 2,2,distribution_error,,forgot to multiply 2\n"
    "# page18.jpg,bad_photo,,,,,blurry,\n"
)


def inside_repo(p: Path) -> bool:
    return p.resolve().is_relative_to(REPO_ROOT.resolve())


def has_metadata(img: Image.Image) -> tuple[bool, bool]:
    """(any EXIF/XMP/comment metadata, GPS location) of an opened image."""
    exif = img.getexif()
    gps = GPS_TAG in exif
    other = bool(len(exif)) or any(k in img.info for k in ("exif", "xmp", "XML:com.adobe.xmp", "comment", "icc_profile"))
    return other or gps, gps


def clean_copy(src: Path, dst: Path) -> tuple[int, int]:
    """Upright, metadata-free JPEG copy of `src` (pixels only). Returns (width, height)."""
    with Image.open(src) as im:
        im = ImageOps.exif_transpose(im)
        rgb = im.convert("RGB")
        fresh = Image.frombytes("RGB", rgb.size, rgb.tobytes())  # new image: no info dict, no EXIF
    dst.parent.mkdir(parents=True, exist_ok=True)
    fresh.save(dst, format="JPEG", quality=92, optimize=True)
    with Image.open(dst) as chk:
        meta, gps = has_metadata(chk)
        if meta or gps:
            raise RuntimeError(f"{dst.name}: metadata survived cleaning")
    return fresh.size


class Report:
    def __init__(self) -> None:
        self.errors: list[str] = []
        self.warnings: list[str] = []
        self.info: list[str] = []

    def error(self, msg: str) -> None:
        self.errors.append(msg)

    def warn(self, msg: str) -> None:
        self.warnings.append(msg)

    def text(self) -> str:
        out = list(self.info)
        out += [f"PROBLEM: {e}" for e in self.errors]
        out += [f"warning: {w}" for w in self.warnings]
        out.append(f"\n{len(self.errors)} problem(s), {len(self.warnings)} warning(s)")
        return "\n".join(out)


def validate(folder: Path) -> tuple[Report, list[OwnRow], dict[str, dict]]:
    """Check labels and photos; returns the report, the usable rows and per-file image facts."""
    rep = Report()
    labels = find_labels_file(folder)
    if labels is None:
        rep.error("no labels.csv or labels.jsonl in the folder (run with --init to write a template)")
        return rep, [], {}
    try:
        raw = read_label_rows(labels)
    except (OwnLabelError, UnicodeDecodeError) as exc:
        rep.error(f"{labels.name}: {exc}")
        return rep, [], {}
    rows: list[OwnRow] = []
    for n, d in enumerate(raw, 1):
        try:
            rows.append(parse_row(d, n))
        except OwnLabelError as exc:
            rep.error(str(exc))
    seen: dict[str, int] = {}
    stems: dict[str, str] = {}
    for r in rows:
        if r.id in seen:
            rep.error(f"row {r.row}: {r.file} is labelled twice (also row {seen[r.id]})")
        seen[r.id] = r.row
        stem = Path(r.file).stem.lower()
        if stem in stems and stems[stem] != r.file:
            rep.error(f"row {r.row}: {r.file} and {stems[stem]} would both become {stem}.jpg; rename one")
        stems[stem] = r.file
    facts: dict[str, dict] = {}
    n_meta = n_gps = 0
    for r in rows:
        p = folder / r.file
        if not p.is_file():
            rep.error(f"row {r.row}: photo {r.file} not found in the folder")
            continue
        if p.suffix.lower() in (".heic", ".heif"):
            rep.error(f"row {r.row}: {r.file} is HEIC, which this offline check cannot open; export it as JPEG "
                      "(iPhone: Settings > Camera > Formats > Most Compatible, or share/export as JPEG)")
            continue
        size = p.stat().st_size
        try:
            with Image.open(p) as im:
                im.load()
                meta, gps = has_metadata(im)
                upright = ImageOps.exif_transpose(im)
                w, h = upright.size
                fmt = im.format
        except (UnidentifiedImageError, OSError) as exc:
            rep.error(f"row {r.row}: {r.file} cannot be opened as an image ({type(exc).__name__})")
            continue
        n_meta += meta
        n_gps += gps
        facts[r.file] = {"width": w, "height": h, "bytes": size, "format": fmt, "metadata": meta, "gps": gps}
        if min(w, h) < MIN_SHORT_SIDE and r.kind == "solution":
            rep.warn(f"{r.file}: only {w}x{h} pixels; StepCheck may not read it (aim for at least 1200 px on the "
                     "short side)")
        if size > MAX_BYTES:
            rep.warn(f"{r.file}: {size / 1e6:.0f} MB is very large; the app limits uploads")
        if r.kind == "solution":
            first = r.steps[0]
            if r.steps and len(r.steps) > 8:
                rep.warn(f"{r.file}: {len(r.steps)} lines; StepCheck is built for 2-8 lines per solution")
            if not first:
                rep.warn(f"{r.file}: empty problem line")
    listed = {Path(r.file).name for r in rows}
    for p in sorted(folder.iterdir()):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS and p.name not in listed:
            rep.warn(f"{p.name} is in the folder but not in the labels file (it will be ignored)")

    sols = [r for r in rows if r.kind == "solution"]
    bad = [r for r in rows if r.kind == "bad_photo"]
    wrong = [r for r in sols if r.has_error]
    types = Counter(r.category for r in sols)
    rep.info += [f"labels file: {labels.name}, {len(rows)} usable row(s)",
                 f"solution photos: {len(sols)} ({len(sols) - len(wrong)} correct, {len(wrong)} with one mistake); "
                 f"bad photos: {len(bad)} ({', '.join(sorted(Counter(str(r.bad_photo) for r in bad))) or 'none'})",
                 f"problem types: {dict(sorted(types.items()))}",
                 f"photos with metadata (EXIF/XMP): {n_meta}; with a GPS location: {n_gps} "
                 "(clean copies have none)"]
    for name, f in facts.items():
        rep.info.append(f"  {name}: {f['width']}x{f['height']} px, {f['bytes'] / 1e6:.1f} MB, {f['format']}"
                        + (", GPS" if f["gps"] else "") + (", metadata" if f["metadata"] else ""))
    total = len(rows)
    if not 15 <= total <= 24:
        rep.warn(f"{total} photos; the plan is 15-20 pages plus 3-4 bad photos")
    if sols and not 0.3 <= len(wrong) / len(sols) <= 0.7:
        rep.warn(f"{len(wrong)}/{len(sols)} solutions have a mistake; aim for about half")
    if len(bad) < 2:
        rep.warn(f"{len(bad)} bad photo(s); add 3 or 4 (blurry, dark, off-topic)")
    if sols and len(types) < 3:
        rep.warn(f"only {len(types)} problem type(s); mix at least 3 of the supported types")
    rep.info.append("Reminder: no names, faces, school names or other personal details may be visible in any photo.")
    return rep, rows, facts


def write_clean(folder: Path, out: Path, rows: list[OwnRow]) -> int:
    images = out / "images"
    n = 0
    lines = []
    for r in rows:
        dst_rel = f"images/{Path(r.file).stem}.jpg"
        clean_copy(folder / r.file, out / dst_rel)
        n += 1
        r.file = dst_rel
        lines.append(json.dumps(r.to_harness(), ensure_ascii=False))
    images.mkdir(parents=True, exist_ok=True)
    (out / "labels.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return n


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("folder", type=Path, help="the folder with your photos and labels.csv (outside the repo)")
    ap.add_argument("--clean-out", type=Path, help="where clean copies go (default <folder>/clean)")
    ap.add_argument("--no-clean", action="store_true", help="check only, write nothing")
    ap.add_argument("--init", action="store_true", help="write a labels.csv template into the folder and stop")
    a = ap.parse_args(argv)
    folder: Path = a.folder.expanduser()
    if not folder.is_dir():
        print(f"error: folder {folder.name!r} not found", file=sys.stderr)
        return 2
    if inside_repo(folder):
        print("error: the photo folder is inside the repository; keep your photos outside it "
              "(see docs/OWN_PHOTOS.md)", file=sys.stderr)
        return 2
    if a.init:
        target = folder / "labels.csv"
        if target.exists():
            print("labels.csv already exists; not overwritten", file=sys.stderr)
            return 2
        target.write_text(TEMPLATE, encoding="utf-8")
        print("wrote labels.csv (template) into the folder")
        return 0
    rep, rows, _facts = validate(folder)
    print(rep.text())
    if rep.errors:
        print("\nFix the problems above and run this again; no clean copies were written.")
        return 1
    if a.no_clean:
        return 0
    out = (a.clean_out or folder / "clean").expanduser()
    if inside_repo(out):
        print("error: --clean-out is inside the repository; keep the copies outside it", file=sys.stderr)
        return 2
    if out.exists() and any(out.iterdir()):
        print("error: the clean folder already exists and is not empty; delete it or pass another --clean-out",
              file=sys.stderr)
        return 2
    n = write_clean(folder, out, rows)
    (out / "VALIDATION.txt").write_text(rep.text() + "\n", encoding="utf-8")
    print(f"\nwrote {n} clean, metadata-free copies and labels.jsonl into the clean folder ({out.name}/).")
    print("Next: uv run python -m evals.harness run --suite image_lines --split own --data-dir <that clean folder>")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
