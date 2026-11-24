"""Seeded subset of heldout2 test primary renders for the blind reference reader (v2).

Rule: 10 pages per style; the scarcer label of the style gives min(5, available), the other label fills the rest.
Within each (style, label) cell: random.Random(20261123).sample over the cell sorted by key; cells visited in
order style (clean, messy, notebook, photo) x label (correct, with mistake), one shared RNG. First draw is used.
Images copied with evals.harness.reference.blind_copy (random names, batches of 10).
"""
import json, random, sys
from pathlib import Path
from evals.harness.data import load_image_items
from evals.harness.reference import STYLES, blind_copy

data_dir, dest, mapping = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
rng = random.Random(20261123)
items = [it for it in load_image_items("test", data_dir) if it.primary]
chosen = []
for style in STYLES:
    cells = {e: sorted([it for it in items if it.style == style and it.case.has_error == e], key=lambda it: it.key)
             for e in (False, True)}
    scarce = min(cells, key=lambda e: (len(cells[e]), e))
    take = {scarce: min(5, len(cells[scarce]))}
    take[not scarce] = min(10 - take[scarce], len(cells[not scarce]))
    for e in (False, True):
        chosen += rng.sample(cells[e], take[e])
assert len(chosen) == 40 and len({it.key for it in chosen}) == 40, len(chosen)
m = blind_copy(chosen, dest, 10)
m["rule"] = ("heldout2 test split, primary renders; 10 per style; the scarcer label of the style gives min(5, available) "
             "pages, the other label fills the rest; within a cell random.Random(20261123).sample over the cell sorted by "
             "key (cells in style order x label correct/with-mistake, one shared RNG); first draw used")
m["seed"] = 20261123
m["data_dir"] = str(data_dir)
m["keys"] = [it.key for it in chosen]
mapping.write_text(json.dumps(m, indent=2) + "\n", encoding="utf-8")
from collections import Counter
print(Counter((it.style, it.case.has_error) for it in chosen), file=sys.stderr)
print(f"{len(chosen)} images in {len(m['batches'])} batches", file=sys.stderr)
