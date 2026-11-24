"""Fixed-seed slice of the differential fuzzer (`differential_fuzz.py` runs the big version by hand)."""

from __future__ import annotations

import differential_fuzz as fuzz


def test_differential_fuzz_slice_has_no_wrong_verdicts():
    out = fuzz.run(trials=100, seed=7)
    counts = out["counts"]
    equivalent = sum(n for (kind, truth, status), n in counts.items() if truth == "equiv" and status != "unparsed")
    assert equivalent >= 120, counts
    wrong = [f"{c.truth} -> {status}: {c.prev!r} -> {c.nxt!r} ({detail})" for c, status, detail in out["wrong"]]
    assert not wrong, "\n".join(wrong)
