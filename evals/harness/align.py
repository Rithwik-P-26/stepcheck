"""Alignment rule: map lines transcribed from an image onto ground-truth steps.

Why: an image report's `first_error_index` points into the *transcribed* lines, which can differ
from the ground-truth `steps` (a header line such as "Q3", a step split over two lines, a merged or
dropped line, a misread). Scoring needs the flagged line expressed as a ground-truth step index.

Rule (documented verbatim in REPORT.md, see `ALIGNMENT_RULE`):
1. Normalize both sides for comparison only (drop `$`, whitespace, `\\left`/`\\right`, thin spaces;
   lowercase) and score each (line, step) pair with similarity = 1 - normalized edit distance.
2. Find the monotone (order-preserving, one-to-one) matching that maximizes the summed similarity,
   allowing only pairs with similarity >= MIN_SIM. Unmatched items cost nothing.
3. Gap filling: between two consecutive matched pairs, if the number of unmatched lines equals the
   number of unmatched steps, pair them in order (a misread line sits in its step's slot). In the
   leading gap pair from the bottom up (extra lines at the top are treated as headers); in the
   trailing gap pair from the top down (extra lines at the bottom are notes).
4. A flagged line that is matched maps to its step. A flagged line that is unmatched (extra) maps to
   the step of the nearest matched line above it (it is most likely a continuation of that step). If
   there is none (e.g. a header), the flag is "misplaced": it never counts as the right step.
5. When the page's full written-line list is known (synthetic pages: manifest `line_texts` /
   `line_kinds`, headers included), lines are aligned to that list first and then mapped to steps
   (the k-th "math" line is steps[k]); a line matched to a header/prose line maps to no step.

Mathematical equivalence is deliberately NOT used for alignment: consecutive correct steps are all
equivalent to each other, so equivalence cannot tell them apart.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from evals.harness.metrics import normalized_edit_distance

MIN_SIM = 0.3

ALIGNMENT_RULE = (
    "Transcribed lines are matched to ground-truth steps by an order-preserving one-to-one alignment "
    f"that maximizes summed string similarity (1 - normalized edit distance after whitespace/`$`/case "
    f"normalization; pairs below {MIN_SIM} are never matched). Gaps between matched pairs with equal "
    "numbers of unmatched lines and steps are paired in order; extra lines at the top are treated as "
    "headers (pairing bottom-up), extra lines at the bottom as notes (pairing top-down). A flagged line "
    "maps to its matched step; an unmatched flagged line maps to the step of the nearest matched line "
    "above it; with none above (a header) the flag is 'misplaced' and never counts as correct. For synthetic "
    "pages the alignment target is the page's full written-line list from the render manifest (headers "
    "included; the k-th math line is step k), so a line matched to a header maps to no step. "
    "Math equivalence is not used for alignment because consecutive correct steps are all equivalent."
)

_STRIP = re.compile(r"\\left|\\right|\\[,;:! ]|\$|\s+")


def norm_line(text: str) -> str:
    """Comparison-only normalization of a step string."""
    return _STRIP.sub("", text or "").lower()


def similarity(a: str, b: str) -> float:
    """1 - normalized edit distance of the normalized strings (1.0 = identical)."""
    na, nb = norm_line(a), norm_line(b)
    if not na and not nb:
        return 1.0
    return 1.0 - normalized_edit_distance(na, nb)


@dataclass
class Alignment:
    pairs: dict[int, int] = field(default_factory=dict)  # predicted line idx -> gt step idx
    positional: set[int] = field(default_factory=set)  # predicted lines paired by gap filling
    extra: list[int] = field(default_factory=list)  # unmatched predicted lines
    missing: list[int] = field(default_factory=list)  # unmatched gt steps
    non_step: set[int] = field(default_factory=set)  # predicted lines matched to a header/prose page line

    def summary(self) -> dict:
        return {
            "n_matched": len(self.pairs),
            "n_positional": len(self.positional),
            "n_extra": len(self.extra),
            "n_missing": len(self.missing),
            "n_header_matched": len(self.non_step),
            "pairs": {str(k): v for k, v in sorted(self.pairs.items())},
        }


def _dp_match(pred: list[str], gold: list[str], min_sim: float) -> dict[int, int]:
    n, m = len(pred), len(gold)
    sim = [[similarity(p, g) for g in gold] for p in pred]
    score = [[0.0] * (m + 1) for _ in range(n + 1)]
    move = [[""] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            best, mv = score[i - 1][j], "up"
            if score[i][j - 1] > best:
                best, mv = score[i][j - 1], "left"
            s = sim[i - 1][j - 1]
            if s >= min_sim and score[i - 1][j - 1] + s >= best:
                best, mv = score[i - 1][j - 1] + s, "diag"
            score[i][j], move[i][j] = best, mv
    pairs: dict[int, int] = {}
    i, j = n, m
    while i > 0 and j > 0:
        mv = move[i][j]
        if mv == "diag":
            pairs[i - 1] = j - 1
            i, j = i - 1, j - 1
        elif mv == "up":
            i -= 1
        else:
            j -= 1
    return pairs


def align_lines(pred: list[str], gold: list[str], *, min_sim: float = MIN_SIM) -> Alignment:
    """Align predicted lines to ground-truth steps (see module docstring for the rule)."""
    pairs = _dp_match(pred, gold, min_sim)
    positional: set[int] = set()
    anchors = sorted(pairs.items())
    bounds = [(-1, -1)] + anchors + [(len(pred), len(gold))]
    for k in range(len(bounds) - 1):
        (p0, g0), (p1, g1) = bounds[k], bounds[k + 1]
        gap_p = list(range(p0 + 1, p1))
        gap_g = list(range(g0 + 1, g1))
        if not gap_p or not gap_g:
            continue
        leading, trailing = k == 0, k == len(bounds) - 2
        if len(gap_p) == len(gap_g):
            zipped = list(zip(gap_p, gap_g))
        elif leading and not trailing:
            zipped = list(zip(reversed(gap_p), reversed(gap_g)))
        elif trailing and not leading:
            zipped = list(zip(gap_p, gap_g))
        elif leading and trailing:  # nothing matched at all: headers on top are the common case
            zipped = list(zip(reversed(gap_p), reversed(gap_g)))
        else:
            continue
        for pi, gi in zipped:
            pairs[pi] = gi
            positional.add(pi)
    matched_g = set(pairs.values())
    return Alignment(
        pairs=pairs,
        positional=positional,
        extra=[i for i in range(len(pred)) if i not in pairs],
        missing=[j for j in range(len(gold)) if j not in matched_g],
    )


def align_to_steps(
    pred: list[str], steps: list[str], page_lines: list[str] | None = None, page_kinds: list[str] | None = None
) -> Alignment:
    """Align predicted lines to steps, via the page's full line list when it is known and consistent."""
    usable = (page_lines and page_kinds and len(page_lines) == len(page_kinds)
              and sum(k == "math" for k in page_kinds) == len(steps))
    if not usable:
        return align_lines(pred, steps)
    page_al = align_lines(pred, list(page_lines))  # type: ignore[arg-type]
    to_step: dict[int, int] = {}
    for i, kind in enumerate(page_kinds):  # type: ignore[arg-type]
        if kind == "math":
            to_step[i] = len(to_step)
    pairs = {p: to_step[g] for p, g in page_al.pairs.items() if g in to_step}
    matched = set(pairs.values())
    return Alignment(
        pairs=pairs,
        positional={p for p in page_al.positional if p in pairs},
        extra=[i for i in range(len(pred)) if i not in pairs],
        missing=[j for j in range(len(steps)) if j not in matched],
        non_step={p for p, g in page_al.pairs.items() if g not in to_step},
    )


def map_pred_index(al: Alignment, pred_idx: int) -> int | None:
    """Ground-truth step index for a flagged predicted line, or None if it cannot be mapped."""
    if pred_idx in al.pairs:
        return al.pairs[pred_idx]
    if pred_idx in al.non_step:
        return None
    above = [p for p in (*al.pairs, *al.non_step) if p < pred_idx]
    if not above or max(above) in al.non_step:
        return None
    return al.pairs[max(above)]
