"""Accusation gate for steps that were READ by the vision model (photo path).

sympy decides whether a step follows from the one above it, but on a photo the two lines it compares are
the model's reading, not the student's writing. A misread line looks exactly like a wrong step, and a false
accusation is the worst thing StepCheck can do. So before a photo step is marked `error`, the gate asks
whether the evidence for the mistake could come from a misreading instead:

* **island**: a later readable line of the student's follows from the anchor (the line the accused step
  was compared with) but not from the accused line. The student carried on as if the accused line were
  right, which is what a misread line looks like; a real slip carries through to the lines after it.
* **carried**: the next readable line follows from the accused line as read. That is evidence the accused
  line was read right, so it outweighs a shaky read of that line and the fragment check (not the island
  check, and not a shaky anchor: carrying on from the accused line says nothing about the line above it).
* **shaky read**: the accused line or its anchor has a reading confidence below `MIN_CONFIDENCE`
  (a red-flag score from `transcribe.confidence`, not a calibrated probability).
* **unread tail**: two or more lines follow the accused one and none of them is readable, so nothing can
  confirm the accused line and that part of the photo is badly read.
* **fragment**: the line just below the accused one looks like a piece of a stacked fraction that the
  segmenter cut off (`\\frac{..}{}` / `\\overline{4}`, or a lone number under an equation), so the accused
  line is probably half a fraction.

A gated step becomes `unknown` with an invitation to check the reading; it never becomes the anchor.
Steps the student typed (confidence None) or confirmed by editing (confidence 1.0) are never gated:
there is no reading to doubt. Thresholds and rules were chosen on development data only; the measured
trade-off is in docs/devlog/photo-fix.md.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from dataclasses import dataclass

from stepcheck.mathcore.types import EquivalenceResult, ParsedStep

MIN_CONFIDENCE = 0.6  # below this a line counts as a shaky read (red-flag levels: 0.9 / ~0.5 / <= 0.3)
STUDENT_CONFIRMED = 1.0  # confidence the web app sends for a line the student edited or confirmed

GateReason = str  # "" | "island" | "shaky_anchor" | "shaky_step" | "unread_tail" | "fragment"

_EMPTY_GROUP = re.compile(r"\{\s*\}")
_FRAGMENT_CMD = re.compile(r"\\(?:overline|underline|bar)\b")


@dataclass(frozen=True)
class GateConfig:
    """Which checks run. The defaults are the product; the switches exist for the dev-data comparison
    (docs/experiments/photo-fix/replay.py) and are not meant to be changed at run time."""

    min_confidence: float = MIN_CONFIDENCE
    island: bool = True
    island_lookahead: int = 6  # how many later readable lines may show the student carrying on
    island_budget_s: float = 1.5  # stop looking further down once the scan has taken this long
    shaky: bool = True
    fragment: bool = True
    unread_tail: int = 2  # gate a line followed only by this many or more unreadable lines (0 = off)
    carried_overrides: bool = True
    gated_blocks_later_error: bool = False  # after a possible misread, no later step may be called wrong
    error_needs_half_checked: bool = False  # a photo page with half its steps unchecked gets no error verdict
    final_step_must_be_checked: bool = True  # typed and photo: an unchecked last line blocks verified_correct
    second_read: bool = True  # photo: compare an accused line and its anchor with a whole-page reading first
    # v2.1 (patch made AFTER the fresh held-out run, see docs/EVALUATION.md Part A "v2.1 patch"): on a page with
    # machine-read lines, a step left unchecked anywhere (not just the last line) blocks verified_correct.
    unchecked_step_blocks_correct: bool = True


CONFIG = GateConfig()


@dataclass(frozen=True)
class GateDecision:
    accuse: bool
    reason: GateReason = ""
    carried: bool = False  # the next readable line follows from the accused line as read


def machine_read(confidence: float | None) -> bool:
    """True for a line whose text came from the vision model and was not confirmed by the student."""
    return confidence is not None and confidence < STUDENT_CONFIRMED


def _readable(p: ParsedStep | None) -> bool:
    return p is not None and p.kind != "unsupported"


def looks_like_fragment(raw: str, p: ParsedStep | None, accused: ParsedStep) -> bool:
    """A line that is probably part of a stacked fraction split off by the segmenter."""
    compact = "".join(raw.split())
    if not _readable(p):
        return bool(_EMPTY_GROUP.search(compact) or _FRAGMENT_CMD.search(compact))
    assert p is not None
    if accused.kind in ("eq", "ineq") and p.kind == "expr" and p.lhs is not None:
        return not p.lhs.free_symbols  # a lone number under an equation: a denominator cut off
    return False


def assess(k: int, anchor: int, texts: list[str], confidences: list[float | None],
           parsed: list[ParsedStep | None], check: Callable[[ParsedStep, ParsedStep], EquivalenceResult],
           config: GateConfig | None = None) -> GateDecision:
    """May step `k`, which sympy found does not follow from step `anchor`, be reported as an error?"""
    cfg = config or CONFIG
    if not (machine_read(confidences[k]) or machine_read(confidences[anchor])):
        return GateDecision(True)
    pk, pa = parsed[k], parsed[anchor]
    assert pk is not None and pa is not None
    later = [j for j in range(k + 1, len(parsed)) if _readable(parsed[j])][:cfg.island_lookahead]
    carried = bool(later) and check(pk, parsed[later[0]]).status == "ok"  # type: ignore[arg-type]
    bridged = False
    if not carried and machine_read(confidences[k]):
        deadline = time.monotonic() + cfg.island_budget_s
        for j in later:
            pj = parsed[j]
            assert pj is not None
            if check(pa, pj).status == "ok" and (j == later[0] or check(pk, pj).status != "ok"):
                bridged = True
                break
            if time.monotonic() > deadline:  # each check has its own cap; keep the whole scan short too
                break
    if cfg.island and bridged:
        return GateDecision(False, "island")
    if cfg.shaky and machine_read(confidences[anchor]) and (confidences[anchor] or 0.0) < cfg.min_confidence:
        return GateDecision(False, "shaky_anchor", carried)  # carrying on from step k says nothing about the anchor
    if carried and cfg.carried_overrides:
        return GateDecision(True, carried=True)
    if cfg.shaky and machine_read(confidences[k]) and (confidences[k] or 0.0) < cfg.min_confidence:
        return GateDecision(False, "shaky_step", carried)
    # lines that were read but are not math the parser understands (a failed model call is not counted)
    unread_after = sum(1 for j in range(k + 1, len(parsed)) if parsed[j] is not None and not _readable(parsed[j]))
    if cfg.unread_tail and machine_read(confidences[k]) and not later and unread_after >= cfg.unread_tail:
        return GateDecision(False, "unread_tail", carried)
    if cfg.fragment and machine_read(confidences[k]) and k + 1 < len(texts):
        if looks_like_fragment(texts[k + 1], parsed[k + 1], pk):
            return GateDecision(False, "fragment", carried)
    return GateDecision(True, carried=carried)
