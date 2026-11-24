"""Leak-guard regression: the verbatim check uses token boundaries, and real leaks are still caught.

Found by hardening-review: with a plain substring test the corrected step ``2x=1`` "appeared" inside the
student's own ``2x=11``, so every hint quoting the student's line (LLM or template) was rejected.
That direction is safe (the student gets a generic hint) but it hid the property test's real intent.
The harmful direction is a leak that gets through, so the second test pins that down.
"""

from __future__ import annotations

import pytest

from stepcheck.hints import guard
from stepcheck.mathcore.parse import parse_step
from stepcheck.schemas import ErrorDiagnosis


def _ctx(prev: str, nxt: str, corrected: str) -> guard.GuardContext:
    d = ErrorDiagnosis(error_type="arithmetic_error", title="Arithmetic slip",
                       explanation="The subtraction on the right side is off.",
                       corrected_step_latex=corrected, confidence=0.9)
    return guard.build_context(problem=None, prev=parse_step(prev), nxt=parse_step(nxt), diagnosis=d)


@pytest.mark.parametrize("hint", [
    "Recompute each number in $2x=11$ from $2x+10=11$ and compare.",
    "One calculation on the way to $2x=11$ is off. Redo it slowly.",
])
def test_quoting_the_students_line_is_not_a_verbatim_leak(hint):
    ctx = _ctx("2x+10=11", "2x=11", "2x=1")
    assert guard.check_hint(hint, ctx, check_consistency=False).ok


@pytest.mark.parametrize("leak", [
    "It should be $2x=1$.",
    "you get 2x=1 here",
    "you get 2x = 1, then divide",
    "\\(2x=1\\)",
    "Write 2 x = 1.",
    "So 1 = 2x.",
    "Then 2x - 1 = 0.",
    "So x = 1/2.",
    "Look at $2x=11$; it should give 2x=1.",
])
def test_real_leaks_are_still_rejected(leak):
    ctx = _ctx("2x+10=11", "2x=11", "2x=1")
    assert not guard.check_hint(leak, ctx, check_consistency=False).ok, leak


@pytest.mark.parametrize("hint", [
    "Look at 9^9^9 in your step.",
    "Look at 10^10^10.",
    "Is $2^{100000}$ right?",
    "Check $9^{(9 \\cdot 9 \\cdot 9 \\cdot 9 \\cdot 9 \\cdot 9 \\cdot 9 \\cdot 9)}$.",
])
def test_power_towers_are_rejected_without_evaluating_them(hint):
    """Found by review: sympy evaluated 9^9^9 inside the guard for minutes, blocking the event loop."""
    import time

    ctx = _ctx("2x+10=11", "2x=11", "2x=1")
    start = time.monotonic()
    res = guard.check_hint(hint, ctx, check_consistency=False)
    assert time.monotonic() - start < 2.0
    assert not res.ok and res.kind == "format"


def test_ordinary_powers_still_pass_the_size_check():
    from stepcheck.hints import mathx

    for snippet in ("x^{1/2}", "(x^2)^3", "2^-3", "(2^3)^2", "x^{10}", "3^4"):
        assert not mathx.has_huge_power(snippet), snippet
