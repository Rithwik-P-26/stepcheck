"""Helpers shared by the hint tests (kept out of conftest.py so they can be imported by name)."""

from __future__ import annotations

from typing import Optional

from stepcheck.hints import mathx
from stepcheck.mathcore.types import ParsedStep
from stepcheck.schemas import ErrorDiagnosis


def step(text: str) -> ParsedStep:
    """Parse a test line with the hints module's own local parser (independent of mathcore.parse)."""
    ps = mathx._local_parse_step(text)
    assert ps is not None, text
    return ps


def diag(error_type: str = "arithmetic_error", corrected: Optional[str] = "2x=4",
         title: str = "Arithmetic slip",
         explanation: str = "The subtraction on the right side is off.") -> ErrorDiagnosis:
    return ErrorDiagnosis(error_type=error_type, title=title, explanation=explanation,  # type: ignore[arg-type]
                          corrected_step_latex=corrected, confidence=0.9)
