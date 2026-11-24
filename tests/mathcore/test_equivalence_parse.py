"""Integration: student text -> parse_step (math-parse module) -> check_step.

These go through the real parser (LaTeX / unicode / ASCII), whose sympy trees are built with
evaluate=False, so they also cover unevaluated input.
"""

from __future__ import annotations

import pytest

from stepcheck.mathcore.equivalence import check_step, warm_up

parse = pytest.importorskip("stepcheck.mathcore.parse")


@pytest.fixture(scope="module", autouse=True)
def _worker_ready() -> None:
    assert warm_up(60.0)


def run(prev: str, nxt: str):
    return check_step(parse.parse_step(prev), parse.parse_step(nxt))


PAIRS = [
    # (previous line, next line, expected status, expected relation or None)
    (r"2x+3=7", r"2x=4", "ok", "equivalent"),
    (r"2x+3=7", r"2x=7+3", "error", "different"),
    (r"3(x-2)=12", r"3x-6=12", "ok", "equivalent"),
    (r"3(x-2)=12", r"3x-2=12", "error", "different"),
    (r"x^2-5x+6=0", r"x=2 \text{ or } x=3", "ok", "equivalent"),
    (r"x^2-5x+6=0", r"x=2", "error", "loses_solutions"),
    (r"x^2=9", r"x=\pm 3", "ok", "equivalent"),
    (r"x^2=9", r"x=3", "error", "loses_solutions"),
    (r"x^2+2x-1=0", r"x = \frac{-2 \pm \sqrt{8}}{2}", "ok", "equivalent"),
    (r"x^2+2x-1=0", r"x = \frac{2 \pm \sqrt{8}}{2}", "error", "different"),
    (r"\frac{x}{x}", r"1", "ok", "equivalent"),
    (r"\frac{x^2-1}{x-1}", r"x+1", "ok", "equivalent"),
    (r"2(x+3)", r"2x+6", "ok", "equivalent"),
    (r"2(x+3)", r"2x+3", "error", "different"),
    (r"(x+1)^2", r"x^2+1", "error", "different"),
    (r"x^2 \cdot x^3", r"x^5", "ok", "equivalent"),
    (r"x^2 \cdot x^3", r"x^6", "error", "different"),
    (r"\frac{1}{2}+\frac{1}{3}", r"\frac{5}{6}", "ok", "equivalent"),
    (r"\frac{1}{2}+\frac{1}{3}", r"\frac{2}{5}", "error", "different"),
    (r"\sqrt{x+9}", r"\sqrt{x}+3", "error", "different"),
    (r"\sqrt{12}", r"2\sqrt{3}", "ok", "equivalent"),
    (r"-2x > 6", r"x < -3", "ok", "equivalent"),
    (r"-2x > 6", r"x > -3", "error", "different"),
    (r"3x - 7 \ge 2", r"x \ge 3", "ok", "equivalent"),
    (r"−2x ≤ 4", r"x ≥ −2", "ok", "equivalent"),
    (r"x² − 4 = 0", r"x = ±2", "ok", "equivalent"),
    (r"0.1 + 0.2", r"0.3", "ok", "equivalent"),
    (r"x = \frac{7}{3}", r"x = 2.33", "ok", "equivalent"),
    (r"x^2 = 3x", r"x = 3", "error", "loses_solutions"),
    (r"\sqrt{x+3} = x - 3", r"x + 3 = (x-3)^2", "ok", "gains_solutions"),
    (r"\sqrt{x+3} = x - 3", r"x = 6", "ok", "equivalent"),
    (r"|x-1| = 3", r"x = 4 \text{ or } x = -2", "ok", "equivalent"),
    (r"|x-1| = 3", r"x = 4 \text{ or } x = 2", "error", None),
    (r"2^{x+1} = 16", r"x + 1 = 4", "ok", "equivalent"),
    (r"\sqrt[3]{-8}", r"-2", "ok", "equivalent"),
    (r"2x + 3y = 6", r"y = \frac{6-2x}{3}", "ok", "equivalent"),
    (r"2x + 3y = 6", r"3y = 6 + 2x", "error", "different"),
    (r"\frac{x+1}{x-1} = 2", r"x + 1 = 2(x-1)", "ok", "equivalent"),
    (r"x+4=0 \text{ or } x+2=0", r"x = -4 \text{ or } x = -2", "ok", "equivalent"),
    (r"5\%", r"0.05", "ok", "equivalent"),
]


@pytest.mark.parametrize(("prev", "nxt", "status", "relation"), PAIRS)
def test_parsed_pairs(prev: str, nxt: str, status: str, relation: str | None) -> None:
    res = run(prev, nxt)
    assert res.status == status, (res.status, res.relation, res.method, res.detail)
    if relation is not None:
        assert res.relation == relation, res


def test_unparsable_line_is_unknown() -> None:
    res = run(r"2x+3=7", r"the answer is seven")
    assert res.status == "unknown"
    assert res.method in ("unparsable", "unsupported")
