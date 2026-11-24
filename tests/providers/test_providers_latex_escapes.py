"""Regression: LaTeX with single backslashes inside JSON strings must survive parsing intact."""

from __future__ import annotations

import pytest

from stepcheck.providers.base import parse_json_reply, repair_latex_escapes

SCHEMA = {"type": "object", "required": ["latex"]}


@pytest.mark.parametrize(
    "latex",
    [
        r"3 \times 4 = 12",
        r"\frac{11}{2}",
        r"x \neq 0",
        r"\left(x+1\right)^{2}",
        r"\beta + \sqrt{x}",
        r"\text{ or } x=-3",
        r"\sqrt[3]{8} \cdot 2",
        r"a \leq b \geq c",
        r"\rightarrow \theta \bar{x}",
    ],
)
def test_single_backslash_latex_survives(latex: str) -> None:
    raw = '{"latex": "' + latex + '"}'  # exactly what a model emits: one backslash, invalid/ambiguous JSON
    assert parse_json_reply(raw, SCHEMA) == {"latex": latex}


@pytest.mark.parametrize("latex", [r"3 \times 4", r"\frac{a}{b}", r"x \neq 0"])
def test_correctly_escaped_latex_is_unchanged(latex: str) -> None:
    raw = '{"latex": "' + latex.replace("\\", "\\\\") + '"}'
    assert parse_json_reply(raw, SCHEMA) == {"latex": latex}


def test_other_valid_escapes_are_kept() -> None:
    assert parse_json_reply(r'{"latex": "say \"hi\" \/ \u00e9"}', SCHEMA) == {"latex": 'say "hi" / \u00e9'}


def test_fenced_and_prose_wrapped_replies_still_parse() -> None:
    raw = 'Sure:\n```json\n{"latex": "\\frac{1}{2}"}\n```'
    assert parse_json_reply(raw, SCHEMA) == {"latex": r"\frac{1}{2}"}
    raw2 = 'Here you go {"latex": "2 \\times 3"} done'
    assert parse_json_reply(raw2, SCHEMA) == {"latex": r"2 \times 3"}


def test_repair_is_idempotent_on_already_repaired_text() -> None:
    once = repair_latex_escapes(r'{"latex": "\times"}')
    assert repair_latex_escapes(once) == once
