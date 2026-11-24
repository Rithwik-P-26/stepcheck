"""Post-processing table: packaging is removed, the math (including mistakes) is untouched."""

from __future__ import annotations

import pytest

from stepcheck.transcribe.normalize import (
    clean_transcription,
    compare_key,
    is_problem_label,
    looks_like_math,
    normalized_edit_distance,
    odd_chars,
    prose_words,
)

CLEAN_CASES = [
    ("2x+3=14", "2x+3=14"),
    ("  2x + 3 =   14 ", "2x + 3 = 14"),
    ("$2x+3=14$", "2x+3=14"),
    ("$$2x+3=14$$", "2x+3=14"),
    ("\\(2x+3=14\\)", "2x+3=14"),
    ("\\[ 2x+3=14 \\]", "2x+3=14"),
    ("```latex\n2x+3=14\n```", "2x+3=14"),
    ("```\n$x=2$\n```", "x=2"),
    ("\\begin{equation}x^{2}=9\\end{equation}", "x^{2}=9"),
    ("\\begin{aligned} 2x &= 4 \\end{aligned}", "2x = 4"),
    ("Step 1: 2x=4", "2x=4"),
    ("step 2. x = 2", "x = 2"),
    ("1. 3x-2=7", "3x-2=7"),
    ("a) 3x-2=7", "3x-2=7"),
    ("(b) 3x-2=7", "3x-2=7"),
    ("Solve: 2x+3=7", "2x+3=7"),
    ("Answer: 5", "5"),
    ("Name: Sam Date: 3/4", "Name: Sam Date: 3/4"),  # a header, not a prefixed step
    ("x = 2.", "x = 2"),
    ("x=2,", "x=2"),
    ("x=0.5", "x=0.5"),
    ("1.5x=3", "1.5x=3"),
    ("\\dfrac{1}{2}x=4", "\\frac{1}{2}x=4"),
    ("\\left(x+1\\right)^{2}", "(x+1)^{2}"),
    ("x\\,=\\,3", "x = 3"),
    ("\\displaystyle \\frac{a}{b}", "\\frac{a}{b}"),
    ("x=2 \\text{or} x=-3", "x=2 \\text{ or } x=-3"),
    ("x=2 \\text{ or } x=-3", "x=2 \\text{ or } x=-3"),
    ("\\text{Solve for } x", "Solve for x"),
    ("x \\rightarrow 2", "x \\rightarrow 2"),
    ("(a) (b+c)", "(a) (b+c)"),  # could be a product: left alone
    ("x \\le 4", "x \\le 4"),
    ("", ""),
    # Backslashes swallowed as JSON escapes (seen live: "\\text" -> TAB + "ext").
    ("x^{3} \text{.} x^{2}=x^{6}", "x^{3} \\cdot x^{2}=x^{6}"),
    ("4+3 \bullet 2=14", "4+3 \\cdot 2=14"),
    ("x=\frac{11}{2}", "x=\\frac{11}{2}"),
    ("3 \times 4", "3 \\times 4"),
    ("x \neq 2", "x \\neq 2"),
    ("\right)", ")"),
    ("4+3·2=14", "4+3\\cdot 2=14"),
    ("4+3 \\cdot 2", "4+3 \\cdot 2"),
    ("2 \\ast 3", "2 * 3"),
    # Seen on dev: \text wrapped around a command; unicode instead of LaTeX.
    ("3 \\cdot 2\\text{\\sqrt{3}}", "3 \\cdot 2\\sqrt{3}"),
    ("x = 4 ± 2√2", "x = 4 \\pm 2\\sqrt{2}"),
    ("√(x+4)=3", "\\sqrt{x+4}=3"),
    ("x² − 1 ≥ 0", "x^{2} - 1 \\ge 0"),
    ("6 ÷ 2 × 3", "6 \\div 2 \\times 3"),
]


@pytest.mark.parametrize(("raw", "expected"), CLEAN_CASES)
def test_clean_transcription_table(raw: str, expected: str) -> None:
    assert clean_transcription(raw).text == expected


def test_mistakes_are_never_corrected() -> None:
    # The product exists to find these; cleanup must not touch the math itself.
    for wrong in ["2x+3=14", "x^{2}+x^{2}=x^{4}", "\\frac{1}{2}+\\frac{1}{3}=\\frac{2}{5}", "-2x>6 \\Rightarrow x>-3"]:
        assert clean_transcription(wrong).text == wrong


def test_notes_and_drastic_flag() -> None:
    res = clean_transcription("$Step 1: 2x=4$")
    assert res.text == "2x=4"
    assert any("delimiters" in n for n in res.notes)
    assert any("label" in n for n in res.notes)
    assert not res.drastic

    multi = clean_transcription("2x=4 \\\\ x=2")
    assert multi.text == "2x=4 x=2"
    assert multi.drastic
    assert any("2 lines" in n for n in multi.notes)


@pytest.mark.parametrize(
    ("text", "words"),
    [("2x+3=7", []), ("Solve for x", ["Solve", "for"]), ("\\sqrt{x}=\\frac{1}{2}", []),
     ("x=2 \\text{ or } x=3", []), ("\\sin x", []), ("Name: Sam", ["Name", "Sam"])],
)
def test_prose_words(text: str, words: list[str]) -> None:
    assert prose_words(text) == words


def test_signals() -> None:
    assert looks_like_math("x=2")
    assert looks_like_math("\\frac{a}{b}")
    assert not looks_like_math("Solve for x")
    assert odd_chars("2x+3=7") == set()
    assert odd_chars("x≤4 and √2") == set()
    assert odd_chars("x=2 ∀") == {"∀"}
    assert odd_chars("x=\\frac{1}{2} \\le \\sqrt{3}") == set()
    assert odd_chars("\\boxed{(-8)^{2}}") == {"\\boxed"}


@pytest.mark.parametrize(
    ("a", "b", "equal"),
    [
        ("x^{2}=9", "x^2 = 9", True),
        ("\\dfrac{1}{2}", "\\frac{1}{2}", True),
        ("$x\\leq 3$", "x \\le 3", True),
        ("x = 2 \\text{ or } x = 3", "x=2\\text{or}x=3", True),
        ("2x+3=14", "2x+6=14", False),
        ("\\sqrt{x}", "\\sqrt x", True),
    ],
)
def test_compare_key(a: str, b: str, equal: bool) -> None:
    assert (compare_key(a) == compare_key(b)) is equal


def test_normalized_edit_distance() -> None:
    assert normalized_edit_distance("2x+3=14", "2x + 3 = 14") == 0.0
    assert normalized_edit_distance("2x+3=14", "2x+6=14") == pytest.approx(1 / 7)
    assert normalized_edit_distance("", "") == 0.0
    assert normalized_edit_distance("", "x=2") == 1.0


@pytest.mark.parametrize(
    ("text", "label"),
    [("2)", True), ("(3)", True), ("4b)", True), ("Q22", True), ("#3", True), ("Problem 4", True),
     ("HW 3 #2", True), ("Ex 5b)", True), ("59", False), ("x=2", False), ("(x+1)", False), ("2(3)", False)],
)
def test_is_problem_label(text: str, label: bool) -> None:
    assert is_problem_label(text) is label
