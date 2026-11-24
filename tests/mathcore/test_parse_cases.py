"""Table-driven tests for stepcheck.mathcore.parse (dialects, structure, answer lists, noise, scope)."""

from __future__ import annotations

import time

import pytest
import sympy as sp

from stepcheck.mathcore.parse import normalize_math_text, parse_step

x, y, r, n = sp.symbols("x y r n")
S = sp.Rational


def same(a: sp.Basic | None, b: sp.Basic | int | None) -> bool:
    """Mathematical equality (sets compared element-wise after simplification)."""
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, sp.FiniteSet) or isinstance(b, sp.FiniteSet):
        sa = {sp.nsimplify(sp.simplify(v)) for v in a}
        sb = {sp.nsimplify(sp.simplify(v)) for v in b}
        return sa == sb
    return sp.simplify(sp.sympify(a) - sp.sympify(b)) == 0


# (text, kind, lhs, rel, rhs)
VALUE_CASES = [
    # --- LaTeX ---------------------------------------------------------------------------
    (r"2x+3=7", "eq", 2 * x + 3, "=", 7),
    (r"2\left(x+3\right)=14", "eq", 2 * (x + 3), "=", 14),
    (r"\frac{1}{2}x-3\le 5", "ineq", x / 2 - 3, "<=", 5),
    (r"\dfrac{x+1}{x-1}=2", "eq", (x + 1) / (x - 1), "=", 2),
    (r"\tfrac{3}{4}x=6", "eq", S(3, 4) * x, "=", 6),
    (r"\cfrac{x}{2}=3", "eq", x / 2, "=", 3),
    (r"\sqrt{x+1}=3", "eq", sp.sqrt(x + 1), "=", 3),
    (r"\sqrt[3]{x}=2", "eq", x ** S(1, 3), "=", 2),
    (r"\sqrt[3]{-8}", "expr", -2, None, None),
    (r"x^{2}+2x+1=0", "eq", x**2 + 2 * x + 1, "=", 0),
    (r"x^{-1}", "expr", 1 / x, None, None),
    (r"3\cdot 4=12", "eq", 12, "=", 12),
    (r"3\times 4", "expr", 12, None, None),
    (r"12\div 4=3", "eq", 3, "=", 3),
    (r"\left(x+1\right)\left(x-1\right)=x^2-1", "eq", x**2 - 1, "=", x**2 - 1),
    (r"\pi r^2", "expr", sp.pi * r**2, None, None),
    (r"x\le 3", "ineq", x, "<=", 3),
    (r"x\leq 3", "ineq", x, "<=", 3),
    (r"x\ge 3", "ineq", x, ">=", 3),
    (r"x\geq -1", "ineq", x, ">=", -1),
    (r"x\lt 2", "ineq", x, "<", 2),
    (r"x\gt 2", "ineq", x, ">", 2),
    (r"x \leqslant 4", "ineq", x, "<=", 4),
    (r"$2x=4$", "eq", 2 * x, "=", 4),
    (r"\(2x=4\)", "eq", 2 * x, "=", 4),
    (r"\[x+1=2\]", "eq", x + 1, "=", 2),
    (r"$$x=2$$", "eq", x, "=", 2),
    (r"2\,x+3\;=\;7", "eq", 2 * x + 3, "=", 7),
    (r"2\!x \quad = 4", "eq", 2 * x, "=", 4),
    (r"\frac12", "expr", S(1, 2), None, None),
    (r"\frac12x", "expr", x / 2, None, None),
    (r"x=\frac{-3}{2}", "eq", x, "=", S(-3, 2)),
    (r"\boxed{x=2}", "eq", x, "=", 2),
    (r"\left|x-1\right|=3", "eq", sp.Abs(x - 1), "=", 3),
    (r"\lvert x\rvert<2", "ineq", sp.Abs(x), "<", 2),
    (r"\mathrm{x}+1=2", "eq", x + 1, "=", 2),
    (r"x^{\frac{1}{2}}", "expr", sp.sqrt(x), None, None),
    (r"\sqrt{\frac{x}{4}}", "expr", sp.sqrt(x / 4), None, None),
    (r"\frac{x^2-1}{x-1}=x+1", "eq", (x**2 - 1) / (x - 1), "=", x + 1),
    (r"2^{x+1}=8", "eq", 2 ** (x + 1), "=", 8),
    (r"(x+1)^{2}=x^{2}+2x+1", "eq", (x + 1) ** 2, "=", x**2 + 2 * x + 1),
    (r"\frac{1}{x}+\frac{1}{2}=1", "eq", 1 / x + S(1, 2), "=", 1),
    (r"-\frac{1}{2}", "expr", S(-1, 2), None, None),
    (r"x\cdot y", "expr", x * y, None, None),
    (r"\sqrt{2}\sqrt{8}=4", "eq", 4, "=", 4),
    (r"2\sqrt{3}", "expr", 2 * sp.sqrt(3), None, None),
    (r"x \ast 2", "expr", 2 * x, None, None),
    (r"\left[x+1\right]^2", "expr", (x + 1) ** 2, None, None),
    (r"\frac{d}{2}", "expr", sp.Symbol("d") / 2, None, None),
    (r"\big(x+1\big)^2", "expr", (x + 1) ** 2, None, None),
    (r"\displaystyle \frac{x}{3}=1", "eq", x / 3, "=", 1),
    (r"x = 3 \tag{1}", "eq", x, "=", 3),
    # --- unicode ----------------------------------------------------------------------------
    ("x² − 4 = 0", "eq", x**2 - 4, "=", 0),
    ("x³ = 8", "eq", x**3, "=", 8),
    ("x⁻¹ = 2", "eq", 1 / x, "=", 2),
    ("2 × 3 = 6", "eq", 6, "=", 6),
    ("6 ÷ 2 = 3", "eq", 3, "=", 3),
    ("√(x+1) ≥ 2", "ineq", sp.sqrt(x + 1), ">=", 2),
    ("√x = 3", "eq", sp.sqrt(x), "=", 3),
    ("√16 = 4", "eq", 4, "=", 4),
    ("∛27 = 3", "eq", 3, "=", 3),
    ("π r²", "expr", sp.pi * r**2, None, None),
    ("x ≤ 5", "ineq", x, "<=", 5),
    ("x ≥ −2", "ineq", x, ">=", -2),
    ("½x = 3", "eq", x / 2, "=", 3),
    ("2·x = 6", "eq", 2 * x, "=", 6),
    ("２x＋３＝７", "eq", 2 * x + 3, "=", 7),
    ("xⁿ", "expr", x**n, None, None),
    ("¾ + ¼ = 1", "eq", 1, "=", 1),
    ("−x = 5", "eq", -x, "=", 5),
    ("x\u00a0+\u00a01 = 2", "eq", x + 1, "=", 2),
    ("(x−1)(x+1) = x² − 1", "eq", x**2 - 1, "=", x**2 - 1),
    # --- ASCII ------------------------------------------------------------------------------
    ("x^2", "expr", x**2, None, None),
    ("x**2", "expr", x**2, None, None),
    ("sqrt(x)", "expr", sp.sqrt(x), None, None),
    ("sqrt(x+1)=2", "eq", sp.sqrt(x + 1), "=", 2),
    ("3(x-2)", "expr", 3 * (x - 2), None, None),
    ("2x", "expr", 2 * x, None, None),
    ("1/2", "expr", S(1, 2), None, None),
    ("abs(x) = 3", "eq", sp.Abs(x), "=", 3),
    ("|x| = 3", "eq", sp.Abs(x), "=", 3),
    ("(x+1)(x-1)", "expr", x**2 - 1, None, None),
    ("2(3)", "expr", 6, None, None),
    ("xy", "expr", x * y, None, None),
    ("x^-1", "expr", 1 / x, None, None),
    ("-x^2", "expr", -(x**2), None, None),
    ("2^3^2", "expr", 512, None, None),
    ("(-2)^2", "expr", 4, None, None),
    ("-2^2", "expr", -4, None, None),
    ("x/2+1", "expr", x / 2 + 1, None, None),
    ("2x/3", "expr", 2 * x / 3, None, None),
    ("x <= 3", "ineq", x, "<=", 3),
    ("x >= 3", "ineq", x, ">=", 3),
    ("x < 3", "ineq", x, "<", 3),
    ("x > 3", "ineq", x, ">", 3),
    ("0.5x=1", "eq", x / 2, "=", 1),
    ("0.25", "expr", S(1, 4), None, None),
    ("1.5+2.5=4", "eq", 4, "=", 4),
    (".5x", "expr", x / 2, None, None),
    ("3x+2-x", "expr", 2 * x + 2, None, None),
    ("(x+1)/(x-1)", "expr", (x + 1) / (x - 1), None, None),
    ("x*(x+1)", "expr", x**2 + x, None, None),
    ("2*x + 3 = 7", "eq", 2 * x + 3, "=", 7),
    ("x - (-3)", "expr", x + 3, None, None),
    ("2 * -3", "expr", -6, None, None),
    ("-(x+1)", "expr", -x - 1, None, None),
    ("x(x+1)(x+2)", "expr", x * (x + 1) * (x + 2), None, None),
    ("||x|-1|", "expr", sp.Abs(sp.Abs(x) - 1), None, None),
    ("2|x-1|+3", "expr", 2 * sp.Abs(x - 1) + 3, None, None),
    ("|x||y|", "expr", sp.Abs(x) * sp.Abs(y), None, None),
    ("[x+1]^2", "expr", (x + 1) ** 2, None, None),
    ("y = 2x + 1", "eq", y, "=", 2 * x + 1),
    ("x^(1/2)", "expr", sp.sqrt(x), None, None),
    ("10^-3", "expr", S(1, 1000), None, None),
    ("2^{100}", "expr", 2**100, None, None),
    ("x^2y", "expr", x**2 * y, None, None),
    ("+x = 2", "eq", x, "=", 2),
    ("2 - - 3", "expr", 5, None, None),
    ("a^2 - b^2 = (a-b)(a+b)", "eq", sp.Symbol("a") ** 2 - sp.Symbol("b") ** 2, "=",
     sp.Symbol("a") ** 2 - sp.Symbol("b") ** 2),
    # --- harmless decoration -----------------------------------------------------------------
    ("Step 2: 2x = 4", "eq", 2 * x, "=", 4),
    ("step 3. x = 2", "eq", x, "=", 2),
    ("2) x + 1 = 3", "eq", x + 1, "=", 3),
    ("b) 3x = 9", "eq", 3 * x, "=", 9),
    ("3. x = 7", "eq", x, "=", 7),
    ("∴ x = 2.", "eq", x, "=", 2),
    ("\\therefore x = 2", "eq", x, "=", 2),
    ("so x = 2", "eq", x, "=", 2),
    ("So, x = 2", "eq", x, "=", 2),
    ("Therefore x = 4", "eq", x, "=", 4),
    ("=> x = 3", "eq", x, "=", 3),
    ("⇒ x = 3", "eq", x, "=", 3),
    ("\\Rightarrow 2x = 6", "eq", 2 * x, "=", 6),
    ("Answer: x = 5", "eq", x, "=", 5),
    ("Solve: 2x+3=7", "eq", 2 * x + 3, "=", 7),
    ("Solve for x: 2x+3=7", "eq", 2 * x + 3, "=", 7),
    ("Solve x + 2 = 5", "eq", x + 2, "=", 5),
    ("Simplify 2(x+3)", "expr", 2 * x + 6, None, None),
    ("x = 2,", "eq", x, "=", 2),
    ("x = 2 ✓", "eq", x, "=", 2),
    ("• 2x = 4", "eq", 2 * x, "=", 4),
    ("  2x + 3 = 7  ", "eq", 2 * x + 3, "=", 7),
    ("x = 3 \\\\", "eq", x, "=", 3),
    ("x = 7(-3)", "eq", x, "=", -21),
    ("4 (-3)", "expr", -12, None, None),
    ("y = (x+1) (x-1)", "eq", y, "=", x**2 - 1),
    (r"2 \frac{1}{2} + 1 \frac{1}{4}", "expr", S(15, 4), None, None),
    (r"3 - 1\frac{1}{4}", "expr", S(7, 4), None, None),
]


@pytest.mark.parametrize("text,kind,lhs,rel,rhs", VALUE_CASES, ids=[c[0] for c in VALUE_CASES])
def test_values(text: str, kind: str, lhs, rel, rhs) -> None:
    ps = parse_step(text)
    assert ps.kind == kind, (text, ps.reason)
    assert ps.rel == rel
    assert same(ps.lhs, lhs), (text, ps.lhs)
    assert same(ps.rhs, rhs), (text, ps.rhs)
    assert ps.raw == text
    assert ps.latex and ps.normalized


# (text, variable, expected set)
SOLUTION_CASES = [
    ("x=2 or x=-3", "x", {2, -3}),
    ("x = 2, -3", "x", {2, -3}),
    ("x=2,-3", "x", {2, -3}),
    (r"x=\pm 3", "x", {3, -3}),
    ("x = ±3", "x", {3, -3}),
    (r"x=1 \text{ or } x=4", "x", {1, 4}),
    (r"x = 2 \text{ or } -3", "x", {2, -3}),
    ("x=2 and x=-3", "x", {2, -3}),
    ("x = 2; x = -3", "x", {2, -3}),
    (r"x \in \{2, -3\}", "x", {2, -3}),
    ("x ∈ {2, -3}", "x", {2, -3}),
    (r"x = 2 \pm \sqrt{3}", "x", {2 + sp.sqrt(3), 2 - sp.sqrt(3)}),
    (r"x = \frac{-4 \pm \sqrt{16-12}}{2}", "x", {-1, -3}),
    ("x = +-3", "x", {3, -3}),
    ("x = +/- 2", "x", {2, -2}),
    (r"x=2 \lor x=3", "x", {2, 3}),
    ("y = 1 or y = 5", "y", {1, 5}),
    (r"x = \frac{1}{2}, 3", "x", {S(1, 2), 3}),
    (r"x=2 \text{, } x=5", "x", {2, 5}),
    ("x = 0 or x = 0", "x", {0}),
    ("x = 2 or 3", "x", {2, 3}),
    ("x=-1 or x=\\frac{3}{2}", "x", {-1, S(3, 2)}),
    ("x = ±√5", "x", {sp.sqrt(5), -sp.sqrt(5)}),
    ("∴ x = 4 or x = -2.", "x", {4, -2}),
]


@pytest.mark.parametrize("text,var,values", SOLUTION_CASES, ids=[c[0] for c in SOLUTION_CASES])
def test_solution_sets(text: str, var: str, values: set) -> None:
    ps = parse_step(text)
    assert ps.kind == "eq", (text, ps.reason)
    assert ps.rel == "="
    assert ps.lhs == sp.Symbol(var)
    assert isinstance(ps.rhs, sp.FiniteSet)
    assert same(ps.rhs, sp.FiniteSet(*values)), (text, ps.rhs)
    assert "solution_set" in ps.warnings


# Zero-product style lines: each piece solved, union returned (warning "from_disjunction").
# (text, variable, expected set, expected latex)
DISJUNCTION_CASES = [
    (r"x+4=0 \text{ or } x+2=0", "x", {-4, -2}, r"x+4=0 \text{ or } x+2=0"),
    ("x-8=0 or x-1=0", "x", {8, 1}, r"x-8=0 \text{ or } x-1=0"),
    ("x+6=0 Or x+9=0", "x", {-6, -9}, r"x+6=0 \text{ or } x+9=0"),
    ("x+5=0 OR x+3=0", "x", {-5, -3}, r"x+5=0 \text{ or } x+3=0"),
    (r"x+4=0\text{or}x+2=0", "x", {-4, -2}, r"x+4=0 \text{ or } x+2=0"),
    (r"x - 2 = 0 \text{ or } 2x + 6 = 0", "x", {2, -3}, r"x-2=0 \text{ or } 2x+6=0"),
    ("2x-1=0 or x+3=0", "x", {S(1, 2), -3}, r"2x-1=0 \text{ or } x+3=0"),
    ("x = 2 or x+3 = 0", "x", {2, -3}, r"x=2 \text{ or } x+3=0"),
    ("x^2-4=0 or x=1", "x", {2, -2, 1}, r"x^{2}-4=0 \text{ or } x=1"),
    ("x^2 = 2 or x = 0", "x", {sp.sqrt(2), -sp.sqrt(2), 0}, r"x^{2}=2 \text{ or } x=0"),
    ("y-3=0 or y+3=0", "y", {3, -3}, r"y-3=0 \text{ or } y+3=0"),
    ("x+1=0 or x+1=0", "x", {-1}, r"x+1=0 \text{ or } x+1=0"),
    (r"3(x-1)=0 \lor x+7=0", "x", {1, -7}, r"3(x-1)=0 \text{ or } x+7=0"),
    ("∴ x−5=0 or x+5=0.", "x", {5, -5}, r"x-5=0 \text{ or } x+5=0"),
    (r"\frac{x}{2}-1=0 \text{ or } x=0", "x", {2, 0}, r"\frac{x}{2}-1=0 \text{ or } x=0"),
    ("x + 4 = 0, or x + 2 = 0", "x", {-4, -2}, r"x+4=0 \text{ or } x+2=0"),
]


@pytest.mark.parametrize("text,var,values,latex", DISJUNCTION_CASES, ids=[c[0] for c in DISJUNCTION_CASES])
def test_disjunction_of_equations(text: str, var: str, values: set, latex: str) -> None:
    ps = parse_step(text)
    assert ps.kind == "eq", (text, ps.reason)
    assert ps.rel == "=" and ps.lhs == sp.Symbol(var)
    assert isinstance(ps.rhs, sp.FiniteSet)
    assert same(ps.rhs, sp.FiniteSet(*values)), (text, ps.rhs)
    assert {"solution_set", "from_disjunction"} <= set(ps.warnings)
    assert ps.latex == latex  # the student's own wording, not the solved list


def test_plain_answer_list_is_not_marked_as_disjunction() -> None:
    ps = parse_step("x = 2 or x = -3")
    assert "solution_set" in ps.warnings and "from_disjunction" not in ps.warnings


# (text, warning code) -- the line must still parse
WARNING_CASES = [
    ("1/2x", "ambiguous_fraction"),
    ("x/2y", "ambiguous_fraction"),
    ("6÷2(1+2)", "ambiguous_fraction"),
    ("x^1/2", "ambiguous_exponent"),
    ("2(x+3 = 14", "added_closing_paren"),
    ("(x+1] = 2", "mismatched_brackets"),
    ("2++3", "doubled_operator"),
    ("2 -+ 3", "doubled_operator"),
    ("x == 3", "doubled_equals"),
    ("x =< 3", "reversed_relation"),
    ("3 x 4 = 12", "x_as_times"),
    ("1O5 + x", "ocr_digit_repair"),
    ("2l3 = x", "ocr_digit_repair"),
    ("x = 1O", "ocr_digit_repair"),
    ("\\x + 1", "stray_backslash"),
    ("x – 3 = 4", "dash_as_minus"),
    ("2·5", "middle_dot_between_digits"),
    (r"2\frac{1}{2}", "mixed_number"),
    ("3½", "mixed_number"),
    (r"50\%", "percent"),
    ("25% = 1/4", "percent"),
    ("x = +-3", "ascii_plus_minus"),
    ("x=2,5", "ambiguous_comma"),
    (r"\frac12", "frac_without_braces"),
    (r"\sqrt[3]{-8}", "real_odd_root"),
    (r"\sqrt[3]{x}", "odd_root"),
    ("e^x", "e_is_variable"),
    ("i^2 = -1", "i_is_variable"),
    ("X + 1 = 2", "uppercase_variable"),
    ("(a) 2x = 4", "stripped_label"),
    ("x--3", "double_minus"),
    ("2x = 4 (÷2)", "stripped_note"),
    ("2x+3 = 7 | -3", "stripped_note"),
    ("2x = 4 | :2", "stripped_note"),
    (r"2x = 4 \quad (\div 2)", "stripped_note"),
    ("x = 2 or x = 3", "solution_set"),
]


@pytest.mark.parametrize("text,code", WARNING_CASES, ids=[c[0] for c in WARNING_CASES])
def test_warnings(text: str, code: str) -> None:
    ps = parse_step(text)
    assert ps.kind != "unsupported", (text, ps.reason)
    assert code in ps.warnings, (text, ps.warnings)
    assert ps.reason  # assumptions are explained in plain words


def test_warning_values() -> None:
    assert same(parse_step("1/2x").lhs, x / 2)
    assert same(parse_step("3 x 4 = 12").lhs, 12)
    assert same(parse_step("1O5 + x").lhs, 105 + x)
    assert same(parse_step("2l3 = x").lhs, 213)
    assert same(parse_step("x = 1O").rhs, 10)
    assert same(parse_step(r"2\frac{1}{2}").lhs, S(5, 2))
    assert same(parse_step(r"50\%").lhs, S(1, 2))
    assert same(parse_step("x--3").lhs, x + 3)
    assert same(parse_step("2·5").lhs, 10)
    assert same(parse_step("2(x+3 = 14").lhs, 2 * x + 6)
    assert same(parse_step("x^1/2").lhs, x / 2)
    assert same(parse_step("2x = 4 (÷2)").rhs, 4)
    assert same(parse_step("2x+3 = 7 | -3").rhs, 7)


# (text, keyword expected in the reason)
UNSUPPORTED_CASES = [
    ("Solve for x:", "no math"),
    ("Simplify", "no math"),
    ("", "no math"),
    ("   ", "no math"),
    ("Therefore the answer is 5", "words"),
    ("x = 5 cm", "words"),
    ("5 apples", "words"),
    ("the answer is 4", "words"),
    ("x = 2 (answer)", "words"),
    (r"5\text{ cm}", "words"),
    ("Find x if 2x = 4", "words"),
    ("sin(x) = 1", "Trigonometry"),
    (r"\cos x", "Trigonometry"),
    ("tan 45", "Trigonometry"),
    ("sinx", "Trigonometry"),
    (r"\sin^2 x + \cos^2 x = 1", "Trigonometry"),
    (r"\log_2 8 = 3", "Logarithms"),
    ("ln(x) = 2", "Logarithms"),
    (r"\ln x", "Logarithms"),
    ("exp(x)", "Logarithms"),
    (r"\frac{d}{dx} x^2", "Calculus"),
    ("dy/dx = 2x", "Calculus"),
    (r"\int x dx", "Calculus"),
    ("∫ x dx", "Calculus"),
    (r"\lim_{x \to 0} x", "Calculus"),
    (r"\sum_{i=1}^n i", "Calculus"),
    ("Σ k", "Calculus"),
    (r"x < \infty", "Calculus"),
    ("f'(x) = 2x", "derivatives"),
    (r"\begin{pmatrix} 1 & 2 \end{pmatrix}", "Matrices"),
    (r"\vec{v} = 2", "Matrices"),
    ("x + y = 3, x - y = 1", "several equations"),
    ("x + y = 3; x - y = 1", "several equations"),
    ("x = 2, y = 3", "several equations"),
    ("x = 2 or y = 3", "same single variable"),
    ("x+y=0 or x=1", "same single variable"),
    ("x+4=0, x+2=0", "several equations"),
    ("x+4=0 and x+2=0", "several equations"),
    ("x^2+1=0 or x=1", "no real solutions"),
    ("x^3-x=0 or x=2", "linear or quadratic"),
    ("1/x=0 or x=1", "linear or quadratic"),
    (r"\sqrt{x}=2 \text{ or } x=1", "linear or quadratic"),
    ("|x|=2 or x=1", "linear or quadratic"),
    ("0=0 or x=1", "no variable"),
    ("x+1=x or x=2", "no variable"),
    (r"x=\pm 2 \text{ or } x+1=0", "± is only"),
    ("x+4=0 or x>2", "Combined inequalities"),
    ("2x = 4\nx = 2", "several lines"),
    (r"x = 2 \\ y = 3", "several lines"),
    (r"x \neq 3", "not equal"),
    ("x ≠ 3", "not equal"),
    ("x != 3", "not equal"),
    ("x ≈ 3.14", "Approximate"),
    ("a+b+c", "3 different letters"),
    ("x + y + z = 1", "3 different letters"),
    ("f(x) = 2x+1", "Function notation"),
    ("g(2) = 5", "Function notation"),
    ("x_1 = 2", "Subscripts"),
    ("x₁ = 2", "Subscripts"),
    ("5!", "Factorials"),
    ("a = b = c", "more than one"),
    ("x = y = 2", "more than one"),
    ("1 < x < 3", "more than one"),
    ("= 2x + 6", "starts with '='"),
    ("2x + 6 =", "ends with '='"),
    ("x2 + 1", "x2"),
    ("3x4", "x4"),
    ("(x+1)2", "lost exponent"),
    ("2 3", "Two numbers"),
    ("√2x", "root covers"),
    (r"\sqrt2 x", "root covers"),
    ("√x^2", "root covers"),
    ("x < 2 or x > 5", "Combined inequalities"),
    ("x = (2, 3)", "Commas inside brackets"),
    ("[2, 5)", "Commas inside brackets"),
    ("2:3", "Ratios"),
    ("θ = 30", "Greek"),
    (r"\alpha + 1", "Greek"),
    ("∠ABC", "geometry"),
    ("30°", "geometry"),
    ("x ∈ ℝ", "Couldn't read"),
    (r"x \in \mathbb{R}", "Set"),
    ("x + 1 = 2 ⇒ x = 1", "more than one step"),
    (r"2x=4 \implies x=2", "more than one step"),
    ("2x = 4 -> x = 2", "more than one step"),
    (r"x = 2 \pm 1 \pm 3", "one ±"),
    (r"x^2 = \pm 4", "± is only"),
    (r"\pm 3", "± is only"),
    (r"x \pm 3 > 2", "± is only"),
    ("2 +- 3", "'+-'"),
    ("x / 0", "divides by zero"),
    ("1/0 = x", "divides by zero"),
    ("0^{-1}", "divides by zero"),
    ("x^{1000}", "too large"),
    ("5000^{99}", "too large"),
    ("x = 1,000", "thousands"),
    ("2, 3", "answer lists"),
    (r"\$5 + x", "Money"),
    (r"1, 2, 3, \ldots", "..."),
    (r"\cancel{x} + 1", "crossed-out"),
    (r"\foo{x}", "LaTeX command"),
    ("x # 2", "Couldn't read"),
    (r"2\frac{3}{2}", "unclear"),
    ("|x", "absolute value"),
    ("((x+1", "brackets"),
    ("x + 1)", "without a matching"),
    ("2x + * 3", "Two operators"),
    ("x^", "exponent"),
    (r"\frac{1}", "fraction"),
    (r"\sqrt{}", "empty brackets"),
    ("x = 2 or x = x", "still contains"),
    ("1234567890123456789012345678901 + x", "too many digits"),
    ("x..y", "'.'"),
    ("x ⊂ y", "Set"),
    ("2x+3=7 (−3)", "note"),
    ("2x+3=7 (+3)", "note"),
    ("x = (x+1) (-3)", "note"),
]


@pytest.mark.parametrize("text,keyword", UNSUPPORTED_CASES, ids=[c[0] or "<empty>" for c in UNSUPPORTED_CASES])
def test_unsupported(text: str, keyword: str) -> None:
    ps = parse_step(text)
    assert ps.kind == "unsupported", (text, ps.kind, ps.lhs)
    assert ps.lhs is None and ps.rhs is None and ps.rel is None
    assert keyword.lower() in ps.reason.lower(), (text, ps.reason)
    assert ps.reason.endswith((".", "?", "!")), ps.reason  # a full sentence for the student


SECURITY_CASES = [
    "__import__('os').system('ls')",
    "().__class__.__bases__[0].__subclasses__()",
    "lambda: 0",
    "lambda x: x",
    "eval('1+1')",
    "exec('import os')",
    "os.system('rm -rf /')",
    "$(rm -rf /)",
    "9**9**9",
    "9^9^9",
    "10^10^10",
    "2^{2^{2^{2^{2}}}}",
    "(9^9)^(9^9)",
    "x^{9^{9}}",
    "\\sqrt[999999]{2}",
    "x" * 10_000,
    "(" * 5_000 + "x" + ")" * 5_000,
    "(" * 30 + "x" + ")" * 30,
    "{" * 25 + "x" + "}" * 25,
    "-" * 150 + "x",
    "x" + "+x" * 120,
    "1" * 40,
    "\x00",
    "\\" * 300,
    "1e308",
    "x = '; DROP TABLE steps; --",
    "<script>alert(1)</script>",
    "\\input{/etc/passwd}",
    "\\def\\x{1}",
]


@pytest.mark.parametrize("text", SECURITY_CASES, ids=[repr(c[:24]) for c in SECURITY_CASES])
def test_security_inputs_are_rejected_fast(text: str) -> None:
    t0 = time.perf_counter()
    ps = parse_step(text)
    elapsed = time.perf_counter() - t0
    assert ps.kind == "unsupported", (text[:40], ps.kind)
    assert ps.reason
    assert elapsed < 0.1, elapsed


def test_symbolic_towers_are_safe_and_fast() -> None:
    t0 = time.perf_counter()
    ps = parse_step("x^{x^{x^{x^{x^{x^{x^{x}}}}}}}")
    assert time.perf_counter() - t0 < 0.1
    assert ps.kind == "expr"  # never evaluated, so it is harmless


def test_template_like_braces_are_just_grouping() -> None:
    ps = parse_step("{{7*7}}")  # nothing is ever evaluated as code; braces only group
    assert ps.kind == "expr" and ps.lhs == sp.Mul(7, 7, evaluate=False)


def test_non_string_input_never_raises() -> None:
    ps = parse_step(None)  # type: ignore[arg-type]
    assert ps.kind == "unsupported" and ps.reason


# --- structure preservation (diagnosis relies on it) --------------------------------------
def test_distribution_structure_is_kept() -> None:
    lhs = parse_step("2(x+3)=14").lhs
    assert isinstance(lhs, sp.Mul)
    assert lhs.args[0] == 2 and isinstance(lhs.args[1], sp.Add)


def test_like_terms_not_combined() -> None:
    lhs = parse_step("x+x").lhs
    assert isinstance(lhs, sp.Add) and lhs.args == (x, x)


def test_unreduced_fraction_kept() -> None:
    lhs = parse_step("6/3").lhs
    assert lhs != 2 and isinstance(lhs, sp.Mul)
    assert same(lhs, 2)


def test_lowest_terms_fraction_is_rational_atom() -> None:
    assert parse_step("1/2").lhs == S(1, 2)
    assert parse_step("0.5").lhs == S(1, 2)
    assert parse_step(r"\frac{3}{4}").lhs == S(3, 4)
    assert not any(isinstance(a, sp.Float) for a in sp.preorder_traversal(parse_step("0.125x+1.5").lhs))


def test_negative_coefficient_folded() -> None:
    assert parse_step("-2x").lhs == sp.Mul(-2, x, evaluate=False)
    lhs = parse_step("3 - 2x").lhs
    assert lhs.args == (3, sp.Mul(-2, x, evaluate=False))


def test_power_structure() -> None:
    assert parse_step("2^3^2").lhs == sp.Pow(2, sp.Pow(3, 2, evaluate=False), evaluate=False)
    assert parse_step("-x^2").lhs == sp.Mul(-1, sp.Pow(x, 2, evaluate=False), evaluate=False)


def test_minus_negative_kept() -> None:
    lhs = parse_step("x - (-3)").lhs
    assert lhs == sp.Add(x, sp.Mul(-1, -3, evaluate=False), evaluate=False)


def test_symbols_are_plain_and_consistent() -> None:
    a = parse_step("2x+3=7")
    b = parse_step("x = 2")
    assert a.symbols == (sp.Symbol("x"),) and b.symbols == (sp.Symbol("x"),)
    assert a.symbols[0] == b.lhs
    assert parse_step("x+y").symbols == (x, y)
    assert parse_step("3+4").symbols == ()


def test_constants_and_special_letters() -> None:
    assert parse_step("e").lhs == sp.Symbol("e") and parse_step("e").lhs != sp.E
    assert parse_step("i").lhs == sp.Symbol("i") and parse_step("i").lhs != sp.I
    assert parse_step("E").lhs == sp.Symbol("E") and parse_step("E").lhs != sp.E
    assert parse_step("I").lhs == sp.Symbol("I") and parse_step("I").lhs != sp.I
    assert parse_step("pi").lhs == sp.pi
    assert parse_step(r"\pi").lhs == sp.pi
    assert parse_step("π").lhs == sp.pi


def test_real_odd_root_is_real() -> None:
    assert sp.simplify(parse_step(r"\sqrt[3]{-8}").lhs + 2) == 0


# --- canonical LaTeX ------------------------------------------------------------------------
LATEX_CASES = [
    (r"2\left(x+3\right)=14", "2(x+3)=14"),
    ("2*x+3=7", "2x+3=7"),
    ("x**2", "x^{2}"),
    ("sqrt(x)", r"\sqrt{x}"),
    ("1/2x", r"\frac{1}{2}x"),
    ("(x+1)/(x-1)", r"\frac{x+1}{x-1}"),
    ("x<=3", r"x\le 3"),
    ("x>=3", r"x\ge 3"),
    ("2*3", r"2 \cdot 3"),
    ("x = 2 or x = -3", r"x=2 \text{ or } x=-3"),
    (r"x=\pm 3", r"x=\pm 3"),
    ("-x^2", "-x^{2}"),
    ("(-2)^2", "(-2)^{2}"),
    ("(x+1)^2", "(x+1)^{2}"),
    ("2(-3)", "2(-3)"),
    ("|x-1|", "|x-1|"),
    (r"\sqrt[3]{x}", r"\sqrt[3]{x}"),
    ("(1/2)^2", r"\left(\frac{1}{2}\right)^{2}"),
    (r"\pi x", r"\pi x"),
    ("x - (y + 1)", "x-(y+1)"),
    ("3 x 4", r"3 \cdot 4"),
    (r"2\frac{1}{2}", r"2\frac{1}{2}"),
    (r"x\cdot 2", r"x \cdot 2"),
    (r"-\frac{1}{2}x", r"-\frac{1}{2}x"),
    ("x² − 4 = 0", "x^{2}-4=0"),
    ("2^3^2", "2^{3^{2}}"),
    ("0.5x", "0.5x"),
]


@pytest.mark.parametrize("text,latex", LATEX_CASES, ids=[c[0] for c in LATEX_CASES])
def test_latex(text: str, latex: str) -> None:
    assert parse_step(text).latex == latex


NORMALIZED_CASES = [
    (r"2\left(x+3\right)=14", "2*(x+3)=14"),
    ("x^2", "x**2"),
    (r"\frac{1}{2}x", "1/2*x"),
    ("0.5x", "(1/2)*x"),
    ("E + 1", "Symbol('E')+1"),
    ("sin(x)", ""),
    ("x = 2 or x = -3", "x=FiniteSet(2, -3)"),
    (r"\sqrt[3]{x}", "root(x, 3)"),
    ("|x|", "Abs(x)"),
    ("x^-1", "x**(-1)"),
]


@pytest.mark.parametrize("text,expected", NORMALIZED_CASES, ids=[c[0] for c in NORMALIZED_CASES])
def test_normalize_math_text(text: str, expected: str) -> None:
    assert normalize_math_text(text) == expected


def _split_rel(text: str) -> tuple[str, str | None]:
    for rel in ("<=", ">=", "=", "<", ">"):
        if rel in text:
            left, right = text.split(rel, 1)
            return left, right
    return text, None


@pytest.mark.parametrize("text", [c[0] for c in VALUE_CASES])
def test_normalized_sympifies_to_same_value(text: str) -> None:
    ps = parse_step(text)
    left, right = _split_rel(ps.normalized)
    ns = {"Symbol": sp.Symbol, "FiniteSet": sp.FiniteSet}
    assert same(sp.sympify(left, locals=ns), ps.lhs)
    if right is not None:
        assert same(sp.sympify(right, locals=ns), ps.rhs)


@pytest.mark.parametrize("text", [c[0] for c in VALUE_CASES + SOLUTION_CASES + DISJUNCTION_CASES])
def test_own_latex_round_trips(text: str) -> None:
    first = parse_step(text)
    again = parse_step(first.latex)
    assert again.kind == first.kind, (first.latex, again.reason)
    assert again.rel == first.rel
    assert same(again.lhs, first.lhs) and same(again.rhs, first.rhs)


STRUCTURAL_ROUND_TRIP = [
    "2(x+3)=14", "x+x", "6/3", "3-2x", "x^2-5x+6=0", "(x+1)(x-1)", "1/2", r"\frac{x+1}{2}",
    "2^3^2", "-x^2", "|x-1|<3", "x=2 or x=-3", r"\sqrt{x+1}=3", "0.5x", "x/(x+1)",
]


@pytest.mark.parametrize("text", STRUCTURAL_ROUND_TRIP)
def test_own_latex_round_trip_is_structural(text: str) -> None:
    first = parse_step(text)
    again = parse_step(first.latex)
    assert again.lhs == first.lhs and again.rhs == first.rhs, (first.latex, again.lhs, first.lhs)
