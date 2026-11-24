"""Table-driven tests for check_step: valid steps must never be flagged, mistakes must be caught.

Every case is (previous line, next line, expected status, expected relation or None = don't check).
Steps are built with the local helper in test_equivalence_helpers (independent of parse.py).
VALID / INVALID / ABSTAIN tables are kept separate so the false-accusation rate can be reported.
"""

from __future__ import annotations

import pytest

from stepcheck.mathcore.equivalence import check_step, clear_cache, warm_up
from test_equivalence_helpers import P, unsupported

OK, ERR, UNK = "ok", "error", "unknown"
EQV, DIFF, GAIN, LOSE = "equivalent", "different", "gains_solutions", "loses_solutions"


@pytest.fixture(scope="module", autouse=True)
def _worker_ready() -> None:
    # Some cases (radicals, exponentials) are decided in the worker process; start it up front so a
    # slow process start on a busy machine cannot turn them into timeouts.
    assert warm_up(60.0)


# ---- VALID transformations: must come back "ok" (never "error") ----------------------------------

VALID_EXPR = [
    ("2x+3x", "5x"),
    ("3(x+2)", "3x+6"),
    ("(x+1)^2", "x^2+2x+1"),
    ("x^2-9", "(x-3)(x+3)"),
    ("x^2+5x+6", "(x+2)(x+3)"),
    ("2x^2-8", "2(x-2)(x+2)"),
    ("(x^2-1)/(x-1)", "x+1"),
    ("(x^2-4)/(x+2)", "x-2"),
    ("x^2*x^3", "x^5"),
    ("(x^2)^3", "x^6"),
    ("x^(-2)", "1/x^2"),
    ("x^5/x^2", "x^3"),
    ("1/2+1/3", "5/6"),
    ("1/x+1/y", "(x+y)/(x y)"),
    ("a/b+c/b", "(a+c)/b"),
    ("1/sqrt(2)", "sqrt(2)/2"),
    ("1/(sqrt(3)-1)", "(sqrt(3)+1)/2"),
    ("sqrt(12)", "2 sqrt(3)"),
    ("sqrt(50)", "5 sqrt(2)"),
    ("sqrt(x) sqrt(x)", "x"),
    ("x^(1/2) x^(1/3)", "x^(5/6)"),
    ("2^3 * 2^4", "2^7"),
    ("(2x)^3", "8x^3"),
    ("x^2+6x+5", "(x+3)^2-4"),
    ("2x^2+4x+1", "2(x+1)^2-1"),
    ("(3x+6)/3", "x+2"),
    ("4x-(2x-5)", "2x+5"),
    ("-(x-3)", "3-x"),
    ("0.5x+0.25x", "0.75x"),
    ("0.1+0.2", "0.3"),
    ("3+4*2", "11"),
    ("(a+b)^2", "a^2+2a b+b^2"),
    ("(x+y)(x-y)", "x^2-y^2"),
    ("6x^2 y/(3x y)", "2x"),
    ("(x^2+2x)/x", "x+2"),
    ("2/(x-1)+3/(x-1)", "5/(x-1)"),
    ("1/(x-1)-1/(x+1)", "2/(x^2-1)"),
    ("log(x^2)", "2 log(x)"),
    ("exp(2x)", "exp(x)^2"),
    ("abs(-3)", "3"),
    ("cbrt(-8)", "-2"),
    ("(x+1)(x+2)", "x^2+3x+2"),
    ("x(x+1)-x^2", "x"),
    ("x/3+x/6", "x/2"),
    ("(x-1)^3", "x^3-3x^2+3x-1"),
    ("2(a+b)-3(a-b)", "5b-a"),
    ("x^2 y + x y^2", "x y(x+y)"),
    ("12/18", "2/3"),
    ("(2/3)/(4/9)", "3/2"),
    ("sqrt(8) + sqrt(18)", "5 sqrt(2)"),
]

VALID_EQ = [
    ("2x+3=7", "2x=4"),
    ("2x=4", "x=2"),
    ("x=5", "5=x"),
    ("3(x-2)=12", "3x-6=12"),
    ("3x-6=12", "3x=18"),
    ("x/2=3", "x=6"),
    ("2x+3=x+5", "x=2"),
    ("5=2x-1", "2x-1=5"),
    ("x/3+1=2", "x+3=6"),
    ("x^2-5x+6=0", "(x-2)(x-3)=0"),
    ("(x-2)(x-3)=0", "x=2 or x=3"),
    ("x^2=9", "x=+-3"),
    ("x^2+2x-1=0", "x=-1+-sqrt(2)"),
    ("x^2+2x-1=0", "x=(-2+sqrt(8))/2 or x=(-2-sqrt(8))/2"),
    ("x^2+6x+5=0", "(x+3)^2=4"),
    ("(x+3)^2=4", "x+3=+-2"),
    ("x+3=+-2", "x=-1 or x=-5"),
    ("2x^2=18", "x^2=9"),
    ("(x+1)/(x-1)=2", "x+1=2(x-1)"),
    ("1/x+1/2=1", "2+x=2x"),
    ("0.5x=2.5", "x=5"),
    ("x^2-4=0", "x^2=4"),
    ("4x^2-9=0", "(2x-3)(2x+3)=0"),
    ("x(x-4)=0", "x=0 or x=4"),
    ("2(x+1)=2x+2", "0=0"),
    ("2x+3=2x+5", "3=5"),
    ("sqrt(x+3)=x-3", "x=6"),
    ("2^x=8", "x=3"),
    ("2^(x+1)=16", "x+1=4"),
    ("exp(x)=1", "x=0"),
    ("log(x)=0", "x=1"),
    ("abs(2x-1)=5", "2x-1=5 or 2x-1=-5"),
    ("abs(x-1)=3", "x=4 or x=-2"),
    ("x^3=-8", "x=-2"),
    ("x^3=27", "x=3"),
    ("x=7/3", "x=2.33"),
    ("3x=10", "x=3.33"),
    ("-x=5", "x=-5"),
    ("10=2x", "x=5"),
    ("x^2-2=0", "x=+-sqrt(2)"),
    ("(x+2)/(x-3)=0", "x+2=0"),
    ("x/(x+1)=1/2", "2x=x+1"),
    ("3/x=6", "3=6x"),
    ("x^2=x", "x=0 or x=1"),
    ("(x-1)^2=0", "x=1"),
    ("x^2+4x+4=0", "(x+2)^2=0"),
    ("7x-2=4x+10", "3x=12"),
    ("0.2x+1=3", "2x+10=30"),
    ("x/4-x/6=1", "3x-2x=12"),
    ("2(3x-1)=4(x+2)", "6x-2=4x+8"),
    ("x^2+1=0", "x^2=-1"),
    ("2x+3=7", "7=2x+3"),
    ("(2x-1)/3=x-2", "2x-1=3x-6"),
    ("5-(x-2)=4", "7-x=4"),
    ("x^2-6x=-9", "(x-3)^2=0"),
    ("x^3=x", "x=0 or x=1 or x=-1"),
]

VALID_MULTI = [
    ("2x+3y=6", "3y=6-2x"),
    ("2x+3y=6", "y=(6-2x)/3"),
    ("y-2=3(x-1)", "y=3x-1"),
    ("A=(1/2)b h", "h=2A/b"),
    ("x+y=10", "y=10-x"),
    ("a x+b=c", "a x=c-b"),
    ("y=2x+4", "2x=y-4"),
    ("x y=6", "y=6/x"),
    ("3x-2y=12", "2y=3x-12"),
    ("x^2+y^2=25", "y^2=25-x^2"),
]

VALID_INEQ = [
    ("3x-7>=2", "3x>=9"),
    ("3x>=9", "x>=3"),
    ("-2x>6", "x<-3"),
    ("-x<=4", "x>=-4"),
    ("x/(-3)<2", "x>-6"),
    ("2(x-1)<4", "2x-2<4"),
    ("5>x", "x<5"),
    ("x^2<=0", "x=0"),
    ("x^2-4<0", "x^2<4"),
    ("x+3>2x", "3>x"),
    ("2x+3y>6", "3y>6-2x"),
    ("-y>x", "y<-x"),
    ("x^2+1>0", "1>0"),
    ("4-3x<=10", "-3x<=6"),
    ("-3x<=6", "x>=-2"),
    ("x/2+1>3", "x+2>6"),
    ("0.5x<2", "x<4"),
    ("2x-5>3x+1", "-6>x"),
]

GAINS_OK = [  # squaring / clearing denominators / multiplying by an expression: legitimate, but adds solutions
    ("sqrt(x+3)=x-3", "x+3=(x-3)^2"),
    ("sqrt(2x+3)=x", "2x+3=x^2"),
    ("x=3", "x^2=9"),
    ("x/(x-2)=2/(x-2)", "x=2"),
    ("sqrt(x)=-2", "x=4"),
    ("1/(x-1)=x/(x-1)", "1=x"),
    ("sqrt(x)<2", "x<4"),
    ("x=2", "x(x-1)=2(x-1)"),
    ("sqrt(x+3)=x-3", "x=6 or x=1"),
    ("x^(1/4)=-2", "x=16"),
    ("(x^2-9)/(x-3)=6", "x+3=6"),
]


# ---- MISTAKES: must come back "error" ------------------------------------------------------------

INVALID_EXPR = [
    # sign errors
    ("-(x-3)", "-x-3"),
    ("5-(x+2)", "3-x+2"),
    ("4x-(2x-5)", "2x-5"),
    ("-(a+b)", "-a+b"),
    # distribution
    ("2(x+3)", "2x+3"),
    ("3(x-4)", "3x-4"),
    ("-2(x-1)", "-2x-2"),
    ("a(b+c)", "a b+c"),
    ("x(x+2)", "x^2+2"),
    # dropped term
    ("x^2+3x+2", "x^2+2"),
    ("(x+1)^2", "x^2+1"),
    ("(x-2)^2", "x^2-4"),
    ("(a+b)^2", "a^2+b^2"),
    ("(x+y)^2", "x^2+y^2"),
    # combine like terms
    ("2x+3x", "6x"),
    ("3x+2", "5x"),
    ("x^2+x^2", "x^4"),
    ("4x-x", "4"),
    ("2x+3y", "5x y"),
    # exponent rules
    ("x^2*x^3", "x^6"),
    ("(x^2)^3", "x^5"),
    ("x^6/x^2", "x^3"),
    ("(2x)^3", "2x^3"),
    ("x^(-2)", "-x^2"),
    ("2^3*2^4", "4^7"),
    ("(x y)^2", "x y^2"),
    # fractions
    ("1/2+1/3", "2/5"),
    ("1/x+1/y", "1/(x+y)"),
    ("(x+2)/2", "x+1"),
    ("(x+6)/x", "7"),
    ("2/3*3/4", "6/7"),
    ("a/b+c/d", "(a+c)/(b+d)"),
    ("x/(x+y)", "1/y"),
    # roots
    ("sqrt(x+9)", "sqrt(x)+3"),
    ("sqrt(x^2+16)", "x+4"),
    ("sqrt(12)", "3 sqrt(2)"),
    ("sqrt(a^2+b^2)", "a+b"),
    ("sqrt(9x)", "9 sqrt(x)"),
    # factoring
    ("x^2+5x+6", "(x+1)(x+6)"),
    ("x^2-9", "(x-3)^2"),
    ("x^2-2x-8", "(x-4)(x-2)"),
    ("2x^2+4x", "2x(x+4)"),
    ("x^2+6x+5", "(x+3)^2-5"),
    # arithmetic
    ("3+4*2", "14"),
    ("7*8", "54"),
    ("12/4+1", "5"),
    ("0.5x+0.25x", "0.7x"),
    ("2^5", "10"),
]

INVALID_EQ = [
    # sign error moving a term
    ("2x+3=7", "2x=7+3"),
    ("x-4=10", "x=6"),
    ("3x+5=2x", "x=5"),
    ("5x=3x+8", "8x=8"),
    ("7x-2=4x+10", "3x=8"),
    # one side only
    ("2x+3=7", "2x=7"),
    ("x/2=3", "x=3"),
    ("3x=12", "x=12"),
    ("2x+4=10", "x+4=5"),
    ("x/3+1=2", "x+1=6"),
    # distribution
    ("3(x-2)=12", "3x-2=12"),
    ("-(x+1)=4", "-x+1=4"),
    ("2(3x-1)=4(x+2)", "6x-1=4x+8"),
    # arithmetic
    ("2x=10", "x=4"),
    ("x+7=3", "x=4"),
    ("2x+3=7", "2x=10"),
    ("0.5x=2.5", "x=4"),
    # lost solutions (dividing by the variable, forgetting the negative root)
    ("x^2=3x", "x=3"),
    ("x^2=9", "x=3"),
    ("x(x-4)=0", "x-4=0"),
    ("x^2-5x+6=0", "x=2"),
    ("x^3=x", "x^2=1"),
    ("x^2=9", "x=sqrt(9)"),
    ("(x+3)^2=4", "x+3=2"),
    ("abs(x-1)=3", "x-1=3"),
    ("x^2-4=0", "(x^2-4)/(x-2)=0"),
    # wrong factoring / formula / completing the square
    ("x^2-5x+6=0", "(x-1)(x-6)=0"),
    ("x^2-5x+6=0", "(x+2)(x+3)=0"),
    ("x^2+2x-1=0", "x=1+-sqrt(2)"),
    ("x^2-3x-4=0", "x=4 or x=1"),
    ("x^2+6x+5=0", "(x+3)^2=5"),
    ("x^2+6x+5=0", "(x+6)^2=31"),
    ("x^2-2=0", "x=+-2"),
    # radicals, rational equations, exponents, absolute value
    ("sqrt(x)+1=x", "x+1=x^2"),
    ("(x+1)/(x-1)=2", "x+1=2x-1"),
    ("2^x=8", "x=4"),
    ("x^2*x^3=32", "x^6=32"),
    ("abs(x-1)=3", "x=4 or x=2"),
    ("sqrt(x)=3", "x=3"),
    ("1/x+1/2=1", "1+1=x+2"),
    # gaining solutions with no legitimate reason
    ("x^2+1=0", "x^2=1"),
    ("2x+3=2x+5", "4x=2"),
    ("2x+3=3x+3", "3x+3=3x+3"),  # one solution turned into "true for every x"
    ("x^2=0", "x=0 or x=-1"),  # an extra wrong answer in a list
    ("x=3", "x=+-3"),
    # false arithmetic statement
    ("2+3=5", "5=6"),
]

INVALID_MULTI = [
    ("2x+3y=6", "3y=6+2x"),
    ("y-2=3(x-1)", "y=3x-5"),
    ("A=(1/2)b h", "h=A/(2b)"),
    ("x+y=10", "y=10+x"),
    ("3x-2y=12", "2y=12-3x"),
    ("y=2x+4", "x=y/2+2"),
]

INVALID_INEQ = [
    ("-2x>6", "x>-3"),
    ("-x<=4", "x<=-4"),
    ("x/(-3)<2", "x<-6"),
    ("3x-7>=2", "3x>=-5"),
    ("3x-7>=2", "x>3"),
    ("x^2>4", "x>2"),
    ("1/x>2", "1>2x"),
    ("abs(x)<3", "x<3"),
    ("2(x-1)<4", "2x-1<4"),
    ("-y>x", "y>-x"),
    ("4-3x<=10", "-3x<=14"),
    ("-3x<=6", "x<=-2"),
    ("x^2<0", "x=0"),
]

# ---- must abstain ("unknown"): undecidable or out of scope, never "error" ------------------------

ABSTAIN = [
    ("sqrt(x^2)", "x"),  # true only for x >= 0
    ("abs(x)", "x"),
    ("sqrt(4x^2)", "2x"),
    ("x y=3x", "y=3"),  # several variables: dividing by x loses the x = 0 line
    ("x^2=-4", "x=+-2I"),  # complex solutions
    ("2x+3=7", "2x+3"),  # equation -> expression
    ("x+1", "x+1>0"),  # expression -> inequality
    ("x=3", "2(3)+1=7"),  # a numeric check of the answer, not a transformation
    ("2^x+3^x+x^5=7^x-x", "x=1"),  # x = 1 is a solution, but sympy cannot list all solutions
]


def _run(prev: str, nxt: str):
    return check_step(P(prev), P(nxt))


@pytest.mark.parametrize(("prev", "nxt"), VALID_EXPR + VALID_EQ + VALID_MULTI + VALID_INEQ)
def test_valid_step_is_ok(prev: str, nxt: str) -> None:
    res = _run(prev, nxt)
    assert res.status == OK, (res.status, res.relation, res.method, res.detail)
    assert res.relation == EQV, res


@pytest.mark.parametrize(("prev", "nxt"), GAINS_OK)
def test_extraneous_solutions_are_ok_with_warning(prev: str, nxt: str) -> None:
    res = _run(prev, nxt)
    assert res.status == OK, res
    assert res.relation == GAIN, res
    assert "check" in res.detail or "restriction" in res.detail, res.detail


@pytest.mark.parametrize(("prev", "nxt"), INVALID_EXPR + INVALID_EQ + INVALID_MULTI + INVALID_INEQ)
def test_mistake_is_error_with_witness(prev: str, nxt: str) -> None:
    res = _run(prev, nxt)
    assert res.status == ERR, (res.status, res.relation, res.method, res.detail)
    assert res.relation in (DIFF, GAIN, LOSE), res
    assert res.detail.endswith(".") and "\n" not in res.detail
    if prev != "2+3=5":
        assert res.witness, res


@pytest.mark.parametrize(("prev", "nxt"), ABSTAIN)
def test_undecidable_is_unknown(prev: str, nxt: str) -> None:
    res = _run(prev, nxt)
    assert res.status == UNK, res


# ---- specific relations, witnesses and wording ---------------------------------------------------

RELATIONS = [
    ("x^2=3x", "x=3", ERR, LOSE),
    ("x^2=9", "x=3", ERR, LOSE),
    ("3x-7>=2", "x>3", ERR, LOSE),
    ("x^2>4", "x>2", ERR, LOSE),
    ("-2x>6", "x>-3", ERR, DIFF),
    ("2x+3=7", "2x=10", ERR, DIFF),
    ("x^2+1=0", "x^2=1", ERR, GAIN),
    ("1/x>2", "1>2x", ERR, GAIN),
    ("sqrt(x+3)=x-3", "x+3=(x-3)^2", OK, GAIN),
    ("x/(x-2)=2/(x-2)", "x=2", OK, GAIN),
    ("2(x+1)=2x+2", "0=0", OK, EQV),
    ("2x+3=2x+5", "0=2", OK, EQV),
]


@pytest.mark.parametrize(("prev", "nxt", "status", "relation"), RELATIONS)
def test_relation(prev: str, nxt: str, status: str, relation: str) -> None:
    res = _run(prev, nxt)
    assert (res.status, res.relation) == (status, relation), res


WITNESSES = [
    # (prev, next, variable values the witness must contain, phrase the detail must contain)
    ("x^2=3x", "x=3", {"x": 0}, "x = 0 is a solution of the line above but not of this one"),
    ("2x+3=7", "2x=10", {"x": 2}, "x = 2 makes the line above true, but not this line"),
    ("2(x+3)", "2x+3", {"x": 0, "prev": 6, "next": 3}, "the line above equals 6 but this line equals 3"),
    ("-2x>6", "x>-3", {"x": -4}, "x = -4"),
    ("x^2+1=0", "x^2=1", {"x": -1}, "makes this line true, but not the line above"),
    ("3+4*2", "14", {"prev": 11, "next": 14}, "The line above equals 11, but this line equals 14"),
    ("x^2+2x-1=0", "x=1+-sqrt(2)", {"x": "-1 + sqrt(2)"}, "x = -1 + sqrt(2)"),
    ("2x+3y=6", "3y=6+2x", {}, "make the line above true, but not this line"),
]


@pytest.mark.parametrize(("prev", "nxt", "values", "phrase"), WITNESSES)
def test_witness_and_detail(prev: str, nxt: str, values: dict, phrase: str) -> None:
    res = _run(prev, nxt)
    assert res.status == ERR and res.witness is not None, res
    for k, v in values.items():
        assert res.witness[k] == v, res.witness
    assert phrase in res.detail, res.detail


def test_witness_is_verified_counterexample() -> None:
    # The witness must really satisfy the line above and fail this one.
    res = _run("x^2-5x+6=0", "x=2")
    assert res.status == ERR and res.witness == {"x": 3, "prev": True, "next": False}


def test_domain_note_for_cancelled_factor() -> None:
    res = check_step(P("x/x", evaluate=False), P("1"))
    assert res.status == OK and "x = 0" in res.detail and "undefined" in res.detail
    res = _run("(x^2-1)/(x-1)", "x+1")
    assert res.status == OK and "x = 1" in res.detail


def test_unevaluated_input_keeps_domain() -> None:
    res = check_step(P("x^2/x=0", evaluate=False), P("x=0"))
    assert (res.status, res.relation) == (OK, GAIN)
    res = check_step(P("2(x+3)", evaluate=False), P("2x+6", evaluate=False))
    assert res.status == OK


def test_rounding_is_accepted_but_not_wrong_rounding() -> None:
    assert _run("x=7/3", "x=2.33").status == OK
    assert "rounding" in _run("x=7/3", "x=2.33").detail
    assert _run("x=7/3", "x=2.4").status == ERR
    assert _run("1/3", "0.33").status == OK
    assert _run("1/3", "0.3").status == OK  # correct to one decimal place
    assert _run("1/3", "0.4").status == ERR


def test_rounded_answer_of_exponential_equation() -> None:
    # Decided in the worker with solveset, where rounding can be judged against the exact solution.
    assert _run("2^x=10", "x=3.32").status == OK
    res = _run("2^x=10", "x=3.5")
    assert res.status == ERR and "about 3.32" in res.detail and "log" not in res.detail


def test_rounded_coefficient_in_expression_abstains() -> None:
    assert _run("x/3", "0.33x").status == UNK
    assert _run("x/3+1", "0.33x-1").status == ERR  # far beyond rounding
    assert _run("0.5x+0.25x", "0.7x").status == ERR  # decimals already in the line above: no rounding excuse


def test_rounded_coefficients_with_two_variables_abstain() -> None:
    assert _run("2x+3y=6", "y=2-0.67x").status == UNK
    assert _run("0.5x+y=3", "y=3+0.5x").status == ERR  # no rounding was introduced: a plain sign error


def test_decimal_values_shown_as_decimals() -> None:
    res = _run("0.5x+0.25x", "0.7x")
    assert "0.75" in res.detail and "0.7" in res.detail


def test_float_trap() -> None:
    assert _run("0.1+0.2", "0.3").status == OK


def test_positive_only_identity_explains_itself() -> None:
    res = _run("sqrt(x^2)", "x")
    assert res.status == UNK and "positive" in res.detail and res.witness is not None


def test_expression_then_chain_equation() -> None:
    assert _run("2x+3", "2x+3=2x+3").status == OK
    assert _run("2(x+3)", "2(x+3)=2x+6").status == OK
    res = _run("2(x+3)", "2(x+3)=2x+3")
    assert res.status == ERR and "right side" in res.detail
    # An expression that becomes an equation to solve ("... = 0") is not a wrong chain step.
    assert _run("x^2-5x+6", "(x-2)(x-3)=0").status == UNK
    # Arithmetic chains have no variables, so a wrong value is an error.
    assert _run("3+4*2", "3+8=11").status == OK
    assert _run("3+4*2", "3+8=12").status == ERR


def test_unsupported_lines_are_unknown() -> None:
    res = check_step(P("x+1"), unsupported())
    assert (res.status, res.method) == (UNK, "unparsable")
    res = check_step(unsupported(), P("x+1"))
    assert (res.status, res.method) == (UNK, "unparsable")


def test_missing_sides_never_raise() -> None:
    from stepcheck.mathcore.types import ParsedStep

    broken = ParsedStep(raw="?", normalized="?", kind="eq", lhs=None, rhs=None)
    assert check_step(broken, P("x=1")).status == UNK
    assert check_step(P("x=1"), broken).status == UNK


def test_internal_error_is_unknown(monkeypatch: pytest.MonkeyPatch) -> None:
    import stepcheck.mathcore.equivalence as eqmod

    def boom(*_a: object, **_k: object) -> None:
        raise RuntimeError("boom")

    clear_cache()
    monkeypatch.setattr(eqmod, "_run_checked", boom)
    res = check_step(P("2x"), P("x+x"))
    assert (res.status, res.method) == (UNK, "internal_error")


def test_cache_returns_independent_copies() -> None:
    clear_cache()
    a = _run("x^2=3x", "x=3")
    a.witness["x"] = 99  # type: ignore[index]
    b = _run("x^2=3x", "x=3")
    assert b.witness == {"x": 0, "prev": True, "next": False}


def test_corpus_size() -> None:
    n = sum(map(len, (VALID_EXPR, VALID_EQ, VALID_MULTI, VALID_INEQ, GAINS_OK, INVALID_EXPR, INVALID_EQ,
                      INVALID_MULTI, INVALID_INEQ, ABSTAIN, RELATIONS, WITNESSES)))
    assert n >= 150
