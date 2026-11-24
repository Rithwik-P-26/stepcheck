"""Independent label checker for evals/data/cases.jsonl.

Uses plain sympy only and deliberately imports NOTHING from `stepcheck.mathcore`, so the eval set
is not graded by the code it evaluates. For every case it checks the schema and that the label is
true:

* correct case: every adjacent pair of steps is equivalent;
* case with a mistake at index k: pairs before k are equivalent, step k is NOT equivalent to step
  k-1, and every later step is equivalent to its own predecessor (the student kept working validly
  from the wrong line).

Equivalence: expressions -> simplify(a - b) == 0 (cross-checked numerically);
equations / solution lists -> same real solution set; inequalities -> same real solution set.

Run: uv run python -m evals.gen.validate evals/data/cases.jsonl   (exit code 1 if anything is invalid)
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from functools import lru_cache
from pathlib import Path

import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)
from sympy.solvers.inequalities import solve_univariate_inequality

X, Y = sp.symbols("x y")
_TRANSFORMS = standard_transformations + (implicit_multiplication_application, convert_xor)
_LOCALS = {"x": X, "y": Y, "sqrt": sp.sqrt}

ERROR_TYPES = {
    "sign_error", "distribution_error", "arithmetic_error", "dropped_term", "combine_like_terms",
    "exponent_rule", "fraction_error", "one_side_only", "factoring_error", "root_error",
    "inequality_direction", "other",
}
REQUIRED = {"id": str, "split": str, "category": str, "difficulty": int, "problem": str,
            "steps": list, "label": dict, "seed": int, "image": bool}


class LabelError(Exception):
    """A case whose label or format is wrong."""


# ---------------------------------------------------------------- LaTeX-ish -> sympy


def _group(s: str, i: int) -> tuple[str, int]:
    """Return the brace group starting at s[i] == '{' and the index after it."""
    if s[i] != "{":
        return s[i], i + 1
    depth = 0
    for j in range(i, len(s)):
        if s[j] == "{":
            depth += 1
        elif s[j] == "}":
            depth -= 1
            if depth == 0:
                return s[i + 1 : j], j + 1
    raise LabelError(f"unbalanced braces in {s!r}")


def latex_to_py(s: str) -> str:
    """Convert the LaTeX subset the generator emits into a sympy-parsable string."""
    s = s.replace("\\left(", "(").replace("\\right)", ")")
    out: list[str] = []
    i = 0
    while i < len(s):
        if s.startswith("\\frac", i):
            num, i = _group(s, i + 5)
            den, i = _group(s, i)
            out.append(f"(({latex_to_py(num)})/({latex_to_py(den)}))")
        elif s.startswith("\\sqrt", i):
            arg, i = _group(s, i + 5)
            out.append(f"sqrt({latex_to_py(arg)})")
        elif s.startswith("\\cdot", i) or s.startswith("\\times", i):
            out.append("*")
            i += 5 if s.startswith("\\cdot", i) else 6
        elif s.startswith("\\div", i):
            out.append("/")
            i += 4
        elif s[i] == "^":
            arg, i = _group(s, i + 1)
            out.append(f"**({latex_to_py(arg)})")
        elif s[i] == "\\":
            raise LabelError(f"unsupported LaTeX command in {s!r}")
        elif s[i] in "{}":
            out.append("(" if s[i] == "{" else ")")
            i += 1
        else:
            out.append(s[i])
            i += 1
    return "".join(out)


def to_expr(s: str) -> sp.Expr:
    if not s.strip():
        raise LabelError("empty side")
    return parse_expr(latex_to_py(s), local_dict=_LOCALS, transformations=_TRANSFORMS)


_REL_RE = re.compile(r"<=|>=|<|>|=")


def _expand_pm(part: str) -> list[str]:
    if "\\pm" not in part:
        return [part]
    return [part.replace("\\pm", "+", 1), part.replace("\\pm", "-", 1)]


@lru_cache(maxsize=None)
def parse_line(line: str) -> tuple:
    """('expr', e) | ('eqs', ((lhs, rhs), ...)) | ('ineq', rel, lhs, rhs)."""
    s = line.replace("\\left(", "(").replace("\\right)", ")")
    s = s.replace("\\leq", "<=").replace("\\geq", ">=").replace("\\le", "<=").replace("\\ge", ">=")
    parts = re.split(r"\\text\{\s*or\s*\}|\bor\b", s)
    rels = [_REL_RE.findall(p) for p in parts]
    if len(parts) == 1 and not rels[0]:
        return ("expr", to_expr(s))
    if all(r == ["="] for r in rels):
        eqs = []
        for p in parts:
            for q in _expand_pm(p):
                lhs, rhs = q.split("=")
                eqs.append((to_expr(lhs), to_expr(rhs)))
        return ("eqs", tuple(eqs))
    if len(parts) == 1 and len(rels[0]) == 1 and rels[0][0] in ("<", ">", "<=", ">="):
        lhs, rhs = _REL_RE.split(s)
        return ("ineq", rels[0][0], to_expr(lhs), to_expr(rhs))
    raise LabelError(f"cannot classify line {line!r}")


# ---------------------------------------------------------------- equivalence


def _numeric_equal(a: sp.Expr, b: sp.Expr, trials: int = 8) -> bool:
    syms = sorted(a.free_symbols | b.free_symbols, key=str)
    rnd = random.Random(7)
    ok = 0
    for _ in range(trials * 3):
        sub = {s: sp.Rational(rnd.randint(-97, 97), rnd.randint(1, 13)) for s in syms}
        try:
            va, vb = complex(a.subs(sub).evalf()), complex(b.subs(sub).evalf())
        except (TypeError, ZeroDivisionError, ValueError):
            continue
        if any(v != v or abs(v) == float("inf") for v in (va, vb)):
            continue
        if abs(va - vb) > 1e-8 * max(1.0, abs(va), abs(vb)):
            return False
        ok += 1
        if ok >= trials:
            return True
    return ok > 0


def expr_equal(a: sp.Expr, b: sp.Expr) -> bool:
    symbolic = sp.simplify(sp.cancel(a - b)) == 0
    numeric = _numeric_equal(a, b)
    if symbolic != numeric:
        raise LabelError(f"symbolic and numeric checks disagree on {a} vs {b}")
    return symbolic


def solution_set(parsed: tuple) -> sp.Set:
    if parsed[0] == "eqs":
        out: sp.Set = sp.EmptySet
        for lhs, rhs in parsed[1]:
            free = (lhs - rhs).free_symbols
            if free - {X}:
                raise LabelError("equation in a variable other than x")
            out = sp.Union(out, sp.solveset(sp.expand(lhs - rhs), X, sp.S.Reals))
        return out
    rel, lhs, rhs = parsed[1], parsed[2], parsed[3]
    ineq = {"<": sp.Lt, ">": sp.Gt, "<=": sp.Le, ">=": sp.Ge}[rel](lhs - rhs, 0)
    return solve_univariate_inequality(ineq, X, relational=False)


def sets_equal(s1: sp.Set, s2: sp.Set) -> bool:
    if isinstance(s1, sp.FiniteSet) and isinstance(s2, sp.FiniteSet):
        a = sorted(s1, key=lambda v: float(sp.N(v)))
        b = sorted(s2, key=lambda v: float(sp.N(v)))
        return len(a) == len(b) and all(sp.simplify(p - q) == 0 for p, q in zip(a, b))
    return bool(sp.simplify(s1.symmetric_difference(s2)) == sp.EmptySet)


def equivalent(prev: str, nxt: str) -> bool:
    """Are two adjacent student lines equivalent (same value / same real solution set)?"""
    p, n = parse_line(prev), parse_line(nxt)
    if p[0] == "expr" or n[0] == "expr":
        if p[0] != n[0]:
            raise LabelError(f"expression next to a relation: {prev!r} / {nxt!r}")
        return expr_equal(p[1], n[1])
    if (p[0] == "ineq") != (n[0] == "ineq"):
        return False
    return sets_equal(solution_set(p), solution_set(n))


# ---------------------------------------------------------------- case checks


def check_case(case: dict) -> None:
    """Raise LabelError describing the first problem with this case."""
    for key, typ in REQUIRED.items():
        if key not in case or not isinstance(case[key], typ) or (typ is int and isinstance(case[key], bool)):
            raise LabelError(f"field {key!r} missing or not {typ.__name__}")
    if case["split"] not in ("dev", "test"):
        raise LabelError("split must be dev or test")
    if case["difficulty"] not in (1, 2, 3):
        raise LabelError("difficulty must be 1..3")
    steps = case["steps"]
    if not (3 <= len(steps) <= 8) or not all(isinstance(s, str) and s for s in steps):
        raise LabelError(f"need 3..8 non-empty string steps, got {len(steps)}")
    if case["problem"] != steps[0]:
        raise LabelError("problem must equal steps[0]")
    if "$" in "".join(steps):
        raise LabelError("steps must not contain $")
    label = case["label"]
    has_err, idx, etype = label.get("has_error"), label.get("first_error_index"), label.get("error_type")
    if has_err is False:
        if idx is not None or etype is not None:
            raise LabelError("correct case must have null index and type")
    elif has_err is True:
        if not isinstance(idx, int) or not (1 <= idx < len(steps)):
            raise LabelError(f"first_error_index {idx} out of range")
        if etype not in ERROR_TYPES:
            raise LabelError(f"unknown error_type {etype!r}")
    else:
        raise LabelError("label.has_error must be a bool")
    for i in range(1, len(steps)):
        eq = equivalent(steps[i - 1], steps[i])
        should = not (has_err and i == idx)
        if eq != should:
            what = "equivalent" if eq else "NOT equivalent"
            raise LabelError(f"step {i} {steps[i]!r} is {what} to step {i - 1} {steps[i - 1]!r}")


def validate_cases(cases: list[dict]) -> list[tuple[str, str]]:
    """Return [(case id, problem)] for every invalid case, plus id/problem uniqueness problems."""
    bad: list[tuple[str, str]] = []
    seen_ids: set[str] = set()
    seen_problems: dict[str, str] = {}
    for case in cases:
        cid = str(case.get("id"))
        try:
            check_case(case)
        except LabelError as exc:
            bad.append((cid, str(exc)))
        except Exception as exc:  # noqa: BLE001 - any crash means the case is not verified
            bad.append((cid, f"checker crashed: {type(exc).__name__}: {exc}"))
        if cid in seen_ids:
            bad.append((cid, "duplicate id"))
        seen_ids.add(cid)
        prob = case.get("problem")
        if prob in seen_problems:
            bad.append((cid, f"duplicate problem (also {seen_problems[prob]})"))
        seen_problems[str(prob)] = cid
    return bad


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("path", nargs="?", default="evals/data/cases.jsonl")
    args = ap.parse_args(argv)
    cases = [json.loads(line) for line in Path(args.path).read_text().splitlines() if line.strip()]
    bad = validate_cases(cases)
    for cid, why in bad:
        sys.stderr.write(f"INVALID {cid}: {why}\n")
    n_err = sum(1 for c in cases if c.get("label", {}).get("has_error"))
    sys.stdout.write(
        f"validated {len(cases)} cases ({len(cases) - n_err} correct, {n_err} with one mistake): "
        f"{len(bad)} invalid\n"
    )
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
