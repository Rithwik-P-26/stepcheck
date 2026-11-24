"""Check evals/data/real/labels.jsonl with plain sympy (independent of stepcheck.mathcore).

For every row: the schema is complete, `line_kinds` (+ optional `steps_per_line`, for lines that hold
several `=`-chained steps) agrees with `steps`, the image exists, and the label agrees with
adjacent-step equivalence:
  * has_error false -> every adjacent pair is equivalent;
  * has_error true, first_error_index k -> pairs before k are equivalent and pair (k-1, k) is not.
Every row is checked, whatever its label_confidence. Exit code 1 and the offending ids on failure.

Run: uv run python -m evals.real.verify_labels [--labels PATH]
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import get_args

import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    rationalize,
    standard_transformations,
)

from stepcheck.schemas import ErrorType

REAL_DIR = Path(__file__).resolve().parents[1] / "data" / "real"
REQUIRED = {"id": str, "split": str, "category": str, "difficulty": int, "problem": str, "steps": list,
            "label": dict, "image": str, "line_kinds": list, "label_confidence": str, "labeler": str,
            "source_id": str}
ERROR_TYPES = set(get_args(ErrorType))
TRANSFORMS = standard_transformations + (implicit_multiplication_application, convert_xor, rationalize)  # 0.8 -> 4/5
PM = sp.Symbol("P_M")  # stands for the +/- sign; underscore keeps the parser from splitting it
REL_RE = re.compile(r"(<=|>=|!=|=|<|>)")


@dataclass
class Parsed:
    kind: str  # "expr" | "rel" | "set"
    expr: sp.Expr | None = None
    rel: str = ""
    lhs: sp.Expr | None = None
    rhs: sp.Expr | None = None
    var: sp.Symbol | None = None
    values: frozenset = frozenset()


def _braced(s: str, i: int) -> tuple[str, int]:
    """Content of the {...} group starting at s[i] == '{' and the index after it."""
    if i >= len(s) or s[i] != "{":
        # single-token argument, e.g. \frac12 or x^2
        return s[i], i + 1
    depth = 0
    for j in range(i, len(s)):
        depth += {"{": 1, "}": -1}.get(s[j], 0)
        if depth == 0:
            return s[i + 1:j], j + 1
    raise ValueError(f"unbalanced braces in {s!r}")


def latex_to_ascii(s: str) -> str:
    """Our LaTeX-ish step format -> a string sympy's parser accepts."""
    s = s.replace("\\left", "").replace("\\right", "").replace("\\,", " ").replace("\\!", "")
    for a, b in (("\\cdot", "*"), ("\\times", "*"), ("\\div", "/"), ("\\leq", "<="), ("\\geq", ">="),
                 ("\\le", "<="), ("\\ge", ">="), ("\\neq", "!="), ("≤", "<="), ("≥", ">="), ("−", "-"),
                 ("×", "*"), ("÷", "/"), ("\\pm", "+P_M*"), ("±", "+P_M*")):
        s = s.replace(a, b)
    out, i = [], 0
    while i < len(s):
        if s.startswith("\\frac", i) or s.startswith("\\dfrac", i):
            i += 5 if s.startswith("\\frac", i) else 6
            num, i = _braced(s, i)
            den, i = _braced(s, i)
            out.append(f"(({latex_to_ascii(num)})/({latex_to_ascii(den)}))")
        elif s.startswith("\\sqrt", i):
            i += 5
            if i < len(s) and s[i] == "[":
                j = s.index("]", i)
                n = s[i + 1:j]
                arg, i = _braced(s, j + 1)
                out.append(f"(({latex_to_ascii(arg)})**(1/({n})))")
            else:
                arg, i = _braced(s, i)
                out.append(f"sqrt({latex_to_ascii(arg)})")
        elif s[i] == "^":
            arg, i = _braced(s, i + 1)
            out.append(f"**({latex_to_ascii(arg)})")
        elif s[i] in "{}[]":
            out.append("(" if s[i] in "{[" else ")")  # LaTeX groups and square brackets both group
            i += 1
        else:
            out.append(s[i])
            i += 1
    return "".join(out).replace("+P_M*-", "-P_M*").replace("(+P_M*", "(P_M*").replace("=+P_M*", "=P_M*")


def _expr(ascii_text: str) -> sp.Expr:
    return parse_expr(ascii_text, transformations=TRANSFORMS, evaluate=True)


def parse_step(text: str) -> Parsed:
    """Parse one step: an expression, a relation, or a solution list (`x=2 \\text{ or } x=-3`, `x=\\pm 3`)."""
    t = text.strip()
    t = t[1:].strip() if t.startswith("=") else t  # continuation line of an expression chain: "= 2x+3"
    parts = [latex_to_ascii(p.strip()) for p in re.split(r"\\text\{\s*or\s*\}|\bor\b|;", t) if p.strip()]
    if len(parts) == 1 and "," in parts[0] and REL_RE.findall(parts[0]) == ["="]:
        lhs, rhs = parts[0].split("=")
        parts = [f"{lhs}={v}" for v in rhs.split(",")]
    if len(parts) > 1 or ("P_M" in parts[0] and REL_RE.findall(parts[0]) == ["="]):
        sides = []
        for part in parts:
            if REL_RE.findall(part) != ["="]:
                raise ValueError(f"solution list items must be equations: {text!r}")
            lhs, rhs = part.split("=")
            sides.append((_expr(lhs), _expr(rhs)))
        lhs_set = {lhs for lhs, _ in sides}
        if len(lhs_set) == 1 and isinstance(next(iter(lhs_set)), sp.Symbol):
            values: set = set()
            for _, r in sides:
                values |= {r.subs(PM, 1), r.subs(PM, -1)} if r.has(PM) else {r}
            return Parsed("set", var=next(iter(lhs_set)), values=frozenset(sp.nsimplify(sp.simplify(v)) for v in values))
        # e.g. "x-2=0 or x+3=0": a disjunction of one-variable equations, solve each
        sols: set = set()
        var = None
        for lhs, rhs in sides:
            eq = sp.Eq(lhs, rhs)
            syms = eq.free_symbols
            if len(syms) != 1 or (var is not None and syms != {var}):
                raise ValueError(f"solution list must use one variable: {text!r}")
            (var,) = syms
            sols |= set(sp.solveset(eq, var, sp.S.Reals))
        return Parsed("set", var=var, values=frozenset(sp.nsimplify(v) for v in sols))
    a = parts[0]
    rels = REL_RE.findall(a)
    if not rels:
        return Parsed("expr", expr=_expr(a))
    if len(rels) > 1:
        raise ValueError(f"chained relation {text!r}: split it into separate steps")
    lhs, _, rhs = REL_RE.split(a)
    return Parsed("rel", rel=rels[0], lhs=_expr(lhs), rhs=_expr(rhs))


def _numeric_equal(a: sp.Expr, b: sp.Expr, trials: int = 12) -> bool:
    syms = sorted((a.free_symbols | b.free_symbols), key=str)
    rng = random.Random(0)
    ok = 0
    for _ in range(trials * 3):
        point = {s: sp.Rational(rng.randint(-40, 40), rng.randint(1, 7)) for s in syms}
        try:
            va, vb = complex(a.subs(point).evalf()), complex(b.subs(point).evalf())
        except (TypeError, ZeroDivisionError, ValueError):
            continue
        if any(map(lambda z: z != z or abs(z) == float("inf"), (va, vb))):
            continue
        if abs(va - vb) > 1e-9 * max(1.0, abs(va), abs(vb)):
            return False
        ok += 1
        if ok >= trials:
            return True
    return ok > 0


def _solution_set(p: Parsed, var: sp.Symbol | None, allow_constant: bool = False) -> sp.Set:
    if p.kind == "set":
        return sp.FiniteSet(*p.values)
    ops = {"=": sp.Eq, "<": sp.Lt, ">": sp.Gt, "<=": sp.Le, ">=": sp.Ge, "!=": sp.Ne}
    rel = ops[p.rel](p.lhs, p.rhs)
    syms = rel.free_symbols if hasattr(rel, "free_symbols") else set()
    if rel in (sp.true, sp.false) or (allow_constant and not syms):
        return sp.S.Reals if bool(sp.simplify(rel)) else sp.S.EmptySet
    if var is None:
        if len(syms) != 1:
            raise ValueError(f"need exactly one variable, got {syms}")
        (var,) = syms
    return sp.solveset(rel, var, sp.S.Reals)


def equivalent(a: Parsed, b: Parsed) -> bool:
    """Adjacent-step equivalence: same value (expressions) or same real solution set (relations)."""
    if a.kind == "expr" and b.kind == "expr":
        diff = sp.simplify(a.expr - b.expr)
        return diff == 0 or _numeric_equal(a.expr, b.expr)
    if "expr" in (a.kind, b.kind):
        raise ValueError("expression next to an equation/inequality: label format error")
    syms = set()
    for p in (a, b):
        syms |= ({p.var} if p.kind == "set" else (p.lhs.free_symbols | p.rhs.free_symbols))
    syms.discard(None)
    if not syms:  # number sentences such as 2(4)-8=0: compare their truth values
        return _solution_set(a, None, allow_constant=True) == _solution_set(b, None, allow_constant=True)
    if len(syms) != 1:
        raise ValueError(f"relation steps must share exactly one variable, got {syms}")
    (var,) = syms
    return _solution_set(a, var) == _solution_set(b, var)


def check_row(row: dict, real_dir: Path) -> list[str]:
    """Problems with one labels.jsonl row (empty list = consistent)."""
    errs = []
    for key, typ in REQUIRED.items():
        if not isinstance(row.get(key), typ):
            errs.append(f"field {key!r} missing or not {typ.__name__}")
    if errs:
        return errs
    steps, label, kinds = row["steps"], row["label"], row["line_kinds"]
    if row["split"] != "real":
        errs.append("split must be 'real'")
    if row["problem"] != steps[0]:
        errs.append("problem must equal steps[0]")
    per_line = row.get("steps_per_line") or [1] * kinds.count("math")
    if set(kinds) - {"header", "math"} or len(per_line) != kinds.count("math") or sum(per_line) != len(steps):
        errs.append(f"line_kinds has {kinds.count('math')} math lines holding {sum(per_line)} steps "
                    f"(steps_per_line={per_line}) but steps has {len(steps)}")
    if len(row.get("header_lines", [])) != kinds.count("header"):
        errs.append("header_lines must list the text of every 'header' line")
    if row["label_confidence"] not in ("high", "medium", "low"):
        errs.append("label_confidence must be high|medium|low")
    missing = [] if (real_dir / row["image"]).is_file() else [f"image file not found: {row['image']}"]
    has_err, k, etype = label.get("has_error"), label.get("first_error_index"), label.get("error_type")
    if has_err and (not isinstance(k, int) or not 1 <= k < len(steps) or etype not in ERROR_TYPES):
        errs.append(f"bad error label {label}")
    if not has_err and (k is not None or etype is not None):
        errs.append(f"correct solution must have null index/type: {label}")
    if len(steps) < 2:
        errs.append("need at least 2 steps")
    if errs:
        return errs + missing
    errs = missing
    try:
        parsed = [parse_step(s) for s in steps]
    except Exception as exc:  # report, never crash on one row
        return errs + [f"parse failure: {exc}"]
    last = len(steps) if not has_err else k + 1
    for i in range(1, last):
        try:
            eq = equivalent(parsed[i - 1], parsed[i])
        except Exception as exc:
            errs.append(f"step {i - 1}->{i} undecidable: {exc}")
            continue
        expected = not (has_err and i == k)
        if eq != expected:
            errs.append(f"step {i - 1}->{i} ({steps[i - 1]!r} -> {steps[i]!r}) is "
                        f"{'equivalent' if eq else 'NOT equivalent'} but the label says "
                        f"{'it should be' if expected else 'it is the first error'}")
    return errs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--labels", default=str(REAL_DIR / "labels.jsonl"))
    ap.add_argument("--real-dir", default=str(REAL_DIR), help="directory the `image` paths are relative to")
    args = ap.parse_args(argv)
    path = Path(args.labels)
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    ids = [r.get("id") for r in rows]
    bad: dict[str, list[str]] = {}
    if len(set(ids)) != len(ids):
        bad["<file>"] = ["duplicate ids"]
    for row in rows:
        errs = check_row(row, Path(args.real_dir))
        if errs:
            bad[str(row.get("id"))] = errs
    for rid, errs in bad.items():
        for e in errs:
            sys.stderr.write(f"FAIL {rid}: {e}\n")
    n_err = sum(1 for r in rows if r.get("label", {}).get("has_error"))
    sys.stdout.write(f"{len(rows)} rows checked ({n_err} with a mistake, {len(rows) - n_err} correct): "
                     f"{'ALL CONSISTENT' if not bad else f'{len(bad)} row(s) FAILED'}\n")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
