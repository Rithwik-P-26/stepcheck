"""Decide whether a student's next line is a valid transformation of the previous line.

Strategy (cheap and exact first; an "error" is only ever reported with a verified counterexample):

* expression vs expression: both sides are evaluated at many sample points by a small exact-rational /
  50-digit mpmath evaluator (no sympy in the hot loop). Points where either side is undefined over the
  reals are skipped. For rational functions of one variable, agreement at deg+1 points is a proof.
* equation / inequality vs equation / inequality: compared as real solution sets.
  - one variable, rational sides: exact critical-point method (real roots of all numerators and
    denominators, then one test point per interval between them);
  - one variable, other sides (radicals, exponentials): sympy ``solveset`` in a worker process, with
    every set membership cross-checked by direct evaluation;
  - several variables: solution-transfer sampling (solve for one variable at random values of the
    others and test the points in the other line).
* hard wall-clock cap ``settings.step_check_timeout_s``: risky sympy work runs in a killable worker
  subprocess; anything undecided is status "unknown", never "error".
"""

from __future__ import annotations

import atexit
import contextvars
import dataclasses
import functools
import logging
import math
import os
import pickle
import random
import re
import select
import struct
import subprocess
import sys
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Optional, Union

import sympy as sp
from mpmath.ctx_mp import MPContext

from stepcheck.config import get_settings
from stepcheck.mathcore.types import EquivalenceResult, ParsedStep

log = logging.getLogger(__name__)

__all__ = ["check_step", "warm_up", "shutdown", "clear_cache"]

# ---- tunables -------------------------------------------------------------------------------------

_MAX_NODES_INPROC = 300  # larger inputs are checked in the worker process
_MAX_NODES_WORKER = 5000  # larger inputs are not checked at all
_MAX_DEG_INPROC = 12  # degree bound for exact root finding in-process
_MAX_DEG_WORKER = 150
_MAX_VAR_DEG_INPROC = 4  # degree in the solved-for variable (several-variable sampling)
_MAX_VAR_DEG_WORKER = 8
_MIN_VALID_POINTS = 8  # expression comparisons need this many points where both sides are defined
_CACHE_SIZE = 4096
_WORKER_STARTUP_TIMEOUT_S = 60.0
_WORKER_MAX_TASKS = 500  # recycle a worker after this many tasks (bounds sympy cache growth)
_SEED = 20261122

# ---- exact / high-precision evaluator ------------------------------------------------------------

_CTX = MPContext()  # private mpmath context: immune to other code changing mpmath.mp.dps
_CTX.dps = 50
_MPF = _CTX.mpf
_MPC = _CTX.mpc
_ZERO_TOL = _MPF("1e-30")  # relative gap at or below which two approximate values are equal
_DIFF_TOL = _MPF("1e-9")  # relative gap at or above which they differ; in between: inconclusive
_MERGE_TOL = _MPF("1e-20")  # critical points this close are the same point
_MIN_GAP = _MPF("1e-15")  # narrower intervals between critical points are not sampled
_MAX_EXACT_BITS = 20000

Num = Union[Fraction, Any]  # Fraction (exact) or _CTX.mpf (approximate, 50 digits)

_N_NUM, _N_SYM, _N_ADD, _N_MUL, _N_POW, _N_FN, _N_UNDEF = range(7)
_FUNCS = {sp.exp: "exp", sp.log: "log", sp.Abs: "abs", sp.sin: "sin", sp.cos: "cos", sp.tan: "tan"}
_REL_FLIP = {"<": ">", "<=": ">=", ">": "<", ">=": "<=", "=": "="}


class _Undefined(Exception):
    """Evaluation left the real domain (division by zero, even root of a negative, ...)."""


class _Unsupported(Exception):
    """Input contains something this engine cannot handle."""


class _Timeout(Exception):
    """The wall-clock budget ran out."""


class _NeedWorker(Exception):
    """In-process checking is not safe or not conclusive; retry in the worker process."""

    def __init__(self, provisional: EquivalenceResult | None = None) -> None:
        super().__init__("needs worker")
        self.provisional = provisional


def _to_mpf(v: Num) -> Any:
    if type(v) is Fraction:
        return _MPF(v.numerator) / v.denominator
    return v


def _real(v: Any) -> Any:
    if isinstance(v, _MPC) or not _CTX.isfinite(v):
        raise _Undefined
    return v


def _mpf_to_fraction(v: Any) -> Fraction:
    if type(v) is Fraction:
        return v
    sign, man, exp, _bc = v._mpf_  # man_exp drops the sign
    man = -int(man) if sign else int(man)
    return Fraction(man << exp) if exp >= 0 else Fraction(man, 1 << -exp)


def _compile(e: sp.Basic) -> tuple:
    """Turn a sympy tree into a light tuple tree for fast repeated evaluation."""
    if e.is_Symbol:
        return (_N_SYM, e.name)
    if e.is_Number:
        if e.is_Rational:
            return (_N_NUM, Fraction(int(e.p), int(e.q)))
        if e.is_Float:
            return (_N_NUM, Fraction(str(e)))
        return (_N_UNDEF,)  # oo, -oo, nan
    if e.is_NumberSymbol:
        return (_N_NUM, _CTX.make_mpf(e._as_mpf_val(_CTX.prec + 20)))
    if e.is_Atom:
        if e in (sp.S.ImaginaryUnit, sp.S.ComplexInfinity, sp.S.NaN, sp.S.Infinity, sp.S.NegativeInfinity):
            return (_N_UNDEF,)
        raise _Unsupported(type(e).__name__)
    if e.is_Add:
        return (_N_ADD, tuple(_compile(a) for a in e.args))
    if e.is_Mul:
        return (_N_MUL, tuple(_compile(a) for a in e.args))
    if e.is_Pow:
        return (_N_POW, _compile(e.base), _compile(e.exp))
    if isinstance(e, sp.UnevaluatedExpr):
        return _compile(e.args[0])
    name = _FUNCS.get(e.func)
    if name is not None and len(e.args) == 1:
        return (_N_FN, name, _compile(e.args[0]))
    raise _Unsupported(type(e).__name__)


def _ev(node: tuple, env: dict[str, Num]) -> Num:
    tag = node[0]
    if tag == _N_NUM:
        return node[1]
    if tag == _N_SYM:
        return env[node[1]]
    if tag == _N_ADD:
        exact, approx = Fraction(0), None
        for child in node[1]:
            v = _ev(child, env)
            if type(v) is Fraction:
                exact += v
            else:
                approx = v if approx is None else approx + v
        return exact if approx is None else _real(approx + _to_mpf(exact))
    if tag == _N_MUL:
        exact, approx = Fraction(1), None
        for child in node[1]:
            v = _ev(child, env)
            if type(v) is Fraction:
                exact *= v
            else:
                approx = v if approx is None else approx * v
        if approx is None or exact == 0:
            return exact
        return _real(approx * _to_mpf(exact))
    if tag == _N_POW:
        return _pow(_ev(node[1], env), _ev(node[2], env))
    if tag == _N_FN:
        return _fn(node[1], _ev(node[2], env))
    raise _Undefined


def _pow(b: Num, e: Num) -> Num:
    if type(e) is Fraction:
        p, q = e.numerator, e.denominator
        if q == 1:
            if b == 0:
                if p < 0:
                    raise _Undefined
                return Fraction(1) if p == 0 else Fraction(0)
            if type(b) is Fraction:
                bits = max(b.numerator.bit_length(), b.denominator.bit_length())
                if abs(p) <= 4096 and bits * abs(p) <= _MAX_EXACT_BITS:
                    return b**p
                b = _to_mpf(b)
            return _real(b**p)
        # Rational exponent p/q: real roots only. Odd roots of negatives are real (the school
        # convention: cube root of -8 is -2); even roots of negatives are undefined.
        if b < 0:
            if q % 2 == 0:
                raise _Undefined
            mag = _pow(-b, e)
            return -mag if p % 2 else mag
        if b == 0:
            if p > 0:
                return Fraction(0)
            raise _Undefined
        if type(b) is Fraction and q <= 64:
            rn, ok_n = sp.integer_nthroot(b.numerator, q)
            if ok_n:
                rd, ok_d = sp.integer_nthroot(b.denominator, q)
                if ok_d:
                    return _pow(Fraction(int(rn), int(rd)), Fraction(p))
        return _real(_CTX.root(_to_mpf(b), q) ** p)
    if b < 0:
        raise _Undefined
    if b == 0:
        if e > 0:
            return Fraction(0)
        raise _Undefined
    return _real(_CTX.power(_to_mpf(b), e))


def _fn(name: str, v: Num) -> Num:
    if name == "abs":
        return abs(v)
    if name == "exp":
        if type(v) is Fraction and v == 0:
            return Fraction(1)
        return _real(_CTX.exp(_to_mpf(v)))
    if name == "log":
        if v <= 0:
            raise _Undefined
        if type(v) is Fraction and v == 1:
            return Fraction(0)
        return _real(_CTX.log(_to_mpf(v)))
    if type(v) is Fraction and v == 0:
        return Fraction(1) if name == "cos" else Fraction(0)
    return _real(getattr(_CTX, name)(_to_mpf(v)))


def _try_ev(node: tuple, env: dict[str, Num]) -> Optional[Num]:
    try:
        return _ev(node, env)
    except (_Undefined, ZeroDivisionError, OverflowError, ValueError):
        return None


def _cmp(a: Num, b: Num) -> Optional[int]:
    """Sign of a - b, or None when approximate values are too close to call either way."""
    if type(a) is Fraction and type(b) is Fraction:
        return (a > b) - (a < b)
    am, bm = _to_mpf(a), _to_mpf(b)
    d = am - bm
    scale = max(_MPF(1), abs(am), abs(bm))
    if abs(d) <= _ZERO_TOL * scale:
        return 0
    if abs(d) >= _DIFF_TOL * scale:
        return 1 if d > 0 else -1
    return None


@dataclass(frozen=True)
class _Info:
    rational: bool  # only + * and integer powers of symbols and rational numbers
    branch: bool  # roots / fractional powers / abs of something variable (differs for negatives)
    has_sym: bool
    deg: tuple[int, int]  # (numerator, denominator) total-degree bounds, meaningful when rational


def _info(node: tuple) -> _Info:
    tag = node[0]
    if tag == _N_NUM:
        return _Info(type(node[1]) is Fraction, False, False, (0, 0))
    if tag == _N_SYM:
        return _Info(True, False, True, (1, 0))
    if tag == _N_UNDEF:
        return _Info(False, False, False, (0, 0))
    if tag in (_N_ADD, _N_MUL):
        parts = [_info(c) for c in node[1]]
        dd = sum(p.deg[1] for p in parts)
        if tag == _N_ADD:
            dn = max(p.deg[0] + dd - p.deg[1] for p in parts)
        else:
            dn = sum(p.deg[0] for p in parts)
        return _Info(
            all(p.rational for p in parts), any(p.branch for p in parts), any(p.has_sym for p in parts), (dn, dd)
        )
    if tag == _N_POW:
        b, ex = _info(node[1]), node[2]
        if ex[0] == _N_NUM and type(ex[1]) is Fraction:
            k = ex[1]
            if k.denominator == 1:
                k = int(k)
                deg = (k * b.deg[0], k * b.deg[1]) if k >= 0 else (-k * b.deg[1], -k * b.deg[0])
                return _Info(b.rational, b.branch, b.has_sym, deg)
            return _Info(False, b.branch or b.has_sym, b.has_sym, (0, 0))
        e = _info(ex)
        return _Info(False, b.branch or e.branch or (b.has_sym and e.has_sym), b.has_sym or e.has_sym, (0, 0))
    inner = _info(node[2])
    return _Info(False, inner.branch or (node[1] == "abs" and inner.has_sym), inner.has_sym, (0, 0))


# ---- prepared steps ------------------------------------------------------------------------------


def _normalize(e: sp.Basic) -> sp.Basic:
    """Plain (assumption-free) symbols and exact rationals for decimals; keeps unevaluated structure."""
    if e.is_Atom:
        if isinstance(e, sp.Symbol):
            return e if type(e) is sp.Symbol and not e.assumptions0 else sp.Symbol(e.name)
        if e.is_Float:
            return sp.Rational(str(e))
        return e
    args = tuple(_normalize(a) for a in e.args)
    if all(a is b for a, b in zip(args, e.args)):
        return e
    try:
        return e.func(*args, evaluate=False)
    except TypeError:
        return e.func(*args)


def _evaluated(e: sp.Basic) -> sp.Basic:
    """Re-evaluate an (possibly unevaluated) tree bottom-up so sympy algorithms see canonical forms."""
    if not e.args:
        return e
    args = [_evaluated(a) for a in e.args]
    try:
        return e.func(*args)
    except Exception:  # noqa: BLE001 - keep the original tree if sympy refuses to rebuild it
        return e


def _measure(e: sp.Basic) -> tuple[int, bool]:
    """(node count, risky): risky means a numeric power or integer too large to evaluate safely."""
    count, risky = 0, False
    for sub in sp.preorder_traversal(e):
        count += 1
        if count > _MAX_NODES_WORKER:
            return count, True
        if sub.is_Integer:
            if int(sub).bit_length() > 600:
                risky = True
        elif sub.is_Pow:
            ex = sub.exp
            if ex.is_Integer:
                if abs(int(ex)) > 64:
                    risky = True
            elif ex.is_number and not ex.is_Rational and not ex.is_NumberSymbol:
                risky = True  # e.g. an unevaluated 2**(2**100)
    return count, risky


@dataclass
class _Expr:
    expr: sp.Basic  # normalized, evaluation state preserved
    node: tuple
    info: _Info
    syms: frozenset[str]
    size: int
    risky: bool

    @functools.cached_property
    def ev(self) -> sp.Basic:
        return _evaluated(self.expr)


def _make_expr(e: Any) -> _Expr:
    if not isinstance(e, sp.Basic):
        e = sp.sympify(e)
    if not isinstance(e, sp.Expr):
        raise _Unsupported(type(e).__name__)
    size, risky = _measure(e)
    if size > _MAX_NODES_WORKER:
        raise _Unsupported("too large")
    e = _normalize(e)
    node = _compile(e)
    return _Expr(e, node, _info(node), frozenset(s.name for s in e.free_symbols), size, risky)


@dataclass
class _Atom:
    L: _Expr
    R: _Expr
    rel: str  # "=", "<", "<=", ">", ">="


def _const_atom(a: _Atom) -> Optional[tuple[str, _Expr]]:
    """(variable, constant side) when the atom reads 'x = c' or 'c = x' with c free of variables."""
    if a.rel != "=":
        return None
    if a.L.node[0] == _N_SYM and not a.R.syms:
        return a.L.node[1], a.R
    if a.R.node[0] == _N_SYM and not a.L.syms:
        return a.R.node[1], a.L
    return None


@dataclass
class _Cond:
    atoms: list[_Atom]  # the condition holds when ANY atom holds (solution lists are disjunctions)
    is_set: bool
    complex_elems: bool

    @functools.cached_property
    def syms(self) -> frozenset[str]:
        out: frozenset[str] = frozenset()
        for a in self.atoms:
            out |= a.L.syms | a.R.syms
        return out

    @functools.cached_property
    def rational(self) -> bool:
        return all(a.L.info.rational and a.R.info.rational for a in self.atoms)

    @functools.cached_property
    def exactable(self) -> bool:
        """Every atom is rational, or 'variable = constant' (constant may be irrational, e.g. 1 + sqrt(2))."""
        return all((a.L.info.rational and a.R.info.rational) or _const_atom(a) is not None for a in self.atoms)

    @functools.cached_property
    def branch(self) -> bool:
        return any(a.L.info.branch or a.R.info.branch for a in self.atoms)

    @functools.cached_property
    def has_ineq(self) -> bool:
        return any(a.rel != "=" for a in self.atoms)

    @functools.cached_property
    def degree(self) -> int:
        return max((sum(a.L.info.deg) + sum(a.R.info.deg) for a in self.atoms), default=0)


@dataclass
class _Prep:
    kind: str  # "expr" | "cond"
    expr: Optional[_Expr]
    cond: Optional[_Cond]
    size: int
    risky: bool
    decimals: Optional[int]  # fewest decimal places among decimal literals in the text


_DECIMAL_RE = re.compile(r"\d\.(\d+)")


def _decimals(step: ParsedStep) -> Optional[int]:
    """Fewest decimal places written in the step (the parser turns decimals into exact rationals)."""
    text = f"{step.raw or ''} {step.normalized or ''}"
    places = [len(m.group(1)) for m in _DECIMAL_RE.finditer(text)]
    return min(places) if places else None


def _prepare(step: ParsedStep) -> _Prep:
    dec = _decimals(step)
    if step.kind == "expr":
        if step.lhs is None:
            raise _Unsupported("missing expression")
        e = _make_expr(step.lhs)
        return _Prep("expr", e, None, e.size, e.risky, dec)
    if step.kind not in ("eq", "ineq") or step.lhs is None or step.rhs is None:
        raise _Unsupported("missing side")
    rel = step.rel or "="
    if rel not in _REL_FLIP:
        raise _Unsupported(f"relation {rel!r}")
    if isinstance(step.rhs, sp.Set):
        if rel != "=" or not isinstance(step.rhs, (sp.FiniteSet, type(sp.S.EmptySet))):
            raise _Unsupported("solution set")
        lhs = _make_expr(step.lhs)
        elems = list(step.rhs.args) if isinstance(step.rhs, sp.FiniteSet) else []
        atoms = [_Atom(lhs, _make_expr(el), "=") for el in elems]
        cplx = any(el.has(sp.I) for el in elems)
        cond = _Cond(atoms, True, cplx)
    else:
        cond = _Cond([_Atom(_make_expr(step.lhs), _make_expr(step.rhs), rel)], False, False)
    size = sum(a.L.size + a.R.size for a in cond.atoms) or 1
    risky = any(a.L.risky or a.R.risky for a in cond.atoms)
    return _Prep("cond", None, cond, size, risky, dec)


# ---- results -------------------------------------------------------------------------------------


def _result(
    status: str,
    relation: Optional[str],
    method: str,
    detail: str,
    confidence: float = 1.0,
    witness: Optional[dict[str, Any]] = None,
) -> EquivalenceResult:
    return EquivalenceResult(status, relation, method, detail, confidence, witness)  # type: ignore[arg-type]


def _unknown(method: str, detail: str, confidence: float = 0.0, **kw: Any) -> EquivalenceResult:
    return _result("unknown", kw.pop("relation", None), method, detail, confidence, kw.pop("witness", None))


def _timeout_result() -> EquivalenceResult:
    return _unknown("timeout", "This step took too long to check, so it was skipped.")


_DECIMAL_MODE: contextvars.ContextVar[bool] = contextvars.ContextVar("stepcheck_equiv_decimal", default=False)


def _fmt_num(v: Num) -> str:
    """Plain-text number for a student: 7, 7/3, 0.25 (when the work uses decimals), 1.41421."""
    if type(v) is Fraction:
        if v.denominator == 1:
            return str(v.numerator)
        if _DECIMAL_MODE.get():
            d = v.denominator
            twos = fives = 0
            while d % 2 == 0:
                d //= 2
                twos += 1
            while d % 5 == 0:
                d //= 5
                fives += 1
            if d == 1:
                places = max(twos, fives)
                text = f"{v.numerator * 10**places // v.denominator:d}"
                sign = "-" if text.startswith("-") else ""
                digits = text.lstrip("-").rjust(places + 1, "0")
                return f"{sign}{digits[:-places]}.{digits[-places:]}"
        return f"{v.numerator}/{v.denominator}"
    return _CTX.nstr(v, 6)


def _wit_num(v: Num, label: Optional[str] = None) -> Any:
    if type(v) is Fraction:
        return int(v) if v.denominator == 1 else f"{v.numerator}/{v.denominator}"
    return label if label else _CTX.nstr(v, 10)


@dataclass
class _TP:
    """A test point: variable values plus how to show each value to a student."""

    env: dict[str, Num]
    labels: dict[str, str]
    crit: bool = False

    def label(self, name: str) -> str:
        return self.labels.get(name) or _fmt_num(self.env[name])

    def assign(self) -> str:
        return " and ".join(f"{n} = {self.label(n)}" for n in sorted(self.env))

    def witness(self, **extra: Any) -> dict[str, Any]:
        out: dict[str, Any] = {n: _wit_num(v, self.labels.get(n)) for n, v in sorted(self.env.items())}
        out.update(extra)
        return out

    def nice_key(self) -> tuple:
        vals = list(self.env.values())
        approx = any(type(v) is not Fraction for v in vals)
        den = max((v.denominator for v in vals if type(v) is Fraction), default=1)
        mag = sum(abs(_mpf_to_fraction(v)) for v in vals)
        return (approx, den, mag)


def _makes(tp: _TP) -> str:
    return "makes" if len(tp.env) == 1 else "make"


@dataclass
class _Run:
    in_worker: bool
    deadline: Optional[float]
    round_tol: Optional[Fraction]  # rounding tolerance when the next line has decimals
    new_decimals: bool = False  # the next line has decimals and the line above has none

    def check(self) -> None:
        if self.deadline is not None and time.monotonic() > self.deadline:
            raise _Timeout


# ---- sample points -------------------------------------------------------------------------------

_F = Fraction
_BASE_1D = [2, -1, 3, -2, _F(1, 2), 4, -3, 5, _F(-1, 2), _F(1, 3), _F(7, 2), _F(-5, 3), 6, 10, -7, _F(3, 4), 1, 0,
            -4, 8, _F(-2, 3), _F(5, 4), 12, -10, 7, _F(-7, 4), _F(9, 5), -6]
_POINTS_LOCK = threading.Lock()
_POINTS_CACHE: dict[tuple[int, int], list[tuple[Fraction, ...]]] = {}


def _rand_rational(rng: random.Random, small: bool) -> Fraction:
    if small:
        q = rng.randint(7, 37)
        return Fraction(rng.randint(-2 * q, 2 * q), q)
    return Fraction(rng.randint(-400, 400), rng.randint(1, 13))


def _points(k: int, n: int = 48) -> list[tuple[Fraction, ...]]:
    """Deterministic sample points in k variables (small integers first, then random rationals)."""
    if k == 0:
        return [()]
    key = (k, n)
    with _POINTS_LOCK:
        cached = _POINTS_CACHE.get(key)
        if cached is not None:
            return cached
        rng = random.Random(_SEED + 7919 * k)
        out: list[tuple[Fraction, ...]] = []
        seen: set[tuple[Fraction, ...]] = set()
        if k == 1:
            for v in _BASE_1D:
                out.append((Fraction(v),))
            seen.update(out)
            while len(out) < n:
                p = (_rand_rational(rng, len(out) % 2 == 1),)
                if p not in seen:
                    seen.add(p)
                    out.append(p)
        else:
            small = [_F(2), _F(3), _F(-1), _F(5), _F(1, 2), _F(-2), _F(4), _F(1, 3), _F(7), _F(-3)]
            for i in range(10):
                p = tuple(small[(i + 3 * j) % len(small)] for j in range(k))
                if len(set(p)) == k and p not in seen:
                    seen.add(p)
                    out.append(p)
            while len(out) < n:
                positive = len(out) % 3 == 0
                p = tuple(
                    abs(v) + 1 if positive and v <= 0 else v
                    for v in (_rand_rational(rng, rng.random() < 0.5) for _ in range(k))
                )
                if len(set(p)) == k and p not in seen:
                    seen.add(p)
                    out.append(p)
        out = out[:n]
        _POINTS_CACHE[key] = out
        return out


def _simplest_between(a: Optional[Fraction], b: Optional[Fraction]) -> Fraction:
    """Simplest rational strictly between a and b (None = unbounded): integers nearest 0 first."""
    lo_int = math.floor(a) + 1 if a is not None else None
    hi_int = math.ceil(b) - 1 if b is not None else None
    if lo_int is None or hi_int is None or lo_int <= hi_int:
        if (lo_int is None or lo_int <= 0) and (hi_int is None or hi_int >= 0):
            return Fraction(0)
        return Fraction(lo_int if lo_int is not None and lo_int > 0 else hi_int)  # type: ignore[arg-type]
    assert a is not None and b is not None
    for q in range(2, 5001):
        p = math.floor(a * q) + 1
        if Fraction(p, q) < b:
            return Fraction(p, q)
    return (a + b) / 2


# ---- expression vs expression --------------------------------------------------------------------


def _real_poles(e: _Expr, x: str) -> list[Fraction | Any]:
    """Real points where a one-variable rational expression is undefined (roots of denominators)."""
    out: list[Any] = []
    for d in _denominators(e.expr):
        num, _ = sp.fraction(sp.together(_evaluated(d)))
        out.extend(pt.env[x] for pt in _poly_real_roots(sp.Poly(num, sp.Symbol(x)), x))
    return out


def _same_points(a: list[Any], b: list[Any]) -> bool:
    def contained(xs: list[Any], ys: list[Any]) -> bool:
        return all(any(_cmp(u, v) == 0 for v in ys) for u in xs)

    return contained(a, b) and contained(b, a)


def _domain_note(e1: _Expr, e2: _Expr, names: tuple[str, ...], mismatch: int) -> str:
    """Clause describing where the two lines are undefined, or "" when the domains agree."""
    if len(names) == 1 and e1.info.rational and e2.info.rational:
        x = names[0]
        p1, p2 = _real_poles(e1, x), _real_poles(e2, x)
        if _same_points(p1, p2):
            return ""
        only1 = [p for p in p1 if not any(_cmp(p, q) == 0 for q in p2)]
        only2 = [p for p in p2 if not any(_cmp(p, q) == 0 for q in p1)]
        if only1 and not only2:
            pts = " or ".join(f"{x} = {_fmt_num(p)}" for p in only1[:2])
            return f" except at {pts}, where the line above is undefined"
        if only2 and not only1:
            pts = " or ".join(f"{x} = {_fmt_num(p)}" for p in only2[:2])
            return f" except at {pts}, where this line is undefined"
        return ", wherever both are defined"
    return ", wherever both are defined" if mismatch else ""


def _rounding_sized(a: Num, b: Num, run: _Run) -> bool:
    """Is the gap between a and b small enough (relative) to come from rounding a coefficient?"""
    assert run.round_tol is not None
    rel = min(_MPF("0.05"), _to_mpf(run.round_tol) * 10)  # 2 decimals -> 5%, 3 decimals -> 0.5%
    am, bm = _to_mpf(a), _to_mpf(b)
    return abs(am - bm) <= rel * max(abs(am), abs(bm))


def _truncates(v: Num, w: Num, run: _Run) -> bool:
    """Is the decimal w the value v cut off (not rounded) after w's decimals, like 2/3 -> 0.666?"""
    if run.round_tol is None or type(w) is not Fraction:
        return False
    scale = int(1 / (2 * run.round_tol))  # round_tol = 5 / 10^(places+1)
    t = v if type(v) is Fraction else _mpf_to_fraction(v)
    return Fraction(int(t * scale), scale) == w


_ROUNDED = "This line may be a rounded (or cut-off) version of the line above, which StepCheck cannot check."


def _compare_exprs(e1: _Expr, e2: _Expr, run: _Run, this: str = "this line") -> EquivalenceResult:
    names = tuple(sorted(e1.syms | e2.syms))
    if not names:
        v1, v2 = _try_ev(e1.node, {}), _try_ev(e2.node, {})
        if v1 is None or v2 is None:
            return _unknown("arithmetic", "One of these lines is undefined (for example a division by zero).")
        s = _cmp(v1, v2)
        if s == 0:
            same = f"equal {_fmt_num(v1)}" if type(v1) is Fraction else f"have the same value (about {_fmt_num(v1)})"
            return _result("ok", "equivalent", "arithmetic", f"Both lines {same}.")
        if s is None:
            return _unknown("arithmetic", "These values are too close to tell apart reliably.")
        if run.round_tol is not None and abs(_to_mpf(v1) - _to_mpf(v2)) <= _to_mpf(run.round_tol):
            return _result("ok", "equivalent", "arithmetic", "This matches the line above after rounding.", 0.8)
        if _truncates(v1, v2, run):  # 2/3 -> 0.666
            return _unknown("arithmetic", _ROUNDED, 0.3, relation="different")
        return _result(
            "error", "different", "arithmetic",
            f"The line above equals {_fmt_num(v1)}, but {this} equals {_fmt_num(v2)}.",
            1.0, {"prev": _wit_num(v1), "next": _wit_num(v2)},
        )

    rational = e1.info.rational and e2.info.rational
    branch = e1.info.branch or e2.info.branch
    need = 48
    proof_deg = None
    if rational and len(names) == 1:
        (n1, d1), (n2, d2) = e1.info.deg, e2.info.deg
        proof_deg = max(n1 + d2, n2 + d1)
        need = max(need, min(proof_deg + 8, 200 if run.in_worker else 80))
    agree = pos_agree = incon = mismatch = 0
    diffs: list[tuple[_TP, Num, Num]] = []
    for vals in _points(len(names), need):
        run.check()
        env = dict(zip(names, vals))
        v1, v2 = _try_ev(e1.node, env), _try_ev(e2.node, env)
        if v1 is None or v2 is None:
            mismatch += (v1 is None) != (v2 is None)
            continue
        s = _cmp(v1, v2)
        if s is None:
            incon += 1
        elif s == 0:
            agree += 1
            pos_agree += all(v > 0 for v in vals)
        else:
            diffs.append((_TP(env, {}), v1, v2))

    if diffs:
        if branch and pos_agree >= 6 and all(any(v < 0 for v in tp.env.values()) for tp, _, _ in diffs):
            tp, v1, v2 = min(diffs, key=lambda d: d[0].nice_key())
            who = " and ".join(names)
            verb = "is" if len(names) == 1 else "are"
            return _unknown(
                "numeric_sampling",
                f"These agree when {who} {verb} positive, but not for every value (for example {tp.assign()}), "
                "so this depends on which values are allowed.",
                0.5, witness=tp.witness(prev=_wit_num(v1), next=_wit_num(v2)),
            )
        tp, v1, v2 = min(diffs, key=lambda d: d[0].nice_key())
        if run.new_decimals and run.round_tol is not None and all(_rounding_sized(a, b, run) for _, a, b in diffs):
            # e.g. x/3 written as 0.33x: a small relative gap everywhere looks like a rounded coefficient.
            return _unknown(
                "numeric_sampling", "This line may be a rounded version of the line above, which StepCheck cannot check.",
                0.3, relation="different", witness=tp.witness(prev=_wit_num(v1), next=_wit_num(v2)),
            )
        exact = type(v1) is Fraction and type(v2) is Fraction
        return _result(
            "error", "different", "numeric_sampling",
            f"When {tp.assign()}, the line above equals {_fmt_num(v1)} but {this} equals {_fmt_num(v2)}.",
            1.0 if exact else 0.99, tp.witness(prev=_wit_num(v1), next=_wit_num(v2)),
        )
    if agree < _MIN_VALID_POINTS:
        if not run.in_worker:
            raise _NeedWorker()
        return _symbolic_exprs(e1, e2)
    note = _domain_note(e1, e2, names, mismatch)
    if proof_deg is not None and agree >= proof_deg + 1:
        return _result("ok", "equivalent", "numeric_sampling", f"Both lines are equal for every value of {names[0]}{note}.")
    who = " and ".join(names)
    conf = 0.999 if rational else (0.98 if not incon else 0.9)
    return _result(
        "ok", "equivalent", "numeric_sampling",
        f"Both lines give the same value for every {who} we tested{note}.", conf,
    )


def _symbolic_exprs(e1: _Expr, e2: _Expr) -> EquivalenceResult:
    """Worker-only fallback when too few sample points were usable."""
    diff = sp.simplify(e1.ev - e2.ev)
    if diff == 0:
        return _result("ok", "equivalent", "symbolic", "Both lines simplify to the same expression.", 0.95)
    return _unknown("numeric_sampling", "These lines could not be tested at enough values to be sure.")


# ---- conditions: shared helpers ------------------------------------------------------------------


def _atom_holds(atom: _Atom, env: dict[str, Num]) -> Optional[bool]:
    v1 = _try_ev(atom.L.node, env)
    if v1 is None:
        return False
    v2 = _try_ev(atom.R.node, env)
    if v2 is None:
        return False
    s = _cmp(v1, v2)
    if s is None:
        return None
    rel = atom.rel
    if rel == "=":
        return s == 0
    if rel == "<":
        return s < 0
    if rel == "<=":
        return s <= 0
    if rel == ">":
        return s > 0
    return s >= 0


def _holds(cond: _Cond, env: dict[str, Num]) -> Optional[bool]:
    unsure = False
    for atom in cond.atoms:
        h = _atom_holds(atom, env)
        if h:
            return True
        unsure |= h is None
    return None if unsure else False


def _undefined_at(cond: _Cond, env: dict[str, Num]) -> bool:
    return any(_try_ev(a.L.node, env) is None or _try_ev(a.R.node, env) is None for a in cond.atoms)


def _denominators(e: sp.Basic) -> list[sp.Basic]:
    return [
        sub.base
        for sub in sp.preorder_traversal(e)
        if sub.is_Pow and sub.exp.is_number and sub.exp.is_negative and sub.base.free_symbols
    ]


def _numerator(atom: _Atom) -> sp.Basic:
    num, _ = sp.fraction(sp.together(atom.L.ev - atom.R.ev))
    return num


def _divides(c1: _Cond, c2: _Cond, names: tuple[str, ...]) -> bool:
    """True when every root of the line above's equations is also a root of this line's (polynomially)."""
    if c1.has_ineq or c2.has_ineq:
        return False
    gens = [sp.Symbol(n) for n in names]
    try:
        p1 = sp.Poly(sp.Mul(*[_numerator(a) for a in c1.atoms]), *gens)
        p2 = sp.Poly(sp.Mul(*[_numerator(a) for a in c2.atoms]), *gens)
        if p1.is_ground or p2.is_zero:  # p2 == 0 would mean "multiplied both sides by 0": not a real reason
            return False
        return p2.rem(sp.sqf_part(p1)).is_zero
    except Exception:  # noqa: BLE001 - not polynomial: no algebraic explanation
        return False


def _rounding_explains(
    c2: _Cond, x: str, lost: list[_TP], gained: list[_TP], crit1: list[Num], crit2: list[Num], run: _Run
) -> bool:
    """Every disagreement is where a decimal written in this line would put it: an answer cut off
    after its decimals (x = 2/3 -> x = 0.666), or a newly rounded coefficient (x/3 = 1 -> 0.33x = 1)."""
    if not (lost or gained) or not crit1 or not crit2:
        return False
    if all(_const_atom(a) is not None for a in c2.atoms):
        return all(any(_truncates(tp.env[x], w, run) for w in crit2) for tp in lost) and all(
            any(_truncates(v, tp.env[x], run) for v in crit1) for tp in gained)
    if not run.new_decimals:
        return False

    def near(tp: _TP, crits: list[Num]) -> bool:
        return any(_rounding_sized(tp.env[x], c, run) for c in crits)

    return all(near(tp, crit1) and near(tp, crit2) for tp in lost + gained)


def _verdict(
    c1: _Cond,
    c2: _Cond,
    names: tuple[str, ...],
    lost: list[_TP],
    gained: list[_TP],
    incon: int,
    run: _Run,
    method: str,
    confidence: float,
    *,
    multi: bool,
    any1: bool,
    identity1: bool,
    crit1: Optional[list[Num]] = None,
    crit2: Optional[list[Num]] = None,
) -> EquivalenceResult:
    """Turn lost / gained test points into a result (shared by all condition comparisons)."""
    if not lost and not gained:
        if incon:
            return _unknown(method, "Some values could not be checked precisely enough to be sure.", 0.3)
        if multi:
            detail = "Every solution we tested of one line is also a solution of the other."
        elif not any1:
            detail = "Neither line has a real solution, so they agree."
        elif identity1:
            detail = f"Both lines are true for every value of {names[0]}."
        else:
            detail = "This line has exactly the same solutions as the line above."
        return _result("ok", "equivalent", method, detail, confidence)

    if run.round_tol is not None and crit1 is not None and crit2 is not None:
        tol = _to_mpf(run.round_tol) * (1 + _MPF("1e-9"))

        def near(tp: _TP, crits: list[Num]) -> bool:
            v = _to_mpf(tp.env[names[0]])
            return any(abs(v - _to_mpf(c)) <= tol for c in crits)

        if all(near(tp, crit1) and near(tp, crit2) for tp in lost + gained):
            return _result("ok", "equivalent", method, "This matches the line above after rounding.", 0.8)
        if _rounding_explains(c2, names[0], lost, gained, crit1, crit2, run):
            return _unknown(method, _ROUNDED, 0.3, relation="different")

    if lost:
        tp = min(lost, key=_TP.nice_key)
        wit = tp.witness(prev=True, next=False)
        if gained:
            return _result(
                "error", "different", method, f"{tp.assign()} {_makes(tp)} the line above true, but not this line.",
                confidence, wit,
            )
        if multi and not (c1.has_ineq or c2.has_ineq):
            return _unknown(
                method,
                f"This step loses solutions of the line above (for example {tp.assign()}), "
                "which is only fine if those values are not allowed.",
                0.5, relation="loses_solutions", witness=wit,
            )
        detail = (
            f"{tp.assign()} satisfies the line above but not this line."
            if c1.has_ineq
            else f"{tp.assign()} is a solution of the line above but not of this one."
        )
        return _result("error", "loses_solutions", method, detail, confidence, wit)

    if not c2.syms and c1.syms:
        return _unknown(
            method, "This line has no variables, so it was not compared with the line above (is it a check?).", 0.3
        )
    divides: list[bool] = []

    def explanation(tp: _TP) -> Optional[str]:
        """Why a legitimate (non-reversible) operation could add this point, or None."""
        if _undefined_at(c1, tp.env):
            return "domain"  # cleared a denominator, cancelled a factor, or squared away a root
        if c1.has_ineq:
            return None
        if not c2.is_set or c1.branch:  # an answer list only inherits extraneous roots from radicals / abs
            for atom in c1.atoms:
                lv, rv = _try_ev(atom.L.node, tp.env), _try_ev(atom.R.node, tp.env)
                if lv is not None and rv is not None and _cmp(abs(lv), abs(rv)) == 0:
                    return "square"  # |L| = |R|: appears when both sides are squared (even power)
        if c2.is_set:
            return None  # an extra answer in a list is not "multiplying both sides by an expression"
        if not divides:
            divides.append(_divides(c1, c2, names))
        return "multiply" if divides[0] else None  # multiplied both sides by an expression

    reasons = [(tp, explanation(tp)) for tp in gained]
    unexplained = [tp for tp, why in reasons if why is None]
    if unexplained:
        tp = min(unexplained, key=_TP.nice_key)
        return _result(
            "error", "gains_solutions", method, f"{tp.assign()} {_makes(tp)} this line true, but not the line above.",
            confidence, tp.witness(prev=False, next=True),
        )
    tp, why = min(reasons, key=lambda r: r[0].nice_key())
    if why == "domain" and c1.has_ineq:
        detail = (f"This step allows {tp.assign()}, where the line above is undefined, "
                  "so remember that restriction from the line above.")
    elif why == "domain":
        detail = (f"This step adds {tp.assign()} as a possible solution, but the line above is undefined there, "
                  "so check your answers in the original equation.")
    else:
        detail = (f"This step can add solutions that do not work in the line above (here {tp.assign()}), "
                  "so check your answers in the original equation.")
    return _result("ok", "gains_solutions", method, detail, confidence, tp.witness(prev=False, next=True))


# ---- conditions: one variable, exact -------------------------------------------------------------


def _quadratic_roots(a: Fraction, b: Fraction, c: Fraction, x: str) -> list[_TP]:
    disc = b * b - 4 * a * c
    if disc < 0:
        return []
    if disc == 0:
        r = -b / (2 * a)
        return [_TP({x: r}, {}, True)]
    rn, ok_n = sp.integer_nthroot(disc.numerator, 2)
    rd, ok_d = sp.integer_nthroot(disc.denominator, 2)
    if ok_n and ok_d:
        s = Fraction(int(rn), int(rd))
        return [_TP({x: (-b - s) / (2 * a)}, {}, True), _TP({x: (-b + s) / (2 * a)}, {}, True)]
    sq = _CTX.sqrt(_to_mpf(disc))
    A, B, D = sp.Rational(a.numerator, a.denominator), sp.Rational(b.numerator, b.denominator), sp.Rational(
        disc.numerator, disc.denominator
    )
    out = []
    for sign in (-1, 1):
        val = (_to_mpf(-b) + sign * sq) / _to_mpf(2 * a)
        out.append(_TP({x: val}, {x: sp.sstr((-B + sign * sp.sqrt(D)) / (2 * A))}, True))
    return out


def _poly_real_roots(P: sp.Poly, x: str) -> list[_TP]:
    """Distinct real roots of a univariate polynomial with rational coefficients."""
    if P.is_zero or P.degree() <= 0:
        return []
    if not (P.domain.is_ZZ or P.domain.is_QQ):
        raise _Unsupported("non-rational coefficients")
    coeffs = [Fraction(int(c.p), int(c.q)) for c in P.all_coeffs()]
    deg = len(coeffs) - 1
    if deg == 1:
        return [_TP({x: -coeffs[1] / coeffs[0]}, {}, True)]
    if deg == 2:
        return _quadratic_roots(coeffs[0], coeffs[1], coeffs[2], x)
    out = []
    for r in dict.fromkeys(P.real_roots()):
        if r.is_Rational:
            out.append(_TP({x: Fraction(int(r.p), int(r.q))}, {}, True))
        elif isinstance(r, sp.CRootOf):
            approx = r.eval_rational(n=55)
            val = _to_mpf(Fraction(int(approx.p), int(approx.q)))
            out.append(_TP({x: val}, {x: "about " + _CTX.nstr(val, 6)}, True))
        elif r.has(sp.CRootOf):  # sympy scales some roots, e.g. 2*CRootOf(3*x**3 + 4*x + 4, 0)
            val = _CTX.mpf(str(sp.N(r, 60)))
            out.append(_TP({x: val}, {x: "about " + _CTX.nstr(val, 6)}, True))
        else:
            val = _try_ev(_compile(r), {})
            if val is None:
                raise _Unsupported("root")
            out.append(_TP({x: val}, {x: sp.sstr(r)}, True))
    return out


def _merge(points: list[_TP], x: str) -> list[_TP]:
    """Sort and de-duplicate one-variable points, keeping the exact representative."""
    pts = sorted(points, key=lambda p: _to_mpf(p.env[x]))
    out: list[_TP] = []
    for p in pts:
        if out and _close(out[-1].env[x], p.env[x], _MERGE_TOL):
            if type(p.env[x]) is Fraction and type(out[-1].env[x]) is not Fraction:
                out[-1] = p
            continue
        out.append(p)
    return out


def _close(a: Num, b: Num, rel: Any) -> bool:
    if type(a) is Fraction and type(b) is Fraction:
        return a == b
    am, bm = _to_mpf(a), _to_mpf(b)
    return abs(am - bm) <= rel * max(_MPF(1), abs(am), abs(bm))


def _with_intervals(crits: list[_TP], x: str) -> list[_TP]:
    """Critical points plus one simple rational inside every interval between them.

    Intervals too narrow to be resolved by 50-digit arithmetic are skipped: a test point there would
    sit numerically on top of a root and could produce a spurious difference.
    """
    bounds = [_mpf_to_fraction(p.env[x]) for p in crits]
    tests = list(crits)
    edges: list[Optional[Fraction]] = [None, *bounds, None]
    for lo, hi in zip(edges, edges[1:]):
        if lo is not None and hi is not None and _close(lo, hi, _MIN_GAP) and lo != hi:
            continue
        tests.append(_TP({x: _simplest_between(lo, hi)}, {}, False))
    return tests


def _classify_1d(
    c1: _Cond, c2: _Cond, x: str, crit1: list[_TP], crit2: list[_TP], run: _Run, method: str, confidence: float
) -> EquivalenceResult:
    crits = _merge(crit1 + crit2, x)
    lost: list[_TP] = []
    gained: list[_TP] = []
    incon = 0
    any1 = False
    identity1 = True
    for tp in _with_intervals(crits, x):
        run.check()
        h1, h2 = _holds(c1, tp.env), _holds(c2, tp.env)
        if h1 is None or h2 is None:
            incon += 1
            continue
        any1 |= h1
        if not tp.crit:
            identity1 &= h1
        if h1 and not h2:
            lost.append(tp)
        elif h2 and not h1:
            gained.append(tp)
    return _verdict(
        c1, c2, (x,), lost, gained, incon, run, method, confidence, multi=False, any1=any1, identity1=identity1,
        crit1=[p.env[x] for p in crit1], crit2=[p.env[x] for p in crit2],
    )


def _cond_crit_exact(cond: _Cond, x: str, run: _Run) -> list[_TP]:
    xs = sp.Symbol(x)
    out: list[_TP] = []
    for atom in cond.atoms:
        const = _const_atom(atom)
        if const is not None and not (atom.L.info.rational and atom.R.info.rational):
            val = _try_ev(const[1].node, {})
            if val is not None:  # an undefined constant can never be equal to x: no critical point
                out.append(_TP({x: val}, {} if type(val) is Fraction else {x: sp.sstr(const[1].ev)}, True))
            continue
        polys = [_numerator(atom)]
        for d in _denominators(atom.L.expr) + _denominators(atom.R.expr):
            polys.append(sp.fraction(sp.together(_evaluated(d)))[0])
        for p in polys:
            run.check()
            out.extend(_poly_real_roots(sp.Poly(p, xs), x))
    return out


# ---- conditions: one variable, solveset (worker only) --------------------------------------------

_REL_CLS = {"<": sp.StrictLessThan, "<=": sp.LessThan, ">": sp.StrictGreaterThan, ">=": sp.GreaterThan}


def _set_bounds(s: sp.Set, x: str) -> list[_TP]:
    """All boundary points of a union / intersection / complement of intervals and finite sets."""
    if s is sp.S.EmptySet or s == sp.S.Reals:
        return []
    if isinstance(s, sp.FiniteSet):
        elems = list(s.args)
    elif isinstance(s, sp.Interval):
        elems = [v for v in (s.start, s.end) if v.is_finite]
    elif isinstance(s, (sp.Union, sp.Intersection, sp.Complement)):
        return [p for arg in s.args for p in _set_bounds(arg, x)]
    else:
        raise _Unsupported(type(s).__name__)
    out = []
    for el in elems:
        if el.free_symbols:
            raise _Unsupported("symbolic boundary")
        val = _try_ev(_compile(_normalize(el)), {})
        if val is None:
            raise _Unsupported("non-real boundary")
        if type(val) is Fraction:
            label: dict[str, str] = {}
        elif el.has(sp.log, sp.exp, sp.LambertW):  # keep student-facing text free of log / W notation
            label = {x: "about " + _CTX.nstr(val, 6)}
        else:
            label = {x: sp.sstr(el)}
        out.append(_TP({x: val}, label, True))
    return out


def _solve_cond(cond: _Cond, x: str) -> sp.Set:
    xs = sp.Symbol(x)
    total: sp.Set = sp.S.EmptySet
    for atom in cond.atoms:
        L, R = atom.L.ev, atom.R.ev
        rel = sp.Eq(L, R) if atom.rel == "=" else _REL_CLS[atom.rel](L, R)
        total = sp.Union(total, sp.solveset(rel, xs, sp.S.Reals))
    return total


def _univariate_solveset(c1: _Cond, c2: _Cond, x: str, run: _Run) -> EquivalenceResult:
    s1, s2 = _solve_cond(c1, x), _solve_cond(c2, x)
    crit1, crit2 = _set_bounds(s1, x), _set_bounds(s2, x)
    # Cross-check the solver against direct evaluation on every interval; disagreement -> unknown.
    for tp in _with_intervals(_merge(crit1 + crit2, x), x):
        if tp.crit:
            continue
        v = sp.Rational(tp.env[x].numerator, tp.env[x].denominator)
        for cond, s in ((c1, s1), (c2, s2)):
            member = s.contains(v)
            h = _holds(cond, tp.env)
            if member in (sp.true, sp.false) and h is not None and bool(member) != h:
                raise _Unsupported("solver disagrees with evaluation")
    return _classify_1d(c1, c2, x, crit1, crit2, run, "solution_set", 0.98)


# ---- conditions: sampling (several variables, or screening) --------------------------------------


def _proportional(c1: _Cond, c2: _Cond, names: tuple[str, ...], run: _Run) -> Optional[EquivalenceResult]:
    """(L1 - R1) == k (L2 - R2) for a nonzero constant k (with a compatible inequality direction)."""
    if len(c1.atoms) != 1 or len(c2.atoms) != 1:
        return None
    a1, a2 = c1.atoms[0], c2.atoms[0]
    if (a1.rel == "=") != (a2.rel == "="):
        return None
    ratio = None
    valid = 0
    for vals in _points(len(names)):
        run.check()
        env = dict(zip(names, vals))
        sides = [_try_ev(n, env) for n in (a1.L.node, a1.R.node, a2.L.node, a2.R.node)]
        if any(v is None for v in sides):
            continue
        f1 = sides[0] - sides[1] if type(sides[0]) is type(sides[1]) else _to_mpf(sides[0]) - _to_mpf(sides[1])
        f2 = sides[2] - sides[3] if type(sides[2]) is type(sides[3]) else _to_mpf(sides[2]) - _to_mpf(sides[3])
        z1, z2 = _cmp(f1, Fraction(0)), _cmp(f2, Fraction(0))
        if z1 is None or z2 is None:
            return None
        if z1 == 0 and z2 == 0:
            continue
        if z1 == 0 or z2 == 0:
            return None
        r = f1 / f2 if type(f1) is Fraction and type(f2) is Fraction else _to_mpf(f1) / _to_mpf(f2)
        if ratio is None:
            ratio = r
        elif _cmp(r, ratio) != 0:
            return None
        valid += 1
    if ratio is None or valid < _MIN_VALID_POINTS:
        return None
    if a1.rel != "=":
        want = a1.rel if ratio > 0 else _REL_FLIP[a1.rel]
        if a2.rel != want:
            return None
    exact = c1.rational and c2.rational
    return _result(
        "ok", "equivalent", "numeric_sampling",
        "This line is the line above rearranged (or multiplied through by a nonzero number).",
        0.99 if exact else 0.97,
    )


def _real_roots_num(coeffs: list[Num]) -> list[Num]:
    """Real roots of a polynomial given by numeric coefficients (highest degree first)."""
    while coeffs and (coeffs[0] == 0 if type(coeffs[0]) is Fraction else abs(coeffs[0]) <= _MPF("1e-40")):
        coeffs = coeffs[1:]
    if not coeffs:
        return [Fraction(2), Fraction(-1), Fraction(1, 2)]  # identity in this variable: any value works
    deg = len(coeffs) - 1
    if deg == 0:
        return []
    if all(type(c) is Fraction for c in coeffs):
        if deg == 1:
            return [-coeffs[1] / coeffs[0]]
        if deg == 2:
            return [tp.env["_"] for tp in _quadratic_roots(coeffs[0], coeffs[1], coeffs[2], "_")]
        poly = sp.Poly([sp.Rational(c.numerator, c.denominator) for c in coeffs], sp.Symbol("_"))
        return [tp.env["_"] for tp in _poly_real_roots(poly, "_")]
    try:
        roots = _CTX.polyroots([_to_mpf(c) for c in coeffs], maxsteps=200, extraprec=200)
    except Exception:  # noqa: BLE001 - no convergence: no points from this assignment
        return []
    out = []
    for r in roots:
        if isinstance(r, _MPC):
            if abs(r.imag) > _MPF("1e-35") * max(_MPF(1), abs(r.real)):
                continue
            r = r.real
        out.append(r)
    return out


def _coeff_nodes(atom: _Atom, v: str, max_deg: int) -> Optional[list[tuple]]:
    try:
        P = sp.Poly(_numerator(atom), sp.Symbol(v))
    except Exception:  # noqa: BLE001 - not polynomial in v
        return None
    if P.degree() < 1 or P.degree() > max_deg:
        return None
    try:
        return [_compile(_normalize(c)) for c in P.all_coeffs()]
    except _Unsupported:
        return None


def _solution_points(cond: _Cond, names: tuple[str, ...], run: _Run) -> list[_TP]:
    """Points (verified by evaluation) where the condition holds."""
    out: list[_TP] = []
    max_deg = _MAX_VAR_DEG_WORKER if run.in_worker else _MAX_VAR_DEG_INPROC
    per_var = 10 if run.in_worker else 6
    for atom in cond.atoms:
        if atom.rel != "=":
            for vals in _points(len(names)):
                run.check()
                env = dict(zip(names, vals))
                if _holds(cond, env) is True:
                    out.append(_TP(env, {}))
            continue
        for v in names:
            nodes = _coeff_nodes(atom, v, max_deg)
            if nodes is None:
                continue
            others = tuple(n for n in names if n != v)
            found = 0
            for vals in _points(len(others))[: per_var * 2]:
                run.check()
                env0 = dict(zip(others, vals))
                coeffs = [_try_ev(n, env0) for n in nodes]
                if any(c is None for c in coeffs):
                    continue
                for root in _real_roots_num(coeffs):
                    env = dict(env0)
                    env[v] = root
                    if _holds(cond, env) is True:
                        out.append(_TP(env, {}))
                        found += 1
                if found >= per_var:
                    break
    return out


def _sampled_compare(
    c1: _Cond, c2: _Cond, names: tuple[str, ...], run: _Run
) -> tuple[list[_TP], list[_TP], int, int, int]:
    """Solution points of each line tested in the other: (lost, gained, inconclusive, #pts1, #pts2)."""
    p1, p2 = _solution_points(c1, names, run), _solution_points(c2, names, run)
    lost, gained, incon = [], [], 0
    for tp in p1:
        h = _holds(c2, tp.env)
        if h is None:
            incon += 1
        elif not h:
            lost.append(tp)
    for tp in p2:
        h = _holds(c1, tp.env)
        if h is None:
            incon += 1
        elif not h:
            gained.append(tp)
    return lost, gained, incon, len(p1), len(p2)


def _multivariate(c1: _Cond, c2: _Cond, names: tuple[str, ...], run: _Run) -> EquivalenceResult:
    quick = _proportional(c1, c2, names, run)
    if quick is not None:
        return quick
    lost, gained, incon, n1, n2 = _sampled_compare(c1, c2, names, run)
    if not lost and not gained and min(n1, n2) < 3:
        if not run.in_worker:
            raise _NeedWorker()
        return _unknown("solution_sampling", "Could not find enough solutions of these lines to compare them.")
    res = _verdict(
        c1, c2, names, lost, gained, incon, run, "solution_sampling", 0.95, multi=True, any1=n1 > 0, identity1=False
    )
    if res.status == "error" and run.new_decimals:
        # e.g. y = (6-2x)/3 written as y = 2 - 0.67x: rounding of coefficients is not checked here.
        return _unknown(
            "solution_sampling", "This line may be a rounded version of the line above, which StepCheck cannot check.",
            0.3, relation=res.relation, witness=res.witness,
        )
    return res


# ---- conditions: dispatcher ----------------------------------------------------------------------


def _compare_truth(c1: _Cond, c2: _Cond) -> EquivalenceResult:
    h1, h2 = _holds(c1, {}), _holds(c2, {})
    if h1 is None or h2 is None:
        return _unknown("arithmetic", "These values are too close to tell apart reliably.")
    if h1 == h2:
        return _result("ok", "equivalent", "arithmetic", "Both lines are true." if h1 else "Both lines are false.")
    if not h1:
        return _unknown("arithmetic", "The line above is not true, so this line cannot be checked against it.")
    atom = c2.atoms[0] if c2.atoms else None
    if atom is not None and atom.rel == "=":
        a, b = _try_ev(atom.L.node, {}), _try_ev(atom.R.node, {})
        if a is not None and b is not None:
            return _result(
                "error", "loses_solutions", "arithmetic",
                f"The line above is true, but in this line {_fmt_num(a)} is not equal to {_fmt_num(b)}.",
                1.0, {"lhs": _wit_num(a), "rhs": _wit_num(b)},
            )
    return _result("error", "loses_solutions", "arithmetic", "The line above is true, but this line is not.")


def _compare_conds(c1: _Cond, c2: _Cond, run: _Run) -> EquivalenceResult:
    if c1.complex_elems or c2.complex_elems:
        return _unknown(
            "solution_set", "This uses complex numbers; StepCheck only checks real-number solutions.", 0.0
        )
    names = tuple(sorted(c1.syms | c2.syms))
    if not names:
        return _compare_truth(c1, c2)
    if len(names) > 1:
        return _multivariate(c1, c2, names, run)
    x = names[0]
    limit = _MAX_DEG_WORKER if run.in_worker else _MAX_DEG_INPROC
    if c1.exactable and c2.exactable:
        if max(c1.degree, c2.degree) <= limit:
            try:
                crit1, crit2 = _cond_crit_exact(c1, x, run), _cond_crit_exact(c2, x, run)
            except (_Unsupported, sp.PolynomialError):
                pass
            else:
                return _classify_1d(c1, c2, x, crit1, crit2, run, "solution_set", 1.0)
        elif not run.in_worker:
            raise _NeedWorker()
    quick = _proportional(c1, c2, names, run)
    if quick is not None:
        return quick
    lost, gained, incon, n1, n2 = _sampled_compare(c1, c2, names, run)
    if (lost or gained) and run.round_tol is None:  # with decimals, the exact path must judge rounding
        res = _verdict(c1, c2, names, lost, gained, incon, run, "numeric_sampling", 0.97, multi=False,
                       any1=True, identity1=False)
        if res.status == "error":
            return res  # a verified counterexample is conclusive even without the full solution sets
    provisional = None
    if not lost and not gained and c1.has_ineq and c2.has_ineq and min(n1, n2) >= 6:
        provisional = _result(
            "ok", "equivalent", "numeric_sampling", "Both lines hold for exactly the same values we tested.", 0.75
        )
    if not run.in_worker:
        raise _NeedWorker(provisional)
    try:
        return _univariate_solveset(c1, c2, x, run)
    except Exception as exc:  # noqa: BLE001 - sympy raises many types here; undecided is "unknown"
        log.debug("solveset path failed: %s: %s", type(exc).__name__, exc)
        return provisional or _unknown("solution_set", "These lines could not be compared exactly.")


def _expr_to_cond(e: _Expr, c: _Cond, run: _Run) -> EquivalenceResult:
    """Expression followed by an equation such as 'expr = simpler expr' (a chain of equalities)."""
    if c.is_set or len(c.atoms) != 1 or c.atoms[0].rel != "=":
        return _kind_mismatch("an expression", "an equation or inequality")
    atom = c.atoms[0]
    left = _compare_exprs(e, atom.L, run, "the left side of this line")
    right = _compare_exprs(e, atom.R, run, "the right side of this line")
    if left.status == "ok" and right.status == "ok":
        return _result("ok", "equivalent", left.method, "Both sides of this line equal the line above.",
                       min(left.confidence, right.confidence))
    for same, other, side in ((left, right, atom.R), (right, left, atom.L)):
        if same.status == "ok" and other.status == "error":
            if e.syms and not side.syms:
                # "x^2-5x+6" followed by "(x-2)(x-3) = 0": the expression became an equation to solve.
                return _unknown(
                    "kind_mismatch", "This line turns the expression above into an equation, so it was not compared."
                )
            return other
    return _kind_mismatch("an expression", "an equation")


def _kind_mismatch(prev_kind: str, next_kind: str) -> EquivalenceResult:
    return _unknown(
        "kind_mismatch",
        f"The line above is {prev_kind} but this line is {next_kind}, so they cannot be compared directly.",
    )


def _compare(prev: ParsedStep, nxt: ParsedStep, *, in_worker: bool, deadline: Optional[float]) -> EquivalenceResult:
    """Full comparison. In-process (in_worker=False) it raises _NeedWorker instead of doing risky work."""
    try:
        a = _prepare(prev)
    except (_Unsupported, RecursionError, sp.SympifyError) as exc:
        log.debug("previous line unsupported: %s", exc)
        return _unknown("unsupported", "The line above uses math StepCheck cannot check yet.")
    try:
        b = _prepare(nxt)
    except (_Unsupported, RecursionError, sp.SympifyError) as exc:
        log.debug("next line unsupported: %s", exc)
        return _unknown("unsupported", "This line uses math StepCheck cannot check yet.")
    if not in_worker and (a.risky or b.risky or a.size + b.size > _MAX_NODES_INPROC):
        raise _NeedWorker()
    round_tol = Fraction(5, 10 ** (b.decimals + 1)) if b.decimals is not None else None
    run = _Run(in_worker, deadline, round_tol, a.decimals is None and b.decimals is not None)
    _DECIMAL_MODE.set(a.decimals is not None or b.decimals is not None)
    if a.kind == "expr" and b.kind == "expr":
        assert a.expr is not None and b.expr is not None
        return _compare_exprs(a.expr, b.expr, run)
    if a.kind == "cond" and b.kind == "cond":
        assert a.cond is not None and b.cond is not None
        return _compare_conds(a.cond, b.cond, run)
    if a.kind == "expr":
        assert a.expr is not None and b.cond is not None
        return _expr_to_cond(a.expr, b.cond, run)
    return _kind_mismatch("an equation or inequality", "an expression (did an '= ...' go missing?)")


# ---- worker process ------------------------------------------------------------------------------

_IN_WORKER = False
_HEADER = struct.Struct(">I")
_WIRE_CLASSES = {
    name: getattr(sp, name)
    for name in ("Add", "Mul", "Pow", "exp", "log", "Abs", "sin", "cos", "tan", "FiniteSet", "UnevaluatedExpr")
}


def _to_wire(e: Any) -> Any:
    """Serialize a sympy tree without re-evaluating it on the other side (pickle would)."""
    if e is None:
        return None
    if isinstance(e, sp.Symbol):
        return ("S", e.name)
    if isinstance(e, sp.Basic):
        if e.is_Integer:
            return ("I", int(e))
        if e.is_Rational:
            return ("Q", int(e.p), int(e.q))
        if e.is_Float:
            return ("F", str(e))
        name = type(e).__name__
        if e.is_Atom and hasattr(sp.S, name):
            return ("C", name)
        if name in _WIRE_CLASSES:
            return ("N", name, tuple(_to_wire(a) for a in e.args))
    return ("P", pickle.dumps(e, protocol=pickle.HIGHEST_PROTOCOL))


def _from_wire(w: Any) -> Any:
    if w is None:
        return None
    tag = w[0]
    if tag == "S":
        return sp.Symbol(w[1])
    if tag == "I":
        return sp.Integer(w[1])
    if tag == "Q":
        return sp.Rational(w[1], w[2])
    if tag == "F":
        return sp.Float(w[1])
    if tag == "C":
        return getattr(sp.S, w[1])
    if tag == "N":
        cls = _WIRE_CLASSES[w[1]]
        args = [_from_wire(a) for a in w[2]]
        try:
            return cls(*args, evaluate=False)
        except TypeError:
            return cls(*args)
    return pickle.loads(w[1])


def _step_to_wire(s: ParsedStep) -> dict[str, Any]:
    return {"raw": s.raw, "normalized": s.normalized, "kind": s.kind, "rel": s.rel,
            "lhs": _to_wire(s.lhs), "rhs": _to_wire(s.rhs)}


def _step_from_wire(d: dict[str, Any]) -> ParsedStep:
    return ParsedStep(raw=d["raw"], normalized=d["normalized"], kind=d["kind"], rel=d["rel"],
                      lhs=_from_wire(d["lhs"]), rhs=_from_wire(d["rhs"]))


def _write_msg(fd: int, obj: Any) -> None:
    data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    view = memoryview(_HEADER.pack(len(data)) + data)
    while view:
        n = os.write(fd, view)
        view = view[n:]


def _read_exact(fd: int, n: int, deadline: Optional[float]) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        if deadline is not None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise _Timeout
            ready, _, _ = select.select([fd], [], [], remaining)
            if not ready:
                raise _Timeout
        chunk = os.read(fd, n - len(buf))
        if not chunk:
            raise EOFError("worker pipe closed")
        buf += chunk
    return bytes(buf)


def _read_msg(fd: int, deadline: Optional[float]) -> Any:
    (size,) = _HEADER.unpack(_read_exact(fd, _HEADER.size, deadline))
    return pickle.loads(_read_exact(fd, size, deadline))


def _orphan_watchdog(parent: int) -> None:
    while True:
        time.sleep(1.0)
        if os.getppid() != parent:
            os._exit(0)


def _worker_main() -> None:
    """Entry point of the worker subprocess: read (prev, next) pairs, answer with results."""
    global _IN_WORKER
    _IN_WORKER = True
    in_fd = sys.stdin.fileno()
    out_fd = os.dup(sys.stdout.fileno())
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())  # stray prints must not corrupt the protocol
    threading.Thread(target=_orphan_watchdog, args=(os.getppid(),), daemon=True).start()
    _write_msg(out_fd, ("ready", os.getpid()))
    while True:
        try:
            msg = _read_msg(in_fd, None)
        except (EOFError, OSError):
            break
        if msg is None:
            break
        try:
            res = _compare(_step_from_wire(msg[0]), _step_from_wire(msg[1]), in_worker=True, deadline=None)
            reply: tuple[str, Any] = ("ok", res)
        except Exception as exc:  # noqa: BLE001 - reported to the parent, which returns "unknown"
            reply = ("err", f"{type(exc).__name__}: {exc}")
        try:
            _write_msg(out_fd, reply)
        except OSError:
            break


_WORKER_BOOT = "from stepcheck.mathcore.equivalence import _worker_main; _worker_main()"


class _Worker:
    def __init__(self) -> None:
        env = dict(os.environ)
        paths = [p for p in sys.path if p and os.path.isdir(p)]
        env["PYTHONPATH"] = os.pathsep.join(paths + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
        self.proc = subprocess.Popen(
            [sys.executable, "-c", _WORKER_BOOT],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env, close_fds=True,
        )
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.in_fd = self.proc.stdin.fileno()
        self.out_fd = self.proc.stdout.fileno()
        self.tasks = 0

    @property
    def pid(self) -> int:
        return self.proc.pid

    def wait_ready(self, timeout_s: float) -> bool:
        try:
            msg = _read_msg(self.out_fd, time.monotonic() + timeout_s)
        except (_Timeout, EOFError, OSError, pickle.UnpicklingError):
            return False
        return isinstance(msg, tuple) and msg[0] == "ready"

    def call(self, payload: Any, deadline: float) -> Any:
        _write_msg(self.in_fd, payload)
        return _read_msg(self.out_fd, deadline)

    def kill(self) -> None:
        try:
            self.proc.kill()
        except OSError:
            pass
        self._reap()

    def stop(self) -> None:
        try:
            _write_msg(self.in_fd, None)
            self.proc.wait(timeout=1.0)
        except (OSError, subprocess.TimeoutExpired):
            self.kill()
            return
        self._reap()

    def _reap(self) -> None:
        try:
            self.proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            log.warning("equivalence worker %s did not exit", self.proc.pid)
        for f in (self.proc.stdin, self.proc.stdout):
            try:
                if f is not None:
                    f.close()
            except OSError:
                pass


class _Pool:
    """Small pool of worker processes. A worker that overruns its deadline is killed and replaced."""

    def __init__(self) -> None:
        self._cv = threading.Condition()
        self._idle: list[_Worker] = []
        self._all: set[_Worker] = set()
        self._live = 0  # started or starting
        self._gen = 0  # bumped by shutdown(); late boots from an older generation kill themselves
        self._failures = 0  # consecutive failed boots
        self._retry_at = 0.0  # no new boot before this time (back-off after failures)

    @staticmethod
    def _max() -> int:
        try:
            return max(1, int(os.environ.get("STEPCHECK_EQUIV_WORKERS", "2")))
        except ValueError:
            return 2

    def _start_locked(self) -> bool:
        if time.monotonic() < self._retry_at:
            return False
        self._live += 1
        threading.Thread(target=self._boot, args=(self._gen,), daemon=True, name="stepcheck-equiv-boot").start()
        return True

    def _boot(self, gen: int) -> None:
        w: Optional[_Worker] = None
        try:
            w = _Worker()
            with self._cv:
                self._all.add(w)
            ok = w.wait_ready(_WORKER_STARTUP_TIMEOUT_S)
        except Exception:  # noqa: BLE001 - logged; the pool simply has one worker fewer
            log.warning("could not start equivalence worker", exc_info=True)
            ok = False
        with self._cv:
            if ok and w is not None and gen == self._gen:
                self._failures = 0
                self._idle.append(w)
                self._cv.notify_all()
                return
            if w is not None:
                self._all.discard(w)
            if gen == self._gen:
                self._live -= 1
                if not ok:
                    self._failures += 1
                    self._retry_at = time.monotonic() + min(60.0, 2.0 * 2 ** min(self._failures, 5))
            self._cv.notify_all()
        if w is not None:
            if not ok and gen == self._gen:  # a boot cut short by shutdown() is expected, not a failure
                log.warning("equivalence worker failed to become ready")
            w.kill()

    def prestart(self) -> None:
        with self._cv:
            if self._live == 0:
                self._start_locked()

    def warm(self, timeout_s: float) -> bool:
        end = time.monotonic() + timeout_s
        with self._cv:
            if self._live == 0:
                self._retry_at = 0.0  # an explicit warm-up always tries
                self._start_locked()
            while not self._idle:
                remaining = end - time.monotonic()
                if remaining <= 0 or self._live == 0:
                    return False
                self._cv.wait(remaining)
            return True

    def _acquire(self, deadline: float) -> Optional[_Worker]:
        with self._cv:
            while True:
                if self._idle:
                    return self._idle.pop()
                if self._live < self._max():
                    self._start_locked()
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                self._cv.wait(remaining)

    def _drop(self, w: _Worker, kill: bool) -> None:
        with self._cv:
            if w in self._all:
                self._all.discard(w)
                self._live -= 1
            self._cv.notify_all()
        if kill:
            w.kill()
        else:  # graceful stop can take up to a second: do not make the caller wait for it
            threading.Thread(target=w.stop, daemon=True, name="stepcheck-equiv-stop").start()

    def run(self, payload: Any, deadline: float) -> Optional[tuple[str, Any]]:
        """Send one task; None when no answer arrived before the deadline."""
        w = self._acquire(deadline)
        if w is None:
            return None
        try:
            reply = w.call(payload, deadline)
        except _Timeout:
            self._drop(w, kill=True)
            return None
        except (EOFError, OSError, pickle.PickleError, struct.error):
            log.warning("equivalence worker %s died", w.pid, exc_info=True)
            self._drop(w, kill=True)
            return ("err", "worker died")
        w.tasks += 1
        if w.tasks >= _WORKER_MAX_TASKS:
            self._drop(w, kill=False)
        else:
            with self._cv:
                if w in self._all:
                    self._idle.append(w)
                    self._cv.notify_all()
                    w = None  # type: ignore[assignment]
            if w is not None:
                w.kill()
        return reply

    def pids(self) -> list[int]:
        with self._cv:
            return [w.pid for w in self._all]

    def shutdown(self) -> None:
        with self._cv:
            self._gen += 1
            workers = list(self._all)
            self._all.clear()
            self._idle.clear()
            self._live = 0
            self._cv.notify_all()
        for w in workers:
            w.stop()


_POOL = _Pool()
atexit.register(_POOL.shutdown)

# ---- cache + public API --------------------------------------------------------------------------

_INPROC_LOCK = threading.Lock()  # in-process sympy/mpmath work is serialized (it is GIL-bound anyway)
_CACHE: OrderedDict[tuple, EquivalenceResult] = OrderedDict()
_CACHE_LOCK = threading.Lock()
_PRESTARTED = False


def _step_key(s: ParsedStep) -> tuple:
    return (s.kind, s.rel, s.normalized, str(s.lhs), str(s.rhs))


def _copy(res: EquivalenceResult) -> EquivalenceResult:
    return dataclasses.replace(res, witness=dict(res.witness) if res.witness is not None else None)


# Parser warnings that mean a line had two plausible readings and the parser picked one.
_AMBIGUOUS_READINGS = {
    "ambiguous_fraction": "a fraction like 1/2x can mean (1/2)x or 1/(2x)",
    "ambiguous_exponent": "a power like x^1/2 can mean (x^1)/2 or x^(1/2)",
    "ambiguous_comma": "a comma between numbers like 2,5 can separate answers or be a decimal comma",
}


def _ambiguity_guard(prev: ParsedStep, nxt: ParsedStep, res: EquivalenceResult) -> EquivalenceResult:
    """Never report an error that rests on the parser's guess between two readings of a line."""
    if res.status != "error":
        return res
    hits = [text for code, text in _AMBIGUOUS_READINGS.items() if code in prev.warnings or code in nxt.warnings]
    if ("x_as_times" in prev.warnings or "x_as_times" in nxt.warnings) and sp.Symbol("x") in (
            set(prev.symbols) | set(nxt.symbols)):  # 3 x 3 x(2-3x): one x was read as ×, the others as x
        hits.append("an 'x' between two numbers can mean × or the variable x")
    if not hits:
        return res
    return _unknown(
        "ambiguous_reading",
        f"This step was not marked wrong because {hits[0]}. Rewrite it so it reads only one way, then re-check.",
        0.3, relation=res.relation, witness=res.witness,
    )


def _trivial(prev: ParsedStep, nxt: ParsedStep) -> Optional[EquivalenceResult]:
    if nxt.kind == "unsupported":
        return _unknown("unparsable", "This line could not be read as math, so it was not checked.")
    if prev.kind == "unsupported":
        return _unknown("unparsable", "The line above could not be read as math, so this line was not checked.")
    return None


def _run_checked(prev: ParsedStep, nxt: ParsedStep, deadline: float) -> EquivalenceResult:
    if _IN_WORKER:
        return _compare(prev, nxt, in_worker=True, deadline=None)
    provisional: Optional[EquivalenceResult] = None
    if _INPROC_LOCK.acquire(timeout=max(0.0, deadline - time.monotonic() - 0.05)):
        try:
            return _compare(prev, nxt, in_worker=False, deadline=deadline)
        except _NeedWorker as nw:
            provisional = nw.provisional
        except _Timeout:
            return _timeout_result()
        finally:
            _INPROC_LOCK.release()
    reply = _POOL.run((_step_to_wire(prev), _step_to_wire(nxt)), deadline)
    if reply is None:
        return provisional or _timeout_result()
    status, value = reply
    if status == "ok" and isinstance(value, EquivalenceResult):
        return value
    log.warning("equivalence worker error: %s", value)
    return provisional or _unknown("internal_error", "This step could not be checked because of an internal problem.")


def check_step(prev: ParsedStep, nxt: ParsedStep) -> EquivalenceResult:
    """Is ``nxt`` a valid transformation of ``prev``? Never raises; hard wall-clock cap."""
    global _PRESTARTED
    try:
        early = _trivial(prev, nxt)
        if early is not None:
            return early
        try:
            key: Optional[tuple] = (_step_key(prev), _step_key(nxt))
        except Exception:  # noqa: BLE001 - unprintable input: just skip the cache
            key = None
        if key is not None:
            with _CACHE_LOCK:
                hit = _CACHE.get(key)
                if hit is not None:
                    _CACHE.move_to_end(key)
                    return _ambiguity_guard(prev, nxt, _copy(hit))
        if not _PRESTARTED and not _IN_WORKER:
            _PRESTARTED = True
            _POOL.prestart()  # warm a worker in the background for the occasional hard step
        deadline = time.monotonic() + get_settings().step_check_timeout_s
        res = _run_checked(prev, nxt, deadline)
        if key is not None and res.method not in ("timeout", "internal_error"):
            with _CACHE_LOCK:
                _CACHE[key] = _copy(res)
                while len(_CACHE) > _CACHE_SIZE:
                    _CACHE.popitem(last=False)
        return _ambiguity_guard(prev, nxt, res)
    except Exception:  # noqa: BLE001 - contract: never raise
        log.warning("check_step internal error", exc_info=True)
        return _unknown("internal_error", "This step could not be checked because of an internal problem.")


def warm_up(timeout_s: float = 60.0) -> bool:
    """Start a worker process now (call at app start-up); True once one is ready."""
    try:
        return _POOL.warm(timeout_s)
    except Exception:  # noqa: BLE001
        log.warning("warm_up failed", exc_info=True)
        return False


def shutdown() -> None:
    """Stop all worker processes (also registered with atexit). Later calls start fresh workers."""
    global _PRESTARTED
    _POOL.shutdown()
    _PRESTARTED = False


def clear_cache() -> None:
    with _CACHE_LOCK:
        _CACHE.clear()
