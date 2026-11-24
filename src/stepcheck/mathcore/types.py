"""Internal (non-wire) math types shared by parse / equivalence / diagnose. Owned by the lead."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Optional

import sympy as sp

from stepcheck.schemas import Relation


@dataclass
class ParsedStep:
    raw: str
    normalized: str  # sympy-parsable ASCII form; "" when unparsable
    kind: Literal["expr", "eq", "ineq", "unsupported"]
    lhs: Optional[sp.Basic] = None
    rhs: Optional[sp.Basic] = None  # None when kind == "expr"
    rel: Optional[Literal["=", "<", "<=", ">", ">="]] = None
    symbols: tuple[sp.Symbol, ...] = ()
    latex: str = ""  # canonical LaTeX of the parsed form ("" when unparsable)
    reason: str = ""  # why unsupported / what was assumed while parsing
    warnings: list[str] = field(default_factory=list)


@dataclass
class EquivalenceResult:
    status: Literal["ok", "error", "unknown"]
    relation: Optional[Relation]
    method: str  # "symbolic" | "numeric_sampling" | "solution_set" | "timeout" | "unparsable" ...
    detail: str  # one plain sentence suitable for the UI
    confidence: float = 1.0
    witness: Optional[dict[str, Any]] = None  # e.g. {"x": 2, "prev": 3, "next": 4} counterexample
