"""Deterministic `--limit` subsets.

Two orders:

* ``stratified`` (default since harness v2): the subset keeps the split's share of correct solutions and
  solutions with a mistake (largest-remainder quotas, at least one of each label when the limit allows),
  and inside each label spreads picks evenly over the facets given (image suites: handwriting style first,
  then category and error type; typed suites: category, error type, difficulty). Ties are broken by a
  fixed hash of the item key, never by id order, so the subset is not "the first cases the generator
  wrote". Output order interleaves the labels, so an interrupted run is still mixed.
* ``legacy``: the v1 behaviour, kept so the v1 result files stay reproducible: interleave categories,
  each in key order, take the first N. On the v1 typed test split every N <= 105 selects only correct
  solutions (EVALUATION.md known issue 9), which is why it is no longer the default.
"""

from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from collections.abc import Callable, Hashable, Sequence
from typing import Any, TypeVar

T = TypeVar("T")

LIMIT_ORDERS = ("stratified", "legacy")
_SALT = "stepcheck-stratified-limit-v2"


def round_robin_limit(items: list[Any], limit: int | None, category: Callable[[Any], Any]) -> list[Any]:
    """Legacy (v1) subset: interleave categories (each in key order), take the first `limit`."""
    if limit is None or limit >= len(items):
        return items
    groups: dict[str, list[Any]] = {}
    for it in items:
        groups.setdefault(category(it), []).append(it)
    order = sorted(groups)
    out: list[Any] = []
    i = 0
    while len(out) < limit:
        for cat in order:
            if i < len(groups[cat]) and len(out) < limit:
                out.append(groups[cat][i])
        i += 1
    return out


def _h(key: str) -> str:
    return hashlib.sha256(f"{_SALT}|{key}".encode()).hexdigest()


def proportional_quotas(limit: int, sizes: dict[Hashable, int]) -> dict[Hashable, int]:
    """Largest-remainder split of `limit` over groups in proportion to `sizes` (ties: group order).

    Every non-empty group gets at least one slot when `limit` is at least the number of such groups.
    """
    total = sum(sizes.values())
    keys = list(sizes)
    if total == 0 or limit <= 0:
        return {k: 0 for k in keys}
    limit = min(limit, total)
    exact = {k: limit * sizes[k] / total for k in keys}
    q = {k: int(exact[k]) for k in keys}
    rest = limit - sum(q.values())
    for k in sorted(keys, key=lambda k: (-(exact[k] - q[k]), keys.index(k)))[:rest]:
        q[k] += 1
    nonempty = [k for k in keys if sizes[k] > 0]
    if limit >= len(nonempty):
        for k in nonempty:
            if q[k] == 0:
                donor = max(keys, key=lambda d: (q[d], -keys.index(d)))
                q[donor] -= 1
                q[k] = 1
    for k in keys:  # never more than a group holds (only possible after the bump above)
        q[k] = min(q[k], sizes[k])
    return q


def stratified_limit(
    items: Sequence[T],
    limit: int | None,
    *,
    key: Callable[[T], str],
    label: Callable[[T], Hashable],
    facets: Sequence[Callable[[T], Hashable]] = (),
) -> list[T]:
    """Label-proportional, facet-balanced, deterministic subset of `items` (see module docstring)."""
    items = list(items)
    if limit is None or limit >= len(items):
        return items
    if limit <= 0:
        return []
    groups: dict[Hashable, list[T]] = defaultdict(list)
    for it in items:
        groups[label(it)].append(it)
    labels = sorted(groups, key=str)
    quotas = proportional_quotas(limit, {lab: len(groups[lab]) for lab in labels})
    hashes = {id(it): _h(key(it)) for it in items}
    pools = {lab: sorted(groups[lab], key=lambda it: hashes[id(it)]) for lab in labels}
    # schedule: label of the k-th pick, interleaved by position (k + 0.5) / quota
    schedule = sorted(((k + 0.5) / quotas[lab], li, lab) for li, lab in enumerate(labels) for k in range(quotas[lab]))
    within: dict[Hashable, list[Counter]] = {lab: [Counter() for _ in facets] for lab in labels}
    overall = [Counter() for _ in facets]
    out: list[T] = []
    for _, _, lab in schedule:
        pool = pools[lab]
        cnt = within[lab]

        def score(it: T, cnt: list[Counter] = cnt) -> tuple:
            vals = [f(it) for f in facets]
            parts: list[int] = []
            for i, v in enumerate(vals):
                parts += [cnt[i][v], overall[i][v]]
            return (*parts, hashes[id(it)])

        best = min(pool, key=score)
        pool.remove(best)
        for i, f in enumerate(facets):
            v = f(best)
            cnt[i][v] += 1
            overall[i][v] += 1
        out.append(best)
    return out


def selection_summary(items: Sequence[Any], *, mode: str, limit: int | None, key: Callable[[Any], str],
                      has_error: Callable[[Any], bool | None] | None = None,
                      style: Callable[[Any], str | None] | None = None,
                      category: Callable[[Any], str | None] | None = None) -> dict:
    """What a run selected, for the result's .meta.json (so a subset can be audited after the fact)."""
    keys = [key(it) for it in items]
    out: dict[str, Any] = {"limit_order": mode if limit is not None else "all", "limit": limit,
                           "n_items": len(items),
                           "keys_sha256_12": hashlib.sha256("\n".join(sorted(keys)).encode()).hexdigest()[:12]}
    if has_error is not None:
        labs = [has_error(it) for it in items]
        out["n_with_mistake"] = sum(1 for v in labs if v is True)
        out["n_correct"] = sum(1 for v in labs if v is False)
    if style is not None:
        out["by_style"] = dict(sorted(Counter(str(style(it)) for it in items).items()))
        if has_error is not None:
            out["by_style_and_label"] = {
                s: {"correct": sum(1 for it in items if str(style(it)) == s and has_error(it) is False),
                    "with_mistake": sum(1 for it in items if str(style(it)) == s and has_error(it) is True)}
                for s in out["by_style"]}
    if category is not None:
        out["by_category"] = dict(sorted(Counter(str(category(it)) for it in items).items()))
    return out
