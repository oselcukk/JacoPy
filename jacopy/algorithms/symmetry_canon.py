"""
Canonical slot order under a declared slot symmetry (J-512 (b)/(d)).

:func:`canonical_slots` takes slot items and a
:class:`~jacopy.core.symmetry.SlotSymmetry` and returns the canonical
representative — items in THE structural order
(:func:`jacopy.core.order.structural_key`, names decide last) as far as
the symmetry allows — with the sign relating it to the input, or the
structural zero. ONE interface, two engines:

* the FAST PATH for a single symmetry type (symmetric, alternating,
  graded-alternating over a set of slots): a signed sort;
* the GENERAL PATH for an arbitrary signed permutation group
  (``kind="group"``): the Butler–Portugal double-coset kernel
  :func:`jacopy.algorithms.perm_canon.canonicalize_indices`.

Both give the same answer where both apply (tested:
``tests/test_symmetry_canon.py``). :func:`canonicalize_by_symmetry`
applies it to a node through the family's declaration
(:func:`jacopy.core.symmetry.symmetry_of`).

Contract: with ``r = canonical_slots(items, sym)``, ``r`` is ``None``
(nothing decidable: an unknown parity, repeated items in a general
group), ``ZERO`` (the node is zero by its symmetry), or
``(sign, new_items)`` with ``node(items) == sign · node(new_items)``.
"""

from __future__ import annotations

from typing import Any, List, Optional, Sequence, Tuple

from jacopy.core.expr import Expr, Integer, Neg
from jacopy.core.order import structural_key
from jacopy.core.symmetry import SlotSymmetry, SymmetryView, symmetry_of

#: The structural-zero answer of :func:`canonical_slots`.
ZERO = "zero"


def _sort_signed(items: List[Expr], keys: List[tuple], swap_sign) -> Tuple[int, List[Expr], bool]:
    """Stable insertion sort by ``keys`` with a sign per adjacent swap
    (``swap_sign(i_item, j_item) -> ±1``); also reports whether two
    equal items meet with a self-swap sign of −1 (zero)."""
    order = list(range(len(items)))
    sign = 1
    for i in range(1, len(order)):
        j = i
        while j > 0 and keys[order[j - 1]] > keys[order[j]]:
            sign *= swap_sign(order[j - 1], order[j])
            order[j - 1], order[j] = order[j], order[j - 1]
            j -= 1
    return sign, order


def canonical_slots(
    items: Sequence[Expr],
    symmetry: SlotSymmetry,
    *,
    parities: Optional[Sequence[Optional[int]]] = None,
    table_budget: Optional[int] = None,
) -> Any:
    """The canonical order of ``items`` under ``symmetry`` (module docstring).

    ``table_budget`` bounds the general path's double-coset tables
    (default :data:`jacopy.algorithms.perm_canon.DEFAULT_TABLE_BUDGET`);
    an overflow means "canonical form unavailable": ``None`` (the node
    is left as it is — never an equality concluded from it) and a
    :class:`RuntimeWarning` naming the limit."""
    items = list(items)
    if len(items) != symmetry.n:
        raise ValueError(f"{len(items)} items for a {symmetry.n}-slot symmetry")
    if symmetry.kind == "group":
        return _general(items, symmetry, table_budget)
    pos = list(symmetry.slots)
    sub = [items[p] for p in pos]
    keys = [structural_key(x) for x in sub]
    kind = symmetry.kind
    if kind == "graded":
        if parities is None or len(parities) != symmetry.n:
            return None
        par = [parities[p] for p in pos]
        if any(p is None for p in par):
            return None
        s = symmetry.shift

        def swap(a: int, b: int) -> int:
            return symmetry.epsilon * (-1 if ((par[a] + s) * (par[b] + s)) % 2 else 1)

        for a in range(len(sub)):
            for b in range(a + 1, len(sub)):
                if keys[a] == keys[b] and swap(a, a) == -1:
                    return ZERO
    elif kind == "alternating":
        if len(set(keys)) != len(keys):
            return ZERO

        def swap(a: int, b: int) -> int:
            return -1
    else:  # symmetric

        def swap(a: int, b: int) -> int:
            return 1

    sign, order = _sort_signed(sub, keys, swap)
    out = list(items)
    for p, k in zip(pos, order):
        out[p] = sub[k]
    return sign, out


def _general(items: List[Expr], symmetry: SlotSymmetry, table_budget: Optional[int] = None) -> Any:
    """The Butler–Portugal path: labels are the item positions, ranked by
    the structural order of the items (free labels, no dummies)."""
    from jacopy.algorithms.perm_canon import DEFAULT_TABLE_BUDGET, SlotGroup, SlotSymmetry as _Gen, canonicalize_indices
    from jacopy.errors import JacoPyValueError

    keys = [structural_key(x) for x in items]
    if len(set(keys)) != len(keys):
        return None  # repeated items: the kernel needs distinct labels (left as is: sound)
    n = len(items)
    group = SlotGroup(n, [_Gen(perm, sign) for perm, sign in symmetry.generators])
    free = sorted(range(n), key=lambda i: keys[i])
    budget = DEFAULT_TABLE_BUDGET if table_budget is None else table_budget
    try:
        r = canonicalize_indices(list(range(n)), group, free=free, table_budget=budget)
    except JacoPyValueError as exc:
        if "budget" not in str(exc):
            raise
        import warnings

        # canonical form unavailable: the node stays as it is (no equality
        # is concluded from it); the overflow is reported, never hidden
        warnings.warn(f"slot canonicalization skipped: {exc}", RuntimeWarning, stacklevel=3)
        return None
    if r.sign == 0:
        return ZERO
    return r.sign, [items[i] for i in r.indices]


def canonicalize_by_symmetry(node: Expr, registry: Any = None, *, table_budget: Optional[int] = None) -> Expr:
    """``node`` in canonical slot order by its family's declared
    symmetry (:func:`jacopy.core.symmetry.symmetry_of`): the node itself,
    ``Neg`` of the reordered node, or ``Integer(0)``."""
    view = symmetry_of(node, registry)
    if view is None:
        return node
    return apply_view(node, view, table_budget=table_budget)


def apply_view(node: Expr, view: SymmetryView, *, table_budget: Optional[int] = None) -> Expr:
    r = canonical_slots(view.items, view.symmetry, parities=view.parities, table_budget=table_budget)
    if r is None:
        return node
    if r == ZERO:
        return Integer(0)
    sign, new_items = r
    if all(a is b for a, b in zip(new_items, view.items)):
        return node if sign == 1 else Neg(node)
    out = view.rebuild(tuple(new_items))
    return out if sign == 1 else Neg(out)


__all__ = ["ZERO", "apply_view", "canonical_slots", "canonicalize_by_symmetry"]
