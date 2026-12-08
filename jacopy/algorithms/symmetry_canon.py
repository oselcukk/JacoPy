"""
Canonical slot order under a declared slot symmetry (J-512 (b)/(d)).

:func:`canonical_slots` takes slot items and a
:class:`~jacopy.core.symmetry.SlotSymmetry` and returns the canonical
representative — items in THE structural order
(:func:`jacopy.core.order.order_key`, names decide last; under a binder
the bound variable by its binding position) as far as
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
(nothing decidable: an unknown parity, a canonical form beyond the
budgets), ``ZERO`` (the node is zero by its symmetry), or
``(sign, new_items)`` with ``node(items) == sign · node(new_items)``.
"""

from __future__ import annotations

from typing import Any, List, Optional, Sequence, Tuple

from jacopy.core.expr import Expr, Integer, Neg
from jacopy.core.order import order_key
from jacopy.core.symmetry import SlotSymmetry, SymmetryView, symmetry_of

#: The structural-zero answer of :func:`canonical_slots`.
ZERO = "zero"


def zero_admitted(items: Sequence[Expr], registry: Any = None, item_slot: Any = "any") -> bool:
    """May a zero of REPEATED items DROP ``items`` (``T(x, x, y) = 0``,
    ``a ∧ a ∧ y = 0``, ``a·a·y = 0``)? Only when EVERY item it drops — the
    repeated ones and their neighbours — is defined
    (:func:`jacopy.proof.kernel.extensionality.is_defined`) and typed for
    ``item_slot`` (:func:`~jacopy.proof.kernel.extensionality.typed_value`;
    default ``"any"``: a typed value of some slot): the zero is an operand
    drop like ``x − x = 0`` (K-SAG F25, root 2: ``w(0^(−1)·X, 0^(−1)·X)``,
    ``[T, T]_VF`` with ``T`` untyped are not zero; K-SAG F25-4 T5, F25G3
    K4X-D K-1: ``0^(−1)·a·a``, ``0^(−1) ∧ a ∧ a``, ``θ(X, X, 0^(−1)·Y)``
    dropped the undefined neighbour). THE predicate of every repeated-item
    zero (slot symmetries, the wedge normal form, the product sort).
    ``registry`` ``None``: the proof context's registry (or the
    conservative reading without one)."""
    from jacopy.proof.kernel.extensionality import is_defined, typed_value  # noqa: WPS433

    if registry is None:
        return all(is_defined(x) and typed_value(x, item_slot) for x in items)
    return all(is_defined(x, registry) and typed_value(x, item_slot, registry) for x in items)


def _sort_signed(items: List[Expr], keys: List[tuple], swap_sign) -> Optional[Tuple[int, List[int]]]:
    """Stable insertion sort by ``keys`` with a sign per adjacent swap
    (``swap_sign(i_item, j_item) -> ±1``, or ``0`` when the sign is not
    decidable: then ``None``)."""
    order = list(range(len(items)))
    sign = 1
    for i in range(1, len(order)):
        j = i
        while j > 0 and keys[order[j - 1]] > keys[order[j]]:
            s = swap_sign(order[j - 1], order[j])
            if s == 0:
                return None
            sign *= s
            order[j - 1], order[j] = order[j], order[j - 1]
            j -= 1
    return sign, order


def canonical_slots(
    items: Sequence[Expr],
    symmetry: SlotSymmetry,
    *,
    parities: Optional[Sequence[Any]] = None,
    table_budget: Optional[int] = None,
    registry: Any = None,
    item_slot: Any = "any",
) -> Any:
    """The canonical order of ``items`` under ``symmetry`` (module docstring).

    ``table_budget`` bounds the general path's double-coset tables
    (default :data:`jacopy.algorithms.perm_canon.DEFAULT_TABLE_BUDGET`);
    an overflow means "canonical form unavailable": ``None`` (the node
    is left as it is — never an equality concluded from it) and a
    :class:`RuntimeWarning` naming the limit.

    ``parities`` (``graded`` only): per slot an int parity, a
    :class:`~jacopy.core.symbolic_degree.Degree`, or ``None`` (unknown);
    a swap is performed only when its sign is decidable.

    A ``ZERO`` answer drops the items: it is given only when
    :func:`zero_admitted` (``registry``, ``item_slot``) holds for them,
    otherwise the answer is ``None`` (the node is left as it is)."""
    items = list(items)
    r = canonical_order(items, symmetry, parities=parities, table_budget=table_budget)
    if r == ZERO and not zero_admitted(items, registry, item_slot):
        return None
    return r


def canonical_order(
    items: Sequence[Expr],
    symmetry: SlotSymmetry,
    *,
    parities: Optional[Sequence[Any]] = None,
    table_budget: Optional[int] = None,
) -> Any:
    """The COMBINATORIAL canonical form behind :func:`canonical_slots`: the
    same answer, with ``ZERO`` whenever the symmetry alone forces it
    (repeated items under a sign −1), whatever the items are. Callers that
    rewrite a node use :func:`canonical_slots` (the zero there drops the
    items, so it asks the definedness and typing judgment)."""
    items = list(items)
    if len(items) != symmetry.n:
        raise ValueError(f"{len(items)} items for a {symmetry.n}-slot symmetry")
    if symmetry.kind == "group":
        return _general(items, symmetry, table_budget)
    pos = list(symmetry.slots)
    sub = [items[p] for p in pos]
    keys = [order_key(x) for x in sub]
    kind = symmetry.kind
    if kind == "graded":
        if parities is None or len(parities) != symmetry.n:
            return None
        from jacopy.core.symbolic_degree import Degree

        # a degree per slot: an int parity or a (symbolic) Degree; the
        # sign of a swap needs only the PRODUCT's parity, so one factor
        # of known even degree decides it (K-SAG gate 3 M-3)
        degs = [None if parities[p] is None else Degree.const(0) + parities[p] for p in pos]
        s = symmetry.shift

        def exponent(a: int, b: int) -> Optional[int]:
            if degs[a] is None or degs[b] is None:
                return None
            return ((degs[a] + s) * (degs[b] + s)).parity()

        def swap(a: int, b: int) -> int:
            e = exponent(a, b)
            if e is None:
                return 0  # not decidable: the sort gives up
            return symmetry.epsilon * (-1 if e else 1)

        for a in range(len(sub)):
            for b in range(a + 1, len(sub)):
                if keys[a] == keys[b] and exponent(a, a) is not None and swap(a, a) == -1:
                    return ZERO
        r = _sort_signed(sub, keys, swap)
        if r is None:
            return None  # a swap whose sign is not decidable: left as it is
        sign, order = r
        out = list(items)
        for p, k in zip(pos, order):
            out[p] = sub[k]
        return sign, out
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


#: bound on the copy permutations tried for the zero test of repeated
#: items in the general path (beyond it: no canonical form, ``None``, and a ``RuntimeWarning``)
REPEAT_BUDGET = 5040


def _general(items: List[Expr], symmetry: SlotSymmetry, table_budget: Optional[int] = None) -> Any:
    """The Butler–Portugal path: labels are the item positions, ranked by
    the structural order of the items (free labels, no dummies).

    Repeated items (K-SAG gate 3 M-4): the copies of one item get
    CONSECUTIVE ranks and every permutation ``d`` of the copies is tried
    (at most :data:`REPEAT_BUDGET`; beyond it the node is left as it
    is and a ``RuntimeWarning`` says so, as for the table budget). For the ``d`` whose copies appear in increasing rank order in
    the least item sequence, the kernel's least labelling IS that
    sequence, so the least read-back over all ``d`` is the canonical
    item sequence. The node is zero exactly when a slot symmetry of sign
    −1 fixes the item sequence; such a symmetry shows up as two ``d``
    reaching the same item sequence with opposite signs (and every such
    pair proves ``T = −T``)."""
    import itertools
    import math

    from jacopy.algorithms.perm_canon import DEFAULT_TABLE_BUDGET, SlotGroup, SlotSymmetry as _Gen, canonicalize_indices
    from jacopy.errors import JacoPyValueError

    keys = [order_key(x) for x in items]
    n = len(items)
    group = SlotGroup(n, [_Gen(perm, sign) for perm, sign in symmetry.generators])
    free = sorted(range(n), key=lambda i: (keys[i], i))
    budget = DEFAULT_TABLE_BUDGET if table_budget is None else table_budget

    def canon(labels):
        return canonicalize_indices(list(labels), group, free=free, table_budget=budget)

    classes: dict = {}
    for i, k in enumerate(keys):
        classes.setdefault(k, []).append(i)
    copies = [c for c in classes.values() if len(c) > 1]
    tries = math.prod(math.factorial(len(c)) for c in copies) if copies else 1
    if tries > REPEAT_BUDGET:
        import warnings

        # too many copy permutations to decide: left as it is (no equality is concluded from it); the overflow
        # is reported like the table budget's below, never silent (K-SAG F26 core round, mk-A6)
        warnings.warn(f"slot canonicalization skipped: the repeated items need {tries} copy permutations, more "
                      f"than REPEAT_BUDGET = {REPEAT_BUDGET}", RuntimeWarning, stacklevel=3)
        return None
    choices = itertools.product(*(itertools.permutations(c) for c in copies)) if copies else [()]
    seen: dict = {}
    best = None
    try:
        for choice in choices:
            labels = list(range(n))
            for c, perm in zip(copies, choice):
                for slot, label in zip(c, perm):
                    labels[slot] = label
            rd = canon(labels)
            if rd.sign == 0:
                return ZERO
            word = tuple(keys[i] for i in rd.indices)
            if seen.setdefault(word, rd.sign) != rd.sign:
                return ZERO  # T(items) = -T(items)
            if best is None or word < best[0]:
                best = (word, rd)
        r = best[1]
    except JacoPyValueError as exc:
        if "budget" not in str(exc):
            raise
        import warnings

        # canonical form unavailable: the node stays as it is (no equality
        # is concluded from it); the overflow is reported, never hidden
        warnings.warn(f"slot canonicalization skipped: {exc}", RuntimeWarning, stacklevel=3)
        return None
    return r.sign, [items[i] for i in r.indices]


def canonicalize_by_symmetry(node: Expr, registry: Any = None, *, table_budget: Optional[int] = None) -> Expr:
    """``node`` in canonical slot order by its family's declared
    symmetry (:func:`jacopy.core.symmetry.symmetry_of`): the node itself,
    ``Neg`` of the reordered node, or ``Integer(0)``."""
    view = symmetry_of(node, registry)
    if view is None:
        return node
    from jacopy.core.wedge import Wedge

    if isinstance(node, Wedge):
        # a wedge's factor order is THE order judgment's (K-SAG F26-O r3, K1 r3 K2: a
        # NonCommuting factor is never swapped, ``α_n ∧ α_n`` is no zero), the bare API too
        from jacopy.central.calculus.scalars import order_sorted_factors  # noqa: WPS433 - THE order judgment

        r = order_sorted_factors(view.items, view.symmetry, view.parities, registry)
        if r is None:
            return node
        if r == ZERO:
            return Integer(0)
        sign, new_items = r
        if all(a is b for a, b in zip(new_items, view.items)):
            return node if sign == 1 else Neg(node)
        out = view.rebuild(tuple(new_items))
        return out if sign == 1 else Neg(out)
    return apply_view(node, view, table_budget=table_budget, registry=registry)


def apply_view(node: Expr, view: SymmetryView, *, table_budget: Optional[int] = None, registry: Any = None) -> Expr:
    """``node`` rewritten by its symmetry view: the canonical order with
    its sign, or ``Integer(0)`` (only for defined, typed repeated items:
    :func:`zero_admitted` in ``registry``)."""
    r = canonical_slots(view.items, view.symmetry, parities=view.parities, table_budget=table_budget, registry=registry)
    if r is None:
        return node
    if r == ZERO:
        return Integer(0)
    sign, new_items = r
    if all(a is b for a, b in zip(new_items, view.items)):
        return node if sign == 1 else Neg(node)
    out = view.rebuild(tuple(new_items))
    return out if sign == 1 else Neg(out)


__all__ = ["REPEAT_BUDGET", "ZERO", "apply_view", "canonical_order", "canonical_slots", "canonicalize_by_symmetry", "zero_admitted"]
