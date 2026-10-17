"""
THE fresh-name service.

Every place that invents a name — a bound index for an α-rename, the
probe function of an extensionality step, an auxiliary section, the
placeholder of a simultaneous substitution — asks this module. There
is no second mechanism: no counters, no module state, no writes to a
caller's property registry, no fixed auxiliary names.

Contract of :func:`fresh_name`:

* **Fresh.** The result is not the name of any atom, index label or
  binder dummy reachable from ``avoid`` (through every edge of the
  node field contract: children AND slots), and not in
  ``avoid_names``.
* **Deterministic.** The result depends only on ``hint``, ``pool`` and
  the set of names to avoid — never on call history, process state or
  hash order. The same call gives the same name in every process.
* **Total.** The candidate sequence is infinite, so the service never
  runs out: ``hint``, then the ``pool`` entries, then ``hint1``,
  ``pool[0]1``, …, ``hint2``, ``pool[0]2``, ….

The typed factories that build an atom from a fresh name live with
the types they build (:mod:`jacopy.core.binding` for bound variables,
:mod:`jacopy.proof.kernel.extensionality` for generic probes) and all
draw their names from here.
"""

from __future__ import annotations

from typing import FrozenSet, Iterable, Iterator, Optional, Sequence, Set

from jacopy.core.expr import Expr


def atom_name(node: Expr) -> Optional[str]:
    """The display name of an atom: its ``name`` when it is a non-empty
    string, else its repr text (so numerals and opaque atoms are
    avoided too). ``None`` for compound nodes."""
    if not node.is_atom:
        return None
    name = getattr(node, "name", None)
    if isinstance(name, str) and name:
        return name
    return node._repr_inner()


def _index_labels(node: Expr) -> Iterable[str]:
    labels = getattr(node, "index_names", None)
    if labels is None:
        return ()
    if callable(labels):  # defensive: a method instead of a property
        labels = labels()
    return tuple(x for x in labels if isinstance(x, str))


def names_in(*exprs: Expr) -> FrozenSet[str]:
    """Every name reachable from ``exprs``: atom names (through children
    and slots of every node), string index labels (``index_names``),
    and the dummies of binders."""
    from jacopy.core.fields import edges

    out: Set[str] = set()
    stack = [e for e in exprs]
    seen: Set[int] = set()
    while stack:
        node = stack.pop()
        if not isinstance(node, Expr):
            raise TypeError(f"names_in expects Exprs, got {type(node).__name__}")
        if id(node) in seen:
            continue
        seen.add(id(node))
        name = atom_name(node)
        if name is not None:
            out.add(name)
        out.update(_index_labels(node))
        dummy = getattr(node, "dummy", None)
        if isinstance(dummy, Expr) and _is_binder(node):
            stack.append(dummy)
        stack.extend(edges(node))
    return frozenset(out)


def _is_binder(node: Expr) -> bool:
    from jacopy.core.indexed_sum import IndexedSum

    return isinstance(node, IndexedSum)


def candidates(hint: Optional[str] = None, pool: Sequence[str] = ()) -> Iterator[str]:
    """The infinite, deterministic candidate sequence of
    :func:`fresh_name` (``hint``, the pool, then numbered variants)."""
    bases = []
    for b in ([hint] if hint else []) + list(pool):
        if not isinstance(b, str) or not b:
            raise ValueError("fresh-name bases must be non-empty strings")
        if b not in bases:
            bases.append(b)
    if not bases:
        raise ValueError("fresh_name needs a hint or a non-empty pool")
    yield from bases
    k = 1
    while True:
        for b in bases:
            yield f"{b}{k}"
        k += 1


def fresh_name(
    hint: Optional[str] = None,
    *,
    avoid: Iterable[Expr] = (),
    avoid_names: Iterable[str] = (),
    pool: Sequence[str] = (),
) -> str:
    """A name not used by ``avoid`` nor listed in ``avoid_names``
    (module docstring for the contract)."""
    taken = set(names_in(*tuple(avoid)))
    for n in avoid_names:
        if not isinstance(n, str):
            raise TypeError("avoid_names must be strings")
        taken.add(n)
    for cand in candidates(hint, pool):
        if cand not in taken:
            return cand
    raise AssertionError("unreachable: the candidate sequence is infinite")  # pragma: no cover


def fresh_names(
    hints: Sequence[str],
    *,
    avoid: Iterable[Expr] = (),
    avoid_names: Iterable[str] = (),
    pool: Sequence[str] = (),
) -> tuple:
    """Several pairwise-distinct fresh names, one per hint, in order
    (each later name also avoids the earlier ones)."""
    taken = set(avoid_names)
    avoid = tuple(avoid)
    out = []
    for h in hints:
        n = fresh_name(h, avoid=avoid, avoid_names=taken, pool=pool)
        taken.add(n)
        out.append(n)
    return tuple(out)


__all__ = ["atom_name", "candidates", "fresh_name", "fresh_names", "names_in"]
