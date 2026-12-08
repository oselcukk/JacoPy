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

from typing import Callable, FrozenSet, Iterable, Iterator, Optional, Sequence, Set

from jacopy.core.expr import Expr
from jacopy.errors import JacoPyTypeError, JacoPyValueError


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
    """Every name reachable from ``exprs`` through their IDENTITY graph
    (:func:`jacopy.core.fields.iter_identity_nodes`: children, slots,
    references and identity payload of every node): atom names, string
    index labels (``index_names``), binder dummies and the names a
    binder's explicit range lists (occurrences of variables too:
    :func:`jacopy.core.index.listed_names`)."""
    from jacopy.core.fields import iter_identity_nodes
    from jacopy.core.index import listed_names
    from jacopy.errors import JacoPyTypeError

    out: Set[str] = set()
    for e in exprs:
        if not isinstance(e, Expr):
            raise JacoPyTypeError(f"names_in expects Exprs, got {type(e).__name__}")
        for node in iter_identity_nodes(e):
            name = atom_name(node)
            if name is not None:
                out.add(name)
            out.update(_index_labels(node))
            dummy = getattr(node, "dummy", None)
            if isinstance(dummy, Expr) and _is_binder(node):
                name = atom_name(dummy)
                if name is not None:
                    out.add(name)
                out.update(_index_labels(dummy))
                out.update(listed_names(node.range_))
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
            raise JacoPyValueError("fresh-name bases must be non-empty strings")
        if b not in bases:
            bases.append(b)
    if not bases:
        raise JacoPyValueError("fresh_name needs a hint or a non-empty pool")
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
            raise JacoPyTypeError("avoid_names must be strings")
        taken.add(n)
    for cand in candidates(hint, pool):
        if cand not in taken:
            return cand
    raise JacoPyValueError("unreachable: the candidate sequence is infinite")  # pragma: no cover


#: how many candidates :func:`fresh_unclaimed_name` builds and tests against
#: a registry's class and predicate declarations before it gives up avoiding
#: them (a declaration answering for every candidate cannot be avoided)
PREDICATE_SCAN_LIMIT = 64

#: the second candidate family of :func:`fresh_unclaimed_name` (tried only
#: when class or predicate declarations answer for the first one)
FALLBACK_BASES = ("p", "q", "s", "t", "u", "v", "w", "z")


def fresh_unclaimed_name(
    hint: Optional[str] = None,
    *,
    avoid: Iterable[Expr] = (),
    avoid_names: Iterable[str] = (),
    registry=None,
    pool: Sequence[str] = (),
    make: Optional[Callable[[str], Expr]] = None,
) -> str:
    """:func:`fresh_name` that ALSO avoids every name a property
    registry has an exact declaration about
    (:meth:`~jacopy.core.registry.PropertyRegistry.claimed_names`: raw
    records, whatever strict mode or an ``axioms()`` whitelist hides). The
    name of an auxiliary object a library helper declares in a CALLER's
    registry: it can never be one of the caller's own symbols, declared or
    used, so an idempotent re-declaration can never alias them (J-013 /
    K3-1). ``avoid_names`` as for :func:`fresh_name`.

    ``make`` builds the atom the name will become (``ProbeFunction``, a
    section of a bundle): a candidate whose atom a class or predicate
    declaration answers for (``registry.all_for`` is not empty; a predicate
    that raises answers too) is skipped as well (K-SAG F25G4 K4 K-1: a
    predicate can test a NAME, ``name.startswith("f")``). Total: after
    :data:`PREDICATE_SCAN_LIMIT` such candidates per family the first name-unclaimed
    candidate is returned, and the certificate of the minted object (THE
    judge, :mod:`jacopy.proof.kernel.extensionality`) refuses it with the
    declaration as its reason — a declaration answering for every
    candidate (a class declaration, a predicate matching all of them)
    leaves no generic object to mint. The search tries the caller's
    candidate family, then :data:`FALLBACK_BASES`. Not recorded as a read."""
    taken = set(names_in(*tuple(avoid)))
    for n in avoid_names:
        if not isinstance(n, str):
            raise JacoPyTypeError("avoid_names must be strings")
        taken.add(n)
    if registry is not None:
        taken |= registry.claimed_names()
    first = None
    # the caller's own family first (hint, pool, numbered variants), then the
    # fallback family: a name-testing predicate that claims the whole first
    # family (every name starting with the hint) does not claim them all
    for family in ((hint, pool), (None, FALLBACK_BASES)):
        tested = 0
        for cand in candidates(*family):
            if cand in taken:
                continue
            if make is None or registry is None:
                return cand
            if first is None:
                first = cand
            if not _answered_for(registry, make(cand)):
                return cand
            tested += 1
            if tested >= PREDICATE_SCAN_LIMIT:
                break
    return first


def _answered_for(registry, atom: Expr) -> bool:
    """Does a declaration of ``registry`` answer for ``atom`` (a fresh atom:
    only a class or a predicate declaration can)? Unrecorded."""
    try:
        return atom in registry  # the store's own visibility question (all_for, unrecorded)
    except Exception as exc:  # noqa: BLE001 - a predicate that cannot answer may claim the atom
        from jacopy.proof.expansion import caller_interrupt  # noqa: WPS433 - the caller's interrupt passes

        if caller_interrupt(exc):
            raise
        return True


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


__all__ = ["atom_name", "candidates", "fresh_name", "fresh_names", "fresh_unclaimed_name", "names_in"]
