"""
The read-only walker.

An expression tree has two kinds of edges:

* ``children`` — the structural edges every node exposes
  (:attr:`~jacopy.core.expr.Expr.children`, rebuilt with
  :meth:`~jacopy.core.expr.Expr._rebuild`);
* ``rewritable_slots`` — the expressions a node carries in private
  slots (the vector of ``ι_X``, the multivector of ``ι_P``, the
  sections of an algebroid bracket, the metric of a Hodge star …),
  rebuilt with ``with_slots(*subs)``. Atoms and compound nodes alike
  may carry slots (the node field contract,
  :mod:`jacopy.core.fields`); without the slot edges a walk stops at
  the operator and never sees ``X`` inside ``ι_X``.

:func:`iter_nodes` walks both (slots optional), pre-order, lazily, and
never rebuilds anything. It yields nodes only: a binder's bound dummy
(:class:`~jacopy.core.indexed_sum.IndexedSum`) is metadata, not a
node, exactly as in :meth:`~jacopy.core.expr.Expr.walk`.

Substitution is a SEPARATE operation and stays one:
:meth:`~jacopy.core.expr.Expr.substitute_atom` walks the same edges and
rebuilds; inside a binder it is capture-avoiding
(:func:`jacopy.core.binding.substitute`); the walker only reads. The
conformance test (``tests/test_traverse.py``) checks every node class
by protocol: ``_rebuild(children)`` and ``with_slots(*slots)`` return
an equal node with the same metadata, and a renamed leaf is reached
through children and slots alike.
"""

from __future__ import annotations

from typing import Callable, Iterator, Tuple

from jacopy.core.expr import Expr
from jacopy.core.fields import edges as _edges, slots_of  # one definition of a node's edges


def iter_nodes(expr: Expr, *, slots: bool = True) -> Iterator[Expr]:
    """Pre-order, lazy, read-only traversal: ``expr`` itself, then
    every descendant through ``children`` and — with ``slots=True``
    (the default) — through the ``rewritable_slots`` of every node
    (:func:`jacopy.core.fields.edges`)."""
    if not isinstance(expr, Expr):
        raise TypeError("iter_nodes expects an Expr")
    stack = [expr]
    while stack:
        node = stack.pop()
        yield node
        out = _edges(node) if slots else tuple(node.children)
        stack.extend(reversed(out))


def iter_atoms(expr: Expr, *, slots: bool = True) -> Iterator[Expr]:
    """The leaves of :func:`iter_nodes`: nodes with no children and
    (with ``slots=True``) no slots."""
    for node in iter_nodes(expr, slots=slots):
        if node.is_atom and not (slots and slots_of(node)):
            yield node


def contains(expr: Expr, target: Expr, *, slots: bool = True) -> bool:
    """True when ``target`` occurs in ``expr`` (structural equality),
    through children and — by default — slots."""
    return any(node == target for node in iter_nodes(expr, slots=slots))


#: ``(site, rebuild)``: a rewrite site and the function that rebuilds the
#: WHOLE expression with that site replaced
Site = Tuple[Expr, Callable[[Expr], Expr]]


def iter_sites(expr: Expr, *, scopes: bool = False) -> Iterator:
    """THE rewrite-site traversal (K-SAG lane A, J-015): every node of
    ``expr`` as a ``(site, rebuild)`` pair, in the expansion engine's
    order — each edge (children left to right, then the
    ``rewritable_slots``; :func:`jacopy.core.fields.edges`) fully, then the
    node itself: post-order, leftmost-innermost first. ``rebuild(new)``
    is ``expr`` with that occurrence of ``site`` replaced by ``new``,
    rebuilt edge by edge with :func:`jacopy.core.fields.rebuild` (the
    node's own ``_rebuild`` / ``with_slots``).

    The one source of "where can a rule fire": the engine's
    ``expand_once`` takes the first site a rule fires at, the proof
    search takes every (site, firing) pair, the chain replay the first
    site a recorded step applies at. Lazy and read-only until a
    ``rebuild`` is called. With ``scopes=True`` each item is
    ``(site, rebuild, bound)``: ``bound`` the dummies of the binders
    enclosing the site, innermost last (what a firing there must not
    capture); with ``scopes="binders"`` the binder NODES themselves (their
    ranges too: what a rule asks of a label bound outside its site,
    :func:`jacopy.core.binding.enclosing_range`)."""
    if not isinstance(expr, Expr):
        raise TypeError("iter_sites expects an Expr")
    sites = _sites(expr, scopes == "binders")
    if scopes:
        return sites
    return ((site, rebuild) for site, rebuild, _ in sites)


class _Rebuild:
    """``rebuild(new)`` for one site: the chain of (parent, its edges,
    index) frames from the site up to the root, applied on call only."""

    __slots__ = ("_frame",)

    def __init__(self, frame) -> None:
        self._frame = frame

    def __call__(self, new: Expr) -> Expr:
        from jacopy.core.fields import rebuild

        frame = self._frame
        while frame is not None:
            frame, parent, es, i = frame
            new = rebuild(parent, es[:i] + (new,) + es[i + 1:])
        return new


def _sites(expr: Expr, binders: bool = False):
    # iterative post-order (an explicit stack: no generator chain whose
    # cost grows with the depth of each yielded site); ``bound`` is the
    # tuple of dummies (``binders``: of binder nodes) enclosing the site,
    # innermost last
    from jacopy.core.binding import is_binder
    from jacopy.core.fields import edges

    stack = [(expr, None, False, ())]
    while stack:
        node, frame, done, bound = stack.pop()
        if done:
            yield node, _Rebuild(frame), bound
            continue
        es = edges(node)
        stack.append((node, frame, True, bound))
        inner = bound + ((node if binders else node.dummy),) if is_binder(node) else bound
        for i in range(len(es) - 1, -1, -1):
            stack.append((es[i], (frame, node, es, i), False, inner))


__all__ = ["iter_nodes", "iter_atoms", "contains", "slots_of", "iter_sites", "Site"]
