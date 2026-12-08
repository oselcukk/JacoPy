"""
Shared algorithm interface.

An *algorithm* in jacopy is a single rewriting step: a flatten pass, a
distribute pass, a sort-product pass, a collect-terms pass. Each lives
in its own module and exposes a free function, the free function is
what callers actually use. This module gives those algorithms a
shared :class:`Algorithm` facade and a :class:`StepResult` value type
so proof-level machinery can record what each pass did.

The plan calls for ``Algorithm.can_apply``, ``Algorithm.apply``,
``Algorithm.run``. ``run`` is the recommended entry point: it returns
a :class:`StepResult` regardless of whether the step actually changed
anything, which is what a proof unroll wants.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Callable, Iterator, Tuple

from jacopy.core.expr import Expr


# --------------------------------------------------------------------- #
# THE descent of every tree pass                                         #
# --------------------------------------------------------------------- #


def pass_edges(expr: Expr) -> Tuple[Expr, ...]:
    """THE edges a tree pass of the library descends into below ``expr``
    (K-SAG F26-MEK item 6): :func:`jacopy.core.fields.edges` — the
    children, then the ``rewritable_slots``, of every node, atoms included
    (the operand of ``ι_X``, ``L_X``, ``ρ``, a sharp, a bracket of vector
    fields). A reference field, the inside of a node of opaque identity, a
    binder's bound marker and an index atom are no edges: never entered.

    ``()`` for a caller's node whose accessor fails: it is left as it is
    (nothing is rewritten below a node whose edges cannot be read); a
    LIBRARY class whose accessor fails raises (a bug, never hidden).

    Every pass reads its edges here and rebuilds with
    :func:`jacopy.core.fields.rebuild`, so no pass reaches a position
    another pass does not: a canonical form produced in a slot by one pass
    (``−(−ω(U, V))`` from the alternating order) is folded there by the
    next (the verdict of a statement no longer depends on whether the
    names happen to put it in a child or a slot)."""
    from jacopy.core.fields import edges  # noqa: WPS433

    try:
        return edges(expr)
    except Exception as exc:  # noqa: BLE001 - a caller's node whose accessor fails: left as it is
        from jacopy.core.trust import is_library_class  # noqa: WPS433
        from jacopy.proof.expansion import caller_interrupt  # noqa: WPS433 - the caller's interrupt passes

        if is_library_class(type(expr)) or caller_interrupt(exc):
            raise
        return ()


def pass_scope(expr: Expr):
    """``with pass_scope(expr):`` — THE scope a tree pass works on the edges
    of ``expr`` in (K-SAG F26-MEK item 7): below a binder (an index sum) the
    order reads the variable it binds by its binding position, not by its
    name (:class:`jacopy.core.order.in_binder`), so ``Σ_a φ(e_b, e_a)`` and
    ``Σ_z φ(e_b, e_z)`` get the same normal form. A no-op below any other
    node. Every pass descends into :func:`pass_edges` inside it."""
    from jacopy.core.order import in_binder  # noqa: WPS433

    return in_binder(expr)


def map_edges(expr: Expr, fn: Callable[[Expr], Expr]) -> Expr:
    """``expr`` with ``fn`` applied to each of its edges (:func:`pass_edges`,
    in :func:`pass_scope`), rebuilt with :func:`jacopy.core.fields.rebuild`
    (a child with the node's ``_rebuild``, a slot with its ``with_slots``; a
    caller's subclass stays in its own class). ``expr`` itself when no edge
    changed."""
    old = pass_edges(expr)
    if not old:
        return expr
    with pass_scope(expr):
        new = tuple(fn(e) if isinstance(e, Expr) else e for e in old)
    if all(a is b for a, b in zip(new, old)):
        return expr
    from jacopy.core.fields import rebuild  # noqa: WPS433

    return rebuild(expr, new)


def iter_pass_nodes(expr: Expr) -> Iterator[Expr]:
    """Pre-order: ``expr`` and every node below it through :func:`pass_edges`
    — the nodes a tree pass visits (a pass's "is there anything to do"
    gate and its size measure read the same tree the pass rewrites)."""
    stack = [expr]
    while stack:
        node = stack.pop()
        yield node
        stack.extend(e for e in reversed(pass_edges(node)) if isinstance(e, Expr))


@dataclass(frozen=True)
class StepResult:
    """Outcome of a single algorithm invocation.

    ``changed`` is computed against structural equality. A pass that
    rebuilds the tree but lands on an equal expression reports
    ``changed=False``, the fix-point driver uses this to know when to
    stop.
    """

    before: Expr
    after: Expr
    changed: bool

    @classmethod
    def unchanged(cls, expr: Expr) -> "StepResult":
        return cls(before=expr, after=expr, changed=False)

    @classmethod
    def rewrite(cls, before: Expr, after: Expr) -> "StepResult":
        return cls(before=before, after=after, changed=(before != after))


class Algorithm(ABC):
    """Base class for single-step rewriting algorithms.

    Subclasses implement :meth:`can_apply` (cheap gate) and
    :meth:`apply` (the actual rewrite). :meth:`run` combines them into
    a :class:`StepResult`. Keeping the gate separate from the rewrite
    lets callers ask "would this do anything?" without paying the
    rewrite cost.
    """

    @abstractmethod
    def can_apply(self, expr: Expr) -> bool:
        """Cheap check: would :meth:`apply` potentially rewrite ``expr``?"""

    @abstractmethod
    def apply(self, expr: Expr) -> Expr:
        """Rewrite ``expr``. May return the input unchanged."""

    def run(self, expr: Expr) -> StepResult:
        if not self.can_apply(expr):
            return StepResult.unchanged(expr)
        return StepResult.rewrite(expr, self.apply(expr))
