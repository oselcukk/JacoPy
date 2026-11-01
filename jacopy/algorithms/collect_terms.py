"""
Sum-level like-term collection.

Merges structurally-equal summands into a single term with the
combined coefficient: ``x + x → 2*x``, ``2*x + 3*x → 5*x``,
``x - x → 0``. This is the narrowest slice of what
:func:`jacopy.algorithms.canonicalize.canonicalize` does, the rest
(numeric folding in Products, Power rules, sorting) lives elsewhere.

The collection itself is :func:`jacopy.algorithms.canonicalize.like_terms_sum`
(one implementation: a zero multiple ``0·x`` is kept for the typed zero
judgment, ``x − x`` vanishes for a defined ``x`` only).
"""

from __future__ import annotations

from jacopy.algorithms.base import Algorithm
from jacopy.algorithms.canonicalize import like_terms_sum
from jacopy.core.expr import Expr, Sum
from jacopy.core.fields import library_rebuild  # THE rebuild (K-SAG F26 C, KC S-3)
from jacopy.core.trust import library_instance  # THE operand class test (K-SAG F26 C, KC S-2 / M-2)


def collect_terms(expr: Expr) -> Expr:
    """Collect structurally-equal terms in every :class:`Sum` subtree.

    Traverses bottom-up. Non-Sum nodes are reassembled with collected
    children. Idempotent. A caller's subclass of a concrete library class
    is not read or collected as the library class (it is rebuilt with its
    collected children; THE gate
    :func:`jacopy.core.trust.library_rewrite_allowed`).
    """
    if expr.is_atom:
        return expr

    new_children = tuple(collect_terms(c) for c in expr.children)

    from jacopy.core.trust import library_rewrite_allowed  # noqa: WPS433

    if library_instance(expr, Sum) and library_rewrite_allowed(expr, new_children):
        return _collect_sum(new_children)
    return library_rebuild(expr, new_children)


def _collect_sum(children) -> Expr:
    # THE like-term collection (canonicalize's, without the structural sort)
    return like_terms_sum(children, sort=False)


class CollectTerms(Algorithm):
    """:class:`Algorithm` wrapper around :func:`collect_terms`."""

    def can_apply(self, expr: Expr) -> bool:
        # A Sum is a candidate whenever it has at least two children;
        # the pass is cheap enough that we don't pre-scan for actual
        # duplicates.
        for node in expr.walk():
            if library_instance(node, Sum) and len(node.children) >= 2:
                return True
        return False

    def apply(self, expr: Expr) -> Expr:
        return collect_terms(expr)
