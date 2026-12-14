"""
Associativity: flatten nested sums and products.

``Sum`` and ``Product`` are n-ary but expressions built via direct
constructors (especially by rewrite rules) can carry nested shapes like
``Sum(Sum(x, y), z)``. The smart constructors ``Sum.make`` and
``Product.make`` already flatten, but rewrite passes that build trees
positionally, :func:`replace_at`, hand-built patterns, substitutions
that preserve rhs structure, leave nesting in place. :func:`flatten`
is the explicit pass that normalizes that nesting without touching
anything else.

Bottom-up; idempotent. Singleton sums collapse to their element;
empty sums become :data:`Zero`, empty products :data:`One`. Neg and
Power aren't associative in the relevant sense and are traversed
transparently.
"""

from __future__ import annotations

from typing import List

from jacopy.algorithms.base import Algorithm, iter_pass_nodes, pass_edges, pass_scope
from jacopy.core.expr import Expr, One, Product, Sum, Zero
from jacopy.core.fields import rebuild  # THE rebuild (K-SAG F26 C, KC S-3)
from jacopy.core.trust import library_instance  # THE operand class test (K-SAG F26 C, KC S-2 / M-2)


def flatten(expr: Expr) -> Expr:
    """Return ``expr`` with nested Sums and Products flattened.

    Idempotent and structure-preserving otherwise: a node without edges
    passes through, every other node is rebuilt with its flattened edges —
    the children and the ``rewritable_slots`` alike (THE descent of the
    tree passes, :func:`jacopy.algorithms.base.pass_edges`; K-SAG F26-MEK
    item 6: ``ι_((a·(b·c))·X)`` is flattened as ``(a·(b·c))·X`` is).
    """
    old = pass_edges(expr)
    if not old:
        return expr

    with pass_scope(expr):
        new_edges = tuple(flatten(e) if isinstance(e, Expr) else e for e in old)

    if library_instance(expr, Sum):
        return _flatten_sum(new_edges)
    if library_instance(expr, Product):
        return _flatten_product(new_edges)
    return rebuild(expr, new_edges)


def _flatten_sum(children) -> Expr:
    flat: List[Expr] = []
    for c in children:
        if library_instance(c, Sum):
            flat.extend(c.children)
        else:
            flat.append(c)
    if not flat:
        return Zero
    if len(flat) == 1:
        return flat[0]
    return Sum(*flat)


def _flatten_product(children) -> Expr:
    flat: List[Expr] = []
    for c in children:
        if library_instance(c, Product):
            flat.extend(c.children)
        else:
            flat.append(c)
    if not flat:
        return One
    if len(flat) == 1:
        return flat[0]
    return Product(*flat)


class Flatten(Algorithm):
    """:class:`Algorithm` wrapper around :func:`flatten` for proof unroll."""

    def can_apply(self, expr: Expr) -> bool:
        for node in iter_pass_nodes(expr):
            if library_instance(node, (Sum, Product)):
                for c in node.children:
                    if type(c) is type(node):
                        return True
        return False

    def apply(self, expr: Expr) -> Expr:
        return flatten(expr)
