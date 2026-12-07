"""
Distributivity: turn ``A * (B + C) * D`` into ``A*B*D + A*C*D``.

Products here are non-commutative by default, so the algorithm must
preserve factor order on both sides of the sum. This is the crucial
difference from naive distributivity: expanding ``X * (Y + Z) * W``
must produce ``(X*Y*W) + (X*Z*W)``, not reorder factors.

Multiple sum factors are expanded left-to-right, expanding the first
sum factor yields a Sum whose terms still contain the remaining sum
factors, and the recursive call on each term takes care of those. This
is the ordinary multilinear expansion: ``(a+b)*(c+d)`` becomes
``a*c + a*d + b*c + b*d`` with factor order preserved everywhere.

:class:`Neg` is treated as a sign, not a distributive barrier:
``A * (-B)`` passes through the product unchanged, and ``-1 * (B + C)``
composes the way you'd expect once :func:`flatten` has flattened the
outer product.
"""

from __future__ import annotations

from typing import List, Tuple

from jacopy.algorithms.base import Algorithm, iter_pass_nodes, pass_edges, pass_scope
from jacopy.core.expr import Expr, One, Product, Sum
from jacopy.core.fields import rebuild  # THE rebuild (K-SAG F26 C, KC S-3)
from jacopy.core.trust import library_instance  # THE operand class test (K-SAG F26 C, KC S-2 / M-2)


def distribute(expr: Expr) -> Expr:
    """Fully distribute products over sums, bottom-up.

    Idempotent on results: once every Product contains no Sum factor,
    :func:`distribute` returns the input. Through EVERY edge, the
    ``rewritable_slots`` as the children (THE descent of the tree passes,
    :func:`jacopy.algorithms.base.pass_edges`; K-SAG F26-MEK item 6):
    ``ι_((a + b)·X)`` is ``ι_(a·X + b·X)``.
    """
    old = pass_edges(expr)
    if not old:
        return expr

    with pass_scope(expr):
        new_edges = tuple(distribute(e) if isinstance(e, Expr) else e for e in old)

    if library_instance(expr, Product):
        return _distribute_product(new_edges)
    from jacopy.core.wedge import Wedge

    if library_instance(expr, Wedge) and any(
        library_instance(c, Sum) for c in new_edges
    ):
        # Wedge multilinearity (sign-free): (a+b) ∧ c = a∧c + b∧c —
        # needed for SN graded
        # antisymmetry at p, q ≥ 2.
        return _distribute_wedge(new_edges)
    return rebuild(expr, new_edges)


def _distribute_wedge(factors: Tuple[Expr, ...]) -> Expr:
    """Expand the first Sum factor of a Wedge; recurse per term."""
    from jacopy.core.wedge import Wedge

    for i, f in enumerate(factors):
        if library_instance(f, Sum):
            left = factors[:i]
            right = factors[i + 1:]
            terms: List[Expr] = []
            for term in f.children:
                new_factors = list(left) + [term] + list(right)
                sub: Expr = (
                    new_factors[0]
                    if len(new_factors) == 1
                    else Wedge(*new_factors)
                )
                terms.append(distribute(sub))
            if not terms:
                # an empty Sum factor (the numeral 0): kept for the typed zero
                # judgment, as in a product (see _distribute_product)
                from jacopy.core.expr import Zero

                return Wedge(*left, Zero, *right)
            if len(terms) == 1:
                return terms[0]
            return Sum.make(*terms)
    return Wedge(*factors)


def _distribute_product(factors: Tuple[Expr, ...]) -> Expr:
    """Expand the first Sum factor; recurse on each resulting term."""
    for i, f in enumerate(factors):
        if library_instance(f, Sum):
            left = factors[:i]
            right = factors[i + 1:]
            terms: List[Expr] = []
            for term in f.children:
                new_factors = list(left) + [term] + list(right)
                if len(new_factors) == 1:
                    sub = new_factors[0]
                else:
                    sub = Product(*new_factors)
                # Recurse: `sub` may still contain Sum factors further
                # right, and `term` itself could be a Product that
                # benefits from a second sweep.
                terms.append(distribute(sub))
            if not terms:
                # f was an empty Sum (the numeral 0). Empty sums shouldn't
                # normally reach here (smart-ctor collapses them); the product
                # is kept with a 0 factor: whether it is the zero is THE typed
                # zero judgment's decision (simplify.absorb_zero_products)
                from jacopy.core.expr import Zero
                return Product(*left, Zero, *right)
            if len(terms) == 1:
                return terms[0]
            # Use Sum.make so nested Sums produced by the recursive
            # distribute() calls on multi-sum products flatten into a
            # single top-level Sum, ``(a+b)*(c+d)`` should give a
            # flat 4-term sum, not a 2-level tree.
            return Sum.make(*terms)

    if not factors:
        return One
    if len(factors) == 1:
        return factors[0]
    return Product(*factors)


class Distribute(Algorithm):
    """:class:`Algorithm` wrapper around :func:`distribute`."""

    def can_apply(self, expr: Expr) -> bool:
        for node in iter_pass_nodes(expr):
            if library_instance(node, Product):
                if any(library_instance(c, Sum) for c in node.children):
                    return True
        return False

    def apply(self, expr: Expr) -> Expr:
        return distribute(expr)
