"""
Connection structure rules.

An affine connection is, BY DEFINITION, ``C^∞``-linear in its
direction slot and a derivation in its argument:

* ``∇_{fX + Y} T = f·∇_X T + ∇_Y T`` — the direction slot lives inside
  the :class:`~jacopy.central.objects.connection.CovariantOp` atom, so
  it needs its own rule (:class:`ConnectionDirectionLinearityDefinition`).
* ``∇_X (f·T) = X(f)·T + f·∇_X T`` — at TREE positions the argument
  side needs no new rule: ``∇_X`` is a degree-0 :class:`Derivation`,
  so the generic ``product_rule`` pass supplies the Leibniz split and
  the tangent rule ``∇_X f = X(f)`` finishes (verified in the
  tests). INSIDE atom slots, however, ``product_rule`` cannot reach
  (it walks children, and slot contents are not children) — the
  engine's slot protocol can, so the same Leibniz is ALSO provided as
  the engine rule :class:`ConnectionArgumentLeibnizDefinition`
  (the metric layer needs this: ``g(Z, ∇_X(f·Y))`` stalls without it).
  Both express the one canonical definition; they are confluent.
"""

from __future__ import annotations

from typing import Optional

from jacopy.algebra.derivation import Act
from jacopy.bibliography import cite
from jacopy.core.expr import Expr, Integer, Neg, Product, Rational, Sum
from jacopy.core.registry import PropertyRegistry
from jacopy.proof.expansion import Definition
from jacopy.central.calculus.scalars import is_scalar_function
from jacopy.central.objects.connection import CovariantOp


class ConnectionDirectionLinearityDefinition(Definition):
    """``∇_{fX + Y} T → f·∇_X T + ∇_Y T`` (definitional: a connection
    is ``C^∞``-linear in the direction). Also ``∇_{−X} T → −∇_X T``
    and ``∇_0 T → 0``."""

    name = "connection direction linearity: ∇_{fX+Y}T = f·∇_X T + ∇_Y T"
    source = (
        cite("DereliDogan2020", "Eq. (2.3)"),
        cite("DereliDogan2020", "Definition 3.2, Eq. (3.2)"),
    )
    anchor = Act

    def __init__(self, registry: Optional[PropertyRegistry] = None) -> None:
        self._registry = registry

    def _scalar_split(self, expr: Expr):
        from jacopy.central.calculus.scalars import scalar_split

        # THE pull-out (a zero factor stays in the slot): the direction is written first, no operand
        # is written before it, nothing is passed; a function declared NonCommuting is not pulled
        # (∇_{f_2 X} Y stays: lead decision A, KO r5 K-6)
        return scalar_split(expr, self._registry, passes=())

    def requirements(self, expr: Expr):
        """The pulled function may move and commutes with the factors of the direction written before
        it; nothing is passed (MERGE-F26-OC fix round 2, item 1). A sum, a negation and the zero move
        nothing."""
        from jacopy.central.calculus.scalars import pull_requirements

        if not (isinstance(expr, Act) and isinstance(expr.op, CovariantOp)):
            return ()
        X = expr.op.vector
        split = self._scalar_split(X)
        return () if split is None else pull_requirements(X, [split[0]], registry=self._registry, passes=(),
                                                          module=True)

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr, getattr(self, "_registry", getattr(self, "_r", None)))

    def _matches_shape(self, expr: Expr) -> bool:
        if not (isinstance(expr, Act) and isinstance(expr.op, CovariantOp)):
            return False
        X = expr.op.vector
        if isinstance(X, (Sum, Neg)):
            return True
        if X == Integer(0):
            return self._zero(expr)
        return self._scalar_split(X) is not None

    def _zero(self, expr: Expr) -> bool:
        # ∇_0 T = 0 drops T: THE multilinear zero (T typed; K-SAG MERGE2)
        from jacopy.proof.kernel.extensionality import zero_by_linearity

        return zero_by_linearity(expr.op.vector, "tangent", ((expr.arg, "any"),), self._registry)

    def rewrite(self, expr: Expr) -> Expr:
        op = expr.op
        T = expr.arg

        def nabla(direction: Expr) -> Expr:
            return Act(
                CovariantOp(
                    op.connection_name, direction, bundle=op.bundle, structure=op.structure
                ),
                T,
            )

        X = op.vector
        if X == Integer(0):
            return Integer(0)
        if isinstance(X, Sum):
            return Sum(*(nabla(c) for c in X.children))
        if isinstance(X, Neg):
            return Neg(nabla(X.arg))
        scalar, rest = self._scalar_split(X)
        return Product(scalar, nabla(rest))


class ConnectionArgumentLeibnizDefinition(Definition):
    """``∇_X (f·T) → X(f)·T + f·∇_X T`` plus additivity/negation/
    constants in the argument — the canonical connection Leibniz as an
    ENGINE rule, so it also fires inside operator-atom slots where the
    ``product_rule`` pass cannot reach (e.g. ``g(Z, ∇_X(f·Y))``).
    Confluent with the tree-position ``product_rule`` route."""

    name = "connection argument Leibniz: ∇_X(fT) = X(f)·T + f·∇_X T"
    source = (
        cite("DereliDogan2020", "Eq. (2.3)"),
        cite("DereliDogan2020", "Definition 3.2, Eq. (3.2)"),
    )
    anchor = Act

    def __init__(self, registry: Optional[PropertyRegistry] = None) -> None:
        self._registry = registry

    def _scalar_split(self, expr: Expr):
        from jacopy.central.calculus.scalars import order_passable, scalar_split

        # THE pull-out (a zero factor stays in the slot); the pulled function passes ∇_X (``f·∇_X T``):
        # THE order judgment's question for a passed factor (order_passable, a Leibniz rule; K-SAG
        # F26-KO r5 item 1), nothing else outside the slot
        split = scalar_split(expr, self._registry, passes=())
        return split if split is not None and order_passable(split[0], self._registry).admits else None

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr, getattr(self, "_registry", getattr(self, "_r", None)))

    def _matches_shape(self, expr: Expr) -> bool:
        if not (isinstance(expr, Act) and isinstance(expr.op, CovariantOp)):
            return False
        T = expr.arg
        if isinstance(T, (Sum, Neg, Integer, Rational)):
            return True
        return self._scalar_split(T) is not None

    def rewrite(self, expr: Expr) -> Expr:
        op = expr.op
        T = expr.arg
        if isinstance(T, (Integer, Rational)):
            return Integer(0)
        if isinstance(T, Sum):
            return Sum(*(Act(op, c) for c in T.children))
        if isinstance(T, Neg):
            return Neg(Act(op, T.arg))
        f, rest = self._scalar_split(T)
        return Sum(
            Product(Act(op, f), rest),
            Product(f, Act(op, rest)),
        )
