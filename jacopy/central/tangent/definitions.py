"""
Definitional engine rules for connections on functions and frame duality.

Two expansion rules for nodes that the object layer builds but
deliberately leaves inert:

* :class:`CovariantScalarActionDefinition` — ``∇_X f = X(f)`` on the
  tangent bundle: the covariant derivative of a scalar
  function is the directional derivative. Combined with the graded
  Leibniz pass this closes the module property
  ``∇_X(f·T) = X(f)·T + f·∇_X T`` as a theorem.
* :class:`FrameDualityDefinition` — ``⟨e^a, e_b⟩ = δ^a_b``:
  the duality pairing of a coframe field against a frame field of
  the *same* frame evaluates to the Kronecker delta (``1`` on equal
  labels, symbolic ``δ^a_b`` otherwise).

Both are **definitional** rules in the sense of the definition
policy: they unfold canonical definitions and are always on in the
tangent engine.

Scalar recognition
------------------

``∇_X f = X(f)`` must fire on *functions only* — ``∇_X Y`` (a vector)
and ``∇_X ω`` (a form) share degree bookkeeping but are genuine
covariant derivatives. Degree 0 alone cannot distinguish a function
from a vector field result, so :func:`is_scalar_function` implements a
conservative structural check: registered scalar symbols, numeric
literals, pairings/multi-evaluations (always scalars), degree-0
derivations applied to scalar functions, and sums/products/negations
thereof. Anything unrecognized is left inert — soundness over
completeness.

On a general algebroid the rule becomes ``∇_u f = ρ_E(u)(f)``; the
anchor wiring lives in the algebroid layer, so this rule only fires for
connections living on a tangent bundle.
"""

from __future__ import annotations
from jacopy.core.trust import same_bundle as _same_bundle_id
from jacopy.core.trust import is_tangent_bundle

from typing import Optional

from jacopy.algebra.derivation import Act, Derivation, degree_of
from jacopy.core.expr import Expr, Integer, Neg, Product, Rational, Sum, Symbol
from jacopy.core.multi_eval import MultiEval
from jacopy.core.pairing import Pairing, pairing_roles
from jacopy.core.registry import PropertyRegistry
from jacopy.core.symbolic_degree import Degree
from jacopy.proof.expansion import Definition
from jacopy.central.calculus.scalars import is_scalar_function  # noqa: F401  (re-export)
from jacopy.central.objects.connection import CovariantOp
from jacopy.central.objects.frame import (
    CoframeField,
    FrameField,
    frame_of,
    kronecker_delta,
)
from jacopy.proof.result import ProofResult, prove as _kernel_prove, prover


class CovariantScalarActionDefinition(Definition):
    """``∇_X f → X(f)`` for a scalar function ``f`` (tangent bundle).

    The canonical definition of the connection's action on functions:
    on ``TM`` the anchor is the identity, so the covariant derivative
    of a function is the directional derivative. Fires only when the
    operand is certainly a scalar function (see
    :func:`is_scalar_function`) and the connection lives on a tangent
    bundle (the algebroid case ``∇_u f = ρ_E(u)(f)`` lives in
    the algebroid layer).
    """

    name = "connection on functions: ∇_X f = X(f)"
    anchor = Act

    def __init__(self, registry: Optional[PropertyRegistry] = None) -> None:
        self._registry = registry

    def matches(self, expr: Expr) -> bool:
        # positive typing (K-SAG F25G, lane T): the rule fires only on a TYPED
        # site — asked after the (cheap) shape test, where the rule would fire
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr, getattr(self, "_registry", None))

    def _matches_shape(self, expr: Expr) -> bool:
        return (
            isinstance(expr, Act)
            and isinstance(expr.op, CovariantOp)
            and is_tangent_bundle(expr.op.bundle)
            and is_scalar_function(expr.arg, self._registry)
        )

    def rewrite(self, expr: Expr) -> Expr:
        return Act(expr.op.vector, expr.arg)


class FrameDualityDefinition(Definition):
    """``⟨e^a, e_b⟩ → δ^a_b`` for a coframe/frame pair of the same
    frame.

    Fires on a :class:`Pairing` whose form slot is a
    :class:`CoframeField` and whose vector slot is a
    :class:`FrameField` of the SAME frame: its name, its bundle and its
    index base (a frame's identity,
    :func:`~jacopy.central.objects.frame.frame_of`; the duality holds
    between a frame and its own dual coframe, and ``frame("e")`` and
    ``frame("e", index_base=0)`` are two frames). Equal index labels give
    ``1``; distinct labels give the symbolic ``δ^a_b`` (fixed-index
    reading — see :func:`~jacopy.central.objects.frame.kronecker_delta`).
    """

    name = "frame duality: ⟨e^a, e_b⟩ = δ^a_b"
    anchor = Pairing

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr)

    @staticmethod
    def _roles(expr: Expr):
        # the coframe slot by ROLE (pairing_roles), never by position
        return pairing_roles(expr, lambda x: isinstance(x, CoframeField)) if isinstance(expr, Pairing) else None

    def _matches_shape(self, expr: Expr) -> bool:
        roles = self._roles(expr)
        if roles is None:
            return False
        co, field = roles
        # THE frame identity test: e_b of the coframe's OWN frame, read from the coframe field (frame_of: name,
        # bundle and index base — never rebuilt from the name and the bundle, which is the frame of base 1)
        return isinstance(field, FrameField) and frame_of(co).owns(field)

    def rewrite(self, expr: Expr) -> Expr:
        co, field = self._roles(expr)
        return kronecker_delta(co.index, field.index)


# --------------------------------------------------------------------- #
# Theorems closed by these rules                                        #
# --------------------------------------------------------------------- #


def _engine(registry: Optional[PropertyRegistry]):
    # Late import: engine.py aggregates rules from this module.
    from jacopy.central.tangent.tangent_expansion import tangent_engine

    return tangent_engine(registry=registry)


@prover()
def prove_covariant_scalar_action(conn, X: Expr, f: Expr, *, registry=None):
    """Prove ``∇_X f = X(f)`` (definitional; closes in one rewrite)."""
    from jacopy.proof.strategies import ExpandAndSimplify

    return _kernel_prove(conn(X, f), Act(X, f), method=ExpandAndSimplify(), registry=registry, engine=_engine(registry))


@prover()
def prove_covariant_leibniz(conn, X: Expr, f: Expr, T: Expr, *, registry=None):
    """Prove the module property ``∇_X(f·T) = X(f)·T + f·∇_X T``.

    A theorem: the graded Leibniz pass (``∇_X`` is a degree-0
    derivation) splits the product, and the definitional rule turns
    ``∇_X f`` into ``X(f)``. Works for any tensor-like ``T`` — the
    inert ``∇_X T`` survives untouched on both sides.
    """
    from jacopy.proof.strategies import ExpandAndSimplify

    lhs = conn(X, Product(f, T))
    rhs = Sum(Product(Act(X, f), T), Product(f, conn(X, T)))
    return _kernel_prove(lhs, rhs, method=ExpandAndSimplify(), registry=registry, engine=_engine(registry))


@prover()
def prove_frame_duality(fr, upper, lower, *, registry=None):
    """Prove ``⟨e^a, e_b⟩ = δ^a_b`` for a frame (definitional)."""
    from jacopy.proof.strategies import ExpandAndSimplify

    return _kernel_prove(fr.pairing(upper, lower), kronecker_delta(upper, lower), method=ExpandAndSimplify(), registry=registry, engine=_engine(registry))
