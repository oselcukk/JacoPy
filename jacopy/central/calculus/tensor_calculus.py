"""
Evaluation laws of ℒ and ∇ on general (q, r)-TENSORS.

The canonical definitions — the Lie and covariant derivatives are
derivations of the full contraction algebra, so on a (q, r)-tensor
``T`` evaluated on ``q`` covectors and ``r`` vectors:

    (ℒ_X T)(a₁,…,a_{q+r}) = X(T(a₁,…)) − Σᵢ T(…, ℒ_X aᵢ, …),
    (∇_X T)(a₁,…,a_{q+r}) = X(T(a₁,…)) − Σᵢ T(…, ∇_X aᵢ, …).

These fire ONLY on the mixed, non-alternating evaluation of a
REGISTERED :class:`~jacopy.central.objects.tensor.Tensor` head with
the exact arity — the form/multivector calculus keeps its own
alternating rules (whose flags are inherited, never overwritten:
the reliability-pass contract).
"""

from __future__ import annotations

from typing import Optional

from jacopy.algebra.derivation import Act
from jacopy.core.expr import Expr, Neg, Sum
from jacopy.core.multi_eval import MultiEval
from jacopy.core.registry import PropertyRegistry
from jacopy.proof.expansion import Definition
from jacopy.central.objects.tensor import Tensor
from jacopy.central.objects.connection import CovariantOp
from jacopy.central.calculus.bracket_calculus import (
    LieDerivative,
    belongs_to,
)


def _tensor_head(expr: Expr, op_type) -> Optional[tuple]:
    """``(operator, T)`` when ``expr`` is a mixed MultiEval of an
    ``op``-applied registered Tensor with matching arity."""
    if not isinstance(expr, MultiEval):
        return None
    if expr.slot_kind != "mixed":
        return None
    head = expr.head
    if not (
        isinstance(head, Act) and isinstance(head.op, op_type)
    ):
        return None
    T = head.arg
    if not isinstance(T, Tensor):
        return None
    if T.upper + T.lower != expr.arity:
        return None
    return head.op, T


class TensorLieEvalDefinition(Definition):
    """``(ℒ_X T)(a₁,…) → ρ(X)(T(a₁,…)) − Σᵢ T(…, ℒ_X aᵢ, …)`` — the
    canonical evaluation law of the Lie derivative on a (q,r)-tensor.
    Slot-agnostic: the same ``ℒ_X`` acts in covector and
    vector slots (the intrinsic rules then turn ``ℒ_X Y`` into
    ``[X, Y]``).

    Parametrized by its :class:`BracketCalculus` (default: the
    tangent ``CARTAN_TM``): the rule fires ONLY on ``ℒ`` operators
    of THAT calculus and its scalar term uses the calculus' genuine
    anchor — a foreign calculus' ``ℒ^A`` stays inert instead of
    being unrolled with the wrong (anchorless) formula."""

    anchor = MultiEval

    def __init__(
        self,
        registry: Optional[PropertyRegistry] = None,
        *,
        calculus=None,
    ) -> None:
        if calculus is None:
            from jacopy.central.tangent.exterior import (
                CARTAN_TM,
            )

            calculus = CARTAN_TM
        self._registry = registry
        self._calc = calculus
        from jacopy.central.calculus.bracket_calculus import _structure_ownership

        owner, identity = _structure_ownership(calculus)
        if owner is not None:
            self.owner = owner
            self.identity = (type(self).__name__, identity)
        self.name = (
            f"tensor Lie evaluation ({calculus.name}): "
            "(ℒ_X T)(a…) = ρ(X)(T(a…)) − Σ T(…, ℒ_X aᵢ, …)"
        )

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr, getattr(self, "_registry", getattr(self, "_r", None)))

    def _matches_shape(self, expr: Expr) -> bool:
        found = _tensor_head(expr, LieDerivative)
        return (
            found is not None
            and belongs_to(found[0], self._calc)
        )

    def rewrite(self, expr: Expr) -> Expr:
        op, T = _tensor_head(expr, LieDerivative)
        X = op.vector
        args = expr.args
        terms = [
            Act(
                self._calc.anchor(X),
                MultiEval(
                    T,
                    *args,
                    alternating=False,
                    slot_kind="mixed",
                ),
            )
        ]
        for i, a in enumerate(args):
            replaced = (
                args[:i] + (Act(op, a),) + args[i + 1 :]
            )
            terms.append(
                Neg(
                    MultiEval(
                        T,
                        *replaced,
                        alternating=False,
                        slot_kind="mixed",
                    )
                )
            )
        return Sum(*terms)


class TensorCovariantEvalDefinition(Definition):
    """``(∇_X T)(a₁,…) → X(T(a₁,…)) − Σᵢ T(…, ∇_X aᵢ, …)`` — the
    canonical evaluation law of the covariant derivative on a
    (q,r)-tensor."""

    name = (
        "tensor covariant evaluation: (∇_X T)(a…) = X(T(a…)) − "
        "Σ T(…, ∇_X aᵢ, …)"
    )
    anchor = MultiEval

    def __init__(
        self, registry: Optional[PropertyRegistry] = None
    ) -> None:
        self._registry = registry

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr, getattr(self, "_registry", getattr(self, "_r", None)))

    def _matches_shape(self, expr: Expr) -> bool:
        from jacopy.central.objects.kind import kind_of

        found = _tensor_head(expr, CovariantOp)
        # the direction is a vector by THE typing (T2a K3: ∇_f T unfolded)
        return found is not None and kind_of(found[0].vector, self._registry).kind == "vector"

    def rewrite(self, expr: Expr) -> Expr:
        op, T = _tensor_head(expr, CovariantOp)
        X = op.vector
        args = expr.args
        terms = [
            Act(
                X,
                MultiEval(
                    T,
                    *args,
                    alternating=False,
                    slot_kind="mixed",
                ),
            )
        ]
        for i, a in enumerate(args):
            replaced = (
                args[:i] + (Act(op, a),) + args[i + 1 :]
            )
            terms.append(
                Neg(
                    MultiEval(
                        T,
                        *replaced,
                        alternating=False,
                        slot_kind="mixed",
                    )
                )
            )
        return Sum(*terms)
