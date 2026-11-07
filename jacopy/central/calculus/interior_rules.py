"""
Slot-insertion rules for the interior product ``ι_X``.

The canonical definition ``(ι_X ω)(Y_1, …, Y_{p−1}) := ω(X, Y_1, …)``
as engine rules — calculus-independent (no anchor or bracket is
involved, so these are NOT scoped to a :class:`BracketCalculus`):

* :class:`InteriorActDefinition` — the degenerate degrees, directly on
  the ``Act`` node: ``ι_X f = 0`` for a 0-form and ``ι_X ω = ⟨ω, X⟩``
  for a 1-form (the contraction of a 1-form *is* the pairing).
* :class:`InteriorEvalDefinition` — the evaluation shapes:
  ``⟨ι_X ω, Y⟩ → ω(X, Y)`` (2-forms) and
  ``(ι_X ω)(Y_1, …, Y_k) → ω(X, Y_1, …, Y_k)`` in general. Concrete
  degrees must match the slot count; a symbolic degree is
  caller-asserted (same arity policy as the intrinsic ``d``).
"""

from __future__ import annotations

from typing import Optional

from jacopy.algebra.derivation import Act, degree_of
from jacopy.core.expr import Expr, Integer
from jacopy.core.multi_eval import MultiEval
from jacopy.core.pairing import Pairing, pairing_roles
from jacopy.core.registry import PropertyRegistry
from jacopy.core.symbolic_degree import Degree
from jacopy.proof.expansion import Definition
from jacopy.central.calculus.bracket_calculus import _evaluate


def _interior_cls():
    # Late import: the objects layer must stay importable without the
    # calculus layer.
    from jacopy.central.objects.interior import Interior

    return Interior


class InteriorActDefinition(Definition):
    """``ι_X f → 0`` (0-forms) and ``ι_X ω → ⟨ω, X⟩`` (1-forms)."""

    name = "interior product: ι_X f = 0, ι_X ω = ⟨ω, X⟩ (deg 0 / 1)"
    anchor = Act

    def __init__(self, registry: Optional[PropertyRegistry] = None) -> None:
        self._registry = registry

    def _arg_degree(self, omega: Expr) -> Optional[int]:
        try:
            return degree_of(omega, self._registry).as_int()
        except ValueError:
            return None

    def matches(self, expr: Expr) -> bool:
        # positive typing (K-SAG F25G, lane T): the rule fires only on a TYPED
        # site — asked after the (cheap) shape test, where the rule would fire
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr, getattr(self, "_registry", None))

    def _matches_shape(self, expr: Expr) -> bool:
        Interior = _interior_cls()
        if not (isinstance(expr, Act) and isinstance(expr.op, Interior)):
            return False
        p = self._arg_degree(expr.arg)
        if p == 0:
            # ι_X f = 0 drops f: only for f TYPED a function by THE slot typing
            # of the zero judgment (not 0^(−1), not 0·⟨α,β⟩; K-SAG MERGE2)
            from jacopy.proof.kernel.extensionality import typed_value

            return typed_value(expr.arg, "function", self._registry)
        return p == 1

    def rewrite(self, expr: Expr) -> Expr:
        p = self._arg_degree(expr.arg)
        if p == 0:
            return Integer(0)
        return Pairing(expr.arg, expr.op.vector)


class InteriorEvalDefinition(Definition):
    """Slot insertion under evaluation: ``(ι_X ω)(Y…) → ω(X, Y…)``."""

    name = "interior product evaluation: (ι_X ω)(Y_1,…,Y_k) = ω(X, Y_1,…,Y_k)"
    anchor = (Pairing, MultiEval)

    def __init__(self, registry: Optional[PropertyRegistry] = None) -> None:
        self._registry = registry

    def _is_interior_act(self, head: Expr) -> bool:
        Interior = _interior_cls()
        return isinstance(head, Act) and isinstance(head.op, Interior)

    def _arg_degree(self, omega: Expr) -> Optional[int]:
        try:
            return degree_of(omega, self._registry).as_int()
        except ValueError:
            return None

    def matches(self, expr: Expr) -> bool:
        # positive typing (K-SAG F25G, lane T): the rule fires only on a TYPED
        # site — asked after the (cheap) shape test, where the rule would fire
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr, getattr(self, "_registry", None))

    def _covariant_rank(self, omega: Expr) -> Optional[int]:
        """``r`` when THE typing says ``omega`` is a ``(0, r)`` tensor (no
        contravariant slot: ι_X T = T(X, ·) inserts into its first slot, the
        convention of :func:`~jacopy.central.objects.kind.kind_of`); ``None``
        otherwise — a mixed ``(q, r)`` tensor's slot order is its own
        convention and stays inert (K-SAG F25-4 T5, F25G3 K3 M-4)."""
        from jacopy.central.objects.kind import kind_of  # noqa: WPS433

        k = kind_of(omega, self._registry)
        if k.kind == "tensor" and k.signature is not None and k.signature[0] == 0:
            return k.signature[1]
        return None

    def _matches_shape(self, expr: Expr) -> bool:
        if isinstance(expr, Pairing):
            # the ι-headed slot by ROLE, never by position (pairing_roles)
            roles = pairing_roles(expr, self._is_interior_act)
            if roles is None:
                return False
            head = roles[0]
            return self._arg_degree(head.arg) == 2 or self._covariant_rank(head.arg) == 2
        if isinstance(expr, MultiEval):
            if not self._is_interior_act(expr.head):
                return False
            r = self._covariant_rank(expr.head.arg)
            if r is not None:
                return r == expr.arity + 1
            p = self._arg_degree(expr.head.arg)
            if p is None:
                # a SYMBOLIC degree k (K-SAG F25-T4): slot insertion
                # (ι_X ω)(Y…) = ω(X, Y…) holds at EVERY degree (both sides
                # the (k − 1 − n)-form of THE typing), so nothing is assumed —
                # no degree is read from the arity. An undeclared ω is no typed
                # site (typed_site) and stays inert.
                from jacopy.central.objects.kind import kind_of  # noqa: WPS433

                k = kind_of(expr.head.arg, self._registry)
                return k.kind == "form" and isinstance(k.degree, Degree) and k.concrete_degree is None
            return p == expr.arity + 1
        return False

    def rewrite(self, expr: Expr) -> Expr:
        if isinstance(expr, Pairing):
            head, Y = pairing_roles(expr, self._is_interior_act)
            return _evaluate(head.arg, (head.op.vector, Y))
        omega = expr.head.arg
        X = expr.head.op.vector
        # Flags are INHERITED from the node being unrolled (same policy
        # as the intrinsic d/L rules); ``_evaluate`` further refuses to
        # mark a non-alternating head (d of a non-skew calculus)
        # alternating.
        return _evaluate(
            omega,
            (X,) + expr.args,
            slot_kind=expr.slot_kind,
        )


class InteriorVectorLinearityDefinition(Definition):
    """``ι_{f·X + Y} → f·ι_X + ι_Y`` at the ``Act`` level — the
    interior product is tensorial in its vector slot (the
    Poisson double's ``ι_{fV}(dω)`` shapes sit unevaluated inside
    π-slots and need the operator-level split)."""

    anchor = Act

    def __init__(self, registry=None) -> None:
        self._registry = registry
        self.name = (
            "interior vector linearity: ι_{fX+Y} = f·ι_X + ι_Y"
        )

    def _split(self, vec, arg):
        from jacopy.core.expr import Integer, Neg, Product, Sum
        from jacopy.central.calculus.scalars import (
            is_pullable_scalar,
        )

        if isinstance(vec, (Sum, Neg)):
            return True
        if isinstance(vec, Product) and len(vec.children) >= 2:
            # a numeral 0 stays in the slot (the zero vector, judged by the
            # multilinear zero), never pulled out as a scalar (K-SAG MERGE2);
            # the pulled factor passes the form (``ι_{f·X} α = ⟨α, f·X⟩``)
            pulled = [c for c in vec.children if is_pullable_scalar(c, self._registry, passes=(arg,))]
            return bool(pulled) and len(pulled) < len(vec.children)
        return False

    def matches(self, expr: Expr) -> bool:
        # positive typing (K-SAG F25G, lane T): the rule fires only on a TYPED
        # site — asked after the (cheap) shape test, where the rule would fire
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr, getattr(self, "_registry", None))

    def _matches_shape(self, expr) -> bool:
        from jacopy.core.expr import Integer
        from jacopy.central.objects.interior import Interior

        if not (isinstance(expr, Act) and isinstance(expr.op, Interior)):
            return False
        vec = expr.op.vector
        if vec == Integer(0):
            # ι_0 x = 0 drops x: THE multilinear zero (x typed; K-SAG MERGE2)
            from jacopy.proof.kernel.extensionality import zero_by_linearity

            return zero_by_linearity(vec, "tangent", ((expr.arg, "any"),), self._registry)
        return self._split(vec, expr.arg)

    def requirements(self, expr):
        """A pulled factor may move, commutes with every factor of the vector
        written before it, and passes the FORM: ``ι_{f·X} α`` is
        ``⟨α, f·X⟩`` (THE written order of an evaluation, form first; K-SAG
        F26-KO r4 M-2 and r5 S-1, lead decision A: ``ι_{f·X} α_n =
        f·ι_X α_n`` is no permission). A sum, a negation, the zero vector move
        nothing."""
        from jacopy.core.expr import Product
        from jacopy.central.calculus.scalars import is_pullable_scalar, pull_requirements

        vec = expr.op.vector
        if not (isinstance(vec, Product) and len(vec.children) >= 2):
            return ()
        scalars = [c for c in vec.children if is_pullable_scalar(c, self._registry, passes=(expr.arg,))]
        return pull_requirements(vec, scalars, registry=self._registry, passes=(expr.arg,), module=True)

    def rewrite(self, expr):
        from jacopy.core.expr import Integer, Neg, Product, Sum
        from jacopy.central.calculus.scalars import (
            is_pullable_scalar,
        )
        from jacopy.central.objects.interior import Interior

        vec = expr.op.vector
        arg = expr.arg
        if vec == Integer(0):
            return Integer(0)
        if isinstance(vec, Sum):
            return Sum(
                *(
                    Act(Interior(c), arg)
                    for c in vec.children
                )
            )
        if isinstance(vec, Neg):
            return Neg(Act(Interior(vec.arg), arg))
        def pulled(c):
            return is_pullable_scalar(c, self._registry, passes=(arg,))

        scalars = [c for c in vec.children if pulled(c)]
        rest = [c for c in vec.children if not pulled(c)]
        core = rest[0] if len(rest) == 1 else Product(*rest)
        return Product(*scalars, Act(Interior(core), arg))
