"""
Structure-free slot-hygiene rules: pairing, wedge and sum laws as
ENGINE rules (they reach operator-atom slots, where the simplifier's
algorithm passes do not).

No calculus and no geometric structure enters these rules; they were
first written next to the package proofs that needed them and live
here so that every engine builder can reach them from the central
layer:

* :class:`PairingArgSplitDefinition` — ``⟨α, X+Y⟩ = ⟨α,X⟩ + ⟨α,Y⟩``
  (previously ``jacopy.packages.drinfeld.twist``);
* :class:`FormProductToWedgeDefinition` — ``α · β = α ∧ β``
  (previously ``jacopy.packages.drinfeld.twist``);
* :class:`WedgeSumScalarDefinition` — wedge Sum distribution and 0-form
  pull-out (previously ``jacopy.packages.drinfeld.twist``);
* :class:`WedgeZeroNegDefinition` — ``0∧α = 0``, ``(−α)∧β = −(α∧β)``
  (previously ``jacopy.packages.poisson.nambu``);
* :class:`TrivialZeroSumDefinition` — ``0 + (−0) + … = 0``
  (previously ``jacopy.packages.poisson.nambu``).

The class bodies are moved verbatim (their docstrings still name the
engine that first registered them — e.g. "scoped to the twist
engine": WHICH engines register them is unchanged); the old module
paths re-export the SAME class objects.
"""

from __future__ import annotations

from typing import Optional

from jacopy.core.expr import Expr, Integer, Neg, Sum
from jacopy.core.pairing import Pairing
from jacopy.core.registry import PropertyRegistry
from jacopy.core.wedge import Wedge
from jacopy.proof.expansion import Definition


class PairingArgSplitDefinition(Definition):
    """``⟨α, X + Y⟩ → ⟨α, X⟩ + ⟨α, Y⟩`` — pairing-argument
    additivity, SCOPED to the twist engine.

    The always-on engines deliberately leave pairing-argument sums to
    the COLLECTING pass (``collect_pairings``) because the
    citation-driven flows need the collected shape. Twist proofs are
    pure cancellation: both sides must reach one normal form, and the
    split direction is the terminating one here. Do not register this
    next to theorem-citation tactics."""

    name = "pairing argument additivity: ⟨α, X+Y⟩ = ⟨α,X⟩ + ⟨α,Y⟩"
    anchor = Pairing

    def __init__(self, registry=None) -> None:
        # THE typing's registry for the positive site check (K-SAG F25G)
        self._registry = registry

    def matches(self, expr: Expr) -> bool:
        # positive typing (K-SAG F25G, lane T): the rule fires only on a TYPED
        # site — asked after the (cheap) shape test, where the rule would fire
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr, getattr(self, "_registry", None))

    def _matches_shape(self, expr: Expr) -> bool:
        return isinstance(expr, Pairing) and isinstance(expr.X, Sum)

    def rewrite(self, expr: Expr) -> Expr:
        return Sum(
            *(Pairing(expr.alpha, t) for t in expr.X.children)
        )


class FormProductToWedgeDefinition(Definition):
    """``α · β → α ∧ β`` for a bare :class:`Product` with at least
    two determinable form-degree (≥ 1) factors — scoped to the twist
    engine (the head-position case is central
    :class:`HeadFormProductLiftDefinition`; here the shapes sit
    INSIDE sharp slots, where Leibniz splits leave ``d(f)·x``
    products). Scalar (degree-0) factors stay in front."""

    name = "form product is a wedge: α · β = α ∧ β (slot-reachable)"

    def __init__(
        self, registry: Optional[PropertyRegistry] = None
    ) -> None:
        from jacopy.core.expr import Product

        self._registry = registry
        self.anchor = Product

    def _split(self, expr: Expr):
        from jacopy.algebra.derivation import degree_of
        from jacopy.core.expr import Product

        if not (
            isinstance(expr, Product) and len(expr.children) >= 2
        ):
            return None
        from jacopy.central.objects.kind import not_a_form_factor

        scalars, formfs = [], []
        for c in expr.children:
            if hasattr(c, "wedge_degree"):
                return None
            if not_a_form_factor(c, self._registry):
                return None  # a bivector / vector factor: a composition, no wedge (T2a K2)
            try:
                k = degree_of(c, self._registry).as_int()
            except ValueError:
                return None
            if k is None:
                return None
            (scalars if k == 0 else formfs).append(c)
        if len(formfs) < 2:
            return None
        return scalars, formfs

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr, getattr(self, "_registry", getattr(self, "_r", None)))

    def _matches_shape(self, expr: Expr) -> bool:
        return self._split(expr) is not None

    def rewrite(self, expr: Expr) -> Expr:
        from jacopy.core.expr import Product
        from jacopy.core.wedge import Wedge

        scalars, formfs = self._split(expr)
        wedge = Wedge(*formfs)
        if not scalars:
            return wedge
        return Product(*scalars, wedge)


class WedgeSumScalarDefinition(Definition):
    """Wedge slot normalization, scoped to the twist engine: a
    ``Sum`` factor distributes (``α ∧ (x + y) = α∧x + α∧y``) and a
    degree-0 factor pulls out as a scalar coefficient (``α ∧ f =
    f·α`` — the wedge with a 0-form IS scalar multiplication). The
    algorithm passes do this in visible trees; inside sharp slots
    only Definitions fire."""

    name = "wedge normalization: Sum distributes, 0-forms pull out"

    def __init__(
        self, registry: Optional[PropertyRegistry] = None
    ) -> None:
        from jacopy.core.wedge import Wedge

        self._registry = registry
        self.anchor = Wedge

    def _site(self, expr: Expr):
        from jacopy.algebra.derivation import degree_of

        for i, c in enumerate(expr.children):
            if isinstance(c, Sum):
                return i, "sum"
            if hasattr(c, "wedge_degree"):
                continue
            try:
                k = degree_of(c, self._registry).as_int()
            except ValueError:
                continue
            if k == 0:
                return i, "scalar"
        return None

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr, getattr(self, "_registry", getattr(self, "_r", None)))

    def _matches_shape(self, expr: Expr) -> bool:
        from jacopy.core.wedge import Wedge

        return (
            isinstance(expr, Wedge)
            and len(expr.children) >= 2
            and self._site(expr) is not None
        )

    def rewrite(self, expr: Expr) -> Expr:
        from jacopy.core.expr import Product
        from jacopy.core.wedge import Wedge

        i, kind = self._site(expr)
        kids = list(expr.children)
        if kind == "sum":
            return Sum(
                *(
                    Wedge(*(kids[:i] + [t] + kids[i + 1 :]))
                    for t in kids[i].children
                )
            )
        scalar = kids[i]
        rest = kids[:i] + kids[i + 1 :]
        core = rest[0] if len(rest) == 1 else Wedge(*rest)
        return Product(scalar, core)


class WedgeZeroNegDefinition(Definition):
    """Slot-level wedge hygiene (engine rule — simplify passes cannot
    reach operator-atom slots): a zero factor kills the wedge, a Neg
    factor pulls out."""

    anchor = Wedge
    name = "wedge hygiene: 0∧α = 0, (−α)∧β = −(α∧β)"

    @staticmethod
    def _zero(expr: Expr) -> bool:
        # a zero factor kills the wedge only by THE multilinear zero (the
        # other factors typed; K-SAG MERGE2)
        from jacopy.proof.kernel.extensionality import zero_by_linearity

        kids = expr.children
        for i, c in enumerate(kids):
            if c == Integer(0):
                return zero_by_linearity(c, "any", tuple((k, "any") for j, k in enumerate(kids) if j != i))
        return False

    def matches(self, expr: Expr) -> bool:
        return isinstance(expr, Wedge) and (
            any(isinstance(c, Neg) for c in expr.children) or self._zero(expr)
        )

    def rewrite(self, expr: Expr) -> Expr:
        if self._zero(expr):
            return Integer(0)
        sign = False
        children = []
        for c in expr.children:
            while isinstance(c, Neg):
                sign = not sign
                c = c.arg
            children.append(c)
        core: Expr = (
            children[0] if len(children) == 1 else Wedge(*children)
        )
        return Neg(core) if sign else core


class TrivialZeroSumDefinition(Definition):
    """Slot-level sum hygiene: a Sum whose every term is ``0`` (up
    to Neg) collapses to ``0`` — simplify cannot reach operator-atom
    slots, the engine can."""

    anchor = Sum
    name = "sum hygiene: 0 + (−0) + … = 0"

    def matches(self, expr: Expr) -> bool:
        if not isinstance(expr, Sum):
            return False

        def is_zero(t: Expr) -> bool:
            while isinstance(t, Neg):
                t = t.arg
            return t == Integer(0)

        return all(is_zero(t) for t in expr.children)

    def rewrite(self, expr: Expr) -> Expr:
        return Integer(0)


__all__ = [
    "PairingArgSplitDefinition",
    "FormProductToWedgeDefinition",
    "WedgeSumScalarDefinition",
    "WedgeZeroNegDefinition",
    "TrivialZeroSumDefinition",
]
