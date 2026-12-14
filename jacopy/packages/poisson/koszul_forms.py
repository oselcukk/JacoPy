"""
The Koszul bracket on 1-forms.

Canonical definition (definition policy §1):

    [α, β]_π := L_{π♯α} β − L_{π♯β} α − d(π(α, β)),

with ``L``/``d`` the ordinary TM Cartan operators and
``π♯α`` the sharp vector field of :mod:`jacopy.packages.poisson.core`. The bracket is a 1-form.

This module ships the node, the definitional expansion, the sharp's
``C^∞``-linearity, and the first mechanical theorems:

* antisymmetry ``[α, β]_π = −[β, α]_π``,
* the exact-forms identity ``[df, dg]_π = d{f, g}`` (evaluated
  against a generic vector field) — the bracket restricted to exact
  forms IS the Poisson bracket's differential.

The algebroid-axiom proofs (right-Leibniz, anchor morphism, Jacobi
under ``[π,π]=0``) are in the cotangent-algebroid showcase.

Module path: formerly ``jacopy.packages.poisson.koszul`` (renamed so that no two modules share
a basename); the old path is a
compatibility alias that IS this module.
"""

from __future__ import annotations

from typing import Any, Optional

from jacopy.algebra.derivation import Act
from jacopy.core.trust import same_value as _same_value
from jacopy.bibliography import cite
from jacopy.core.expr import Atom, Expr, Integer, Neg, Product, Sum
from jacopy.core.multi_eval import MultiEval
from jacopy.core.pairing import Pairing
from jacopy.core.registry import PropertyRegistry
from jacopy.core.symbolic_degree import Degree
from jacopy.proof.chain import ProofChain
from jacopy.proof.expansion import Definition
from jacopy.proof.strategies import ExpandAndSimplify
from jacopy.central.calculus.scalars import is_scalar_function, scalar_split
from jacopy.central.tangent.exterior import CARTAN_TM, d
from jacopy.packages.poisson.core import (
    PoissonStructure,
    SharpVF,
)
from jacopy.proof.result import ProofResult, prove as _kernel_prove, prover


class KoszulBracket(Atom):
    """``[α, β]_π`` — the Koszul bracket of two 1-forms; itself a
    1-form (degree 1, slot protocol)."""

    __slots__ = ("_pi", "_alpha", "_beta")
    linear_edges = ((0, ("form", "TM")), (1, ("form", "TM")))  # bilinear in 1-forms OF TM (not an E-form)

    #: The owner structure's bivector: identity, never walked nor
    #: substituted (field contract, K1-16).
    reference_fields = ("_pi",)

    def __init__(self, pi, alpha: Expr, beta: Expr) -> None:
        for s in (alpha, beta):
            if not isinstance(s, Expr):
                raise TypeError("KoszulBracket requires Expr 1-forms")
        self._pi = pi
        self._alpha = alpha
        self._beta = beta

    @property
    def pi(self):
        return self._pi

    @property
    def alpha(self) -> Expr:
        return self._alpha

    @property
    def beta(self) -> Expr:
        return self._beta

    @property
    def degree(self) -> Degree:
        return Degree.const(1)

    @property
    def rewritable_slots(self):
        return (self._alpha, self._beta)

    def with_slots(self, alpha: Expr, beta: Expr) -> "KoszulBracket":
        from jacopy.core.fields import rebuilt_as  # noqa: WPS433 - THE class-keeping rebuild

        return rebuilt_as(self, KoszulBracket(self._pi, alpha, beta))

    def value_kind(self, registry=None):
        """THE typing (K-SAG F25): the Koszul bracket of two 1-forms of one
        bundle is a 1-form there."""
        from jacopy.central.objects.kind import Kind, kind_of, typed_from_operands
        from jacopy.central.objects.operand import unify_bundles

        # THE unification of both operands' bundles (KS-9): a numeral 0 in either slot is the
        # zero of the other's space and never drops the bundle (KS-11, MERGE-F25-6)
        ok, b = unify_bundles([kind_of(self._alpha, registry).bundle, kind_of(self._beta, registry).bundle])
        if not ok:
            b = None  # typed_from_operands below refuses the two bundles
        return typed_from_operands(Kind("form", 1, bundle=b),
                                   ((self._alpha, "form", 1), (self._beta, "form", 1)), registry, one_bundle=True)

    def _key(self) -> Any:
        return (self._pi, self._alpha, self._beta)

    def _repr_inner(self) -> str:
        return (
            f"[{self._alpha._repr_inner()},{self._beta._repr_inner()}]_"
            f"{self._pi._repr_inner()}"
        )


def koszul_bracket(
    P: PoissonStructure, alpha: Expr, beta: Expr
) -> KoszulBracket:
    """``[α, β]_π`` for the given Poisson structure — 1-FORMS ONLY.

    The Koszul bracket does extend to all form degrees
    (Koszul-Brylinski, ``[Ω^p, Ω^q]_π → Ω^{p+q−1}`` via the generator
    ``∂_π = [d, ι_π]``), and its p-form version on a Nambu-Poisson
    structure is a Leibniz algebroid bracket — both are separate
    constructions. The degree-1 formula implemented here is WRONG for
    higher degrees, so anything determinably not a 1-form is refused
    rather than silently mis-expanded.
    """
    from jacopy.algebra.derivation import degree_of

    if not isinstance(P, PoissonStructure):
        raise TypeError("koszul_bracket expects a PoissonStructure")
    # ℝ-bilinearity: a zero argument gives the zero bracket (the zero
    # form inhabits every degree, so the degree guard must not reject
    # it).
    from jacopy.proof.kernel.extensionality import multilinear_zero

    if multilinear_zero((alpha, beta), slots=("form", "form")):
        return Integer(0)  # THE multilinear zero: the other leg a typed form (K-SAG MERGE2)
    for leg in (alpha, beta):
        if leg == Integer(0):
            continue  # the zero form inhabits every degree (kept: the other leg is not typed)
        try:
            deg = degree_of(leg, None)
        except ValueError:
            continue  # undeterminable: caller-asserted, allow
        if deg != Degree.const(1):
            raise ValueError(
                "the Koszul bracket on 1-forms is the DEGREE-1 "
                f"(cotangent algebroid) bracket; got a degree-{deg} "
                "argument. The higher-degree Koszul-Brylinski bracket "
                "and the Nambu-Poisson p-form bracket are separate "
                "constructions."
            )
    return KoszulBracket(P.pi, alpha, beta)


class KoszulBracketDefinition(Definition):
    """``[α, β]_π → L_{π♯α} β − L_{π♯β} α − d(π(α, β))`` — the
    canonical definition."""

    anchor = KoszulBracket
    source = (
        cite("KosmannSchwarzbach2008", "Eq. (1.2)"),
        cite("CatalOzerDoganYetismisoglu2024", "Eqs. (6.7)–(6.8) with (6.23), p = 1"),
    )

    def __init__(self, structure: PoissonStructure) -> None:
        self._structure = structure
        self.name = (
            f"Koszul bracket ({structure.pi._repr_inner()}): "
            "[α,β]_π = L_{π♯α}β − L_{π♯β}α − d(π(α,β))"
        )

    def matches(self, expr: Expr) -> bool:
        # positive typing (K-SAG F25G, lane T): the rule fires only on a TYPED
        # site — asked after the (cheap) shape test, where the rule would fire
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr)

    def _matches_shape(self, expr: Expr) -> bool:
        from jacopy.algebra.derivation import degree_of

        if not (
            isinstance(expr, KoszulBracket)
            and _same_value(expr.pi, self._structure.pi)
        ):
            return False
        # The degree-1 formula only: a node carrying determinably
        # higher-degree slots stays inert (honest) instead of
        # mis-expanding.
        from jacopy.central.objects.kind import kind_of

        from jacopy.packages._registry import rule_registry  # noqa: WPS433

        reg = rule_registry(self)
        for leg in (expr.alpha, expr.beta):
            k = kind_of(leg, reg)
            # positive typing (K-SAG F25G T2b K-3): each leg SHOWN to be a
            # 1-form in the proof's registry (a 2-form, a 1-VECTOR of the same
            # degree — T2b L1-3 — or an untyped leg leaves the node inert)
            if not (k.kind == "form" and k.concrete_degree == 1):
                return False
        return True

    def rewrite(self, expr: Expr) -> Expr:
        pi = self._structure.pi
        alpha, beta = expr.alpha, expr.beta
        return Sum(
            Act(CARTAN_TM.lie(SharpVF(pi, alpha)), beta),
            Neg(Act(CARTAN_TM.lie(SharpVF(pi, beta)), alpha)),
            Neg(
                d(
                    MultiEval(
                        pi,
                        alpha,
                        beta,
                        alternating=True,
                        slot_kind="covector",
                    )
                )
            ),
        )


class SharpVFLinearityDefinition(Definition):
    """``C^∞``-linearity of the sharp vector field (definitional —
    the sharp is tensorial): ``π♯(fα + β) = f·π♯α + π♯β``."""

    name = "sharp linearity: π♯(fα + β) = f·π♯(α) + π♯(β)"
    anchor = SharpVF

    def __init__(
        self,
        structure: PoissonStructure,
        registry: Optional[PropertyRegistry] = None,
    ) -> None:
        self._structure = structure
        self._registry = registry

    def _scalar_split(self, expr: Expr, pi: Expr):
        # THE scalar pull-out (scalars.scalar_split): every pullable factor, one core left; a
        # function declared NonCommuting is never moved past another factor (K-SAG F25-5 T5-D2);
        # the pulled factor passes the bivector written before the slot (``π(f·α, ·)``)
        split = scalar_split(expr, self._registry, passes=(pi,), anywhere=True, single_core=True)
        if split is None:
            return None
        return [split[0]], split[1]

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr, getattr(self, "_registry", getattr(self, "_r", None)))

    def _matches_shape(self, expr: Expr) -> bool:
        if not (
            isinstance(expr, SharpVF)
            and _same_value(expr.pi, self._structure.pi)
        ):
            return False
        a = expr.alpha
        if isinstance(a, (Sum, Neg)) or a == Integer(0):
            return True
        return self._scalar_split(a, expr.pi) is not None

    def requirements(self, expr: Expr):
        """A pulled factor may move, commutes with the factors written
        before it, and passes the bivector ``π`` written before the slot
        (``π♯(f·α)`` is ``π(f·α, ·)``; THE order judgment; K-SAG F25-6 lane O,
        F26-KO r5 item 1); a sum, a negation, the zero move nothing."""
        from jacopy.central.calculus.scalars import pull_requirements

        a = expr.alpha
        if isinstance(a, (Sum, Neg)) or a == Integer(0):
            return ()
        split = self._scalar_split(a, expr.pi)
        return () if split is None else pull_requirements(a, split[0], registry=self._registry,
                                                          passes=(expr.pi,), module=True)

    def rewrite(self, expr: Expr) -> Expr:
        a = expr.alpha
        if a == Integer(0):
            return Integer(0)
        if isinstance(a, Sum):
            return Sum(*(expr.with_slots(c) for c in a.children))
        if isinstance(a, Neg):
            return Neg(expr.with_slots(a.arg))
        scalars, core = self._scalar_split(a, expr.pi)
        return Product(*scalars, expr.with_slots(core))


# --------------------------------------------------------------------- #
# Theorems                                                               #
# --------------------------------------------------------------------- #


def _engine(structures, registry):
    from jacopy.packages.poisson.core import poisson_engine

    engine = poisson_engine(registry=registry, structures=structures)
    for P in structures:
        engine.register(KoszulBracketDefinition(P))
        engine.register(SharpVFLinearityDefinition(P, registry))
    return engine


@prover()
def prove_koszul_antisymmetry(
    P: PoissonStructure,
    alpha: Expr,
    beta: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> ProofResult:
    """``[α, β]_π = −[β, α]_π`` — from the definitional expansion and
    the alternating evaluation of ``π``."""
    return _kernel_prove(koszul_bracket(P, alpha, beta), Neg(koszul_bracket(P, beta, alpha)), method=ExpandAndSimplify(), registry=registry, engine=_engine((P,), registry))


@prover()
def prove_koszul_on_exact_forms(
    P: PoissonStructure,
    f: Expr,
    g: Expr,
    Y: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> ProofResult:
    """``⟨[df, dg]_π, Y⟩ = ⟨d{f, g}, Y⟩`` — the Koszul bracket on
    exact forms is the Poisson bracket's differential (evaluated
    against the generic vector field ``Y``)."""
    return _kernel_prove(Pairing(koszul_bracket(P, d(f), d(g)), Y), Pairing(d(P.bracket(f, g)), Y), method=ExpandAndSimplify(), registry=registry, engine=_engine((P,), registry))
