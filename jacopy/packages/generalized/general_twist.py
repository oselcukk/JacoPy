"""
The GENERAL Ψ-twist procedure: given ANY bracket on ``E`` satisfying a set of
algebroid properties and ANY invertible bundle morphism
``Ψ : E → E``, the twisted bracket

    [u, v]' := Ψ⁻¹ [Ψu, Ψv]_E

inherits every property with the PRIMED operators separated out:

    ρ'  = ρ ∘ Ψ,           g'(u,v)  = g(Ψu, Ψv),
    𝔻'  = Ψ⁻¹ ∘ 𝔻,         𝕃'_{df} = Ψ⁻¹ ∘ 𝕃_{df},

mechanized here at FULL generality — ``Ψ`` is an opaque C∞-linear
morphism with an opaque inverse (only ``Ψ⁻¹Ψ = ΨΨ⁻¹ = id`` and
linearity are used), the bracket is the opaque abstract algebroid
bracket, and the R-VALUED metric layer is the Bourbaki structure.
Property-transport theorems:

* ℝ-bilinearity of ``[·,·]'`` (structural);
* right-Leibniz transports with anchor ``ρ' = ρ∘Ψ``;
* Leibniz-Jacobi transports (the twisted Jacobiator is
  ``Ψ⁻¹`` of the original's, cited as a declared instance);
* the symmetric part transports as ``[u,v]' + [v,u]' =
  𝔻'g'(u,v)`` — the primed Bourbaki data;
* metric invariance transports with ``ℒ^R`` unchanged (its
  direction reads through ``ρ'``).

The concrete twists (Ψ_Π, Ψ_B, Ψ_m, H/R) are instances;
this module is the GENERAL procedure, with each primed operator
separated explicitly. The
procedure itself is TW Eq. (7.3) (arXiv 2409.11973,
``[u,v]_Roy′ = Ψ⁻¹[Ψu, Ψv]_Roy``), here for an arbitrary bracket.
"""

from __future__ import annotations

from jacopy.core.trust import structure_declarations as _t_structure_declarations

from typing import Any, List, Optional, Tuple

from jacopy.algebra.derivation import Act
from jacopy.core.expr import (
    Expr,
    Integer,
    Neg,
    Product,
    Sum,
)
from jacopy.core.expr import slots_reduce_ex
from jacopy.core.registry import PropertyRegistry
from jacopy.central.algebroid.declarations import JacobiDeclaration
from jacopy.proof.result import ProofResult, prove as _kernel_prove, prover
from jacopy.packages.generalized._recorded import zero_result
from jacopy.proof.chain import ProofChain
from jacopy.proof.expansion import ExplicitAssumption, Definition, ExpansionEngine

from jacopy.proof.strategies import ProofFailure

from jacopy.central.calculus.scalars import is_scalar_function
from jacopy.central.algebroid.context import (
    Algebroid,
    AlgebroidCarrier,
    algebroid,
)
from jacopy.central.algebroid.algebroid_expansion import algebroid_engine
from jacopy.packages.generalized.bourbaki_precalculus import (
    _SlotAtom,
    _slot_split_scalar,
)
from jacopy.packages.generalized.bourbaki_structure import (
    BDop,
    BMetric,
)


class TwistMorphism:
    """``Ψ : E → E`` — THE twist morphism of the general procedure: an
    opaque invertible C∞-linear bundle morphism of the algebroid ``alg``,
    a LIBRARY STRUCTURE object (not an Expr) the nodes :class:`PsiSec` /
    :class:`PsiInvSec` are bound to (K-SAG F25-4R bq: Ψ typed as "u's own
    bundle" was polymorphic — ``Ψ⁻¹Ψ(w_F) = w_F`` closed for a section of
    another algebroid).

    Identity (:meth:`identity_fields`, the identity service of
    :func:`jacopy.core.trust.same_structure`): the algebroid's carrier
    (name, bundle, anchor) and the morphism's own ``label``. Two twists on
    one algebroid — or on one bundle — are different morphisms; a label
    alone never identifies one (``Ψ`` of ``E`` and ``Ψ`` of ``F`` differ)."""

    __slots__ = ("_alg", "_label")
    __reduce_ex__ = slots_reduce_ex

    def __init__(self, alg: Algebroid, label: str = "Ψ") -> None:
        if not isinstance(alg, Algebroid):
            raise TypeError(f"TwistMorphism needs the Algebroid it twists (got {type(alg).__name__})")
        if not isinstance(label, str) or not label:
            raise ValueError("TwistMorphism label must be a non-empty str")
        self._alg = alg
        self._label = label

    @property
    def algebroid(self) -> Algebroid:
        return self._alg

    @property
    def bundle(self):
        """The bundle ``E`` the morphism maps to itself."""
        return self._alg.bundle

    @property
    def label(self) -> str:
        return self._label

    @property
    def carrier(self):
        return Algebroid.carrier.fget(self._alg)

    def inverse_label(self) -> str:
        return f"{self._label}⁻¹"

    def identity_fields(self) -> Tuple:
        """``(name, bundle, anchor, label)`` — the algebroid carrier's
        fields and the morphism's label, compared by THE identity-fields core
        (:func:`jacopy.core.order.same_identity`)."""
        return AlgebroidCarrier.identity_fields(Algebroid.carrier.fget(self._alg)) + (self._label,)

    def _key(self) -> Any:
        # no tag string (a key string spelling a section's display name would be
        # a derived name, core.fields): the class is encoded by the payload descent
        return (AlgebroidCarrier._key(Algebroid.carrier.fget(self._alg)), self._label)

    def __eq__(self, other: object) -> bool:
        from jacopy.core.order import same_identity

        return type(other) is TwistMorphism and same_identity(
            TwistMorphism.identity_fields(self), TwistMorphism.identity_fields(other)
        )

    def __hash__(self) -> int:
        from jacopy.core.order import identity_fields_key

        return hash(("twist-morphism",) + identity_fields_key(*TwistMorphism.identity_fields(self)))

    def __repr__(self) -> str:
        return f"TwistMorphism({self._alg!r}, label={self._label!r})"


def twist_morphism(alg: Algebroid, label: str = "Ψ") -> TwistMorphism:
    """The twist morphism ``Ψ : E → E`` of ``alg`` — the canonical one
    (``label="Ψ"``) the builders of this module default to."""
    return TwistMorphism(alg, label)


def _bound_twist(psi, cls_name: str) -> TwistMorphism:
    if not isinstance(psi, TwistMorphism):
        raise TypeError(f"{cls_name} needs its TwistMorphism (got {type(psi).__name__})")
    return psi


def _psi_slot(psi: TwistMorphism):
    """THE operand slot of ``Ψ(u)`` / ``Ψ⁻¹(u)``: a section of the MORPHISM's
    bundle (another bundle: MISMATCH; a value whose node carries no bundle:
    not shown)."""
    return ("section", psi.bundle)


class PsiSec(_SlotAtom):
    """``Ψ(u) ∈ 𝔛(E)`` — the opaque twist morphism ``psi``
    (:class:`TwistMorphism`, REQUIRED; identity) applied to a section of
    its bundle (K-SAG F25-4R bq)."""

    __slots__ = ("_psi",)
    linear_edges = ((0, "any"),)

    def __init__(self, psi: TwistMorphism, u: Expr) -> None:
        psi = _bound_twist(psi, "PsiSec")
        super().__init__(f"{psi.label}({u._repr_inner()})", u)
        self._psi = psi

    @property
    def morphism(self) -> TwistMorphism:
        return self._psi

    @property
    def u(self) -> Expr:
        return self._slots[0]

    def with_slots(self, u: Expr) -> "PsiSec":
        from jacopy.core.fields import rebuilt_as  # noqa: WPS433 - THE class-keeping rebuild

        return rebuilt_as(self, PsiSec(self._psi, u))

    def _key(self) -> Any:
        return (type(self).__name__, self._slots, self._psi)

    def value_kind(self, registry=None):
        """THE typing (K-SAG F25-4R bq): ``Ψ(u)`` is a section of the
        morphism's bundle; ``u`` a section of THAT bundle through ``kind_of``."""
        from jacopy.central.objects.kind import Kind, typed_from_operands

        return typed_from_operands(Kind("vector", bundle=self._psi.bundle), ((self.u, _psi_slot(self._psi)),), registry)


class PsiInvSec(_SlotAtom):
    """``Ψ⁻¹(u) ∈ 𝔛(E)`` — the opaque inverse of ``psi``
    (:class:`TwistMorphism`, REQUIRED; identity)."""

    __slots__ = ("_psi",)
    linear_edges = ((0, "any"),)

    def __init__(self, psi: TwistMorphism, u: Expr) -> None:
        psi = _bound_twist(psi, "PsiInvSec")
        super().__init__(f"{psi.inverse_label()}({u._repr_inner()})", u)
        self._psi = psi

    @property
    def morphism(self) -> TwistMorphism:
        return self._psi

    @property
    def u(self) -> Expr:
        return self._slots[0]

    def with_slots(self, u: Expr) -> "PsiInvSec":
        from jacopy.core.fields import rebuilt_as  # noqa: WPS433 - THE class-keeping rebuild

        return rebuilt_as(self, PsiInvSec(self._psi, u))

    def _key(self) -> Any:
        return (type(self).__name__, self._slots, self._psi)

    def value_kind(self, registry=None):
        """THE typing (K-SAG F25-4R bq): ``Ψ⁻¹(u)`` is a section of the
        morphism's bundle; ``u`` a section of THAT bundle through ``kind_of``."""
        from jacopy.central.objects.kind import Kind, typed_from_operands

        return typed_from_operands(Kind("vector", bundle=self._psi.bundle), ((self.u, _psi_slot(self._psi)),), registry)


class PsiLinearityDefinition(Definition):
    """C∞-linearity of ``Ψ`` and ``Ψ⁻¹`` (bundle morphisms): sums,
    negations, zeros and scalar factors pull out."""

    name = "Ψ/Ψ⁻¹ C∞-linearity (bundle morphisms)"
    anchor = (PsiSec, PsiInvSec)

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
        if not isinstance(expr, (PsiSec, PsiInvSec)):
            return False
        (s,) = expr.rewritable_slots
        return (
            isinstance(s, (Sum, Neg))
            or s == Integer(0)
            or _slot_split_scalar(s, self._registry, passes=()) is not None
        )

    def requirements(self, expr: Expr):
        """THE slot pull's declaration: the morphism's one slot leads (MERGE-F26-OC fix round 2,
        items 1 and 3). A sum, a negation and the zero move nothing."""
        from jacopy.central.calculus.scalars import slot_pull_requirements

        if not isinstance(expr, (PsiSec, PsiInvSec)):
            return ()
        (s,) = expr.rewritable_slots
        split = _slot_split_scalar(s, self._registry, passes=())
        return () if split is None else slot_pull_requirements(s, [split[0]], passes=(), registry=self._registry)

    def rewrite(self, expr: Expr) -> Expr:
        (s,) = expr.rewritable_slots
        if s == Integer(0):
            return Integer(0)
        if isinstance(s, Sum):
            return Sum(
                *(expr.with_slots(c) for c in s.children)
            )
        if isinstance(s, Neg):
            return Neg(expr.with_slots(s.arg))
        f, rest = _slot_split_scalar(s, self._registry, passes=())
        return Product(f, expr.with_slots(rest))


class PsiInverseDefinition(Definition):
    """``Ψ⁻¹(Ψ(u)) → u`` and ``Ψ(Ψ⁻¹(u)) → u`` — the ONLY structural
    assumption on the twist: invertibility."""

    name = "Ψ invertibility: Ψ⁻¹Ψ = ΨΨ⁻¹ = id"
    anchor = (PsiSec, PsiInvSec)

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr)

    def _matches_shape(self, expr: Expr) -> bool:
        # Ψ⁻¹ and Ψ of ONE morphism (K-SAG F25-4R bq: Ψ_A⁻¹Ψ_B u is no identity)
        if isinstance(expr, PsiInvSec):
            inner_cls = PsiSec
        elif isinstance(expr, PsiSec):
            inner_cls = PsiInvSec
        else:
            return False
        return isinstance(expr.u, inner_cls) and self._same_morphism(expr.morphism, expr.u.morphism)

    @staticmethod
    def _same_morphism(a, b) -> bool:
        from jacopy.core.trust import same_structure  # THE structure identity service

        return same_structure(a, b)

    def rewrite(self, expr: Expr) -> Expr:
        return expr.u.u


def _twist_of(alg: Algebroid, psi: Optional[TwistMorphism]) -> TwistMorphism:
    """The morphism a builder twists ``alg`` by: ``psi`` (which must be a
    morphism OF ``alg`` — same carrier), or ``alg``'s canonical twist."""
    if psi is None:
        return twist_morphism(alg)
    psi = _bound_twist(psi, "the twist builders")
    if psi.carrier != Algebroid.carrier.fget(alg):
        raise TypeError(
            f"{psi!r} is a morphism of {psi.algebroid!r}, not of {alg!r}: a twist builder twists an "
            "algebroid by a morphism of that algebroid"
        )
    return psi


def twisted_bracket(
    alg: Algebroid, u: Expr, v: Expr, *, psi: Optional[TwistMorphism] = None
) -> Expr:
    """(13j): ``[u, v]' := Ψ⁻¹ [Ψu, Ψv]_E`` (``psi``: the morphism, default
    ``alg``'s canonical twist :func:`twist_morphism`)."""
    psi = _twist_of(alg, psi)
    return PsiInvSec(
        psi, alg.bracket(PsiSec(psi, u), PsiSec(psi, v))
    )


def twisted_anchor(alg: Algebroid, u: Expr, *, psi: Optional[TwistMorphism] = None) -> Expr:
    """``ρ'(u) = ρ(Ψu)`` — the primed anchor."""
    return alg.anchor(PsiSec(_twist_of(alg, psi), u))


def twisted_metric(alg: Algebroid, u: Expr, v: Expr, *, psi: Optional[TwistMorphism] = None) -> Expr:
    """``g'(u, v) = g(Ψu, Ψv)`` — the primed R-valued metric of ``alg``."""
    psi = _twist_of(alg, psi)
    return BMetric(alg, PsiSec(psi, u), PsiSec(psi, v))


def twisted_d(alg: Algebroid, r: Expr, *, psi: Optional[TwistMorphism] = None) -> Expr:
    """``𝔻'(r) = Ψ⁻¹(𝔻 r)`` — the primed coboundary of ``alg``."""
    return PsiInvSec(_twist_of(alg, psi), BDop(alg, r))


def _stripped(alg: Algebroid) -> Algebroid:
    """The declaration-STRIPPED copy of ``alg``: the same structure — the
    carrier, and for a Bourbaki algebroid its quintet (R, Z) — with nothing
    declared (K-SAG F25-4R bq: the copy owns the same nodes)."""
    from jacopy.packages.generalized.bourbaki_structure import BourbakiAlgebroid

    if isinstance(alg, BourbakiAlgebroid):
        return alg.stripped()
    return Algebroid.declaring(alg)


def general_twist_engine(
    alg: Algebroid,
    registry: Optional[PropertyRegistry] = None,
    *,
    structure_rules: bool = True,
    declared_rules: bool = False,
) -> ExpansionEngine:
    """Ψ rules over the DEFINITIONAL layer only. By default the base
    engine is built from a declaration-STRIPPED copy of the context:
    the structural legs of the transport proofs must close from Ψ
    invertibility + linearity + definitional rules alone, never by
    silently invoking a declared axiom's auto-rewrite (the axioms
    enter ONLY as explicitly cited, precondition-checked instances). ``declared_rules=True`` keeps
    the context's declared rewrites — for provers that have ALREADY
    precondition-checked the declaration they rely on (the
    right-Leibniz transport)."""
    rules: List[Definition] = [
        PsiInverseDefinition(),
        PsiLinearityDefinition(registry),
    ]
    eng = ExpansionEngine(rules, registry=registry)
    plain = alg if declared_rules else _stripped(alg)
    if structure_rules:
        from jacopy.packages.generalized.bourbaki_structure import (
            bourbaki_structure_engine,
        )

        base = bourbaki_structure_engine(
            plain, registry, invariance=False
        )
    else:
        base = algebroid_engine(plain, registry=registry)
    for d_ in base.definitions:
        eng.register(d_)
    return eng


def _normalize(engine, expr: Expr, registry) -> Expr:
    from jacopy.packages.poisson.tilde import normalized_by

    return normalized_by(engine, expr, registry)


def _zero_theorem(
    name,
    statement,
    diff,
    engine,
    registry,
    *,
    from_axioms,
    notes,
    label,
) -> ProofResult:
    """THE kernel's verdict on ``diff = 0`` by the RECORDED engine
    normalization of ``diff`` (CLOSED where it reaches literal 0, else
    RESIDUAL / BUDGET); a result that reaches its goal carries the
    theorem ``name`` (``lhs = diff``, ``rhs = 0``). ``label`` names the
    defect in the docs only."""
    return zero_result(diff, engine, registry, generality="generic-function", theorem=dict(
        name=name, statement=statement, from_axioms=from_axioms, notes=notes,
    ))


def _structural_leg(target, instance, engine, registry) -> ProofResult:
    """``target = instance`` — the STRUCTURAL leg of a transport proof:
    the twisted expression equals ``Ψ⁻¹`` of the initial instance using
    ONLY invertibility and linearity of ``Ψ`` (no axiom of the initial
    bracket), by THE proof entry with the definitional engine (the
    recorded normalization of both sides; the old ``normalized_by``
    budget)."""
    return _kernel_prove(target, instance, engine=engine, registry=registry, max_steps=10240)


def _bourbaki_source(law: str):
    """The source of the declared B law a cited instance is of: the
    symmetric part B (6.11) or the metric invariance B (7.8)."""
    if law == "symmetric part":
        from jacopy.packages.generalized.bourbaki_severa import SymPartCollectDeclaration

        return SymPartCollectDeclaration.source
    from jacopy.packages.generalized.bourbaki_structure import BourbakiInvarianceDeclaration

    return BourbakiInvarianceDeclaration.source


def _cited_transport_theorem(
    name,
    statement,
    target,
    instance,
    cite_rule,
    engine,
    registry,
    *,
    from_axioms,
    notes,
    label,
    owner=None,
    jacobi_of=None,
    source=None,
) -> ProofResult:
    """``target = 0`` in recorded legs: the structural identity
    ``target = instance`` (THE proof entry), then the cited initial
    axiom at the Ψ-images, fired by a library engine (never a hand
    step):

    * ``jacobi_of=(alg, psi, Ψu, Ψv, Ψw)`` — the instance is ``Ψ⁻¹`` of the initial
      Jacobiator: ``instance = Ψ⁻¹ J(Ψu,Ψv,Ψw)`` (the Jacobiator
      definition), then the DECLARED Leibniz-Jacobi of ``alg`` and
      ``Ψ⁻¹(0) = 0``;
    * otherwise — the caller's EXPLICIT instance assumption
      (``declare_r_axioms=True``): an :class:`ExplicitAssumption`
      ``instance → 0`` fired at the root.

    The RECORDED equation is the advertised target (``lhs = target``,
    ``rhs = 0``) — reusable by
    :class:`~jacopy.proof.theorems.TheoremDefinition` on the real
    twisted goal. A leg that does not close is the result's
    RESIDUAL."""
    from jacopy.packages.generalized._recorded import certify_recorded
    from jacopy.packages.generalized._cited_rule import fire_declared

    leg = _structural_leg(target, instance, engine, registry)
    steps = list(leg.chain.steps) if leg.chain is not None else []
    if leg.closed:
        if jacobi_of is not None:
            from jacopy.central.algebroid.declarations import JacobiDeclaration
            from jacopy.central.algebroid.operators import (
                Jacobiator,
                JacobiatorExpansionDefinition,
            )

            alg, psi, *slots = jacobi_of
            start = PsiInvSec(psi, Jacobiator(alg, *slots))
            unfold = _kernel_prove(instance, start, engine=ExpansionEngine(
                [JacobiatorExpansionDefinition(alg), *engine.definitions], registry=registry), registry=registry,
                max_steps=10240)
            cited = _kernel_prove(start, Integer(0), engine=ExpansionEngine(
                [JacobiDeclaration(alg, registry), PsiLinearityDefinition(registry)], registry=registry), registry=registry)
            for part in (unfold, cited):
                if not part.closed:
                    steps = None
                    break
                steps += list(part.chain.steps)
        else:
            rule = ExplicitAssumption(instance, owner=owner, name=cite_rule, source=source)
            steps.append(fire_declared(rule, instance))
    if steps is None:
        steps = list(leg.chain.steps)
    return certify_recorded(target, Integer(0), ProofChain(steps), registry, theorem=dict(
        name=name, statement=statement, from_axioms=from_axioms, notes=notes))


def _require_some_structure(alg: Algebroid) -> None:
    """A Ψ-transport needs SOMETHING declared to transport: a bare
    bracket honest-fails."""
    if not _t_structure_declarations(alg):
        raise ProofFailure(
            "the Ψ-transport needs a declared algebroid "
            f"structure on {alg.name!r} — nothing is declared, "
            "so there is nothing to transport (not even the "
            "conditional form is minted)"
        )


def _conditional_transport_theorem(
    name,
    statement,
    target,
    instance,
    engine,
    registry,
    *,
    notes,
    label,
) -> ProofResult:
    """The CONDITIONAL (structural-only) transport: lhs = target,
    rhs = the Ψ-carried instance — NOT zero. Every step holds with
    no axiom of the initial data (THE proof entry on the definitional
    engine)."""
    from jacopy.packages.generalized._recorded import certify_recorded

    leg = _structural_leg(target, instance, engine, registry)
    if leg.status not in ("CLOSED", "UNVERIFIED"):
        return leg
    return certify_recorded(target, instance, leg.chain, registry, theorem=dict(
        name=name, statement=statement, from_axioms=("Ψ/Ψ⁻¹ invertibility + linearity",), notes=notes))


@prover()
def prove_general_twist_bilinearity(
    alg: Algebroid,
    u: Expr,
    v: Expr,
    w: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> ProofResult:
    """``[u + w, v]' = [u,v]' + [w,v]'`` — ℝ-bilinearity transports
    through any invertible C∞-linear ``Ψ`` (structural)."""
    engine = general_twist_engine(
        alg, registry, structure_rules=False
    )
    diff = Sum(
        twisted_bracket(alg, Sum(u, w), v),
        Neg(twisted_bracket(alg, u, v)),
        Neg(twisted_bracket(alg, w, v)),
    )
    return _zero_theorem(
        f"general_twist_bilinearity_{alg.name}",
        "[u + w, v]' = [u,v]' + [w,v]' — bilinearity transports "
        "through any invertible Ψ (13j)",
        diff,
        engine,
        registry,
        from_axioms=(
            "Ψ/Ψ⁻¹ C∞-linearity",
            "bracket ℝ-bilinearity (definitional)",
        ),
        notes="directive 13j general procedure",
        label="bilinearity defect normalizes to 0",
    )


@prover()
def prove_general_twist_right_leibniz(
    alg: Algebroid,
    u: Expr,
    v: Expr,
    f: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> ProofResult:
    """Right-Leibniz transports with the PRIMED anchor:

    ``[u, f·v]' = f·[u,v]' + ρ'(u)(f)·v``,  ``ρ' = ρ∘Ψ``

    — requires the INITIAL bracket's declared right-Leibniz."""
    if not alg.declares("right-leibniz"):
        raise ProofFailure(
            "the transport needs the initial bracket's declared "
            "right-Leibniz"
        )
    engine = general_twist_engine(
        alg, registry, structure_rules=False, declared_rules=True
    )
    diff = Sum(
        twisted_bracket(alg, u, Product(f, v)),
        Neg(Product(f, twisted_bracket(alg, u, v))),
        Neg(
            Product(Act(twisted_anchor(alg, u), f), v)
        ),
    )
    return _zero_theorem(
        f"general_twist_right_leibniz_{alg.name}",
        "[u, f·v]' = f·[u,v]' + ρ'(u)(f)·v with ρ' = ρ∘Ψ — "
        "right-Leibniz transports through Ψ with the primed "
        "anchor separated out (13j)",
        diff,
        engine,
        registry,
        from_axioms=(
            f"right-Leibniz ({alg.name}, declared on the "
            "initial bracket)",
            "Ψ/Ψ⁻¹ C∞-linearity + invertibility",
        ),
        notes="directive 13j: the primed operator ρ' = ρ∘Ψ",
        label="right-Leibniz defect normalizes to 0",
    )


@prover()
def prove_general_twist_jacobi(
    alg: Algebroid,
    u: Expr,
    v: Expr,
    w: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> ProofResult:
    """Leibniz-Jacobi transports: the twisted Jacobiator is
    ``Ψ⁻¹`` of the initial one at ``(Ψu, Ψv, Ψw)``, cited as a
    declared-zero instance,

    ``[u,[v,w]']' = [[u,v]',w]' + [v,[u,w]']''

    — the FULL theorem needs the initial bracket's DECLARED
    ``jacobi``. Without it (but with some declared algebroid
    structure) the CONDITIONAL/structural form is returned instead:
    ``J'(u,v,w) = Ψ⁻¹ J(Ψu,Ψv,Ψw)`` with ``rhs`` the instance, NOT
    zero — every step of that chain holds with no Jacobi assumption.
    A bracket declaring
    nothing at all honest-fails: there is no structure to
    transport."""
    _require_some_structure(alg)
    engine = general_twist_engine(
        alg, registry, structure_rules=False
    )
    br = lambda a, b: twisted_bracket(alg, a, b)
    target = Sum(
        br(u, br(v, w)),
        Neg(br(br(u, v), w)),
        Neg(br(v, br(u, w))),
    )
    B = alg.bracket
    psi = twist_morphism(alg)
    pu, pv, pw = PsiSec(psi, u), PsiSec(psi, v), PsiSec(psi, w)
    instance = PsiInvSec(
        psi,
        Sum(
            B(pu, B(pv, pw)),
            Neg(B(B(pu, pv), pw)),
            Neg(B(pv, B(pu, pw))),
        ),
    )
    name = f"general_twist_jacobi_{alg.name}"
    label = (
        "twisted Jacobiator equals Ψ⁻¹ of the initial "
        "Jacobiator at (Ψu, Ψv, Ψw) — structural"
    )
    if not alg.declares("jacobi"):
        # CONDITIONAL form: only the structural identity is
        # recorded — lhs = J', rhs = Ψ⁻¹J (NOT zero), and the
        # statement says so explicitly.
        return _conditional_transport_theorem(
            name,
            (
                "STRUCTURAL identity only: J'(u,v,w) = "
                "Ψ⁻¹ J(Ψu,Ψv,Ψw). Leibniz-Jacobi transports "
                "through any invertible Ψ CONDITIONALLY — "
                "J' = 0 requires the initial bracket's "
                "Leibniz-Jacobi, which is NOT declared on "
                f"{alg.name!r} and is NOT established here (13j)"
            ),
            target,
            instance,
            engine,
            registry,
            notes=(
                "directive 13j general procedure — conditional form; "
                "declare 'jacobi' for the full theorem"
            ),
            label=label,
        )
    return _cited_transport_theorem(
        name,
        "[u,[v,w]']' = [[u,v]',w]' + [v,[u,w]']' — "
        "Leibniz-Jacobi transports through any invertible Ψ "
        "(13j)",
        target,
        instance,
        (
            "cite the initial bracket's Leibniz-Jacobi at "
            "(Ψu, Ψv, Ψw), carried through Ψ⁻¹"
        ),
        engine,
        registry,
        from_axioms=(
            f"Leibniz-Jacobi ({alg.name}, declared instance at "
            "(Ψu,Ψv,Ψw))",
            "Ψ/Ψ⁻¹ invertibility",
        ),
        notes="directive 13j general procedure",
        label=label,
        owner=alg,
        jacobi_of=(alg, psi, pu, pv, pw),  # licensed by the declared Leibniz-Jacobi of the initial bracket
    )


@prover()
def prove_general_twist_symmetric_part(
    alg: Algebroid,
    u: Expr,
    v: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
    declare_r_axioms: bool = False,
) -> ProofResult:
    """The symmetric part transports as the PRIMED Bourbaki data:

    ``[u,v]' + [v,u]' = 𝔻'g'(u,v)``,
    ``𝔻' = Ψ⁻¹∘𝔻``, ``g'(u,v) = g(Ψu, Ψv)``.

    The cited B (6.11) instance lives in the R-VALUED layer
    (``BMetric``/``BDop``), which NO central declaration certifies —
    the scalar ``symmetric-part`` flag speaks about ``EMetric``, a
    different node family with no verified identification between
    the two data sets. Hence:

    * ``declare_r_axioms=True`` — the caller EXPLICITLY declares
      B (6.11) for the R-valued data ``(g, 𝔻)`` used here; the full
      zero theorem is minted with that declaration on record;
    * default — only the CONDITIONAL/structural identity is
      returned (``lhs = target``, ``rhs`` = the Ψ-carried instance,
      NOT zero), every step of which needs no axiom of the initial
      data."""
    _require_some_structure(alg)
    engine = general_twist_engine(alg, registry)
    B = alg.bracket
    psi = twist_morphism(alg)
    pu, pv = PsiSec(psi, u), PsiSec(psi, v)
    instance = PsiInvSec(
        psi,
        Sum(
            B(pu, pv),
            B(pv, pu),
            Neg(BDop(alg, BMetric(alg, pu, pv))),
        ),
    )
    target = Sum(
        twisted_bracket(alg, u, v),
        twisted_bracket(alg, v, u),
        Neg(twisted_d(alg, twisted_metric(alg, u, v))),
    )
    name = f"general_twist_symmetric_part_{alg.name}"
    label = (
        "twisted symmetric part equals Ψ⁻¹ of the initial "
        "instance — structural"
    )
    if not declare_r_axioms:
        return _conditional_transport_theorem(
            name,
            "STRUCTURAL identity only: [u,v]' + [v,u]' − "
            "𝔻'g'(u,v) = Ψ⁻¹ of the initial B (6.11) combination "
            "at (Ψu, Ψv), with 𝔻' = Ψ⁻¹∘𝔻 and g' = g(Ψ·,Ψ·). "
            "The zero conclusion needs B (6.11) FOR THE R-VALUED "
            "data (g = BMetric, 𝔻 = BDop) — no central scalar "
            "declaration certifies it and it is NOT established "
            "here; pass declare_r_axioms=True to declare it "
            "explicitly (13j)",
            target,
            instance,
            engine,
            registry,
            notes=(
                "directive 13j: the primed operators 𝔻', g' — "
                "conditional form (2026-09-09 recheck, finding A)"
            ),
            label=label,
        )
    return _cited_transport_theorem(
        name,
        "[u,v]' + [v,u]' = 𝔻'g'(u,v) with 𝔻' = Ψ⁻¹∘𝔻 and "
        "g' = g(Ψ·,Ψ·) — the Bourbaki data transports with the "
        "primed operators separated out (13j)",
        target,
        instance,
        (
            "cite the initial B (6.11) symmetric part at "
            "(Ψu, Ψv), carried through Ψ⁻¹"
        ),
        engine,
        registry,
        from_axioms=(
            "B (6.11) symmetric part for the R-VALUED data — "
            "EXPLICITLY declared by the caller "
            "(declare_r_axioms=True); instance at (Ψu, Ψv)",
            "Ψ/Ψ⁻¹ invertibility + linearity",
        ),
        notes="directive 13j: the primed operators 𝔻', g'",
        label=label,
        owner=alg,
        source=_bourbaki_source("symmetric part"),
    )


@prover()
def prove_general_twist_invariance(
    alg: Algebroid,
    u: Expr,
    v: Expr,
    w: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
    declare_r_axioms: bool = False,
) -> ProofResult:
    """Metric invariance transports with the primed data:

    ``ℒ^R_{ρ'(u)} g'(v,w) = g'([u,v]', w) + g'(v, [u,w]')``

    — the ℒ^R operator itself is unchanged (it reads only the
    anchor direction, and ``ρ'(u) = ρ(Ψu)``).

    The cited B (7.8) instance lives in the R-VALUED layer
    (``BLieRE``/``BMetric``), which NO central declaration
    certifies — the scalar ``metric-invariance`` flag speaks about
    ``EMetric``. Hence:

    * ``declare_r_axioms=True`` — the caller EXPLICITLY declares
      B (7.8) for the R-valued data ``(g, ℒ^R)`` used here; the full
      zero theorem is minted with that declaration on record;
    * default — only the CONDITIONAL/structural identity is
      returned (``rhs`` = the instance, NOT zero)."""
    from jacopy.packages.generalized.bourbaki_structure import (
        BLieRE,
    )

    _require_some_structure(alg)
    engine = general_twist_engine(alg, registry)
    psi = twist_morphism(alg)
    pu, pv, pw = PsiSec(psi, u), PsiSec(psi, v), PsiSec(psi, w)
    B = alg.bracket
    g = lambda a, b: BMetric(alg, a, b)
    instance = Sum(
        BLieRE(alg, pu, g(pv, pw)),
        Neg(g(B(pu, pv), pw)),
        Neg(g(pv, B(pu, pw))),
    )
    target = Sum(
        BLieRE(alg, pu, twisted_metric(alg, v, w)),
        Neg(
            g(
                PsiSec(psi, twisted_bracket(alg, u, v)), pw
            )
        ),
        Neg(
            g(
                pv, PsiSec(psi, twisted_bracket(alg, u, w))
            )
        ),
    )
    name = f"general_twist_invariance_{alg.name}"
    label = (
        "twisted invariance equals the initial instance — "
        "structural"
    )
    if not declare_r_axioms:
        return _conditional_transport_theorem(
            name,
            "STRUCTURAL identity only: ℒ^R_{ρ'(u)} g'(v,w) − "
            "g'([u,v]', w) − g'(v, [u,w]') equals the initial "
            "B (7.8) combination at (Ψu, Ψv, Ψw), with "
            "g' = g(Ψ·,Ψ·) and ρ' = ρ∘Ψ. The zero conclusion "
            "needs B (7.8) FOR THE R-VALUED data (g = BMetric, "
            "ℒ^R = BLieRE) — no central scalar declaration "
            "certifies it and it is NOT established here; pass "
            "declare_r_axioms=True to declare it explicitly (13j)",
            target,
            instance,
            engine,
            registry,
            notes=(
                "directive 13j: g' = g(Ψ·,Ψ·), ρ' = ρ∘Ψ — conditional "
                "form (2026-09-09 recheck, finding A)"
            ),
            label=label,
        )
    return _cited_transport_theorem(
        name,
        "ℒ^R_{ρ'(u)} g'(v,w) = g'([u,v]', w) + g'(v, [u,w]') — "
        "metric invariance transports through Ψ with the primed "
        "metric and anchor (13j)",
        target,
        instance,
        (
            "cite the initial B (7.8) invariance at (Ψu, Ψv, Ψw)"
        ),
        engine,
        registry,
        from_axioms=(
            "B (7.8) metric invariance for the R-VALUED data — "
            "EXPLICITLY declared by the caller "
            "(declare_r_axioms=True); instance at (Ψu, Ψv, Ψw)",
            "Ψ/Ψ⁻¹ invertibility",
        ),
        notes="directive 13j: g' = g(Ψ·,Ψ·), ρ' = ρ∘Ψ",
        label=label,
        owner=alg,
        source=_bourbaki_source("invariance"),
    )
