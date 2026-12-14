"""
Nambu-Poisson structures and the higher Koszul bracket
— drinfeld paper
[arXiv:2312.06584 §6] eq (6.8).

A **Nambu-Poisson structure** of order ``p`` is a ``(p+1)``-vector
``Π`` (the fundamental identity is the DECLARED axiom).
Canonical definitions:

    (Πω)(f)      := Π(α₁, …, α_p, df)   for ω = α₁∧…∧α_p
                                         (the induced vector field),
    {f₁,…,f_p,g} := Π(df₁, …, df_p, dg)  (the Nambu bracket),
    [ω, η]_Π     := L_{Πω} η − ι_{Πη} dω  (the higher Koszul bracket
                                           on p-forms — Dorfman-type).

The bracket is built ENTIRELY from the existing TM Cartan machinery
(``L``, ``ι``, ``d``) plus the single new atom ``Πω``
(:class:`NambuSharpVF`, the SharpVF pattern at arity p).

Mechanical theorems (concrete ``p``; checked for p = 2 and p = 3):

* **p = 1 consistency**: for a bivector the Dorfman-type formula
  equals the Koszul bracket on 1-forms (via the magic formula —
  definitional, 26 steps).
* **right-Leibniz**: ``[ω, f·η]_Π = f·[ω,η]_Π + (Πω)(f)·η`` —
  the Leibniz-algebroid anchor property, declaration-free.
* **exact symmetric part**: ``[ω,η]_Π + [η,ω]_Π =
  d(ι_{Πω}η + ι_{Πη}ω)`` — the bracket is NOT antisymmetric for
  p ≥ 2 (Leibniz, not Lie), but its symmetric
  part is EXACT (the Dorfman pattern); at p = 1 the inner sum
  vanishes by alternation and antisymmetry is recovered.
"""

from __future__ import annotations
from jacopy.core.expr import slots_reduce_ex
from jacopy.core.trust import same_value as _same_value
from jacopy.core.trust import _bind_structure

from typing import Any, Optional

from jacopy.algebra.derivation import Act, Derivation, degree_of
from jacopy.core.expr import Expr, Integer, Neg, Sum
from jacopy.core.multi_eval import MultiEval
from jacopy.core.registry import PropertyRegistry
from jacopy.core.symbolic_degree import Degree
from jacopy.core.wedge import Wedge
from jacopy.proof.chain import ProofChain
from jacopy.proof.expansion import Definition, ExpansionEngine
from jacopy.proof.strategies import ExpandAndSimplify
from jacopy.central.calculus.scalars import is_scalar_function, scalar_split
from jacopy.central.objects.interior import Interior
from jacopy.central.objects.multivector import PVector
from jacopy.central.tangent.exterior import CARTAN_TM, d

# Structure-free rules, moved to the central layer; re-exported here
# so every existing import path keeps the SAME class objects.
from jacopy.central.calculus.slot_rules import (  # noqa: F401  (re-export)
    TrivialZeroSumDefinition,
    WedgeZeroNegDefinition,
)
from jacopy.central.tangent.cartan_rules import (  # noqa: F401  (re-export)
    DSquaredZeroDefinition,
    DWedgeLeibnizDefinition,
)
from jacopy.proof.result import ProofResult, prove as _kernel_prove, prover


#: The declarable axioms of a Nambu-Poisson structure:
#: ``"fundamental-identity"`` — the Nambu fundamental identity (the
#: Poisson condition for ``p = 1``): ``[Πω, Πη] = Π[ω, η]_Kos`` and its
#: pairing-swap consequence. Nothing else is ever assumed.
NAMBU_DECLARATIONS = ("fundamental-identity",)

#: The PARAMETRIC declarations of a Nambu-Poisson structure, as
#: ``(key, parameter)`` pairs: ``("twisted-fundamental-identity", H)`` — the
#: H-twisted fundamental identity (TW (7.25) with H: ``R′_H = 0``) for the
#: twist ``H`` (an Expr, a ``(p+2)``-form), licensing
#: :class:`~jacopy.packages.drinfeld.roytenberg.TwistedFIDeclaration`.
NAMBU_PARAMETRIC_DECLARATIONS = ("twisted-fundamental-identity",)


def _checked_declarations(declare, plain, parametric, what: str) -> frozenset:
    """THE validation of a structure's declarations: a plain key of
    ``plain``, or a ``(key, Expr)`` pair with ``key`` in ``parametric``
    (shared by the Nambu and Poisson structures)."""
    from jacopy.core.expr import Expr

    decl = frozenset(declare)
    bad = [
        d for d in decl
        if not (
            (isinstance(d, str) and d in plain)
            or (isinstance(d, tuple) and len(d) == 2 and d[0] in parametric and isinstance(d[1], Expr))
        )
    ]
    if bad:
        raise ValueError(
            f"unknown {what} declaration(s) {sorted(bad, key=repr)}; known: {plain}, "
            f"parametric (key, Expr): {parametric}"
        )
    return decl


class NambuPoissonStructure:
    """``(M, Π)`` — a Nambu-Poisson structure of order ``p``
    (``Π`` a ``(p+1)``-vector). The fundamental identity is a DECLARED
    axiom carried BY THE STRUCTURE (``declare=(…)`` /
    :meth:`with_declarations`); a structure without it assumes
    nothing. Two structures with the same ``Π`` and different
    declarations are different owners (the weaker one is a
    sub-structure of the stronger one, see
    :func:`jacopy.proof.ownership.is_substructure`)."""

    __slots__ = ("_pi", "_p", "_declarations")
    __reduce_ex__ = slots_reduce_ex  # every pickle protocol (review K-65)

    def __init__(self, pi: PVector, *, declare=()) -> None:
        if not isinstance(pi, PVector):
            raise TypeError(
                "NambuPoissonStructure requires a PVector"
            )
        from jacopy.central.objects.kind import own_degree  # noqa: WPS433 - THE degree judge (F26-T T0.0)

        degree = own_degree(pi, mode="raw")
        n = degree.as_int()
        if n is None:
            raise ValueError(
                "a Nambu-Poisson structure needs a (p+1)-vector of concrete "
                f"degree, got degree {degree} (symbolic)"
            )
        order = n - 1
        if order < 1:
            raise ValueError(
                "a Nambu-Poisson structure needs a (p+1)-vector "
                "with p ≥ 1"
            )
        self._pi = pi
        self._p = order
        self._declarations = _checked_declarations(declare, NAMBU_DECLARATIONS, NAMBU_PARAMETRIC_DECLARATIONS, "Nambu")

    @property
    def pi(self) -> PVector:
        return self._pi

    @property
    def p(self) -> int:
        """The form degree the bracket acts on."""
        return self._p

    @property
    def name(self) -> str:
        """The tree-visible name of the structure (its multivector)."""
        return self._pi._repr_inner()

    @property
    def declarations(self) -> frozenset:
        return self._declarations

    def declares(self, key: str) -> bool:
        return key in self._declarations

    def with_declarations(self, *declare) -> "NambuPoissonStructure":
        """The same structure with additional declared axioms."""
        return NambuPoissonStructure(self._pi, declare=tuple(self._declarations) + tuple(declare))

    def sharp_vf(self, omega: Expr) -> "NambuSharpVF":
        """``Πω`` — the induced vector field of a p-form."""
        return NambuSharpVF(self._pi, omega)

    # ---- structure provider ------------------------------------------- #

    def engine_rules(self, registry=None, *, phase=None):
        """The rules THIS structure contributes to an engine, each
        owned by the structure and keyed by ``(class, Π)``:

        * phase ``"sharp"`` — the definitional sharp rules (action,
          linearity);
        * phase ``"pairing"`` — the sharp pairing evaluation;
        * phase ``"declared"`` — the fundamental-identity rule, ONLY
          when the structure declares ``"fundamental-identity"`` (its
          pairing-swap consequence is no rule: a builder cites the derived
          record, :func:`~jacopy.packages.drinfeld.tilde_calculus.fi_pairing_swap`).

        ``phase=None`` returns all three in that order. Structure-free
        rules (the Cartan base, wedge/slot laws) are not the
        structure's business — the engine builders add them once."""
        from jacopy.packages.drinfeld.tilde_calculus import (
            NambuMorphismDeclaration,
            NambuSharpPairingEvalDefinition,
        )

        groups = {
            "sharp": lambda: [NambuSharpActionDefinition(self, registry), NambuSharpLinearityDefinition(self, registry)],
            "pairing": lambda: [NambuSharpPairingEvalDefinition(self, registry)],
            "declared": lambda: (
                [NambuMorphismDeclaration(self)]
                if self.declares("fundamental-identity") else []
            ),
        }
        if phase is not None and phase not in groups:
            raise ValueError(f"unknown phase {phase!r}; known: {tuple(groups)}")
        out = []
        for ph in ([phase] if phase is not None else list(groups)):
            for rule in groups[ph]():
                # bound to this structure once (the rule's owner and identity are sealed)
                _bind_structure(rule, self, identity=(type(rule).__name__, self.name))
                out.append(rule)
        return out

    def identity_fields(self):
        """The structure's IDENTITY FIELDS — its multivector (the
        declarations are hypotheses, not identity). Read by the calculus
        identity (:meth:`~jacopy.central.calculus.BracketCalculus.identity_fields`)."""
        return (self._pi,)

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, NambuPoissonStructure)
            and self._pi == other._pi
            and self._declarations == other._declarations
        )

    def __hash__(self) -> int:
        return hash(("nambu-structure", self._pi, self._declarations))

    def __repr__(self) -> str:
        decl = f", declare={sorted(self._declarations, key=repr)}" if self._declarations else ""
        return f"NambuPoissonStructure({self._pi!r}, p={self._p}{decl})"


def nambu_structure(
    name: str = "Π", *, p: int = 2, declare=()
) -> NambuPoissonStructure:
    """Create a Nambu-Poisson structure with a fresh
    ``(p+1)``-vector; ``declare=("fundamental-identity",)`` opts into
    the fundamental identity as the structure's own assumption."""
    return NambuPoissonStructure(PVector(name, degree=p + 1), declare=declare)


class NambuSharpVF(Derivation):
    """``Πω`` — the vector field induced by contracting the
    ``(p+1)``-vector with a p-form (degree-0 derivation, wedge
    degree 1 — the SharpVF pattern at arity p)."""

    __slots__ = ("_pi", "_omega")
    linear_edges = ((0, "any"),)
    #: a vector field on M when its value typing says so (kernel grant condition, K-SAG F25)
    acts_as_tangent_vector_field = "typed-tm-vector"

    #: Parametric operator: its parameters are the identity, the name only
    #: displays them (field contract, K1-16).
    display_name_is_identity = False
    #: The owner structure data: identity, never walked nor substituted.
    reference_fields = ('_pi',)

    def __init__(
        self, pi: PVector, omega: Expr, *, name: Optional[str] = None
    ) -> None:
        if not isinstance(pi, PVector):
            raise TypeError("NambuSharpVF requires a PVector")
        if not isinstance(omega, Expr):
            raise TypeError("NambuSharpVF requires an Expr form")
        super().__init__("NambuSharpVF", degree=0)
        self._init_display(name, f"{pi._repr_inner()}({omega._repr_inner()})")
        self._pi = pi
        self._omega = omega

    @property
    def pi(self) -> PVector:
        return self._pi

    @property
    def omega(self) -> Expr:
        return self._omega

    @property
    def wedge_degree(self) -> Degree:
        return Degree.const(1)

    @property
    def rewritable_slots(self):
        return (self._omega,)

    #: a vector field (a derivation): nothing is written before its operand
    written_before_operand = ()

    def with_slots(self, omega: Expr) -> "NambuSharpVF":
        from jacopy.core.fields import rebuilt_as  # noqa: WPS433 - THE class-keeping rebuild

        from jacopy.core.fields import rebuilt_display_name

        return rebuilt_as(self, NambuSharpVF(self._pi, omega, name=rebuilt_display_name(self, (omega,))))

    def value_kind(self, registry=None):
        """THE typing (K-SAG F25): ``Πω`` of a ``(p+1)``-vector and a
        ``p``-form of its bundle is a vector field on that bundle."""
        from jacopy.central.objects.kind import Kind, MISMATCH, own_degree, typed_from_operands

        n = own_degree(self._pi, mode="raw").as_int()
        if n is None or n < 2:
            return MISMATCH if n is not None else Kind("unknown")
        return typed_from_operands(Kind("vector", bundle=self._pi.bundle),
                                   ((self._omega, "form", n - 1), (self._pi, "multivector")), registry, one_bundle=True)

    def _key(self) -> Any:
        return (self._degree, self._pi, self._omega)


class NambuSharpActionDefinition(Definition):
    """``(Πω)(f) → Π(α₁,…,α_p, df)`` when ``ω = α₁∧…∧α_p``
    decomposes into determinable 1-form factors (a single 1-form at
    p = 1). Opaque p-forms stay INERT — honest: the contraction of
    an atomic ``Π`` with an atomic p-form has nothing to expand
    into."""

    anchor = Act

    def __init__(
        self,
        structure: NambuPoissonStructure,
        registry: Optional[PropertyRegistry] = None,
    ) -> None:
        self._N = structure
        self._registry = registry
        self.name = (
            f"Nambu sharp action ({structure.pi._repr_inner()}): "
            "(Πω)(f) = Π(α₁,…,α_p, df) on decomposable ω"
        )

    def _legs(self, omega: Expr):
        p = self._N.p
        if p == 1:
            factors = [omega]
        elif isinstance(omega, Wedge) and len(omega.children) == p:
            factors = list(omega.children)
        else:
            return None
        from jacopy.central.objects.kind import is_one_form_leg

        # every leg a 1-form leg (a 1-VECTOR has degree 1 too; T2b L1-3),
        # the p = 1 leg included
        if not all(is_one_form_leg(leg, self._registry) for leg in factors):
            return None
        return factors

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr, getattr(self, "_registry", getattr(self, "_r", None)))

    def _matches_shape(self, expr: Expr) -> bool:
        return (
            isinstance(expr, Act)
            and isinstance(expr.op, NambuSharpVF)
            and _same_value(expr.op.pi, self._N.pi)
            and self._legs(expr.op.omega) is not None
            # a vector field acts on FUNCTIONS: Π(ω)(X) is no evaluation
            and is_scalar_function(expr.arg, self._registry)
        )

    def rewrite(self, expr: Expr) -> Expr:
        legs = self._legs(expr.op.omega)
        return MultiEval(
            self._N.pi,
            *legs,
            d(expr.arg),
            alternating=True,
            slot_kind="covector",
        )


class NambuSharpLinearityDefinition(Definition):
    """ℝ/C∞-structure of ``Πω`` in the form slot: sums, negations,
    zeros and certainly-scalar factors pull out (the contraction is
    tensorial — the SharpVFLinearity pattern)."""

    anchor = NambuSharpVF

    def __init__(
        self,
        structure: NambuPoissonStructure,
        registry: Optional[PropertyRegistry] = None,
    ) -> None:
        self._N = structure
        self._registry = registry
        self.name = (
            "Nambu sharp linearity: Π(fω + η) = f·Πω + Πη"
        )

    def _scalar_split(self, a: Expr, pi: Expr):
        """``(scalars, core)`` — pull ALL certainly-scalar factors
        out of a Product slot, whatever their position (scalars are
        central: degree-0 factors commute with everything, so the
        split is value-preserving)."""
        # THE scalar pull-out (scalars.scalar_split): a numeral 0 stays in the slot (THE
        # multilinear zero types it there — K-SAG F25, the §9.4 rule), and a function declared
        # NonCommuting is never moved past another factor (K-SAG F25-5 T5-D2); the pulled factor
        # passes the multivector written before the slot
        split = scalar_split(a, self._registry, passes=(pi,), anywhere=True)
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
            isinstance(expr, NambuSharpVF)
            and _same_value(expr.pi, self._N.pi)
        ):
            return False
        a = expr.omega
        if isinstance(a, (Sum, Neg)) or a == Integer(0):
            return True
        return self._scalar_split(a, expr.pi) is not None

    def requirements(self, expr: Expr):
        """A pulled factor may move, commutes with the factors written
        before it, and passes the multivector ``Π`` written before the slot
        (THE order judgment; K-SAG F25-6 lane O, F26-KO r5 item 1); a sum, a
        negation, the zero move nothing."""
        from jacopy.central.calculus.scalars import pull_requirements

        a = expr.omega
        if isinstance(a, (Sum, Neg)) or a == Integer(0):
            return ()
        split = self._scalar_split(a, expr.pi)
        return () if split is None else pull_requirements(a, split[0], registry=self._registry,
                                                          passes=(expr.pi,), module=True)

    def rewrite(self, expr: Expr) -> Expr:
        from jacopy.core.expr import Product

        a = expr.omega
        if a == Integer(0):
            return Integer(0)
        if isinstance(a, Sum):
            return Sum(*(expr.with_slots(c) for c in a.children))
        if isinstance(a, Neg):
            return Neg(expr.with_slots(a.arg))
        scalars, core = self._scalar_split(a, expr.pi)
        return Product(*scalars, expr.with_slots(core))


def nambu_koszul_bracket(
    N: NambuPoissonStructure, omega: Expr, eta: Expr
) -> Expr:
    """``[ω, η]_Π := L_{Πω} η − ι_{Πη} dω`` — the higher Koszul
    bracket on p-forms (Dorfman-type; a Leibniz-algebroid bracket,
    NOT antisymmetric for p ≥ 2)."""
    return Sum(
        Act(CARTAN_TM.lie(N.sharp_vf(omega)), eta),
        Neg(Act(Interior(N.sharp_vf(eta)), d(omega))),
    )


def nambu_engine(
    N: NambuPoissonStructure,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> ExpansionEngine:
    """The tangent engine + the Nambu sharp rules."""
    from jacopy.central.calculus import (
        HeadScalarDefinition,
        MultiEvalArgLinearityDefinition,
    )
    from jacopy.central.calculus.indexed_rules import (
        WedgeEvalDefinition,
    )
    from jacopy.central.tangent.tangent_expansion import tangent_engine
    from jacopy.central.tangent.lie_bracket import (
        LieBracketLeibnizDefinition,
    )

    engine = tangent_engine(registry=registry)
    for rule in N.engine_rules(registry, phase="sharp"):
        engine.register(rule)
    engine.register(HeadScalarDefinition(registry))
    engine.register(MultiEvalArgLinearityDefinition(registry))
    engine.register(WedgeEvalDefinition(registry))
    engine.register(DSquaredZeroDefinition())
    engine.register(DWedgeLeibnizDefinition(registry))
    engine.register(WedgeZeroNegDefinition())
    engine.register(TrivialZeroSumDefinition())
    engine.register(LieBracketLeibnizDefinition(registry))
    return engine


# --------------------------------------------------------------------- #
# Theorems                                                               #
# --------------------------------------------------------------------- #


def _ev(expr: Expr, slots) -> Expr:
    from jacopy.core.pairing import Pairing

    if len(slots) == 1:
        return Pairing(expr, slots[0])
    return MultiEval(
        expr, *slots, alternating=True, slot_kind="vector"
    )


@prover()
def prove_nambu_right_leibniz(
    N: NambuPoissonStructure,
    omega: Expr,
    eta: Expr,
    f: Expr,
    slots,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> ProofResult:
    """``[ω, f·η]_Π = f·[ω,η]_Π + (Πω)(f)·η`` evaluated on the given
    vector slots — the Leibniz-algebroid anchor property of ``Πω``,
    declaration-free."""
    from jacopy.core.expr import Product

    lhs = _ev(
        nambu_koszul_bracket(N, omega, Product(f, eta)), slots
    )
    rhs = _ev(
        Sum(
            Product(f, nambu_koszul_bracket(N, omega, eta)),
            Product(Act(N.sharp_vf(omega), f), eta),
        ),
        slots,
    )
    return _kernel_prove(lhs, rhs, method=ExpandAndSimplify(), registry=registry, engine=nambu_engine(N, registry=registry))


@prover()
def prove_nambu_symmetric_part_exact(
    N: NambuPoissonStructure,
    omega: Expr,
    eta: Expr,
    slots,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> ProofResult:
    """``[ω,η]_Π + [η,ω]_Π = d(ι_{Πω}η + ι_{Πη}ω)`` — the symmetric
    part is EXACT (Dorfman pattern; via the magic formula,
    declaration-free). For p ≥ 2 the right side is genuinely nonzero
    (Leibniz, not Lie); at p = 1 it vanishes by alternation."""
    lhs = _ev(
        Sum(
            nambu_koszul_bracket(N, omega, eta),
            nambu_koszul_bracket(N, eta, omega),
        ),
        slots,
    )
    rhs = _ev(
        d(
            Sum(
                Act(Interior(N.sharp_vf(omega)), eta),
                Act(Interior(N.sharp_vf(eta)), omega),
            )
        ),
        slots,
    )
    return _kernel_prove(lhs, rhs, method=ExpandAndSimplify(), registry=registry, engine=nambu_engine(N, registry=registry))


@prover()
def prove_dorfman_form_reduces_to_koszul_at_p1(
    P,
    alpha: Expr,
    beta: Expr,
    Y: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> ProofResult:
    """p = 1 consistency: for a Poisson bivector the Dorfman-type
    formula equals the Koszul bracket on 1-forms,
    ``⟨L_{π♯α}β − ι_{π♯β}dα, Y⟩ = ⟨[α,β]_π, Y⟩`` (via the magic
    formula — definitional)."""
    from jacopy.core.pairing import Pairing
    from jacopy.packages.poisson.core import SharpVF
    from jacopy.packages.poisson.koszul_forms import koszul_bracket
    from jacopy.packages.poisson.showcase import showcase_engine

    lhs = Sum(
        Pairing(
            Act(CARTAN_TM.lie(SharpVF(P.pi, alpha)), beta), Y
        ),
        Neg(
            Pairing(
                Act(Interior(SharpVF(P.pi, beta)), d(alpha)), Y
            )
        ),
    )
    rhs = Pairing(koszul_bracket(P, alpha, beta), Y)
    return _kernel_prove(lhs, rhs, method=ExpandAndSimplify(), registry=registry, engine=showcase_engine(
            P, registry=registry, declare_poisson=False
        ))


class NambuFIDeclaration(Definition):
    """The DECLARED fundamental identity, in its bracket-morphism
    face on exact generators [DD (6.9), arXiv:2312.06584: the R-twist
    ``[Πω,Πη] − Π[ω,η]``; that it vanishes iff ``Π`` is Nambu-Poisson
    is the remark after DD (6.13), citing their ref. [122]]:

        (Π(L_{Πω} η))(h) → (Πω)(Πη(h)) − (Πη)(Πω(h))

    for ``ω, η`` wedges of EXACT 1-forms (where ``dω = 0`` collapses
    the bracket to its ``L``-piece, so ``L_{Πω}η = [ω,η]_Π``).
    Expansion direction: the output is nested sharp actions, which
    the action rule turns into nested Nambu brackets — no ``L``-slot
    sharp survives, so the rewrite terminates."""

    role = "assumption"  # a declared axiom, not a definition

    anchor = (Act, MultiEval)  # the action and, at p = 1, its evaluation

    def __init__(
        self,
        structure: NambuPoissonStructure,
        registry: Optional[PropertyRegistry] = None,
    ) -> None:
        self._N = structure
        self._registry = registry
        self.owner = structure  # the licence owner IS the structure the rule operates on (sealed)
        self.name = (
            f"declared Nambu FI ({structure.pi._repr_inner()}): "
            "Π(L_{Πω}η) = [Πω, Πη] on exact generators"
        )

    def _exact_wedge(self, omega: Expr) -> bool:
        from jacopy.packages.poisson.showcase import is_exact_form

        p = self._N.p
        if p == 1:
            return is_exact_form(omega)
        return (
            isinstance(omega, Wedge)
            and len(omega.children) == p
            and all(is_exact_form(c) for c in omega.children)
        )

    def _split(self, expr: Expr):
        """``(ω₁, ω₂, h, sign)`` of the site, else ``None``. Two faces of ONE
        value: the action ``(Π(L_{Πω}η))(h)``, and — at ``p = 1``, where the
        sharp action unfolds it first — its evaluation ``Π(L_{Πω}η, dh)`` (in
        either slot order, ``Π`` alternating). The declared identity is about
        the value, so it reads both (K-SAG F25G3 math M-3: the p = 1 FI was
        inert behind the action rule)."""
        from jacopy.central.calculus.bracket_calculus import (
            LieDerivative,
            belongs_to,
        )

        sign = 1
        if (
            isinstance(expr, Act)
            and isinstance(expr.op, NambuSharpVF)
            and _same_value(expr.op.pi, self._N.pi)
        ):
            w, h = expr.op.omega, expr.arg
        elif (
            self._N.p == 1
            and isinstance(expr, MultiEval)
            and _same_value(expr.head, self._N.pi)
            and expr.arity == 2
        ):
            a, b = expr.args
            if _exact_of(b) is not None:
                w, h = a, _exact_of(b)
            elif _exact_of(a) is not None:
                w, h, sign = b, _exact_of(a), -1
            else:
                return None
            if not is_scalar_function(h, self._registry):
                return None
        else:
            return None
        # the FI is a statement about the ORDINARY Lie derivative
        # L^{TM}; the L of another calculus in the same direction is a
        # different operator (e.g. a zero-anchor,
        # zero-bracket B has L^B η = 0 while [Πω, Πη](h) ≠ 0)
        if not (
            isinstance(w, Act)
            and isinstance(w.op, LieDerivative)
            and belongs_to(w.op, CARTAN_TM)
        ):
            return None
        inner_vf = w.op.vector
        if not (
            isinstance(inner_vf, NambuSharpVF)
            and _same_value(inner_vf.pi, self._N.pi)
        ):
            return None
        omega1 = inner_vf.omega
        omega2 = w.arg
        if not (
            self._exact_wedge(omega1) and self._exact_wedge(omega2)
        ):
            return None
        return omega1, omega2, h, sign

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr, getattr(self, "_registry", getattr(self, "_r", None)))

    def _matches_shape(self, expr: Expr) -> bool:
        return self._split(expr) is not None

    def rewrite(self, expr: Expr) -> Expr:
        omega1, omega2, h, sign = self._split(expr)
        X1 = NambuSharpVF(self._N.pi, omega1)
        X2 = NambuSharpVF(self._N.pi, omega2)
        out = Sum(
            Act(X1, Act(X2, h)), Neg(Act(X2, Act(X1, h)))
        )
        return out if sign == 1 else Neg(out)


def _exact_of(x: Expr):
    """``h`` when ``x`` is the ordinary differential ``d h``, else ``None``."""
    from jacopy.central.calculus.bracket_calculus import ExteriorDerivative, belongs_to

    if isinstance(x, Act) and isinstance(x.op, ExteriorDerivative) and belongs_to(x.op, CARTAN_TM):
        return x.arg
    return None


@prover()
def prove_nambu_leibniz_jacobi_on_exacts(
    N: NambuPoissonStructure,
    F,
    G,
    H,
    slots,
    *,
    registry: Optional[PropertyRegistry] = None,
    declare_fi: bool = True,
    max_steps: int = 20000,
) -> ProofResult:
    """The Leibniz-Jacobi identity of the higher
    Koszul bracket on EXACT wedge generators
    (``ω = dF₁∧…∧dF_p`` etc.), under the DECLARED fundamental
    identity:

        [ω, [η, μ]_Π]_Π = [[ω, η]_Π, μ]_Π + [η, [ω, μ]_Π]_Π.

    ``F, G, H`` are p-tuples of functions; honest fail without the
    FI declaration (tested)."""
    def wedge_of(fs):
        legs = [d(f) for f in fs]
        return legs[0] if len(legs) == 1 else Wedge(*legs)

    om, et, mu = wedge_of(F), wedge_of(G), wedge_of(H)
    lhs = _ev(
        nambu_koszul_bracket(
            N, om, nambu_koszul_bracket(N, et, mu)
        ),
        slots,
    )
    rhs = _ev(
        Sum(
            nambu_koszul_bracket(
                N, nambu_koszul_bracket(N, om, et), mu
            ),
            nambu_koszul_bracket(
                N, et, nambu_koszul_bracket(N, om, mu)
            ),
        ),
        slots,
    )
    engine = nambu_engine(N, registry=registry)
    if declare_fi:
        engine.register(NambuFIDeclaration(N, registry))
    return _kernel_prove(lhs, rhs, method=ExpandAndSimplify(), registry=registry, engine=engine, max_steps=max_steps)


# ------------------------------------------------------------------- #
# Dialect bridge: the order-1 Nambu sharp IS the Poisson sharp         #
# ------------------------------------------------------------------- #


def poisson_view(structure: NambuPoissonStructure):
    """The order-1 Nambu structure read as a
    :class:`~jacopy.packages.poisson.core.PoissonStructure` on the
    SAME bivector (so Poisson-package theorems — the general Koszul
    Jacobi theorem, the tilde calculus — can be cited against
    Nambu-dialect expressions through
    :class:`NambuToPoissonSharpDefinition`)."""
    from jacopy.packages.poisson.core import PoissonStructure

    if structure.p != 1:
        raise ValueError(
            "only an order-1 Nambu structure (a bivector) has a "
            "Poisson view"
        )
    return PoissonStructure(structure.pi)


class NambuToPoissonSharpDefinition(Definition):
    """THE DIALECT BRIDGE: at p = 1 the Nambu sharp node
    ``Π(ω)`` and the Poisson sharp node ``π♯(ω)`` denote the same
    vector field ``θ♯ω`` (both act as ``f ↦ −θ(df, ω) = θ(ω, df)``);
    the two packages grew separate node families (Nambu:
    ``NambuSharpVF`` + the ``ℒ_{Πω}η − ι_{Πη}dω`` Koszul formula;
    Poisson: ``SharpVF`` + the ``KoszulBracket`` atom). This rule
    rewrites the Nambu node into the Poisson node, so Poisson-dialect
    theorems can be cited on Nambu-dialect expressions:

        Π(ω) → π♯(ω)      (same bivector, p = 1 only)."""

    anchor = NambuSharpVF

    def __init__(self, structure: NambuPoissonStructure) -> None:
        if structure.p != 1:
            raise ValueError("the dialect bridge is a p = 1 statement")
        self._N = structure
        self.name = (
            f"dialect bridge ({structure.pi._repr_inner()}): "
            "Nambu sharp Π(ω) → Poisson sharp π♯(ω)"
        )

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr)

    def _matches_shape(self, expr: Expr) -> bool:
        return isinstance(expr, NambuSharpVF) and _same_value(expr.pi, self._N.pi)

    def rewrite(self, expr: Expr) -> Expr:
        from jacopy.packages.poisson.core import SharpVF

        return SharpVF(expr.pi, expr.omega)
