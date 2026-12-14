"""
The Poisson core.

A **Poisson structure** is a bivector ``π`` with ``[π, π]_SN = 0``.
Canonical definitions (definition policy §1):

    {f, g}  := π(df, dg)          (the Poisson bracket),
    X_f(g)  := {f, g}             (the Hamiltonian vector field),
    ⟨β, π♯(α)⟩ := π(α, β)         (the sharp evaluation).

``[π, π]_SN = 0`` is the DECLARED axiom of the structure (the
``poisson`` declaration — opt-in engine rule, the package analogue of
the algebroid declaration system); everything ℝ/C∞-structural about
``{·,·}`` is a THEOREM of the definitions:

* antisymmetry ``{f, g} = −{g, f}`` (the alternating evaluation),
* Leibniz ``{f, g·h} = g·{f, h} + h·{f, g}``,
* ``{f, c} = 0`` for constants,
* the sharp/Hamiltonian coincidence ``⟨dg, π♯(df)⟩ = {f, g}``.

The Jacobi identity of ``{·,·}`` is NOT free: it is equivalent to
``[π,π]_SN = 0`` and arrives with the cotangent-algebroid showcase
(:mod:`jacopy.packages.poisson.showcase`).
"""

from __future__ import annotations
from jacopy.core.expr import slots_reduce_ex
from jacopy.core.trust import _bind_structure
from jacopy.core.trust import same_value as _same_value

from typing import Any, Optional, Tuple

from jacopy.algebra.derivation import Act, Derivation
from jacopy.bibliography import cite
from jacopy.brackets.base import BracketApply
from jacopy.core.expr import Atom, Expr, Integer, Neg, Product, Sum
from jacopy.core.multi_eval import MultiEval
from jacopy.core.pairing import Pairing
from jacopy.core.registry import PropertyRegistry
from jacopy.core.symbolic_degree import Degree
from jacopy.proof.chain import ProofChain
from jacopy.proof.expansion import Definition, ExpansionEngine
from jacopy.proof.strategies import ExpandAndSimplify
from jacopy.central.calculus.scalars import is_scalar_function, scalar_split
from jacopy.central.objects.multivector import PVector, bivector
from jacopy.central.objects.musical import Sharp
from jacopy.central.tangent.exterior import d
from jacopy.central.tangent.schouten import SN
from jacopy.proof.result import ProofResult, prove as _kernel_prove, prover


class PoissonBracketValue(Atom):
    """``{f, g}`` — a Poisson bracket value, a scalar function
    (canonical definition ``{f,g} = π(df, dg)``)."""

    __slots__ = ("_pi", "_f", "_g")
    linear_edges = ((0, "function"), (1, "function"))  # bilinear in the FUNCTIONS f, g

    #: The owner structure's bivector: identity, never walked nor
    #: substituted (field contract, K1-16).
    reference_fields = ("_pi",)

    def __init__(self, pi: PVector, f: Expr, g: Expr) -> None:
        if not isinstance(pi, PVector):
            raise TypeError("PoissonBracketValue requires a PVector")
        for s in (f, g):
            if not isinstance(s, Expr):
                raise TypeError(
                    "PoissonBracketValue requires Expr functions"
                )
        self._pi = pi
        self._f = f
        self._g = g

    @property
    def pi(self) -> PVector:
        return self._pi

    @property
    def f(self) -> Expr:
        return self._f

    @property
    def g(self) -> Expr:
        return self._g

    @property
    def degree(self) -> Degree:
        return Degree.const(0)

    @property
    def rewritable_slots(self):
        return (self._f, self._g)

    def with_slots(self, f: Expr, g: Expr) -> "PoissonBracketValue":
        from jacopy.core.fields import rebuilt_as  # noqa: WPS433 - THE class-keeping rebuild

        return rebuilt_as(self, PoissonBracketValue(self._pi, f, g))

    def value_kind(self, registry=None):
        """THE typing (K-SAG F25): ``{f, g}`` of a bivector on two
        functions is a function."""
        from jacopy.central.objects.kind import FUNCTION, MISMATCH, own_degree, typed_from_operands

        if own_degree(self._pi, mode="raw") != Degree.const(2):
            return MISMATCH
        return typed_from_operands(FUNCTION, ((self._f, "function"), (self._g, "function")), registry)

    def _key(self) -> Any:
        return (self._pi, self._f, self._g)

    def _repr_inner(self) -> str:
        return (
            "{" + self._f._repr_inner() + "," + self._g._repr_inner() + "}"
        )


class HamiltonianVF(Derivation):
    """``X_f`` — the Hamiltonian vector field of ``f`` (degree-0
    derivation, wedge degree 1); canonical action ``X_f(g) = {f,g}``."""

    __slots__ = ("_pi", "_f")
    linear_edges = ((0, "any"),)
    #: a vector field on M when its value typing says so (kernel grant condition, K-SAG F25)
    acts_as_tangent_vector_field = "typed-tm-vector"

    #: Parametric operator: its parameters are the identity, the name only
    #: displays them (field contract, K1-16).
    display_name_is_identity = False
    #: The owner structure data: identity, never walked nor substituted.
    reference_fields = ('_pi',)

    def __init__(
        self, pi: PVector, f: Expr, *, name: Optional[str] = None
    ) -> None:
        if not isinstance(pi, PVector):
            raise TypeError("HamiltonianVF requires a PVector")
        if not isinstance(f, Expr):
            raise TypeError("HamiltonianVF requires an Expr function")
        super().__init__("HamiltonianVF", degree=0)
        self._init_display(name, f"X_{f._repr_inner()}")
        self._pi = pi
        self._f = f

    @property
    def pi(self) -> PVector:
        return self._pi

    @property
    def f(self) -> Expr:
        return self._f

    @property
    def wedge_degree(self) -> Degree:
        return Degree.const(1)

    @property
    def rewritable_slots(self):
        return (self._f,)

    #: a vector field (a derivation): nothing is written before its operand
    written_before_operand = ()

    def with_slots(self, f: Expr) -> "HamiltonianVF":
        from jacopy.core.fields import rebuilt_as  # noqa: WPS433 - THE class-keeping rebuild

        from jacopy.core.fields import rebuilt_display_name

        return rebuilt_as(self, HamiltonianVF(self._pi, f, name=rebuilt_display_name(self, (f,))))

    def value_kind(self, registry=None):
        """THE typing (K-SAG F25): ``X_f`` of a bivector and a function is
        a vector field on the bivector's bundle."""
        from jacopy.central.objects.kind import Kind, MISMATCH, own_degree, typed_from_operands

        if own_degree(self._pi, mode="raw") != Degree.const(2):
            return MISMATCH
        return typed_from_operands(Kind("vector", bundle=self._pi.bundle), ((self._f, "function"),), registry)

    def _key(self) -> Any:
        return (self._degree, self._pi, self._f)


class SharpVF(Derivation):
    """``π♯(α)`` — the sharp image of a 1-form AS A VECTOR FIELD
    (degree-0 derivation, wedge degree 1) — the exact
    :class:`AnchoredVF` pattern.

    The raw ``Act(Sharp, α)`` node has form-degree 0 and would be
    mistaken for a scalar by degree-based heuristics;
    the derivation atom carries the vector-field nature structurally.
    Canonical action: ``(π♯α)(g) = π(α, dg)``.
    """

    __slots__ = ("_pi", "_alpha")
    acts_as_tangent_vector_field = "bivector-sharp"  # a vector field when π is a bivector on TM, α a 1-form (kernel condition)

    #: Parametric operator: its parameters are the identity, the name only
    #: displays them (field contract, K1-16).
    display_name_is_identity = False
    #: The owner structure data: identity, never walked nor substituted.
    reference_fields = ('_pi',)

    def __init__(
        self, pi: PVector, alpha: Expr, *, name: Optional[str] = None
    ) -> None:
        if not isinstance(pi, PVector):
            raise TypeError("SharpVF requires a PVector")
        if not isinstance(alpha, Expr):
            raise TypeError("SharpVF requires an Expr 1-form")
        super().__init__("SharpVF", degree=0)
        self._init_display(name, f"{pi._repr_inner()}♯({alpha._repr_inner()})")
        self._pi = pi
        self._alpha = alpha

    @property
    def pi(self) -> PVector:
        return self._pi

    @property
    def alpha(self) -> Expr:
        return self._alpha

    @property
    def wedge_degree(self) -> Degree:
        return Degree.const(1)

    @property
    def rewritable_slots(self):
        return (self._alpha,)

    #: a vector field (a derivation): nothing is written before its operand
    written_before_operand = ()

    def with_slots(self, alpha: Expr) -> "SharpVF":
        from jacopy.core.fields import rebuilt_as  # noqa: WPS433 - THE class-keeping rebuild

        from jacopy.core.fields import rebuilt_display_name

        return rebuilt_as(self, SharpVF(self._pi, alpha, name=rebuilt_display_name(self, (alpha,))))

    def _function_multiple_of_a_field(self, registry) -> bool:
        """``α = f₁·…·fₖ·β`` (in any order) with every ``fᵢ`` of FUNCTION kind
        (THE type source) and ``π♯β`` a certified vector field on M."""
        from jacopy.central.calculus.scalars import is_nonzero_function
        from jacopy.proof.kernel.extensionality import is_tangent_vector_field

        a = self._alpha
        if not (isinstance(a, Product) and len(a.children) >= 2):
            return False
        rest = [c for c in a.children if not is_nonzero_function(c, registry)]
        if len(rest) != 1:
            return False
        return is_tangent_vector_field(SharpVF(self._pi, rest[0]), registry)

    def value_kind(self, registry=None):
        """THE typing (K-SAG F25): a vector field on M exactly when the
        kernel's vector-field judgment certifies it (the reviewed grant
        condition ``bivector-sharp``: a bivector on TM, a TM 1-form —
        one source); a known wrong operand is a mismatch, anything else
        unknown.

        THE single zero rule (K-SAG F25-5 Z): ``π♯`` is linear in its form,
        so ``π♯(0·α)`` is THE zero of the type ``π♯(α)`` has — a zero
        vector exactly where ``π♯(α)`` is a vector, and a mismatch where it
        is one (``π♯(0·μ_E)`` of an E-form, ``π♯(0·w)`` of a 2-form). The
        bare numeral is the zero of the slot's space (the 1-forms of π's
        bundle): ``π♯(0)`` is the zero vector of that bundle."""
        from jacopy.central.objects.bundle import TM
        from jacopy.central.objects.kind import Kind, MISMATCH, UNKNOWN, kind_of, own_degree, typed_from_operands
        from jacopy.proof.kernel.extensionality import is_tangent_vector_field

        if own_degree(self._pi, mode="raw") != Degree.const(2):
            return MISMATCH
        ka = kind_of(self._alpha, registry)
        if ka.kind == "zero":
            k = typed_from_operands(Kind("vector", bundle=self._pi.bundle if self._pi.bundle is not None else TM,
                                         zero=True), ((self._pi, "multivector", 2),), registry)
            return k
        if is_tangent_vector_field(self, registry):
            return Kind("vector", bundle=TM, zero=ka.zero)
        if self._function_multiple_of_a_field(registry):
            # π♯(f·α) with f a FUNCTION whose order declarations keep it in the slot (Graded(0) and
            # NonCommuting: THE order judgment never pulls it, so the vector-field judgment never sees
            # π♯α alone): still a vector of TM — the typing reads the type, the order judgment the order
            # (K-SAG F25-6 lane O, F25G5 K3e M-2; the open goal names the conflicting declaration)
            return Kind("vector", bundle=TM, zero=ka.zero)
        # π♯α of a bivector and a 1-form of ONE bundle is a vector of that
        # bundle (a section, not a vector field on M, off TM)
        k = typed_from_operands(Kind("vector", bundle=self._pi.bundle, zero=ka.zero),
                                ((self._alpha, "form", 1), (self._pi, "multivector")), registry, one_bundle=True)
        from jacopy.core.trust import is_tangent_bundle

        return k if k.kind != "vector" or not (k.bundle is None or is_tangent_bundle(k.bundle)) else UNKNOWN

    def _key(self) -> Any:
        return (self._degree, self._pi, self._alpha)


class PoissonStructure:
    """``(M, π)`` — a Poisson structure context.

    The bivector is the data; ``[π, π]_SN = 0`` is the structure's
    axiom, entering proofs ONLY through the ``poisson`` declaration
    (``poisson_engine(structures=(P,))``).
    """

    __slots__ = ("_pi", "_declarations")
    __reduce_ex__ = slots_reduce_ex  # every pickle protocol (review K-65)

    def __init__(self, pi: PVector, *, declare=()) -> None:
        if not isinstance(pi, PVector):
            raise TypeError("PoissonStructure requires a PVector")
        from jacopy.central.objects.kind import own_degree  # noqa: WPS433 - THE degree judge (F26-T T0.0)

        if own_degree(pi, mode="raw") != Degree.const(2):
            raise ValueError(
                "a Poisson structure needs a bivector (degree 2)"
            )
        self._pi = pi
        from jacopy.packages.poisson.nambu import _checked_declarations

        self._declarations = _checked_declarations(
            declare, POISSON_DECLARATIONS, POISSON_PARAMETRIC_DECLARATIONS, "Poisson"
        )

    @property
    def pi(self) -> PVector:
        return self._pi

    @property
    def name(self) -> str:
        """The tree-visible name of the structure (its bivector)."""
        return self._pi._repr_inner()

    @property
    def declarations(self) -> frozenset:
        return self._declarations

    def declares(self, key: str) -> bool:
        return key in self._declarations

    def with_declarations(self, *declare) -> "PoissonStructure":
        """The same structure with additional declared axioms."""
        return PoissonStructure(self._pi, declare=tuple(self._declarations) + tuple(declare))

    def engine_rules(self, registry=None, *, phase=None):
        """The rules THIS structure contributes, owned
        by it and keyed by ``(class, π)``: phase ``"declared"`` — the
        ``[π,π]_SN = 0`` declaration ONLY when ``"poisson"`` is
        declared; phase ``"definitional"`` — bracket, Hamiltonian,
        sharp evaluation and sharp action."""
        groups = {
            "declared": lambda: [PoissonSNDeclaration(self)] if self.declares("poisson") else [],
            "definitional": lambda: [
                PoissonBracketDefinition(self, registry),
                HamiltonianActionDefinition(self, registry),
                SharpEvaluationDefinition(self),
                SharpActionDefinition(self, registry),
            ],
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

    def bracket(self, f: Expr, g: Expr) -> PoissonBracketValue:
        """``{f, g}``."""
        return PoissonBracketValue(self._pi, f, g)

    def hamiltonian(self, f: Expr) -> HamiltonianVF:
        """``X_f``."""
        return HamiltonianVF(self._pi, f)

    def sharp(self) -> Sharp:
        """``π♯`` — the musical operator atom (form-level use)."""
        return Sharp(self._pi)

    def sharp_vf(self, alpha: Expr) -> SharpVF:
        """``π♯(α)`` as a genuine vector field (the anchor of the
        cotangent algebroid)."""
        return SharpVF(self._pi, alpha)

    def identity_fields(self):
        """The structure's IDENTITY FIELDS — its multivector (the
        declarations are hypotheses, not identity). Read by the calculus
        identity (:meth:`~jacopy.central.calculus.BracketCalculus.identity_fields`)."""
        return (self._pi,)

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, PoissonStructure)
            and self._pi == other._pi
            and self._declarations == other._declarations
        )

    def __hash__(self) -> int:
        return hash(("poisson-structure", self._pi, self._declarations))

    def __repr__(self) -> str:
        decl = f", declare={sorted(self._declarations, key=repr)}" if self._declarations else ""
        return f"PoissonStructure({self._pi!r}{decl})"


#: The declarable axioms of a Poisson structure:
#: ``"poisson"`` — the Poisson condition ``[π, π]_SN = 0``.
POISSON_DECLARATIONS = ("poisson",)

#: The PARAMETRIC declarations of a Poisson structure, as ``(key, ψ)``
#: pairs: ``("psi-twisted-fundamental-identity", ψ)`` — the ψ-twisted
#: (quasi-Poisson) fundamental identity ``[π♯ω, π♯η] = π♯[ω,η]_π + ψ♯(ω∧η)``
#: (TW (3.12)) for the trivector ``ψ`` (the ``pi`` of a p = 2 Nambu host),
#: licensing :class:`~jacopy.packages.drinfeld.roytenberg.PsiTwistedFIDeclaration`.
POISSON_PARAMETRIC_DECLARATIONS = ("psi-twisted-fundamental-identity",)


def poisson_structure(name: str = "π", *, declare=()) -> PoissonStructure:
    """Create a Poisson structure with a fresh bivector ``π``;
    ``declare=("poisson",)`` opts into ``[π,π]_SN = 0`` as the
    structure's own assumption."""
    return PoissonStructure(bivector(name), declare=declare)


# --------------------------------------------------------------------- #
# Definitional rules                                                     #
# --------------------------------------------------------------------- #


class PoissonBracketDefinition(Definition):
    """``{f, g} → π(df, dg)`` — the canonical definition."""

    anchor = PoissonBracketValue
    source = cite("KosmannSchwarzbach2008", "Sect. 1.1")

    def __init__(self, structure: PoissonStructure, registry=None) -> None:
        self._registry = registry  # THE typing's registry (positive site typing, K-SAG F25G)
        self._structure = structure
        self.name = (
            f"Poisson bracket ({structure.pi._repr_inner()}): "
            "{f,g} = π(df, dg)"
        )

    def matches(self, expr: Expr) -> bool:
        # positive typing (K-SAG F25G, lane T): the rule fires only on a TYPED
        # site — asked after the (cheap) shape test, where the rule would fire
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr, getattr(self, "_registry", None))

    def _matches_shape(self, expr: Expr) -> bool:
        return (
            isinstance(expr, PoissonBracketValue)
            and _same_value(expr.pi, self._structure.pi)
        )

    def rewrite(self, expr: Expr) -> Expr:
        return MultiEval(
            self._structure.pi,
            d(expr.f),
            d(expr.g),
            alternating=True,
            slot_kind="covector",
        )


class HamiltonianActionDefinition(Definition):
    """``X_f(g) → {f, g}`` for a scalar ``g`` — the canonical action
    of the Hamiltonian vector field."""

    anchor = Act

    def __init__(
        self,
        structure: PoissonStructure,
        registry: Optional[PropertyRegistry] = None,
    ) -> None:
        self._structure = structure
        self._registry = registry
        self.name = (
            f"Hamiltonian action ({structure.pi._repr_inner()}): "
            "X_f(g) = {f,g}"
        )

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr, getattr(self, "_registry", getattr(self, "_r", None)))

    def _matches_shape(self, expr: Expr) -> bool:
        return (
            isinstance(expr, Act)
            and isinstance(expr.op, HamiltonianVF)
            and _same_value(expr.op.pi, self._structure.pi)
            and is_scalar_function(expr.arg, self._registry)
        )

    def rewrite(self, expr: Expr) -> Expr:
        return PoissonBracketValue(
            self._structure.pi, expr.op.f, expr.arg
        )


def pairing_roles(expr, is_carrier):
    """THE role read of a pairing ``⟨·,·⟩`` by a package rule: the slot whose
    value ``is_carrier`` accepts (the sharp vector field, the tilde-interior
    head, the Koszul bracket …) and the other slot, plus a rebuild that keeps
    the input's slot order — never a read by position (a pairing is stored
    in the order given and may be canonicalized: ``⟨β, π♯α⟩`` and
    ``⟨π♯α, β⟩`` are one pairing; K-SAG F25-5 lane R, T K3e K-1). ``None``
    unless exactly one slot is the carrier. The read itself is THE central one
    (:func:`jacopy.core.pairing.pairing_roles`, lane D; one source since
    MERGE-F25-6); this adds the package rules' "exactly one" condition and the
    order-keeping rebuild."""
    from jacopy.core.pairing import Pairing
    from jacopy.core.pairing import pairing_roles as _central_roles

    if not isinstance(expr, Pairing):
        return None
    roles = _central_roles(expr, lambda x: bool(is_carrier(x)))
    if roles is None or is_carrier(roles[1]):
        return None
    carrier, other = roles
    if carrier is expr.X:
        return carrier, other, (lambda c, o: Pairing(o, c))
    return carrier, other, (lambda c, o: Pairing(c, o))


class SharpEvaluationDefinition(Definition):
    """``⟨β, π♯(α)⟩ → π(α, β)`` — the defining evaluation of the
    sharp vector field."""

    anchor = Pairing
    source = cite("Marle2008", "Thm. 6.2.1(ii)")

    def __init__(self, structure: PoissonStructure) -> None:
        self._structure = structure
        self.name = (
            f"sharp evaluation ({structure.pi._repr_inner()}): "
            "⟨β, π♯(α)⟩ = π(α, β)"
        )

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr)

    def _sharp(self, x) -> bool:
        return isinstance(x, SharpVF) and _same_value(x.pi, self._structure.pi)

    def _matches_shape(self, expr: Expr) -> bool:
        return pairing_roles(expr, self._sharp) is not None

    def rewrite(self, expr: Expr) -> Expr:
        sharp, beta, _ = pairing_roles(expr, self._sharp)
        return MultiEval(
            self._structure.pi,
            sharp.alpha,
            beta,
            alternating=True,
            slot_kind="covector",
        )


class SharpActionDefinition(Definition):
    """``(π♯α)(g) → π(α, dg)`` for scalar ``g`` — the canonical action
    of the sharp vector field on functions."""

    anchor = Act

    def __init__(
        self,
        structure: PoissonStructure,
        registry: Optional[PropertyRegistry] = None,
    ) -> None:
        self._structure = structure
        self._registry = registry
        self.name = (
            f"sharp action ({structure.pi._repr_inner()}): "
            "(π♯α)(g) = π(α, dg)"
        )

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr, getattr(self, "_registry", getattr(self, "_r", None)))

    def _matches_shape(self, expr: Expr) -> bool:
        return (
            isinstance(expr, Act)
            and isinstance(expr.op, SharpVF)
            and _same_value(expr.op.pi, self._structure.pi)
            and is_scalar_function(expr.arg, self._registry)
        )

    def rewrite(self, expr: Expr) -> Expr:
        return MultiEval(
            self._structure.pi,
            expr.op.alpha,
            d(expr.arg),
            alternating=True,
            slot_kind="covector",
        )


class PVectorEvalLinearityDefinition(Definition):
    """Multilinearity of a p-vector evaluation in its FORM slots:
    sums split and certainly-scalar factors pull out of
    ``π(…, Σᵢ sᵢ·αᵢ, …)`` (order-robust). Definitional — a p-vector
    is a multilinear map on 1-forms."""

    name = "p-vector evaluation linearity: π(…, fα + β, …) = f·π(…,α,…) + π(…,β,…)"
    anchor = MultiEval

    def __init__(self, registry: Optional[PropertyRegistry] = None) -> None:
        self._registry = registry

    def _scalar_split(self, slot: Expr, expr: Expr, i: int):
        # THE scalar pull-out (scalars.scalar_split): a numeral 0 stays in the slot (THE
        # multilinear zero's decision, K-SAG MERGE2), and a function declared NonCommuting is
        # never moved past another factor (K-SAG F25-5 T5-D2); the pulled factor passes what is
        # written before the slot (written_before_slot; MERGE-F26-OC fix round 2, item 1)
        from jacopy.central.calculus.scalars import written_before_slot

        split = scalar_split(slot, self._registry, passes=written_before_slot(expr, i, self._registry),
                             anywhere=True, single_core=True)
        if split is None:
            return None
        return [split[0]], split[1]

    def _splittable(self, slot: Expr, expr: Expr, i: int) -> bool:
        if isinstance(slot, Sum):
            return True
        return self._scalar_split(slot, expr, i) is not None

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr, getattr(self, "_registry", getattr(self, "_r", None)))

    def _matches_shape(self, expr: Expr) -> bool:
        return (
            isinstance(expr, MultiEval)
            and isinstance(expr.head, PVector)
            and any(self._splittable(a, expr, i) for i, a in enumerate(expr.args))
        )

    def requirements(self, expr: Expr):
        """The slot :meth:`rewrite` splits: a sum moves nothing; a pulled
        factor may move, commutes with the factors of its slot written before
        it, and passes what is written before the slot: the p-vector head
        (an alternating head is passed alone,
        :func:`~jacopy.central.calculus.scalars.written_before_slot`; THE order
        judgment; K-SAG F25-6 lane O, F26-KO r5 S-2: ``π_n(f·α, β) =
        f·π_n(α, β)`` is no permission)."""
        from jacopy.central.calculus.scalars import pull_requirements, written_before_slot

        for i, slot in enumerate(expr.args):
            if not self._splittable(slot, expr, i):
                continue
            if isinstance(slot, Sum):
                return ()
            scalars, _ = self._scalar_split(slot, expr, i)
            return pull_requirements(slot, scalars, registry=self._registry,
                                     passes=written_before_slot(expr, i, self._registry), module=True)
        return ()

    def rewrite(self, expr: Expr) -> Expr:
        args = expr.args
        for i, slot in enumerate(args):
            if not self._splittable(slot, expr, i):
                continue

            def rebuild(sub: Expr) -> Expr:
                new = args[:i] + (sub,) + args[i + 1 :]
                return MultiEval(
                    expr.head,
                    *new,
                    slot_kind=expr.slot_kind,
                )

            if isinstance(slot, Sum):
                return Sum(*(rebuild(c) for c in slot.children))
            scalars, core = self._scalar_split(slot, expr, i)
            return Product(*scalars, rebuild(core))
        raise AssertionError("rewrite called without a splittable slot")


class PoissonSNDeclaration(Definition):
    """``[π, π]_SN → 0`` — the DECLARED Poisson axiom (the structure's
    integrability), never assumed silently."""

    role = "assumption"  # a declared axiom, not a definition

    anchor = BracketApply

    def __init__(self, structure: PoissonStructure) -> None:
        self._structure = structure
        self.owner = structure  # the licence owner IS the structure the rule operates on (sealed)
        self.name = (
            f"Poisson ({structure.pi._repr_inner()}): [π, π]_SN = 0"
        )

    def matches(self, expr: Expr) -> bool:
        return (
            isinstance(expr, BracketApply)
            and expr.bracket is SN
            and _same_value(expr.a, self._structure.pi)
            and _same_value(expr.b, self._structure.pi)
        )

    def rewrite(self, expr: Expr) -> Expr:
        return Integer(0)


def poisson_engine(
    *,
    registry: Optional[PropertyRegistry] = None,
    mode: str = "efficient",
    structures=(),
    declare_sn: bool = True,
) -> ExpansionEngine:
    """The tangent engine extended with the Poisson layer for the
    given structures: each structure contributes its own rules
    (:meth:`PoissonStructure.engine_rules`). ``declare_sn=True`` (the
    historical default, kept for compatibility) treats every structure
    passed as declaring ``"poisson"``; pass ``declare_sn=False`` and
    declare on the structures themselves (``declare=("poisson",)``)
    — the per-structure contract: the flag is not distributed, each structure
    carries its own assumptions."""
    from jacopy.central.tangent.tangent_expansion import tangent_engine

    engine = tangent_engine(registry=registry, mode=mode)
    engine.register(PVectorEvalLinearityDefinition(registry))
    for P in structures:
        if not isinstance(P, PoissonStructure):
            raise TypeError(
                "poisson_engine structures must be PoissonStructure "
                f"instances, got {P!r}"
            )
        if declare_sn and not P.declares("poisson"):
            P = P.with_declarations("poisson")
        for rule in P.engine_rules(registry):
            engine.register(rule)
    return engine


# --------------------------------------------------------------------- #
# Theorems (mechanical, from the definitions)                            #
# --------------------------------------------------------------------- #


@prover()
def prove_poisson_antisymmetry(
    P: PoissonStructure,
    f: Expr,
    g: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> ProofResult:
    """``{f, g} = −{g, f}`` — from the alternating evaluation."""
    return _kernel_prove(P.bracket(f, g), Neg(P.bracket(g, f)), method=ExpandAndSimplify(), registry=registry, engine=poisson_engine(registry=registry, structures=(P,)))


@prover()
def prove_poisson_leibniz(
    P: PoissonStructure,
    f: Expr,
    g: Expr,
    h: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> ProofResult:
    """``{f, g·h} = g·{f, h} + h·{f, g}`` — from the ``d`` Leibniz
    rule and the multilinearity of the evaluation."""
    return _kernel_prove(P.bracket(f, Product(g, h)), Sum(
            Product(g, P.bracket(f, h)),
            Product(h, P.bracket(f, g)),
        ), method=ExpandAndSimplify(), registry=registry, engine=poisson_engine(registry=registry, structures=(P,)))


@prover()
def prove_poisson_constant(
    P: PoissonStructure,
    f: Expr,
    c: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> ProofResult:
    """``{f, c} = 0`` for a numeric constant ``c``."""
    return _kernel_prove(P.bracket(f, c), Integer(0), method=ExpandAndSimplify(), registry=registry, engine=poisson_engine(registry=registry, structures=(P,)))


@prover()
def prove_hamiltonian_is_sharp(
    P: PoissonStructure,
    f: Expr,
    g: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> ProofResult:
    """``⟨dg, π♯(df)⟩ = X_f(g)`` — the sharp and Hamiltonian
    definitions meet in ``{f, g}``."""
    return _kernel_prove(Pairing(d(g), P.sharp_vf(d(f))), Act(P.hamiltonian(f), g), method=ExpandAndSimplify(), registry=registry, engine=poisson_engine(registry=registry, structures=(P,)))
