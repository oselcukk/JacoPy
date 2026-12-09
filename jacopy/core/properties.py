"""
Property types with provenance.

A *property* is a piece of mathematical metadata attached to an
expression: "this symbol is a scalar", "this operator is graded
antisymmetric", "this bracket satisfies Jacobi". Properties are
immutable frozen dataclasses so they can be cached and hashed.

Every property carries a :class:`Provenance` tag:

* :attr:`Provenance.AXIOM`, declared by the user or library, taken as
  given for the purposes of proofs.
* :attr:`Provenance.DERIVED`, obtained from other properties via an
  algorithm. A :class:`ProofRef` records which rule produced it, so
  the unroll mode can re-derive it from axioms.

This distinction is what lets the same result be shown either as a
one-liner (``d² = 0`` as a declared axiom) or as an unrolled proof
(``d² = 0`` derived from ``[d,d] = 0`` which follows from graded
Jacobi on the Lie bracket).

Concrete property subclasses here are deliberately generic: anything
that's used across many layers (scalar, grading, symmetry). More
specialised properties, vector fields, differential forms, specific
brackets, will live alongside the modules that introduce them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, Tuple, Union

from jacopy.core.symbolic_degree import Degree, DegreeLike, as_degree


# --------------------------------------------------------------------- #
# Provenance                                                            #
# --------------------------------------------------------------------- #


class Provenance(Enum):
    """Why does this property hold?"""

    AXIOM = "axiom"
    DERIVED = "derived"


#: Unambiguous name: ``Provenance`` alone
#: is also :class:`jacopy.proof.result.Provenance`, a proof result's
#: derivation ingredient. Same enum.
PropertyProvenance = Provenance


@dataclass(frozen=True)
class ProofRef:
    """Lightweight pointer to a derivation.

    At this stage a proof reference only records the rule name and a
    tuple of *source specifiers*, each a string naming a property-type
    or axiom that was consumed. It does not link to a full
    :class:`ProofTree`; this keeps the core layer independent of the
    proof layer.
    """

    rule: str
    sources: Tuple[str, ...] = ()


# --------------------------------------------------------------------- #
# Base class                                                            #
# --------------------------------------------------------------------- #


@dataclass(frozen=True)
class Property:
    """Abstract base for every property.

    Subclasses should themselves be ``@dataclass(frozen=True)``.
    Concrete payload fields (e.g. a degree) are declared positionally;
    ``provenance`` and ``proof`` are kept keyword-only so subclasses
    can add their own positional fields without field-order conflicts.
    """

    provenance: Provenance = field(default=Provenance.AXIOM, kw_only=True)
    proof: Optional[ProofRef] = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        if self.provenance is Provenance.DERIVED and self.proof is None:
            raise ValueError(
                "Derived properties must carry a ProofRef"
            )
        if self.provenance is Provenance.AXIOM and self.proof is not None:
            raise ValueError(
                "Axiom properties cannot carry a ProofRef"
            )

    @property
    def is_axiom(self) -> bool:
        return self.provenance is Provenance.AXIOM

    @property
    def is_derived(self) -> bool:
        return self.provenance is Provenance.DERIVED


# --------------------------------------------------------------------- #
# Generic property types                                                #
# --------------------------------------------------------------------- #


from jacopy.errors import ScalarContractError  # noqa: E402 - the error hierarchy is the single source


@dataclass(frozen=True)
class Scalar(Property):
    """Expression is an ℝ-CONSTANT scalar.

    CONTRACT (one meaning, at WHATEVER level it is declared — exact,
    class or predicate). ``Scalar`` means a real constant, not a smooth
    function:

    * it commutes with every ℝ-linear operator — a :class:`NonCommuting`
      one included — so it swaps freely in a :class:`Product` and never
      contributes a Koszul sign (``sort_product`` checks constants
      before the NonCommuting block);
    * every certified derivation annihilates it, ``D(c) = 0`` — the
      same fact that makes ``D∘c = c∘D`` (the swap above) true;
    * it is still a (constant) function: ``kind_of`` reports
      ``"function"`` and ``is_scalar_function`` holds.

    THE predicate is
    :func:`~jacopy.central.calculus.scalars.is_real_constant` (a numeral,
    or an atom of function kind whose effective answer is Scalar with
    no Graded(k ≠ 0) / NonCommuting); the engine's
    contract step, product_rule, sort_product, degree_of, kind_of,
    AgreementOnGenerators, the diagnostics and the model oracle all
    call it — nothing else decides "is this a constant". The facts it
    relies on ("c is Scalar", its Graded / NonCommuting answers)
    become the hypotheses of the step, so a citation needs them too.

    SPECIFICITY (shadowing). A Scalar declared at a GENERIC level
    (class or predicate) is inherited by an expression only when
    nothing STRICTLY MORE SPECIFIC says what that expression is: an
    exact ``Graded(k)`` (any ``k``, ``0`` included — ``functions(...)``
    declares ``Graded(0)``) or ``NonCommuting``
    shadows a class-level Scalar, and a class-level one shadows a
    predicate-level Scalar. Mathematically: ``Graded(0)`` on ``f`` says
    "``f`` is a degree-0 element (a function)", and a function never
    inherits constancy from a blanket default — ``X(f) = 0`` must not
    close for ``functions('f')`` under ``declare_for_class(Symbol,
    Scalar())``. The registry resolves this in ``get(expr, Scalar)``
    itself (:meth:`~jacopy.core.registry.PropertyRegistry.get`), so
    every reader sees the same answer and the read log records
    ``None`` for a shadowed Scalar.

    CONTRADICTION. Where the Scalar is NOT shadowed (it is at least as
    specific as the clashing declaration) and the effective answers
    also give ``Graded(k ≠ 0)`` or ``NonCommuting``,
    the declaration is refused with :class:`ScalarContractError`
    (:func:`scalar_contract_clash`), on every path and in every order,
    retract included. A symbolic degree is not provably non-zero: it is
    accepted at declaration time, but the predicate does not certify
    such an atom as a constant (default-reject,
    :func:`scalar_contract_certified`).

    A symbol that may have a non-zero derivative is a FUNCTION: declare
    it ``Graded(0)`` (as :func:`~jacopy.central.objects.function.functions`
    does), never ``Scalar``. Declaring ``Scalar`` on ``x`` and supplying
    a rule ``D(x) ≠ 0`` is a contradictory input; the declaration wins:
    the engine applies the recorded contract step ``D(c) = 0``
    (:class:`~jacopy.proof.expansion.ScalarConstantContract`) BEFORE any
    registered rule, so such a rule is never used (not an error).
    """


def scalar_contract_clash(graded, noncommuting):
    """The ONE definition of a declaration that CONTRADICTS an
    effective (unshadowed) ``Scalar`` on the same expression: a
    ``Graded`` whose degree is a non-zero CONSTANT or a ``NonCommuting``.
    Returns the clashing property or ``None``.
    A symbolic degree is not provably non-zero and does not clash."""
    if noncommuting is not None:
        return noncommuting
    if graded is not None:
        from jacopy.central.objects.kind import graded_degree  # noqa: WPS433 - THE degree judge (F26-T T0.0 r1)

        k = graded_degree(graded).as_int()
        if k is not None and k != 0:
            return graded
    return None


def plain_degree_zero(graded, noncommuting) -> bool:
    """The ONE rule "no ``NonCommuting``, ``Graded`` absent or the CONSTANT
    ``0``" (a symbolic degree certifies nothing; default-reject). Shared by
    the ℝ-constant certificate below and by the f·D commutation certificate
    of AgreementOnGenerators (:func:`jacopy.proof.strategies._plain_atom`)."""
    if noncommuting is not None:
        return False
    if graded is None:
        return True
    from jacopy.central.objects.kind import graded_degree  # noqa: WPS433 - THE degree judge (F26-T T0.0 r1)

    return graded_degree(graded).as_int() == 0


def scalar_contract_certified(scalar, graded, noncommuting) -> bool:
    """The ONE registry-level certificate of the ℝ-constant: an
    effective ``Scalar`` answer and :func:`plain_degree_zero` on the
    other two answers (stricter than :func:`scalar_contract_clash`).
    The structural half (the atom is of function kind) is added by
    :func:`~jacopy.central.calculus.scalars.is_real_constant`."""
    return scalar is not None and plain_degree_zero(graded, noncommuting)


@dataclass(frozen=True)
class Graded(Property):
    """Expression has a degree in the ambient grading.

    The degree is a :class:`Degree`, concrete (``Degree.const(2)``) or
    symbolic (``Degree.var("|α|")``). Plain ``int`` is accepted and
    coerced. The degree is later consumed by the Koszul sign
    machinery: swapping two graded objects of degrees ``|a|``, ``|b|``
    produces ``(-1)^{|a||b|}``.
    """

    degree: Degree = field(default_factory=lambda: Degree.const(0))

    def __post_init__(self) -> None:
        # Parent's provenance / proof consistency check.
        super().__post_init__()
        # Coerce int → Degree without breaking frozen=True.
        if not isinstance(self.degree, Degree):
            object.__setattr__(self, "degree", as_degree(self.degree))


@dataclass(frozen=True)
class Symmetric(Property):
    """Binary operator satisfies ``B(a,b) = B(b,a)``."""


@dataclass(frozen=True)
class Antisymmetric(Property):
    """Binary operator satisfies ``B(a,b) = -B(b,a)``."""


@dataclass(frozen=True)
class SlotSymmetries(Property):
    """A general signed slot symmetry of an evaluated object (J-512 (d)):
    the group generated by ``generators`` — ``(perm, sign)`` pairs over
    ``n`` slots meaning ``T(a_0, …) == sign · T(a_perm[0], …)``. The
    pair symmetry of a Riemann-type 4-slot tensor is
    ``SlotSymmetries(4, (((1, 0, 2, 3), -1), ((0, 1, 3, 2), -1), ((2, 3, 0, 1), 1)))``.
    Declared on the head of a :class:`~jacopy.core.multi_eval.MultiEval`
    (an assumption); the canonical argument order is then computed by
    the Butler–Portugal kernel."""

    n: int = 0
    generators: tuple = ()

    def __post_init__(self) -> None:
        super().__post_init__()
        if not isinstance(self.n, int) or isinstance(self.n, bool) or self.n < 2:
            raise ValueError("SlotSymmetries needs n >= 2 slots")
        gens = []
        for g in self.generators:
            perm, sign = tuple(g[0]), g[1]
            if sorted(perm) != list(range(self.n)) or sign not in (1, -1):
                raise ValueError(f"bad slot-symmetry generator {g!r} for {self.n} slots")
            gens.append((perm, sign))
        if not gens:
            raise ValueError("SlotSymmetries needs at least one generator")
        object.__setattr__(self, "generators", tuple(gens))


@dataclass(frozen=True)
class GradedAntisymmetric(Property):
    """Binary operator with Koszul-signed antisymmetry.

    Satisfies ``B(a,b) = -(-1)^{|a||b|} B(b,a)``. This is the
    appropriate weakening for graded Lie brackets (Schouten-Nijenhuis,
    Koszul, etc.) where straight antisymmetry would be wrong.
    """


@dataclass(frozen=True)
class Closed(Property):
    """Form ``ω`` satisfies ``dω = 0``, declarative closedness.

    Attached to a form via :meth:`PropertyRegistry.declare`; the
    registry refuses it on a subject that is known not to be a form
    (:func:`~jacopy.core.registry.declaration_readers`). Every root
    engine reads it
    (:class:`~jacopy.central.tangent.cartan_rules.ClosedFormDefinition`):
    the de Rham ``d(ω)`` of a declared form of ``TM`` (or of a declared
    function, a closed 0-form) reduces to ``0``, and every result that
    uses it lists the declaration in its ``requires``. The declaration
    belongs to the declared object, not to its name. On a form of
    another bundle (``forms(..., bundle=A.bundle)``) it is accepted but
    not yet read for forms of other bundles: closedness there is with
    respect to an algebroid differential, which the bundle alone does
    not fix.

    The property is type-agnostic about *why* ``ω`` is closed (an
    explicit symplectic 2-form, an exact form, a cohomology class
    representative, …), it just states the fact.
    """


@dataclass(frozen=True)
class NonDegenerate(Property):
    """Form ``ω`` is non-degenerate, ``ι_(·)ω: VF → 1-form`` is injective.

    Declarative analogue of :class:`Closed`: the wrapper or caller
    asserts the structural fact, and the
    :class:`~jacopy.calculus.nondegenerate_axioms.NonDegenerateInteriorEqualityDefinition`
    engine rule consumes it as a term-rewriting primitive, the
    obstruction ``ι_Y ω − ι_Z ω`` collapses to ``Y − Z`` whenever ``ω``
    carries this property.

    Mathematically equivalent to: the bundle map ``X ↦ ι_X ω`` is an
    isomorphism ``TM → T*M``. For symplectic 2-forms this is part of
    the definition; for almost-symplectic, volume, and metric forms it
    is the standalone property the reasoning machinery cites.
    """


@dataclass(frozen=True)
class Poisson(Property):
    """Bivector ``π`` satisfies ``[π, π]_SN = 0``, Poisson condition.

    Declarative analogue of :class:`Closed` / :class:`NonDegenerate`:
    the wrapper or caller asserts the Schouten-Nijenhuis self-bracket
    vanishes, and downstream engine rules (e.g. the tilde-d squared
    axiom in :mod:`jacopy.calculus.tilde.aux_axioms`) consume this
    as a primitive, ``d̃² V`` collapses to ``0`` whenever ``π``
    carries this property.

    A bivector that is both ``Antisymmetric`` and ``Poisson`` is the
    structural fingerprint of a Poisson manifold: skew + integrability.
    """


# --------------------------------------------------------------------- #
# Commutativity markers                                                 #
# --------------------------------------------------------------------- #


@dataclass(frozen=True)
class NonCommuting(Property):
    """Expression has no a-priori commutativity law.

    The default for generic expressions, :class:`Product` is already
    non-commutative at the core level; this property is the explicit,
    registered counterpart for algorithms that want to assert the
    absence of commutativity rather than infer it from silence.
    """


@dataclass(frozen=True)
class AntiCommuting(Property):
    """REMOVED: a per-object anticommutation marker (K-SAG F26-T).

    To anticommute is not a property of one object: it is a relation
    between two objects in a given product. The marker said two things at
    once — "anticommutes with the other marked factors" and "is an odd
    element" — which agree in an exterior algebra but not under
    composition (an odd derivation ``D`` has ``D∘D = ½[D, D]``, an even
    derivation, which is not zero in general). Declaring it is refused on
    every route (:meth:`~jacopy.core.registry.PropertyRegistry.declare`,
    ``declare_for_class``, ``declare_for_predicate``) with
    :class:`~jacopy.errors.ConflictingDeclarationError`, naming what to
    declare instead:

    * a form, a multivector: the parity is read from the degree
      (``Graded(2*j + 1)`` for a symbolic odd degree);
    * a plain symbol: an odd ``Graded`` degree, an element of that degree of
      a graded-commutative algebra (:class:`NonCommuting` too for a graded
      algebra that is not graded commutative);
    * an operator: the relation itself, :class:`AntiCommute` /
      :class:`Commute` (or ``declare_anticommuting``).

    The class stays importable so that the refusal can say this."""


@dataclass(frozen=True)
class GradedCommutative(Property):
    """REMOVED: a per-object Koszul sign marker (K-SAG F26-T fix round 5).

    The Koszul sign rule ``a*b = (-1)^{|a||b|} b*a`` is a law of the
    product of a given graded algebra, not a property of one element:
    forms satisfy it under ``∧``, multivectors under ``∧``; for the mixed
    product of a multivector and a form no swap is certified (see
    :func:`~jacopy.central.calculus.scalars._order_by_typing`), and an
    operator composition never has it (there the graded commutator is
    defined). Declared on a 1-form and a 3-vector, the marker signed their
    mixed product, against the library's own evaluation of it. Declaring it
    is refused on every route
    (:meth:`~jacopy.core.registry.PropertyRegistry.declare`,
    ``declare_for_class``, ``declare_for_predicate``) with
    :class:`~jacopy.errors.ConflictingDeclarationError`, naming what to
    declare instead:

    * two forms or graded symbols: nothing — their sign is read from their
      degrees (a form built with ``forms(..., degree=k)``; a plain symbol
      declared ``Graded(k)``, an element of degree k of a graded-commutative
      algebra, with :class:`NonCommuting` too for one that is not graded
      commutative, such as Clifford generators);
    * two operators: the relation itself, :class:`AntiCommute` /
      :class:`Commute`;
    * a multivector next to a form: nothing (no swap is certified).

    The class stays importable so that the refusal can say this.
    """


@dataclass(frozen=True)
class Vanishes(Property):
    """The expression is zero. Read on one subject only: the graded
    commutator ``Commutator(D, E)`` of two operator atoms,
    ``[D, E] = D∘E − (−1)^{|D||E|} E∘D = 0``. The registry turns it into
    the order relation it states (:class:`AntiCommute` when ``|D||E|`` is
    odd, :class:`Commute` when it is even); when the parity of ``|D||E|``
    is not decided by the degrees, the declaration is refused (declare the
    relation itself). Declared on any other subject it is refused (no
    judge reads it there)."""


@dataclass(frozen=True)
class OrderRelation(Property):
    """The STORED form of an order relation between two operator atoms
    (:class:`AntiCommute`, :class:`Commute`, ``Commutator(D, E)`` +
    :class:`Vanishes`): ``D∘E = sign · E∘D``, stored on the key
    ``Commutator(D, E)`` (the pair in the canonical order). Not declared
    directly: the registry builds it from a statement and refuses it
    otherwise. A verdict that uses it records it among its ``requires`` as
    ``caller axiom: <statement>``; retracting it (``retract(AntiCommute(D,
    E))``) withdraws every verdict that rests on it."""

    sign: int
    statement: str


class RelationStatement:
    """A caller's statement of an order relation between two operator
    atoms, declared with ``registry.declare(statement)`` and withdrawn with
    ``registry.retract(statement)``. It is the caller's axiom, read only by
    THE order judgment (:func:`~jacopy.central.calculus.scalars.order_judgment`),
    also inside a longer product (``E·D·D``, ``F·D·E``). Accepted between two
    abstract operator atoms (``Derivation("D", 1)``), or an abstract one and
    a library operator (``d``, ``ι_X``, ``L_X``); refused between two library
    operators (what their composition is follows from the library's own
    rules; for two vector fields ``X∘Y − Y∘X`` is the Lie bracket, whose
    vanishing has no relation spelling yet), between an operator
    and a value (``[D, a∧] = (Da)∧``: what is meant is ``D(a) = 0``), and
    between two values (the wedge sign comes from the degrees)."""

    __slots__ = ("_left", "_right")

    #: the sign of ``left∘right = sign · right∘left``
    sign = 0

    def __init__(self, left, right) -> None:
        from jacopy.core.expr import Expr  # noqa: WPS433 - the expression layer imports this module

        if not isinstance(left, Expr) or not isinstance(right, Expr):
            raise TypeError(f"{type(self).__name__}(left, right) relates two expressions")
        self._left = left
        self._right = right

    @property
    def left(self):
        return self._left

    @property
    def right(self):
        return self._right

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self._left!r}, {self._right!r})"


class AntiCommute(RelationStatement):
    """``D∘E = −E∘D`` (``AntiCommute(D, D)``: ``D∘D = 0``), the caller's axiom
    (:class:`RelationStatement`)."""

    __slots__ = ()
    sign = -1


class Commute(RelationStatement):
    """``D∘E = E∘D``, the caller's axiom (:class:`RelationStatement`)."""

    __slots__ = ()
    sign = 1
