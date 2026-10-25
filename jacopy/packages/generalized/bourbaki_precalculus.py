"""
The Bourbaki pre-calculus quintet, from the PRIMARY paper Çatal-Özer, Dereli &
Doğan (2022) [arXiv:2210.00548] — Definition 9.1 and Theorem 9.1,
mechanized. Bare equation numbers in this module are that paper's.

**Definition 9.1**: on a pair of vector bundles ``(R, Z)`` the
quintet ``(ι, d, l, ℒ^R, ℒ^Z)`` is a Bourbaki pre-calculus if

* ``ι : 𝔛(M) × 𝔛(Z) → 𝔛(R)`` is C∞-bilinear,
* ``d : 𝔛(R) → 𝔛(Z)`` is first-order with symbol ``l``
  (``d(f·r) = f·dr + l_{df} r``),
* ``ℒ^R : 𝔛(M) × 𝔛(R) → 𝔛(R)`` is ℝ-bilinear,
* ``ℒ^Z : 𝔛(M) × 𝔛(Z) → 𝔛(Z)`` is first-order with
  (1) ``ℒ^Z_V(f·z) = f·ℒ^Z_V z + V(f)·z`` and
  (2) ``ℒ^Z_{fV} z = f·ℒ^Z_V z + l_{df} ι_V z``,

satisfying the two AXIOMS

    (9.14)  ℒ^R_U ι_V z = ι_{[U,V]} z + ι_V ℒ^Z_U z,
    (9.15)  ι_U(ℒ^Z_V z − dι_V z) = −ι_V(ℒ^Z_U z − dι_U z).

**Theorem 9.1** (the standard construction): a Bourbaki pre-calculus
makes ``T(M) ⊕ Z`` an exact pre-metric-Bourbaki algebroid with the
STANDARD bracket and R-valued metric

    [U+z, V+y]_S = [U,V] + ℒ^Z_U y − ℒ^Z_V z + dι_V z    (9.17)
    g_S(U+z, V+y) = ι_U y + ι_V z                         (9.18)

— proven here by the paper's three checks: the symmetric part is
``d g_S`` (mechanical), and the metric invariance (7.8) follows from
(9.14) + (9.15) (axiom citations). **Definition 9.2's remark** — the
usual Cartan calculus IS a Bourbaki pre-calculus with
``(ι, d, ω∧·, ℒ, ℒ)`` — is verified concretely: (9.14) is the
``[ℒ,ι]`` commutator, (9.15) is Cartan magic + ``ι² = 0``, and the
ℒ^Z laws are (2.10). The abstract layer NEVER identifies R or Z
with form bundles (the general
R-valued structure, not its scalar shadow).
"""

from __future__ import annotations

from typing import Any, List, Optional, Tuple

from jacopy.algebra.derivation import Act, Derivation
from jacopy.core.expr import (
    Expr,
    Integer,
    Neg,
    Product,
    Sum,
)
from jacopy.core.registry import PropertyRegistry
from jacopy.proof.chain import ProofChain
from jacopy.proof.expansion import Definition, ExpansionEngine
from jacopy.proof.step import ProofStep
from jacopy.proof.strategies import ProofFailure
from jacopy.proof.theorems import Theorem
from jacopy.bibliography import cite
from jacopy.central.calculus.scalars import is_scalar_function
from jacopy.central.objects.bundle import Bundle
from jacopy.central.objects.vector_field import vector_fields
from jacopy.central.tangent.lie_bracket import lie_bracket


# ------------------------------------------------------------------ #
# The quintet's operator nodes (opaque, slot-protocol atoms)          #
# ------------------------------------------------------------------ #


class _SlotAtom(Derivation):
    """Shared base: a named operator atom over labelled Expr slots
    (degree-0; the slot protocol makes the engine walk inside)."""

    # Not a derivation: every quintet/structure atom is a VALUE in 𝔛(R), 𝔛(Z) or 𝔛(E), never an operator on functions.
    section_value = True

    __slots__ = ("_slots",)

    def __init__(self, display: str, *slots: Expr) -> None:
        for s in slots:
            if not isinstance(s, Expr):
                raise TypeError(
                    f"{type(self).__name__} requires Expr slots"
                )
        super().__init__(display, degree=0)
        self._slots = tuple(slots)

    @property
    def rewritable_slots(self):
        return self._slots

    def _key(self) -> Any:
        return (type(self).__name__, self._slots)


class _DirectedAtom(_SlotAtom):
    """A quintet atom with a DIRECTION slot ``U`` — a section of the
    quintet's base algebroid ``A``: ``TM`` by default (``base=None``), or
    an independent algebroid (Thm 9.1's standard construction on any
    ``A``; K-SAG F25-R). The base is part of the node's identity (its key)
    and THE typing types the direction against it (``kind_of``: a TM
    vector, or a section of ``base``'s bundle — the carrier identity of
    :func:`jacopy.core.order.same_identity` through the bundle)."""

    __slots__ = ("_base",)

    def __init__(self, display: str, *slots: Expr, base=None) -> None:
        from jacopy.central.algebroid.context import Algebroid

        if base is not None and not isinstance(base, Algebroid):
            raise TypeError(f"{type(self).__name__} base must be an Algebroid (or None for TM)")
        super().__init__(display, *slots)
        self._base = base

    @property
    def base(self):
        return self._base

    def _direction_slot(self):
        from jacopy.core.trust import is_tangent_bundle

        if self._base is None or is_tangent_bundle(self._base.bundle):
            return "tangent"
        return ("section", self._base.bundle)

    def _key(self) -> Any:
        base = None if self._base is None else self._base.carrier
        return (type(self).__name__, self._slots, base)


class BIota(_DirectedAtom):
    """``ι_U z ∈ 𝔛(R)`` — the quintet's interior."""

    def __init__(self, U: Expr, z: Expr, *, base=None) -> None:
        super().__init__(
            f"ι_{U._repr_inner()}({z._repr_inner()})", U, z, base=base
        )

    @property
    def U(self) -> Expr:
        return self._slots[0]

    @property
    def z(self) -> Expr:
        return self._slots[1]

    def with_slots(self, U: Expr, z: Expr) -> "BIota":
        return BIota(U, z, base=self._base)

    def value_kind(self, registry=None):
        """THE typing (K-SAG F25): ``ι_U z`` of a base-algebroid section and a Z-section is a value of the abstract bundle R or Z (R may be the trivial bundle: opaque to the typing; only its operands are typed)."""
        from jacopy.central.objects.kind import Kind, typed_from_operands

        # an R-VALUE: a section of the abstract bundle R (r_sections are its
        # sections, vectors of R): typed as a vector whose node does not carry
        # which R (K-SAG F25G: positive typing extended, not relaxed — R may be
        # the trivial bundle, but its sections are R-sections, never forms)
        return typed_from_operands(Kind("vector"), ((self.U, self._direction_slot()), (self.z, "any"),), registry)


class BD(_SlotAtom):
    """``d r ∈ 𝔛(Z)`` — the quintet's first-order differential."""

    def __init__(self, r: Expr) -> None:
        super().__init__(f"d({r._repr_inner()})", r)

    @property
    def r(self) -> Expr:
        return self._slots[0]

    def with_slots(self, r: Expr) -> "BD":
        return BD(r)

    def value_kind(self, registry=None):
        """THE typing (K-SAG F25, F25G T2b M-1): ``d r`` of a typed R-section is a
        SECTION of Z (Def 9.1: d: Γ(R) → Γ(Z)) — a vector of the abstract bundle Z
        (its node does not carry which Z: the bundle is not judged on, D4)."""
        from jacopy.central.objects.kind import Kind, typed_from_operands

        return typed_from_operands(Kind("vector"), ((self.r, "any"),), registry)


class BSymbol(_SlotAtom):
    """``l_{df} r ∈ 𝔛(Z)`` — the symbol leg of ``d`` (recorded with
    the generating scalar ``f``); C∞-bilinear."""

    def __init__(self, f: Expr, r: Expr) -> None:
        super().__init__(
            f"l_d{f._repr_inner()}({r._repr_inner()})", f, r
        )

    @property
    def f(self) -> Expr:
        return self._slots[0]

    @property
    def r(self) -> Expr:
        return self._slots[1]

    def with_slots(self, f: Expr, r: Expr) -> "BSymbol":
        return BSymbol(f, r)

    def value_kind(self, registry=None):
        """THE typing (K-SAG F25, F25G T2b M-1): ``l_df r`` of a function and a typed
        R-section is a SECTION of Z (the symbol leg of d: Γ(R) → Γ(Z))."""
        from jacopy.central.objects.kind import Kind, typed_from_operands

        return typed_from_operands(Kind("vector"), ((self.f, "function"), (self.r, "any"),), registry)


class BLieR(_DirectedAtom):
    """``ℒ^R_U r ∈ 𝔛(R)`` — ℝ-bilinear ONLY (no C∞ laws; that is
    the point of the abstract layer)."""

    def __init__(self, U: Expr, r: Expr, *, base=None) -> None:
        super().__init__(
            f"L^R_{U._repr_inner()}({r._repr_inner()})", U, r, base=base
        )

    @property
    def U(self) -> Expr:
        return self._slots[0]

    @property
    def r(self) -> Expr:
        return self._slots[1]

    def with_slots(self, U: Expr, r: Expr) -> "BLieR":
        return BLieR(U, r, base=self._base)

    def value_kind(self, registry=None):
        """THE typing (K-SAG F25): ``ℒ^R_U r`` of a base-algebroid section and an R-section is a value of the abstract bundle R or Z (R may be the trivial bundle: opaque to the typing; only its operands are typed)."""
        from jacopy.central.objects.kind import Kind, typed_from_operands

        # an R-VALUE: a section of the abstract bundle R (r_sections are its
        # sections, vectors of R): typed as a vector whose node does not carry
        # which R (K-SAG F25G: positive typing extended, not relaxed — R may be
        # the trivial bundle, but its sections are R-sections, never forms)
        return typed_from_operands(Kind("vector"), ((self.U, self._direction_slot()), (self.r, "any"),), registry)


class BLieZ(_DirectedAtom):
    """``ℒ^Z_V z ∈ 𝔛(Z)`` — first-order, laws (1)-(2) of Def 9.1."""

    def __init__(self, V: Expr, z: Expr, *, base=None) -> None:
        super().__init__(
            f"L^Z_{V._repr_inner()}({z._repr_inner()})", V, z, base=base
        )

    @property
    def V(self) -> Expr:
        return self._slots[0]

    @property
    def z(self) -> Expr:
        return self._slots[1]

    def with_slots(self, V: Expr, z: Expr) -> "BLieZ":
        return BLieZ(V, z, base=self._base)

    def value_kind(self, registry=None):
        """THE typing (K-SAG F25, F25G T2b M-1): ``ℒ^Z_V z`` of a base-algebroid
        section and a Z-section is a section of the SAME Z (Def 9.1: ℒ^Z_V maps
        Γ(Z) to Γ(Z)) — a vector of ``z``'s bundle; the kind rule is not
        relaxed, the value is typed."""
        from jacopy.central.objects.kind import Kind, kind_of, typed_from_operands

        zk = kind_of(self.z, registry)
        value = Kind("vector", bundle=zk.bundle if zk.kind == "vector" else None)
        return typed_from_operands(value, ((self.V, self._direction_slot()), (self.z, "vector"),), registry)


# ------------------------------------------------------------------ #
# Definitional rules of the quintet                                  #
# ------------------------------------------------------------------ #


def _split_scalar(expr: Expr, registry, *, constants_only: bool = False):
    """THE scalar pull-out (:func:`~jacopy.central.calculus.scalars.scalar_split`)
    of the function factors of a product around ONE section / vector
    value, in any position (``z·f = f·z``; T2b L2-7): ``C^∞``
    (``constants_only=False``) or ℝ-constant."""
    from jacopy.central.calculus.scalars import scalar_split

    return scalar_split(expr, registry, anywhere=True, single_core=True, constants_only=constants_only)


def _is_constant(f: Expr, registry) -> bool:
    from jacopy.central.calculus.scalars import is_real_constant

    return is_real_constant(f, registry)


class _BilinearSlots(Definition):
    """Shared Sum/Neg/zero/scalar distribution over an atom's slots
    (which slots admit the ``C^∞`` SCALAR pull-out is per-node: ℒ^R is
    only ℝ-bilinear, so its ``C^∞`` case stays inert). Every slot is
    ℝ-linear: an ℝ-CONSTANT factor pulls out of any slot
    (K-SAG F25-R, T2b L2-6: ``ℒ^R_U(2r) = 2ℒ^R_U r``, ``l_{d(2f)} r =
    2 l_{df} r``)."""

    node_cls: type = _SlotAtom
    scalar_slots: Tuple[int, ...] = ()

    def __init__(
        self, registry: Optional[PropertyRegistry] = None
    ) -> None:
        self._registry = registry

    def matches(self, expr: Expr) -> bool:
        if not isinstance(expr, self.node_cls):
            return False
        from jacopy.proof.kernel.extensionality import multilinear_zero

        if multilinear_zero(expr.rewritable_slots, self._registry):
            return True  # THE multilinear zero (K-SAG MERGE2)
        for i, s in enumerate(expr.rewritable_slots):
            if isinstance(s, (Sum, Neg)):
                return True
            if _split_scalar(s, self._registry, constants_only=i not in self.scalar_slots):
                return True
        return False

    def rewrite(self, expr: Expr) -> Expr:
        from jacopy.proof.kernel.extensionality import multilinear_zero

        slots = list(expr.rewritable_slots)
        if multilinear_zero(slots, self._registry):
            return Integer(0)
        for i, s in enumerate(slots):
            def rebuilt(new_s: Expr) -> Expr:
                new = list(slots)
                new[i] = new_s
                return expr.with_slots(*new)

            if isinstance(s, Sum):
                return Sum(*(rebuilt(c) for c in s.children))
            if isinstance(s, Neg):
                return Neg(rebuilt(s.arg))
            split = _split_scalar(s, self._registry, constants_only=i not in self.scalar_slots)
            if split:
                f, rest = split
                return Product(f, rebuilt(rest))
        raise AssertionError  # pragma: no cover


class BIotaBilinearityDefinition(_BilinearSlots):
    node_cls = BIota
    scalar_slots = (0, 1)
    name = "ι C∞-bilinearity (Def 9.1)"
    source = cite("CatalOzerDereliDogan2022", "Definition 9.1")

    anchor = BIota


class BSymbolBilinearityDefinition(_BilinearSlots):
    node_cls = BSymbol
    scalar_slots = (1,)
    name = "l C∞-bilinearity (Def 9.1)"
    source = cite("CatalOzerDereliDogan2022", "Definition 9.1 (symbol map, Eq. (6.10))")

    anchor = BSymbol


class BLieRAdditivityDefinition(_BilinearSlots):
    node_cls = BLieR
    scalar_slots = ()  # ℝ-bilinear ONLY
    name = "ℒ^R ℝ-bilinearity (Def 9.1 — no C∞ law)"
    source = cite("CatalOzerDereliDogan2022", "Definition 9.1")

    anchor = BLieR


class BLieZAdditivityDefinition(_BilinearSlots):
    node_cls = BLieZ
    scalar_slots = ()  # the C∞ behaviour is laws (1)-(2) below
    name = "ℒ^Z ℝ-additivity (first-order operator)"
    source = cite("CatalOzerDereliDogan2022", "Definition 9.1")

    anchor = BLieZ


class BDFirstOrderDefinition(Definition):
    """``d(f·r) = f·dr + l_{df} r`` (+ ℝ-additivity) — ``d`` is
    first-order with symbol ``l`` (Def 9.1)."""

    name = "d first-order with symbol l: d(f·r) = f·dr + l_df r"
    source = cite("CatalOzerDereliDogan2022", "Definition 9.1")
    anchor = BD

    def __init__(
        self, registry: Optional[PropertyRegistry] = None
    ) -> None:
        self._registry = registry

    def matches(self, expr: Expr) -> bool:
        if not isinstance(expr, BD):
            return False
        r = expr.r
        return (
            isinstance(r, (Sum, Neg))
            or r == Integer(0)
            or _split_scalar(r, self._registry) is not None
        )

    def rewrite(self, expr: Expr) -> Expr:
        r = expr.r
        if r == Integer(0):
            return Integer(0)
        if isinstance(r, Sum):
            return Sum(*(BD(c) for c in r.children))
        if isinstance(r, Neg):
            return Neg(BD(r.arg))
        f, rest = _split_scalar(r, self._registry)
        if _is_constant(f, self._registry):
            return Product(f, BD(rest))  # d is ℝ-linear: the symbol term l_{dc} of a constant is absent
        return Sum(Product(f, BD(rest)), BSymbol(f, rest))


class BLieZLawsDefinition(Definition):
    """Laws (1)-(2) of Def 9.1:
    ``ℒ^Z_V(f·z) = f·ℒ^Z_V z + V(f)·z`` and
    ``ℒ^Z_{fV} z = f·ℒ^Z_V z + l_{df} ι_V z``."""

    name = (
        "ℒ^Z first-order laws: ℒ^Z_V(fz) = fℒ^Z_Vz + V(f)z, "
        "ℒ^Z_{fV}z = fℒ^Z_Vz + l_df ι_Vz"
    )
    source = cite("CatalOzerDereliDogan2022", "Definition 9.1, laws 1–2 of ℒ^Z")
    anchor = BLieZ

    def __init__(
        self, registry: Optional[PropertyRegistry] = None
    ) -> None:
        self._registry = registry

    def matches(self, expr: Expr) -> bool:
        if not isinstance(expr, BLieZ):
            return False
        return (
            _split_scalar(expr.z, self._registry) is not None
            or _split_scalar(expr.V, self._registry)
            is not None
        )

    def rewrite(self, expr: Expr) -> Expr:
        split_z = _split_scalar(expr.z, self._registry)
        if split_z is not None:
            f, z = split_z
            return Sum(
                Product(f, expr.with_slots(expr.V, z)),
                Product(Act(_acting_field(expr), f), z),
            )
        f, V = _split_scalar(expr.V, self._registry)
        if _is_constant(f, self._registry):
            return Product(f, expr.with_slots(V, expr.z))  # ℝ-linear in V: no symbol term for a constant
        return Sum(
            Product(f, expr.with_slots(V, expr.z)),
            BSymbol(f, BIota(V, expr.z, base=expr.base)),
        )


def _acting_field(expr):
    """The vector field a direction ``V`` of a quintet atom acts on functions
    by: ``V`` itself on TM, its ANCHOR ``ρ_A(V)`` for an independent base
    algebroid A (Def 9.1 law (1): ``V(f)`` means ``ρ_A(V)(f)``; a section of
    A does not act on a function — K-SAG F25G T2b M-2 / K3 S-3)."""
    from jacopy.core.trust import is_tangent_bundle

    base = expr.base
    if base is None or is_tangent_bundle(base.bundle):
        return expr.V if hasattr(expr, "V") else expr.U
    return base.anchor(expr.V if hasattr(expr, "V") else expr.U)


def _same_base(a, b) -> bool:
    """Two quintet bases (``None`` = TM, or algebroids) are the same structure:
    both TM, or one carrier identity (``AlgebroidCarrier`` equality)."""
    if a is None or b is None:
        return a is None and b is None
    return a.carrier == b.carrier  # THE carrier identity (lane K: name, bundle, anchor)


class Axiom914Declaration(Definition):
    """DECLARED axiom (9.14):
    ``ℒ^R_U ι_V z → ι_{[U,V]} z + ι_V ℒ^Z_U z`` — terminating
    (the ℒ^R node disappears). ``bracket`` parametrizes the base
    bracket: the Lie bracket for ``A = TM`` (default), or an
    ABSTRACT algebroid bracket for INDEPENDENT A-data (the
    quintet never assumed A = TM structurally)."""

    role = "assumption"  # a declared axiom, not a definition
    source = cite("CatalOzerDereliDogan2022", "Definition 9.1, Eq. (9.14)")

    anchor = BLieR

    def __init__(self, bracket=lie_bracket) -> None:
        self._bracket = bracket
        self.name = (
            "(9.14): ℒ^R_U ι_V z = ι_[U,V] z + ι_V ℒ^Z_U z"
        )

    def matches(self, expr: Expr) -> bool:
        # the outer ℒ^R, the inner ι and the bracket all live over ONE base
        # algebroid (K-SAG F25G T2b K-1): ℒ^R_X ι_{a} z with X on TM and a an
        # A-section is no instance of (9.14)
        return (
            isinstance(expr, BLieR)
            and isinstance(expr.r, BIota)
            and _same_base(expr.base, expr.r.base)
            and _same_base(expr.base, _base_of(self._bracket))
        )

    def rewrite(self, expr: Expr) -> Expr:
        inner = expr.r
        return Sum(
            inner.with_slots(self._bracket(expr.U, inner.U), inner.z),
            inner.with_slots(inner.U, BLieZ(expr.U, inner.z, base=expr.base)),
        )


#: the law :func:`axiom_915_instance` instantiates (no rule object:
#: (9.15) enters as a declared zero instance)
AXIOM_915_SOURCE = cite("CatalOzerDereliDogan2022", "Definition 9.1, Eq. (9.15)")


def axiom_915_instance(U: Expr, V: Expr, z: Expr, *, base=None) -> Expr:
    """The (9.15) axiom instance as a DECLARED ZERO:
    ``ι_U(ℒ^Z_V z − dι_V z) + ι_V(ℒ^Z_U z − dι_U z)`` (``base``: the
    quintet's base algebroid, ``None`` for TM)."""
    b = base
    return Sum(
        BIota(U, Sum(BLieZ(V, z, base=b), Neg(BD(BIota(V, z, base=b)))), base=b),
        BIota(V, Sum(BLieZ(U, z, base=b), Neg(BD(BIota(U, z, base=b)))), base=b),
    )


def _base_of(bracket):
    """The base algebroid a standard construction's ``bracket`` belongs to:
    ``A.bracket`` of a non-tangent algebroid ``A`` → ``A``; the Lie bracket
    (or TM's) → ``None`` (TM)."""
    from jacopy.central.algebroid.context import Algebroid
    from jacopy.core.trust import is_tangent_bundle

    owner = getattr(bracket, "__self__", None)
    if isinstance(owner, Algebroid) and not is_tangent_bundle(owner.bundle):
        return owner
    return None


# ------------------------------------------------------------------ #
# Context + engine                                                   #
# ------------------------------------------------------------------ #


class BourbakiPreCalculus:
    """The abstract quintet context on a bundle pair ``(R, Z)`` —
    sections are opaque; the ONLY structure is Def 9.1."""

    def __init__(self, name: str = "B") -> None:
        self._name = name
        self._R = Bundle(f"{name}-R")
        self._Z = Bundle(f"{name}-Z")

    @property
    def name(self) -> str:
        return self._name

    def r_sections(self, names: str):
        return vector_fields(names, bundle=self._R)

    def z_sections(self, names: str):
        return vector_fields(names, bundle=self._Z)


def bourbaki_engine(
    registry: Optional[PropertyRegistry] = None,
    *,
    bracket=lie_bracket,
    base_engine=None,
) -> ExpansionEngine:
    """Definitional rules of the quintet + the declared (9.14),
    layered on the tangent engine (for ``[U,V]`` bookkeeping) —
    or on ``base_engine`` for an INDEPENDENT abstract A (13k)."""
    from jacopy.central.tangent.tangent_expansion import tangent_engine

    eng = ExpansionEngine(
        [
            Axiom914Declaration(bracket),
            BIotaBilinearityDefinition(registry),
            BSymbolBilinearityDefinition(registry),
            BLieRAdditivityDefinition(registry),
            BLieZAdditivityDefinition(registry),
            BDFirstOrderDefinition(registry),
            BLieZLawsDefinition(registry),
        ]
    )
    base = (
        base_engine
        if base_engine is not None
        else tangent_engine(registry=registry)
    )
    for d_ in base.definitions:
        eng.register(d_)
    return eng


def _normalize(engine, expr: Expr, registry) -> Expr:
    from jacopy.packages.poisson.tilde import normalized_by

    return normalized_by(engine, expr, registry)


# ------------------------------------------------------------------ #
# Theorem 9.1 — the standard construction                            #
# ------------------------------------------------------------------ #


def standard_bracket(
    U: Expr, z: Expr, V: Expr, y: Expr, *, bracket=lie_bracket
) -> Tuple[Expr, Expr]:
    """(9.17): ``[U+z, V+y]_S = [U,V] ⊕ (ℒ^Z_U y − ℒ^Z_V z +
    dι_V z)`` as a ``(vector, Z)`` component pair. ``bracket``
    parametrizes the A-side (default: the Lie bracket, A = TM;
    pass an abstract algebroid's bracket for independent A-data)."""
    b = _base_of(bracket)
    return (
        bracket(U, V),
        Sum(
            BLieZ(U, y, base=b),
            Neg(BLieZ(V, z, base=b)),
            BD(BIota(V, z, base=b)),
        ),
    )


def standard_metric(
    U: Expr, z: Expr, V: Expr, y: Expr, *, base=None
) -> Expr:
    """(9.18): ``g_S(U+z, V+y) = ι_U y + ι_V z ∈ 𝔛(R)`` (``base``: the
    base algebroid of the directions, ``None`` for TM)."""
    return Sum(BIota(U, y, base=base), BIota(V, z, base=base))


def prove_standard_symmetric_part(
    U: Expr,
    z: Expr,
    V: Expr,
    y: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
    bracket=lie_bracket,
    base_engine=None,
) -> Tuple[ProofChain, Theorem]:
    """Thm 9.1, check 1: ``[U+z,V+y]_S + [V+y,U+z]_S = d g_S`` —
    the ℒ^Z terms cancel pairwise and ``d``'s additivity collects
    the rest; the vector side is the Lie antisymmetry."""
    engine = bourbaki_engine(
        registry, bracket=bracket, base_engine=base_engine
    )
    v12, z12 = standard_bracket(U, z, V, y, bracket=bracket)
    v21, z21 = standard_bracket(V, y, U, z, bracket=bracket)
    diffs = [
        Sum(v12, v21),
        Sum(
            z12,
            z21,
            Neg(BD(standard_metric(U, z, V, y, base=_base_of(bracket)))),
        ),
    ]
    steps: List[ProofStep] = []
    labels = (
        "vector component normalizes to 0 (Lie antisymmetry)",
        "Z component normalizes to 0 (d-additivity)",
    )
    for label, diff in zip(labels, diffs):
        nf = _normalize(engine, diff, registry)
        if nf != Integer(0):
            raise ProofFailure(
                f"Thm 9.1 symmetric part: {label} FAILS — "
                + nf._repr_inner()[:140]
            )
        steps.append(
            ProofStep(
                diff, Integer(0), rule=label,
                justification="engine normal form",
            )
        )
    chain = ProofChain(steps)
    theorem = Theorem(
        name="bourbaki_standard_symmetric_part",
        statement=(
            "[U+z,V+y]_S + [V+y,U+z]_S = d g_S(U+z,V+y) on "
            "T(M) ⊕ Z (Thm 9.1, check 1)"
        ),
        lhs=diffs[1],
        rhs=Integer(0),
        proof=chain,
        generality="generic-function",
        from_axioms=(
            "standard bracket/metric definitions (9.17)-(9.18)",
            "d ℝ-additivity (first-order operator)",
        ),
        notes="arXiv:2210.00548 Theorem 9.1, proof, check 1",
        source=cite("CatalOzerDereliDogan2022", "Theorem 9.1, Eqs. (9.17)–(9.18), proof check 1"),
    ).with_structural_requires()
    return chain, theorem


def prove_standard_metric_invariance(
    U: Expr,
    z: Expr,
    V: Expr,
    y: Expr,
    W: Expr,
    x: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
    bracket=lie_bracket,
    base_engine=None,
) -> Tuple[ProofChain, Theorem]:
    """Thm 9.1, check 2: the metric invariance (7.8) of the
    standard construction,

    ``ℒ^R_U g_S(V+y, W+x) = g_S([U+z,V+y]_S, W+x)
                          + g_S(V+y, [U+z,W+x]_S)``

    — (9.14) opens the left side; the difference is exactly a
    combination of (9.15) instances, cited as declared zeros."""
    engine = bourbaki_engine(
        registry, bracket=bracket, base_engine=base_engine
    )
    b = _base_of(bracket)
    lhs = BLieR(U, standard_metric(V, y, W, x, base=b), base=b)
    bv1, bz1 = standard_bracket(U, z, V, y, bracket=bracket)
    bv2, bz2 = standard_bracket(U, z, W, x, bracket=bracket)
    rhs = Sum(
        standard_metric(bv1, bz1, W, x, base=b),
        standard_metric(V, y, bv2, bz2, base=b),
    )
    diff = Sum(lhs, Neg(rhs))
    residual = _normalize(engine, diff, registry)
    steps: List[ProofStep] = [
        ProofStep(
            diff,
            residual,
            rule="normalize ((9.14) opens ℒ^R; bilinearity)",
            justification="registered rules + declared (9.14)",
            provenance_tag="axiom",
            source=Axiom914Declaration.source,
        )
    ]
    if residual != Integer(0):
        from jacopy.packages.poisson.koszul_jacobi import (
            _node_size,
        )

        seeds = []
        for (A, B, s) in (
            (U, V, z),
            (U, W, z),
            (U, V, y),
            (U, W, x),
            (V, W, z),
        ):
            inst = axiom_915_instance(A, B, s, base=b)
            for sgn in ((lambda e: e), Neg):
                nf = _normalize(engine, sgn(inst), registry)
                if nf != Integer(0):
                    seeds.append(nf)
        for _round in range(12):
            if residual == Integer(0):
                break
            progressed = False
            for seed in seeds:
                cand = _normalize(
                    engine,
                    Sum(residual, Neg(seed)),
                    registry,
                )
                if _node_size(cand) < _node_size(residual):
                    steps.append(
                        ProofStep(
                            residual,
                            cand,
                            rule="cite declared axiom (9.15)",
                            justification=(
                                "subtracting a declared zero "
                                "instance"
                            ),
                            provenance_tag="axiom",
                            source=AXIOM_915_SOURCE,
                        )
                    )
                    residual = cand
                    progressed = True
                    break
            if not progressed:
                break
    if residual != Integer(0):
        raise ProofFailure(
            "Thm 9.1 metric invariance: residual survives — "
            + residual._repr_inner()[:160]
        )
    chain = ProofChain(steps)
    theorem = Theorem(
        name="bourbaki_standard_metric_invariance",
        statement=(
            "ℒ^R_U g_S(V+y,W+x) = g_S([U+z,V+y]_S, W+x) + "
            "g_S(V+y, [U+z,W+x]_S) on T(M) ⊕ Z (Thm 9.1, "
            "check 2 — from the declared (9.14) + (9.15))"
        ),
        lhs=diff,
        rhs=Integer(0),
        proof=chain,
        generality="generic-function",
        from_axioms=(
            "declared (9.14)",
            "declared (9.15) (cited instances)",
            "quintet definitional rules (Def 9.1)",
        ),
        notes="arXiv:2210.00548 Theorem 9.1, proof, check 2",
        source=cite("CatalOzerDereliDogan2022", "Theorem 9.1, proof check 2 (Eq. (7.8) from Eqs. (9.14)–(9.15))"),
    ).with_structural_requires()
    return chain, theorem


# ------------------------------------------------------------------ #
# Definition 9.2 remark — Cartan calculus IS a Bourbaki pre-calculus #
# ------------------------------------------------------------------ #


def prove_cartan_satisfies_914(
    U: Expr,
    V: Expr,
    omega: Expr,
    slots,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> ProofChain:
    """(9.14) for the USUAL Cartan quintet
    ``(ι, d, ω∧·, ℒ, ℒ)``: ``ℒ_U ι_V ω = ι_{[U,V]} ω + ι_V ℒ_U ω``
    — the ``[ℒ, ι]`` commutator, evaluated on the probe slots."""
    from jacopy.central.tangent.cartan import L as _L
    from jacopy.central.tangent.tangent_expansion import tangent_engine
    from jacopy.central.objects.interior import Interior
    from jacopy.packages.drinfeld.double import evaluate_on_slots
    from jacopy.proof.strategies import ExpandAndSimplify

    def iota(X, a):
        return Act(Interior(X), a)

    lhs = _L(U, iota(V, omega))
    rhs = Sum(
        iota(lie_bracket(U, V), omega),
        iota(V, _L(U, omega)),
    )
    node = evaluate_on_slots(Sum(lhs, Neg(rhs)), slots)
    return ExpandAndSimplify().prove(
        node,
        Integer(0),
        registry=registry,
        engine=tangent_engine(registry=registry),
    )


def prove_cartan_satisfies_915(
    U: Expr,
    V: Expr,
    omega: Expr,
    slots,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> ProofChain:
    """(9.15) for the USUAL Cartan quintet:
    ``ι_U(ℒ_V ω − dι_V ω) + ι_V(ℒ_U ω − dι_U ω) = 0`` — Cartan
    magic turns each parenthesis into ``ι dω``, and ``ι² = 0``
    (alternation) kills the symmetric sum."""
    from jacopy.central.tangent.cartan import L as _L
    from jacopy.central.tangent.tangent_expansion import tangent_engine
    from jacopy.central.tangent.exterior import d
    from jacopy.central.objects.interior import Interior
    from jacopy.packages.drinfeld.double import evaluate_on_slots
    from jacopy.proof.strategies import ExpandAndSimplify

    def iota(X, a):
        return Act(Interior(X), a)

    node = evaluate_on_slots(
        Sum(
            iota(U, Sum(_L(V, omega), Neg(d(iota(V, omega))))),
            iota(V, Sum(_L(U, omega), Neg(d(iota(U, omega))))),
        ),
        slots,
    )
    return ExpandAndSimplify().prove(
        node,
        Integer(0),
        registry=registry,
        engine=tangent_engine(registry=registry),
    )
