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

from typing import Any, Optional, Tuple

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

from jacopy.proof.theorems import Theorem
from jacopy.bibliography import cite
from jacopy.central.calculus.scalars import is_scalar_function
from jacopy.central.algebroid.context import Algebroid
from jacopy.central.objects.bundle import Bundle
from jacopy.central.objects.kind import Kind, typed_from_operands
from jacopy.central.objects.vector_field import vector_fields
from jacopy.central.tangent.lie_bracket import lie_bracket
from jacopy.proof.result import Goal, ProofResult, certify, prove as _kernel_prove, prover
from jacopy.packages.generalized._recorded import component_results


# ------------------------------------------------------------------ #
# The quintet's bundles and the ROLE of a value (K-SAG F25-3)         #
# ------------------------------------------------------------------ #


class QuintetBundle(Bundle):
    """A bundle of a Bourbaki pre-calculus pair ``(R, Z)``: its CLASS states
    its part (:class:`RBundle`, :class:`ZBundle`), its name is
    ``"<quintet>-R"`` / ``"<quintet>-Z"``; the partner of one is the other of
    the same quintet (``ι_U z`` of a Z-section is an R-section of THAT
    quintet). The class is part of the bundle identity (``Bundle._key``)."""

    __slots__ = ()
    _suffix = ""

    def __init__(self, quintet: str, *, dim=None) -> None:
        super().__init__(f"{quintet}-{type(self)._suffix}", dim=dim)

    @property
    def quintet(self) -> str:
        return self.name[: -len(type(self)._suffix) - 1]

    def partner(self) -> "QuintetBundle":
        other = ZBundle if type(self) is RBundle else RBundle
        return other(self.quintet)

    def __reduce__(self):
        return (type(self), (self.quintet,), None)


class RBundle(QuintetBundle):
    """The bundle R of a quintet (where ι, ℒ^R and the metric take values)."""

    __slots__ = ()
    _suffix = "R"


class ZBundle(QuintetBundle):
    """The bundle Z of a quintet (where d, l and ℒ^Z take values)."""

    __slots__ = ()
    _suffix = "Z"


_PART_OF = {RBundle: "R", ZBundle: "Z"}

#: the quintet / structure nodes by the part their VALUE lives in (filled
#: below, :func:`value_part`): R-values, Z-values, E-values (algebroid sections)
_PART_NODES = {"R": (), "Z": (), "E": ()}


def value_part(x: Expr, registry=None) -> Optional[str]:
    """The PART of the Bourbaki layer the value ``x`` lives in: ``"R"`` /
    ``"Z"`` (a section of the quintet's R / Z: a section of a
    :class:`QuintetBundle`, or the value of an R- / Z-valued node), ``"E"``
    (a section of another non-tangent bundle — the structure nodes χ, φ, 𝔻,
    𝕃 carry THEIR algebroid's bundle in their kind, so they are read here
    through ``kind_of`` like any section; K-SAG F25-4R bq),
    ``"TM"`` (a vector field of M), ``"zero"`` (the untyped numeral ``0``: the
    zero of every slot; a typed zero ``0·x`` has the part of ``x``),
    ``"other"`` (a known value of another kind — a function, a form, an
    operator — or a known type error), or ``None`` (not shown). One reading
    of THE typing (:func:`kind_of`: kind and bundle) plus the node class of
    a value whose node does not carry its bundle; sums agree term by term,
    function multiples are looked through (THE scalar pull-out). K-SAG F25-3,
    F25G2 K1 S-1: χ(f), χ(X), χ(r), χ(ι_V y) are no Z-sections."""
    from jacopy.central.objects.kind import is_ill_typed, kind_of
    from jacopy.core.trust import is_tangent_bundle

    if is_ill_typed(x, registry):
        return "other"
    k = kind_of(x, registry)
    if k.kind == "zero":
        # the UNTYPED numeral 0: the zero of whichever slot it fills (THE zero
        # rule). A TYPED zero ``0·x`` carries the type of ``x`` (bundle and
        # degree) and is read below like ``x`` — a TM zero is no Z-section, an
        # R zero no Z-section, another quintet's zero is that quintet's
        # (K-SAG F25G4 K3e S-3, G4-17)
        return "zero"
    if not k.known:
        return None
    if k.kind == "multivector" and k.concrete_degree == 1:
        k = type(k)("vector", bundle=k.bundle)
    if k.kind != "vector":
        return "other"
    if k.bundle is not None:
        part = _PART_OF.get(type(k.bundle))
        if part is not None:
            return part
        return "TM" if is_tangent_bundle(k.bundle) else "E"
    core = x
    while True:
        if isinstance(core, Neg):
            core = core.arg
            continue
        if isinstance(core, Sum):
            parts = {value_part(c, registry) for c in core.children} - {"zero"}
            if None in parts:
                return None
            return parts.pop() if len(parts) == 1 else ("other" if parts else "zero")
        if isinstance(core, Product):
            split = _split_scalar(core, registry, passes=())  # a typing read: nothing is moved
            if split is None:
                return None
            core = split[1]
            continue
        break
    for part, classes in _PART_NODES.items():
        if type(core) in classes:
            return part
    # no node-class special case beyond the quintet nodes: an algebroid
    # bracket is typed by THE typing (``kind_of([u, v]_E)`` carries E), so it
    # never reaches this point (K-SAG F25G3 T1 K-4)
    from jacopy.proof.kernel.extensionality import is_tangent_vector_field

    return "TM" if is_tangent_vector_field(core, registry) else None


def part_slot(*parts: str):
    """THE slot of a Bourbaki node that takes a value of one of ``parts``
    (:func:`value_part`): a verdict function for
    :func:`~jacopy.central.objects.kind.typed_from_operands`."""
    from jacopy.central.objects import kind as _k

    def verdict(x, registry=None):
        p = value_part(x, registry)
        if p == "zero" or p in parts:
            return _k._OK
        return _k._UNK if p is None else _k._BAD

    verdict.parts = parts
    return verdict


def _quintet_bundle(x, registry, *, partner: bool):
    """The quintet bundle ``x`` (a Z- / R-value) lives in, or its partner;
    ``None`` when its node does not carry it."""
    from jacopy.central.objects.kind import kind_of

    k = kind_of(x, registry)
    b = k.bundle if k.kind in ("vector", "multivector") else None
    if type(b) not in _PART_OF:
        return None
    return b.partner() if partner else b


# ------------------------------------------------------------------ #
# Binding a structure node to ITS structure (K-SAG F25-4R bq)         #
# ------------------------------------------------------------------ #


def bound_algebroid(alg, cls_name: str) -> "BourbakiAlgebroid":
    """The :class:`BourbakiAlgebroid` a Bourbaki structure node (``g``,
    ``𝔻``, ``𝕃``, ``ℒ^R``, ``φ``, ``χ``) is a datum of — REQUIRED: a node
    that does not know whose anchor, whose E, whose (R, Z), whose splitting
    it means cannot be typed, and a rule cannot tell its own structure's node
    from a foreign one (F25G3 T1 K-4 / T2b L2-4, KS-NEW-2). Anything else is
    refused: no bare name, no carrier, no ``None``, and no plain
    :class:`~jacopy.central.algebroid.context.Algebroid` (it has no R, Z)."""
    if not isinstance(alg, BourbakiAlgebroid):
        raise TypeError(
            f"{cls_name} needs the BourbakiAlgebroid it is a datum of (bourbaki_structure_context / "
            f"exact_bourbaki_context: an algebroid with its quintet (R, Z)); got {type(alg).__name__}"
        )
    return alg


def section_of(alg):
    """THE slot of a structure node that takes a section of ``alg``'s OWN
    bundle (:func:`~jacopy.central.objects.kind.typed_from_operands`: a
    ``("section", bundle)`` slot — a section of another bundle is a
    MISMATCH, a value whose node carries no bundle is not shown)."""
    return ("section", alg.bundle)


def r_section_of(alg: "BourbakiAlgebroid"):
    """THE slot that takes an R-section of ``alg``'s OWN quintet."""
    return ("section", alg.R)


def z_section_of(alg: "BourbakiAlgebroid"):
    """THE slot that takes a Z-section of ``alg``'s OWN quintet."""
    return ("section", alg.Z)


def structure_identity(alg):
    """The identity payload a structure node keys its structure by: the
    algebroid's carrier (name, bundle, anchor) and, for a
    :class:`BourbakiAlgebroid`, its quintet (R, Z). Declarations are
    hypotheses, not identity."""
    from jacopy.central.algebroid.context import Algebroid

    carrier = Algebroid.carrier.fget(alg)
    q = getattr(alg, "quintet", None)
    return (carrier, None if q is None else q._key())


def same_algebroid(a, b) -> bool:
    """Two algebroids are one STRUCTURE: THE carrier identity (name, bundle,
    anchor — :class:`~jacopy.central.algebroid.context.AlgebroidCarrier`)
    and, for Bourbaki algebroids, the same quintet (R, Z); the declarations
    are hypotheses about the same bracket, not identity."""
    from jacopy.central.algebroid.context import Algebroid

    if not (isinstance(a, Algebroid) and isinstance(b, Algebroid)):
        return False
    return structure_identity(a) == structure_identity(b)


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

    #: nothing of the operator is written before its operand (canonical reading; Leibniz pass set;
    #: the slot rules of this precalculus declare their own passes)
    written_before_operand = ()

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
    linear_edges = ((0, "any"), (1, "any"))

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
        from jacopy.core.fields import rebuilt_as  # noqa: WPS433 - THE class-keeping rebuild

        return rebuilt_as(self, BIota(U, z, base=self._base))

    def value_kind(self, registry=None):
        """THE typing (K-SAG F25): ``ι_U z`` of a base-algebroid section and a Z-section is a value of the abstract bundle R or Z (R may be the trivial bundle: opaque to the typing; only its operands are typed)."""

        # an R-VALUE: a section of the abstract bundle R (r_sections are its
        # sections, vectors of R): typed as a vector whose node does not carry
        # which R (K-SAG F25G: positive typing extended, not relaxed — R may be
        # the trivial bundle, but its sections are R-sections, never forms)
        # an R-VALUE of the quintet of the Z-section z (K-SAG F25-3: z must be
        # shown a Z-section — a function, a TM field, an R-value is none)
        value = Kind("vector", bundle=_quintet_bundle(self.z, registry, partner=True))
        return typed_from_operands(value, ((self.U, self._direction_slot()), (self.z, part_slot("Z"))), registry)


class BD(_SlotAtom):
    """``d r ∈ 𝔛(Z)`` — the quintet's first-order differential."""
    linear_edges = ((0, "any"),)

    def __init__(self, r: Expr) -> None:
        super().__init__(f"d({r._repr_inner()})", r)

    @property
    def r(self) -> Expr:
        return self._slots[0]

    def with_slots(self, r: Expr) -> "BD":
        from jacopy.core.fields import rebuilt_as  # noqa: WPS433 - THE class-keeping rebuild

        return rebuilt_as(self, BD(r))

    def value_kind(self, registry=None):
        """THE typing (K-SAG F25, F25G T2b M-1): ``d r`` of a typed R-section is a
        SECTION of Z (Def 9.1: d: Γ(R) → Γ(Z)) — a vector of the abstract bundle Z
        (its node does not carry which Z: the bundle is not judged on, D4)."""
        value = Kind("vector", bundle=_quintet_bundle(self.r, registry, partner=True))
        return typed_from_operands(value, ((self.r, part_slot("R")),), registry)


class BSymbol(_SlotAtom):
    """``l_{df} r ∈ 𝔛(Z)`` — the symbol leg of ``d`` (recorded with
    the generating scalar ``f``); C∞-bilinear."""
    linear_edges = ((0, "any"), (1, "any"))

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
        from jacopy.core.fields import rebuilt_as  # noqa: WPS433 - THE class-keeping rebuild

        return rebuilt_as(self, BSymbol(f, r))

    def value_kind(self, registry=None):
        """THE typing (K-SAG F25, F25G T2b M-1): ``l_df r`` of a function and a typed
        R-section is a SECTION of Z (the symbol leg of d: Γ(R) → Γ(Z))."""

        value = Kind("vector", bundle=_quintet_bundle(self.r, registry, partner=True))
        return typed_from_operands(value, ((self.f, "function"), (self.r, part_slot("R"))), registry)


class BLieR(_DirectedAtom):
    """``ℒ^R_U r ∈ 𝔛(R)`` — ℝ-bilinear ONLY (no C∞ laws; that is
    the point of the abstract layer)."""
    linear_edges = ((0, "any"), (1, "any"))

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
        from jacopy.core.fields import rebuilt_as  # noqa: WPS433 - THE class-keeping rebuild

        return rebuilt_as(self, BLieR(U, r, base=self._base))

    def value_kind(self, registry=None):
        """THE typing (K-SAG F25): ``ℒ^R_U r`` of a base-algebroid section and an R-section is a value of the abstract bundle R or Z (R may be the trivial bundle: opaque to the typing; only its operands are typed)."""

        # an R-VALUE: a section of the abstract bundle R (r_sections are its
        # sections, vectors of R): typed as a vector whose node does not carry
        # which R (K-SAG F25G: positive typing extended, not relaxed — R may be
        # the trivial bundle, but its sections are R-sections, never forms)
        value = Kind("vector", bundle=_quintet_bundle(self.r, registry, partner=False))
        return typed_from_operands(value, ((self.U, self._direction_slot()), (self.r, part_slot("R"))), registry)


class BLieZ(_DirectedAtom):
    """``ℒ^Z_V z ∈ 𝔛(Z)`` — first-order, laws (1)-(2) of Def 9.1."""
    linear_edges = ((0, "any"), (1, "any"))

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
        from jacopy.core.fields import rebuilt_as  # noqa: WPS433 - THE class-keeping rebuild

        return rebuilt_as(self, BLieZ(V, z, base=self._base))

    def value_kind(self, registry=None):
        """THE typing (K-SAG F25, F25G T2b M-1): ``ℒ^Z_V z`` of a base-algebroid
        section and a Z-section is a section of the SAME Z (Def 9.1: ℒ^Z_V maps
        Γ(Z) to Γ(Z)) — a vector of ``z``'s bundle; the kind rule is not
        relaxed, the value is typed."""

        value = Kind("vector", bundle=_quintet_bundle(self.z, registry, partner=False))
        return typed_from_operands(value, ((self.V, self._direction_slot()), (self.z, part_slot("Z"))), registry)


_PART_NODES["R"] = (BIota, BLieR)
_PART_NODES["Z"] = (BD, BSymbol, BLieZ)


# ------------------------------------------------------------------ #
# Definitional rules of the quintet                                  #
# ------------------------------------------------------------------ #


def _split_scalar(expr: Expr, registry, *, passes, constants_only: bool = False):
    """THE scalar pull-out (:func:`~jacopy.central.calculus.scalars.scalar_split`)
    of the function factors of a product around ONE section / vector
    value, in any position (``z·f = f·z``; T2b L2-7): ``C^∞``
    (``constants_only=False``) or ℝ-constant. ``passes``: what the pulled
    factor passes outside ``expr`` (MERGE-F26-OC fix round 2, item 1)."""
    from jacopy.central.calculus.scalars import scalar_split

    return scalar_split(expr, registry, passes=passes, anywhere=True, single_core=True,
                        constants_only=constants_only)


def _slot_split_scalar(expr: Expr, registry, *, passes, constants_only: bool = False):
    """:func:`_split_scalar` for a linear SLOT of a quintet atom: THE slot
    pull-out (:func:`~jacopy.central.calculus.scalars.slot_split`), the first
    slot leads (MERGE-F26-OC fix round 2, item 3)."""
    from jacopy.central.calculus.scalars import slot_split

    return slot_split(expr, registry, passes=passes, anywhere=True, single_core=True, constants_only=constants_only)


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

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr, getattr(self, "_registry", getattr(self, "_r", None)))

    def _matches_shape(self, expr: Expr) -> bool:
        if not isinstance(expr, self.node_cls):
            return False
        from jacopy.proof.kernel.extensionality import multilinear_zero

        if multilinear_zero(expr.rewritable_slots, self._registry):
            return True  # THE multilinear zero (K-SAG MERGE2)
        slots = tuple(expr.rewritable_slots)
        for i, s in enumerate(slots):
            if isinstance(s, (Sum, Neg)):
                return True
            if _slot_split_scalar(s, self._registry, passes=slots[:i], constants_only=i not in self.scalar_slots):
                return True
        return False

    def requirements(self, expr: Expr):
        """The scalar pulled out of a slot may move, commutes with the factors
        of its slot written before it, and PASSES the earlier slots
        (``ι_{X_n}(f·z) = f·ι_{X_n} z`` moves ``f`` past ``X_n``; THE order
        judgment, MERGE-F26-OC fix round 1, KO M-1). A sum, a negation and the
        multilinear zero move nothing."""
        from jacopy.central.calculus.scalars import slot_pull_requirements
        from jacopy.proof.kernel.extensionality import multilinear_zero

        if not isinstance(expr, self.node_cls):
            return ()
        slots = tuple(expr.rewritable_slots)
        if multilinear_zero(slots, self._registry):
            return ()
        for i, s in enumerate(slots):
            if isinstance(s, (Sum, Neg)):
                return ()
            split = _slot_split_scalar(s, self._registry, passes=slots[:i], constants_only=i not in self.scalar_slots)
            if split:
                # the first slot leads (MERGE-F26-OC fix round 2, item 3: ``ι(f_2·X, z) = f_2·ι(X, z)``)
                return slot_pull_requirements(s, [split[0]], passes=slots[:i], registry=self._registry)
        return ()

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
            split = _slot_split_scalar(s, self._registry, passes=tuple(slots[:i]),
                                       constants_only=i not in self.scalar_slots)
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

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr, getattr(self, "_registry", getattr(self, "_r", None)))

    def _matches_shape(self, expr: Expr) -> bool:
        if not isinstance(expr, BD):
            return False
        r = expr.r
        return (
            isinstance(r, (Sum, Neg))
            or r == Integer(0)
            or _split_scalar(r, self._registry, passes=()) is not None
        )

    def requirements(self, expr: Expr):
        """The function pulled out of ``d``'s argument may move and commutes with the factors of the
        argument written before it; no operand is written before the argument (``d`` is the node), so
        nothing else is passed (MERGE-F26-OC fix round 2, item 1). A sum, a negation, the zero: nothing
        moves."""
        from jacopy.central.calculus.scalars import pull_requirements

        if not isinstance(expr, BD):
            return ()
        split = _split_scalar(expr.r, self._registry, passes=())
        return () if split is None else pull_requirements(expr.r, [split[0]], registry=self._registry, passes=(),
                                                          module=True)

    def rewrite(self, expr: Expr) -> Expr:
        r = expr.r
        if r == Integer(0):
            return Integer(0)
        if isinstance(r, Sum):
            return Sum(*(BD(c) for c in r.children))
        if isinstance(r, Neg):
            return Neg(BD(r.arg))
        f, rest = _split_scalar(r, self._registry, passes=())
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

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr, getattr(self, "_registry", getattr(self, "_r", None)))

    def _matches_shape(self, expr: Expr) -> bool:
        if not isinstance(expr, BLieZ):
            return False
        return (
            _split_scalar(expr.z, self._registry, passes=(expr.V,)) is not None
            or _split_scalar(expr.V, self._registry, passes=())
            is not None
        )

    def requirements(self, expr: Expr):
        """Law (1) pulls ``f`` out of ``z``: it passes the direction ``V`` written before it; law (2)
        pulls ``f`` out of the direction, written first: nothing is passed (THE order judgment;
        MERGE-F26-OC fix round 2, item 1)."""
        from jacopy.central.calculus.scalars import pull_requirements

        if not isinstance(expr, BLieZ):
            return ()
        for slot, passes in ((expr.z, (expr.V,)), (expr.V, ())):
            split = _split_scalar(slot, self._registry, passes=passes)
            if split is not None:
                return pull_requirements(slot, [split[0]], registry=self._registry, passes=passes, module=True)
        return ()

    def rewrite(self, expr: Expr) -> Expr:
        split_z = _split_scalar(expr.z, self._registry, passes=(expr.V,))
        if split_z is not None:
            f, z = split_z
            return Sum(
                Product(f, expr.with_slots(expr.V, z)),
                Product(Act(_acting_field(expr), f), z),
            )
        f, V = _split_scalar(expr.V, self._registry, passes=())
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
    quintet never assumed A = TM structurally).

    The axiom is declared of ONE quintet (``quintet``, default the
    library's default :class:`BourbakiPreCalculus`): the rule fires only
    on an instance whose ``z`` is a Z-section of THAT quintet, and its
    record names the quintet (K-SAG F25G4 K3e K-2: two quintets in one
    engine both took a nameless (9.14))."""

    role = "assumption"  # a declared axiom, not a definition
    source = cite("CatalOzerDereliDogan2022", "Definition 9.1, Eq. (9.14)")

    anchor = BLieR

    def __init__(self, bracket=lie_bracket, *, quintet: Optional["BourbakiPreCalculus"] = None) -> None:
        if quintet is None:
            quintet = BourbakiPreCalculus()
        if not isinstance(quintet, BourbakiPreCalculus):
            raise TypeError(f"Axiom914Declaration expects a BourbakiPreCalculus quintet; got {type(quintet).__name__}")
        self._bracket = bracket
        self._quintet = quintet
        self.owner = quintet
        self.name = (
            f"(9.14) of the quintet {quintet.name}: ℒ^R_U ι_V z = ι_[U,V] z + ι_V ℒ^Z_U z"
        )

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr)

    def _matches_shape(self, expr: Expr) -> bool:
        # the outer ℒ^R, the inner ι and the bracket all live over ONE base
        # algebroid (K-SAG F25G T2b K-1): ℒ^R_X ι_{a} z with X on TM and a an
        # A-section is no instance of (9.14)
        return (
            isinstance(expr, BLieR)
            and isinstance(expr.r, BIota)
            and _same_base(expr.base, expr.r.base)
            and _same_base(expr.base, _base_of(self._bracket))
            and self._own_z(expr.r.z)
        )

    def _own_z(self, z: Expr) -> bool:
        # z is a Z-section of THIS quintet (THE typing: its kind's bundle)
        from jacopy.packages._registry import rule_registry

        return _quintet_bundle(z, rule_registry(self), partner=False) == self._quintet.Z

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


def _quintet_of(z: Expr, registry=None) -> Optional[BourbakiPreCalculus]:
    """The quintet a Z-section ``z`` belongs to (THE typing: its kind's
    bundle), or ``None`` (the default quintet) when it is not shown."""
    b = _quintet_bundle(z, registry, partner=False)
    return BourbakiPreCalculus(b.quintet) if isinstance(b, ZBundle) else None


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
    sections are opaque; the ONLY structure is Def 9.1. A LIBRARY STRUCTURE
    object: its identity is its bundle pair (``identity_fields``: name, R,
    Z); two quintets of one name are one quintet (bundle identity), two of
    different names are different (R, Z)."""

    __slots__ = ("_name", "_R", "_Z")

    def __init__(self, name: str = "B") -> None:
        if not isinstance(name, str) or not name:
            raise ValueError("BourbakiPreCalculus name must be a non-empty str")
        self._name = name
        # role-typed bundles (K-SAG F25-3): an R-section is no Z-section
        self._R = RBundle(name)
        self._Z = ZBundle(name)

    @property
    def name(self) -> str:
        return self._name

    @property
    def R(self) -> RBundle:
        """The bundle R of the quintet."""
        return self._R

    @property
    def Z(self) -> ZBundle:
        """The bundle Z of the quintet."""
        return self._Z

    def r_sections(self, names: str):
        return vector_fields(names, bundle=self._R)

    def z_sections(self, names: str):
        return vector_fields(names, bundle=self._Z)

    def identity_fields(self) -> Tuple:
        """``(name, R, Z)`` — compared by THE identity-fields core."""
        return (self._name, self._R, self._Z)

    def _key(self) -> Any:
        # no tag string: the class is encoded by the payload descent (core.fields);
        # a key string spelling a section's display name would be a derived name
        return (self._name, Bundle._key(self._R), Bundle._key(self._Z))

    def __eq__(self, other: object) -> bool:
        from jacopy.core.order import same_identity

        return type(other) is BourbakiPreCalculus and same_identity(
            BourbakiPreCalculus.identity_fields(self), BourbakiPreCalculus.identity_fields(other)
        )

    def __hash__(self) -> int:
        from jacopy.core.order import identity_fields_key

        return hash(("bourbaki-precalculus",) + identity_fields_key(*BourbakiPreCalculus.identity_fields(self)))

    def __repr__(self) -> str:
        return f"BourbakiPreCalculus({self._name!r})"

    def __reduce__(self):
        return (BourbakiPreCalculus, (self._name,))


class BourbakiAlgebroid(Algebroid):
    """A (pre-metric-)Bourbaki algebroid: the algebroid ``(E, ρ, [·,·])``
    TOGETHER WITH the quintet ``(R, Z)`` its R-valued data lives in — the
    R of ``g``, ``𝔻``, ``𝕃``, ``ℒ^R`` and the Z of the splitting ``χ``
    (K-SAG F25-4R bq, KS-NEW-2). The quintet ENTERS the structural identity
    (:meth:`identity_fields`, ``==``, :func:`same_algebroid`): two Bourbaki
    structures on one carrier with different quintets are different
    structures — they share no node and no rule. The declarations stay
    hypotheses (:meth:`with_declarations` and :meth:`stripped` keep the
    quintet)."""

    __slots__ = ("_quintet",)

    def __init__(self, name: str, bundle: Bundle, *, anchor_name: str = "ρ", declare=(),
                 quintet: BourbakiPreCalculus) -> None:
        if not isinstance(quintet, BourbakiPreCalculus):
            raise TypeError(f"BourbakiAlgebroid quintet must be a BourbakiPreCalculus (got {type(quintet).__name__})")
        super().__init__(name, bundle, anchor_name=anchor_name, declare=declare)
        self._quintet = quintet

    @property
    def quintet(self) -> BourbakiPreCalculus:
        """The quintet (R, Z) of the structure."""
        return self._quintet

    @property
    def R(self) -> RBundle:
        return self._quintet.R

    @property
    def Z(self) -> ZBundle:
        return self._quintet.Z

    def identity_fields(self) -> Tuple:
        """``(name, bundle, anchor, R, Z)`` — the carrier's fields and the
        quintet's bundles."""
        return Algebroid.identity_fields(self) + (self._quintet.R, self._quintet.Z)

    def _identity_key(self) -> Any:
        return Algebroid._identity_key(self) + (self._quintet._key(),)

    def with_declarations(self, *declare) -> "BourbakiAlgebroid":
        """A copy of this context with additional declarations (the same
        quintet)."""
        from jacopy.core.trust import structure_declarations

        return BourbakiAlgebroid(
            self.name, self.bundle, anchor_name=self.anchor_name,
            declare=tuple(structure_declarations(self)) + tuple(declare), quintet=self._quintet,
        )

    def stripped(self) -> "BourbakiAlgebroid":
        """The declaration-STRIPPED copy: the same structure (carrier and
        quintet), nothing declared."""
        return BourbakiAlgebroid(self.name, self.bundle, anchor_name=self.anchor_name, quintet=self._quintet)

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, BourbakiAlgebroid)
            and Algebroid.__eq__(self, other)
            and self._quintet == other._quintet
        )

    def __hash__(self) -> int:
        return hash((Algebroid.__hash__(self), self._quintet))

    def __repr__(self) -> str:
        return "Bourbaki" + Algebroid.__repr__(self)[:-1] + f", quintet={self._quintet!r})"


def bourbaki_engine(
    registry: Optional[PropertyRegistry] = None,
    *,
    bracket=lie_bracket,
    base_engine=None,
    quintet: Optional[BourbakiPreCalculus] = None,
) -> ExpansionEngine:
    """Definitional rules of the quintet + the declared (9.14) of
    ``quintet`` (default the library's default quintet), layered on the
    tangent engine (for ``[U,V]`` bookkeeping) — or on ``base_engine`` for
    an INDEPENDENT abstract A (13k)."""
    from jacopy.central.tangent.tangent_expansion import tangent_engine

    eng = ExpansionEngine(
        [
            Axiom914Declaration(bracket, quintet=quintet),
            BIotaBilinearityDefinition(registry),
            BSymbolBilinearityDefinition(registry),
            BLieRAdditivityDefinition(registry),
            BLieZAdditivityDefinition(registry),
            BDFirstOrderDefinition(registry),
            BLieZLawsDefinition(registry),
        ],
        registry=registry,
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


@prover()
def prove_standard_symmetric_part(
    U: Expr,
    z: Expr,
    V: Expr,
    y: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
    bracket=lie_bracket,
    base_engine=None,
) -> Tuple[ProofResult, ProofResult]:
    """Thm 9.1, check 1: ``[U+z,V+y]_S + [V+y,U+z]_S = d g_S`` —
    the ℒ^Z terms cancel pairwise and ``d``'s additivity collects
    the rest; the vector side is the Lie antisymmetry. Returns
    ``(vector_result, z_result)``."""
    engine = bourbaki_engine(
        registry, bracket=bracket, base_engine=base_engine, quintet=_quintet_of(z, registry)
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
    labels = (
        "vector component normalizes to 0 (Lie antisymmetry)",
        "Z component normalizes to 0 (d-additivity)",
    )
    # one goal per component (J-019: the old record's lhs was the Z
    # component only), each the RECORDED normalization
    return component_results(
        "bourbaki_standard_symmetric_part",
        "[U+z,V+y]_S + [V+y,U+z]_S = d g_S(U+z,V+y) on "
        "T(M) ⊕ Z (Thm 9.1, check 1)",
        diffs,
        labels,
        engine,
        registry,
        from_axioms=(
            "standard bracket/metric definitions (9.17)-(9.18)",
            "d ℝ-additivity (first-order operator)",
        ),
        notes="arXiv:2210.00548 Theorem 9.1, proof, check 1",
        source=cite("CatalOzerDereliDogan2022", "Theorem 9.1, Eqs. (9.17)–(9.18), proof check 1"),
    )


@prover(unverified=(
    "the declared (9.15) instance records cited by the zero combination are hand-built steps "
    "(the engine has no rule for them)"
))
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
) -> ProofResult:
    """Thm 9.1, check 2: the metric invariance (7.8) of the
    standard construction,

    ``ℒ^R_U g_S(V+y, W+x) = g_S([U+z,V+y]_S, W+x)
                          + g_S(V+y, [U+z,W+x]_S)``

    — (9.14) opens the left side; the difference is exactly a
    combination of (9.15) instances, cited as declared zeros."""
    engine = bourbaki_engine(
        registry, bracket=bracket, base_engine=base_engine, quintet=_quintet_of(z, registry)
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
    # (9.14) opens ℒ^R; bilinearity — the recorded normalization; the
    # (9.15) instances close the rest by THE zero combination
    # (jacopy.proof.zero_span): exact ℚ-linear solve, then the chain
    # normalization → reduction record → one citation per instance
    from jacopy.proof.zero_span import ZeroCandidate, prove_zero_by_span

    candidates = []
    for i, (A, B, s) in enumerate((
        (U, V, z),
        (U, W, z),
        (U, V, y),
        (U, W, x),
        (V, W, z),
    )):
        inst = axiom_915_instance(A, B, s, base=b)
        # every instance is offered (one whose normal form is 0 is an empty
        # column the solve never uses); the declared (9.15) instance: a hand-built record (the engine has
        # no rule for the declaration), cited explicitly as legacy
        record = Theorem(
            name=f"declared (9.15) instance {i}",
            statement="ι_A(ℒ^Z_B s − dι_B s) + ι_B(ℒ^Z_A s − dι_A s) = 0 (declared (9.15), instance)",
            lhs=inst,
            rhs=Integer(0),
            proof=ProofChain([ProofStep(
                inst, Integer(0), rule="cite declared axiom (9.15)",
                justification="a declared zero instance", provenance_tag="axiom", source=AXIOM_915_SOURCE)]),
            generality="instance",
            source=AXIOM_915_SOURCE,
        ).with_structural_requires(registry)
        candidates.append(ZeroCandidate(label=f"(9.15) instance {i}", expr=inst,
                                        normal_form=_normalize(engine, inst, registry),
                                        record=record, legacy=True))
    result, _solution = prove_zero_by_span(diff, candidates, engine=engine, registry=registry)
    if result.status not in ("CLOSED", "UNVERIFIED"):
        # no combination of the declared instances: the builder's verdict on
        # its goal keeps the combiner's status and residual (named leg)
        from jacopy.proof.legs import leg_failed

        return leg_failed(Goal(diff, Integer(0)), "declared (9.15) zero combination", result)
    chain = result.chain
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
    ).with_structural_requires(registry)
    return certify(Goal(diff, Integer(0)), chain, registry=registry, theorem=theorem)


# ------------------------------------------------------------------ #
# Definition 9.2 remark — Cartan calculus IS a Bourbaki pre-calculus #
# ------------------------------------------------------------------ #


@prover()
def prove_cartan_satisfies_914(
    U: Expr,
    V: Expr,
    omega: Expr,
    slots,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> ProofResult:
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
    return _kernel_prove(node, Integer(0), method=ExpandAndSimplify(), registry=registry, engine=tangent_engine(registry=registry))


@prover()
def prove_cartan_satisfies_915(
    U: Expr,
    V: Expr,
    omega: Expr,
    slots,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> ProofResult:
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
    return _kernel_prove(node, Integer(0), method=ExpandAndSimplify(), registry=registry, engine=tangent_engine(registry=registry))
