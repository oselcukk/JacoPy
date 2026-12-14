"""
EXACT pre-metric-Bourbaki algebroids and the INDUCED pre-calculus,
from the PRIMARY paper Çatal-Özer, Dereli & Doğan
(2022) [arXiv:2210.00548] §8-9 (bare equation numbers below are that
paper's): the splitting data
``φ : T(M) → E``, ``χ : Z → E`` with

    ρ∘φ = id,   ρ∘χ = 0   (exactness, 8.5),
    𝔻 = χ∘d,               (8.3)
    χ ℒ^Z_V z = [φV, χz]_E (9.7 — the DEFINITION of ℒ^Z),
    ι_V z = g(χz, φV)      (9.9 — the DEFINITION of ι),

mechanized as engine rules on top of the Bourbaki structure layer
(R-valued ``g``, 𝔻/𝕃, ℒ^R) and the pre-calculus quintet nodes
(``BIota``, ``BD``, ``BLieZ``). Theorems:

* **Lemma 9.1** — ``[u, χz]_E`` is in the image of ``χ``:
  mechanized as ``ρ([u, χz]) = 0`` (anchor morphism + ``ρχ = 0``,
  the computation in the paper's proof), probed on a generic scalar;
  the step to ``im χ`` is the exactness ``ker ρ = im χ`` (8.5);
* **Prop 9.1 (9.11)** — the induced quintet satisfies the axiom
  (9.15): the metric-invariance instance at ``(χz, φU, φV)`` has a
  VANISHING left side (exactness kills ``ℒ^R`` in a ``ρ∘χ = 0``
  direction) and its right side unfolds, through the declared
  symmetric part + (9.7) + (9.9) + ``𝔻 = χd``, to exactly the
  (9.15) combination;
* **Prop 9.1 (9.12)** — with g-ISOTROPIC ``χ`` (declared:
  ``g(χz, u) = ι_{ρ(u)} z`` beyond the definitional φ-leg), the
  invariance instance at ``(φU, φV, χz)`` yields the axiom (9.14).

Together with Thm 9.1 (:mod:`bourbaki_precalculus`) this closes the circle: a Bourbaki
pre-calculus builds an exact pre-metric-Bourbaki algebroid, and an
exact pre-metric-Bourbaki algebroid induces a Bourbaki pre-calculus.
"""

from __future__ import annotations

from jacopy.central.algebroid.context import owned_by  # THE carrier ownership test (K-SAG 2.5 lane K)

from typing import Any, List, Optional

from jacopy.algebra.derivation import Act
from jacopy.core.expr import (
    Expr,
    Integer,
    Neg,
    Sum,
)
from jacopy.core.registry import PropertyRegistry
from jacopy.proof.chain import ProofChain
from jacopy.proof.declarations import DeclaredRule
from jacopy.proof.expansion import Definition, ExpansionEngine
from jacopy.proof.theorems import Theorem
from jacopy.proof.result import ProofResult, prove as _kernel_prove, prover
from jacopy.packages.generalized._recorded import zero_result
from jacopy.bibliography import cite
from jacopy.central.algebroid.context import (
    Algebroid,
    AlgebroidBracket,
    AnchoredVF,
    algebroid,
)
from jacopy.central.tangent.lie_bracket import lie_bracket
from jacopy.packages.generalized._cited_rule import CitedTheoremMixin
from jacopy.packages.generalized.bourbaki_precalculus import (
    BD,
    BIota,
    BLieZ,
    BourbakiAlgebroid,
    BourbakiPreCalculus,
    _SlotAtom,
    bound_algebroid,
    same_algebroid,
    structure_identity,
    z_section_of,
)
from jacopy.packages.generalized.bourbaki_structure import (
    BDop,
    BLieRE,
    BMetric,
    bourbaki_structure_engine,
)


#: The splitting texts every step resting on the exact data records (B,
#: local PDF of arXiv:2210.00548: Definition 8.1, Eq. (8.5); the sentence
#: after Definition 8.1, Eq. (8.6)).
EXACTNESS_TEXT = "(8.5) exact: 0 → Z →χ E →ρ T(M) → 0 (ker ρ = im χ)"
SPLITTING_TEXT = (
    "(8.6) φ is a right splitting of ρ (ρφ = id; it exists on a paracompact manifold, "
    "B Section 8 after Definition 8.1)"
)


def exact_structure(alg, cls_name: str) -> "BourbakiAlgebroid":
    """THE route of every splitting datum to its structure: ``alg`` is a
    :class:`BourbakiAlgebroid` (:func:`bound_algebroid`) that DECLARES
    ``exact``. ``χ`` exists only in an exact almost-Bourbaki algebroid
    (B Definition 8.1: it is a datum of the nonet, absent from Definitions
    6.2 / 7.1), and the right splitting ``φ`` exists because the exact
    sequence (8.5) splits (B Section 8, after Definition 8.1). On any other
    structure ``χ`` and ``φ`` are undefined objects, so no node of them is
    ever built (defined-object rule, K-SAG F25G4 K3e L2-5):
    :class:`~jacopy.errors.MissingDeclarationError` through THE declaration
    check (:func:`~jacopy.proof.declarations.require_declarations`)."""
    from jacopy.proof.declarations import require_declarations

    alg = bound_algebroid(alg, cls_name)
    require_declarations(alg, "exact", what=cls_name)
    return alg


class PhiSec(_SlotAtom):
    """``φ(U) ∈ 𝔛(E)`` — the right splitting's image of an M-vector
    (``ρφ = id``, (8.6)) in the EXACT algebroid ``alg`` (REQUIRED, declaring
    ``exact``; identity: the splitting is a datum of ONE structure, K-SAG
    F25-4R bq, F25G4 L2-5).

    One structure, one splitting: the structure carries exactly one right
    splitting ``φ`` and one inclusion ``χ`` (no splitting parameter), so the
    node is keyed by the structure identity (carrier + quintet,
    :func:`structure_identity`); a SECOND splitting is a second structure
    (another name), never a second ``φ`` of this one."""

    __slots__ = ("_alg",)
    linear_edges = ((0, "any"),)

    def __init__(self, alg: BourbakiAlgebroid, U: Expr) -> None:
        super().__init__(f"φ({U._repr_inner()})", U)
        # every route to the node (constructor, with_slots, pickle / copy via
        # __reduce__) goes through THE exact-structure check
        self._alg = exact_structure(alg, "PhiSec")

    @property
    def algebroid(self) -> BourbakiAlgebroid:
        return self._alg

    def __reduce__(self):
        return (type(self), (self._alg, self._slots[0]))

    def _key(self) -> Any:
        return (type(self).__name__, self._slots, structure_identity(self._alg))

    @property
    def U(self) -> Expr:
        return self._slots[0]

    def with_slots(self, U: Expr) -> "PhiSec":
        from jacopy.core.fields import rebuilt_as  # noqa: WPS433 - THE class-keeping rebuild

        return rebuilt_as(self, PhiSec(self._alg, U))

    def value_kind(self, registry=None):
        """THE typing (K-SAG F25, F25-4R bq): ``φ(U)`` of an M-vector is a
        section of the structure's OWN bundle E."""
        from jacopy.central.objects.kind import Kind, typed_from_operands
        from jacopy.packages.generalized.bourbaki_precalculus import part_slot

        return typed_from_operands(Kind("vector", bundle=self._alg.bundle), ((self.U, part_slot("TM")),), registry)


class ChiSec(_SlotAtom):
    """``χ(z) ∈ 𝔛(E)`` — the inclusion of a Z-section (``ρχ = 0``, (8.5))
    into the EXACT algebroid ``alg`` (REQUIRED, declaring ``exact``;
    identity)."""

    __slots__ = ("_alg",)
    linear_edges = ((0, "any"),)

    def __init__(self, alg: BourbakiAlgebroid, z: Expr) -> None:
        super().__init__(f"χ({z._repr_inner()})", z)
        # every route to the node (constructor, with_slots, pickle / copy via
        # __reduce__) goes through THE exact-structure check
        self._alg = exact_structure(alg, "ChiSec")

    @property
    def algebroid(self) -> BourbakiAlgebroid:
        return self._alg

    def __reduce__(self):
        return (type(self), (self._alg, self._slots[0]))

    def _key(self) -> Any:
        return (type(self).__name__, self._slots, structure_identity(self._alg))

    @property
    def z(self) -> Expr:
        return self._slots[0]

    def with_slots(self, z: Expr) -> "ChiSec":
        from jacopy.core.fields import rebuilt_as  # noqa: WPS433 - THE class-keeping rebuild

        return rebuilt_as(self, ChiSec(self._alg, z))

    def value_kind(self, registry=None):
        """THE typing (K-SAG F25, F25-3, F25-4R bq): ``χ(z)`` of a Z-section
        of the structure's OWN quintet is a section of the structure's OWN
        bundle E; a function, a TM field, an R-value, an E-section or a
        Z-section of ANOTHER quintet under χ is a mismatch (F25G2 K1 S-1,
        KS-NEW-2 (b))."""
        from jacopy.central.objects.kind import Kind, typed_from_operands

        return typed_from_operands(Kind("vector", bundle=self._alg.bundle), ((self.z, z_section_of(self._alg)),), registry)


def _own(alg, node) -> bool:
    """``node`` is a structure node of ``alg``: THE structure identity
    (:func:`same_algebroid`: carrier AND quintet; a carrier test alone
    cannot tell two structures on one carrier apart, K-SAG F25G4 T2b S-1)."""
    return same_algebroid(alg, getattr(node, "algebroid", None))


def _rule_scope(scope, cls_name: str):
    """A splitting rule's scope: the :class:`Algebroid` whose splitting data
    it states, or ``None`` (unscoped: every structure's own φ/χ nodes of its
    shape). Anything else — a bare name in particular — is REFUSED (K-SAG
    F25-4R: a name has no identity, so it could never own a node carrying
    one; the silently inert legacy branch is gone)."""
    if scope is None or isinstance(scope, Algebroid):
        return scope
    raise TypeError(f"{cls_name} expects an Algebroid (or None); got {type(scope).__name__}")


def _scope_owns_node(scope, node) -> bool:
    """A rule scope owns a structure node (φ, χ, g, 𝔻, ℒ^R): unscoped, or
    the node's structure is the scope's (structure identity, :func:`_own`).
    The ONE scope test of the splitting rules: a bracket or an anchor node
    is a datum of the CARRIER (shared by every structure on it), so a rule
    is scoped by the φ/χ node it rewrites, never by the bracket or anchor
    around it (K-SAG F25G4 T2b S-1, K-N5)."""
    return scope is None or _own(scope, node)


def _exact_owner(alg, cls_name: str):
    """The OWNER of a rule licensed by the exactness (8.5): the
    :class:`Algebroid` whose exact data it states — required (a
    :class:`~jacopy.proof.declarations.DeclaredRule` has an owner; no
    unscoped form, no bare name, no carrier). Its licence ``exact`` is
    checked by the declared-rule contract at construction and at every
    firing (K-SAG F25G4 L2-5, J-001)."""
    if not isinstance(alg, Algebroid):
        raise TypeError(f"{cls_name} expects the exact Algebroid it is a datum of; got {type(alg).__name__}")
    return alg


# ------------------------------------------------------------------ #
# Splitting rules                                                    #
# ------------------------------------------------------------------ #


class SplitAnchorDefinition(DeclaredRule):
    """Exactness + splitting on the anchor: ``ρ(φU) → U`` and
    ``ρ(χz) → 0`` — a DECLARED rule of ONE exact structure (licence
    ``exact``, owner the structure): (8.5) is the exactness of
    ``0 → Z →χ E →ρ T(M) → 0`` (``ρχ = 0``) and ``ρφ = id`` is the right
    splitting (8.6) that exactness provides. Both hypotheses are the
    structure's declaration, so every step records them (the rule's name,
    ``"declared"``; K-SAG F25G4 K3e L2-5: they used to close silently).

    Scope: the φ/χ node's structure is the owner's (structure identity,
    carrier AND quintet) and the anchor is that structure's anchor — a
    foreign anchor applied to a φ/χ atom, or another structure's φ/χ on
    the same carrier, stays symbolic (K-SAG F25G4 T2b K-N5)."""

    licence = "exact"
    source = (
        cite("CatalOzerDereliDogan2022", "Definition 8.1, Eq. (8.5)"),
        cite("CatalOzerDereliDogan2022", "Section 8, right splitting ρ_E φ = id after Definition 8.1, Eq. (8.6)"),
    )
    anchor = AnchoredVF

    def __init__(self, algebroid) -> None:
        self._scope = _exact_owner(algebroid, "SplitAnchorDefinition")
        self.owner = self._scope
        self._alg = self._scope.name
        self.name = (
            f"exact splitting anchors ({self._alg}): ρ∘χ = 0 by {EXACTNESS_TEXT}; "
            f"ρ∘φ = id by {SPLITTING_TEXT}"
        )

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr)

    def _matches_shape(self, expr: Expr) -> bool:
        # the anchor is the φ/χ node's OWN structure's anchor (ρ_E of a φ_E),
        # and the rule's scope owns the φ/χ node (structure identity: carrier
        # AND quintet — the anchor is a carrier datum; K-SAG F25G4 T2b S-1)
        return (
            isinstance(expr, AnchoredVF)
            and isinstance(expr.section, (PhiSec, ChiSec))
            and owned_by(expr.section.algebroid, expr)
            and _scope_owns_node(self._scope, expr.section)
        )

    def rewrite(self, expr: Expr) -> Expr:
        s = expr.section
        if isinstance(s, PhiSec):
            return s.U
        return Integer(0)


class LieZDefinitionRule(CitedTheoremMixin, Definition):
    """(9.7) — the DEFINITION of ``ℒ^Z``:
    ``[φV, χz]_E → χ(ℒ^Z_V z)`` (well-defined by Lemma 9.1);
    scoped to its algebroid.

    The rewrite asserts ``[φV, χz]_E ∈ im χ``, which is Lemma 9.1
    (anchor morphism + exactness ``ker ρ = im χ``), not a definition:
    on an algebroid without a morphism anchor ``ρ([φV, χz]) ≠ 0`` in
    general and the rewrite would close it to 0. So the rule is a
    CITATION: it proves Lemma 9.1 on
    its own structure (:func:`prove_lemma_91`) and every step cites
    it, so the lemma's requirements (the declared anchor morphism)
    flow into the result; without the lemma the rule never fires.
    The mechanized lemma (:func:`prove_lemma_91`) proves only
    ρ([φV, χz]) = 0 (the computation in the paper's proof); the paper's
    conclusion "in the image of χ" then uses exactness ker ρ = im χ
    (8.5), a hypothesis of Lemma 9.1 ("exact pre-Bourbaki"). The rule therefore fires only on a
    structure declaring ``anchor-morphism`` and ``exact``, and the cited
    record carries the exactness as an explicit requirement
    (:func:`_liez_well_defined_theorem`).
    Built from a bare algebroid NAME (legacy signature) it cannot
    prove the lemma and stays inert (default reject)."""

    anchor = AlgebroidBracket

    def __init__(self, alg=None) -> None:
        self._scope = _rule_scope(alg, "LieZDefinitionRule")  # an Algebroid (identity) or None
        if isinstance(alg, Algebroid):
            self._algebroid = alg
            self._alg = alg.name
            self.owner = alg
        else:
            self._algebroid = None
            self._alg = None
        self.name = "(9.7): [φV, χz]_E = χ(ℒ^Z_V z)"
        self.source = (
            cite("CatalOzerDereliDogan2022", "Eq. (9.7)"),
            cite("CatalOzerDereliDogan2022", "Lemma 9.1"),
        )

    def _prove_cited(self):
        alg = self._algebroid
        if alg is None or not (
            alg.declares("anchor-morphism") and alg.declares("exact")
        ):
            return None
        return _liez_well_defined_theorem(alg)

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr, getattr(self, "_registry", getattr(self, "_r", None)))

    def _matches_shape(self, expr: Expr) -> bool:
        # the bracket, φ and χ all of ONE structure, the rule's (structure
        # identity of the φ node, not the carrier of the bracket; K-SAG F25G4
        # T2b S-1)
        return (
            isinstance(expr, AlgebroidBracket)
            and isinstance(expr.u, PhiSec)
            and isinstance(expr.v, ChiSec)
            and owned_by(expr.u.algebroid, expr)
            and _own(expr.u.algebroid, expr.v)
            and _scope_owns_node(self._scope, expr.u)
            and self._licensed()
        )

    def rewrite(self, expr: Expr) -> Expr:
        return expr.v.with_slots(BLieZ(expr.u.U, expr.v.z))


def _liez_well_defined_theorem(alg: Algebroid) -> Theorem:
    """The record cited by :class:`LieZDefinitionRule`: ``[u, χz]_E ∈
    im χ`` = Lemma 9.1 (``ρ([u, χz]) = 0``, its replayed library chain,
    proved on ``alg``) + the exactness ``ker ρ = im χ`` (8.5) of the
    structure, an explicit requirement of the record (the rule fires
    only when ``alg`` declares ``exact``)."""
    from jacopy.packages.generalized._cited_rule import private_function

    (h,), reg = private_function("h")
    (u,) = alg.sections("u")
    # a generic Z-SECTION of THE structure's own quintet (K-SAG F25-3: χ takes
    # a Z-section, F25G2 K1 S-1; F25-4R bq: of this structure's Z)
    (z,) = alg.quintet.z_sections("z")
    from jacopy.packages.generalized._cited_rule import cited_record

    lemma = cited_record(prove_lemma_91(alg, u, z, h, registry=reg))
    return Theorem(
        name=f"bourbaki_liez_well_defined_{alg.name}",
        statement=(
            f"[u, χz] ∈ im χ on {alg.name} (Lemma 9.1 + exactness "
            "(8.5)) — (9.7) defines ℒ^Z"
        ),
        lhs=lemma.lhs,
        rhs=lemma.rhs,
        proof=lemma.proof,
        generality="generic-function",
        from_axioms=lemma.from_axioms + (
            f"exactness (8.5) ({alg.name}, declared): ker ρ = im χ",
        ),
        notes="arXiv:2210.00548 Lemma 9.1, Eq. (8.5), Eq. (9.7)",
        source=(
            cite("CatalOzerDereliDogan2022", "Lemma 9.1"),
            cite("CatalOzerDereliDogan2022", "Definition 8.1, Eq. (8.5)"),
            cite("CatalOzerDereliDogan2022", "Eq. (9.7)"),
        ),
    ).with_structural_requires(reg)


class SymPartChiSwapDeclaration(Definition):
    """DECLARED symmetric part (6.11), oriented for the χ-φ order:
    ``[χz, φU]_E → −[φU, χz]_E + 𝔻g(χz, φU)`` — terminating (the
    χ-first bracket disappears; (9.7) then absorbs the φ-first
    one). The swapped bracket keeps the INPUT's algebroid identity
    (no hardcoded ``"E"``)."""

    role = "assumption"  # a declared axiom, not a definition
    source = cite("CatalOzerDereliDogan2022", "Definition 6.2, Eq. (6.11)")

    anchor = AlgebroidBracket

    def __init__(
        self, algebroid=None
    ) -> None:
        # an Algebroid (identity) or None (any structure's own χ-φ bracket); a
        # bare name is refused (K-SAG F25-4R bq)
        self._scope = _rule_scope(algebroid, "SymPartChiSwapDeclaration")
        self._alg = getattr(self._scope, "name", None)
        self.name = (
            "(6.11) at χ-φ: [χz,φU] = −[φU,χz] + 𝔻g(χz,φU)"
        )

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr)

    def _matches_shape(self, expr: Expr) -> bool:
        # the bracket, χ and φ all of ONE structure, the rule's (structure
        # identity of the χ node; K-SAG F25G4 T2b K-N5)
        return (
            isinstance(expr, AlgebroidBracket)
            and isinstance(expr.u, ChiSec)
            and isinstance(expr.v, PhiSec)
            and owned_by(expr.u.algebroid, expr)
            and _own(expr.u.algebroid, expr.v)
            and _scope_owns_node(self._scope, expr.u)
        )

    def rewrite(self, expr: Expr) -> Expr:
        alg = expr.u.algebroid  # the INPUT's structure: its 𝔻 and its g
        return Sum(
            Neg(
                expr.with_slots(expr.v, expr.u)
            ),
            BDop(alg, BMetric(alg, expr.u, expr.v)),
        )


class DopViaChiDefinition(DeclaredRule):
    """(8.3): ``𝔻r → χ(d r)`` — the exact decomposition of 𝔻, a datum of
    the exact almost-Bourbaki algebroid (B Definition 8.1: ``D = χd``). A
    DECLARED rule of ONE exact structure (licence ``exact``): it mints a
    ``χ`` node, which exists only there (K-SAG F25G4 L2-5)."""

    licence = "exact"
    source = (
        cite("CatalOzerDereliDogan2022", "Eq. (8.3)"),
        cite("CatalOzerDereliDogan2022", "Definition 8.1 (D = χd)"),
    )
    anchor = BDop

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr)

    def __init__(self, alg) -> None:
        self._scope = _exact_owner(alg, "DopViaChiDefinition")
        self.owner = self._scope
        self.name = f"(8.3): 𝔻 = χ∘d ({self._scope.name}, Definition 8.1; {EXACTNESS_TEXT})"

    def _matches_shape(self, expr: Expr) -> bool:
        return isinstance(expr, BDop) and _scope_owns_node(self._scope, expr)

    def rewrite(self, expr: Expr) -> Expr:
        return ChiSec(self._scope, BD(expr.r))


class Iota99Definition(Definition):
    """(9.9) — the DEFINITION of ``ι``:
    ``g(χz, φV) → ι_V z`` (either slot order; the metric is
    symmetric)."""

    name = "(9.9): g(χz, φV) = ι_V z"
    source = cite("CatalOzerDereliDogan2022", "Eq. (9.9)")
    anchor = BMetric

    def __init__(self, alg=None) -> None:
        # (9.9) defines ι from ONE structure's g, χ, φ (None: every structure's
        # own; K-SAG F25-4R bq)
        self._scope = _rule_scope(alg, "Iota99Definition")
        if self._scope is not None:
            self.owner = self._scope

    def _parts(self, expr: Expr):
        u, v = expr.u, expr.v
        alg = expr.algebroid
        if not (_scope_owns_node(self._scope, expr) and _own(alg, u) and _own(alg, v)):
            return None
        if isinstance(u, ChiSec) and isinstance(v, PhiSec):
            return v.U, u.z
        if isinstance(v, ChiSec) and isinstance(u, PhiSec):
            return u.U, v.z
        return None

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr)

    def _matches_shape(self, expr: Expr) -> bool:
        return (
            isinstance(expr, BMetric)
            and self._parts(expr) is not None
        )

    def rewrite(self, expr: Expr) -> Expr:
        V, z = self._parts(expr)
        return BIota(V, z)


class IsotropyDeclaration(Definition):
    """DECLARED g-isotropy of ``χ`` (beyond the definitional
    φ-leg): ``g(χz, u) → ι_{ρ(u)} z`` for ``u`` a bracket of THIS
    algebroid, and ``g(χz, χy) → 0``.

    The rule states the isotropy only. ``ρ(u)`` of a bracket is left to
    the engine: resolving ``ρ([φU, φV]) = [U, V]`` needs the anchor
    morphism, a hypothesis of its own — the algebroid's declared
    ``anchor-morphism`` rule fires (and is recorded) when the algebroid
    declares it, and nothing resolves it otherwise (K-SAG F25-R, T2b L2-1:
    the hypothesis was used silently, for an undeclaring algebroid and for
    a foreign bracket). Built without its algebroid (the legacy
    signature), the rule has no scope and leaves every bracket alone."""

    role = "assumption"  # a declared axiom, not a definition

    name = "declared g-isotropy: g(χz, u) = ι_ρ(u) z, g(χz, χy) = 0"
    source = cite("CatalOzerDereliDogan2022", "Proposition 9.1, proof (g-isotropy of χ)")
    anchor = BMetric

    def __init__(self, alg: Optional[Algebroid] = None) -> None:
        if alg is not None and not isinstance(alg, Algebroid):
            raise TypeError("IsotropyDeclaration expects an Algebroid (or nothing)")
        self._alg = alg

    def _chi_other(self, expr: Expr):
        if isinstance(expr.u, ChiSec):
            return expr.u, expr.v
        if isinstance(expr.v, ChiSec):
            return expr.v, expr.u
        return None

    def _own_bracket(self, u: Expr) -> bool:
        from jacopy.central.algebroid.context import owned_by

        return isinstance(self._alg, Algebroid) and isinstance(u, AlgebroidBracket) and owned_by(self._alg, u)

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr)

    def _matches_shape(self, expr: Expr) -> bool:
        if not isinstance(expr, BMetric):
            return False
        pair = self._chi_other(expr)
        if pair is None:
            return False
        chi, other = pair
        # the isotropy is declared of ONE structure's g and χ (K-SAG F25-4R bq)
        if not (_scope_owns_node(self._alg, expr) and _own(expr.algebroid, chi)):
            return False
        if isinstance(other, ChiSec):
            return _own(expr.algebroid, other) and self._zero(chi, other)
        return self._own_bracket(other)

    @staticmethod
    def _zero(chi, other) -> bool:
        # g(χz, χy) = 0 drops z and y: THE multilinear zero (K-SAG MERGE2)
        from jacopy.proof.kernel.extensionality import zero_by_linearity

        return zero_by_linearity(Integer(0), "tangent", ((chi.z, "any"), (other.z, "any")))

    def rewrite(self, expr: Expr) -> Expr:
        chi, other = self._chi_other(expr)
        if isinstance(other, ChiSec):
            return Integer(0)
        return BIota(self._alg.anchor(other), chi.z)


class BLieREChiDirectionVanishes(DeclaredRule):
    """``ℒ^R`` in a ``ρ∘χ = 0`` direction vanishes: exactness plus
    the ℝ-linearity of ``ℒ^R`` in the direction slot —
    ``ℒ^R_{ρ(χz)} r = ℒ^R_0 r = 0``. A DECLARED rule of ONE exact structure
    (licence ``exact``; the exactness (8.5) is recorded on every step)."""

    licence = "exact"
    source = cite("CatalOzerDereliDogan2022", "Proposition 9.1, proof (exactness and ℝ-linearity of ℒ^R)")
    anchor = BLieRE

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr)

    def __init__(self, alg) -> None:
        self._scope = _exact_owner(alg, "BLieREChiDirectionVanishes")
        self.owner = self._scope
        self.name = (
            f"exactness ({self._scope.name}): ℒ^R_{{ρχz}} = 0 by {EXACTNESS_TEXT} "
            "and the ℝ-linearity in the direction"
        )

    def _matches_shape(self, expr: Expr) -> bool:
        return (
            isinstance(expr, BLieRE)
            and isinstance(expr.u, ChiSec)
            and _scope_owns_node(self._scope, expr)
            and _own(expr.algebroid, expr.u)
        )

    def rewrite(self, expr: Expr) -> Expr:
        return Integer(0)


# ------------------------------------------------------------------ #
# Context + engine                                                   #
# ------------------------------------------------------------------ #


def exact_bourbaki_context(
    name: str = "E", *, quintet: Optional[BourbakiPreCalculus] = None
) -> BourbakiAlgebroid:
    """The exact pre-metric-Bourbaki data: an anchored E with its quintet
    ``(R, Z)`` (default the library's default ``BourbakiPreCalculus()``;
    the induced pre-calculus of §9 lives on it), the ``anchor-morphism``
    declaration (pre-Bourbaki level — needed by Lemma 9.1 and (9.12)),
    the R-valued invariance (7.8) (``bourbaki-invariance``, Def 7.1) and
    the exactness of (8.5) (``exact``, Def 8.1). Right-Leibniz is NOT
    declared: it is the proven (7.2)."""
    from jacopy.packages.generalized.bourbaki_structure import bourbaki_structure_context

    return bourbaki_structure_context(
        name, declare=("anchor-morphism", "bourbaki-invariance", "exact"), quintet=quintet
    )


def exact_bourbaki_engine(
    alg: Algebroid,
    registry: Optional[PropertyRegistry] = None,
    *,
    isotropic: bool = False,
    invariance: bool = False,
) -> ExpansionEngine:
    """The splitting rules layered over the Bourbaki structure
    engine. ``invariance`` controls the (7.8) auto-rewrite (kept
    OFF inside the Prop 9.1 provers, which cite the instance
    manually); ``isotropic`` opts into the declared g-isotropy.

    The structure must declare ``exact`` (MissingDeclarationError
    otherwise, THE declaration check): the splitting data ``φ``, ``χ`` exist
    only on an exact structure (B Definition 8.1; K-SAG F25G4 L2-5), so an
    "exact engine" of any other structure has nothing to state."""
    exact_structure(alg, "exact_bourbaki_engine")
    rules: List[Definition] = [
        SplitAnchorDefinition(alg),
        BLieREChiDirectionVanishes(alg),
        SymPartChiSwapDeclaration(alg),
        LieZDefinitionRule(alg),
        DopViaChiDefinition(alg),
        Iota99Definition(alg),
    ]
    if isotropic:
        rules.append(IsotropyDeclaration(alg))
    eng = ExpansionEngine(rules, registry=registry)
    from jacopy.packages.generalized.bourbaki_precalculus import (
        BDFirstOrderDefinition,
        BIotaBilinearityDefinition,
        BLieZAdditivityDefinition,
        BLieZLawsDefinition,
        BSymbolBilinearityDefinition,
    )

    for extra in (
        BIotaBilinearityDefinition(registry),
        BDFirstOrderDefinition(registry),
        BLieZAdditivityDefinition(registry),
        BLieZLawsDefinition(registry),
        BSymbolBilinearityDefinition(registry),
    ):
        eng.register(extra)
    for d_ in bourbaki_structure_engine(
        alg, registry, invariance=invariance
    ).definitions:
        eng.register(d_)
    return eng


def _normalize(engine, expr: Expr, registry, *, record: bool = False):
    from jacopy.packages.generalized.bourbaki_structure import (
        _normalize as _structure_normalize,
    )

    return _structure_normalize(engine, expr, registry, record=record)


def _invariance_instance(
    alg: Algebroid, u: Expr, v: Expr, w: Expr
) -> Expr:
    """The declared (7.8) instance
    ``ℒ^R_u g(v,w) − g([u,v],w) − g(v,[u,w])`` as a zero."""
    br = alg.bracket
    g = lambda a, b: BMetric(alg, a, b)
    return Sum(
        BLieRE(alg, u, g(v, w)),
        Neg(g(br(u, v), w)),
        Neg(g(v, br(u, w))),
    )


# ------------------------------------------------------------------ #
# Lemma 9.1                                                          #
# ------------------------------------------------------------------ #


@prover()
def prove_lemma_91(
    alg: Algebroid,
    u: Expr,
    z: Expr,
    h: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> ProofResult:
    """Lemma 9.1: ``[u, χz]_E`` lies in the image of ``χ`` —
    mechanized as ``ρ([u, χz]) = 0`` probed on the generic scalar
    ``h`` (anchor morphism + ``ρχ = 0``: the computation in the
    paper's proof; ``ker ρ = im χ`` (8.5) gives the image)."""
    engine = exact_bourbaki_engine(alg, registry)
    node = Act(
        alg.anchor(alg.bracket(u, ChiSec(alg, z))), h
    )
    # the proof IS the library normalization chain (minted steps that
    # replay ρ([u, χz])(h) → 0): no hand-built wrapper step, so the record
    # replays and the declared anchor morphism reaches its requirements
    # (LieZDefinitionRule cites this lemma)
    return zero_result(node, engine, registry, theorem=dict(
        name=f"bourbaki_lemma91_{alg.name}",
        statement=(
            "ρ([u, χz]_E) = 0 — [u, χz]_E is in the image of χ "
            "(Lemma 9.1; well-definedness of ℒ^Z via (9.7))"
        ),
        from_axioms=(
            f"anchor morphism ({alg.name}, declared — "
            "pre-Bourbaki level)",
            "exactness ρ∘χ = 0 (8.5)",
        ),
        notes="arXiv:2210.00548 Lemma 9.1",
        source=cite("CatalOzerDereliDogan2022", "Lemma 9.1"),
    ))


# ------------------------------------------------------------------ #
# Proposition 9.1                                                    #
# ------------------------------------------------------------------ #


def _cited_zero_proof(
    name: str,
    statement: str,
    target: Expr,
    instance: Expr,
    instance_label: str,
    engine,
    registry,
    *,
    alg: Algebroid,
    from_axioms,
    notes: str,
    source=None,
) -> ProofResult:
    """Close ``target = 0`` by citing ONE declared (7.8) instance
    ``instance = ℒ^R_u g(v,w) − g([u,v],w) − g(v,[u,w])`` — every step
    recorded: ``target = ∓instance`` by THE proof entry (the exact-
    splitting rules; the sign is searched, both orientations of a zero
    are zeros), then the declared (7.8) rule FIRED by a library engine
    at ``ℒ^R_u g(v,w)`` and the recorded simplification ``… → 0``."""
    from jacopy.packages.generalized._cited_rule import try_fire_declared
    from jacopy.packages.generalized._recorded import certify_recorded, recorded_normal_form
    from jacopy.packages.generalized.bourbaki_structure import BourbakiInvarianceDeclaration

    # ℒ^R_u g(v, w): the site of the declared law
    lie = next(c for c in instance.children if isinstance(c, BLieRE))
    last = None
    for sign in (Neg, (lambda e: e)):
        leg = _kernel_prove(target, sign(instance), engine=engine, registry=registry, max_steps=10240)
        last = leg
        if not leg.closed:
            continue
        # the declaration types its site with THE registry of the proof (a
        # registry-declared f in f·z, f·U; K-SAG F25G3 K4X-E M-2)
        cited = try_fire_declared(BourbakiInvarianceDeclaration(alg, registry), lie)
        if cited is None:
            from jacopy.proof.legs import leg_failed
            from jacopy.proof.result import Goal

            return leg_failed(Goal(target, Integer(0)), "declared (7.8) invariance at " + lie._repr_inner()[:80],
                              None)
        from jacopy.proof.replay import replay

        after, _why = replay(sign(instance), [cited])
        tail = recorded_normal_form(ExpansionEngine([], registry=registry), after, registry)
        steps = list(leg.chain.steps) + [cited] + list(tail.chain)
        return certify_recorded(target, Integer(0), ProofChain(steps), registry, theorem=dict(
            name=name, statement=statement, from_axioms=from_axioms, notes=notes, source=source))
    # neither orientation: the target's own RESIDUAL verdict
    return _kernel_prove(target, Integer(0), engine=engine, registry=registry, max_steps=10240)


@prover()
def prove_911(
    alg: Algebroid,
    U: Expr,
    V: Expr,
    z: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> ProofResult:
    """Prop 9.1, eq (9.11) — the induced quintet satisfies the
    (9.15) axiom:

    ``ι_U(ℒ^Z_V z − dι_V z) + ι_V(ℒ^Z_U z − dι_U z) = 0``

    from the metric-invariance instance at ``(χz, φU, φV)``: its
    left side dies by exactness, and its right side unfolds through
    (6.11) + (9.7) + (9.9) + ``𝔻 = χd`` to the target."""
    engine = exact_bourbaki_engine(alg, registry)
    target = Sum(
        BIota(U, Sum(BLieZ(V, z), Neg(BD(BIota(V, z))))),
        BIota(V, Sum(BLieZ(U, z), Neg(BD(BIota(U, z))))),
    )
    instance = _invariance_instance(
        alg, ChiSec(alg, z), PhiSec(alg, U), PhiSec(alg, V)
    )
    return _cited_zero_proof(
        f"bourbaki_911_{alg.name}",
        "ι_U(ℒ^Z_V z − dι_V z) + ι_V(ℒ^Z_U z − dι_U z) = 0 "
        "(Prop 9.1 (9.11): the induced pre-calculus satisfies "
        "the (9.15) axiom)",
        target,
        instance,
        "the (7.8) invariance instance at (χz, φU, φV)",
        engine,
        registry,
        alg=alg,
        from_axioms=(
            "(7.8) metric invariance (declared instance)",
            "(6.11) symmetric part (declared, χ-φ orientation)",
            "exactness ρχ = 0 + ℝ-linearity of ℒ^R",
            "(9.7)/(9.9)/(8.3) — definitions of ℒ^Z, ι, 𝔻 = χd",
        ),
        notes="arXiv:2210.00548 Proposition 9.1, Eq. (9.11)",
        source=cite("CatalOzerDereliDogan2022", "Proposition 9.1, Eq. (9.11)"),
    )


@prover()
def prove_912(
    alg: Algebroid,
    U: Expr,
    V: Expr,
    z: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> ProofResult:
    """Prop 9.1, eq (9.12) — with g-ISOTROPIC ``χ`` the induced
    quintet satisfies the (9.14) axiom:

    ``ℒ^R_U ι_V z = ι_{[U,V]} z + ι_V ℒ^Z_U z``

    from the metric-invariance instance at ``(φU, φV, χz)``."""
    engine = exact_bourbaki_engine(
        alg, registry, isotropic=True
    )
    target = Sum(
        BLieRE(alg, PhiSec(alg, U), BIota(V, z)),
        Neg(BIota(lie_bracket(U, V), z)),
        Neg(BIota(V, BLieZ(U, z))),
    )
    instance = _invariance_instance(
        alg, PhiSec(alg, U), PhiSec(alg, V), ChiSec(alg, z)
    )
    return _cited_zero_proof(
        f"bourbaki_912_{alg.name}",
        "ℒ^R_U ι_V z = ι_{[U,V]} z + ι_V ℒ^Z_U z "
        "(Prop 9.1 (9.12): the induced pre-calculus satisfies "
        "the (9.14) axiom — needs the DECLARED g-isotropy of χ)",
        target,
        instance,
        "the (7.8) invariance instance at (φU, φV, χz)",
        engine,
        registry,
        alg=alg,
        from_axioms=(
            "(7.8) metric invariance (declared instance)",
            "declared g-isotropy of χ",
            f"anchor morphism ({alg.name}, declared)",
            "(9.7)/(9.9) — definitions of ℒ^Z, ι",
        ),
        notes="arXiv:2210.00548 Proposition 9.1, Eq. (9.12)",
        source=cite("CatalOzerDereliDogan2022", "Proposition 9.1, Eq. (9.12)"),
    )
