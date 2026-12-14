"""
The (almost-/metric-)Bourbaki STRUCTURE layer, from
the PRIMARY paper [arXiv:2210.00548] §6-7 — the R-VALUED metric
side of the hierarchy, mechanized without ever collapsing R to
functions:

* an R-valued E-metric ``g : 𝔛(E) × 𝔛(E) → 𝔛(R)`` (symmetric,
  C∞-bilinear, non-degenerate by declaration of the context);
* ``𝔻 : 𝔛(R) → 𝔛(E)`` first-order with symbol ``𝕃``
  (``𝔻(f·r) = f·𝔻r + 𝕃_{df} r``, eq (6.8));
* ``ℒ^R_{ρ(u)} : 𝔛(R) → 𝔛(R)`` a DERIVATION with symbol the anchor
  (``ℒ^R_{ρu}(f·r) = f·ℒ^R_{ρu}r + ρ(u)(f)·r``, eq (7.3)).

Theorems mechanized here:

* **Corollary 6.1** — every almost-Bourbaki algebroid is local
  almost-Leibniz with locality operator ``L(df,u,v) =
  𝕃_{df}(g(u,v))``: the C∞-defect of ``S = 𝔻g`` is exactly the
  symbol term (pure ``𝔻``-first-order + ``g``-bilinearity);
* **(7.2)** — the R-VALUED generalization of the [B (4.11)] tactic
  (its first line: right-Leibniz from metric invariance + non-degeneracy):
  metric invariance (7.8) + the derivation law (7.3) + the
  non-degeneracy of ``g`` imply the RIGHT-LEIBNIZ rule
  ``[u, f·v] = f[u,v] + ρ(u)(f)·v`` (defect-free);
* **left-Leibniz corollary** — from the declared symmetric part
  ``[u,v] + [v,u] = 𝔻g(u,v)`` (6.11) + the proven right-Leibniz +
  Cor 6.1: ``[f·u, v] = f[u,v] − ρ(v)(f)·u + 𝕃_{df}(g(u,v))``
  (the ℚ-linear citation of four proven/declared zeros,
  engine-verified).
"""

from __future__ import annotations

from typing import Any, List, Optional, Tuple

from jacopy.algebra.derivation import Act, Derivation
from jacopy.core.order import precedes
from jacopy.core.expr import (
    Expr,
    Integer,
    Neg,
    Product,
    Sum,
)
from jacopy.core.registry import PropertyRegistry
from jacopy.proof.chain import ProofChain
from jacopy.proof.declarations import DeclaredRule
from jacopy.proof.expansion import Definition, ExpansionEngine
from jacopy.proof.step import ProofStep
from jacopy.proof.strategies import ProofFailure
from jacopy.proof.theorems import Theorem
from jacopy.proof.result import Goal, ProofResult, certify, prover
from jacopy.packages.generalized._recorded import zero_result
from jacopy.bibliography import cite
from jacopy.central.calculus.scalars import is_scalar_function
from jacopy.central.algebroid.context import Algebroid, algebroid
from jacopy.central.algebroid.algebroid_expansion import algebroid_engine
from jacopy.central.algebroid.theorems import _fresh_section
from jacopy.algorithms.simplify import simplify
from jacopy.packages.generalized.bourbaki_precalculus import (  # noqa: F401 - BourbakiAlgebroid re-exported
    BourbakiAlgebroid,
    BourbakiPreCalculus,
    _SlotAtom,
    _slot_split_scalar,
    _split_scalar,
    bound_algebroid,
    r_section_of,
    same_algebroid,
    section_of,
    structure_identity,
)


# ------------------------------------------------------------------ #
# Nodes                                                              #
# ------------------------------------------------------------------ #


class BMetric(_SlotAtom):
    """``g(u, v) ∈ 𝔛(R)`` — the R-VALUED E-metric (Def 6.2) of the
    algebroid ``alg``: NOT a scalar; symmetric and C∞-bilinear;
    non-degenerate by the context's declaration (licensing the generic-probe
    strip). ``alg`` is REQUIRED and part of the node's identity (its
    carrier): ``u`` and ``v`` are sections of THAT algebroid's bundle
    (K-SAG F25-4R bq)."""

    __slots__ = ("_alg",)
    linear_edges = ((0, "any"), (1, "any"))

    def __init__(self, alg: BourbakiAlgebroid, u: Expr, v: Expr) -> None:
        super().__init__(
            f"g({u._repr_inner()},{v._repr_inner()})", u, v
        )
        self._alg = bound_algebroid(alg, "BMetric")

    @property
    def algebroid(self) -> BourbakiAlgebroid:
        """The Bourbaki algebroid this metric is the R-valued metric of."""
        return self._alg

    @property
    def u(self) -> Expr:
        return self._slots[0]

    @property
    def v(self) -> Expr:
        return self._slots[1]

    def slot_symmetry(self, registry=None):
        """THE slot-symmetry declaration (:mod:`jacopy.core.symmetry`):
        a metric is symmetric BY DEFINITION."""
        from jacopy.core.symmetry import SlotSymmetry, SymmetryView

        slots = tuple(self.rewritable_slots)
        return SymmetryView(SlotSymmetry("symmetric", 2), slots, lambda items: self.with_slots(*items))

    def with_slots(self, u: Expr, v: Expr) -> "BMetric":
        from jacopy.core.fields import rebuilt_as  # noqa: WPS433 - THE class-keeping rebuild

        return rebuilt_as(self, BMetric(self._alg, u, v))

    def _key(self) -> Any:
        return (type(self).__name__, self._slots, structure_identity(self._alg))

    def value_kind(self, registry=None):
        """THE typing (K-SAG F25, F25-4R bq): ``g(u, v)`` of two sections of
        the metric's OWN algebroid bundle is an R-section of the structure's
        OWN quintet (the value carries its R: downstream typing tells two
        structures' metrics apart, KS-NEW-2 (c)); the operands are typed
        against the structure's E through ``kind_of``."""
        from jacopy.central.objects.kind import Kind, typed_from_operands

        E = section_of(self._alg)
        return typed_from_operands(Kind("vector", bundle=self._alg.R), ((self.u, E), (self.v, E)), registry)


class BDop(_SlotAtom):
    """``𝔻r ∈ 𝔛(E)`` — first-order with symbol ``𝕃`` (6.8), the
    coboundary of the algebroid ``alg`` (REQUIRED; identity)."""

    __slots__ = ("_alg",)
    linear_edges = ((0, "any"),)

    def __init__(self, alg: BourbakiAlgebroid, r: Expr) -> None:
        super().__init__(f"𝔻({r._repr_inner()})", r)
        self._alg = bound_algebroid(alg, "BDop")

    @property
    def algebroid(self) -> BourbakiAlgebroid:
        return self._alg

    @property
    def r(self) -> Expr:
        return self._slots[0]

    def with_slots(self, r: Expr) -> "BDop":
        from jacopy.core.fields import rebuilt_as  # noqa: WPS433 - THE class-keeping rebuild

        return rebuilt_as(self, BDop(self._alg, r))

    def _key(self) -> Any:
        return (type(self).__name__, self._slots, structure_identity(self._alg))

    def value_kind(self, registry=None):
        """THE typing (K-SAG F25, F25-4R bq): ``𝔻r`` of an R-section of the
        structure's OWN quintet is a section of the structure's OWN bundle E."""
        from jacopy.central.objects.kind import Kind, typed_from_operands

        return typed_from_operands(Kind("vector", bundle=self._alg.bundle), ((self.r, r_section_of(self._alg)),), registry)


class BSymbolL(_SlotAtom):
    """``𝕃_{df} r ∈ 𝔛(E)`` — the symbol leg of ``𝔻`` (recorded with
    the generating scalar ``f``) of the algebroid ``alg`` (REQUIRED;
    identity); C∞-bilinear in ``r``."""

    __slots__ = ("_alg",)
    linear_edges = ((0, "any"), (1, "any"))

    def __init__(self, alg: BourbakiAlgebroid, f: Expr, r: Expr) -> None:
        super().__init__(
            f"𝕃_d{f._repr_inner()}({r._repr_inner()})", f, r
        )
        self._alg = bound_algebroid(alg, "BSymbolL")

    @property
    def algebroid(self) -> BourbakiAlgebroid:
        return self._alg

    @property
    def f(self) -> Expr:
        return self._slots[0]

    @property
    def r(self) -> Expr:
        return self._slots[1]

    def with_slots(self, f: Expr, r: Expr) -> "BSymbolL":
        from jacopy.core.fields import rebuilt_as  # noqa: WPS433 - THE class-keeping rebuild

        return rebuilt_as(self, BSymbolL(self._alg, f, r))

    def _key(self) -> Any:
        return (type(self).__name__, self._slots, structure_identity(self._alg))

    def value_kind(self, registry=None):
        """THE typing (K-SAG F25, F25-4R bq): ``𝕃_df r`` of a function and an
        R-section of the structure's OWN quintet is a section of its OWN E."""
        from jacopy.central.objects.kind import Kind, typed_from_operands

        return typed_from_operands(Kind("vector", bundle=self._alg.bundle),
                                   ((self.f, "function"), (self.r, r_section_of(self._alg))), registry)


class BLieRE(_SlotAtom):
    """``ℒ^R_{ρ(u)} r ∈ 𝔛(R)`` — the metric-invariance operator of
    Def 7.1, a derivation on R with symbol the anchor (7.3) of the
    algebroid ``alg`` (REQUIRED; identity): the direction ``u`` is a
    section of THAT algebroid, ``ρ`` is ITS anchor."""

    __slots__ = ("_alg",)
    linear_edges = ((0, "any"), (1, "any"))

    def __init__(self, alg: BourbakiAlgebroid, u: Expr, r: Expr) -> None:
        super().__init__(
            f"L^R_ρ({u._repr_inner()})({r._repr_inner()})",
            u,
            r,
        )
        self._alg = bound_algebroid(alg, "BLieRE")

    @property
    def algebroid(self) -> BourbakiAlgebroid:
        return self._alg

    @property
    def u(self) -> Expr:
        return self._slots[0]

    @property
    def r(self) -> Expr:
        return self._slots[1]

    def with_slots(self, u: Expr, r: Expr) -> "BLieRE":
        from jacopy.core.fields import rebuilt_as  # noqa: WPS433 - THE class-keeping rebuild

        return rebuilt_as(self, BLieRE(self._alg, u, r))

    def _key(self) -> Any:
        return (type(self).__name__, self._slots, structure_identity(self._alg))

    def value_kind(self, registry=None):
        """THE typing (K-SAG F25, F25-4R bq): ``ℒ^R_ρ(u) r`` of a section of
        the structure's OWN bundle E and an R-section of its OWN quintet is an
        R-section of that quintet."""
        from jacopy.central.objects.kind import Kind, typed_from_operands

        return typed_from_operands(Kind("vector", bundle=self._alg.R),
                                   ((self.u, section_of(self._alg)), (self.r, r_section_of(self._alg))), registry)


def _own_structure(rule_alg, node) -> bool:
    """A structure rule fires only on a node of ITS structure: the node's
    algebroid is the rule's by carrier identity (:func:`same_algebroid`)."""
    return same_algebroid(rule_alg, getattr(node, "algebroid", None))


# ------------------------------------------------------------------ #
# Definitional rules                                                 #
# ------------------------------------------------------------------ #


class BMetricBilinearityDefinition(Definition):
    """C∞-bilinearity of the R-valued metric (both slots)."""

    name = "R-valued metric bilinearity: g(fu+w, v) = f·g(u,v) + g(w,v)"
    source = cite("CatalOzerDereliDogan2022", "Section 3, definition of an R-valued E-metric")
    anchor = BMetric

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
        if not isinstance(expr, BMetric):
            return False
        from jacopy.proof.kernel.extensionality import multilinear_zero

        return multilinear_zero(expr.rewritable_slots, self._registry) or any(
            isinstance(s, (Sum, Neg))
            or self._split(s, i == 0) is not None
            for i, s in enumerate(expr.rewritable_slots)
        )

    def _split(self, s: Expr, first: bool):
        # THE pull-out. The R-valued metric is symmetric by definition (BMetricSymmetryDefinition): the
        # earlier slot trades places by the symmetry, which moves no factor (lead decision a), and the
        # node is the structure's metric: nothing is passed. The FIRST slot leads (THE slot pull,
        # MERGE-F26-OC fix round 2, item 3); the second keeps the pull of a moved factor
        if first:
            return _slot_split_scalar(s, self._registry, passes=())
        return _split_scalar(s, self._registry, passes=())

    def requirements(self, expr: Expr):
        """The pulled factor may move and commutes with the factors of its slot written before it;
        nothing is passed (the symmetric metric), the first slot leads (MERGE-F26-OC fix round 2,
        items 1 and 3). A sum, a negation and the multilinear zero move nothing."""
        from jacopy.central.calculus.scalars import pull_requirements, slot_pull_requirements
        from jacopy.proof.kernel.extensionality import multilinear_zero

        if not isinstance(expr, BMetric):
            return ()
        slots = tuple(expr.rewritable_slots)
        if multilinear_zero(slots, self._registry):
            return ()
        for i, s in enumerate(slots):
            if isinstance(s, (Sum, Neg)):
                return ()
            split = self._split(s, i == 0)
            if split:
                if i == 0:
                    return slot_pull_requirements(s, [split[0]], passes=(), registry=self._registry)
                return pull_requirements(s, [split[0]], registry=self._registry, passes=(), module=True)
        return ()

    def rewrite(self, expr: Expr) -> Expr:
        from jacopy.proof.kernel.extensionality import multilinear_zero

        if multilinear_zero(expr.rewritable_slots, self._registry):
            return Integer(0)  # THE multilinear zero (K-SAG MERGE2)
        for i, s in enumerate(expr.rewritable_slots):
            def rebuilt(new_s: Expr) -> Expr:
                slots = list(expr.rewritable_slots)
                slots[i] = new_s
                return expr.with_slots(*slots)

            if isinstance(s, Sum):
                return Sum(*(rebuilt(c) for c in s.children))
            if isinstance(s, Neg):
                return Neg(rebuilt(s.arg))
            split = self._split(s, i == 0)
            if split:
                f, rest = split
                return Product(f, rebuilt(rest))
        raise AssertionError  # pragma: no cover


class BMetricSymmetryDefinition(Definition):
    """``g(v, u) → g(u, v)`` (canonical slot order: the structural order)."""

    name = "R-valued metric symmetry: g(v,u) = g(u,v)"
    source = cite("CatalOzerDereliDogan2022", "Section 3, definition of an R-valued E-metric")
    anchor = BMetric

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr)

    def _matches_shape(self, expr: Expr) -> bool:
        if not isinstance(expr, BMetric):
            return False
        u, v = expr.u, expr.v
        if isinstance(u, (Sum, Neg, Product)) or isinstance(
            v, (Sum, Neg, Product)
        ):
            return False
        return precedes(v, u)  # THE structural order (jacopy.core.order)

    def rewrite(self, expr: Expr) -> Expr:
        return expr.with_slots(expr.v, expr.u)


class BDopFirstOrderDefinition(Definition):
    """``𝔻(f·r) = f·𝔻r + 𝕃_{df} r`` (+ ℝ-additivity) — eq (6.8)."""

    name = "𝔻 first-order with symbol 𝕃: 𝔻(fr) = f𝔻r + 𝕃_df r"
    source = cite("CatalOzerDereliDogan2022", "Eq. (6.8)")
    anchor = BDop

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
        if not isinstance(expr, BDop):
            return False
        r = expr.r
        return (
            isinstance(r, (Sum, Neg))
            or r == Integer(0)
            or _split_scalar(r, self._registry, passes=()) is not None
        )

    def requirements(self, expr: Expr):
        """The function pulled out of ``𝔻``'s argument may move and commutes with the factors of the
        argument written before it; no operand is written before the argument (``𝔻`` is the node):
        nothing else is passed (MERGE-F26-OC fix round 2, item 1)."""
        from jacopy.central.calculus.scalars import pull_requirements

        if not isinstance(expr, BDop):
            return ()
        split = _split_scalar(expr.r, self._registry, passes=())
        return () if split is None else pull_requirements(expr.r, [split[0]], registry=self._registry, passes=(),
                                                          module=True)

    def rewrite(self, expr: Expr) -> Expr:
        r = expr.r
        if r == Integer(0):
            return Integer(0)
        if isinstance(r, Sum):
            return Sum(*(expr.with_slots(c) for c in r.children))
        if isinstance(r, Neg):
            return Neg(expr.with_slots(r.arg))
        f, rest = _split_scalar(r, self._registry, passes=())
        from jacopy.central.calculus.scalars import is_real_constant

        if is_real_constant(f, self._registry):
            return Product(f, expr.with_slots(rest))  # 𝔻 is ℝ-linear: no symbol term 𝕃_{dc} for a constant
        # the symbol leg is THE SAME structure's 𝕃 (the node's algebroid)
        return Sum(Product(f, expr.with_slots(rest)), BSymbolL(expr.algebroid, f, rest))


class BSymbolLLinearityDefinition(Definition):
    """C∞-linearity of ``𝕃_{df}`` in its R-slot."""

    name = "𝕃 C∞-linearity: 𝕃_df(fr + s) = f·𝕃_df r + 𝕃_df s"
    source = cite("CatalOzerDereliDogan2022", "Section 6, text after Eq. (6.8)")
    anchor = BSymbolL

    def __init__(
        self, registry: Optional[PropertyRegistry] = None
    ) -> None:
        self._registry = registry

    def _zero(self, expr: Expr) -> bool:
        # a zero R-slot drops the other slot: THE multilinear zero (K-SAG MERGE2)
        from jacopy.proof.kernel.extensionality import multilinear_zero

        return multilinear_zero(expr.rewritable_slots, self._registry)

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr, getattr(self, "_registry", getattr(self, "_r", None)))

    def _matches_shape(self, expr: Expr) -> bool:
        if not isinstance(expr, BSymbolL):
            return False
        r = expr.r
        return (
            isinstance(r, (Sum, Neg))
            or self._zero(expr)
            or _split_scalar(r, self._registry, passes=(expr.f,)) is not None
        )

    def requirements(self, expr: Expr):
        """The scalar pulled out of the R-slot may move, commutes with the
        factors written before it, and PASSES the head ``df`` written before
        the slot (``𝕃_{df_2}(g·r) = g·𝕃_{df_2} r`` moves ``g`` past ``df_2``;
        THE order judgment, MERGE-F26-OC fix round 1, KO M-1). A sum, a
        negation and the zero move nothing."""
        from jacopy.central.calculus.scalars import pull_requirements

        if not isinstance(expr, BSymbolL) or isinstance(expr.r, (Sum, Neg)) or self._zero(expr):
            return ()
        split = _split_scalar(expr.r, self._registry, passes=(expr.f,))
        if split is None:
            return ()
        return pull_requirements(expr.r, [split[0]], registry=self._registry, passes=(expr.f,), module=True)

    def rewrite(self, expr: Expr) -> Expr:
        r = expr.r
        if self._zero(expr):
            return Integer(0)
        if isinstance(r, Sum):
            return Sum(
                *(expr.with_slots(expr.f, c) for c in r.children)
            )
        if isinstance(r, Neg):
            return Neg(expr.with_slots(expr.f, r.arg))
        h, rest = _split_scalar(r, self._registry, passes=(expr.f,))
        return Product(h, expr.with_slots(expr.f, rest))


class BLieREDerivationDefinition(Definition):
    """The derivation law (7.3) with anchor symbol:
    ``ℒ^R_{ρu}(f·r) = f·ℒ^R_{ρu} r + ρ(u)(f)·r`` (+ ℝ-additivity)."""

    name = (
        "ℒ^R derivation with anchor symbol (7.3): "
        "ℒ^R_ρu(fr) = fℒ^R_ρu r + ρ(u)(f)·r"
    )
    source = (
        cite("CatalOzerDereliDogan2022", "Eq. (7.3)"),
        cite("CatalOzerDereliDogan2022", "Definition 7.1"),
    )
    anchor = BLieRE

    def __init__(
        self,
        alg: Algebroid,
        registry: Optional[PropertyRegistry] = None,
    ) -> None:
        self._alg = alg
        self.owner = alg
        self._registry = registry

    def _zero(self, expr: Expr) -> bool:
        # a zero R-slot drops the other slot: THE multilinear zero (K-SAG MERGE2)
        from jacopy.proof.kernel.extensionality import multilinear_zero

        return multilinear_zero(expr.rewritable_slots, self._registry)

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr, getattr(self, "_registry", getattr(self, "_r", None)))

    def _matches_shape(self, expr: Expr) -> bool:
        # the anchor symbol ρ(u)(f) is THIS structure's anchor: the rule fires
        # only on its own structure's ℒ^R (K-SAG F25-4R bq, T1 K-4 / T2b L2-4)
        if not (isinstance(expr, BLieRE) and _own_structure(self._alg, expr)):
            return False
        r = expr.r
        return (
            isinstance(r, (Sum, Neg))
            or self._zero(expr)
            or _split_scalar(r, self._registry, passes=(expr.u,)) is not None
        )

    def requirements(self, expr: Expr):
        """The function pulled out of the R-slot passes the direction ``u`` written before it
        (``ℒ^R_{ρu}(f·r) = f·ℒ^R_{ρu} r + ρ(u)(f)·r``; THE order judgment, MERGE-F26-OC fix round 2,
        item 1). A sum, a negation and the zero move nothing."""
        from jacopy.central.calculus.scalars import pull_requirements

        if not isinstance(expr, BLieRE) or isinstance(expr.r, (Sum, Neg)) or self._zero(expr):
            return ()
        split = _split_scalar(expr.r, self._registry, passes=(expr.u,))
        return () if split is None else pull_requirements(expr.r, [split[0]], registry=self._registry,
                                                          passes=(expr.u,), module=True)

    def rewrite(self, expr: Expr) -> Expr:
        r = expr.r
        if self._zero(expr):
            return Integer(0)
        if isinstance(r, Sum):
            return Sum(
                *(expr.with_slots(expr.u, c) for c in r.children)
            )
        if isinstance(r, Neg):
            return Neg(expr.with_slots(expr.u, r.arg))
        f, rest = _split_scalar(r, self._registry, passes=(expr.u,))
        return Sum(
            Product(f, expr.with_slots(expr.u, rest)),
            Product(
                Act(self._alg.anchor(expr.u), f), rest
            ),
        )


class BourbakiInvarianceDeclaration(DeclaredRule):
    """DECLARED metric invariance (7.8):
    ``ℒ^R_{ρu}(g(v, w)) → g([u,v], w) + g(v, [u,w])`` — terminating
    (the ℒ^R node disappears). A declared rule of ONE structure (licence
    ``bourbaki-invariance``, B Definition 7.1): it is built only for a
    structure declaring it and fires only while that holds (J-001; it used
    to fire as an unlicensed "hypothesis" on any structure)."""

    licence = "bourbaki-invariance"
    source = cite("CatalOzerDereliDogan2022", "Definition 7.1, Eq. (7.8)")

    anchor = BLieRE

    def __init__(self, alg: Algebroid, registry=None) -> None:
        self._registry = registry  # THE typing's registry (positive site typing, K-SAG F25G)
        self._alg = alg
        self.owner = alg
        self.name = (
            f"(7.8) invariance ({alg.name}): "
            "ℒ^R_ρu g(v,w) = g([u,v],w) + g(v,[u,w])"
        )

    def matches(self, expr: Expr) -> bool:
        # positive typing (K-SAG F25G, lane T): the rule fires only on a TYPED
        # site — asked after the (cheap) shape test, where the rule would fire
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr, getattr(self, "_registry", None))

    def _matches_shape(self, expr: Expr) -> bool:
        # the declared law of ONE structure: ℒ^R and g both of this algebroid
        # (K-SAG F25-4R bq: a foreign structure's data never inherits it)
        return (
            isinstance(expr, BLieRE)
            and isinstance(expr.r, BMetric)
            and _own_structure(self._alg, expr)
            and _own_structure(self._alg, expr.r)
        )

    def rewrite(self, expr: Expr) -> Expr:
        u = expr.u
        g = expr.r
        v, w = g.u, g.v
        br = self._alg.bracket
        return Sum(
            g.with_slots(br(u, v), w), g.with_slots(v, br(u, w))
        )


# ------------------------------------------------------------------ #
# Context + engine                                                   #
# ------------------------------------------------------------------ #


def bourbaki_structure_context(
    name: str = "E",
    *,
    declare=(),
    quintet: Optional[BourbakiPreCalculus] = None,
) -> BourbakiAlgebroid:
    """The almost-metric-Bourbaki DATA (Def 7.1) as a context: an
    anchored E with opaque ℝ-bilinear bracket TOGETHER WITH its quintet
    ``(R, Z)`` (default: the library's default quintet
    ``BourbakiPreCalculus()``); the R-valued g, 𝔻, 𝕃, ℒ^R live in the
    nodes above and are bound to this structure. ``declare`` opts into
    the property hierarchy; by default nothing derivable is declared."""
    from jacopy.central.objects.bundle import Bundle

    return BourbakiAlgebroid(
        name, Bundle(name), declare=declare,
        quintet=quintet if quintet is not None else BourbakiPreCalculus(),
    )


def bourbaki_structure_engine(
    alg: Algebroid,
    registry: Optional[PropertyRegistry] = None,
    *,
    invariance: Optional[bool] = None,
) -> ExpansionEngine:
    """The Bourbaki structure rules of ``alg``. ``invariance``: ``None``
    (default) registers the (7.8) invariance exactly when ``alg`` declares
    ``bourbaki-invariance``; ``True`` requires it
    (:class:`~jacopy.errors.MissingDeclarationError` otherwise); ``False``
    leaves it out (the provers that cite an instance by hand)."""
    rules: List[Definition] = []
    if invariance is None:
        invariance = alg.declares("bourbaki-invariance")
    if invariance:
        rules.append(BourbakiInvarianceDeclaration(alg, registry))
    rules.extend(
        [
            BMetricBilinearityDefinition(registry),
            BMetricSymmetryDefinition(),
            BDopFirstOrderDefinition(registry),
            BSymbolLLinearityDefinition(registry),
            BLieREDerivationDefinition(alg, registry),
        ]
    )
    eng = ExpansionEngine(rules, registry=registry)
    for d_ in algebroid_engine(
        alg, registry=registry
    ).definitions:
        eng.register(d_)
    return eng


def _normalize(engine, expr: Expr, registry, *, record: bool = False):
    """Engine normal form (the tilde ``normalized_by`` budget: 10
    rounds, 1024 steps). With ``record=True`` returns ``(nf, steps)``
    so a prover can keep the fired rules as children — the citing
    rules must reach the theorem's requirements."""
    if not record:
        from jacopy.packages.poisson.tilde import normalized_by

        return normalized_by(engine, expr, registry)
    from jacopy.proof.normalize import normalize

    run = normalize(engine, expr, registry, rounds=10, max_steps=1024, record=True).require("bourbaki normal form")
    return run.expr, list(run.chain)


# ------------------------------------------------------------------ #
# Corollary 6.1                                                      #
# ------------------------------------------------------------------ #


@prover()
def prove_locality_is_symbol(
    alg: Algebroid,
    u: Expr,
    v: Expr,
    f: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> ProofResult:
    """Corollary 6.1 — the C∞-defect of ``S = 𝔻g`` is the SYMBOL:

    ``𝔻g(f·u, v) − f·𝔻g(u,v) = 𝕃_{df}(g(u,v))``

    (pure ``g``-bilinearity + ``𝔻``-first-order; consequently every
    almost-Bourbaki algebroid is local almost-Leibniz with
    ``L(df,u,v) = 𝕃_{df}(g(u,v))``)."""
    engine = bourbaki_structure_engine(
        alg, registry, invariance=False
    )
    g = lambda a, b: BMetric(alg, a, b)
    diff = Sum(
        BDop(alg, g(Product(f, u), v)),
        Neg(Product(f, BDop(alg, g(u, v)))),
        Neg(BSymbolL(alg, f, g(u, v))),
    )
    # g-bilinearity + 𝔻-first-order collapse the C∞ defect onto the
    # symbol: the RECORDED normalization
    return zero_result(diff, engine, registry, theorem=dict(
        name=f"bourbaki_cor61_{alg.name}",
        statement=(
            "𝔻g(f·u, v) = f·𝔻g(u,v) + 𝕃_df(g(u,v)) on "
            f"{alg.name} (Cor 6.1: every almost-Bourbaki "
            "algebroid is local almost-Leibniz with "
            "L(df,u,v) = 𝕃_df(g(u,v)))"
        ),
        from_axioms=(
            "R-valued metric C∞-bilinearity (definitional)",
            "𝔻 first-order with symbol 𝕃 (6.8)",
        ),
        notes="arXiv:2210.00548 Corollary 6.1, Eq. (6.12)",
        source=cite("CatalOzerDereliDogan2022", "Corollary 6.1, Eq. (6.12)"),
    ))


# ------------------------------------------------------------------ #
# (7.2) — right-Leibniz from R-valued metric invariance             #
# ------------------------------------------------------------------ #


def _bmetric_coefficient_of(
    expr: Expr, w: Expr
) -> Tuple[Expr, ...]:
    """Split ``Σ ±cᵢ·g(xᵢ, w)`` into signed contributions ``±cᵢxᵢ``
    (R-valued bilinearity read backwards); raise when a term carries
    no g-factor against the probe ``w``."""
    from jacopy.central.algebroid.theorems import (
        _strip_sign,
        _terms,
    )

    out: List[Expr] = []
    for term in _terms(expr):
        sign, core = _strip_sign(term)
        factors = (
            list(core.children)
            if isinstance(core, Product)
            else [core]
        )
        hits = [
            (k, c)
            for k, c in enumerate(factors)
            if isinstance(c, BMetric)
            and (c.u == w or c.v == w)
        ]
        if len(hits) != 1:
            raise ProofFailure(
                "R-valued strip: the term "
                f"{term._repr_inner()} carries no g(·, w) factor"
            )
        k, gnode = hits[0]
        other = gnode.u if gnode.v == w else gnode.v
        cofactors = [
            c for m, c in enumerate(factors) if m != k
        ]
        piece = (
            other
            if not cofactors
            else Product(*cofactors, other)
        )
        out.append(Neg(piece) if sign < 0 else piece)
    return tuple(out)


@prover(unverified=(
    "two legs combined by hand ('collect: leg A − leg B') and the R-valued non-degeneracy on a generic "
    "probe w (g(X, w) = 0 ⟹ X = 0) are hand-built steps"
))
def prove_right_leibniz_from_r_invariance(
    alg: Algebroid,
    u: Expr,
    v: Expr,
    f: Expr,
    *,
    w: Optional[Expr] = None,
    registry: Optional[PropertyRegistry] = None,
) -> ProofResult:
    """(7.2) — the R-VALUED generalization of [B (4.11)]: the declared
    invariance (7.8) + the derivation law (7.3) + non-degeneracy of
    ``g`` imply the defect-free RIGHT-LEIBNIZ rule

    ``[u, f·v] = f·[u,v] + ρ(u)(f)·v``

    via the two-leg tactic on ``ℒ^R_{ρu}(g(f·v, w))``."""
    if w is None:
        w = _fresh_section(alg, u, v, f, registry=registry)
    engine = bourbaki_structure_engine(alg, registry)
    inv = BourbakiInvarianceDeclaration(alg, registry)

    start = BLieRE(alg, u, BMetric(alg, Product(f, v), w))
    # the declared (7.8) rule FIRED by a library engine (a stamped step;
    # a hand-built one would keep a legacy requirement)
    from jacopy.packages.generalized._cited_rule import fire_declared

    step_inv = fire_declared(inv, start)
    after = step_inv.after
    from jacopy.central.algebroid.theorems import _normalize as _n

    n_a, steps_a = _n(after, engine, registry)
    step_a = ProofStep(
        after, n_a,
        rule="normalize leg A (R-valued bilinearity)",
        justification="engine normal form",
    )
    for s in steps_a:
        step_a.add_child(s)
    n_b, steps_b = _n(start, engine, registry)
    step_b = ProofStep(
        start, n_b,
        rule=(
            "normalize leg B (bilinearity pulls f, the "
            "derivation law (7.3), then (7.8))"
        ),
        justification="engine normal form of the same start",
    )
    for s in steps_b:
        step_b.add_child(s)
    diff, dsteps = _n(Sum(n_a, Neg(n_b)), engine, registry)
    step_d = ProofStep(
        Sum(n_a, Neg(n_b)), diff,
        rule="collect: leg A − leg B = g(X, w)",
        justification="common terms cancel",
    )
    for s in dsteps:
        step_d.add_child(s)

    contributions = _bmetric_coefficient_of(diff, w)
    X = simplify(
        contributions[0]
        if len(contributions) == 1
        else Sum(*contributions),
        registry,
    )
    step_nondeg = ProofStep(
        diff, Integer(0),
        rule=(
            "non-degeneracy of the R-VALUED metric (generic "
            "probe w)"
        ),
        justification="g(X, w) = 0 for generic w ⟹ X = 0",
    )
    target = alg.bracket(u, Product(f, v))
    rhs = Sum(
        Product(f, alg.bracket(u, v)),
        Product(Act(alg.anchor(u), f), v),
    )
    check = simplify(
        Sum(X, Neg(Sum(target, Neg(rhs)))), registry
    )
    sign_note = "+"
    if check != Integer(0):
        check = simplify(
            Sum(X, Sum(target, Neg(rhs))), registry
        )
        sign_note = "−"
    if check != Integer(0):
        raise ProofFailure(
            "(7.2): the stripped identity is not the "
            "right-Leibniz defect — X = "
            + X._repr_inner()[:140]
        )
    step_solve = ProofStep(
        target, rhs,
        rule="the vanishing section identity IS right-Leibniz",
        justification=(
            f"X = {sign_note}([u,fv] − f[u,v] − ρ(u)f·v) "
            "(engine-checked)"
        ),
    )
    chain = ProofChain(
        [step_inv, step_a, step_b, step_d, step_nondeg, step_solve]
    )
    theorem = Theorem(
        name=f"bourbaki_72_right_leibniz_{alg.name}",
        statement=(
            "[u, f·v] = f·[u,v] + ρ(u)(f)·v on "
            f"{alg.name} ((7.2): R-valued metric invariance + "
            "anchor-symbol derivation + non-degeneracy imply "
            "right-Leibniz — the generalized B (4.11))"
        ),
        lhs=target,
        rhs=rhs,
        proof=chain,
        generality="generic-function",
        from_axioms=(
            f"(7.8) invariance ({alg.name}, declared)",
            "(7.3) derivation law with anchor symbol",
            "non-degeneracy of the R-valued metric "
            "(definitional)",
        ),
        notes="arXiv:2210.00548 Section 7, discussion around Eq. (7.2)",
        source=cite("CatalOzerDereliDogan2022", "Section 7, discussion around Eq. (7.2)"),
    ).with_structural_requires(registry)
    return certify(Goal(target, rhs), chain, registry=registry, theorem=theorem)


# ------------------------------------------------------------------ #
# Left-Leibniz corollary                                             #
# ------------------------------------------------------------------ #


@prover(unverified=(
    "the ℚ-linear combination of the cited (6.11) / (7.2) / Cor 6.1 zeros is one hand-built "
    "citation step (engine-checked, not replayed)"
))
def prove_left_leibniz_bourbaki(
    alg: Algebroid,
    u: Expr,
    v: Expr,
    f: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> ProofResult:
    """The left-Leibniz rule of the almost-Bourbaki hierarchy:

    ``[f·u, v] = f·[u,v] − ρ(v)(f)·u + 𝕃_{df}(g(u,v))``

    from FOUR proven/declared zeros — the declared symmetric part
    (6.11) at ``(fu,v)`` and at ``(u,v)``, the proven right-Leibniz
    (7.2), and the Cor 6.1 symbol identity — combined by the exact
    ℚ-linear citation phase and engine-verified."""
    from fractions import Fraction

    from jacopy.core.expr import Rational
    from jacopy.packages.poisson.koszul_jacobi import (
        _gauss_solve,
        _to_vec,
    )

    engine = bourbaki_structure_engine(alg, registry)
    br = alg.bracket
    g = lambda a, b: BMetric(alg, a, b)
    D = lambda r: BDop(alg, r)
    target = Sum(
        br(Product(f, u), v),
        Neg(Product(f, br(u, v))),
        Product(Act(alg.anchor(v), f), u),
        Neg(BSymbolL(alg, f, g(u, v))),
    )
    zeros = [
        (
            "(6.11) symmetric part at (f·u, v)",
            Sum(
                br(Product(f, u), v),
                br(v, Product(f, u)),
                Neg(D(g(Product(f, u), v))),
            ),
        ),
        (
            "(6.11) symmetric part at (u, v), scaled by f",
            Sum(
                Product(f, br(u, v)),
                Product(f, br(v, u)),
                Neg(Product(f, D(g(u, v)))),
            ),
        ),
        (
            "(7.2) right-Leibniz at [v, f·u]",
            Sum(
                br(v, Product(f, u)),
                Neg(Product(f, br(v, u))),
                Neg(Product(Act(alg.anchor(v), f), u)),
            ),
        ),
        (
            "Cor 6.1 symbol identity",
            Sum(
                D(g(Product(f, u), v)),
                Neg(Product(f, D(g(u, v)))),
                Neg(BSymbolL(alg, f, g(u, v))),
            ),
        ),
    ]
    t_nf = _normalize(engine, target, registry)
    rows, labels, cites = [], [], []
    for label, z in zeros:
        nf = _normalize(engine, z, registry)
        # each cite must itself be certified: symmetric-part
        # instances are DECLARED; (7.2) and Cor 6.1 are proven
        # above, and their raw forms normalize to shapes the
        # engine can subtract.
        vec = _to_vec(nf)
        if not vec:
            continue
        rows.append(vec)
        labels.append(label)
        cites.append(nf)
    tv = _to_vec(t_nf)
    keys = sorted(set(tv) | {k for r in rows for k in r})
    coeffs = _gauss_solve(rows, tv, keys)
    if coeffs is None:
        raise ProofFailure(
            "left-Leibniz: no rational combination of the four "
            "cited zeros matches the target — residual "
            + t_nf._repr_inner()[:140]
        )

    def times(c: Fraction, e: Expr) -> Expr:
        if c == 1:
            return e
        if c == -1:
            return Neg(e)
        n_, d_ = c.numerator, c.denominator
        base = e if n_ > 0 else Neg(e)
        ce = (
            Integer(abs(n_))
            if d_ == 1
            else Rational(abs(n_), d_)
        )
        return Product(ce, base)

    nz = [(i, c) for i, c in enumerate(coeffs) if c != 0]
    combo = Sum(
        t_nf, *(times(-c, cites[i]) for i, c in nz)
    )
    check = _normalize(engine, combo, registry)
    if check != Integer(0):
        raise ProofFailure(
            "left-Leibniz: the ℚ-combination fails engine "
            "verification — " + check._repr_inner()[:140]
        )
    steps = [
        ProofStep(
            target,
            Integer(0),
            rule=(
                "cite ℚ-linear combination of "
                f"{len(nz)} proven/declared zeros "
                "(engine-verified): "
                + "; ".join(labels[i] for i, _ in nz)
            ),
            justification=(
                "declared (6.11) instances + proven (7.2) + "
                "proven Cor 6.1; the combination subtracts to "
                "literal 0"
            ),
            provenance_tag="theorem",
        )
    ]
    chain = ProofChain(steps)
    theorem = Theorem(
        name=f"bourbaki_left_leibniz_{alg.name}",
        statement=(
            "[f·u, v] = f·[u,v] − ρ(v)(f)·u + 𝕃_df(g(u,v)) on "
            f"{alg.name} (left-Leibniz of the almost-Bourbaki "
            "hierarchy — the locality operator is the symbol, "
            "Cor 6.1)"
        ),
        lhs=target,
        rhs=Integer(0),
        proof=chain,
        generality="generic-function",
        from_axioms=(
            "(6.11) symmetric part [u,v]+[v,u] = 𝔻g(u,v) "
            "(declared)",
            "(7.2) right-Leibniz (proven)",
            "Cor 6.1 (proven)",
        ),
        notes=(
            "arXiv:2210.00548 Proposition 6.1 (2 ⟹ 1) route; Eq. (7.9) "
            "USES the left-Leibniz rule and is not its derivation"
        ),
        source=(
            cite("CatalOzerDereliDogan2022", "Proposition 6.1 (2 ⟹ 1)"),
            cite("CatalOzerDereliDogan2022", "Corollary 6.1"),
        ),
    ).with_structural_requires(registry)
    return certify(Goal(target, Integer(0)), chain, registry=registry, theorem=theorem)


