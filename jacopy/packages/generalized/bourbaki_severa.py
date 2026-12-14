"""
Theorem 9.2 + Corollary 9.1 — the Ševera-lite CLASSIFICATION of
exact pre-metric-Bourbaki algebroids (primary paper
Çatal-Özer, Dereli & Doğan (2022) [arXiv:2210.00548] §9 — bare equation
numbers below are that paper's): every exact pre-metric-Bourbaki algebroid with g-isotropic
``χ`` is the STANDARD one twisted by a pair ``(F, H)``,

    g((φ⊕χ)(U+z), (φ⊕χ)(V+y)) = g_S(U+z, V+y) + F(U,V),   (9.19)
    [(φ⊕χ)(U+z), (φ⊕χ)(V+y)]  = (φ⊕χ)[U+z, V+y]_S + χH(U,V), (9.20)

with ``F(U,V) = g(φU, φV)`` and ``H`` obeying the (9.21) laws. The
paper's proof decomposes the bracket into four leg-types; each step
is mechanized here as its own theorem:

* ``[χz, φV] = χ(−ℒ^Z_V z + dι_V z)`` — symmetric part + (9.7);
* ``[χz, χy] = 0`` — the invariance instance at ``(χz, χy, w)``
  with exactness + isotropy + the R-valued non-degeneracy strip;
* ``Δ(U,V) := [φU, φV] − φ[U,V]`` is TENSORIAL in the second slot
  (right-Leibniz (7.2), cited as a theorem rule) and picks up the
  ``χ l_{df} F`` anomaly in the first (left-Leibniz of :mod:`bourbaki_structure` +
  ``𝕃 = χl``) — exactly the (9.21) laws of ``H``;
* ``ρ(Δ(U,V)) = 0`` — ``im Δ ⊂ im χ``, so ``χH = Δ`` defines ``H``;
* **Cor 9.1**: ``Δ(U,V) + Δ(V,U) = χ(d F(U,V))`` — so for a
  g-ISOTROPIC ``φ`` (``F = 0``, declared) the twist ``H`` is
  antisymmetric: a Z-valued 2-form. The Ševera picture: exact
  structures are classified by ``(F, H)`` twists of the standard
  bracket.
"""

from __future__ import annotations

from jacopy.central.algebroid.context import owned_by  # THE ownership test (K-SAG 2.5 lane K)

from typing import List, Optional

from jacopy.algebra.derivation import Act
from jacopy.core.expr import (
    Expr,
    Integer,
    Neg,
    Product,
    Sum,
)
from jacopy.core.registry import PropertyRegistry
from jacopy.proof.result import Goal, ProofResult, certify, prover
from jacopy.packages.generalized._recorded import recorded_normal_form, zero_result
from jacopy.proof.chain import ProofChain
from jacopy.proof.declarations import DeclaredRule
from jacopy.proof.expansion import Definition, ExpansionEngine
from jacopy.proof.step import ProofStep
from jacopy.proof.strategies import ProofFailure
from jacopy.proof.theorems import Theorem
from jacopy.bibliography import cite
from jacopy.central.calculus.scalars import is_scalar_function
from jacopy.central.algebroid.context import (
    Algebroid,
    AlgebroidBracket,
)
from jacopy.central.tangent.lie_bracket import lie_bracket
from jacopy.packages.generalized._cited_rule import (
    cited_record,
    CitedTheoremMixin,
    private_function,
)
from jacopy.packages.generalized.bourbaki_exact import (
    ChiSec,
    PhiSec,
    _invariance_instance,
    exact_bourbaki_engine,
)
from jacopy.packages.generalized.bourbaki_precalculus import (
    BD,
    BIota,
    BLieZ,
    BSymbol,
    _slot_split_scalar,
    _split_scalar,
    same_algebroid,
)
from jacopy.packages.generalized.bourbaki_structure import (
    BMetric,
    BSymbolL,
    _bmetric_coefficient_of,
)
from jacopy.algorithms.simplify import simplify


# ------------------------------------------------------------------ #
# Extra rules for the classification                                 #
# ------------------------------------------------------------------ #


class SplitLinearityDefinition(Definition):
    """C∞-linearity of the bundle morphisms ``φ`` and ``χ``:
    sums, negations, zeros and scalar factors pull out."""

    name = "φ/χ C∞-linearity (bundle morphisms)"
    source = cite("CatalOzerDereliDogan2022", "Definition 8.1 and Section 8 (χ, φ vector bundle morphisms)")
    anchor = (PhiSec, ChiSec)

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
        if not isinstance(expr, (PhiSec, ChiSec)):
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

        if not isinstance(expr, (PhiSec, ChiSec)):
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


class RightLeibnizTheoremRule(CitedTheoremMixin, Definition):
    """THEOREM-classified right-Leibniz on E, citing the proven
    (7.2): ``[u, f·v]_E → f·[u,v]_E + ρ(u)(f)·v`` (composite
    second slot).

    A CITATION, not a definition: the rule
    carries the (7.2) theorem proved on ``alg`` itself
    (:func:`~jacopy.packages.generalized.bourbaki_structure.
    prove_right_leibniz_from_r_invariance`), so every step records
    ``cites`` and the theorem's requirements — the declared (7.8)
    invariance of ``alg`` and the structure — flow into the result.
    The rule fires only on a structure DECLARING ``bourbaki-invariance``
    (Def 7.1), so the "(7.8) declared" requirement is backed by the
    structure; if (7.2) cannot be proved on ``alg`` it never fires."""

    anchor = AlgebroidBracket

    def __init__(
        self,
        alg: Algebroid,
        registry: Optional[PropertyRegistry] = None,
    ) -> None:
        self._alg = alg
        self.owner = alg
        self._registry = registry
        self.name = (
            "cite (7.2) right-Leibniz: [u, fv] = f[u,v] + ρ(u)f·v"
        )
        self.source = cite("CatalOzerDereliDogan2022", "Section 7, discussion around Eq. (7.2)")

    def _prove_cited(self):
        # (7.2) is proved FROM the (7.8) invariance: the structure must
        # declare it (pre-metric-Bourbaki Def 7.1), else no citation
        if not self._alg.declares("bourbaki-invariance"):
            return None
        from jacopy.packages.generalized.bourbaki_structure import (
            prove_right_leibniz_from_r_invariance,
        )

        (f,), reg = private_function("f")
        u, v = self._alg.sections("u v")
        return cited_record(prove_right_leibniz_from_r_invariance(
            self._alg, u, v, f, registry=reg
        ))

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr, getattr(self, "_registry", getattr(self, "_r", None)))

    def _matches_shape(self, expr: Expr) -> bool:
        return (
            isinstance(expr, AlgebroidBracket)
            and owned_by(self._alg, expr)
            and self._split(expr.v)
            is not None
            and self._licensed()
        )

    def _split(self, slot: Expr):
        """THE pull-out of the function, which then passes ``u`` and the
        bracket (``f·[u, v]``): THE order judgment's question for a passed
        factor (:func:`~jacopy.central.calculus.scalars.order_passable`; the
        algebroid Leibniz declarations' pattern, K-SAG F26-KO r5 item 1; seen by
        the transitive pull ratchet at MERGE-F26-OC). The cited theorem speaks
        of commuting functions: a factor the judgment does not pass is outside
        its hypothesis."""
        from jacopy.central.calculus.scalars import order_passable

        split = _split_scalar(slot, self._registry, passes=())  # the pass: order_passable (a Leibniz rule)
        return split if split is not None and order_passable(split[0], self._registry).admits else None

    def rewrite(self, expr: Expr) -> Expr:
        f, rest = self._split(expr.v)
        return Sum(
            Product(
                f,
                expr.with_slots(expr.u, rest),
            ),
            Product(
                Act(self._alg.anchor(expr.u), f), rest
            ),
        )


class LeftLeibnizTheoremRule(CitedTheoremMixin, Definition):
    """THEOREM-classified left-Leibniz on E, citing the proven
    :mod:`bourbaki_structure` corollary:
    ``[f·u, v]_E → f·[u,v]_E − ρ(v)(f)·u + 𝕃_{df}(g(u,v))``.

    A CITATION: the rule carries the
    left-Leibniz theorem proved on ``alg``
    (:func:`~jacopy.packages.generalized.bourbaki_structure.
    prove_left_leibniz_bourbaki`); its requirements flow into every
    result. That record is itself LEGACY — its (6.11) symmetric-part
    instances are not licensed by a declared rule of the structure
    engine — so results using this rule honestly carry the
    "unverified citation" marker instead of reading assumption-free."""

    anchor = AlgebroidBracket

    def __init__(
        self,
        alg: Algebroid,
        registry: Optional[PropertyRegistry] = None,
    ) -> None:
        self._alg = alg
        self.owner = alg
        self._registry = registry
        self.name = (
            "cite left-Leibniz: [fu, v] = f[u,v] − ρ(v)f·u "
            "+ 𝕃_df g(u,v)"
        )
        self.source = (
            cite("CatalOzerDereliDogan2022", "Proposition 6.1 (2 ⟹ 1)"),
            cite("CatalOzerDereliDogan2022", "Corollary 6.1"),
        )

    def _prove_cited(self):
        # rests on (7.2), hence on the declared (7.8) invariance
        if not self._alg.declares("bourbaki-invariance"):
            return None
        from jacopy.packages.generalized.bourbaki_structure import (
            prove_left_leibniz_bourbaki,
        )

        (f,), reg = private_function("f")
        u, v = self._alg.sections("u v")
        return cited_record(prove_left_leibniz_bourbaki(
            self._alg, u, v, f, registry=reg
        ))

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr, getattr(self, "_registry", getattr(self, "_r", None)))

    def _matches_shape(self, expr: Expr) -> bool:
        return (
            isinstance(expr, AlgebroidBracket)
            and owned_by(self._alg, expr)
            and self._split(expr.u)
            is not None
            and self._licensed()
        )

    def _split(self, slot: Expr):
        """THE pull-out of the function, which then passes the bracket and
        ``v`` (``f·[u, v]``, ``ρ(v)(f)``): THE order judgment's question for a
        passed factor (:func:`~jacopy.central.calculus.scalars.order_passable`;
        as :meth:`RightLeibnizTheoremRule._split`)."""
        from jacopy.central.calculus.scalars import order_passable

        split = _split_scalar(slot, self._registry, passes=())  # the pass: order_passable (a Leibniz rule)
        return split if split is not None and order_passable(split[0], self._registry).admits else None

    def rewrite(self, expr: Expr) -> Expr:
        f, rest = self._split(expr.u)
        return Sum(
            Product(
                f,
                expr.with_slots(rest, expr.v),
            ),
            Neg(
                Product(
                    Act(self._alg.anchor(expr.v), f), rest
                )
            ),
            BSymbolL(self._alg, f, BMetric(self._alg, rest, expr.v)),
        )


class LSymbolViaChiDefinition(DeclaredRule):
    """(8.3): the symbol decomposes as ``𝕃_{df} r → χ(l_{df} r)`` — a datum
    of the exact almost-Bourbaki algebroid (B Definition 8.1: ``L = χl``). A
    DECLARED rule of ONE exact structure (licence ``exact``): it mints a
    ``χ`` node, which exists only there (K-SAG F25G4 L2-5)."""

    licence = "exact"
    source = (
        cite("CatalOzerDereliDogan2022", "Eq. (8.3)"),
        cite("CatalOzerDereliDogan2022", "Definition 8.1 (L = χl)"),
    )
    anchor = BSymbolL

    def __init__(self, alg) -> None:
        # the exact decomposition is a datum of ONE exact structure: its owner
        from jacopy.packages.generalized.bourbaki_exact import EXACTNESS_TEXT, _exact_owner

        self._scope = _exact_owner(alg, "LSymbolViaChiDefinition")
        self.owner = self._scope
        self.name = f"(8.3): 𝕃 = χ∘l ({self._scope.name}, Definition 8.1; {EXACTNESS_TEXT})"

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr)

    def _matches_shape(self, expr: Expr) -> bool:
        return isinstance(expr, BSymbolL) and same_algebroid(self._scope, expr.algebroid)

    def rewrite(self, expr: Expr) -> Expr:
        return ChiSec(self._scope, BSymbol(expr.f, expr.r))


class SymPartCollectDeclaration(Definition):
    """DECLARED symmetric part (6.11), COLLECT orientation: a
    same-signed pair ``[a,b]_E … [b,a]_E`` inside a Sum is replaced
    by ``𝔻g(a,b)`` (the SymmetricPartDeclaration pattern —
    the single-swap orientation would not terminate on generic
    slots)."""

    role = "assumption"  # a declared axiom, not a definition

    name = "(6.11) collect: [a,b] + [b,a] → 𝔻g(a,b)"
    source = cite("CatalOzerDereliDogan2022", "Definition 6.2, Eq. (6.11)")
    anchor = Sum

    def __init__(self, alg: Algebroid) -> None:
        self._alg = alg
        self.owner = alg

    def _find_pair(self, expr: Sum):
        terms = list(expr.children)
        for i, t in enumerate(terms):
            sign_i, core_i = (
                (-1, t.arg) if isinstance(t, Neg) else (1, t)
            )
            if not (isinstance(core_i, AlgebroidBracket) and owned_by(self._alg, core_i)):
                continue  # only THIS algebroid's brackets (T2b L2-2: not a foreign or mixed pair)
            for j in range(i + 1, len(terms)):
                s = terms[j]
                sign_j, core_j = (
                    (-1, s.arg)
                    if isinstance(s, Neg)
                    else (1, s)
                )
                if (
                    isinstance(core_j, AlgebroidBracket)
                    and owned_by(self._alg, core_j)
                    and sign_i == sign_j
                    and core_j.u == core_i.v
                    and core_j.v == core_i.u
                    and core_i.u != core_i.v
                ):
                    return i, j, sign_i, core_i
        return None

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr)

    def _matches_shape(self, expr: Expr) -> bool:
        return (
            isinstance(expr, Sum)
            and self._find_pair(expr) is not None
        )


    def rewrite(self, expr: Expr) -> Expr:
        from jacopy.packages.generalized.bourbaki_structure import (
            BDop,
        )

        i, j, sign, core = self._find_pair(expr)
        replacement = BDop(self._alg, BMetric(self._alg, core.u, core.v))
        if sign < 0:
            replacement = Neg(replacement)
        rest = [
            t
            for k, t in enumerate(expr.children)
            if k not in (i, j)
        ]
        if not rest:
            return replacement
        return Sum(*rest, replacement)


class PhiIsotropyDeclaration(Definition):
    """DECLARED g-isotropy of the SPLITTING ``φ`` (Cor 9.1's extra
    hypothesis): ``g(φU, φV) → 0`` — i.e. ``F = 0``."""

    role = "assumption"  # a declared axiom, not a definition

    name = "declared g-isotropic splitting: F(U,V) = g(φU,φV) = 0"
    source = cite("CatalOzerDereliDogan2022", "Corollary 9.1")
    anchor = BMetric

    def __init__(self, alg=None) -> None:
        # declared of ONE structure's g and φ (None: every structure's own;
        # K-SAG F25-4R bq)
        from jacopy.packages.generalized.bourbaki_exact import _rule_scope

        self._scope = _rule_scope(alg, "PhiIsotropyDeclaration")
        if self._scope is not None:
            self.owner = self._scope

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr)

    def _matches_shape(self, expr: Expr) -> bool:
        return (
            isinstance(expr, BMetric)
            and isinstance(expr.u, PhiSec)
            and isinstance(expr.v, PhiSec)
            and (self._scope is None or same_algebroid(self._scope, expr.algebroid))
            and same_algebroid(expr.algebroid, expr.u.algebroid)
            and same_algebroid(expr.algebroid, expr.v.algebroid)
        )

    def rewrite(self, expr: Expr) -> Expr:
        return Integer(0)


def _invariance_source():
    """Source of the declared B (7.8) invariance a cited instance is of."""
    from jacopy.packages.generalized.bourbaki_structure import BourbakiInvarianceDeclaration

    return BourbakiInvarianceDeclaration.source


def severa_engine(
    alg: Algebroid,
    registry: Optional[PropertyRegistry] = None,
    *,
    isotropic_chi: bool = True,
    isotropic_phi: bool = False,
    leibniz_rules: bool = True,
) -> ExpansionEngine:
    from jacopy.central.tangent.lie_bracket import (
        BracketOrientationDefinition,
        LieBracketLeibnizDefinition,
    )

    rules: List[Definition] = [
        SplitLinearityDefinition(registry),
        LSymbolViaChiDefinition(alg),
        SymPartCollectDeclaration(alg),
        LieBracketLeibnizDefinition(registry),
        BracketOrientationDefinition(registry),
    ]
    if leibniz_rules:
        rules.append(RightLeibnizTheoremRule(alg, registry))
        rules.append(LeftLeibnizTheoremRule(alg, registry))
    if isotropic_phi:
        rules.append(PhiIsotropyDeclaration(alg))
    eng = ExpansionEngine(rules, registry=registry)
    for d_ in exact_bourbaki_engine(
        alg, registry, isotropic=isotropic_chi
    ).definitions:
        eng.register(d_)
    return eng


def _normalize(engine, expr: Expr, registry, *, record: bool = False):
    from jacopy.packages.generalized.bourbaki_structure import (
        _normalize as _structure_normalize,
    )

    return _structure_normalize(engine, expr, registry, record=record)


def delta(alg: Algebroid, U: Expr, V: Expr) -> Expr:
    """``Δ(U,V) := [φU, φV]_E − φ([U,V])`` — the horizontal
    curvature of the splitting; ``χH = Δ``."""
    return Sum(
        alg.bracket(PhiSec(alg, U), PhiSec(alg, V)),
        Neg(PhiSec(alg, lie_bracket(U, V))),
    )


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
    source=None,
) -> ProofResult:
    """THE kernel's verdict on ``diff = 0`` by the RECORDED engine
    normalization of ``diff`` (CLOSED where it reaches literal 0, else
    RESIDUAL / BUDGET); a result that reaches its goal carries the
    theorem ``name`` (``lhs = diff``, ``rhs = 0``). ``label`` names the
    defect in the docs only."""
    return zero_result(diff, engine, registry, generality="generic-function", theorem=dict(
        name=name, statement=statement, from_axioms=from_axioms, notes=notes, source=source,
    ))


@prover()
def prove_chi_phi_bracket(
    alg: Algebroid,
    V: Expr,
    z: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> ProofResult:
    """Thm 9.2, leg 2: ``[χz, φV]_E = χ(−ℒ^Z_V z + dι_V z)`` —
    the symmetric part (6.11) + the (9.7)/(9.9)/(8.3)
    definitions."""
    engine = severa_engine(
        alg, registry, leibniz_rules=False
    )
    diff = Sum(
        alg.bracket(ChiSec(alg, z), PhiSec(alg, V)),
        Neg(
            ChiSec(
                alg, Sum(Neg(BLieZ(V, z)), BD(BIota(V, z)))
            )
        ),
    )
    return _zero_theorem(
        f"severa_chi_phi_bracket_{alg.name}",
        "[χz, φV]_E = χ(−ℒ^Z_V z + dι_V z) (Thm 9.2, "
        "χ-φ leg)",
        diff,
        engine,
        registry,
        from_axioms=(
            "(6.11) symmetric part (declared, χ-φ orientation)",
            "(9.7)/(9.9)/(8.3) definitions",
        ),
        notes="arXiv:2210.00548 Theorem 9.2, proof",
        source=cite("CatalOzerDereliDogan2022", "Theorem 9.2, proof"),
        label="χ-φ leg normalizes to 0",
    )


@prover(unverified=(
    "the R-valued non-degeneracy step (g(X, w) = 0 for a generic probe w, hence X = 0) is hand-built, "
    "and the chain runs from the (7.8) instance, not from the claim"
))
def prove_chi_chi_bracket_vanishes(
    alg: Algebroid,
    z: Expr,
    y: Expr,
    *,
    w: Optional[Expr] = None,
    registry: Optional[PropertyRegistry] = None,
) -> ProofResult:
    """Thm 9.2, leg 4: ``[χz, χy]_E = 0`` — the invariance
    instance at ``(χz, χy, w)``: the left side dies by exactness,
    the ``g(χy, [χz, w])`` term dies by isotropy + anchor
    morphism, and the R-valued non-degeneracy strips the probe."""
    from jacopy.central.algebroid.theorems import (
        _fresh_section,
    )

    if w is None:
        w = _fresh_section(alg, z, y, registry=registry)
    engine = severa_engine(
        alg, registry, leibniz_rules=False
    )
    instance = _invariance_instance(
        alg, ChiSec(alg, z), ChiSec(alg, y), w
    )
    step_cite = ProofStep(
        instance,
        instance,
        rule="cite the (7.8) invariance instance at (χz, χy, w)",
        justification="declared axiom",
        provenance_tag="axiom",
        source=_invariance_source(),
    )
    # normalize: exactness kills ℒ^R; isotropy + anchor morphism kill
    # the [χz, w] leg — the RECORDED normalization
    run = recorded_normal_form(engine, instance, registry).require("Thm 9.2 χ-χ leg")
    residual = run.expr
    if residual == Integer(0):
        raise ProofFailure(
            "Thm 9.2 χ-χ leg: the instance normalized to 0 "
            "before the strip — nothing to extract"
        )
    contributions = _bmetric_coefficient_of(residual, w)
    X = simplify(
        contributions[0]
        if len(contributions) == 1
        else Sum(*contributions),
        registry,
    )
    target = alg.bracket(ChiSec(alg, z), ChiSec(alg, y))
    sign, core = (
        (1, X)
        if not isinstance(X, Neg)
        else (-1, X.arg)
    )
    if core != target:
        raise ProofFailure(
            "Thm 9.2 χ-χ leg: expected ±[χz, χy], got "
            + X._repr_inner()[:140]
        )
    step_strip = ProofStep(
        residual,
        Integer(0),
        rule=(
            "non-degeneracy of the R-valued metric (generic "
            "probe w): [χz, χy] = 0"
        ),
        justification="g(X, w) = 0 for generic w ⟹ X = 0",
    )
    chain = ProofChain([step_cite, *run.chain, step_strip])
    theorem = Theorem(
        name=f"severa_chi_chi_vanishes_{alg.name}",
        statement=(
            "[χz, χy]_E = 0 (Thm 9.2, χ-χ leg: the Z-directions "
            "bracket to zero)"
        ),
        lhs=target,
        rhs=Integer(0),
        proof=chain,
        generality="generic-function",
        from_axioms=(
            "(7.8) invariance (declared instance)",
            "exactness + declared g-isotropy of χ",
            f"anchor morphism ({alg.name}, declared)",
            "non-degeneracy of the R-valued metric",
        ),
        notes="arXiv:2210.00548 Theorem 9.2, proof",
        source=cite("CatalOzerDereliDogan2022", "Theorem 9.2, proof"),
    ).with_structural_requires(registry)
    return certify(Goal(target, Integer(0)), chain, registry=registry, theorem=theorem)


@prover(unverified=(
    "cites the (7.2) right-Leibniz theorem rule, whose record (prove_right_leibniz_from_r_invariance) "
    "is a narrative chain (two legs collected by hand, non-degeneracy on a generic probe)"
))
def prove_delta_tensorial_second_slot(
    alg: Algebroid,
    U: Expr,
    V: Expr,
    f: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> ProofResult:
    """Thm 9.2 / (9.21) first law: ``Δ(U, f·V) = f·Δ(U,V)`` —
    hence ``H(U, fV) = fH(U,V)`` (right-Leibniz (7.2) cited)."""
    engine = severa_engine(alg, registry)
    diff = Sum(
        delta(alg, U, Product(f, V)),
        Neg(Product(f, delta(alg, U, V))),
    )
    return _zero_theorem(
        f"severa_delta_second_tensorial_{alg.name}",
        "Δ(U, f·V) = f·Δ(U,V) — H(U, fV) = fH(U,V) "
        "((9.21), first law)",
        diff,
        engine,
        registry,
        from_axioms=(
            "(7.2) right-Leibniz (proven, cited as a rule)",
            "φ C∞-linearity (bundle morphism)",
        ),
        notes="arXiv:2210.00548 Theorem 9.2, proof, Eq. (9.21)",
        source=cite("CatalOzerDereliDogan2022", "Theorem 9.2, Eq. (9.21) and proof"),
        label="second-slot tensoriality normalizes to 0",
    )


@prover(unverified=(
    "cites the left-Leibniz theorem rule, whose record (prove_left_leibniz_bourbaki) is a narrative "
    "chain resting on undeclared (6.11) instances"
))
def prove_delta_first_slot_anomaly(
    alg: Algebroid,
    U: Expr,
    V: Expr,
    f: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> ProofResult:
    """Thm 9.2 / (9.21) second law:
    ``Δ(f·U, V) = f·Δ(U,V) + χ(l_{df} F(U,V))`` with
    ``F(U,V) = g(φU, φV)`` — hence
    ``H(fU, V) = fH(U,V) + l_{df}F(U,V)`` (left-Leibniz cited;
    ``𝕃 = χl``)."""
    engine = severa_engine(alg, registry)
    F = BMetric(alg, PhiSec(alg, U), PhiSec(alg, V))
    diff = Sum(
        delta(alg, Product(f, U), V),
        Neg(Product(f, delta(alg, U, V))),
        Neg(ChiSec(alg, BSymbol(f, F))),
    )
    return _zero_theorem(
        f"severa_delta_first_anomaly_{alg.name}",
        "Δ(f·U, V) = f·Δ(U,V) + χ(l_df F(U,V)) — "
        "H(fU,V) = fH(U,V) + l_df F(U,V) ((9.21), second law)",
        diff,
        engine,
        registry,
        from_axioms=(
            "left-Leibniz (proven 7.B.2f.2, cited as a rule)",
            "(8.3) 𝕃 = χ∘l",
            "φ C∞-linearity (bundle morphism)",
        ),
        notes="arXiv:2210.00548 Theorem 9.2, proof, Eq. (9.21)",
        source=cite("CatalOzerDereliDogan2022", "Theorem 9.2, Eq. (9.21) and proof"),
        label="first-slot anomaly normalizes to 0",
    )


@prover()
def prove_delta_lands_in_chi(
    alg: Algebroid,
    U: Expr,
    V: Expr,
    h: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> ProofResult:
    """Thm 9.2: ``ρ(Δ(U,V)) = 0`` — ``im Δ ⊂ im χ``, so
    ``χH = Δ`` well-defines the twist ``H`` (probed on ``h``)."""
    engine = severa_engine(
        alg, registry, leibniz_rules=False
    )
    node = Act(alg.anchor(delta(alg, U, V)), h)
    return _zero_theorem(
        f"severa_delta_in_chi_{alg.name}",
        "ρ(Δ(U,V)) = 0 — im Δ ⊂ im χ, so χH = Δ defines the "
        "twist H (Thm 9.2)",
        node,
        engine,
        registry,
        from_axioms=(
            f"anchor morphism ({alg.name}, declared)",
            "exact splitting ρφ = id",
        ),
        notes="arXiv:2210.00548 Theorem 9.2, proof",
        source=cite("CatalOzerDereliDogan2022", "Theorem 9.2, proof"),
        label="anchor of Δ normalizes to 0",
    )


@prover()
def prove_h_antisymmetric_for_isotropic_phi(
    alg: Algebroid,
    U: Expr,
    V: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
    isotropic_phi: bool = True,
) -> ProofResult:
    """Cor 9.1: ``Δ(U,V) + Δ(V,U) = χ(d F(U,V))`` — for a
    g-ISOTROPIC splitting ``φ`` (``F = 0``, declared) the twist is
    ANTISYMMETRIC: ``H`` is a Z-valued 2-form. Without the
    declaration the symmetric part survives as ``χ(dF)``
    (honest-fail shows it)."""
    engine = severa_engine(
        alg,
        registry,
        leibniz_rules=False,
        isotropic_phi=isotropic_phi,
    )
    F = BMetric(alg, PhiSec(alg, U), PhiSec(alg, V))
    diff = (
        Sum(delta(alg, U, V), delta(alg, V, U))
        if isotropic_phi
        else Sum(
            delta(alg, U, V),
            delta(alg, V, U),
            Neg(ChiSec(alg, BD(F))),
        )
    )
    label = (
        "H(U,V) + H(V,U) = 0 (F = 0 declared)"
        if isotropic_phi
        else "Δ(U,V) + Δ(V,U) = χ(dF(U,V))"
    )
    return _zero_theorem(
        f"severa_h_antisymmetric_{alg.name}",
        (
            "H(U,V) + H(V,U) = 0 — for a g-isotropic φ the "
            "Ševera twist H is a Z-valued 2-form (Cor 9.1)"
            if isotropic_phi
            else "Δ(U,V) + Δ(V,U) = χ(d F(U,V)) (Cor 9.1, "
            "general form)"
        ),
        diff,
        engine,
        registry,
        from_axioms=(
            "(6.11) symmetric part (declared)",
            "(8.3) 𝔻 = χd",
            "Lie antisymmetry",
        )
        + (
            ("declared g-isotropic splitting φ (F = 0)",)
            if isotropic_phi
            else ()
        ),
        notes="arXiv:2210.00548 Corollary 9.1 and its proof",
        source=cite("CatalOzerDereliDogan2022", "Corollary 9.1"),
        label=label,
    )
