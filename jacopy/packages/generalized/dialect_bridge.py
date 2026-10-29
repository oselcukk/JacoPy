"""
The Nambu ↔ Poisson DIALECT BRIDGE: the Poisson
package (``SharpVF``, ``KoszulBracket``, ``PoissonStructure``) and the
Nambu package (``NambuSharpVF``, the ``ℒ_{Πω}η − ι_{Πη}dω`` Koszul
formula, ``NambuPoissonStructure``) describe the SAME order-1
geometry with two node families that the engine never bridged; the
Watamura [C'1] proof therefore re-proved the Koszul Jacobi identity
in the Nambu dialect instead of citing the general Koszul Jacobi theorem.

The bridge is one definitional rule,
:class:`~jacopy.packages.poisson.nambu.NambuToPoissonSharpDefinition`
(``Π(ω) → π♯(ω)`` on the same bivector), plus the alternating
canonicalisation inside Poisson sharp slots. With it:

* :func:`prove_koszul_dialects_agree` — the two Koszul brackets are
  the same 1-form (paired against a probe), declaration-free: the
  Nambu formula and the Poisson ``ℒ_{π♯α}β − ℒ_{π♯β}α − d π(α,β)``
  differ by a Cartan magic formula and the sharp's evaluation;
* :func:`prove_theta_form_jacobi_by_citation` — the FORM component of
  [C'1] for the Watamura double, obtained by bridging the Nambu-
  dialect Jacobiator to the Poisson-dialect one (declaration-free
  step) and then CITING the general Koszul Jacobi theorem
  (:func:`jacopy.packages.poisson.koszul_jacobi.prove_general_koszul_jacobi`,
  declared Poisson condition) — the citation route the [C'1] proof
  could not take before.
"""

from __future__ import annotations

from typing import List, Optional

from jacopy.core.expr import Expr, Integer, Neg, Sum
from jacopy.core.pairing import Pairing
from jacopy.core.registry import PropertyRegistry
from jacopy.proof.chain import ProofChain
from jacopy.proof.expansion import Definition
from jacopy.proof.step import ProofStep

from jacopy.proof.theorems import Theorem
from jacopy.proof.result import Goal, ProofResult, certify, prove as _kernel_prove, prover
from jacopy.proof.legs import leg_failed, reached
from jacopy.packages.generalized._recorded import zero_result


class PoissonSharpSlotAlternatingNormalizeDefinition(Definition):
    """Alternating canonicalisation INSIDE a Poisson sharp's form
    slot, ``π♯(…π(η,ω)…) → −π♯(…π(ω,η)…)`` — the ``SharpVF`` twin of
    :class:`jacopy.packages.generalized.r_twisted.SharpSlotAlternatingNormalizeDefinition`
    (``simplify`` walks children only; an operator atom's slot is
    reached through the engine's slot protocol)."""

    anchor = None  # SharpVF (set in __init__)

    def __init__(
        self, registry: Optional[PropertyRegistry] = None
    ) -> None:
        from jacopy.packages.poisson.core import SharpVF

        self._registry = registry
        self.anchor = SharpVF
        self.name = (
            "alternating canonicalisation inside a Poisson sharp slot"
        )

    def _normalized(self, form: Expr) -> Expr:
        from jacopy.algorithms.normalize_alternating import (
            normalize_alternating,
        )

        return normalize_alternating(form, self._registry)

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr, getattr(self, "_registry", getattr(self, "_r", None)))

    def _matches_shape(self, expr: Expr) -> bool:
        from jacopy.packages.poisson.core import SharpVF

        return (
            isinstance(expr, SharpVF)
            and self._normalized(expr.alpha) != expr.alpha
        )

    def rewrite(self, expr: Expr) -> Expr:
        from jacopy.packages.poisson.core import SharpVF

        norm = self._normalized(expr.alpha)
        if isinstance(norm, Neg):
            return Neg(SharpVF(expr.pi, norm.arg))
        return SharpVF(expr.pi, norm)


def bridge_engine(N, registry: Optional[PropertyRegistry] = None):
    """The Nambu tilde engine (declaration-free) plus the bridge and
    the Poisson package's sharp / Koszul definitions — an engine in
    which Nambu-dialect and Poisson-dialect expressions of the same
    bivector normalise together."""
    from jacopy.packages.drinfeld.tilde_calculus import nambu_tilde_engine
    from jacopy.packages.poisson.core import (
        SharpActionDefinition,
        SharpEvaluationDefinition,
    )
    from jacopy.packages.poisson.koszul_forms import (
        KoszulBracketDefinition,
        SharpVFLinearityDefinition,
    )
    from jacopy.packages.poisson.nambu import (
        NambuToPoissonSharpDefinition,
        poisson_view,
    )

    P = poisson_view(N)
    eng = nambu_tilde_engine(N, registry, declare_fi=False)
    eng.register(NambuToPoissonSharpDefinition(N))
    eng.register(KoszulBracketDefinition(P))
    eng.register(SharpEvaluationDefinition(P))
    eng.register(SharpActionDefinition(P, registry))
    eng.register(SharpVFLinearityDefinition(P, registry))
    eng.register(
        PoissonSharpSlotAlternatingNormalizeDefinition(registry)
    )
    return eng


def _normalize(
    engine, expr: Expr, registry, *, max_steps: int = 60000
) -> Expr:
    """Engine normal form with a LARGE expansion budget — the bridged
    3-form Jacobiator needs a few thousand definitional steps in its
    first pass (size, not a cycle). An adapter over
    :func:`jacopy.proof.normalize.normalize` (12 rounds, this budget); a
    result that is not a fixpoint raises
    :class:`~jacopy.proof.normalize.NormalizationBudgetExceeded`."""
    from jacopy.proof.normalize import normalize

    return normalize(engine, expr, registry, rounds=12, max_steps=max_steps).require("dialect bridge normal form").expr


def _poisson_jacobiator(pi, a: Expr, b: Expr, c: Expr, X: Expr) -> Expr:
    from jacopy.packages.poisson.koszul_forms import KoszulBracket

    def J(x, y, z):
        return Pairing(KoszulBracket(pi, x, KoszulBracket(pi, y, z)), X)

    return Sum(J(a, b, c), J(b, c, a), J(c, a, b))


def _nambu_jacobiator(N, a: Expr, b: Expr, c: Expr, X: Expr) -> Expr:
    from jacopy.packages.poisson.nambu import nambu_koszul_bracket

    def J(x, y, z):
        return Pairing(
            nambu_koszul_bracket(N, x, nambu_koszul_bracket(N, y, z)), X
        )

    return Sum(J(a, b, c), J(b, c, a), J(c, a, b))


@prover()
def prove_koszul_dialects_agree(
    N,
    omega: Expr,
    eta: Expr,
    X: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> ProofResult:
    """``⟨[ω,η]_Π, X⟩ = ⟨[ω,η]_π, X⟩`` — the Nambu-dialect Koszul
    bracket (``ℒ_{Πω}η − ι_{Πη}dω``) and the Poisson-dialect atom
    (``ℒ_{π♯ω}η − ℒ_{π♯η}ω − dπ(ω,η)``) are the same 1-form, for ANY
    bivector (declaration-free; Cartan magic + sharp evaluation)."""
    from jacopy.packages.poisson.koszul_forms import KoszulBracket
    from jacopy.packages.poisson.nambu import nambu_koszul_bracket

    engine = bridge_engine(N, registry)
    diff = Sum(
        Pairing(nambu_koszul_bracket(N, omega, eta), X),
        Neg(Pairing(KoszulBracket(N.pi, omega, eta), X)),
    )
    # Nambu Koszul − Poisson Koszul, paired with X, normalises to 0
    # through the dialect bridge: the RECORDED normalization (the large
    # budget of _normalize)
    return zero_result(diff, engine, registry, rounds=12, max_steps=60000, theorem=dict(
        name="koszul_dialects_agree",
        statement="[ω,η]_Π (Nambu dialect: ℒ_{Πω}η − ι_{Πη}dω) = "
        "[ω,η]_π (Poisson dialect: ℒ_{π♯ω}η − ℒ_{π♯η}ω − dπ(ω,η)) "
        "for any bivector — the two node families denote one bracket",
        from_axioms=(
            "dialect bridge Π(ω) = π♯(ω)",
            "Koszul bracket definitions of both packages",
            "Cartan magic formula (engine rule)",
        ),
        notes="declaration-free",
    ))


@prover()
def prove_theta_form_jacobi_by_citation(
    N,
    omega: Expr,
    eta: Expr,
    zeta: Expr,
    X: Expr,
    f: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
    declare_poisson: bool = True,
) -> ProofResult:
    """The FORM component of [C'1] for the Watamura double
    ``(TM)₀ ⊕ (T*M)_θ`` — the Koszul Jacobi identity on general
    1-forms — by CITATION:

    1. the Nambu-dialect Jacobiator equals the Poisson-dialect one
       (declaration-free, the bridge);
    2. the Poisson-dialect Jacobiator vanishes under the declared
       Poisson condition — the general Koszul Jacobi theorem
       :func:`~jacopy.packages.poisson.koszul_jacobi.prove_general_koszul_jacobi`,
       run and attached as the cited sub-proof.

    ``declare_poisson=False`` fails honestly (the cited theorem does).
    About 45 s (the citation dominates)."""
    from jacopy.packages.poisson.koszul_jacobi import (
        prove_general_koszul_jacobi,
    )
    from jacopy.packages.poisson.nambu import poisson_view

    P = poisson_view(N)
    engine = bridge_engine(N, registry)
    JN = _nambu_jacobiator(N, omega, eta, zeta, X)
    JP = _poisson_jacobiator(N.pi, omega, eta, zeta, X)
    # 1. the bridge: JN = JP by THE proof entry (both dialects
    #    normalised together; declaration-free), the recorded transcript
    from jacopy.proof.result import Goal

    goal = Goal(JN, Integer(0))
    leg = _kernel_prove(JN, JP, engine=engine, registry=registry, max_steps=60000)
    if not reached(leg):
        return leg_failed(goal, "Nambu-to-Poisson bridge", leg)
    cited = prove_general_koszul_jacobi(
        P,
        omega,
        eta,
        zeta,
        X,
        f,
        registry=registry,
        declare_poisson=declare_poisson,
    )
    if not reached(cited):
        # the cited theorem does not close: the builder's verdict on ITS goal
        # (UNVERIFIED included: an unreplayed citation proves nothing here)
        return leg_failed(goal, "cited general Koszul Jacobi", cited)
    # the cited theorem's transcript (THE kernel's CLOSED chain)
    cited_chain = cited.chain
    # 2. the cited Koszul Jacobi theorem: its own steps continue the
    #    transcript from JP (a chain proving JP = 0 or JP − 0 → 0)
    steps: List[ProofStep] = list(leg.chain.steps) + list(cited_chain.steps)
    chain = ProofChain(steps)
    theorem = Theorem(
        name="theta_form_jacobi_by_citation",
        statement="⟨[ω,[η,ζ]_θ]_θ + cyclic, X⟩ = 0 — the form "
        "component of [C'1] for (TM)₀ ⊕ (T*M)_θ, by bridging the "
        "Nambu dialect to the Poisson dialect and citing the general "
        "Koszul Jacobi theorem (5.E.2b)",
        lhs=JN,
        rhs=Integer(0),
        proof=chain,
        generality="generic-function",
        from_axioms=(
            "dialect bridge Π(ω) = π♯(ω)",
            "declared Poisson condition (in the cited theorem)",
            "CITED: prove_general_koszul_jacobi",
        ),
        notes="the citation route the Nambu-dialect [C'1] proof lacked",
    ).with_structural_requires(registry)
    return certify(Goal(JN, Integer(0)), chain, registry=registry, theorem=theorem)
