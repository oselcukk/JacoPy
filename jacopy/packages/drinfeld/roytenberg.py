"""
The general (8-component) Roytenberg bracket —
[TW (5.2); TW = arXiv:2409.11973], concretely instantiated on ``A = TM``,
``Z = Λᵖ T*M``:

    [U+ω, V+η]_E = [U,V]_A + ℒ̃_ω V + 𝒦̃_η U + R(ω,η)
                 ⊕ [ω,η]_Z + ℒ_U η + 𝒦_V ω + H(U,V),

with the tilde calculus induced by a ``(p+1)``-vector Π, the
H-twist ``H(U,V) = ι_V ι_U H`` of a ``(p+2)``-form and the R-twist
``R(ω,η) = [Πω,Πη] − Π[ω,η]_Kos`` (the ``r_twist`` of :mod:`twist` — the
NATURAL nonzero R of a non-integrable Π). Decompositions TW (5.4)/(5.5)
into twisted Dorfman ⊕ twisted tilde-Dorfman are structural.

Mechanical theorems:

* **Twisted linearity TW (5.6)-(5.7)**: the concrete ``H`` is
  C∞-bilinear (interior tensoriality) — both symbols vanish; the
  R-twist is C∞ in the second entry with the TW (7.26) anomaly in
  the first.
* **H-closure TW (5.13)**: THE new Jacobi requirement of the twisted
  case. The defect of TW (5.13) is EXACTLY the ``dH`` evaluation:

      H(U,[V,W]) − H([U,V],W) − H(V,[U,W])
        + ℒ_U H(V,W) − 𝒦_W H(U,V) − ℒ_V H(U,W) = +ι_W ι_V ι_U dH,

  declaration-free (sign as proved by
  :func:`prove_h_closure_measures_dh`; the right side is the code's
  theorem, not printed in TW) — so the condition holds iff ``dH`` dies
  on the triple; in particular ``H = dB`` (the Ševera image) satisfies it
  mechanically (``d² = 0``).
* **TW (5.16)**: the third twisted Jacobi compatibility — for the
  antisymmetric concrete ``H`` the ``g_H`` term vanishes and the
  condition reduces to the proven DD (D.10) (arXiv:2312.06584);
  re-exported here in its
  twisted reading.
"""

from __future__ import annotations

from typing import Optional, Tuple

from jacopy.algebra.derivation import Act
from jacopy.core.trust import same_value as _same_value
from jacopy.bibliography import cite
from jacopy.core.expr import Expr, Integer, Neg, Sum
from jacopy.core.registry import PropertyRegistry
from jacopy.proof.declarations import DeclaredRule
from jacopy.proof.expansion import Definition
from jacopy.central.objects.interior import Interior
from jacopy.central.tangent.exterior import CARTAN_TM, d
from jacopy.central.tangent.lie_bracket import lie_bracket
from jacopy.packages.drinfeld.calculus_conditions import kappa
from jacopy.packages.drinfeld.double import lie_tilde_nambu
from jacopy.packages.drinfeld.tilde_calculus import (
    nambu_tilde_engine,
    kappa_tilde_nambu,
)
from jacopy.packages.drinfeld.twist import h_term, r_twist
from jacopy.packages.poisson.nambu import nambu_koszul_bracket
from jacopy.proof.result import ProofResult, prove as _kernel_prove, prover


def _L(X: Expr, x: Expr) -> Expr:
    return Act(CARTAN_TM.lie(X), x)


def roytenberg_bracket(
    N,
    U: Expr,
    omega: Expr,
    V: Expr,
    eta: Expr,
    *,
    H: Optional[Expr] = None,
    with_tilde: bool = True,
    with_r: bool = True,
) -> Tuple[Expr, Expr]:
    """The concrete 8-component Roytenberg bracket [TW (5.2)] as a
    ``(vector, form)`` pair. ``with_tilde``/``with_r``/``H`` switch
    the tilde side, the R-twist and the H-twist independently — all
    off reproduces the standard Dorfman double."""
    vec_terms = [lie_bracket(U, V)]
    form_terms = [
        _L(U, eta),
        kappa(V, omega),
    ]
    if with_tilde:
        vec_terms.append(lie_tilde_nambu(N, omega, V))
        vec_terms.append(kappa_tilde_nambu(N, eta, U))
        form_terms.insert(
            0, nambu_koszul_bracket(N, omega, eta)
        )
    if with_r:
        vec_terms.append(r_twist(N, omega, eta))
    if H is not None:
        form_terms.append(h_term(H, U, V))
    return Sum(*vec_terms), Sum(*form_terms)


@prover()
def prove_h_bilinearity(
    H: Expr,
    U: Expr,
    V: Expr,
    f: Expr,
    slots,
    *,
    registry: Optional[PropertyRegistry] = None,
    max_steps: int = 30000,
) -> Tuple[ProofResult, ProofResult]:
    """TW (5.6)-(5.7) for the concrete ``H(U,V) = ι_V ι_U H``: the
    H-twist is C∞-linear in BOTH slots (interior tensoriality), so
    both symbol maps vanish — the twisted linearity conditions hold
    with zero anomaly. Returns the two results (second slot, first
    slot; each its own goal), evaluated on the given vector slots."""
    from jacopy.core.expr import Product
    from jacopy.proof.strategies import ExpandAndSimplify
    from jacopy.central.calculus import (
        ActExpansionDefinition,
        InteriorVectorLinearityDefinition,
        MultiEvalArgLinearityDefinition,
    )
    from jacopy.central.tangent.tangent_expansion import tangent_engine
    from jacopy.packages.drinfeld.double import evaluate_on_slots

    def eng():
        e = tangent_engine(registry=registry)
        e.register(InteriorVectorLinearityDefinition(registry))
        e.register(ActExpansionDefinition(registry))
        e.register(MultiEvalArgLinearityDefinition(registry))
        return e

    chains = []
    for lhs, rhs in (
        (
            h_term(H, U, Product(f, V)),
            Product(f, h_term(H, U, V)),
        ),
        (
            h_term(H, Product(f, U), V),
            Product(f, h_term(H, U, V)),
        ),
    ):
        node = evaluate_on_slots(Sum(lhs, Neg(rhs)), slots)
        chains.append(
            _kernel_prove(
                node,
                Integer(0),
                method=ExpandAndSimplify(),
                registry=registry,
                engine=eng(),
                max_steps=max_steps,
            )
        )
    return chains[0], chains[1]


def h_closure_defect(H: Expr, U: Expr, V: Expr, W: Expr) -> Expr:
    """The TW (5.13) defect,

        H(U,[V,W]) − H([U,V],W) − H(V,[U,W])
          + ℒ_U H(V,W) − 𝒦_W H(U,V) − ℒ_V H(U,W)."""
    return Sum(
        h_term(H, U, lie_bracket(V, W)),
        Neg(h_term(H, lie_bracket(U, V), W)),
        Neg(h_term(H, V, lie_bracket(U, W))),
        _L(U, h_term(H, V, W)),
        Neg(kappa(W, h_term(H, U, V))),
        Neg(_L(V, h_term(H, U, W))),
    )


@prover()
def prove_h_closure_measures_dh(
    N,
    H: Expr,
    U: Expr,
    V: Expr,
    W: Expr,
    slots,
    *,
    registry: Optional[PropertyRegistry] = None,
    max_steps: int = 30000,
) -> ProofResult:
    """THE TW (5.13) theorem, declaration-free: the twisted-Jacobi
    H-condition measures exactly the closedness of ``H``,

        defect[TW (5.13)] = ι_W ι_V ι_U dH

    (sign found by the engine via a full ± sweep — the unique closing
    combination), evaluated on the given slots. Corollary (tested
    separately): ``H = dB`` — the Ševera image — satisfies TW (5.13) by
    ``d² = 0``."""
    from jacopy.proof.strategies import ExpandAndSimplify
    from jacopy.packages.drinfeld.double import evaluate_on_slots

    node = evaluate_on_slots(
        Sum(
            h_closure_defect(H, U, V, W),
            Neg(
                Act(
                    Interior(W),
                    Act(Interior(V), Act(Interior(U), d(H))),
                )
            ),
        ),
        slots,
    )
    return _kernel_prove(node, Integer(0), method=ExpandAndSimplify(), registry=registry, engine=nambu_tilde_engine(N, registry, declare_fi=False), max_steps=max_steps)


@prover()
def prove_h_closure_for_exact_h(
    N,
    B: Expr,
    U: Expr,
    V: Expr,
    W: Expr,
    slots,
    *,
    registry: Optional[PropertyRegistry] = None,
    max_steps: int = 30000,
) -> ProofResult:
    """Corollary: for ``H = dB`` the TW (5.13) condition HOLDS
    mechanically (``d² = 0``) — the Ševera-twisted bracket keeps the
    Jacobi requirement. Declaration-free."""
    from jacopy.proof.strategies import ExpandAndSimplify
    from jacopy.packages.drinfeld.double import evaluate_on_slots

    node = evaluate_on_slots(h_closure_defect(d(B), U, V, W), slots)
    return _kernel_prove(node, Integer(0), method=ExpandAndSimplify(), registry=registry, engine=nambu_tilde_engine(N, registry, declare_fi=False), max_steps=max_steps)


@prover()
def prove_h_twisted_jacobi_measures_dh(
    N,
    H: Expr,
    U: Expr,
    omega: Expr,
    V: Expr,
    eta: Expr,
    W: Expr,
    mu: Expr,
    f: Expr,
    slots,
    *,
    registry: Optional[PropertyRegistry] = None,
    max_steps: int = 60000,
) -> ProofResult:
    """THE central theorem — the classical "twisted Courant ⟺ dH = 0"
    mechanically: the form-component Leibniz-Jacobi defect of the
    H-TWISTED Dorfman bracket is exactly the ``dH`` evaluation,

        form( [e₁,[e₂,e₃]]_H − [[e₁,e₂]_H,e₃]_H − [e₂,[e₁,e₃]]_H )
            = ι_W ι_V ι_U dH

    (sign fixed by the engine, consistent with the TW (5.13) sweep),
    declaration-free (generalizes the untwisted Leibniz-Jacobi, which is
    the ``H = 0`` case; the vector components never see ``H``).
    Corollary: ``H = dB`` restores Jacobi (``d² = 0``) — the Ševera
    twist of a Courant structure is again Courant. Evaluated on the
    given slots; VF-Jacobi enters as cited instances (the result's
    ``.lemmas``)."""
    from jacopy.central.tangent.cartan import (
        prove_with_bracket_identities,
    )
    from jacopy.packages.drinfeld.double import evaluate_on_slots
    from jacopy.packages.drinfeld.twist import dorfman_double_h

    def nest(U1, o1, U2, o2, U3, o3):
        iv, if_ = dorfman_double_h(H, U2, o2, U3, o3)
        return dorfman_double_h(H, U1, o1, iv, if_)[1]

    v12, f12 = dorfman_double_h(H, U, omega, V, eta)
    defect = Sum(
        nest(U, omega, V, eta, W, mu),
        Neg(dorfman_double_h(H, v12, f12, W, mu)[1]),
        Neg(nest(V, eta, U, omega, W, mu)),
        Neg(
            Act(
                Interior(W),
                Act(Interior(V), Act(Interior(U), d(H))),
            )
        ),
    )
    node = evaluate_on_slots(defect, slots)
    return prove_with_bracket_identities(
        node,
        Integer(0),
        f,
        registry=registry,
        engine=nambu_tilde_engine(N, registry, declare_fi=False),
        max_steps=max_steps,
    )


@prover()
def prove_fi_collapses_twisted_compat(
    N,
    H: Expr,
    U: Expr,
    eta: Expr,
    mu: Expr,
    slots,
    *,
    registry: Optional[PropertyRegistry] = None,
    max_steps: int = 30000,
) -> ProofResult:
    """The twisted Jacobi compatibility TW (5.14) differs from the
    proven untwisted DD (D.8) (arXiv:2312.06584) by the single term
    ``−H(U, R(η,μ))``.
    Under the declared FI the R-twist dies INSIDE the H-slot
    (the Interior slot protocol carries the node-face declaration
    into ``ι_{R(η,μ)}``), so the twisted family COLLAPSES to the
    untwisted one:

        H(U, R(η,μ)) = 0        (FI declared).

    Evaluated on the given slots."""
    from jacopy.proof.strategies import ExpandAndSimplify

    node = _ev_forms(
        h_term(H, U, r_twist(N, eta, mu)), slots
    )
    return _kernel_prove(node, Integer(0), method=ExpandAndSimplify(), registry=registry, engine=nambu_tilde_engine(N, registry, declare_fi=True), max_steps=max_steps)


def _ev_forms(expr: Expr, slots) -> Expr:
    from jacopy.packages.drinfeld.double import evaluate_on_slots

    return evaluate_on_slots(expr, slots)


def twisted_calculus_obstruction_one(
    N, H: Expr, U: Expr, V: Expr, mu: Expr
) -> Expr:
    """The RHS of the first twisted calculus condition TW (5.9) for the
    concrete data — the obstruction that must vanish for the twisted
    triplet to remain a calculus:

        −H(U, 𝒦̃_μ V) + H(V, 𝒦̃_μ U) + [H(U,V), μ]_Kos.

    (The LHS is the usual C.1 commutator, zero by :mod:`calculus_conditions`.) Generic
    ``(Π, H)`` do NOT satisfy it — pinned by an honest-fail test."""
    return Sum(
        Neg(h_term(H, U, kappa_tilde_nambu(N, mu, V))),
        h_term(H, V, kappa_tilde_nambu(N, mu, U)),
        nambu_koszul_bracket(N, h_term(H, U, V), mu),
    )


# ------------------------------------------------------------------- #
# Proto bialgebroid master equations, bosonic dictionary               #
# ------------------------------------------------------------------- #
#
# The graded master equation {Θ,Θ} = 0 with Θ = μ + γ + φ + ψ splits
# into TW (3.11)-(3.15). Bosonic reading for the concrete data
# (A = TM: μ = Lie/de Rham; γ = Π; φ = H; ψ = 0 — quasi-Lie case).
# TW prints only the graded equations; the readings below are ours.
#
#   TW (3.14) {μ,φ} = 0     ⟺  dH = 0        — measured EXACTLY by
#          the TW (5.13)/Jacobi theorems above (defect = ιιι dH);
#   TW (3.11) ½{μ,μ} + {γ,φ} = 0 lives in bi-degree (1,3) — the
#          A-Jacobiator / A-anchor sector (TW (6.10): P_{ρ_A}(U,V) =
#          ρ_Z H(U,V); TW (6.11)). For A = TM ({μ,μ} = 0) it reads
#          Π H(U,V) = 0 on VECTOR arguments. It is NOT the twisted-
#          Poisson identity.
#   The H-TWISTED fundamental identity
#          [Πω,Πη] = Π[ω,η]_Kos + Π(H(Πω,Πη))  (twisted-Poisson)
#          has as left side the anchor predator of A* = T*M
#          (TW (6.9)); in this dictionary that lives in the bi-degree
#          (3,1)
#          sector {γ,γ} of TW (3.12), where H (= φ) does not appear —
#          so here it is no master-equation component (a role-swapped
#          dictionary, A = T*M, is a different reading, not worked out).
#          Its paper source is TW (7.25) with H: R′ = 0. It is
#          consumed as the opt-in TwistedFIDeclaration below; the
#          master-equation link is name-level only.
#   TW (3.12)/(3.13)/(3.15) need a free trivector ψ (an R-side
#          3-tensor independent of Π) — see the free-ψ block below
#          (our R is DERIVED: r_twist).


def r_twist_h(N, H: Expr, omega: Expr, eta: Expr) -> Expr:
    """The H-corrected R-twist [TW (7.25) with H]:

        R′_H(ω,η) = [Πω,Πη] − Π[ω,η]_Kos − Π( H(Πω, Πη) ).

    Its vanishing is the H-TWISTED fundamental identity (twisted
    Poisson). Not the bosonic TW (3.11): see the dictionary comment
    above — TW (3.11) is the bi-degree (1,3) A-sector."""
    return Sum(
        r_twist(N, omega, eta),
        Neg(
            N.sharp_vf(
                h_term(H, N.sharp_vf(omega), N.sharp_vf(eta))
            )
        ),
    )


class TwistedFIDeclaration(DeclaredRule):
    """DECLARED H-twisted fundamental identity (the twisted-Poisson
    condition ``R′ = 0`` of TW (7.25) with H; it is NOT the bosonic
    TW (3.11) — see the dictionary comment above):

        [Πω, Πη]_Lie → Π[ω,η]_Kos + Π( ι_{Πη} ι_{Πω} H ).

    A declared rule of ONE Nambu structure, its owner: licence
    ``("twisted-fundamental-identity", H)`` — the structure declares the
    identity FOR THIS twist (``N.with_declarations(("twisted-fundamental-identity", H))``);
    built for any other structure or twist it raises
    :class:`~jacopy.errors.MissingDeclarationError` (J-001, T2b L1-7: it
    used to fire, unowned, as a legacy hypothesis). Reduces to
    :class:`NambuMorphismDeclaration` at H = 0."""

    licence = "twisted-fundamental-identity"
    source = cite(
        "CatalOzerDoganYetismisoglu2025",
        "Eq. (7.25)",
        note="R′ = 0 with the H(Πω, Πη) term: the twisted-Poisson FI",
    )

    anchor = None  # set in __init__ (LieBracketVF)

    def __init__(self, structure, H: Expr, registry=None) -> None:
        from jacopy.algebra.lie_bracket_vf import LieBracketVF
        from jacopy.packages.poisson.nambu import NambuSharpVF

        from jacopy.central.objects.kind import kind_of
        from jacopy.errors import JacoPyValueError

        # THE typing's registry (K-SAG F25G2 kural-b K-2: the constructor typed
        # H registry-free, so a registry-only H passed it untyped)
        self._registry = registry
        k = kind_of(H, registry)
        # ι_{Πη} ι_{Πω} H must be a p-form for Π: H is a (p+2)-form; a KNOWN
        # other kind or degree is refused (T2b L1-7)
        if k.known and (k.kind != "form" or (k.concrete_degree is not None and k.concrete_degree != structure.p + 2)):
            raise JacoPyValueError(f"the twist H must be a {structure.p + 2}-form for a p = {structure.p} structure; got {H!r} ({k.kind})")
        self._N = structure
        self.owner = structure
        self._H = H
        self._VF = LieBracketVF
        self._Sharp = NambuSharpVF
        self.anchor = LieBracketVF
        self.name = (
            f"declared H-twisted FI ({structure.name}, H = {H._repr_inner()}): "
            "[Πω,Πη] = Π[ω,η]_Kos + Π H(Πω,Πη)"
        )

    def licence_args(self):
        return (self._H,)

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr, self._registry)

    def _matches_shape(self, expr: Expr) -> bool:
        if not isinstance(expr, self._VF):
            return False
        X, Y = expr.X, expr.Y
        return (
            isinstance(X, self._Sharp)
            and isinstance(Y, self._Sharp)
            and _same_value(X.pi, self._N.pi)
            and _same_value(Y.pi, self._N.pi)
            and self._twist_is_typed()
        )

    def _twist_is_typed(self) -> bool:
        """Positive typing (K-SAG F25G T2b K-2): H is SHOWN, in the proof's
        registry, to be a (p+2)-form — a registry-only function, a
        symbolic-degree form or an undeclared symbol passed the constructor's
        registry-free check (only a KNOWN wrong H is refused there)."""
        from jacopy.central.objects.kind import kind_of  # noqa: WPS433
        from jacopy.packages._registry import rule_registry  # noqa: WPS433

        k = kind_of(self._H, rule_registry(self))
        return k.kind == "form" and k.concrete_degree == self._N.p + 2

    def rewrite(self, expr: Expr) -> Expr:
        om, et = expr.X.omega, expr.Y.omega
        return Sum(
            self._N.sharp_vf(
                nambu_koszul_bracket(self._N, om, et)
            ),
            self._N.sharp_vf(
                h_term(
                    self._H,
                    self._N.sharp_vf(om),
                    self._N.sharp_vf(et),
                )
            ),
        )


@prover()
def prove_twisted_fi_kills_r_twist_h(
    N,
    H: Expr,
    omega: Expr,
    eta: Expr,
    h: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
    max_steps: int = 30000,
) -> ProofResult:
    """Consistency of the declared twisted-Poisson FI (TW (7.25) with
    H; formerly labelled "bosonic (3.11)" — wrong sector, see the
    dictionary comment above): under the declared H-twisted FI the
    corrected R-twist ``R′_H`` vanishes — acting on the probe ``h``.
    (At H = 0 this is the statement "FI kills the R-twist".)"""
    from jacopy.proof.strategies import ExpandAndSimplify

    from jacopy.packages.drinfeld.tilde_calculus import (
        FISharpPairingSwapDefinition,
    )

    eng = nambu_tilde_engine(N, registry, declare_fi=False)
    eng.register(TwistedFIDeclaration(N, H, registry))
    # The pairing-swap consequence holds under the TWISTED FI too:
    # the H-parts are antisymmetric and cancel in the symmetric
    # combination, leaving Π(d g_Z) = 0 unchanged.
    eng.register(FISharpPairingSwapDefinition(N))
    node = Act(r_twist_h(N, H, omega, eta), h)
    return _kernel_prove(node, Integer(0), method=ExpandAndSimplify(), registry=registry, engine=eng, max_steps=max_steps)


@prover()
def prove_r_twist_h_correction_bilinear(
    N,
    H: Expr,
    omega: Expr,
    eta: Expr,
    f: Expr,
    h: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
    max_steps: int = 30000,
) -> Tuple[ProofResult, ProofResult]:
    """The H-correction ``Π H(Πω, Πη)`` of ``R′_H`` is C∞-BILINEAR
    (sharp + interior tensoriality) — hence the first-entry
    linearity anomaly of ``R′_H`` is exactly the H-INDEPENDENT
    TW (7.26) anomaly ``−Π(df ∧ g_Z)`` (``g_Z = ι_{Πω}η + ι_{Πη}ω``,
    the code's normalisation = ½ of DD (6.17)). Returns the two results (first
    slot, second slot; each its own goal); probe ``h``."""
    from jacopy.core.expr import Product
    from jacopy.proof.strategies import ExpandAndSimplify

    def corr(a, b):
        return N.sharp_vf(
            h_term(H, N.sharp_vf(a), N.sharp_vf(b))
        )

    chains = []
    for lhs, rhs in (
        (
            corr(Product(f, omega), eta),
            Product(f, corr(omega, eta)),
        ),
        (
            corr(omega, Product(f, eta)),
            Product(f, corr(omega, eta)),
        ),
    ):
        node = Act(Sum(lhs, Neg(rhs)), h)
        chains.append(
            _kernel_prove(
                node,
                Integer(0),
                method=ExpandAndSimplify(),
                registry=registry,
                engine=nambu_tilde_engine(
                    N, registry, declare_fi=False
                ),
                max_steps=max_steps,
            )
        )
    return chains[0], chains[1]


def jacobiator_a_obstruction(
    N, H: Expr, U: Expr, V: Expr, W: Expr
) -> Expr:
    """The RHS of the twisted Jacobiator requirement TW (5.12) for the
    concrete data (the A-bracket is Lie, so its Jacobiator vanishes
    and the requirement forces this combination to vanish):

        −𝒦̃_{H(V,W)} U + ℒ̃_{H(U,V)} W + 𝒦̃_{H(U,W)} V.

    Generic ``(Π, H)`` do NOT satisfy it (honest-fail pinned) —
    mixing the H-twist into the tilde slots is a genuine
    constraint."""
    return Sum(
        Neg(kappa_tilde_nambu(N, h_term(H, V, W), U)),
        lie_tilde_nambu(N, h_term(H, U, V), W),
        kappa_tilde_nambu(N, h_term(H, U, W), V),
    )


# ------------------------------------------------------------------- #
# Free-ψ master equations TW (3.12)/(3.15)                                #
# ------------------------------------------------------------------- #
#
# The proto-bialgebroid superfield Θ = μ + γ + φ + ψ needed a FREE
# trivector ψ (independent of Π) for the TW (3.12)/(3.15) components —
# deferred by definition policy until a consumer arrived. The
# consumer is here: ψ is hosted as an independent ``(2+1)``-vector
# (a second :func:`nambu_structure` at p = 2), and its R-twist on
# the p = 1 double is
#
#     R_ψ(ω, η) := ψ(ω, η, ·) = ψ♯(ω ∧ η),
#
# buildable from the existing sharp + Wedge machinery. Bosonic
# readings: TW (3.12) ``½{γ,γ} + {μ,ψ} = 0`` carries the QUASI-POISSON
# face ``[π♯ω, π♯η] = π♯[ω,η]_π + R_ψ(ω,η)`` (the ψ-twisted FI,
# opt-in declaration below); TW (3.15) ``{γ,ψ} = 0`` is the [π,ψ]_SN
# compatibility (structural node; its full eval theory stays with
# the SN layer).


def r_twist_psi(psi_host, omega: Expr, eta: Expr) -> Expr:
    """``R_ψ(ω,η) = ψ♯(ω ∧ η)`` — the free-trivector R-twist on
    1-forms; ``psi_host`` is a p = 2 :func:`nambu_structure` whose
    ``pi`` is the independent ψ."""
    from jacopy.core.wedge import Wedge

    return psi_host.sharp_vf(Wedge(omega, eta))


class PsiTwistedFIDeclaration(DeclaredRule):
    """DECLARED ψ-twisted fundamental identity (the bosonic TW (3.12)
    quasi-Poisson face):

        [π♯ω, π♯η]_Lie → π♯[ω,η]_π + ψ♯(ω ∧ η).

    A declared rule of ONE Poisson structure ``P``, its owner: licence
    ``("psi-twisted-fundamental-identity", ψ)`` with ``ψ`` the trivector of
    the host (``P.with_declarations(("psi-twisted-fundamental-identity", psi_host.pi))``);
    built for any other structure or ψ it raises
    :class:`~jacopy.errors.MissingDeclarationError` (J-001, T2b L1-7: it
    used to fire, unowned, as a legacy hypothesis). At ψ = 0 it is the
    plain FI."""

    licence = "psi-twisted-fundamental-identity"

    anchor = None  # set in __init__

    def __init__(self, P, psi_host, registry=None) -> None:
        from jacopy.algebra.lie_bracket_vf import LieBracketVF
        from jacopy.packages.poisson.core import SharpVF

        self._registry = registry  # THE typing's registry (positive site typing)

        from jacopy.errors import JacoPyValueError

        if getattr(psi_host, "p", None) != 2:
            # ψ♯(ω∧η) is a vector field only for a p = 2 host (T2b L1-7)
            raise JacoPyValueError("the ψ host must be a p = 2 Nambu structure (ψ♯ of a 2-form is a vector field)")
        self._P = P
        self.owner = P
        self._psi = psi_host
        self._VF = LieBracketVF
        self._Sharp = SharpVF
        self.anchor = LieBracketVF
        self.name = (
            f"declared ψ-twisted FI ({P.name}, ψ = {psi_host.name}): "
            "[π♯ω,π♯η] = π♯[ω,η]_π + ψ♯(ω∧η)"
        )

    def licence_args(self):
        return (self._psi.pi,)

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr, self._registry)

    def _matches_shape(self, expr: Expr) -> bool:
        if not isinstance(expr, self._VF):
            return False
        X, Y = expr.X, expr.Y
        from jacopy.central.objects.kind import is_one_form
        from jacopy.packages._registry import rule_registry

        reg = rule_registry(self)
        return (
            isinstance(X, self._Sharp)
            and isinstance(Y, self._Sharp)
            and _same_value(X.pi, self._P.pi)
            and _same_value(Y.pi, self._P.pi)
            # the Koszul bracket of the rewrite is on 1-FORMS: any other
            # argument raised out of the rewrite (T2b L1-6)
            and is_one_form(X.alpha, reg)
            and is_one_form(Y.alpha, reg)
        )

    def rewrite(self, expr: Expr) -> Expr:
        from jacopy.packages.poisson.koszul_forms import koszul_bracket
        from jacopy.packages.poisson.core import SharpVF

        om, et = expr.X.alpha, expr.Y.alpha
        return Sum(
            SharpVF(self._P.pi, koszul_bracket(self._P, om, et)),
            r_twist_psi(self._psi, om, et),
        )


@prover()
def prove_r_twist_psi_properties(
    psi_host,
    omega: Expr,
    eta: Expr,
    f: Expr,
    h: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
    max_steps: int = 20000,
) -> Tuple[ProofResult, ProofResult, ProofResult]:
    """R_ψ is ANTISYMMETRIC and C∞-BILINEAR — mechanical (Wedge
    alternation + sharp tensoriality). Returns the three results
    (antisymmetry, first slot, second slot; each its own goal); probe ``h``."""
    from jacopy.core.expr import Product
    from jacopy.proof.strategies import ExpandAndSimplify
    from jacopy.packages.drinfeld.tilde_calculus import (
        nambu_tilde_engine,
    )

    eng = nambu_tilde_engine(psi_host, registry, declare_fi=False)
    chains = []
    for node in (
        Act(Sum(r_twist_psi(psi_host, omega, eta),
                r_twist_psi(psi_host, eta, omega)), h),
        Act(Sum(
            r_twist_psi(psi_host, Product(f, omega), eta),
            Neg(Product(f, r_twist_psi(psi_host, omega, eta))),
        ), h),
        Act(Sum(
            r_twist_psi(psi_host, omega, Product(f, eta)),
            Neg(Product(f, r_twist_psi(psi_host, omega, eta))),
        ), h),
    ):
        chains.append(_kernel_prove(
            node, Integer(0), method=ExpandAndSimplify(), registry=registry,
            engine=eng, max_steps=max_steps,
        ))
    return chains[0], chains[1], chains[2]


@prover()
def prove_psi_twisted_fi_consistency(
    P,
    psi_host,
    omega: Expr,
    eta: Expr,
    h: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
    max_steps: int = 30000,
) -> ProofResult:
    """Consistency of the bosonic TW (3.12): under the declared
    ψ-twisted FI, ``r_twist(ω,η) − R_ψ(ω,η) → 0`` (the Poisson
    anchor defect IS the free R-twist). Probe ``h``."""
    from jacopy.proof.strategies import ExpandAndSimplify
    from jacopy.central.tangent.lie_bracket import lie_bracket
    from jacopy.packages.poisson.core import SharpVF
    from jacopy.packages.poisson.koszul_forms import koszul_bracket
    from jacopy.packages.poisson.showcase import showcase_engine
    from jacopy.central.calculus import (
        ActExpansionDefinition,
        MultiEvalArgLinearityDefinition,
    )

    eng = showcase_engine(
        P, registry=registry, declare_poisson=False
    )
    eng.register(PsiTwistedFIDeclaration(P, psi_host, registry))
    eng.register(ActExpansionDefinition(registry))
    eng.register(MultiEvalArgLinearityDefinition(registry))
    eng.register(SharpSlotWedgeNormalizeDefinition(registry))
    from jacopy.packages.poisson.nambu import (
        NambuSharpLinearityDefinition,
    )

    eng.register(NambuSharpLinearityDefinition(psi_host, registry))
    node = Act(Sum(
        lie_bracket(
            SharpVF(P.pi, omega), SharpVF(P.pi, eta)
        ),
        Neg(SharpVF(P.pi, koszul_bracket(P, omega, eta))),
        Neg(r_twist_psi(psi_host, omega, eta)),
    ), h)
    return _kernel_prove(node, Integer(0), method=ExpandAndSimplify(), registry=registry, engine=eng, max_steps=max_steps)


def sn_compat_node(P, psi_host) -> Expr:
    """The TW (3.15) ``{γ,ψ}`` compatibility carrier: the
    Schouten-Nijenhuis bracket ``[π, ψ]_SN`` (a 4-vector) —
    structural; declaring it zero is the quasi-Lie bialgebroid's
    last condition (its eval theory lives with the SN layer)."""
    from jacopy.central.tangent.schouten import sn_bracket

    return sn_bracket(P.pi, psi_host.pi)


class SharpSlotWedgeNormalizeDefinition(Definition):
    """Slot-reachable wedge canonicalization for a sharp's form
    slot (delegates to the ``normalize_alternating`` pass — single
    source of truth): ``ψ♯(η ∧ ω) → −ψ♯(ω ∧ η)`` etc., so
    alternation cancellations happen INSIDE sharp slots too."""

    name = "sharp-slot wedge normalization (alternating sort)"
    anchor = None  # any sharp-like atom with a rewritable slot

    def __init__(self, registry=None) -> None:
        self._registry = registry

    def _pieces(self, expr: Expr):
        from jacopy.core.wedge import Wedge
        from jacopy.packages.poisson.nambu import NambuSharpVF

        if not isinstance(expr, NambuSharpVF):
            return None
        slot = expr.omega
        if not isinstance(slot, Wedge):
            return None
        from jacopy.algorithms.normalize_alternating import (
            _normalize_wedge,
        )

        norm = _normalize_wedge(slot, self._registry)
        if norm == slot:
            return None
        return norm

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr, getattr(self, "_registry", getattr(self, "_r", None)))

    def _matches_shape(self, expr: Expr) -> bool:
        return self._pieces(expr) is not None

    def rewrite(self, expr: Expr) -> Expr:
        from jacopy.core.expr import Product as _Pr

        norm = self._pieces(expr)
        if norm == Integer(0):
            return Integer(0)
        sign = False
        core = norm
        if isinstance(core, Neg):
            sign = True
            core = core.arg
        scal = []
        if isinstance(core, _Pr):
            scal = list(core.children[:-1])
            core = core.children[-1]
        out = expr.with_slots(core)
        if scal:
            out = _Pr(*scal, out)
        return Neg(out) if sign else out
