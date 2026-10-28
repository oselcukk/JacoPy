"""
Twist automorphisms and the brackets they induce —
[TW §7; TW = arXiv:2409.11973]: a bundle automorphism
``Ψ ∈ Aut(A ⊕ Z)`` turns an initial bracket into

    [u, v]_Ψ := Ψ⁻¹ [Ψu, Ψv]                                  TW (7.3)

and the twisted bracket's components read off a whole twisted
calculus family TW (7.25). Two of the three special shapes TW (7.11)
are described here (the frame-change ``Ψ_m`` is
further below):

* **Π-transform** ``Ψ_Π = [[1, Π], [0, 1]]`` with ``Π`` a
  ``(p+1)``-vector acting as ``Λᵖ T*M → TM``. THE structural
  theorem: twisting the STANDARD Dorfman bracket by ``Ψ_Π``
  reproduces the Nambu-Poisson tilde calculus —

      form([e₁,e₂]_Ψ) = form of the Nambu double
                        (the higher Koszul bracket is BORN from the
                        twist),
      vec([e₁,e₂]_Ψ)  = vec of the Nambu double + R′(ω, η),

  with the R-twist obstruction ``R′(ω,η) = [Πω,Πη] − Π[ω,η]_Kos``
  — all DECLARATION-FREE (any ``(p+1)``-vector; the twist does not
  know Π is Nambu-Poisson). ``R′ = 0`` is exactly the
  fundamental-identity declaration, consumed separately.

* **B-transform** ``Ψ_B = [[1, 0], [B, 1]]`` with ``B`` a
  ``(p+1)``-form acting as ``TM → Λᵖ T*M``, ``BU = ι_U B``. The
  Ševera remnant (the H′ formula TW (7.19); the remark on the Ševera
  classification follows TW (7.20)): the twisted Dorfman differs
  from the original by an H-twist with ``H = dB`` —

      vec([e₁,e₂]_Ψ)  = vec of the Dorfman double (unchanged),
      form([e₁,e₂]_Ψ) = form of the Dorfman double + ι_V ι_U dB.

Twisted calculus elements (TW (7.25), H = 0 initial bracket) are proved
against the tilde calculus componentwise; the mediating fact is
the Cartan magic formula (``𝒦_V = −ι_V d``), applied by the engine.
"""

from __future__ import annotations

from typing import Optional, Tuple

from jacopy.algebra.derivation import Act
from jacopy.core.expr import Expr, Integer, Neg, Sum
from jacopy.core.pairing import Pairing
from jacopy.core.registry import PropertyRegistry
from jacopy.proof.expansion import Definition
from jacopy.proof.chain import ProofChain
from jacopy.central.objects.interior import Interior
from jacopy.central.tangent.exterior import CARTAN_TM, d
from jacopy.packages.drinfeld.double import (
    evaluate_on_slots,
    _iota,
    _L,
    dorfman_double,
    lie_tilde_nambu,
    nambu_double,
)

# Structure-free rules, moved to the central layer; re-exported here
# so every existing import path keeps the SAME class objects.
from jacopy.central.calculus.slot_rules import (  # noqa: F401  (re-export)
    FormProductToWedgeDefinition,
    PairingArgSplitDefinition,
    WedgeSumScalarDefinition,
)
from jacopy.central.tangent.cartan_rules import (  # noqa: F401  (re-export)
    MagicFormulaDefinition,
)
from jacopy.proof.result import ProofResult, prove as _kernel_prove, prover


# ------------------------------------------------------------------- #
# Twist maps on component pairs                                        #
# ------------------------------------------------------------------- #


def pi_twist(N, vec: Expr, form: Expr) -> Tuple[Expr, Expr]:
    """``Ψ_Π (vec ⊕ form) = (vec + Π form) ⊕ form`` [TW (7.11)]."""
    return Sum(vec, N.sharp_vf(form)), form


def pi_twist_inverse(N, vec: Expr, form: Expr) -> Tuple[Expr, Expr]:
    """``Ψ_Π⁻¹ (vec ⊕ form) = (vec − Π form) ⊕ form`` [TW (7.12)]."""
    return Sum(vec, Neg(N.sharp_vf(form))), form


def b_twist(B: Expr, vec: Expr, form: Expr) -> Tuple[Expr, Expr]:
    """``Ψ_B (vec ⊕ form) = vec ⊕ (ι_vec B + form)`` [TW (7.11)] —
    ``B`` is a ``(p+1)``-form acting as ``TM → Λᵖ`` by interior
    product."""
    return vec, Sum(Act(Interior(vec), B), form)


def b_twist_inverse(B: Expr, vec: Expr, form: Expr) -> Tuple[Expr, Expr]:
    """``Ψ_B⁻¹ (vec ⊕ form) = vec ⊕ (form − ι_vec B)``."""
    return vec, Sum(form, Neg(Act(Interior(vec), B)))


def twisted_dorfman(
    apply_twist, invert_twist, U: Expr, omega: Expr, V: Expr, eta: Expr
) -> Tuple[Expr, Expr]:
    """``[e₁, e₂]_Ψ = Ψ⁻¹ [Ψ e₁, Ψ e₂]_Dorfman`` [TW (7.3)] on
    component pairs; ``apply_twist(vec, form)`` and
    ``invert_twist(vec, form)`` return component pairs."""
    u1, o1 = apply_twist(U, omega)
    v1, e1 = apply_twist(V, eta)
    return invert_twist(*dorfman_double(u1, o1, v1, e1))


def r_twist(N, omega: Expr, eta: Expr) -> Expr:
    """``R′(ω, η) = [Πω, Πη]_Lie − Π[ω,η]_Kos`` [TW (7.25) with the
    Dorfman initial bracket] — the anchor defect of the twisted
    Z-bracket; vanishes exactly under the fundamental identity."""
    from jacopy.central.tangent.lie_bracket import lie_bracket
    from jacopy.packages.poisson.nambu import nambu_koszul_bracket

    return Sum(
        lie_bracket(N.sharp_vf(omega), N.sharp_vf(eta)),
        Neg(N.sharp_vf(nambu_koszul_bracket(N, omega, eta))),
    )




# ------------------------------------------------------------------- #
# Scoped engine rules (registered by _twist_engine only)               #
# ------------------------------------------------------------------- #


def _twist_engine(N, registry):
    """Double engine + operator slot additivity (the twist puts
    composite directions like ``U + Πω`` inside Lie subscripts that
    sit in other operators' slots)."""
    from jacopy.central.calculus import (
        OperatorSlotAdditivityDefinition,
    )
    from jacopy.packages.drinfeld.double import _nambu_double_engine

    eng = _nambu_double_engine(N, registry)
    eng.register(OperatorSlotAdditivityDefinition(registry))
    eng.register(MagicFormulaDefinition(registry))
    eng.register(PairingArgSplitDefinition(registry))
    eng.register(FormProductToWedgeDefinition(registry))
    eng.register(WedgeSumScalarDefinition(registry))
    return eng


#: Public name of :func:`_twist_engine` — the twist engine of a Nambu structure
#: (used across packages and by the
#: example notebooks). Same function object; the private name stays.
twist_engine = _twist_engine


# ------------------------------------------------------------------- #
# Π-transform theorems                                                 #
# ------------------------------------------------------------------- #


@prover()
def prove_pi_twist_form_is_nambu(
    N,
    U: Expr,
    omega: Expr,
    V: Expr,
    eta: Expr,
    slots,
    *,
    registry: Optional[PropertyRegistry] = None,
    max_steps: int = 30000,
) -> ProofResult:
    """Form component of the Ψ_Π-twisted Dorfman bracket equals the
    form component of the Nambu double — the higher Koszul bracket
    emerges mechanically from the twist. Declaration-free."""
    from jacopy.proof.strategies import ExpandAndSimplify

    _, tw_form = twisted_dorfman(
        lambda v, f: pi_twist(N, v, f),
        lambda v, f: pi_twist_inverse(N, v, f),
        U, omega, V, eta,
    )
    _, nb_form = nambu_double(N, U, omega, V, eta)
    node = evaluate_on_slots(Sum(tw_form, Neg(nb_form)), slots)
    return _kernel_prove(node, Integer(0), method=ExpandAndSimplify(), registry=registry, engine=_twist_engine(N, registry), max_steps=max_steps)


@prover()
def prove_pi_twist_vec_is_nambu_plus_r(
    N,
    U: Expr,
    omega: Expr,
    V: Expr,
    eta: Expr,
    h: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
    max_steps: int = 30000,
) -> ProofResult:
    """Vector component of the Ψ_Π-twisted Dorfman bracket equals
    the Nambu double's vector component PLUS the R-twist
    ``R′(ω,η) = [Πω,Πη] − Π[ω,η]_Kos`` [the TW (7.25) obstruction] —
    declaration-free for ANY ``(p+1)``-vector. Under the fundamental
    identity ``R′ = 0`` and the twist reproduces the tilde calculus
    exactly. Acting on the probe function ``h``."""
    from jacopy.proof.strategies import ExpandAndSimplify

    tw_vec, _ = twisted_dorfman(
        lambda v, f: pi_twist(N, v, f),
        lambda v, f: pi_twist_inverse(N, v, f),
        U, omega, V, eta,
    )
    nb_vec, _ = nambu_double(N, U, omega, V, eta)
    node = Act(
        Sum(tw_vec, Neg(nb_vec), Neg(r_twist(N, omega, eta))), h
    )
    return _kernel_prove(node, Integer(0), method=ExpandAndSimplify(), registry=registry, engine=_twist_engine(N, registry), max_steps=max_steps)


@prover()
def prove_twisted_lie_tilde(
    N,
    omega: Expr,
    V: Expr,
    h: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
    max_steps: int = 30000,
) -> ProofResult:
    """``ℒ̃′_ω V = [Πω, V] − Π(𝒦_V ω)`` [TW (7.25)] equals the
    tilde Lie derivative ``ℒ̃_ω V = [Πω, V] + Π(ι_V dω)`` — the
    mediating fact is the magic formula ``𝒦_V = −ι_V d``. Acting on
    ``h``; declaration-free."""
    from jacopy.proof.strategies import ExpandAndSimplify
    from jacopy.packages.drinfeld.calculus_conditions import kappa

    lhs = Sum(
        _twisted_lie_bracket_part(N, omega, V),
        Neg(N.sharp_vf(kappa(V, omega))),
    )
    node = Act(Sum(lhs, Neg(lie_tilde_nambu(N, omega, V))), h)
    return _kernel_prove(node, Integer(0), method=ExpandAndSimplify(), registry=registry, engine=_twist_engine(N, registry), max_steps=max_steps)


def _twisted_lie_bracket_part(N, omega: Expr, V: Expr) -> Expr:
    from jacopy.central.tangent.lie_bracket import lie_bracket

    return lie_bracket(N.sharp_vf(omega), V)


@prover()
def prove_twisted_kappa_tilde(
    N,
    eta: Expr,
    U: Expr,
    h: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
    max_steps: int = 30000,
) -> ProofResult:
    """``𝒦̃′_η U = [U, Πη] − Π(ℒ_U η)`` [TW (7.25)] equals the
    combination ``−ℒ̃_η U + d̃(ι_U η)`` with ``d̃ = −Πd`` (again via
    the magic formula). Acting on ``h``; declaration-free."""
    from jacopy.proof.strategies import ExpandAndSimplify
    from jacopy.central.tangent.lie_bracket import lie_bracket

    lhs = Sum(
        lie_bracket(U, N.sharp_vf(eta)),
        Neg(N.sharp_vf(_L(U, eta))),
    )
    rhs = Sum(
        Neg(lie_tilde_nambu(N, eta, U)),
        Neg(N.sharp_vf(d(_iota(U, eta)))),
    )
    node = Act(Sum(lhs, Neg(rhs)), h)
    return _kernel_prove(node, Integer(0), method=ExpandAndSimplify(), registry=registry, engine=_twist_engine(N, registry), max_steps=max_steps)


@prover()
def prove_twisted_z_bracket_is_koszul(
    N,
    omega: Expr,
    eta: Expr,
    slots,
    *,
    registry: Optional[PropertyRegistry] = None,
    max_steps: int = 30000,
) -> ProofResult:
    """``[ω,η]′_Z = ℒ_{Πω} η + 𝒦_{Πη} ω`` [TW (7.25)] equals the
    higher Koszul bracket ``ℒ_{Πω} η − ι_{Πη} dω`` (magic formula).
    Evaluated on the given slots; declaration-free."""
    from jacopy.proof.strategies import ExpandAndSimplify
    from jacopy.packages.drinfeld.calculus_conditions import kappa
    from jacopy.packages.poisson.nambu import nambu_koszul_bracket

    lhs = Sum(
        _L(N.sharp_vf(omega), eta),
        kappa(N.sharp_vf(eta), omega),
    )
    node = evaluate_on_slots(
        Sum(lhs, Neg(nambu_koszul_bracket(N, omega, eta))), slots
    )
    return _kernel_prove(node, Integer(0), method=ExpandAndSimplify(), registry=registry, engine=_twist_engine(N, registry), max_steps=max_steps)


# ------------------------------------------------------------------- #
# B-transform theorems (Ševera remnant)                                #
# ------------------------------------------------------------------- #


@prover()
def prove_b_twist_vec_unchanged(
    B: Expr,
    U: Expr,
    omega: Expr,
    V: Expr,
    eta: Expr,
    h: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
    max_steps: int = 30000,
) -> ProofResult:
    """Vector component of the Ψ_B-twisted Dorfman bracket is the
    untouched ``[U,V]_Lie`` [TW (7.18) with zero tilde side]. Acting
    on ``h``; declaration-free."""
    from jacopy.proof.strategies import ExpandAndSimplify
    from jacopy.central.tangent.tangent_expansion import tangent_engine

    tw_vec, _ = twisted_dorfman(
        lambda v, f: b_twist(B, v, f),
        lambda v, f: b_twist_inverse(B, v, f),
        U, omega, V, eta,
    )
    base_vec, _ = dorfman_double(U, omega, V, eta)
    node = Act(Sum(tw_vec, Neg(base_vec)), h)
    return _kernel_prove(node, Integer(0), method=ExpandAndSimplify(), registry=registry, engine=tangent_engine(registry=registry), max_steps=max_steps)


@prover()
def prove_b_twist_severa(
    B: Expr,
    U: Expr,
    omega: Expr,
    V: Expr,
    eta: Expr,
    slots,
    *,
    registry: Optional[PropertyRegistry] = None,
    max_steps: int = 30000,
) -> ProofResult:
    """The Ševera remnant [TW (7.19), the H′ formula; TW (7.20) is the
    change of the tilde calculus]: the Ψ_B-twisted Dorfman
    bracket differs from the original by the H-twist ``H = dB``,

        form([e₁,e₂]_Ψ) − form([e₁,e₂]) = ι_V ι_U dB,

    evaluated on the given slots. Declaration-free (any ``(p+1)``-form
    ``B``); when ``dB = 0`` the Dorfman bracket is preserved."""
    from jacopy.proof.strategies import ExpandAndSimplify
    from jacopy.central.calculus import (
        ActExpansionDefinition,
        HeadFormProductLiftDefinition,
        InteriorVectorLinearityDefinition,
        OperatorSlotAdditivityDefinition,
    )
    from jacopy.central.tangent.tangent_expansion import tangent_engine
    from jacopy.central.tangent.lie_bracket import (
        LieBracketLeibnizDefinition,
    )
    from jacopy.central.calculus import (
        MultiEvalArgLinearityDefinition,
    )

    _, tw_form = twisted_dorfman(
        lambda v, f: b_twist(B, v, f),
        lambda v, f: b_twist_inverse(B, v, f),
        U, omega, V, eta,
    )
    _, base_form = dorfman_double(U, omega, V, eta)
    h_term = Act(Interior(V), Act(Interior(U), d(B)))
    node = evaluate_on_slots(
        Sum(tw_form, Neg(base_form), Neg(h_term)), slots
    )
    eng = tangent_engine(registry=registry)
    eng.register(LieBracketLeibnizDefinition(registry))
    eng.register(MultiEvalArgLinearityDefinition(registry))
    eng.register(InteriorVectorLinearityDefinition(registry))
    eng.register(ActExpansionDefinition(registry))
    eng.register(HeadFormProductLiftDefinition(registry))
    eng.register(OperatorSlotAdditivityDefinition(registry))
    return _kernel_prove(node, Integer(0), method=ExpandAndSimplify(), registry=registry, engine=eng, max_steps=max_steps)


# ------------------------------------------------------------------- #
# R′-linearity obstruction TW (7.26)                                   #
# ------------------------------------------------------------------- #


@prover()
def prove_r_twist_second_entry_linear(
    N,
    omega: Expr,
    eta: Expr,
    f: Expr,
    h: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
    max_steps: int = 30000,
) -> ProofResult:
    """``R′(ω, f·η) = f·R′(ω, η)`` — the R-twist IS C∞-linear in its
    SECOND entry [TW (7.26) context]. Acting on the probe ``h``;
    declaration-free."""
    from jacopy.core.expr import Product
    from jacopy.proof.strategies import ExpandAndSimplify

    node = Act(
        Sum(
            r_twist(N, omega, Product(f, eta)),
            Neg(Product(f, r_twist(N, omega, eta))),
        ),
        h,
    )
    return _kernel_prove(node, Integer(0), method=ExpandAndSimplify(), registry=registry, engine=_twist_engine(N, registry), max_steps=max_steps)


@prover()
def prove_r_twist_first_entry_obstruction(
    N,
    omega: Expr,
    eta: Expr,
    f: Expr,
    h: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
    max_steps: int = 30000,
) -> ProofResult:
    """The FIRST-entry C∞-linearity obstruction of the R-twist
    [TW (7.26), TM Lie algebroid case ``L_A = 0``,
    ``σ_d(f, x) = df ∧ x``]:

        R′(f·ω, η) = f·R′(ω, η) − Π( df ∧ (ι_{Πω}η + ι_{Πη}ω) ).

    The anomaly is ``−Π(df ∧ g_Z(ω,η))`` — nonzero in general, so a
    C∞-linear R′ forces ``Π`` to have nontrivial kernel content.
    Acting on ``h``; declaration-free."""
    from jacopy.core.expr import Product
    from jacopy.core.wedge import Wedge
    from jacopy.proof.strategies import ExpandAndSimplify

    g_z = Sum(
        _iota(N.sharp_vf(omega), eta),
        _iota(N.sharp_vf(eta), omega),
    )
    anomaly = Neg(N.sharp_vf(Wedge(d(f), g_z)))
    node = Act(
        Sum(
            r_twist(N, Product(f, omega), eta),
            Neg(Product(f, r_twist(N, omega, eta))),
            Neg(anomaly),
        ),
        h,
    )
    return _kernel_prove(node, Integer(0), method=ExpandAndSimplify(), registry=registry, engine=_twist_engine(N, registry), max_steps=max_steps)


# ------------------------------------------------------------------- #
# H-twisted initial bracket                                            #
# ------------------------------------------------------------------- #


def h_term(H: Expr, U: Expr, V: Expr) -> Expr:
    """``H(U, V) := ι_V ι_U H`` — the ``Λᵖ``-valued H-twist term of a
    ``(p+2)``-form ``H``."""
    return Act(Interior(V), Act(Interior(U), H))


def dorfman_double_h(
    H: Expr, U: Expr, omega: Expr, V: Expr, eta: Expr
) -> Tuple[Expr, Expr]:
    """The H-TWISTED standard Dorfman bracket on ``TM ⊕ Λᵖ``:
    the form component gains ``ι_V ι_U H``."""
    vec, form = dorfman_double(U, omega, V, eta)
    return vec, Sum(form, h_term(H, U, V))


def twisted_dorfman_h(
    H: Expr,
    apply_twist,
    invert_twist,
    U: Expr,
    omega: Expr,
    V: Expr,
    eta: Expr,
) -> Tuple[Expr, Expr]:
    """``Ψ⁻¹ [Ψe₁, Ψe₂]_{H-Dorfman}`` [TW (7.3) with an H-twisted
    initial bracket]."""
    u1, o1 = apply_twist(U, omega)
    v1, e1 = apply_twist(V, eta)
    return invert_twist(*dorfman_double_h(H, u1, o1, v1, e1))


@prover()
def prove_b_twist_severa_h(
    H: Expr,
    B: Expr,
    U: Expr,
    omega: Expr,
    V: Expr,
    eta: Expr,
    slots,
    *,
    registry: Optional[PropertyRegistry] = None,
    max_steps: int = 30000,
) -> ProofResult:
    """The FULL Ševera statement [TW (7.19)-(7.20)]: Ψ_B applied to
    the H-TWISTED Dorfman bracket gives the ``(H + dB)``-twisted
    Dorfman bracket,

        form([e₁,e₂]_{Ψ_B, H}) = form([e₁,e₂]_{H+dB}),

    evaluated on the given slots. Declaration-free."""
    from jacopy.proof.strategies import ExpandAndSimplify
    from jacopy.central.calculus import (
        ActExpansionDefinition,
        HeadFormProductLiftDefinition,
        InteriorVectorLinearityDefinition,
        MultiEvalArgLinearityDefinition,
        OperatorSlotAdditivityDefinition,
    )
    from jacopy.central.tangent.tangent_expansion import tangent_engine
    from jacopy.central.tangent.lie_bracket import (
        LieBracketLeibnizDefinition,
    )

    _, tw_form = twisted_dorfman_h(
        H,
        lambda v, f: b_twist(B, v, f),
        lambda v, f: b_twist_inverse(B, v, f),
        U, omega, V, eta,
    )
    _, target_form = dorfman_double_h(
        Sum(H, d(B)), U, omega, V, eta
    )
    node = evaluate_on_slots(Sum(tw_form, Neg(target_form)), slots)
    eng = tangent_engine(registry=registry)
    eng.register(LieBracketLeibnizDefinition(registry))
    eng.register(MultiEvalArgLinearityDefinition(registry))
    eng.register(InteriorVectorLinearityDefinition(registry))
    eng.register(ActExpansionDefinition(registry))
    eng.register(HeadFormProductLiftDefinition(registry))
    eng.register(OperatorSlotAdditivityDefinition(registry))
    return _kernel_prove(node, Integer(0), method=ExpandAndSimplify(), registry=registry, engine=eng, max_steps=max_steps)


@prover()
def prove_pi_twist_h_form(
    N,
    H: Expr,
    U: Expr,
    omega: Expr,
    V: Expr,
    eta: Expr,
    slots,
    *,
    registry: Optional[PropertyRegistry] = None,
    max_steps: int = 30000,
) -> ProofResult:
    """Ψ_Π on the H-twisted Dorfman bracket, form component
    [TW (7.24)-(7.25) with H]: the twist shifts the Nambu double's
    form part by the H-term of the TWISTED anchors,

        form([e₁,e₂]_{Ψ_Π, H}) = form_Nambu + H(U + Πω, V + Πη).

    Declaration-free."""
    from jacopy.proof.strategies import ExpandAndSimplify

    _, tw_form = twisted_dorfman_h(
        H,
        lambda v, f: pi_twist(N, v, f),
        lambda v, f: pi_twist_inverse(N, v, f),
        U, omega, V, eta,
    )
    _, nb_form = nambu_double(N, U, omega, V, eta)
    shift = h_term(
        H,
        Sum(U, N.sharp_vf(omega)),
        Sum(V, N.sharp_vf(eta)),
    )
    node = evaluate_on_slots(Sum(tw_form, Neg(nb_form), Neg(shift)), slots)
    return _kernel_prove(node, Integer(0), method=ExpandAndSimplify(), registry=registry, engine=_twist_engine(N, registry), max_steps=max_steps)


@prover()
def prove_pi_twist_h_vec(
    N,
    H: Expr,
    U: Expr,
    omega: Expr,
    V: Expr,
    eta: Expr,
    h: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
    max_steps: int = 30000,
) -> ProofResult:
    """Ψ_Π on the H-twisted Dorfman bracket, vector component: the
    form-side H-shift feeds back through ``Ψ⁻¹`` as ``−Π(H-term)``,

        vec([e₁,e₂]_{Ψ_Π, H}) = vec_Nambu + R′(ω,η)
                                − Π( H(U + Πω, V + Πη) ).

    Acting on ``h``; declaration-free."""
    from jacopy.proof.strategies import ExpandAndSimplify

    tw_vec, _ = twisted_dorfman_h(
        H,
        lambda v, f: pi_twist(N, v, f),
        lambda v, f: pi_twist_inverse(N, v, f),
        U, omega, V, eta,
    )
    nb_vec, _ = nambu_double(N, U, omega, V, eta)
    shift = Neg(
        N.sharp_vf(
            h_term(
                H,
                Sum(U, N.sharp_vf(omega)),
                Sum(V, N.sharp_vf(eta)),
            )
        )
    )
    node = Act(
        Sum(
            tw_vec,
            Neg(nb_vec),
            Neg(r_twist(N, omega, eta)),
            Neg(shift),
        ),
        h,
    )
    return _kernel_prove(node, Integer(0), method=ExpandAndSimplify(), registry=registry, engine=_twist_engine(N, registry), max_steps=max_steps)


# ------------------------------------------------------------------- #
# Ψ_m — frame-change twist                                             #
# ------------------------------------------------------------------- #


def m_twist(name: str, vec: Expr, form: Expr) -> Tuple[Expr, Expr]:
    """``Ψ_m (vec ⊕ form) = m(vec) ⊕ m̃(form)`` [TW (7.11)] — the
    frame-change twist by an invertible endomorphism pair."""
    from jacopy.central.objects.endomorphism import EndoForm, EndoVF

    return EndoVF(name, vec), EndoForm(name, form)


def m_twist_inverse(
    name: str, vec: Expr, form: Expr
) -> Tuple[Expr, Expr]:
    """``Ψ_m⁻¹ (vec ⊕ form) = m⁻¹(vec) ⊕ m̃⁻¹(form)`` [TW (7.12)]."""
    from jacopy.central.objects.endomorphism import EndoForm, EndoVF

    return (
        EndoVF(name, vec, inverted=True),
        EndoForm(name, form, inverted=True),
    )


def _m_twist_engine(registry):
    """Tangent engine + the endomorphism laws + the slot-reachable
    normalization family. Magic converts every ``ℒ`` into ``ι``/``d``
    (both tensorial/Leibniz-manageable), which is what lets the
    conjugation proofs run at the RAW expression level — the twisted
    heads are inert ``m̃⁻¹(…)`` atoms that no evaluation can open."""
    from jacopy.central.calculus import (
        ActExpansionDefinition,
        InteriorVectorLinearityDefinition,
        MultiEvalArgLinearityDefinition,
        OperatorSlotAdditivityDefinition,
    )
    from jacopy.central.objects.endomorphism import (
        EndoInverseDefinition,
        EndoLinearityDefinition,
    )
    from jacopy.central.tangent.tangent_expansion import tangent_engine
    from jacopy.central.tangent.lie_bracket import (
        LieBracketLeibnizDefinition,
    )

    eng = tangent_engine(registry=registry)
    eng.register(EndoLinearityDefinition(registry))
    eng.register(EndoInverseDefinition())
    eng.register(LieBracketLeibnizDefinition(registry))
    eng.register(MultiEvalArgLinearityDefinition(registry))
    eng.register(InteriorVectorLinearityDefinition(registry))
    eng.register(ActExpansionDefinition(registry))
    eng.register(OperatorSlotAdditivityDefinition(registry))
    eng.register(MagicFormulaDefinition(registry))
    eng.register(FormProductToWedgeDefinition(registry))
    eng.register(WedgeSumScalarDefinition(registry))
    return eng


def twisted_dorfman_m(
    name: str, U: Expr, omega: Expr, V: Expr, eta: Expr
) -> Tuple[Expr, Expr]:
    """``Ψ_m⁻¹ [Ψ_m e₁, Ψ_m e₂]_Dorfman`` — by TW (7.14)/(7.16) the
    conjugated bracket ``m⁻¹[mU, mV] ⊕ m̃⁻¹(Dorfman form on the
    twisted entries)``."""
    return twisted_dorfman(
        lambda v, f: m_twist(name, v, f),
        lambda v, f: m_twist_inverse(name, v, f),
        U, omega, V, eta,
    )


@prover()
def prove_m_is_bracket_morphism(
    name: str,
    U: Expr,
    V: Expr,
    h: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
    max_steps: int = 30000,
) -> ProofResult:
    """``m([U,V]′_A) = [mU, mV]_Lie`` [the TW (7.14) morphism
    statement]: applying ``m`` to the conjugated A-bracket recovers
    the Lie bracket of the images — the inverse law in action.
    Acting on the probe ``h``."""
    from jacopy.proof.strategies import ExpandAndSimplify
    from jacopy.central.objects.endomorphism import EndoVF
    from jacopy.central.objects.form import forms
    from jacopy.central.tangent.lie_bracket import lie_bracket

    (om,) = forms("_mω", degree=1)
    tw_vec, _ = twisted_dorfman_m(name, U, om, V, om)
    node = Act(
        Sum(
            EndoVF(name, tw_vec),
            Neg(
                lie_bracket(EndoVF(name, U), EndoVF(name, V))
            ),
        ),
        h,
    )
    return _kernel_prove(node, Integer(0), method=ExpandAndSimplify(), registry=registry, engine=_m_twist_engine(registry), max_steps=max_steps)


@prover()
def prove_m_twist_right_leibniz_vec(
    name: str,
    U: Expr,
    omega: Expr,
    V: Expr,
    eta: Expr,
    f: Expr,
    h: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
    max_steps: int = 30000,
) -> ProofResult:
    """Vector component of ``[e₁, f·e₂]_Ψ = f[e₁,e₂]_Ψ +
    (ρ′(e₁)f)·e₂`` with the TWISTED anchor ``ρ′(U+ω) = m(U)``
    [TW (7.13)]: the conjugated bracket is again a Leibniz-algebroid
    bracket. Acting on ``h``; declaration-free."""
    from jacopy.core.expr import Product
    from jacopy.proof.strategies import ExpandAndSimplify
    from jacopy.central.objects.endomorphism import EndoVF

    lhs_vec, _ = twisted_dorfman_m(
        name, U, omega, Product(f, V), Product(f, eta)
    )
    base_vec, _ = twisted_dorfman_m(name, U, omega, V, eta)
    rhs_vec = Sum(
        Product(f, base_vec),
        Product(Act(EndoVF(name, U), f), V),
    )
    node = Act(Sum(lhs_vec, Neg(rhs_vec)), h)
    return _kernel_prove(node, Integer(0), method=ExpandAndSimplify(), registry=registry, engine=_m_twist_engine(registry), max_steps=max_steps)


@prover()
def prove_m_twist_right_leibniz_form(
    name: str,
    U: Expr,
    omega: Expr,
    V: Expr,
    eta: Expr,
    f: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
    max_steps: int = 30000,
) -> ProofResult:
    """Form component of the same right-Leibniz rule, proved at the
    RAW expression level (the twisted head is an inert ``m̃⁻¹``
    atom): both sides normalize to one form under the endomorphism
    laws + magic. Declaration-free."""
    from jacopy.core.expr import Product
    from jacopy.proof.strategies import ExpandAndSimplify
    from jacopy.central.objects.endomorphism import EndoVF

    _, lhs_form = twisted_dorfman_m(
        name, U, omega, Product(f, V), Product(f, eta)
    )
    _, base_form = twisted_dorfman_m(name, U, omega, V, eta)
    rhs_form = Sum(
        Product(f, base_form),
        Product(Act(EndoVF(name, U), f), eta),
    )
    node = Sum(lhs_form, Neg(rhs_form))
    return _kernel_prove(node, Integer(0), method=ExpandAndSimplify(), registry=registry, engine=_m_twist_engine(registry), max_steps=max_steps)


@prover()
def prove_m_twist_symmetric_part_form(
    name: str,
    U: Expr,
    omega: Expr,
    V: Expr,
    eta: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
    max_steps: int = 30000,
) -> ProofResult:
    """``form([e₁,e₂]_Ψ + [e₂,e₁]_Ψ) = m̃⁻¹ d( ι_{mU} m̃η +
    ι_{mV} m̃ω )`` — the conjugated symmetric part is the conjugated
    exact term ``𝒟′⟨Ψe₁, Ψe₂⟩₊``. Raw expression level;
    declaration-free."""
    from jacopy.proof.strategies import ExpandAndSimplify
    from jacopy.central.objects.endomorphism import EndoForm, EndoVF

    _, f12 = twisted_dorfman_m(name, U, omega, V, eta)
    _, f21 = twisted_dorfman_m(name, V, eta, U, omega)
    target = EndoForm(
        name,
        d(
            Sum(
                _iota(EndoVF(name, U), EndoForm(name, eta)),
                _iota(EndoVF(name, V), EndoForm(name, omega)),
            )
        ),
        inverted=True,
    )
    node = Sum(f12, f21, Neg(target))
    return _kernel_prove(node, Integer(0), method=ExpandAndSimplify(), registry=registry, engine=_m_twist_engine(registry), max_steps=max_steps)


# ------------------------------------------------------------------- #
# Composition of twists (code's own; TW (7.7)-(7.10) give the bracket  #
# components for ONE general 2×2 Ψ, not a composition law)             #
# ------------------------------------------------------------------- #


def compose_twists(apply1, invert1, apply2, invert2):
    """``Ψ₁ ∘ Ψ₂`` on component pairs: apply = Ψ₁∘Ψ₂, inverse =
    Ψ₂⁻¹∘Ψ₁⁻¹. With TW (7.3) this realizes the general 2×2 program:
    every upper/lower-triangular block product of the three special
    types is reachable, and

        [·,·]_{Ψ₁Ψ₂} = Ψ₂⁻¹( [Ψ₂ ·, Ψ₂ ·]_{Ψ₁} )

    holds BY CONSTRUCTION (function composition — the sequential-
    twisting law, structural)."""

    def apply(v, f):
        return apply1(*apply2(v, f))

    def invert(v, f):
        return invert2(*invert1(v, f))

    return apply, invert


@prover()
def prove_b_twists_compose_additively(
    B1: Expr,
    B2: Expr,
    U: Expr,
    omega: Expr,
    V: Expr,
    eta: Expr,
    slots,
    *,
    registry: Optional[PropertyRegistry] = None,
    max_steps: int = 60000,
) -> ProofResult:
    """B-transforms compose additively, MECHANICAL — this module's own
    result (TW states no composition law; TW (7.7) is the component
    formula of a single general Ψ, of which Ψ_{B₁}∘Ψ_{B₂} = Ψ_{B₁+B₂}
    is one block-lower-triangular instance) —

        [e₁, e₂]_{Ψ_{B₁} ∘ Ψ_{B₂}} = [e₁, e₂]_{Ψ_{B₁+B₂}}

    (form components; the vector components are untouched by any
    Ψ_B). Interior linearity in the FORM argument does the work.
    Declaration-free, evaluated on the given slots."""
    from jacopy.proof.strategies import ExpandAndSimplify
    from jacopy.central.calculus import (
        ActExpansionDefinition,
        InteriorVectorLinearityDefinition,
        MultiEvalArgLinearityDefinition,
        OperatorSlotAdditivityDefinition,
    )
    from jacopy.central.tangent.tangent_expansion import tangent_engine
    from jacopy.central.tangent.lie_bracket import (
        LieBracketLeibnizDefinition,
    )

    a1 = lambda v, f: b_twist(B1, v, f)
    i1 = lambda v, f: b_twist_inverse(B1, v, f)
    a2 = lambda v, f: b_twist(B2, v, f)
    i2 = lambda v, f: b_twist_inverse(B2, v, f)
    ac, ic = compose_twists(a1, i1, a2, i2)
    _, f_comp = twisted_dorfman(ac, ic, U, omega, V, eta)
    _, f_sum = twisted_dorfman(
        lambda v, f: b_twist(Sum(B1, B2), v, f),
        lambda v, f: b_twist_inverse(Sum(B1, B2), v, f),
        U, omega, V, eta,
    )
    eng = tangent_engine(registry=registry)
    eng.register(LieBracketLeibnizDefinition(registry))
    eng.register(MultiEvalArgLinearityDefinition(registry))
    eng.register(InteriorVectorLinearityDefinition(registry))
    eng.register(ActExpansionDefinition(registry))
    eng.register(OperatorSlotAdditivityDefinition(registry))
    node = evaluate_on_slots(Sum(f_comp, Neg(f_sum)), slots)
    return _kernel_prove(node, Integer(0), method=ExpandAndSimplify(), registry=registry, engine=eng, max_steps=max_steps)


# ------------------------------------------------------------------- #
# Leibniz-Jacobi of the Nambu double via the Π-twist                   #
# ------------------------------------------------------------------- #


def nambu_double_jacobiator(N, e1, e2, e3, *, component: int) -> Expr:
    """One component (``0`` vector, ``1`` form) of the Leibniz-
    Jacobiator of the Nambu double on ``eᵢ = (Uᵢ, ωᵢ)``."""
    from jacopy.packages.drinfeld.double import bracket_jacobiator

    return bracket_jacobiator(
        lambda a, b, c, e: nambu_double(N, a, b, c, e),
        e1,
        e2,
        e3,
        component=component,
    )


def _jacobi_bridge_engine(N, registry):
    """The tilde engine of the FI-declaring ``N`` plus the sharp-slot
    alternating normalization (``Π(d Π(μ,ω)) + Π(d Π(ω,μ))`` must
    cancel; :mod:`r_twisted` precedent)."""
    from jacopy.packages.drinfeld.tilde_calculus import nambu_tilde_engine
    from jacopy.packages.generalized.r_twisted import (
        SharpSlotAlternatingNormalizeDefinition,
    )

    eng = nambu_tilde_engine(N, registry)
    eng.register(SharpSlotAlternatingNormalizeDefinition(registry))
    return eng


@prover()
def prove_nambu_double_jacobi_via_twist(
    N,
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
    max_steps: int = 400000,
) -> ProofResult:
    """FORM component of the Leibniz-Jacobi identity of the Nambu
    double [DD (4.17) with the Π-induced tilde calculus (6.6)-(6.7)],

        [e₁,[e₂,e₃]] − [[e₁,e₂],e₃] − [e₂,[e₁,e₃]]  (form part) = 0,

    evaluated on ``slots``, for a structure that DECLARES the
    fundamental identity (``N.declares("fundamental-identity")`` —
    the FI is never added silently; a structure without it raises).

    The proof is the twist argument of TW §7, as a short chain of
    CITED, library-produced theorems:

    1. **bridge** (FI): ``Jac_N(e) = Jac_Dorf(Ψ_Π e)`` (form part, on
       ``slots``) — the Nambu double IS the Ψ_Π-conjugated Dorfman
       bracket ``Ψ⁻¹[Ψ·,Ψ·]`` once ``R′ = 0`` (the content of
       :func:`prove_pi_twist_form_is_nambu` /
       :func:`prove_pi_twist_vec_is_nambu_plus_r`), and a conjugated
       bracket's Jacobiator is the conjugated Jacobiator. Proved by the
       FI-declaring tilde engine, mechanically.
    2. **Dorfman Jacobi at Ψ_Π e**: :func:`~jacopy.packages.drinfeld.
       double.prove_dorfman_jacobi_form` at the twisted arguments
       ``(Uᵢ + Πωᵢ, ωᵢ)`` (no FI; Lie-bracket Jacobi instances cited by
       the repair loop).
    3. the final chain cites 1 then 2: ``Jac_N(e) → Jac_Dorf(Ψe) → 0``.

    Returns THE kernel's :class:`~jacopy.proof.result.ProofResult` for
    ``Jac_N(e) = 0``; ``result.lemmas = (bridge, dorfman, *dorfman's
    cited bracket identities)``. A leg that does not close makes the
    result that leg's RESIDUAL / BUDGET / INVALID (its reason names the
    leg); a structure without the FI declaration still raises.

    Replay status: the bridge replays; the Dorfman theorem cites the
    vector-level bracket identities of the repair loop (``V = 0`` proved
    as an object equality by agreement on a certified generic function),
    which are replayed records — so both citations are strict and the
    verdict is ``CLOSED`` (p = 1, measured 2026-10-25). A Dorfman leg that
    comes back UNVERIFIED is still cited, explicitly
    (``allow_legacy=True``), and the verdict is then UNVERIFIED.

    Scope (honest): the VECTOR component is not built — its bridge
    leaves alternation residues of multi-evaluations with composite
    arguments (``Π(dh, X)`` vs ``Π(X, dh)``, ``X`` itself a ``d`` of an
    evaluation) that the engine does not canonicalize, and at
    ``p ≥ 2`` ``Π(Jac_form)(h)`` stays inert (no form-level zero).
    Cost: p = 1 ≈ 2–3 min (≈ 5000 bridge steps) — SLOW suite only.
    p = 2 (run offline): the bridge CLOSES (11465 steps,
    ≈ 26 min), but step 2 fails — the repair loop of
    :func:`prove_dorfman_jacobi_form` does not reduce the residual
    ``η(J_VF, Πμ)`` (a 2-form evaluated on a VF-Jacobi combination AND
    a twisted argument); so p ≥ 2 is not proved."""
    import dataclasses

    from jacopy.bibliography import cite as _cite
    from jacopy.proof.expansion import ExpansionEngine
    from jacopy.proof.result import Goal, certify
    from jacopy.proof.strategies import ExpandAndSimplify
    from jacopy.proof.theorems import Theorem, TheoremDefinition
    from jacopy.packages.drinfeld.double import (
        bracket_jacobiator,
        prove_dorfman_jacobi_form,
    )

    if not N.declares("fundamental-identity"):
        raise ValueError(
            "prove_nambu_double_jacobi_via_twist needs a structure that "
            "declares the fundamental identity "
            "(N.with_declarations('fundamental-identity'))"
        )
    e = ((U, omega), (V, eta), (W, mu))
    pe = tuple(pi_twist(N, *x) for x in e)
    jac_n = evaluate_on_slots(nambu_double_jacobiator(N, *e, component=1), slots)
    jac_d = evaluate_on_slots(bracket_jacobiator(dorfman_double, *pe, component=1), slots)

    goal = Goal(jac_n, Integer(0))
    bridge_engine = _jacobi_bridge_engine(N, registry)
    bridge_res = _kernel_prove(
        jac_n,
        jac_d,
        method=ExpandAndSimplify(),
        registry=registry,
        engine=bridge_engine,
        max_steps=max_steps,
    )
    if bridge_res.status in ("RESIDUAL", "BUDGET", "INVALID"):
        return _leg_failed(goal, "bridge (Jac_N = Jac_Dorf(Ψ_Π e))", bridge_res, owner=N)
    bridge_chain = bridge_res.chain
    bridge = Theorem(
        name="nambu_double_jacobi_form_is_twisted_dorfman_jacobi",
        statement=(
            "Jac_Nambu(e₁,e₂,e₃) = Jac_Dorfman(Ψ_Π e₁, Ψ_Π e₂, Ψ_Π e₃) "
            "(form component, FI declared)"
        ),
        lhs=jac_n,
        rhs=jac_d,
        proof=bridge_chain,
        generality="instance",
        owner=N,
        source=(
            _cite("CatalOzerDoganYetismisoglu2025", "Eqs. (7.3), (7.11), (7.25)"),
            _cite("CatalOzerDoganYetismisoglu2024", "Eq. (6.9)"),
        ),
    ).with_structural_requires(registry)

    dorf_res = prove_dorfman_jacobi_form(
        *pe[0], *pe[1], *pe[2], f, slots,
        registry=registry,
        max_steps=max_steps,
    )
    if dorf_res.status in ("RESIDUAL", "BUDGET", "INVALID"):
        return _leg_failed(goal, "Dorfman Jacobi at Ψ_Π e", dorf_res, owner=N)
    dorf_chain, dorf_used = dorf_res.chain, dorf_res.lemmas
    dorfman = Theorem(
        name="dorfman_jacobi_form_at_pi_twisted_arguments",
        statement="Jac_Dorfman(Ψ_Π e₁, Ψ_Π e₂, Ψ_Π e₃) = 0 (form component)",
        lhs=jac_d,
        rhs=Integer(0),
        proof=dorf_chain,
        generality="instance",
        source=_cite("CatalOzerDoganYetismisoglu2024", "Eq. (4.17)"),
    ).with_structural_requires(registry)

    citing = ExpansionEngine()
    for rule in (
        # the bridge is cited strictly (it must replay); the Dorfman
        # Jacobi strictly too when its kernel verdict is CLOSED (its
        # repair-loop bracket identities are replayed records); an
        # UNVERIFIED leg only explicitly (see the docstring)
        TheoremDefinition(bridge),
        TheoremDefinition(dorfman, allow_legacy=not dorf_res.closed),
    ):
        citing.register(rule)
    # the bridge's declared requirements (the FI rules of N) must be
    # registered where it is cited
    for rule in N.engine_rules(registry, phase="declared"):
        citing.register(rule)
    lemmas = (bridge, dorfman, *dorf_used)
    res = _kernel_prove(
        jac_n,
        Integer(0),
        method=ExpandAndSimplify(),
        registry=registry,
        engine=citing,
        max_steps=64,
    )
    if res.status in ("CLOSED", "UNVERIFIED"):
        return certify(goal, res.chain, registry=registry, lemmas=lemmas, owner=N,
                       oracle_kw={"source": "prove_nambu_double_jacobi_via_twist"})
    return dataclasses.replace(res, lemmas=lemmas)


def _leg_failed(goal, leg: str, sub, *, owner=None) -> ProofResult:
    """The builder's verdict when one leg of a multi-leg argument does
    not reach its own goal: that leg's status on the builder's goal (the
    residual is the LEG's surviving difference, named in the reason)."""
    why = f"the {leg} leg did not close ({sub.status}: {sub.reason or sub.goal})"
    if sub.status == "INVALID":
        return ProofResult.invalid(goal, why, owner=owner)
    return ProofResult(goal=goal, status=sub.status, residual=sub.residual, reason=why, chain=sub.chain,
                       budget=sub.budget, owner=owner)
