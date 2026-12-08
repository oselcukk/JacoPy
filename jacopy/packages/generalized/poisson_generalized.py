"""
Poisson generalized geometry (Watamura
et al. [arXiv:1408.2649 §2.2, (2.6)-(2.7)]; the
labels are unverified here): the Courant algebroid
``(TM)₀ ⊕ (T*M)_θ`` over a Poisson base — the Lie bialgebroid
double whose **T*M side carries the Koszul structure** (bracket
``[·,·]_θ``, anchor ``θ♯``) and whose **TM side is TRIVIAL** (zero
bracket, zero anchor — the ``(TM)₀`` subscript of the paper):

    anchor: ρ(U + ω) = θ♯ω               (2.6),
    vector: ℒ̃_ω V − ℒ̃_η U + d̃ ι̃_η U,
    form:   [ω, η]_θ                      (2.7),

with coboundary ``D_θ(h) = ½·(d̃h, 0) = ½·(−θ♯dh, 0)`` (Uchino
Remark 1 normalization: ``⟨D_θh, x⟩₊ = ½ρ(x)h``). In particular the
anchor KILLS pure vectors and the bracket of two pure vectors is
ZERO — direct consequences of (2.6)-(2.7). The TRIANGULAR/LWX
double — nonzero TM-side bracket and total anchor ``U + θ♯ω`` — is a
different structure, available on its own terms as
:func:`~jacopy.packages.drinfeld.double.nambu_double`.

Representation: the Nambu machinery at ``p = 1`` — a
``NambuPoissonStructure`` of order 1 IS a Poisson bivector ``θ``.
Inventory, all for the (2.6)-(2.7) structure itself:

* **[C'1]** — the Leibniz–Jacobi identity, vector component (the
  tilde-calculus Jacobi) and form component (the Koszul Jacobi),
  under the declared Poisson condition by the stall-time
  difference test (:func:`prove_theta_jacobi`);
* **[C'2]** — ``ρ`` is a bracket morphism: ``θ♯`` intertwines the
  Koszul and Lie brackets under the declared Poisson condition
  (:func:`prove_theta_anchor_morphism`);
* **[C'3]** right-Leibniz with ``ρ(x)f = (θ♯ω)(f)``
  (:func:`prove_theta_right_leibniz`);
* **[C'4]** symmetric part ``[x,y] + [y,x] = 2·D_θ⟨x,y⟩₊``
  (:func:`prove_theta_symmetric_part`);
* **[C'5]** invariance of the canonical pairing
  (:func:`prove_theta_invariance`);
* the **tilde-Courant bracket** with skewness and the
  Dorfman↔Courant relation, and the ``⟨D_θh, x⟩₊ = ½ρ(x)h``
  normalization cross-check against the abstract axiomatics of
  :mod:`courant_axioms`.

The R-flux twist of THIS structure is a separate module
(:mod:`r_twisted` — the R-term lands in ``ker ρ``).
"""

from __future__ import annotations

from typing import Optional, Tuple

from jacopy.algebra.derivation import Act
from jacopy.core.trust import same_value as _same_value
from jacopy.core.order import precedes
from jacopy.core.expr import (
    Expr,
    Integer,
    Neg,
    Product,
    Rational,
    Sum,
)
from jacopy.bibliography import cite
from jacopy.core.registry import PropertyRegistry
from jacopy.core.multi_eval import MultiEval
from jacopy.proof.result import Goal, ProofResult, certify, prover
from jacopy.packages.generalized._recorded import component_results
from jacopy.proof.expansion import Definition
from jacopy.proof.strategies import ProofFailure
from jacopy.proof.theorems import Theorem
from jacopy.central.tangent.exterior import d
from jacopy.central.tangent.lie_bracket import lie_bracket
from jacopy.packages.drinfeld.double import (
    canonical_pairing,
)
from jacopy.packages.drinfeld.tilde_calculus import nambu_tilde_engine
from jacopy.packages.poisson.nambu import (
    NambuPoissonStructure,
    nambu_structure,
)
from jacopy.proof.result import ProofResult, prove as _kernel_prove, prover


def poisson_base(name: str = "θ") -> NambuPoissonStructure:
    """The Watamura base datum: a Poisson bivector ``θ`` as the
    order-1 Nambu structure (the fundamental identity declared per
    proof = the Poisson condition ``[θ,θ]_SN = 0``)."""
    return nambu_structure(name, p=1)


def _require_poisson(N: NambuPoissonStructure) -> None:
    if N.p != 1:
        raise ValueError(
            "Poisson generalized geometry needs an order-1 "
            f"structure (a bivector); got p = {N.p}"
        )


def _iota(X: Expr, x: Expr) -> Expr:
    from jacopy.central.objects.interior import Interior

    return Act(Interior(X), x)


def theta_dorfman(
    N: NambuPoissonStructure,
    U: Expr,
    omega: Expr,
    V: Expr,
    eta: Expr,
) -> Tuple[Expr, Expr]:
    """The tilde-Dorfman bracket of ``(TM)₀ ⊕ (T*M)_θ``
    [Watamura (2.7)]: the TM side is TRIVIAL, so

        vector: ℒ̃_ω V − ℒ̃_η U + d̃ ι̃_η U,
        form:   [ω, η]_θ

    — in particular the bracket of two PURE VECTORS is zero
    (the triangular double with the
    nonzero TM side is :func:`~jacopy.packages.drinfeld.double.\
nambu_double`)."""
    from jacopy.packages.drinfeld.double import (
        lie_tilde_nambu,
    )
    from jacopy.packages.poisson.nambu import (
        nambu_koszul_bracket,
    )

    _require_poisson(N)
    vec = Sum(
        lie_tilde_nambu(N, omega, V),
        Neg(lie_tilde_nambu(N, eta, U)),
        Neg(N.sharp_vf(d(_iota(U, eta)))),
    )
    form = nambu_koszul_bracket(N, omega, eta)
    return vec, form


def theta_anchor(
    N: NambuPoissonStructure, U: Expr, omega: Expr
) -> Expr:
    """``ρ(U+ω) = θ♯ω`` — the anchor of ``(TM)₀ ⊕ (T*M)_θ``
    [Watamura (2.6)]: pure vectors are KILLED (``U + θ♯ω`` is the triangular
    double's total anchor, not this structure's)."""
    _require_poisson(N)
    return N.sharp_vf(omega)


def d_operator_theta(
    N: NambuPoissonStructure, h: Expr
) -> Tuple[Expr, Expr]:
    """``D_θ(h) = ½·(−θ♯dh, 0)`` — the θ-coboundary of the
    (2.6)-(2.7) structure, normalized so ``⟨D_θh, x⟩₊ = ½·ρ(x)(h)``
    (see :func:`prove_theta_d_pairing_value`); its form leg is ZERO
    because ``ρ`` reads only the form slot."""
    _require_poisson(N)
    return (
        Product(Rational(1, 2), Neg(N.sharp_vf(d(h)))),
        Integer(0),
    )


def theta_courant(
    N: NambuPoissonStructure,
    U: Expr,
    omega: Expr,
    V: Expr,
    eta: Expr,
) -> Tuple[Expr, Expr]:
    """The TILDE-Courant bracket — the skew-symmetrization:
    ``[x,y]_{C,θ} = [x,y]_{D,θ} − D_θ⟨x,y⟩₊`` component-wise."""
    vec, form = theta_dorfman(N, U, omega, V, eta)
    D_vec, D_form = d_operator_theta(
        N, canonical_pairing(U, omega, V, eta)
    )
    return Sum(vec, Neg(D_vec)), Sum(form, Neg(D_form))


@prover()
def prove_theta_anchor_morphism(
    N: NambuPoissonStructure,
    U: Expr,
    omega: Expr,
    V: Expr,
    eta: Expr,
    h: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
    declare_poisson: bool = True,
) -> ProofResult:
    """[C'2] for the Poisson generalized double
    ``(TM)₀ ⊕ (T*M)_θ``: ``ρ([x,y]_{D,θ}) = [ρ(x), ρ(y)]_Lie``
    probed on ``h``. With the (2.6) anchor ``ρ`` reads ONLY the
    form slot, so the statement reduces to ``θ♯`` being a
    Koszul-to-Lie bracket morphism,

        θ♯[ω,η]_θ = [θ♯ω, θ♯η]_Lie,

    which holds under the declared Poisson condition (honest-fail
    without — the defect is the derived R-twist R′)."""
    from jacopy.proof.strategies import ExpandAndSimplify

    _require_poisson(N)
    _, form = theta_dorfman(N, U, omega, V, eta)
    node = Act(
        Sum(
            N.sharp_vf(form),
            Neg(
                lie_bracket(
                    theta_anchor(N, U, omega),
                    theta_anchor(N, V, eta),
                )
            ),
        ),
        h,
    )
    engine = nambu_tilde_engine(
        N, registry, declare_fi=declare_poisson
    )
    return _kernel_prove(node, Integer(0), method=ExpandAndSimplify(), registry=registry, engine=engine, max_steps=60000)


def _normalize(engine, expr: Expr, registry) -> Expr:
    from jacopy.packages.poisson.tilde import normalized_by

    return normalized_by(engine, expr, registry)


def _zero_theorem(
    name: str,
    statement: str,
    diffs,
    engine,
    registry,
    *,
    from_axioms,
    notes: str,
    labels,
    source=None,
) -> Tuple[ProofResult, ...]:
    """One kernel result per component difference ``diff_i = 0`` (the
    RECORDED engine normalization; CLOSED where it reaches literal 0, else
    RESIDUAL / BUDGET), each with its own theorem (J-019: a single
    component keeps ``name``)."""
    return component_results(
        name, statement, list(diffs), list(labels), engine, registry, generality="generic-function",
        from_axioms=from_axioms, notes=notes, source=source,
    )


@prover()
def prove_theta_courant_skew(
    N: NambuPoissonStructure,
    U: Expr,
    omega: Expr,
    V: Expr,
    eta: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> Tuple[ProofResult, ProofResult]:
    """The tilde-Courant bracket is genuinely SKEW:
    ``[x,y]_{C,θ} + [y,x]_{C,θ} = 0`` component-wise — the
    symmetric part of the tilde-Dorfman is exactly ``2·D_θ⟨x,y⟩₊``
    and the subtraction removes it. Holds for ANY bivector (no
    Poisson declaration)."""
    _require_poisson(N)
    engine = nambu_tilde_engine(N, registry, declare_fi=False)
    ab_vec, ab_form = theta_courant(N, U, omega, V, eta)
    ba_vec, ba_form = theta_courant(N, V, eta, U, omega)
    return _zero_theorem(
        "poisson_generalized_courant_skew",
        "[x,y]_{C,θ} + [y,x]_{C,θ} = 0 on (TM)₀ ⊕ (T*M)_θ "
        "(tilde-Courant skewness; equivalently the relation "
        "[x,y]_{C,θ} = [x,y]_{D,θ} − D_θ⟨x,y⟩₊ kills the "
        "[C'4] symmetric part 2·D_θ⟨x,y⟩₊). Any bivector.",
        [Sum(ab_vec, ba_vec), Sum(ab_form, ba_form)],
        engine,
        registry,
        from_axioms=(
            "tilde-Dorfman + pairing + D_θ definitions",
            "Koszul antisymmetry + tilde Cartan magic "
            "(D_θ = ½(−θ♯dh, 0))",
        ),
        notes="directive 14f.ii / Watamura §2",
        labels=(
            "vector component normalizes to 0",
            "form component normalizes to 0",
        ),
    )


@prover()
def prove_theta_right_leibniz(
    N: NambuPoissonStructure,
    U: Expr,
    omega: Expr,
    V: Expr,
    eta: Expr,
    f: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> Tuple[ProofResult, ProofResult]:
    """[C'3] for the (2.6)-(2.7) structure:

    ``[x, f·y]_{D,θ} = f·[x,y]_{D,θ} + (ρ(x)f)·y``

    with ``ρ(x)f = (θ♯ω)(f)`` — component-wise, any bivector."""
    from jacopy.packages.poisson.nambu import (
        NambuSharpLinearityDefinition,
    )

    _require_poisson(N)
    engine = nambu_tilde_engine(N, registry, declare_fi=False)
    engine.register(NambuSharpLinearityDefinition(N, registry))
    l_vec, l_form = theta_dorfman(
        N, U, omega, Product(f, V), Product(f, eta)
    )
    b_vec, b_form = theta_dorfman(N, U, omega, V, eta)
    rho_f = Act(theta_anchor(N, U, omega), f)
    return _zero_theorem(
        "poisson_generalized_right_leibniz",
        "[x, f·y]_{D,θ} = f·[x,y]_{D,θ} + (ρ(x)f)·y on "
        "(TM)₀ ⊕ (T*M)_θ with ρ(x)f = (θ♯ω)(f) ([C'3]; "
        "Watamura (2.6)-(2.7))",
        [
            Sum(
                l_vec,
                Neg(Product(f, b_vec)),
                Neg(Product(rho_f, V)),
            ),
            Sum(
                l_form,
                Neg(Product(f, b_form)),
                Neg(Product(rho_f, eta)),
            ),
        ],
        engine,
        registry,
        from_axioms=(
            "tilde-Dorfman + (2.6) anchor definitions",
            "Koszul/tilde calculus Leibniz rules",
        ),
        notes="directive 14f / Watamura §2.2",
        labels=(
            "vector component normalizes to 0",
            "form component normalizes to 0",
        ),
    )


@prover()
def prove_theta_symmetric_part(
    N: NambuPoissonStructure,
    U: Expr,
    omega: Expr,
    V: Expr,
    eta: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> Tuple[ProofResult, ProofResult]:
    """[C'4] for the (2.6)-(2.7) structure:

    ``[x,y]_{D,θ} + [y,x]_{D,θ} = 2·D_θ⟨x,y⟩₊``

    — the Koszul form parts cancel by antisymmetry and the tilde
    magic terms assemble to ``d̃⟨x,y⟩₊``; any bivector."""
    _require_poisson(N)
    engine = nambu_tilde_engine(N, registry, declare_fi=False)
    ab_vec, ab_form = theta_dorfman(N, U, omega, V, eta)
    ba_vec, ba_form = theta_dorfman(N, V, eta, U, omega)
    D_vec, D_form = d_operator_theta(
        N, canonical_pairing(U, omega, V, eta)
    )
    return _zero_theorem(
        "poisson_generalized_symmetric_part",
        "[x,y]_{D,θ} + [y,x]_{D,θ} = 2·D_θ⟨x,y⟩₊ on "
        "(TM)₀ ⊕ (T*M)_θ ([C'4]; Watamura (2.6)-(2.7))",
        [
            Sum(
                ab_vec,
                ba_vec,
                Neg(Product(Integer(2), D_vec)),
            ),
            Sum(
                ab_form,
                ba_form,
                Neg(Product(Integer(2), D_form)),
            ),
        ],
        engine,
        registry,
        from_axioms=(
            "tilde-Dorfman + pairing + D_θ definitions",
            "Koszul antisymmetry + tilde Cartan magic",
        ),
        notes="directive 14f / Watamura §2.2",
        labels=(
            "vector component normalizes to 0",
            "form component normalizes to 0",
        ),
    )


def _theta_jacobi_instances(engine, N, forms3, vectors, h, registry):
    """The declared-FI instance families that close the Leibniz–Jacobi
    identity of ``(TM)₀ ⊕ (T*M)_θ`` by THE zero combination
    (:mod:`jacopy.proof.zero_span`), for THREE 1-forms, the lift ``vectors`` (the three section
    vectors for the vector component, the evaluation vector for the
    form component) and the probe ``h``:

    * the composed-action FI faces (probe scalars ``h`` and
      the pairings ``⟨c, X⟩``) and the p = 1 deep instances;
    * FI on the EXACT forms ``d⟨c, X⟩``;
    * the declared FI as the vector ``R′(a,b) = [θa,θb] − θ[a,b]_θ =
      0``, flat and ``[X,·]``-lifted, paired with ``c``;
    * the vector-field Jacobi identity (a THEOREM) on ``(X, θa, θb)``
      paired with ``c``.

    Returns ``[ZeroCandidate]`` (:mod:`jacopy.proof.zero_span`), one sign
    per seed, a seed met twice taken once, labels built from ROLES (which
    lift vector, which ordered pair of forms, which paired form, family,
    lift), never from names. Every record is DERIVED by the engine
    (:mod:`jacopy.proof.instances`): the FI families from the declared rule
    fired at the one bracket ``[θa, θb]`` (absent when ``N`` does not
    declare the FI on ``engine``), the vector-field Jacobi identity by
    agreement on a certified generic function; each replays and names what
    it rests on."""
    import itertools

    from jacopy.core.pairing import Pairing
    from jacopy.central.tangent.lie_bracket import LieBracketZeroDefinition
    from jacopy.central.tangent.tangent_expansion import tangent_engine
    from jacopy.packages.drinfeld.tilde_calculus import (
        NambuMorphismDeclaration,
        _cite_fi_instances,
        _fi_rule,
        _p1_deep_instances,
        fi_composed_face,
        instance_candidate,
    )
    from jacopy.packages.drinfeld.twist import r_twist
    from jacopy.packages.poisson.koszul_jacobi import _InstanceOf
    from jacopy.central.calculus.bracket_calculus import SlotZeroDefinition
    from jacopy.proof.instances import proved
    from jacopy.proof.result import certified_chain
    from jacopy.proof.theorems import TheoremDefinition
    from jacopy.proof.strategies import AgreementOnGenerators
    from jacopy.proof.validity import GenericFunctions

    seen = set()
    fi = _fi_rule(engine, N)
    bracket_zero = [r for r in engine.definitions if isinstance(r, LieBracketZeroDefinition)]

    def cands(tag, zero, lifts, extra=()):
        out = []
        for ltag, seed in lifts:
            cand = instance_candidate(engine, registry, f"{tag}{ltag}", seed, (zero,), extra=extra, seen=seen)
            if cand is not None:
                out.append(cand)
        return out

    deep = []
    pairs = list(itertools.permutations(range(len(forms3)), 2))
    for xi, X in enumerate(vectors):
        for ai, bi in pairs:
            a, b = forms3[ai], forms3[bi]
            role = f"X{xi}:({ai},{bi}):"
            _cite_fi_instances(engine, N, a, b, X, h, registry)
            for c in forms3:
                _cite_fi_instances(
                    engine, N, a, b, X, Pairing(c, X), registry
                )
            deep.extend(
                _p1_deep_instances(engine, N, a, b, X, h, registry, role=role, seen=seen)
            )
            Pa, Pb = N.sharp_vf(a), N.sharp_vf(b)
            R = r_twist(N, a, b)
            # the declared FI as the vector R′(a,b) = [θa,θb] − θ[a,b]_θ = 0
            r_zero = None if fi is None else proved(
                "declared FI: R′(a,b) = [θa,θb] − θ[a,b]_θ = 0", R, Integer(0),
                [_InstanceOf(fi, lie_bracket(Pa, Pb))], registry=registry, source=NambuMorphismDeclaration.source)
            # the vector-field Jacobi identity on (X, θa, θb): a theorem, by
            # agreement on a certified generic function (an object equality)
            JV = Sum(
                lie_bracket(X, lie_bracket(Pa, Pb)),
                Neg(lie_bracket(lie_bracket(X, Pa), Pb)),
                Neg(lie_bracket(Pa, lie_bracket(X, Pb))),
            )
            jv_zero = Theorem(
                name="vector-field Jacobi identity on (X, θa, θb)", statement="vector-field Jacobi identity = 0",
                lhs=JV, rhs=Integer(0), generality="instance",
                proof=certified_chain(AgreementOnGenerators(GenericFunctions(avoid=(JV,), registry=registry)),
                                      JV, Integer(0), registry=registry, engine=tangent_engine(registry=registry)),
            ).with_structural_requires(registry)
            for ci, c in enumerate(forms3):
                role_c = f"{role}c{ci}:"
                # FI on the exact form d⟨c,X⟩: the composed-action face on ⟨c,X⟩
                face = fi_composed_face(engine, N, a, b, Pairing(c, X), registry)
                if face is not None:
                    S, zero = face
                    deep += cands(role_c + "fiexact_pair", zero, (("", S), ("_d", d(S)), ("_X", Act(X, S))))
                if r_zero is not None:
                    deep += cands(role_c + "rprime_pair", r_zero,
                                  (("", Pairing(c, lie_bracket(X, R))), ("_flat", Pairing(c, R))),
                                  extra=bracket_zero)
                # paired with c by citation alone (no declaration in that engine: the declared FI
                # would rewrite [θa,θb] inside JV first)
                pair_zero = proved("vector-field Jacobi identity on (X, θa, θb), paired", Pairing(c, JV),
                                   Integer(0), [TheoremDefinition(jv_zero), SlotZeroDefinition()], registry=registry)
                deep += cands(role_c + "vfjacobi_pair", pair_zero, (("", Pairing(c, JV)),))
    return deep


#: [C'1] (Leibniz-Jacobi of a Dorfman bracket, Uchino Remark 2.3) for the
#: Poisson-generalized double of Watamura et al. §2.2 (that locator
#: is unverified)
THETA_JACOBI_SOURCE = (
    cite("Uchino2002", "Remark 2.3, axiom [C'1]"),
    cite("AsakawaMurakiSasaWatamura2015", "Section 2.2"),
)


@prover()
def prove_theta_jacobi(
    N: NambuPoissonStructure,
    U: Expr,
    omega: Expr,
    V: Expr,
    eta: Expr,
    W: Expr,
    zeta: Expr,
    h: Expr,
    X: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
    declare_poisson: bool = True,
    max_rounds: int = 15,
) -> Tuple[ProofResult, ProofResult]:
    """[C'1] for the Poisson generalized double ``(TM)₀ ⊕ (T*M)_θ``:
    the Leibniz–Jacobi identity

        [x,[y,z]]_{D,θ} = [[x,y]_{D,θ}, z]_{D,θ} + [y,[x,z]_{D,θ}]_{D,θ}

    component-wise — the VECTOR component probed on ``h`` (it is the
    Dorfman-type Jacobi of the tilde calculus ``(ℒ̃, ι̃, d̃)``, i.e. the
    (D.5)–(D.7) family), the FORM component evaluated on ``X`` (the
    Koszul Jacobi identity in the Nambu language) — under the DECLARED
    Poisson condition, by THE zero combination
    (:func:`jacopy.proof.zero_span.prove_zero_by_span`: exact ℚ-linear
    solve, chain replayed by the kernel) of the instance families of
    :func:`_theta_jacobi_instances`, whose records the engine derives
    (:mod:`jacopy.proof.instances`; the requirements name the declared
    fundamental identity) — CLOSED. Honest fail without the
    declaration. Returns ``(vector_result, form_result)`` (one goal per
    component; a component no combination closes is its RESIDUAL, the
    reason naming the candidates). ``max_rounds`` is kept for the
    signature (the solve has no rounds)."""
    from jacopy.core.pairing import Pairing
    from jacopy.proof.zero_span import prove_zero_by_span

    del max_rounds

    _require_poisson(N)
    x, y, z = (U, omega), (V, eta), (W, zeta)

    def B(p, q):
        return theta_dorfman(N, *p, *q)

    Jv = Sum(
        B(x, B(y, z))[0],
        Neg(B(B(x, y), z)[0]),
        Neg(B(y, B(x, z))[0]),
    )
    Jf = Sum(
        B(x, B(y, z))[1],
        Neg(B(B(x, y), z)[1]),
        Neg(B(y, B(x, z))[1]),
    )
    nodes = (
        (Act(Jv, h), "vector component on the probe", (U, V, W)),
        (Pairing(Jf, X), "form component on the evaluation vector", (X,)),
    )
    if not declare_poisson:
        engine = nambu_tilde_engine(N, registry, declare_fi=False)
        residual = _normalize(engine, nodes[1][0], registry)
        raise ProofFailure(
            "the Leibniz-Jacobi identity of (TM)₀ ⊕ (T*M)_θ needs the "
            "declared Poisson condition; residual "
            + residual._repr_inner()[:140]
        )
    statement = (
        "[x,[y,z]] = [[x,y],z] + [y,[x,z]] for the tilde-Dorfman "
        "bracket of (TM)₀ ⊕ (T*M)_θ ([C'1]; vector component = the "
        "tilde-calculus Jacobi, form component = the Koszul Jacobi) "
        "under the declared Poisson condition"
    )
    out = []
    # one goal per component (J-019): the vector component on the probe
    # ``h`` and the form component on ``X``, each its own record
    for (node, label, lifts), suffix in zip(nodes, ("", "_form")):
        engine = nambu_tilde_engine(N, registry, declare_fi=True)
        instances = _theta_jacobi_instances(
            engine, N, (omega, eta, zeta), lifts, h, registry
        )
        result, _solution = prove_zero_by_span(node, instances, engine=engine, registry=registry)
        if result.status not in ("CLOSED", "UNVERIFIED"):
            out.append(result)
            continue
        chain = result.chain
        theorem = Theorem(
            name="poisson_generalized_leibniz_jacobi" + suffix,
            statement=statement + ("" if not suffix else f" [component 2: {label}]"),
            lhs=node,
            rhs=Integer(0),
            proof=chain,
            generality="generic-function",
            from_axioms=(
                "declared Poisson condition (FI instances: composed-action, "
                "exact-form, R′-lift faces)",
                "vector-field Jacobi identity (theorem instances)",
                "tilde-Dorfman + Koszul/tilde calculus definitions",
            ),
            notes="directive 14f / Watamura §2.2 — [C'1] closed 2026-09-10",
            source=THETA_JACOBI_SOURCE,
        ).with_structural_requires(registry)
        out.append(certify(Goal(node, Integer(0)), chain, registry=registry, theorem=theorem))
    return tuple(out)

@prover()
def prove_theta_d_pairing_value(
    N: NambuPoissonStructure,
    U: Expr,
    omega: Expr,
    h: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> ProofResult:
    """The Uchino Remark 1 normalization of the θ-coboundary:

    ``⟨D_θh, x⟩₊ = ½·ρ(x)(h)``

    — ``D_θh`` is pure-vector ``½(−θ♯dh)``, its pairing with the
    form leg ``ω`` reproduces (bivector antisymmetry) half the
    (2.6) anchor action ``½(θ♯ω)(h)``. Ties the θ-double to the
    abstract axiomatics of :mod:`courant_axioms`."""
    _require_poisson(N)
    engine = nambu_tilde_engine(N, registry, declare_fi=False)
    D_vec, D_form = d_operator_theta(N, h)
    lhs = canonical_pairing(D_vec, D_form, U, omega)
    rhs = Product(
        Rational(1, 2), Act(theta_anchor(N, U, omega), h)
    )
    return _zero_theorem(
        "poisson_generalized_d_pairing",
        "⟨D_θh, x⟩₊ = ½ρ(x)(h) on (TM)₀ ⊕ (T*M)_θ (Uchino Rem 1 "
        "normalization; 7.A cross-check)",
        [Sum(lhs, Neg(rhs))],
        engine,
        registry,
        from_axioms=(
            "D_θ + pairing + (2.6) anchor definitions",
            "bivector antisymmetry",
        ),
        notes="directive 14f; Uchino (2002) Remark 1",
        labels=(
            "pairing value normalizes to the anchor action",
        ),
        source=cite("Uchino2002", "Remark 1"),
    )[0]



# ------------------------------------------------------------------ #
# Sharp-pairing canonicalization (the [C'5] closure)                 #
# ------------------------------------------------------------------ #
#
# One scalar, three faces: θ(a, b) = ⟨b, θ♯a⟩ = −⟨a, θ♯b⟩ (the
# defining relation of the sharp plus bivector antisymmetry). The
# canonical representative, oriented so the three rules below are
# jointly TERMINATING (each strictly reduces in a well-founded
# order: MultiEval → Pairing for non-exact slots; Pairing →
# MultiEval when the sharp slot is exact; sharp always on the
# smaller-repr argument):
#
# * both slots non-exact  → ⟨larger, θ♯smaller⟩ (Pairing form),
# * a slot exact          → θ(dh, b) (MultiEval form — the sharp
#   ACTION's own canonical output, so no cycle with it).
#
# An earlier revision oriented the side-swap the WRONG way and
# cycled against the unfold; the fix is the orientation, not a
# deeper confluence obstacle.


class ThetaUnfoldDefinition(Definition):
    """``θ(a, b) → ⟨b, θ♯a⟩`` when BOTH slots are non-exact."""

    anchor = MultiEval

    def __init__(self, N: NambuPoissonStructure) -> None:
        self._N = N
        self.name = (
            "sharp-pairing canonical (unfold): "
            "θ(a,b) = ⟨b, θ♯a⟩ (both slots non-exact)"
        )

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr)

    def _matches_shape(self, expr: Expr) -> bool:
        from jacopy.packages.poisson.showcase import is_exact_form

        return (
            isinstance(expr, MultiEval)
            and _same_value(expr.head, self._N.pi)
            and expr.arity == 2
            and not is_exact_form(expr.args[0])
            and not is_exact_form(expr.args[1])
        )

    def rewrite(self, expr: Expr) -> Expr:
        from jacopy.core.pairing import Pairing

        a, b = expr.args
        return Pairing(b, self._N.sharp_vf(a))


class SharpPairingExactFoldDefinition(Definition):
    """``⟨b, θ♯dh⟩ → θ(dh, b)`` — an EXACT sharp slot folds back to
    the MultiEval face (the sharp action's canonical form)."""

    def __init__(self, N: NambuPoissonStructure) -> None:
        from jacopy.packages.poisson.nambu import NambuSharpVF

        self._N = N
        self._sharp_cls = NambuSharpVF
        self.anchor = __import__(
            "jacopy.core.pairing", fromlist=["Pairing"]
        ).Pairing
        self.name = (
            "sharp-pairing canonical (exact fold): "
            "⟨b, θ♯dh⟩ = θ(dh, b)"
        )

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr)

    def _matches_shape(self, expr: Expr) -> bool:
        from jacopy.core.pairing import Pairing
        from jacopy.packages.poisson.core import pairing_roles

        return isinstance(expr, Pairing) and pairing_roles(expr, self._exact_sharp) is not None  # by ROLE

    def _exact_sharp(self, x) -> bool:
        from jacopy.packages.poisson.showcase import is_exact_form

        return isinstance(x, self._sharp_cls) and _same_value(x.pi, self._N.pi) and is_exact_form(x.omega)

    def rewrite(self, expr: Expr) -> Expr:
        from jacopy.packages.poisson.core import pairing_roles

        sharp, b, _ = pairing_roles(expr, self._exact_sharp)
        return MultiEval(
            self._N.pi,
            sharp.omega,
            b,
            alternating=True,
            slot_kind="covector",
        )


class SharpPairingSideDefinition(Definition):
    """``⟨a, θ♯b⟩ → −⟨b, θ♯a⟩`` when the sharp carries the
    LARGER-repr argument (bivector antisymmetry; matches the unfold
    output, so jointly terminating)."""

    def __init__(self, N: NambuPoissonStructure) -> None:
        from jacopy.core.pairing import Pairing
        from jacopy.packages.poisson.nambu import NambuSharpVF

        self._N = N
        self._sharp_cls = NambuSharpVF
        self.anchor = Pairing
        self.name = (
            "sharp-pairing canonical (side): "
            "⟨a, θ♯b⟩ = −⟨b, θ♯a⟩ (sharp on the smaller)"
        )

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr)

    def _matches_shape(self, expr: Expr) -> bool:
        from jacopy.core.pairing import Pairing
        from jacopy.packages.poisson.showcase import is_exact_form

        from jacopy.packages.poisson.core import pairing_roles

        roles = pairing_roles(expr, self._sharp) if isinstance(expr, Pairing) else None  # by ROLE
        if roles is None:
            return False
        sharp, a, _ = roles
        return (
            not is_exact_form(sharp.omega)
            and not is_exact_form(a)
            and precedes(a, sharp.omega)  # THE structural order (jacopy.core.order)
        )

    def _sharp(self, x) -> bool:
        return isinstance(x, self._sharp_cls) and _same_value(x.pi, self._N.pi)

    def rewrite(self, expr: Expr) -> Expr:
        from jacopy.packages.poisson.core import pairing_roles

        sharp, a, pair = pairing_roles(expr, self._sharp)
        return Neg(pair(self._N.sharp_vf(a), sharp.omega))


def _invariance_engine(N, registry, *, declare_poisson: bool):
    from jacopy.central.calculus import (
        ActExpansionDefinition,
        MultiEvalArgLinearityDefinition,
    )
    from jacopy.central.tangent.lie_bracket import (
        LieBracketLeibnizDefinition,
    )
    from jacopy.packages.drinfeld.tilde_calculus import (
        InteriorAnticommuteDefinition,
        LieIotaCommutatorDefinition,
        NambuMorphismDeclaration,
    )
    from jacopy.packages.drinfeld.twist import twist_engine

    engine = twist_engine(N, registry)
    engine.register(LieIotaCommutatorDefinition())
    engine.register(InteriorAnticommuteDefinition())
    if declare_poisson:
        engine.register(NambuMorphismDeclaration(N))
    engine.register(ActExpansionDefinition(registry))
    engine.register(MultiEvalArgLinearityDefinition(registry))
    engine.register(LieBracketLeibnizDefinition(registry))
    engine.register(ThetaUnfoldDefinition(N))
    engine.register(SharpPairingExactFoldDefinition(N))
    engine.register(SharpPairingSideDefinition(N))
    return engine


@prover()
def prove_theta_invariance(
    N: NambuPoissonStructure,
    U: Expr,
    omega: Expr,
    V: Expr,
    eta: Expr,
    W: Expr,
    zeta: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
    declare_poisson: bool = True,
) -> ProofResult:
    """[C'5] for the Poisson generalized double:

    ``ρ(x)⟨y, z⟩₊ = ⟨x∘_θ y, z⟩₊ + ⟨y, x∘_θ z⟩₊``

    with the (2.6) anchor ``ρ(x) = θ♯ω`` acting on the scalar
    pairing — CLOSED: the key ingredient is a
    consistent canonical representative for the three faces
    ``θ(a,b) = ⟨b,θ♯a⟩ = −⟨a,θ♯b⟩`` of the sharp-pairing scalar.
    With the exact-oriented canonicalization triple above the
    invariance defect normalizes to literal 0 outright (the earlier
    'diagnosed open' status came from a wrongly-oriented side rule
    that cycled — the orientation, not confluence, was the
    obstacle)."""
    _require_poisson(N)
    engine = _invariance_engine(
        N, registry, declare_poisson=declare_poisson
    )
    lhs = Act(
        theta_anchor(N, U, omega),
        canonical_pairing(V, eta, W, zeta),
    )
    xy_vec, xy_form = theta_dorfman(N, U, omega, V, eta)
    xz_vec, xz_form = theta_dorfman(N, U, omega, W, zeta)
    rhs = Sum(
        canonical_pairing(xy_vec, xy_form, W, zeta),
        canonical_pairing(V, eta, xz_vec, xz_form),
    )
    return _zero_theorem(
        "poisson_generalized_invariance",
        "ρ(x)⟨y,z⟩₊ = ⟨x∘_θ y, z⟩₊ + ⟨y, x∘_θ z⟩₊ on "
        "(TM)₀ ⊕ (T*M)_θ ([C'5], (2.6) anchor ρ = θ♯ω)",
        [Sum(lhs, Neg(rhs))],
        engine,
        registry,
        from_axioms=(
            "tilde-Dorfman + canonical pairing definitions",
            "Cartan + Koszul/tilde calculus",
            "sharp-pairing canonicalization (definitional: "
            "θ(a,b) = ⟨b,θ♯a⟩ + bivector antisymmetry)",
        )
        + (
            ("declared Poisson condition",)
            if declare_poisson
            else ()
        ),
        notes=(
            "directive 14f.i / Watamura §2 — the 14f.i deferral CLOSES"
        ),
        labels=("invariance defect normalizes to 0",),
    )[0]
