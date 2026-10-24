"""Phase 7.B.2c — the R-twisted tilde-Dorfman bracket (PDF item
14f.iii, Watamura R-flux): the dual of the H-twist on the Poisson
generalized double, with the anchor-defect structural theorem."""

import pytest

from jacopy.algebra.derivation import Act
from jacopy.core.expr import Integer, Neg, Sum
from jacopy.core.registry import PropertyRegistry
from jacopy.central.objects import (
    PVector,
    forms,
    functions,
    vector_fields,
)
from jacopy.packages.generalized.poisson_generalized import (
    poisson_base,
)
from jacopy.packages.generalized.r_twisted import (
    prove_derived_r_vanishes_under_poisson,
    prove_r_twisted_anchor_morphism,
    prove_r_twisted_courant_relation,
    prove_r_twisted_right_leibniz,
    prove_r_twisted_symmetric_part,
    r_term,
    r_twisted_theta_dorfman,
)
from jacopy.proof.strategies import ProofFailure


@pytest.fixture()
def setup():
    reg = PropertyRegistry()
    f, h = functions("f h", registry=reg)
    om, et = forms("ω η", degree=1)
    U, V = vector_fields("U V")
    return reg, f, h, om, et, U, V, poisson_base(), PVector(
        "R", degree=3
    )


def test_r_term_lands_in_vector_component(setup):
    reg, f, h, om, et, U, V, N, R = setup
    from jacopy.packages.generalized.poisson_generalized import (
        theta_dorfman,
    )

    vec_r, form_r = r_twisted_theta_dorfman(N, R, U, om, V, et)
    vec0, form0 = theta_dorfman(N, U, om, V, et)
    assert form_r == form0
    assert vec_r == Sum(vec0, r_term(R, om, et))


def test_r_twisted_right_leibniz_c3(setup):
    reg, f, h, om, et, U, V, N, R = setup
    _res = prove_r_twisted_right_leibniz(
        N, R, U, om, V, et, f, registry=reg
    )
    chain, thm = _res.require(), _res.theorem
    assert "[C'3]" in thm.statement


def test_r_twisted_symmetric_part_c4(setup):
    reg, f, h, om, et, U, V, N, R = setup
    _res = prove_r_twisted_symmetric_part(
        N, R, U, om, V, et, registry=reg
    )
    chain, thm = _res.require(), _res.theorem
    assert "does not change D_θ" in thm.statement


def test_r_term_is_in_the_anchor_kernel(setup):
    # Corrected structural theorem (2026-09-09 audit, finding 2):
    # the vector-valued R-term lies in ker ρ (the (2.6) anchor
    # reads only the form slot), so the anchor morphism SURVIVES
    # the R-twist — as in Watamura §3.
    reg, f, h, om, et, U, V, N, R = setup
    chain = prove_r_twisted_anchor_morphism(
        N, R, U, om, V, et, h, registry=reg
    ).require()
    assert chain.steps


def test_r_twisted_anchor_morphism_needs_poisson(setup):
    reg, f, h, om, et, U, V, N, R = setup
    with pytest.raises(ProofFailure):
        prove_r_twisted_anchor_morphism(
            N, R, U, om, V, et, h,
            registry=reg,
            declare_poisson=False,
        ).require()


def test_derived_r_vanishes_under_poisson(setup):
    reg, f, h, om, et, U, V, N, R = setup
    _res = prove_derived_r_vanishes_under_poisson(
        N, om, et, registry=reg
    )
    chain, thm = _res.require(), _res.theorem
    assert "R′" in thm.statement


def test_r_twisted_courant_relation(setup):
    reg, f, h, om, et, U, V, N, R = setup
    results = prove_r_twisted_courant_relation(
        N, R, U, om, V, et, registry=reg
    )
    assert all(r.status == "CLOSED" for r in results)
    assert len(results) == 2  # one goal per component (J-019)


def test_r_twisted_jacobi_defect_is_dtheta_r(setup):
    # The R-side Ševera theorem (2026-09-10): J_R − J_θ = (ι̃ι̃ι̃ d_θR, 0),
    # declaration-free — any bivector, any trivector.
    from jacopy.central.objects import vector_fields as _vf
    from jacopy.packages.generalized.r_twisted import (
        prove_r_twisted_jacobi_defect_is_dtheta_r,
    )

    reg, f, h, om, et, U, V, N, R = setup
    (W,) = _vf("W")
    (ze,) = forms("ζ", degree=1)
    results = prove_r_twisted_jacobi_defect_is_dtheta_r(
        N, R, U, om, V, et, W, ze, h, registry=reg
    )
    # vector + form components: one goal each (J-019), recorded normalizations
    assert len(results) == 2
    assert all(r.status == "CLOSED" for r in results)
    assert all("d_θR = 0" in r.theorem.statement for r in results)
    assert not any(a.startswith("declared") for r in results for a in r.theorem.from_axioms)


def test_r_twisted_jacobi_under_declared_closure(setup):
    from jacopy.central.objects import vector_fields as _vf
    from jacopy.packages.generalized.r_twisted import prove_r_twisted_jacobi

    reg, f, h, om, et, U, V, N, R = setup
    W, X = _vf("W X")
    (ze,) = forms("ζ", degree=1)
    vec_res, form_res = prove_r_twisted_jacobi(
        N, R, U, om, V, et, W, ze, h, X, registry=reg
    )
    # a narrative route (hand-built combination steps): UNVERIFIED
    assert vec_res.status == "UNVERIFIED" and form_res.status == "UNVERIFIED"
    chain, thm = vec_res.chain, vec_res.theorem
    rules = [s.rule for s in chain.steps]
    assert any("declared closure d_θR = 0" in r for r in rules)
    assert any("CITED" in a for a in thm.from_axioms)


def test_r_twisted_jacobi_records_the_jacobiator_as_target(setup):
    # F5 (2026-09-10 audit): lhs is J_R(h) itself, rhs 0; the chain
    # carries the defect theorem, the declared closure instance and
    # the cited [C'1] components with their real before/after.
    from jacopy.central.objects import vector_fields as _vf
    from jacopy.packages.generalized.r_twisted import prove_r_twisted_jacobi

    reg, f, h, om, et, U, V, N, R = setup
    W, X = _vf("W X")
    (ze,) = forms("ζ", degree=1)
    vec_res, form_res = prove_r_twisted_jacobi(
        N, R, U, om, V, et, W, ze, h, X, registry=reg
    )
    chain, thm = vec_res.chain, vec_res.theorem
    x, y, z = (U, om), (V, et), (W, ze)
    B = lambda a, b: r_twisted_theta_dorfman(N, R, *a, *b)  # noqa: E731
    target = Act(
        Sum(B(x, B(y, z))[0], Neg(B(B(x, y), z)[0]), Neg(B(y, B(x, z))[0])),
        h,
    )
    assert thm.lhs == target and thm.rhs == Integer(0)
    # the vector component's three steps + the recorded simplification of
    # the zeros they leave (the form component is its own result, J-019)
    assert len(chain.steps) == 4 and chain.steps[3].rule == "simplify"
    assert len(form_res.chain.steps) == 2
    assert chain.steps[0].before == target
    assert chain.steps[0].children  # the defect sub-proof is attached
    assert chain.steps[2].before != Integer(0)  # [C'1] cited on J_θ(h), not 0→0
