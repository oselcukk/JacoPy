"""Phase 7.B — the standard Courant algebroid on TM ⊕ T*M (PDF item
14b-d): the Dorfman bracket's remaining Courant axioms, the Courant
(skew) bracket, the Dorfman↔Courant relation, and the full LWX list
concretely (the [C1] DT-Jacobi included)."""

import pytest

from jacopy.core.expr import Integer, Product, Rational
from jacopy.core.registry import PropertyRegistry
from jacopy.central.objects import forms, functions, vector_fields
from jacopy.central.tangent.exterior import d
from jacopy.packages.generalized.standard_courant import (
    courant_bracket_std,
    d_operator_std,
    prove_anchor_morphism_std,
    prove_courant_c3_lwx_std,
    prove_courant_dorfman_relation,
    prove_courant_jacobi_dt_std,
    prove_courant_skew_std,
    prove_dorfman_invariance_std,
)


@pytest.fixture()
def setup():
    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    om, et, ze = forms("ω η ζ", degree=1)
    U, V, W = vector_fields("U V W")
    (X,) = vector_fields("X")
    return reg, f, om, et, ze, U, V, W, X


def test_d_operator_is_half_d(setup):
    reg, f, *_ = setup
    vec, form = d_operator_std(f)
    assert vec == Integer(0)
    assert form == Product(Rational(1, 2), d(f))


def test_anchor_morphism_c2(setup):
    reg, f, om, et, ze, U, V, W, X = setup
    res = prove_anchor_morphism_std(
        U, om, V, et, registry=reg
    )
    # the recorded engine normalization (no hand step)
    assert res.status == "CLOSED"
    assert res.theorem.lhs == res.goal.lhs


def test_dorfman_invariance_c5(setup):
    reg, f, om, et, ze, U, V, W, X = setup
    res = prove_dorfman_invariance_std(
        U, om, V, et, W, ze, registry=reg
    )
    assert res.status == "CLOSED"
    assert "[C'5]" in res.theorem.statement


def test_courant_dorfman_relation(setup):
    reg, f, om, et, ze, U, V, W, X = setup
    results = prove_courant_dorfman_relation(
        U, om, V, et, registry=reg
    )
    # vector + form components: one goal each (J-019)
    assert len(results) == 2
    assert all(r.status == "CLOSED" for r in results)
    assert all(r.theorem.lhs == r.goal.lhs for r in results)


def test_courant_skew(setup):
    reg, f, om, et, ze, U, V, W, X = setup
    results = prove_courant_skew_std(U, om, V, et, registry=reg)
    assert len(results) == 2
    assert all(r.status == "CLOSED" for r in results)


def test_courant_c3_lwx(setup):
    reg, f, om, et, ze, U, V, W, X = setup
    vec_res, form_res = prove_courant_c3_lwx_std(
        U, om, V, et, f, registry=reg
    )
    assert vec_res.status == "CLOSED" and form_res.status == "CLOSED"
    assert "LWX [C3]" in vec_res.theorem.statement
    assert "LWX [C3]" in form_res.theorem.statement


def test_courant_jacobi_dt(setup):
    reg, f, om, et, ze, U, V, W, X = setup
    vec_res, form_res = prove_courant_jacobi_dt_std(
        U, om, V, et, W, ze, f, (X,), registry=reg
    )
    # the vector component's probe closes on its own goal
    assert vec_res.status == "CLOSED"
    # closes through cited VF-Jacobi identities (the repair loop)
    assert form_res.status == "CLOSED"
    assert len(form_res.lemmas) >= 1
    assert len(form_res.chain.steps) > 100
