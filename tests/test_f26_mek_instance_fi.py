"""K-SAG F26 MEK-instance: an instance of an identity is DERIVED by the engine, never stamped.

A builder says WHICH identity and WHICH arguments; the instance record comes from library producers
(:mod:`jacopy.proof.instances`) and THE kernel replays it, so the builder's verdict is CLOSED and its
requirements name the declaration by the declaration rule's own name. A structure that does not declare the
identity yields no instance (no CLOSED by any route); a face the derivation does not reach is not forced.

This file: the declared fundamental identity (tilde calculus (D.5)-(D.7), the p = 1 s-bridge, the θ-double
families). ``[π,π]_SN = 0`` and ``dω = 0``: ``test_f26_mek_instance_declared_faces.py``.
"""

from __future__ import annotations

import os

import pytest

from jacopy.core.expr import Integer, Neg, Sum
from jacopy.core.registry import PropertyRegistry
from jacopy.algebra.derivation import Act
from jacopy.central.objects import forms, functions, vector_fields
from jacopy.proof.strategies import ProofFailure

NAMINGS = [("ωc ηc", "W"), ("kedi kopek", "Tilki")]


def _nambu(p, names, declare=True):
    from jacopy.packages.poisson.nambu import nambu_structure

    reg = PropertyRegistry()
    f, h = functions("f h", registry=reg)
    (W,) = vector_fields(names[1])
    om, et = forms(names[0], degree=p)
    N = nambu_structure(p=p)
    if declare:
        N = N.with_declarations("fundamental-identity")
    return reg, f, h, W, om, et, N


def _declaration_named(result, text):
    return any(text in getattr(a, "name", "") for a in result.requires)


# ---------------------------------------------------------------------------------------------- #
# the declared fundamental identity                                                              #
# ---------------------------------------------------------------------------------------------- #


@pytest.mark.parametrize("names", NAMINGS)
def test_fi_composed_face_is_derived_and_replays(names):
    import jacopy.packages.drinfeld.tilde_calculus as tc

    reg, f, h, W, om, et, N = _nambu(2, names)
    engine = tc._tilde_engine(N, reg)
    S, zero = tc.fi_composed_face(engine, N, om, et, Act(W, h), reg)
    assert zero.lhs == S and zero.rhs == Integer(0)
    assert zero.chain_replayed and not zero.legacy
    assert any("declared FI (bracket morphism)" in a.name for a in zero.requires)


@pytest.mark.parametrize("names", NAMINGS)
def test_no_declaration_no_instance(names):
    import jacopy.packages.drinfeld.tilde_calculus as tc

    reg, f, h, W, om, et, N = _nambu(2, names, declare=False)
    engine = tc._tilde_engine(N, reg)
    assert tc.fi_composed_face(engine, N, om, et, h, reg) is None
    before = len(engine.definitions)
    tc._cite_fi_instances(engine, N, om, et, W, h, reg)
    assert len(engine.definitions) == before  # nothing registered: no hand-built record either


@pytest.mark.parametrize("names", NAMINGS)
def test_fi_instance_records_cited_without_legacy(names):
    import jacopy.packages.drinfeld.tilde_calculus as tc
    from jacopy.proof.theorems import TheoremDefinition

    reg, f, h, W, om, et, N = _nambu(2, names)
    engine = tc._tilde_engine(N, reg)
    before = len(engine.definitions)
    tc._cite_fi_instances(engine, N, om, et, W, h, reg)
    added = [r for r in engine.definitions[before:] if isinstance(r, TheoremDefinition)]
    assert len(added) == 8
    for r in added:
        assert not r.allow_legacy and not r.unverified
        assert r.theorem.chain_replayed and not r.theorem.legacy


@pytest.mark.parametrize("names", NAMINGS)
@pytest.mark.parametrize("cond", [1, 2, 3])
def test_tilde_calculus_conditions_close_at_p2(names, cond):
    import jacopy.packages.drinfeld.tilde_calculus as tc

    reg, f, h, W, om, et, N = _nambu(2, names, declare=False)
    prover = {1: tc.prove_tilde_calculus_condition_one, 2: tc.prove_tilde_calculus_condition_two,
              3: tc.prove_tilde_calculus_condition_three}[cond]
    res = prover(N, om, et, W, f, h, registry=reg)
    assert res.status == "CLOSED", res.summary()
    assert _declaration_named(res, "declared FI (bracket morphism)")
    assert not any(getattr(a, "legacy", False) for a in res.requires)


def test_tilde_condition_one_closes_at_p1():
    import jacopy.packages.drinfeld.tilde_calculus as tc

    reg, f, h, W, om, et, N = _nambu(1, NAMINGS[0], declare=False)
    res = tc.prove_tilde_calculus_condition_one(N, om, et, W, f, h, registry=reg)
    assert res.status == "CLOSED", res.summary()


@pytest.mark.skipif(not os.environ.get("JACOPY_RUN_SLOW"), reason="~40 s each; set JACOPY_RUN_SLOW=1")
@pytest.mark.parametrize("cond", [2, 3])
def test_tilde_conditions_two_three_close_at_p1(cond):
    """The p = 1 deep instances: the s-bridge (definitions, no declaration) and the FI on W(h), derived."""
    import jacopy.packages.drinfeld.tilde_calculus as tc

    reg, f, h, W, om, et, N = _nambu(1, NAMINGS[0], declare=False)
    prover = {2: tc.prove_tilde_calculus_condition_two, 3: tc.prove_tilde_calculus_condition_three}[cond]
    res = prover(N, om, et, W, f, h, registry=reg)
    assert res.status == "CLOSED", res.summary()


@pytest.mark.parametrize("names", NAMINGS)
def test_s_bridge_rests_on_no_declaration(names):
    import jacopy.packages.drinfeld.tilde_calculus as tc

    reg, f, h, W, om, et, N = _nambu(1, names, declare=False)
    engine = tc._tilde_engine(N, reg)
    D, zero = tc.s_bridge(engine, N, om, et, W, reg)
    assert zero.chain_replayed and not zero.legacy
    assert not any(a.kind == "declared" for a in zero.requires)


# ---------------------------------------------------------------------------------------------- #
# wrong twins: a seed that is not the instance is never accounted for                            #
# ---------------------------------------------------------------------------------------------- #


def _fi_twins(N, om, et, W, h):
    from jacopy.packages.poisson.nambu import nambu_koszul_bracket

    Pw, Pe = N.sharp_vf(om), N.sharp_vf(et)
    kos = N.sharp_vf(nambu_koszul_bracket(N, om, et))
    kos_swapped = N.sharp_vf(nambu_koszul_bracket(N, et, om))
    a, b, c = Act(Pw, Act(Pe, h)), Act(Pe, Act(Pw, h)), Act(kos, h)
    return [
        ("sign of the Koszul leg", Sum(a, Neg(b), c)),
        ("sign of the second composite", Sum(a, b, Neg(c))),
        ("missing composite", Sum(a, Neg(c))),
        ("Koszul arguments swapped", Sum(a, Neg(b), Neg(Act(kos_swapped, h)))),
        ("doubled leg", Sum(a, a, Neg(b), Neg(c))),
        ("other scalar in one leg", Sum(a, Neg(b), Neg(Act(kos, Act(W, h))))),
    ]


@pytest.mark.parametrize("names", NAMINGS)
def test_wrong_twins_are_not_derived(names):
    import jacopy.packages.drinfeld.tilde_calculus as tc
    from jacopy.proof.instances import zero_in_face

    reg, f, h, W, om, et, N = _nambu(2, names)
    engine = tc._tilde_engine(N, reg)
    _S, zero = tc.fi_composed_face(engine, N, om, et, h, reg)
    for what, seed in _fi_twins(N, om, et, W, h):
        with pytest.raises(ProofFailure):
            zero_in_face(what, seed, [zero], engine=engine, registry=reg)


def test_tampered_record_is_not_replayed():
    import dataclasses

    import jacopy.packages.drinfeld.tilde_calculus as tc
    from jacopy.proof.theorems import Theorem

    reg, f, h, W, om, et, N = _nambu(2, NAMINGS[0])
    engine = tc._tilde_engine(N, reg)
    S, zero = tc.fi_composed_face(engine, N, om, et, h, reg)
    forged = Theorem(name="forged", statement="forged", lhs=Sum(S, Act(W, h)), rhs=Integer(0), proof=zero.proof,
                     generality="instance").with_structural_requires(reg)
    assert not forged.chain_replayed


def test_tilde_without_fi_declaration_does_not_close():
    import jacopy.packages.drinfeld.tilde_calculus as tc

    reg, f, h, W, om, et, N = _nambu(2, NAMINGS[0], declare=False)
    with pytest.raises(ProofFailure):
        tc.prove_tilde_calculus_condition_one(N, om, et, W, f, h, registry=reg, declare_fi=False).require()
