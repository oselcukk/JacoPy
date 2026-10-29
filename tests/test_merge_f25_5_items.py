"""Merge items of K-SAG F25-4 that join two lanes' work (merge round 5).

Each test pins one join: the second lane's site now asks the first lane's
single source, and a wrong fix (the old local copy back) turns it red.
"""
from __future__ import annotations

import pytest

from jacopy.central.objects import PVector, Tensor, forms, functions, vector_fields
from jacopy.core.expr import Integer
from jacopy.core.registry import PropertyRegistry


# --------------------------------------------------------------------------- #
# lanes T5 and R: the locality projector's bundle map is THE musical carrier  #
# judgment (kind.musical_carrier_fit), not a copy                             #
# --------------------------------------------------------------------------- #


def _projector_carriers():
    reg = PropertyRegistry()
    (h,) = functions("h", registry=reg)
    (U,) = vector_fields("U")
    (om,) = forms("ω", degree=1)
    (B,) = forms("B", degree=2)
    C = Tensor("C", upper=0, lower=2)
    Cup = Tensor("Cu", upper=2, lower=0)
    (P,) = (PVector("P", degree=2),)
    return reg, h, U, om, B, C, Cup, P


def test_the_projector_bundle_map_is_the_musical_carrier():
    from jacopy.packages.generalized.exact_locality_projector import linear_projector

    reg, h, U, om, B, C, Cup, P = _projector_carriers()
    for ok in (C, B, Integer(0)):
        assert linear_projector(ok, U, om, registry=reg)[0] == Integer(0)
    for bad in (om, h, P, Cup):
        with pytest.raises(TypeError):
            linear_projector(bad, U, om, registry=reg)


def test_wrong_fix_a_projector_that_does_not_ask_the_carrier_judgment(monkeypatch):
    import jacopy.central.objects.kind as K
    from jacopy.packages.generalized.exact_locality_projector import linear_projector

    reg, h, U, om, B, C, Cup, P = _projector_carriers()
    monkeypatch.setattr(K, "musical_carrier_fit", lambda op, registry=None: "ok")
    # the judgment is the only gate: with it waved through, a bivector passes
    assert linear_projector(P, U, om, registry=reg)[0] == Integer(0)


# --------------------------------------------------------------------------- #
# lanes T5 and R: the metric-affine TYPING questions ask operand.same_bundle  #
# (every TM flavour is one bundle); identity questions stay on trust          #
# --------------------------------------------------------------------------- #


def test_nonmetricity_types_the_metric_with_the_typing_bundle_identity():
    from jacopy.central.algebroid import algebroid
    from jacopy.central.objects import Bundle, connection, metric
    from jacopy.central.objects.bundle import TangentBundle
    from jacopy.packages.metric_affine.e_connection import e_connection
    from jacopy.packages.metric_affine.metric import nonmetricity

    X, Y, Z = vector_fields("X Y Z")
    tm3 = TangentBundle(dim=3)
    # the connection on TM (dim 3) and the metric on TM: one bundle for the typing
    assert nonmetricity(connection(bundle=tm3), metric("g"), X, Y, Z) is not None
    with pytest.raises(ValueError):  # two declared dimensions: two bundles
        nonmetricity(connection(bundle=tm3), metric("g", bundle=TangentBundle(dim=4)), X, Y, Z)
    E = algebroid("E", Bundle("E"), declare=("metric",))
    u, v, w = E.sections("u v w")
    with pytest.raises(ValueError):  # g on TM, ∇ on E
        nonmetricity(e_connection(E), metric("g"), u, v, w)


def test_the_modified_bracket_takes_a_frame_of_any_tm_flavour():
    from jacopy.central.algebroid import algebroid
    from jacopy.central.objects import Bundle, connection, frame
    from jacopy.central.objects.bundle import TangentBundle
    from jacopy.packages.metric_affine.admissible import modified_bracket

    TMa = algebroid("TM", TangentBundle(), declare=("metric",))
    u, v = TMa.sections("u v")
    assert modified_bracket(TMa, connection(), frame(bundle=TangentBundle(dim=3)), u, v) is not None
    with pytest.raises(ValueError):
        modified_bracket(TMa, connection(), frame(bundle=Bundle("F")), u, v)


# --------------------------------------------------------------------------- #
# lanes O and T5: the engine's typing (every TM flavour one bundle) and the   #
# oracle's own fixed-dimension TM model judge the same goals the same way     #
# --------------------------------------------------------------------------- #


def _engine_and_oracle(lhs, rhs):
    from jacopy import prove
    from jacopy.central.tangent.tangent_expansion import tangent_engine
    from jacopy.oracle import check_equal

    reg = PropertyRegistry()
    status = prove(lhs, rhs, registry=reg, engine=tangent_engine(registry=reg)).status
    return status, check_equal(lhs, rhs, registry=reg, owners=[]).verdict


def test_a_fixed_dimension_tm_is_tm_for_the_engine_and_the_oracle():
    pytest.importorskip("sympy")
    from jacopy.algebra.lie_bracket_vf import LieBracketVF
    from jacopy.central.objects.bundle import TangentBundle
    from jacopy.core.expr import Neg, Sum

    T3, T2 = TangentBundle(dim=3), TangentBundle(dim=2)
    (X3,) = vector_fields("X", bundle=T3)
    (Y,) = vector_fields("Y")
    (Z2,) = vector_fields("Z", bundle=T2)
    assert _engine_and_oracle(Sum(X3, Y), Sum(Y, X3)) == ("CLOSED", "AGREE")
    assert _engine_and_oracle(LieBracketVF(X3, Y), Neg(LieBracketVF(Y, X3))) == ("CLOSED", "AGREE")
    status, verdict = _engine_and_oracle(Sum(X3, Y), Sum(Y, Y))
    assert status != "CLOSED" and verdict == "DISAGREE"
    # two declared dimensions are two bundles: the engine refuses, the oracle does not model it
    status, verdict = _engine_and_oracle(Sum(X3, Z2), Sum(Z2, X3))
    assert status == "INVALID" and verdict == "UNSUPPORTED"
