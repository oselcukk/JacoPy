"""On the tangent bundle a refusal hits only what the library cannot express (K-SAG F26-T fix round 8, item 5;
gate r8 MK M-1 = K1 M-1; KY K-5, K-6; KT K-6, K-7, K-10).

Round 7 refused every structure on TM other than the tangent algebroid, the derived context of the tangent
algebroid included. That context is the tangent algebroid's own: the tangent algebroid is a Lie algebroid, its
locality operator vanishes, so ``[u,v]^∇ = [u,v] − Σ_s L(e^s, ∇_{e_s}u, v) = [u,v]`` and ``ρ_{(TM)^∇} = id``
(chef's decision 1 after gate r8). ``d(∇)f = df`` closed on the base and on round 7's base, and was refused at
construction on round 7's HEAD. The derived context of the tangent algebroid is built again; another anchor on TM
is still refused, with one judgment of "the identity anchor" and a message whose advice works; opaque nodes of a
TM carrier (a bracket, a coboundary, a metric value) are refused like the anchor node.
"""

from __future__ import annotations

import pytest

import jacopy
from jacopy.algebra.derivation import Act
from jacopy.central.algebroid.context import (
    AlgebroidBracket, CoboundaryForm, EMetric, algebroid, tangent_algebroid,
)
from jacopy.central.objects import functions, vector_fields
from jacopy.central.objects.bundle import TM, Bundle, TangentBundle
from jacopy.central.objects.frame import frame
from jacopy.central.tangent.lie_bracket import lie_bracket
from jacopy.core.registry import PropertyRegistry
from jacopy.proof import certify
from jacopy.proof.result import Goal, prove
from jacopy.proof.strategies import ExpandAndSimplify
from jacopy.proof.verifier import show_equal

PATHS = ("prove", "search", "eas", "certify", "show_equal")


def _closed(lhs, rhs, eng, reg):
    out = []
    for p in PATHS:
        try:
            if p == "prove":
                res = prove(lhs, rhs, engine=eng, registry=reg)
            elif p == "search":
                res = prove(lhs, rhs, engine=eng, registry=reg, method="search", prefer="shortest")
            elif p == "eas":
                res = prove(lhs, rhs, engine=eng, registry=reg, method=ExpandAndSimplify())
            elif p == "certify":
                chain = ExpandAndSimplify().prove(lhs, rhs, registry=reg, engine=eng)
                res = certify(Goal(lhs, rhs), chain, registry=reg, engine=eng)
            else:
                res = show_equal(lhs, rhs, engine=eng, registry=reg)
        except jacopy.errors.JacoPyError:
            continue
        if getattr(res, "status", "CLOSED") == "CLOSED":
            out.append(p)
    return out


def _tangent_derived():
    from jacopy.packages.metric_affine.derived import derived_algebroid, derived_engine, d_derived
    from jacopy.packages.metric_affine.e_connection import e_connection

    reg = PropertyRegistry()
    TMa = tangent_algebroid()
    nabla = e_connection(TMa)
    D = derived_algebroid(TMa, nabla)
    eng = derived_engine(TMa, D, nabla, frame("e"), registry=reg)
    return reg, TMa, D, eng, d_derived


def test_the_derived_context_of_the_tangent_algebroid_is_built_and_is_the_tangent_one():
    reg, TMa, D, eng, d_derived = _tangent_derived()
    (f,) = functions("f", registry=reg)
    X, Y = vector_fields("X Y")
    assert D.carrier.base == TMa.carrier and D.is_tangent
    assert _closed(d_derived(D, f), jacopy.exterior_d()(f), eng, reg) == list(PATHS)
    assert _closed(D.act(X, f), Act(X, f), eng, reg) == list(PATHS)
    assert _closed(D.bracket(X, Y), lie_bracket(X, Y), eng, reg) == list(PATHS)


@pytest.mark.parametrize("anchor", ["σ", "id", "N"])
def test_another_anchor_on_the_tangent_bundle_is_refused_with_advice_that_works(anchor):
    from jacopy.central.algebroid.algebroid_expansion import algebroid_engine

    for name in ("A", "TM"):
        with pytest.raises(ValueError) as err:
            algebroid(name, TM, anchor_name=anchor)
        text = str(err.value)
        # fix round 9 (chef's decision 8): the message no longer says the library cannot express the structure;
        # it names the calculus that expresses it, then the abstract structure on a Bundle
        assert "cannot express" not in text and "BracketCalculus" in text and "Bundle" in text
        # the advice builds a structure whose engine builds (for the name TM too)
        advised = text.rsplit("TangentBundle): ", 1)[1]
        alg = eval(advised, {"algebroid": algebroid, "Bundle": Bundle})  # noqa: S307 - the message's own advice
        assert not alg.is_tangent
        algebroid_engine(alg, registry=PropertyRegistry())


def test_opaque_nodes_of_a_tangent_carrier_are_refused():
    (f,) = functions("f", registry=PropertyRegistry())
    X, Y = vector_fields("X Y")
    for A in (tangent_algebroid(), algebroid("A", TM), algebroid("A", TangentBundle(dim=3))):
        for build in (lambda: AlgebroidBracket(A, X, Y), lambda: CoboundaryForm(A, f),
                      lambda: EMetric(A.name, X, Y, algebroid=A)):
            with pytest.raises(ValueError, match="tangent algebroid"):
                build()


def test_a_derived_context_lives_on_its_base_s_bundle():
    from jacopy.central.algebroid.context import Algebroid
    from jacopy.packages.metric_affine.e_connection import e_connection

    TMa = tangent_algebroid()
    with pytest.raises(ValueError, match="bundle"):
        Algebroid("D", Bundle("E"), base=TMa, derivation=e_connection(TMa))
