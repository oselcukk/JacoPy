"""Merge items of the F25-5 round (K-SAG MERGE-F25-6).

Each test pins one seam between two lanes of the round: a rule one lane wrote that another
lane's change has to reach on the merged tree."""

from __future__ import annotations

import pytest

from jacopy.central.objects import tangent_bundle
from jacopy.core.properties import Graded
from jacopy.core.registry import PropertyRegistry


# --------------------------------------------------------------------- #
# lane C x lane D: the fresh generic 1-form avoids predicate claims       #
# --------------------------------------------------------------------- #


def test_a_fresh_generic_form_avoids_a_name_testing_predicate():
    from jacopy.central.objects.form import Form
    from jacopy.proof.kernel.extensionality import fresh_generic_form

    reg = PropertyRegistry()
    reg.declare_for_predicate(lambda e: isinstance(e, Form) and getattr(e, "name", "").startswith("α"),
                              Graded(1))
    cert = fresh_generic_form(bundle=tangent_bundle(), avoid=(), registry=reg)
    name = cert.atom.name
    assert cert.sort == "form" and not name.startswith("α")
    with reg.untracked():
        assert not list(reg.all_for(Form(name, degree=1, bundle=tangent_bundle())))


# --------------------------------------------------------------------- #
# lane P x lane D: a typed zero summand keeps its type in a derivation's  #
# signature (one answer with the structural zero judgment)                #
# --------------------------------------------------------------------- #


def test_a_sum_of_typed_zeros_the_typing_refuses_has_no_derivation_signature():
    from jacopy.central.algebroid import algebroid
    from jacopy.central.objects import Bundle, vector_fields
    from jacopy.central.objects.interior import Interior
    from jacopy.central.tangent.exterior import CARTAN_TM
    from jacopy.core.expr import Integer, Product, Sum
    from jacopy.proof.kernel.extensionality import ZERO_SIGNATURE, derivation_signature, structurally_zero

    reg = PropertyRegistry()
    X, Y = vector_fields("X Y")
    E = algebroid("E", Bundle("E"), declare=("lie",))
    zero = Integer(0)
    d = CARTAN_TM.d
    for bad in (Sum(Product(zero, X), Product(zero, d)), Sum(Interior(zero), E.anchor(zero))):
        assert derivation_signature(bad, reg) is None, bad
        assert not structurally_zero(bad, reg, "operator"), bad
    # twins: the numeral zero is the zero of any slot; two typed zero vector fields are one type
    assert derivation_signature(Sum(zero, CARTAN_TM.lie(X)), reg) == derivation_signature(CARTAN_TM.lie(X), reg)
    assert derivation_signature(Sum(Product(zero, X), Product(zero, Y)), reg) == ZERO_SIGNATURE


# --------------------------------------------------------------------- #
# lane B x lane P: the goal-level tangent dimension check on every entry  #
# --------------------------------------------------------------------- #


def _dimension_goals():
    from jacopy.algebra.derivation import Act
    from jacopy.central.objects import functions, vector_fields
    from jacopy.core.expr import Integer, Neg, Sum

    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    (X3, Z3) = vector_fields("X3 Z3", bundle=tangent_bundle(dim=3))
    (Y2,) = vector_fields("Y2", bundle=tangent_bundle(dim=2))
    bad = Act(X3, Act(Y2, f))  # a function: no bundle to unify at a node
    good = Act(X3, Act(Z3, f))
    return reg, (Sum(bad, Neg(bad)), Integer(0)), (Sum(good, Neg(good)), Integer(0))


def test_two_declared_dimensions_of_tm_are_invalid_on_every_entry():
    from jacopy.central.tangent.tangent_expansion import tangent_engine
    from jacopy.proof import Theorem, certify, prove
    from jacopy.proof.chain import ProofChain
    from jacopy.proof.result import Goal
    from jacopy.proof.search import SearchStrategy
    from jacopy.proof.strategies import ProofFailure
    from jacopy.proof.verifier import show_equal

    reg, (lhs, rhs), (glhs, grhs) = _dimension_goals()
    eng = tangent_engine(registry=reg)
    for method in ("expand", "search"):
        r = prove(lhs, rhs, engine=eng, registry=reg, method=method)
        assert r.status == "INVALID" and "contradictory dimension declarations" in r.reason, (method, r.status)
    with pytest.raises(ProofFailure, match="INVALID"):
        show_equal(lhs, rhs, engine=eng, registry=reg)
    with pytest.raises(ProofFailure, match="INVALID"):
        SearchStrategy().prove(lhs, rhs, registry=reg, engine=eng)
    assert certify(Goal(lhs, rhs), ProofChain([]), registry=reg).status == "INVALID"
    t = Theorem(name="t", statement="clash", lhs=lhs, rhs=rhs, proof=ProofChain([])).with_structural_requires(reg)
    assert any("gate refuses" in r for r in t.unreplayed_reasons()), t.unreplayed_reasons()
    # the twin: one declared dimension closes on the same entries
    assert prove(glhs, grhs, engine=eng, registry=reg).status == "CLOSED"
    show_equal(glhs, grhs, engine=eng, registry=reg)
