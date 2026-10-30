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
