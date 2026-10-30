"""K-SAG F25-5 lane D: declarations, slot symmetries and their conflicts.

* F25G4 K4 M-1: the visibility filters hide a declaration PER TYPE
  (``PropertyRegistry.hides(expr, prop_classes)``): a hidden ``Closed`` hides
  nothing from the typing or the product sort.
"""
from __future__ import annotations

import pytest

from jacopy import prove
from jacopy.central.objects import functions, forms
from jacopy.central.objects.kind import kind_of
from jacopy.core.expr import Neg, Product, Symbol
from jacopy.core.properties import (
    Antisymmetric,
    Closed,
    Graded,
    GradedAntisymmetric,
    NonDegenerate,
    Poisson,
    Symmetric,
)
from jacopy.core.registry import PropertyRegistry, order_properties, type_properties


# ===================================================================== #
# K4 M-1: hides is asked per property type                               #
# ===================================================================== #


def _graded_closed():
    reg = PropertyRegistry()
    w = Symbol("w")
    reg.declare(w, Graded(2))
    reg.declare(w, Closed())
    (f,) = functions("f", registry=reg)
    return reg, w, f


def test_k4_m1_a_hidden_closed_hides_nothing_from_the_typing():
    reg, w, f = _graded_closed()
    with reg.axioms([Graded]):
        assert reg.hides(w, Closed) and not reg.hides(w, type_properties())
        assert kind_of(w, reg).kind == "form"
        res = prove(Product(f, w), Product(w, f), registry=reg)
        assert res.status == "CLOSED"
        assert any("Graded(degree=2) on w" in r.name for r in res.requires)


def test_k4_m1_false_twin_a_hidden_graded_still_hides_the_type():
    reg, w, f = _graded_closed()
    (a,) = forms("a", degree=1)
    with reg.axioms([Closed]):
        assert reg.hides(w, Graded)
        assert kind_of(w, reg).kind == "unknown"
        assert prove(Product(f, w), Product(w, f), registry=reg).status != "CLOSED"
    with reg.axioms([Graded]):
        # the visible Graded(2) commutes w past a 1-form with sign +1: the sign-flipped twin stays open
        assert prove(Product(a, w), Neg(Product(w, a)), registry=reg).status != "CLOSED"
        assert prove(Product(a, w), Product(w, a), registry=reg).status == "CLOSED"


@pytest.mark.parametrize("other", [Closed(), NonDegenerate(), Poisson(), Symmetric(), Antisymmetric(),
                                   GradedAntisymmetric()], ids=lambda p: type(p).__name__)
def test_k4_m1_ratchet_a_hidden_declaration_of_another_type_leaves_kind_and_sort(other):
    reg = PropertyRegistry()
    w = Symbol("w")
    reg.declare(w, Graded(1))
    reg.declare(w, other)
    (f,) = functions("f", registry=reg)
    plain = kind_of(w, reg)
    with reg.axioms(list(order_properties())):
        assert type(other) not in order_properties()
        assert reg.hides(w, type(other))
        assert kind_of(w, reg) == plain
        assert prove(Product(f, w), Product(w, f), registry=reg).status == "CLOSED"


def test_k4_m1_hides_has_no_any_type_form():
    reg = PropertyRegistry(strict_axioms_only=True)
    with pytest.raises(TypeError):
        reg.hides(Symbol("w"))  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        reg.hides(Symbol("w"), ())
    with pytest.raises(TypeError):
        reg.hides(Symbol("w"), (int,))
