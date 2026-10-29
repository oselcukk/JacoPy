"""K-SAG F25-4 lane T5: typing regressions of the gate round F25G3.

Each ill-typed goal of a finding is refused (INVALID); the well-typed twin of
the same family closes.

* K4 S-1: a form coefficient over another base than a (non-flattened) valued
  form is a mismatch, never a Kind carrying the bundle-clash sentinel.
"""

from __future__ import annotations

import pytest

from jacopy import prove
from jacopy.central.objects.kind import kind_of
from jacopy.core.expr import Integer, Neg, Product, Sum
from jacopy.core.registry import PropertyRegistry

CLOSED = "CLOSED"


def _zero(x):
    return Sum(x, Neg(x))


# --------------------------------------------------------------------- #
# K4 S-1: the bundle clash of a coefficient times a valued form         #
# --------------------------------------------------------------------- #


@pytest.fixture()
def valued():
    from jacopy.central.algebroid import algebroid
    from jacopy.central.objects import Bundle, forms
    from jacopy.central.tangent.tangent_expansion import tangent_engine

    reg = PropertyRegistry()
    E = algebroid("E", Bundle("E"), declare=("antisymmetric",))
    (u,) = E.sections("u")
    a, c, b = forms("a c b", degree=1)
    (mu,) = forms("mu", degree=1, bundle=E.bundle)
    kt = Sum(Product(a, u), Product(c, u))  # an E-valued 1-form over TM, not flattened
    return reg, tangent_engine(registry=reg), kt, mu, b, a, u


def test_a_coefficient_over_another_base_times_a_valued_form_is_a_mismatch(valued):
    reg, eng, kt, mu, b, a, u = valued
    bad = Product(mu, kt)
    assert kind_of(bad, reg).kind == "mismatch"
    assert kind_of(bad, reg).kind == kind_of(Product(mu, a, u), reg).kind  # one judgment, nested or flat
    assert prove(_zero(bad), Integer(0), engine=eng, registry=reg).status == "INVALID"
    assert prove(bad, bad, engine=eng, registry=reg).status == "INVALID"


def test_a_coefficient_over_the_same_base_times_a_valued_form_closes(valued):
    reg, eng, kt, mu, b, a, u = valued
    good = Product(b, kt)
    k = kind_of(good, reg)
    assert k.kind == "valued_form" and k.concrete_degree == 2
    assert prove(_zero(good), Integer(0), engine=eng, registry=reg).status == CLOSED


def test_a_kind_never_carries_the_bundle_clash():
    from jacopy.central.objects import kind as K

    with pytest.raises(TypeError):
        K.Kind("valued_form", 1, bundle=K._CLASH)
