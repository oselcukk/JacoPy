"""K-SAG F25-3 lane T3: typing regressions.

Each wrong goal of the gate round F25G2 is refused (INVALID / RESIDUAL); the
well-typed twin of the same family closes.

* K1 S-1: the Bourbaki splitting chi takes a Z-section (roles R, Z, E).
* K3 S-1: a zero FORM is no operand of the Schouten-Nijenhuis bracket.
* K2 S-4: the tilde operators type their slots (lead decision 2026-10-28).
* K3 M-1: a library node linear in a zero operand is the zero.
* K3 K-1: a wedge of two different bundles is ill-typed.
"""

from __future__ import annotations

import pytest

from jacopy import prove
from jacopy.algebra.derivation import Act
from jacopy.central.objects import forms, functions, p_vectors, vector_fields
from jacopy.central.objects.kind import kind_of
from jacopy.central.objects.tilde_interior import TildeInterior
from jacopy.core.expr import Integer, Neg, Product, Sum
from jacopy.core.multi_eval import MultiEval
from jacopy.core.pairing import Pairing
from jacopy.core.registry import PropertyRegistry

CLOSED = "CLOSED"


def _not_closed(res):
    return res.status in ("INVALID", "RESIDUAL")


# --------------------------------------------------------------------- #
# K1 S-1: chi of a non-Z value                                          #
# --------------------------------------------------------------------- #


@pytest.fixture()
def exact():
    from jacopy.packages.generalized import bourbaki_exact as Xe
    from jacopy.packages.generalized import bourbaki_precalculus as BP
    from jacopy.packages.generalized import bourbaki_structure as S

    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    U, V = vector_fields("U V")
    B = BP.BourbakiPreCalculus()
    z, y = B.z_sections("z y")
    (r,) = B.r_sections("r")
    E = Xe.exact_bourbaki_context("E")
    eng = Xe.exact_bourbaki_engine(E, reg, isotropic=True)
    return reg, f, U, V, z, y, r, E, eng, Xe, BP, S


def test_chi_of_a_non_z_value_is_ill_typed(exact):
    reg, f, U, V, z, y, r, E, eng, Xe, BP, S = exact
    chi = lambda x: Xe.ChiSec(E, x)
    for bad in (f, U, r, BP.BIota(V, y), Xe.PhiSec(E, U), S.BMetric(E, chi(z), chi(y))):
        assert kind_of(chi(bad), reg).kind == "mismatch", bad
        assert prove(S.BMetric(E, chi(z), chi(bad)), Integer(0), engine=eng, registry=reg).status == "INVALID"
        assert prove(E.anchor(chi(bad)), Integer(0), engine=eng, registry=reg).status == "INVALID"


def test_chi_of_a_z_section_still_closes(exact):
    reg, f, U, V, z, y, r, E, eng, Xe, BP, S = exact
    chi = lambda x: Xe.ChiSec(E, x)
    assert prove(S.BMetric(E, chi(z), chi(y)), Integer(0), engine=eng, registry=reg).status == CLOSED
    assert prove(E.anchor(chi(z)), Integer(0), engine=eng, registry=reg).status == CLOSED
    # chi of a Z-VALUE (d r, L^Z_V y) is typed too
    for zv in (BP.BD(r), BP.BLieZ(V, y), Product(f, z)):
        assert kind_of(chi(zv), reg).known, zv
    assert prove(E.anchor(chi(BP.BD(r))), Integer(0), engine=eng, registry=reg).status == CLOSED


def test_quintet_values_carry_their_role(exact):
    reg, f, U, V, z, y, r, E, eng, Xe, BP, S = exact
    assert kind_of(BP.BIota(V, y), reg).bundle == r.bundle  # an R-value of the same quintet
    assert kind_of(BP.BD(r), reg).bundle == z.bundle  # a Z-value
    for bad in (BP.BIota(V, r), BP.BIota(V, f), BP.BD(z), BP.BD(U), BP.BLieZ(V, r), BP.BLieR(V, z),
                S.BMetric(E, U, Xe.ChiSec(E, z)), S.BMetric(E, z, Xe.ChiSec(E, z)), S.BDop(E, z),
                S.BLieRE(E, Xe.ChiSec(E, z), z)):
        assert kind_of(bad, reg).kind == "mismatch", bad
    # an R-valued metric is an R-value: 𝔻 of it is typed, χ of it is not
    g = S.BMetric(E, Xe.ChiSec(E, z), Xe.PhiSec(E, U))
    assert kind_of(S.BDop(E, g), reg).known
    assert kind_of(BP.BD(g), reg).known


# --------------------------------------------------------------------- #
# K3 S-1: zero forms in a Schouten-Nijenhuis slot                       #
# --------------------------------------------------------------------- #


@pytest.fixture()
def tangent():
    from jacopy.central.tangent.tangent_expansion import tangent_engine

    reg = PropertyRegistry()
    f, g = functions("f g", registry=reg)
    (a,) = forms("a", degree=1)
    (w,) = forms("w", degree=2)
    X, Y, Z = vector_fields("X Y Z")
    (P2,) = p_vectors("P2", degree=2)
    return reg, f, g, a, w, X, Y, Z, P2, tangent_engine(registry=reg)


def test_zero_form_in_an_sn_slot_is_ill_typed(tangent):
    from jacopy.central.tangent.schouten import sn_bracket

    reg, f, g, a, w, X, Y, Z, P2, eng = tangent
    zero = Integer(0)
    for x in (Product(zero, a), Product(zero, w), a):
        for node in (sn_bracket(x, Z), sn_bracket(Z, x)):
            assert kind_of(node, reg).kind == "mismatch"
            assert prove(Sum(node, f), f, engine=eng, registry=reg).status == "INVALID"
            assert prove(node, zero, engine=eng, registry=reg).status == "INVALID"
    # the typed twins: a zero vector / bivector / function in the slot
    for x in (Product(zero, X), Product(zero, P2), Product(zero, f)):
        assert prove(sn_bracket(x, Z), zero, engine=eng, registry=reg).status == CLOSED


# --------------------------------------------------------------------- #
# K2 S-4: the tilde operators type their slots                          #
# --------------------------------------------------------------------- #


@pytest.fixture()
def tilde():
    from jacopy.packages.poisson.core import poisson_structure
    from jacopy.packages.poisson.tilde import tilde_engine

    reg = PropertyRegistry()
    f, g = functions("f g", registry=reg)
    al, be = forms("α β", degree=1)
    (w,) = forms("w", degree=2)
    X, Y = vector_fields("X Y")
    (P2,) = p_vectors("P2", degree=2)
    P = poisson_structure()
    return reg, f, g, al, be, w, X, Y, P2, P, tilde_engine(P, registry=reg)


def test_wrongly_typed_tilde_nodes_are_invalid(tilde):
    from jacopy.packages.poisson.tilde import d_tilde, lie_tilde

    reg, f, g, al, be, w, X, Y, P2, P, eng = tilde
    bad = [
        Act(lie_tilde(P, X), f),  # a vector field is no tilde section
        Act(lie_tilde(P, f), g),
        Act(lie_tilde(P, al), w),  # an ordinary 2-form is neither a tilde form nor a section
        d_tilde(P, al),  # a 1-form is a tilde SECTION, d̃ acts on tilde forms
        d_tilde(P, w),
        Pairing(d_tilde(P, f), X),  # a vector in the tilde section slot
        MultiEval(d_tilde(P, X), al, Y),
        MultiEval(d_tilde(P, X), al, be, al),  # arity
        Act(TildeInterior(X), P2),
        Act(TildeInterior(al), w),
    ]
    for x in bad:
        assert kind_of(x, reg).kind == "mismatch", x
        for method in ("expand", "search"):
            assert prove(Sum(x, Neg(x)), Integer(0), engine=eng, registry=reg, method=method).status == "INVALID"
            assert prove(Sum(x, g), Sum(g, x), engine=eng, registry=reg, method=method).status == "INVALID"


def test_typed_tilde_twins_still_close(tilde):
    from jacopy.packages.poisson.tilde import d_tilde, lie_tilde

    reg, f, g, al, be, w, X, Y, P2, P, eng = tilde
    good = [
        Act(lie_tilde(P, al), f), Act(lie_tilde(P, al), X), Act(lie_tilde(P, al), be), Act(lie_tilde(P, al), P2),
        d_tilde(P, f), d_tilde(P, X), d_tilde(P, P2), d_tilde(P, d_tilde(P, f)),
        Pairing(d_tilde(P, f), al), MultiEval(d_tilde(P, X), al, be), Act(TildeInterior(al), P2),
    ]
    for x in good:
        assert kind_of(x, reg).kind != "mismatch", x
        assert prove(Sum(x, Neg(x)), Integer(0), engine=eng, registry=reg).status == CLOSED
    assert kind_of(Pairing(d_tilde(P, f), al), reg).kind == "function"
    assert kind_of(Act(lie_tilde(P, al), f), reg).kind == "function"


# --------------------------------------------------------------------- #
# K3 M-1: typed zeros of linear library nodes                           #
# --------------------------------------------------------------------- #


def test_linear_nodes_of_a_zero_operand_vanish(tangent):
    from jacopy.algebra.lie_bracket_vf import LieBracketVF
    from jacopy.central.objects.interior import Interior
    from jacopy.central.tangent.exterior import CARTAN_TM

    reg, f, g, a, w, X, Y, Z, P2, eng = tangent
    zero = Integer(0)
    for lhs in (Act(Interior(zero), w), Act(Interior(Product(zero, X)), w), LieBracketVF(X, zero),
                LieBracketVF(X, Product(zero, Y)), Act(CARTAN_TM.lie(Product(zero, X)), a)):
        assert prove(lhs, zero, engine=eng, registry=reg).status == CLOSED, lhs
    # the wrong twins stay open: the zero 1-form is no direction
    for lhs in (Act(Interior(Product(zero, a)), w), LieBracketVF(X, Product(zero, a))):
        assert _not_closed(prove(lhs, zero, engine=eng, registry=reg)), lhs


# --------------------------------------------------------------------- #
# K3 K-1: a wedge across bundles                                        #
# --------------------------------------------------------------------- #


def test_wedge_of_two_bundles_is_ill_typed():
    from jacopy.central.algebroid import algebroid
    from jacopy.central.objects import Bundle
    from jacopy.central.tangent.tangent_expansion import tangent_engine
    from jacopy.core.wedge import Wedge

    reg = PropertyRegistry()
    E = algebroid("E2", Bundle("E2"), declare=("antisymmetric",))
    (mu,) = forms("mu", degree=1, bundle=E.bundle)
    (w,) = forms("w", degree=2)
    (a,) = forms("a", degree=1)
    eng = tangent_engine(registry=reg)
    assert kind_of(Wedge(mu, w), reg).kind == "mismatch"
    assert prove(Wedge(mu, w), Wedge(w, mu), engine=eng, registry=reg).status == "INVALID"
    # the same bundle: graded commutativity closes
    assert prove(Wedge(a, w), Wedge(w, a), engine=eng, registry=reg).status == CLOSED


# --------------------------------------------------------------------- #
# T2a M-1: contradictory function / NonCommuting declarations           #
# --------------------------------------------------------------------- #


def test_a_noncommuting_function_does_not_commute_with_a_section():
    from jacopy.central.algebroid import algebroid, algebroid_engine
    from jacopy.central.calculus.scalars import scalar_split
    from jacopy.core.properties import NonCommuting

    reg = PropertyRegistry()
    f2, g2, f = functions("f2 g2 f", registry=reg)
    reg.declare(f2, NonCommuting())
    E = algebroid("E", declare=("lie",))
    a, b = E.sections("a b")
    eng = algebroid_engine(E, registry=reg)
    assert scalar_split(Product(a, f2), reg, passes=(), anywhere=True) is None
    assert _not_closed(prove(Product(a, f2), Product(f2, a), engine=eng, registry=reg))
    assert _not_closed(prove(Product(f2, g2), Product(g2, f2), engine=eng, registry=reg))
    # an ordinary function still moves in front of a section value
    assert prove(Product(a, f), Product(f, a), engine=eng, registry=reg).status == CLOSED
