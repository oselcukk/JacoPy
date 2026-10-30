"""K-SAG F25-5 lane T: typing regressions of the gate round F25G4.

Each ill-typed goal of a finding is refused (INVALID); the well-typed twin of
the same family closes.

* G4-9 (K3b S-1): a partial evaluation of an E-valued form keeps its values
  (an E-valued form), its arity is the form degree.
* G4-10 (K3b S-2): the TM Lie derivative and a TM connection differentiate a
  valued form only when they differentiate its fibre (``L_X(a·u)``,
  ``∇_X(a·u)`` with ``u`` an E-section are no values, as ``L_X u`` is not).
* G4-14 (K3b S-7): a caller's subclass of a typed library operator that
  states nothing is typed as its library class (atom, action and typing
  contract: one judgment), never by the "own degree" fallback.
"""

from __future__ import annotations

import pytest

from jacopy import prove
from jacopy.algebra.derivation import Act
from jacopy.central.algebroid import algebroid, algebroid_engine
from jacopy.central.objects import Bundle, forms, functions, p_vectors, vector_fields
from jacopy.central.objects.connection import connection
from jacopy.central.objects.interior import Interior
from jacopy.central.objects.kind import has_typing_contract, kind_of
from jacopy.central.objects.metric import metric
from jacopy.central.objects.musical import Flat, Sharp
from jacopy.central.objects.partial_eval import PartialEval
from jacopy.central.tangent.exterior import CARTAN_TM
from jacopy.central.tangent.tangent_expansion import tangent_engine
from jacopy.core.expr import Integer, Neg, Product, Sum
from jacopy.core.pairing import Pairing
from jacopy.core.registry import PropertyRegistry
from jacopy.core.wedge import Wedge

CLOSED = "CLOSED"
INVALID = "INVALID"


@pytest.fixture
def ctx():
    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    X, Y = vector_fields("X Y")
    a, c = forms("a c", degree=1)
    (w,) = forms("w", degree=2)
    (P,) = p_vectors("P", degree=2)
    E = algebroid("E", Bundle("E"), declare=("lie",))
    (u,) = E.sections("u")
    return {
        "reg": reg, "f": f, "X": X, "Y": Y, "a": a, "c": c, "w": w, "P": P, "u": u, "g": metric("g"),
        "eng": tangent_engine(registry=reg), "engE": algebroid_engine(E, registry=reg),
    }


def _status(lhs, rhs, engine, reg):
    return prove(lhs, rhs, engine=engine, registry=reg).status


# --- G4-9: PartialEval of an E-valued form ---------------------------------


def test_partial_eval_of_a_valued_form_keeps_its_values(ctx):
    pe = PartialEval(Product(ctx["w"], ctx["u"]), 2, {0: ctx["X"]})
    k = kind_of(pe, ctx["reg"])
    assert (k.kind, k.concrete_degree) == ("valued_form", 1)
    assert k.values is not None and k.values.kind == "vector"
    # ⟨(w·u)(X, ·), Y⟩ is a section of E, as w(X, Y)·u is
    assert kind_of(Pairing(pe, ctx["Y"]), ctx["reg"]).kind == "vector"


def test_partial_eval_of_a_valued_form_is_no_one_form_beside_a_one_form(ctx):
    pe = PartialEval(Product(ctx["w"], ctx["u"]), 2, {0: ctx["X"]})
    c = ctx["c"]
    assert _status(Sum(pe, c), Sum(c, pe), ctx["engE"], ctx["reg"]) == INVALID


@pytest.mark.parametrize("head, arity", [("au", 2), ("wu", 5)])
def test_partial_eval_of_a_valued_form_takes_the_form_degree_as_arity(ctx, head, arity):
    h = Product(ctx["a"], ctx["u"]) if head == "au" else Product(ctx["w"], ctx["u"])
    pe = PartialEval(h, arity, {0: ctx["X"]})
    assert kind_of(pe, ctx["reg"]).kind == "mismatch"
    assert _status(Sum(pe, ctx["c"]), Sum(ctx["c"], pe), ctx["engE"], ctx["reg"]) == INVALID


def test_partial_eval_of_a_valued_form_closes_in_its_own_algebra(ctx):
    pe = PartialEval(Product(ctx["w"], ctx["u"]), 2, {0: ctx["X"]})
    assert _status(Sum(pe, pe), Product(Integer(2), pe), ctx["engE"], ctx["reg"]) == CLOSED
    tm = PartialEval(Product(ctx["w"], ctx["Y"]), 2, {0: ctx["X"]})
    assert _status(Sum(tm, tm), Product(Integer(2), tm), ctx["eng"], ctx["reg"]) == CLOSED


# --- G4-10: L_X / ∇_X of a valued form ask the fibre -----------------------


def test_tm_derivatives_of_an_e_valued_form_are_no_values(ctx):
    au = Product(ctx["a"], ctx["u"])
    lie = Act(CARTAN_TM.lie(ctx["X"]), au)
    nab = connection("∇")(ctx["X"], au)
    for e in (lie, nab):
        assert kind_of(e, ctx["reg"]).kind == "mismatch"
        assert _status(e, e, ctx["engE"], ctx["reg"]) == INVALID


def test_tm_derivatives_of_a_tm_valued_form_close(ctx):
    a, X, Y = ctx["a"], ctx["X"], ctx["Y"]
    L = CARTAN_TM.lie
    lhs = Act(L(X), Product(a, Y))
    rhs = Sum(Product(Act(L(X), a), Y), Product(a, Act(L(X), Y)))
    assert _status(lhs, rhs, ctx["eng"], ctx["reg"]) == CLOSED
    nab = connection("∇")(X, Product(a, Y))
    assert _status(Sum(nab, Neg(nab)), Integer(0), ctx["eng"], ctx["reg"]) == CLOSED


# --- G4-14: a caller's subclass of Flat / Sharp ----------------------------


class _MyFlat(Flat):
    pass


class _MySharp(Sharp):
    pass


class _MyInterior(Interior):
    pass


def test_a_callers_musical_subclass_is_an_operator_not_a_form(ctx):
    mf, ms = _MyFlat(ctx["g"]), _MySharp(ctx["P"])
    assert kind_of(mf, ctx["reg"]).kind == "operator"
    assert kind_of(ms, ctx["reg"]).kind == "operator"
    eng, reg, a, X = ctx["eng"], ctx["reg"], ctx["a"], ctx["X"]
    assert _status(Wedge(mf, mf), Integer(0), eng, reg) == INVALID
    assert _status(Sum(mf, a), Sum(a, mf), eng, reg) == INVALID
    assert _status(Sum(ms, X), Sum(X, ms), eng, reg) == INVALID


def test_a_callers_operator_subclass_has_one_judgment_with_its_library_class(ctx):
    reg, u, a, X = ctx["reg"], ctx["u"], ctx["a"], ctx["X"]
    mf = _MyFlat(ctx["g"])
    assert kind_of(Act(mf, X), reg) == kind_of(Act(Flat(ctx["g"]), X), reg)
    assert has_typing_contract(Act(mf, X), reg) == has_typing_contract(Act(Flat(ctx["g"]), X), reg)
    assert kind_of(_MyInterior(u), reg) == kind_of(Interior(u), reg)
    assert has_typing_contract(_MyInterior(X), reg) == has_typing_contract(Interior(X), reg)
    assert kind_of(Act(_MyInterior(u), a), reg).kind == "mismatch"


def test_a_callers_flat_subclass_value_closes_as_the_library_one(ctx):
    mf, a, X = _MyFlat(ctx["g"]), ctx["a"], ctx["X"]
    assert _status(Sum(Act(mf, X), a), Sum(a, Act(mf, X)), ctx["eng"], ctx["reg"]) == CLOSED
