"""A caller's honest subclass (K-SAG F26 C, correction round 5; KC r5 M-1, K-1; K1 r5 K-1).

* ``1^e = 1`` DROPS the exponent: the fold asks the judgment ``x^0`` and ``x − x`` ask
  (``canonicalize.is_value``), so an exponent of UNRECOGNIZED definedness (a caller's numeral, a caller's
  power) is never dropped; simplify is never stronger than prove. ``1^(f^(−1)) = 1`` (a condition the
  gate records) and ``1^(0^(−1))`` (undefined) are unchanged.
* A caller's subclass of ``Power`` is of UNRECOGNIZED definedness in THE definedness walk
  (``extensionality._definedness``), as ``power_domain`` reads it (``foreign_node``).
* The identity walk's opaque guard in ``fields.key_exprs`` is what ``check_node`` reads: an opaque node's
  ``_key`` holds no identity, so no hidden payload is reported from it.

Every fix has a wrong-fix mutant that goes red.
"""

import importlib

import pytest

from jacopy.algorithms.canonicalize import canonicalize
from jacopy.algorithms.simplify import simplify
from jacopy.central.objects import forms, functions, vector_fields
from jacopy.central.objects.form import Form
from jacopy.central.tangent.tangent_expansion import tangent_engine
from jacopy.core import fields, trust
from jacopy.core.expr import Integer, Neg, Power, Rational, Symbol
from jacopy.core.registry import PropertyRegistry
from jacopy.core.wedge import Wedge
from jacopy.proof.kernel import extensionality
from jacopy.proof.result import prove
from jacopy.proof.strategies import ExpandAndSimplify

Z, O, M1 = Integer(0), Integer(1), Integer(-1)
PATHS = ("expand", "search", "EAS")


def _status(lhs, rhs, reg, path):
    kw = {"search": {"method": "search", "prefer": "shortest"}, "EAS": {"method": ExpandAndSimplify()}}.get(path, {})
    return prove(lhs, rhs, engine=tangent_engine(registry=reg), registry=reg, **kw).status


def _base():
    reg = PropertyRegistry()
    f, g = functions("f g", registry=reg)
    X, = vector_fields("X")
    a, b = forms("a b", degree=1)
    return reg, f, g, X, a, b


class MyInt(Integer):
    pass


class MyNeg(Neg):
    pass


class MyPower(Power):
    pass


class MyRat(Rational):
    pass


def _unrecognized_exponents(f):
    return {"MyInt(0)^(-1)": Power(MyInt(0), M1), "MyNeg(0)^(-1)": Power(MyNeg(Z), M1),
            "MyInt(2)^(-1)": Power(MyInt(2), M1), "MyPower(0,-1)": MyPower(Z, M1),
            "f^MyInt(-1)": Power(f, MyInt(-1)), "MyRat(1,2)^(-1)": Power(MyRat(1, 2), M1)}


# ------------------------------------------------------------ M-1: 1^e asks the judgment x^0 asks


@pytest.mark.parametrize("name", ["MyInt(0)^(-1)", "MyNeg(0)^(-1)", "MyInt(2)^(-1)", "MyPower(0,-1)",
                                  "f^MyInt(-1)", "MyRat(1,2)^(-1)"])
def test_one_to_an_exponent_of_unrecognized_definedness_is_not_folded(name):
    reg, f, g, X, a, b = _base()
    e = _unrecognized_exponents(f)[name]
    p = Power(O, e)
    assert simplify(p, reg) != O
    for lhs, rhs in ((p, O), (f * p, f), (Wedge(p * a, b), Wedge(a, b))):
        assert simplify(lhs - rhs, reg) != Z, (lhs, rhs)
        for path in PATHS:
            assert _status(lhs, rhs, reg, path) == "RESIDUAL", (lhs, rhs, path)


def test_the_twins_of_the_one_power_are_unchanged():
    reg, f, g, X, a, b = _base()
    # a condition the gate records: the pilot's leniency on a general condition stays
    for e in (Power(f, M1), Power(f - g, M1), Power(f, Rational(1, 2)), X(f)):
        assert simplify(Power(O, e), reg) == O, e
        # the inverse of the compound f − g closes only under its recorded condition: a RESIDUAL that says so
        # (K-SAG F26-MEK item 5d); the folding itself is unchanged
        want = "RESIDUAL" if e == Power(f - g, M1) else "CLOSED"
        assert _status(Power(O, e), O, reg, "expand") == want, e
    # the library's undefined exponent: neither folded nor proved
    assert simplify(Power(O, Power(Z, M1)), reg) != O
    assert _status(Power(O, Power(Z, M1)), O, reg, "expand") == "INVALID"
    # a vector exponent is no object (THE judgment's nonscalar_exponent row)
    assert simplify(Power(O, X), reg) != O
    # numerals and plain values fold
    for e in (Integer(2), M1, Rational(1, 2), f, f + g, MyInt(3)):
        assert simplify(Power(O, e), reg) == O, e


def test_the_bare_api_keeps_folding_on_a_generic_condition():
    reg, f, g, X, a, b = _base()
    x = Symbol("x")
    # no registry, an undeclared symbol: a generic condition, not foreign content (the pilot's leniency)
    for e in (Power(f, M1), Power(f - g, M1), Power(f, Rational(1, 2)), Power(x, M1), Power(x, Rational(1, 2)),
              X(f)):
        assert canonicalize(Power(O, e)) == O, e
        assert simplify(Power(O, e)) == O, e
    assert simplify(Power(O, Power(x, M1)), reg) == O
    # foreign content: never folded, with or without a registry
    for e in _unrecognized_exponents(f).values():
        assert canonicalize(Power(O, e)) != O, e
        assert simplify(Power(O, e)) != O, e
    assert canonicalize(Power(O, Power(Z, M1))) != O


def test_wrong_fix_the_one_power_ignores_foreign_content(monkeypatch):
    reg, f, g, X, a, b = _base()
    C = importlib.import_module("jacopy.algorithms.canonicalize")
    monkeypatch.setattr(C, "_foreign_definedness", lambda e: False)
    assert simplify(Power(O, Power(MyInt(0), M1)), reg) == O


def test_wrong_fix_the_one_power_asks_the_gate(monkeypatch):
    # a gate stricter than the decision (is_value): the bare API's generic condition stops folding
    C = importlib.import_module("jacopy.algorithms.canonicalize")
    monkeypatch.setattr(C, "_foreign_definedness", lambda e: not C.is_value(e))
    assert canonicalize(Power(O, Power(Symbol("x"), M1))) != O


# ------------------------------------------------------------ K-1: a caller's Power is not recognized


def test_a_callers_power_is_of_unrecognized_definedness():
    reg, f, g, X, a, b = _base()
    for p in (MyPower(Z, M1), MyPower(f, M1), MyPower(f, Integer(2)), MyPower(f, Z)):
        assert extensionality._definedness(p, reg, strict=False) == extensionality._UNRECOGNIZED, p
        assert extensionality._defined(p, reg) is False, p  # never dropped
        assert extensionality.is_defined(p, reg) is True, p  # never called undefined
    # the library's twins
    assert extensionality._defined(Power(f, Integer(2)), reg) is True
    assert extensionality._defined(Power(f, M1), reg) is True
    assert extensionality.is_defined(Power(Z, M1), reg) is False
    # an undefined library power below a caller's power is still found by the lenient walk
    assert extensionality.is_defined(MyPower(Power(Z, M1), Integer(2)), reg) is False


def test_wrong_fix_a_callers_power_read_as_the_library_power(monkeypatch):
    reg, f, g, X, a, b = _base()
    walk = extensionality._definedness

    def as_library(c, r, **kw):
        if isinstance(c, MyPower):
            c = Power(c.base, c.exp)
        return walk(c, r, **kw)

    monkeypatch.setattr(extensionality, "_definedness", as_library)
    assert extensionality._defined(MyPower(f, M1), reg) is True


# ------------------------------------------------------------ K1 r5 K-1: the key_exprs guard


class HiddenKeyForm(Form):
    """an honest 1-form whose own ``_key`` holds an Expr that is no edge of it (its identity is opaque)"""

    def _key(self):
        return ("hidden", Symbol("payload"))


def test_check_node_reads_no_identity_from_an_opaque_key():
    n = HiddenKeyForm("h", degree=1)
    assert trust.opaque_identity(n) is not None
    assert fields.key_exprs(n) == []
    codes = {v.code for v in fields.check_node(n)}
    assert "hidden-payload" not in codes, codes


def test_wrong_fix_check_node_without_the_key_exprs_guard(monkeypatch):
    n = HiddenKeyForm("h2", degree=1)
    monkeypatch.setattr(fields, "key_exprs", lambda node: fields.value_exprs(node._key()))
    assert "hidden-payload" in {v.code for v in fields.check_node(n)}
