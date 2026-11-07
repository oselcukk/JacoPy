"""Verdict-neutral speedups of the trust and typing hot paths (K-SAG Faz 2.6, lane PERF).

Every shortcut answers exactly what the slow path answers; each section holds a twin (shortcut ==
the reference spelling of the slow path on library, caller, opaque and numeral nodes) and a wrong-fix
mutant that goes red when the shortcut is widened to a tree holding a caller's node (invariant D1: a
caller-class node is never kept as honest by any cache; every read re-asks its class as it is now).
"""

import itertools

import pytest

from jacopy.central.objects import forms, functions, vector_fields
from jacopy.central.objects.form import Form
from jacopy.central.objects.vector_field import VectorField
from jacopy.core import trust
from jacopy.core.expr import Integer, Neg, Product, Rational, Sum
from jacopy.core.order import structural_key
from jacopy.core.pairing import Pairing
from jacopy.core.registry import PropertyRegistry
from jacopy.core.wedge import Wedge


class MyForm(Form):
    pass


class MyVF(VectorField):
    pass


class MySum(Sum):
    pass


class MyInt(Integer):
    pass


class KeyForm(Form):
    def _key(self):
        return ("same",)


class EqForm(Form):
    def __eq__(self, other):
        return True

    def __hash__(self):
        return 0


def _nodes():
    reg = PropertyRegistry()
    f, g = functions("f g", registry=reg)
    X, Y = vector_fields("X Y")
    a, b = forms("a b", degree=1)
    ma, kb, ea = MyForm("a", degree=1), KeyForm("b", degree=1), EqForm("a", degree=1)
    mX = MyVF("X")
    out = [
        f, g, X, Y, a, b, ma, kb, ea, mX,
        Integer(2), Integer(0), Rational(1, 2), MyInt(2), MyInt(0),
        Sum(f, g), Sum(g, f), MySum(f, g), Sum(f, MySum(f, g)),
        Wedge(a, b), Wedge(ma, b), Wedge(kb, b), Wedge(ea, b), Neg(f), Product(f, g),
        Pairing(a, X), Pairing(ma, X), Pairing(a, mX), Pairing(X, a),
    ]
    # equal but distinct objects: the comparisons a fresh tree asks
    out += [Sum(f, g), Wedge(a, b), Wedge(ma, b), MySum(f, g), Integer(2), MyInt(2)]
    return out


# ------------------------------------------------------------ O1: same_value asks the class first


def _same_value_reference(a, b):
    """``same_value`` as it was before PERF O1 (no class test before the honesty walk)."""
    from jacopy.core.expr import Expr

    if a is b:
        return True
    if isinstance(a, Expr) and isinstance(b, Expr):
        if trust.honest_identity(a) and trust.honest_identity(b):
            return a == b
        return structural_key(a) == structural_key(b)
    return False


def test_o1_same_value_agrees_with_the_reference_on_every_pair():
    nodes = _nodes()
    for x, y in itertools.product(nodes, repeat=2):
        assert trust.same_value(x, y) == _same_value_reference(x, y), (x, y)


def test_o1_same_value_implies_one_class():
    nodes = _nodes()
    for x, y in itertools.product(nodes, repeat=2):
        if _same_value_reference(x, y):
            assert type(x) is type(y), (x, y)


def test_o1_twin_equal_library_trees_and_caller_numerals_stay_the_same():
    reg = PropertyRegistry()
    f, g = functions("f g", registry=reg)
    assert trust.same_value(Sum(f, g), Sum(f, g))
    assert trust.same_value(MyInt(2), MyInt(2))
    assert not trust.same_value(MyInt(2), Integer(2))
    assert not trust.same_value(Integer(2), Rational(2, 1)) or type(Rational(2, 1)) is Integer
