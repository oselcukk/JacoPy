"""The library's per-node cache, Expr's ``_meta`` slot (K-SAG Faz 2.6, lane PERF-2).

A :class:`~jacopy.core.expr.NodeMeta` in a node's ``_meta`` slot states that the node's tree is a PURE
library tree (every node of a library class, of honest identity, with readable edges) and carries
the node's library hash once computed. Every section holds a twin (the cached answer equals the
reference spelling of the slow path, cold and warm, on library, caller, opaque and numeral nodes)
and a wrong-fix mutant that goes red when the cache is widened (invariant D1: a caller-class node
is never kept as honest; every read re-asks its class as it is now). The cache is not a field: no
pickle, copy, field read or rebuild carries it.
"""

import copy
import itertools
import pickle

import pytest

from jacopy.central.objects import forms, functions, vector_fields
from jacopy.central.objects.form import Form
from jacopy.central.objects.vector_field import VectorField
from jacopy.core import trust
from jacopy.core.expr import META_OF, Expr, Integer, Neg, NodeMeta, Product, Rational, Sum
from jacopy.core.fields import field_values, rebuilt_as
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


class OwnMetaVF(VectorField):
    """A caller's class that uses the name ``_meta`` for data of its own."""

    def __init__(self, name):
        super().__init__(name)
        self._meta = {"colour": "red"}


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
        Sum(Product(f, Pairing(a, X)), Neg(Wedge(a, b))), Sum(Product(f, Pairing(a, mX)), Neg(Wedge(a, b))),
    ]
    # equal but distinct objects: the comparisons a fresh tree asks
    out += [Sum(f, g), Wedge(a, b), Wedge(ma, b), MySum(f, g), Integer(2), MyInt(2)]
    return out


def _meta(x):
    try:
        return META_OF(x)
    except AttributeError:
        return None


def _without_meta(state):
    """The slot state of a node as it was before the ``_meta`` slot (no NodeMeta in it)."""
    if type(state) is tuple and type(state[1]) is dict:
        slots = {k: v for k, v in state[1].items() if type(v) is not NodeMeta}
        return (state[0], slots) if slots else state[0]
    return state


# ------------------------------------------------------------ step 1: the slot is no field


def test_s1_pickle_and_copy_never_carry_the_cache():
    for x in _nodes():
        if type(x).__reduce__ is object.__reduce__ and _meta(x) is None and trust.pure_library_tree(x):
            object.__setattr__(x, "_meta", NodeMeta())  # as the library writes it on a pure tree
        for proto in range(pickle.HIGHEST_PROTOCOL + 1):
            y = pickle.loads(pickle.dumps(x, proto))
            assert type(y) is type(x), (x, proto)
            if trust.pure_library_tree(x):  # an opaque node is its object alone: its copy is another
                assert y == x and hash(y) == hash(x) and trust.same_value(y, x), (x, proto)
            assert type(_meta(y)) is not NodeMeta, (x, proto)
        for y in (copy.copy(x), copy.deepcopy(x)):
            assert type(_meta(y)) is not NodeMeta, x


def test_s1_twin_the_state_is_the_fields_alone():
    for x in _nodes():
        if type(x).__reduce__ is not object.__reduce__ or not trust.pure_library_tree(x):
            continue
        before = object.__getstate__(x)
        if _meta(x) is None:
            object.__setattr__(x, "_meta", NodeMeta())
        assert x.__getstate__() == _without_meta(object.__getstate__(x)) == _without_meta(before), x
        assert field_values(x) == [(k, v) for k, v in field_values(x) if type(v) is not NodeMeta]
        assert all(k != "_meta" for k, _v in field_values(x)), x


def test_s1_a_callers_own_meta_is_its_field_as_before():
    m = OwnMetaVF("Z")
    assert m._meta == {"colour": "red"}
    assert ("_meta", {"colour": "red"}) in field_values(m)
    y = pickle.loads(pickle.dumps(m))
    assert y._meta == {"colour": "red"} and copy.deepcopy(m)._meta == {"colour": "red"}
    assert trust.honest_identity(Sum(m, m)) and not trust.pure_library_tree(Sum(m, m))


def test_s1_a_rebuild_into_a_callers_class_never_takes_the_cache():
    reg = PropertyRegistry()
    f, g = functions("f g", registry=reg)
    lib = Sum(f, g)
    assert trust.pure_library_tree(lib)
    object.__setattr__(lib, "_meta", _meta(lib) or NodeMeta())
    node = MySum(g, f)
    twin = rebuilt_as(node, lib)
    assert type(twin) is MySum and _meta(twin) is None


def test_s1_wrong_fix_the_default_state_carries_the_cache(monkeypatch):
    reg = PropertyRegistry()
    f, g = functions("f g", registry=reg)
    x = Sum(f, g)
    object.__setattr__(x, "_meta", NodeMeta())
    monkeypatch.setattr(Expr, "__getstate__", object.__getstate__)
    assert type(_meta(pickle.loads(pickle.dumps(x)))) is NodeMeta  # the red the test above guards


def test_s1_every_library_node_class_still_builds_and_has_the_slot():
    # the slot sits on Expr: a library class with slots of its own keeps its layout
    def subs(c):
        for s in c.__subclasses__():
            yield s
            yield from subs(s)

    for cls in subs(Expr):
        assert "_meta" in dir(cls), cls
        assert cls.__dict__.get("_meta") is None or not trust.is_library_class(cls), cls
