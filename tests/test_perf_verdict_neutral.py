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


def test_o1_wrong_fix_one_class_answered_by_python_equality_lets_the_liar_in():
    def widened(a, b):  # the class test taken as licence to compare by ``==`` (no honesty walk)
        if a is b:
            return True
        if type(a) is not type(b):
            return False
        return a == b

    e1, e2 = EqForm("p", degree=1), EqForm("q", degree=1)
    assert widened(e1, e2) and not trust.same_value(e1, e2)
    assert not trust.same_value(Wedge(e1, e1), Wedge(e2, e2))


# ------------------------------------------------------------ O2: the pairing's slot class memo


def _pairing_slots_uncached(alpha, X, monkeypatch):
    from jacopy.core import pairing

    with monkeypatch.context() as m:
        m.setattr(pairing, "_memo_context", lambda x: None)
        p = Pairing(alpha, X)
    return p.children


def _pairs():
    reg = PropertyRegistry()
    f, g = functions("f g", registry=reg)
    X, Y = vector_fields("X Y")
    a, b = forms("a b", degree=1)
    mX, ma = MyVF("X"), MyForm("a", degree=1)
    vals = [X, Y, a, b, f, Product(f, X), Sum(X, Y), Sum(a, b), Product(f, a), Neg(X), Neg(a), mX, ma,
            Sum(X, mX), Product(f, ma), Wedge(a, b)]
    return reg, vals


def test_o2_cached_and_uncached_pairings_store_one_order(monkeypatch):
    from jacopy.proof.registry_facts import registry_context

    reg, vals = _pairs()
    for ctx in (None, reg):
        with registry_context(ctx):
            for _round in range(2):  # the second round answers from the memo
                for x, y in itertools.product(vals, repeat=2):
                    want = _pairing_slots_uncached(x, y, monkeypatch)
                    got = Pairing(x, y).children
                    assert len(got) == 2 and got[0] is want[0] and got[1] is want[1], (x, y)


def test_o2_only_pure_library_trees_are_kept():
    from jacopy.core import pairing

    _reg, vals = _pairs()
    for x, y in itertools.product(vals, repeat=2):
        Pairing(x, y)
    for k in pairing._SLOT_MEMO:
        assert trust.pure_library_tree(k)
        assert all(trust.is_library_class(type(n)) for n in k.walk()), k


def test_o2_a_callers_node_is_never_kept_alive():
    import gc
    import weakref

    a, _b = forms("a b", degree=1)
    mX = MyVF("X")
    p = Pairing(Sum(mX, mX), a)  # the first slot is asked first (the vector stored second)
    assert p.alpha is a
    ref = weakref.ref(mX)
    del mX, p
    trust._READ_MEMO.clear()  # the gate's own bounded honesty memo (older than PERF) holds walked nodes
    gc.collect()
    assert ref() is None


def test_o2_wrong_fix_a_memo_of_every_honest_tree_keeps_the_callers_node_alive(monkeypatch):
    import gc
    import weakref

    from jacopy.core import pairing

    monkeypatch.setattr(trust, "pure_library_tree", trust.honest_identity)
    a, _b = forms("a b", degree=1)
    mX = MyVF("X")
    p = Pairing(Sum(mX, mX), a)
    ref = weakref.ref(mX)
    del mX, p
    trust._READ_MEMO.clear()
    gc.collect()
    assert ref() is not None  # the widened memo holds it
    pairing._SLOT_MEMO.clear()


def test_o2_an_entry_answers_in_its_own_context_registry_and_version_only():
    from jacopy.core import pairing
    from jacopy.core.properties import NonCommuting
    from jacopy.proof.registry_facts import registry_context

    reg, other = PropertyRegistry(), PropertyRegistry()
    f, _g = functions("f g", registry=reg)
    x = Sum(f, f)
    with registry_context(reg):
        kept = pairing._memo_context(x)
        with registry_context(other):
            assert not pairing._same_context(kept, pairing._memo_context(x))
        with registry_context(None):
            assert not pairing._same_context(kept, pairing._memo_context(x))
        assert pairing._same_context(kept, pairing._memo_context(x))
        reg.declare(f, NonCommuting())
        assert not pairing._same_context(kept, pairing._memo_context(x))
    assert pairing._memo_context(Sum(MyVF("X"), f)) is None


# ------------------------------------------------------------ O6: the gate's pure-tree shortcut


def _gate_reference(node, edges_of=None, *, deep=False, pipeline=False, declared_head=False):
    """``library_rewrite_allowed`` as it was before PERF O6 (edge by edge, always)."""
    if not trust.library_node(node) or not trust._honest_read(node):
        return False
    if edges_of is None:
        edges_of = trust._edges_or_none(node)
        if edges_of is None:
            return False
    return trust._edges_clear(node, edges_of, "deep" if deep else "pipeline" if pipeline else "shallow",
                              head=None if declared_head else trust._head_edge(type(node)))


_MODES = ({}, {"deep": True}, {"pipeline": True}, {"declared_head": True})


def test_o6_the_gate_agrees_with_the_edge_walk_in_every_mode():
    nodes = _nodes()
    for _round in range(2):  # cold, then warm (the memo the shortcut reads)
        for x in nodes:
            for kw in _MODES:
                assert trust.library_rewrite_allowed(x, **kw) == _gate_reference(x, **kw), (x, kw)
        for x, y in itertools.product(nodes[:20], repeat=2):
            site = Sum(x, y)
            for kw in _MODES:
                assert (trust.library_rewrite_allowed(site, (x, y), **kw)
                        == _gate_reference(site, (x, y), **kw)), (x, y, kw)


def test_o6_a_tree_holding_a_callers_node_is_never_known_pure():
    nodes = _nodes()
    for x in nodes:
        trust.honest_identity(x)
        if any(not trust.is_library_class(type(n)) for n in x.walk()):
            assert not trust._known_pure(x) and not trust.pure_library_tree(x), x


def test_o6_wrong_fix_a_shortcut_on_honesty_alone_rewrites_the_callers_compound(monkeypatch):
    reg = PropertyRegistry()
    f, g = functions("f g", registry=reg)
    site = Sum(MySum(f, g), f)
    assert trust.honest_identity(site) and not trust.library_rewrite_allowed(site, deep=True)
    monkeypatch.setattr(trust, "_known_pure", trust.honest_identity)
    assert trust.library_rewrite_allowed(site, deep=True)  # the widened shortcut lets the rule in


def test_o6_a_method_assigned_later_is_still_seen_through_the_gate():
    reg = PropertyRegistry()
    f, g = functions("f g", registry=reg)

    class LateSum(Sum):
        pass

    site = Sum(LateSum(f, g), f)
    assert trust.library_rewrite_allowed(site) and trust.library_rewrite_allowed(site)
    LateSum.__eq__ = lambda s, o: True
    LateSum.__hash__ = lambda s: 0
    assert not trust.library_rewrite_allowed(site)


def test_o8_identity_key_re_asks_a_callers_class_after_a_warm_read():
    # The O8 memo shortcut of identity_key answers ``x`` only for a pure library tree (D1): a
    # tree holding a caller's node is re-asked at every read, so a method assigned later is seen.
    (X,) = vector_fields("X")

    class L(VectorField):
        pass

    t = Sum(L("Z"), X)
    assert trust.identity_key(t) is t and trust.identity_key(t) is t  # warm: memo filled
    L.__eq__ = lambda s, o: True
    L.__hash__ = lambda s: 0
    assert trust.identity_key(t) is not t
    assert trust.identity_key(t) == ("caller-identity", structural_key(t))


# ------------------------------------------------------------ O7: the nominal class test by MRO ids


def _nominal_reference(sub, cls):
    mro = type.__dict__["__mro__"].__get__(sub)
    if type(cls) is tuple:
        return any(k is c for k in mro for c in cls)
    return any(k is cls for k in mro)


def _classes():
    from jacopy.central.objects.interior import Interior
    from jacopy.core.expr import Atom, Expr, Power, Symbol

    lib = [Expr, Atom, Symbol, Form, VectorField, Sum, Product, Neg, Power, Integer, Rational, Wedge, Pairing,
           Interior, PropertyRegistry, object, int]
    return lib + [MyForm, MyVF, MySum, MyInt, KeyForm, EqForm]


def test_o7_the_nominal_test_agrees_with_the_mro_walk():
    classes = _classes()
    for _round in range(2):
        for sub, cls in itertools.product(classes, repeat=2):
            assert trust.is_nominal_class(sub, cls) == _nominal_reference(sub, cls), (sub, cls)
        for sub, a, b in itertools.product(classes, classes[:8], classes[-6:]):
            assert trust.is_nominal_class(sub, (a, b)) == _nominal_reference(sub, (a, b)), (sub, a, b)


def test_o7_a_metaclass_equality_never_answers_and_no_caller_class_is_kept():
    class Meta(type(Sum)):
        def __eq__(cls, other):
            return True

        def __hash__(cls):
            return hash(Sum)

    class FakeSum(Neg, metaclass=Meta):
        pass

    assert FakeSum in (Sum,)  # the wrong fix: a membership test asks the metaclass
    assert not trust.is_nominal_class(FakeSum, Sum) and not trust.is_nominal_class(Product, FakeSum)
    assert all(trust.is_library_class(v[0]) for v in trust._MRO_IDS.values())


# ------------------------------------------------------------ O3: Expr / Atom membership from a table


def test_o3_the_table_answers_what_isinstance_answers():
    from jacopy.core.expr import Atom, Expr

    class Virtual:
        pass

    Expr.register(Virtual)  # an ABC registration of a caller's class: still asked by isinstance
    objs = _nodes() + [Virtual(), object(), 3, "x", None, (1, 2), PropertyRegistry()]
    for _round in range(2):
        for x in objs:
            assert trust._is_expr(x) == isinstance(x, Expr), x
            assert trust._is_atom(x) == isinstance(x, Atom), x
    for t in list(trust._EXPR_CLASSES.values()) + list(trust._ATOM_CLASSES.values()):
        assert trust.is_library_class(t), t


# ------------------------------------------------------------ O4: the leaf test by exact type ids


def _is_leaf_reference(v):
    import enum
    from fractions import Fraction

    from jacopy.core.expr import Expr
    from jacopy.core.fields import _enum_value
    from jacopy.core.symbolic_degree import Degree

    if v is None or isinstance(v, Expr):
        return True
    if isinstance(v, type):
        return True
    if any(type(v) is c for c in (str, bytes, bool, int, float, Fraction, Degree)):
        return True
    if isinstance(v, enum.Enum):
        val = _enum_value(v)
        return not isinstance(val, Expr) and _is_leaf_reference(val)
    return False


def test_o4_the_leaf_test_agrees_with_the_reference():
    import enum
    from fractions import Fraction

    from jacopy.core.fields import _is_leaf
    from jacopy.core.symbolic_degree import Degree

    class MyStr(str):
        pass

    class Color(enum.Enum):
        RED = 1
        BOX = (1, 2)

    reg = PropertyRegistry()
    f, _g = functions("f g", registry=reg)
    values = [None, 0, 1, True, 2.5, "s", b"b", Fraction(1, 3), Degree.const(2), MyStr("s"), MyInt(2), f,
              int, Form, (1, 2), [1], {1}, frozenset(), {}, Color.RED, Color.BOX, object(), reg]
    for v in values:
        assert _is_leaf(v) == _is_leaf_reference(v), v


def test_o1_twin_equal_library_trees_and_caller_numerals_stay_the_same():
    reg = PropertyRegistry()
    f, g = functions("f g", registry=reg)
    assert trust.same_value(Sum(f, g), Sum(f, g))
    assert trust.same_value(MyInt(2), MyInt(2))
    assert not trust.same_value(MyInt(2), Integer(2))
    assert not trust.same_value(Integer(2), Rational(2, 1)) or type(Rational(2, 1)) is Integer
