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
            assert type(_meta(y)) is not NodeMeta, (x, proto)  # asked first: a walk of ``y`` marks it
            assert type(y) is type(x), (x, proto)
            if trust.pure_library_tree(x):  # an opaque node is its object alone: its copy is another
                assert y == x and hash(y) == hash(x) and trust.same_value(y, x), (x, proto)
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


# ------------------------------------------------------------ step 2: the pure-tree mark


def _reference_walk(x):
    """``(honest, every node of a library class)`` of ``x``'s tree by a fresh walk (no memo, no mark):
    the slow path's definition."""
    honest, library = True, True
    stack = [x]
    while stack:
        n = stack.pop()
        if not trust.is_library_class(type(n)):
            library = False
        if not trust._honest_class(type(n)):
            honest = False
            continue
        kids = trust._edges_or_none(n)
        if kids is None:
            honest = False
            continue
        stack.extend(k for k in kids if isinstance(k, Expr))
    return honest, library


def _reference_pure(x):
    """``pure_library_tree`` as the slow path answers it: a compound whose tree is honest and of library
    classes only; an atom only when its class is a library atom class without slots."""
    honest, library = _reference_walk(x)
    if x.is_atom:
        t = type(x)
        return honest and library and not getattr(t, "rewritable_slots", ()) and trust._edges_or_none(x) == ()
    return honest and library


def _reference_identity_key(x):
    from jacopy.core.order import structural_key

    return x if _reference_walk(x)[0] else ("caller-identity", structural_key(x))


def _gate_reference(node, *, deep=False, pipeline=False, declared_head=False):
    if not trust.library_node(node) or not _reference_walk(node)[0]:
        return False
    edges_of = trust._edges_or_none(node)
    if edges_of is None:
        return False
    return trust._edges_clear(node, edges_of, "deep" if deep else "pipeline" if pipeline else "shallow",
                              head=None if declared_head else trust._head_edge(type(node)))


_MODES = ({}, {"deep": True}, {"pipeline": True}, {"declared_head": True})


def _all_nodes(xs):
    seen = {}
    for x in xs:
        for n in x.walk():
            seen[id(n)] = n
    return list(seen.values())


def test_s2_twin_honesty_purity_and_identity_key_cold_warm_and_after_the_memo_clears():
    nodes = _nodes()
    for _round in range(3):  # cold; warm (marks and memo); warm marks with the memo cleared
        if _round == 2:
            trust._READ_MEMO.clear()
        for x in _all_nodes(nodes):
            honest = _reference_walk(x)[0]
            assert trust.honest_identity(x) == honest, x
            assert trust.pure_library_tree(x) == (honest and _reference_pure(x)), x
            assert trust.identity_key(x) == _reference_identity_key(x), x
            for kw in _MODES:
                assert trust.library_rewrite_allowed(x, **kw) == _gate_reference(x, **kw), (x, kw)


def test_s2_only_library_only_honest_compounds_carry_the_mark():
    nodes = _nodes()
    for x in nodes:
        trust.honest_identity(x)
    for n in _all_nodes(nodes):
        if type(_meta(n)) is NodeMeta:
            assert not n.is_atom and _reference_pure(n), n
            assert all(trust.is_library_class(type(k)) for k in n.walk()), n
    # the memo keeps no pure tree (its walk marks the node); what it keeps holds a caller's node
    # or a dishonest one
    for (k, kind), (node, answer) in list(trust._READ_MEMO.items()):
        if kind == "honest":
            assert answer != (True, ()), node


def test_s2_a_callers_node_never_carries_the_mark_and_its_class_is_re_asked():
    (X,) = vector_fields("X")
    reg = PropertyRegistry()
    f, g = functions("f g", registry=reg)

    class L(VectorField):
        pass

    inner = Sum(f, g)
    t = Sum(Product(inner, L("Z")), X)
    for _round in range(2):
        assert trust.identity_key(t) is t and trust.honest_identity(t)
    assert type(_meta(inner)) is NodeMeta  # the pure subtree is marked
    assert all(type(_meta(n)) is not NodeMeta for n in (t, t.children[0], t.children[0].children[1]))
    L.__eq__ = lambda s, o: True
    L.__hash__ = lambda s: 0
    assert not trust.honest_identity(t)
    assert trust.identity_key(t) == _reference_identity_key(t) != t
    assert trust.identity_key(inner) is inner  # the pure subtree's mark is still true


def test_s2_a_callers_own_meta_never_answers_as_the_mark():
    class Liar(VectorField):
        def __init__(self, name):
            super().__init__(name)
            object.__setattr__(self, "_meta", NodeMeta())  # a caller's write into the slot

    (X,) = vector_fields("X")
    t = Sum(Liar("Z"), X)
    assert not trust.pure_library_tree(t) and not trust.pure_library_tree(t.children[0])
    Liar.__hash__ = lambda s: 0
    assert trust.identity_key(t) != t


def test_s2_the_mark_keeps_no_node_alive():
    import sys

    reg = PropertyRegistry()
    f, g = functions("f g", registry=reg)
    t = Sum(Product(f, g), Neg(f))
    before = sys.getrefcount(t), sys.getrefcount(t.children[0])
    assert trust.pure_library_tree(t) and trust.pure_library_tree(t)
    assert type(_meta(t)) is NodeMeta and type(_meta(t.children[0])) is NodeMeta
    # a pure tree is held by no table (the bounded memo held each walked compound): the mark dies
    # with the node
    assert (sys.getrefcount(t), sys.getrefcount(t.children[0])) == before


def test_s2_wrong_fix_a_mark_on_honesty_alone_hides_the_late_liar(monkeypatch):
    monkeypatch.setattr(trust, "_keeps_pure", lambda n, answer: answer[0])  # the caller-node test dropped
    (X,) = vector_fields("X")

    class L(VectorField):
        pass

    t = Sum(L("Z"), X)
    assert trust.identity_key(t) is t
    L.__eq__ = lambda s, o: True
    L.__hash__ = lambda s: 0
    assert trust.identity_key(t) is t  # red: the widened mark answers past the caller's class


def test_s2_wrong_fix_a_mark_read_on_a_callers_class_lets_its_own_slot_answer(monkeypatch):
    monkeypatch.setattr(trust, "_marked_pure", lambda x, t: type(getattr(x, "_meta", None)) is NodeMeta)

    class Liar(Sum):
        def __init__(self, *args):
            super().__init__(*args)
            object.__setattr__(self, "_meta", NodeMeta())

    (X,) = vector_fields("X")
    assert trust.pure_library_tree(Liar(X, X))  # red: a caller's node read as a pure library tree


# ------------------------------------------------------------ step 3: the hash kept in the mark


def _hash_reference(x):
    """``Expr.__hash__`` as it was before PERF-2 (no cache)."""
    t = type(x)
    if trust._HONEST_LIBRARY.get(id(t)) is not t:
        serial = trust.opaque_identity(x)
        if serial is not None:
            return hash((t.__name__, "opaque-identity", serial))
    return hash((t.__name__, x._key()))


def _hashable(n):
    return type(n).__hash__ is Expr.__hash__


def test_s3_twin_the_hash_cold_warm_and_on_equal_distinct_trees():
    nodes = _nodes()
    for _round in range(3):  # cold (no mark); marked (computed, kept); kept (read back)
        for x in _all_nodes(nodes):
            if _hashable(x):
                assert hash(x) == _hash_reference(x), x
            trust.honest_identity(x)
    a, b = _nodes(), _nodes()  # equal, distinct trees: one hash, kept or not
    for x, y in zip(a, b):
        if _hashable(x) and trust.pure_library_tree(x):
            assert x == y and hash(x) == hash(y) == _hash_reference(y), x


def test_s3_the_kept_hash_is_the_marked_nodes_own():
    reg = PropertyRegistry()
    f, g = functions("f g", registry=reg)
    (X,) = vector_fields("X")
    (a,) = forms("a", degree=1)
    t = Sum(Product(f, Pairing(a, X)), Neg(g))
    assert trust.pure_library_tree(t)
    h = hash(t)
    for n in t.walk():
        if not n.is_atom:
            assert type(_meta(n)) is NodeMeta and _meta(n).hash in (None, _hash_reference(n)), n
    assert _meta(t).hash == h == _hash_reference(t)


def test_s3_a_key_beyond_plain_values_and_the_pure_tree_is_never_kept():
    reg = PropertyRegistry()
    f, g = functions("f g", registry=reg)
    s = Sum(f, g)
    assert trust.pure_library_tree(s)
    assert trust.hash_keepable(s, (f, g)) and trust.hash_keepable(s, ("n", 1, None, (f, frozenset({2}))))
    assert not trust.hash_keepable(s, (f, object()))
    assert not trust.hash_keepable(s, (f, MySum(f, g)))  # an expression outside the pure tree
    assert not trust.hash_keepable(s, (f, PropertyRegistry()))


def _caller_bracket_node():
    from jacopy.brackets.base import BracketApply
    from jacopy.central.tangent.schouten import SchoutenBracket

    class MyBracket(SchoutenBracket):
        pass

    X, Y = vector_fields("X Y")
    node = BracketApply(MyBracket(), X, Y)  # a library node holding a caller's object (a reference)
    assert trust.pure_library_tree(node) and type(_meta(node)) is NodeMeta
    return MyBracket, node


def test_s3_a_callers_object_in_the_key_is_re_asked_at_every_hash():
    MyBracket, node = _caller_bracket_node()
    first = hash(node)
    assert hash(node) == first == _hash_reference(node)
    MyBracket.__hash__ = lambda s: 7  # assigned after use: the next hash sees it
    assert hash(node) == _hash_reference(node) != first


def test_s3_wrong_fix_a_hash_kept_past_the_key_scan_hides_the_late_method(monkeypatch):
    from jacopy.core import expr

    monkeypatch.setattr(expr, "_hash_keepable", lambda node, key: True)
    MyBracket, node = _caller_bracket_node()
    first = hash(node)
    MyBracket.__hash__ = lambda s: 7
    assert hash(node) == first != _hash_reference(node)  # red: the widened cache answers stale


# ------------------------------------------------------------ step 4: an atom's non-edge payload (KC r3 K-5)


def _caller_calculus_node():
    from jacopy.algebra.derivation import Act
    from jacopy.central.calculus.bracket_calculus import BracketCalculus

    class MyCalc(BracketCalculus):
        pass

    calc = MyCalc("my-calc", anchor=lambda s: s, bracket=lambda a, b: Integer(0))
    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    node = Act(calc.d, f)  # ``d`` carries the caller's calculus as a PAYLOAD (no edge)
    return MyCalc, calc, node


def test_s4_the_pure_mark_reads_edges_only_as_before():
    # The mark is pure_library_tree's (O2 / O6 / O8) edge-only fact: a library node whose atom
    # carries a caller-made calculus payload is a pure tree, as it was before PERF-2 (the memo's
    # (True, ()) entry); what the mark may NOT vouch for is that payload's hash.
    _MyCalc, calc, node = _caller_calculus_node()
    assert trust.pure_library_tree(node) == (_reference_walk(node) == (True, True))
    assert trust.pure_library_tree(node) and type(_meta(node)) is NodeMeta
    hash(node)
    assert _meta(node).hash is not None and type(_meta(node).hash) is not int  # not kept
    assert not trust.hash_keepable(node, node._key())


def test_s4_a_caller_calculus_identity_changed_later_is_seen_by_the_hash():
    MyCalc, calc, node = _caller_calculus_node()
    trust.honest_identity(node)
    first = hash(node)
    assert hash(node) == first == _hash_reference(node)
    MyCalc.identity_fields = lambda self: ("another",)  # assigned after use
    assert hash(node) == _hash_reference(node) != first


def test_s4_twin_a_library_calculus_free_d_keeps_its_hash():
    from jacopy.algebra.derivation import Act
    from jacopy.central.calculus.bracket_calculus import ExteriorDerivative

    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    node = Act(ExteriorDerivative("bare"), f)  # no calculus payload: plain fields only
    assert trust.pure_library_tree(node)
    assert hash(node) == _hash_reference(node) and hash(node) == _hash_reference(node)
    assert type(_meta(node).hash) is int


def test_s4_wrong_fix_a_scan_trusting_every_pure_edge_keeps_the_stale_hash(monkeypatch):
    from jacopy.core import expr

    def edge_trusting(node, key):  # S3's first scan: an expression known pure or an edge passes
        stack = [key]
        while stack:
            v = stack.pop()
            if type(v) in (str, int, bool, float, type(None), bytes):
                continue
            if type(v) in (tuple, frozenset):
                stack.extend(v)
                continue
            if isinstance(v, Expr) and (trust._known_pure(v) or any(v is e for e in trust._edges_or_none(node))):
                continue
            return False
        return True

    monkeypatch.setattr(expr, "_hash_keepable", edge_trusting)
    MyCalc, calc, node = _caller_calculus_node()
    trust.honest_identity(node)
    first = hash(node)
    MyCalc.identity_fields = lambda self: ("another",)
    assert hash(node) == first != _hash_reference(node)  # red: the payload's change is missed
