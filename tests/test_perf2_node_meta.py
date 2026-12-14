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
from jacopy.core.expr import META_OF, Expr, Integer, Neg, NodeMeta, Product, Rational, Sum, slot_state
from jacopy.core.fields import field_values, rebuilt_as
from jacopy.core.pairing import Pairing
from jacopy.core.registry import PropertyRegistry
from jacopy.core.wedge import Wedge

#: the interpreter's default object state: ``object.__getstate__`` (Python 3.11+), else the hand capture
#: Python 3.10 runs (``slot_state``, tested against the former where both exist)
_DEFAULT_STATE = getattr(object, "__getstate__", None) or slot_state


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
        before = _DEFAULT_STATE(x)
        if _meta(x) is None:
            object.__setattr__(x, "_meta", NodeMeta())
        assert x.__getstate__() == _without_meta(_DEFAULT_STATE(x)) == _without_meta(before), x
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
    monkeypatch.setattr(Expr, "__getstate__", _DEFAULT_STATE)
    assert type(_meta(pickle.loads(pickle.dumps(x)))) is NodeMeta  # the red the test above guards


# ------------------------------------------------------------ Python 3.10: no object.__getstate__ (K1 PERF2 M)


def _state_nodes():
    """library, caller (with an instance dictionary) and caller-own-``_meta`` nodes, some marked"""
    out = list(_nodes()) + [OwnMetaVF("Z")]
    loose = MyVF("W")
    loose.extra = 3  # a caller node's instance dictionary entry
    out.append(loose)
    for x in out:
        if type(x).__reduce__ is object.__reduce__ and _meta(x) is None and trust.pure_library_tree(x):
            object.__setattr__(x, "_meta", NodeMeta())
    return out


@pytest.mark.skipif(not hasattr(object, "__getstate__"), reason="Python 3.10: no object.__getstate__ to compare")
def test_310_twin_the_hand_capture_is_the_interpreters_default_state():
    for x in _state_nodes():
        assert slot_state(x) == object.__getstate__(x), x
    # a slotted non-node value and a plain object: the same rule
    reg = PropertyRegistry()
    assert slot_state(reg) == object.__getstate__(reg)
    assert slot_state(NodeMeta()) == object.__getstate__(NodeMeta())


def test_310_the_branch_without_object_getstate_pickles_and_copies_the_fields_alone(monkeypatch):
    # the Python 3.10 branch of Expr.__getstate__, run on this interpreter
    from jacopy.core import expr

    monkeypatch.setattr(expr, "_object_state", slot_state)
    for x in _state_nodes():
        assert x.__getstate__() == _without_meta(slot_state(x)), x
        for proto in range(pickle.HIGHEST_PROTOCOL + 1):
            y = pickle.loads(pickle.dumps(x, proto))
            assert type(y) is type(x) and type(_meta(y)) is not NodeMeta, (x, proto)
            if trust.pure_library_tree(x):
                assert y == x and hash(y) == hash(x), (x, proto)
        for y in (copy.copy(x), copy.deepcopy(x)):
            assert type(_meta(y)) is not NodeMeta, x
    m = pickle.loads(pickle.dumps(OwnMetaVF("Z")))
    assert m._meta == {"colour": "red"}  # a caller's own ``_meta`` value is its field, carried
    loose = MyVF("W")
    loose.extra = 3
    assert copy.deepcopy(loose).extra == 3 and pickle.loads(pickle.dumps(loose)).extra == 3


def test_310_the_state_branch_is_the_interpreters():
    from jacopy.core import expr

    if hasattr(object, "__getstate__"):
        assert expr._object_state is object.__getstate__
    else:
        assert expr._object_state is slot_state


def test_310_wrong_fix_a_state_without_the_slots_loses_the_fields(monkeypatch):
    # a hand capture reading the instance dictionary alone (no slots) would drop every slotted field
    from jacopy.core import expr

    monkeypatch.setattr(expr, "_object_state", lambda obj: getattr(obj, "__dict__", None) or None)
    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    assert field_values(f)
    assert field_values(pickle.loads(pickle.dumps(f))) == []  # red: the slotted fields are gone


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


# ------------------------------------------------------------ K1 PERF2 finding 1: no value trusted for its class
#
# A LIBRARY calculus (or structure, or hook) may carry a caller's node in what the key reads of it. The
# hash is kept only when every value the key reads, all the way down, is library-plain; a library class
# vouches for nothing by itself.


def _caller_pv():
    from jacopy.central.objects.multivector import PVector

    class MyPV(PVector):
        pass

    return MyPV


def _library_fn():
    from jacopy.packages.poisson.tilde import _tilde_koszul

    return _tilde_koszul


def _poisson(pv_class):
    from jacopy.packages.poisson.core import PoissonStructure

    return PoissonStructure(pv_class("pi", degree=2))


def _f():
    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    return f


def _tilde_d_node(P, f):
    from jacopy.algebra.derivation import Act
    from jacopy.packages.poisson.tilde import tilde_calculus

    return Act(tilde_calculus(P).d, f)


def _structure_only(P, f):
    from jacopy.algebra.derivation import Act
    from jacopy.central.calculus.bracket_calculus import BracketCalculus

    fn = _library_fn()
    return Act(BracketCalculus("k1-structure", anchor=fn, bracket=fn, structure=P).d, f)


def _anchor_only(P, f):
    from jacopy.algebra.derivation import Act
    from jacopy.central.calculus.bracket_calculus import BracketCalculus

    return Act(BracketCalculus("k1-anchor", anchor=P.sharp_vf, bracket=_library_fn()).d, f)


def _hook_only(P, f):
    from jacopy.algebra.derivation import Act
    from jacopy.central.calculus.bracket_calculus import BracketCalculus, CalculusHook

    fn = _library_fn()
    return Act(BracketCalculus("k1-hook", anchor=fn, bracket=CalculusHook(fn, P)).d, f)


def _tilde_lie_node(P, f):
    from jacopy.algebra.derivation import Act
    from jacopy.packages.poisson.tilde import tilde_calculus

    (X,) = vector_fields("X")
    return Act(tilde_calculus(P).lie(X), f)


def _nested_in_a_compound(P, f):
    reg = PropertyRegistry()
    (g,) = functions("g", registry=reg)
    return Sum(_tilde_d_node(P, f), Product(g, f))


_BUILDERS = [_tilde_d_node, _structure_only, _anchor_only, _hook_only, _tilde_lie_node, _nested_in_a_compound]


def test_k1_the_verifiers_counterexample_a_caller_multivector_behind_a_library_calculus():
    MyPV = _caller_pv()
    P = _poisson(MyPV)
    f = _f()
    n = _tilde_d_node(P, f)
    assert trust.pure_library_tree(n) and type(_meta(n)) is NodeMeta  # the edge-only mark, as before
    first = hash(n)
    assert type(_meta(n).hash) is not int and not trust.hash_keepable(n, n._key())  # not kept
    MyPV._key = lambda self: ("other",)  # assigned after use
    n2 = _tilde_d_node(P, f)
    assert n == n2
    assert hash(n) == hash(n2) == _hash_reference(n) != first
    assert n2 in {n} and n in {n2}


@pytest.mark.parametrize("build", _BUILDERS, ids=lambda b: b.__name__)
def test_k1_twin_every_path_to_a_caller_node_is_re_asked(build):
    MyPV = _caller_pv()
    P = _poisson(MyPV)
    f = _f()
    n = build(P, f)
    trust.honest_identity(n)
    first = hash(n)
    assert first == _hash_reference(n) and hash(n) == first
    assert type(_meta(n).hash) is not int, build  # the caller's node is reached: never kept
    # the node whose own key reads the caller's node (in the nested case its compound holds it as a
    # child: the CHILDREN tuple's own hash may be cached by the interpreter, CPython 3.14+, so the
    # uncached reference of the compound does not move either; the child does)
    inner = n.children[0] if build is _nested_in_a_compound else n
    inner_first = hash(inner)
    MyPV._key = lambda self: ("other", self._name)  # assigned after use
    n2 = build(P, f)
    assert hash(n) == _hash_reference(n), build
    assert hash(inner) == _hash_reference(inner) != inner_first, build  # the next hash sees the late method
    if n == n2 and build is not _nested_in_a_compound:
        assert hash(n) == hash(n2) and n2 in {n}, build


@pytest.mark.parametrize("build", _BUILDERS, ids=lambda b: b.__name__)
def test_k1_twin_the_same_trees_of_library_values_keep_their_hash(build):
    from jacopy.central.objects.multivector import PVector

    P = _poisson(PVector)
    f = _f()
    n = build(P, f)
    trust.honest_identity(n)
    assert hash(n) == _hash_reference(n) and hash(n) == _hash_reference(n)
    assert type(_meta(n).hash) is int, build  # kept: every value its key reads is library-plain
    assert n == build(P, f) and hash(n) == hash(build(P, f))


def test_k1_a_caller_value_anywhere_in_a_calculus_identity_is_not_plain():
    from jacopy.algebra.derivation import Act
    from jacopy.central.calculus.bracket_calculus import BracketCalculus
    from jacopy.central.objects.bundle import Bundle
    from jacopy.central.objects.multivector import PVector

    class MyBundle(Bundle):
        pass

    fn = _library_fn()
    f = _f()
    lib = BracketCalculus("k1-lib", anchor=fn, bracket=fn, structure=_poisson(PVector))
    assert trust.hash_keepable(f, (f, lib))
    for calc in (
        BracketCalculus("k1-lambda", anchor=lambda s: s, bracket=fn),  # a caller's function
        BracketCalculus("k1-bundle", anchor=fn, bracket=fn, bundle=MyBundle("E", dim=2)),  # a caller's bundle
        BracketCalculus("k1-pv", anchor=fn, bracket=fn, structure=_poisson(_caller_pv())),
        BracketCalculus("k1-deep", anchor=fn, bracket=fn,
                        structure=_poisson(lambda name, degree: PVector(name, degree=degree,
                                                                        bundle=MyBundle("F", dim=3)))),
    ):
        assert not trust.hash_keepable(f, (f, calc)), calc
        n = Act(calc.d, f)
        trust.honest_identity(n)
        assert hash(n) == _hash_reference(n) and type(_meta(n).hash) is not int, calc
    # a caller's object inside a library value object's stored state, and a mutable container
    assert not trust.hash_keepable(f, (f, [1]))
    assert not trust.hash_keepable(f, (f, PVector("pi", degree=2, bundle=MyBundle("G", dim=2))))


def test_k1_a_shared_or_cyclic_value_is_scanned_once_and_still_judged():
    from jacopy.central.objects.multivector import PVector

    MyPV = _caller_pv()
    f = _f()
    lib = PVector("pi", degree=2)
    assert trust.hash_keepable(f, (lib, lib, (lib,)))
    assert not trust.hash_keepable(f, (lib, MyPV("pi", degree=2), lib))


def _class_trusting(original):
    """the K1-refused rule: a library calculus is plain for its class alone (its identity unscanned)"""
    from jacopy.central.calculus.bracket_calculus import BracketCalculus

    def scan(v, t, stack):
        if trust.is_library_class(t) and trust.is_nominal_class(t, BracketCalculus):
            return True
        return original(v, t, stack)

    return scan


def test_k1_wrong_fix_trusting_a_library_calculus_for_its_class_keeps_the_stale_hash(monkeypatch):
    monkeypatch.setattr(trust, "_library_value", _class_trusting(trust._library_value))
    MyPV = _caller_pv()
    P = _poisson(MyPV)
    f = _f()
    n = _tilde_d_node(P, f)
    trust.honest_identity(n)
    first = hash(n)
    assert type(_meta(n).hash) is int  # kept on the class alone
    MyPV._key = lambda self: ("other",)
    n2 = _tilde_d_node(P, f)
    assert n == n2 and hash(n) == first != hash(n2)  # red: equal nodes, different hashes
    assert n2 not in {n}


# ------------------------------------------------------------ K1 tour 2: library values on builtin containers
#
# A library class built on a builtin container (the registry's ``Declaration``, a ``NamedTuple``) holds
# what a key reads in the container's native storage, which no stored-state read sees: an immutable
# container's items are scanned; any other builtin storage is not plain.


class _CallerObject:
    """a caller's plain object (hashed by its own code)"""


def _honest(*nodes):
    """the nodes, their classes verified honest first (a node of a class not yet verified is never plain)"""
    for n in nodes:
        trust.honest_identity(n)
    return nodes


def _library_pv():
    from jacopy.central.objects.multivector import PVector

    (pv,) = _honest(PVector("pi", degree=2))
    return pv


def test_k1_tour2_a_declaration_with_a_caller_value_inside_is_not_plain():
    from jacopy.core.registry import Declaration

    (f,) = _honest(_f())
    caller_pv = _caller_pv()("pi", degree=2)
    for prop in (_CallerObject(), _poisson(_caller_pv()), caller_pv, [1]):
        assert not trust.hash_keepable(f, (Declaration(prop, "exact", None),)), prop
        assert not trust.hash_keepable(f, Declaration(None, "class", (1, prop))), prop  # deeper in an item
        assert not trust.hash_keepable(f, (f, (_library_pv(), Declaration(prop, "exact", None)))), prop
    for prop in (_CallerObject(), caller_pv):  # hashable: also inside a frozenset
        assert not trust.hash_keepable(f, (f, frozenset({Declaration(prop, "exact", None)}))), prop


def test_k1_tour2_twin_a_declaration_of_library_plain_values_is_plain():
    from jacopy.central.objects.multivector import PVector
    from jacopy.core.registry import Declaration

    (f,) = _honest(_f())
    pv = _library_pv()
    assert trust.hash_keepable(f, (Declaration(None, "exact", (0, 0)),))
    assert trust.hash_keepable(f, Declaration(None, "class", (1, 2)))
    assert trust.hash_keepable(f, (f, Declaration(pv, "class", (1, 2))))
    assert trust.hash_keepable(f, (f, (pv, Declaration(pv, "exact", None))))
    assert trust.hash_keepable(f, (f, frozenset({Declaration(pv, "exact", None)})))
    assert trust.hash_keepable(f, Declaration(_poisson(PVector), "predicate", (2, 0)))


def test_k1_tour2_library_classes_on_builtin_bases_are_judged_by_their_storage(monkeypatch):
    import collections
    import typing

    LibTuple = type("LibTuple", (tuple,), {})
    LibSet = type("LibSet", (frozenset,), {})
    LibList = type("LibList", (list,), {})
    LibDict = type("LibDict", (dict,), {})
    LibDeque = type("LibDeque", (collections.deque,), {})
    LibStr = type("LibStr", (str,), {})
    class LibGeneric(typing.Generic[typing.TypeVar("T")]):
        pass

    stated = (LibTuple, LibSet, LibList, LibDict, LibDeque, LibStr, LibGeneric)
    # the library has no such classes but ``Declaration``: these are stated library classes for this test
    # only (the verified-class tables and the scan's class table are left as they were)
    original = trust.is_library_class
    monkeypatch.setattr(trust, "is_library_class", lambda cls: any(cls is s for s in stated) or original(cls))
    monkeypatch.setattr(trust, "_NATIVE_CONTENTS", {})
    f = _f()
    assert trust.hash_keepable(f, (LibTuple((1, "a")), LibSet({2}), LibStr("s"), LibGeneric()))
    assert not trust.hash_keepable(f, (LibTuple((_CallerObject(),)),))
    assert not trust.hash_keepable(f, (LibSet({_CallerObject()}),))
    for mutable in (LibList([1]), LibDict(a=1), LibDeque([1]), LibList()):
        assert not trust.hash_keepable(f, (mutable,)), type(mutable)
    # the items AND the stored state of a library tuple are both read
    tagged = LibTuple((1,))
    tagged.extra = _CallerObject()
    assert not trust.hash_keepable(f, (tagged,))


def test_k1_tour2_wrong_fix_a_library_tuple_read_by_its_stored_state_alone_passes_a_caller_value(monkeypatch):
    from jacopy.core.registry import Declaration

    monkeypatch.setattr(trust, "_native_contents", lambda t: False)  # the tour-1 scan: no native storage read
    f = _f()
    assert trust.hash_keepable(f, (Declaration(_CallerObject(), "exact", None),))  # red: a caller value kept
    assert trust.hash_keepable(f, (Declaration([1], "exact", None),))


# ------------------------------------------------------------ short K1 K-1: any base but the plain few is refused
#
# The native-storage test is a closed allow list of non-library bases (``trust.plain_bases``), never the
# base's module name: a library class on a C type outside ``builtins`` / ``collections`` / ``array``
# (``functools.partial``) keeps its state where the scan does not look. Nor the heap-type flag: on CPython
# 3.12+ ``functools.partial``, ``collections.deque`` and ``array.array`` are heap types.


def _stated_library(monkeypatch, *stated):
    """``stated`` read as library classes for this test only (the scan's class table emptied)"""
    original = trust.is_library_class
    monkeypatch.setattr(trust, "is_library_class", lambda cls: any(cls is s for s in stated) or original(cls))
    monkeypatch.setattr(trust, "_NATIVE_CONTENTS", {})


def _partial_class():
    import functools

    return type("LibP", (functools.partial,), {})


def test_short_k1_a_library_class_on_a_c_type_outside_the_listed_modules_is_not_plain(monkeypatch):
    import abc
    import array
    import collections
    import decimal
    import enum
    import typing

    LibP = _partial_class()
    LibDeque = type("LibDeque", (collections.deque,), {})
    LibDecimal = type("LibDecimal", (decimal.Decimal,), {})
    LibABC = type("LibABC", (abc.ABC,), {})
    LibTuple = type("LibTuple", (tuple,), {})
    LibSet = type("LibSet", (frozenset,), {})
    LibStr = type("LibStr", (str,), {})
    LibBytes = type("LibBytes", (bytes,), {})
    LibInt = type("LibInt", (int,), {})
    LibFloat = type("LibFloat", (float,), {})
    LibComplex = type("LibComplex", (complex,), {})
    LibArray = type("LibArray", (array.array,), {})
    LibOrdered = type("LibOrdered", (collections.OrderedDict,), {})

    class LibGeneric(typing.Generic[typing.TypeVar("T")]):
        pass

    class LibEnum(enum.Enum):
        A = 1

    class LibProtocol(typing.Protocol):
        pass

    LibOnProtocol = type("LibOnProtocol", (LibProtocol,), {})
    _stated_library(monkeypatch, LibP, LibDeque, LibDecimal, LibABC, LibTuple, LibSet, LibStr, LibBytes, LibInt,
                    LibFloat, LibComplex, LibArray, LibOrdered, LibGeneric, LibEnum, LibProtocol, LibOnProtocol)
    refused = (LibP, LibDeque, LibDecimal, LibArray, LibOrdered)
    assert [trust._native_contents(c) for c in refused] == [None] * len(refused)
    f = _f()
    assert not trust.hash_keepable(f, (LibP(_CallerObject, 1),))
    assert not trust.hash_keepable(f, (LibP(_CallerObject),))
    for value in (LibDeque([1]), LibDecimal(1), LibArray("i", [1]), LibOrdered(a=1)):
        assert not trust.hash_keepable(f, (value,)), type(value)
    # the twins: the plain C bases and the stateless mixins answer as before
    assert [trust._native_contents(c) for c in (LibTuple, LibSet)] == [True, True]
    plain = (LibStr, LibBytes, LibInt, LibFloat, LibComplex, LibGeneric, LibEnum, LibABC, LibOnProtocol)
    assert [trust._native_contents(c) for c in plain] == [False] * len(plain)
    assert trust.hash_keepable(f, (LibTuple((1, "a")), LibSet({2}), LibStr("s"), LibBytes(b"b"), LibInt(3),
                                   LibFloat(0.5), LibComplex(1j), LibGeneric(), LibABC(), LibOnProtocol()))
    assert not trust.hash_keepable(f, (LibTuple((_CallerObject(),)),))


def test_short_k1_wrong_fix_the_heap_type_flag_keeps_a_caller_value_in_a_library_partial(monkeypatch):
    import functools

    def heap_flag_rule(t):  # a base refused only when it is a static C type (no Py_TPFLAGS_HEAPTYPE)
        answer = False
        for base in t.__mro__:
            if base is object or trust.is_library_class(base):
                continue
            if base in (tuple, frozenset):
                answer = True
            elif base in (str, bytes, int, float, complex):
                continue
            elif not base.__flags__ & (1 << 9):
                return None
        return answer

    if not functools.partial.__flags__ & (1 << 9):
        pytest.skip("functools.partial is a static type on this interpreter")  # an extension heap type on 3.12+
    LibP = _partial_class()
    _stated_library(monkeypatch, LibP)
    monkeypatch.setattr(trust, "_native_contents", heap_flag_rule)
    assert heap_flag_rule(LibP) is False
    assert trust.hash_keepable(_f(), (LibP(_CallerObject, 1),))  # red: a caller class kept inside the partial


def test_short_k1_wrong_fix_the_module_name_rule_keeps_a_caller_value_in_a_library_partial(monkeypatch):
    def module_name_rule(t):  # the tour-2 rule: a base is native storage only by its module's name
        answer = False
        for base in t.__mro__:
            if base is object or trust.is_library_class(base):
                continue
            if base in (tuple, frozenset):
                answer = True
            elif base in (str, bytes, int, float, complex):
                continue
            elif getattr(base, "__module__", None) in {"builtins", "collections", "_collections", "array"}:
                return None
        return answer

    LibP = _partial_class()
    _stated_library(monkeypatch, LibP)
    monkeypatch.setattr(trust, "_native_contents", module_name_rule)
    f = _f()
    assert module_name_rule(LibP) is False
    assert trust.hash_keepable(f, (LibP(_CallerObject, 1),))  # red: a caller class kept inside the partial


def _every_library_class():
    """every class the library's own judge (``trust.is_library_class``) calls its own, every module of
    the package imported first (as the round-4 ratchet enumerates them)"""
    import importlib
    import pkgutil

    import jacopy

    for m in pkgutil.walk_packages(jacopy.__path__, "jacopy."):
        try:
            importlib.import_module(m.name)
        except Exception:  # noqa: BLE001,S112 - an optional dependency missing: its classes are not loaded
            continue
    seen, stack = {}, [object]
    while stack:
        k = stack.pop()
        for s in (type.__subclasses__(k) if issubclass(k, type) else k.__subclasses__()):
            if id(s) not in seen:
                seen[id(s)] = s
                stack.append(s)
    return [c for c in seen.values() if trust.is_library_class(c)]


#: the non-library bases library classes are built on today besides ``trust.plain_bases()``, each refused
#: (not plain) on purpose; a new one is a new row here after review (exceptions and metaclasses are each
#: judged as one family)
_REFUSED_BASES = (dict, set, list)


def _reviewed_refused(base) -> bool:
    return any(base is r for r in _REFUSED_BASES) or issubclass(base, (BaseException, type))


def test_short_k1_ratchet_every_library_class_is_on_the_plain_bases_or_a_reviewed_refused_one():
    classes = _every_library_class()
    assert len(classes) > 100, len(classes)
    plain = trust.plain_bases()
    unreviewed, wrongly_plain = [], []
    for cls in classes:
        extra = [b for b in cls.__mro__
                 if not trust.is_library_class(b) and not any(b is p for p in plain)]
        new = [b for b in extra if not _reviewed_refused(b)]
        if new:
            unreviewed.append((cls, new))
        if extra and trust._native_contents(cls) is not None:
            wrongly_plain.append(cls)
    assert unreviewed == [], unreviewed
    assert wrongly_plain == [], wrongly_plain


def test_short_k1_ratchet_wrong_fix_a_library_class_on_a_new_base_turns_it_red(monkeypatch):
    LibP = _partial_class()
    _stated_library(monkeypatch, LibP)
    with pytest.raises(AssertionError, match="LibP"):
        test_short_k1_ratchet_every_library_class_is_on_the_plain_bases_or_a_reviewed_refused_one()


# ------------------------------------------------------------ K2 tour 2: a shared tuple DAG is scanned once per value


class _CountingPlainTypes:
    """:data:`trust._PLAIN_HASH_TYPES` counting its membership tests: one per value the scan pops"""

    def __init__(self, inner) -> None:
        self.inner = inner
        self.visits = 0

    def __contains__(self, item) -> bool:
        self.visits += 1
        return item in self.inner


def _shared_tuple_dag(levels, leaf):
    node = leaf
    for _ in range(levels):
        node = (node, node)  # 2 ** levels paths to the leaf, levels + 1 distinct values
    return node


def _shared_frozenset_dag(levels, leaf):
    node = leaf
    for k in range(levels):
        node = frozenset({(node, 0), (node, 1)})  # each level doubles the paths
    return node


@pytest.mark.parametrize("dag", [_shared_tuple_dag, _shared_frozenset_dag], ids=lambda d: d.__name__)
def test_k2_tour2_a_shared_dag_of_two_to_the_22_leaves_is_scanned_once_per_value(monkeypatch, dag):
    (f,) = _honest(_f())
    key = dag(22, _library_pv())
    counter = _CountingPlainTypes(trust._PLAIN_HASH_TYPES)
    monkeypatch.setattr(trust, "_PLAIN_HASH_TYPES", counter)
    assert trust.hash_keepable(f, key)
    plain_visits = counter.visits
    assert plain_visits <= 8 * 22 + 64, plain_visits  # linear in the levels; per path it is 2 ** 23
    counter.visits = 0
    assert not trust.hash_keepable(f, (key, dag(22, _CallerObject())))  # still judged
    assert counter.visits <= 2 * plain_visits + 64, counter.visits
    counter.visits = 0
    assert not trust.hash_keepable(f, (key, (key, (key, _CallerObject()))))  # a caller value past shared ones
    assert counter.visits <= plain_visits + 64, counter.visits
