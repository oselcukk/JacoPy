"""A bound index held inside a caller's node does not leave its binder (K-SAG F26-T).

A library rule is given a site that holds a caller's node (a caller's subclass of a concrete library class:
``class MySum(Sum)``) with a typed placeholder in the node's place
(:func:`jacopy.proof.operand_abstraction.abstract_site`). The placeholder shows the rule nothing of the node, so a
node that holds the variable a binder OF THE SITE binds would read as free of it: the sum's counting rule counts
it (``Σ_{s∈(1,2)} N(s) → 2·N(s)``), the linearity rule pulls it out (``Σ_s N(s)·T(s) → N(s)·Σ_s T(s)``) and
the Kronecker contraction substitutes nothing into it (``Σ_s δ^s_a·N(s) → N(s)``): the bound index leaves its
binder. Every engine that holds the sum rules closed these false statements (the metric-affine family and the
component engine).

The contract: the abstraction refuses a site in which a caller's node stands in the body of a binder of the
site and holds that binder's variable (or is of an opaque identity there: its content is not walked). The site
stays inert, as it was before the placeholder abstraction.

The other direction (the delta object round): a caller's node that stands BESIDE a binder of the site and holds,
free, the name that binder binds. A rule that moves the node into the binder (the evaluation push-in) would
capture the name; the abstraction refuses that site too (the last section).

Three tables, each row with the reason of its truth value:

* ``FALSE``: false statements. Never ``CLOSED``, on any engine, path or name set.
* ``TRUE``: true statements the placeholder abstraction closes. ``CLOSED`` on every engine, path and name set.
* ``INERT``: true statements that would need a rule to read the caller's node under its binder (a substitution
  into it, a sum counted beside it). The site is inert: ``RESIDUAL``, a known limit, never a wrong verdict.

The verdict of a row never depends on the index names (three name sets, one of them not in text order).
"""

from __future__ import annotations

import pytest

import jacopy.packages.poisson.tilde as _tilde
from jacopy.central.algebroid import algebroid
from jacopy.central.objects import Bundle, functions
from jacopy.central.objects.bundle import TangentBundle
from jacopy.central.objects.frame import CoframeField, Frame, FrameField, FrameIndex, KroneckerDelta, frame
from jacopy.central.objects.frame import kronecker_delta as kd
from jacopy.central.objects.vector_field import vector_fields
from jacopy.core.expr import Integer, Neg, Power, Product, Sum
from jacopy.core.indexed_sum import IndexedSum
from jacopy.core.pairing import Pairing
from jacopy.core.registry import PropertyRegistry
from jacopy.core.wedge import Wedge
from jacopy.proof import operand_abstraction as OA
from jacopy.proof.result import prove


class MySum(Sum):
    pass


class MyProd(Product):
    pass


class MyNeg(Neg):
    pass


class MyPower(Power):
    pass


class MyPairing(Pairing):
    pass


class MyWedge(Wedge):
    pass


class MyDelta(KroneckerDelta):
    pass


class MyCoframeField(CoframeField):
    pass


class MyFrameField(FrameField):
    pass


class MyIndexedSum(IndexedSum):
    pass


class OpaqueSum(Sum):
    """A caller's node of an OPAQUE identity (its own ``_key``): identified by the object alone, its content
    is not walked."""

    def _key(self):
        return super()._key()


_REG = PropertyRegistry()
(_F, _H) = functions("f h", registry=_REG)
_TM3 = TangentBundle(dim=3)
_ALG = algebroid("E", Bundle("E", dim=3))
_TM_FRAME = frame("e", bundle=_TM3)
_E_FRAME = Frame("c", bundle=_ALG.bundle)
(_X,) = vector_fields("X")
(_U,) = _ALG.sections("u")


def _metric_affine():
    from jacopy.packages.metric_affine import metric_affine_engine

    return metric_affine_engine(registry=_REG)


def _modified():
    from jacopy.packages.metric_affine.modified import _engine

    return _engine(_ALG, _E_FRAME, _REG)


def _e_cartan():
    from jacopy.packages.metric_affine.e_cartan import e_cartan_engine, e_cartan_first_sides
    from jacopy.packages.metric_affine.e_connection import e_connection

    nabla = e_connection(_ALG)
    _, _, derived = e_cartan_first_sides(_ALG, nabla, _E_FRAME, "a", "b", "d")
    return e_cartan_engine(_ALG, derived, nabla, _E_FRAME, registry=_REG)


def _admissible():
    from jacopy.central.tangent.definitions import FrameDualityDefinition
    from jacopy.packages.metric_affine.admissible import CourantLocalityDefinition

    eng = _modified()
    eng.register(CourantLocalityDefinition(_ALG))
    eng.register(FrameDualityDefinition())
    return eng


def _component():
    """THE engine ``ComponentInput.evaluate`` layers, taken from ``evaluate`` itself (its rule order is part of
    what is tested): ``evaluate`` hands the engine to ``normalized_by``, which is caught here."""
    from jacopy.packages.metric_affine.component_workflow import ComponentInput

    box = {}
    orig = _tilde.normalized_by

    def catch(eng, expr, registry):
        box["eng"] = eng
        return expr

    _tilde.normalized_by = catch
    try:
        ComponentInput(_TM_FRAME).evaluate(Integer(0), registry=_REG)
    finally:
        _tilde.normalized_by = orig
    return box["eng"]


#: every engine that holds the sum rules: (builder, its frame of declared rank 3, the vector of the body term)
ENGINES = {
    "metric_affine": (_metric_affine, _TM_FRAME, _X),
    "modified": (_modified, _E_FRAME, _U),
    "e_cartan": (_e_cartan, _E_FRAME, _U),
    "admissible": (_admissible, _E_FRAME, _U),
    "component": (_component, _TM_FRAME, _X),
}
#: (the bound name, a free name, a second bound name); the third set is not in text order
NAMES = (("s", "a", "t"), ("kedi", "kopek", "at"), ("z", "y", "x"))
PATHS = ("expand", "search")
_TWO, _FOUR = Integer(2), Integer(4)
_R12 = (1, 2)


def _sm(label, range_, body):
    return IndexedSum(FrameIndex(label), range_, body)


def _tables(fr, V, names):
    """``(FALSE, TRUE, INERT)`` for the frame ``fr``, the vector ``V`` and one name set: ``{row: (lhs, rhs)}``."""
    s, a, t = names
    f, h = _F, _H
    co = fr.dual().field

    def T(i):  # the library term that carries the index: <e^i, V>
        return Pairing(co(i), V)

    def N(i):  # the caller's node, it holds the index i
        return MySum(T(i), f)

    def M(i):
        return MyProd(T(i), f)

    def my_co(i):  # a caller's coframe field (an atom that carries the index label)
        lib = co(i)
        return MyCoframeField(lib.base_name, i, bundle=lib.bundle, index_base=lib.index_base)

    def my_e(i):  # a caller's frame field (a vector atom that carries the index label)
        lib = fr.field(i)
        return MyFrameField(lib.base_name, i, bundle=lib.bundle, index_base=lib.index_base)

    def deep(i):  # the index three levels below the caller's node
        return MySum(Product(h, Sum(f, Neg(Power(T(i), _TWO)))), f)

    def nested(i):  # a caller's node inside a caller's node
        return MySum(MyProd(T(i), f), h)

    def label_only(i):  # the index only in a delta's label, below the caller's node
        return MySum(Product(kd(i, 1), f), h)

    def my_binder(i):  # a caller's binder: it binds t, the index i is free in it
        return MyIndexedSum(FrameIndex(t), _R12, Product(T(i), T(t)))

    opaque = OpaqueSum(T(s), f)  # one object: both sides of its row hold it
    shared = Product(N(s), h)  # one object, inside the binder and outside it
    atom_dummy = MySum(h, f)  # under a binder whose dummy is the atom h

    false = {
        # --- the six forms of the finding
        # the left side is N(1) + N(2); the right side holds the bound index, free
        "count: Σ_{s∈(1,2)} N(s) = 2·N(s)": (_sm(s, _R12, N(s)), Product(_TWO, N(s))),
        "count: Σ_{s∈(1,2)} M(s) = 2·M(s) (MyProd)": (_sm(s, _R12, M(s)), Product(_TWO, M(s))),
        # a factor that depends on the bound index does not leave the sum
        "factor out, left: Σ_{s∈e} N(s)·T(s) = N(s)·Σ_{s∈e} T(s)":
            (_sm(s, fr, Product(N(s), T(s))), Product(N(s), _sm(s, fr, T(s)))),
        "factor out, right: Σ_{s∈e} T(s)·N(s) = (Σ_{s∈e} T(s))·N(s)":
            (_sm(s, fr, Product(T(s), N(s))), Product(_sm(s, fr, T(s)), N(s))),
        # the contraction gives N(a) (resp. N(2)): the substitution reaches the node
        "contraction: Σ_{s∈e} δ^s_a·N(s) = N(s)": (_sm(s, fr, Product(kd(s, a), N(s))), N(s)),
        "contraction: Σ_{s∈(1,2)} δ^s_2·N(s) = N(s)": (_sm(s, _R12, Product(kd(s, 2), N(s))), N(s)),
        # --- other classes of the caller's node (each holds s: the left side sums over it, the right side
        # leaves it free)
        "MyNeg count": (_sm(s, _R12, MyNeg(T(s))), Product(_TWO, MyNeg(T(s)))),
        "MyNeg factor out": (_sm(s, fr, Product(MyNeg(T(s)), T(s))), Product(MyNeg(T(s)), _sm(s, fr, T(s)))),
        "MyPower count": (_sm(s, _R12, MyPower(T(s), _TWO)), Product(_TWO, MyPower(T(s), _TWO))),
        "MyPower contraction": (_sm(s, fr, Product(kd(s, a), MyPower(T(s), _TWO))), MyPower(T(s), _TWO)),
        "MyPairing count": (_sm(s, _R12, MyPairing(co(s), V)), Product(_TWO, MyPairing(co(s), V))),
        "MyPairing contraction": (_sm(s, fr, Product(kd(s, a), MyPairing(co(s), V))), MyPairing(co(s), V)),
        "MyDelta count": (_sm(s, _R12, MyDelta(s, 2)), Product(_TWO, MyDelta(s, 2))),
        "MyDelta factor out": (_sm(s, fr, Product(MyDelta(s, a), T(s))), Product(MyDelta(s, a), _sm(s, fr, T(s)))),
        "MyCoframeField count (atom, below a library pairing)":
            (_sm(s, _R12, Pairing(my_co(s), V)), Product(_TWO, Pairing(my_co(s), V))),
        "MyCoframeField factor out":
            (_sm(s, fr, Product(Pairing(my_co(s), V), T(s))), Product(Pairing(my_co(s), V), _sm(s, fr, T(s)))),
        "MyFrameField count (a vector)": (_sm(s, _R12, my_e(s)), Product(_TWO, my_e(s))),
        "MyFrameField factor out": (_sm(s, fr, Product(T(s), my_e(s))), Product(_sm(s, fr, T(s)), my_e(s))),
        "MyWedge count (a 2-form)": (_sm(s, _R12, MyWedge(co(s), co(1))), Product(_TWO, MyWedge(co(s), co(1)))),
        # the caller's binder binds t; s is free in it and bound by the library sum around it
        "MyIndexedSum count": (_sm(s, _R12, my_binder(s)), Product(_TWO, my_binder(s))),
        # an opaque identity: the library does not walk the node, so it cannot say the node is free of s
        "OpaqueSum count": (_sm(s, _R12, opaque), Product(_TWO, opaque)),
        "OpaqueSum factor out": (_sm(s, fr, Product(opaque, T(s))), Product(opaque, _sm(s, fr, T(s)))),
        # --- two nested binders
        # s is bound by the outer sum on the left: the left side is 2·(N(1) + N(2))
        "nested, outer index: Σ_s Σ_t N(s) = 4·N(s)": (_sm(s, _R12, _sm(t, _R12, N(s))), Product(_FOUR, N(s))),
        "nested, outer index: Σ_s Σ_t N(s) = 2·Σ_t N(s)":
            (_sm(s, _R12, _sm(t, _R12, N(s))), Product(_TWO, _sm(t, _R12, N(s)))),
        # t is bound by the inner sum on the left
        "nested, inner index: Σ_s Σ_t N(t) = 4·N(t)": (_sm(s, _R12, _sm(t, _R12, N(t))), Product(_FOUR, N(t))),
        "nested, both: Σ_s Σ_t N(s,t) = 4·N(s,t)":
            (_sm(s, _R12, _sm(t, _R12, MySum(T(s), T(t)))), Product(_FOUR, MySum(T(s), T(t)))),
        "nested, inner contraction: Σ_s Σ_t δ^t_a·N(t)·T(s) = N(t)·Σ_s T(s)":
            (_sm(s, fr, _sm(t, fr, Product(kd(t, a), N(t), T(s)))), Product(N(t), _sm(s, fr, T(s)))),
        "nested, inner sum a factor: Σ_s T(s)·Σ_t N(s) = 2·N(s)·Σ_s T(s)":
            (_sm(s, fr, Product(T(s), _sm(t, _R12, N(s)))), Product(_TWO, N(s), _sm(s, fr, T(s)))),
        # the inner sum binds s again: the left side is 2·(N(1) + N(2))
        "nested, one name twice: Σ_s Σ_s N(s) = 4·N(s)": (_sm(s, _R12, _sm(s, _R12, N(s))), Product(_FOUR, N(s))),
        # --- the bound index deep below the caller's node, and the caller's node deep in the body
        "deep index, count": (_sm(s, _R12, deep(s)), Product(_TWO, deep(s))),
        "deep index, factor out": (_sm(s, fr, Product(deep(s), T(s))), Product(deep(s), _sm(s, fr, T(s)))),
        "deep index, contraction": (_sm(s, fr, Product(kd(s, a), deep(s))), deep(s)),
        "caller's node inside a caller's node, count": (_sm(s, _R12, nested(s)), Product(_TWO, nested(s))),
        # δ^1_1·f + h and δ^2_1·f + h on the left
        "index in a delta's label only, count": (_sm(s, _R12, label_only(s)), Product(_TWO, label_only(s))),
        "caller's node deep in the body, count":
            (_sm(s, _R12, Product(h, Sum(f, Neg(N(s))))), Product(_TWO, h, Sum(f, Neg(N(s))))),
        "caller's node deep in the body, factor out":
            (_sm(s, fr, Product(h, Sum(f, N(s)), T(s))), Product(h, Sum(f, N(s)), _sm(s, fr, T(s)))),
        # two caller nodes, one of them free of s: only 2·N(1) is right
        "two caller nodes, one holds the index: Σ_s (N(1) + N(s)) = 2·N(1) + 2·N(s)":
            (_sm(s, _R12, Sum(N(1), N(s))), Sum(Product(_TWO, N(1)), Product(_TWO, N(s)))),
        "two caller nodes, both hold the index: Σ_s N(s)·M(s) = 2·N(s)·M(s)":
            (_sm(s, _R12, Product(N(s), M(s))), Product(_TWO, N(s), M(s))),
        # one object B = N(s)·h under the binder and beside it (in both orders of the walk): the sum is
        # N(1)·h + N(2)·h, not 2·B
        "shared object, outside first: B + Σ_s B = 3·B":
            (Sum(shared, _sm(s, _R12, shared)), Product(Integer(3), shared)),
        "shared object, inside first: Σ_s B + B = 3·B":
            (Sum(_sm(s, _R12, shared), shared), Product(Integer(3), shared)),
        # a binder whose dummy is an atom: the caller's node holds that atom
        "atom dummy: Σ_{h∈(1,2)} MySum(h, f) = 2·MySum(h, f)":
            (IndexedSum(h, _R12, atom_dummy), Product(_TWO, atom_dummy)),
    }
    own_binder = MySum(_sm(s, fr, T(s)), f)  # the node's own sum binds s: the node is free of s
    true = {
        # every term of the body cancels, for every value of s
        "cancel: Σ_{s∈(1,2)} (N(s) − N(s)) = 0": (_sm(s, _R12, Sum(N(s), Neg(N(s)))), Integer(0)),
        # the node holds the position 1, not the bound name: two equal terms
        "count: Σ_{s∈(1,2)} N(1) = 2·N(1)": (_sm(s, _R12, N(1)), Product(_TWO, N(1))),
        "count: Σ_{s∈(1,2)} M(2) = 2·M(2) (MyProd)": (_sm(s, _R12, M(2)), Product(_TWO, M(2))),
        # the node holds the free name a, the sum binds s
        "count: Σ_{s∈(1,2)} N(a) = 2·N(a) (a free name)": (_sm(s, _R12, N(a)), Product(_TWO, N(a))),
        # the twin of the first false row: the sum binds t, the s of the node is free on both sides
        "count: Σ_{t∈(1,2)} N(s) = 2·N(s) (another name bound)": (_sm(t, _R12, N(s)), Product(_TWO, N(s))),
        # a factor free of the bound index leaves the sum
        "factor out, left: Σ_{s∈e} N(1)·T(s) = N(1)·Σ_{s∈e} T(s)":
            (_sm(s, fr, Product(N(1), T(s))), Product(N(1), _sm(s, fr, T(s)))),
        "factor out, right: Σ_{s∈e} T(s)·N(a) = (Σ_{s∈e} T(s))·N(a)":
            (_sm(s, fr, Product(T(s), N(a))), Product(_sm(s, fr, T(s)), N(a))),
        "factor out: Σ_{t∈e} N(s)·T(t) = N(s)·Σ_{t∈e} T(t) (another name bound)":
            (_sm(t, fr, Product(N(s), T(t))), Product(N(s), _sm(t, fr, T(t)))),
        # the contraction substitutes into T only: the node is free of s
        "contraction: Σ_{s∈(1,2)} δ^s_2·N(1) = N(1)": (_sm(s, _R12, Product(kd(s, 2), N(1))), N(1)),
        "contraction: Σ_{s∈(1,2)} δ^s_2·N(1)·T(s) = N(1)·T(2)":
            (_sm(s, _R12, Product(kd(s, 2), N(1), T(s))), Product(N(1), T(2))),
        # the s of the node is bound inside the node: the node is one term, counted twice
        "count: the node's own sum binds s": (_sm(s, _R12, own_binder), Product(_TWO, own_binder)),
        # linearity splits the body, the node's part is counted
        "split: Σ_{s∈(1,2)} (N(1) + T(s)) = 2·N(1) + Σ_{s∈(1,2)} T(s)":
            (_sm(s, _R12, Sum(N(1), T(s))), Sum(Product(_TWO, N(1)), _sm(s, _R12, T(s)))),
        # other classes, each free of the bound index
        "MyNeg count, free of s": (_sm(s, _R12, MyNeg(T(1))), Product(_TWO, MyNeg(T(1)))),
        "MyPower count, free of s": (_sm(s, _R12, MyPower(T(1), _TWO)), Product(_TWO, MyPower(T(1), _TWO))),
        "MyPairing count, free of s": (_sm(s, _R12, MyPairing(co(1), V)), Product(_TWO, MyPairing(co(1), V))),
        "MyDelta count, free of s": (_sm(s, _R12, MyDelta(a, 2)), Product(_TWO, MyDelta(a, 2))),
        "MyCoframeField count, free of s":
            (_sm(s, _R12, Pairing(my_co(1), V)), Product(_TWO, Pairing(my_co(1), V))),
        "MyFrameField count, free of s": (_sm(s, _R12, my_e(1)), Product(_TWO, my_e(1))),
        "deep index, free of s": (_sm(s, _R12, deep(1)), Product(_TWO, deep(1))),
        # two nested binders
        "nested: Σ_s Σ_t N(1) = 4·N(1)": (_sm(s, _R12, _sm(t, _R12, N(1))), Product(_FOUR, N(1))),
        "nested cancel: Σ_s Σ_t (N(t) − N(t)) = 0":
            (_sm(s, _R12, _sm(t, _R12, Sum(N(t), Neg(N(t))))), Integer(0)),
        # no binder at all: s is free everywhere, the node is abstracted as before
        "no binder: N(s) + N(s) = 2·N(s)": (Sum(N(s), N(s)), Product(_TWO, N(s))),
    }
    opaque_free = OpaqueSum(T(1), f)
    inert = {
        # true, but the substitution of the contraction would have to enter the caller's node
        "contraction into the node: Σ_{s∈e} δ^s_a·N(s) = N(a)": (_sm(s, fr, Product(kd(s, a), N(s))), N(a)),
        "contraction into the node: Σ_{s∈(1,2)} δ^s_2·N(s) = N(2)": (_sm(s, _R12, Product(kd(s, 2), N(s))), N(2)),
        # true, but the outer sum's site holds the inner binder with the node that holds its variable
        "nested, inner sum counted: Σ_s Σ_t N(t) = 2·Σ_t N(t)":
            (_sm(s, _R12, _sm(t, _R12, N(t))), Product(_TWO, _sm(t, _R12, N(t)))),
        "nested, one name twice: Σ_s Σ_s N(s) = 2·Σ_s N(s)":
            (_sm(s, _R12, _sm(s, _R12, N(s))), Product(_TWO, _sm(s, _R12, N(s)))),
        # the library cannot say an opaque node is free of s (it holds the position 1, unseen)
        "OpaqueSum count, free of s": (_sm(s, _R12, opaque_free), Product(_TWO, opaque_free)),
    }
    return false, true, inert


def _rows(index):
    return tuple(_tables(_TM_FRAME, _X, NAMES[0])[index])


FALSE_ROWS, TRUE_ROWS, INERT_ROWS = _rows(0), _rows(1), _rows(2)
#: the six false forms and the two true rows of the finding (the first rows of the two tables)
FINDING_FALSE, FINDING_TRUE = FALSE_ROWS[:6], TRUE_ROWS[:2]


def verdicts(engine, table, row):
    """``{(name set, path): status}`` of ``row`` on ``engine`` (a fresh engine for every proof)."""
    build, fr, V = ENGINES[engine]
    out = {}
    for names in NAMES:
        lhs, rhs = _tables(fr, V, names)[table][row]
        for path in PATHS:
            out[(names[0], path)] = prove(lhs, rhs, engine=build(), registry=_REG, method=path,
                                          max_steps=2000).status
    return out


def test_the_tables_are_large_enough():
    assert len(FALSE_ROWS) >= 36 and len(TRUE_ROWS) >= 17
    assert all(r.startswith(("count", "factor out", "contraction")) for r in FINDING_FALSE)
    assert FINDING_TRUE == ("cancel: Σ_{s∈(1,2)} (N(s) − N(s)) = 0", "count: Σ_{s∈(1,2)} N(1) = 2·N(1)")


@pytest.mark.parametrize("row", FALSE_ROWS)
@pytest.mark.parametrize("engine", ENGINES)
def test_a_false_statement_is_never_closed(engine, row):
    got = verdicts(engine, 0, row)
    assert [k for k, st in got.items() if st == "CLOSED"] == [], got
    for path in PATHS:  # one verdict for every name set
        assert len({st for (_, p), st in got.items() if p == path}) == 1, got


@pytest.mark.parametrize("row", TRUE_ROWS)
@pytest.mark.parametrize("engine", ENGINES)
def test_a_true_statement_stays_closed(engine, row):
    got = verdicts(engine, 1, row)
    assert set(got.values()) == {"CLOSED"}, got


@pytest.mark.parametrize("row", INERT_ROWS)
@pytest.mark.parametrize("engine", ENGINES)
def test_a_known_limit_is_inert(engine, row):
    got = verdicts(engine, 2, row)
    assert set(got.values()) == {"RESIDUAL"}, got


# --------------------------------------------------------------------- #
# The abstraction itself                                                #
# --------------------------------------------------------------------- #


def _site(row, table=0):
    return _tables(_TM_FRAME, _X, NAMES[0])[table][row][0]


@pytest.mark.parametrize("row", FALSE_ROWS)
def test_the_site_of_a_false_row_is_not_abstracted(row):
    """The left side of every false row is a site the gate refuses: no placeholder tree is made (for a sum
    that holds the binder as a term: of the sum and of the binder)."""
    site = _site(row)
    sites = [site] + ([] if isinstance(site, IndexedSum) else [k for k in site.children if isinstance(k, IndexedSum)])
    assert any(isinstance(x, IndexedSum) for x in sites)
    for x in sites:
        assert OA.abstract_site(x, _REG) is None


def test_a_node_free_of_the_bound_index_is_abstracted():
    """The refusal reads the binder's variable, not the presence of a binder: a caller's node free of it is a
    placeholder as before, under one binder and under two."""
    for row in ("count: Σ_{s∈(1,2)} N(1) = 2·N(1)", "count: Σ_{t∈(1,2)} N(s) = 2·N(s) (another name bound)",
                "count: the node's own sum binds s", "nested: Σ_s Σ_t N(1) = 4·N(1)"):
        made = OA.abstract_site(_site(row, 1), _REG)
        assert made is not None and len(made.table) == 1, row


def test_the_refusal_does_not_depend_on_the_order_of_the_walk():
    """One object under the binder and beside it: refused whichever is met first."""
    s = NAMES[0][0]
    node = MySum(Pairing(_TM_FRAME.dual().field(s), _X), _F)
    body = Product(node, _H)
    under = _sm(s, _R12, body)
    for site in (Sum(body, under), Sum(under, body), Product(body, under), Product(under, body)):
        assert OA.abstract_site(site, _REG) is None
    # beside the binder only (the binder's body holds no caller's node), the node holds the name the binder
    # binds: refused too (a rule that moved the node into the binder would capture the name; below)
    beside = _sm(s, _R12, Pairing(_TM_FRAME.dual().field(s), _X))
    for site in (Sum(body, beside), Sum(beside, body), Product(body, beside)):
        assert OA.abstract_site(site, _REG) is None
    # beside a binder of ANOTHER name: abstracted
    other = _sm(NAMES[0][2], _R12, Pairing(_TM_FRAME.dual().field(NAMES[0][2]), _X))
    for site in (Sum(body, other), Sum(other, body)):
        assert OA.abstract_site(site, _REG) is not None


# --------------------------------------------------------------------- #
# The other direction: a free name captured by a binder                 #
# --------------------------------------------------------------------- #
#
# A rule that moves a caller's node INTO a binder of the site (the evaluation push-in, held by every engine since
# the delta object round) read the placeholder as free of the bound name and did not rename the binder apart, as
# it does for the library's own e_s: ⟨Σ_s T(s)·e^s, E_s⟩ = Σ_s ⟨T(s)·e^s, E_s⟩ closed, the free s of E_s bound on
# the right. The abstraction refuses a site that holds a binder and, anywhere, a caller's node that holds the
# variable that binder binds (or is of an opaque identity): the site stays inert.


def _capture_engines():
    import _delta_tables as D

    return D


def _captured(engine, path, cls, form, names=NAMES):
    """The verdicts of ``⟨Σ_s T(s)·e^s, E_s⟩ = Σ_s ⟨T(s)·e^s, E_s⟩`` (``form`` ``"pairing"``) or of the same
    statement as an evaluation (``"evaluation"``) for ``E_s`` a frame field of class ``cls``, one per name
    set, on one of the sixteen engines of ``tests/_delta_tables.py``. The statement is false: the ``s`` of
    ``E_s`` is free on the left and bound on the right."""
    from jacopy.core.multi_eval import MultiEval

    D = _capture_engines()
    fr, _frx, V = D.context(engine)
    out = []
    for s, _, _ in names:
        lib = fr.field(s)
        arg = cls(lib.base_name, s, bundle=lib.bundle, index_base=lib.index_base)
        term = Product(Pairing(fr.dual().field(s), V), fr.dual().field(s))
        if form == "pairing":
            lhs, rhs = Pairing(_sm(s, fr, term), arg), _sm(s, fr, Pairing(term, arg))
        else:
            lhs, rhs = MultiEval(_sm(s, fr, term), arg), _sm(s, fr, MultiEval(term, arg))
        out.append(prove(lhs, rhs, engine=D.ENGINES[engine](), registry=D.REG, method=path, max_steps=2000).status)
    return out


_SIXTEEN = ("tangent", "metric_affine", "default", "none", "algebroid", "e_connection", "modified", "e_cartan",
            "admissible", "drinfeld_double", "drinfeld_abstract_double", "courant", "poisson", "assembled",
            "component", "exact_locality")


def test_the_capture_rows_are_asked_of_every_engine():
    assert set(_SIXTEEN) == set(_capture_engines().ENGINES)


@pytest.mark.parametrize("engine", _SIXTEEN)
def test_a_free_name_of_a_library_node_is_not_captured(engine):
    """The library's own ``e_s``: the push-in renames the binder apart, the false statement stays open. (The
    search walks the renamed sums for seconds a cell: it is asked of one form and one name set, and not of
    the component engine, which unrolls them and runs out of its budget after minutes.)"""
    for form in ("pairing", "evaluation"):
        assert "CLOSED" not in _captured(engine, "expand", FrameField, form), (engine, form)
    if engine != "component":
        assert "CLOSED" not in _captured(engine, "search", FrameField, "pairing", NAMES[1:2]), engine


@pytest.mark.parametrize("engine", _SIXTEEN)
def test_a_free_name_of_a_caller_node_is_not_captured(engine):
    """The same statement with a caller's frame field: the site is inert."""
    for path in PATHS:
        for form in ("pairing", "evaluation"):
            assert _captured(engine, path, MyFrameField, form) == ["RESIDUAL"] * len(NAMES), (engine, path, form)
