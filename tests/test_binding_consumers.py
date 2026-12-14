"""J-007 / K1-16 / J-008 consumers of the phase-1 contracts.

* IndexedSum is a thin client of :mod:`jacopy.core.binding`: nameless
  key, capture-avoiding substitution, refused capturing rename.
* Rules move Σ through ``binding.push_into_binder`` (never capture) and
  read binding from ``binding`` (a Symbol dummy binds no index label).
* Parametric operators: the display name is not identity and survives
  every rebuild; Hodge star metric and musical operands are edges.
* ``MultivectorInterior`` is a value (no registry inside), its degree
  is identity data kept by every rebuild.
"""

from __future__ import annotations

import copy
import pickle
import random

import pytest

from jacopy.algebra.derivation import Act
from jacopy.algebra.lie_bracket_vf import LieBracketVF
from jacopy.central.calculus.indexed_rules import (
    IndexedSumEvalPushInDefinition,
    KroneckerContractionDefinition,
)
from jacopy.central.objects import (
    FrameIndex,
    PVector,
    forms,
    frame,
    frame_sum,
    functions,
    vector_fields,
)
from jacopy.central.objects.frame import kronecker_delta
from jacopy.central.objects.interior import Interior
from jacopy.central.objects.metric import Metric
from jacopy.central.objects.multivector_interior import (
    MultivectorInterior,
    MultivectorInteriorLinearityDefinition,
)
from jacopy.central.objects.musical import Flat, Sharp
from jacopy.central.objects.tilde_interior import TildeInterior
from jacopy.core import free_vars, fresh_var, occurs_free
from jacopy.core.binding import BoundVar
from jacopy.core.expr import Integer, Neg, Product, Sum, Symbol
from jacopy.core.fields import check_node
from jacopy.core.hodge import HodgeStar
from jacopy.core.indexed_sum import IndexedSum
from jacopy.core.pairing import Pairing
from jacopy.core.registry import PropertyRegistry
from jacopy.core.traverse import contains, iter_nodes
from jacopy.core.wedge import Wedge
from jacopy.errors import BinderCaptureError

FR = frame("e")


# --------------------------------------------------------------------- #
# IndexedSum on the binding service                                       #
# --------------------------------------------------------------------- #


def test_substitution_never_captures():
    i, j = Symbol("i"), Symbol("j")
    s = IndexedSum(i, (0, 1), i * j)
    out = s.substitute_atom(j, i)  # main: Σ_i (i * i)
    assert isinstance(out, IndexedSum) and out.dummy != i
    assert out.body == out.dummy * i
    t, u = FrameIndex("t"), FrameIndex("u")
    fs = frame_sum(FR, "s", FR.dual().field("s") * FR.field("t"))
    out = fs.substitute_atom(t, FrameIndex("s"))  # main: Σ_s e^s e_s
    assert isinstance(out, IndexedSum) and out.dummy.name != "s"
    assert BoundVar("index", "s") in free_vars(out)
    assert fs.substitute_atom(u, t) is fs  # nothing free to replace


def test_capturing_rename_is_refused():
    i, j = Symbol("i"), Symbol("j")
    with pytest.raises(BinderCaptureError):
        IndexedSum(i, (0, 1), i * j).with_dummy(j)  # main: Σ_j (j * j)
    fs = frame_sum(FR, "s", FR.dual().field("s") * FR.field("t"))
    with pytest.raises(BinderCaptureError):
        fs.with_dummy(FrameIndex("t"))
    with pytest.raises(BinderCaptureError):
        fs.with_dummy(Symbol("s"))  # another sort
    assert fs.with_dummy(FrameIndex("v")) == fs  # α-equivalent


def test_sentinel_spelled_atoms_do_not_alias():
    i = Symbol("i")
    for name in ("$bound_0", "$_probe_", "s1", "§0§"):
        assert IndexedSum(i, (0, 1), i * i) != IndexedSum(i, (0, 1), i * Symbol(name))


def test_alpha_invariance_under_random_bound_renaming():
    rng = random.Random(7)
    labels = ["s", "t", "u", "v", "w"]
    for _ in range(40):
        a, b, free = rng.sample(labels, 3)
        body = FR.dual().field(a) * FR.field(free) * kronecker_delta(a, "c")
        one = frame_sum(FR, a, body)
        two = one.with_dummy(FrameIndex(b))
        assert one == two and hash(one) == hash(two)
        other = frame_sum(FR, a, FR.dual().field(a) * FR.field(b) * kronecker_delta(a, "c"))
        assert (one == other) == (free == b)


def test_unhashable_range_is_refused():
    with pytest.raises(TypeError):
        IndexedSum(Symbol("i"), [0, 1], Symbol("i"))


def test_pickle_and_copy_keep_equality():
    s = frame_sum(FR, "s", FR.dual().field("s") * FR.field("t"))
    for back in (pickle.loads(pickle.dumps(s)), copy.copy(s), copy.deepcopy(s)):
        assert back == s and hash(back) == hash(s)


# --------------------------------------------------------------------- #
# rules                                                                  #
# --------------------------------------------------------------------- #


def test_eval_push_in_renames_instead_of_capturing():
    (X,) = vector_fields("X")
    body = FR.dual().field("s")
    # a TYPED argument holding the free s (K-SAG F25-3: the rule types its site, R-7 — the old
    # e_s·e_t, a composition of two vector fields, is no vector to pair with)
    for arg in (FR.field("s"), Product(Pairing(FR.dual().field("t"), FR.field("s")), FR.field("t"))):
        node = Pairing(frame_sum(FR, "s", body), arg)
        rule = IndexedSumEvalPushInDefinition()
        assert rule.matches(node)
        out = rule.rewrite(node)
        assert isinstance(out, IndexedSum) and out.dummy.name != "s"
        assert out.body == Pairing(FR.dual().field(out.dummy.name), arg)


def test_kronecker_contraction_needs_an_index_binder():
    rule = KroneckerContractionDefinition()
    by_label = frame_sum(FR, "s", kronecker_delta("s", "c") * FR.field("s"))
    assert rule.matches(by_label) and rule.rewrite(by_label) == FR.field("c")
    by_symbol = IndexedSum(Symbol("s"), FR, kronecker_delta("s", "c") * FR.field("s"))
    assert not rule.matches(by_symbol)  # a Symbol dummy binds no label (main: contracted)
    assert occurs_free(FrameIndex("s"), by_symbol)


def test_simultaneous_index_renaming_swaps():
    from jacopy.research.antisymmetrize import rename_indices

    e = kronecker_delta("a", "b") * FR.field("a")
    out = rename_indices(e, {"a": "b", "b": "a"})
    assert out == kronecker_delta("b", "a") * FR.field("b")


def test_fresh_var_is_fresh_and_deterministic():
    body = FR.field("s") * FR.field("t")
    v1 = fresh_var(FrameIndex("s"), avoid=(body,))
    v2 = fresh_var(FrameIndex("s"), avoid=(body,))
    assert v1 == v2 and v1.name not in ("s", "t")


# --------------------------------------------------------------------- #
# field contract: names, payload edges                                   #
# --------------------------------------------------------------------- #


def _named_variants():
    X, Y, W = vector_fields("X Y W")
    (a,) = forms("α", degree=1)
    g = Metric("g")
    P = PVector("P", degree=2)
    return [
        (Interior(X, name="i"), X, W),
        (LieBracketVF(X, Y, name="B"), X, W),
        (Flat(g, name="lower"), g, Metric("h")),
        (Sharp(P, name="raise"), P, PVector("Q", degree=2)),
        (TildeInterior(a, name="ti"), a, forms("β", degree=1)[0]),
        (MultivectorInterior(Wedge(X, Y), name="mi"), X, W),
    ]


def _unnamed_variants():
    """``_named_variants`` without their custom names (same parameters)."""
    X, Y, W = vector_fields("X Y W")
    (a,) = forms("α", degree=1)
    g = Metric("g")
    P = PVector("P", degree=2)
    return [
        Interior(X),
        LieBracketVF(X, Y),
        Flat(g),
        Sharp(P),
        TildeInterior(a),
        MultivectorInterior(Wedge(X, Y)),
    ]


@pytest.mark.parametrize("idx", range(6))
def test_a_custom_name_labels_its_own_node_only(idx):
    """A custom name is presentation (never identity) and labels the node
    it was given to: a rebuild with the same slots keeps it; a substitution
    builds another node, which shows the default display spelled from its
    new operand (F25-4 O, K4X-D2 K-3: a printed chain never reads
    ``X -> f·X``)."""
    node, old, new = _named_variants()[idx]
    bare = _unnamed_variants()[idx]
    assert node == bare and hash(node) == hash(bare) and repr(node) != repr(bare)  # names are not identity
    plain = node.with_slots(*node.rewritable_slots)
    assert plain == node and repr(plain) == repr(node)  # same slots: the name stays
    renamed = node.substitute_atom(old, new)
    moved = bare.substitute_atom(old, new)
    assert renamed != node and renamed == moved  # identity follows the operand
    assert repr(renamed) == repr(moved) != repr(node)  # display: the new operand, not the old label
    assert check_node(node) == ()


def test_display_name_is_not_identity():
    (X,) = vector_fields("X")
    assert Interior(X, name="i") == Interior(X) and hash(Interior(X, name="i")) == hash(Interior(X))
    Y = vector_fields("Y")[0]
    assert Interior(X, name="i") != Interior(Y, name="i")  # same name, other parameter


def test_hodge_metric_and_musical_operands_are_edges():
    (w,) = forms("ω", degree=1)
    g, h = Metric("g"), Metric("h")
    star = HodgeStar(w, 3, metric=g)
    assert contains(star, g) and g in list(iter_nodes(star))
    assert star.substitute_atom(g, h) == HodgeStar(w, 3, metric=h)
    for op, x, y in ((Flat(g), g, h), (Sharp(PVector("P", degree=2)), PVector("P", degree=2), PVector("Q", degree=2))):
        assert contains(op, x) and op.substitute_atom(x, y) == type(op)(y)


# --------------------------------------------------------------------- #
# J-008                                                                  #
# --------------------------------------------------------------------- #


@pytest.fixture
def mi_cast():
    reg = PropertyRegistry()
    f, g = functions("f g", registry=reg)
    P = PVector("Π", degree=3)
    Q = PVector("Q", degree=3)
    (w,) = forms("ω", degree=5)
    return reg, f, g, P, Q, w


def test_multivector_interior_stores_no_registry(mi_cast):
    reg, f, g, P, Q, w = mi_cast
    op = MultivectorInterior.of(Sum(Product(f, P), Q), reg)
    assert not any(isinstance(x, PropertyRegistry) for x in (getattr(op, n, None) for n in dir(op)))
    back = pickle.loads(pickle.dumps(op))
    assert back == op and back.multivector_degree == 3
    with pytest.raises(ValueError):
        MultivectorInterior(Product(f, P))  # degree unknown without a registry
    with pytest.raises(ValueError):
        MultivectorInterior(P, multivector_degree=2)  # contradicts P


@pytest.mark.parametrize("which", range(5))
def test_linearity_keeps_the_degree_in_every_branch(mi_cast, which):
    reg, f, g, P, Q, w = mi_cast
    Ps = [Sum(Product(f, P), Q), Neg(P), Product(f, P), Product(f, Product(g, P)), Sum(Product(f, P), Neg(Product(g, Q)))]
    rule = MultivectorInteriorLinearityDefinition(reg)
    node = Act(MultivectorInterior.of(Ps[which], reg), w)
    cur = node
    for _ in range(10):  # main: ValueError in the Sum / Neg / scalar branches
        hits = [n for n in iter_nodes(cur) if rule.matches(n)]
        if not hits:
            break
        cur = cur.substitute_atom(hits[0], rule.rewrite(hits[0])) if hits[0] is not cur else rule.rewrite(cur)
    for n in iter_nodes(cur):
        if isinstance(n, MultivectorInterior):
            assert n.multivector_degree == 3


def test_inhomogeneous_sum_stays_inert(mi_cast):
    reg, f, g, P, Q, w = mi_cast
    node = Act(MultivectorInterior(Sum(P, PVector("R", degree=2)), multivector_degree=3), w)
    assert not MultivectorInteriorLinearityDefinition(reg).matches(node)


def test_the_anchor_is_identity_not_display():
    # ρ(u) and σ(u) of two anchors are different vector fields; two algebroids
    # differing only in their anchor are different structures (A-1 gate 2 round 10)
    from jacopy.central.algebroid import algebroid
    from jacopy.central.objects import Bundle
    from jacopy.core.trust import same_structure

    B = Bundle("A")
    Ar, As = algebroid("A", B), algebroid("A", B, anchor_name="σ")
    (u,) = Ar.sections("u")
    assert Ar.anchor(u) != As.anchor(u)
    assert not same_structure(Ar, As) and same_structure(Ar, algebroid("A", B))
    assert check_node(Ar.anchor(u)) == ()


def test_label_bound_atoms_are_bound_and_substitution_is_alpha_invariant():
    # review S-1: e_a inside Σ_a is a function of the bound index, never the
    # free atom e_a; substitution respects == (α-equal sums stay equal)
    from jacopy.core.binding import bound_by

    co = FR.dual()
    (Yv,) = vector_fields("Yv")
    rng = random.Random(5)
    labels = ["a", "b", "c", "s", "t"]
    for _ in range(60):
        x, y, z = rng.sample(labels, 3)
        S1 = frame_sum(FR, x, co.field(x) * FR.field(x) * FR.field(z))
        S2 = frame_sum(FR, y, co.field(y) * FR.field(y) * FR.field(z)) if y != z else S1
        assert S1 == S2
        for target in (FR.field(x), FR.field(y), FR.field(z), co.field(x)):
            assert S1.substitute_atom(target, Yv) == S2.substitute_atom(target, Yv)
        assert all(v.sort != "atom" or z in getattr(v.key, "index_names", ()) for v in free_vars(S1))
    S = frame_sum(FR, "a", co.field("a") * FR.field("a"))
    assert free_vars(S) == frozenset()
    assert S.substitute_atom(FR.field("a"), Yv) == S
    assert bound_by(FR.field("a"), (S,)) and not bound_by(FR.field("b"), (S,))
    i = Symbol("i")
    assert bound_by(i, (IndexedSum(i, (0, 1), i),)) and not bound_by(Symbol("k"), (IndexedSum(i, (0, 1), i),))
