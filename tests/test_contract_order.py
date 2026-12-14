"""Contract: the structural total order (jacopy.core.order, J-512 (b) / K1-10).

* total and antisymmetric, transitive, CONSISTENT WITH ``==`` — over
  every library node recipe (all pairs) and over seeded random trees;
* structural before nominal: node family, degree, arity and the
  sub-structure decide before any display name (the K1-10 cases:
  a Symbol and a VectorField both called ``s``, two forms ``u`` of
  degree 2 and 3);
* numerals by value; binders nameless;
* the orientation predicate never fires both ways."""

from __future__ import annotations

import itertools
import random

import pytest
from test_display_coverage import _recipes

from jacopy.central.objects import Form, VectorField
from jacopy.central.objects.frame import FrameIndex, kronecker_delta
from jacopy.core.expr import Expr, Integer, Neg, Product, Rational, Sum, Symbol
from jacopy.core.indexed_sum import IndexedSum
from jacopy.core.order import precedes, sorted_structurally, structural_key, structural_order


def _all_recipes():
    return sorted(_recipes().items())


def test_consistent_with_equality_on_every_library_node():
    items = _all_recipes()
    keys = {n: structural_key(e) for n, e in items}
    for (n1, a), (n2, b) in itertools.product(items, items):
        assert (keys[n1] == keys[n2]) == (a == b), (n1, n2)
        assert (structural_order(a, b) == 0) == (a == b)


def _rand(rng, depth):
    if depth == 0 or rng.random() < 0.3:
        r = rng.random()
        if r < 0.3:
            return Symbol(rng.choice("xyz"))
        if r < 0.45:
            return VectorField(rng.choice("xyz"))
        if r < 0.6:
            return Form(rng.choice("xyz"), degree=rng.choice((1, 2)))
        if r < 0.75:
            return Integer(rng.randint(-2, 2))
        if r < 0.85:
            return Rational(rng.randint(-3, 3), rng.choice((2, 3)))
        return kronecker_delta(rng.choice("ab"), rng.choice("bc"))
    r = rng.random()
    kids = [_rand(rng, depth - 1) for _ in range(rng.randint(1, 3))]
    if r < 0.35:
        return Sum(*kids)
    if r < 0.7:
        return Product(*kids)
    if r < 0.8:
        return Neg(kids[0])
    if r < 0.9:
        return IndexedSum(Symbol(rng.choice("xyz")), (0, 1), kids[0])
    return IndexedSum(FrameIndex(rng.choice("ab")), (0, 1), kids[0])


@pytest.mark.parametrize("seed", range(40))
def test_total_order_laws_on_random_trees(seed):
    rng = random.Random(seed)
    pool = [_rand(rng, 3) for _ in range(14)]
    pool += [pool[0], pool[1]]  # equal pairs
    for a, b in itertools.product(pool, pool):
        ab, ba = structural_order(a, b), structural_order(b, a)
        assert ab == -ba  # antisymmetry
        assert (ab == 0) == (a == b)  # consistent with ==
        if a != b:
            assert precedes(a, b) != precedes(b, a)  # orientation fires one way only
    for a, b, c in itertools.islice(itertools.product(pool, pool, pool), 600):
        if structural_order(a, b) <= 0 and structural_order(b, c) <= 0:
            assert structural_order(a, c) <= 0  # transitivity
    srt = sorted_structurally(pool)
    for perm_seed in range(3):
        shuffled = list(pool)
        random.Random(perm_seed).shuffle(shuffled)
        assert sorted_structurally(shuffled) == srt  # canonical: input order irrelevant


def test_same_name_different_family_orders_by_family_not_name():
    # K1-10 a: repr-equal, structurally different nodes
    for n1, n2 in (("s", "s"), ("a", "z"), ("z", "a")):
        assert precedes(Symbol(n1), VectorField(n2)) == precedes(Symbol("s"), VectorField("s"))
    assert repr(Symbol("s")) == repr(VectorField("s"))
    assert structural_key(Symbol("s")) != structural_key(VectorField("s"))


def test_degree_decides_before_the_name():
    # K1-10 d: two forms called u, degree 2 and 3
    assert precedes(Form("u", degree=2), Form("u", degree=3))
    assert precedes(Form("z", degree=2), Form("a", degree=3))
    assert not precedes(Form("a", degree=3), Form("z", degree=2))


def test_structure_decides_before_names_inside_compounds():
    x, y = Symbol("x"), Symbol("y")
    # a sum of two terms vs three: arity first, whatever the names
    assert precedes(Sum(y, y), Sum(x, x, x))
    # an atom before a compound
    assert precedes(Symbol("zzz"), Neg(Symbol("a")))


def test_numerals_order_by_value():
    vals = [Integer(2), Rational(1, 2), Integer(-1), Rational(-3, 2), Integer(0)]
    assert sorted_structurally(vals) == [Rational(-3, 2), Integer(-1), Integer(0), Rational(1, 2), Integer(2)]
    assert precedes(Integer(5), Symbol("a"))


def test_binders_order_namelessly():
    i, j = Symbol("i"), Symbol("j")
    assert structural_order(IndexedSum(i, (0, 1), i), IndexedSum(j, (0, 1), j)) == 0
    assert structural_order(IndexedSum(i, (0, 1), i), IndexedSum(i, (0, 1), j)) != 0


def test_unencodable_payload_is_refused_not_reprd():
    class Opaque:
        pass

    class Holder(Symbol):
        __slots__ = ("_o",)

        def __init__(self, o):
            super().__init__("h")
            self._o = o

        def _key(self):
            return (self._name, self._o)

    with pytest.raises(TypeError):
        structural_key(Holder(Opaque()))


def test_rejects_non_expr():
    with pytest.raises(TypeError):
        structural_key("x")  # type: ignore[arg-type]
    assert isinstance(Symbol("x"), Expr)
