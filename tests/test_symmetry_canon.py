"""J-512 (a)(b)(d): slot-symmetry declarations and the canonical slot order.

* The fast path (symmetric / alternating / graded) and the
  Butler–Portugal kernel give the same canonical form wherever both
  apply (randomized, with the sign).
* The canonical form is a fixed point, invariant under every declared
  symmetry of the input (with the sign), and the zero answer is honest.
* Each family's declaration is the one its canonical-direction rule
  follows: the rule's rewrite equals the declared canonical form.
* A general tensor symmetry declared through the registry
  (``SlotSymmetries``: Riemann-type pair symmetry) canonicalizes
  through the kernel and closes ``R(a,b,c,d) = R(c,d,a,b)``.
"""

from __future__ import annotations

import itertools
import random

import pytest

from jacopy.algebra.lie_bracket_vf import LieBracketVF
from jacopy.algorithms.perm_canon import antisymmetric_slots, block_exchange, symmetric_slots
from jacopy.algorithms.symmetry_canon import ZERO, canonical_slots, canonicalize_by_symmetry
from jacopy.central.objects import forms, functions, vector_fields
from jacopy.core.expr import Integer, Neg, Symbol, Sum
from jacopy.core.multi_eval import MultiEval
from jacopy.core.order import structural_key
from jacopy.core.properties import Antisymmetric, SlotSymmetries, Symmetric
from jacopy.core.registry import PropertyRegistry
from jacopy.core.symmetry import SlotSymmetry, symmetry_of
from jacopy.core.wedge import Wedge

ATOMS = [Symbol(n) for n in "abcdefgh"] + list(vector_fields("X Y Z")) + [Integer(2)]


def _group(kind, n, slots):
    gens = (antisymmetric_slots if kind == "alternating" else symmetric_slots)(n, slots)
    return SlotSymmetry("group", n, generators=tuple((g.perm, g.sign) for g in gens))


@pytest.mark.parametrize("kind", ["symmetric", "alternating"])
def test_fast_path_agrees_with_butler_portugal(kind):
    rng = random.Random(512)
    for _ in range(300):
        n = rng.randint(2, 6)
        k = rng.randint(2, n)
        slots = tuple(sorted(rng.sample(range(n), k)))
        items = rng.sample(ATOMS, n)  # distinct items: the kernel's domain
        fast = canonical_slots(items, SlotSymmetry(kind, n, slots))
        general = canonical_slots(items, _group(kind, n, slots))
        assert fast == general, (kind, slots, items)


def _apply(items, perm):
    return [items[p] for p in perm]


@pytest.mark.parametrize("kind", ["symmetric", "alternating"])
def test_invariance_sign_and_fixed_point(kind):
    rng = random.Random(7)
    for _ in range(200):
        n = rng.randint(2, 5)
        items = [rng.choice(ATOMS[:5]) for _ in range(n)]  # repeats allowed
        sym = SlotSymmetry(kind, n)
        r = canonical_slots(items, sym)
        perm = rng.sample(range(n), n)
        moved = _apply(items, perm)
        r2 = canonical_slots(moved, sym)
        if r == ZERO:
            assert r2 == ZERO and kind == "alternating" and len(set(map(structural_key, items))) < n
            continue
        sign, canon = r
        sign2, canon2 = r2
        assert canon == canon2
        perm_sign = 1
        if kind == "alternating":
            inv = sum(1 for i, j in itertools.combinations(range(n), 2) if perm[i] > perm[j])
            perm_sign = -1 if inv % 2 else 1
        assert sign2 == sign * perm_sign
        assert canonical_slots(canon, sym) == (1, canon)


def test_graded_wedge_signs():
    (a, b) = forms("α β", degree=1)
    (w, v) = forms("ω η", degree=2)
    view = Wedge(b, a).slot_symmetry()
    assert view.parities == (1, 1)
    r = canonical_slots(view.items, view.symmetry, parities=view.parities)
    assert r[0] == -1 and r[1] in ([a, b], [b, a])
    # even factors commute without sign; an odd factor twice is zero
    r = canonical_slots([v, w], SlotSymmetry("graded", 2), parities=(0, 0))
    assert r[0] == 1
    assert canonical_slots([a, a], SlotSymmetry("graded", 2), parities=(1, 1)) == ZERO
    assert canonical_slots([w, w], SlotSymmetry("graded", 2), parities=(0, 0))[0] == 1
    assert canonical_slots([a, w], SlotSymmetry("graded", 2), parities=(1, None)) is None


def test_multievaluation_declarations():
    reg = PropertyRegistry()
    (om,) = forms("ω", degree=2)
    X, Y = vector_fields("X Y")
    assert symmetry_of(MultiEval(om, Y, X)).symmetry.kind == "alternating"
    g, w = Symbol("g"), Symbol("w")
    assert symmetry_of(MultiEval(g, Y, X), reg) is None  # an untyped head declares nothing
    reg.declare(g, Symmetric())
    assert canonicalize_by_symmetry(MultiEval(g, Y, X), reg) in (MultiEval(g, X, Y), MultiEval(g, Y, X))
    assert canonicalize_by_symmetry(MultiEval(g, Y, X), reg) == canonicalize_by_symmetry(MultiEval(g, X, Y), reg)
    reg.declare(w, Antisymmetric())
    assert canonicalize_by_symmetry(MultiEval(w, X, X), reg) == Integer(0)
    assert canonicalize_by_symmetry(MultiEval(w, X, X)) == MultiEval(w, X, X)  # no registry: no assumption


def test_riemann_pair_symmetry_through_the_kernel():
    from jacopy.algorithms import simplify

    reg = PropertyRegistry()
    R = Symbol("R")
    gens = tuple((g.perm, g.sign) for g in antisymmetric_slots(4, (0, 1)) + antisymmetric_slots(4, (2, 3)))
    gens += ((block_exchange(4, (0, 1), (2, 3)).perm, 1),)
    reg.declare(R, SlotSymmetries(4, gens))
    A, B, C, D = vector_fields("A B C D")
    lhs = MultiEval(R, A, B, C, D, alternating=False)
    for perm, sign in (((2, 3, 0, 1), 1), ((1, 0, 2, 3), -1), ((3, 2, 1, 0), 1), ((0, 1, 3, 2), -1)):
        other = MultiEval(R, *[(A, B, C, D)[p] for p in perm], alternating=False)
        target = Sum(lhs, Neg(other)) if sign == 1 else Sum(lhs, other)
        assert simplify(target, reg) == Integer(0), perm
    # a non-symmetry is not identified
    assert simplify(Sum(lhs, Neg(MultiEval(R, A, C, B, D, alternating=False))), reg) != Integer(0)


def test_orientation_rules_follow_the_declarations():
    from jacopy.central.tangent.lie_bracket import BracketOrientationDefinition

    rng = random.Random(3)
    pool = list(vector_fields("X Y Z W")) + [LieBracketVF(*vector_fields("X Y"))]
    rule = BracketOrientationDefinition()
    for _ in range(40):
        a, b = rng.choice(pool), rng.choice(pool)
        node = LieBracketVF(a, b)
        want = canonicalize_by_symmetry(node)
        got = rule.rewrite(node) if rule.matches(node) else node
        assert got == want, (a, b)


def test_metric_rules_follow_the_declarations():
    from jacopy.central.algebroid import algebroid
    from jacopy.central.algebroid.rules import MetricSymmetryDefinition
    from jacopy.central.objects import Bundle

    E = algebroid("E", Bundle("E"))
    u, v, w = E.sections("u v w")
    rule = MetricSymmetryDefinition()
    for a, b in itertools.permutations([u, v, w, E.bracket(u, v)], 2):
        node = E.metric(a, b)
        want = canonicalize_by_symmetry(node)
        got = rule.rewrite(node) if rule.matches(node) else node
        assert got == want


def test_the_lazy_order_is_the_order_of_the_full_keys():
    # structural_order compares lazily; it must agree with the full keys,
    # be antisymmetric and vanish exactly on equal nodes
    import sys

    sys.path.insert(0, "tests")
    from test_contract_fields import _variants

    from jacopy.core.order import structural_order

    nodes = list(_variants().values())
    rng = random.Random(11)
    for _ in range(2000):
        a, b = rng.choice(nodes), rng.choice(nodes)
        ka, kb = structural_key(a), structural_key(b)
        assert structural_order(a, b) == (ka > kb) - (ka < kb)
        assert structural_order(a, b) == -structural_order(b, a)
        assert (structural_order(a, b) == 0) == (a == b)


def test_a_budget_overflow_means_no_canonical_form_never_an_equality(monkeypatch):
    import jacopy.algorithms.perm_canon as pc
    from jacopy.algorithms import simplify
    from jacopy.errors import JacoPyValueError

    gens = tuple((g.perm, g.sign) for g in antisymmetric_slots(4, (0, 1)) + antisymmetric_slots(4, (2, 3)))
    gens += ((block_exchange(4, (0, 1), (2, 3)).perm, 1),)
    sym = SlotSymmetry("group", 4, generators=gens)
    A, B, C, D = vector_fields("A B C D")
    assert canonical_slots([C, D, A, B], sym)[1] == [A, B, C, D]

    def overflow(*a, **k):
        raise JacoPyValueError("index canonicalization exceeded table_budget=1 candidate entries")

    monkeypatch.setattr(pc, "canonicalize_indices", overflow)
    with pytest.warns(RuntimeWarning, match="budget"):
        assert canonical_slots([C, D, A, B], sym) is None
    reg = PropertyRegistry()
    R = Symbol("R")
    reg.declare(R, SlotSymmetries(4, gens))
    lhs = MultiEval(R, A, B, C, D, alternating=False)
    other = MultiEval(R, C, D, A, B, alternating=False)
    with pytest.warns(RuntimeWarning):
        assert simplify(Sum(lhs, Neg(other)), reg) != Integer(0)  # no equality from an unavailable form
