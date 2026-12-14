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
# the combinatorial canonical form (the zero there is the symmetry's alone;
# the rewriting entry canonical_slots also asks the definedness / typing
# judgment before dropping items: tests/test_definedness_judgment.py)
from jacopy.algorithms.symmetry_canon import ZERO, canonicalize_by_symmetry
from jacopy.algorithms.symmetry_canon import canonical_order as canonical_slots
from jacopy.central.objects import forms, functions, vector_fields
from jacopy.core.expr import Integer, Neg, Symbol, Sum
from jacopy.core.multi_eval import MultiEval
from jacopy.core.order import structural_key
from jacopy.core.properties import Antisymmetric, SlotSymmetries, Symmetric
from jacopy.core.registry import PropertyRegistry
from jacopy.central.objects import Tensor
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
    # an unknown degree blocks only the swaps it takes part in
    in_order = sorted([a, w], key=structural_key)
    assert canonical_slots(in_order, SlotSymmetry("graded", 2), parities=(1, None)) == (1, in_order)
    assert canonical_slots(in_order[::-1], SlotSymmetry("graded", 2), parities=(None, 1)) is None


def test_graded_sign_needs_one_factor_of_known_even_degree():
    # K-SAG gate 3 M-3: (-1)^{|e||b|} = +1 when |e| = 2p, whatever |b| is
    from jacopy.core.symbolic_degree import Degree

    p, q = Degree.var("p"), Degree.var("q")
    (x, y) = forms("x y", degree=1)
    lo, hi = sorted([x, y], key=structural_key)
    sym = SlotSymmetry("graded", 2)
    assert canonical_slots([hi, lo], sym, parities=(2 * p, q)) == (1, [lo, hi])
    assert canonical_slots([hi, lo], sym, parities=(q, 2 * p + 1)) is None  # (-1)^{q(2p+1)} = (-1)^q
    assert canonical_slots([hi, lo], sym, parities=(2 * p + 1, 2 * q + 1)) == (-1, [lo, hi])
    assert canonical_slots([lo, lo], sym, parities=(2 * p + 1, 2 * p + 1)) == ZERO
    assert canonical_slots([lo, lo], sym, parities=(p, p)) == (1, [lo, lo])  # no zero claimed
    assert canonical_slots([lo, lo], sym, parities=(2 * p, 2 * p)) == (1, [lo, lo])
    # the parity of a polynomial reduces x^k to x mod 2
    assert (p * p + p).parity() == 0 and (p * q).parity() is None and (2 * p * q).parity() == 0
    assert (p * p).parity() is None and (p * p * q + p * q + 1).parity() == 1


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
    # the head's VALUE type is declared (a (0, 4) tensor: function-valued); a slot symmetry alone types
    # nothing (K-SAG F25-T4, lead decision (B))
    R = Tensor("R", upper=0, lower=4)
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


# --- K-SAG gate 3, M-4: repeated items in the general (Butler-Portugal) path


def _group_elements(n, gens):
    """All signed permutations of the group, closed independently with
    SymPy's permutation groups (the sign rides on two extra points)."""
    sympy_comb = pytest.importorskip("sympy.combinatorics")
    Permutation, PermutationGroup = sympy_comb.Permutation, sympy_comb.PermutationGroup
    lifted = []
    for perm, sign in gens:
        tail = [n, n + 1] if sign == 1 else [n + 1, n]
        lifted.append(Permutation(list(perm) + tail))
    out = set()
    for el in PermutationGroup(lifted).generate():
        arr = el.array_form
        out.add((tuple(arr[:n]), 1 if arr[n] == n else -1))
    return out


def _brute(word, elements):
    """The least orbit word (by item rank) and its sign, or 'zero'."""
    n = len(word)
    best = None
    for perm, sign in elements:
        image = tuple(word[perm[i]] for i in range(n))
        if image == tuple(word) and sign == -1:
            return "zero"
        if best is None or image < best[1]:
            best = (sign, image)
    return best


GROUPS = {
    "riemann": tuple((g.perm, g.sign) for g in antisymmetric_slots(4, (0, 1)) + antisymmetric_slots(4, (2, 3)))
    + ((block_exchange(4, (0, 1), (2, 3)).perm, 1),),
    "alternating": tuple((g.perm, g.sign) for g in antisymmetric_slots(4, (0, 1, 2, 3))),
    "sym01_anti23": tuple((g.perm, g.sign) for g in symmetric_slots(4, (0, 1)) + antisymmetric_slots(4, (2, 3))),
    "cyclic_odd": (((1, 2, 3, 0), -1),),
    "anti_block": (((2, 3, 0, 1), -1),),
}


@pytest.mark.parametrize("name", sorted(GROUPS))
def test_repeated_items_in_the_general_path_match_brute_force(name):
    gens = GROUPS[name]
    elements = _group_elements(4, gens)
    sym = SlotSymmetry("group", 4, generators=gens)
    pool = sorted(vector_fields("A B C D"), key=structural_key)  # rank = position in pool
    for word in itertools.product(range(4), repeat=4):
        items = [pool[i] for i in word]
        want = _brute(word, elements)
        got = canonical_slots(items, sym)
        if want == "zero":
            assert got == ZERO, (name, word)
        else:
            sign, image = want
            assert got == (sign, [pool[i] for i in image]), (name, word, got, want)


def test_riemann_with_repeated_labels_closes():
    from jacopy.algorithms import simplify

    reg = PropertyRegistry()
    R = Tensor("R", upper=0, lower=4)  # the value type declared (K-SAG F25-T4, lead decision (B))
    reg.declare(R, SlotSymmetries(4, GROUPS["riemann"]))
    A, B, C, D = vector_fields("A B C D")

    def ev(*xs):
        return MultiEval(R, *xs)

    assert simplify(ev(A, A, C, D), reg) == Integer(0)
    assert simplify(Sum(ev(A, B, A, B), Neg(ev(B, A, B, A))), reg) == Integer(0)
    assert simplify(Sum(ev(A, B, B, A), ev(A, B, A, B)), reg) == Integer(0)
    assert simplify(Sum(ev(A, B, A, B), ev(B, A, B, A)), reg) != Integer(0)  # wrong sign
    assert simplify(ev(A, B, A, B), reg) != Integer(0)  # R(A,B,A,B) is not zero by symmetry


def test_a_leaf_precedes_every_node_with_edges():
    # the structural order's rank rule (core.order): numeral < marker <
    # leaf < node with edges, whatever the names; consistent with == and
    # with the lazy comparison
    from jacopy.core.expr import Product
    from jacopy.core.order import precedes, structural_order

    leaves = [Symbol("zzz"), Symbol("a"), *vector_fields("Z")]
    nodes = [Sum(Symbol("a"), Symbol("b")), Product(Symbol("a"), Symbol("a")), Neg(Symbol("a")),
             LieBracketVF(*vector_fields("A B"))]
    for leaf in leaves:
        for node in nodes:
            assert structural_key(leaf) < structural_key(node), (leaf, node)
            assert precedes(leaf, node) and not precedes(node, leaf)
            assert structural_order(leaf, node) < 0 < structural_order(node, leaf)
    assert structural_key(Integer(5)) < structural_key(Symbol("a"))
