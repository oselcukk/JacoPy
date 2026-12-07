"""K-SAG F26-MEK item 7: the order reads a bound variable by its binding position, never by its name.

``Σ_a φ(e_b, e_a)`` and ``Σ_z φ(e_b, e_z)`` are one expression (α-equal); a pass that sorts INSIDE the body
used to key ``e_z`` as a free name, so the two got different normal forms and the verdict of a statement
depended on the dummy's name (kabul 3 K2: ``f·Σ_a φ(e_a,e_b) + f·Σ_d φ(e_b,e_d) = 0`` CLOSED for ``d = a``,
RESIDUAL for ``d = z``). The order now reads the binders it happens under (the tree passes' descent and the
engine's rewrite site); identity (``structural_key``, ``==``, ``hash``) is unchanged.
"""

from __future__ import annotations

import pytest

from jacopy import prove
from jacopy.algebra.lie_bracket_vf import LieBracketVF
from jacopy.algorithms.canonicalize import canonicalize
from jacopy.algorithms.normalize_alternating import normalize_alternating
from jacopy.algorithms.simplify import simplify
from jacopy.central.calculus.indexed_rules import IndexedSumLinearityDefinition
from jacopy.central.objects import forms, functions
from jacopy.central.objects.frame import FrameIndex, frame
from jacopy.central.objects.metric import Metric
from jacopy.central.tangent.tangent_expansion import tangent_engine
from jacopy.core.expr import Integer, Neg, Product, Sum
from jacopy.core.indexed_sum import IndexedSum
from jacopy.core.multi_eval import MultiEval
from jacopy.core.order import precedes, sorted_structurally, structural_key
from jacopy.core.registry import PropertyRegistry


def _scope_api():
    # imported per test: the passes' and verdicts' tests below run (and fail) on a tree without the item
    from jacopy.algorithms.base import pass_scope
    from jacopy.core.order import bound_scope, order_key

    return pass_scope, bound_scope, order_key

#: the bound names: before, between and after the free labels ``b`` and ``m``
NAMES = ("a", "c", "k", "z", "bb")


@pytest.fixture(scope="module")
def world():
    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    phi, psi = forms("φ ψ", degree=2)
    (H,) = forms("H", degree=3)
    return reg, f, phi, psi, H, Metric("g"), frame("e")


def _engine(reg):
    eng = tangent_engine(registry=reg)
    eng.register(IndexedSumLinearityDefinition(reg))
    return eng


def _sum(d, body):
    return IndexedSum(d, None, body)


# ---------------------------------------------------------------- the key


def test_outside_every_binder_the_order_key_is_the_structural_key(world):
    pass_scope, bound_scope, order_key = _scope_api()
    _, _, phi, _, _, _, e = world
    x = MultiEval(phi, e.field(FrameIndex("z")), e.field(FrameIndex("b")))
    assert bound_scope() == ()
    assert order_key(x) == structural_key(x)


def test_below_a_binder_its_variable_orders_by_position_and_identity_is_unchanged(world):
    pass_scope, bound_scope, order_key = _scope_api()
    _, _, phi, _, _, _, e = world
    eb = e.field(FrameIndex("b"))
    seen = set()
    for n in NAMES:
        d = FrameIndex(n)
        ed = e.field(d)
        node = _sum(d, MultiEval(phi, eb, ed))
        before = (structural_key(ed), hash(ed))
        with pass_scope(node):
            seen.add((precedes(ed, eb), order_key(ed)))
            assert (structural_key(ed), hash(ed)) == before  # identity does not read the scope
            assert sorted_structurally([eb, ed])[0] is ed  # the bound variable first, whatever its name
        assert bound_scope() == ()
    assert len(seen) == 1


def test_a_free_name_is_read_as_before_below_a_binder(world):
    pass_scope, bound_scope, order_key = _scope_api()
    _, _, phi, _, _, _, e = world
    eb, em = e.field(FrameIndex("b")), e.field(FrameIndex("m"))
    node = _sum(FrameIndex("z"), MultiEval(phi, eb, em))
    with pass_scope(node):
        assert precedes(eb, em) and not precedes(em, eb)
        assert order_key(eb) == structural_key(eb)


def test_a_shadowed_variable_is_bound_by_the_innermost_binder(world):
    pass_scope, bound_scope, order_key = _scope_api()
    _, _, phi, _, _, _, e = world
    z = FrameIndex("z")
    eb, ez = e.field(FrameIndex("b")), e.field(z)
    outer = _sum(z, _sum(z, MultiEval(phi, eb, ez)))
    with pass_scope(outer):
        with pass_scope(outer.body):
            assert len(bound_scope()) == 2
            assert precedes(ez, eb)


# ---------------------------------------------------------------- the passes


def _one_result(results):
    first = results[0]
    return all(r == first for r in results)  # == of whole binders is α-equality


@pytest.mark.parametrize("which", ["alternating", "symmetric head", "sum terms", "simplify"])
def test_a_pass_gives_one_normal_form_for_every_name_of_the_dummy(world, which):
    reg, f, phi, psi, _, g, e = world
    eb, em = e.field(FrameIndex("b")), e.field(FrameIndex("m"))
    out = []
    for n in NAMES:
        d = FrameIndex(n)
        ed = e.field(d)
        if which == "alternating":
            out.append(normalize_alternating(_sum(d, MultiEval(phi, eb, ed)), reg))
        elif which == "symmetric head":
            out.append(normalize_alternating(_sum(d, MultiEval(g, eb, ed)), reg))
        elif which == "sum terms":
            out.append(canonicalize(_sum(d, Sum(MultiEval(phi, eb, em), MultiEval(phi, ed, em)))))
        else:
            out.append(simplify(_sum(d, Product(f, Sum(MultiEval(phi, eb, em), MultiEval(phi, ed, em)))), reg))
    assert _one_result(out), out


# ---------------------------------------------------------------- verdicts


def _pairs(world):
    """(label, builder(A, B, truth) -> lhs); rhs is 0. The false twin flips one sign."""
    reg, f, phi, psi, H, g, e = world
    E = e.field
    b, m = FrameIndex("b"), FrameIndex("m")

    def sg(t, truth):
        return t if truth else Neg(t)

    return [
        ("f·Σ_A φ(e_A,e_b) + f·Σ_B φ(e_b,e_B)",  # kabul 3 K2 (m2_kukla_min)
         lambda A, B, t: Sum(Product(f, _sum(A, MultiEval(phi, E(A), E(b)))),
                             sg(Product(f, _sum(B, MultiEval(phi, E(b), E(B)))), t))),
        ("Σ_A [e_A,e_m] + Σ_B [e_m,e_B]",
         lambda A, B, t: Sum(_sum(A, LieBracketVF(E(A), E(m))), sg(_sum(B, LieBracketVF(E(m), E(B))), t))),
        ("Σ_A g(e_A,e_b) − Σ_B g(e_b,e_B)",
         lambda A, B, t: Sum(_sum(A, MultiEval(g, E(A), E(b))), Neg(sg(_sum(B, MultiEval(g, E(b), E(B))), t)))),
        ("Σ_A H(e_A,e_b,e_m) − Σ_B H(e_m,e_B,e_b)",
         lambda A, B, t: Sum(_sum(A, MultiEval(H, E(A), E(b), E(m))),
                             Neg(sg(_sum(B, MultiEval(H, E(m), E(B), E(b))), t)))),
        ("Σ_A φ(e_m,e_A)·ψ(e_A,e_b) − Σ_B ψ(e_B,e_b)·φ(e_m,e_B)",
         lambda A, B, t: Sum(_sum(A, Product(MultiEval(phi, E(m), E(A)), MultiEval(psi, E(A), E(b)))),
                             Neg(sg(_sum(B, Product(MultiEval(psi, E(B), E(b)), MultiEval(phi, E(m), E(B)))), t)))),
    ]


NAMINGS = (("a", "a"), ("a", "z"), ("z", "a"), ("k", "c"), ("c", "bb"))


@pytest.mark.parametrize("i", range(5))
def test_the_verdict_does_not_depend_on_the_dummies_names(world, i):
    reg = world[0]
    label, build = _pairs(world)[i]
    true_st = [str(prove(build(FrameIndex(A), FrameIndex(B), True), Integer(0), engine=_engine(reg),
                         registry=reg).status) for A, B in NAMINGS]
    false_st = [str(prove(build(FrameIndex(A), FrameIndex(B), False), Integer(0), engine=_engine(reg),
                          registry=reg).status) for A, B in NAMINGS]
    assert set(true_st) == {"CLOSED"}, (label, true_st)
    assert "CLOSED" not in false_st, (label, false_st)
