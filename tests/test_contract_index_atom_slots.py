"""The value and the slot order of an index-carrying atom do not follow a name (K-SAG F26 round 10e, commit 3).

``γ^c_ab`` (the anholonomy coefficient) and ``γ̃_c^{ab}`` (its tilde) are alternating in two labels, ``g^{ab}`` is
symmetric. Three things were wrong, and one object rule answers them:

* THE VALUE. Two equal alternating labels are 0. The constructor said so; the substitution of a bound label built
  the raw atom ``γ^1_11`` past it, a symbol whose value is 0 (``γ^1_11·(γ^1_11)⁻¹ = 1`` closed under "γ^1_11 is
  nonzero"). ``γ̃`` had no substitution at all: a bound label of it was renamed by nothing.
* AN INSTANCE. A position put for a name is the object the constructor builds: its value, its sign, its order.
* THE ORDER. The canonical slot order was the order of the label TEXTS, so under a sum the written form, and
  with it a verdict, followed the dummy's name (``Σ_a γ^t_ab + Σ_z γ^t_bz = 0`` closed with the second dummy
  named ``a`` and not with ``z``). It is THE order judgment's order (:mod:`jacopy.core.order`): a bound label by
  its binding position. The constructor writes it where it is called; the simplifier's slot-order pass writes it
  for an atom built elsewhere, by the atom's declared slot symmetry — the same pass and the same judgment as for
  every other node. A variable that is only renamed stands where it stood.

Two positions stand in the order judgment's order. A pair that holds a name no sum binds stands as the caller
wrote it: the constructor does not compare a free name by its text (round 10f,
``tests/test_contract_index_atom_names.py``; until then such a pair stood in the order of the texts).
"""

from __future__ import annotations

import pytest

from jacopy import prove
from jacopy.algorithms.normalize_alternating import normalize_alternating
from jacopy.algorithms.simplify import simplify
from jacopy.central.calculus.indexed_rules import IndexedSumLinearityDefinition
from jacopy.central.objects import forms, functions
from jacopy.central.objects.bundle import TangentBundle
from jacopy.central.objects.frame import FrameIndex, frame
from jacopy.central.tangent import anholonomy_coefficient, lie_bracket, tangent_engine
from jacopy.central.tangent.anholonomy import AnholonomyCoefficient
from jacopy.core.binding import free_vars, instantiate_binder, substitute
from jacopy.core.expr import Integer, Neg, Power, Product, Sum
from jacopy.core.indexed_sum import IndexedSum
from jacopy.core.multi_eval import MultiEval
from jacopy.core.pairing import Pairing
from jacopy.core.registry import PropertyRegistry
from jacopy.core.symmetry import symmetry_of
from jacopy.packages.metric_affine.metric import InverseMetricComponent, inverse_metric_component, metric
from jacopy.packages.metric_affine.metric_affine_expansion import metric_affine_engine
from jacopy.packages.poisson.core import poisson_structure
from jacopy.packages.poisson.tilde import TildeAnholonomyCoefficient, tilde_anholonomy_coefficient

_REG = PropertyRegistry()
(_F,) = functions("f", registry=_REG)
(_PHI,) = forms("φ", degree=2)
_E = frame("e")
_E2 = frame("e", bundle=TangentBundle(dim=2))
_G = metric("g")
_P = poisson_structure()
_ZERO, _ONE = Integer(0), Integer(1)
#: the dummies of the two sums of a target (free labels b, m, t: a < b < c < k < m < t < z)
NAMINGS = (("a", "a"), ("a", "z"), ("z", "a"), ("k", "c"))


def _sum(label, body, rng=_E):
    return IndexedSum(FrameIndex(label), rng, body)


def _gam(c, a, b):
    return anholonomy_coefficient(_E, c, a, b)


def _gt(a, b, c):
    return tilde_anholonomy_coefficient(_P, _E, a, b, c)


def _gi(a, b):
    return inverse_metric_component(_G, _E, a, b)


def _br(c, a, b):
    return Pairing(_E.dual().field(c), lie_bracket(_E.field(a), _E.field(b)))


def _engines():
    out = {}
    for name, build in (("tangent", tangent_engine), ("metric_affine", metric_affine_engine)):
        engine = build(registry=_REG)
        engine.register(IndexedSumLinearityDefinition(_REG))
        out[name] = engine
    return out


# ------------------------------------------------------------------ #
# the value and the instance                                          #
# ------------------------------------------------------------------ #


@pytest.mark.parametrize("build", [lambda a, b: _gam(1, a, b), lambda a, b: _gt(a, b, 1)], ids=["γ", "γ̃"])
def test_two_equal_alternating_labels_are_zero_whoever_builds_the_atom(build):
    x = FrameIndex("x")
    assert build(2, 2) == _ZERO and build("a", "a") == _ZERO
    # by substitution: the label x becomes the other label
    for other in (2, "a"):
        atom = build("x", other)
        target = FrameIndex(str(other))
        assert substitute(atom, x, target) in (_ZERO, Neg(_ZERO)), (atom, other)
        assert instantiate_binder(_sum("x", atom), target) in (_ZERO, Neg(_ZERO))


@pytest.mark.parametrize("build, pair", [(lambda a, b: _gam("t", a, b), slice(1, 3)),
                                         (lambda a, b: _gt(a, b, "t"), slice(0, 2))], ids=["γ", "γ̃"])
def test_a_position_put_for_a_name_is_the_object_the_constructor_builds(build, pair):
    x = FrameIndex("x")
    for other, position in ((1, 2), (2, 1), (3, 2)):
        atom = build(other, "x")
        want = build(other, position)
        got = substitute(atom, x, FrameIndex(str(position)))
        assert simplify(got, _REG) == simplify(want, _REG)
        core = got
        while isinstance(core, Neg):
            (core,) = core.children
        # the atom itself is the constructor's: its two labels stand in the order the constructor writes
        assert isinstance(core, (AnholonomyCoefficient, TildeAnholonomyCoefficient))
        assert core.index_names[pair] == tuple(sorted((str(other), str(position))))


def test_the_tilde_coefficient_is_renamed_like_every_indexed_atom():
    atom = _gt("x", "y", "c")
    renamed = substitute(atom, FrameIndex("x"), FrameIndex("s"))
    assert isinstance(renamed, TildeAnholonomyCoefficient) and renamed.index_names == ("s", "y", "c")
    assert sorted(v.key for v in free_vars(renamed) if v.sort == "index") == ["c", "s", "y"]
    assert substitute(atom, FrameIndex("c"), FrameIndex("d")).index_names == ("x", "y", "d")
    # under a sum the bound label is bound: two namings of one sum are one object
    assert _sum("x", _gt("x", "y", "c")) == _sum("s", substitute(_gt("x", "y", "c"), FrameIndex("x"), FrameIndex("s")))
    assert _E.owns(renamed) and renamed.frame_identity == atom.frame_identity


@pytest.mark.parametrize("build", [lambda a, b: _gam("t", a, b), lambda a, b: _gt(a, b, "t")], ids=["γ", "γ̃"])
def test_a_renamed_variable_stands_where_it_stood(build):
    # a name put for a name renames a variable: the labels keep their slots (the atom stays an atom, the frame its
    # frame), and the key of a sum over it does not change with the dummy's name
    atom = build("a", "b")
    renamed = substitute(atom, FrameIndex("a"), FrameIndex("z"))
    assert type(renamed) is type(atom) and _E.owns(renamed)
    assert [n for n in renamed.index_names if n in ("z", "b")] == ["z", "b"]
    assert _sum("a", atom) == _sum("z", renamed)


def test_the_twins_of_the_raw_atom_do_not_close():
    gam = anholonomy_coefficient(_E2, 1, 1, "c")
    raw = instantiate_binder(IndexedSum(FrameIndex("c"), (1, 2), gam), FrameIndex("1"))
    assert raw == _ZERO
    for engine in _engines().values():
        assert prove(raw, _ZERO, engine=engine, registry=_REG).status == "CLOSED"
        for lhs in (Product(raw, Power(raw, Integer(-1))),
                    Product(anholonomy_coefficient(_E2, 1, 1, 1), Power(anholonomy_coefficient(_E2, 1, 1, 1), Integer(-1)))):
            assert prove(lhs, _ONE, engine=engine, registry=_REG).status == "INVALID"


# ------------------------------------------------------------------ #
# the order                                                           #
# ------------------------------------------------------------------ #


def test_two_labels_no_sum_binds_stand_in_the_order_of_their_texts():
    # (the test keeps its name; since round 10f it holds of two POSITIONS only.) Two positions are constants: they
    # stand in the order judgment's order, with the sign of the exchange. A pair that holds a NAME no sum binds
    # stands as the caller wrote it — the constructor does not compare a free name by its text — and its normal
    # form is the slot-order pass's
    assert _gam("t", 1, 2).index_names == ("t", "1", "2") and _gam("t", 2, 1) == Neg(_gam("t", 1, 2))
    assert _gt(1, 2, "t").index_names == ("1", "2", "t") and _gt(2, 1, "t") == Neg(_gt(1, 2, "t"))
    assert _gam("t", "a", "b").index_names == ("t", "a", "b") and _gam("t", "b", "a").index_names == ("t", "b", "a")
    assert _gam("t", 1, "a").index_names == ("t", "1", "a") and _gam("t", "a", 1).index_names == ("t", "a", "1")
    assert _gt("a", "b", "t").index_names == ("a", "b", "t") and _gt("b", "a", "t").index_names == ("b", "a", "t")
    assert simplify(_gam("t", "b", "a"), _REG) == Neg(_gam("t", "a", "b"))
    assert simplify(_gt("b", "a", "t"), _REG) == Neg(_gt("a", "b", "t"))
    assert _gi("b", "a") == _gi("a", "b") and _gi("a", "b").index_names == ("a", "b")
    # and the pass leaves an atom that stands under no sum as it is
    for atom in (_gam("t", "a", "b"), _gt("a", "b", "t"), _gi("a", "b")):
        assert normalize_alternating(atom, _REG) is atom


def test_the_atoms_declare_their_slot_symmetry():
    for atom, kind in ((_gam("t", "a", "b"), "alternating"), (_gt("a", "b", "t"), "alternating"),
                       (_gi("a", "b"), "symmetric")):
        view = symmetry_of(atom, _REG)
        assert view.symmetry.kind == kind and [x.name for x in view.items] == ["a", "b"]
        swapped = view.rebuild((view.items[1], view.items[0]))
        assert type(swapped) is type(atom) and swapped != atom

    class MyGamma(AnholonomyCoefficient):
        pass

    mine = MyGamma("e", "t", "b", "a")
    assert symmetry_of(mine, _REG) is None and normalize_alternating(_sum("b", mine), _REG) == _sum("b", mine)


@pytest.mark.parametrize("dummy", ["a", "z", "k", "s"])
def test_under_a_sum_the_bound_label_stands_first_whatever_its_name(dummy):
    # built outside the sum in the order of the texts; put in order where it stands by the slot-order pass: the
    # bound label first, with the sign of the exchange
    for build, raw in ((lambda a, b: _gam("t", a, b), AnholonomyCoefficient("e", "t", dummy, "m")),
                       (lambda a, b: _gt(a, b, "t"), TildeAnholonomyCoefficient(_P.pi, "e", dummy, "m", "t"))):
        assert simplify(_sum(dummy, build(dummy, "m")), _REG) == _sum(dummy, raw)
        assert simplify(_sum(dummy, build("m", dummy)), _REG) == _sum(dummy, Neg(raw))
        assert simplify(_sum(dummy, build(dummy, "m")), _REG).body.index_names == raw.index_names
    g = normalize_alternating(_sum(dummy, Product(_gi("m", dummy), _F)), _REG)
    (atom,) = [x for x in g.body.children if isinstance(x, InverseMetricComponent)]
    assert atom.index_names == (dummy, "m")
    # one written form for every name of the dummy
    assert simplify(_sum(dummy, _gam("t", "m", dummy)), _REG) == simplify(_sum("q", _gam("t", "m", "q")), _REG)


def _targets(A, B):
    """``tag -> (first term, second term)`` with first + second = 0 (the false twin: first − second = 0)."""
    phi = lambda x, y: MultiEval(_PHI, _E.field(x), _E.field(y))  # noqa: E731
    return {
        "Σ_A γ^t_Ab + Σ_B γ^t_bB": (_sum(A, _gam("t", A, "b")), _sum(B, _gam("t", "b", B))),
        "trace Σ_A γ^A_Ab + Σ_B γ^B_bB": (_sum(A, _gam(A, A, "b")), _sum(B, _gam(B, "b", B))),
        "Σ_A ⟨e^t,[e_A,e_b]⟩ + Σ_B ⟨e^t,[e_b,e_B]⟩": (_sum(A, _br("t", A, "b")), _sum(B, _br("t", "b", B))),
        "Σ_A ⟨e^t,[e_A,e_b]⟩ − Σ_B γ^t_Bb": (_sum(A, _br("t", A, "b")), Neg(_sum(B, _gam("t", B, "b")))),
        "Σ_A γ^t_Ab·φ(e_A,e_m) − Σ_B γ^t_bB·φ(e_m,e_B)": (
            _sum(A, Product(_gam("t", A, "b"), phi(A, "m"))), Neg(_sum(B, Product(_gam("t", "b", B), phi("m", B))))),
        "Σ_A γ̃_t^Ab + Σ_B γ̃_t^bB": (_sum(A, _gt(A, "b", "t")), _sum(B, _gt("b", B, "t"))),
        "trace Σ_A γ̃_A^Ab + Σ_B γ̃_B^bB": (_sum(A, _gt(A, "b", A)), _sum(B, _gt("b", B, B))),
        "Σ_A g^bA·φ(e_A,e_m) + Σ_B g^Bb·φ(e_m,e_B)": (
            _sum(A, Product(_gi("b", A), phi(A, "m"))), _sum(B, Product(_gi(B, "b"), phi("m", B)))),
    }


@pytest.mark.parametrize("tag", tuple(_targets("a", "a")))
def test_a_verdict_does_not_follow_the_dummies_names(tag):
    for name, engine in _engines().items():
        true, false = [], []
        for A, B in NAMINGS:
            first, second = _targets(A, B)[tag]
            true.append(prove(Sum(first, second), _ZERO, engine=engine, registry=_REG).status)
            false.append(prove(Sum(first, Neg(second)), _ZERO, engine=engine, registry=_REG).status)
        assert true == ["CLOSED"] * len(NAMINGS), (name, tag, true)
        assert "CLOSED" not in false and len(set(false)) == 1, (name, tag, false)


def test_the_metric_contraction_keeps_its_verdict():
    # g^{ab} is in the same pass: its targets close where they closed (the contraction is the metric-affine engine's)
    from jacopy.central.objects.frame import kronecker_delta

    for A in ("a", "z", "k"):
        lhs = _sum(A, Product(_gi("t", A), _G(_E.field(A), _E.field("b"))))
        engines = _engines()
        assert prove(lhs, kronecker_delta("t", "b"), engine=engines["metric_affine"], registry=_REG).status == "CLOSED"
        assert prove(lhs, kronecker_delta("t", "b"), engine=engines["tangent"], registry=_REG).status == "RESIDUAL"
        assert prove(lhs, Neg(kronecker_delta("t", "b")), engine=engines["metric_affine"], registry=_REG).status != "CLOSED"
