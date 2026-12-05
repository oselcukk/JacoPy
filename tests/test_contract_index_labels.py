"""Index labels and summation ranges are typed; membership is one judgment (K-SAG F26-T fix round 9, item 1;
gate r9 findings S-b, S-c, MK K-1, K-2, KY K-7, K1 K ``frozenset({1, '1'})``).

A label is a POSITION (an integer) or a NAME (a symbol). ``1``, ``"1"`` and ``Integer(1)`` are one label; ``-1`` is
the integer −1, which no frame holds; a spelling that looks like a number without being the canonical one
(``"01"``, ``"+1"``, ``"1.0"``) is refused. A range is the unrestricted one (``None``), a frame or coframe (its
bundle's rank and the frame's declared ``index_base``: the positions ``base … base+rank−1``), or an explicit set of
labels (an element that is not a label and a repeated label are refused when the sum is built). The Kronecker
contraction, the inverse-metric contraction and the empty sum ask the same judgment
(:mod:`jacopy.core.index`).
"""

from __future__ import annotations

import pytest

import jacopy
import jacopy.packages.metric_affine as MA
from jacopy.central.objects import functions
from jacopy.central.objects.bundle import Bundle, TangentBundle
from jacopy.central.objects.frame import FrameIndex, frame, frame_sum, kronecker_delta
from jacopy.central.tangent.anholonomy import anholonomy_coefficient
from jacopy.core.expr import Integer, Product, Sum
from jacopy.core.indexed_sum import IndexedSum
from jacopy.core.registry import PropertyRegistry
from jacopy.proof import certify
from jacopy.proof.result import Goal, prove
from jacopy.proof.strategies import ExpandAndSimplify
from jacopy.proof.verifier import show_equal

PATHS = ("prove", "search", "eas", "certify", "show_equal")
_REG = PropertyRegistry()
_F, _C = functions("f c", registry=_REG)
(_ALPHA,) = jacopy.forms("alpha", degree=1)
_ONE, _ZERO = Integer(1), Integer(0)


def _closed(lhs, rhs, eng=None):
    eng = MA.metric_affine_engine(registry=_REG) if eng is None else eng
    out = []
    for p in PATHS:
        try:
            if p == "prove":
                res = prove(lhs, rhs, engine=eng, registry=_REG)
            elif p == "search":
                res = prove(lhs, rhs, engine=eng, registry=_REG, method="search", prefer="shortest")
            elif p == "eas":
                res = prove(lhs, rhs, engine=eng, registry=_REG, method=ExpandAndSimplify())
            elif p == "certify":
                chain = ExpandAndSimplify().prove(lhs, rhs, registry=_REG, engine=eng)
                res = certify(Goal(lhs, rhs), chain, registry=_REG, engine=eng)
            else:
                res = show_equal(lhs, rhs, engine=eng, registry=_REG)
        except jacopy.errors.JacoPyError:
            continue
        if getattr(res, "status", "CLOSED") == "CLOSED":
            out.append(p)
    return out


def _sum(label, rng, body):
    return IndexedSum(FrameIndex(label), rng, body)


# ---- labels ---------------------------------------------------------------------------------------------------


def test_an_integer_has_one_label_however_it_is_written():
    assert kronecker_delta("s", 1) == kronecker_delta("s", "1") == kronecker_delta("s", Integer(1))
    assert kronecker_delta(1, "1") is _ONE
    e = frame("e")
    assert e.field(1) == e.field("1") == e.field(Integer(1))
    assert _sum("s", (1, 2), _C) == _sum("s", ("1", Integer(2)), _C)


@pytest.mark.parametrize("label", ["01", "+1", " 1", "1 ", "1.0", "１", "²", "٣", "-0", "1e3", ".5", "", " "])
def test_a_spelling_of_a_number_that_is_not_the_integer_is_refused(label):
    with pytest.raises(ValueError):
        kronecker_delta("s", label)
    with pytest.raises(ValueError):
        frame("e").field(label)


@pytest.mark.parametrize("label", ["1_2", "1a", "-a", "0x1", "−1", " a", "a "])
def test_a_label_that_starts_like_a_number_or_carries_space_is_refused(label):
    """Fix round 10, item 5 (c): the design refuses every label that starts with a digit, a sign or a point and
    every label with white space around it; the first implementation refused only full number spellings, and
    ``"1_2"``, ``"1a"`` and ``"-a"`` stood in the list of names below."""
    with pytest.raises(ValueError):
        kronecker_delta("s", label)
    with pytest.raises(ValueError):
        frame("e").field(label)


@pytest.mark.parametrize("label", ["a", "a1", "a_2", "a-b", "μ", "a'"])
def test_a_label_that_is_not_a_number_is_a_name(label):
    from jacopy.core.index import index_label

    assert index_label(label).name == label and not index_label(label).is_position
    assert frame("e", bundle=TangentBundle(dim=2)).field(label).index == label  # no position: never refused


@pytest.mark.parametrize("label", [True, 1.0, (1, 2), None])
def test_a_value_that_is_not_a_label_is_refused(label):
    with pytest.raises(TypeError):
        kronecker_delta("s", label)


def test_a_negative_integer_is_an_integer_label_that_no_frame_holds():
    # gate r9 S-b: -1 was read as a symbolic name, and a name is an index of the frame
    e2 = frame("e", bundle=TangentBundle(dim=2))
    assert _closed(_sum("s", e2, kronecker_delta("s", -1)), _ONE) == []
    assert _closed(_sum("s", e2, kronecker_delta("s", "-1")), _ONE) == []
    e1 = frame("e", bundle=TangentBundle(dim=1))
    assert _closed(_sum("s", e1, Sum(kronecker_delta("s", 1), kronecker_delta("s", -1))), Integer(2)) == []
    assert _closed(_sum("s", frame("e"), kronecker_delta("s", -1)), _ONE) == []  # a rank that is not declared, too
    with pytest.raises(ValueError, match="index"):
        e2.field(-1)


def test_the_dummy_of_a_sum_is_a_name():
    # an integer is a constant, not a variable (the gate r9 adversary bound the label "2")
    with pytest.raises(ValueError, match="dummy"):
        _sum("2", (0,), kronecker_delta("s", 2))
    with pytest.raises(ValueError, match="dummy"):
        frame_sum(frame("e"), 2, _C)


# ---- ranges ---------------------------------------------------------------------------------------------------


def test_an_explicit_range_holds_the_labels_its_elements_name():
    # gate r9 S-c: elements that were not str or int were dropped and the range read as empty
    for rng in ((Integer(1), Integer(2)), (Integer(1),), (FrameIndex("a"),), frozenset({Integer(1)})):
        assert _closed(_sum("s", rng, _C), _ZERO) == [], rng
    assert _sum("s", (Integer(1), Integer(2)), _C) == _sum("s", (1, 2), _C)
    assert _sum("s", (FrameIndex("a"),), _C) == _sum("s", ("a",), _C)
    # the empty explicit range is the empty sum
    assert _closed(_sum("s", (), _C), _ZERO) == list(PATHS)
    assert _closed(_sum("s", frozenset(), _C), _ZERO) == list(PATHS)


@pytest.mark.parametrize("rng", [(True,), (1.0,), ((1, 2),), (None,), ("01",)])
def test_a_range_element_that_is_not_a_label_is_refused(rng):
    with pytest.raises((TypeError, ValueError)):
        _sum("s", rng, _C)


@pytest.mark.parametrize("rng", [(1, "1"), (1, Integer(1)), ("a", FrameIndex("a")), frozenset({1, "1"})])
def test_a_repeated_label_is_refused_however_it_is_written(rng):
    with pytest.raises(ValueError, match="repeats a label"):
        _sum("s", rng, _C)


def test_an_integer_that_an_explicit_range_does_not_list_is_not_in_it():
    one_two = (1, 2)
    assert _closed(_sum("s", one_two, kronecker_delta("s", 2)), _ONE) == list(PATHS)
    assert _closed(_sum("s", one_two, kronecker_delta("s", 3)), _ONE) == []
    assert _closed(_sum("s", one_two, kronecker_delta("s", "c")), _ONE) == []  # a name that is not listed: undecided


# ---- the frame's index base -----------------------------------------------------------------------------------


def test_a_frame_declares_its_index_base_and_the_default_is_one():
    e3 = frame("e", bundle=TangentBundle(dim=3))
    assert e3.index_base == 1 and e3.dual().index_base == 1
    z3 = frame("e", bundle=TangentBundle(dim=3), index_base=0)
    assert z3.index_base == 0 and z3 != e3 and z3.dual().dual() == z3
    for fr, inside, outside in ((e3, (1, 2, 3), (0, 4, -1)), (z3, (0, 1, 2), (3, -1))):
        for k in inside:
            fr.field(k), fr.dual().field(k)
        for k in outside:
            with pytest.raises(ValueError, match="index_base"):
                fr.field(k)
            with pytest.raises(ValueError, match="index_base"):
                fr.dual().field(k)
    assert e3.field(1) != z3.field(1)  # two frames: the first vector of one, the second of the other
    fr = frame("e")  # no declared rank: a position from the base on builds (an index under a requirement)
    fr.field(7), fr.field(1)
    # below the base the frame has no position whatever its rank: refused when built, as on a declared rank
    # (the chef's ruling, point 12; this row first asserted that fr.field(0) builds)
    with pytest.raises(ValueError, match="index_base"):
        fr.field(0)


def test_the_components_of_a_frame_refuse_a_position_it_does_not_have():
    e2 = frame("e", bundle=TangentBundle(dim=2))
    nabla, g = jacopy.connection(), MA.metric("g")
    MA.connection_coefficient(nabla, e2, 1, 2, "a")
    MA.inverse_metric_component(g, e2, 2, "s")
    anholonomy_coefficient(e2, 1, 1, 2)
    e2.pairing(2, 1)
    for build in (lambda: MA.connection_coefficient(nabla, e2, 3, 1, 1),
                  lambda: MA.connection_coefficient(nabla, e2, 1, 0, 1),
                  lambda: MA.inverse_metric_component(g, e2, 3, "s"),
                  lambda: anholonomy_coefficient(e2, 1, 2, 3),
                  lambda: e2.pairing(0, 1)):
        with pytest.raises(ValueError, match="index_base"):
            build()


def test_every_node_built_on_a_frame_carries_its_index_base():
    # the index base is an identity field of the frame: its fields and coefficients are told apart by it, keep it
    # through an index substitution and a pickle, and are owned by their own frame only
    import pickle

    from jacopy.packages.poisson import poisson_structure
    from jacopy.packages.poisson.tilde import tilde_anholonomy_coefficient

    nabla, g = jacopy.connection(), MA.metric("g")
    P = poisson_structure("theta")
    builders = (
        lambda fr: fr.field("a"),
        lambda fr: fr.dual().field("a"),
        lambda fr: MA.connection_coefficient(nabla, fr, "a", "b", "c"),
        lambda fr: MA.connection_form(nabla, fr, "a", "b"),
        lambda fr: MA.inverse_metric_component(g, fr, "a", "b"),
        lambda fr: MA.nonmetricity_form(nabla, g, fr, "a", "b"),
        lambda fr: anholonomy_coefficient(fr, "c", "a", "b"),
        lambda fr: tilde_anholonomy_coefficient(P, fr, "a", "b", "c"),
    )
    one, zero = frame("e"), frame("e", index_base=0)
    for build in builders:
        x, y = build(one), build(zero)
        assert x != y and hash(x) != hash(y), x
        assert pickle.loads(pickle.dumps(y)) == y
        owner = zero.dual() if type(y).__name__ == "CoframeField" else zero
        other = one.dual() if type(y).__name__ == "CoframeField" else one
        assert owner.owns(y) and not other.owns(y), y
        renamed = y.substitute_atom(FrameIndex("a"), FrameIndex("t"))
        if renamed is not y:  # the classes that rename their labels keep the frame they belong to
            assert owner.owns(renamed) and not other.owns(renamed), y


def test_a_position_is_in_a_frame_of_known_rank_when_it_is_one_of_its_positions():
    # the textbook user (labels 1 … n) on a frame of declared rank: the rows gate r9 MK lost at k = n
    e3 = frame("e", bundle=TangentBundle(dim=3))
    al = lambda k: jacopy.pairing(_ALPHA, e3.field(k))  # noqa: E731
    assert _closed(frame_sum(e3, "s", Product(kronecker_delta("s", 3), e3.field("s"))), e3.field(3)) == list(PATHS)
    assert _closed(frame_sum(e3, "s", Product(kronecker_delta("s", 3), al("s"))), al(3)) == list(PATHS)
    assert _closed(frame_sum(e3, "s", kronecker_delta("s", 1)), _ONE) == list(PATHS)
    # 0 and 4 are no positions of it: nothing is contracted
    assert _closed(frame_sum(e3, "s", kronecker_delta("s", 0)), _ONE) == []
    assert _closed(frame_sum(e3, "s", kronecker_delta("s", 4)), _ONE) == []
    z3 = frame("e", bundle=TangentBundle(dim=3), index_base=0)
    assert _closed(frame_sum(z3, "s", kronecker_delta("s", 0)), _ONE) == list(PATHS)
    assert _closed(frame_sum(z3, "s", kronecker_delta("s", 3)), _ONE) == []


def test_a_position_of_a_frame_of_undeclared_rank_is_an_index_under_a_requirement():
    # rank unknown: position 2 is an index exactly when the rank is at least 2. The round first left this open
    # ("undecided"); by the chef's ruling on the round's point (a) it closes under that requirement, which the
    # result lists (tests/test_contract_index_rank.py holds the rule's own tests). Below the base nothing changes.
    e = frame("e")
    assert _closed(frame_sum(e, "s", kronecker_delta("s", 2)), _ONE) == list(PATHS)
    listed = prove(frame_sum(e, "s", kronecker_delta("s", 2)), _ONE, engine=MA.metric_affine_engine(registry=_REG),
                   registry=_REG).requires
    assert [a.name for a in listed if a.kind == "index" and a.name.startswith("2 is an index of the frame e")]
    assert _closed(frame_sum(e, "s", kronecker_delta("s", 0)), _ONE) == []
    assert _closed(frame_sum(e, "s", kronecker_delta("s", "c")), _ONE) == list(PATHS)


def test_two_frames_of_one_bundle_share_an_index_set_only_with_one_base():
    b2 = TangentBundle(dim=2)
    e, k, z = frame("e", bundle=b2), frame("k", bundle=b2), frame("z", bundle=b2, index_base=0)
    inner = lambda rng: _sum("s", rng, kronecker_delta("s", "c"))  # noqa: E731
    assert _closed(_sum("c", k, inner(e)), _sum("c", k, _ONE)) == list(PATHS)
    assert _closed(_sum("c", k.dual(), inner(e)), _sum("c", k.dual(), _ONE)) == list(PATHS)
    assert _closed(_sum("c", z, inner(e)), _sum("c", z, _ONE)) == []  # {0, 1} is not inside {1, 2}
    # an explicit range against the frame's positions
    assert _closed(_sum("c", (1, 2), inner(e)), _sum("c", (1, 2), _ONE)) == list(PATHS)
    assert _closed(_sum("c", (0, 1), inner(e)), _sum("c", (0, 1), _ONE)) == []
    assert _closed(_sum("c", e, inner((1, 2))), _sum("c", e, _ONE)) == list(PATHS)
    assert _closed(_sum("c", e, inner((1,))), _sum("c", e, _ONE)) == []
    h3 = frame("h", bundle=Bundle("B", dim=3))
    assert _closed(_sum("c", h3, inner(e)), _sum("c", h3, _ONE)) == []


# ---- one judgment for every contraction -----------------------------------------------------------------------


def test_the_inverse_metric_contraction_asks_the_same_membership():
    # gate r9 MK K-1: Σ_s g^{3s} g_{s3} = 1 closed on a frame where Σ_s δ^s_3 α(e_s) = α(e_3) did not
    g = MA.metric("g")
    e3 = frame("e", bundle=TangentBundle(dim=3))
    contraction = lambda fr, rng, a, b: _sum("s", rng, Product(  # noqa: E731
        MA.inverse_metric_component(g, fr, a, "s"), g(fr.field("s"), fr.field(b))))
    assert _closed(contraction(e3, e3, 3, 3), _ONE) == list(PATHS)
    assert _closed(contraction(e3, e3, 3, 1), kronecker_delta(3, 1)) == list(PATHS)
    assert _closed(contraction(e3, e3, "a", "b"), kronecker_delta("a", "b")) == list(PATHS)
    # gate r9 MK K-2: an explicit range that lists every position of the frame is the frame's index set
    assert _closed(contraction(e3, (1, 2, 3), 1, 3), kronecker_delta(1, 3)) == list(PATHS)
    assert _closed(contraction(e3, (1, 2), 1, 2), kronecker_delta(1, 2)) == []  # a part of it is not
    e = frame("e")  # rank not declared: a tuple is not known to be all of it
    assert _closed(contraction(e, (1, 2, 3), "a", "b"), kronecker_delta("a", "b")) == []
    assert _closed(contraction(e, e, "a", "b"), kronecker_delta("a", "b")) == list(PATHS)
    # a position of a frame of undeclared rank is judged here as in the Kronecker contraction: an index under a
    # requirement from the base on (the chef's ruling on the round's point (a); was: undecided), none below it
    assert _closed(contraction(e, e, 2, 2), _ONE) == list(PATHS)
    with pytest.raises(ValueError, match="index_base"):  # point 12: g^{0 s} on a base-1 frame is refused when built
        contraction(e, e, 0, 0)


def test_component_input_enumerates_the_frame_s_positions():
    e2 = frame("e", bundle=TangentBundle(dim=2))
    data = MA.ComponentInput(e2, dim=2, metric=MA.metric("g"), total=True)
    data.set_metric(1, 1, 1)
    data.set_metric(2, 2, _F)
    with pytest.raises(ValueError, match="index_base"):
        data.set_metric(0, 0, 1)
    z2 = frame("e", bundle=TangentBundle(dim=2), index_base=0)
    zero_based = MA.ComponentInput(z2, dim=2, metric=MA.metric("g"), total=True)
    zero_based.set_metric(0, 0, 1)
    with pytest.raises(ValueError, match="index_base"):
        zero_based.set_metric(2, 2, 1)


def test_membership_has_one_judge():
    import jacopy.central.calculus.indexed_rules as rules
    import jacopy.core.index as index

    for gone in ("range_holds", "range_within", "_listed", "_free_label_in", "_empty_range"):
        assert not hasattr(rules, gone), gone
    for name in ("member", "subset", "empty", "index_label", "index_range"):
        assert callable(getattr(index, name)), name
