"""Range membership is read from the label's binder and from the frame's rank (K-SAG F26-T fix round 8, item 3;
gate r8 adversary S4, mathematics gate S-1 and M-1).

``Σ_{s∈I} δ^s_c F(s)`` is ``F(c)`` when c is in I. Round 7 read membership from the spelling of c: a frame "held
every label" and an explicit tuple held the labels it listed. Two failures followed:

* a frame of known rank held positions it does not have: on ``TangentBundle(dim=1)`` (one position)
  ``Σ_s (δ^s_1 + δ^s_2) = 2`` closed (adversary S4), although ``[j=1] + [j=2] ≤ 1``;
* a label bound by an OUTER sum was judged by its spelling, not by its binder: ``Σ_{c∈h} Σ_{s∈e} δ^s_c = Σ_{c∈h} 1``
  closed for frames e, h of two bundles (false when rank h > rank e; mathematics gate S-1), while
  ``Σ_{c∈(1,2)} Σ_{s∈(1,2)} δ^s_c = Σ_{c∈(1,2)} 1`` (true) stopped closing (M-1).

The rule now asks: a label bound by an enclosing sum is in I when its binder's range is contained in I (the same
frame, a frame or coframe of the same bundle, a tuple listing a subset); a frame of another bundle decides
nothing (the sum stays as written); a free integer label is a position of a frame of known rank when it is one of
its positions (0 … rank−1, the positions ComponentInput and the model checker enumerate); a free symbolic label is
an index of the frame (the free-index convention). A tuple range is a set of labels: a repeated label is refused
at construction; ``range(0)`` is empty.
"""

from __future__ import annotations

import pytest

import jacopy
from jacopy.central.objects import functions
from jacopy.central.objects.bundle import Bundle, TangentBundle
from jacopy.central.objects.frame import FrameIndex, frame, kronecker_delta
from jacopy.core.expr import Integer, Product, Sum
from jacopy.core.indexed_sum import IndexedSum
from jacopy.core.registry import PropertyRegistry
from jacopy.algebra.derivation import Act
from jacopy.packages.metric_affine.metric_affine_expansion import metric_affine_engine
from jacopy.proof import certify
from jacopy.proof.result import Goal, prove
from jacopy.proof.strategies import ExpandAndSimplify
from jacopy.proof.verifier import show_equal

PATHS = ("prove", "search", "eas", "certify", "show_equal")
_REG = PropertyRegistry()
(_F,) = functions("f", registry=_REG)


def _closed(lhs, rhs):
    eng = metric_affine_engine(registry=_REG)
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


def test_a_frame_of_known_rank_holds_its_positions_only():
    # adversary S4: one position, two distinct integer labels
    F = frame("e", bundle=TangentBundle(dim=1))
    body = Sum(kronecker_delta("s", "1"), kronecker_delta("s", "2"))
    assert _closed(_sum("s", F, body), Integer(2)) == []
    assert _closed(_sum("s", F.dual(), body), Integer(2)) == []
    # a position the frame has, and a symbolic label (the free-index convention)
    F2 = frame("e", bundle=TangentBundle(dim=2))
    assert _closed(_sum("s", F2, kronecker_delta("s", "1")), Integer(1)) == list(PATHS)
    assert _closed(_sum("s", F2, kronecker_delta("s", "c")), Integer(1)) == list(PATHS)
    assert _closed(_sum("s", F2, kronecker_delta("s", "5")), Integer(1)) == []


def test_a_label_bound_over_a_frame_of_another_bundle_does_not_contract():
    # mathematics gate S-1 (X1, X2, C4, C5): c runs over h, the inner sum over e
    e2, h3 = frame("e", bundle=TangentBundle(dim=2)), frame("h", bundle=Bundle("B", dim=3))
    one = Integer(1)
    inner = _sum("s", e2, kronecker_delta("s", "c"))
    assert _closed(_sum("c", h3, inner), _sum("c", h3, one)) == []
    e, h = frame("e"), frame("h", bundle=Bundle("B"))
    assert _closed(_sum("c", h, _sum("s", e, kronecker_delta("s", "c"))), _sum("c", h, one)) == []
    lhs = _sum("c", h, _sum("s", e, Product(kronecker_delta("s", "c"), Act(e.field("s"), _F))))
    assert _closed(lhs, _sum("c", h, Act(e.field("c"), _F))) == []


def test_a_label_bound_over_the_same_range_contracts():
    # mathematics gate M-1 (D1, X7) and the controls X4, X5 (frames of one bundle)
    one = Integer(1)
    t = ("1", "2")
    assert _closed(_sum("c", t, _sum("s", t, kronecker_delta("s", "c"))), _sum("c", t, one)) == list(PATHS)
    e, f = frame("e", bundle=TangentBundle(dim=2)), frame("f", bundle=TangentBundle(dim=2))
    assert _closed(_sum("c", f, _sum("s", e, kronecker_delta("s", "c"))), _sum("c", f, one)) == list(PATHS)
    assert _closed(_sum("c", e, _sum("s", e, kronecker_delta("s", "c"))), _sum("c", e, one)) == list(PATHS)
    # a binder range not contained in the inner one: false (2 versus 3), stays open
    assert _closed(_sum("c", ("1", "2", "3"), _sum("s", t, kronecker_delta("s", "c"))),
                   _sum("c", ("1", "2", "3"), one)) == []


def test_a_step_about_a_free_label_is_not_replayed_under_a_binder_of_another_range():
    # the chain proving Σ_{s∈e} δ^s_c = 1 for a FREE c (an index of e by convention) replayed inside Σ_{c∈h}:
    # the replay substitutes a step under a binder that captures its free label only when the step was made under
    # that binder (ProofStep.scope)
    e2, h3 = frame("e", bundle=TangentBundle(dim=2)), frame("h", bundle=Bundle("B", dim=3))
    eng = metric_affine_engine(registry=_REG)
    inner = _sum("s", e2, kronecker_delta("s", "c"))
    free = prove(inner, Integer(1), engine=eng, registry=_REG)
    assert free.status == "CLOSED"
    joined = certify(Goal(_sum("c", h3, inner), _sum("c", h3, Integer(1))), free.chain, registry=_REG, engine=eng)
    assert joined.status != "CLOSED"


def test_a_range_is_a_set_of_labels():
    with pytest.raises(ValueError, match="repeats a label"):
        IndexedSum(FrameIndex("s"), ("2", "2"), kronecker_delta("s", "2"))
    with pytest.raises(ValueError, match="repeats a label"):
        IndexedSum(FrameIndex("s"), (2, "2"), kronecker_delta("s", "2"))
    # range(0) is empty: its sum is 0
    assert _closed(_sum("s", range(0), Act(frame("e").field("s"), _F)), Integer(0)) == list(PATHS)


def test_a_tuple_range_is_shown_and_the_empty_sum_is_named():
    # gate r8 MK K-1: the verdict depends on the range, the text must show it
    from jacopy.display.latex import to_latex

    assert repr(_sum("s", ("1", "2"), kronecker_delta("s", "1"))).count("∈(1,2)") == 1
    assert "∈()" in repr(_sum("s", (), kronecker_delta("s", "1")))
    assert "\\in" in to_latex(_sum("s", ("1", "2"), kronecker_delta("s", "1")))
    eng = metric_affine_engine(registry=_REG)
    res = prove(_sum("s", (), Act(frame("e").field("s"), _F)), Integer(0), engine=eng, registry=_REG)
    assert res.status == "CLOSED" and "empty sum" in str(res)
