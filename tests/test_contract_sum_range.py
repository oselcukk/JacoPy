"""A finite sum reads its RANGE (K-SAG F26-T fix round 7, gate r7 adversary S4).

``Σ_{s∈R} δ^s_b F(s)`` is ``F(b)`` when ``b`` is in ``R`` and ``0`` when it is
not; the empty sum is ``0``. The Kronecker contraction used to substitute
``b`` for the bound index whatever the range: over the explicit range
``("1",)`` it closed ``Σ_s δ^s_2 = 1`` (the only summand is ``δ^1_2 = 0``),
and over the empty range it closed ``Σ_s δ^s_2 = 1`` (an empty sum is 0).

Three kinds of range: a frame (every index label of the frame is in it), an
explicit tuple of labels (a label is in it when it is listed), and a label
whose membership the tuple does not decide (a symbolic index next to listed
positions: the sum is left as it is, neither ``F(b)`` nor ``0``).
"""

from __future__ import annotations

import pytest

import jacopy
from jacopy.algebra.derivation import Act
from jacopy.central.objects import functions
from jacopy.central.objects.frame import FrameIndex, frame, kronecker_delta
from jacopy.core.expr import Integer, Neg, Product
from jacopy.core.indexed_sum import IndexedSum
from jacopy.core.registry import PropertyRegistry
from jacopy.packages.metric_affine.metric_affine_expansion import metric_affine_engine
from jacopy.proof import certify
from jacopy.proof.result import Goal, prove
from jacopy.proof.strategies import ExpandAndSimplify
from jacopy.proof.verifier import show_equal

PATHS = ("prove", "search", "eas", "certify", "show_equal")
_ONE, _ZERO = Integer(1), Integer(0)
_E = frame("e")
_REG = PropertyRegistry()
_F, _C = functions("f c", registry=_REG)


def _run(path, lhs, rhs, eng, reg):
    try:
        if path == "prove":
            return prove(lhs, rhs, engine=eng, registry=reg)
        if path == "search":
            return prove(lhs, rhs, engine=eng, registry=reg, method="search", prefer="shortest")
        if path == "eas":
            return prove(lhs, rhs, engine=eng, registry=reg, method=ExpandAndSimplify())
        if path == "certify":
            chain = ExpandAndSimplify().prove(lhs, rhs, registry=reg, engine=eng)
            return certify(Goal(lhs, rhs), chain, registry=reg, engine=eng)
        return show_equal(lhs, rhs, engine=eng, registry=reg)
    except jacopy.errors.JacoPyError:
        return None


def _closed(lhs, rhs):
    reg = _REG
    eng = metric_affine_engine(registry=reg)
    return [p for p in PATHS
            if (lambda r: r is not None and getattr(r, "status", "CLOSED") == "CLOSED")(_run(p, lhs, rhs, eng, reg))]


def _sum(rng, body):
    return IndexedSum(FrameIndex("s"), rng, body)


# --- an explicit tuple of labels -------------------------------------------------------------------------


@pytest.mark.parametrize("rng", [(), ("1",), (0, 1)], ids=["empty", "one-label", "int-labels"])
def test_a_delta_of_a_label_outside_the_range_does_not_contract(rng):
    # the adversary's rows: Σ_{s∈R} δ^s_2 = 1 with 2 not in R (the empty range included)
    assert _closed(_sum(rng, kronecker_delta("s", "2")), _ONE) == []
    assert _closed(_sum(rng, Product(kronecker_delta("s", "2"), _E.field("s"))), _E.field("2")) == []
    assert _closed(_sum(rng, Neg(kronecker_delta("s", "2"))), Neg(_ONE)) == []


@pytest.mark.parametrize("rng", [("1", "2"), ("2",), (1, 2)], ids=["two-labels", "the-label", "int-labels"])
def test_a_delta_of_a_label_in_the_range_contracts(rng):
    assert _closed(_sum(rng, kronecker_delta("s", "2")), _ONE) == list(PATHS)
    assert _closed(_sum(rng, Product(kronecker_delta("s", "2"), _E.field("s"))), _E.field("2")) == list(PATHS)
    assert _closed(_sum(rng, Product(_C, kronecker_delta("s", "2"))), _C) == list(PATHS)


def test_the_empty_sum_is_zero():
    for body in (kronecker_delta("s", "2"), Act(_E.field("s"), _F), _C):
        assert _closed(_sum((), body), _ZERO) == list(PATHS)


# --- a label whose membership the range does not decide --------------------------------------------------


def test_a_symbolic_label_beside_listed_labels_is_left_alone():
    node = _sum(("1", "2"), kronecker_delta("s", "c"))
    assert _closed(node, _ONE) == []
    assert _closed(node, _ZERO) == []


# --- a frame: every index label of the frame is in it ----------------------------------------------------


def test_a_frame_range_contracts_every_label():
    assert _closed(_sum(_E, kronecker_delta("s", "c")), _ONE) == list(PATHS)
    assert _closed(_sum(_E, Product(kronecker_delta("s", "c"), _E.field("s"))), _E.field("c")) == list(PATHS)
    assert _closed(_sum(_E, Product(kronecker_delta("s", "c"), _E.field("s"))), _E.field("d")) == []
