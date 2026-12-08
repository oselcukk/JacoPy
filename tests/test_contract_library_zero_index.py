"""THE library zero judgment never rests on the free-index convention (K-SAG F26-T, the delta object round).

The judgment (:func:`jacopy.proof.result.library_reading`) reads the base of a power through the library's
normal form of it, at no site, and its reads are no requirement. Its engine is the tangent engine, which holds
the Kronecker contraction since this round; the contraction ``Σ_{s∈e} δ^s_c → 1`` takes a name ``c`` that no
enclosing sum binds for an index of the frame ``e`` and records that as a requirement of its step. The
judgment dropped the requirement and read ``X = Σ_{s∈e} δ^s_c`` as the number ``1`` and ``D = X − 1`` as ``0``,
whatever ``c`` is where the base stands:

* a TRUE statement was refused: ``Σ_{c∈h} D·D⁻¹ = Σ_{c∈h} 1`` for a frame ``h`` whose first position is ``3``
  (``D = −1`` at every member) was ``INVALID``, "the library's normal form of it is 0";
* ``X·X⁻¹ = 1`` closed by the search with no record at all (``X`` is ``0`` where ``c`` is no index of ``e``);
* ``D·D⁻¹ = 1`` and ``Σ_{c∈(m,4)} D·D⁻¹ = Σ 1`` were ``INVALID`` on a hypothesis the verdict did not state.

The contract: a normalization step that rests on a hypothesis about an index the base leaves free — a free name
taken for an index of a frame, a position taken for an index of a frame of undeclared rank — shows no number;
the base is read as it stands (the refusal the proving engine's zero query makes for the same reason). What
the labels and the sums of the base decide by themselves is still read: ``Σ_{s∈e} δ^s_3`` is ``0`` for a frame of
rank 2, ``Σ_{s∈e} δ^s_1`` is ``1``.
"""

from __future__ import annotations

import pytest

import jacopy.packages.metric_affine as MA
from jacopy.central.objects import Bundle
from jacopy.central.objects.bundle import TangentBundle
from jacopy.central.objects.frame import FrameIndex, frame
from jacopy.central.objects.frame import kronecker_delta as kd
from jacopy.central.tangent.tangent_expansion import tangent_engine
from jacopy.core.expr import Integer, Power, Product, Sum
from jacopy.core.indexed_sum import IndexedSum
from jacopy.core.registry import PropertyRegistry
from jacopy.proof.expansion import default_engine
from jacopy.proof.result import inverse_base_zero, library_reading, prove

_REG = PropertyRegistry()
_E2 = frame("e", bundle=TangentBundle(dim=2))
_EX = frame("e", bundle=TangentBundle())
#: a frame whose first position is 3: no position of it is an index of the frame e of rank 2
_H_FROM_3 = frame("h", bundle=Bundle("B"), index_base=3)
_ONE, _M1 = Integer(1), Integer(-1)
ENGINES = {
    "tangent": lambda: tangent_engine(registry=_REG),
    "metric_affine": lambda: MA.metric_affine_engine(registry=_REG),
    "default": lambda: default_engine(registry=_REG),
}
#: (the summed name of the base, the name the base leaves free, a second free name)
NAMES = (("s", "c", "m"), ("kedi", "kopek", "kus"), ("z", "y", "x"))


def _sum(label, range_, body):
    return IndexedSum(FrameIndex(label), range_, body)


def _inv(base):
    return Power(base, _M1)


def _x(s, c, fr=_E2):
    return _sum(s, fr, kd(s, c))


def _d(s, c, fr=_E2):
    return Sum(_x(s, c, fr), _M1)


def _cells(lhs, rhs):
    """``{engine:method: (status, closes_if?, records the result states)}``."""
    out = {}
    for en, build in ENGINES.items():
        for method in ("expand", "search"):
            res = prove(lhs, rhs, engine=build(), registry=_REG, method=method)
            stated = any(a.kind == "index" or "nonzero" in a.name for a in res.requires) or bool(res.closes_if)
            out[f"{en}:{method}"] = (res.status, bool(res.closes_if), stated)
    return out


@pytest.mark.parametrize("names", NAMES, ids=lambda n: n[0])
def test_a_true_statement_is_not_refused(names):
    s, c, _m = names
    D = _d(s, c)
    lhs, rhs = _sum(c, _H_FROM_3, Product(D, _inv(D))), _sum(c, _H_FROM_3, _ONE)
    for cell, (status, closes_if, _stated) in _cells(lhs, rhs).items():
        # the members are not enumerated (the rank is not declared): open, under the condition of the family
        assert (status, closes_if) == ("RESIDUAL", True), (cell, status)


@pytest.mark.parametrize("names", NAMES, ids=lambda n: n[0])
def test_nothing_closes_without_stating_what_it_rests_on(names):
    s, c, _m = names
    X = _x(s, c)
    for cell, (status, _closes_if, stated) in _cells(Product(X, _inv(X)), _ONE).items():
        assert status != "INVALID", cell
        assert stated, (cell, status)  # a condition it closes under, or the index requirement / nonzero record
        assert status == "RESIDUAL", (cell, status)


@pytest.mark.parametrize("names", NAMES, ids=lambda n: n[0])
def test_no_goal_is_refused_on_the_convention(names):
    s, c, m = names
    D = _d(s, c)
    goals = {
        "D·D⁻¹ = 1": (Product(D, _inv(D)), _ONE),
        "Σ_{c∈(m,4)} D·D⁻¹ = Σ 1": (_sum(c, (m, 4), Product(D, _inv(D))), _sum(c, (m, 4), _ONE)),
        "Σ_c D·D⁻¹ = Σ_c 1 (no range)": (_sum(c, None, Product(D, _inv(D))), _sum(c, None, _ONE)),
    }
    for label, (lhs, rhs) in goals.items():
        for cell, (status, _closes_if, _stated) in _cells(lhs, rhs).items():
            assert status == "RESIDUAL", (label, cell, status)


@pytest.mark.parametrize("names", NAMES, ids=lambda n: n[0])
def test_what_the_labels_decide_is_still_read(names):
    s, c, _m = names
    D, X = _d(s, c), _x(s, c)
    # c over positions outside the frame: every delta is 0, D is −1, X is 0
    for range_ in ((3,), (3, 4)):
        closed = _cells(_sum(c, range_, Product(D, _inv(D))), _sum(c, range_, _ONE))
        assert {v[:2] for v in closed.values()} == {("CLOSED", False)}, (range_, closed)
        refused = _cells(_sum(c, range_, Product(X, _inv(X))), _sum(c, range_, _ONE))
        assert {v[0] for v in refused.values()} == {"INVALID"}, (range_, refused)
    # c over the frame itself: D is 0 at every member
    refused = _cells(_sum(c, _E2, Product(D, _inv(D))), _sum(c, _E2, _ONE))
    assert {v[0] for v in refused.values()} == {"INVALID"}, refused


@pytest.mark.parametrize("names", NAMES, ids=lambda n: n[0])
def test_the_reading_itself(names):
    s, c, _m = names
    # a free name: nothing is read
    assert library_reading(_x(s, c), _REG).kind == "symbolic"
    assert library_reading(_d(s, c), _REG).kind == "symbolic"
    assert inverse_base_zero(_d(s, c), _REG) is None
    # positions the frame's declared rank decides
    one = library_reading(_x(s, 1), _REG)
    assert (one.kind, one.value) == ("exact", 1)
    zero = library_reading(_x(s, 3), _REG)
    assert (zero.kind, zero.value) == ("exact", 0)
    assert inverse_base_zero(_x(s, 3), _REG) is not None
    assert inverse_base_zero(Sum(_x(s, 2), _M1), _REG) is not None
    # a frame of undeclared rank: its first position is an index of it; a later one only if the rank reaches it
    first = library_reading(_x(s, 1, _EX), _REG)
    assert (first.kind, first.value) == ("exact", 1)
    assert library_reading(_x(s, 2, _EX), _REG).kind == "symbolic"
    # a name a sum of the base itself binds is no free name of the base
    inner = _sum(c, (1, 2), _x(s, c))
    two = library_reading(inner, _REG)
    assert (two.kind, two.value) == ("exact", 2)
