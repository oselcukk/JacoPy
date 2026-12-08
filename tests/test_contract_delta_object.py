"""The Kronecker delta as an OBJECT (K-SAG F26-T, the delta object round, part 1).

``δ^a_b = [a = b]``: what the object is, before any calculus rule and before any engine's rule set.

* identity: the delta is the delta of the UNORDERED pair of its labels. ``δ^a_b`` and ``δ^b_a`` are one object
  (equal, one hash); each is shown as written, and ``δ^a_b = δ^b_a`` needs no proof step on any engine;
* value: a position outside the range of the sum that binds the other label (an explicit range, a frame of
  declared rank, the positions below a frame's first one) and two labels two sums bind over disjoint ranges of
  positions give ``0`` at that site;
* idempotence: ``δ·δ = δ``, ``δ^n = δ`` (``n ≥ 2``), and one name opposite two different positions gives ``0``
  (:class:`~jacopy.central.calculus.indexed_rules.KroneckerDeltaIdempotenceDefinition`);
* the count: a frame of DECLARED rank ``n`` holds ``n`` labels (:func:`jacopy.core.index.count`), so
  ``Σ_{a∈e} f = n·f`` and the trace ``Σ_{a∈e} δ^a_a = n`` where the sum's linearity rule is registered; a frame
  of undeclared rank is not counted;
* the kernel's zero judgment reads a sum over an explicit range as a finite sum (``Σ_{s∈(1,3)} 0`` is ``0``);
  the unrestricted range is still not judged there;
* the atom built past the constructor (``KroneckerDelta(a, a)``) keeps its class under a renaming of its name,
  so its value is read under a binder too.

Every false twin beside a true row never closes; the verdicts do not depend on the index names (three name
sets, one of words, one in reversed text order).
"""

from __future__ import annotations

import pytest

import _delta_tables as D
from jacopy.central.calculus import indexed_rules as _rules
from jacopy.central.objects.bundle import TangentBundle
from jacopy.central.objects.frame import Frame, FrameIndex, KroneckerDelta, frame
from jacopy.central.objects.frame import kronecker_delta as kd
from jacopy.central.objects.vector_field import vector_fields
from jacopy.core.expr import Integer, Neg, One, Power, Product, Sum
from jacopy.core.index import count, empty
from jacopy.core.indexed_sum import IndexedSum
from jacopy.core.pairing import Pairing
from jacopy.proof.expansion import ExpansionEngine
from jacopy.proof.kernel.extensionality import structurally_zero
from jacopy.proof.result import prove

_NAMES = tuple(D.NAME_SETS.values())
_TWO_PATHS = ("prove", "search")
_ZERO, _ONE = D.ZERO, D.ONE
_E3 = frame("e", bundle=D.TM3)
_EX = frame("e", bundle=D.TMX)
(_X,) = vector_fields("X")


def _rows(table, engine, names, wanted):
    return [row for row in table(engine, names) if row[0] in wanted]


def _statuses(lhs, rhs, engine, names, paths=D.PATHS):
    return {p: D.verdict(lhs, rhs, engine, p, names)[0] for p in paths}


# --------------------------------------------------------------------- #
# Identity                                                              #
# --------------------------------------------------------------------- #


@pytest.mark.parametrize("names", _NAMES, ids=list(D.NAME_SETS))
def test_the_two_orders_of_the_labels_are_one_object(names):
    a, b, c, s, _t = names
    assert kd(a, b) == kd(b, a)
    assert hash(kd(a, b)) == hash(kd(b, a))
    assert kd(a, b)._key() == kd(b, a)._key()
    assert kd(a, 1) == kd(1, a) and kd(1, 2) == kd(2, 1)
    assert len({kd(a, b), kd(b, a), kd(a, c)}) == 2
    assert kd(a, b) != kd(a, c) and kd(a, 1) != kd(a, 2) and kd(a, 1) != kd(b, 1)
    # each is shown as it was written
    assert (kd(a, b).upper, kd(a, b).lower) == (a, b)
    assert (kd(b, a).upper, kd(b, a).lower) == (b, a)
    assert repr(kd(b, a)) != repr(kd(a, b))
    # the same holds for an expression that holds the delta
    T = Pairing(_E3.dual().field(s), _X)
    left = IndexedSum(FrameIndex(s), _E3, Product(kd(s, a), T))
    right = IndexedSum(FrameIndex(s), _E3, Product(kd(a, s), T))
    assert left == right and hash(left) == hash(right)


@pytest.mark.parametrize("names", _NAMES, ids=list(D.NAME_SETS))
def test_a_renaming_keeps_the_object(names):
    a, b, c, _s, _t = names
    renamed = kd(a, b).substitute_atom(FrameIndex(b), FrameIndex(c))
    assert renamed == kd(a, c) == kd(c, a)
    assert kd(a, b).substitute_atom(FrameIndex(b), FrameIndex(a)) is One  # the constructor's value
    # the atom built past the constructor is renamed to the same atom, not to its value
    raw = KroneckerDelta(a, a).substitute_atom(FrameIndex(a), FrameIndex(c))
    assert type(raw) is KroneckerDelta and (raw.upper, raw.lower) == (c, c)


@pytest.mark.parametrize("engine", list(D.ENGINES))
def test_symmetry_needs_no_step_on_any_engine(engine):
    for names in _NAMES:
        for cid, truth, label, build in _rows(D.identities, engine, names, {"B1", "B2", "B5", "B6", "B3", "B7"}):
            lhs, rhs = build()
            for path in D.PATHS:
                status, steps, _req, _ci = D.verdict(lhs, rhs, engine, path, names)
                if truth:
                    assert status == "CLOSED", (label, engine, path, names, status)
                else:
                    assert status != "CLOSED", (label, engine, path, names)
            if cid in ("B1", "B2"):
                # the two sides are one object: the default path has nothing to do
                assert D.verdict(lhs, rhs, engine, "prove", names)[1] == 0, (label, engine, names)


# --------------------------------------------------------------------- #
# Value                                                                 #
# --------------------------------------------------------------------- #

_VALUE_TRUE = {"F1", "F2", "F6", "F8", "F11"}
_VALUE_FALSE = {"F3", "F7", "F9", "F10", "F12", "F13"}
_VALUE_RISK_TRUE = {"L10"}
_VALUE_RISK_FALSE = {"L1", "L2", "L4", "L6", "L7", "L8", "L9"}


@pytest.mark.parametrize("engine", list(D.ENGINES))
def test_a_position_outside_the_range_of_the_bound_label_gives_zero(engine):
    for names in _NAMES:
        rows = (_rows(D.identities, engine, names, _VALUE_TRUE | _VALUE_FALSE)
                + _rows(D.risks, engine, names, _VALUE_RISK_TRUE | _VALUE_RISK_FALSE))
        assert len(rows) == 19
        for _cid, truth, label, build in rows:
            lhs, rhs = build()
            for path, status in _statuses(lhs, rhs, engine, names, _TWO_PATHS).items():
                if truth:
                    assert status == "CLOSED", (label, engine, path, names, status)
                else:
                    assert status != "CLOSED", (label, engine, path, names)


def test_the_value_step_is_recorded_for_the_values_of_the_ranges():
    """The step that reads the range of a binder is made for the values that binder gives its name: the delta
    alone, outside the sums, is not 0."""
    for a, b, _c, s, _t in _NAMES:
        for lhs in (kd(s, 7), kd(a, b)):
            for path in D.PATHS:
                assert D.verdict(lhs, _ZERO, "tangent", path)[0] != "CLOSED"
        inner = IndexedSum(FrameIndex(s), _E3, kd(s, 7))
        assert D.verdict(Sum(inner, kd(s, 7)), _ZERO, "tangent", "prove")[0] != "CLOSED"


# --------------------------------------------------------------------- #
# Idempotence                                                           #
# --------------------------------------------------------------------- #


def _idempotence_engine():
    return ExpansionEngine([_rules.KroneckerDeltaIdempotenceDefinition(D.REG)], registry=D.REG)


def _closes_by_idempotence(lhs, rhs, method="expand"):
    return prove(lhs, rhs, engine=_idempotence_engine(), registry=D.REG, method=method).status == "CLOSED"


@pytest.mark.parametrize("names", _NAMES, ids=list(D.NAME_SETS))
@pytest.mark.parametrize("method", ("expand", "search"))
def test_the_delta_is_idempotent(names, method):
    for cid, truth, label, build in _rows(D.identities, "default", names,
                                           {"C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8", "C9", "C10"}):
        lhs, rhs = build()
        assert _closes_by_idempotence(lhs, rhs, method) is truth, (cid, label, names, method)


@pytest.mark.parametrize("names", _NAMES, ids=list(D.NAME_SETS))
def test_idempotence_brings_two_deltas_together_only_past_functions(names):
    a, b, _c, s, _t = names
    rule = _rules.KroneckerDeltaIdempotenceDefinition(D.REG)
    T = Pairing(_E3.dual().field(s), _X)  # a function
    past_function = Product(kd(a, b), T, kd(b, a))
    past_field = Product(kd(a, b), _X, kd(a, b))  # the vector field acts on what stands to its right
    assert rule._pair(past_function) == (0, 2, 1)
    assert rule._pair(past_field) is None
    assert rule._pair(Product(kd(a, 1), T, kd(2, a))) == (0, 2, 0)
    assert rule._pair(Product(kd(a, 1), _X, kd(a, 2))) is None
    # the other factors of the product stay as they stand
    assert rule.rewrite(past_function) == Product(kd(a, b), T)
    assert rule.rewrite(Product(kd(a, 1), T, kd(2, a))) == Product(_ZERO, T)
    assert rule.rewrite(Product(kd(a, 1), kd(a, 2))) == _ZERO
    assert rule.rewrite(Power(kd(a, b), Integer(5))) == kd(a, b)
    # no pair: one position opposite two names, two names opposite two names, a negative power
    assert rule._pair(Product(kd(1, a), kd(1, b))) is None
    assert rule._pair(Product(kd(a, b), kd(a, s))) is None
    assert not rule._power(Power(kd(a, b), Integer(-1))) and not rule._power(Power(kd(a, b), Integer(1)))
    assert _closes_by_idempotence(Product(kd(a, 1), T, kd(2, a)), _ZERO)
    # the inverse of a delta is no delta: δ·δ⁻¹ is the kernel's (a conditional statement), not this rule's
    assert rule._pair(Product(kd(a, b), Power(kd(a, b), Integer(-1)))) is None


# --------------------------------------------------------------------- #
# The count                                                             #
# --------------------------------------------------------------------- #


def test_a_frame_of_declared_rank_is_counted():
    assert count(_E3) == 3 and count(_E3.dual()) == 3
    assert count(Frame("e", bundle=D.TM3, index_base=0)) == 3
    assert count(frame("h", bundle=TangentBundle(dim=1))) == 1
    assert count(D.E_FRAME) == 3
    assert count(_EX) is None and count(_EX.dual()) is None and count(D.E_FRAME_X) is None
    assert not empty(_E3) and not empty(_EX)


_COUNT_TRUE = {"D1", "D3", "D9", "I3", "I11", "F14"}
_COUNT_FALSE = {"D2", "D4", "D10", "I4", "I10"}
_COUNT_RISK_TRUE = {"M1", "M2", "M4", "M8"}
_COUNT_RISK_FALSE = {"M3", "M7", "M9"}
#: the engines that hold the sum's linearity rule and the contraction before the rules are registered centrally
_SUM_ENGINES = ("metric_affine", "modified", "e_cartan", "admissible")


@pytest.mark.parametrize("engine", _SUM_ENGINES)
def test_a_sum_over_a_frame_of_declared_rank_is_counted(engine):
    for names in _NAMES:
        rows = (_rows(D.identities, engine, names, _COUNT_TRUE | _COUNT_FALSE)
                + _rows(D.risks, engine, names, _COUNT_RISK_TRUE | _COUNT_RISK_FALSE))
        assert len(rows) == 18
        for _cid, truth, label, build in rows:
            lhs, rhs = build()
            for path, status in _statuses(lhs, rhs, engine, names).items():
                if truth:
                    assert status == "CLOSED", (label, engine, path, names, status)
                else:
                    assert status != "CLOSED", (label, engine, path, names)


# --------------------------------------------------------------------- #
# The kernel's zero judgment                                            #
# --------------------------------------------------------------------- #


@pytest.mark.parametrize("names", _NAMES, ids=list(D.NAME_SETS))
def test_the_kernel_reads_a_sum_over_an_explicit_range_as_a_finite_sum(names):
    _a, b, _c, s, _t = names
    dummy = FrameIndex(s)
    for range_ in ((1, 3), (), (2,), frozenset({1, 2}), (b, 3), _E3, _E3.dual(), _EX):
        assert structurally_zero(IndexedSum(dummy, range_, _ZERO), D.REG, "function"), range_
        assert structurally_zero(Neg(IndexedSum(dummy, range_, IndexedSum(FrameIndex(b), (1, 2), _ZERO))),
                                 D.REG, "function"), range_
        assert not structurally_zero(IndexedSum(dummy, range_, _ONE), D.REG, "function"), range_
    # the unrestricted range and an opaque range are not judged by the kernel
    assert not structurally_zero(IndexedSum(dummy, None, _ZERO), D.REG, "function")
    assert not structurally_zero(IndexedSum(dummy, object(), _ZERO), D.REG, "function")


@pytest.mark.parametrize("engine", list(D.ENGINES))
def test_a_sum_of_zeros_over_an_explicit_range_closes_on_every_engine(engine):
    for names in _NAMES:
        for _cid, truth, label, build in _rows(D.identities, engine, names, {"G1", "G2", "G3", "G7"}):
            lhs, rhs = build()
            for path, status in _statuses(lhs, rhs, engine, names).items():
                if truth:
                    assert status == "CLOSED", (label, engine, path, names, status)
                else:
                    assert status != "CLOSED", (label, engine, path, names)


# --------------------------------------------------------------------- #
# The atom built past the constructor, under a binder                   #
# --------------------------------------------------------------------- #


@pytest.mark.parametrize("engine", _SUM_ENGINES)
def test_the_atom_built_past_the_constructor_has_its_value_under_a_binder(engine):
    fr = D.context(engine)[0]
    for a, _b, _c, _s, _t in _NAMES:
        for range_ in (fr, (1, 2, 3)):
            lhs = IndexedSum(FrameIndex(a), range_, KroneckerDelta(a, a))
            for path in D.PATHS:
                assert D.verdict(lhs, Integer(3), engine, path)[0] == "CLOSED", (engine, path, a, range_)
                assert D.verdict(lhs, Integer(2), engine, path)[0] != "CLOSED", (engine, path, a, range_)
