"""The component engine asks what the delta and a contracted sum ARE before the data set's own rules (K-SAG
F26-T, the delta object round, part 4).

``ComponentInput.evaluate`` layers three rules of the data set — unroll a sum over the declared frame,
substitute the given components, "both labels are concrete basis positions" — before the package engine's
rules. Two of them are assumptions of the data set (their firing is recorded as one), and they came before the
rules that hold whatever the data set says:

* ``δ^1_2 = 0`` closed with the record "concrete basis positions" although the delta of two positions is 0
  with no assumption at all;
* a sum that contracts against a delta (``Σ_s δ^s_a·T(s)``) or against the inverse metric
  (``Σ_s g^{as} g(e_s, e_b)``) was unrolled first: the contraction never fired and the unrolled sum stayed.

The contract: the value rule of the delta, the Kronecker contraction and the inverse-metric contraction of the
base engine stand before the data set's three rules; nothing else of the order changes, the base engine is not
mutated and no rule is added to it or held twice.
"""

from __future__ import annotations

import pytest

import _delta_tables as D
import jacopy.packages.metric_affine as MA
from jacopy.central.calculus.indexed_rules import KroneckerContractionDefinition, KroneckerDeltaValueDefinition
from jacopy.central.objects.frame import FrameIndex, frame
from jacopy.central.objects.frame import kronecker_delta as kd
from jacopy.core.expr import Integer, Product
from jacopy.core.indexed_sum import IndexedSum
from jacopy.core.pairing import Pairing
from jacopy.packages.metric_affine.component_workflow import (
    ComponentInput,
    ConcreteDeltaDefinition,
    IndexedSumUnrollDefinition,
    SubstituteComponentsDefinition,
)
from jacopy.packages.metric_affine.metric import MetricInverseContractionDefinition
from jacopy.proof.expansion import ExpansionEngine
from jacopy.proof.result import prove

_E3 = frame("e", bundle=D.TM3)
_G = MA.metric("g", bundle=D.TM3)
_DEFINITIONAL = (KroneckerDeltaValueDefinition, KroneckerContractionDefinition, MetricInverseContractionDefinition)
_DATA_SET = (IndexedSumUnrollDefinition, SubstituteComponentsDefinition, ConcreteDeltaDefinition)
_NAMES = tuple(D.NAME_SETS.values())


def _component_engine():
    return D.ENGINES["component"]()


def _sum(label, body):
    return IndexedSum(FrameIndex(label), _E3, body)


def _T(label):
    return Pairing(_E3.dual().field(label), D.X)


def test_the_definitional_rules_stand_before_the_data_sets_rules():
    kinds = [type(d) for d in _component_engine().definitions]
    for cls in (*_DEFINITIONAL, *_DATA_SET):
        assert kinds.count(cls) == 1, (cls.__name__, kinds.count(cls))
    assert max(kinds.index(c) for c in _DEFINITIONAL) < min(kinds.index(c) for c in _DATA_SET)
    assert kinds[:6] == [*_DEFINITIONAL, *_DATA_SET]
    # the rest is the package engine's own order
    base = [type(d) for d in MA.metric_affine_engine(registry=D.REG).definitions]
    assert kinds[6:] == [c for c in base if c not in _DEFINITIONAL]


def test_the_base_engine_is_not_mutated_and_gains_no_rule():
    data = ComponentInput(_E3)
    base = MA.metric_affine_engine(registry=D.REG)
    before = list(base.definitions)
    assert data.evaluate(kd(1, 2), registry=D.REG, engine=base) == D.ZERO
    assert list(base.definitions) == before and all(a is b for a, b in zip(base.definitions, before))
    # an engine that holds none of the three rules is given none
    bare = ExpansionEngine([], registry=D.REG)
    assert data.evaluate(kd("a", "b"), registry=D.REG, engine=bare) == kd("a", "b")
    assert list(bare.definitions) == []


def test_the_delta_of_two_positions_is_zero_with_no_assumption():
    for lhs in (kd(1, 2), kd(3, 1), kd(1, 5)):
        for method in ("expand", "search"):
            res = prove(lhs, D.ZERO, engine=_component_engine(), registry=D.REG, method=method)
            assert res.status == "CLOSED", (lhs, method)
            assert not any("concrete basis positions" in a.name for a in res.requires), (lhs, method)
            assert "Kronecker delta of fixed labels" in res.chain.steps[0].rule
        assert prove(lhs, D.ONE, engine=_component_engine(), registry=D.REG).status != "CLOSED"


@pytest.mark.parametrize("names", _NAMES, ids=list(D.NAME_SETS))
def test_a_contraction_fires_before_the_sum_is_unrolled(names):
    a, b, _c, s, _t = names
    data = ComponentInput(_E3)
    contracted = _sum(s, Product(kd(s, a), _T(s)))
    assert data.evaluate(contracted, registry=D.REG) == _T(a)
    assert data.evaluate(_sum(s, Product(_T(s), kd(b, s))), registry=D.REG) == _T(b)
    inverse = _sum(s, Product(MA.inverse_metric_component(_G, _E3, a, s), _G(_E3.field(s), _E3.field(b))))
    assert data.evaluate(inverse, registry=D.REG) == kd(a, b)
    at_positions = _sum(s, Product(MA.inverse_metric_component(_G, _E3, 1, s), _G(_E3.field(s), _E3.field(2))))
    assert data.evaluate(at_positions, registry=D.REG) == D.ZERO
    # a sum that contracts against nothing is unrolled, as before
    unrolled = data.evaluate(_sum(s, _T(s)), registry=D.REG)
    assert not isinstance(unrolled, IndexedSum) and unrolled != _T(a)


@pytest.mark.parametrize("names", _NAMES, ids=list(D.NAME_SETS))
def test_the_contractions_close_on_the_expanding_path(names):
    wanted = {"E1": True, "E2": False, "E3": True, "E7": True, "E9": True, "E13": True, "E14": False,
              "E17": True, "E4": True, "E5": False}
    rows = [row for row in D.identities("component", names) if row[0] in wanted]
    assert len(rows) == len(wanted)
    for cid, truth, label, build in rows:
        lhs, rhs = build()
        for path in ("prove", "search"):
            status = D.verdict(lhs, rhs, "component", path, names)[0]
            assert (status == "CLOSED") is truth, (cid, label, path, names, status)


def test_a_false_twin_of_the_inverse_metric_contraction_does_not_close():
    s = "s"
    inverse = _sum(s, Product(MA.inverse_metric_component(_G, _E3, 1, s), _G(_E3.field(s), _E3.field(2))))
    for method in ("expand", "search"):
        assert prove(inverse, D.ZERO, engine=_component_engine(), registry=D.REG, method=method).status == "CLOSED"
        assert prove(inverse, D.ONE, engine=_component_engine(), registry=D.REG, method=method).status != "CLOSED"
    same = _sum(s, Product(MA.inverse_metric_component(_G, _E3, 2, s), _G(_E3.field(s), _E3.field(2))))
    assert prove(same, D.ONE, engine=_component_engine(), registry=D.REG).status == "CLOSED"
    assert prove(same, Integer(0), engine=_component_engine(), registry=D.REG).status != "CLOSED"
