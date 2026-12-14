"""A sum of a term that does not depend on its bound index, over an explicit range whose number of labels is known
(K-SAG F26-T fix round 10b, item 3; the acceptance audit of fix round 10, item 5: ``kt/a1`` L4, T07, T09).

``Σ_{a∈S} t = |S|·t`` when ``t`` does not mention ``a``. An explicit range is a SET of labels; how many labels it
holds is known (:func:`jacopy.core.index.count`) when

* it lists none (0: the empty sum), or exactly one label (1) — a position or a NAME: ``{c}`` has one element
  whatever ``c`` denotes;
* it lists positions only (as many as it lists: two positions are two labels).

It is NOT known when a name stands beside another label: ``(c, d)`` has one element where ``c = d`` and two
otherwise, ``(c, 1)`` likewise (``(c, c)`` cannot be written: a range lists a label once). A frame of DECLARED
rank ``n`` holds ``n`` labels (the delta object round: ``Σ_{a∈e} f = n·f``); a frame of undeclared rank, the
unrestricted and opaque ranges have no known number of labels.
"""

from __future__ import annotations

import pytest

import jacopy
import jacopy.packages.metric_affine as MA
from jacopy.algebra.derivation import Act
from jacopy.central.calculus.indexed_rules import IndexedSumLinearityDefinition
from jacopy.central.objects import functions
from jacopy.central.objects.bundle import Bundle, TangentBundle
from jacopy.central.objects.frame import FrameIndex, frame, kronecker_delta
from jacopy.core.binding import BoundVar
from jacopy.core.expr import Integer, Product, Sum
from jacopy.core.index import IndexRequirement, requirements_among
from jacopy.core.indexed_sum import IndexedSum
from jacopy.core.registry import PropertyRegistry
from jacopy.proof import certify
from jacopy.proof.result import Goal, prove
from jacopy.proof.strategies import ExpandAndSimplify
from jacopy.proof.verifier import show_equal

PATHS = ("prove", "search", "eas", "certify", "show_equal")
_REG = PropertyRegistry()
_F, _H = functions("f h", registry=_REG)
_ONE = Integer(1)
_E2 = frame("e", bundle=TangentBundle(dim=2))
_H3 = frame("h", bundle=Bundle("B", dim=3))


def _sum(label, rng, body):
    return IndexedSum(FrameIndex(label), rng, body)


def _closed(lhs, rhs):
    """The paths that close ``lhs = rhs`` on the metric-affine engine, with the index requirements of the default
    one."""
    out, requires = [], None
    for p in PATHS:
        eng = MA.metric_affine_engine(registry=_REG)
        try:
            if p == "prove":
                res = prove(lhs, rhs, engine=eng, registry=_REG)
                requires = [a.name for a in res.requires if a.kind == "index"]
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
    return out, requires


def _e(label):
    return Act(_E2.field(label), _F)


TRUE = {
    "T07 one name: Σ_{a∈(c)} 1 = 1": (_sum("a", ("c",), _ONE), _ONE),
    "one position: Σ_{a∈(2)} 1 = 1": (_sum("a", (2,), _ONE), _ONE),
    "three positions: Σ_{a∈(1,2,3)} 1 = 3": (_sum("a", (1, 2, 3), _ONE), Integer(3)),
    "a frozenset: Σ_{a∈{1,2}} f = 2f": (_sum("a", frozenset({1, 2}), _F), Product(Integer(2), _F)),
    "a term with another index: Σ_{a∈(c)} e_b(f) = e_b(f)": (_sum("a", ("c",), _e("b")), _e("b")),
    "a product: Σ_{a∈(1,2)} f·e_b(f) = 2·f·e_b(f)": (
        _sum("a", (1, 2), Product(_F, _e("b"))), Product(Integer(2), _F, _e("b"))),
    "a sum: Σ_{a∈(1,2)} (f + h) = 2f + 2h": (
        _sum("a", (1, 2), Sum(_F, _H)), Sum(Product(Integer(2), _F), Product(Integer(2), _H))),
    "T09 Σ_{c∈h3} Σ_{a∈(c)} 1 = Σ_{d∈h3} Σ_{a∈(c)} 1 (bound c, free c)": (
        _sum("c", _H3, _sum("a", ("c",), _ONE)), _sum("d", _H3, _sum("a", ("c",), _ONE))),
    "nested: Σ_{c∈(1,2)} Σ_{a∈(c)} f = 2f": (_sum("c", (1, 2), _sum("a", ("c",), _F)), Product(Integer(2), _F)),
    "the empty range: Σ_{a∈()} f = 0": (_sum("a", (), _F), Integer(0)),
}

FALSE = {
    "one name counted twice: Σ_{a∈(c)} 1 = 2": (_sum("a", ("c",), _ONE), Integer(2)),
    "two names: Σ_{a∈(c,d)} 1 = 2 (c may be d)": (_sum("a", ("c", "d"), _ONE), Integer(2)),
    "two names: Σ_{a∈(c,d)} 1 = 1 (c may differ from d)": (_sum("a", ("c", "d"), _ONE), _ONE),
    "a name beside a position: Σ_{a∈(c,1)} 1 = 2": (_sum("a", ("c", 1), _ONE), Integer(2)),
    "a name beside a position: Σ_{a∈(c,1)} f = f": (_sum("a", ("c", 1), _F), _F),
    "two positions: Σ_{a∈(1,2)} 1 = 3": (_sum("a", (1, 2), _ONE), Integer(3)),
    "two positions: Σ_{a∈(1,2)} f = f": (_sum("a", (1, 2), _F), _F),
    "a term that depends on the index: Σ_{a∈(1,2)} e_a(f) = 2·e_1(f)": (
        _sum("a", (1, 2), _e("a")), Product(Integer(2), _e(1))),
    "T09's false twin: Σ_{c∈h3} Σ_{a∈(c)} 1 = Σ_{d∈h3} Σ_{a∈(c,d)} 1": (
        _sum("c", _H3, _sum("a", ("c",), _ONE)), _sum("d", _H3, _sum("a", ("c", "d"), _ONE))),
}


@pytest.mark.parametrize("name", list(TRUE))
def test_a_constant_term_over_a_range_of_known_size_is_counted(name):
    lhs, rhs = TRUE[name]
    closed, requires = _closed(lhs, rhs)
    assert closed == list(PATHS)
    assert requires == []


@pytest.mark.parametrize("name", list(FALSE))
def test_a_false_count_closes_on_no_path(name):
    lhs, rhs = FALSE[name]
    closed, _ = _closed(lhs, rhs)
    assert closed == []


def test_the_lost_row_of_round_10_closes_under_its_requirement():
    """``kt/a1`` L4: ``Σ_{d∈h3} Σ_{a∈(c)} Σ_{s∈e2} δ^s_a = Σ_{c∈h3} Σ_{a∈(c)} 1``. On the left ``c`` is free: the
    contraction needs "c is an index of e2" and leaves ``Σ_{d∈h3} Σ_{a∈(c)} 1``; both sides count to
    ``Σ_{…∈h3} 1``. The requirement is listed; without the free ``c`` (the sum bound over ``c`` on both sides,
    ``c`` ranging over another bundle's frame) nothing closes."""
    inner = _sum("a", ("c",), _sum("s", _E2, kronecker_delta("s", "a")))
    counted = _sum("a", ("c",), _ONE)
    closed, requires = _closed(_sum("d", _H3, inner), _sum("c", _H3, counted))
    assert closed == list(PATHS)
    assert len(requires) == 1 and "c is an index of the frame e" in requires[0]
    assert _closed(_sum("c", _H3, inner), _sum("c", _H3, counted))[0] == []


@pytest.mark.parametrize("rng, expected", [
    ((), 0), ((1,), 1), (("c",), 1), ((1, 2, 3), 3), (frozenset({1, 2}), 2), (frozenset({"c"}), 1),
    (("c", "d"), None), (("c", 1), None), (frozenset({"c", 2}), None),
    (_E2, 2), (_E2.dual(), 2), (_H3, 3), (frame("e"), None), (frame("e").dual(), None), (None, None),
    (object(), None),
])
def test_the_number_of_labels_of_a_range(rng, expected):
    from jacopy.core.index import count, empty

    assert count(rng) == expected
    assert empty(rng) is (expected == 0)


def test_a_python_range_is_counted_as_the_positions_it_holds():
    from jacopy.core.index import count

    assert count(_sum("a", range(1, 4), _F).range_) == 3


def test_the_counting_step_is_a_schema_in_the_one_name_listed():
    """``Σ_{a∈(c)} f → f`` holds for every ``c``; under ``Σ_{c∈h3}`` it is recorded for the values that sum
    gives ``c``."""
    engine = MA.metric_affine_engine(registry=_REG)
    c = BoundVar("index", "c")
    _, free, _ = engine.expand_site(_sum("a", ("c",), _F))
    assert free.after == _F
    assert requirements_among(free.registry_facts) == (IndexRequirement(c, None),)
    _, bound, _ = engine.expand_site(_sum("c", _H3, _sum("a", ("c",), _F)))
    assert bound.before == _sum("a", ("c",), _F) and bound.after == _F
    assert requirements_among(bound.registry_facts) == (IndexRequirement(c, _H3),)


def test_the_rule_counts_only_where_the_number_is_known():
    rule = IndexedSumLinearityDefinition(_REG)
    assert rule.matches(_sum("a", ("c",), _F)) and rule.rewrite(_sum("a", ("c",), _F)) == _F
    assert rule.rewrite(_sum("a", (1, 2, 3), _e("b"))) == Product(Integer(3), _e("b"))
    for rng in (("c", "d"), ("c", 1), frame("e"), None):
        assert not rule.matches(_sum("a", rng, _F)), rng
        assert not rule.matches(_sum("a", rng, Product(_F, _H))), rng
    # a frame of declared rank holds as many labels as its rank
    assert rule.matches(_sum("a", _E2, _F)) and rule.rewrite(_sum("a", _E2, _F)) == Product(Integer(2), _F)
    assert rule.rewrite(_sum("a", _H3, Product(_F, _H))) == Product(Integer(3), _F, _H)
    # a term that depends on the bound index is not a constant term
    assert not rule.matches(_sum("a", (1, 2), _e("a")))
