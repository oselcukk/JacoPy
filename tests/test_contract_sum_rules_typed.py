"""The rules of the indexed sum fire on typed sites only, and the contraction leaves a conditional family alone
(K-SAG F26-T, the delta object round, part 2).

The sum's linearity rule and the Kronecker contraction are about to be registered in EVERY engine. Two things
they did not ask while only the metric-affine family held them:

* positive typing (ratchet R-7): a library rule fires only on a typed site
  (:func:`jacopy.proof.kernel.extensionality.typed_site`). The two rules were listed as exempt ("structural");
  held by every engine they meet untyped bodies (``Σ_{j∈(3,4)} ⟨e^1, e^2⟩``, ``Σ_{c∈()} 0⁻¹``). They ask now,
  and so does the idempotence rule;
* ``Σ_s δ^s_c·t(s) = t(c)`` reads ``t`` at ONE member. A ``t`` that holds a power defined only where its base
  is nonzero, the base depending on ``s``, makes the sum a family with a condition on every member
  (``Σ_{c∈(1,n)} δ^1_c·(δ^1_c)⁻¹``): the contraction read one member, dropped the other members' conditions and
  parted from the cancellation by which the other engines close the goal (the metric-affine engine closed it
  by search and not by expansion). The contraction does not fire there.
"""

from __future__ import annotations

import pytest

import jacopy.packages.metric_affine as MA
from jacopy.central.calculus.indexed_rules import (
    IndexedSumLinearityDefinition,
    KroneckerContractionDefinition,
    KroneckerDeltaIdempotenceDefinition,
)
from jacopy.central.objects import functions
from jacopy.central.objects.bundle import TangentBundle
from jacopy.central.objects.frame import FrameIndex, frame
from jacopy.central.objects.frame import kronecker_delta as kd
from jacopy.central.objects.vector_field import vector_fields
from jacopy.central.tangent.tangent_expansion import tangent_engine
from jacopy.core.expr import Integer, Power, Product, Sum
from jacopy.core.indexed_sum import IndexedSum
from jacopy.core.pairing import Pairing
from jacopy.core.registry import PropertyRegistry
from jacopy.proof.expansion import default_engine
from jacopy.proof.registry_facts import registry_context
from jacopy.proof.result import prove
from test_contract_rule_typing import ALLOWED, asks_typed_site

_REG = PropertyRegistry()
(_F,) = functions("f", registry=_REG)
(_X,) = vector_fields("X")
_E3 = frame("e", bundle=TangentBundle(dim=3))
_EX = frame("e", bundle=TangentBundle())
_ZERO, _ONE = Integer(0), Integer(1)
#: a pairing of two 1-forms: no kind (an untyped body)
_UNTYPED = Pairing(_E3.dual().field(1), _E3.dual().field(2))
_DUMMIES = ("j", "kedi", "z")
ENGINES = {
    "tangent": lambda: tangent_engine(registry=_REG),
    "metric_affine": lambda: MA.metric_affine_engine(registry=_REG),
    "default": lambda: default_engine(registry=_REG),
}


def _sum(label, range_, body):
    return IndexedSum(FrameIndex(label), range_, body)


def _T(label):
    return Pairing(_E3.dual().field(label), _X)


def test_the_three_rules_ask_the_typed_site_question():
    for cls in (IndexedSumLinearityDefinition, KroneckerContractionDefinition, KroneckerDeltaIdempotenceDefinition):
        assert asks_typed_site(cls), cls
        assert f"{cls.__module__}.{cls.__qualname__}" not in ALLOWED, cls


def _sum_rule_fired(expr):
    """The name of the sum rule (linearity or contraction) that fires at the root of ``expr`` on the
    metric-affine engine, or ``None``."""
    with registry_context(_REG):
        for cls, make in ((IndexedSumLinearityDefinition, lambda: IndexedSumLinearityDefinition(_REG)),
                          (KroneckerContractionDefinition, KroneckerContractionDefinition)):
            if make().matches(expr):
                return cls.__name__
    return None


@pytest.mark.parametrize("j", _DUMMIES)
def test_a_sum_rule_does_not_fire_on_an_untyped_site(j):
    untyped = {
        "a counted body": _sum(j, (3, 4), _UNTYPED),
        "a sum body": _sum(j, (3, 4), Sum(_F, _UNTYPED)),
        "a zero factor": _sum(j, (3, 4), Product(_ZERO, _UNTYPED)),
        "the empty range": _sum(j, (), _UNTYPED),
        "an undefined power": _sum(j, (3, 4), Power(_ZERO, Integer(-1))),
        "a contraction": _sum(j, (3, 4), Product(kd(j, 3), _UNTYPED)),
    }
    for label, expr in untyped.items():
        assert _sum_rule_fired(expr) is None, label
    typed = {
        "a counted body": _sum(j, (3, 4), _F),
        "a sum body": _sum(j, (3, 4), Sum(_F, _T(j))),
        "the empty range": _sum(j, (), _T(j)),
        "a contraction": _sum(j, (3, 4), Product(kd(j, 3), _T(j))),
    }
    for label, expr in typed.items():
        assert _sum_rule_fired(expr) is not None, label


@pytest.mark.parametrize("j", _DUMMIES)
def test_the_untyped_sum_is_not_rewritten_by_the_engine(j):
    eng = MA.metric_affine_engine(registry=_REG)
    with registry_context(_REG):
        for expr in (_sum(j, (3, 4), _UNTYPED), _sum(j, (), _UNTYPED), _sum(j, (3, 4), Product(kd(j, 3), _UNTYPED))):
            out = eng.expand_site(expr)
            assert out is None or out[1] is None, (expr, out)
        fired = eng.expand_site(_sum(j, (3, 4), _F))
        assert fired is not None and fired[1].after == Product(Integer(2), _F)


# --------------------------------------------------------------------- #
# The contraction and a conditional family                              #
# --------------------------------------------------------------------- #


def _family(c, range_):
    return _sum(c, range_, Product(kd(1, c), Power(kd(1, c), Integer(-1))))


@pytest.mark.parametrize("c", _DUMMIES)
def test_the_contraction_leaves_a_conditional_family(c):
    rule = KroneckerContractionDefinition()
    with registry_context(_REG):
        for range_ in ((1, "n"), (1, 2), None, _E3, _EX):
            assert rule._delta_split(_family(c, range_)) is None, range_
        # a negative power of another factor that depends on the bound index: a condition on every member too
        assert rule._delta_split(_sum(c, _E3, Product(kd(c, 2), Power(_T(c), Integer(-1))))) is None
        # a natural power, and a power that does not depend on the bound index, are no condition on the members
        assert rule._delta_split(_sum(c, _E3, Product(kd(c, 2), Power(_T(c), Integer(2))))) is not None
        assert rule._delta_split(_sum(c, _E3, Product(kd(c, 2), _T(c), Power(_F, Integer(-1))))) is not None


def _cell(lhs, rhs, engine, method):
    res = prove(lhs, rhs, engine=ENGINES[engine](), registry=_REG, method=method)
    return res.status, bool(res.closes_if), any("nonzero" in a.name for a in res.requires)


@pytest.mark.parametrize("engine", list(ENGINES))
@pytest.mark.parametrize("method", ("expand", "search"))
@pytest.mark.parametrize("c", _DUMMIES)
def test_the_family_closes_alike_on_every_engine_and_path(engine, method, c):
    # Σ_{c∈(1,n)} δ^1_c·(δ^1_c)⁻¹ = Σ_{c∈(1,n)} 1: closed under the recorded condition of its members
    assert _cell(_family(c, (1, "n")), _sum(c, (1, "n"), _ONE), engine, method) == ("CLOSED", False, True)
    # no range, a frame of undeclared rank: the members are not known; the goal stays open with its condition
    for range_ in (None, _EX):
        status, closes_if, _record = _cell(_family(c, range_), _sum(c, range_, _ONE), engine, method)
        assert (status, closes_if) == ("RESIDUAL", True), (range_, status, closes_if)
    # a member whose delta is 0 (c = 2): the inverse is undefined there
    for range_ in ((2,), (1, 2)):
        assert _cell(_family(c, range_), _sum(c, range_, _ONE), engine, method)[0] == "INVALID", range_


@pytest.mark.parametrize("c", _DUMMIES)
def test_the_contraction_still_reads_a_natural_power(c):
    lhs = _sum(c, _E3, Product(kd(c, 2), Power(_T(c), Integer(2))))
    for method in ("expand", "search"):
        res = prove(lhs, Power(_T(2), Integer(2)), engine=ENGINES["metric_affine"](), registry=_REG, method=method)
        assert res.status == "CLOSED", method
        res = prove(lhs, Power(_T(1), Integer(2)), engine=ENGINES["metric_affine"](), registry=_REG, method=method)
        assert res.status != "CLOSED", method
