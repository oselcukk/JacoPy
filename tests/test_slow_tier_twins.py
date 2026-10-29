"""Fast twins of slow-tier tests (``tests/slow_tier.txt``).

A test moves to the slow tier only when nothing it catches is lost in the fast tier. Where a slow
test was the only one to catch a recorded wrong fix, or ran source lines no fast-tier test runs, a
twin here asserts the same claim on a small instance, so the fast tier still goes red.
"""

import pytest

from jacopy.algebra.derivation import Act
from jacopy.central.objects import forms
from jacopy.core.expr import Integer, Neg
from jacopy.core.multi_eval import MultiEval
from jacopy.core.pairing import Pairing
from jacopy.core.registry import PropertyRegistry
from jacopy.proof.result import prove
from jacopy.proof.theorems import Theorem

Z = Integer(0)


@pytest.fixture(scope="module")
def palais_cycle():
    """The citation cycle of ``test_contract_one_kernel.py::
    test_an_exhausted_budget_is_budget_whatever_the_transcript``: the Palais formula
    ``(d m)(u,u) = -m([u,u])`` of C's own d, cited backwards next to the engine that unrolls it."""
    from jacopy.central.algebroid import algebroid, algebroid_engine
    from jacopy.central.algebroid.calculus import algebroid_calculus
    from jacopy.central.objects import Bundle
    from jacopy.proof.theorems import TheoremDefinition

    reg = PropertyRegistry()
    C = algebroid("C", Bundle("C"), declare=("leibniz",))
    (u,) = C.sections("u")
    (m,) = forms("m", degree=1, bundle=C.bundle)
    node = MultiEval(Act(algebroid_calculus(C).d, m), u, u, slot_kind="vector")
    target = Neg(Pairing(m, C.bracket(u, u)))
    r2 = prove(node, target, engine=algebroid_engine(C, registry=reg), registry=reg)
    assert r2.closed, r2.reason
    t2 = Theorem("t2", "d_C(m)(u,u) = -m([u,u])", node, target, r2.chain).with_structural_requires(reg)

    def cycle(max_steps):
        eng = algebroid_engine(C, registry=reg)
        eng.register(TheoremDefinition(t2, reverse=True))
        return prove(target, Z, engine=eng, registry=reg, max_steps=max_steps)

    return cycle


@pytest.mark.parametrize("max_steps", [8, 32])
def test_a_small_exhausted_budget_is_budget(palais_cycle, max_steps):
    res = palais_cycle(max_steps)
    assert res.status == "BUDGET" and not res.closed, res.reason


@pytest.mark.parametrize("max_steps", [8, 32])
def test_a_small_exhausted_budget_is_budget_whatever_the_shape_judgment(palais_cycle, max_steps, monkeypatch):
    """Twin of the slow test's second half (its 1024-step budget, ~80 s): the kernel says BUDGET
    before it judges the shape of a transcript that stopped short (the shape judgment is made to
    raise; judged first, the budget would become a RESIDUAL)."""
    import jacopy.proof.result as result

    def deep(*a, **k):
        raise RecursionError("maximum recursion depth exceeded")

    monkeypatch.setattr(result, "chain_shape", deep)
    res = palais_cycle(max_steps)
    assert res.status == "BUDGET" and not res.closed, res.reason
