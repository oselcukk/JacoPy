"""``max_steps`` means one thing, and a CLOSED result never counts above it (K-SAG F26 core round, mk-A3).

``prove(f+0, 0+f, max_steps=1)`` was CLOSED with the budget record ``2/1 steps``: the record counted the steps of
the transcript (the gate step, the simplifier's pass steps, the right-hand side's steps read backwards), while the
documentation says ``max_steps`` is "the number of rule applications allowed for both sides together", and the
right-hand side always got at least one rule application even when the left had used them all.

* THE meaning (``jacopy.proof.result.Budget``): for ``prove``'s own pipeline a step is a rule application of the
  expansion engine, both sides and their difference together; the passes (simplifier, polynomial judge) are not
  rule applications. ``budget.steps`` counts exactly that.
* The limit is applied: a proof that needs more rule applications than ``max_steps`` is BUDGET; a CLOSED result
  never has ``budget.steps > budget.max_steps``.
* ``prove`` with a strategy records no ``max_steps`` on the kernel's verdict (the bound it hands the strategy is
  the strategy's own), so no record compares two meanings.
"""

from __future__ import annotations

import pytest

import jacopy as j
from jacopy.algebra.derivation import Act
from jacopy.algebra.lie_bracket_vf import LieBracketVF
from jacopy.central.tangent.tangent_expansion import tangent_engine
from jacopy.core.expr import Integer
from jacopy.proof.strategies import ExpandAndSimplify


@pytest.fixture()
def setting():
    reg = j.PropertyRegistry()
    f, h = j.functions("f h", registry=reg)
    X, Y = j.vector_fields("X Y")
    return reg, f, h, X, Y, tangent_engine(registry=reg)


def _goals(f, h, X, Y):
    nested = Act(LieBracketVF(X, LieBracketVF(X, Y)), f)
    return [
        (j.Sum(f, j.Zero), j.Sum(j.Zero, f)),
        (Act(X, j.Product(f, h)), j.Sum(j.Product(Act(X, f), h), j.Product(f, Act(X, h)))),
        (nested, nested),
        (Act(LieBracketVF(X, Y), f), j.Sum(Act(X, Act(Y, f)), j.Neg(Act(Y, Act(X, f))))),
    ]


@pytest.mark.parametrize("k", range(1, 9))
def test_a_closed_result_never_counts_above_max_steps(setting, k):
    reg, f, h, X, Y, eng = setting
    for lhs, rhs in _goals(f, h, X, Y):
        r = j.prove(lhs, rhs, registry=reg, engine=eng, max_steps=k)
        if r.status == "CLOSED":
            assert r.budget.max_steps == k and r.budget.steps <= k, (lhs, r.budget)
        else:
            assert r.status == "BUDGET" and r.budget.exhausted, (lhs, r.status)


def test_the_count_is_the_rule_applications_of_both_sides(setting):
    reg, f, _, X, Y, eng = setting
    nested = Act(LieBracketVF(X, LieBracketVF(X, Y)), f)
    full = j.prove(nested, nested, registry=reg, engine=eng)
    assert full.closed
    need = full.budget.steps
    assert need >= 2  # each side unfolds the brackets
    # exactly that many is enough; one fewer is BUDGET (the right-hand side gets no step the left did not leave)
    assert j.prove(nested, nested, registry=reg, engine=eng, max_steps=need).closed
    tight = j.prove(nested, nested, registry=reg, engine=eng, max_steps=need - 1)
    assert tight.status == "BUDGET" and tight.budget.exhausted


def test_the_passes_are_not_rule_applications(setting):
    reg, f, *_ = setting
    r = j.prove(j.Sum(f, j.Zero), j.Sum(j.Zero, f), registry=reg, max_steps=1)
    assert r.closed and r.budget.steps == 0 and len(r.chain) >= 1  # the simplifier's steps are in the transcript


def test_a_strategy_records_no_bound_of_another_meaning(setting):
    reg, f, h, X, *_ = setting
    lhs, rhs = Act(X, j.Product(f, h)), j.Sum(j.Product(Act(X, f), h), j.Product(f, Act(X, h)))
    r = j.prove(lhs, rhs, registry=reg, method=ExpandAndSimplify(), max_steps=1)
    assert r.closed and r.budget.max_steps is None


def test_the_documented_example(setting):
    reg, f, _, X, Y, eng = setting
    expr = Act(LieBracketVF(X, LieBracketVF(X, LieBracketVF(X, Y))), f)
    assert j.prove(expr, Integer(0), registry=reg, engine=eng, max_steps=1).status == "BUDGET"
    assert j.prove(expr, expr, registry=reg, engine=eng).closed
