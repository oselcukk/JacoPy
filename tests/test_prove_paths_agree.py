"""Gate 3 K-3 — every prove entry point has the same definitional rule set.

``jacopy.proof.result.prove`` ran one expansion pass and the simplifier,
without the product rule (composition / Leibniz expansion), so true
identities such as ``(h·X)(g) = h·X(g)``, ``(X∘h)(g) = X(h)·g + h·X(g)``,
``[h·X, Y](g) = h·[X,Y](g) − Y(h)·X(g)`` were RESIDUAL there and CLOSED
by ``ExpandAndSimplify`` / ``SearchStrategy``. Every entry point now
normalizes with the one pipeline; a battery of true identities closes
through each of them, and a false one through none.
"""

from __future__ import annotations

import pytest

import jacopy
from jacopy.algebra.derivation import Act
from jacopy.central.objects import functions, vector_fields
from jacopy.central.tangent.engine import tangent_engine
from jacopy.central.tangent.lie_bracket import lie_bracket
from jacopy.core.expr import Integer, Neg, Product, Sum
from jacopy.core.registry import PropertyRegistry
from jacopy.proof import ProofFailure
from jacopy.proof.result import prove as result_prove
from jacopy.proof.search import SearchStrategy
from jacopy.proof.strategies import ExpandAndSimplify
from jacopy.proof.verifier import show_equal


def _setup():
    reg = PropertyRegistry()
    g, h, k = functions("g h k", registry=reg)
    X, Y = vector_fields("X Y")
    return reg, g, h, k, X, Y, tangent_engine(registry=reg)


def _battery(g, h, k, X, Y):
    out = {
        "(h·X)(g) = h·X(g)": (Act(Product(h, X), g), Product(h, Act(X, g))),
        "(X∘h)(g) = X(h)·g + h·X(g)": (Act(Product(X, h), g), Sum(Product(Act(X, h), g), Product(h, Act(X, g)))),
        "(h·X + k·Y)(g)": (Act(Sum(Product(h, X), Product(k, Y)), g), Sum(Product(h, Act(X, g)), Product(k, Act(Y, g)))),
        "[h·X, Y](g)": (Act(lie_bracket(Product(h, X), Y), g),
                        Sum(Product(h, Act(lie_bracket(X, Y), g)), Neg(Product(Act(Y, h), Act(X, g))))),
        "[X, Y](g)": (Act(lie_bracket(X, Y), g), Sum(Act(X, Act(Y, g)), Neg(Act(Y, Act(X, g))))),
        "X(g·h)": (Act(X, Product(g, h)), Sum(Product(Act(X, g), h), Product(g, Act(X, h)))),
        "(−X)(g)": (Act(Neg(X), g), Neg(Act(X, g))),
    }
    assert list(out) == _NAMES
    return out


def _entry_points(reg, eng):
    def by_result(lhs, rhs):
        return result_prove(eng, lhs, rhs, registry=reg).status == "CLOSED"

    def by_strategy(strategy):
        def run(lhs, rhs):
            try:
                strategy.prove(lhs, rhs, registry=reg, engine=eng)
                return True
            except ProofFailure:
                return False
        return run

    def by_show_equal(lhs, rhs):
        try:
            show_equal(lhs, rhs, registry=reg, engine=eng)
            return True
        except ProofFailure:
            return False

    def by_jacopy_prove(lhs, rhs):
        try:
            jacopy.prove(lhs, rhs, registry=reg, engine=eng)
            return True
        except ProofFailure:
            return False

    return {
        "proof.result.prove": by_result,
        "ExpandAndSimplify": by_strategy(ExpandAndSimplify()),
        "SearchStrategy": by_strategy(SearchStrategy(max_depth=14, max_states=20000)),
        "show_equal": by_show_equal,
        "jacopy.prove": by_jacopy_prove,
    }


_NAMES = ["(h·X)(g) = h·X(g)", "(X∘h)(g) = X(h)·g + h·X(g)", "(h·X + k·Y)(g)", "[h·X, Y](g)", "[X, Y](g)",
          "X(g·h)", "(−X)(g)"]


@pytest.mark.parametrize("name", _NAMES)
def test_every_entry_point_closes_the_same_true_identity(name):
    reg, g, h, k, X, Y, eng = _setup()
    lhs, rhs = _battery(g, h, k, X, Y)[name]
    closed = {entry: run(lhs, rhs) for entry, run in _entry_points(reg, eng).items()}
    assert all(closed.values()), closed


def test_no_entry_point_closes_a_false_identity():
    reg, g, h, k, X, Y, eng = _setup()
    false = [
        (Act(Product(X, h), g), Product(h, Act(X, g))),        # forgets X(h)·g
        (Act(lie_bracket(X, Y), g), Sum(Act(X, Act(Y, g)), Act(Y, Act(X, g)))),
        (Act(X, Product(g, h)), Product(Act(X, g), h)),
    ]
    for lhs, rhs in false:
        closed = {entry: run(lhs, rhs) for entry, run in _entry_points(reg, eng).items()}
        assert not any(closed.values()), (lhs, closed)


def test_result_prove_keeps_its_budget_and_transcript_contract():
    from jacopy.proof.replay import chain_verdict

    reg, g, h, k, X, Y, eng = _setup()
    lhs, rhs = Act(lie_bracket(Product(h, X), Y), g), Sum(Product(h, Act(lie_bracket(X, Y), g)),
                                                           Neg(Product(Act(Y, h), Act(X, g))))
    r = result_prove(eng, lhs, rhs, registry=reg)
    assert r.status == "CLOSED" and chain_verdict(lhs, rhs, r.chain).replayed
    nested = Act(lie_bracket(X, lie_bracket(Y, X)), g)          # needs several engine rewrites
    full = result_prove(eng, nested, Integer(0), registry=reg)
    assert full.budget.steps > 1
    tight = result_prove(eng, nested, Integer(0), registry=reg, max_steps=1)
    assert tight.status == "BUDGET" and tight.budget.exhausted
