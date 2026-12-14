"""K-SAG lane A, J-512 (f) — a verdict must not depend on the NAMES.

The bracket-orientation rule turns ``[Y1, Y]`` into ``−[Y, Y1]``; in
operator position ``Act(−A, x)`` was distributed by ``product_rule``
only, so ``jacopy.proof.result.prove`` (expansion + simplify, no
product rule) closed ``[X,Y](f) = X(Yf) − Y(Xf)`` with names X, Y and
left a residual with Y1, Y. Linearity of application in the operator is
one definitional rule (``ActOverSumOpDefinition``): sums, negations,
the zero operator and ℝ-constant multiples.
"""

from __future__ import annotations

import random

import pytest

import jacopy
from jacopy.algebra.derivation import Act
from jacopy.central.objects import functions, vector_fields
from jacopy.central.tangent.engine import tangent_engine
from jacopy.central.tangent.lie_bracket import lie_bracket
from jacopy.core.expr import Integer, Neg, Product, Rational, Sum, Symbol
from jacopy.core.properties import Scalar
from jacopy.core.registry import PropertyRegistry
from jacopy.proof import ExpandAndSimplify, ExpansionEngine
from jacopy.proof.expansion import ActOverSumOpDefinition
from jacopy.proof.registry_facts import registry_context
from jacopy.proof.result import prove as result_prove


def _identities(A, B, C, f, g):
    """Commutator identities, each as (lhs, rhs)."""
    return [
        (Act(lie_bracket(A, B), f), Sum(Act(A, Act(B, f)), Neg(Act(B, Act(A, f))))),
        (Act(lie_bracket(A, B), f), Neg(Act(lie_bracket(B, A), f))),
        (Act(Sum(lie_bracket(A, B), lie_bracket(B, A)), f), Integer(0)),
        (Act(lie_bracket(A, lie_bracket(B, C)), f),
         Sum(Act(A, Act(lie_bracket(B, C), f)), Neg(Act(lie_bracket(B, C), Act(A, f))))),
        (Act(lie_bracket(A, Product(g, B)), f),
         Sum(Product(Act(A, g), Act(B, f)), Product(g, Act(lie_bracket(A, B), f)))),
    ]


def _setup(names):
    reg = PropertyRegistry()
    f, g = functions("f g", registry=reg)
    A, B, C = vector_fields(names)
    return reg, f, g, A, B, C


@pytest.mark.parametrize("names", ["X Y Z", "Y1 Y Z", "Y X Z"])
def test_the_reported_case_closes_on_both_paths(names):
    reg, f, g, A, B, C = _setup(names)
    lhs, rhs = _identities(A, B, C, f, g)[0]
    eng = tangent_engine(registry=reg)
    assert result_prove(lhs, rhs, engine=eng, registry=reg).status == "CLOSED"
    assert jacopy.prove(lhs, rhs, registry=reg, engine=eng, method=ExpandAndSimplify()).closed


def _name(rng):
    return rng.choice("XYZUVWabc") + rng.choice(["", "1", "2", "₀", "'"])


@pytest.mark.parametrize("seed", range(12))
def test_renaming_does_not_change_a_verdict(seed):
    rng = random.Random(seed)
    names = []
    while len(names) < 3:
        n = _name(rng)
        if n not in names:
            names.append(n)
    verdicts = []
    for trial in (["X", "Y", "Z"], names):
        reg, f, g, A, B, C = _setup(" ".join(trial))
        eng = tangent_engine(registry=reg)
        verdicts.append([result_prove(l, r, engine=eng, registry=reg).status for l, r in _identities(A, B, C, f, g)])
    assert verdicts[0] == verdicts[1], (names, verdicts)
    # the first four close on this path; the last needs the product rule
    # (result.prove runs expansion + simplify only) — whatever the names
    assert verdicts[0][:4] == ["CLOSED"] * 4, verdicts


def test_every_operator_wrapper_is_distributed():
    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    X, Y = vector_fields("X Y")
    c, k = Symbol("c"), Symbol("k")
    reg.declare(c, Scalar())
    rule = ActOverSumOpDefinition()
    with registry_context(reg):
        cases = {
            Act(Sum(X, Y), f): Sum(Act(X, f), Act(Y, f)),
            Act(Neg(X), f): Neg(Act(X, f)),
            Act(Integer(0), f): Integer(0),
            Act(Product(Integer(2), X), f): Product(Integer(2), Act(X, f)),
            Act(Product(X, Rational(1, 2)), f): Product(Rational(1, 2), Act(X, f)),
            Act(Product(c, X), f): Product(c, Act(X, f)),
        }
        for site, want in cases.items():
            assert rule.matches(site), site
            assert rule.rewrite(site) == want, site
        # not linearity: a function coefficient, a composition, an undeclared symbol;
        # a zero multiple is the typed-zero judgment's (tests/test_typed_zero_absorption.py)
        for site in (Act(Product(f, X), f), Act(Product(X, Y), f), Act(Product(k, X), f), Act(X, f),
                     Act(Product(Integer(0), X), f), Act(Product(X, Integer(0)), f)):
            assert not rule.matches(site), site


def test_the_scalar_answer_is_a_hypothesis_of_the_step():
    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    (X,) = vector_fields("X")
    c = Symbol("c")
    reg.declare(c, Scalar())
    with registry_context(reg):
        _, step = ExpansionEngine([ActOverSumOpDefinition()]).expand_once(Act(Product(c, X), f))
    assert step is not None and any(fact.expr == c for fact in step.registry_facts)
