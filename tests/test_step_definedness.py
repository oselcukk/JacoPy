"""Step definedness in THE proof kernel (K-SAG F25-6 pilot P1, design section
5; F25G5 G5-3 = K2 S-2 = T1 K-4; ratchet R-21).

``certify`` judges every step's ends (children and side steps included) like
the goal: a power born and dissolved on the way — ``f^(−1/2)`` inside
``X(√f)·√f = ½X(f)`` — contributes its condition (``f > 0``) to the proof's
``requires`` through the step-definedness step; an intermediate object shown
undefined makes the result RESIDUAL (the goal may hold; the chain passes
through no object).
"""
from __future__ import annotations

import pytest

from jacopy.algebra.derivation import Act
from jacopy.core.expr import Integer, Neg, Power, Product, Rational, Sum
from jacopy.core.registry import PropertyRegistry
from jacopy.proof import certify, prove
from jacopy.proof.chain import ProofChain
from jacopy.proof.result import Goal, STEP_DEFINEDNESS_KEY
from jacopy.proof.step import ProofStep

H = Rational(1, 2)


@pytest.fixture
def env():
    from jacopy.central.objects import functions, vector_fields
    from jacopy.central.tangent.tangent_expansion import tangent_engine

    reg = PropertyRegistry()
    f, g, k = functions("f g k", registry=reg)
    (X,) = vector_fields("X")
    return dict(reg=reg, f=f, g=g, k=k, X=X, eng=tangent_engine(registry=reg))


def _conditions(res):
    return sorted({a.name for a in res.requires if "is defined only" in a.name})


def _steps(res):
    return [s for s in res.chain.steps]


@pytest.mark.parametrize("form", ["product", "two", "difference"])
def test_g5_3_the_derivative_of_a_root_records_the_lowered_power(env, form):
    X, f = env["X"], env["f"]
    r = Power(f, H)
    lhs, rhs = {"product": (Product(Act(X, r), r), Product(H, Act(X, f))),
                "two": (Product(Integer(2), r, Act(X, r)), Act(X, f)),
                "difference": (Sum(Act(X, r), Neg(Act(X, r))), Integer(0))}[form]
    res = prove(lhs, rhs, engine=env["eng"], registry=env["reg"])
    assert res.status == "CLOSED", (res.status, res.reason)
    conds = _conditions(res)
    assert any("f > 0" in c and "f**-1/2" in c.replace("(-1/2)", "-1/2") for c in conds), conds
    # the condition is carried by the chain: the step-definedness step or the product-rule pass
    carried = [s for s in _steps(res) if any("f > 0" in str(x) for x in s.registry_facts)]
    assert carried, [s.rule for s in _steps(res)]


def test_an_undefined_intermediate_object_is_residual(env):
    f, g = env["f"], env["g"]
    zi = Power(Integer(0), Integer(-1))
    for mid in (Product(f, zi, Power(zi, Integer(-1))), Product(f, Power(Sum(g, Neg(g)), Integer(-1)), Sum(g, Neg(g)))):
        chain = ProofChain([ProofStep(f, mid, rule="hand"), ProofStep(mid, f, rule="hand")])
        res = certify(Goal(f, f), chain, registry=env["reg"])
        assert res.status == "RESIDUAL", (mid, res.status)
        assert "step 1 holds" in res.reason and "undefined" in res.reason and "no object" in res.reason, res.reason
    # the inner undefined power is named first: 0^(-1) inside (0^(-1))^(-1)
    mid = Product(f, Power(zi, Integer(-1)))
    res = certify(Goal(f, f), ProofChain([ProofStep(f, mid, rule="hand"), ProofStep(mid, f, rule="hand")]),
                  registry=env["reg"])
    assert "holds (0**-1)," in res.reason, res.reason


def test_a_conditional_intermediate_power_reaches_requires(env):
    f, g = env["f"], env["g"]
    mid = Product(f, Power(g, Integer(-1)), g)
    chain = ProofChain([ProofStep(f, mid, rule="hand"), ProofStep(mid, f, rule="hand")])
    res = certify(Goal(f, f), chain, registry=env["reg"])
    assert any("g is nonzero (invertible)" in a.name for a in res.requires), [a.name for a in res.requires]
    steps = _steps(res)
    assert steps[0].rule.startswith("step definedness") and steps[0].before == steps[0].after == f
    # sealing the same chain again adds no second step-definedness step
    again = certify(Goal(f, f), res.chain, registry=env["reg"])
    assert sum(1 for s in _steps(again) if s.rule.startswith("step definedness")) == 1
    assert sum(1 for s in _steps(again) if getattr(s, "key", None) == STEP_DEFINEDNESS_KEY) <= 1


def test_children_and_side_steps_are_judged(env):
    f, g = env["f"], env["g"]
    bad = Product(f, Power(Integer(0), Integer(-1)))
    parent = ProofStep(f, f, rule="hand")
    parent.add_child(ProofStep(f, bad, rule="hand-child"))
    res = certify(Goal(f, f), ProofChain([parent]), registry=env["reg"])
    assert res.status == "RESIDUAL" and "step 1.1 holds" in res.reason, res.reason
    side = ProofStep(g, bad, rule="hand-side")
    res = certify(Goal(f, f), ProofChain([ProofStep(f, f, rule="hand")]), registry=env["reg"], side_steps=[side])
    assert res.status == "RESIDUAL" and "holds" in res.reason, res.reason


def test_a_goal_without_powers_gets_no_step(env):
    f = env["f"]
    res = prove(Sum(f, f), Product(Integer(2), f), engine=env["eng"], registry=env["reg"])
    assert res.status == "CLOSED"
    assert not any(s.rule.startswith("step definedness") for s in _steps(res))
    assert not _conditions(res)


# ------------------------------------------------------------------ #
# R-21: the conditions at the steps' ends are in requires             #
# ------------------------------------------------------------------ #


def _corpus(env):
    X, f, g, k = env["X"], env["f"], env["g"], env["k"]
    r, inv = Power(f, H), Power(f, Integer(-1))
    return [
        (Product(Act(X, r), r), Product(H, Act(X, f))),
        (Product(Integer(2), r, Act(X, r)), Act(X, f)),
        (Act(X, r), Product(H, Power(f, Neg(H)), Act(X, f))),
        (Act(X, inv), Neg(Product(Power(f, Integer(-2)), Act(X, f)))),
        (Act(X, Power(f, Rational(3, 2))), Product(Rational(3, 2), r, Act(X, f))),
        (Act(X, Power(f, Rational(1, 3))), Product(Rational(1, 3), Power(f, Rational(-2, 3)), Act(X, f))),
        (Product(r, r), f),
        (Product(inv, f), Integer(1)),
        (Power(Power(f, H), Integer(-2)), inv),
        (Power(Power(f, Integer(3)), Rational(1, 3)), f),
        (Act(X, Product(inv, g)), Sum(Product(inv, Act(X, g)), Neg(Product(Power(f, Integer(-2)), Act(X, f), g)))),
        (Power(Sum(f, Neg(f)), k), Integer(0)),
        (Act(X, Power(Sum(f, Neg(f)), H)), Integer(0)),
        (Sum(f, f), Product(Integer(2), f)),
    ]


def test_r21_every_closed_proofs_step_conditions_are_in_requires(env):
    from jacopy.proof.judgment import FULL, Status
    from jacopy.proof.kernel.power_domain import expression_conditions

    closed = 0
    for lhs, rhs in _corpus(env):
        res = prove(lhs, rhs, engine=env["eng"], registry=env["reg"])
        if res.status != "CLOSED":
            continue
        closed += 1
        required = " || ".join(a.name for a in res.requires)
        conditions = set()

        def walk(steps):
            for s in steps:
                for e in (s.before, s.after):
                    for p, v in expression_conditions(e, env["reg"], mode=FULL):
                        assert v.status is not Status.UNDEFINED, (lhs, p, v)
                        if v.status is Status.CONDITIONAL:
                            conditions.add(v.condition)
                walk(s.children)

        walk(res.chain.steps)
        missing = [c for c in conditions if c not in required]
        assert not missing, (lhs, missing, required)
    assert closed >= 10
