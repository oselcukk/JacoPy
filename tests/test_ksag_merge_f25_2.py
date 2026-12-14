"""The known intersections of the K-SAG phase 2.5 round 2 merge (lane P: one prove,
one kernel; lane T: positive typing), each pinned by a test.

a. K1 M-1: ``prove_operator_equation(L_X, X, Functions())`` closes (P's gate types the
   applied sides; T's typing types ``L_X(f)`` and ``X(f)`` as functions).
b. A citing proof carries the requirements of EVERY theorem it cites (``_classify``).
d. A budget is a BUDGET also when a rule built with ``registry=`` (T) is cut short
   inside its typing question; a rule that raises otherwise is a reported RESIDUAL.
f. ``kind_of(Act(a, g))`` for a 1-form ``a`` is a mismatch: ``a = X`` as an operator
   equation is INVALID (P reported it RESIDUAL before T).
g. ``<T,X> = <T,X>`` with T undeclared closes with no method, scorer or strategy, and
   ``simplify`` does not cancel ``<T,X> - <T,X>``.

c (T's suite-wide positive-typing fixture over P's paths) is the full suite itself;
e (``exact_locality_projector`` at U = 0) is in ``test_exact_locality_projector.py``.
"""

from __future__ import annotations

import pytest

import jacopy
from jacopy.algebra.derivation import Act
from jacopy.algorithms.simplify import simplify
from jacopy.central.algebroid import algebroid, algebroid_engine
from jacopy.central.algebroid.operators import Jacobiator
from jacopy.central.objects import Bundle, forms, functions, vector_fields
from jacopy.central.objects.kind import kind_of
from jacopy.central.tangent import tangent_engine
from jacopy.core.expr import Integer, Neg, Sum, Symbol
from jacopy.core.pairing import Pairing
from jacopy.core.registry import PropertyRegistry
from jacopy.errors import ExpansionBudgetExceeded
from jacopy.proof import (
    SCORERS,
    AgreementOnGenerators,
    ExpandAndSimplify,
    PortfolioStrategy,
    SearchStrategy,
    UnrollToFoundations,
)
from jacopy.proof.expansion import ExpansionEngine
from jacopy.proof.result import goal_gate, prove
from jacopy.proof.theorems import Theorem, TheoremDefinition
from jacopy.proof.verifier import prove_operator_equation

Z = Integer(0)


@pytest.fixture()
def tm():
    reg = PropertyRegistry()
    f, g = functions("f g", registry=reg)
    X, Y = vector_fields("X Y")
    (a,) = forms("a", degree=1)

    class Functions:
        generators = (f,)

    return dict(reg=reg, f=f, g=g, X=X, Y=Y, a=a, gens=Functions(), eng=tangent_engine(registry=reg))


# a. ------------------------------------------------------------------ #


def test_a_lie_derivative_equals_its_vector_field_on_functions(tm):
    reg, X, Y, eng, gens = tm["reg"], tm["X"], tm["Y"], tm["eng"], tm["gens"]
    L_X = jacopy.lie_derivative(X)
    for lhs, rhs in ((L_X, X), (X, L_X)):
        res = prove_operator_equation(lhs, rhs, gens, registry=reg, engine=eng)
        assert res.status == "CLOSED", res.reason
    # as an object equality the sides are of different kinds; on the generators they are functions
    gate = goal_gate(L_X, X, reg)
    assert gate is not None and gate[0] == "INVALID" and "operator vs vector" in gate[1]
    assert goal_gate(L_X, X, reg, on=(tm["f"],)) is None
    # the wrong twin: L_X = Y does not close
    assert prove_operator_equation(L_X, Y, gens, registry=reg, engine=eng).status != "CLOSED"


# b. ------------------------------------------------------------------ #


def _two_theorems():
    reg = PropertyRegistry()
    C = algebroid("C", Bundle("C"), declare=("leibniz", "antisymmetric"))
    u, v, w = C.sections("u v w")
    full = algebroid_engine(C, registry=reg)
    A, J = C.bracket(u, u), Jacobiator(C, u, v, w)
    ra = prove(A, Z, engine=full, registry=reg)
    rj = prove(J, Z, engine=full, registry=reg)
    assert ra.closed and rj.closed
    ta = Theorem("ta", "[u,u] = 0", A, Z, ra.chain).with_structural_requires(reg)
    tj = Theorem("tj", "J(u,v,w) = 0", J, Z, rj.chain).with_structural_requires(reg)
    assert ta.requires and tj.requires

    def cite():
        # the citations come FIRST: they fire before the engine's own antisymmetry and
        # Jacobi rules, so the citing proof's requirements are exactly what it inherits
        eng = ExpansionEngine([TheoremDefinition(ta), TheoremDefinition(tj)] + list(full.definitions))
        return prove(Sum(A, J), Z, engine=eng, registry=reg)

    return ta, tj, cite


def test_b_a_citing_proof_carries_the_requires_of_both_theorems():
    ta, tj, cite = _two_theorems()
    res = cite()
    assert res.status == "CLOSED" and len(res.theorems_cited) == 2, res.reason
    assert all(a in res.requires for a in ta.requires), [a.name for a in res.requires]
    assert all(a in res.requires for a in tj.requires), [a.name for a in res.requires]


def test_b_wrong_fix_requirements_not_inherited_is_seen(monkeypatch):
    import jacopy.proof.result as result

    ta, tj, cite = _two_theorems()
    monkeypatch.setattr(result, "ASSUMPTION_KINDS", ())  # no inherited kind is recognized
    res = cite()
    assert not all(a in res.requires for a in ta.requires)
    assert not all(a in res.requires for a in tj.requires)


# d. ------------------------------------------------------------------ #


def _bracket_action(tm):
    X, Y, f = tm["X"], tm["Y"], tm["f"]
    return Act(jacopy.lie_bracket(X, Y), f), Sum(Act(X, Act(Y, f)), Neg(Act(Y, Act(X, f))))


def test_d_registry_rules_close_and_a_budget_inside_their_typing_is_budget(tm, monkeypatch):
    import jacopy.proof.kernel.extensionality as ext

    reg, eng = tm["reg"], tm["eng"]
    lhs, rhs = _bracket_action(tm)
    assert prove(lhs, rhs, engine=eng, registry=reg).status == "CLOSED"

    def cut_short(*a, **k):
        raise ExpansionBudgetExceeded("ExpansionEngine did not converge within 4 steps")

    monkeypatch.setattr(ext, "typed_site", cut_short)
    res = prove(lhs, rhs, engine=tangent_engine(registry=reg), registry=reg)
    assert res.status == "BUDGET" and not res.closed, res.reason


def test_d_a_typing_question_that_raises_is_a_reported_residual(tm, monkeypatch):
    import jacopy.proof.kernel.extensionality as ext

    reg = tm["reg"]
    lhs, rhs = _bracket_action(tm)

    def broken(*a, **k):
        raise KeyError("typing table")

    monkeypatch.setattr(ext, "typed_site", broken)
    res = prove(lhs, rhs, engine=tangent_engine(registry=reg), registry=reg)
    assert res.status == "RESIDUAL" and "raised" in (res.reason or ""), res.reason


# f. ------------------------------------------------------------------ #


def test_f_a_form_in_operator_position_is_ill_typed(tm):
    reg, a, X, g, eng, gens = tm["reg"], tm["a"], tm["X"], tm["g"], tm["eng"], tm["gens"]
    assert kind_of(Act(a, g), reg).kind == "mismatch"
    for lhs, rhs in ((a, X), (X, a)):
        res = prove_operator_equation(lhs, rhs, gens, registry=reg, engine=eng)
        assert res.status == "INVALID", (res.status, res.reason)


# g. ------------------------------------------------------------------ #


def test_g_an_undeclared_pairing_is_no_value_on_any_entry(tm):
    reg, X, eng, gens = tm["reg"], tm["X"], tm["eng"], tm["gens"]
    T = Symbol("T")
    lhs, rhs = Pairing(T, X), Pairing(T, X)
    statuses = [prove(lhs, rhs, engine=eng, registry=reg).status]
    statuses += [prove(lhs, rhs, engine=eng, registry=reg, method="search", prefer=p).status for p in SCORERS]
    for s in (ExpandAndSimplify(), UnrollToFoundations(ExpandAndSimplify()), AgreementOnGenerators(gens),
              PortfolioStrategy([SearchStrategy(), ExpandAndSimplify()]),
              *(SearchStrategy(prefer=p, max_states=400) for p in SCORERS)):
        try:
            statuses.append(prove(lhs, rhs, engine=eng, registry=reg, method=s).status)
        except jacopy.errors.ProofFailure as exc:  # a refusal before the run is no CLOSED
            statuses.append(f"refused: {exc}")
    assert not any(s in ("CLOSED", "UNVERIFIED") for s in statuses), statuses
    assert simplify(Sum(lhs, Neg(rhs)), registry=reg) != Z
    # the declared twin is a value: T a 1-form
    (Tf,) = forms("Tf", degree=1)
    assert prove(Pairing(Tf, X), Pairing(Tf, X), engine=eng, registry=reg).status == "CLOSED"
    assert simplify(Sum(Pairing(Tf, X), Neg(Pairing(Tf, X))), registry=reg) == Z
