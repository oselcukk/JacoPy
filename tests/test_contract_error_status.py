"""The library's own exception is ``ERROR``, never a residual (K-SAG F26 core round, mk-A2; the owner's decision of
2026-12-08: "an internal error returns as a separate status").

``prove`` turned every exception raised while the proof ran into a 0-step ``RESIDUAL`` ("the engine raised …"):
the model oracle's strict refutation of a closure (``OracleDisagreement``) read as "not closed", and a library
bug read like a goal the engine could not reduce. The rule boundary of the expansion engine recorded a library
rule that raised as "not applied" and the surviving difference was a RESIDUAL as well.

* An exception raised in the library's own code while the proof ran is ``ERROR``: ``reason`` and ``error``
  (a ``RaisedError``: type and message) name it; ``summary`` says there is no verdict.
* The model oracle's strict refutation is ``ERROR`` naming the refutation, never "did not close".
* A RESIDUAL one of whose library rules raised (the rule boundary's incident) is ``ERROR``.
* Unchanged: a CALLER's code that raised (a caller's rule, strategy) is a RESIDUAL naming it; a budget exception
  is ``BUDGET``; a strategy that gave up (``ProofFailure``) is a RESIDUAL; a DOCUMENTED refusal about the caller's
  declarations or the goal's depth (``ConflictingDeclarationError`` and its kin, ``RecursionError``) is a RESIDUAL
  naming it, as each class's contract says; CLOSED / UNVERIFIED are the kernel's.
* ``ERROR`` is no verdict: not closed, no residual required, no ``closes_if``, no theorem, ``require()`` raises.
"""

from __future__ import annotations

import sys

import pytest

import jacopy as j
from jacopy.algebra.derivation import Act
from jacopy.core.expr import Integer
from jacopy.errors import (AmbiguousOwnerError, BinderCaptureError, ConflictingDeclarationError,
                           ExpansionBudgetExceeded, ExpressionDepthError, JacoPyTypeError, MultiEvalSlotError,
                           ProofFailure, ScalarContractError, UngradedFactorError, UnknownDeclarationError)
from jacopy.proof import expansion as E
from jacopy.proof.result import STATUSES, Goal, ProofResult, engine_failure
from jacopy.proof.strategies import Strategy


@pytest.fixture()
def setting():
    reg = j.PropertyRegistry()
    f, h = j.functions("f h", registry=reg)
    return reg, f, h


class _Narrative(Strategy):
    name = "narrative"

    def prove(self, lhs, rhs, *, registry=None, engine=None, **kw):
        return j.ProofChain([j.ProofStep(lhs, rhs, "narrative")])


def _error_parts(r):
    err = getattr(r, "error", None)
    return r.status, (None if err is None else err.type_name)


def test_error_is_a_status():
    assert "ERROR" in STATUSES


@pytest.mark.parametrize("goal", ["one_zero", "f_h"])
def test_a_strict_oracle_refutation_is_named_not_a_residual(setting, goal):
    reg, f, h = setting
    lhs, rhs = (j.One, j.Zero) if goal == "one_zero" else (f, h)
    r = j.prove(lhs, rhs, method=_Narrative(), registry=reg, oracle="strict")
    assert _error_parts(r) == ("ERROR", "OracleDisagreement"), (r.status, r.reason)
    assert "refuted" in r.reason and "OracleDisagreement" in r.reason
    assert not r.closed and not r.closes_if and r.theorem is None
    assert "NO verdict" in r.summary() and "OracleDisagreement" in r.summary()
    with pytest.raises(ProofFailure, match="ERROR"):
        r.require()
    # without the strict oracle the same chain is the kernel's UNVERIFIED (unchanged)
    assert j.prove(lhs, rhs, method=_Narrative(), registry=reg, oracle="warn").status == "UNVERIFIED"


def test_an_exception_of_the_library_is_error(setting, monkeypatch):
    reg, f, _ = setting
    # a library function that fails while the proof runs (every frame of the traceback is the library's)
    monkeypatch.setattr(sys.modules["jacopy.proof.normalize"], "normalize", Integer)
    r = j.prove(j.Sum(f, j.Zero), f, registry=reg)
    assert _error_parts(r) == ("ERROR", "TypeError"), (r.status, r.reason)
    assert r.reason.startswith("the library raised TypeError")
    assert "error: TypeError" in r.summary()


def test_a_library_rule_that_raises_makes_the_residual_an_error(setting, monkeypatch):
    reg, f, _ = setting
    X, Y = j.vector_fields("X Y")
    goal = (Act(j.Sum(X, Y), f), X(f))  # false: a RESIDUAL when every rule fires
    assert j.prove(*goal, registry=reg).status == "RESIDUAL"
    monkeypatch.setattr(E.ActOverSumOpDefinition, "rewrite", Integer)  # the library rule cannot build its result
    r = j.prove(*goal, registry=reg)
    assert _error_parts(r) == ("ERROR", "JacoPyTypeError"), (r.status, r.reason)
    assert "Act linearity" in r.reason and "not applied" in r.reason
    assert not r.closes_if


def test_a_callers_rule_that_raises_stays_a_residual(setting):
    reg, f, _ = setting

    class Raises(E.Definition):
        name, anchor = "caller: raises", type(f)

        def matches(self, e):
            return e == f

        def rewrite(self, e):
            raise RuntimeError("caller's bug")

    eng = E.default_engine(registry=reg)
    eng.register(Raises())
    r = j.prove(f, Integer(0), engine=eng, registry=reg)
    assert r.status == "RESIDUAL" and "caller: raises" in r.reason and getattr(r, "error", None) is None


def test_a_callers_strategy_that_raises_stays_a_residual(setting):
    reg, f, h = setting

    class Broken(Strategy):
        name = "broken"

        def prove(self, lhs, rhs, *, registry=None, engine=None, **kw):
            raise ValueError("no degree today")

    r = j.prove(f, h, registry=reg, method=Broken())
    assert r.status == "RESIDUAL" and "the engine raised ValueError: no degree today" in r.reason


def test_budget_and_gave_up_keep_their_status(setting):
    _, f, h = setting
    goal = Goal(f, h)
    assert engine_failure(goal, ExpansionBudgetExceeded("ran out")).status == "BUDGET"
    assert engine_failure(goal, ProofFailure("no proof found")).status == "RESIDUAL"


@pytest.mark.parametrize("make", [
    lambda: ConflictingDeclarationError("the declarations contradict each other"),
    lambda: MultiEvalSlotError("slot kinds contradict the head"),
    lambda: ScalarContractError("Scalar with Graded(1)"),
    lambda: UnknownDeclarationError("no such key"),
    lambda: AmbiguousOwnerError("two structures named E"),
    lambda: UngradedFactorError("an ungraded factor"),
    lambda: ExpressionDepthError("too deep"),
    lambda: RecursionError("maximum recursion depth exceeded"),
])
def test_a_documented_refusal_about_the_callers_declarations_stays_a_residual(setting, make):
    # each class's own contract: the goal stays open on the named refusal (a RESIDUAL that names it)
    _, f, h = setting
    exc = make()
    r = engine_failure(Goal(f, h), exc)
    assert r.status == "RESIDUAL" and type(exc).__name__ in r.reason, (r.status, r.reason)


@pytest.mark.parametrize("make", [
    lambda: BinderCaptureError("a rename would capture j"),
    lambda: JacoPyTypeError("a rule built an ill-typed node"),
    lambda: KeyError("missing"),
    lambda: AttributeError("no attribute"),
])
def test_any_other_library_exception_is_error(setting, make):
    _, f, h = setting
    exc = make()
    r = engine_failure(Goal(f, h), exc)
    assert r.status == "ERROR" and r.error.type_name == type(exc).__name__, (r.status, r.reason)


def test_an_error_result_is_no_verdict(setting):
    _, f, h = setting
    goal = Goal(f, h)
    with pytest.raises(ValueError):
        ProofResult(goal=goal, status="ERROR")  # it states what was raised
    from jacopy.proof.result import Assumption

    with pytest.raises(ValueError):
        ProofResult(goal=goal, status="ERROR", reason="x", closes_if=(Assumption("caller", "c"),))
    from jacopy.proof.result import RaisedError

    with pytest.raises(ValueError):
        ProofResult(goal=goal, status="RESIDUAL", residual=f, error=RaisedError("RuntimeError", "x"))
    r = ProofResult(goal=goal, status="ERROR", reason="the library raised RuntimeError: x",
                    error=RaisedError("RuntimeError", "x"))
    assert not r.closed and r.residual is None and r.theorem is None
