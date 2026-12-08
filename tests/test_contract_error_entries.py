"""Every proof entry gives one verdict for one failure (K-SAG F26 package follow-up round, item 3).

``prove`` reports an exception of the library's own code as ``ERROR`` (K-SAG F26 core round, mk-A2). The strategy
boundary (:func:`jacopy.proof.strategies.gated_prove`), which ``show_equal`` and a direct ``strategy.prove`` call
see, still said ``ProofFailure("RESIDUAL: the engine raised …")`` for it; and a caller's strategy that returned no
chain was a ``RESIDUAL`` under ``prove`` but a bare ``TypeError`` under ``show_equal`` (audit finding
``cd1-show-equal-none``) and ``None`` under a direct call.

* The strategy boundary judges what its strategy raised as ``prove`` does (:func:`jacopy.proof.result.engine_failure`):
  the library's own exception is ``ProofFailure("ERROR: the library raised <type>: <message>")`` (its cause the
  exception), a caller's code and a documented refusal stay ``RESIDUAL: the engine raised …``; a budget exception
  (a ``ProofFailure`` of its own) passes as it is. ``prove``'s verdicts are unchanged.
* A strategy that returns no chain: a caller's is ``ProofFailure("the caller's strategy proposed no chain: …")`` (the
  same RESIDUAL under ``prove``), the library's own is ``ERROR``.
"""

from __future__ import annotations

import sys

import pytest

import jacopy as j
from jacopy.core.expr import Integer
from jacopy.errors import ExpansionBudgetExceeded, ProofFailure
from jacopy.proof.strategies import ExpandAndSimplify, Strategy, gated_prove


@pytest.fixture()
def setting():
    reg = j.PropertyRegistry()
    f, h = j.functions("f h", registry=reg)
    return reg, f, h


def test_a_library_exception_inside_a_strategy_is_error_on_every_entry(setting, monkeypatch):
    reg, f, _ = setting
    # a library function that fails while the proof runs (every frame of the traceback is the library's)
    monkeypatch.setattr(sys.modules["jacopy.proof.normalize"], "normalize", Integer)
    goal = (j.Sum(f, j.Zero), f)
    r = j.prove(*goal, registry=reg, method=ExpandAndSimplify())
    assert r.status == "ERROR" and r.error.type_name == "TypeError", (r.status, r.reason)
    with pytest.raises(ProofFailure, match=r"^ERROR: the library raised TypeError: ") as shown:
        j.show_equal(*goal, registry=reg)
    assert r.reason in str(shown.value)
    with pytest.raises(ProofFailure, match=r"^ERROR: the library raised TypeError: ") as direct:
        ExpandAndSimplify().prove(*goal, registry=reg)
    assert isinstance(direct.value.__cause__, TypeError)


def test_a_callers_code_stays_a_residual_on_every_entry(setting):
    reg, f, h = setting

    class CallerRaises(Strategy):
        name = "caller raises"

        def prove(self, lhs, rhs, *, registry=None, engine=None, **kw):
            raise RuntimeError("caller bug")

    r = j.prove(f, h, registry=reg, method=CallerRaises())
    assert r.status == "RESIDUAL" and "the engine raised RuntimeError: caller bug" in r.reason
    with pytest.raises(ProofFailure, match=r"^RESIDUAL: the engine raised RuntimeError: caller bug"):
        j.show_equal(f, h, registry=reg, strategy=CallerRaises())
    with pytest.raises(ProofFailure, match=r"^RESIDUAL: the engine raised RuntimeError: caller bug"):
        CallerRaises().prove(f, h, registry=reg)


def test_a_budget_exception_inside_a_strategy_is_budget_on_every_entry(setting, monkeypatch):
    reg, f, _ = setting

    def ran_out(*a, **kw):
        raise ExpansionBudgetExceeded("the expansion ran out")

    monkeypatch.setattr(sys.modules["jacopy.proof.normalize"], "normalize", ran_out)
    goal = (j.Sum(f, j.Zero), f)
    assert j.prove(*goal, registry=reg, method=ExpandAndSimplify()).status == "BUDGET"
    # a budget exception is a ProofFailure of its own: the strategy boundary passes it as it is (unchanged)
    with pytest.raises(ExpansionBudgetExceeded):
        j.show_equal(*goal, registry=reg)
    with pytest.raises(ExpansionBudgetExceeded):
        ExpandAndSimplify().prove(*goal, registry=reg)


def test_a_callers_strategy_that_returns_no_chain_is_one_verdict_on_both_entries(setting):
    reg, f, h = setting

    class ReturnsNone(Strategy):
        name = "returns none"

        def prove(self, lhs, rhs, *, registry=None, engine=None, **kw):
            return None

    text = "the caller's strategy proposed no chain: ReturnsNone.prove must return a ProofChain, got NoneType"
    r = j.prove(f, h, registry=reg, method=ReturnsNone())
    assert r.status == "RESIDUAL" and r.reason == text and r.error is None, (r.status, r.reason)
    with pytest.raises(ProofFailure) as shown:
        j.show_equal(f, h, registry=reg, strategy=ReturnsNone())
    assert str(shown.value) == text
    with pytest.raises(ProofFailure) as direct:
        ReturnsNone().prove(f, h, registry=reg)
    assert str(direct.value) == text


def test_a_library_strategy_that_returns_no_chain_is_error_on_both_entries(setting, monkeypatch):
    reg, f, h = setting
    monkeypatch.setattr(ExpandAndSimplify, "prove", gated_prove(lambda self, lhs, rhs, **kw: None))
    r = j.prove(f, h, registry=reg, method=ExpandAndSimplify())
    assert r.status == "ERROR" and "ExpandAndSimplify.prove must return a ProofChain" in r.reason, (r.status, r.reason)
    with pytest.raises(ProofFailure, match=r"^ERROR: the library raised TypeError: ExpandAndSimplify.prove must"):
        j.show_equal(f, h, registry=reg)
