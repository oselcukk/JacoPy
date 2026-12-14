"""An ERROR leg of the tilde-calculus conditions stays ERROR (K-SAG F26 package follow-up round 2, item 3;
audit finding cd1-tilde-547).

``tilde_calculus._prove_condition`` returned the first attempt's verdict when it was CLOSED, UNVERIFIED or INVALID,
and otherwise went on to the p = 1 fallback (THE zero combination of the deep instances). ``ERROR`` (the library's
own exception while the proof ran) was not in that list: at p = 1 with the declared FI the fallback ran in its
place and its verdict was returned — when the fallback closed, the library's exception vanished from the builder's
verdict (status, reason, ``error``).

Now an ``ERROR`` attempt is the condition's verdict: status ``ERROR``, the exception in ``error`` and in the
summary; the fallback does not run.
"""

from __future__ import annotations

import pytest

import jacopy.packages.drinfeld.tilde_calculus as tc
from jacopy.central.objects import forms, functions, vector_fields
from jacopy.core.registry import PropertyRegistry
from jacopy.packages.poisson.nambu import nambu_structure
from jacopy.proof.result import Goal, engine_failure

INJECTED = "injected library bug in the tilde condition"


@pytest.mark.parametrize("cond", [1, 2, 3])
def test_an_error_attempt_is_the_conditions_error_at_p1(monkeypatch, cond):
    import jacopy.central.tangent.cartan as CT
    import jacopy.proof.zero_span as ZS

    calls = []

    def errors(lhs, rhs, *a, **kw):
        calls.append(1)
        return engine_failure(Goal(lhs, rhs), KeyError(INJECTED))

    fallback = []

    def no_fallback(*a, **kw):
        fallback.append(1)
        raise AssertionError("the p = 1 fallback ran after an ERROR attempt")

    monkeypatch.setattr(CT, "prove_with_bracket_identities", errors)
    monkeypatch.setattr(ZS, "prove_zero_by_span", no_fallback)
    monkeypatch.setattr(tc, "_p1_deep_instances", no_fallback)
    reg = PropertyRegistry()
    f, h = functions("f h", registry=reg)
    (W,) = vector_fields("W")
    om, et = forms("ωc ηc", degree=1)
    prover = {
        1: tc.prove_tilde_calculus_condition_one,
        2: tc.prove_tilde_calculus_condition_two,
        3: tc.prove_tilde_calculus_condition_three,
    }[cond]
    r = prover(nambu_structure(p=1), om, et, W, f, h, registry=reg)
    assert calls and not fallback
    assert r.status == "ERROR" and not r.closed, (r.status, r.reason)
    assert r.error is not None and r.error.type_name == "KeyError" and INJECTED in r.error.message
    assert INJECTED in r.summary()
