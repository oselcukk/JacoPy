"""``show_equal`` gives ``prove``'s verdict when a library rule raised (K-SAG F26 package follow-up round 2,
item 5; audit finding pk-show-equal-olay).

A library rule whose ``rewrite`` raises is not applied (THE engine boundary records the event). ``prove`` reads
the event (``with_incidents``): a RESIDUAL whose rule raised in the library's own code is ``ERROR``, "the library
raised … in the rule …, which was not applied". ``show_equal`` raised the strategy's own message ("left residual
…") with the event appended: no ``ERROR``. Now its ``ProofFailure`` states ``prove``'s verdict and reason
(``"ERROR: " + prove(...).reason``); a goal that fails with no rule event keeps its old message.
"""

from __future__ import annotations

import pytest

import jacopy as j
from jacopy.algebra.derivation import Act
from jacopy.core.expr import Integer
from jacopy.errors import ProofFailure
from jacopy.proof import expansion as E
from jacopy.proof.strategies import ExpandAndSimplify


@pytest.fixture()
def broken_library_rule(monkeypatch):
    # the library rule cannot build its result: it raises in library code only (Integer refuses an Act; no frame
    # of the caller's on the traceback, so the event is the library's, not a caller's rule)
    monkeypatch.setattr(E.ActOverSumOpDefinition, "rewrite", Integer)


def _goal():
    reg = j.PropertyRegistry()
    (f,) = j.functions("f_inc", registry=reg)
    X, Y = j.vector_fields("X_inc Y_inc")
    return (Act(j.Sum(X, Y), f), X(f)), reg  # false: (X + Y)(f) = X(f)


def test_show_equal_states_proves_error_when_a_library_rule_raised(broken_library_rule):
    goal, reg = _goal()
    r = j.prove(*goal, registry=reg, method=ExpandAndSimplify())  # show_equal's default strategy
    assert r.status == "ERROR", (r.status, r.reason)
    with pytest.raises(ProofFailure) as info:
        j.show_equal(*goal, registry=reg)
    msg = str(info.value)
    assert msg.startswith("ERROR: the library raised"), msg
    assert "which was not applied" in msg
    assert msg == "ERROR: " + r.reason, (msg, r.reason)


def test_show_equal_without_a_rule_event_keeps_its_message():
    goal, reg = _goal()
    with pytest.raises(ProofFailure) as info:
        j.show_equal(*goal, registry=reg)
    assert not str(info.value).startswith("ERROR"), str(info.value)
