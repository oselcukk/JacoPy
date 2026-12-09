"""The caller's interrupt passes the last twelve broad handlers of the proof kernel (K-SAG F26 package follow-up
round 2, item 2).

The first package round made every broad ``except`` of ``jacopy/`` re-raise the caller's interrupt
(:func:`jacopy.core.interrupt.caller_interrupt`) except twelve, in files another branch was changing: four in
``proof/operand_abstraction.py``, three in ``proof/kernel/extensionality.py``, one in
``proof/kernel/form_agreement.py`` and four in ``proof/kernel/power_domain.py``
(``tests/test_contract_caller_interrupt_package.py`` listed them). They swallowed a time limit and a caller's own
alarm type and went on (the site inert, the node "plain", "no placeholder", the proposal "did not close").

Behaviour: a real ``SIGALRM`` whose handler raises the caller's own exception type, delivered inside each of the
twelve guarded calls, reaches the caller; a plain failure there keeps its old reading. (The static ratchet over
every broad handler is ``test_contract_caller_interrupt_package.py``, whose list is now empty.)
"""

from __future__ import annotations

import signal
import time
import types

import pytest

import jacopy as j
from jacopy.core.expr import Sum


class CallerAlarm(Exception):
    """A caller's own alarm type (not a TimeoutError)."""


@pytest.fixture()
def alarm():
    """A caller's ``SIGALRM`` handler raising :class:`CallerAlarm`; ``alarm()`` arms a real timer and waits inside
    the guarded call until the signal is delivered there."""
    if not hasattr(signal, "SIGALRM") or not hasattr(signal, "setitimer"):
        pytest.skip("POSIX signals")

    def handler(signum, frame):
        raise CallerAlarm("the caller's alarm")

    old = signal.signal(signal.SIGALRM, handler)

    def wait(*args, **kwargs):
        signal.setitimer(signal.ITIMER_REAL, 0.02)
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            time.sleep(0.001)
        raise AssertionError("the alarm was not delivered")

    try:
        yield wait
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


def _plain_bug(*args, **kwargs):
    raise RuntimeError("a caller's accessor fails")


@pytest.fixture()
def fg():
    reg = j.PropertyRegistry()
    f, g = j.functions("f_kern g_kern", registry=reg)
    return reg, f, g


# --------------------------------------------------------------------- #
# proof/operand_abstraction.py                                           #
# --------------------------------------------------------------------- #


def test_the_abstraction_of_a_site_lets_the_alarm_through(alarm, monkeypatch, fg):
    import jacopy.proof.operand_abstraction as OA

    reg, f, g = fg
    monkeypatch.setattr(OA, "_abstract", lambda *a, **kw: alarm())
    with pytest.raises(CallerAlarm):
        OA.abstract_site(Sum(f, g), reg)
    monkeypatch.setattr(OA, "_abstract", _plain_bug)
    assert OA.abstract_site(Sum(f, g), reg) is None  # a failing abstraction: the site stays inert (unchanged)


def test_restoring_a_firing_lets_the_alarm_through(alarm, monkeypatch, fg):
    import jacopy.core.trust as T
    from jacopy.proof.operand_abstraction import restore

    _, f, g = fg
    abstraction = types.SimpleNamespace(table={})
    monkeypatch.setattr(T, "_edges_or_none", lambda node: alarm())
    with pytest.raises(CallerAlarm):
        restore(Sum(f, g), abstraction)
    monkeypatch.setattr(T, "_edges_or_none", _plain_bug)
    assert restore(Sum(f, g), abstraction) is None  # a result the library cannot map back: no firing (unchanged)


def test_the_step_builders_leak_check_lets_the_alarm_through(alarm, monkeypatch, fg):
    import jacopy.core.fields as F
    from jacopy.proof.operand_abstraction import leaks_into_step

    _, f, g = fg
    monkeypatch.setattr(F, "edges", lambda node: alarm())
    with pytest.raises(CallerAlarm):
        leaks_into_step(Sum(f, g))
    monkeypatch.setattr(F, "edges", _plain_bug)
    assert leaks_into_step(Sum(f, g)) is False  # unchanged


def test_the_placeholder_check_lets_the_alarm_through(alarm, monkeypatch, fg):
    import jacopy.core.fields as F
    from jacopy.proof.operand_abstraction import holds_placeholder

    _, f, g = fg
    monkeypatch.setattr(F, "iter_payload", lambda *a, **kw: alarm())
    with pytest.raises(CallerAlarm):
        holds_placeholder((Sum(f, g),))
    monkeypatch.setattr(F, "iter_payload", _plain_bug)
    assert holds_placeholder((Sum(f, g),)) is True  # an unreadable value is treated as holding one (unchanged)


# --------------------------------------------------------------------- #
# proof/kernel/power_domain.py                                           #
# --------------------------------------------------------------------- #


@pytest.mark.parametrize("walk", ["plain_base", "non_natural_powers", "scoped_powers", "_free_label_sites"])
def test_the_power_domain_walks_let_the_alarm_through(alarm, monkeypatch, fg, walk):
    import jacopy.core.fields as F
    import jacopy.proof.kernel.power_domain as PD

    _, f, g = fg
    run = {
        "plain_base": lambda e: PD.plain_base(e),
        "non_natural_powers": lambda e: list(PD.non_natural_powers(e)),
        "scoped_powers": lambda e: list(PD.scoped_powers(e)),
        "_free_label_sites": lambda e: list(PD._free_label_sites(e)),
    }[walk]
    monkeypatch.setattr(F, "edges", lambda node: alarm())
    with pytest.raises(CallerAlarm):
        run(Sum(f, g))
    monkeypatch.setattr(F, "edges", _plain_bug)
    run(Sum(f, g))  # a failing slot accessor: nothing seen there (unchanged)


# --------------------------------------------------------------------- #
# proof/kernel/extensionality.py                                         #
# --------------------------------------------------------------------- #


def test_a_zero_table_hand_rows_accessor_lets_the_alarm_through(alarm, fg):
    from jacopy.proof.kernel.extensionality import _ZeroTable

    _, f, g = fg
    table = _ZeroTable({Sum: (lambda node: alarm(),)})
    with pytest.raises(CallerAlarm):
        table.linear_flags(Sum(f, g), (f, g))
    table = _ZeroTable({Sum: (_plain_bug,)})
    assert table.linear_flags(Sum(f, g), (f, g)) == (False, False)  # an accessor that fails grants nothing


@pytest.fixture()
def pairing():
    from jacopy.central.algebroid import algebroid
    from jacopy.central.objects import Bundle

    reg = j.PropertyRegistry()
    E = algebroid("E_kern", Bundle("E_kern"), declare=("lie",))
    u, v = E.sections("u_kern v_kern")
    (h,) = j.functions("h_kern", registry=reg)
    return reg, E, E.metric(u, v), h


def test_the_owners_metric_lets_the_alarm_through(alarm, pairing):
    from jacopy.proof.kernel.extensionality import generic_pairing_factor_cancel_conditions

    reg, E, factor, h = pairing
    owner = types.SimpleNamespace(metric=lambda u, v: alarm())
    with pytest.raises(CallerAlarm):
        generic_pairing_factor_cancel_conditions(factor, h, owner=owner, certificates=(), avoid=(), registry=reg)
    owner = types.SimpleNamespace(metric=_plain_bug)
    reasons = generic_pairing_factor_cancel_conditions(factor, h, owner=owner, certificates=(), avoid=(),
                                                       registry=reg)
    assert any("is not the E-metric of" in r for r in reasons)  # not an algebroid with a fibre metric (unchanged)


def test_the_owners_rank_declaration_lets_the_alarm_through(alarm, monkeypatch, pairing):
    import jacopy.proof.declarations as D
    from jacopy.proof.kernel.extensionality import generic_pairing_factor_cancel_conditions

    reg, E, factor, h = pairing
    monkeypatch.setattr(D, "declares", lambda *a, **kw: alarm())
    with pytest.raises(CallerAlarm):
        generic_pairing_factor_cancel_conditions(factor, h, owner=E, certificates=(), avoid=(), registry=reg)
    monkeypatch.setattr(D, "declares", _plain_bug)
    reasons = generic_pairing_factor_cancel_conditions(factor, h, owner=E, certificates=(), avoid=(), registry=reg)
    assert any("cannot declare" in r for r in reasons)  # a structure without declarations licenses nothing


# --------------------------------------------------------------------- #
# proof/kernel/form_agreement.py                                         #
# --------------------------------------------------------------------- #


def test_the_agreement_proposal_lets_the_alarm_through(alarm, monkeypatch, fg):
    import jacopy.proof.kernel.form_agreement as FA
    import jacopy.proof.result as RS

    reg, f, g = fg
    result = j.prove(f, g, registry=reg)
    assert result.status == "RESIDUAL"
    monkeypatch.setattr(FA, "_agreement_proposal", lambda goal, registry: object())
    monkeypatch.setattr(RS, "_prove_by", lambda *a, **kw: alarm())
    with pytest.raises(CallerAlarm):
        FA.with_form_agreement(result, result.goal, None, reg, 100, "generic-function", None, None)
