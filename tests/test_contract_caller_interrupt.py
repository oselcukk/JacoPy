"""The caller's interrupt reaches the caller (K-SAG F26 core round, finding caller-interrupt).

A measurement wrapper bounded every builder with ``signal.alarm`` and a handler that raised ``TimeoutError``.
The library caught it: the engine boundary (``prove``'s ``except Exception``, the rule boundary that records a
rule that raised and goes on) read it as "a rule raised", and one builder ran 2587 s past its 300 s limit and
returned CLOSED.

* ``TimeoutError``, every ``BaseException`` that is not an ``Exception`` (``KeyboardInterrupt``, ``SystemExit``)
  and an exception a caller's signal handler raises (of any type) pass through every boundary of the proof
  kernel: ``prove``, ``show_equal``, ``certify``, the rule boundary of the expansion engine, the strategy
  boundary (``gated_prove`` converts an exception into ``ProofFailure``; ``prove`` and ``show_equal`` re-raise
  the interrupt it carries).
* Any other exception a caller's rule raises is still the rule boundary's incident (the rule does not fire).
"""

from __future__ import annotations

import signal
import time

import pytest

import jacopy as j
from jacopy.core.expr import Integer
from jacopy.errors import ProofFailure
from jacopy.proof.expansion import Definition, default_engine
from jacopy.proof.strategies import ExpandAndSimplify, Strategy

needs_alarm = pytest.mark.skipif(not hasattr(signal, "setitimer"), reason="POSIX interval timers")


class CallerAlarm(Exception):
    """A caller's own alarm type (not a TimeoutError)."""


@pytest.fixture()
def setting():
    reg = j.PropertyRegistry()
    fs = j.functions("a b c d e g", registry=reg)
    return reg, fs


def _long_goal(fs):
    """``(a+…+g)^4 = (g+…+a)^4`` as products: the expansion pipeline needs several seconds."""
    s, srev = j.Sum(*fs), j.Sum(*reversed(fs))
    return j.Product(*([s] * 4)), j.Product(*([srev] * 4))


def _with_alarm(exc_type, seconds, fn):
    def handler(signum, frame):
        raise exc_type(f"caller alarm after {seconds} s")

    old = signal.signal(signal.SIGALRM, handler)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    t0 = time.monotonic()
    try:
        return fn(), time.monotonic() - t0
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


@needs_alarm
@pytest.mark.parametrize("exc_type", [TimeoutError, CallerAlarm, KeyboardInterrupt])
def test_an_alarm_around_a_long_prove_reaches_the_caller(setting, exc_type):
    reg, fs = setting
    lhs, rhs = _long_goal(fs)
    t0 = time.monotonic()
    with pytest.raises(exc_type, match="caller alarm"):
        _with_alarm(exc_type, 0.4, lambda: j.prove(lhs, rhs, registry=reg))
    # the alarm stopped the proof (the whole proof takes several seconds)
    assert time.monotonic() - t0 < 3.0


def _raising_rule(h, exc):
    class Raises(Definition):
        name, anchor = "caller: raises", type(h)

        def matches(self, e):
            return e == h

        def rewrite(self, e):
            raise exc

    return Raises()


@pytest.mark.parametrize("exc", [TimeoutError("limit"), KeyboardInterrupt()])
def test_a_rule_that_raises_the_interrupt_is_not_an_incident(setting, exc):
    reg, fs = setting
    h = fs[0]
    eng = default_engine(registry=reg)
    eng.register(_raising_rule(h, exc))
    with pytest.raises(type(exc)):
        j.prove(j.Sum(h, h), Integer(0), engine=eng, registry=reg)


def test_a_rule_that_raises_anything_else_stays_an_incident(setting):
    reg, fs = setting
    h = fs[0]
    eng = default_engine(registry=reg)
    eng.register(_raising_rule(h, RuntimeError("not today")))
    r = j.prove(h, Integer(0), engine=eng, registry=reg)
    assert r.status == "RESIDUAL"
    assert "caller: raises" in r.reason and "RuntimeError" in r.reason


class _Interrupted(Strategy):
    name = "interrupted"

    def __init__(self, exc):
        self._exc = exc

    def prove(self, lhs, rhs, *, registry=None, engine=None, **kw):
        raise self._exc


@pytest.mark.parametrize("exc", [TimeoutError("limit"), CallerAlarm("x")])
def test_the_strategy_boundary_does_not_hide_the_interrupt(setting, exc):
    reg, fs = setting
    f, h = fs[0], fs[1]
    if isinstance(exc, CallerAlarm):
        # a caller's own type is an interrupt only when its signal handler raised it
        def handler(signum, frame):
            raise CallerAlarm("caller alarm")

        old = signal.signal(signal.SIGALRM, handler) if hasattr(signal, "SIGALRM") else None
        try:
            class Alarmed(Strategy):
                name = "alarmed"

                def prove(self, lhs, rhs, *, registry=None, engine=None, **kw):
                    handler(signal.SIGALRM, None)  # the handler's frame on the traceback, as a signal leaves it

            with pytest.raises(CallerAlarm):
                j.prove(f, h, registry=reg, method=Alarmed())
            with pytest.raises(CallerAlarm):
                j.show_equal(f, h, registry=reg, strategy=Alarmed())
        finally:
            if old is not None:
                signal.signal(signal.SIGALRM, old)
        return
    with pytest.raises(TimeoutError):
        j.prove(f, h, registry=reg, method=_Interrupted(exc))
    with pytest.raises(TimeoutError):
        j.show_equal(f, h, registry=reg, strategy=_Interrupted(exc))


def test_a_strategy_that_fails_otherwise_is_still_a_residual(setting):
    reg, fs = setting
    f, h = fs[0], fs[1]
    r = j.prove(f, h, registry=reg, method=_Interrupted(RuntimeError("gave up")))
    assert r.status == "RESIDUAL" and "RuntimeError" in r.reason
    with pytest.raises(ProofFailure):
        j.show_equal(f, h, registry=reg, strategy=_Interrupted(RuntimeError("gave up")))


@needs_alarm
@pytest.mark.parametrize("exc_type", [TimeoutError, CallerAlarm])
def test_reading_the_package_version_does_not_swallow_the_interrupt(monkeypatch, exc_type):
    # every result's record reads the package version: an alarm that lands in that read reaches the caller
    # (K-SAG F26 core fix 1, ck-alarm-114: 46 of 111 swallowed alarms landed here)
    import importlib.metadata

    from jacopy.proof.result import package_version

    def handler(signum, frame):
        raise exc_type("caller alarm")

    def version(name):
        handler(signal.SIGALRM, None)  # the handler's frame on the traceback, as a signal leaves it

    old = signal.signal(signal.SIGALRM, handler)
    monkeypatch.setattr(importlib.metadata, "version", version)
    try:
        with pytest.raises(exc_type, match="caller alarm"):
            package_version()
    finally:
        signal.signal(signal.SIGALRM, old)


def test_a_package_version_that_cannot_be_read_falls_back(monkeypatch):
    import importlib.metadata

    from jacopy.proof.result import package_version

    def version(name):
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(importlib.metadata, "version", version)
    assert package_version() == getattr(j, "__version__", "unknown")


def test_the_interrupt_predicate():
    from jacopy.proof.expansion import caller_interrupt

    assert caller_interrupt(KeyboardInterrupt()) and caller_interrupt(SystemExit())
    assert caller_interrupt(TimeoutError()) and caller_interrupt(type("T", (TimeoutError,), {})())
    assert not caller_interrupt(RuntimeError()) and not caller_interrupt(CallerAlarm())
    assert ExpandAndSimplify  # the default strategy is unchanged
