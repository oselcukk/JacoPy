"""THE caller's interrupt: an exception no boundary of the library swallows.

:func:`caller_interrupt` answers whether an exception is the CALLER's (a time
limit, ``KeyboardInterrupt``, an exception a caller's signal handler raised)
rather than a rule's failure or a verdict. It lives here, below the proof
engine, so that every layer can ask it: the core modules, the model oracle and
its trust readers (which may not reach the proof engine,
``tests/test_oracle_independence.py``) and the engine itself. It imports
nothing of the library. :mod:`jacopy.proof.expansion` re-exports it (K-SAG F26
package follow-up round 2, item 1).
"""

from __future__ import annotations


def _interrupt_signals() -> tuple:
    """The signals whose Python-level handler is read by :func:`caller_interrupt` (an alarm, a profiler or timer
    signal, an interrupt or termination request, the two user signals) that this platform has; each read by its
    own attribute (no attribute read by a computed name)."""
    import signal

    found = []
    for read in (lambda: signal.SIGALRM, lambda: signal.SIGVTALRM, lambda: signal.SIGPROF, lambda: signal.SIGINT,
                 lambda: signal.SIGTERM, lambda: signal.SIGHUP, lambda: signal.SIGUSR1, lambda: signal.SIGUSR2):
        try:
            found.append(read())
        except AttributeError:  # pragma: no cover - a signal the platform does not have (Windows)
            continue
    return tuple(found)


def _handler_codes() -> frozenset:
    import signal

    codes = set()
    for sig in _interrupt_signals():
        try:
            handler = signal.getsignal(sig)
        except (ValueError, OSError) as exc:  # pragma: no cover - a signal the platform does not know
            if isinstance(exc, TimeoutError):
                raise  # an alarm that lands here is the caller's (TimeoutError is an OSError)
            continue
        code = getattr(getattr(handler, "__func__", handler), "__code__", None)
        if code is not None:
            codes.add(code)
    return frozenset(codes)


def caller_interrupt(exc: BaseException) -> bool:
    """Is ``exc`` the CALLER's interrupt — never a rule's failure, never a verdict, never swallowed by a boundary
    of the library (K-SAG F26 core round, caller-interrupt: a measurement wrapper's ``SIGALRM`` timeout was caught by
    the engine boundary, and the proof ran on for 2587 s past its 300 s limit)? It is:

    * every :class:`BaseException` that is not an :class:`Exception` (``KeyboardInterrupt``, ``SystemExit``,
      ``GeneratorExit``);
    * a :class:`TimeoutError` (the exception a time limit raises, wherever it was raised);
    * an exception raised by a Python-level signal handler installed for one of :func:`_interrupt_signals` (a
      caller's alarm of its own exception type): a frame of the handler's code is on its traceback.

    Every broad ``except`` of the library re-raises it."""
    if not isinstance(exc, Exception) or isinstance(exc, TimeoutError):
        return True
    codes = _handler_codes()
    if not codes:
        return False
    tb = exc.__traceback__
    while tb is not None:
        if tb.tb_frame.f_code in codes:
            return True
        tb = tb.tb_next
    return False


__all__ = ["caller_interrupt"]
