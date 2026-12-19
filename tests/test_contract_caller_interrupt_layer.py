"""The caller's interrupt lives below the proof engine; the model oracle and its trust readers ask it too
(K-SAG F26 package follow-up round 2, item 1).

:func:`caller_interrupt` lived in :mod:`jacopy.proof.expansion`: the core modules imported it from the engine (the
layer direction reversed), and the model oracle and the trust readers it calls, which may not reach the proof
engine (``test_oracle_independence``), could not ask it at all. Their broad ``except`` handlers re-raised a
``TimeoutError`` only: a caller's alarm of its OWN exception type (an ``Exception`` subclass raised by the caller's
``SIGALRM`` handler) was swallowed there and the computation ran on.

* :func:`caller_interrupt` is defined in :mod:`jacopy.core.interrupt` (no import of the library);
  :mod:`jacopy.proof.expansion` re-exports the same function.
* No module of ``jacopy/core`` or ``jacopy/oracle`` imports it from the engine; no handler there re-raises a
  ``TimeoutError`` alone.
* Behaviour: a real ``SIGALRM`` whose handler raises the caller's own exception type, delivered inside each of the
  thirteen guarded accessors, reaches the caller; a plain failure there is still absorbed as before.
"""

from __future__ import annotations

import ast
import pathlib
import signal
import time

import pytest

import jacopy
import jacopy as j
from jacopy.core.expr import Neg, Sum, Symbol

ROOT = pathlib.Path(jacopy.__file__).parent


class CallerAlarm(Exception):
    """A caller's own alarm type (not a TimeoutError)."""


@pytest.fixture()
def alarm():
    """A caller's ``SIGALRM`` handler raising :class:`CallerAlarm`; ``alarm()`` arms a real timer and waits inside
    the caller's code until the signal is delivered there."""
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


# --------------------------------------------------------------------- #
# The module and the layer direction                                     #
# --------------------------------------------------------------------- #


def test_caller_interrupt_lives_below_the_engine_and_the_engine_reexports_it():
    import jacopy.core.interrupt as I
    import jacopy.proof.expansion as E

    assert E.caller_interrupt is I.caller_interrupt
    tree = ast.parse((ROOT / "core" / "interrupt.py").read_text(encoding="utf-8"))
    imported = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)} | \
               {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    assert not {m for m in imported if m and m.startswith("jacopy")}, imported


def _modules(*dirs):
    for d in dirs:
        for path in sorted((ROOT / d).rglob("*.py")):
            yield path


def test_no_core_or_oracle_module_imports_it_from_the_engine():
    bad = []
    for path in _modules("core", "oracle"):
        for n in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(n, ast.ImportFrom) and n.module and n.module.startswith("jacopy.proof"):
                if any(a.name == "caller_interrupt" for a in n.names):
                    bad.append((str(path.relative_to(ROOT)), n.lineno))
    assert not bad, bad


def test_no_core_or_oracle_handler_lets_only_a_time_limit_through():
    """``except Exception as exc: if isinstance(exc, TimeoutError): raise`` misses a caller's own alarm type."""
    bad = []
    for path in _modules("core", "oracle"):
        if path.name == "interrupt.py":
            continue
        for h in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(h, ast.ExceptHandler):
                continue
            for n in ast.walk(h):
                if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "isinstance" \
                        and any(isinstance(x, ast.Name) and x.id == "TimeoutError" for x in ast.walk(n)):
                    bad.append((str(path.relative_to(ROOT)), n.lineno))
    assert not bad, bad


# --------------------------------------------------------------------- #
# The trust readers                                                      #
# --------------------------------------------------------------------- #


class _Slow(Symbol):
    """A caller's node whose accessors wait (each test installs the waiting accessor)."""


def test_the_order_encoders_degree_lets_the_alarm_through(alarm, monkeypatch):
    from jacopy.core.order import _Encoder

    monkeypatch.setattr(_Slow, "degree", property(lambda self: alarm()), raising=False)
    with pytest.raises(CallerAlarm):
        _Encoder().degree(_Slow("s_deg"))
    monkeypatch.setattr(_Slow, "degree", property(_plain_bug), raising=False)
    assert _Encoder().degree(_Slow("s_deg2")) == ()  # a failing accessor: no ordering information (unchanged)


def test_the_virtual_membership_check_lets_the_alarm_through(alarm, monkeypatch):
    import jacopy.core.trust as T

    def slow_meta(check):
        return type("SlowMeta", (type,), {"__subclasscheck__": lambda cls, sub: check()})

    class Mine:
        pass

    monkeypatch.setattr(T, "_concrete_library_nodes", lambda: (slow_meta(alarm)("Lib", (), {}),))
    with pytest.raises(CallerAlarm):
        T._virtual_library_member(Mine)
    monkeypatch.setattr(T, "_concrete_library_nodes", lambda: (slow_meta(_plain_bug)("Lib", (), {}),))
    assert T._virtual_library_member(Mine) is True  # an unanswerable check is a refusal (unchanged)


def test_the_library_twin_lets_the_alarm_through(alarm, monkeypatch):
    import jacopy.core.trust as T

    class MySum(Sum):
        pass

    f, g = j.functions("f_twin g_twin", registry=j.PropertyRegistry())
    x = MySum(f, Neg(g))
    monkeypatch.setattr(Sum, "__init__", lambda self, *kids: alarm())
    with pytest.raises(CallerAlarm):
        T.library_twin(x)
    monkeypatch.setattr(Sum, "__init__", _plain_bug)
    assert T.library_twin(x) is None  # edges the library class does not take: no twin (unchanged)


def test_reading_a_callers_edges_lets_the_alarm_through(alarm, monkeypatch):
    import jacopy.core.fields as F
    import jacopy.core.trust as T

    F.edges(Symbol("bind_fields"))  # the reader binds the fields module once
    T._edges_or_none(_Slow("s_bind"))
    monkeypatch.setattr(F, "edges", lambda node: alarm())
    with pytest.raises(CallerAlarm):
        T._edges_or_none(_Slow("s_edges"))
    monkeypatch.setattr(F, "edges", _plain_bug)
    assert T._edges_or_none(_Slow("s_edges2")) is None  # a caller node whose accessor fails (unchanged)


def test_the_library_rebuild_lets_the_alarm_through(alarm, monkeypatch):
    from jacopy.core.fields import library_rebuild

    class MySum(Sum):
        pass

    f, g = j.functions("f_reb g_reb", registry=j.PropertyRegistry())
    node = MySum(f, g)
    monkeypatch.setattr(Sum, "_rebuild", lambda self, kids: alarm(), raising=False)
    with pytest.raises(CallerAlarm):
        library_rebuild(node, (g, f))
    monkeypatch.setattr(Sum, "_rebuild", _plain_bug, raising=False)
    assert library_rebuild(node, (g, f)) is node  # the library method fails: the node stays (unchanged)


def test_the_library_class_rebuild_lets_the_alarm_through(alarm, monkeypatch):
    import jacopy.core.fields as F

    class MySum(Sum):
        pass

    f, g = j.functions("f_cls g_cls", registry=j.PropertyRegistry())
    node = MySum(f, g)
    monkeypatch.setattr(F, "_library_method", lambda cls, name: (None, None))
    monkeypatch.setattr(Sum, "__init__", lambda self, *kids: alarm())
    with pytest.raises(CallerAlarm):
        F.library_rebuild(node, (g, f))
    monkeypatch.setattr(Sum, "__init__", _plain_bug)
    assert F.library_rebuild(node, (g, f)) is node  # the class cannot hold them: the node stays (unchanged)


def test_the_library_with_slots_lets_the_alarm_through(alarm, monkeypatch):
    from jacopy.central.objects.endomorphism import EndoVF
    from jacopy.core.fields import library_with_slots

    class MyEndo(EndoVF):
        pass

    X, Y = j.vector_fields("X_slots Y_slots")
    node = MyEndo("A", X)
    monkeypatch.setattr(EndoVF, "with_slots", lambda self, *s: alarm())
    with pytest.raises(CallerAlarm):
        library_with_slots(node, Y)
    monkeypatch.setattr(EndoVF, "with_slots", _plain_bug)
    assert library_with_slots(node, Y) is node  # the library method fails: the node stays (unchanged)


# --------------------------------------------------------------------- #
# The model oracle                                                       #
# --------------------------------------------------------------------- #


@pytest.mark.parametrize("where", ["check._subexprs", "select._children", "realize_e.free_index_labels"])
def test_the_oracles_tree_scans_let_the_alarm_through(alarm, monkeypatch, where):
    pytest.importorskip("sympy")  # the model oracle needs the optional ``oracle`` extra
    import jacopy.oracle.check as C
    import jacopy.oracle.realize_e as RE
    import jacopy.oracle.select as S

    scan = {
        "check._subexprs": lambda e: list(C._subexprs(e)),
        "select._children": lambda e: list(S._children(e)),
        "realize_e.free_index_labels": lambda e: RE.free_index_labels(e, {}),
    }[where]
    monkeypatch.setattr(_Slow, "pi", property(lambda self: alarm()), raising=False)
    with pytest.raises(CallerAlarm):
        scan(_Slow("s_scan"))
    monkeypatch.setattr(_Slow, "pi", property(_plain_bug), raising=False)
    scan(_Slow("s_scan2"))  # a property that refuses: read as absent (unchanged)


def test_the_oracles_bundle_scan_lets_the_alarm_through(alarm, monkeypatch):
    pytest.importorskip("sympy")  # the model oracle needs the optional ``oracle`` extra
    from jacopy.oracle.check import _fixed_tm_dims

    monkeypatch.setattr(_Slow, "bundle", property(lambda self: alarm()), raising=False)
    with pytest.raises(CallerAlarm):
        _fixed_tm_dims([_Slow("s_bundle")])
    monkeypatch.setattr(_Slow, "bundle", property(_plain_bug), raising=False)
    assert _fixed_tm_dims([_Slow("s_bundle2")]) == set()  # unchanged


def test_the_oracles_error_boundary_lets_the_alarm_through(alarm, monkeypatch):
    pytest.importorskip("sympy")  # the model oracle needs the optional ``oracle`` extra
    import jacopy.oracle.check as C
    from jacopy.oracle.hook import on_closed

    reg = j.PropertyRegistry()
    f, h = j.functions("f_hook h_hook", registry=reg)
    monkeypatch.setattr(C, "check_equal", lambda *a, **kw: alarm())
    with pytest.raises(CallerAlarm):
        on_closed(f, h, registry=reg, mode="warn")


def test_the_oracles_error_report_lets_the_alarm_through(alarm, monkeypatch):
    pytest.importorskip("sympy")  # the model oracle needs the optional ``oracle`` extra
    import jacopy.oracle.check as C
    from jacopy.oracle.hook import on_closed

    reg = j.PropertyRegistry()
    (h,) = j.functions("h_report", registry=reg)
    monkeypatch.setattr(C, "check_equal", _plain_bug)  # an oracle bug outside strict: an UNSUPPORTED report
    monkeypatch.setattr(_Slow, "_repr_inner", lambda self: alarm(), raising=False)
    with pytest.raises(CallerAlarm):
        on_closed(_Slow("s_report"), h, registry=reg, mode="warn")
    monkeypatch.setattr(_Slow, "_repr_inner", _plain_bug, raising=False)
    report = on_closed(_Slow("s_report2"), h, registry=reg, mode="warn")
    assert "oracle-error:RuntimeError" in str(report.unsupported_type)  # unchanged
