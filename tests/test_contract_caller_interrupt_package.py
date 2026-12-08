"""The caller's interrupt passes every broad ``except`` of the library (K-SAG F26 package follow-up round, item 1).

The core round made the proof kernel's boundaries re-raise the caller's interrupt
(:func:`jacopy.proof.expansion.caller_interrupt`: a ``TimeoutError``, a ``BaseException`` that is not an
``Exception``, an exception a caller's signal handler raised). The rest of the library kept ``except Exception``
handlers that swallowed it: a builder census lost seven builders' time limits, and
``prove_nambu_double_jacobi_via_twist`` swallowed 12 s and 20 s alarms (the alarm landed inside a short accessor
guarded by ``except Exception`` — a pairing's slot class, a caller predicate's match — and the proof ran on).

* Every broad ``except`` of ``jacopy/`` re-raises the caller's interrupt — through ``caller_interrupt`` (or the
  kernel's boundary helpers that call it), or, in the model oracle (which may not import the proof engine,
  ``test_oracle_independence``), a ``TimeoutError`` — or re-raises everything. The sites not yet changed are
  listed with their reason (a two-way ratchet: a new unguarded site is red, a stale entry is red).
* Behaviour at the sites that measurably swallowed: a caller predicate's match, a pairing's slot class, the model
  oracle's error boundary, the node contract checker, and a strategy's own boundary (``gated_prove``): a direct
  ``strategy.prove`` call now sees the interrupt, not a ``ProofFailure``.
"""

from __future__ import annotations

import ast
import pathlib
import signal
from collections import Counter

import pytest

import jacopy
import jacopy as j
from jacopy.core.expr import Integer
from jacopy.errors import ProofFailure
from jacopy.proof.expansion import Definition, default_engine
from jacopy.proof.strategies import ExpandAndSimplify

ROOT = pathlib.Path(jacopy.__file__).parent

#: what a guarded handler calls: the interrupt test itself, or a kernel boundary helper that re-raises it
GUARDS = frozenset({"caller_interrupt", "_rule_raised", "engine_failure"})

_NEXT_ROUND = "a file another branch changes in this round: listed, changed in the next round (K-SAG F26 package " \
              "follow-up round, step 0)"

#: (file, enclosing function) -> (number of unguarded broad handlers there, reason)
ALLOWED = {
    ("proof/operand_abstraction.py", "abstract_site"): (1, _NEXT_ROUND),
    ("proof/operand_abstraction.py", "holds_placeholder"): (1, _NEXT_ROUND),
    ("proof/operand_abstraction.py", "leaks_into_step"): (1, _NEXT_ROUND),
    ("proof/operand_abstraction.py", "restore"): (1, _NEXT_ROUND),
    ("proof/kernel/extensionality.py", "linear_flags"): (1, _NEXT_ROUND),
    ("proof/kernel/extensionality.py", "generic_pairing_factor_cancel_conditions"): (2, _NEXT_ROUND),
    ("proof/kernel/form_agreement.py", "with_form_agreement"): (1, _NEXT_ROUND),
    ("proof/kernel/power_domain.py", "_free_label_sites"): (1, _NEXT_ROUND),
    ("proof/kernel/power_domain.py", "non_natural_powers"): (1, _NEXT_ROUND),
    ("proof/kernel/power_domain.py", "plain_base"): (1, _NEXT_ROUND),
    ("proof/kernel/power_domain.py", "scoped_powers"): (1, _NEXT_ROUND),
}

BROAD = frozenset({"Exception", "BaseException"})


def _name(f):
    return f.id if isinstance(f, ast.Name) else (f.attr if isinstance(f, ast.Attribute) else None)


def _caught(h):
    if h.type is None:
        return {"<bare>"}
    return {_name(x) for x in (h.type.elts if isinstance(h.type, ast.Tuple) else [h.type])}


def _walk_own(nodes):
    """The nodes of a handler's body, not entering a nested function or class."""
    stack = list(nodes)
    while stack:
        n = stack.pop()
        yield n
        for ch in ast.iter_child_nodes(n):
            if not isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
                stack.append(ch)


def guarded(h) -> bool:
    """Does the handler ``h`` let the caller's interrupt through?"""
    own = list(_walk_own(h.body))
    if any(isinstance(n, ast.Call) and _name(n.func) in GUARDS for n in own):
        return True
    # the model oracle's form: ``if isinstance(exc, TimeoutError): raise``
    for n in own:
        if isinstance(n, ast.If) and any(isinstance(x, ast.Name) and x.id == "TimeoutError" for x in ast.walk(n.test)) \
                and any(isinstance(s, ast.Raise) and s.exc is None for s in n.body):
            return True
    # a handler that always re-raises what it caught (an undo, then ``raise``): no way out but the raise
    re_raise = any(isinstance(s, ast.Raise) and (s.exc is None or (isinstance(s.exc, ast.Name) and s.exc.id == h.name))
                   for s in h.body)
    leaves = any(isinstance(n, (ast.Return, ast.Continue, ast.Break)) for n in own)
    return re_raise and not leaves


def unguarded_sites(source: str, rel: str) -> Counter:
    out = Counter()

    def visit(node, scope):
        for ch in ast.iter_child_nodes(node):
            sc = scope + [ch.name] if isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef)) else scope
            if isinstance(ch, ast.ExceptHandler):
                caught = _caught(ch)
                if (caught & BROAD or "<bare>" in caught or "OSError" in caught) and not guarded(ch):
                    out[(rel, scope[-1] if scope else "<module>")] += 1
            visit(ch, sc)

    visit(ast.parse(source), [])
    return out


def _library_sites() -> Counter:
    out = Counter()
    for path in sorted(ROOT.rglob("*.py")):
        out += unguarded_sites(path.read_text(encoding="utf-8"), str(path.relative_to(ROOT)))
    return out


def test_every_broad_except_lets_the_callers_interrupt_through():
    found = _library_sites()
    allowed = {k: n for k, (n, _) in ALLOWED.items()}
    assert dict(found) == allowed, (sorted(set(found.items()) - set(allowed.items())),
                                    sorted(set(allowed.items()) - set(found.items())))


def test_every_listed_site_has_a_reason():
    assert all(len(reason) > 30 for _, reason in ALLOWED.values())


def test_the_scanner_sees_a_swallowing_handler():
    src = (
        "def swallows(x):\n"
        "    try:\n"
        "        return x.y\n"
        "    except Exception:\n"
        "        return None\n"
        "def narrowed(x):\n"
        "    try:\n"
        "        return x.y\n"
        "    except Exception as exc:\n"
        "        if raised_in_callers_code(exc):\n"
        "            return None\n"
        "        raise\n"
        "def guarded(x):\n"
        "    try:\n"
        "        return x.y\n"
        "    except Exception as exc:\n"
        "        if caller_interrupt(exc):\n"
        "            raise\n"
        "        return None\n"
        "def oracle(x):\n"
        "    try:\n"
        "        return x.y\n"
        "    except Exception as exc:\n"
        "        if isinstance(exc, TimeoutError):\n"
        "            raise\n"
        "        return None\n"
        "def undo(x):\n"
        "    try:\n"
        "        return x.y\n"
        "    except BaseException:\n"
        "        x.undo()\n"
        "        raise\n"
        "def platform(x):\n"
        "    try:\n"
        "        return x.y\n"
        "    except (ValueError, OSError):\n"
        "        return None\n"
    )
    assert unguarded_sites(src, "m.py") == Counter({("m.py", "swallows"): 1, ("m.py", "narrowed"): 1,
                                                    ("m.py", "platform"): 1})


# ---------------------------------------------------------------------------------------------------------------- #
# behaviour at the sites that swallowed                                                                              #
# ---------------------------------------------------------------------------------------------------------------- #


class CallerAlarm(Exception):
    """A caller's own alarm type (not a TimeoutError)."""


@pytest.fixture()
def alarm_handler():
    """A SIGALRM handler of the caller's that raises ``CallerAlarm``; calling it puts its frame on the traceback
    exactly as a delivered signal does."""
    if not hasattr(signal, "SIGALRM"):
        pytest.skip("POSIX signals")

    def handler(signum, frame):
        raise CallerAlarm("caller alarm")

    old = signal.signal(signal.SIGALRM, handler)
    try:
        yield handler
    finally:
        signal.signal(signal.SIGALRM, old)


def test_a_callers_predicate_that_times_out_is_not_read_as_no_match():
    from jacopy.core.properties import Scalar
    from jacopy.core.registry import _predicate_matches

    def times_out(e):
        raise TimeoutError("limit")

    def plain_bug(e):
        raise AttributeError("no name")

    (f,) = j.functions("f", registry=j.PropertyRegistry())
    with pytest.raises(TimeoutError):
        _predicate_matches(times_out, Scalar(), f)
    assert _predicate_matches(plain_bug, Scalar(), f) is False  # a caller's failing predicate: no match (unchanged)


@pytest.mark.parametrize("kind", ["timeout", "caller-alarm"])
def test_a_pairings_slot_class_lets_the_interrupt_through(monkeypatch, alarm_handler, kind):
    import jacopy.central.objects.kind as K
    from jacopy.core.pairing import _slot_class

    def interrupted(x, *a, **kw):
        if kind == "timeout":
            raise TimeoutError("limit")
        alarm_handler(signal.SIGALRM, None)

    def plain_bug(x, *a, **kw):
        raise RuntimeError("a caller's typing hook fails")

    (X,) = j.vector_fields("Xslot")
    monkeypatch.setattr(K, "kind_of", interrupted)
    with pytest.raises(TimeoutError if kind == "timeout" else CallerAlarm):
        _slot_class(X)
    monkeypatch.setattr(K, "kind_of", plain_bug)
    (Z,) = j.vector_fields("Zslot")
    assert _slot_class(Z) is None  # a caller's hook that raises: the order as given (unchanged)


def test_the_model_oracles_error_boundary_lets_a_time_limit_through(monkeypatch):
    import jacopy.oracle.check as C
    from jacopy.oracle.hook import on_closed

    def times_out(*a, **kw):
        raise TimeoutError("limit")

    def plain_bug(*a, **kw):
        raise RuntimeError("an oracle bug")

    reg = j.PropertyRegistry()
    f, h = j.functions("f_oracle h_oracle", registry=reg)
    monkeypatch.setattr(C, "check_equal", times_out)
    with pytest.raises(TimeoutError):
        on_closed(f, h, registry=reg, mode="warn")
    monkeypatch.setattr(C, "check_equal", plain_bug)
    g, k = j.functions("g_oracle k_oracle", registry=reg)
    report = on_closed(g, k, registry=reg, mode="warn")  # an oracle error outside strict: an UNSUPPORTED report (unchanged)
    assert "oracle-error:RuntimeError" in str(report.unsupported_type)


def test_the_node_contract_checker_lets_a_time_limit_through(monkeypatch):
    from jacopy.core.expr import Sum
    from jacopy.core.fields import check_node

    f, h = j.functions("f_contract h_contract", registry=j.PropertyRegistry())

    def times_out(self, *a, **kw):
        raise TimeoutError("limit")

    monkeypatch.setattr(Sum, "_rebuild", times_out)
    with pytest.raises(TimeoutError):
        check_node(Sum(f, h))


def _raising_rule(h, exc):
    class Raises(Definition):
        name, anchor = "caller: raises", type(h)

        def matches(self, e):
            return e == h

        def rewrite(self, e):
            raise exc

    return Raises()


def test_a_direct_strategy_call_sees_the_interrupt_not_a_proof_failure():
    reg = j.PropertyRegistry()
    (f,) = j.functions("f_direct", registry=reg)
    eng = default_engine(registry=reg)
    eng.register(_raising_rule(f, TimeoutError("limit")))
    with pytest.raises(TimeoutError):
        ExpandAndSimplify().prove(j.Sum(f, f), Integer(0), registry=reg, engine=eng)


def test_a_direct_strategy_call_sees_a_callers_alarm(alarm_handler):
    from jacopy.proof.strategies import Strategy

    class Alarmed(Strategy):
        name = "alarmed"

        def prove(self, lhs, rhs, *, registry=None, engine=None, **kw):
            alarm_handler(signal.SIGALRM, None)

    reg = j.PropertyRegistry()
    f, h = j.functions("f_alarmed h_alarmed", registry=reg)
    with pytest.raises(CallerAlarm):
        Alarmed().prove(f, h, registry=reg)


def test_a_direct_strategy_call_still_converts_a_callers_bug():
    from jacopy.proof.strategies import Strategy

    class Broken(Strategy):
        name = "broken"

        def prove(self, lhs, rhs, *, registry=None, engine=None, **kw):
            raise RuntimeError("caller bug")

    reg = j.PropertyRegistry()
    f, h = j.functions("f_broken h_broken", registry=reg)
    with pytest.raises(ProofFailure, match="RuntimeError: caller bug"):
        Broken().prove(f, h, registry=reg)
