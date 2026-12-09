"""K-SAG F26 speed phase 1, item 1: the gate step and the step-definedness
step pass on the caller's and the structures' declarations of a read log
(``USER_READ`` / ``STRUCTURE_READ`` entries) and nothing else. A library
registry read becomes a :class:`RegistryFact`, which neither step passes
on, so it is not converted at all; the declarations passed on are the same
objects in the same first-seen order. A read whose conversion may run the
caller's code (a caller's node as its subject, a caller's value in its
payload) is converted as before: the caller's code runs the same way.
"""

from __future__ import annotations

import collections

import jacopy.proof.registry_facts as RF
from jacopy.central.objects import functions
from jacopy.central.objects.kind import kind_of, typing_run
from jacopy.core.expr import Product, Symbol, Sum
from jacopy.core.properties import Graded
from jacopy.core.registry import PropertyRegistry, track_reads
from jacopy.core.trust import USER_READ, UserDeclaration
from jacopy.proof.registry_facts import facts_from_log
from jacopy.proof.result import _is_user_fact, gate_declarations_step, step_conditions_step


def _library_log():
    reg = PropertyRegistry()
    f, g, h = functions("f g h", registry=reg)
    e = Sum(Product(f, g), Product(f, h))
    with typing_run():
        with track_reads() as log:
            kind_of(e, reg)
            kind_of(Product(g, h), reg)
    assert log and all(len(entry) == 3 for entry in log)
    return e, list(log)


def _counting(monkeypatch):
    calls = collections.Counter()
    real = RF.property_content

    def property_content(prop):
        calls["property_content"] += 1
        return real(prop)

    monkeypatch.setattr(RF, "property_content", property_content)
    return calls


def test_the_gate_steps_convert_no_library_read(monkeypatch):
    start, log = _library_log()
    calls = _counting(monkeypatch)
    assert gate_declarations_step(start, log) is None
    assert step_conditions_step(start, log) is None
    assert calls["property_content"] == 0, calls


def _reference(log):
    return tuple(f for f in facts_from_log(log) if _is_user_fact(f))


def _mixed_log():
    start, log = _library_log()
    a, b = Symbol("a"), Symbol("b")
    da = UserDeclaration(a, statement="is a caller's constant")
    db = UserDeclaration(b, statement="is a caller's unit")
    mixed = [log[0], (b, UserDeclaration, db, USER_READ), *log[1:], (a, UserDeclaration, da, USER_READ),
             (b, UserDeclaration, db, USER_READ), *log]
    return start, mixed, (db, da)


def test_the_gate_step_passes_on_the_same_declarations_in_the_same_order():
    start, log, declared = _mixed_log()
    assert _reference(log) == declared
    step = gate_declarations_step(start, log)
    assert step is not None
    assert step.registry_facts[:len(declared)] == declared
    assert all(x is y for x, y in zip(step.registry_facts, declared))


def test_the_step_definedness_step_passes_on_the_same_declarations_in_the_same_order():
    start, log, declared = _mixed_log()
    step = step_conditions_step(start, log)
    assert step is not None
    assert step.registry_facts[:len(declared)] == declared
    assert all(x is y for x, y in zip(step.registry_facts, declared))


CALLER = collections.Counter()


class _CallerSymbol(Symbol):
    """A caller's node: its identity accessors are the caller's code (counted)."""

    def _key(self):
        CALLER["_key"] += 1
        return Symbol._key(self)

    def __getattribute__(self, name):
        if not name.startswith("__"):
            CALLER["getattr:" + name] += 1
        return object.__getattribute__(self, name)


def test_a_read_of_a_callers_node_is_converted_as_before():
    reg = PropertyRegistry()
    y = _CallerSymbol("y")
    reg.declare(y, Graded(0))
    with track_reads() as log:
        kind_of(Sum(y, y), reg)
    caller_reads = [entry for entry in log if type(entry[0]) is _CallerSymbol]
    assert caller_reads
    CALLER.clear()
    _reference(caller_reads)
    expected = dict(CALLER)
    assert expected, "the conversion runs the caller's code"
    for step in (gate_declarations_step, step_conditions_step):
        CALLER.clear()
        assert step(y, caller_reads) is None
        assert dict(CALLER) == expected, (step.__name__, dict(CALLER), expected)
