"""K-SAG F26 order-scan reads: the scan record is kept per SLICE, not per log.

An accepted move of a factor rests on what THE order judgment's scan did not
find: no node of the factor's tree is declared ``NonCommuting``
(:func:`jacopy.central.calculus.scalars.record_order_scan`). The record was
made once per open read log; the log is consumed in slices (a rule's firing
keeps ``log[start:]``). A candidate that read the factor and was refused
held the record in ITS slice, and the rule that fired after it lost the
hypothesis: its step carried no ``NonCommuting`` fact and the proof's
``requires`` did not state it (a conditional proof read as unconditional).
The record is now replayed into every slice that asks (the same entry
objects, so a slice keeps each once), as the typing memo replays its reads.
"""

from __future__ import annotations

import pytest

from jacopy.algebra.derivation import Act, Derivation
from jacopy.central.calculus import scalars
from jacopy.central.calculus.scalars import order_movable, record_order_scan
from jacopy.central.objects import functions
from jacopy.core.properties import NonCommuting
from jacopy.core.registry import PropertyRegistry, track_reads, unique_reads
from jacopy.proof import Definition, ExpansionEngine
from jacopy.proof.result import prove

D, E = Derivation("D", degree=0), Derivation("E", degree=0)


class _Mover(Definition):
    """Asks THE order judgment whether the operand of an ``Act`` may move while deciding."""

    anchor = Act

    def __init__(self, reg, fires):
        self.reg = reg
        self.fires = fires
        self.name = "firer" if fires else "rejecter"

    def matches(self, e):
        if not isinstance(e, Act):
            return False
        order_movable(e.arg, self.reg)
        return self.fires and e.op == E

    def rewrite(self, e):
        return Act(D, e.arg)


def _run(with_rejecter):
    reg = PropertyRegistry()
    (x,) = functions("x", registry=reg)
    rules = [_Mover(reg, False), _Mover(reg, True)] if with_rejecter else [_Mover(reg, True)]
    result = prove(Act(E, x), Act(D, x), engine=ExpansionEngine(rules), registry=reg)
    return result, x


def _noncommuting_facts(step):
    return [f for f in step.registry_facts if f.prop_cls is NonCommuting]


def _requires_names(result):
    return sorted(str(getattr(a, "name", a)) for a in result.requires)


@pytest.mark.parametrize("with_rejecter", [False, True], ids=["firer-alone", "rejecter-then-firer"])
def test_the_firing_step_carries_the_absent_noncommuting_read(with_rejecter):
    result, x = _run(with_rejecter)
    assert result.status == "CLOSED"
    (step,) = [s for s in result.chain.steps if s.rule == "firer"]
    facts = _noncommuting_facts(step)
    assert len(facts) == 1 and facts[0].expr is x and not facts[0].declared and facts[0].raw
    assert any("NonCommuting" in str(a) for a in result.requires)


def test_an_earlier_refused_candidate_changes_no_requirement():
    """The refused candidate read the same answer first: the proof rests on the same conditions."""
    alone, _ = _run(False)
    after_rejecter, _ = _run(True)
    assert _requires_names(alone) == _requires_names(after_rejecter)


def test_a_later_slice_of_the_same_log_holds_the_scan_record():
    reg = PropertyRegistry()
    (x,) = functions("x", registry=reg)
    with track_reads() as log:
        record_order_scan(x, reg)
        start = len(log)
        record_order_scan(x, reg)
        later = log[start:]
    assert [e for e in later if e[0] is x and e[1] is NonCommuting and e[2] is None]


def test_the_record_is_walked_once_and_replayed_as_the_same_entries(monkeypatch):
    """The memo still saves the walk: a second ask in the same log replays the first scan's entry
    objects, so a slice holding both keeps each once (``unique_reads``)."""
    import jacopy.core.fields as fields

    walks = []
    real = fields.iter_identity_nodes

    def counting(c):
        walks.append(c)
        return real(c)

    monkeypatch.setattr(fields, "iter_identity_nodes", counting)
    scalars._SCAN_RECORDED.clear()
    reg = PropertyRegistry()
    (x,) = functions("x", registry=reg)
    with track_reads() as log:
        record_order_scan(x, reg)
        first = list(log)
        record_order_scan(x, reg)
        second = log[len(first):]
    assert len(walks) == 1
    assert first and len(second) == len(first) and all(a is b for a, b in zip(first, second))
    assert unique_reads(log) == first


def test_a_registry_change_walks_again():
    scalars._SCAN_RECORDED.clear()
    reg = PropertyRegistry()
    (x,) = functions("x", registry=reg)
    with track_reads() as log:
        record_order_scan(x, reg)
        reg.declare(x, NonCommuting())
        start = len(log)
        record_order_scan(x, reg)
        later = log[start:]
    assert [e for e in later if e[0] is x and e[1] is NonCommuting and e[2] is not None]
