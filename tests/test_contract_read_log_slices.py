"""K-SAG F26 speed phase 1: the read log is consumed in SLICES.

A rule's firing records the registry reads made from its own start mark on
(``log[start:]`` in ``ExpansionEngine._firings``); a :func:`kind_of`
computation keeps the reads made from its own start mark on (the memo's
``store``) and replays them on a hit. An answer read by an earlier
candidate (or an earlier sibling ``kind_of``) is still an answer the later
one rests on: a de-duplication of the log may never take a read out of a
later slice because an earlier slice of the same log holds the same entry.
Losing it would leave a step without its hypothesis (a conditional proof
read as unconditional).
"""

from __future__ import annotations

import pytest

from jacopy.algebra.derivation import Act, Derivation
from jacopy.central.objects import functions
from jacopy.central.objects.kind import kind_cache, kind_of
from jacopy.core.expr import Product, Symbol
from jacopy.core.properties import Graded
from jacopy.core.registry import PropertyRegistry, track_reads
from jacopy.proof import Definition, ExpansionEngine
from jacopy.proof.result import prove

D, E = Derivation("D", degree=0), Derivation("E", degree=0)


class _Typer(Definition):
    """Reads the type of the operand of an ``Act`` while deciding."""

    anchor = Act

    def __init__(self, reg, fires):
        self.reg = reg
        self.fires = fires
        self.name = "firer" if fires else "rejecter"

    def matches(self, e):
        if not isinstance(e, Act):
            return False
        kind_of(e.arg, self.reg)
        return self.fires and e.op == E

    def rewrite(self, e):
        return Act(D, e.arg)


def _world():
    reg = PropertyRegistry()
    x = Symbol("x")
    reg.declare(x, Graded(1))
    return reg, x


def _firing_steps(result):
    return [s for s in result.chain.steps if s.rule == "firer"]


def _reads_degree_of(step, x) -> bool:
    return any(f.prop_cls is Graded and f.expr == x for f in step.registry_facts)


@pytest.mark.parametrize("rejecters", [1, 2])
def test_a_firing_keeps_the_read_an_earlier_rejected_candidate_made(rejecters):
    reg, x = _world()
    rules = [_Typer(reg, False) for _ in range(rejecters)] + [_Typer(reg, True)]
    r = prove(Act(E, x), Act(D, x), engine=ExpansionEngine(rules), registry=reg)
    assert r.status == "CLOSED", r
    steps = _firing_steps(r)
    assert steps and all(_reads_degree_of(s, x) for s in steps), [s.registry_facts for s in steps]


def test_the_firing_alone_reads_the_same_degree():
    # the reference: with no earlier candidate the firing records the read; the test above asks the same
    reg, x = _world()
    r = prove(Act(E, x), Act(D, x), engine=ExpansionEngine([_Typer(reg, True)]), registry=reg)
    assert r.status == "CLOSED" and all(_reads_degree_of(s, x) for s in _firing_steps(r))


def _siblings():
    reg = PropertyRegistry()
    f, g, h = functions("f g h", registry=reg)
    return reg, f, Product(f, g), Product(f, h)


def _mentions(log, node) -> bool:
    return any(type(e) is tuple and e[0] is node for e in log)


def test_a_sibling_kind_of_keeps_the_read_an_earlier_sibling_made():
    reg, f, b, c = _siblings()
    with kind_cache(reg):
        with track_reads() as cold:
            kind_of(b, reg)  # types f: its degree read
            kind_of(c, reg)  # types f again (a memo hit): c's computation rests on the same read
        assert _mentions(cold, f)
        with track_reads() as warm:
            kind_of(c, reg)  # answered from the memo: c's own reads replayed
    assert _mentions(warm, f), warm


def test_a_sibling_kind_of_alone_reads_the_same_degree():
    reg, f, b, c = _siblings()
    with kind_cache(reg):
        kind_of(c, reg)
        with track_reads() as warm:
            kind_of(c, reg)
    assert _mentions(warm, f), warm
