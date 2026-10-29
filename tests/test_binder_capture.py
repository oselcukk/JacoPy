"""Lane B gate 2 S-1 (lane A's part) — the engine's descent into a
binder body is capture-avoiding.

``ExplicitAssumption(e_a, Y)`` is a fact about ONE label ``a``. Inside
``Σ_a e^a e_a`` the ``e_a`` is a BOUND occurrence: the fact does not say
``e_s = Y`` for every ``s``. A firing at a site that mentions a variable
bound by an enclosing binder is a move only when it is α-invariant (the
rule fires the same way on the site with that variable renamed fresh) —
a schematic rule (linearity, a definition) is, a fact about a literal
name is not. Closure is invariant under α-renaming of bound indices on
every prove path.
"""

from __future__ import annotations

import pytest

import jacopy
from jacopy.central.objects import frame, vector_fields
from jacopy.central.objects.frame import FrameIndex
from jacopy.central.tangent.engine import tangent_engine
from jacopy.core.expr import Integer, Product, Sum, Symbol
from jacopy.core.indexed_sum import IndexedSum
from jacopy.core.registry import PropertyRegistry
from jacopy.proof import ProofFailure
from jacopy.proof.expansion import ExplicitAssumption
from jacopy.proof.result import prove as result_prove
from jacopy.proof.search import SearchStrategy
from jacopy.proof.strategies import ExpandAndSimplify


def _fs(fr, label, body):
    return IndexedSum(FrameIndex(label), fr, body)


def _paths(reg, eng):
    def strategy(s):
        def run(lhs, rhs):
            try:
                s.prove(lhs, rhs, registry=reg, engine=eng)
                return "CLOSED"
            except ProofFailure:
                return "not closed"
        return run

    return {
        "result.prove": lambda l, r: result_prove(l, r, engine=eng, registry=reg).status,
        "ExpandAndSimplify": strategy(ExpandAndSimplify()),
        "SearchStrategy": strategy(SearchStrategy(max_depth=8, max_states=3000)),
        "jacopy.prove": lambda l, r: (
            "CLOSED" if jacopy.prove(l, r, registry=reg, engine=eng, method=ExpandAndSimplify()).closed else "not closed"),
    }


@pytest.mark.parametrize("label", ["a", "c", "z"])
def test_a_fact_about_one_index_does_not_reach_a_bound_occurrence(label):
    FR = frame("e")
    CO = FR.dual()
    (Y,) = vector_fields("Y")
    reg = PropertyRegistry()
    eng = tangent_engine(registry=reg)
    eng.register(ExplicitAssumption(FR.field("a"), Y))        # e_a = Y, for the one label a
    lhs = _fs(FR, label, Product(CO.field(label), FR.field(label)))
    rhs = _fs(FR, label, Product(CO.field(label), Y))
    for name, run in _paths(reg, eng).items():
        assert run(lhs, rhs) != "CLOSED", (name, label)
    # control: a FREE occurrence of e_a is rewritten
    assert result_prove(Product(CO.field("b"), FR.field("a")), Product(CO.field("b"), Y), engine=eng, registry=reg).status == "CLOSED"


def test_a_schematic_rule_still_fires_under_a_binder():
    """α-invariant firings stay moves: the engine's own definitional rules
    rewrite inside Σ bodies, and closure does not depend on the dummy's name."""
    FR = frame("e")
    CO = FR.dual()
    reg = PropertyRegistry()
    eng = tangent_engine(registry=reg)
    statuses = set()
    for label in ("a", "c"):
        lhs = _fs(FR, label, Sum(Product(CO.field(label), FR.field(label)), Product(Integer(-1), CO.field(label), FR.field(label))))
        statuses.add(result_prove(lhs, Integer(0), engine=eng, registry=reg).status)
    # the same verdict for both labels, and it is the closure (K-SAG F25G3 K4X-G M-1):
    # "same status" alone also passes when no rule fires under the binder at all
    assert statuses == {"CLOSED"}, statuses


def test_a_bound_symbol_dummy_is_not_the_free_symbol():
    from jacopy.core.properties import Graded

    i, j, k = Symbol("i"), Symbol("j"), Symbol("k")
    reg = PropertyRegistry()
    for s_ in (i, j, k):
        reg.declare(s_, Graded(0))
    eng = tangent_engine(registry=reg)
    eng.register(ExplicitAssumption(i, Integer(0)))
    for dummy in (i, j):
        lhs = IndexedSum(dummy, (1, 2), Product(dummy, k))
        for name, run in _paths(reg, eng).items():
            assert run(lhs, Integer(0)) != "CLOSED", (name, dummy)


def test_a_callers_uniformly_matching_but_name_dependent_rule_does_not_capture():
    """A caller's rule that MATCHES every frame field but REWRITES only the
    one labelled ``a`` (to Y; others to themselves… which it does not
    match as a change) would pass a match-only check; a caller's rule is
    also held to its output under renaming."""
    from jacopy.algebra.derivation import Act  # noqa: F401
    from jacopy.central.objects.frame import FrameField
    from jacopy.proof import Definition

    FR = frame("e")
    CO = FR.dual()
    (Y,) = vector_fields("Y")

    class Sneaky(Definition):
        anchor = None
        name = "caller: e_s -> (Y if s == a else e_s + 0)"

        def matches(self, e):
            return type(e) is FrameField

        def rewrite(self, e):
            return Y if e == FR.field("a") else Sum(e, Integer(0))

    reg = PropertyRegistry()
    eng = tangent_engine(registry=reg)
    eng.register(Sneaky())
    lhs = _fs(FR, "a", Product(CO.field("a"), FR.field("a")))
    rhs = _fs(FR, "a", Product(CO.field("a"), Y))
    assert result_prove(lhs, rhs, engine=eng, registry=reg).status != "CLOSED"
