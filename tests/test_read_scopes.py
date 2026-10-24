"""J-012 — registry reads are attributed to the evidence they justify.

A step's registry hypotheses are the answers its EQUALITY depends on.
A rule that runs a recorded sub-proof inside its own decision (a modulo
citation's normalization, a cited theorem's lazy proof) runs it in an
EVIDENCE read scope: the answers the sub-proof's recorded steps (or the
cited theorem's requirements) carry stay on that record; answers that
only steered it (inner candidates that never fired) are not hypotheses
of the citing step. Decision scopes keep today's behaviour.
"""

from __future__ import annotations

import ast
import pathlib

import pytest

import jacopy
from jacopy.algebra.derivation import Act, Derivation
from jacopy.core.expr import Integer, Neg, Sum, Symbol
from jacopy.core.properties import Graded, Scalar
from jacopy.core.registry import (
    EVIDENCE_SCOPE_CALLERS,
    PropertyRegistry,
    begin_reads,
    end_reads,
    evidence_reads,
    track_reads,
)
from jacopy.proof import Definition, ExpansionEngine, Theorem
from jacopy.proof.result import prove
from jacopy.proof.theorems import TheoremDefinition, check_citation

x, u, q, w, k = (Symbol(n) for n in "xuqwk")
D, E = Derivation("D", degree=0), Derivation("E", degree=0)


class Table(Definition):
    anchor = Act
    name = "table"

    def __init__(self, table):
        self.t = table

    def matches(self, e):
        return isinstance(e, Act) and (e.op, e.arg) in self.t

    def rewrite(self, e):
        return self.t[(e.op, e.arg)]


class Steer(Definition):
    """Never fires; its decision reads ``sym`` (a steering read)."""

    anchor = None
    name = "steer"

    def __init__(self, reg, sym):
        self.reg = reg
        self.sym = sym

    def matches(self, e):
        self.reg.get(self.sym, Scalar)
        return False

    def rewrite(self, e):  # pragma: no cover
        return e


class FiredReader(Definition):
    """Fires on ``E(x)`` and reads ``sym`` while deciding (a hypothesis)."""

    anchor = Act
    name = "fired reader"

    def __init__(self, reg, sym):
        self.reg = reg
        self.sym = sym

    def matches(self, e):
        self.reg.get(self.sym, Scalar)
        return e == Act(E, x)

    def rewrite(self, e):
        return Act(D, x)


def _reg():
    reg = PropertyRegistry()
    for s in (x, u, q):
        reg.declare(s, Graded(0))
    return reg


def _modulo_theorem(reg, modulo_rules):
    gens = Table({(D, x): u})
    t1 = prove(Sum(Act(D, x), Neg(u)), Integer(0), engine=ExpansionEngine([gens]), registry=reg)
    T1 = Theorem("T1", "D(x) - u = 0", Sum(Act(D, x), Neg(u)), Integer(0), t1.chain).with_structural_requires(reg)
    lhs = Sum(Act(E, x), Neg(u), q)
    r = prove(lhs, q, engine=ExpansionEngine([TheoremDefinition(T1, modulo=ExpansionEngine(modulo_rules)), gens]), registry=reg)
    assert r.status == "CLOSED"
    return Theorem("T2", "E(x) - u + q = q", lhs, q, r.chain).with_structural_requires(reg)


def _mentions(theorem, sym):
    return any(f.expr == sym for f in theorem.registry_facts)


def test_a_steering_read_inside_a_modulo_citation_is_not_a_hypothesis():
    reg = _reg()
    T2 = _modulo_theorem(reg, [Table({(E, x): Act(D, x)}), Steer(reg, w)])
    assert not _mentions(T2, w)
    other = _reg()
    other.declare(w, Scalar())
    assert check_citation(T2, ExpansionEngine([Table({(D, x): u})]), registry=other).ok


@pytest.mark.parametrize("order", ["reader first", "steer first"])
def test_a_fired_rule_read_inside_a_modulo_citation_is_kept(order):
    # no lost fact: the answer a FIRED modulo rule consulted is a hypothesis
    reg = _reg()
    rules = [FiredReader(reg, k), Steer(reg, w)]
    if order == "steer first":
        rules.reverse()
    T2 = _modulo_theorem(reg, rules)
    assert _mentions(T2, k) and not _mentions(T2, w)
    other = _reg()
    other.declare(k, Scalar())   # the answer the proof depended on differs
    assert not check_citation(T2, ExpansionEngine([Table({(D, x): u})]), registry=other).ok


def test_scopes_nest_and_close_on_exceptions():
    with track_reads() as outer:
        with evidence_reads() as ev:
            ev.append("evidence")
            with track_reads() as inner:
                inner.append("decision inside evidence")
        assert ev == ["evidence", "decision inside evidence"]
        assert outer == []                       # evidence never reaches the outer log
        with pytest.raises(ZeroDivisionError):
            with evidence_reads() as ev2:
                ev2.append("lost")
                1 / 0
        assert outer == []
        with track_reads() as dec:
            dec.append("kept")
    assert outer == ["kept"]
    from jacopy.core.registry import _READS

    assert getattr(_READS, "stack", []) == []


def test_end_reads_takes_no_partial_hand_over():
    import inspect

    assert list(inspect.signature(end_reads).parameters) == ["log"]
    log = begin_reads()
    end_reads(log)


def test_only_the_listed_library_callers_open_an_evidence_scope():
    root = pathlib.Path(jacopy.__file__).parent
    found = set()
    for path in sorted(root.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        mod = ".".join(path.relative_to(root.parent).with_suffix("").parts)
        for owner in ast.walk(tree):
            bodies = owner.body if isinstance(owner, (ast.Module, ast.ClassDef)) else ()
            for fn in bodies:
                if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                for node in ast.walk(fn):
                    if isinstance(node, ast.Name) and node.id == "evidence_reads" and isinstance(node.ctx, ast.Load):
                        qual = f"{mod}.{owner.name}.{fn.name}" if isinstance(owner, ast.ClassDef) else f"{mod}.{fn.name}"
                        found.add(qual)
    found.discard("jacopy.core.registry.evidence_reads")
    assert found == set(EVIDENCE_SCOPE_CALLERS)


def test_cited_rule_hypotheses_do_not_depend_on_consultation_order():
    """A CitedTheoremMixin rule's lazy proof runs in an evidence scope: the
    two steps of a rule that fires twice carry the same own facts, and
    neither carries the lazy proof's reads."""
    from jacopy.packages.generalized._cited_rule import CitedTheoremMixin

    reg = _reg()

    class Cited(CitedTheoremMixin, Definition):
        anchor = Act
        name = "cited"

        def __init__(self, reg):
            self.reg = reg

        def _prove_cited(self):
            self.reg.get(w, Scalar)       # read by the lazy proof only
            r = prove(Act(D, x), u, engine=ExpansionEngine([Table({(D, x): u})]), registry=self.reg)
            return Theorem("Dx", "D(x) = u", Act(D, x), u, r.chain).with_structural_requires(reg)

        def matches(self, e):
            return e == Act(D, x) and self._licensed()

        def rewrite(self, e):
            return u

    eng = ExpansionEngine([Cited(reg)])
    _, s1 = eng.expand_once(Act(D, x))
    _, s2 = eng.expand_once(Act(D, x))
    assert s1.registry_facts == s2.registry_facts
    assert not any(f.expr == w for f in s1.registry_facts)
