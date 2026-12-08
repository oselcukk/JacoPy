"""The literature source of a caller's own STRUCTURE (provider protocol)
(K-SAG F26 side lane, user references, second item).

A provider may name an optional ``source``: a step of one of its rules
that has no source of its own shows the structure's; a rule's own source
wins. The source is display metadata only: the same structure with and
without it gives the same verdict, the same ``requires``, the same rule
keys, and a theorem proved under one is citable under the other.
"""

from __future__ import annotations

import pytest

import jacopy
from jacopy.bibliography import cite, reference_scope, register_reference, user_references
from jacopy.core.expr import Symbol
from jacopy.display import chain_to_ascii
from jacopy.proof.chain import ProofChain
from jacopy.proof.expansion import Definition, ExpansionEngine
from jacopy.proof.theorems import Theorem, TheoremBook, check_citation
from jacopy.research.providers import require_provider, structure_rules

A, B, C = Symbol("a"), Symbol("b"), Symbol("c")


@pytest.fixture(autouse=True)
def _no_leak():
    assert user_references() == ()
    with reference_scope():
        register_reference("Doe2026", authors=(("Doe", "J."),), title="Notes", year=2026, kind="unpublished")
        yield
    assert user_references() == ()


class _Owned(Definition):
    role = "assumption"

    def __init__(self, owner=None):
        self.owner = owner


class AtoB(_Owned):
    name = "a -> b"

    def matches(self, e):
        return e == A

    def rewrite(self, e):
        return B


class BtoC(_Owned):
    name = "b -> c"
    source = cite("Uchino2002", "Section 1")   # a rule's own source wins

    def matches(self, e):
        return e == B

    def rewrite(self, e):
        return C


class MyStructure:
    """A caller's provider; ``source`` is optional and is not identity."""

    AXIOMS = {"ab": AtoB, "bc": BtoC}

    def __init__(self, declared=("ab", "bc"), source=None):
        self.name = "S"
        self.declarations = frozenset(declared)
        self.source = source

    def declares(self, k):
        return k in self.declarations

    def with_declarations(self, *k):
        return MyStructure(self.declarations | set(k), self.source)

    def engine_rules(self, registry=None, *, phase=None):
        return [self.AXIOMS[k](owner=self) for k in sorted(self.declarations)]

    def __eq__(self, other):
        return isinstance(other, MyStructure) and other.declarations == self.declarations

    def __hash__(self):
        return hash(("MyStructure", self.declarations))


def _engine(structure):
    return ExpansionEngine(structure_rules(structure))


def _verdict(res):
    return res.status, [(r.kind, r.name) for r in res.requires]


def test_a_rule_without_a_source_shows_its_structures():
    S = MyStructure(source=cite("Doe2026", "Definition 1"))
    res = jacopy.prove(A, C, engine=_engine(S))
    assert res.status == "CLOSED"
    by_rule = {s.rule: s.source for s in res.chain.steps}
    assert by_rule["a -> b"] == (cite("Doe2026", "Definition 1"),)
    assert by_rule["b -> c"] == (cite("Uchino2002", "Section 1"),)
    text = chain_to_ascii(res.chain, references=True)
    assert "(Doe, 2026, Definition 1)" in text and "Doe, J. (2026). Notes." in text


def test_the_structure_source_changes_no_verdict_requirement_or_key():
    plain, sourced = MyStructure(), MyStructure(source=cite("Doe2026", "Definition 1"))
    for goal in (C, Symbol("d")):
        assert _verdict(jacopy.prove(A, goal, engine=_engine(plain))) == \
            _verdict(jacopy.prove(A, goal, engine=_engine(sourced)))
    assert [r.key for r in structure_rules(plain)] == [r.key for r in structure_rules(sourced)]
    assert [r.identity for r in structure_rules(plain)] == [r.identity for r in structure_rules(sourced)]
    assert jacopy.prove(A, C, engine=_engine(plain)).chain.steps[0].source is None


@pytest.mark.parametrize("proved_with,cited_into", [(True, False), (False, True)])
def test_a_theorem_is_citable_across_the_structure_source(proved_with, cited_into):
    # ONE structure (a caller's structure is matched by the object itself, sourced
    # or not); its source is set for the proof and changed before the citation
    src = cite("Doe2026", "Definition 1")
    S = MyStructure(source=src if proved_with else None)
    out, steps = _engine(S).expand(A)
    t = Theorem("ac", "a = c", A, out, ProofChain(steps)).with_structural_requires()
    S.source = src if cited_into else None
    assert check_citation(t, _engine(S)).ok
    book = TheoremBook()
    book.add(t)
    engine = jacopy.cite(ExpansionEngine(), book, "ac")
    for rule in structure_rules(S):
        engine.register(rule)
    res = jacopy.prove(A, C, engine=engine)
    assert res.status == "CLOSED" and res.chain.steps[0].rule.startswith("theorem ac")
    reference = jacopy.prove(A, C, engine=_engine(MyStructure()))
    assert sorted(r.name for r in res.requires) == sorted(r.name for r in reference.requires)


def test_a_plain_text_structure_source_is_refused():
    S = MyStructure(source="Doe, 2026")
    with pytest.raises(TypeError, match="register_reference"):
        require_provider(S)
    # built by hand (no declaration): the plain text is not a citation, so the step
    # ignores it and shows no source (side lane fix round 1, B1)
    out, steps = ExpansionEngine([AtoB(owner=S)]).expand(A)
    assert out == B and [s.source for s in steps] == [None]
