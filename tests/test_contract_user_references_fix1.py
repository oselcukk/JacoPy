"""Side lane fix round 1 for caller references (K-SAG F26 side lane).

* An owner attribute named ``source`` that is not a citation (plain text,
  an unrelated field, a property that raises) is not a literature source:
  the step shows no source and the verdict is the one without it. A
  plain-text source is refused where a caller DECLARES a structure
  (``require_provider``), never at a proof step.
* A structure source given as a list of citations is accepted by the
  validation AND shown by the step (one rule for both places).
* A citation whose user reference was registered inside a
  ``reference_scope()`` that has closed is still displayed: by its key and
  a short "no longer registered" mark; the verdict does not change.
"""

from __future__ import annotations

import pytest

import jacopy
from jacopy.bibliography import (
    cite,
    in_text,
    reference_scope,
    references_block,
    register_reference,
    rule_source,
    user_references,
)
from jacopy.core.expr import Symbol
from jacopy.display import chain_to_ascii
from jacopy.proof.expansion import Definition, ExpansionEngine
from jacopy.research.providers import require_provider


@pytest.fixture(autouse=True)
def _no_leak():
    assert user_references() == ()
    with reference_scope():
        register_reference("Doe2026", authors=(("Doe", "J."),), title="Notes", year=2026, kind="unpublished")
        yield
    assert user_references() == ()


def _structure_kit(names, rule_names, class_name):
    """A caller's two-rule structure ``x -> y -> z`` built under the given
    names, so the contract does not hang on one spelling."""
    x, y, z = (Symbol(n) for n in names)

    class _Owned(Definition):
        role = "assumption"

        def __init__(self, owner=None):
            self.owner = owner

    class First(_Owned):
        name = rule_names[0]

        def matches(self, e):
            return e == x

        def rewrite(self, e):
            return y

    class Second(_Owned):
        name = rule_names[1]

        def matches(self, e):
            return e == y

        def rewrite(self, e):
            return z

    class Structure:
        AXIOMS = {"first": First, "second": Second}

        def __init__(self, source=None):
            self.name = class_name
            self.declarations = frozenset(self.AXIOMS)
            self.source = source

        def declares(self, k):
            return k in self.declarations

        def with_declarations(self, *k):
            return self

        def engine_rules(self, registry=None, *, phase=None):
            return [self.AXIOMS[k](owner=self) for k in sorted(self.declarations)]

    class RaisingStructure(Structure):
        @property
        def source(self):
            raise RuntimeError("an unrelated caller property")

        @source.setter
        def source(self, value):
            pass

    Structure.__name__ = Structure.__qualname__ = class_name
    return (x, y, z), (First, Second), Structure, RaisingStructure


NAME_SETS = [
    (("a", "b", "c"), ("a -> b", "b -> c"), "MyStructure"),
    (("p_1", "q_2", "r_3"), ("lift p", "lower q"), "OtherCarrier"),
]


def _hand_built(rules, owner):
    return ExpansionEngine([R(owner=owner) for R in rules])


@pytest.mark.parametrize("names,rule_names,class_name", NAME_SETS)
@pytest.mark.parametrize("unrelated", ["plain text", "raising property"])
def test_an_unrelated_source_attribute_does_not_change_the_verdict(names, rule_names, class_name, unrelated):
    (x, _, z), rules, Structure, Raising = _structure_kit(names, rule_names, class_name)
    owner = Structure(source="Doe 2026, field notes") if unrelated == "plain text" else Raising()
    reference = jacopy.prove(x, z, engine=_hand_built(rules, Structure()))
    assert reference.status == "CLOSED"
    res = jacopy.prove(x, z, engine=_hand_built(rules, owner))
    assert res.status == "CLOSED", getattr(res, "reason", "")
    assert [s.source for s in res.chain.steps] == [None] * len(res.chain.steps)
    assert [s.rule for s in res.chain.steps] == [s.rule for s in reference.chain.steps]
    assert [(r.kind, r.name) for r in res.requires] == [(r.kind, r.name) for r in reference.requires]
    assert "Doe" not in chain_to_ascii(res.chain, references=True)


@pytest.mark.parametrize("names,rule_names,class_name", NAME_SETS)
def test_a_plain_text_structure_source_is_refused_where_it_is_declared(names, rule_names, class_name):
    _, _, Structure, _ = _structure_kit(names, rule_names, class_name)
    with pytest.raises(TypeError, match="register_reference"):
        require_provider(Structure(source="Doe 2026, field notes"))


def test_rule_source_ignores_an_owner_attribute_that_is_not_a_citation():
    class Plain:
        source = "Doe 2026"

    class Raising:
        @property
        def source(self):
            raise RuntimeError("unrelated")

    assert rule_source(None, Plain()) is None
    assert rule_source(None, Raising()) is None


@pytest.mark.parametrize("names,rule_names,class_name", NAME_SETS)
@pytest.mark.parametrize("unrelated", ["plain text", "raising property"])
def test_false_twins_stay_open_with_an_unrelated_source(names, rule_names, class_name, unrelated):
    (x, y, z), rules, Structure, Raising = _structure_kit(names, rule_names, class_name)
    owner = Structure(source="Doe 2026, field notes") if unrelated == "plain text" else Raising()
    w = Symbol(names[0] + "_w")   # a symbol no rule reaches: every twin below is false
    for lhs, rhs in ((x, w), (z, w), (y, w), (x, jacopy.Zero)):
        res = jacopy.prove(lhs, rhs, engine=_hand_built(rules, owner))
        assert res.status != "CLOSED", (lhs, rhs, res.status)


def test_a_list_structure_source_is_accepted_and_shown():
    (x, _, z), rules, Structure, _ = _structure_kit(*NAME_SETS[0])
    src = cite("Doe2026", "Definition 1")
    S = Structure(source=[src])
    require_provider(S)                                  # validation accepts a list
    res = jacopy.prove(x, z, engine=_hand_built(rules, S))
    assert res.status == "CLOSED"
    assert [s.source for s in res.chain.steps] == [(src,)] * len(res.chain.steps)
    assert "(Doe, 2026, Definition 1)" in chain_to_ascii(res.chain)
    assert jacopy.prove(x, z, engine=_hand_built(rules, Structure())).status == "CLOSED"


def test_a_citation_that_outlives_its_scope_is_shown_by_key():
    a, b = Symbol("a"), Symbol("b")
    with reference_scope():
        register_reference("Gone2026", authors=(("Gone", "G."),), title="Gone", year=2026, kind="unpublished")

        class GoneRule(Definition):
            name = "a -> b (gone)"
            role = "assumption"
            source = cite("Gone2026", "Lemma 1")

            def matches(self, e):
                return e == a

            def rewrite(self, e):
                return b

        inside = jacopy.prove(a, b, engine=ExpansionEngine([GoneRule()]))
        inside_text = chain_to_ascii(inside.chain, references=True)
    after = jacopy.prove(a, b, engine=ExpansionEngine([GoneRule()]))
    assert after.status == inside.status == "CLOSED"
    assert [(r.kind, r.name) for r in after.requires] == [(r.kind, r.name) for r in inside.requires]
    assert "(Gone, 2026, Lemma 1)" in inside_text
    for refs in (False, True):
        text = chain_to_ascii(after.chain, references=refs)
        assert "Gone2026" in text and "no longer registered" in text
    mixed = (cite("Doe2026", "Definition 1"), GoneRule.source)
    assert in_text(mixed) == "(Doe, 2026, Definition 1; Gone2026 [no longer registered], Lemma 1)"
    block = references_block(mixed)
    assert "Doe, J. (2026). Notes." in block and "Gone2026 [no longer registered]" in block
