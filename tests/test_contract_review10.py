"""Round 10: one copy / pickle path for every engine class (K-81, K-82);
rule recipes snapshot their arguments (K-83); a constructed rule's public
state is immutable."""

from __future__ import annotations

import copy
import pickle

import pytest

from jacopy.central.algebroid import algebroid
from jacopy.central.objects import Bundle
from jacopy.core.expr import Integer, Sum, Symbol
from jacopy.errors import JacoPyAttributeError
from jacopy.proof.expansion import Definition, ExpansionEngine
from jacopy.proof.result import prove
from jacopy.proof.theorems import Theorem, TheoremDefinition


class SlottedEngine(ExpansionEngine):
    __slots__ = ()


class DictEngine(ExpansionEngine):
    def __init__(self, *a, tag="t", **k):
        super().__init__(*a, **k)
        self.tag = tag


class ExtraSlotEngine(ExpansionEngine):
    __slots__ = ("extra",)

    def __init__(self, *a, extra=None, **k):
        super().__init__(*a, **k)
        self.extra = extra


_HOW = {"copy": copy.copy, "deepcopy": copy.deepcopy, "pickle": lambda o: pickle.loads(pickle.dumps(o))}
_CLASSES = {"base": ExpansionEngine, "slots=()": SlottedEngine, "dict": DictEngine, "extra slot": ExtraSlotEngine}



#: a chain that reaches the goal: CLOSED for the library engine; a caller's engine SUBCLASS mints no
#: steps, so THE kernel's verdict on its chain is UNVERIFIED (K-SAG F25 round 2) — these tests check which
#: engine copy cites what, not the kernel
_REACHED = ("CLOSED", "UNVERIFIED")

def _theorem_world():
    A_lie = algebroid("A", Bundle("A"), declare=("lie",))
    u, v = A_lie.sections("u v")
    lhs = Sum(A_lie.bracket(v, u), A_lie.bracket(u, v))
    res = prove(lhs, Integer(0), engine=ExpansionEngine(A_lie.engine_rules(phase="declared")))
    th = Theorem("anti", "[v,u]+[u,v]=0", lhs, Integer(0), res.chain).with_structural_requires()
    return A_lie, th, lhs


def _make(cls, defs):
    eng = cls(defs)
    if cls is DictEngine:
        eng.tag = "kept"
    if cls is ExtraSlotEngine:
        eng.extra = ("kept",)
    return eng


@pytest.mark.parametrize("how", sorted(_HOW))
@pytest.mark.parametrize("kind", sorted(_CLASSES))
def test_every_engine_class_copies_state_and_rebinds_citations(kind, how):
    A_lie, th, lhs = _theorem_world()
    A_none = algebroid("A", Bundle("A"))
    E1 = _make(_CLASSES[kind], [TheoremDefinition(th)] + list(A_none.engine_rules(phase="coboundary")))
    E1c = _HOW[how](E1)
    assert type(E1c) is type(E1) and E1c is not E1
    # subclass state is kept (K-82)
    if kind == "dict":
        assert E1c.tag == "kept"
    if kind == "extra slot":
        assert E1c.extra == ("kept",)
    # the copy's citation is bound to the COPY: registering the declaring
    # rules on the ORIGINAL does not make the copy's citation fire (K-81)
    for r in A_lie.engine_rules(phase="declared"):
        E1.register(r)
    assert prove(lhs, Integer(0), engine=E1).status in _REACHED
    assert not prove(lhs, Integer(0), engine=E1c).status in _REACHED
    # and the copy with the structure registered on IT closes
    for r in A_lie.engine_rules(phase="declared"):
        E1c.register(r)
    assert prove(lhs, Integer(0), engine=E1c).status in _REACHED


class ListRule(Definition):
    role = "definition"

    def __init__(self, targets):
        self._targets = tuple(targets)
        self.name = f"list rule {len(self._targets)}"

    def matches(self, e):
        return e in self._targets

    def rewrite(self, e):
        return Integer(0)


def test_a_rule_recipe_snapshots_its_arguments():
    a, b = Symbol("a"), Symbol("b")
    targets = [a]
    r = ListRule(targets)
    targets[0] = b  # the caller mutates their list afterwards
    back = pickle.loads(pickle.dumps(r))
    assert back._targets == (a,)
    # an iterator argument is never consumed by the recipe (round 11, K-86/K-87):
    # the rule sees it as given, and pickling fails on the generator's own terms
    it = ListRule(x for x in (a, b))
    assert it._targets == (a, b)
    with pytest.raises(TypeError):
        pickle.dumps(it)


def test_a_constructed_rules_public_state_is_immutable():
    r = ListRule([Symbol("a")])
    with pytest.raises(JacoPyAttributeError):
        r.extra = 1
    with pytest.raises(JacoPyAttributeError):
        r.name = "renamed"
    r._cache = {}  # private caches stay possible (internal, not part of the value)


def test_zero_is_a_section_in_every_spelling():
    from jacopy.core.expr import Product
    from jacopy.proof.kernel.extensionality import derivation_signature

    E = algebroid("E", Bundle("E"))
    (u,) = E.sections("u")
    from jacopy.proof.kernel.extensionality import ZERO_SIGNATURE

    assert derivation_signature(E.anchor(Sum(u, Integer(0)))) == (0, "functions")
    # round 11 (gate 3 K-1/K-2): ρ of a structurally zero section IS the zero operator
    assert {derivation_signature(E.anchor(s)) for s in (Product(Integer(0), u), Integer(0))} == {ZERO_SIGNATURE}
