"""Round 12: slot names from one helper (M-12, K-92); frozen containers keep
their builtin type (M-13, K-94..K-96); a shallow engine copy owns its
top-level containers (K-90); a rule built from an engine is rebuilt against
the restored engine (K-91); a structural zero must be typed (gate 3 K-1, K-3)."""

from __future__ import annotations

import copy
import pickle
import time

import pytest

from jacopy.central.algebroid import algebroid
from jacopy.central.objects import Bundle, forms, functions, vector_fields
from jacopy.central.objects.interior import Interior
from jacopy.core.expr import Integer, Power, Product, Sum, Symbol
from jacopy.core.fields import payload_view
from jacopy.core.frozen import FrozenDict, FrozenList, FrozenSet
from jacopy.core.registry import PropertyRegistry
from jacopy.errors import JacoPyAttributeError
from jacopy.proof.expansion import Definition, ExpansionEngine, slot_names
from jacopy.proof.kernel.extensionality import ZERO_SIGNATURE, derivation_signature
from jacopy.proof.result import prove
from jacopy.proof.theorems import Theorem, TheoremDefinition

_HOW = {"copy": copy.copy, "deepcopy": copy.deepcopy, "pickle": lambda o: pickle.loads(pickle.dumps(o))}

# --------------------------------------------------------------------- #
# M-12 / K-92: slot names                                               #
# --------------------------------------------------------------------- #


class StrSlots(ExpansionEngine):
    __slots__ = "registered"

    def __init__(self, definitions=None, **kw):
        self.registered = 0
        super().__init__(definitions, **kw)

    def register(self, d):
        self.registered += 1
        super().register(d)


class MangledSlots(ExpansionEngine):
    __slots__ = ("__n",)

    def __init__(self, definitions=None, **kw):
        self.__n = 0
        super().__init__(definitions, **kw)

    def register(self, d):
        self.__n += 1
        super().register(d)

    @property
    def n(self):
        return self.__n


class InheritedSlots(StrSlots):
    __slots__ = ("extra",)

    def __init__(self, definitions=None, **kw):
        self.extra = "kept"
        super().__init__(definitions, **kw)


def _theorem_world():
    A_lie = algebroid("A", Bundle("A"), declare=("lie",))
    u, v = A_lie.sections("u v")
    lhs = Sum(A_lie.bracket(v, u), A_lie.bracket(u, v))
    res = prove(lhs, Integer(0), engine=ExpansionEngine(A_lie.engine_rules(phase="declared")))
    th = Theorem("anti", "[v,u]+[u,v]=0", lhs, Integer(0), res.chain).with_structural_requires()
    return A_lie, th, lhs


def test_slot_names_cover_string_mangled_and_inherited_slots():
    assert "registered" in slot_names(StrSlots)
    assert "_MangledSlots__n" in slot_names(MangledSlots)
    assert {"registered", "extra"} <= set(slot_names(InheritedSlots))


@pytest.mark.parametrize("how", sorted(_HOW))
@pytest.mark.parametrize("cls", [StrSlots, MangledSlots, InheritedSlots], ids=["string", "mangled", "inherited"])
def test_slot_state_survives_every_copy(cls, how):
    A_lie, th, lhs = _theorem_world()
    A_none = algebroid("A", Bundle("A"))
    e = cls([TheoremDefinition(th)] + list(A_none.engine_rules(phase="coboundary")))
    c = _HOW[how](e)
    count = (lambda x: x.n) if cls is MangledSlots else (lambda x: x.registered)
    assert count(c) == count(e) == len(e.definitions)
    if cls is InheritedSlots:
        assert c.extra == "kept"
    for r in A_lie.engine_rules(phase="declared"):
        e.register(r)
    # a caller's engine subclass: its steps are not minted, so the kernel's verdict on a chain that reaches the
    # goal is UNVERIFIED (K-SAG F25 round 2); what this test checks is that the citation fires on ``e`` only
    assert prove(lhs, Integer(0), engine=e).status == "UNVERIFIED"
    assert prove(lhs, Integer(0), engine=c).status == "RESIDUAL"


class StrSlotRule(Definition):
    __slots__ = "targets"
    name = "str-slot"

    def __init__(self, targets):
        self.targets = targets

    def matches(self, e):
        return e in self.targets

    def rewrite(self, e):
        return Integer(0)


def test_a_string_slot_public_container_is_frozen():
    r = StrSlotRule([Symbol("a")])
    assert type(r.targets) is FrozenList
    with pytest.raises(JacoPyAttributeError):
        r.targets.append(Symbol("b"))


# --------------------------------------------------------------------- #
# M-13: frozen containers keep list / set / dict reads                  #
# --------------------------------------------------------------------- #


class PatternRule(Definition):
    """R1: compares its pattern with a list."""

    name = "pattern"

    def __init__(self, pattern):
        self.pattern = list(pattern)

    def matches(self, e):
        return list(getattr(e, "children", ())) == self.pattern

    def rewrite(self, e):
        return Integer(0)


class OneOrMany(Definition):
    """R2 / R3: ``isinstance`` of list and set."""

    name = "one-or-many"

    def __init__(self, targets, tags=None):
        self.targets = targets
        self.tags = tags if tags is not None else set()

    def matches(self, e):
        hit = e in self.targets if isinstance(self.targets, list) else e == self.targets
        return hit and isinstance(self.tags, set)

    def rewrite(self, e):
        return Integer(0)


class TuplePattern(Definition):
    """R11: compares its list with a tuple (False for a plain list too)."""

    name = "tuple-pattern"

    def __init__(self, pattern):
        self.pattern = list(pattern)

    def matches(self, e):
        return self.pattern == getattr(e, "children", None)

    def rewrite(self, e):
        return Integer(0)


def test_user_rules_reading_lists_and_sets_close_as_built():
    a, b = Symbol("a"), Symbol("b")
    assert prove(Sum(a, b), Integer(0), engine=ExpansionEngine([PatternRule([a, b])])).closed  # R1
    assert prove(a, Integer(0), engine=ExpansionEngine([OneOrMany([a])])).closed  # R2
    assert prove(a, Integer(0), engine=ExpansionEngine([OneOrMany([a], tags={"t"})])).closed  # R3
    # R11: a list never equals a tuple — frozen or not, the rule does not fire
    assert not prove(Sum(a, b), Integer(0), engine=ExpansionEngine([TuplePattern([a, b])])).closed
    # R4: concatenation returns a plain list
    r = PatternRule([a])
    assert r.pattern + [b] == [a, b] and type(r.pattern + [b]) is list


def test_frozen_containers_behave_like_immutable_values():
    a = Symbol("a")
    box = [1]
    for frozen, plain in ((FrozenList([a, box]), [a, box]), (FrozenDict(k=box), {"k": box}), (FrozenSet({a}), {a})):
        assert frozen == plain and isinstance(frozen, type(plain))
        assert copy.copy(frozen) is frozen
        deep = copy.deepcopy(frozen)
        assert type(deep) is type(frozen) and deep == frozen and deep is not frozen
        back = pickle.loads(pickle.dumps(frozen))
        assert type(back) is type(frozen) and back == frozen
        with pytest.raises(JacoPyAttributeError, match="frozen at construction"):
            back.clear()
        with pytest.raises(JacoPyAttributeError):
            frozen.__init__()
        assert type(frozen.copy()) is type(plain)  # an editable plain copy
    assert copy.deepcopy(FrozenList([box]))[0] is not box  # deepcopy shares no mutable item (K-96 F6)
    assert FrozenDict.fromkeys("ab", 0) == {"a": 0, "b": 0} and type(FrozenDict.fromkeys("a")) is FrozenDict


def test_freezing_a_shared_dag_is_linear():
    node = []
    for _ in range(60):
        node = [node, node]
    t0 = time.monotonic()
    r = PatternRule([])
    OneOrMany(node)
    assert time.monotonic() - t0 < 2.0 and r.pattern == []


def test_payload_view_reads_the_frozen_containers():
    a = Symbol("a")
    assert payload_view(FrozenList([a])) == payload_view([a])
    assert payload_view(FrozenSet({a})) == payload_view({a})
    assert payload_view(FrozenDict(k=a)) == payload_view({"k": a})


# --------------------------------------------------------------------- #
# K-90 / K-91: engine copies                                            #
# --------------------------------------------------------------------- #


class NameIndex(ExpansionEngine):
    def __init__(self, definitions=None, **kw):
        self.names = set()
        super().__init__(definitions, **kw)

    def register(self, d):
        super().register(d)
        self.names.add(d.name)


@pytest.mark.parametrize("how", sorted(_HOW))
def test_a_registration_in_a_copy_never_changes_the_original(how):
    A_lie, th, _ = _theorem_world()
    e = NameIndex(list(A_lie.engine_rules(phase="declared"))[:1])
    c = _HOW[how](e)
    for r in list(A_lie.engine_rules(phase="declared"))[1:2]:
        c.register(r)
    assert e.names == {d.name for d in e.definitions}
    assert c.names == {d.name for d in c.definitions}


class SeesEngine(Definition):
    name = "sees-engine"

    def __init__(self, engine):
        self._engine_ref = engine
        self.count = len(engine.definitions)

    def matches(self, e):
        return False

    def rewrite(self, e):
        return e


@pytest.mark.parametrize("how", sorted(_HOW))
def test_a_rule_built_from_the_engine_is_rebuilt_against_the_restored_engine(how):
    A_lie, _, _ = _theorem_world()
    e = ExpansionEngine(list(A_lie.engine_rules(phase="declared")))
    e.register(SeesEngine(e))
    c = _HOW[how](e)
    assert c.definitions[-1].count == e.definitions[-1].count


# --------------------------------------------------------------------- #
# gate 3 K-1 / K-3: a structural zero is typed                          #
# --------------------------------------------------------------------- #


def test_a_structural_zero_must_be_defined_and_typed():
    reg = PropertyRegistry()
    (h,) = functions("h", registry=reg)
    (X,) = vector_fields("X")
    a, b = forms("α β", degree=1)
    E = algebroid("E", Bundle("E"), declare=("lie",))
    (u,) = E.sections("u")
    Z = Integer(0)
    rho = E.anchor
    not_zero = [Product(Z, Power(Z, Integer(-1))), rho(Product(Z, Power(Z, Integer(-1)))), Interior(Product(Z, h)),
                Interior(Product(Z, a)), rho(Product(Z, X)), rho(Product(h, Z))]
    for op in not_zero:
        assert derivation_signature(op, reg) != ZERO_SIGNATURE, op
    # [0, u]_E is the zero section (K-3); ι_(0·X) the zero contraction
    for op in (rho(E.bracket(Z, u)), rho(E.bracket(u, Z)), Interior(Product(Z, X)), rho(Product(h, Z, u))):
        assert derivation_signature(op, reg) == ZERO_SIGNATURE, op
