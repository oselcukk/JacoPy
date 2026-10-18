"""Round 13 (closing pass): one pickle record per rule (K-97); a shallow
engine copy owns its top-level mutable containers, aliases kept (K-100,
K-101); a cycle through a tuple is refused in either walk order (K-102); a
frozen container's private seal cannot be deleted (X-7); the zero reading of
ρ's operand gets the same checks as a non-zero one (gate 3 K-1)."""

from __future__ import annotations

import collections
import copy
import pickle

import pytest

from jacopy.central.algebroid import algebroid
from jacopy.central.objects import Bundle, Pairing, forms, vector_fields
from jacopy.core.expr import Integer, Product, Symbol
from jacopy.core.frozen import FrozenList
from jacopy.errors import JacoPyAttributeError, JacoPyValueError
from jacopy.proof.expansion import Definition, ExpansionEngine
from jacopy.proof.kernel.extensionality import ZERO_SIGNATURE, derivation_signature


class Closes(Definition):
    name = "closes"

    def __init__(self, target):
        self.target = target

    def matches(self, e):
        return e == self.target

    def rewrite(self, e):
        return Integer(0)


class Holder(ExpansionEngine):
    def __init__(self, definitions=None, **kw):
        super().__init__(definitions, **kw)
        self.core = Closes(Symbol("a"))
        self.register(self.core)


def _pk(o):
    return pickle.loads(pickle.dumps(o))


def test_a_pickle_keeps_rule_identity():
    a = Symbol("a")
    c = _pk(Holder())
    assert c.core is c.definitions[-1]  # D1: the rule held in state IS the registered one
    r = Closes(a)
    e = ExpansionEngine([r, r])
    e2 = _pk(e)
    assert e2.definitions[0] is e2.definitions[1]  # D2: registered twice, one rule
    r2, e3 = _pk((r, e))
    assert r2 is e3.definitions[0]  # D10: the rule outside and inside the engine


class Kept(ExpansionEngine):
    def __init__(self, definitions=None, **kw):
        self.dd = collections.defaultdict(list)
        self.counts = collections.Counter()
        self.ordered = collections.OrderedDict()
        self.queue = collections.deque()
        self.names = []
        self.view = self.names  # two names for one list
        self.nested = {"by": []}
        super().__init__(definitions, **kw)

    def register(self, d):
        super().register(d)
        self.dd[d.name].append(d)
        self.counts[d.name] += 1
        self.ordered[d.name] = d
        self.queue.append(d)
        self.names.append(d.name)


def test_a_shallow_copy_owns_its_top_level_mutable_containers():
    e = Kept([Closes(Symbol("a"))])
    c = copy.copy(e)
    c.register(Closes(Symbol("b")))
    assert (len(e.dd), sum(e.counts.values()), len(e.ordered), len(e.queue), len(e.names)) == (1, 1, 1, 1, 1)
    assert type(c.dd) is collections.defaultdict and c.dd.default_factory is list
    assert c.view is c.names and len(c.view) == 2  # K-101: the alias is kept in the copy
    assert c.nested["by"] is e.nested["by"]  # deeper containers are shared (documented)


class KeepRule(Definition):
    name = "keep"

    def __init__(self, value):
        self.value = value

    def matches(self, e):
        return False

    def rewrite(self, e):
        return e


def test_a_cycle_through_a_tuple_is_refused_in_either_order():
    lst = []
    tup = (lst,)
    lst.append(tup)
    with pytest.raises(JacoPyValueError, match="frozen at construction"):
        KeepRule(lst)
    with pytest.raises(JacoPyValueError, match="frozen at construction"):
        KeepRule(tup)
    own = []
    own.append(own)  # a list cycle freezes
    r = KeepRule(own)
    assert r.value[0] is r.value


def test_the_seal_of_a_frozen_container_cannot_be_deleted():
    lst = FrozenList([1])
    with pytest.raises(JacoPyAttributeError):
        del lst._sealed
    with pytest.raises(JacoPyAttributeError):
        lst.__init__([2])
    assert lst == [1]


def test_the_zero_reading_of_an_anchor_operand_is_checked_like_the_operand():
    E = algebroid("E", Bundle("E"), declare=("lie",))
    F = algebroid("F", Bundle("F"), declare=("lie",))
    (u,) = E.sections("u")
    (w,) = F.sections("w")
    Z = Integer(0)
    # F's bracket is not ρ_E's, zero or not
    assert derivation_signature(E.anchor(F.bracket(Z, w))) is None
    assert derivation_signature(E.anchor(F.bracket(Z, u))) is None
    assert derivation_signature(E.anchor(E.bracket(Z, u))) == ZERO_SIGNATURE
    # an evaluation standing as a coefficient is not a typed factor at any depth
    (X,) = vector_fields("X")
    a, b = forms("α β", degree=1)
    assert derivation_signature(Product(Z, Product(Pairing(a, b), X))) != ZERO_SIGNATURE
    assert derivation_signature(Product(Z, Pairing(a, b))) is None
