"""Round 11: the engine copy protocol restores ALL state before it re-binds
citations (M-11, K-84, K-85, E-1); a constructed rule is a frozen value
(K-88, K-89); the constructor recipe never consumes an argument (K-86, K-87,
C6, E-2); every spelling of zero is the zero operator (gate 3 K-1, K-2)."""

from __future__ import annotations

import copy
import itertools
import pickle
import threading

import pytest

from jacopy.algebra.commutator import Commutator
from jacopy.algebra.derivation import Act
from jacopy.central.algebroid import algebroid
from jacopy.central.objects import Bundle, Form, functions, vector_fields
from jacopy.central.objects.interior import Interior
from jacopy.central.tangent.exterior import CARTAN_TM
from jacopy.core.expr import Integer, Neg, Product, Sum, Symbol
from jacopy.core.registry import PropertyRegistry
from jacopy.errors import JacoPyAttributeError, JacoPyValueError
from jacopy.proof.expansion import Definition, ExpansionEngine, FrozenDict
from jacopy.proof.kernel.extensionality import ZERO_SIGNATURE, derivation_signature
from jacopy.proof.result import prove
from jacopy.proof.theorems import Theorem, TheoremDefinition

# --------------------------------------------------------------------- #
# M-11 / K-84 / K-85 / E-1: the engine copy protocol                    #
# --------------------------------------------------------------------- #


class CountingRegister(ExpansionEngine):
    """Overrides the public ``register`` and keeps its own counter."""

    def __init__(self, definitions=None, **kw):
        self.registered = 0
        super().__init__(definitions, **kw)

    def register(self, definition):
        self.registered += 1
        super().register(definition)


class SlottedCountingRegister(ExpansionEngine):
    __slots__ = ("registered",)

    def __init__(self, definitions=None, **kw):
        self.registered = 0
        super().__init__(definitions, **kw)

    def register(self, definition):
        self.registered += 1
        super().register(definition)


class LockEngine(ExpansionEngine):
    """Keeps a lock out of its state with its own __getstate__ / __setstate__."""

    def __init__(self, definitions=None, **kw):
        super().__init__(definitions, **kw)
        self.lock = threading.Lock()
        self.label = "mine"

    def __getstate__(self):
        state = super().__getstate__()
        del state["lock"]
        return state

    def __setstate__(self, state):
        super().__setstate__(state)
        self.lock = threading.Lock()


class SelfRefEngine(ExpansionEngine):
    def __init__(self, definitions=None, **kw):
        super().__init__(definitions, **kw)
        self.me = self


_HOW = {"copy": copy.copy, "deepcopy": copy.deepcopy, "pickle": lambda o: pickle.loads(pickle.dumps(o))}
_CLASSES = {
    "register override": CountingRegister,
    "register override, slots": SlottedCountingRegister,
    "own getstate/setstate": LockEngine,
    "self-referencing state": SelfRefEngine,
}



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


@pytest.mark.parametrize("how", sorted(_HOW))
@pytest.mark.parametrize("kind", sorted(_CLASSES))
def test_every_engine_class_restores_its_state_then_rebinds_citations(kind, how):
    A_lie, th, lhs = _theorem_world()
    A_none = algebroid("A", Bundle("A"))
    E1 = _CLASSES[kind]([TheoremDefinition(th)] + list(A_none.engine_rules(phase="coboundary")))
    E1c = _HOW[how](E1)
    assert type(E1c) is type(E1) and E1c is not E1
    assert len(E1c.definitions) == len(E1.definitions)
    if "register override" in kind:
        # the override is not re-run: its counter is the original's
        assert E1c.registered == E1.registered == len(E1.definitions)
    if kind == "own getstate/setstate":
        assert E1c.label == "mine" and E1c.lock is not E1.lock
    if kind == "self-referencing state":
        # a shallow copy shares references (Python's copy semantics); deepcopy
        # and pickle rebuild the cycle on the new engine (K-85)
        assert E1c.me is (E1 if how == "copy" else E1c)
    # the copy's citation is bound to the COPY (K-81)
    for r in A_lie.engine_rules(phase="declared"):
        E1.register(r)
    assert prove(lhs, Integer(0), engine=E1).status in _REACHED
    assert not prove(lhs, Integer(0), engine=E1c).status in _REACHED
    for r in A_lie.engine_rules(phase="declared"):
        E1c.register(r)
    assert prove(lhs, Integer(0), engine=E1c).status in _REACHED


@pytest.mark.parametrize("how", sorted(_HOW))
def test_a_copy_has_its_own_assembly_report(how):
    A_lie, th, _ = _theorem_world()
    E1 = ExpansionEngine([TheoremDefinition(th)])
    E1.assembly_report.append("original line")
    before = list(E1.assembly_report)
    E1c = _HOW[how](E1)
    assert E1c.assembly_report == before and E1c.assembly_report is not E1.assembly_report
    for r in A_lie.engine_rules(phase="declared"):
        E1c.register(r)
    E1c.definitions[0].check  # the copy's citation re-checks into the COPY's report
    assert E1.assembly_report == before


# --------------------------------------------------------------------- #
# K-88 / K-89: a constructed rule is a frozen value                     #
# --------------------------------------------------------------------- #


class KeepRule(Definition):
    name = "keep"

    def __init__(self, targets, table=None, tags=None):
        self.targets = targets
        self.table = table
        self.tags = tags

    def matches(self, e):
        return e in self.targets

    def rewrite(self, e):
        return Integer(0)


def test_public_containers_are_frozen_at_construction():
    # round 12 (M-13): the frozen containers keep their builtin type for reads
    from jacopy.core.frozen import FrozenList, FrozenSet

    a, b, c = Symbol("a"), Symbol("b"), Symbol("c")
    t = [a, [b]]
    r = KeepRule(t, table={"k": [a]}, tags={a})
    assert r.targets == [a, [b]] and r.table == {"k": [a]} and r.tags == {a}
    assert isinstance(r.targets, list) and isinstance(r.tags, set) and isinstance(r.table, dict)
    assert (type(r.targets), type(r.targets[1]), type(r.table), type(r.tags)) == (FrozenList, FrozenList, FrozenDict, FrozenSet)
    for mutate in (lambda: r.targets.append(c), lambda: r.table.__setitem__("x", 1), lambda: r.table.update(x=1),
                   lambda: r.tags.add(c), lambda: r.targets[1].extend([c])):
        with pytest.raises(JacoPyAttributeError, match="frozen at construction"):
            mutate()
    # the caller's list stays the caller's: the live rule equals its pickle
    t.append(c)
    back = pickle.loads(pickle.dumps(r))
    for goal in (a, c):
        assert prove(goal, Integer(0), engine=ExpansionEngine([r])).status == prove(goal, Integer(0), engine=ExpansionEngine([back])).status
    assert not prove(c, Integer(0), engine=ExpansionEngine([r])).closed


def test_deleting_a_public_attribute_is_refused():
    r = KeepRule([Symbol("a")])
    for attr in ("targets", "name", "owner", "anchor"):
        with pytest.raises(JacoPyAttributeError):
            delattr(r, attr)
    r._cache = 1
    del r._cache  # private caches stay internal


def test_a_self_containing_public_list_is_frozen_and_a_self_containing_tuple_refused():
    t = [Symbol("a")]
    t.append(t)
    r = KeepRule(t)
    assert r.targets[1] is r.targets  # round 12: the memo keeps the cycle
    u = ([],)
    u[0].append(u)
    with pytest.raises(JacoPyValueError, match="frozen at construction"):
        KeepRule(u)


# --------------------------------------------------------------------- #
# K-86 / K-87 / C6 / E-2: the recipe never consumes an argument         #
# --------------------------------------------------------------------- #


class ValRule(Definition):
    name = "val"

    def __init__(self, obj):
        self._obj = obj

    def matches(self, e):
        return False

    def rewrite(self, e):
        return e


class PopRule(Definition):
    name = "pop"

    def __init__(self, items):
        self.head = items.pop(0)
        self.rest = tuple(items)

    def matches(self, e):
        return e == self.head

    def rewrite(self, e):
        return Integer(0)


class Countdown:
    def __init__(self, n):
        self.n = n

    def __iter__(self):
        return self

    def __next__(self):
        if self.n <= 0:
            raise StopIteration
        self.n -= 1
        return self.n


def test_iterators_and_user_iterables_are_kept_as_given():
    cd = Countdown(3)
    r = ValRule(cd)
    assert r._obj is cd and cd.n == 3
    inf = itertools.count()
    assert ValRule(inf)._obj is inf  # an infinite iterator constructs at once


def test_the_recipe_is_taken_before_construction():
    a, b, c = Symbol("a"), Symbol("b"), Symbol("c")
    items = [a, b, c]
    r = PopRule(items)
    assert items == [b, c]  # the constructor consumed the caller's list
    back = pickle.loads(pickle.dumps(r))
    assert (back.head, back.rest) == (r.head, r.rest) == (a, (b, c))


def test_a_self_containing_argument_is_snapshotted():
    t = [Symbol("a")]
    t.append(t)
    r = ValRule(t)
    back = pickle.loads(pickle.dumps(r))
    assert back._obj[1] is back._obj


# --------------------------------------------------------------------- #
# gate 3 K-1 / K-2: every spelling of zero is the zero operator         #
# --------------------------------------------------------------------- #


def test_every_spelling_of_zero_is_the_zero_operator():
    pytest.importorskip("sympy")  # the model oracle needs the optional ``oracle`` extra
    from jacopy.oracle import check_equal

    reg = PropertyRegistry()
    (h,) = functions("h", registry=reg)
    (X,) = vector_fields("X")
    E = algebroid("E", Bundle("E"), declare=("lie",))
    (u,) = E.sections("u")
    Z = Integer(0)
    rho = E.anchor
    zeros = [rho(Z), rho(Neg(Z)), rho(Sum()), rho(Product(Z, Z)), rho(Product(h, Z, u)),
             rho(Product(Z, u)), Interior(Z), Product(h, Z), Product(h, rho(Z))]
    # round 12 (gate 3 K-1): a zero product must be TYPED for its slot — h·0 is
    # the zero function and 0·X a TM field, neither a section of E
    for op in (rho(Product(h, Z)), rho(Product(Z, X))):
        assert derivation_signature(op, reg) is None, op
    for op in zeros:
        assert derivation_signature(op, reg) == ZERO_SIGNATURE, op
    # a real section is not zero
    assert derivation_signature(rho(Sum(u, Z)), reg) == (0, "functions")
    d, iX = CARTAN_TM.d, Interior(X)
    # MERGE-F25-6 (lead decision (A), a correction of the expected verdict, not a relaxation): rho(0) is
    # the anchor of the zero section -- the zero VECTOR FIELD, a typed zero of TM under the single zero
    # rule (F25-5 Z), not the zero operator on forms; a vector field and an operator on forms are not
    # added (K3a K-2, one judgment with the prove gate): d + rho(0) and iota_X + rho(0) have no signature
    assert derivation_signature(Sum(d, rho(Z)), reg) is None
    assert derivation_signature(Sum(iX, rho(Z)), reg) is None
    # the honest twin: a genuine zero OPERATOR summand keeps the other operator's signature
    assert derivation_signature(Sum(d, Product(Z, d)), reg) == (1, "forms")
    assert derivation_signature(Sum(iX, Interior(Z)), reg) == (-1, "forms")
    assert derivation_signature(Commutator(d, rho(Z)), reg) == ZERO_SIGNATURE
    # the oracle agrees: ρ(h·0·u) and ρ(0·u) act as zero
    f0 = Form("p0", degree=0)
    for op in (rho(Product(h, Z, u)), rho(Product(Z, u))):
        assert check_equal(Act(op, f0), Z, registry=reg, owners=(E,), timeout=20).verdict == "AGREE"
