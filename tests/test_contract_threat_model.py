"""Contract: the threat-model line (docs/explanation/trust-model.md,
"What is and is not defended").

In scope — everything an honest user can do through the public API,
documented extension points included (subclassing public classes,
defining rules and structures, registering a structure, copying). Each
test here enumerates the WAYS the public API offers to reach a rule's
rewrite or to register a structure, and checks that none of them yields
an unlicensed assumption."""

from __future__ import annotations

import collections
import copy
import pickle
import types

import pytest

import jacopy.errors as E
from jacopy.central.algebroid import algebroid
from jacopy.central.objects import Bundle
from jacopy.core.expr import Integer, Symbol
from jacopy.proof.declarations import DeclaredRule, DeclaringStructure
from jacopy.proof.expansion import Definition, ExpansionEngine

T = Symbol("t_threat")
bare = algebroid("Etm", Bundle("Etm"))
decl = bare.with_declarations("courant-invariance")



def _unsealed(rule, owner):
    """The same rule's state in an object that did NOT go through its
    class's constructor (no sealed licence owner) — the only way left to
    hold an unlicensed declared rule now that the owner is sealed."""
    new = object.__new__(type(rule))
    vars(new).update(vars(rule))
    vars(new)["owner"] = owner
    return new

def _body(self, expr):
    return Integer(0)


class _RewriteMixin:
    """A plain mixin (not a DeclaredRule) providing the rewrite."""

    def rewrite(self, expr):
        return Integer(0)


class _Base(DeclaredRule):
    licence = "courant-invariance"
    name = "[C5] threat"
    anchor = None

    def __init__(self, owner):
        self.owner = owner

    def matches(self, expr):
        return expr == T


def _own_body():
    class R(_Base):
        def rewrite(self, expr):
            return Integer(0)

    return R


def _mixin_first():
    class R(_RewriteMixin, _Base):
        pass

    return R


def _deep_mixin():
    class Mid(_RewriteMixin):
        pass

    class R(Mid, _Base):
        pass

    return R


def _inherited_from_declared():
    class R(_Base):
        def rewrite(self, expr):
            return Integer(0)

    class S(R):  # inherits the (already gated) rewrite
        pass

    return S


def _assigned_after_creation():
    class R(_Base):
        def rewrite(self, expr):
            return Integer(1)

    R.rewrite = _body  # documented Python: replacing a method on one's own class
    return R


PROVISIONING = {
    "own class body": _own_body,
    "mixin before the declared base": _mixin_first,
    "mixin two levels deep": _deep_mixin,
    "inherited from a declared subclass": _inherited_from_declared,
    "assigned to the class after creation": _assigned_after_creation,
}


@pytest.mark.parametrize("how", sorted(PROVISIONING))
def test_every_way_to_provide_rewrite_is_licence_gated(how):
    R = PROVISIONING[how]()
    rule = R(decl)
    assert rule.rewrite(T) == Integer(0)  # licensed: runs
    assert ExpansionEngine([rule]).expand_once(T)[1] is not None
    with pytest.raises(E.JacoPyAttributeError):
        rule.owner = bare  # sealed at construction (review S-18)
    with pytest.raises(E.MissingDeclarationError):
        _unsealed(rule, bare).rewrite(T)  # a direct call on an unlicensed instance
    with pytest.raises(E.MissingDeclarationError):
        ExpansionEngine([_unsealed(rule, bare)])  # the engine
    # copies of a licensed rule keep the sealed owner and the gate
    for clone in (copy.copy(R(decl)), copy.deepcopy(R(decl))):
        with pytest.raises(E.JacoPyAttributeError):
            clone.owner = bare
        assert clone.rewrite(T) == Integer(0)
        with pytest.raises(E.MissingDeclarationError):
            _unsealed(clone, bare).rewrite(T)


def test_instance_rewrite_attribute_is_refused():
    rule = _own_body()(decl)
    with pytest.raises(E.JacoPyAttributeError):
        rule.rewrite = lambda expr: Integer(0)


def test_construction_bypass_still_cannot_rewrite_unlicensed():
    R = _mixin_first()
    rule = type.__call__(R, bare)  # bypasses the metaclass construction check
    with pytest.raises(E.MissingDeclarationError):
        rule.rewrite(T)
    with pytest.raises(E.MissingDeclarationError):
        ExpansionEngine([rule])


class _MyStructure:
    """A caller's structure (documented extension point)."""

    def __init__(self, name, declarations):
        self.name, self.declarations = name, frozenset(declarations)


@pytest.mark.parametrize(
    "cls",
    [types.SimpleNamespace, dict, object, collections.OrderedDict, type(bare)],
    ids=lambda c: c.__name__,
)
def test_registration_is_for_the_callers_own_classes(cls):
    with pytest.raises(E.JacoPyTypeError):
        DeclaringStructure.register(cls)


def test_a_registered_own_structure_licenses_and_is_recorded_as_owner():
    DeclaringStructure.register(_MyStructure)
    mine = _MyStructure("M", ("courant-invariance",))
    rule = _own_body()(mine)
    assert rule.rewrite(T) == Integer(0)
    with pytest.raises(E.MissingDeclarationError):
        _own_body()(_MyStructure("M", ()))


def test_pickled_and_copied_rules_keep_the_gate():
    R = _own_body()
    globals()["_PickledR"] = R  # make the class importable for pickle
    R.__qualname__ = "_PickledR"
    rule = R(decl)
    back = pickle.loads(pickle.dumps(rule))
    with pytest.raises(E.JacoPyAttributeError):
        back.owner = bare  # the unpickled rule keeps the sealed owner
    assert back.rewrite(T) == Integer(0)
    with pytest.raises(E.MissingDeclarationError):
        _unsealed(back, bare).rewrite(T)
