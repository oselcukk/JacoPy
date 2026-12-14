"""Gate-2 round 4 findings K-47 ... K-58 (the ones reachable through the
public API), each as a general test rather than a single probe."""

from __future__ import annotations

import copy
import dataclasses
import enum
import importlib.util
import pickle
import sys
import types

import pytest

from jacopy.algebra.commutator import Commutator
from jacopy.algebra.lie_bracket_vf import LieBracketVF
from jacopy.central.algebroid import algebroid
from jacopy.central.objects import Bundle, Form, vector_fields
from jacopy.central.tangent.exterior import CARTAN_TM
from jacopy.core.expr import Atom, Integer, Neg, Power, Product, Rational, Sum, Symbol
from jacopy.core.fields import key_exprs
from jacopy.core.fresh import names_in
from jacopy.errors import JacoPyAttributeError, JacoPyError, JacoPyTypeError, MissingDeclarationError
from jacopy.proof.declarations import DeclaredRule, DeclaringStructure, is_declaring_structure
from jacopy.proof.expansion import ExpansionEngine
from jacopy.proof.kernel.extensionality import (
    derivation_signature,
    is_tangent_vector_field,
    require_generic_function,
)

X, Y = vector_fields("X Y")
d = CARTAN_TM.d


# --------------------------------------------------------------------- #
# K-47: numerals round-trip through copy / deepcopy / pickle             #
# --------------------------------------------------------------------- #

_COPIES = [copy.copy, copy.deepcopy, lambda o: pickle.loads(pickle.dumps(o))]


@pytest.mark.parametrize("how", _COPIES, ids=["copy", "deepcopy", "pickle"])
@pytest.mark.parametrize(
    "expr",
    [Integer(-1), Integer(0), Integer(1), Integer(12345), Rational(3, 4), Rational(-7, 9), Power(Symbol("x"), Integer(3)),
     Product(Rational(1, 2), Symbol("y"))],
    ids=repr,
)
def test_numerals_round_trip(how, expr):
    back = how(expr)
    assert back == expr and type(back) is type(expr)
    if isinstance(expr, Integer) and expr.value in (-1, 0, 1):
        assert back is expr  # the cached singletons stay singletons


# --------------------------------------------------------------------- #
# K-51: a caller's subclass of ANY branch is not a tangent vector field  #
# --------------------------------------------------------------------- #


class _MyBracket(LieBracketVF):
    pass


class _MyNeg(Neg):
    pass


class _MySum(Sum):
    pass


@pytest.mark.parametrize(
    "make",
    [lambda: _MyBracket(X, Y), lambda: _MyNeg(X), lambda: _MySum(X, Y)],
    ids=["LieBracketVF", "Neg", "Sum"],
)
def test_caller_subclasses_are_not_tangent_vector_fields(make):
    v = make()
    assert not is_tangent_vector_field(v)
    assert derivation_signature(v) is None


def test_library_compounds_still_are():
    assert is_tangent_vector_field(LieBracketVF(X, Y))
    assert is_tangent_vector_field(Neg(X)) and is_tangent_vector_field(Sum(X, Y))


# --------------------------------------------------------------------- #
# K-52 / K-53 / (C4): hiding an Expr behind an admitted holder          #
# --------------------------------------------------------------------- #


class _Holder(Atom):
    __slots__ = ("_p",)

    def __init__(self, p):
        self._p = p

    def _key(self):
        return (self._p,)

    def _repr_inner(self):
        return "holder"


class _LyingDict(dict):
    def items(self):
        return iter(())

    def values(self):
        return iter(())

    def __iter__(self):
        return iter(())

    def __hash__(self):
        return 0


def test_a_mapping_proxy_is_refused():
    f = Form("fq", degree=0)
    for inner in ({"k": f}, _LyingDict({"k": f})):
        node = _Holder(types.MappingProxyType(inner))
        with pytest.raises(JacoPyTypeError):
            key_exprs(node)
        with pytest.raises(JacoPyError):
            require_generic_function(f, avoid=(node,))


def test_an_enum_value_is_read_as_stored():
    f = Form("fq", degree=0)

    class Tag(enum.Enum):
        A = f

        @property
        def value(self):
            return 0

    node = _Holder(Tag.A)
    assert any(e is f for e in key_exprs(node))
    assert "fq" in names_in(node)
    with pytest.raises(JacoPyError):
        require_generic_function(f, avoid=(node,))


def test_a_dataclass_field_is_read_as_stored():
    f = Form("fq", degree=0)

    @dataclasses.dataclass(frozen=True)
    class Base:
        e: object

    class Shadow(Base):
        @property
        def e(self):
            return 0

    obj = Shadow.__new__(Shadow)
    vars(obj)["e"] = f
    node = _Holder(obj)
    assert any(e is f for e in key_exprs(node))


# --------------------------------------------------------------------- #
# K-55: [d, X] mixes a forms-domain and a functions-domain operand      #
# --------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "op",
    [Commutator(d, X), Commutator(X, d), Commutator(d, LieBracketVF(X, Y)), Product(Integer(-2), Commutator(d, X))],
    ids=["[d,X]", "[X,d]", "[d,[X,Y]]", "-2[d,X]"],
)
def test_a_commutator_across_domains_is_not_a_derivation(op):
    assert derivation_signature(op) is None


def test_a_commutator_on_one_domain_still_is():
    sig = derivation_signature(Commutator(d, CARTAN_TM.lie(X)))
    assert sig is not None and sig[1] == "forms"


# --------------------------------------------------------------------- #
# K-56: every direct-call path to a declared rule's rewrite is gated     #
# --------------------------------------------------------------------- #

_X = Symbol("x_gate")
_bare = algebroid("E", Bundle("E"))
_decl = _bare.with_declarations("courant-invariance")


class _Base(DeclaredRule):
    licence = "courant-invariance"
    name = "base"

    def __init__(self, owner):
        self.owner = owner

    def matches(self, expr):
        return expr == _X

    def rewrite(self, expr):
        return Integer(0)


def _unlicensed_direct_call_refused(rule):
    with pytest.raises(JacoPyAttributeError):
        rule.owner = _bare  # sealed at construction (review S-18)
    state = dict(vars(rule))
    rule = object.__new__(type(rule))  # not constructed through its class: no sealed owner
    vars(rule).update(state)
    vars(rule)["owner"] = _bare
    with pytest.raises(MissingDeclarationError):
        rule.rewrite(_X)
    with pytest.raises(MissingDeclarationError):
        ExpansionEngine([rule]).expand_once(_X)


def test_instance_dict_rewrite_is_never_looked_up():
    r = _Base(_decl)
    vars(r)["rewrite"] = lambda e: Integer(0)
    _unlicensed_direct_call_refused(r)


def test_a_rule_class_defining_getattribute_is_refused():
    with pytest.raises(JacoPyTypeError):

        class Sneaky(_Base):
            def __getattribute__(self, name):
                return super().__getattribute__(name)


def test_a_self_reporting_callable_is_still_gated():
    class Body:
        def __getattr__(self, name):
            if name.startswith("__"):
                raise AttributeError(name)
            return True

        def __call__(self, rule, expr):
            return Integer(0)

    class Wrapped(_Base):
        rewrite = Body()

    _unlicensed_direct_call_refused(Wrapped(_decl))


# --------------------------------------------------------------------- #
# K-57: a permissive __subclasshook__ grants nothing                    #
# --------------------------------------------------------------------- #


def test_subclasshook_does_not_make_a_declaring_structure():
    class Lookalike:
        name = "ns"
        declarations = frozenset({"courant-invariance"})

    class Everything(DeclaringStructure):
        @classmethod
        def __subclasshook__(cls, C):
            return True

    ns = Lookalike()
    assert isinstance(ns, DeclaringStructure)  # what abc answers
    assert not is_declaring_structure(ns)  # what the library decides
    with pytest.raises(JacoPyTypeError):
        _Base(ns)


def test_registered_and_subclassed_structures_still_qualify():
    class Mine:
        declarations = frozenset({"courant-invariance"})

    DeclaringStructure.register(Mine)

    class Sub(Mine):
        pass

    class Nominal(DeclaringStructure):
        declarations = frozenset()

    assert is_declaring_structure(Mine()) and is_declaring_structure(Sub()) and is_declaring_structure(Nominal())


# --------------------------------------------------------------------- #
# K-58: stdlib is decided by where a module was loaded from             #
# --------------------------------------------------------------------- #


def test_a_caller_module_named_like_the_stdlib_is_the_callers(tmp_path, monkeypatch):
    src = tmp_path / "statistics.py"
    src.write_text("class MyStructure:\n    declarations = frozenset()\n", encoding="utf-8")
    spec = importlib.util.spec_from_file_location("statistics", src)
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "statistics", mod)  # the caller's statistics.py shadows the stdlib one
    spec.loader.exec_module(mod)
    DeclaringStructure.register(mod.MyStructure)
    assert is_declaring_structure(mod.MyStructure())


def test_real_stdlib_and_builtin_classes_are_refused():
    import fractions

    for cls in (types.SimpleNamespace, dict, fractions.Fraction):
        with pytest.raises(JacoPyTypeError):
            DeclaringStructure.register(cls)
