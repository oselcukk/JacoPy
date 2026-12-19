"""Gate round 6 (S-22, S-23, M-4, K-67, K-71, K-72) as general tests.

A rule is built ONCE: what it rewrites and the record sealed for it at
construction are one thing; no public spelling changes one without the
other."""

from __future__ import annotations

import copy
import importlib
import pickle
from decimal import Decimal
from fractions import Fraction

import pytest

pytest.importorskip("sympy")  # this module exercises jacopy.oracle (the optional "oracle" extra)

import jacopy
from jacopy.central.algebroid import algebroid
from jacopy.central.algebroid.declarations import AntisymmetryDeclaration
from jacopy.central.objects import Bundle
from jacopy.central.objects.multivector import PVector
from jacopy.core.expr import Integer, Rational, Sum, Symbol
from jacopy.core.trust import rule_key, rule_owner, same_value
from jacopy.errors import JacoPyAttributeError, JacoPyError
from jacopy.oracle.check import check_equal
from jacopy.oracle.select import algebroid_hypotheses
from jacopy.proof.declarations import LEGACY_LICENCES, DeclaredRule
from jacopy.proof.expansion import Definition, ExpansionEngine, ExplicitAssumption, is_one_shot_init
from jacopy.proof.result import prove
from jacopy.proof.theorems import Theorem, TheoremDefinition

from test_contract_review5 import _legacy_class, _structure_for


def _all_rule_classes():
    import pkgutil

    for m in pkgutil.walk_packages(jacopy.__path__, "jacopy."):
        importlib.import_module(m.name)
    seen, stack = [], [Definition]
    while stack:
        c = stack.pop()
        for sub in c.__subclasses__():
            if sub not in seen:
                seen.append(sub)
                stack.append(sub)
    return [c for c in seen if c.__module__.startswith("jacopy.")]


def test_every_rule_constructor_is_one_shot():
    for cls in _all_rule_classes():
        init = next((k.__dict__["__init__"] for k in cls.__mro__ if "__init__" in k.__dict__), None)
        assert init is object.__init__ or is_one_shot_init(init), cls


# --------------------------------------------------------------------- #
# S-22: re-initialising a constructed migration-list rule               #
# --------------------------------------------------------------------- #


def _reinit_refused(rule, *args, **kwargs):
    before = dict(vars(rule))
    with pytest.raises(JacoPyAttributeError):
        rule.__init__(*args, **kwargs)
    assert vars(rule) == before  # refused BEFORE any field changes


@pytest.mark.parametrize("qualname", sorted(LEGACY_LICENCES), ids=lambda q: q.rsplit(".", 1)[1])
def test_a_constructed_migration_rule_cannot_be_re_initialised(qualname):
    flag = LEGACY_LICENCES[qualname]
    cls = _legacy_class(qualname)
    declaring = _structure_for(qualname, flag, declared=True)
    other = _structure_for(qualname, flag, declared=False)
    rule = cls(declaring)
    key = rule.key
    _reinit_refused(rule, other)
    assert rule_owner(rule) is declaring and rule.key == key == rule_key(rule)
    for clone in (copy.copy(rule), copy.deepcopy(rule), pickle.loads(pickle.dumps(rule))):
        _reinit_refused(clone, other)


def test_the_s22_attack_cannot_produce_declared_for_an_undeclaring_structure():
    D = algebroid("D", Bundle("D"), declare=("antisymmetric",))
    E = algebroid("E", Bundle("E"))
    (u,) = E.sections("u")
    r = AntisymmetryDeclaration(D)
    try:
        r.__init__(E)
    except JacoPyError:
        pass
    res = prove(E.bracket(u, u), Integer(0), engine=ExpansionEngine([r]))
    assert not any(a.kind == "declared" for a in res.requires) or not res.closed


def test_a_mixin_constructor_is_guarded_too():
    D = algebroid("D", Bundle("D"), declare=("courant-invariance",))
    X = Symbol("x_mix")

    class Mixin:
        def __init__(self, owner):
            self.owner = owner

    class R(Mixin, DeclaredRule):
        licence = "courant-invariance"
        name = "mixin-built"

        def matches(self, e):
            return e == X

        def rewrite(self, e):
            return Integer(0)

    r = R(D)
    _reinit_refused(r, algebroid("E", Bundle("E")))


# --------------------------------------------------------------------- #
# S-23: the record always describes what was rewritten                  #
# --------------------------------------------------------------------- #


def test_an_explicit_assumption_rewrites_exactly_what_its_record_says():
    A = algebroid("A", Bundle("A"))
    x, y = Symbol("x"), Symbol("y")
    ea = ExplicitAssumption(x, owner=A)
    _reinit_refused(ea, y, None, owner=A)
    assert ea.instance == x
    res = prove(y, Integer(0), engine=ExpansionEngine([ea]))
    assert not res.closed
    res2 = prove(x, Integer(0), engine=ExpansionEngine([ea]))
    assert res2.closed and [a.name for a in res2.requires] == ["explicit assumption: x = 0"]


def test_assigning_a_trust_or_public_attribute_is_refused_and_the_step_key_is_the_sealed_key():
    # name: display only (the key and the rewrite do not move); owner /
    # identity: refused; __init__: refused; copies: the same rule
    D = algebroid("D", Bundle("D"), declare=("antisymmetric",))
    u, v = D.sections("u v")
    for rule in (AntisymmetryDeclaration(D), ExplicitAssumption(D.bracket(v, u), owner=D)):
        key = rule.key
        for attr in ("owner", "identity", "role", "unverified", "name", "anchor"):
            with pytest.raises(JacoPyAttributeError):
                setattr(rule, attr, None)
        step = ExpansionEngine([rule]).expand_once(D.bracket(v, u))[1]
        assert step is not None and step.key == key == rule_key(rule)


def test_a_theorem_definition_is_one_shot():
    D = algebroid("D", Bundle("D"), declare=("antisymmetric",))
    (u,) = D.sections("u")
    r = prove(D.bracket(u, u), Integer(0), engine=ExpansionEngine([AntisymmetryDeclaration(D)]))
    th = Theorem("uu", "[u,u] = 0", D.bracket(u, u), Integer(0), r.chain).with_structural_requires()
    td = TheoremDefinition(th)
    _reinit_refused(td, th, reverse=True)


# --------------------------------------------------------------------- #
# M-4: the hypothesis axiom comes from the sealed key, never the name   #
# --------------------------------------------------------------------- #


@pytest.mark.parametrize("new_name", ["right-Leibniz (A): x", "left-Leibniz (A): x", "anchor morphism (A): x",
                                      "symmetric part (A)", "Leibniz-Jacobi (A)", "metric invariance (A)"])
def test_renaming_a_hypothesis_rule_changes_neither_the_premise_nor_the_verdict(new_name):
    A = algebroid("A", Bundle("A"))
    u, v = A.sections("u v")
    lhs = Sum(A.bracket(v, u), A.bracket(u, v))
    from dataclasses import replace

    r = AntisymmetryDeclaration(A)
    with pytest.raises(JacoPyAttributeError):
        r.name = new_name  # a rule cannot be renamed (round 10: immutable value) ...
    res = prove(lhs, Integer(0), engine=ExpansionEngine([r]))
    assert [a.kind for a in res.requires] == ["hypothesis"]
    # ... and a RECORD carrying another axiom's name still states the axiom of its key
    renamed = tuple(replace(a, name=new_name) for a in res.requires)
    assert algebroid_hypotheses(renamed) == {"A": {"antisymmetric"}}
    assert algebroid_hypotheses(None, res.chain) == {"A": {"antisymmetric"}}
    for kw in (dict(requires=renamed), dict(chain=res.chain)):
        rep = check_equal(lhs, Integer(0), owners=[A], **kw)
        assert rep.verdict == "AGREE", (kw, str(rep))
        assert rep.assumed_hypotheses == ["antisymmetric (A)"]  # K-67: a conditional AGREE says so
        assert "assuming the hypotheses antisymmetric (A)" in rep.summary()


def test_a_record_named_like_another_axiom_is_not_that_axiom():
    from jacopy.proof.result import Assumption

    A = algebroid("A", Bundle("A"))
    rec = Assumption("hypothesis", "antisymmetry (A): …", owner=A, key=("CourantInvarianceDeclaration", "x"))
    assert algebroid_hypotheses((rec,)) == {"A": {"courant-invariance"}}
    rec2 = Assumption("hypothesis", "antisymmetry (A): …", owner=A, key=("caller-rule", "m.R", ("x",)))
    assert algebroid_hypotheses((rec2,)) == {}


# --------------------------------------------------------------------- #
# K-71: exact integral values; K-72: caller classes by class object     #
# --------------------------------------------------------------------- #


@pytest.mark.parametrize("value", [2, 2.0, Fraction(4, 2), Decimal("2"), Decimal("2.000")])
def test_exact_integral_values_are_accepted(value):
    assert Integer(value) == Integer(int(value))


@pytest.mark.parametrize("value", [True, False])
def test_a_bool_is_not_a_numeral(value):
    # a truth value is not a number literal (K-SAG phase 2, K1-13; the
    # coercion of Expr arithmetic refused bool already)
    with pytest.raises(JacoPyError):
        Integer(value)
    with pytest.raises(JacoPyError):
        Rational(1, value)


class _LyingFloat(float):
    def is_integer(self):
        return True


@pytest.mark.parametrize("value", [_LyingFloat(0.5), Fraction(1, 2), Decimal("2.5"), 0.5, float("inf"), Decimal("NaN")])
def test_non_integral_values_are_refused_whatever_they_claim(value):
    with pytest.raises(JacoPyError):
        Integer(value)
    with pytest.raises(JacoPyError):
        Rational(value, 7)


def test_two_caller_classes_with_one_spelled_name_are_different():
    made = []
    for _ in range(2):
        class P(PVector):
            pass

        made.append(P("s", degree=2))
    a, b = made
    assert (a == b) is False and same_value(a, b) is False
    assert same_value(a, made[0]) and a == made[0]
