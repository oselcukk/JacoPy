"""Ratchet: a rule's type question answered "unknown" never fires it (F25-2 brief, lane T item 8).

THE positive-typing question of a rule site is
:func:`jacopy.proof.kernel.extensionality.typed_site` (the site and every
edge of a SHOWN type: a known kind, or an opaque value of a calculus the
typing does not compute whose leaves are all typed — decision D5, the
prove gate's own reading). The suite-wide recorder (``tests/_positive_typing.py``,
installed by ``tests/conftest.py``) makes EVERY test fail in which a library
rule fires on an untyped site, unless the rule class is listed there with
its reason. This module checks the recorder itself and its list:

* every listed class exists in the library and is a rule;
* every reason is a real sentence;
* a synthetic wrong fix (a library rule made to fire on anything) is caught;
* the typed-site question itself: an undeclared leaf, a known mismatch and
  an undefined value are untyped; a typed value and an opaque value with
  typed leaves are typed.
"""

from __future__ import annotations

import importlib

import pytest

import _positive_typing as pt
from jacopy.algebra.derivation import Act
from jacopy.algebra.lie_bracket_vf import LieBracketVF
from jacopy.central.objects import forms, functions, vector_fields
from jacopy.central.objects.multivector import p_vectors
from jacopy.central.tangent.tangent_expansion import tangent_engine
from jacopy.core.expr import Integer, Power, Product, Symbol
from jacopy.core.registry import PropertyRegistry
from jacopy.proof.expansion import Definition
from jacopy.proof.kernel.extensionality import typed_site


def _resolve(qualname):
    mod, _, rest = qualname.rpartition(".")
    obj = importlib.import_module(mod)
    for part in rest.split("."):
        obj = getattr(obj, part)
    return obj


def test_every_listed_rule_exists_and_is_a_rule():
    for q in pt.ALLOWED_UNTYPED_SITES:
        cls = _resolve(q)
        assert isinstance(cls, type) and issubclass(cls, Definition), q
    # no rule unrolls a symbolic degree by the arity (K-SAG F25-T4): the exemption list is gone
    assert not hasattr(pt, "SYMBOLIC_ARITY_RULES")


def test_every_allowance_has_a_reason():
    for q, entry in pt.ALLOWED_UNTYPED_SITES.items():
        reason = entry[0] if isinstance(entry, tuple) else entry
        assert isinstance(reason, str) and len(reason) > 40, q


def test_the_typed_site_question():
    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    X, Y = vector_fields("X Y")
    (a,) = forms("a", degree=1)
    (P,) = p_vectors("P", degree=2)
    T = Symbol("T")
    assert typed_site(Act(LieBracketVF(X, Y), f), reg)
    assert not typed_site(Act(LieBracketVF(X, Y), T), reg)  # an undeclared leaf
    assert not typed_site(Act(a, f), reg)  # a known mismatch: a 1-form acts on nothing
    assert not typed_site(Act(X, Power(Integer(0), Integer(-1))), reg)  # an undefined value
    assert typed_site(Act(X, f), reg)
    assert not typed_site(Act(P, f), reg)


def test_wrong_fix_a_rule_that_fires_on_anything_is_caught(monkeypatch):
    # the recorder is the ratchet: switch it on inside this test (a monkeypatching test is not judged by
    # the conftest fixture) and make a library rule fire on an untyped site
    from jacopy.central.tangent.lie_bracket import LieBracketActionDefinition

    reg = PropertyRegistry()
    X, Y = vector_fields("X Y")
    monkeypatch.setattr(LieBracketActionDefinition, "matches",
                        lambda self, expr: isinstance(expr, Act) and isinstance(expr.op, LieBracketVF))
    pt.install()
    pt.start()
    try:
        tangent_engine(registry=reg).expand(Act(LieBracketVF(X, Y), Symbol("T")))
    finally:
        violations = pt.stop()
    assert any(q.endswith("LieBracketActionDefinition") for q, _ in violations), violations


def test_the_real_rule_does_not_fire_on_an_untyped_site():
    from jacopy.central.tangent.lie_bracket import LieBracketActionDefinition

    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    X, Y = vector_fields("X Y")
    rule = LieBracketActionDefinition(reg)
    assert rule.matches(Act(LieBracketVF(X, Y), f))
    assert not rule.matches(Act(LieBracketVF(X, Y), Symbol("T")))
    assert not rule.matches(Act(LieBracketVF(X, Product(X, Y)), f))  # a composition is no vector field
