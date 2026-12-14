"""K1-11, revised by K-SAG F25-4 T5: the registry lookup cascade.

``get`` answers the MOST SPECIFIC declaration of exactly the asked type
(exact → class by MRO → predicate) when it is visible; when it is hidden,
a less specific visible one answers only if it states the SAME fact (same
property, same parameters), else nothing: a different more specific
declaration overrides the general rule for that expression, so the
general fact is false there (an exact ``Graded(2)`` hidden in strict mode
was answered by its class's ``Graded(1)``: ``x·y = −y·x`` closed). ``in``
agrees with ``all_for``. The model oracle restates the Scalar answer independently
(:func:`jacopy.oracle.realize._declared_constant`) and is checked
against the engine's predicate over the whole matrix.
"""

from __future__ import annotations

import itertools

import pytest

from jacopy.central.calculus.scalars import is_real_constant
from jacopy.core.expr import Symbol
from jacopy.core.properties import Graded, ProofRef, PropertyProvenance, Scalar, Symmetric
from jacopy.core.registry import PropertyRegistry

AXIOM = PropertyProvenance.AXIOM
DERIVED = PropertyProvenance.DERIVED


class _Sym2(Symbol):
    pass


def _prop(cls, prov):
    if prov is DERIVED:
        return cls(provenance=DERIVED, proof=ProofRef("thm"))
    return cls()


LEVELS = ("exact", "class", "predicate")


def _declare(reg, level, target, prop):
    if level == "exact":
        reg.declare(target, prop)
    elif level == "class":
        reg.declare_for_class(type(target), prop)
    else:
        reg.declare_for_predicate(lambda e, t=target: e == t, prop)


def _expected(decls, strict, whitelist):
    """The table: the first visible declaration in specificity order."""
    order = {"exact": 0, "class": 1, "predicate": 2}
    for level, prov in sorted(decls, key=lambda d: order[d[0]]):
        if whitelist is not None and Symmetric not in whitelist:
            return None  # every declaration hidden
        if strict and prov is DERIVED:
            # hidden; a less specific visible one answers only when it states the SAME fact —
            # every Symmetric() does (parameterless), so the next visible one answers
            continue
        return level
    return None


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("whitelist", [None, (Symmetric,), (Graded,)])
def test_get_is_the_most_specific_visible_declaration(strict, whitelist):
    z = _Sym2("z")
    for k in range(1, 4):
        for levels in itertools.combinations(LEVELS, k):
            for provs in itertools.product((AXIOM, DERIVED), repeat=k):
                reg = PropertyRegistry(strict_axioms_only=strict)
                decls = list(zip(levels, provs))
                for level, prov in decls:
                    _declare(reg, level, z, _prop(Symmetric, prov))
                want = _expected(decls, strict, whitelist)

                def check():
                    got = reg.get(z, Symmetric)
                    assert (got is not None) == (want is not None), (decls, strict, whitelist)
                    assert (z in reg) == (got is not None)
                    if want is not None:
                        assert got.provenance is dict(decls)[want]

                if whitelist is None:
                    check()
                else:
                    with reg.axioms(list(whitelist)):
                        check()


def test_a_hidden_specific_declaration_is_no_fallback_to_the_general_one():
    # K-SAG F25-4 T5 (revising the K1-11 monotonicity): an exact declaration overrides its class's rule
    # for that expression; hidden by strict mode it leaves the expression DECLARED BUT HIDDEN — the class
    # fact does not answer for it
    from jacopy import prove
    from jacopy.core.expr import Neg, Product

    z = Symbol("z")
    reg = PropertyRegistry(strict_axioms_only=True)
    reg.declare_for_class(Symbol, Symmetric())
    assert reg.get(z, Symmetric) is not None and not reg.hides(z, Symmetric)
    reg.declare(z, _prop(Symmetric, DERIVED))
    # the hidden exact declaration states the SAME fact as the visible class one: it still answers
    assert reg.get(z, Symmetric) is not None and not reg.hides(z, Symmetric)

    x, y = _Sym2("x"), _Sym2("y")
    reg2 = PropertyRegistry()
    reg2.declare_for_class(_Sym2, Graded(1))
    for s in (x, y):
        reg2.declare(s, Graded(2, provenance=DERIVED, proof=ProofRef("thm")))
    assert reg2.get(x, Graded).degree == 2  # outside strict mode the exact declaration wins
    assert prove(Product(x, y), Product(y, x), registry=reg2).status == "CLOSED"  # (−1)^{2·2}
    reg2.set_strict(True)
    assert reg2.get(x, Graded) is None and reg2.hides(x, Graded)
    assert prove(Product(x, y), Neg(Product(y, x)), registry=reg2).status != "CLOSED"
    # with no exact declaration the class one is used
    w, t = _Sym2("w"), _Sym2("t")
    assert reg2.get(w, Graded).degree == 1
    assert prove(Product(w, t), Neg(Product(t, w)), registry=reg2).status == "CLOSED"


def test_contains_follows_visibility():
    z = Symbol("z")
    reg = PropertyRegistry()
    reg.declare(z, Graded(0))
    assert z in reg
    with reg.axioms([Symmetric]):
        assert z not in reg and list(reg.all_for(z)) == []
    strict = PropertyRegistry(strict_axioms_only=True)
    strict.declare(z, _prop(Symmetric, DERIVED))
    assert z not in strict


class _MyScalar(Scalar):
    pass


def test_a_property_subclass_never_answers_its_base_at_any_level():
    w = Symbol("w")
    for level in LEVELS:
        reg = PropertyRegistry()
        _declare(reg, level, w, _MyScalar())
        assert reg.get(w, Scalar) is None and reg.get(w, _MyScalar) is not None


def test_oracle_restates_the_scalar_cascade():
    pytest.importorskip("sympy")
    from jacopy.oracle.realize import _declared_constant

    class _Env:
        def __init__(self, registry):
            self.registry = registry

    w = _Sym2("w")
    for k in range(1, 4):
        for levels in itertools.combinations(LEVELS, k):
            for provs in itertools.product((AXIOM, DERIVED), repeat=k):
                for graded_level in (None,) + LEVELS:
                    for strict in (False, True):
                        reg = PropertyRegistry(strict_axioms_only=strict)
                        try:
                            for level, prov in zip(levels, provs):
                                _declare(reg, level, w, _prop(Scalar, prov))
                            if graded_level is not None:
                                _declare(reg, graded_level, w, Graded(0))
                        except Exception:  # noqa: BLE001 - a refused (contradictory) setup is not a case
                            continue
                        for wl in (None, [Scalar], [Graded]):
                            if wl is None:
                                assert _declared_constant(w, _Env(reg)) == is_real_constant(w, reg)
                            else:
                                with reg.axioms(wl):
                                    assert _declared_constant(w, _Env(reg)) == is_real_constant(w, reg)
