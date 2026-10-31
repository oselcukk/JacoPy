"""K-SAG MERGE2 §9: no zero is dropped without THE typed zero judgment.

Every rule family that rewrites a node with a zero operand to 0 asks the
multilinear zero of the kernel (``zero_by_linearity`` / ``zero_node`` /
``multilinear_zero``, read from the same slot typing as
``structurally_zero``): the dropped operands must be typed for their slots.
The registry-free layers (canonicalization) keep ``0·x`` and drop a
cancelled ``x − x`` or ``x^0`` only for a DEFINED ``x``.

For each family: a wrong-PROVED case (an undefined ``0^(−1)`` or an
untyped operand) stays RESIDUAL, a true case with typed operands CLOSES,
and with the helper switched to the old behaviour (every zero drops) the
wrong case closes again (the wrong-fix control).
"""

from __future__ import annotations

import pytest

from jacopy.algebra.derivation import Act
from jacopy.algebra.lie_bracket_vf import LieBracketVF
from jacopy.algorithms.canonicalize import canonicalize
from jacopy.algorithms.simplify import simplify
from jacopy.central.algebroid import algebroid
from jacopy.central.algebroid.rules import BracketBilinearityDefinition
from jacopy.central.calculus.bracket_calculus import SlotZeroDefinition
from jacopy.central.calculus.interior_rules import InteriorVectorLinearityDefinition
from jacopy.central.calculus.slot_rules import WedgeZeroNegDefinition
from jacopy.central.objects import forms, functions, vector_fields
from jacopy.central.objects.interior import Interior
from jacopy.central.tangent.engine import tangent_engine
from jacopy.central.tangent.lie_bracket import LieBracketLeibnizDefinition
from jacopy.core.expr import Integer, Neg, Power, Product, Sum, Symbol
from jacopy.core.pairing import Pairing
from jacopy.core.registry import PropertyRegistry
from jacopy.core.wedge import Wedge
from jacopy.proof.expansion import ExpansionEngine
from jacopy.proof.result import prove

Z = Integer(0)
U = Power(Z, Integer(-1))  # undefined
T = Symbol("T")  # untyped


def _cast():
    reg = PropertyRegistry()
    g, k = functions("g k", registry=reg)
    X, Y = vector_fields("X Y")
    a, b = forms("a b", degree=1)
    E = algebroid("E")
    (u,) = E.sections("u")
    return reg, g, k, X, Y, a, b, E, u


def _closed(engine, lhs, rhs, reg):
    return prove(lhs, rhs, engine=engine, registry=reg).status == "CLOSED"


def _families():
    """name -> (engine builder, [wrong cases], [true cases]) — each case ``(lhs, rhs)``."""
    reg, g, k, X, Y, a, b, E, u = _cast()

    def eng(*rules):
        return lambda: ExpansionEngine([r for r in rules])

    return reg, {
        "algebroid bracket [x, 0]_E": (
            eng(BracketBilinearityDefinition()),
            [(E.bracket(U, Z), Z), (E.bracket(T, Z), Z), (E.bracket(X, Z), Z)],  # X on TM is not a section of E
            [(E.bracket(u, Z), Z), (E.bracket(Z, u), Z)],
        ),
        "Lie bracket [x, 0]_VF": (
            eng(LieBracketLeibnizDefinition(reg)),
            [(LieBracketVF(U, Z), Z), (LieBracketVF(T, Z), Z)],
            [(LieBracketVF(X, Z), Z), (LieBracketVF(Z, Y), Z)],
        ),
        "pairing ⟨0, x⟩": (
            eng(SlotZeroDefinition()),
            [(Pairing(Z, U), Z), (Pairing(T, Z), Z)],
            [(Pairing(Z, X), Z), (Pairing(a, Z), Z)],
        ),
        "wedge x ∧ 0": (
            eng(WedgeZeroNegDefinition()),
            [(Wedge(U, Z), Z), (Wedge(T, Z), Z)],
            [(Wedge(a, Z), Z)],
        ),
        "interior ι_0 x": (
            eng(InteriorVectorLinearityDefinition(reg)),
            [(Act(Interior(Z), U), Z), (Act(Interior(Z), T), Z)],
            [(Act(Interior(Z), a), Z)],
        ),
        "zero operator 0(x)": (
            lambda: tangent_engine(registry=reg),
            [(Act(Z, U), Z), (Act(Z, T), Z)],
            [(Act(Z, g), Z)],
        ),
        "operator on zero D(0)": (
            lambda: tangent_engine(registry=reg),
            [(Act(T, Z), Z)],
            [(Act(X, Z), Z), (Act(Interior(X), Z), Z)],
        ),
        "zero term of a sum": (
            lambda: tangent_engine(registry=reg),
            [(Sum(Product(Z, U), k), k), (Product(Z, Sum(Act(T, g), Act(T, k))), Z)],
            [(Sum(Product(Z, g), k), k), (Sum(Product(Z, Act(X, g)), k), k)],
        ),
        "cancellation x − x": (
            lambda: tangent_engine(registry=reg),
            [(Sum(U, Neg(U)), Z)],
            [(Sum(g, Neg(g)), Z), (Sum(Act(T, g), Neg(Act(T, g))), Z)],  # a defined term cancels, typed or not
        ),
        "power x^0": (
            lambda: tangent_engine(registry=reg),
            [(Power(U, Z), Integer(1))],
            [(Power(g, Z), Integer(1)), (Power(Z, Z), Integer(1))],
        ),
    }


_REG, _FAMILIES = _families()


@pytest.mark.parametrize("family", sorted(_FAMILIES))
def test_a_wrong_zero_drop_stays_residual(family):
    build, wrong, _ = _FAMILIES[family]
    for lhs, rhs in wrong:
        assert not _closed(build(), lhs, rhs, _REG), (family, lhs)


@pytest.mark.parametrize("family", sorted(_FAMILIES))
def test_a_typed_zero_drop_closes(family):
    build, _, true = _FAMILIES[family]
    for lhs, rhs in true:
        assert _closed(build(), lhs, rhs, _REG), (family, lhs)


def _old_behaviour(monkeypatch):
    """The wrong fix: every numeral zero drops its operands again."""
    import importlib

    K = importlib.import_module("jacopy.proof.kernel.extensionality")
    R = importlib.import_module("jacopy.central.algebroid.rules")
    S = importlib.import_module("jacopy.algorithms.simplify")
    for mod in (K, R):
        monkeypatch.setattr(mod, "zero_node", lambda *a, **kw: True, raising=False)
    monkeypatch.setattr(K, "zero_by_linearity", lambda *a, **kw: True)
    monkeypatch.setattr(K, "typed_node", lambda *a, **kw: True)  # the node typing of SlotZero (K-SAG F25)
    # the positive site typing of the algebroid rules (K-SAG F25G) is a second, independent
    # layer: lifted too, so the control isolates the zero judgment
    monkeypatch.setattr(R, "_identified_typed", lambda *a, **kw: True)
    monkeypatch.setattr(K, "typed_site", lambda *a, **kw: True)
    monkeypatch.setattr(K, "multilinear_zero", lambda operands, *a, **kw: any(x == Z for x in operands))
    monkeypatch.setattr(S, "is_zero_product", lambda *a, **kw: True)
    # THE typing reads the inverse of a structural zero as no object (K-SAG F25-4 T5): a third, independent
    # layer over the same definedness judgment, lifted too
    monkeypatch.setattr(K, "zero_reason", lambda *a, **kw: None)
    # the goal gate (K-SAG F25) refuses an untyped goal independently of the
    # judgment; it is lifted here so the control isolates the judgment
    G = importlib.import_module("jacopy.proof.result")
    monkeypatch.setattr(G, "goal_gate", lambda *a, **kw: None)
    # THE power definedness judgment (K-SAG F25-6 pilot P1) reads the same zero: lifted too
    _lift_power_judgment(monkeypatch)


def _lift_power_judgment(monkeypatch):
    import importlib

    PD = importlib.import_module("jacopy.proof.kernel.power_domain")
    J = importlib.import_module("jacopy.proof.judgment")
    monkeypatch.setattr(PD, "power_domain", lambda p, registry, *, mode: J.Verdict(J.Status.DEFINED, "lifted"))


@pytest.mark.parametrize("family", [f for f in sorted(_FAMILIES) if f not in ("cancellation x − x", "power x^0")])
def test_wrong_fix_without_the_judgment_the_wrong_case_closes(family, monkeypatch):
    # the RESIDUAL above is due to the judgment, not to a rule that never fires
    _old_behaviour(monkeypatch)
    build, wrong, _ = _FAMILIES[family]
    lhs, rhs = wrong[0]
    assert _closed(build(), lhs, rhs, _REG), (family, lhs)


def test_wrong_fix_definedness_off_cancels_and_powers_the_undefined(monkeypatch):
    import importlib

    K = importlib.import_module("jacopy.proof.kernel.extensionality")
    monkeypatch.setattr(K, "is_defined", lambda c, *a, **k: True)  # also the prove gate's own reading
    # the gate's inverse-definedness readers of the same judgment (K-SAG F25-4 T5)
    monkeypatch.setattr(K, "zero_reason", lambda c, *a, **k: None)
    monkeypatch.setattr(K, "may_be_zero", lambda c, *a, **k: False)
    # THE library zero judgment the gate asks (K-SAG F25-5 P: inside undefined_goal, on every
    # entry) reads the same base: a reader of the same judgment, lifted too
    R = importlib.import_module("jacopy.proof.result")
    monkeypatch.setattr(R, "inverse_base_zero", lambda b, registry=None: None)
    # THE power definedness judgment (K-SAG F25-6 pilot P1) reads the same zero: lifted too
    _lift_power_judgment(monkeypatch)
    assert canonicalize(Sum(U, Neg(U))) == Z
    assert canonicalize(Power(U, Z)) == Integer(1)


def test_canonicalization_keeps_a_zero_multiple_and_drops_numerals():
    # the boundary is the judgment's: a numeral 0 term is the zero of every slot
    _, g, k, *_ = _cast()
    assert canonicalize(Sum(Product(Z, U), k)) == Sum(k, Product(Z, U))
    assert canonicalize(Sum(Z, k)) == k
    assert canonicalize(Sum(Product(Z, Integer(2)), k)) == k
    assert canonicalize(Sum(Neg(Z), k)) == k
    # a cancelled defined term vanishes; an undefined one is left as 0·x
    assert canonicalize(Sum(g, Neg(g))) == Z
    assert canonicalize(Sum(U, Neg(U))) == Product(Z, U)


def test_constructors_keep_the_zero_factor():
    _, g, k, X, Y, a, b, *_ = _cast()
    assert Product.make(Z, a) == Product(Z, a)
    assert Product.make(Z, Integer(2)) == Z  # numerals only
    # the zero factor stays in the wedge: its degree is the context's, never fixed at |a|+|b| (F25-5 lane D)
    assert Wedge.make(a, Z, b) == Wedge(a, Z, b)
    reg = PropertyRegistry()
    assert simplify(Wedge.make(a, Z, b), reg) == Z
    assert simplify(Wedge.make(U, Z), reg) != Z
