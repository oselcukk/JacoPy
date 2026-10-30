"""K1-13 (numeral constructors), K1-14 (Degree hash), K1-8 (the Power law).

Principle tests: every accepted literal keeps its exact value or is
refused; ``a == b`` implies ``hash(a) == hash(b)`` for degrees and ints;
every degree / kind / Leibniz law of a natural power is the law of its
n-fold product.
"""

from __future__ import annotations

import random
from decimal import Decimal
from fractions import Fraction

import pytest

from jacopy.algebra.derivation import Act, degree_of
from jacopy.algorithms.product_rule import product_rule as expand_product_rule
from jacopy.central.objects import forms, functions, vector_fields
from jacopy.central.objects.kind import kind_of
from jacopy.core.expr import Integer, Neg, One, Power, Product, Rational, Symbol, Zero
from jacopy.core.registry import PropertyRegistry
from jacopy.core.symbolic_degree import Degree
from jacopy.errors import JacoPyError

# --------------------------------------------------------------------- #
# K1-13                                                                  #
# --------------------------------------------------------------------- #


@pytest.mark.parametrize("value", [True, False, "3", 2.5, Fraction(1, 2), Decimal("0.5"), None])
def test_inexact_or_non_numeric_literals_are_refused(value):
    with pytest.raises((JacoPyError, TypeError)):
        Integer(value)
    with pytest.raises((JacoPyError, TypeError)):
        Degree.const(value)


def test_accepted_literals_keep_their_exact_value():
    rng = random.Random(13)
    for _ in range(300):
        p, q = rng.randint(-50, 50), rng.choice([x for x in range(-9, 10) if x])
        r = Rational(p, q)
        f = Fraction(p, q)
        if f.denominator == 1:
            assert r == Integer(f.numerator)
        else:
            assert (r.p, r.q) == (f.numerator, f.denominator)
        assert Degree.const(p) == p


def test_negating_a_numeral_folds_into_the_literal():
    x = Symbol("x")
    assert x - 0 == x
    assert x - Integer(0) == x
    assert -Integer(3) == Integer(-3)
    assert -Rational(1, 2) == Rational(-1, 2)
    assert 0 - x == Neg(x)
    assert -x == Neg(x)  # a non-literal keeps its Neg node
    assert Neg(Integer(3)) != Integer(-3)  # the raw constructor is a first-class node for rules


# --------------------------------------------------------------------- #
# K1-14                                                                  #
# --------------------------------------------------------------------- #


def test_equal_degree_and_int_hash_alike():
    rng = random.Random(14)
    for _ in range(200):
        n = rng.randint(-1000, 1000)
        d = Degree.const(n)
        assert d == n and hash(d) == hash(n)
        assert d in {n} and {n: "v"}.get(d) == "v"
    p = Degree.var("p")
    assert (p - p) == 0 and hash(p - p) == hash(0)
    assert hash(p + 1) == hash(Degree.var("p") + 1)
    assert Degree.const(0) != False  # noqa: E712 - a bool is not a degree  # (NotImplemented both ways)


# --------------------------------------------------------------------- #
# K1-8                                                                   #
# --------------------------------------------------------------------- #


@pytest.fixture
def cast():
    reg = PropertyRegistry()
    f, g = functions("f g", registry=reg)
    (a,) = forms("α", degree=1)
    (w,) = forms("ω", degree=2)
    (X,) = vector_fields("X")
    return reg, f, g, a, w, X


def test_natural_expansion_is_the_n_fold_product():
    b = Symbol("b")
    assert Power(b, Integer(0)).natural_expansion() is One
    assert Power(b, Integer(1)).natural_expansion() == b
    assert Power(b, Integer(3)).natural_expansion() == Product(b, b, b)
    for e in (Integer(-1), Rational(1, 2), Symbol("n")):
        assert Power(b, e).natural_expansion() is None


@pytest.mark.parametrize("n", [0, 1, 2, 3, 5])
def test_degree_and_kind_of_a_natural_power_are_those_of_its_expansion(cast, n):
    reg, f, g, a, w, X = cast
    for base in (f, a, w, Product(f, a), Integer(2)):
        p = Power(base, Integer(n))
        assert degree_of(p, reg) == degree_of(p.natural_expansion(), reg)
        assert kind_of(p, reg) == kind_of(p.natural_expansion(), reg)


def test_non_natural_powers(cast):
    reg, f, g, a, w, X = cast
    assert degree_of(Power(f, Integer(-1)), reg) == 0  # degree-0 base and exponent
    assert degree_of(Power(f, g), reg) == 0
    with pytest.raises(ValueError):
        degree_of(Power(a, Integer(-1)), reg)  # a form to a non-natural power has no degree
    # f⁻¹ is a function where it is defined; its condition (f ≠ 0) is the gate's recorded
    # assumption (T2a M-2, K-SAG F25-5 P: one reading of one object)
    assert kind_of(Power(f, Integer(-1)), reg).kind == "function"
    # a non-natural power of a form is no object (F25G4 K3a S-1)
    assert kind_of(Power(a, Integer(-1)), reg).kind == "mismatch"
    with pytest.raises(ValueError):
        degree_of(Power(Symbol("u"), Integer(2)), reg)  # an undeclared base stays undetermined


def test_leibniz_on_a_natural_power_is_leibniz_on_its_product(cast):
    reg, f, g, a, w, X = cast
    for n in (0, 1, 2, 3):
        p = Power(f, Integer(n))
        assert expand_product_rule(Act(X, p), reg) == expand_product_rule(Act(X, p.natural_expansion()), reg)
    # a numeral non-natural power of a FUNCTION follows the power rule the Leibniz
    # rule gives on b^e·b^(-e) = 1 (T2a M-2, K-SAG F25-5 P): X(f^(-1)) = -f^(-2)·X(f)
    assert expand_product_rule(Act(X, Power(f, Integer(-1))), reg) == \
        Product(Integer(-1), Power(f, Integer(-2)), Act(X, f))
    # a symbolic exponent, or a base of no shown type, stays inert
    for inert in (Act(X, Power(f, Symbol("k"))), Act(X, Power(Symbol("u"), Integer(-1)))):
        assert expand_product_rule(inert, reg) == inert


def test_simplify_of_a_power_times_its_base_does_not_crash(cast):
    from jacopy.algorithms import simplify

    reg, f, g, a, w, X = cast
    simplify(Power(f, Integer(2)) * f, reg)  # main: "Factor (x**2) is neither Scalar nor Graded"
    # the constructor keeps 0·f² (K-SAG MERGE2); the typed zero judgment absorbs it
    assert Zero * Power(f, Integer(2)) == Product(Zero, Power(f, Integer(2)))
    assert simplify(Zero * Power(f, Integer(2)), reg) == Zero
