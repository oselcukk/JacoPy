"""Soundness of the Power rewrites against the pointwise model (K-SAG F25-6
pilot P1, design sections 6 (ii) and 7; :mod:`jacopy.oracle.pointwise`).

For every Power normalizer (the power law, the same-base merge, the zero
root) and the product rule's power rule: the proof CLOSES and THE judgment's
recorded condition set C is read off its ``requires``; in a model satisfying
all of C the two sides AGREE pointwise; for every element of C taken alone,
a model breaking it (and keeping the others as far as the conditions allow)
is NOT an AGREE — a DISAGREE, a DEFINEDNESS_MISMATCH or BOTH_UNDEFINED. This
catches both "requires too weak" (a satisfying model disagrees) and
"requires too strong" (a broken condition still agrees: the condition was
not needed). UNSUPPORTED is never an AGREE.
"""
from __future__ import annotations

from fractions import Fraction

import pytest

pytest.importorskip("sympy")  # this module exercises jacopy.oracle (the optional "oracle" extra)
import sympy

from jacopy.algebra.derivation import Act
from jacopy.core.expr import Integer, Neg, Power, Product, Rational, Sum
from jacopy.core.registry import PropertyRegistry
from jacopy.oracle import pointwise as PW

H = Rational(1, 2)


@pytest.fixture(scope="module")
def env():
    from jacopy.central.objects import functions, vector_fields
    from jacopy.central.tangent.tangent_expansion import tangent_engine

    reg = PropertyRegistry()
    f, g = functions("f g", registry=reg)
    (X,) = vector_fields("X")
    return dict(reg=reg, f=f, g=g, X=X, eng=tangent_engine(registry=reg))


def _cases(env):
    X, f, g = env["X"], env["f"], env["g"]
    r, inv = Power(f, H), Power(f, Integer(-1))
    return {
        # the power law (b^m)^n = b^(mn)
        "(f^(1/2))^2 = f": (Power(r, Integer(2)), f, {"nonneg"}),
        "(f^(1/2))^(-2) = f^(-1)": (Power(r, Integer(-2)), inv, {"nonneg", "nonzero"}),
        "(f^3)^(1/3) = f": (Power(Power(f, Integer(3)), Rational(1, 3)), f, set()),
        "(f^(-1))^(-1) = f": (Power(inv, Integer(-1)), f, {"nonzero"}),
        "(f^(1/2))^(1/3) = f^(1/6)": (Power(r, Rational(1, 3)), Power(f, Rational(1, 6)), {"nonneg"}),
        # the same-base merge b^m * b^n = b^(m+n)
        "f^(1/2) f^(1/2) = f": (Product(r, r), f, {"nonneg"}),
        "f^(-1) f = 1": (Product(inv, f), Integer(1), {"nonzero"}),
        "f^(1/2) f^(-1/2) = 1": (Product(r, Power(f, Neg(H))), Integer(1), {"nonneg", "positive"}),
        "f^2 f^(-1) = f": (Product(Power(f, Integer(2)), inv), f, {"nonzero"}),
        "f^(1/2) g f^(1/2) = f g": (Product(r, g, r), Product(f, g), {"nonneg"}),
        # the power rule D(b^e) = e b^(e-1) D(b)
        "X(f^(1/2)) = 1/2 f^(-1/2) X(f)": (Act(X, r), Product(H, Power(f, Neg(H)), Act(X, f)), {"nonneg", "positive"}),
        "X(f^(-1)) = -f^(-2) X(f)": (Act(X, inv), Neg(Product(Power(f, Integer(-2)), Act(X, f))), {"nonzero"}),
        "X(f^(3/2)) = 3/2 f^(1/2) X(f)": (Act(X, Power(f, Rational(3, 2))), Product(Rational(3, 2), r, Act(X, f)),
                                          {"nonneg"}),
        "X(f^(1/3)) = 1/3 f^(-2/3) X(f)": (Act(X, Power(f, Rational(1, 3))),
                                           Product(Rational(1, 3), Power(f, Rational(-2, 3)), Act(X, f)), {"nonzero"}),
        "X(sqrt f) sqrt f = 1/2 X(f)": (Product(Act(X, r), r), Product(H, Act(X, f)), {"nonneg", "positive"}),
        # numerals
        "(-8)^(1/3) = -2": (Power(Integer(-8), Rational(1, 3)), Integer(-2), set()),
        "2^(-1) = 1/2": (Power(Integer(2), Integer(-1)), Rational(1, 2), set()),
    }


def _condition_codes(res, f):
    """The conditions the proof recorded, as codes on ``f`` (a condition on a power of ``f`` — ``f^(1/2)
    is nonzero`` — is the same condition on ``f``: every power here is a power of ``f``)."""
    codes = set()
    for a in res.requires:
        n = a.name
        if "is defined only" not in n:
            continue
        assert f._repr_inner() in n, n
        if " ≥ 0" in n:
            codes.add("nonneg")
        elif " > 0" in n:
            codes.add("positive")
        elif " is nonzero" in n:
            codes.add("nonzero")
        else:
            codes.add("other:" + n[:50])
    return codes


def _breaking_models(code, env, seed):
    """Models that break the condition ``code`` on f and keep the others as far as possible."""
    f, g, X = env["f"], env["g"], env["X"]
    base = PW.random_model([g], [X], seed=seed, positive=True)
    xx = PW.x
    if code == "nonneg":
        fs = [-1 - xx ** 2]  # f < 0 everywhere: f != 0 holds
        pts = base.points
    elif code == "positive":
        fs = [xx ** 2]  # f >= 0 holds, f = 0 at x = 0
        pts = [Fraction(0)]
    else:  # nonzero
        fs = [sympy.Integer(0), xx ** 2]  # f = 0 (everywhere / at 0): f >= 0 holds
        pts = [Fraction(0)]
    out = []
    for fe in fs:
        m = PW.Model({**base.functions, f: fe}, base.vectors, pts, label=f"break {code}: f = {fe}")
        out.append(m)
    return out


CASE_NAMES = [
    "(f^(1/2))^2 = f", "(f^(1/2))^(-2) = f^(-1)", "(f^3)^(1/3) = f", "(f^(-1))^(-1) = f", "(f^(1/2))^(1/3) = f^(1/6)",
    "f^(1/2) f^(1/2) = f", "f^(-1) f = 1", "f^(1/2) f^(-1/2) = 1", "f^2 f^(-1) = f", "f^(1/2) g f^(1/2) = f g",
    "X(f^(1/2)) = 1/2 f^(-1/2) X(f)", "X(f^(-1)) = -f^(-2) X(f)", "X(f^(3/2)) = 3/2 f^(1/2) X(f)",
    "X(f^(1/3)) = 1/3 f^(-2/3) X(f)", "X(sqrt f) sqrt f = 1/2 X(f)", "(-8)^(1/3) = -2", "2^(-1) = 1/2",
]
#: the cases that invert a power of f (a compound base, K-SAG F26-MEK item 5d): RESIDUAL under their conditions
COMPOUND_INVERSES = ("(f^(1/2))^(-2) = f^(-1)", "(f^(-1))^(-1) = f")


def test_every_case_is_parametrized(env):
    assert sorted(_cases(env)) == sorted(CASE_NAMES)


@pytest.mark.parametrize("name", CASE_NAMES)
def test_power_rewrite_sound_and_its_conditions_necessary(env, name):
    from jacopy.proof import prove

    lhs, rhs, expected = _cases(env)[name]
    f, g, X = env["f"], env["g"], env["X"]
    res = prove(lhs, rhs, engine=env["eng"], registry=env["reg"])
    if name in COMPOUND_INVERSES:
        # the inverse of a power of f is the inverse of a compound base: the chain reaches the goal and closes only
        # under the recorded conditions — a RESIDUAL naming them (K-SAG F26-MEK item 5d); they are read below as before
        assert res.status == "RESIDUAL" and res.closes_if, (name, res.status, res.reason)
    else:
        assert res.status == "CLOSED", (name, res.status, res.reason)
    codes = _condition_codes(res, f)
    assert codes == expected, (name, codes)
    # (a) every condition satisfied: AGREE, in several random positive models
    for seed in range(3):
        m = PW.random_model([f, g], [X], seed=seed, positive=True)
        verdict, detail = PW.compare(lhs, rhs, m)
        assert verdict == PW.AGREE, (name, verdict, detail)
    # (b) each condition broken alone: never AGREE
    for code in sorted(codes):
        for m in _breaking_models(code, env, seed=7):
            verdict, detail = PW.compare(lhs, rhs, m)
            assert verdict != PW.AGREE, (name, code, verdict, detail)
            assert verdict != PW.UNSUPPORTED, (name, code, detail)


def test_unsupported_is_never_agree(env):
    from jacopy.central.objects import forms

    (a,) = forms("a", degree=1)
    f = env["f"]
    m = PW.random_model([f], seed=1, positive=True)
    assert PW.compare(Power(a, H), Power(a, H), m)[0] == PW.UNSUPPORTED  # a form: outside the model
    assert PW.compare(Power(f, env["g"]), Power(f, env["g"]), m)[0] == PW.UNSUPPORTED  # a symbolic exponent
    assert PW.compare(f, f, PW.Model({f: PW.x}, {}, ()))[0] == PW.UNSUPPORTED  # no points


def test_the_model_reads_real_powers(env):
    f = env["f"]
    m = PW.Model({f: -8 + 0 * PW.x}, {}, [Fraction(1)])
    assert PW.compare(Power(f, Rational(1, 3)), Integer(-2), m)[0] == PW.AGREE  # the real odd root
    assert PW.compare(Power(f, H), Power(f, H), m)[0] == PW.BOTH_UNDEFINED  # the even root of a negative
    assert PW.compare(Power(f, H), Integer(1), m)[0] == PW.DEFINEDNESS_MISMATCH
    z = PW.Model({f: 0 * PW.x}, {}, [Fraction(2)])
    assert PW.compare(Power(f, Integer(-1)), Integer(1), z)[0] == PW.DEFINEDNESS_MISMATCH  # 0^(-1)
    assert PW.compare(Power(f, H), Integer(0), z)[0] == PW.AGREE  # 0^(1/2) = 0
    two = PW.Model({f: 2 + 0 * PW.x}, {}, [Fraction(3)])
    assert PW.compare(Product(Power(f, H), Power(f, H)), f, two)[0] == PW.AGREE


def test_a_false_identity_disagrees(env):
    f, g = env["f"], env["g"]
    m = PW.Model({f: PW.x}, {}, [Fraction(-1), Fraction(2)])
    assert PW.compare(Power(Power(f, Integer(2)), H), f, m)[0] == PW.DISAGREE  # |f| != f at x = -1
    m2 = PW.Model({f: -1 - PW.x ** 2}, {}, [Fraction(1)])
    assert PW.compare(Power(Power(f, Integer(2)), H), f, m2)[0] == PW.DISAGREE
    m3 = PW.random_model([f, g], seed=5, positive=True)
    assert PW.compare(Sum(f, g), Product(f, g), m3)[0] == PW.DISAGREE


def test_k6_the_model_differentiates_through_a_zero_of_the_base(env):
    """KP K-6: where the base and its derivative vanish the chain rule has no value, but the real power may still
    be differentiable (|x|^(4/3) at 0: derivative 0); the model reads the order of the base's zero."""
    X, f, g = env["X"], env["f"], env["g"]
    at0 = PW.Model({f: PW.x ** 2, g: PW.x ** 3}, {X: 1 + 0 * PW.x}, [Fraction(0)])
    assert PW.derivative_at(Power(f, Rational(2, 3)), at0, Fraction(0)) == 0  # |x|^(4/3)
    assert PW.derivative_at(Power(f, Rational(3, 2)), at0, Fraction(0)) == 0  # |x|^3
    assert PW.derivative_at(Power(f, H), at0, Fraction(0)) is None  # |x|
    assert PW.derivative_at(Power(g, Rational(1, 3)), at0, Fraction(0)) == 1  # (x^3)^(1/3) = x
    assert PW.derivative_at(Power(g, Rational(2, 3)), at0, Fraction(0)) == 0  # x^2
    assert PW.derivative_at(Power(f, Rational(1, 3)), at0, Fraction(0)) is None  # |x|^(2/3)
    # the true identity X((f − f)^(1/2)) = 0 AGREEs at the zero (no definedness mismatch)
    assert PW.compare(Act(X, Power(Sum(f, Neg(f)), H)), Integer(0), at0)[0] == PW.AGREE
    # the remaining blind spot (documented): the derivative is taken node by node, so X((√f)²) = X(f) is still a
    # DEFINEDNESS_MISMATCH at f = x², x = 0 (√f = |x| is not differentiable there although (√f)² = x² is); never a
    # false AGREE, but a condition broken only at such a point is not detected as unnecessary
    assert PW.compare(Act(X, Power(Power(f, H), Integer(2))), Act(X, f), at0)[0] == PW.DEFINEDNESS_MISMATCH
    # KP K-r6: where the real power is defined on one side or at the point only, the model gives no derivative
    neg = PW.Model({f: -PW.x ** 2, g: PW.x}, {X: 1 + 0 * PW.x}, [Fraction(0)])
    assert PW.derivative_at(Power(f, Rational(3, 2)), neg, Fraction(0)) is None  # domain {0}
    assert PW.derivative_at(Power(g, Rational(3, 2)), neg, Fraction(0)) is None  # domain [0, oo): one-sided
    assert PW.derivative_at(Power(f, Rational(5, 3)), neg, Fraction(0)) == 0  # an odd root: two-sided, fine
