"""The zero judgment of a base is complete on scalar polynomials (K-SAG F26-MEK item 5, K5-a and K5-b).

Before: the library's normal form keeps natural powers as written (``f^2`` next to ``f·f``), so THE zero judgment of
a base (:func:`jacopy.proof.result.library_reading`) read ``f^2 − f·f`` as "symbolic" and the definedness gate let
``(f^2 − f·f)^(−1)`` through: ``D·D^(−1) = 1`` CLOSED. Now the judgment asks THE scalar polynomial judge
(:mod:`jacopy.proof.kernel.scalar_polynomial`) of the base's normal form: natural powers bound to products,
expanded, monomials collected — such a goal is INVALID, naming the zero polynomial. ``prove``'s final comparison asks
the same judge (K5-b): a base the zero judgment reads as 0 is proved 0.

Every verdict is asked in three name sets. Every expression the judge reads as a constant is checked against an
independent numerical evaluation (random values for the atoms; random matrices for NonCommuting ones).
"""

from __future__ import annotations

import random
from fractions import Fraction
from types import SimpleNamespace

import pytest

from jacopy import interior, lie_derivative, prove
from jacopy.algebra.derivation import Act
from jacopy.central.objects import forms, functions, vector_fields
from jacopy.central.tangent.exterior import d
from jacopy.central.tangent.tangent_expansion import tangent_engine
from jacopy.core.expr import Integer, Neg, Power, Product, Rational, Sum, Symbol
from jacopy.core.multi_eval import MultiEval
from jacopy.core.numeral import numeral_value
from jacopy.core.pairing import Pairing
from jacopy.core.properties import NonCommuting, Scalar
from jacopy.core.registry import PropertyRegistry
from jacopy.packages.poisson.nambu import nambu_engine, nambu_structure
from jacopy.proof.expansion import Definition
from jacopy.proof.normalize import normalize
from jacopy.proof.result import inverse_base_zero, library_reading

NAME_SETS = (
    ("f h s t", "p q", "c", "W X Y", "a b", "B"),
    ("u v w z", "m n", "k", "V Y1 Y2", "alpha beta", "Omega"),
    ("phi psi chi xi", "P1 P2", "lam", "Z1 Z2 Z3", "theta1 theta2", "F"),
)
I, P, S, N, Pw = Integer, Product, Sum, Neg, Power
Z, ONE, TWO, THREE, M1 = I(0), I(1), I(2), I(3), I(-1)


def polynomial_reading(e, registry):
    # imported where it is asked: the gate tests below run (and fail) on a tree without the judge too
    from jacopy.proof.kernel.scalar_polynomial import polynomial_reading as judge

    return judge(e, registry)


def is_zero_polynomial(e, registry):
    r = polynomial_reading(e, registry)
    return r is not None and r.value == 0


def sq(x):
    return Pw(x, TWO)


def inv(x):
    return Pw(x, M1)


def _ctx(names):
    fn, nn, cn, vn, an, bn = names
    reg = PropertyRegistry()
    f, h, s, t = functions(fn, registry=reg)
    p, q = functions(nn, registry=reg)
    reg.declare(p, NonCommuting())
    reg.declare(q, NonCommuting())
    c = Symbol(cn)
    reg.declare(c, Scalar())
    W, X, Y = vector_fields(vn)
    a, b = forms(an, degree=1)
    (B,) = forms(bn, degree=2)
    return SimpleNamespace(reg=reg, f=f, h=h, s=s, t=t, p=p, q=q, c=c, W=W, X=X, Y=Y, a=a, b=b, B=B,
                           eng=tangent_engine(registry=reg))


_CTX: dict = {}


@pytest.fixture(params=NAME_SETS, ids=lambda n: n[0].split()[0])
def k(request):
    if request.param not in _CTX:
        _CTX[request.param] = _ctx(request.param)
    return _CTX[request.param]


def _zeros(k):
    """Polynomial zeros (commuting atoms, then NonCommuting ones in the free algebra)."""
    f, h, s, t, p, q, c, X = k.f, k.h, k.s, k.t, k.p, k.q, k.c, k.X
    Xf, Xh = Act(X, f), Act(X, h)
    ia = Act(interior(X), k.a)
    half = Rational(1, 2)
    return [
        ("f^2 - f f", S(sq(f), N(P(f, f)))),
        ("f^3 - f f^2", S(Pw(f, THREE), N(P(f, sq(f))))),
        ("(f+h)^2 - f^2 - 2fh - h^2", S(sq(S(f, h)), N(sq(f)), N(P(TWO, f, h)), N(sq(h)))),
        ("(f+h)(f-h) - f^2 + h^2", S(P(S(f, h), S(f, N(h))), N(sq(f)), sq(h))),
        ("(f h)^2 - f^2 h^2", S(sq(P(f, h)), N(P(sq(f), sq(h))))),
        ("(f+h)^3 - ...", S(Pw(S(f, h), THREE), N(Pw(f, THREE)), N(P(THREE, sq(f), h)), N(P(THREE, f, sq(h))),
                            N(Pw(h, THREE)))),
        ("(f^2)^2 - f^4", S(sq(sq(f)), N(Pw(f, I(4))))),
        ("(-f)^2 - f^2", S(sq(N(f)), N(sq(f)))),
        ("(2f)^2 - 4f^2", S(sq(P(TWO, f)), N(P(I(4), sq(f))))),
        ("Brahmagupta", S(P(S(sq(f), sq(h)), S(sq(s), sq(t))), N(sq(S(P(f, s), N(P(h, t))))),
                          N(sq(S(P(f, t), P(h, s)))))),
        ("X(f)^2 - X(f) X(f)", S(sq(Xf), N(P(Xf, Xf)))),
        ("(X(f)+X(h))^2 - ...", S(sq(S(Xf, Xh)), N(sq(Xf)), N(P(TWO, Xf, Xh)), N(sq(Xh)))),
        ("(i_X a)^2 - (i_X a)(i_X a)", S(sq(ia), N(P(ia, ia)))),
        ("c^2 - c c (Scalar c)", S(sq(c), N(P(c, c)))),
        ("half (f+h)^2 - ...", S(P(half, sq(S(f, h))), N(P(half, sq(f))), N(P(f, h)), N(P(half, sq(h))))),
        ("(f^-1)^2 - f^-1 f^-1", S(sq(inv(f)), N(P(inv(f), inv(f))))),
        ("f h - h f", S(P(f, h), N(P(h, f)))),
        ("p^2 - p p (NonCommuting)", S(sq(p), N(P(p, p)))),
        ("(p+q)^2 - p^2 - pq - qp - q^2 (NonCommuting)", S(sq(S(p, q)), N(sq(p)), N(P(p, q)), N(P(q, p)), N(sq(q)))),
        ("(p f)^2 - p f p f (mixed)", S(sq(P(p, f)), N(P(p, f, p, f)))),
    ]


def _not_zero(k):
    """Not the zero polynomial: never read as 0 (a constant only when it is one)."""
    f, h, p, q = k.f, k.h, k.p, k.q
    Xf, Xh = Act(k.X, f), Act(k.X, h)
    return [
        ("f^2 - f h", S(sq(f), N(P(f, h))), None),
        ("(f+h)^2 - f^2 - h^2", S(sq(S(f, h)), N(sq(f)), N(sq(h))), None),
        ("f^2 + 1", S(sq(f), ONE), None),
        ("X(f)^2 - X(f) X(h)", S(sq(Xf), N(P(Xf, Xh))), None),
        ("p q - q p (NonCommuting)", S(P(p, q), N(P(q, p))), None),
        ("(p+q)^2 - p^2 - 2pq - q^2 (NonCommuting)", S(sq(S(p, q)), N(sq(p)), N(P(TWO, p, q)), N(sq(q))), None),
        ("p f - f p (p NonCommuting)", S(P(p, f), N(P(f, p))), None),
        ("(f+h)^2 - f^2 - 2fh - h^2 - 1", S(sq(S(f, h)), N(sq(f)), N(P(TWO, f, h)), N(sq(h)), M1), Fraction(-1)),
        ("(f+1)^2 - f^2 - 2f", S(sq(S(f, ONE)), N(sq(f)), N(P(TWO, f))), Fraction(1)),
    ]


def _out_of_class(k):
    """A product that is no pointwise product of functions (operators, forms) or an undefined atom: no answer."""
    X, Y, a, b, f = k.X, k.Y, k.a, k.b, k.f
    return [
        ("X Y - Y X (operators)", S(P(X, Y), N(P(Y, X)))),
        ("(X+Y)^2 - X^2 - 2XY - Y^2 (operators)", S(sq(S(X, Y)), N(sq(X)), N(P(TWO, X, Y)), N(sq(Y)))),
        ("a b + b a (1-forms)", S(P(a, b), P(b, a))),
        ("f X - X f (composition)", S(P(f, X), N(P(X, f)))),
        ("0 * 0^-1 (no value)", P(Z, inv(Z))),
        ("(f-f)^-1 - (f-f)^-1 (no value)", S(inv(S(f, N(f))), N(inv(S(f, N(f)))))),
    ]


# ---- the judge -------------------------------------------------------------------------------------------------


def test_the_judge_reads_every_polynomial_zero_as_zero(k):
    missed = [name for name, e in _zeros(k) if not is_zero_polynomial(e, k.reg)]
    assert missed == []


def test_the_judge_never_reads_a_nonzero_polynomial_as_zero(k):
    for name, e, const in _not_zero(k):
        r = polynomial_reading(e, k.reg)
        if const is None:
            assert r is None, name
        else:
            assert r is not None and r.kind == "exact" and r.value == const, name


def test_the_judge_has_no_answer_out_of_its_class(k):
    assert [name for name, e in _out_of_class(k) if polynomial_reading(e, k.reg) is not None] == []


def test_an_expansion_over_the_monomial_budget_is_no_answer(k):
    # the free associative algebra: (p + q)^13 has 2^13 = 8192 words, over the budget of 4096
    from jacopy.proof.kernel.scalar_polynomial import MONOMIAL_BUDGET

    big = Pw(S(k.p, k.q), I(13))
    assert 2 ** 13 > MONOMIAL_BUDGET
    assert polynomial_reading(S(big, N(big)), k.reg) is None
    small = Pw(S(k.p, k.q), I(5))
    assert is_zero_polynomial(S(small, N(small)), k.reg)


# ---- an independent numerical cross-check of every constant the judge reads ------------------------------------------

_ARITH = (Integer, Rational, Neg, Sum, Product)


def _matmul(x, y):
    return tuple(tuple(sum(x[i][m] * y[m][j] for m in range(3)) for j in range(3)) for i in range(3))


def _scalar(v):
    return tuple(tuple(Fraction(v) if i == j else Fraction(0) for j in range(3)) for i in range(3))


def _evaluate(e, values, rng, ordered):
    """``e`` evaluated with each atom (a node that is not arithmetic, keyed by its written form) given a random value:
    a random rational, or — for an atom of ``ordered`` — a random 3x3 rational matrix (scalars are multiples of the
    identity). Independent of the judge: no expansion, no monomials, the tree is evaluated as it stands."""
    t = type(e)
    if t in (Integer, Rational):
        return _scalar(numeral_value(e).value)
    if t is Neg:
        x = _evaluate(e.arg, values, rng, ordered)
        return tuple(tuple(-v for v in row) for row in x)
    if t is Sum:
        out = _scalar(0)
        for c in e.children:
            x = _evaluate(c, values, rng, ordered)
            out = tuple(tuple(out[i][j] + x[i][j] for j in range(3)) for i in range(3))
        return out
    if t is Product:
        out = _scalar(1)
        for c in e.children:
            out = _matmul(out, _evaluate(c, values, rng, ordered))
        return out
    if t is Power and numeral_value(e.exp).kind == "exact" and numeral_value(e.exp).value.denominator == 1 \
            and numeral_value(e.exp).value >= 1:
        base = _evaluate(e.base, values, rng, ordered)
        out = _scalar(1)
        for _ in range(int(numeral_value(e.exp).value)):
            out = _matmul(out, base)
        return out
    key = e._repr_inner()
    if key not in values:
        if key in ordered:
            values[key] = tuple(tuple(Fraction(rng.randint(-9, 9), rng.randint(1, 5)) for _ in range(3))
                                for _ in range(3))
        else:
            values[key] = _scalar(Fraction(rng.randint(-50, 50), rng.randint(1, 7)))
    return values[key]


def _corpus(k):
    out = [e for _, e in _zeros(k)] + [e for _, e, _c in _not_zero(k)]
    # the normal forms THE zero judgment asks the judge about (the product rule ran first)
    for _, D in _normal_form_family(k):
        nf = normalize(k.eng, D, k.reg, rounds=8, inner_rounds=64, max_steps=256, passes=("product_rule", "simplify"))
        out.append(nf.expr)
    return out


def test_every_constant_the_judge_reads_agrees_with_a_numerical_evaluation(k):
    rng = random.Random(20261206)
    ordered = (k.p._repr_inner(), k.q._repr_inner())
    checked = 0
    for e in _corpus(k):
        r = polynomial_reading(e, k.reg)
        if r is None:
            continue
        for _ in range(5):
            assert _evaluate(e, {}, rng, ordered) == _scalar(r.value), e._repr_inner()
        checked += 1
    assert checked >= 20


# ---- K5-a: the definedness gate refuses a hidden zero denominator --------------------------------------------------


def _hidden(k):
    f, h, X = k.f, k.h, k.X
    return [
        ("f^2 - f f", S(sq(f), N(P(f, f)))),
        ("(f+h)^2 - f^2 - 2fh - h^2", S(sq(S(f, h)), N(sq(f)), N(P(TWO, f, h)), N(sq(h)))),
        ("(f+h)(f-h) - f^2 + h^2", S(P(S(f, h), S(f, N(h))), N(sq(f)), sq(h))),
        ("X(f)^2 - X(f) X(f)", S(sq(Act(X, f)), N(P(Act(X, f), Act(X, f))))),
    ]


def _shapes(k, D):
    Di = inv(D)
    iW = interior(k.W)
    return [
        ("iW(2 D^-1) = 0", Act(iW, P(TWO, Di)), Z),
        ("iW(f D^-1) = 0", Act(iW, P(k.f, Di)), Z),
        ("D D^-1 = 1", P(D, Di), ONE),
        ("D^-1 - D^-1 = 0", S(Di, N(Di)), Z),
        ("X(2 D^-1) = 2 X(D^-1)", Act(k.X, P(TWO, Di)), P(TWO, Act(k.X, Di))),
        ("iW(D^-1 a) = D^-1 iW(a)", Act(iW, P(Di, k.a)), P(Di, Act(iW, k.a))),
    ]


def test_a_hidden_zero_denominator_is_invalid(k):
    seen = []
    for dname, D in _hidden(k):
        assert inverse_base_zero(D, k.reg) == "THE library's normal form of it is the zero polynomial in its atoms"
        for gname, lhs, rhs in _shapes(k, D):
            r = prove(lhs, rhs, engine=k.eng, registry=k.reg, max_steps=2000)
            seen.append((dname, gname, r.status))
            assert r.status == "INVALID", (dname, gname, r.status, r.reason)
            assert "zero polynomial" in r.reason
    assert len(seen) == 24


def test_a_power_of_a_hidden_negative_constant_is_read_as_that_constant(k):
    f, h = k.f, k.h
    minus_one = S(sq(S(f, h)), N(sq(f)), N(P(TWO, f, h)), N(sq(h)), M1)
    r = library_reading(minus_one, k.reg)
    assert r.kind == "exact" and r.value == -1
    half = Pw(minus_one, Rational(1, 2))
    assert prove(half, half, engine=k.eng, registry=k.reg).status == "INVALID"  # an even root of -1


def test_the_root_of_a_hidden_zero_is_defined_without_a_condition(k):
    for dname, D in _hidden(k):
        root = Pw(D, Rational(1, 2))
        r = prove(root, root, engine=k.eng, registry=k.reg)
        assert r.status == "CLOSED", dname
        assert not any("defined only then" in a.name for a in r.requires), dname


def _normal_form_family(k):
    """Zeros the library normal form itself produces and could not cancel (natural powers next to products)."""
    f, h, X = k.f, k.h, k.X
    Xf = Act(X, f)
    return [
        ("X(f f f) - 3 f^2 X(f)", S(Act(X, P(f, f, f)), N(P(THREE, sq(f), Xf)))),
        ("L_X(f^2 h) - 2 f h X(f) - f f X(h)", S(Act(lie_derivative(X), P(sq(f), h)), N(P(TWO, f, h, Xf)),
                                                 N(P(f, f, Act(X, h))))),
        ("i_X d(f f) f - 2 f^2 X(f)", S(P(Act(interior(X), d(P(f, f))), f), N(P(TWO, sq(f), Xf)))),
        ("X(X(f^2)) - 2 X(f)^2 - 2 f X(X(f))", S(Act(X, Act(X, sq(f))), N(P(TWO, sq(Xf))), N(P(TWO, f, Act(X, Xf))))),
    ]


def test_a_zero_the_normal_form_produces_is_a_zero_denominator(k):
    for dname, D in _normal_form_family(k):
        assert inverse_base_zero(D, k.reg) is not None, dname
        for gname, lhs, rhs in _shapes(k, D)[:3]:
            assert prove(lhs, rhs, engine=k.eng, registry=k.reg).status == "INVALID", (dname, gname)


def test_a_hidden_zero_born_in_the_middle_of_the_chain_does_not_close(k):
    """The caller's rule g := f·f: the gate sees an independent symbol g; the chain opens it, and THE step
    definedness finds (f^2 − f·f)^(−1) — the same zero judgment."""
    f = k.f
    (g,) = functions("g_" + f._repr_inner(), registry=k.reg)

    class GDef(Definition):
        name, anchor = "caller: g := f f", type(g)

        def matches(self, e):
            return e == g

        def rewrite(self, e):
            return P(f, f)

    eng = tangent_engine(registry=k.reg)
    eng.register(GDef())
    D = S(sq(f), N(g))
    for gname, lhs, rhs in _shapes(k, D)[:3]:
        r = prove(lhs, rhs, engine=eng, registry=k.reg)
        assert r.status != "CLOSED", (gname, r.status)
        assert r.status in ("RESIDUAL", "INVALID"), gname


# ---- what stays ----------------------------------------------------------------------------------------------------


def test_zeros_seen_before_stay_invalid(k):
    f, X = k.f, k.X
    iW = interior(k.W)
    seen = [S(f, N(f)), S(P(TWO, f), N(f), N(f)), P(f, Z), S(Act(lie_derivative(X), f), N(Act(X, f))),
            S(Act(interior(X), d(f)), N(Act(X, f))), S(Pairing(d(f), X), N(Act(X, f))),
            MultiEval(d(d(k.s)), X, k.Y), Act(iW, f), sq(S(f, N(f))), S(Pw(f, Z), M1), Act(X, ONE),
            S(Act(X, P(f, k.h)), N(P(f, Act(X, k.h))), N(P(k.h, Act(X, f)))), S(P(f, k.h), N(P(k.h, f)))]
    for D in seen:
        assert prove(Act(iW, P(TWO, inv(D))), Z, engine=k.eng, registry=k.reg).status == "INVALID", D._repr_inner()


def test_the_f25_t2a_wrong_degree_twins_never_close(k):
    eng, B, X, f = k.eng, k.B, k.X, k.f
    N2 = nambu_structure(p=2, declare=("fundamental-identity",))
    (eta,) = forms("eta_" + B._repr_inner(), degree=2)
    engN = nambu_engine(N2, registry=k.reg)
    rows = [(MultiEval(B, X, P(Z, k.b)), Z, eng), (Pairing(P(Z, B), X), Z, eng),
            (N2.sharp_vf(P(Z, d(eta))), Z, engN), (P(f, Pairing(P(Z, B), X)), Z, eng),
            (Act(interior(k.W), P(f, Pairing(P(Z, B), X))), Z, eng),
            (Act(interior(k.W), P(TWO, inv(S(f, N(f))))), Z, eng)]
    for lhs, rhs, e in rows:
        assert prove(lhs, rhs, engine=e, registry=k.reg).status == "INVALID", lhs._repr_inner()


# ---- K5-b: prove's final comparison asks the same judge -------------------------------------------------------------


def test_prove_closes_every_commutative_polynomial_zero(k):
    commuting = [(n, e) for n, e in _zeros(k) if "NonCommuting" not in n and "mixed" not in n]
    bad = [(n, prove(e, Z, engine=k.eng, registry=k.reg).status) for n, e in commuting]
    assert [b for b in bad if b[1] != "CLOSED"] == []


def test_prove_closes_a_power_against_its_product_by_the_judge(k):
    f, h = k.f, k.h
    r = prove(sq(f), P(f, f), engine=k.eng, registry=k.reg)
    assert r.status == "CLOSED"
    assert any(s.rule == "scalar polynomial" for s in r.chain.steps)
    # the step rests on the order judgment's reading (no NonCommuting declaration): recorded
    assert any("NonCommuting" in a.name for a in r.requires)
    r = prove(sq(S(f, h)), S(sq(f), P(TWO, f, h), sq(h)), engine=k.eng, registry=k.reg)
    assert r.status == "CLOSED"


def test_prove_does_not_close_what_is_not_the_zero_polynomial(k):
    f, h, p, q = k.f, k.h, k.p, k.q
    assert prove(sq(S(f, h)), S(sq(f), P(THREE, f, h), sq(h)), engine=k.eng, registry=k.reg).status != "CLOSED"
    assert prove(P(p, q), P(q, p), engine=k.eng, registry=k.reg).status != "CLOSED"
    assert prove(sq(S(p, q)), S(sq(p), P(TWO, p, q), sq(q)), engine=k.eng, registry=k.reg).status != "CLOSED"
    assert prove(P(k.X, k.Y), P(k.Y, k.X), engine=k.eng, registry=k.reg).status != "CLOSED"


def test_a_base_the_zero_judgment_reads_as_zero_is_proved_zero(k):
    """One judge, one answer: the zero judgment saying "D is 0" and prove(D, 0) RESIDUAL cannot both happen (with
    the engine whose normal form the judgment reads)."""
    checked = 0
    for name, D in _zeros(k) + _hidden(k) + _normal_form_family(k):
        if inverse_base_zero(D, k.reg) is not None:
            assert prove(D, Z, engine=k.eng, registry=k.reg).status == "CLOSED", name
            checked += 1
    assert checked >= 20
