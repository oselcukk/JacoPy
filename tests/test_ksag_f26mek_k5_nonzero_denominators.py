"""True identities with denominators that are NOT zero keep closing (K-SAG F26-MEK item 5, acceptance 3).

The zero judgment of a base became complete on scalar polynomials (K5-a) and the definedness gate also asks the
proving engine whether a base is zero (K5-m). Neither may refuse a goal whose denominators are not zero: 48 true
identities with nonzero denominators — the tangent engine, a Poisson engine and a Nambu engine — close, under the
recorded caller assumption that each base is nonzero (Oğuzhan's defined-object rule), in three name sets (the
verdict does not depend on the names).
"""

from __future__ import annotations

import pytest

from jacopy import interior, lie_derivative, prove
from jacopy.algebra.derivation import Act
from jacopy.central.objects import forms, functions, vector_fields
from jacopy.central.tangent.exterior import d
from jacopy.central.tangent.tangent_expansion import tangent_engine
from jacopy.core.expr import Integer, Neg, Power, Product, Rational, Sum
from jacopy.core.registry import PropertyRegistry
from jacopy.packages.poisson.core import poisson_engine, poisson_structure
from jacopy.packages.poisson.nambu import nambu_engine, nambu_structure

NAME_SETS = (
    ("f h s", "W X", "a", "eta", "π"),
    ("u v w", "V Y", "b", "beta", "ϖ"),
    ("phi psi chi", "Z1 Z2", "theta", "omega", "P"),
)


def _identities(names):
    fn, vn, an, en, pn = names
    reg = PropertyRegistry()
    f, h, s = functions(fn, registry=reg)
    W, X = vector_fields(vn)
    (a,) = forms(an, degree=1)
    (eta,) = forms(en, degree=2)
    eng = tangent_engine(registry=reg)
    PS = poisson_structure(pn, declare=("poisson",))
    engP = poisson_engine(registry=reg, structures=(PS,), declare_sn=False)
    br = PS.bracket
    N2 = nambu_structure(p=2, declare=("fundamental-identity",))
    engN = nambu_engine(N2, registry=reg)
    I, P, S, N, Pw = Integer, Product, Sum, Neg, Power
    one, two = I(1), I(2)
    inv = lambda x: Pw(x, I(-1))  # noqa: E731
    sq = lambda x: Pw(x, two)  # noqa: E731
    G = S(sq(f), one)
    Q = S(sq(f), N(P(f, h)))
    iW = interior(W)
    rows = [
        ("tangent", "f^-1 f = 1", P(inv(f), f), one, eng),
        ("tangent", "f f^-1 = 1", P(f, inv(f)), one, eng),
        ("tangent", "f^2 f^-1 = f", P(sq(f), inv(f)), f, eng),
        ("tangent", "f^-1 - f^-1 = 0", S(inv(f), N(inv(f))), I(0), eng),
        ("tangent", "X(f^-1) = -f^-2 X(f)", Act(X, inv(f)), N(P(Pw(f, I(-2)), Act(X, f))), eng),
        ("tangent", "X(f f^-1) = 0", Act(X, P(f, inv(f))), I(0), eng),
        ("tangent", "iW(f^-1 a) = f^-1 iW(a)", Act(iW, P(inv(f), a)), P(inv(f), Act(iW, a)), eng),
        ("tangent", "iW(2 f^-1) = 0", Act(iW, P(two, inv(f))), I(0), eng),
        ("tangent", "d(f^-1) = -f^-2 df", d(inv(f)), N(P(Pw(f, I(-2)), d(f))), eng),
        ("tangent", "(f+h)^-1 (f+h) = 1", P(inv(S(f, h)), S(f, h)), one, eng),
        ("tangent", "(f^2+1)^-1 (f^2+1) = 1", P(inv(G), G), one, eng),
        ("tangent", "(f^2-fh)^-1 (f^2-fh) = 1", P(inv(Q), Q), one, eng),
        ("tangent", "X(f)^-1 X(f) = 1", P(inv(Act(X, f)), Act(X, f)), one, eng),
        ("tangent", "f^(1/2) f^(1/2) = f", P(Pw(f, Rational(1, 2)), Pw(f, Rational(1, 2))), f, eng),
        ("tangent", "L_X(f^-1 a) = X(f^-1) a + f^-1 L_X a", Act(lie_derivative(X), P(inv(f), a)),
         S(P(Act(X, inv(f)), a), P(inv(f), Act(lie_derivative(X), a))), eng),
        ("tangent", "X(f^-1) f^2 = -X(f)", P(Act(X, inv(f)), sq(f)), N(Act(X, f)), eng),
        ("tangent", "iW(d(f^-1)) = -f^-2 W(f)", Act(iW, d(inv(f))), N(P(Pw(f, I(-2)), Act(W, f))), eng),
        ("tangent", "L_X(f^-1) = X(f^-1)", Act(lie_derivative(X), inv(f)), Act(X, inv(f)), eng),
        ("tangent", "X(h f^-1) = X(h) f^-1 - h f^-2 X(f)", Act(X, P(h, inv(f))),
         S(P(Act(X, h), inv(f)), N(P(h, Pw(f, I(-2)), Act(X, f)))), eng),
        ("tangent", "(f h)^-1 f = (f h)^-1 f", P(inv(P(f, h)), f), P(inv(P(f, h)), f), eng),
        ("tangent", "X(f^-2) = -2 f^-3 X(f)", Act(X, Pw(f, I(-2))), N(P(two, Pw(f, I(-3)), Act(X, f))), eng),
        ("tangent", "(f^2)^-1 f^2 = 1", P(inv(sq(f)), sq(f)), one, eng),
        ("tangent", "f^-1 h^-1 f h = 1", P(inv(f), inv(h), f, h), one, eng),
        ("tangent", "d(h f^-1) = f^-1 dh - h f^-2 df", d(P(h, inv(f))),
         S(P(inv(f), d(h)), N(P(h, Pw(f, I(-2)), d(f)))), eng),
        ("tangent", "iW(f^-1 df) = f^-1 W(f)", Act(iW, P(inv(f), d(f))), P(inv(f), Act(W, f)), eng),
        ("tangent", "L_X(f^-1 h) = X(f^-1 h)", Act(lie_derivative(X), P(inv(f), h)), Act(X, P(inv(f), h)), eng),
        ("poisson", "{f,h^-1} = -h^-2 {f,h}", br(f, inv(h)), N(P(Pw(h, I(-2)), br(f, h))), engP),
        ("poisson", "{f,h}^-1 {f,h} = 1", P(inv(br(f, h)), br(f, h)), one, engP),
        ("poisson", "{f^-1,h} = -f^-2 {f,h}", br(inv(f), h), N(P(Pw(f, I(-2)), br(f, h))), engP),
        ("poisson", "{f,h} s^-1 = s^-1 {f,h}", P(br(f, h), inv(s)), P(inv(s), br(f, h)), engP),
        ("poisson", "{f, h s^-1} = s^-1 {f,h} - h s^-2 {f,s}", br(f, P(h, inv(s))),
         S(P(inv(s), br(f, h)), N(P(h, Pw(s, I(-2)), br(f, s)))), engP),
        ("poisson", "(1+{f,h})^-1 (1+{f,h}) = 1", P(inv(S(one, br(f, h))), S(one, br(f, h))), one, engP),
        ("poisson", "{f,h}^-1 - {f,h}^-1 = 0", S(inv(br(f, h)), N(inv(br(f, h)))), I(0), engP),
        ("poisson", "iW(2 {f,h}^-1) = 0", Act(iW, P(two, inv(br(f, h)))), I(0), engP),
        ("poisson", "{f,h} {f,h}^-1 s = s", P(br(f, h), inv(br(f, h)), s), s, engP),
        ("poisson", "{f^-1,h^-1} = f^-2 h^-2 {f,h}", br(inv(f), inv(h)), P(Pw(f, I(-2)), Pw(h, I(-2)), br(f, h)), engP),
        ("poisson", "X(f^-1) = -f^-2 X(f)", Act(X, inv(f)), N(P(Pw(f, I(-2)), Act(X, f))), engP),
        ("poisson", "{f,h}^-1 {h,f} = -1", P(inv(br(f, h)), br(h, f)), I(-1), engP),
        ("nambu", "Pi(f^-1 eta) = f^-1 Pi(eta)", N2.sharp_vf(P(inv(f), eta)), P(inv(f), N2.sharp_vf(eta)), engN),
        ("nambu", "f f^-1 = 1", P(f, inv(f)), one, engN),
        ("nambu", "X(f^-1) = -f^-2 X(f)", Act(X, inv(f)), N(P(Pw(f, I(-2)), Act(X, f))), engN),
        ("nambu", "Pi(f^-1 eta)(h) = f^-1 Pi(eta)(h)", Act(N2.sharp_vf(P(inv(f), eta)), h),
         P(inv(f), Act(N2.sharp_vf(eta), h)), engN),
        ("nambu", "iW(f^-1 a) = f^-1 iW(a)", Act(iW, P(inv(f), a)), P(inv(f), Act(iW, a)), engN),
        ("nambu", "(f+h)^-1 (f+h) = 1", P(inv(S(f, h)), S(f, h)), one, engN),
        ("nambu", "d(f^-1) = -f^-2 df", d(inv(f)), N(P(Pw(f, I(-2)), d(f))), engN),
        ("nambu", "X(f^-1 h) = -f^-2 X(f) h + f^-1 X(h)", Act(X, P(inv(f), h)),
         S(P(N(Pw(f, I(-2))), Act(X, f), h), P(inv(f), Act(X, h))), engN),
        ("nambu", "(f^2+1)^-1 (f^2+1) = 1", P(inv(G), G), one, engN),
        ("nambu", "Pi(f^-1 h eta) = f^-1 h Pi(eta)", N2.sharp_vf(P(inv(f), h, eta)), P(inv(f), h, N2.sharp_vf(eta)),
         engN),
    ]
    return reg, rows


_CACHE: dict = {}


def _rows(names):
    if names not in _CACHE:
        _CACHE[names] = _identities(names)
    return _CACHE[names]


def test_there_are_at_least_forty_identities_over_three_engines():
    _, rows = _rows(NAME_SETS[0])
    assert len(rows) >= 40
    assert {r[0] for r in rows} == {"tangent", "poisson", "nambu"}


@pytest.mark.parametrize("names", NAME_SETS, ids=lambda n: n[0].replace(" ", "-"))
def test_true_identities_with_nonzero_denominators_close(names):
    reg, rows = _rows(names)
    bad = []
    closed = 0
    for engine_name, label, lhs, rhs, eng in rows:
        r = prove(lhs, rhs, engine=eng, registry=reg, max_steps=4000)
        closed += r.status == "CLOSED"
        # a true identity is never refused: its chain reaches the goal. Over a plain denominator it is CLOSED;
        # over a compound one nobody shows nonzero ((1 + {f,h})^-1, (f + h)^-1, (f^2 + 1)^-1) it closes only under
        # the recorded condition — a RESIDUAL naming it (K-SAG F26-MEK item 5d)
        if not (r.status == "CLOSED" or (r.status == "RESIDUAL" and r.closes_if)):
            bad.append((engine_name, label, r.status, (r.reason or "")[:160]))
    assert bad == []
    assert closed >= 30, closed


@pytest.mark.parametrize("names", NAME_SETS, ids=lambda n: n[0].replace(" ", "-"))
def test_a_closed_identity_records_that_its_symbolic_base_is_nonzero(names):
    """The defined-object rule is unchanged: the condition is a recorded caller assumption, not a refusal."""
    reg, rows = _rows(names)
    engine_name, label, lhs, rhs, eng = rows[0]
    r = prove(lhs, rhs, engine=eng, registry=reg)
    assert r.status == "CLOSED"
    assert any("is nonzero (invertible)" in a.name and a.kind == "caller" for a in r.requires)
