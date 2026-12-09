"""``Torsion`` and ``NonMetricity`` declare their linear edges (K-SAG F26 package follow-up round 2, item 6;
audit finding k5c-ma-iki-satir).

The zero table reads each library class's ``linear_edges`` declaration (K5-c). In the metric-affine package
``MetricValue`` and ``Curvature`` were declared; ``Torsion`` and ``NonMetricity``, linear too, were not, so the
ordinary ``prove`` with no engine left ``T(0, Y) = 0``, ``Q(X, 0, Z) = 0`` open (the metric-affine engine closed them
by expanding the definitions).

Why every declared edge is linear (from the classes' definitions):

* ``T(X, Y) := ∇_X Y − ∇_Y X − [X, Y]``: ``∇`` is ℝ-linear (indeed C∞-linear) in its direction and ℝ-linear in its
  argument, the bracket is ℝ-bilinear; ``T`` is a tensor (C∞-bilinear), hence linear in ``X`` (edge 0) and ``Y``
  (edge 1).
* ``Q(X, Y, Z) := X(g(Y, Z)) − g(∇_X Y, Z) − g(Y, ∇_X Z) = (∇_X g)(Y, Z)``: C∞-linear in the direction ``X``
  (edge 0); additive and ℝ-homogeneous in ``Y`` and ``Z`` (``g`` bilinear, ``∇_X`` additive, ``∇_X(cY) = c∇_X Y``
  for a constant ``c``), indeed C∞-linear (``∇g`` is a tensor): edges 1 and 2.

Correct propositions close with no engine (and with the metric-affine engine, as before); wrong twins (a zero beside
an undefined neighbour, an ill-typed zero, a foreign bundle's section, a non-zero lookalike, a zero inside a power
base / exponent) never close, on either path, in two name sets.
"""

from __future__ import annotations

import functools

import pytest

import jacopy as j
from jacopy.core.expr import Integer, Neg, Power, Product, Sum

CLOSED = "CLOSED"
Z = Integer(0)
NAMES = {"plain": ("f", "X Y W", "om", "u"), "kedi": ("kedi", "Tavuk Balik At", "inek", "kuzu")}


@functools.lru_cache(maxsize=None)
def _world(key):
    from jacopy.central.algebroid import algebroid
    from jacopy.central.objects import Bundle
    from jacopy.packages.metric_affine.metric_affine_expansion import metric_affine_engine

    fn, xyz, om_, u_ = NAMES[key]
    reg = j.PropertyRegistry()
    (f,) = j.functions(fn, registry=reg)
    X, Y, W = j.vector_fields(xyz)
    (om,) = j.forms(om_, degree=1)
    E = algebroid("E", Bundle("E"), declare=("lie",))
    (u,) = E.sections(u_)
    return dict(reg=reg, f=f, X=X, Y=Y, W=W, om=om, u=u, eng=metric_affine_engine(registry=reg))


def _T(a, b):
    from jacopy.packages.metric_affine.torsion_curvature import Torsion

    return Torsion("∇", a, b)


def _Q(a, b, c):
    from jacopy.packages.metric_affine.metric import NonMetricity

    return NonMetricity("∇", "g", a, b, c)


def test_the_two_classes_declare_every_edge():
    from jacopy.core.fields import edges
    from jacopy.packages.metric_affine.metric import NonMetricity
    from jacopy.packages.metric_affine.torsion_curvature import Torsion

    W = _world("plain")
    assert Torsion.__dict__["linear_edges"] == ((0, "any"), (1, "any"))
    assert NonMetricity.__dict__["linear_edges"] == ((0, "any"), (1, "any"), (2, "any"))
    assert edges(_T(W["X"], W["Y"])) == (W["X"], W["Y"])  # edge i is the i-th argument
    assert edges(_Q(W["X"], W["Y"], W["W"])) == (W["X"], W["Y"], W["W"])


def _true(W):
    X, Y, V, f = W["X"], W["Y"], W["W"], W["f"]
    return [
        ("T(0, Y) = 0", _T(Z, Y), Z),
        ("T(X, 0) = 0", _T(X, Z), Z),
        ("Q(0, Y, W) = 0", _Q(Z, Y, V), Z),
        ("Q(X, 0, W) = 0", _Q(X, Z, V), Z),
        ("Q(X, Y, 0) = 0", _Q(X, Y, Z), Z),
        ("T(X, Y) + T(0, Y) = T(X, Y)", Sum(_T(X, Y), _T(Z, Y)), _T(X, Y)),
        ("Q(X, Y, W) + Q(X, 0, W) = Q(X, Y, W)", Sum(_Q(X, Y, V), _Q(X, Z, V)), _Q(X, Y, V)),
        ("f·Q(0, Y, W) = 0", Product(f, _Q(Z, Y, V)), Z),
        ("T(X, Y − Y) = 0", _T(X, Sum(Y, Neg(Y))), Z),
    ]


def _false(W):
    X, Y, V, f, om, u = W["X"], W["Y"], W["W"], W["f"], W["om"], W["u"]
    undef = Power(Z, Integer(-1))
    return [
        ("T(0, Y) = T(X, Y)", _T(Z, Y), _T(X, Y)),
        ("T(X, 0) = T(X, Y)", _T(X, Z), _T(X, Y)),
        ("Q(0, Y, W) = Q(X, Y, W)", _Q(Z, Y, V), _Q(X, Y, V)),
        ("Q(X, 0, W) = Q(X, Y, W)", _Q(X, Z, V), _Q(X, Y, V)),
        ("Q(X, Y, 0) = Q(X, Y, W)", _Q(X, Y, Z), _Q(X, Y, V)),
        ("T(X, Y) = 0", _T(X, Y), Z),
        ("Q(X, Y, W) = 0", _Q(X, Y, V), Z),
        ("T(X + 0, Y) = 0", _T(Sum(X, Z), Y), Z),
        ("T(0, 0^-1·Y) = 0 (undefined neighbour)", _T(Z, Product(undef, Y)), Z),
        ("Q(0, Y, 0^-1·W) = 0 (undefined neighbour)", _Q(Z, Y, Product(undef, V)), Z),
        ("T(0, u) = 0 (an E-section)", _T(Z, u), Z),
        ("T(0·om, Y) = 0 (ill-typed zero)", _T(Product(Z, om), Y), Z),
        ("Q(0·om, Y, W) = 0 (ill-typed zero)", _Q(Product(Z, om), Y, V), Z),
        ("Q(0, Y, W)^-1 = 0 (denominator)", Power(_Q(Z, Y, V), Integer(-1)), Z),
        ("Q(0, Y, W)^0 = 0 (power base, = 1)", Power(_Q(Z, Y, V), Integer(0)), Z),
        ("f^Q(0, Y, W) = 0 (exponent, = 1)", Power(f, _Q(Z, Y, V)), Z),
    ]


@pytest.mark.parametrize("names", sorted(NAMES))
def test_correct_propositions_close_with_no_engine_and_with_the_package_engine(names):
    W = _world(names)
    rows = _true(W)
    assert len(rows) >= 5
    for label, lhs, rhs in rows:
        assert j.prove(lhs, rhs, registry=W["reg"]).status == CLOSED, (names, label)
        assert j.prove(lhs, rhs, registry=W["reg"], engine=W["eng"]).status == CLOSED, (names, label)


@pytest.mark.parametrize("names", sorted(NAMES))
def test_wrong_twins_never_close(names):
    W = _world(names)
    rows = _false(W)
    assert len(rows) >= 10
    for label, lhs, rhs in rows:
        assert j.prove(lhs, rhs, registry=W["reg"]).status != CLOSED, (names, label)
        assert j.prove(lhs, rhs, registry=W["reg"], engine=W["eng"]).status != CLOSED, (names, label)
