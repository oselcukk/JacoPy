"""K-SAG F25-4 lane T5: typing regressions of the gate round F25G3.

Each ill-typed goal of a finding is refused (INVALID); the well-typed twin of
the same family closes.

* K4 S-1: a form coefficient over another base than a (non-flattened) valued
  form is a mismatch, never a Kind carrying the bundle-clash sentinel.
* K3 S-1: a typed zero ``0·x`` is a term of a sum exactly when a nonzero ``x``
  would be -- the bundle counts (``0·u + X`` is as ill-typed as ``u + X``).
* T2a S-1: the zero operator ``ι_0``, ``L_0`` (numeral direction) is the zero
  only where the operator along a nonzero direction is defined; ``simplify``
  folds it on exactly those arguments.
* K4X-G S-1: a bare musical map ``g♭``, ``π♯`` is an operator, not a form of
  its shift degree.
* K4X-G S-2: a musical map types its carrier (♭: a (0,2)-tensor or 2-form,
  ♯: a (2,0)-tensor or bivector).
* K4X-F S-1: a metric value, a non-metricity value, the torsion and the
  curvature type every operand against the bundle of their own structure.
* K4X-D2 K-1: the derivator / predator of a map off the algebroid's bundle is
  refused at construction (one check: the factories delegate to it).
* K4X-D K-1: a repeated-item zero drops its neighbours only when they are
  defined and typed (THE predicate ``symmetry_canon.zero_admitted``).
* Inverse definedness (Oğuzhan, 2026-10-29): the inverse of a zero the
  engine shows (structurally or by its normal form) makes the goal INVALID
  with the reason named, for every method; the inverse of a base of undecided
  zeroness is defined under the caller assumption "it is nonzero" (requires).
* K4 M-1 / K2 M-1 / K3 K-2 / T2b K-N4: inhomogeneous valued forms are typed
  on every path (pairing, evaluation, ι, coefficients, an inhomogeneous
  coefficient, a value beside its valued forms) and one judgment holds for a
  product and its distributed terms.
* K4X-C M-1: THE typing bundle identity — the tangent bundle in every
  dimension flavour is one bundle (declared dimensions must agree).
* K4X-C M-3: the musical rule reads its argument by THE slot judgment (a
  1-vector is a vector).
* K4 K-3: a partial evaluation of a symbolic-degree head names its degree
  equation. K4 K-1: an inhomogeneous tensor's evaluation is component-wise
  (no part without a signature, no exception).
* K3 M-4: ``(ι_X S)(Y…) = S(X, Y…)`` for a (0, r) tensor S (insertion into the
  first slot, as THE typing reads ι_X S); a mixed tensor stays inert.
* K3 K-4 / K2 K-1: ``π♯(0·w)`` of a typed zero form is the zero vector (it
  was untyped), ``π♯(0·X)`` stays a mismatch.
* K3 M-2 (Oğuzhan's decision of 2026-10-29, option A): values of different
  signatures over one base are elements of T(M) = ⊕ T^{q,r} (``X + a`` as
  ``T + S``), evaluated component by component; a slot of one signature
  does not take them; head linearity evaluates each term in its own slots.
* KS (F25-4 scan): a bare tilde interior ``ι̃_z`` exists only along a 1-form of
  M (the judgment of its application), a bare musical map only for its
  carrier.
"""

from __future__ import annotations

import pytest

from jacopy import prove
from jacopy.central.objects.kind import kind_of
from jacopy.core.expr import Integer, Neg, Product, Sum
from jacopy.core.registry import PropertyRegistry

CLOSED = "CLOSED"


def _zero(x):
    return Sum(x, Neg(x))


# --------------------------------------------------------------------- #
# K4 S-1: the bundle clash of a coefficient times a valued form         #
# --------------------------------------------------------------------- #


@pytest.fixture()
def valued():
    from jacopy.central.algebroid import algebroid
    from jacopy.central.objects import Bundle, forms
    from jacopy.central.tangent.tangent_expansion import tangent_engine

    reg = PropertyRegistry()
    E = algebroid("E", Bundle("E"), declare=("antisymmetric",))
    (u,) = E.sections("u")
    a, c, b = forms("a c b", degree=1)
    (mu,) = forms("mu", degree=1, bundle=E.bundle)
    kt = Sum(Product(a, u), Product(c, u))  # an E-valued 1-form over TM, not flattened
    return reg, tangent_engine(registry=reg), kt, mu, b, a, u


def test_a_coefficient_over_another_base_times_a_valued_form_is_a_mismatch(valued):
    reg, eng, kt, mu, b, a, u = valued
    bad = Product(mu, kt)
    assert kind_of(bad, reg).kind == "mismatch"
    assert kind_of(bad, reg).kind == kind_of(Product(mu, a, u), reg).kind  # one judgment, nested or flat
    assert prove(_zero(bad), Integer(0), engine=eng, registry=reg).status == "INVALID"
    assert prove(bad, bad, engine=eng, registry=reg).status == "INVALID"


def test_a_coefficient_over_the_same_base_times_a_valued_form_closes(valued):
    reg, eng, kt, mu, b, a, u = valued
    good = Product(b, kt)
    k = kind_of(good, reg)
    assert k.kind == "valued_form" and k.concrete_degree == 2
    assert prove(_zero(good), Integer(0), engine=eng, registry=reg).status == CLOSED


def test_a_kind_never_carries_the_bundle_clash():
    from jacopy.central.objects import kind as K

    with pytest.raises(TypeError):
        K.Kind("valued_form", 1, bundle=K._CLASH)


# --------------------------------------------------------------------- #
# K3 S-1: a typed zero of another bundle in a sum                       #
# --------------------------------------------------------------------- #


@pytest.fixture()
def two_bundles():
    from jacopy.central.algebroid import algebroid
    from jacopy.central.algebroid import algebroid_engine
    from jacopy.central.objects import Bundle, forms, functions, vector_fields

    reg = PropertyRegistry()
    E = algebroid("E", Bundle("E"), declare=("antisymmetric",))
    u, v = E.sections("u v")
    (f,) = functions("f", registry=reg)
    X, Y = vector_fields("X Y")
    a, c = forms("a c", degree=1)
    (b,) = forms("b", degree=2)
    (mu,) = forms("mu", degree=1, bundle=E.bundle)
    return reg, algebroid_engine(E, registry=reg), dict(u=u, v=v, f=f, X=X, Y=Y, a=a, b=b, c=c, mu=mu)


def _z(x):
    return Product(Integer(0), x)


def test_a_zero_of_another_bundle_is_no_term_of_a_sum(two_bundles):
    reg, eng, W = two_bundles
    u, f, X, a, mu = W["u"], W["f"], W["X"], W["a"], W["mu"]
    # (goal lhs, rhs, the same sum with the zero's operand itself: one judgment)
    for lhs, rhs, twin in ((Sum(_z(u), X), X, Sum(u, X)), (Sum(_z(X), u), u, Sum(X, u)),
                           (Sum(_z(mu), a), a, Sum(mu, a)), (Sum(_z(a), mu), mu, Sum(a, mu)),
                           (Sum(Product(f, _z(u)), X), X, Sum(Product(f, u), X)),
                           (Sum(_z(u), _z(X)), _z(X), Sum(u, X)), (Sum(_z(u), f, X), Sum(f, X), Sum(u, f, X)),
                           # an E-VALUED form (Ω^1(M; E)) has no degree-0 part C∞(M): beside a
                           # function it is undefined, with or without the zero (unlike the
                           # E-form mu, a section of Λ^•E*)
                           (Sum(_z(Product(a, u)), f), f, Sum(Product(a, u), f))):
        assert kind_of(twin, reg).kind == "mismatch", twin
        assert kind_of(lhs, reg).kind == "mismatch", lhs
        assert prove(lhs, rhs, engine=eng, registry=reg).status == "INVALID", lhs


def test_a_zero_of_the_same_space_still_drops_out(two_bundles):
    reg, eng, W = two_bundles
    u, v, f, X, a, b, mu = W["u"], W["v"], W["f"], W["X"], W["a"], W["b"], W["mu"]
    # same bundle (any degree); a function beside a zero of Λ^•E / Λ^•E* (mu is an E-FORM, a section
    # of E*, whose exterior algebra has C∞(M) in degree 0) as u + f, mu + f are typed
    for lhs, rhs in ((Sum(_z(v), u), u), (Sum(_z(W["Y"]), X), X), (Sum(_z(a), b), b), (Sum(_z(u), f), f),
                     (Sum(_z(mu), f), f), (Sum(_z(X), f), f)):
        assert kind_of(lhs, reg).known, lhs
        assert prove(lhs, rhs, engine=eng, registry=reg).status == CLOSED, lhs


# --------------------------------------------------------------------- #
# T2a S-1: the numeral-zero operator off its domain                     #
# --------------------------------------------------------------------- #


@pytest.fixture()
def zero_ops():
    from jacopy.algebra.derivation import Act
    from jacopy.central.algebroid import algebroid, algebroid_engine
    from jacopy.central.objects import forms, functions, p_vectors, vector_fields
    from jacopy.central.objects.interior import Interior
    from jacopy.central.objects.multivector_interior import MultivectorInterior
    from jacopy.central.tangent.exterior import CARTAN_TM
    from jacopy.central.tangent.tangent_expansion import tangent_engine
    from jacopy.core.wedge import Wedge

    reg = PropertyRegistry()
    X, Y = vector_fields("X Y")
    (P,) = p_vectors("P", degree=2)
    (a,) = forms("a", degree=1)
    (w,) = forms("w", degree=2)
    (f,) = functions("f", registry=reg)
    E = algebroid("E", declare=("lie",))
    (u,) = E.sections("u")
    i0 = Interior(Integer(0))
    L0 = CARTAN_TM.lie(Integer(0))
    iP0 = MultivectorInterior(Integer(0), multivector_degree=2)
    bad = (Act(i0, X), Act(i0, u), Act(i0, P), Act(i0, Wedge(X, Y)), Act(L0, u), Act(iP0, X))
    good = (Act(i0, a), Act(i0, f), Act(L0, a), Act(L0, X), Act(iP0, w))
    engines = (tangent_engine(registry=reg), algebroid_engine(E, registry=reg))
    return reg, engines, bad, good, Act, Interior, Y, X


def test_the_zero_operator_off_its_domain_is_ill_typed(zero_ops):
    reg, engines, bad, good, Act, Interior, Y, X = zero_ops
    for e in bad:
        assert kind_of(e, reg).kind == "mismatch", e
        for eng in engines:
            for method in ("expand", "search"):
                assert prove(e, Integer(0), engine=eng, registry=reg, method=method).status == "INVALID", e
    # one judgment: the same zero operator written ι_{0·Y}
    assert kind_of(Act(Interior(Product(Integer(0), Y)), X), reg).kind == kind_of(bad[0], reg).kind


def test_the_zero_operator_on_its_domain_closes(zero_ops):
    reg, engines, bad, good, *_ = zero_ops
    for e in good:
        # THE single zero rule (K-SAG F25-5 Z): the zero OF the computed type —
        # ι_0 a is the zero function, L_0 X the zero vector, never a kind-less zero
        k = kind_of(e, reg)
        assert k.kind == "zero" or (k.known and k.zero), e
        assert prove(e, Integer(0), engine=engines[0], registry=reg).status == CLOSED, e


def test_simplify_folds_the_zero_operator_on_its_domain_only(zero_ops):
    from jacopy.algorithms.simplify import simplify

    reg, engines, bad, good, *_ = zero_ops
    for e in bad:
        assert simplify(e, reg) != Integer(0), e
    for e in good:
        assert simplify(e, reg) == Integer(0), e


# --------------------------------------------------------------------- #
# K4X-G S-1 / S-2: the musical maps                                     #
# --------------------------------------------------------------------- #


@pytest.fixture()
def musical():
    from jacopy.central.objects import forms, functions, metric, vector_fields
    from jacopy.central.objects.multivector import PVector
    from jacopy.central.objects.musical import Flat, Sharp
    from jacopy.core.wedge import Wedge

    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    (X,) = vector_fields("X")
    (a,) = forms("a", degree=1)
    (w,) = forms("w", degree=2)
    g = metric("g")
    PI = PVector("pi", degree=2)
    P1 = PVector("P1", degree=1)
    return reg, dict(f=f, X=X, a=a, w=w, g=g, PI=PI, P1=P1, Flat=Flat, Sharp=Sharp, Wedge=Wedge)


def test_a_bare_musical_map_is_an_operator(musical):
    reg, W = musical
    Flat, Sharp, Wedge, a = W["Flat"], W["Sharp"], W["Wedge"], W["a"]
    for op in (Flat(W["w"]), Flat(W["g"]), Sharp(W["PI"])):
        assert kind_of(op, reg).kind == "operator", op
        assert prove(Wedge(op, op), Integer(0), registry=reg).status == "INVALID", op
        assert prove(Sum(op, a), Sum(a, op), registry=reg).status == "INVALID", op


def test_a_musical_map_with_a_wrong_carrier_is_ill_typed(musical):
    from jacopy.algebra.derivation import Act

    reg, W = musical
    Flat, Sharp, f, X, a, P1 = W["Flat"], W["Sharp"], W["f"], W["X"], W["a"], W["P1"]
    for e in (Act(Flat(f), X), Act(Flat(a), X), Act(Sharp(f), a), Act(Sharp(P1), a), Act(Sharp(W["w"]), a)):
        assert kind_of(e, reg).kind == "mismatch", e
        assert prove(_zero(e), Integer(0), registry=reg).status == "INVALID", e


def test_a_musical_map_with_its_carrier_closes(musical):
    from jacopy.algebra.derivation import Act

    reg, W = musical
    Flat, Sharp, X, a = W["Flat"], W["Sharp"], W["X"], W["a"]
    for e, kind in ((Act(Flat(W["g"]), X), "form"), (Act(Flat(W["w"]), X), "form"), (Act(Sharp(W["PI"]), a), "vector")):
        assert kind_of(e, reg).kind == kind, e
        assert prove(_zero(e), Integer(0), registry=reg).status == CLOSED, e


# --------------------------------------------------------------------- #
# K4X-F S-1: metric-affine values over their structure's bundle         #
# --------------------------------------------------------------------- #


@pytest.fixture()
def metric_affine():
    from jacopy.central.algebroid import algebroid
    from jacopy.central.objects import Bundle, vector_fields
    from jacopy.central.objects.connection import connection
    from jacopy.packages.metric_affine.e_connection import e_connection
    from jacopy.packages.metric_affine.metric import NonMetricity, metric
    from jacopy.packages.metric_affine.metric_affine_expansion import metric_affine_engine
    from jacopy.packages.metric_affine.torsion_curvature import curvature, torsion

    reg = PropertyRegistry()
    E = algebroid("E", Bundle("E"), declare=("local",))
    u, v, w = E.sections("u v w")
    X, Y, Z = vector_fields("X Y Z")
    g = metric("g")
    nab, nE = connection(), e_connection(E)
    return reg, metric_affine_engine(registry=reg), dict(
        E=E, u=u, v=v, w=w, X=X, Y=Y, Z=Z, g=g, nab=nab, nE=nE, NonMetricity=NonMetricity,
        curvature=curvature, torsion=torsion)


def test_a_metric_affine_value_off_its_bundle_is_ill_typed(metric_affine):
    reg, eng, W = metric_affine
    u, v, w, X, Y, Z, g = W["u"], W["v"], W["w"], W["X"], W["Y"], W["Z"], W["g"]
    curv, tors, Q = W["curvature"], W["torsion"], W["NonMetricity"]
    bad = (g(u, v), curv(W["nE"], X, Y, u), curv(W["nE"], u, X, v), curv(W["nab"], u, v, X), tors(W["nE"], X, Y),
           tors(W["nab"], u, v), Q("nabla", "g", u, v, w), Q("nabla", "g", X, Y, Z, bundle=W["E"].bundle))
    for e in bad:
        assert kind_of(e, reg).kind == "mismatch", e
        assert prove(_zero(e), Integer(0), engine=eng, registry=reg).status == "INVALID", e
    assert prove(g(u, v), g(v, u), engine=eng, registry=reg).status == "INVALID"


def test_a_metric_affine_value_on_its_bundle_closes(metric_affine):
    reg, eng, W = metric_affine
    u, v, w, X, Y, Z, g = W["u"], W["v"], W["w"], W["X"], W["Y"], W["Z"], W["g"]
    curv, tors, Q = W["curvature"], W["torsion"], W["NonMetricity"]
    good = (g(X, Y), curv(W["nE"], u, v, w), curv(W["nab"], X, Y, Z), tors(W["nE"], u, v), tors(W["nab"], X, Y),
            Q("nabla", "g", X, Y, Z))
    for e in good:
        assert kind_of(e, reg).known, e
        assert prove(_zero(e), Integer(0), engine=eng, registry=reg).status == CLOSED, e
    assert prove(g(X, Y), g(Y, X), engine=eng, registry=reg).status == CLOSED
    # Q of E-sections over E is typed (its x - x = 0 stays open: the package's definition rule rebuilds
    # it with u(g(v, w)), u acting with no anchor -- a rule finding of the metric-affine package)
    assert kind_of(Q("nabla", "g", u, v, w, bundle=W["E"].bundle), reg).kind == "function"


def test_hodge_reads_a_declared_degree_from_the_registry():
    from jacopy.central.objects import Bundle, Metric
    from jacopy.central.objects.metric import hodge
    from jacopy.core.expr import Symbol
    from jacopy.core.properties import Graded

    reg = PropertyRegistry()
    s = Symbol("s")
    reg.declare(s, Graded(3))
    g = Metric("g", bundle=Bundle("TM2", dim=2))
    with pytest.raises(ValueError):
        hodge(s, g, registry=reg)  # a 3-form has no Hodge dual in dimension 2
    hodge(Symbol("t"), g)  # an undeclared degree: the range check is skipped


# --------------------------------------------------------------------- #
# K4X-D2 K-1: the derivator / predator map is the carrier's             #
# --------------------------------------------------------------------- #


def test_a_derivator_or_predator_of_a_foreign_map_is_refused():
    from jacopy.central.algebroid import algebroid
    from jacopy.central.algebroid.operators import Derivator, Predator, derivator, predator, section_map
    from jacopy.central.objects import Bundle, vector_fields
    from jacopy.central.objects.bundle import TM

    E = algebroid("E", Bundle("E"), declare=("antisymmetric",))
    F = Bundle("F")
    p, q = vector_fields("p q", bundle=F)
    for build in (lambda: Derivator(E, section_map("Φ", F, F), p, q), lambda: derivator(E, section_map("Φ", F, F), p, q),
                  lambda: Derivator(E, section_map("Φ", E.bundle, F), p, q),
                  lambda: Predator(E, section_map("Ψ", F, TM), p, q), lambda: predator(E, section_map("Ψ", F, TM), p, q),
                  lambda: Predator(E, section_map("Ψ", E.bundle, F), p, q)):
        with pytest.raises(ValueError):
            build()


def test_a_derivator_and_predator_of_the_carriers_map_close():
    from jacopy.central.algebroid import algebroid, algebroid_engine
    from jacopy.central.algebroid.operators import Derivator, Predator, section_map
    from jacopy.central.objects import Bundle
    from jacopy.central.objects.bundle import TM

    reg = PropertyRegistry()
    E = algebroid("E", Bundle("E"), declare=("antisymmetric",))
    u, v = E.sections("u v")
    eng = algebroid_engine(E, registry=reg)
    D = Derivator(E, section_map("Φ", E.bundle, E.bundle), u, v)
    P = Predator(E, section_map("Ψ", E.bundle, TM), u, v)
    assert kind_of(D, reg).kind == "vector" and kind_of(P, reg).kind == "vector"
    for e in (D, P):
        assert prove(_zero(e), Integer(0), engine=eng, registry=reg).status == CLOSED, e


# --------------------------------------------------------------------- #
# K4X-D K-1: a repeated-item zero keeps an undefined neighbour          #
# --------------------------------------------------------------------- #


@pytest.fixture()
def repeated():
    from jacopy.central.objects import forms, vector_fields
    from jacopy.core.expr import Power

    reg = PropertyRegistry()
    a, b = forms("a b", degree=1)
    (th,) = forms("th", degree=3)
    X, Y = vector_fields("X Y")
    return reg, Power(Integer(0), Integer(-1)), a, b, th, X, Y


def test_a_repeated_item_zero_keeps_an_undefined_neighbour(repeated):
    from jacopy.algorithms.simplify import simplify
    from jacopy.algorithms.symmetry_canon import zero_admitted
    from jacopy.core.multi_eval import MultiEval
    from jacopy.core.wedge import Wedge

    reg, U, a, b, th, X, Y = repeated
    for e in (Wedge(U, a, a), MultiEval(th, X, X, Product(U, Y))):
        assert simplify(e, reg) != Integer(0), e
    assert not zero_admitted((X, X, Product(U, Y)), reg)


def test_a_repeated_item_zero_of_defined_neighbours_still_drops(repeated):
    from jacopy.algorithms.simplify import simplify
    from jacopy.algorithms.symmetry_canon import zero_admitted
    from jacopy.core.multi_eval import MultiEval
    from jacopy.core.wedge import Wedge

    reg, U, a, b, th, X, Y = repeated
    for e in (Wedge(b, a, a), MultiEval(th, X, X, Y), Product(b, a, a), Wedge(a, a)):
        assert simplify(e, reg) == Integer(0), e
        assert prove(e, Integer(0), registry=reg).status == CLOSED, e
    assert zero_admitted((X, X, Y), reg)


# --------------------------------------------------------------------- #
# Inverse definedness                                                   #
# --------------------------------------------------------------------- #


@pytest.fixture()
def inverses():
    from jacopy.algebra.derivation import Act
    from jacopy.central.objects import forms, functions, vector_fields
    from jacopy.central.objects.interior import Interior
    from jacopy.central.tangent.exterior import CARTAN_TM
    from jacopy.central.tangent.tangent_expansion import tangent_engine

    reg = PropertyRegistry()
    f, g = functions("f g", registry=reg)
    (w,) = forms("w", degree=2)
    (X,) = vector_fields("X")
    structural = Act(Interior(X), Act(Interior(X), w))  # ι_X ι_X w
    by_engine = Sum(Act(CARTAN_TM.lie(X), f), Neg(Act(X, f)))  # L_X f − X(f): zero only by the Cartan rule
    return reg, tangent_engine(registry=reg), f, g, structural, by_engine


def _goals(P):
    from jacopy.core.expr import Power

    return ((_zero(P), Integer(0)), (P, P), (Power(Integer(1), P), Integer(1)))


def test_the_inverse_of_a_zero_is_invalid_for_every_method(inverses):
    from jacopy.algorithms.simplify import simplify
    from jacopy.core.expr import Power

    reg, eng, f, g, structural, by_engine = inverses
    for base in (Integer(0), Product(Integer(0), f), structural, by_engine):
        P = Power(base, Integer(-1))
        for lhs, rhs in _goals(P):
            for method in ("expand", "search"):
                res = prove(lhs, rhs, engine=eng, registry=reg, method=method)
                assert res.status == "INVALID", (base, lhs, method)
                assert "which is zero" in res.reason and "undefined" in res.reason
    # the structural zero is THE definedness reading: simplify does not cancel over it either
    P = Power(structural, Integer(-1))
    assert simplify(_zero(P), reg) != Integer(0)


def test_the_inverse_of_an_undecided_base_is_assumed_nonzero(inverses):
    from jacopy.core.expr import Power

    reg, eng, f, g, structural, by_engine = inverses
    for base in (f, Sum(f, g)):
        P = Power(base, Integer(-1))
        for lhs, rhs in _goals(P):
            for method in ("expand", "search"):
                res = prove(lhs, rhs, engine=eng, registry=reg, method=method)
                # a plain base closes under the assumption; the compound f + g closes only if it holds: a RESIDUAL
                # naming it (K-SAG F26-MEK item 5d)
                if base is f:
                    assert res.status == CLOSED, (base, lhs, method)
                else:
                    assert res.status == "RESIDUAL" and res.closes_if, (base, lhs, method, res.status)
                assert any("is nonzero (invertible)" in str(r) and base._repr_inner() in str(r)
                           for r in res.requires), res.requires
    # a nonzero numeral base needs no assumption
    res = prove(_zero(Power(Integer(2), Integer(-1))), Integer(0), engine=eng, registry=reg)
    assert res.status == CLOSED and not any("nonzero" in str(r) for r in res.requires)


def test_a_false_identity_over_an_inverse_stays_open(inverses):
    from jacopy.core.expr import Power

    reg, eng, f, g, structural, by_engine = inverses
    P = Power(f, Integer(-1))
    assert prove(Product(f, P), Integer(0), engine=eng, registry=reg).status != CLOSED
    assert prove(P, f, engine=eng, registry=reg).status != CLOSED


# --------------------------------------------------------------------- #
# Inhomogeneous valued forms                                            #
# --------------------------------------------------------------------- #


@pytest.fixture()
def inhomogeneous():
    from jacopy.central.algebroid import algebroid
    from jacopy.central.objects import Bundle, forms, functions, p_vectors, vector_fields
    from jacopy.central.tangent.tangent_expansion import tangent_engine

    reg = PropertyRegistry()
    E = algebroid("E", Bundle("E"), declare=("antisymmetric",))
    (u,) = E.sections("u")
    (f,) = functions("f", registry=reg)
    X, Y = vector_fields("X Y")
    a, c = forms("a c", degree=1)
    (b,) = forms("b", degree=2)
    (P,) = p_vectors("P", degree=2)
    return reg, tangent_engine(registry=reg), dict(u=u, f=f, X=X, Y=Y, a=a, b=b, c=c, P=P)


def test_an_inhomogeneous_valued_form_is_typed_on_every_path(inhomogeneous):
    from jacopy.algebra.derivation import Act
    from jacopy.central.objects.interior import Interior
    from jacopy.core.multi_eval import MultiEval
    from jacopy.core.pairing import Pairing

    reg, eng, W = inhomogeneous
    u, f, X, a, b, c = W["u"], W["f"], W["X"], W["a"], W["b"], W["c"]
    K = Sum(Product(a, u), Product(b, u))
    for e in (Pairing(K, X), MultiEval(K, X), Product(c, K), Act(Interior(X), K), Product(Sum(a, b), X),
              Product(Sum(f, a), X), Sum(Product(a, X), X)):
        k = kind_of(e, reg)
        assert k.kind == "valued_form", e
        assert prove(_zero(e), Integer(0), engine=eng, registry=reg).status == CLOSED, e


def test_one_judgment_for_a_product_and_its_terms(inhomogeneous):
    reg, eng, W = inhomogeneous
    u, f, X, P, a, b, c = W["u"], W["f"], W["X"], W["P"], W["a"], W["b"], W["c"]
    for lhs, rhs in ((Sum(Product(a, X), Product(b, X)), Product(Sum(a, b), X)),
                     (Product(Sum(f, a), X), Sum(Product(f, X), Product(a, X))),
                     (Sum(Product(a, X), X), Sum(X, Product(a, X)))):
        for method in ("expand", "search"):
            assert prove(lhs, rhs, engine=eng, registry=reg, method=method).status == CLOSED, (lhs, method)
    # false twins stay open
    assert prove(Sum(Product(a, X), Product(b, X)), Product(Sum(a, c), X), engine=eng, registry=reg).status \
        != CLOSED
    # a value of ANOTHER fibre is no degree-0 part: a·X + u is ill-typed
    assert kind_of(Sum(Product(a, X), u), reg).kind == "mismatch"
    # (X + P)·b distributes to X·b + P·b, and X·b (X∘(b·)) is no value: both are mismatches
    assert kind_of(Product(X, b), reg).kind == "mismatch"
    assert kind_of(Product(Sum(X, P), b), reg).kind == "mismatch"
    assert kind_of(Product(b, Sum(X, P)), reg).kind == "valued_form"


# --------------------------------------------------------------------- #
# K4X-C M-1 / M-3                                                       #
# --------------------------------------------------------------------- #


def test_the_tangent_bundle_of_a_declared_dimension_is_the_tangent_bundle():
    import jacopy
    from jacopy.algebra.derivation import Act
    from jacopy.central.tangent.exterior import CARTAN_TM, d
    from jacopy.central.tangent.tangent_expansion import tangent_engine
    from jacopy.core.pairing import Pairing

    M3 = jacopy.tangent_bundle(dim=3)
    reg = PropertyRegistry()
    (f,) = jacopy.functions("f", registry=reg)
    X, Y = jacopy.vector_fields("X Y", bundle=M3)
    (a,) = jacopy.forms("a", degree=1, bundle=M3)
    eng = tangent_engine(registry=reg)
    assert kind_of(Pairing(d(f), X), reg).kind == "function"
    assert kind_of(Sum(d(f), a), reg).bundle == M3 == kind_of(Sum(a, d(f)), reg).bundle
    assert CARTAN_TM.is_section(X)
    for lhs, rhs in ((Act(CARTAN_TM.lie(X), f), Act(X, f)), (Sum(d(f), a), Sum(a, d(f)))):
        assert prove(lhs, rhs, engine=eng, registry=reg).status == CLOSED, lhs
    # two DECLARED dimensions are two bundles
    (b,) = jacopy.forms("b", degree=1, bundle=jacopy.tangent_bundle(dim=4))
    assert kind_of(Sum(a, b), reg).kind == "mismatch"
    assert prove(Sum(a, b), Sum(b, a), engine=eng, registry=reg).status == "INVALID"


def test_the_flat_of_a_one_vector_unfolds():
    import jacopy
    from jacopy.algebra.derivation import Act
    from jacopy.core.multi_eval import MultiEval
    from jacopy.core.pairing import Pairing

    reg = PropertyRegistry()
    g = jacopy.metric("g")
    (P1,) = jacopy.p_vectors("P", degree=1)
    (P2,) = jacopy.p_vectors("Q", degree=2)
    (Y,) = jacopy.vector_fields("Y")
    from jacopy.central.tangent.tangent_expansion import tangent_engine

    eng = tangent_engine(registry=reg)
    assert prove(Pairing(Act(g.flat(), P1), Y), MultiEval(g, P1, Y), engine=eng, registry=reg).status == CLOSED
    assert prove(Pairing(Act(g.flat(), P1), Y), MultiEval(g, Y, Y), engine=eng, registry=reg).status != CLOSED
    assert kind_of(Act(g.flat(), P2), reg).kind == "mismatch"


# --------------------------------------------------------------------- #
# K4 K-3 / K-1                                                          #
# --------------------------------------------------------------------- #


def test_a_partial_evaluation_names_its_degree_equation():
    from jacopy.central.objects import forms, vector_fields
    from jacopy.central.objects.partial_eval import PartialEval
    from jacopy.core.symbolic_degree import Degree

    reg = PropertyRegistry()
    (h,) = forms("h", degree=Degree.var("k"))
    (Y,) = vector_fields("Y")
    e = PartialEval(h, 2, {0: Y})
    res = prove(_zero(e), Integer(0), registry=reg)
    assert res.status == "INVALID" and "k = 2" in res.reason


def test_an_inhomogeneous_tensor_evaluates_component_by_component():
    from jacopy.algebra.derivation import Act
    from jacopy.algorithms.simplify import simplify
    from jacopy.central.objects import tensors, vector_fields
    from jacopy.central.objects.interior import Interior
    from jacopy.core.multi_eval import MultiEval

    reg = PropertyRegistry()
    (T,) = tensors("T", upper=1, lower=1)
    (S,) = tensors("S", upper=0, lower=2)
    (S2,) = tensors("S2", upper=0, lower=2)
    X, Y = vector_fields("X Y")
    ev = MultiEval(Sum(T, S), Y)
    assert kind_of(ev, reg).parts == frozenset({(1, 0), (0, 1)})
    B = Act(Interior(X), Sum(ev, S2))
    assert kind_of(B, reg).kind == "mismatch"  # ι_X of the vector component: no covariant slot
    simplify(_zero(B), reg)  # no exception
    assert prove(_zero(B), Integer(0), registry=reg).status == "INVALID"
    assert kind_of(MultiEval(Sum(S, S2), X), reg).kind == "form"  # one signature: a 1-form


# --------------------------------------------------------------------- #
# K3 M-4: the interior product of a covariant tensor, evaluated         #
# --------------------------------------------------------------------- #


def test_the_interior_of_a_covariant_tensor_evaluates():
    from jacopy.algebra.derivation import Act
    from jacopy.central.objects import tensors, vector_fields
    from jacopy.central.objects.interior import Interior
    from jacopy.central.tangent.tangent_expansion import tangent_engine
    from jacopy.core.multi_eval import MultiEval
    from jacopy.core.pairing import Pairing

    reg = PropertyRegistry()
    eng = tangent_engine(registry=reg)
    (S,) = tensors("S", upper=0, lower=2)
    (S3,) = tensors("S3", upper=0, lower=3)
    (T,) = tensors("T", upper=1, lower=2)
    X, Y, Z = vector_fields("X Y Z")
    iX = Interior(X)
    for lhs, rhs, wrong in ((MultiEval(Act(iX, S), Y), MultiEval(S, X, Y), MultiEval(S, Y, X)),
                            (Pairing(Act(iX, S), Y), MultiEval(S, X, Y), MultiEval(S, Y, X)),
                            (MultiEval(Act(iX, S3), Y, Z), MultiEval(S3, X, Y, Z), MultiEval(S3, Y, X, Z))):
        for method in ("expand", "search"):
            assert prove(lhs, rhs, engine=eng, registry=reg, method=method).status == CLOSED, (lhs, method)
        assert prove(lhs, wrong, engine=eng, registry=reg).status != CLOSED, lhs
    # a mixed (1, 2) tensor: its slot order is its own convention, nothing is unfolded
    assert prove(MultiEval(Act(iX, T), Y), MultiEval(T, X, Y), engine=eng, registry=reg).status != CLOSED


def test_the_sharp_of_a_typed_zero_form_is_the_zero_vector():
    from jacopy.central.objects import forms, p_vectors, vector_fields
    from jacopy.packages.poisson.core import SharpVF

    reg = PropertyRegistry()
    (P,) = p_vectors("P", degree=2)
    (w,) = forms("w", degree=2)
    (a,) = forms("a", degree=1)
    (X,) = vector_fields("X")
    for alpha in (Product(Integer(0), a), Integer(0)):
        k = kind_of(SharpVF(P, alpha), reg)
        assert k.kind == "vector" and k.zero, alpha
    # THE single zero rule (K-SAG F25-5 Z, F25G4 K1 S-1 / G4-8): the typed zero
    # 0·w of a 2-form has w's type, so π♯(0·w) is as ill-typed as π♯(w) (this
    # test used to pin the zero vector for it: the defect)
    for alpha in (w, Product(Integer(0), w), Product(Integer(0), X)):
        assert kind_of(SharpVF(P, alpha), reg).kind == "mismatch", alpha


# --------------------------------------------------------------------- #
# K3 M-2: T(M)                                                          #
# --------------------------------------------------------------------- #


@pytest.fixture()
def tm():
    from jacopy.central.algebroid import algebroid
    from jacopy.central.objects import Bundle, forms, functions, metric, tensors, vector_fields
    from jacopy.central.tangent.tangent_expansion import tangent_engine

    reg = PropertyRegistry()
    E = algebroid("E", Bundle("E"), declare=("antisymmetric",))
    (u,) = E.sections("u")
    (f,) = functions("f", registry=reg)
    X, Y = vector_fields("X Y")
    a, c = forms("a c", degree=1)
    (b,) = forms("b", degree=2)
    (T,) = tensors("T", upper=1, lower=1)
    (S,) = tensors("S", upper=0, lower=2)
    return reg, tangent_engine(registry=reg), dict(u=u, f=f, X=X, Y=Y, a=a, b=b, c=c, T=T, S=S, g=metric("g"))


def test_tm_bilinearity_closes(tm):
    from jacopy.algebra.derivation import Act
    from jacopy.central.objects.interior import Interior
    from jacopy.core.multi_eval import MultiEval

    reg, eng, W = tm
    T, S, X, a, g = W["T"], W["S"], W["X"], W["a"], W["g"]
    iX = Interior(X)
    for lhs, rhs in ((MultiEval(Sum(T, S), X), Sum(MultiEval(T, X), MultiEval(S, X))),
                     (Act(iX, Sum(T, S)), Sum(Act(iX, T), Act(iX, S))),
                     (Sum(MultiEval(T, X), MultiEval(S, X)), Sum(MultiEval(S, X), MultiEval(T, X))),
                     (Sum(X, a), Sum(a, X)), (Sum(X, g), Sum(g, X)), (_zero(Sum(a, T)), Integer(0))):
        for method in ("expand", "search"):
            assert prove(lhs, rhs, engine=eng, registry=reg, method=method).status == CLOSED, (lhs, method)
    # wrong twins: another term, a swapped evaluation
    assert prove(MultiEval(Sum(T, S), X), Sum(MultiEval(T, X), MultiEval(S, W["Y"])), engine=eng,
                 registry=reg).status != CLOSED
    assert prove(Sum(X, a), Sum(X, W["c"]), engine=eng, registry=reg).status != CLOSED


def test_a_one_signature_slot_refuses_a_tm_sum(tm):
    from jacopy.algebra.derivation import Act
    from jacopy.central.objects.interior import Interior
    from jacopy.core.multi_eval import MultiEval
    from jacopy.core.pairing import Pairing

    reg, eng, W = tm
    X, Y, a, b, f, u, T = W["X"], W["Y"], W["a"], W["b"], W["f"], W["u"], W["T"]
    for e in (Act(Interior(Sum(X, a)), b), Pairing(Sum(X, a), Y), Act(Sum(X, a), f), Sum(u, X),
              MultiEval(Sum(T, a), X, X)):  # a 1-form on two vectors: its component has no second slot
        assert kind_of(e, reg).kind == "mismatch", e
        assert prove(_zero(e), Integer(0), engine=eng, registry=reg).status == "INVALID", e


def test_head_linearity_evaluates_each_term_in_its_own_slots(tm):
    from jacopy.central.calculus.bracket_calculus import HeadSumDefinition
    from jacopy.core.multi_eval import MultiEval

    reg, eng, W = tm
    T, S, X, a = W["T"], W["S"], W["X"], W["a"]
    rule = HeadSumDefinition(reg)
    e = MultiEval(Sum(T, S), X)
    assert rule.matches(e)
    assert rule.rewrite(e) == Sum(MultiEval(T, X), MultiEval(S, X))
    # a term evaluated in slots of the wrong signature does not match (a 1-form on two vectors)
    assert not rule.matches(MultiEval(Sum(T, a), X, X))


# --------------------------------------------------------------------- #
# KS: bare parametric operators judge their parameter                   #
# --------------------------------------------------------------------- #


def test_a_bare_tilde_interior_or_musical_map_judges_its_parameter():
    from jacopy.algebra.derivation import Act
    from jacopy.central.algebroid import algebroid
    from jacopy.central.objects import Bundle, forms, functions, metric, p_vectors, vector_fields
    from jacopy.central.objects.musical import Flat, Sharp
    from jacopy.central.objects.tilde_interior import TildeInterior

    reg = PropertyRegistry()
    (X,) = vector_fields("X")
    (P,) = p_vectors("P", degree=2)
    (f,) = functions("f", registry=reg)
    (a,) = forms("a", degree=1)
    E = algebroid("E", Bundle("E"), declare=("antisymmetric",))
    (mu,) = forms("mu", degree=1, bundle=E.bundle)
    TI = TildeInterior
    for z in (TI(X), TI(P), TI(f), Sum(TI(X), TI(a)), TI(mu), Flat(f), Sharp(a)):
        assert kind_of(z, reg).kind == "mismatch", z
        assert prove(_zero(z), Integer(0), registry=reg).status == "INVALID", z
    assert kind_of(Act(TI(mu), P), reg).kind == "mismatch"  # one judgment with its application
    for z in (TI(a), Flat(metric("g")), Sharp(P)):
        assert kind_of(z, reg).kind == "operator", z
        assert prove(_zero(z), Integer(0), registry=reg).status == CLOSED, z
    assert kind_of(Act(TI(a), P), reg).kind in ("vector", "multivector")  # a 1-vector


def test_the_tilde_interior_wedge_shift_needs_a_one_form():
    from jacopy.central.objects import forms, vector_fields
    from jacopy.central.objects import kind as K
    from jacopy.central.objects.tilde_interior import TildeInterior
    from jacopy.core.symbolic_degree import Degree

    reg = PropertyRegistry()
    (X,) = vector_fields("X")
    (a,) = forms("a", degree=1)
    assert K._certified_wedge_shift(TildeInterior(a), reg) == Degree.const(-1)
    assert K._certified_wedge_shift(TildeInterior(X), reg) is None


def test_an_undefined_carrier_makes_the_node_ill_typed():
    # KS under S9: the carrier 0^(−1) is no object (inverse definedness), so neither is a map built on it
    from jacopy.central.objects import functions, vector_fields
    from jacopy.central.objects.musical import Flat, Sharp
    from jacopy.central.objects.partial_eval import PartialEval
    from jacopy.core.expr import Power

    reg = PropertyRegistry()
    (X,) = vector_fields("X")
    (f,) = functions("f", registry=reg)
    U = Power(Integer(0), Integer(-1))
    for e in (PartialEval(U, 2, {0: X}), Flat(U), Sharp(U), U):
        assert kind_of(e, reg).kind == "mismatch", e
        assert prove(_zero(e), Integer(0), registry=reg).status == "INVALID", e
    # the inverse of a function of undecided zeroness is NOT made a mismatch
    assert kind_of(Power(f, Integer(-1)), reg).kind != "mismatch"


def test_library_operators_on_a_tm_sum_are_componentwise_or_ill_typed(tm):
    from jacopy.algebra.derivation import Act
    from jacopy.central.objects.partial_eval import PartialEval
    from jacopy.central.tangent.exterior import CARTAN_TM, d

    reg, eng, W = tm
    X, Y, a = W["X"], W["Y"], W["a"]
    s = Sum(X, a)
    assert kind_of(Act(CARTAN_TM.lie(Y), s), reg).parts == frozenset({(1, 0), (0, 1)})  # L_Y is type-preserving
    for e in (d(s), PartialEval(s, 2, {0: Y})):  # d of a vector part, no single arity: undefined
        assert kind_of(e, reg).kind == "mismatch", e


def test_the_zero_tilde_interior_off_its_domain_is_ill_typed():
    # KS-NEW-3: the S3 root's copy in ι̃ — the zero shortcut stood before the domain check
    from jacopy.algebra.derivation import Act
    from jacopy.central.algebroid import algebroid
    from jacopy.central.objects import Bundle, forms, functions, p_vectors, vector_fields
    from jacopy.central.objects.tilde_interior import TildeInterior

    reg = PropertyRegistry()
    (X,) = vector_fields("X")
    (P,) = p_vectors("P", degree=2)
    (om,) = forms("om", degree=2)
    (f,) = functions("f", registry=reg)
    E = algebroid("E", Bundle("E"), declare=("antisymmetric",))
    (u,) = E.sections("u")
    (mu,) = forms("mu", degree=1, bundle=E.bundle)
    t0 = TildeInterior(Integer(0))
    for arg in (om, u, mu):
        assert kind_of(Act(t0, arg), reg).kind == "mismatch", arg
        assert prove(Act(t0, arg), Integer(0), registry=reg).status == "INVALID", arg
    from jacopy.packages.poisson.core import poisson_structure
    from jacopy.packages.poisson.tilde import tilde_engine

    eng = tilde_engine(poisson_structure("pi"), registry=reg)
    for arg in (X, P, f):
        assert kind_of(Act(t0, arg), reg).kind == "zero", arg
    for arg in (X, f):
        assert prove(Act(t0, arg), Integer(0), engine=eng, registry=reg).status == CLOSED, arg


def test_the_research_sections_use_the_typing_bundle_identity():
    import jacopy
    from jacopy.research import sections

    assert sections._same_bundle(jacopy.tangent_bundle(dim=3), jacopy.tangent_bundle())
    assert not sections._same_bundle(jacopy.tangent_bundle(dim=3), jacopy.tangent_bundle(dim=4))


def test_a_connection_differentiates_values_of_its_own_bundle_only():
    # KS-NEW-5: the covariant derivative asked its direction only
    from jacopy.algebra.derivation import Act
    from jacopy.central.algebroid import algebroid
    from jacopy.central.objects import Bundle, forms, vector_fields
    from jacopy.central.objects.connection import connection
    from jacopy.packages.metric_affine.e_connection import e_connection
    from jacopy.packages.metric_affine.metric_affine_expansion import metric_affine_engine

    reg = PropertyRegistry()
    E = algebroid("E", Bundle("E"), declare=("local",))
    u, v = E.sections("u v")
    X, Y = vector_fields("X Y")
    (q,) = vector_fields("q", bundle=Bundle("F"))
    (mu,) = forms("mu", degree=1, bundle=E.bundle)
    nab, nE = connection(), e_connection(E)
    eng = metric_affine_engine(registry=reg)
    for e in (Act(nab.op(X), q), Act(nab.op(X), u), Act(nab.op(X), mu)):
        assert kind_of(e, reg).kind == "mismatch", e
        assert prove(_zero(e), Integer(0), engine=eng, registry=reg).status == "INVALID", e
    for e in (Act(nab.op(X), Y), Act(nE.op(u), v)):
        assert kind_of(e, reg).kind == "vector", e
        assert prove(_zero(e), Integer(0), engine=eng, registry=reg).status == CLOSED, e


# --------------------------------------------------------------------- #
# A declaration that exists but is hidden answers nothing (K1-11 rev.)  #
# --------------------------------------------------------------------- #


def test_a_hidden_exact_degree_does_not_fall_back_to_the_class_degree():
    from jacopy.core.expr import Symbol
    from jacopy.core.properties import Graded, ProofRef, Provenance

    class _Odd(Symbol):
        pass

    reg = PropertyRegistry()
    x, y = _Odd("x"), _Odd("y")
    reg.declare_for_class(_Odd, Graded(1))
    for s in (x, y):
        reg.declare(s, Graded(2, provenance=Provenance.DERIVED, proof=ProofRef("thm")))
    assert prove(Product(x, y), Product(y, x), registry=reg).status == CLOSED  # the exact degree 2 wins
    reg.set_strict(True)  # the DERIVED exact declaration is hidden
    assert prove(Product(x, y), Neg(Product(y, x)), registry=reg).status != CLOSED
    w, t = _Odd("w"), _Odd("t")  # no exact declaration: the class degree 1
    assert prove(Product(w, t), Neg(Product(t, w)), registry=reg).status == CLOSED


def test_a_hidden_noncommuting_declaration_does_not_fall_back_to_commuting():
    from jacopy.algorithms.simplify import simplify
    from jacopy.central.objects import functions
    from jacopy.core.properties import Graded, NonCommuting

    reg = PropertyRegistry()
    f, g = functions("f g", registry=reg)
    reg.declare(f, NonCommuting())
    assert prove(Product(f, g), Product(g, f), registry=reg).status != CLOSED
    with reg.axioms([Graded]):
        assert prove(Product(f, g), Product(g, f), registry=reg).status != CLOSED
        assert simplify(Sum(Product(f, g), Neg(Product(g, f))), reg) != Integer(0)
    h, k = functions("h k", registry=reg)  # plain functions still commute
    with reg.axioms([Graded]):
        assert prove(Product(h, k), Product(k, h), registry=reg).status == CLOSED


def test_a_hidden_declaration_equal_to_the_visible_one_falls_back():
    # the refinement: a hidden most specific declaration stating the SAME fact as a visible less specific
    # one leaves that fact standing; a different one hides the symbol
    from jacopy.core.expr import Symbol
    from jacopy.core.properties import Graded, ProofRef, Provenance

    class _S(Symbol):
        pass

    reg = PropertyRegistry(strict_axioms_only=True)
    reg.declare_for_class(_S, Graded(1))
    same, other = _S("same"), _S("other")
    reg.declare(same, Graded(1, provenance=Provenance.DERIVED, proof=ProofRef("thm")))
    reg.declare(other, Graded(2, provenance=Provenance.DERIVED, proof=ProofRef("thm")))
    assert reg.get(same, Graded).degree == 1 and not reg.hides(same, Graded)
    assert kind_of(same, reg).kind == "form"
    assert reg.get(other, Graded) is None and reg.hides(other, Graded)
    assert kind_of(other, reg).kind == "unknown"


def test_one_noncommuting_reading_for_the_sort_and_the_scalar_split():
    # KS-2: scalars._declared_noncommuting and the product sort read a hidden declaration alike
    from jacopy.central.calculus.scalars import _declared_noncommuting
    from jacopy.central.objects import functions
    from jacopy.core.properties import Graded, NonCommuting

    reg = PropertyRegistry()
    f, g = functions("f g", registry=reg)
    reg.declare(f, NonCommuting())
    with reg.axioms([Graded]):
        assert _declared_noncommuting(f, reg) and not _declared_noncommuting(g, reg)
