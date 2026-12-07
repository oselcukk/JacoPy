"""The definedness gate asks the engine that proves the goal whether a denominator is zero (K-SAG F26-MEK item 5, K5-m).

THE zero judgment of a base reads the central calculus' normal form; a base that is zero only by a structure's own
rule (the Leibniz rule of a Poisson bracket, ``{f, h·s} − {f, h}·s − h·{f, s}``) was read "symbolic" and its inverse
let through: ``ι_W(2·D^(−1)) = 0`` CLOSED with the Poisson engine. The gate and the step definedness now also ask the
proving engine, by a bounded inner proof ``D = 0`` run at no site (no outer binder, no outer collector) whose reads do
not reach the outer result. A CLOSED inner proof makes the goal INVALID and its reason shows what the inner proof
rests on; an inner proof that rests on the free-index convention, a restricted validity or an instance scope shows
nothing (the goal may bind the name over another range). The inner proof's own gate does not ask again (depth 1).
The same expression may get another verdict with another engine (Oğuzhan, 2026-12-06: mathematically right).
Three name sets.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import jacopy.packages.metric_affine as MA
from jacopy import interior, prove
from jacopy.algebra.derivation import Act
from jacopy.central.objects import functions, vector_fields
from jacopy.central.objects.bundle import TangentBundle
from jacopy.central.objects.frame import FrameIndex, frame, kronecker_delta
from jacopy.central.tangent.tangent_expansion import tangent_engine
from jacopy.core.expr import Integer, Neg, Power, Product, Sum
from jacopy.core.indexed_sum import IndexedSum
from jacopy.core.registry import PropertyRegistry
from jacopy.packages.poisson.core import poisson_engine, poisson_structure
from jacopy.proof.expansion import Definition

NAME_SETS = (("f h s", "W X", "π", "e", "c"), ("u v w", "V Y", "ϖ", "g", "k"), ("phi psi chi", "Z1 Z2", "P", "t", "m"))
I, P, S, N, Pw = Integer, Product, Sum, Neg, Power
Z, ONE, TWO, M1 = I(0), I(1), I(2), I(-1)


def inv(x):
    return Pw(x, M1)


def _ctx(names):
    fn, vn, pn, en, cn = names
    reg = PropertyRegistry()
    f, h, s = functions(fn, registry=reg)
    W, X = vector_fields(vn)
    PS = poisson_structure(pn, declare=("poisson",))
    engP = poisson_engine(registry=reg, structures=(PS,), declare_sn=False)
    br = PS.bracket
    return SimpleNamespace(reg=reg, f=f, h=h, s=s, W=W, X=X, PS=PS, br=br, engP=engP, eng=tangent_engine(registry=reg),
                           frame=frame(en, bundle=TangentBundle(dim=2)), c=cn)


_CTX: dict = {}


@pytest.fixture(params=NAME_SETS, ids=lambda n: n[0].split()[0])
def k(request):
    if request.param not in _CTX:
        _CTX[request.param] = _ctx(request.param)
    return _CTX[request.param]


def _leibniz(k):
    f, h, s, br = k.f, k.h, k.s, k.br
    return S(br(f, P(h, s)), N(P(br(f, h), s)), N(P(h, br(f, s))))


def _shapes(k, D):
    Di = inv(D)
    iW = interior(k.W)
    return [("iW(2 D^-1) = 0", Act(iW, P(TWO, Di)), Z), ("D D^-1 = 1", P(D, Di), ONE),
            ("D^-1 - D^-1 = 0", S(Di, N(Di)), Z), ("X(D) D^-1 = 0", P(Act(k.X, D), Di), Z)]


def test_a_denominator_zero_by_the_poisson_leibniz_rule_is_invalid(k):
    D = _leibniz(k)
    for name, lhs, rhs in _shapes(k, D):
        r = prove(lhs, rhs, engine=k.engP, registry=k.reg)
        assert r.status == "INVALID", (name, r.status, r.reason)
        assert "the engine proving the goal proves it zero" in r.reason, name


def test_other_zeros_of_the_poisson_engine_are_invalid_denominators(k):
    f, h, br = k.f, k.h, k.br
    for D in (S(br(f, h), br(h, f)), S(Act(k.PS.hamiltonian(f), h), N(br(f, h)))):
        r = prove(Act(interior(k.W), P(TWO, inv(D))), Z, engine=k.engP, registry=k.reg)
        assert r.status == "INVALID", (D._repr_inner(), r.status, r.reason)


def test_the_same_denominator_with_an_engine_that_cannot_show_the_zero_keeps_the_recorded_condition(k):
    """The tangent engine does not open the bracket: the base is assumed nonzero and the assumption recorded."""
    D = _leibniz(k)
    r = prove(Act(interior(k.W), P(TWO, inv(D))), Z, engine=k.eng, registry=k.reg)
    assert r.status != "INVALID"


def test_the_inner_proof_never_rests_on_the_free_index_convention(k):
    """sum_s delta^s_c - 1 is zero for c an index of the frame (the inner proof, at no site, closes it under that
    requirement); bound over {3}, outside the frame of rank 2, it is -1 and the goal holds."""
    e = k.frame
    D = S(IndexedSum(FrameIndex("s_"), e, kronecker_delta("s_", k.c)), M1)
    eng = MA.metric_affine_engine(registry=k.reg)
    free = prove(D, Z, engine=eng, registry=k.reg)
    assert free.status == "CLOSED" and any(a.kind == "index" for a in free.requires)
    for rng in ((3,), (3, 4)):
        lhs = IndexedSum(FrameIndex(k.c), rng, P(D, inv(D)))
        r = prove(lhs, IndexedSum(FrameIndex(k.c), rng, ONE), engine=eng, registry=k.reg)
        # no INVALID: the chain reaches the goal; D is a compound base nobody shows nonzero, so the goal closes only
        # under its recorded condition — a RESIDUAL naming it (K-SAG F26-MEK item 5d)
        assert r.status == "RESIDUAL" and r.closes_if, (rng, r.status, r.reason)
        # the inner proof's records stay out of the outer result
        assert not any(a.kind == "index" for a in r.requires), rng


def test_a_caller_rule_of_the_proving_engine_is_shown_in_the_reason(k):
    h = k.h

    class HZero(Definition):
        name, anchor = "caller: h := 0", type(h)

        def matches(self, e):
            return e == h

        def rewrite(self, e):
            return Integer(0)

    eng = tangent_engine(registry=k.reg)
    eng.register(HZero())
    r = prove(P(h, inv(h)), ONE, engine=eng, registry=k.reg)
    assert r.status == "INVALID"
    assert "h := 0" in r.reason
    assert prove(P(k.f, inv(k.f)), ONE, engine=eng, registry=k.reg).status == "CLOSED"


def test_a_denominator_inside_a_denominator(k):
    D = _leibniz(k)
    outer = S(ONE, inv(D))
    r = prove(P(inv(outer), outer), ONE, engine=k.engP, registry=k.reg)
    assert r.status == "INVALID"
    assert D._repr_inner()[:20] in r.reason
