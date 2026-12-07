"""An INVALID that rests on a premise states it (K-SAG F26-MEK item 5d, K3).

The gate asks the proving engine whether a base is zero (item 5, K5-m). Built with the metric-compatibility
hypothesis, the metric-affine engine proves ``D = X(g(Y,Z)) − g(∇_X Y, Z) − g(Y, ∇_X Z)`` zero, so ``D·D^(−1) = 1``
is INVALID — but only under that hypothesis: for a connection that is not compatible the same goal holds. The INVALID
result used to carry an empty ``requires`` and name the premise in prose only, without its kind. Now every record
the zero rests on (``hypothesis``, ``caller``, ``declared``, ``structure``, ``registry`` …) is in the INVALID
result's ``requires`` and named with its kind in the reason, on every entry (``prove``, ``certify`` with the engine,
the gate itself). A zero THE library judgment reads rests on nothing: its INVALID states nothing. The filter of the
record kinds an inner zero proof may rest on is unchanged. Three name sets.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from jacopy import prove
from jacopy.algebra.derivation import Act
from jacopy.central.objects import connection, functions, vector_fields
from jacopy.central.tangent.tangent_expansion import tangent_engine
from jacopy.core.expr import Integer, Neg, Power, Product, Sum
from jacopy.core.registry import PropertyRegistry
from jacopy.packages.metric_affine import metric, metric_affine_engine
from jacopy.packages.poisson.core import poisson_engine, poisson_structure
from jacopy.proof.chain import ProofChain
from jacopy.proof.expansion import Definition
from jacopy.proof.result import Goal, certify, gate_requires, goal_gate

NAME_SETS = (("f h s", "X Y Z", "π"), ("u v w", "U V W", "ϖ"), ("phi psi chi", "Z1 Z2 Z3", "P"))
I, P, S, N, Pw = Integer, Product, Sum, Neg, Power


def _ctx(names):
    fn, vn, pn = names
    reg = PropertyRegistry()
    f, h, s = functions(fn, registry=reg)
    X, Y, Z = vector_fields(vn)
    nabla, g = connection(), metric()
    engMc = metric_affine_engine(registry=reg, compatible=((nabla, g),))
    DM = S(Act(X, g(Y, Z)), N(g(nabla(X, Y), Z)), N(g(Y, nabla(X, Z))))
    PS = poisson_structure(pn, declare=("poisson",))
    engP = poisson_engine(registry=reg, structures=(PS,), declare_sn=False)
    br = PS.bracket
    DL = S(br(f, P(h, s)), N(P(br(f, h), s)), N(P(h, br(f, s))))
    return SimpleNamespace(reg=reg, f=f, h=h, s=s, engMc=engMc, DM=DM, engP=engP, DL=DL,
                           eng=tangent_engine(registry=reg))


_CTX: dict = {}


@pytest.fixture(params=NAME_SETS, ids=lambda n: n[0].split()[0])
def k(request):
    if request.param not in _CTX:
        _CTX[request.param] = _ctx(request.param)
    return _CTX[request.param]


def _inverse_goal(D):
    return P(D, Pw(D, I(-1))), I(1)


def _assert_states_its_records(r, kinds):
    assert r.status == "INVALID", (r.status, r.reason)
    assert r.requires, r.reason
    have = {a.kind for a in r.requires}
    assert kinds <= have, have
    for a in r.requires:
        assert f"{a.kind}: " in r.reason, (a.kind, r.reason)
        assert f"requires {a}" in r.summary()


def test_a_hypothesis_the_zero_rests_on_is_in_requires(k):
    lhs, rhs = _inverse_goal(k.DM)
    r = prove(lhs, rhs, engine=k.engMc, registry=k.reg)
    _assert_states_its_records(r, {"hypothesis"})
    c = certify(Goal(lhs, rhs), ProofChain([]), registry=k.reg, engine=k.engMc)
    _assert_states_its_records(c, {"hypothesis"})
    verdict = goal_gate(lhs, rhs, k.reg, engine=k.engMc)
    assert verdict[0] == "INVALID" and {a.kind for a in gate_requires(verdict[1])} >= {"hypothesis"}


def test_a_registry_answer_the_zero_rests_on_is_in_requires(k):
    # the Leibniz zero of the Poisson bracket: its definition is a definition (no premise), the typing of the
    # functions it reads is a registry answer
    r = prove(*_inverse_goal(k.DL), engine=k.engP, registry=k.reg)
    _assert_states_its_records(r, {"registry"})


def test_a_caller_rule_the_zero_rests_on_is_in_requires(k):
    h = k.h

    class HZero(Definition):
        name, anchor = "caller: h := 0", type(h)

        def matches(self, e):
            return e == h

        def rewrite(self, e):
            return Integer(0)

    eng = tangent_engine(registry=k.reg)
    eng.register(HZero())
    r = prove(P(h, Pw(h, I(-1))), I(1), engine=eng, registry=k.reg)
    assert r.status == "INVALID", (r.status, r.reason)
    assert r.requires and "caller: h := 0" in r.reason


def test_a_library_zero_rests_on_nothing(k):
    D = S(k.f, N(k.f))
    r = prove(*_inverse_goal(D), engine=k.eng, registry=k.reg)
    assert r.status == "INVALID" and r.requires == (), (r.status, r.requires)
    assert gate_requires("a plain reason") == ()


def test_wrong_fix_a_refusal_without_its_records_is_seen(k, monkeypatch):
    import jacopy.proof.result as R

    monkeypatch.setattr(R, "gate_requires", lambda reason: ())
    r = prove(*_inverse_goal(k.DM), engine=k.engMc, registry=k.reg)
    assert r.status == "INVALID" and r.requires == ()
    with pytest.raises(AssertionError):
        _assert_states_its_records(r, {"hypothesis"})
