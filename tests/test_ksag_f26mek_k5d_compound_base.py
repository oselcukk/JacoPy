"""The inverse of a compound base no judge shows nonzero closes nothing (K-SAG F26-MEK item 5d, part 1).

Oğuzhan's three verdicts for a base ``b`` a goal inverts (2026-12-06):

* ``b`` is shown zero (THE library zero judgment, the proving engine, a citable theorem): INVALID (item 5);
* ``b`` is PLAIN — a node with no edge, a named function (:func:`jacopy.proof.kernel.power_domain.plain_base`):
  CLOSED under the recorded condition ``b ≠ 0`` (unchanged);
* ``b`` is COMPOUND and nobody shows whether it is zero: RESIDUAL, and the result says it closes if ``b ≠ 0``
  (``ProofResult.closes_if``, the ``closes if:`` lines of ``summary()``).

A compound base may be a zero no judge shows: the declared Poisson Jacobi sum, the commutator of a torsion-free
connection. ``0·J^(−1) = 0`` closed under "J nonzero" since item 5 (K5-b) — a closure resting on a condition that is
false. Three name sets.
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
from jacopy.packages.metric_affine import metric_affine_engine
from jacopy.packages.poisson.core import poisson_engine, poisson_structure
from jacopy.proof.kernel.power_domain import plain_base
from jacopy.proof.result import Assumption, Goal, ProofResult

NAME_SETS = (("f h s", "X Y", "π"), ("u v w", "V W", "ϖ"), ("phi psi chi", "Z1 Z2", "P"))
I, P, S, N, Pw = Integer, Product, Sum, Neg, Power


def _ctx(names):
    fn, vn, pn = names
    reg = PropertyRegistry()
    f, h, s = functions(fn, registry=reg)
    X, Y = vector_fields(vn)
    PS = poisson_structure(pn, declare=("poisson",))
    engP = poisson_engine(registry=reg, structures=(PS,), declare_sn=False)
    nabla = connection()
    engT = metric_affine_engine(registry=reg, torsion_free=(nabla,))
    br = PS.bracket
    jacobi = S(br(f, br(h, s)), br(h, br(s, f)), br(s, br(f, h)))
    torsion = S(Act(X, Act(Y, f)), N(Act(Y, Act(X, f))), N(Act(S(nabla(X, Y), N(nabla(Y, X))), f)))
    return SimpleNamespace(reg=reg, f=f, h=h, s=s, X=X, Y=Y, br=br, engP=engP, engT=engT, jacobi=jacobi,
                           torsion=torsion, eng=tangent_engine(registry=reg))


_CTX: dict = {}


@pytest.fixture(params=NAME_SETS, ids=lambda n: n[0].split()[0])
def k(request):
    if request.param not in _CTX:
        _CTX[request.param] = _ctx(request.param)
    return _CTX[request.param]


def _condition_bases(r):
    from jacopy.proof.registry_facts import user_facts_of

    return [fact.subject.base for a in r.requires for fact in user_facts_of((a,))
            if type(getattr(fact, "subject", None)) is Power]


def _assert_residual_with_condition(r, base):
    assert r.status == "RESIDUAL", (r.status, r.reason)
    assert r.closes_if, r.reason
    assert all(a in r.requires for a in r.closes_if)
    assert r.residual is not None
    lines = [x for x in r.summary().splitlines() if x.strip().startswith("closes if:")]
    assert len(lines) == len(r.closes_if)
    assert base._repr_inner() in r.reason


def test_the_criterion_is_the_edges_of_the_base(k):
    assert plain_base(k.f) and plain_base(k.h)
    assert plain_base(I(2))
    for compound in (S(k.f, k.h), P(k.f, k.h), Pw(k.f, I(2)), Act(k.X, k.f), k.br(k.f, k.h), N(k.f), k.jacobi):
        assert not plain_base(compound), compound
    assert not plain_base("f")


def test_a_plain_base_closes_under_its_recorded_condition(k):
    r = prove(P(k.f, Pw(k.f, I(-1))), I(1), engine=k.eng, registry=k.reg)
    assert r.status == "CLOSED", r.reason
    assert r.closes_if == ()
    assert any(b == k.f for b in _condition_bases(r))
    assert "closes if" not in r.summary()


def test_a_compound_nonzero_base_is_residual_with_its_condition(k):
    D = S(Act(k.X, k.f), k.h)
    r = prove(P(D, Pw(D, I(-1))), I(1), engine=k.eng, registry=k.reg)
    _assert_residual_with_condition(r, D)


@pytest.mark.parametrize("which", ["jacobi", "torsion"])
def test_a_zero_no_judge_shows_is_no_closure(k, which):
    D, E = (k.jacobi, k.engP) if which == "jacobi" else (k.torsion, k.engT)
    Di = Pw(D, I(-1))
    for lhs, rhs in ((P(I(0), Di), I(0)), (S(k.h, P(I(0), Di)), k.h), (P(Act(k.X, k.f), I(0), Di), I(0)),
                     (S(P(I(0), Pw(D, I(-2))), k.h), k.h)):
        r = prove(lhs, rhs, engine=E, registry=k.reg, max_steps=4000)
        assert r.status != "CLOSED", (which, lhs, r.status)
        assert r.status == "RESIDUAL" and r.closes_if, (which, lhs, r.status, r.reason)


def test_closes_if_belongs_to_a_residual_only(k):
    a = Assumption("caller", "a condition")
    goal = Goal(k.f, k.f)
    with pytest.raises(ValueError):
        ProofResult(goal=goal, status="INVALID", reason="x", closes_if=(a,))
    with pytest.raises(TypeError):
        ProofResult(goal=goal, status="RESIDUAL", residual=k.f, closes_if=("not a record",))
    r = ProofResult(goal=goal, status="RESIDUAL", residual=k.f, closes_if=(a,))
    assert "closes if: caller: a condition" in r.summary()


def test_wrong_fix_every_base_plain_reopens_the_false_closure(k, monkeypatch):
    import jacopy.proof.kernel.power_domain as PD

    lhs, rhs = P(I(0), Pw(k.jacobi, I(-1))), I(0)
    assert prove(lhs, rhs, engine=k.engP, registry=k.reg, max_steps=4000).status == "RESIDUAL"
    monkeypatch.setattr(PD, "plain_base", lambda b: True)
    assert prove(lhs, rhs, engine=k.engP, registry=k.reg, max_steps=4000).status == "CLOSED"
