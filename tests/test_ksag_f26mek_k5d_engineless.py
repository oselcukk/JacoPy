"""An engineless entry does not pass a denominator zero by a structure's rule (K-SAG F26-MEK item 5d, part K2).

``certify(goal, chain)`` and ``ProofResult.from_chain(chain, goal)`` know no proving engine, so the gate cannot ask
one whether a base is zero (item 5, K5-m). With the Poisson engine's own chain for ``ι_W(2·D^(−1)) = 0`` — ``D`` the
Leibniz combination ``{f, h·s} − {f, h}·s − h·{f, s}``, zero by the bracket's rule — both entries returned CLOSED
under "D is nonzero". The kernel's third verdict is engine independent: ``D`` is a compound base nobody showed zero
or nonzero there, so the goal is RESIDUAL and says it closes if ``D ≠ 0``; with the engine the goal is INVALID. A
plain base keeps closing under its recorded condition on an engineless entry too. No new parameter. Three name sets.

Since the simplifier's expanded comparison (K-SAG F26 name dependence) the kernel's own normal form shows ``D``
zero (its expanded form): the engineless entries are RESIDUAL with ``inverse_of_zero`` and no condition. The former
expectation (RESIDUAL, closes if the base is nonzero) is kept on ``{f, h·s} − {f, h}·s``, a compound base no judge
shows zero or nonzero.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from jacopy import interior
from jacopy.algebra.derivation import Act
from jacopy.central.objects import functions, vector_fields
from jacopy.central.tangent.tangent_expansion import tangent_engine
from jacopy.core.expr import Integer, Neg, Power, Product, Sum
from jacopy.core.registry import PropertyRegistry
from jacopy.packages.poisson.core import poisson_engine, poisson_structure
from jacopy.proof.chain import ProofChain
from jacopy.proof.normalize import normalize
from jacopy.proof.registry_facts import registry_context
from jacopy.proof.result import Goal, ProofResult, certify

NAME_SETS = (("f h s", "W", "π"), ("u v w", "V", "ϖ"), ("phi psi chi", "Z1", "P"))
I, P, S, N, Pw = Integer, Product, Sum, Neg, Power


def _ctx(names):
    fn, vn, pn = names
    reg = PropertyRegistry()
    f, h, s = functions(fn, registry=reg)
    (W,) = vector_fields(vn)
    PS = poisson_structure(pn, declare=("poisson",))
    engP = poisson_engine(registry=reg, structures=(PS,), declare_sn=False)
    br = PS.bracket
    D = S(br(f, P(h, s)), N(P(br(f, h), s)), N(P(h, br(f, s))))
    return SimpleNamespace(reg=reg, f=f, h=h, s=s, W=W, engP=engP, D=D, eng=tangent_engine(registry=reg))


_CTX: dict = {}


@pytest.fixture(params=NAME_SETS, ids=lambda n: n[0].split()[0])
def k(request):
    if request.param not in _CTX:
        _CTX[request.param] = _ctx(request.param)
    return _CTX[request.param]


def _chain(k, engine, lhs):
    with registry_context(k.reg):
        nf = normalize(engine, lhs, k.reg, rounds=8, inner_rounds=64, max_steps=4000,
                       passes=("product_rule", "simplify"), record=True, whole_steps=True)
    return nf.expr, ProofChain(list(nf.chain))


def test_the_engine_chain_of_a_leibniz_zero_denominator_reaches_the_goal(k):
    goal = Goal(Act(interior(k.W), P(I(2), Pw(k.D, I(-1)))), I(0))
    end, chain = _chain(k, k.engP, goal.lhs)
    assert end == I(0) and len(chain.steps) > 0


def _chain_bases(chain):
    """The bases of the negative powers the chain's steps hold, in step order."""
    from jacopy.core.fields import edges

    out = []
    for s in chain.steps:
        stack = [s.after]
        while stack:
            n = stack.pop()
            if isinstance(n, Pw) and n.exp == I(-1):
                out.append(n.base)
            stack.extend(x for x in edges(n))
    return out


def test_engineless_entries_do_not_close_a_compound_denominator(k):
    from jacopy.proof.result import inverse_base_zero

    goal = Goal(Act(interior(k.W), P(I(2), Pw(k.D, I(-1)))), I(0))
    _, chain = _chain(k, k.engP, goal.lhs)
    # the kernel's normal form shows the expanded Leibniz base zero (K-SAG F26 name dependence: the
    # simplifier's expanded comparison opens π(df, dh·s + h·ds)) — no engine is needed for it any more
    zero_bases = [b for b in _chain_bases(chain) if inverse_base_zero(b, k.reg) is not None]
    assert zero_bases  # new: D is shown zero (its expanded form, a step of the chain)
    for r in (certify(goal, chain, registry=k.reg), ProofResult.from_chain(chain, goal, registry=k.reg)):
        assert r.status == "RESIDUAL", (r.status, r.reason)  # unchanged: never CLOSED
        assert "inverse_of_zero" in r.reason  # was: closes_if "D ≠ 0" — D is now shown zero, no condition
        assert r.closes_if == ()  # was: closes_if non-empty — a base shown zero is no caller condition
        assert any(b._repr_inner() in r.reason for b in zero_bases)  # was: D's text in the reason (its zero form)
    # the proving engine shows the zero: INVALID (item 5)
    assert certify(goal, chain, registry=k.reg, engine=k.engP).status == "INVALID"


def test_engineless_entries_do_not_close_a_compound_denominator_nobody_shows_zero(k):
    """The former expectation, on a compound base no judge shows zero or nonzero: the Leibniz combination
    without its last term (``{f, h·s} − {f, h}·s = h·{f, s}``)."""
    D2 = S(*k.D.children[:2])
    goal = Goal(Act(interior(k.W), P(I(2), Pw(D2, I(-1)))), I(0))
    end, chain = _chain(k, k.engP, goal.lhs)
    assert end == I(0)
    for r in (certify(goal, chain, registry=k.reg), ProofResult.from_chain(chain, goal, registry=k.reg)):
        assert r.status == "RESIDUAL", (r.status, r.reason)
        assert r.closes_if and all(a in r.requires for a in r.closes_if)
        assert D2._repr_inner() in r.reason
    # the proving engine shows no zero either: not CLOSED
    assert certify(goal, chain, registry=k.reg, engine=k.engP).status == "RESIDUAL"


def test_an_engineless_entry_closes_a_plain_denominator_under_its_condition(k):
    goal = Goal(P(k.f, Pw(k.f, I(-1)), k.h), k.h)
    end, chain = _chain(k, k.eng, goal.lhs)
    assert end == k.h
    for r in (certify(goal, chain, registry=k.reg), ProofResult.from_chain(chain, goal, registry=k.reg)):
        assert r.status == "CLOSED", (r.status, r.reason)
        assert r.closes_if == ()
        assert any("nonzero" in str(a) for a in r.requires)


def test_wrong_fix_a_plain_reading_of_every_base_reopens_the_engineless_closure(k, monkeypatch):
    import jacopy.proof.kernel.power_domain as PD

    goal = Goal(Act(interior(k.W), P(I(2), Pw(k.D, I(-1)))), I(0))
    _, chain = _chain(k, k.engP, goal.lhs)
    D2 = S(*k.D.children[:2])  # a compound base nobody shows zero: the wrong fix still closes there
    goal2 = Goal(Act(interior(k.W), P(I(2), Pw(D2, I(-1)))), I(0))
    _, chain2 = _chain(k, k.engP, goal2.lhs)
    monkeypatch.setattr(PD, "plain_base", lambda b: True)
    assert certify(goal, chain, registry=k.reg).status != "CLOSED"  # was == CLOSED: D is now shown zero
    assert ProofResult.from_chain(chain, goal, registry=k.reg).status != "CLOSED"  # was == CLOSED: same reason
    # the wrong fix reopens the closure on D2: the test above (…_nobody_shows_zero) kills it
    assert certify(goal2, chain2, registry=k.reg).status == "CLOSED"
    assert ProofResult.from_chain(chain2, goal2, registry=k.reg).status == "CLOSED"
