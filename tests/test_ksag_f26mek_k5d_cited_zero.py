"""The definedness gate looks at the theorems the proving engine cites (K-SAG F26-MEK item 5d, part 2).

No engine proves the declared Poisson Jacobi sum ``J = {f,{h,s}} + {h,{s,f}} + {s,{f,h}}`` zero with ``prove``;
``prove_poisson_jacobi`` established it with two legs combined by hand and returned the record as an UNVERIFIED
theorem (its chain is not replayed). Since K-SAG F26 MEK-instance the library derives that record (it replays);
this file rebuilds the old narrative record (``_narrative``) to keep testing the gate on an unreplayed citation. Without that record ``0·J^(−1) = 0`` is RESIDUAL and says it closes if
``J ≠ 0`` (part 1). The gate uses only theorems the engine is allowed to cite under its current settings — no
permission of its own: an unreplayed record is citable only where the caller cited it with ``allow_legacy=True``.
Cited so, the gate sees the zero two ways:

* (a) a citation of ``X = 0`` whose ``X`` is the base itself, or α-equal to it in canonical form;
* (b) the engine's normal form of the base reaches 0 through the citation, and the inner proof ``J = 0`` is
  unverified only by the engine's citations.

Either way the goal is INVALID and its ``requires`` holds what the zero rests on by kind: the ``unreplayed`` and
``scope`` records of the cited instance theorem included (K3). Three name sets.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from jacopy import prove
from jacopy.algebra.derivation import Act
from jacopy.central.objects import functions, vector_fields
from jacopy.core.expr import Integer, Power, Product, Sum
from jacopy.core.registry import PropertyRegistry
from jacopy.packages.poisson.core import poisson_engine, poisson_structure
from jacopy.packages.poisson.showcase import prove_poisson_jacobi
from jacopy.proof.result import CitedZero, cited_zero
from jacopy.proof.theorems import Theorem, TheoremBook, cite

NAME_SETS = (("f h s", "X", "π"), ("u v w", "V", "ϖ"), ("phi psi chi", "Z1", "P"))
I, P, S, Pw = Integer, Product, Sum, Power


def _ctx(names):
    fn, vn, pn = names
    reg = PropertyRegistry()
    f, h, s = functions(fn, registry=reg)
    (X,) = vector_fields(vn)
    PS = poisson_structure(pn, declare=("poisson",))
    br = PS.bracket
    J = S(br(f, br(h, s)), br(h, br(s, f)), br(s, br(f, h)))
    derived = prove_poisson_jacobi(PS, f, h, s, registry=reg).theorem
    thm = _narrative(PS, f, h, s, reg, derived)
    return SimpleNamespace(reg=reg, f=f, h=h, s=s, X=X, PS=PS, J=J, thm=thm, derived=derived)


def _narrative(PS, f, h, s, reg, derived):
    """The UNREPLAYED record this file tests the gate with: the two-leg narrative ``prove_poisson_jacobi``
    returned before K-SAG F26 MEK-instance (both legs engine-proved as children, the hand-built 'combine the two
    legs' step), on the derived record's side. The library now derives the record (it replays); the gate's
    handling of an unreplayed citation is still what is tested here."""
    from jacopy.central.tangent.exterior import d
    from jacopy.central.tangent.schouten import sn_bracket
    from jacopy.core.multi_eval import MultiEval
    from jacopy.packages.poisson.showcase import _cyclic_jacobi_sum, showcase_engine
    from jacopy.proof.chain import ProofChain
    from jacopy.proof.result import prove as kernel_prove
    from jacopy.proof.step import ProofStep
    from jacopy.proof.strategies import ExpandAndSimplify

    sn = MultiEval(sn_bracket(PS.pi, PS.pi), d(f), d(h), d(s), alternating=True, slot_kind="covector")
    target = P(I(2), _cyclic_jacobi_sum(PS, f, h, s))
    leg1 = kernel_prove(sn, target, method=ExpandAndSimplify(), registry=reg,
                        engine=showcase_engine(PS, registry=reg, declare_poisson=False))
    leg2 = kernel_prove(sn, I(0), method=ExpandAndSimplify(), registry=reg, engine=showcase_engine(PS, registry=reg))
    step1 = ProofStep(sn, target, rule="SN evaluation on exact forms", justification="[π,π](df,dg,dh) = 2·Σ_cyc")
    for x in leg1.chain:
        step1.add_child(x)
    step2 = ProofStep(sn, I(0), rule="declared Poisson structure", justification="[π,π]_SN = 0")
    for x in leg2.chain:
        step2.add_child(x)
    step3 = ProofStep(_cyclic_jacobi_sum(PS, f, h, s), I(0), rule="combine the two legs",
                      justification="2·Σ_cyc = [π,π](df,dg,dh) = 0; divide by 2")
    return Theorem(name=derived.name, statement=derived.statement, lhs=derived.lhs, rhs=I(0),
                   proof=ProofChain([step1, step2, step3]), generality="instance",
                   from_axioms=derived.from_axioms).with_structural_requires(reg)


_CTX: dict = {}


@pytest.fixture(params=NAME_SETS, ids=lambda n: n[0].split()[0])
def k(request):
    if request.param not in _CTX:
        _CTX[request.param] = _ctx(request.param)
    return _CTX[request.param]


def _engine(k):
    return poisson_engine(registry=k.reg, structures=(k.PS,), declare_sn=False)


def _cited(k, thm):
    eng = _engine(k)
    book = TheoremBook()
    book.add(thm)
    cite(eng, book, thm.name, allow_legacy=True)
    return eng


def _k1_goals(k):
    Ji = Pw(k.J, I(-1))
    return [(P(I(0), Ji), I(0)), (S(k.h, P(I(0), Ji)), k.h), (P(Act(k.X, k.f), I(0), Ji), I(0)),
            (S(P(I(0), Pw(k.J, I(-2))), k.h), k.h), (P(k.J, Ji), I(1))]


def _assert_invalid_on_the_citation(r):
    assert r.status == "INVALID", (r.status, r.reason)
    kinds = {a.kind for a in r.requires}
    assert {"unreplayed", "scope"} <= kinds, kinds
    for kind in kinds:
        assert kind in r.reason, (kind, r.reason)
    for a in r.requires:
        assert f"requires {a}" in r.summary()


def test_without_the_citation_the_jacobi_denominator_closes_nothing(k):
    eng = _engine(k)
    for lhs, rhs in _k1_goals(k):
        r = prove(lhs, rhs, engine=eng, registry=k.reg, max_steps=4000)
        assert r.status == "RESIDUAL" and r.closes_if, (lhs, r.status, r.reason)


def test_the_record_is_not_citable_without_the_explicit_opt_in(k):
    from jacopy.errors import LegacyTheoremError

    book = TheoremBook()
    book.add(k.thm)
    with pytest.raises(LegacyTheoremError):
        cite(_engine(k), book, k.thm.name)


def test_b_the_normal_form_through_the_cited_record_makes_the_goal_invalid(k):
    eng = _cited(k, k.thm)
    for lhs, rhs in _k1_goals(k):
        _assert_invalid_on_the_citation(prove(lhs, rhs, engine=eng, registry=k.reg, max_steps=4000))


def test_a_a_record_of_the_base_itself_is_read_by_the_gate(k):
    own = Theorem(name=k.thm.name + "_as_written", statement=k.thm.statement, lhs=k.J, rhs=I(0),
                  proof=k.thm.proof, generality="instance").with_structural_requires(k.reg)
    eng = _cited(k, own)
    hit = cited_zero(k.J, k.reg, eng)
    assert isinstance(hit, CitedZero) and hit.theorem is not None
    assert {"unreplayed", "scope"} <= {a.kind for a in hit.requires}  # the explicit opt-in shows
    assert cited_zero(S(k.J, k.f), k.reg, eng) is None  # another base: no zero
    _assert_invalid_on_the_citation(prove(P(I(0), Pw(k.J, I(-1))), I(0), engine=eng, registry=k.reg,
                                          max_steps=4000))


def test_wrong_fix_a_gate_blind_to_citations_closes_nothing_but_shows_no_zero(k, monkeypatch):
    import jacopy.proof.result as R

    eng = _cited(k, k.thm)
    monkeypatch.setattr(R, "cited_zero", lambda b, registry, engine: None)
    monkeypatch.setattr(R, "_unverified_by_citations_only", lambda inner, b, engine: False)
    r = prove(P(k.J, Pw(k.J, I(-1))), I(1), engine=eng, registry=k.reg, max_steps=4000)
    assert r.status != "INVALID", (r.status, r.reason)
