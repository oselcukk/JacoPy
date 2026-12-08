"""K-SAG F26-MEK item 4: THE combination of zero candidates (:mod:`jacopy.proof.zero_span`).

Three builders combined their candidate zeros by a greedy loop (take a candidate when the residual "gets
smaller"): the verdict depended on the order of the candidates, on the size the normal form prints at and so
on the names (``prove_theta_jacobi`` closed for ``ω η ζ`` and stopped for ``omega eta zeta``), and two
candidates needed together were never found. The combination is now the exact rational solve of
``R + Σ c_i·NF(S_i) = 0`` and a chain the kernel replays; these are its contracts.
"""

from __future__ import annotations

import os
import random
from fractions import Fraction

import pytest

from jacopy.central.objects import forms, functions, vector_fields
from jacopy.core.expr import Integer, Neg, Product, Sum, Symbol
from jacopy.core.registry import PropertyRegistry
from jacopy.proof.chain import ProofChain
from jacopy.proof.result import Goal, certify
from jacopy.proof.step import ProofStep
from jacopy.proof.zero_span import (
    ZeroCandidate,
    certify_zero_combination,
    prove_zero_by_span,
    solve_columns,
    solve_zero_span,
    term_vector,
)

F = Fraction
NAMINGS = (
    ("omega eta zeta", "U V W", "X"),
    ("ω η ζ", "U V W", "X"),
    ("cat dog bird", "Ua Ub Uc", "Ud"),
    ("zz yy xx", "WW VV UU", "TT"),
    ("kitten puppy chick", "P Q S", "Y"),
)


# ---------------------------------------------------------------------------------------------- #
# the solve                                                                                       #
# ---------------------------------------------------------------------------------------------- #


def _cand(label, e):
    return ZeroCandidate(label=label, expr=e, normal_form=e, record=None)


def test_two_candidates_needed_together_are_found():
    """``a + b`` is ``(a + c) + (b − c)``: neither candidate alone makes the residual smaller (the greedy loop
    stalled here); the solve takes both."""
    a, b, c = Symbol("a"), Symbol("b"), Symbol("c")
    sol = solve_zero_span(Sum(a, b), [_cand("first", Sum(a, c)), _cand("second", Sum(b, Neg(c)))])
    assert sol.closes
    assert [(x, cand.label) for x, cand in sol.coefficients] == [(F(-1), "first"), (F(-1), "second")]


def test_unsolvable_system_reports_and_does_not_raise():
    a, b, c = Symbol("a"), Symbol("b"), Symbol("c")
    sol = solve_zero_span(Sum(a, b), [_cand("only a + c", Sum(a, c))])
    assert not sol.closes and sol.remainder and not sol.coefficients
    assert "only a + c" in sol.describe()


def test_exact_rationals_and_the_first_independent_columns():
    x, rem, rank, _ = solve_columns([{1: F(1), 2: F(1)}, {2: F(1)}, {1: F(2), 2: F(2)}], {1: F(3), 2: F(5)})
    assert x == {0: F(3), 1: F(2)} and not rem and rank == 2  # the dependent third column is not used
    x, _, _, _ = solve_columns([{1: F(3)}], {1: F(1)})
    assert x == {0: F(1, 3)} and isinstance(x[0], Fraction)


def test_term_reading_is_multilinear_and_numeric():
    a, b = Symbol("a"), Symbol("b")
    assert term_vector(Product(Integer(3), a)) == term_vector(Sum(a, a, a))
    assert {k: v for k, v in term_vector(Sum(a, Neg(a), b)).items() if v} == {k: v for k, v in term_vector(b).items()}


def test_only_the_numeral_zero_is_skipped_a_kept_zero_product_is_a_term():
    """The reader skips the library's numeral 0 and nothing else: a product the engine KEPT with the factor 0
    (the typed zero judgment did not drop ``0·u``) is a term of its own, so a candidate carrying it is not
    silently shortened and a residual carrying it is not silently explained."""
    a, u = Symbol("a"), Symbol("u")
    kept = Product(Integer(0), u)
    assert term_vector(Integer(0)) == {}
    v = {k: x for k, x in term_vector(kept).items() if x}
    assert len(v) == 1 and list(v.values()) == [F(1)]
    assert len({k: x for k, x in term_vector(Sum(a, kept)).items() if x}) == 2
    # a candidate a + 0·u does not explain the residual a (the 0·u term stays unexplained) ...
    assert not solve_zero_span(a, [_cand("a + 0·u", Sum(a, kept))]).closes
    # ... and a residual a + 0·u is not explained by the candidate a
    assert not solve_zero_span(Sum(a, kept), [_cand("a", a)]).closes
    # a candidate whose normal form is the numeral 0 is an empty column, offered and never used
    sol = solve_zero_span(a, [_cand("zero", Integer(0)), _cand("a", a)])
    assert sol.closes and [c.label for _, c in sol.coefficients] == ["a"]


@pytest.mark.parametrize("seed", range(10))
def test_the_solution_does_not_move_with_the_order_of_unrelated_candidates(seed):
    """Candidates outside the residual's component and a shuffled tail do not change the solution: it is
    supported on the first independent candidates in the caller's order, and only connected ones count."""
    s = [Symbol(n) for n in "abcdefgh"]
    needed = [_cand("n1", Sum(s[0], s[2])), _cand("n2", Sum(s[1], Neg(s[2])))]
    noise = [_cand(f"x{i}", Sum(s[3 + i % 4], s[3 + (i + 1) % 4])) for i in range(6)]
    random.Random(seed).shuffle(noise)
    sol = solve_zero_span(Sum(s[0], s[1]), needed + noise)
    assert [(x, c.label) for x, c in sol.coefficients] == [(F(-1), "n1"), (F(-1), "n2")]


# ---------------------------------------------------------------------------------------------- #
# the chain: replayed records (Koszul seeds), CLOSED, and what a forged combination gets         #
# ---------------------------------------------------------------------------------------------- #


def _koszul_seeds(names):
    from jacopy.packages.poisson import poisson_structure
    from jacopy.packages.poisson.koszul_jacobi import _declared_rules, _normalize, _rich_engine, _SeedProvers

    reg = PropertyRegistry()
    a, b, c = forms(names, degree=1)
    P = poisson_structure()
    engine = _rich_engine(P, reg, declare=True)
    pv = _SeedProvers(P, engine, reg)
    t1, t2 = pv.zero_sbr(a, b, c), pv.zero_sbr(b, a, c)
    cands = [ZeroCandidate(label=lab, expr=t.lhs, normal_form=_normalize(engine, t.lhs, reg), record=t)
             for lab, t in (("Sbr(a,b,c)", t1), ("Sbr(b,a,c)", t2))]
    return reg, engine, _declared_rules(engine), cands


@pytest.mark.parametrize("names", [n[0] for n in NAMINGS[:3]])
def test_replayed_candidates_close_and_the_chain_cites_each(names):
    reg, engine, declared, (c1, c2) = _koszul_seeds(names)
    node = Sum(c1.expr, Product(Integer(2), c2.expr))
    result, sol = prove_zero_by_span(node, [c1, c2], engine=engine, registry=reg, citing_rules=declared)
    assert result.status == "CLOSED", result.summary()
    assert [(x, c.label) for x, c in sol.coefficients] == [(F(-1), "Sbr(a,b,c)"), (F(-2), "Sbr(b,a,c)")]
    rules = [s.rule for s in result.chain.steps]
    assert any(r.startswith("theorem zero combination") for r in rules)
    assert sum(r.startswith("theorem ") and "zero combination" not in r for r in rules) >= 2
    assert certify(Goal(node, Integer(0)), result.chain, registry=reg).status == "CLOSED"


def test_a_wrong_coefficient_is_refused_by_the_engine_not_trusted():
    reg, engine, declared, (c1, c2) = _koszul_seeds(NAMINGS[0][0])
    node = Sum(c1.expr, Product(Integer(2), c2.expr))
    for terms in ([(F(-1), c1), (F(-1), c2)], [(F(1), c1), (F(-2), c2)], [(F(-1), c1)], [(F(-2), c2)]):
        res = certify_zero_combination(node, terms, engine=engine, registry=reg, citing_rules=declared)
        assert res.status == "RESIDUAL", (terms, res.status)


def test_a_hand_edited_chain_is_not_closed():
    reg, engine, declared, (c1, c2) = _koszul_seeds(NAMINGS[0][0])
    node = Sum(c1.expr, Product(Integer(2), c2.expr))
    result, _ = prove_zero_by_span(node, [c1, c2], engine=engine, registry=reg, citing_rules=declared)
    steps = list(result.chain.steps)
    i = next(k for k, s in enumerate(steps) if s.rule.startswith("theorem zero combination"))
    forged = ProofStep(steps[i].before, steps[i].after, rule=steps[i].rule, justification="edited by hand")
    edited = certify(Goal(node, Integer(0)), ProofChain(steps[:i] + [forged] + steps[i + 1:]), registry=reg)
    assert edited.status != "CLOSED"
    wrong = ProofStep(steps[i].before, Sum(c1.expr, Neg(c2.expr)), rule=steps[i].rule, justification="2 → 1")
    edited = certify(Goal(node, Integer(0)), ProofChain(steps[:i] + [wrong] + steps[i + 1:]), registry=reg)
    assert edited.status != "CLOSED"


# ---------------------------------------------------------------------------------------------- #
# Bourbaki (Thm 9.1 check 2): one verdict under every naming; wrong twins never close            #
# ---------------------------------------------------------------------------------------------- #


def _bourbaki(names):
    from jacopy.central.tangent.lie_bracket import lie_bracket
    from jacopy.packages.generalized.bourbaki_precalculus import (
        BLieR, BourbakiPreCalculus, _base_of, _normalize, _quintet_of, axiom_915_instance, bourbaki_engine,
        standard_bracket, standard_metric)

    reg = PropertyRegistry()
    functions("f", registry=reg)
    B = BourbakiPreCalculus()
    U, V, W = vector_fields(names[1])
    z, y, x = B.z_sections(names[0])
    engine = bourbaki_engine(reg, bracket=lie_bracket, base_engine=None, quintet=_quintet_of(z, reg))
    b = _base_of(lie_bracket)
    lhs = BLieR(U, standard_metric(V, y, W, x, base=b), base=b)
    bv1, bz1 = standard_bracket(U, z, V, y, bracket=lie_bracket)
    bv2, bz2 = standard_bracket(U, z, W, x, bracket=lie_bracket)
    r1, r2 = standard_metric(bv1, bz1, W, x, base=b), standard_metric(V, y, bv2, bz2, base=b)

    def cand(i, A, B_, s):
        inst = axiom_915_instance(A, B_, s, base=b)
        return ZeroCandidate(label=f"(9.15) {i}", expr=inst, normal_form=_normalize(engine, inst, reg), record=None)

    roles = ((U, V, z), (U, W, z), (U, V, y), (U, W, x), (V, W, z))
    cands = [cand(i, *r) for i, r in enumerate(roles)]
    wrong = [cand("w0", V, U, x), cand("w1", W, V, y), cand("w2", U, U, x)]
    return reg, engine, (lhs, r1, r2), cands, wrong, (U, V, W, z, y, x)


@pytest.mark.parametrize("names", NAMINGS)
def test_bourbaki_metric_invariance_one_verdict_under_every_naming(names):
    from jacopy.packages.generalized.bourbaki_precalculus import prove_standard_metric_invariance

    reg, engine, (lhs, r1, r2), cands, _, (U, V, W, z, y, x) = _bourbaki(names)
    res = prove_standard_metric_invariance(U, z, V, y, W, x, registry=reg)
    assert res.status == "UNVERIFIED", res.summary()  # the (9.15) records are hand-built (declared)
    assert any(s.rule.startswith("theorem zero combination") for s in res.chain.steps)
    sol = solve_zero_span(_bourbaki_nf(engine, reg, Sum(lhs, Neg(Sum(r1, r2)))), cands)
    assert sol.closes and [(x_, c.label) for x_, c in sol.coefficients] == [(F(-1), "(9.15) 4")]


def _bourbaki_nf(engine, reg, e):
    from jacopy.packages.generalized.bourbaki_precalculus import _normalize

    return _normalize(engine, e, reg)


def _bourbaki_twins(lhs, r1, r2, cands, wrong):
    """(goal, candidates) pairs that are false or not covered: sign, coefficient, a missing candidate, a wrong
    candidate."""
    true = Sum(lhs, Neg(Sum(r1, r2)))
    two = Integer(2)
    out = [
        ("sign of the left side", Sum(Neg(lhs), Neg(Sum(r1, r2))), cands),
        ("sign of the first right term", Sum(lhs, r1, Neg(r2)), cands),
        ("sign of the second right term", Sum(lhs, Neg(r1), r2), cands),
        ("coefficient 2 on the left side", Sum(Product(two, lhs), Neg(Sum(r1, r2))), cands),
        ("coefficient 2 on the first right term", Sum(lhs, Neg(Product(two, r1)), Neg(r2)), cands),
        ("coefficient 2 on the second right term", Sum(lhs, Neg(r1), Neg(Product(two, r2))), cands),
        ("the first right term dropped", Sum(lhs, Neg(r2)), cands),
        ("the second right term dropped", Sum(lhs, Neg(r1)), cands),
        ("the needed candidate missing", true, [c for c in cands if c.label != "(9.15) 4"]),
        ("no candidate", true, []),
        ("wrong candidates only", true, wrong),
        ("wrong candidates and the unused ones", true, wrong + cands[:4]),
    ]
    return out


@pytest.mark.parametrize("names", NAMINGS)
def test_bourbaki_wrong_twins_never_close(names):
    reg, engine, (lhs, r1, r2), cands, wrong, _ = _bourbaki(names)
    for what, goal, cs in _bourbaki_twins(lhs, r1, r2, cands, wrong):
        res, sol = prove_zero_by_span(goal, cs, engine=engine, registry=reg)
        assert res.status == "RESIDUAL", (what, res.status)
        assert not sol.closes, what


# ---------------------------------------------------------------------------------------------- #
# θ-Jacobi (B02 #8): the regression that started it; slow                                       #
# ---------------------------------------------------------------------------------------------- #


@pytest.mark.skipif(not os.environ.get("JACOPY_RUN_SLOW"), reason="~10 min per naming; set JACOPY_RUN_SLOW=1")
@pytest.mark.parametrize("names", [NAMINGS[0], NAMINGS[2]])
def test_theta_jacobi_one_verdict_under_renaming(names):
    from jacopy.packages.generalized.poisson_generalized import poisson_base, prove_theta_jacobi

    reg = PropertyRegistry()
    _, h = functions("f h", registry=reg)
    om, et, ze = forms(names[0], degree=1)
    U, V, W = vector_fields(names[1])
    (X,) = vector_fields(names[2])
    results = prove_theta_jacobi(poisson_base(), U, om, V, et, W, ze, h, X, registry=reg)
    # the cited declared-FI instance records are hand-built: UNVERIFIED (as declared), in every naming
    assert [r.status for r in results] == ["UNVERIFIED", "UNVERIFIED"], [r.summary() for r in results]
    assert all(any(s.rule.startswith("theorem zero combination") for s in r.chain.steps) for r in results)
