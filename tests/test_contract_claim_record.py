"""The record of a replayed claim says what the use of each step carried (K-SAG F26-T fix round 10c; the
acceptance audit of fix round 10b, findings B1 and B0).

A step is established where it was built — ``Σ_{s∈e} δ^s_c e_s(f) = e_c(f)`` for an index ``c`` of the frame
``e`` — and replayed elsewhere: at a site of a larger expression, under binders. THE scope check
(:func:`jacopy.core.index.usable`) decides whether it may be used there and answers with what the use CARRIES
ON: under ``Σ_{c∈(m)}`` the binder gives ``c`` the value ``m``, so the larger equality holds where ``m`` is an
index of ``e``; under ``Σ_{c∈(1,2,7)}`` with a frame of undeclared rank, where the rank reaches 7.

The kernel's replay hands that answer to the result (``certify`` lists the requirement). The collector of the
claim's ONE record — what a citation of the claim is judged from — did not take it:

* B0: the citation of the claim listed no requirement where the name was free ("assumption-free");
* B1 (since fix round 10b gave every name of the context a schema record): the name the binder's range lists
  was recorded as a SCHEMA — "for every value" — and the citation closed under a sum that gives it values
  outside the frame (``Σ_{t∈(2)} Σ_{c∈(t)} Σ_{s∈e1} δ^s_c = Σ_{t∈(2)} Σ_{c∈(t)} 1``: 0 = 1).

Now the collector records what the scope check answers for the use, as the step of a whole expression is
written (:func:`jacopy.core.index.restated`): what the use carries on, and a schema record only for a context
name the use carries nothing about. Three sets of names throughout: nothing depends on how a name is spelled.
"""

from __future__ import annotations

import pytest

import jacopy.packages.metric_affine as MA
from jacopy.algebra.derivation import Act
from jacopy.central.objects import functions
from jacopy.central.objects.bundle import Bundle, TangentBundle
from jacopy.central.objects.frame import FrameIndex, frame, kronecker_delta
from jacopy.core.binding import BoundVar
from jacopy.core.expr import Integer, Product, Sum
from jacopy.core.index import (
    EMPTY_SCOPE,
    IndexRequirement,
    claim_requirements,
    new_claim,
    restated,
    scope_under,
    state_claim,
    usable,
)
from jacopy.core.indexed_sum import IndexedSum
from jacopy.core.registry import PropertyRegistry
from jacopy.proof import certify
from jacopy.proof.chain import ProofChain
from jacopy.proof.expansion import ExpansionEngine
from jacopy.proof.registry_facts import index_requirements_of
from jacopy.proof.replay import chain_shape
from jacopy.proof.result import Goal, prove
from jacopy.proof.theorems import Theorem, TheoremDefinition

_REG = PropertyRegistry()
_F, _H, _G = functions("f h g", registry=_REG)
_E1 = frame("e", bundle=TangentBundle(dim=1))
_E2 = frame("e", bundle=TangentBundle(dim=2))
_EU = frame("e")
_H3 = frame("h", bundle=Bundle("B", dim=3))

#: (the name the binder binds, the name its range lists, the dummy of the contraction, a name of the context)
NAMES = (("c", "t", "s", "b"), ("a", "m", "u", "z"), ("x", "k", "d", "q"))
_IDS = ["".join(n) for n in NAMES]


def _var(name):
    return BoundVar("index", str(name))


def _sum(label, rng, body):
    return IndexedSum(FrameIndex(label), rng, body)


def _engine():
    return MA.metric_affine_engine(registry=_REG)


def _local(site):
    """The engine's LOCAL step at ``site`` (the root of what it is given)."""
    _after, step, _scope = _engine().expand_site(site)
    assert step is not None and step.before == site
    return step


def _unit(fr, name, dummy):
    """``Σ_{dummy∈fr} δ^dummy_name = 1`` — for an index ``name`` of ``fr`` (a frame of rank 1)."""
    return _sum(dummy, fr, kronecker_delta(dummy, name)), Integer(1)


def _contraction(fr, name, dummy, fn=_F):
    """``Σ_{dummy∈fr} δ^dummy_name e_dummy(fn) = e_name(fn)`` — for an index ``name`` of ``fr``."""
    return _sum(dummy, fr, Product(kronecker_delta(dummy, name), Act(fr.field(dummy), fn))), Act(fr.field(name), fn)


def _citing(lhs, rhs, chain):
    """An engine that holds the citation of ``lhs = rhs`` (proved by ``chain``) and nothing else."""
    theorem = Theorem("cited", "a claim replayed from a local step", lhs, rhs, ProofChain(list(chain)))
    theorem = theorem.with_structural_requires(registry=_REG)
    assert not theorem.legacy
    citation = TheoremDefinition(theorem)
    engine = ExpansionEngine()
    engine.register(citation)
    return engine, citation


def _cite(engine, lhs, rhs):
    return prove(lhs, rhs, engine=engine, registry=_REG)


def _hypotheses(result):
    return set(index_requirements_of(result.requires))


def _listed_unit(names):
    """``Σ_{c∈(t)} Σ_{s∈e1} δ^s_c = Σ_{c∈(t)} 1`` with the local step of the inner sum: true exactly where
    ``t`` is an index of the rank-1 frame."""
    bound, listed, dummy, _ = names
    site, one = _unit(_E1, bound, dummy)
    return _sum(bound, (listed,), site), _sum(bound, (listed,), one), _local(site)


def _listed_contraction(names, fr=_E2):
    """``Σ_{c∈(m)} Σ_{s∈e} δ^s_c e_s(f) = Σ_{c∈(m)} e_c(f)`` with the local step of the inner sum."""
    bound, listed, dummy, _ = names
    site, after = _contraction(fr, bound, dummy)
    return _sum(bound, (listed,), site), _sum(bound, (listed,), after), _local(site)


# --------------------------------------------------------------------- #
# B1: the name a binder's range lists is no schema                      #
# --------------------------------------------------------------------- #


@pytest.mark.parametrize("names", NAMES, ids=_IDS)
def test_the_claim_records_the_hypothesis_the_use_under_a_binder_carried(names):
    """The local step holds for an index ``c`` of ``e``; under ``Σ_{c∈(t)}`` its use rests on "t is an index
    of e". The replay carries that to the result, and the claim's record states the same — not "a schema in
    t"."""
    listed = _var(names[1])
    for lhs, rhs, step, fr in (_listed_unit(names) + (_E1,), _listed_contraction(names) + (_E2,)):
        shape = chain_shape(lhs, rhs, [step], claim=True)
        assert shape.ok
        assert shape.requires == (IndexRequirement(listed, fr),)
        assert shape.claim == (IndexRequirement(listed, fr),)
        assert IndexRequirement(listed, None) not in shape.claim


@pytest.mark.parametrize("names", NAMES, ids=_IDS)
def test_the_smallest_false_twin_stays_open(names):
    """``Σ_{t∈(2)} Σ_{c∈(t)} Σ_{s∈e1} δ^s_c = Σ_{t∈(2)} Σ_{c∈(t)} 1`` is ``0 = 1`` (2 is no index of a frame
    of rank 1). The citation of the claim does not close it; under ``Σ_{t∈(1)}`` and under a sum over the frame
    itself the claim is true and closes with no assumption."""
    lhs, rhs, step = _listed_unit(names)
    listed = names[1]
    engine, _ = _citing(lhs, rhs, [step])
    for rng in ((2,), (1, 2), (0,), _H3, _E2, None):
        result = _cite(engine, _sum(listed, rng, lhs), _sum(listed, rng, rhs))
        assert result.status != "CLOSED", rng
    for rng in ((1,), _E1):
        result = _cite(engine, _sum(listed, rng, lhs), _sum(listed, rng, rhs))
        assert result.status == "CLOSED", rng
        assert _hypotheses(result) == set()
    assert _cite(engine, lhs, Integer(0)).status != "CLOSED"


@pytest.mark.parametrize("names", NAMES, ids=_IDS)
def test_a_sum_that_leaves_the_frame_does_not_bind_the_listed_name(names):
    """The same for the contraction over a frame of rank 2: positions the frame does not have, another
    bundle's frame and the unrestricted range bind nothing; the frame's own positions do. Every path gives the same verdict (the citation, the kernel's replay of the local step, a
    fresh proof)."""
    lhs, rhs, step = _listed_contraction(names)
    listed = names[1]
    engine, _ = _citing(lhs, rhs, [step])
    for rng in ((1, 2, 3), (7,), (3,), _H3, None):
        under = _sum(listed, rng, lhs), _sum(listed, rng, rhs)
        assert _cite(engine, *under).status != "CLOSED", rng
        assert certify(Goal(*under), ProofChain([step]), engine=_engine(), registry=_REG).status != "CLOSED", rng
        assert prove(*under, engine=_engine(), registry=_REG).status != "CLOSED", rng
    for rng in ((1, 2), (1,), (2,), _E2):
        under = _sum(listed, rng, lhs), _sum(listed, rng, rhs)
        for result in (_cite(engine, *under),
                       certify(Goal(*under), ProofChain([step]), engine=_engine(), registry=_REG),
                       prove(*under, engine=_engine(), registry=_REG)):
            assert result.status == "CLOSED", rng
            assert _hypotheses(result) == set()


def _variants(names):
    """Larger expressions around the same use: ``(lhs, rhs, step, the names the use carries a hypothesis
    about, the context names it is a schema in)``."""
    bound, listed, dummy, other = names
    site, after = _contraction(_E2, bound, dummy)
    step = _local(site)
    inner = "w"  # a fourth name, bound between the listing binder and the site
    yield ("an inner binder between",
           _sum(bound, (listed,), _sum(inner, (1, 2), site)), _sum(bound, (listed,), _sum(inner, (1, 2), after)),
           step, (listed,), ())
    yield ("the listed name bound again below",
           _sum(bound, (listed,), _sum(listed, (1, 2), site)), _sum(bound, (listed,), _sum(listed, (1, 2), after)),
           step, (listed,), ())
    context = Act(_E2.field(other), _H)
    yield ("a context beside the binder",
           Sum(Product(_G, _sum(bound, (listed,), site)), context),
           Sum(Product(_G, _sum(bound, (listed,), after)), context),
           step, (listed,), (other,))
    yield ("two listed names",
           _sum(bound, (listed, other), site), _sum(bound, (listed, other), after),
           step, (listed, other), ())


@pytest.mark.parametrize("names", NAMES, ids=_IDS)
def test_the_record_is_the_same_in_a_larger_expression(names):
    for tag, lhs, rhs, step, carried, schema in _variants(names):
        shape = chain_shape(lhs, rhs, [step], claim=True)
        assert shape.ok, tag
        expected = {IndexRequirement(_var(n), _E2) for n in carried} | {IndexRequirement(_var(n), None) for n in schema}
        assert set(shape.claim) == expected, tag
        engine, _ = _citing(lhs, rhs, [step])
        own = _cite(engine, lhs, rhs)
        assert own.status == "CLOSED", tag
        assert _hypotheses(own) == {IndexRequirement(_var(n), _E2) for n in carried}, tag
        first = carried[0]
        for rng in ((1, 2, 3), (3,), _H3, None):
            assert _cite(engine, _sum(first, rng, lhs), _sum(first, rng, rhs)).status != "CLOSED", (tag, rng)
        inside = _cite(engine, _sum(first, (1, 2), lhs), _sum(first, (1, 2), rhs))
        assert inside.status == "CLOSED", tag
        assert _hypotheses(inside) == {IndexRequirement(_var(n), _E2) for n in carried[1:]}, tag
        for name in schema:  # a name of the context alone: bound by any sum, the hypothesis stays
            under = _cite(engine, _sum(name, _H3, lhs), _sum(name, _H3, rhs))
            assert under.status == "CLOSED", (tag, name)
            assert _hypotheses(under) == {IndexRequirement(_var(n), _E2) for n in carried}, (tag, name)


@pytest.mark.parametrize("names", NAMES, ids=_IDS)
def test_every_step_of_a_chain_is_asked(names):
    """Two local steps: the first carries a hypothesis about the listed name and has the other name in its
    context; the second is about that other name and has the listed name in its context. The claim holds for
    the values BOTH allow: neither name is a schema."""
    bound, listed, dummy, other = names
    site, after = _contraction(_E2, bound, dummy)
    site2, after2 = _contraction(_E2, other, "w", _H)
    lhs = Sum(_sum(bound, (listed,), site), site2)
    rhs = Sum(_sum(bound, (listed,), after), after2)
    chain = [_local(site), _local(site2)]
    shape = chain_shape(lhs, rhs, chain, claim=True)
    assert shape.ok
    assert set(shape.claim) == {IndexRequirement(_var(listed), _E2), IndexRequirement(_var(listed), None),
                                IndexRequirement(_var(other), _E2), IndexRequirement(_var(other), None)}
    engine, _ = _citing(lhs, rhs, chain)
    assert _hypotheses(_cite(engine, lhs, rhs)) == {IndexRequirement(_var(listed), _E2),
                                                    IndexRequirement(_var(other), _E2)}
    for name in (listed, other):
        for rng in ((1, 2, 3), _H3, None):
            assert _cite(engine, _sum(name, rng, lhs), _sum(name, rng, rhs)).status != "CLOSED", (name, rng)
    both = _cite(engine, _sum(listed, (1, 2), _sum(other, _E2, lhs)), _sum(listed, (1, 2), _sum(other, _E2, rhs)))
    assert both.status == "CLOSED"
    assert _hypotheses(both) == set()


# --------------------------------------------------------------------- #
# B0: the citation states what the claim rests on                       #
# --------------------------------------------------------------------- #


@pytest.mark.parametrize("names", NAMES, ids=_IDS)
def test_the_citation_of_the_claim_lists_the_hypothesis_about_the_listed_name(names):
    listed = _var(names[1])
    for lhs, rhs, step, fr in (_listed_unit(names) + (_E1,), _listed_contraction(names) + (_E2,)):
        engine, citation = _citing(lhs, rhs, [step])
        assert citation.recorded_equality()[0] == (IndexRequirement(listed, fr),)
        own = _cite(engine, lhs, rhs)
        assert own.status == "CLOSED"
        assert _hypotheses(own) == {IndexRequirement(listed, fr)}
        assert "assumption-free" not in str(own)
        assert _hypotheses(own) == _hypotheses(certify(Goal(lhs, rhs), ProofChain([step]), engine=_engine(),
                                                       registry=_REG))


@pytest.mark.parametrize("names", NAMES, ids=_IDS)
def test_the_citation_lists_the_positions_a_frame_of_undeclared_rank_must_reach(names):
    """``Σ_{c∈(1,2,7)} Σ_s δ^s_c e_s(f) = Σ_{c∈(1,2,7)} e_c(f)`` over a frame of undeclared rank rests on "its
    rank is at least 7" (and "at least 2"): the kernel's replay says so, and so does the citation — also under
    a sum over a name of the context, which has nothing to do with the frame's rank."""
    bound, _listed, dummy, other = names
    site, after = _contraction(_EU, bound, dummy)
    step = _local(site)
    rank = {IndexRequirement(_var(2), _EU), IndexRequirement(_var(7), _EU)}
    lhs, rhs = _sum(bound, (1, 2, 7), site), _sum(bound, (1, 2, 7), after)
    shape = chain_shape(lhs, rhs, [step], claim=True)
    assert set(shape.requires) == rank
    assert set(shape.claim) == rank
    engine, _ = _citing(lhs, rhs, [step])
    own = _cite(engine, lhs, rhs)
    assert own.status == "CLOSED"
    assert _hypotheses(own) == rank
    assert "assumption-free" not in str(own)
    assert _cite(engine, lhs, Integer(0)).status != "CLOSED"

    context = Act(_EU.field(other), _H)
    lhs2, rhs2 = Sum(context, lhs), Sum(context, rhs)
    shape = chain_shape(lhs2, rhs2, [step], claim=True)
    assert set(shape.claim) == rank | {IndexRequirement(_var(other), None)}
    engine, _ = _citing(lhs2, rhs2, [step])
    for rng in (_H3, _EU, (1, 2, 3)):
        under = _cite(engine, _sum(other, rng, lhs2), _sum(other, rng, rhs2))
        assert under.status == "CLOSED", rng
        assert _hypotheses(under) == rank, rng


# --------------------------------------------------------------------- #
# What stays as it was                                                  #
# --------------------------------------------------------------------- #


@pytest.mark.parametrize("names", NAMES, ids=_IDS)
def test_a_name_the_step_was_built_for_every_value_of_stays_a_schema(names):
    """``Σ_{a∈(c)} f = f`` holds for every ``c`` (a set of one label has one element). Under ``Σ_{c∈(m)}`` its
    use carries nothing about ``m``, and the claim is a schema in ``m``: any sum binds it."""
    bound, listed, dummy, _ = names
    site = _sum(dummy, (bound,), _F)
    step = _local(site)
    assert step.after == _F
    lhs, rhs = _sum(bound, (listed,), site), _sum(bound, (listed,), _F)
    shape = chain_shape(lhs, rhs, [step], claim=True)
    assert shape.ok and shape.requires == ()
    assert shape.claim == (IndexRequirement(_var(listed), None),)
    engine, _ = _citing(lhs, rhs, [step])
    for rng in ((1, 2, 3), _H3, _EU, None):
        result = _cite(engine, _sum(listed, rng, lhs), _sum(listed, rng, rhs))
        assert result.status == "CLOSED", rng
        assert _hypotheses(result) == set()


@pytest.mark.parametrize("names", NAMES, ids=_IDS)
def test_a_free_name_of_the_step_keeps_its_own_requirement(names):
    """No binder: ``e_b(h) + Σ_s δ^s_c e_s(f) = e_b(h) + e_c(f)``. The claim is about an index ``c`` of the
    frame and a schema in the context name ``b``, as before."""
    bound, _listed, dummy, other = names
    site, after = _contraction(_E2, bound, dummy)
    context = Act(_E2.field(other), _H)
    lhs, rhs = Sum(context, site), Sum(context, after)
    shape = chain_shape(lhs, rhs, [_local(site)], claim=True)
    assert shape.claim == (IndexRequirement(_var(bound), _E2), IndexRequirement(_var(other), None))
    engine, _ = _citing(lhs, rhs, [_local(site)])
    assert _hypotheses(_cite(engine, lhs, rhs)) == {IndexRequirement(_var(bound), _E2)}
    assert _cite(engine, _sum(bound, _E2, lhs), _sum(bound, _E2, rhs)).status == "CLOSED"
    assert _cite(engine, _sum(other, _H3, lhs), _sum(other, _H3, rhs)).status == "CLOSED"
    for rng in ((3,), _H3, None):
        assert _cite(engine, _sum(bound, rng, lhs), _sum(bound, rng, rhs)).status != "CLOSED", rng


# --------------------------------------------------------------------- #
# The collector                                                         #
# --------------------------------------------------------------------- #


def _under(name, rng):
    """The scope of a site under one sum over ``name`` ranging in ``rng``."""
    return scope_under((_sum(name, rng, _F),))


def _uses(names):
    """Uses of a recorded equality: ``(requirements, scope, free variables, free variables of the whole)``."""
    bound, listed, _dummy, other = (_var(n) for n in names)
    about_bound = (IndexRequirement(bound, _E2),)
    yield about_bound, _under(names[0], (names[1],)), {bound}, {listed}
    yield about_bound, _under(names[0], (names[1],)), {bound}, {listed, other}
    yield about_bound, _under(names[0], (names[1], names[3])), {bound}, {listed, other}
    yield (IndexRequirement(bound, _EU),), _under(names[0], (1, 2, 7)), {bound}, {other}
    yield about_bound, _under(names[0], _E2), {bound}, {other}
    yield about_bound, EMPTY_SCOPE, {bound}, {bound, other}
    yield (IndexRequirement(bound, None),), _under(names[0], (names[1],)), {bound}, {listed}


@pytest.mark.parametrize("names", NAMES, ids=_IDS)
def test_the_collector_states_what_the_scope_check_answers(names):
    """One derivation for the step that is WRITTEN for a whole expression (:func:`restated`) and for the step
    that is READ at a site of one (:func:`state_claim`): what the use carries on, then the context names the
    use carries nothing about."""
    for requirements, scope, free, whole in _uses(names):
        carried = usable(requirements, scope, free)
        assert carried is not None
        claim = new_claim()
        state_claim(claim, requirements, scope, frozenset(free), frozenset(whole))
        assert claim_requirements(claim) == restated(requirements, scope, frozenset(free), frozenset(whole))
        assert set(carried) <= set(claim_requirements(claim))
        root = new_claim()  # the step restates the whole running expression: no context
        state_claim(root, requirements, scope, frozenset(free))
        assert claim_requirements(root) == carried


@pytest.mark.parametrize("names", NAMES, ids=_IDS)
def test_the_hypothesis_a_binders_range_rests_on_enters_the_collector(names):
    bound, listed = _var(names[0]), _var(names[1])
    claim = new_claim()
    state_claim(claim, (IndexRequirement(bound, _E2),), _under(names[0], (names[1],)), frozenset({bound}),
                frozenset({listed}))
    assert claim_requirements(claim) == (IndexRequirement(listed, _E2),)
    assert claim["facts"] == set()


@pytest.mark.parametrize("names", NAMES, ids=_IDS)
def test_a_use_the_scope_check_refuses_states_no_claim(names):
    """A step about an index of the rank-2 frame, under a sum over a position the frame does not have: no use,
    so no record — whoever hands it to the collector."""
    bound = _var(names[0])
    requirements, scope = (IndexRequirement(bound, _E2),), _under(names[0], (3,))
    assert usable(requirements, scope, frozenset({bound})) is None
    claim = new_claim()
    state_claim(claim, requirements, scope, frozenset({bound}), frozenset())
    assert claim_requirements(claim) is None


@pytest.mark.parametrize("names", NAMES, ids=_IDS)
def test_a_one_name_fact_under_a_carried_hypothesis_is_no_record(names):
    """The step mentions the listed name itself with no record (a fact about that one name) AND its use
    carries a hypothesis about it: the claim holds for one name under a hypothesis — no usable record."""
    bound, listed = _var(names[0]), _var(names[1])
    claim = new_claim()
    state_claim(claim, (IndexRequirement(bound, _E2),), _under(names[0], (names[1],)), frozenset({bound, listed}),
                frozenset({listed}))
    assert claim["facts"] == {listed}
    assert claim_requirements(claim) is None
