"""A step records every free index name it mentions (K-SAG F26-T fix round 10b, item 1; the acceptance audit of
fix round 10, finding K1).

A step ``before = after`` mentions free index names; of each it is either a SCHEMA (it holds for every value: it
may be used under a sum over the name, and a claim proved through it is a claim "for every value"), an equality
under a REQUIREMENT of the name ("an index of the frame e"), or a FACT ABOUT THAT ONE NAME (no record: a binder
would capture it). "A fact about one name" is right only where the producer examined the name and found no
schema. A name the producer's own equality does not mention is merely carried along, and the step is a schema in
it:

* the step of a whole expression that restates a rewrite made at one of its sites — the name stands in the
  context the rewrite leaves as it is;
* a step replayed at a site of the running expression, when the replay collects what a chain states;
* a rule fired on a site whose caller nodes were replaced by typed placeholders — the name stands inside a
  node the rule never held.

One function derives the record from the step's expression (:func:`jacopy.core.index.step_record`). The firing
gate examines every name of its own site by a trial on fresh names; when the rule is no schema in all of them
together it keeps those it is a schema in, instead of none.

Before, a lemma about two free index names proved by the default ``prove`` could not be cited, not even for its
own claim: the whole-expression step of the first contraction mentioned the second name with no record, the
second step stated a hypothesis about it, and "a hypothesis about a name the claim is a one-name fact about" is
no usable record.
"""

from __future__ import annotations

import pytest

import jacopy
import jacopy.packages.metric_affine as MA
from jacopy.algebra.derivation import Act
from jacopy.central.objects import functions
from jacopy.central.objects.bundle import Bundle, TangentBundle
from jacopy.central.objects.frame import FrameIndex, frame, kronecker_delta
from jacopy.core.binding import BoundVar, free_vars
from jacopy.core.expr import Integer, Product, Sum
from jacopy.core.index import EMPTY_SCOPE, IndexRequirement, index_names, requirements_among
from jacopy.core.indexed_sum import IndexedSum
from jacopy.core.registry import PropertyRegistry
from jacopy.packages.metric_affine import frame_components
from jacopy.packages.metric_affine.decomposition import (
    BracketFrameDecompositionDefinition,
    ConnectionFrameDecompositionDefinition,
)
from jacopy.proof.chain import ProofChain
from jacopy.proof.expansion import Definition, ExpansionEngine
from jacopy.proof.normalize import normalize
from jacopy.proof.replay import chain_shape
from jacopy.proof.result import prove
from jacopy.proof.strategies import ExpandAndSimplify
from jacopy.proof.theorems import Theorem, TheoremDefinition

_REG = PropertyRegistry()
_FUNCTIONS = functions("f h k l", registry=_REG)
_F, _H, _K, _L = _FUNCTIONS
_EU = frame("e")
_E2 = frame("e", bundle=TangentBundle(dim=2))
_H3 = frame("h", bundle=Bundle("B", dim=3))
_DUMMIES = ("s", "t", "u", "v")

METHODS = {
    "prove": {},
    "eas": {"method": ExpandAndSimplify()},
    "search": {"method": "search", "prefer": "shortest"},
}
NAMES = (("a", "b"), ("a", "b", "c"), ("a", "b", "c", "d"))


def _var(name):
    return BoundVar("index", name)


def _sum(label, rng, body):
    return IndexedSum(FrameIndex(label), rng, body)


def _under(expr, names, rng):
    for name in names:
        expr = _sum(name, rng, expr)
    return expr


def _lemma(names, fr=_EU):
    """``Σ_s δ^s_a e_s(f) + Σ_t δ^t_b e_t(h) + … = e_a(f) + e_b(h) + …``: one contraction per free name."""
    lhs = Sum(*(_sum(dummy, fr, Product(kronecker_delta(dummy, name), Act(fr.field(dummy), fn)))
                for name, dummy, fn in zip(names, _DUMMIES, _FUNCTIONS)))
    rhs = Sum(*(Act(fr.field(name), fn) for name, fn in zip(names, _FUNCTIONS)))
    return lhs, rhs


def _citing(lhs, rhs, chain, *rules):
    """An engine that holds the citation of ``lhs = rhs`` (proved by ``chain``) and ``rules``, nothing else."""
    theorem = Theorem("cited", "a lemma about several free index names", lhs, rhs, chain)
    theorem = theorem.with_structural_requires(registry=_REG)
    assert not theorem.legacy
    citation = TheoremDefinition(theorem)
    engine = ExpansionEngine()
    for rule in rules:
        engine.register(rule)
    engine.register(citation)
    return engine, citation


def _cited_steps(result):
    return [s for s in result.chain if getattr(s, "cites", None) is not None]


def _recorded(step):
    return {r.var for r in requirements_among(step.registry_facts)}


def _names(*exprs):
    out: set = set()
    for e in exprs:
        out |= set(index_names(free_vars(e)))
    return out


# --------------------------------------------------------------------- #
# The whole-expression step                                             #
# --------------------------------------------------------------------- #


@pytest.mark.parametrize("names", NAMES, ids="".join)
def test_every_step_of_a_default_proof_records_every_free_name_it_mentions(names):
    lhs, rhs = _lemma(names)
    result = prove(lhs, rhs, engine=MA.metric_affine_engine(registry=_REG), registry=_REG)
    assert result.status == "CLOSED"
    for step in result.chain:
        assert _names(step.before, step.after) <= _recorded(step), (step.rule, str(step.before))


def test_the_step_of_a_whole_expression_is_a_schema_in_a_name_of_the_context_only():
    """``Σ_s δ^s_a e_s(f) + Σ_t δ^t_b e_t(h) → e_a(f) + Σ_t …``: the contraction is about ``a`` (a hypothesis: an
    index of the frame); ``b`` stands in the term it leaves alone."""
    lhs, rhs = _lemma(("a", "b"))
    result = prove(lhs, rhs, engine=MA.metric_affine_engine(registry=_REG), registry=_REG)
    first = result.chain.steps[0]
    record = requirements_among(first.registry_facts)
    about_b = [r for r in record if r.var == _var("b")]
    about_a = [r for r in record if r.var == _var("a")]
    assert about_b == [IndexRequirement(_var("b"), None)]
    assert about_a and all(r.hypothesis for r in about_a)


@pytest.mark.parametrize("where", ["claim", "under one", "under all"])
@pytest.mark.parametrize("method", list(METHODS))
@pytest.mark.parametrize("names", NAMES, ids="".join)
def test_a_lemma_about_several_free_names_is_cited(names, method, where):
    lhs, rhs = _lemma(names)
    lemma = prove(lhs, rhs, engine=MA.metric_affine_engine(registry=_REG), registry=_REG, **METHODS[method])
    assert lemma.status == "CLOSED"
    engine, citation = _citing(lhs, rhs, lemma.chain)
    assert citation.recorded_equality()[0] is not None
    bound = {"claim": (), "under one": names[-1:], "under all": names}[where]
    result = prove(_under(lhs, bound, _EU), _under(rhs, bound, _EU), engine=engine, registry=_REG)
    assert result.status == "CLOSED"
    assert len(_cited_steps(result)) == 1


@pytest.mark.parametrize("method", list(METHODS))
@pytest.mark.parametrize("names", NAMES, ids="".join)
def test_the_false_twins_of_a_cited_lemma_stay_open(names, method):
    """The record lets a sum over the lemma's own frame bind a name, nothing more: the claim does not become
    ``lhs = 0``, and a sum over the indices of another bundle's frame or over positions the frame does not have
    binds none of its names."""
    lhs, rhs = _lemma(names, _E2)
    lemma = prove(lhs, rhs, engine=MA.metric_affine_engine(registry=_REG), registry=_REG, **METHODS[method])
    assert lemma.status == "CLOSED"
    engine, _ = _citing(lhs, rhs, lemma.chain)
    assert prove(lhs, Integer(0), engine=engine, registry=_REG).status != "CLOSED"
    for rng in (_H3, (1, 2, 3), _EU):
        for bound in (names[:1], names):
            result = prove(_under(lhs, bound, rng), _under(rhs, bound, rng), engine=engine, registry=_REG)
            assert result.status != "CLOSED", (rng, bound)


# --------------------------------------------------------------------- #
# The library's own goals about several names                           #
# --------------------------------------------------------------------- #


def _library_goal(which):
    reg = PropertyRegistry()
    nabla, fr = jacopy.connection(), jacopy.frame("e")
    if which == "torsion":
        own = frame_components.prove_torsion_components(nabla, fr, "a", "b", "c", registry=reg)
        names = ("a", "b", "c")
    elif which == "curvature":
        own = frame_components.prove_curvature_components(nabla, fr, "a", "b", "c", "d", registry=reg)
        names = ("a", "b", "c", "d")
    else:
        own = frame_components.prove_ricci_scalar_components(nabla, fr, MA.metric(), registry=reg)
        names = ()
    return reg, nabla, fr, own, names


@pytest.mark.parametrize("which, how", [
    ("torsion", "as the library proves it"), ("torsion", "by the default prove"),
    ("curvature", "as the library proves it"), ("curvature", "by the default prove"),
    ("ricci scalar", "as the library proves it"),  # the default prove leaves this goal open: there is no lemma
])
def test_a_library_goal_about_several_names_is_cited(which, how):
    """The torsion, curvature and Ricci-scalar component formulas, made theorems and cited by an engine that
    holds the citation and the two declared frame-decomposition rules the records require (they match nothing
    written in the goals): the claim, and the claim under sums over its free names. The library proves them by
    ``ExpandAndSimplify`` (local steps: cited before this round too); the default ``prove`` builds steps of the
    whole expression, the form the finding was about."""
    reg, nabla, fr, own, names = _library_goal(which)
    lhs, rhs = own.goal.lhs, own.goal.rhs
    assert own.status == "CLOSED"
    if how == "by the default prove":
        engine = MA.metric_affine_engine(registry=reg, decompositions=((nabla, fr),))
        own = prove(lhs, rhs, engine=engine, registry=reg)
        assert own.status == "CLOSED"
    theorem = Theorem(which, which, lhs, rhs, own.chain).with_structural_requires(registry=reg)
    citing = ExpansionEngine()
    citing.register(ConnectionFrameDecompositionDefinition(nabla, fr))
    citing.register(BracketFrameDecompositionDefinition(fr))
    citing.register(TheoremDefinition(theorem))
    for bound in ((), names[:1], names):
        result = prove(_under(lhs, bound, fr), _under(rhs, bound, fr), engine=citing, registry=reg)
        assert result.status == "CLOSED", bound
        assert len(_cited_steps(result)) == 1
    assert prove(lhs, Integer(0), engine=citing, registry=reg).status != "CLOSED"


# --------------------------------------------------------------------- #
# The replay of a step at a site of the running expression              #
# --------------------------------------------------------------------- #


def _local_contraction():
    """``e_b(h) + Σ_s δ^s_c e_s(f)`` and the engine's LOCAL step ``Σ_s δ^s_c e_s(f) → e_c(f)`` (no step of the
    whole expression, no pass step)."""
    lhs = Sum(Act(_EU.field("b"), _H), _sum("s", _EU, Product(kronecker_delta("s", "c"), Act(_EU.field("s"), _F))))
    rhs, step, _scope = MA.metric_affine_engine(registry=_REG).expand_site(lhs)
    assert step.before != lhs and _var("b") not in free_vars(step.before)
    return lhs, rhs, step


def test_a_step_replayed_at_a_site_states_the_names_of_its_context():
    lhs, rhs, step = _local_contraction()
    shape = chain_shape(lhs, rhs, [step], claim=True)
    assert shape.ok
    assert IndexRequirement(_var("b"), None) in shape.claim
    assert [r for r in shape.claim if r.var == _var("c")] == [IndexRequirement(_var("c"), _EU)]


@pytest.mark.parametrize("bound", [(), ("c",), ("b",), ("c", "b")], ids=lambda b: "".join(b) or "claim")
def test_a_chain_of_a_local_step_is_cited_under_a_sum_over_a_context_name(bound):
    lhs, rhs, step = _local_contraction()
    engine, _ = _citing(lhs, rhs, ProofChain([step]))
    result = prove(_under(lhs, bound, _EU), _under(rhs, bound, _EU), engine=engine, registry=_REG)
    assert result.status == "CLOSED"
    assert len(_cited_steps(result)) == 1
    assert prove(_under(lhs, ("c",), _H3), _under(rhs, ("c",), _H3), engine=engine, registry=_REG).status != "CLOSED"
    assert prove(lhs, Integer(0), engine=engine, registry=_REG).status != "CLOSED"


def test_an_applied_equality_states_nothing_of_the_names_of_its_argument():
    """Only an OBJECT equality is the equality of a larger expression by congruence. An applied equality
    ``X = Y on the algebra generated by Γ^a_bc`` rewrites ``X(Γ^a_bc)``; the argument is not a context it holds
    in for every value of ``a``, ``b``, ``c`` — it holds on that one algebra — so its replay states nothing of
    those names, and the claim ``X(Γ^a_bc) = Y(Γ^a_bc)`` has no schema record of them."""
    from jacopy.central.objects import vector_fields
    from jacopy.proof.step import ProofStep
    from jacopy.proof.validity import GeneratedSubalgebra, OnDomain

    x, y = vector_fields("X Y")
    gamma = frame_components.connection_coefficient(jacopy.connection(), _EU, "a", "b", "c")
    applied = ProofStep(x, y, rule="agreement on a generator", validity=OnDomain(GeneratedSubalgebra([gamma])))
    shape = chain_shape(Act(x, gamma), Act(y, gamma), [applied], claim=True)
    assert shape.ok
    assert shape.claim == ()


# --------------------------------------------------------------------- #
# A firing on an abstract site                                          #
# --------------------------------------------------------------------- #


class _CallerSum(Sum):
    """A caller's subclass of a concrete library class: below a rule's site it is a typed placeholder."""


def test_a_firing_on_an_abstract_site_records_the_names_inside_the_callers_nodes():
    def site(node):
        return _sum("s", _EU, Product(kronecker_delta("s", "c"), Act(_EU.field("s"), _F), node))

    engine = MA.metric_affine_engine(registry=_REG)
    inside = (Act(_EU.field("b"), _H), _F)
    _, with_caller_node, _ = engine.expand_site(site(_CallerSum(*inside)))
    _, library_twin, _ = engine.expand_site(site(Sum(*inside)))
    assert with_caller_node is not None and library_twin is not None
    assert with_caller_node.rule == library_twin.rule
    assert _recorded(library_twin) == {_var("b"), _var("c")}
    assert _recorded(with_caller_node) == {_var("b"), _var("c")}
    assert set(requirements_among(with_caller_node.registry_facts)) == set(
        requirements_among(library_twin.registry_facts))


# --------------------------------------------------------------------- #
# The gate's trial, name by name                                        #
# --------------------------------------------------------------------- #


class _OneName(Definition):
    """A caller's fact about the ONE literal name ``c``: ``e_c(X) = k·X`` for every ``X``."""

    name = "caller: e_c(X) = k X"

    def matches(self, expr):
        return isinstance(expr, Act) and expr.children[0] == _EU.field("c")

    def rewrite(self, expr):
        return Product(_K, expr.children[1])


class _EitherName(Definition):
    """A caller's rule that fires where the literal name ``b`` OR the literal name ``c`` stands: renaming one of
    them alone it still fires, renaming both it does not."""

    name = "caller: e_x(e_y(f)) = k e_y(f) where x or y is b or c"

    def matches(self, expr):
        if not (isinstance(expr, Act) and isinstance(expr.children[1], Act)):
            return False
        outer, inner = expr.children[0], expr.children[1].children[0]
        return any(field in (outer, inner) for field in (_EU.field("b"), _EU.field("c")))

    def rewrite(self, expr):
        return Product(_K, expr.children[1])


def _fired(rule, expr):
    engine = ExpansionEngine()
    engine.register(rule)
    after, step, _scope = engine.expand_site(expr)
    assert step is not None
    return after, step


def test_a_fact_about_one_name_is_a_schema_in_the_other_names_of_its_site():
    lhs = Act(_EU.field("c"), Act(_EU.field("b"), _F))
    rhs, step = _fired(_OneName(), lhs)
    assert requirements_among(step.registry_facts) == (IndexRequirement(_var("b"), None),)
    assert chain_shape(lhs, rhs, [step]).ok
    assert chain_shape(_under(lhs, ("b",), _EU), _under(rhs, ("b",), _EU), [step]).ok
    # the fact is about the one name c: no sum binds it
    assert not chain_shape(_under(lhs, ("c",), _EU), _under(rhs, ("c",), _EU), [step]).ok
    assert not chain_shape(_under(lhs, ("c", "b"), _EU), _under(rhs, ("c", "b"), _EU), [step]).ok


def test_the_names_recorded_passed_one_trial_together():
    """A rule that is a schema in ``b`` alone and in ``c`` alone but not in both is recorded as a schema in one
    of them — never in both: what is recorded was tried together."""
    lhs = Act(_EU.field("c"), Act(_EU.field("b"), _F))
    rhs, step = _fired(_EitherName(), lhs)
    assert requirements_among(step.registry_facts) == (IndexRequirement(_var("b"), None),)
    assert chain_shape(_under(lhs, ("b",), _EU), _under(rhs, ("b",), _EU), [step]).ok
    assert not chain_shape(_under(lhs, ("c",), _EU), _under(rhs, ("c",), _EU), [step]).ok
    assert not chain_shape(_under(lhs, ("c", "b"), _EU), _under(rhs, ("c", "b"), _EU), [step]).ok


def test_the_whole_step_keeps_a_one_name_fact_a_fact():
    """The context makes a step a schema only in a name the local step does not mention: ``c`` occurs in the
    context AND in the caller's fact about it, so the step of the whole expression has no record of ``c``."""
    engine = ExpansionEngine()
    engine.register(_OneName())
    lhs = Product(Act(_EU.field("d"), _H), Act(_EU.field("c"), Act(_EU.field("b"), _F)), Act(_H3.field("c"), _H))
    chain = normalize(engine, lhs, _REG, whole_steps=True, record=True).chain
    whole = [s for s in chain if s.rule.startswith("caller:")]
    assert len(whole) == 1
    step = whole[0]
    assert step.before == lhs and step.children[0].before != lhs  # the step of the whole expression
    assert _var("c") in _names(step.before, step.after)
    assert _recorded(step) == {_var("b"), _var("d")}


# --------------------------------------------------------------------- #
# The one derivation                                                    #
# --------------------------------------------------------------------- #


def test_the_record_derived_from_a_step_lists_the_other_names_in_their_order():
    from jacopy.core.index import step_record

    free = frozenset(_var(n) for n in ("d", "a", "c", "b")) | {BoundVar("atom", _F)}
    stated = (IndexRequirement(_var("c"), _EU),)
    assert step_record(free, stated, about={_var("c"), _var("d")}) == stated + (
        IndexRequirement(_var("a"), None), IndexRequirement(_var("b"), None))
    assert step_record(free) == tuple(IndexRequirement(_var(n), None) for n in "abcd")
    assert step_record(free, about=free) == ()


def test_an_equality_used_inside_a_larger_one_is_a_schema_in_the_context_names_only():
    from jacopy.core.index import restated

    local, whole = frozenset({_var("c")}), frozenset({_var("b"), _var("c")})
    # the local equality mentions c with no record: a fact about c, also in the larger step
    assert restated((), EMPTY_SCOPE, local, whole) == (IndexRequirement(_var("b"), None),)
    hypothesis = IndexRequirement(_var("c"), _EU)
    assert restated((hypothesis,), EMPTY_SCOPE, local, whole) == (hypothesis, IndexRequirement(_var("b"), None))
