"""A position of a frame whose rank is not declared is an index under a recorded requirement (K-SAG F26-T fix
round 9, the chef's ruling on the round's open point (a)).

``Σ_{s∈e} δ^s_2 e_s = e_2`` on ``jacopy.frame("e")`` (a frame of TM: no rank declared) holds exactly when 2 is one of
the frame's positions, that is when the rank is at least ``2 − index_base + 1``. The round first answered "unknown"
and left the statement open; measured, that cost a user who writes integer labels on such a frame 32 true rows of
the index table. The membership judgment now answers "in" under the REQUIREMENT "2 is an index of the frame e", as it
does for a free name: the step records it, the result lists it under ``requires`` (kind ``index``) and is not
"assumption-free", and a replay or a citation carries it. A position below the frame's base is in no frame; on a
frame of declared rank the answer is decided and nothing is required.
"""

from __future__ import annotations

import pickle

import jacopy
import jacopy.packages.metric_affine as MA
from jacopy.algebra.derivation import Act
from jacopy.central.objects import functions
from jacopy.central.objects.bundle import TangentBundle
from jacopy.central.objects.frame import FrameIndex, frame, kronecker_delta
from jacopy.core.expr import Integer, Product, Sum
from jacopy.core.indexed_sum import IndexedSum
from jacopy.core.registry import PropertyRegistry
from jacopy.proof import certify
from jacopy.proof.result import Goal, prove
from jacopy.proof.strategies import ExpandAndSimplify
from jacopy.proof.theorems import Theorem, TheoremDefinition
from jacopy.proof.verifier import show_equal

PATHS = ("prove", "search", "eas", "certify", "show_equal")
_REG = PropertyRegistry()
(_F,) = functions("f", registry=_REG)
_ONE = Integer(1)
_E = frame("e")  # a frame of TM: the rank is not declared
_E1 = frame("e", bundle=TangentBundle(dim=1))
_E2 = frame("e", bundle=TangentBundle(dim=2))


def _engine():
    return MA.metric_affine_engine(registry=_REG)


def _results(lhs, rhs, eng=None):
    """The five paths' results (``None`` where the path raised a library error)."""
    eng = _engine() if eng is None else eng
    out = {}
    for p in PATHS:
        try:
            if p == "prove":
                out[p] = prove(lhs, rhs, engine=eng, registry=_REG)
            elif p == "search":
                out[p] = prove(lhs, rhs, engine=eng, registry=_REG, method="search", prefer="shortest")
            elif p == "eas":
                out[p] = prove(lhs, rhs, engine=eng, registry=_REG, method=ExpandAndSimplify())
            elif p == "certify":
                chain = ExpandAndSimplify().prove(lhs, rhs, registry=_REG, engine=eng)
                out[p] = certify(Goal(lhs, rhs), chain, registry=_REG, engine=eng)
            else:
                out[p] = show_equal(lhs, rhs, engine=eng, registry=_REG)
        except jacopy.errors.JacoPyError:
            out[p] = None
    return out


def _closed(lhs, rhs, eng=None):
    return [p for p, r in _results(lhs, rhs, eng).items() if r is not None and getattr(r, "status", "CLOSED") == "CLOSED"]


def _index_requirements(result):
    return sorted(a.name for a in result.requires if a.kind == "index")


def _sum(label, rng, body):
    return IndexedSum(FrameIndex(label), rng, body)


def test_a_position_from_the_base_on_is_an_index_under_a_requirement():
    lhs = _sum("s", _E, Product(kronecker_delta("s", 2), Act(_E.field("s"), _F)))
    rhs = Act(_E.field(2), _F)
    results = _results(lhs, rhs)
    assert [p for p, r in results.items() if r is not None and getattr(r, "status", "CLOSED") == "CLOSED"] == list(PATHS)
    for path in ("prove", "search", "eas", "certify"):
        (requirement,) = _index_requirements(results[path])
        assert "2 is an index of the frame e" in requirement and "rank" in requirement, (path, requirement)
        assert "assumption-free" not in results[path].summary()
    # the false twin: the contraction gives e_2(f), not e_1(f)
    assert _closed(lhs, Act(_E.field(1), _F)) == []


def test_a_node_with_a_position_below_the_base_is_refused_when_built():
    """Second follow-up, point 12: below its base a frame has no position whatever its rank, so the node is
    refused when it is built — on a frame of undeclared rank by the same clause and message as on one of
    declared rank (it names ``index_base``). Before, ``e_0`` on ``jacopy.frame("e")`` was built and every
    statement about it stayed open without a word: a user who counts from 0 was not told why."""
    import pytest

    from jacopy.central.tangent.anholonomy import anholonomy_coefficient

    g, nabla = MA.metric("g"), jacopy.connection()
    builders = (
        lambda fr, k: fr.field(k), lambda fr, k: fr.dual().field(k),
        lambda fr, k: MA.connection_coefficient(nabla, fr, k, "a", "b"),
        lambda fr, k: MA.connection_coefficient(nabla, fr, "a", "b", k),
        lambda fr, k: MA.inverse_metric_component(g, fr, k, "s"),
        lambda fr, k: anholonomy_coefficient(fr, "a", k, "b"),
    )
    zero_based = frame("e", index_base=0)
    for build in builders:
        for fr, below in ((_E, 0), (_E, -1), (zero_based, -1), (_E2, 0)):
            with pytest.raises(ValueError, match=r"is not an index of the frame 'e'.*index_base") as refused:
                build(fr, below)
            assert f"index_base={fr.index_base}" in str(refused.value)
        build(_E, 1), build(_E, 7), build(zero_based, 0)  # from the base on a frame of undeclared rank holds it
    assert "rank not declared" in str(refused.value) or "rank 2" in str(refused.value)
    kronecker_delta("s", 0), kronecker_delta(0, -1)  # δ carries no frame: it builds (the recorded limit)


def test_a_position_below_the_base_is_in_no_frame():
    assert _closed(_sum("s", _E, kronecker_delta("s", 0)), _ONE) == []
    assert _closed(_sum("s", _E, kronecker_delta("s", -1)), _ONE) == []
    zero_based = frame("e", index_base=0)
    # the first position of a frame is an index of it whatever its rank (a bundle has rank at least 1): no
    # requirement (fix round 10, item 5 (e); before, "its rank is at least 1" was listed as an assumption)
    result = prove(_sum("s", zero_based, kronecker_delta("s", 0)), _ONE, engine=_engine(), registry=_REG)
    assert result.status == "CLOSED" and _index_requirements(result) == []
    result = prove(_sum("s", zero_based, kronecker_delta("s", 1)), _ONE, engine=_engine(), registry=_REG)
    assert result.status == "CLOSED" and len(_index_requirements(result)) == 1
    assert _closed(_sum("s", zero_based, kronecker_delta("s", -1)), _ONE) == []


def test_a_declared_rank_decides_and_requires_nothing():
    inside = prove(_sum("s", _E2, kronecker_delta("s", 2)), _ONE, engine=_engine(), registry=_REG)
    assert inside.status == "CLOSED" and _index_requirements(inside) == []
    assert _closed(_sum("s", _E2, kronecker_delta("s", 3)), _ONE) == []  # beyond the declared rank
    assert _closed(_sum("s", _E1, kronecker_delta("s", 2)), _ONE) == []


def test_two_positions_are_two_requirements():
    # (fix round 10, item 5 (e): the positions were 1 and 3; the first position of a frame needs no requirement
    # any more, so the row uses 2 and 3, and the mixed row below pins that 1 adds none)
    lhs = _sum("s", _E, Sum(kronecker_delta("s", 2), kronecker_delta("s", 3)))
    result = prove(lhs, Integer(2), engine=_engine(), registry=_REG)
    assert result.status == "CLOSED"
    first, second = _index_requirements(result)
    assert first.startswith("2 is an index of the frame e") and second.startswith("3 is an index of the frame e")
    assert _closed(lhs, Integer(2)) == list(PATHS)
    assert _closed(lhs, _ONE) == [] and _closed(lhs, Integer(3)) == []
    mixed = _sum("s", _E, Sum(kronecker_delta("s", 1), kronecker_delta("s", 3)))
    result = prove(mixed, Integer(2), engine=_engine(), registry=_REG)
    assert result.status == "CLOSED"
    (only,) = _index_requirements(result)
    assert only.startswith("3 is an index of the frame e")


def test_an_explicit_range_of_positions_lies_in_the_frame_under_their_requirements():
    inner = _sum("s", _E, kronecker_delta("s", "c"))
    lhs, rhs = _sum("c", (1, 2), inner), _sum("c", (1, 2), _ONE)
    assert _closed(lhs, rhs) == list(PATHS)
    # one requirement, for the position 2 (fix round 10, item 5 (e): the first position needs none; it was 2)
    (only,) = _index_requirements(prove(lhs, rhs, engine=_engine(), registry=_REG))
    assert only.startswith("2 is an index of the frame e")
    wider = prove(_sum("c", (2, 3), inner), _sum("c", (2, 3), _ONE), engine=_engine(), registry=_REG)
    assert wider.status == "CLOSED" and len(_index_requirements(wider)) == 2
    # a position below the base in the range: the range is not inside the frame
    assert _closed(_sum("c", (0, 1), inner), _sum("c", (0, 1), _ONE)) == []
    # and the frame is not inside the range (its rank is not known): the other direction stays open
    other = _sum("c", _E, _sum("s", (1, 2), kronecker_delta("s", "c")))
    assert _closed(other, _sum("c", _E, _ONE)) == []


def test_the_inverse_metric_contraction_takes_the_same_requirement():
    g = MA.metric("g")
    lhs = _sum("s", _E, Product(MA.inverse_metric_component(g, _E, 2, "s"), g(_E.field("s"), _E.field(2))))
    result = prove(lhs, _ONE, engine=_engine(), registry=_REG)
    assert result.status == "CLOSED" and any(r.startswith("2 is an index") for r in _index_requirements(result))
    assert _closed(lhs, Integer(0)) == []


def test_the_requirement_travels_with_the_step_the_chain_and_the_theorem():
    lhs = _sum("s", _E, kronecker_delta("s", 2))
    proved = prove(lhs, _ONE, engine=_engine(), registry=_REG)
    # the step carries it through a pickle; the chain re-certified lists it again
    chain = pickle.loads(pickle.dumps(proved.chain))
    again = certify(Goal(lhs, _ONE), proved.chain, registry=_REG, engine=_engine())
    assert again.status == "CLOSED" and len(_index_requirements(again)) == 1
    assert any("2 is an index" in str(fact) for step in chain for fact in step.registry_facts)
    # under a sum the step is replayed at an inner site: the requirement is carried to the claim
    outer_l, outer_r = _sum("a", _E, Product(Act(_E.field("a"), _F), lhs)), _sum("a", _E, Act(_E.field("a"), _F))
    under = prove(outer_l, outer_r, engine=_engine(), registry=_REG)
    assert under.status == "CLOSED" and len(_index_requirements(under)) == 1
    # a theorem made of it lists the requirement, and so does the result that cites it
    record = Theorem("position-two", "Σ_s δ^s_2 = 1", lhs, _ONE, proved.chain).with_structural_requires(registry=_REG)
    assert record.chain_replayed and len([a for a in record.requires if a.kind == "index"]) == 1
    citing = jacopy.ExpansionEngine()
    citing.register(TheoremDefinition(record))
    cited = prove(Product(_F, lhs), _F, engine=citing, registry=_REG)
    assert cited.status == "CLOSED" and len(_index_requirements(cited)) == 1


def test_a_frame_of_declared_rank_is_another_frame_and_the_theorem_does_not_reach_it():
    # "2 is an index of e" was required of the frame e of TM; the frame e of TM(dim=1) is another object (a frame's
    # identity holds its bundle, a bundle's its declared rank), where 2 is decided to be no index
    assert _E != _E1 and _sum("s", _E, _ONE) != _sum("s", _E1, _ONE)
    lhs = _sum("s", _E, kronecker_delta("s", 2))
    proved = prove(lhs, _ONE, engine=_engine(), registry=_REG)
    record = Theorem("position-two", "Σ_s δ^s_2 = 1", lhs, _ONE, proved.chain).with_structural_requires(registry=_REG)
    false_goal = _sum("s", _E1, kronecker_delta("s", 2))  # rank 1: the sum is 0
    for eng in (None, "citing"):
        if eng == "citing":
            eng = _engine()
            eng.register(TheoremDefinition(record))
        assert _closed(false_goal, _ONE, eng) == []
    assert certify(Goal(false_goal, _ONE), proved.chain, registry=_REG, engine=_engine()).status != "CLOSED"
