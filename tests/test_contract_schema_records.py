"""Every library step records whether it is a schema in the index names it mentions (K-SAG F26-T fix round 10,
item 2; gate r10 findings K1 M-1, M-2, M-3).

A step of a chain is an equality between two expressions; a free index name ``c`` in it is a variable. The step
may be used under a sum over ``c``, and a claim proved through it may be cited as a statement "for every c", only
when the step holds for every value of ``c``: when it is a SCHEMA in ``c``. The firing gate records that for a
rule's firing (it tries the rule on a fresh name). A normalization pass (the product rule, the canonical form) is
a schema in every index name: its code does not read a label, it meets a name only through node equality and the
structural order (a choice between two spellings equal for every value) and through a registry answer about an
expression that carries the name, which the step records. So a pass step says so too, except for a name that
occurs in the subject of a declaration the pass read.

A requirement a binder made ("c takes its values in the frame e", recorded by a step made under ``Σ_{c∈e}``) is the
hypothesis "c is an index of the frame e" of the same step read for a free ``c``.
"""

from __future__ import annotations

import jacopy
import jacopy.packages.metric_affine as MA
from jacopy.algebra.derivation import Act
from jacopy.central.objects import functions
from jacopy.central.objects.bundle import Bundle, TangentBundle
from jacopy.central.objects.frame import FrameIndex, frame, kronecker_delta
from jacopy.core.binding import BoundVar
from jacopy.core.expr import Integer, Product, Sum
from jacopy.core.index import requirements_among
from jacopy.core.indexed_sum import IndexedSum
from jacopy.core.registry import PropertyRegistry
from jacopy.proof import certify
from jacopy.proof.chain import ProofChain
from jacopy.proof.expansion import ExpansionEngine
from jacopy.proof.result import Goal, prove
from jacopy.proof.strategies import ExpandAndSimplify
from jacopy.proof.theorems import Theorem, TheoremBook, TheoremDefinition, cite
from jacopy.proof.verifier import show_equal

PATHS = ("prove", "search", "eas", "certify", "show_equal")
_REG = PropertyRegistry()
_F, _H, _K = functions("f h k", registry=_REG)
_ONE = Integer(1)
_E2 = frame("e", bundle=TangentBundle(dim=2))
_EU = frame("e")
_H3 = frame("h", bundle=Bundle("B", dim=3))
_C = BoundVar("index", "c")


def _engine():
    return MA.metric_affine_engine(registry=_REG)


def _closed(lhs, rhs, eng):
    out = []
    for p in PATHS:
        try:
            if p == "prove":
                res = prove(lhs, rhs, engine=eng, registry=_REG)
            elif p == "search":
                res = prove(lhs, rhs, engine=eng, registry=_REG, method="search", prefer="shortest")
            elif p == "eas":
                res = prove(lhs, rhs, engine=eng, registry=_REG, method=ExpandAndSimplify())
            elif p == "certify":
                chain = ExpandAndSimplify().prove(lhs, rhs, registry=_REG, engine=eng)
                res = certify(Goal(lhs, rhs), chain, registry=_REG, engine=eng)
            else:
                res = show_equal(lhs, rhs, engine=eng, registry=_REG)
        except jacopy.errors.JacoPyError:
            continue
        if getattr(res, "status", "CLOSED") == "CLOSED":
            out.append(p)
    return out


def _sum(label, rng, body):
    return IndexedSum(FrameIndex(label), rng, body)


def _index_requirements(result):
    return [a.name for a in result.requires if a.kind == "index"]


def _leibniz(fr):
    """``Σ_s δ^s_c e_s(f·h) = e_c(f)·h + f·e_c(h)``: an index step and two normalization steps that mention c."""
    ec = fr.field("c")
    lhs = _sum("s", fr, Product(kronecker_delta("s", "c"), Act(fr.field("s"), Product(_F, _H))))
    return lhs, Sum(Product(Act(ec, _F), _H), Product(_F, Act(ec, _H)))


def _citing(theorem, how):
    eng = ExpansionEngine()
    if how == "definition":
        eng.register(TheoremDefinition(theorem))
    else:
        book = TheoremBook()
        book.add(theorem)
        cite(eng, book, theorem.name)
    return eng


def test_a_pass_step_records_that_it_is_a_schema_in_the_index_names_it_mentions():
    lhs, rhs = _leibniz(_E2)
    for method in (None, ExpandAndSimplify()):
        kw = {} if method is None else {"method": method}
        res = prove(lhs, rhs, engine=_engine(), registry=_REG, **kw)
        assert res.status == "CLOSED"
        rules = [s.rule for s in res.chain]
        assert any(r in ("product-rule", "simplify") for r in rules), rules
        for s in res.chain:
            from jacopy.core.binding import free_vars

            if _C in free_vars(s.before) | free_vars(s.after):
                assert any(r.var == _C for r in requirements_among(s.registry_facts)), s.rule


def test_a_theorem_whose_chain_normalizes_is_cited_where_its_index_is_free():
    """Gate r10, K1 M-1: 40 rows closed by the citation alone before fix round 9 and not after it."""
    for fr in (_E2, _EU):
        ec = fr.field("c")
        pure = (_sum("s", fr, Product(kronecker_delta("s", "c"), Act(fr.field("s"), _F))), Act(ec, _F))
        for lhs, rhs in (pure, _leibniz(fr)):
            for method in (None, ExpandAndSimplify()):
                kw = {} if method is None else {"method": method}
                lemma = prove(lhs, rhs, engine=_engine(), registry=_REG, **kw)
                record = Theorem("lemma", "a lemma about a free index", lhs, rhs, lemma.chain)
                record = record.with_structural_requires(registry=_REG)
                assert any(r.var == _C for r in TheoremDefinition(record).recorded_equality()[0])
                for how in ("definition", "book"):
                    eng = _citing(record, how)
                    res = prove(lhs, rhs, engine=eng, registry=_REG)
                    assert res.status == "CLOSED" and len(_index_requirements(res)) == 1, (fr, how)
                    assert _closed(lhs, rhs, eng) == list(PATHS), (fr, how)
                    assert _closed(Product(_K, lhs), Product(_K, rhs), eng) == list(PATHS), (fr, how)
                    assert _closed(lhs, Integer(0), eng) == [], (fr, how)
                    # under a sum over the frame the requirement is discharged; over another frame it is not met
                    inside = prove(_sum("c", fr, lhs), _sum("c", fr, rhs), engine=eng, registry=_REG)
                    assert inside.status == "CLOSED" and _index_requirements(inside) == [], (fr, how)
                    assert _closed(_sum("c", _H3, lhs), _sum("c", _H3, rhs), eng) == [], (fr, how)


def test_a_chain_of_pass_steps_about_a_free_index_is_replayed_under_a_sum_over_it():
    """Gate r10, K1 M-2: certify(Σ_c lemma, the chain of the free-c lemma). (The chain of ``prove``: lhs → NF ←
    rhs. A chain that runs ``lhs − rhs → 0`` has steps on the difference, which is no subterm of
    ``Σ_c lhs − Σ_c rhs`` on any version.)"""
    ec = _E2.field("c")
    schema = (
        (Act(ec, Product(_F, _H)), Sum(Product(Act(ec, _F), _H), Product(_F, Act(ec, _H)))),
        (Act(ec, Sum(_F, _H)), Sum(Act(ec, _F), Act(ec, _H))),
    )
    for lhs, rhs in schema:
        lemma = prove(lhs, rhs, engine=_engine(), registry=_REG)
        assert lemma.status == "CLOSED" and _index_requirements(lemma) == []
        for rng in (_E2, (1, 2)):
            goal = Goal(_sum("c", rng, lhs), _sum("c", rng, rhs))
            res = certify(goal, lemma.chain, engine=_engine(), registry=_REG)
            assert res.status == "CLOSED" and _index_requirements(res) == [], rng
    # with the index step: only inside the frame
    lhs, rhs = _leibniz(_E2)
    lemma = prove(lhs, rhs, engine=_engine(), registry=_REG)
    for rng, ok in ((_E2, True), ((1, 2), True), (_H3, False), ((1, 2, 3), False)):
        goal = Goal(_sum("c", rng, lhs), _sum("c", rng, rhs))
        res = certify(goal, lemma.chain, engine=_engine(), registry=_REG)
        assert (res.status == "CLOSED") is ok, rng
        assert _index_requirements(res) == []


def test_a_pass_step_is_no_schema_in_a_name_a_declaration_it_read_is_about():
    from jacopy.core.properties import Scalar
    from jacopy.proof.registry_facts import RegistryFact, property_content, schema_records

    ec, ed = _E2.field("c"), _E2.field("d")
    before = Sum(Act(ec, _F), Act(ed, _F))
    names = lambda facts: sorted(r.var.key for r in schema_records(before, before, facts))  # noqa: E731
    assert names(()) == ["c", "d"]
    # a recorded "nothing declared" answer is the generic case: the pass assumed nothing of the name
    assert names((RegistryFact(Act(ec, _F), Scalar, None),)) == ["c", "d"]
    declared = RegistryFact(Act(ec, _F), Scalar, property_content(Scalar()))
    assert names((declared,)) == ["d"]
    for r in schema_records(before, before, ()):
        assert r.range_ is None and not r.hypothesis
    # a position is a constant: nothing is recorded for it
    assert schema_records(Act(_E2.field(1), _F), Act(_E2.field(1), _F), ()) == ()


def test_one_statement_is_one_record_whoever_wrote_it():
    import pickle

    from jacopy.core.index import IndexRequirement

    made = IndexRequirement(_C, _E2)
    assert pickle.loads(pickle.dumps(made)) == made and hash(pickle.loads(pickle.dumps(made))) == hash(made)
    # a record saved by the first layout carried a flag for who wrote it: read and dropped
    assert IndexRequirement(_C, _E2, True) == made == IndexRequirement(_C, _E2, False)
    assert made.hypothesis and not IndexRequirement(_C, None).hypothesis


def test_a_step_made_under_a_sum_over_a_frame_is_the_statement_for_a_free_index_of_that_frame():
    """Gate r10, K1 M-3: Σ_{c∈e} Σ_{s∈e} δ^s_c = Σ_{c∈e} 1 is proved by a step "for every c of e"; read for a
    free c it is Σ_{s∈e} δ^s_c = 1 under "c is an index of e", the hypothesis the fresh proof shows."""
    def local_steps(outer, inner):
        """The contraction steps of the proof of ``Σ_{c∈outer} inner = Σ_{c∈outer} 1``, as made at their site."""
        bound = prove(_sum("c", outer, inner), _sum("c", outer, _ONE), engine=_engine(), registry=_REG,
                      method=ExpandAndSimplify())
        assert bound.status == "CLOSED" and _index_requirements(bound) == []
        out, stack = [], list(bound.chain.steps)
        while stack:
            s = stack.pop()
            stack.extend(s.children)
            if "Kronecker" in s.rule and s.before == inner:
                out.append(s)
        assert out
        return out

    for fr in (_E2, _EU):
        inner = _sum("s", fr, kronecker_delta("s", "c"))
        fresh = prove(inner, _ONE, engine=_engine(), registry=_REG)
        res = certify(Goal(inner, _ONE), ProofChain(local_steps(fr, inner)), engine=_engine(), registry=_REG)
        assert res.status == "CLOSED"
        assert _index_requirements(res) == _index_requirements(fresh) and len(_index_requirements(res)) == 1
    # a requirement about an explicit set is shown, never assumed: Σ_{s∈(1,2)} δ^s_c = 1 is false for c = 3
    inner = _sum("s", (1, 2), kronecker_delta("s", "c"))
    steps = local_steps((1, 2), inner)
    assert certify(Goal(inner, _ONE), ProofChain(steps), engine=_engine(), registry=_REG).status != "CLOSED"
    # made under Σ_{c∈e2}: the same sum is 1 for every index c of e2, and the result says under what
    res = certify(Goal(inner, _ONE), ProofChain(local_steps(_E2, inner)), engine=_engine(), registry=_REG)
    assert res.status == "CLOSED"
    assert _index_requirements(res) == ["c is an index of the frame e of TM(dim=2): one of the positions 1 … 2 "
                                        "(index_base=1, rank 2)"]
    assert _closed(inner, _ONE, _engine()) == []
