"""A cited claim is one recorded equality, judged where it is cited as a recorded step is where it is replayed
(K-SAG F26-T fix round 9, second follow-up, point 11).

``Σ_{s∈e} δ^s_c = 1`` proved for a free ``c`` carries "c is an index of the frame e". The round's gate asked every
firing — a citation too — to fire alike on a fresh name; a citation matches its claim exactly, so a theorem with
such a requirement no longer fired by citation at all: not where ``c`` is free (it did on the round's base) and not
under ``Σ_{c∈e}``. A citation is not code to try on another name: it uses ONE recorded equality, and what that
holds for is what its proof established. The citation rule hands the gate the claim's requirements, read off the
theorem's chain by the kernel's replay, and the gate asks THE scope check of them
(:func:`jacopy.core.index.usable`), as the replay does of a step:

* ``c`` free at the site: the requirement is taken (the convention) and listed by the citing result;
* ``c`` bound by a sum ranging inside the requirement's range: discharged;
* a sum ranging elsewhere, an explicit set that does not list the name, a claim that is a fact about the one name,
  a result that would bring a bound name into the site: the citation does not fire.

Every row is asked of an engine that holds ONLY the citation (no Kronecker rule to close it instead).
"""

from __future__ import annotations

import jacopy
import jacopy.packages.metric_affine as MA
from jacopy.algebra.derivation import Act
from jacopy.central.objects import functions
from jacopy.central.objects.bundle import Bundle, TangentBundle
from jacopy.central.objects.frame import FrameIndex, frame, kronecker_delta
from jacopy.core.expr import Integer, Product
from jacopy.core.indexed_sum import IndexedSum
from jacopy.core.registry import PropertyRegistry
from jacopy.proof import certify
from jacopy.proof.expansion import Definition
from jacopy.proof.result import Goal, prove
from jacopy.proof.strategies import ExpandAndSimplify
from jacopy.proof.theorems import Theorem, TheoremBook, TheoremDefinition, cite
from jacopy.proof.verifier import show_equal

PATHS = ("prove", "search", "eas", "certify", "show_equal")
_REG = PropertyRegistry()
_F, _G = functions("f g", registry=_REG)
_ONE = Integer(1)
_E, _E2 = frame("e"), frame("e", bundle=TangentBundle(dim=2))
_K2, _Z2 = frame("k", bundle=TangentBundle(dim=2)), frame("z", bundle=TangentBundle(dim=2), index_base=0)
_H3 = frame("h", bundle=Bundle("B", dim=3))


def _sum(label, rng, body):
    return IndexedSum(FrameIndex(label), rng, body)


def _results(lhs, rhs, eng):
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


def _closed(lhs, rhs, eng):
    return [p for p, r in _results(lhs, rhs, eng).items() if r is not None and getattr(r, "status", "CLOSED") == "CLOSED"]


def _index_requirements(result):
    return [a.name for a in result.requires if a.kind == "index"]


def _lemma(fr, label="c"):
    """``Σ_{s∈fr} δ^s_label = 1`` proved by the library, as a record."""
    lhs = _sum("s", fr, kronecker_delta("s", label))
    proved = prove(lhs, _ONE, engine=MA.metric_affine_engine(registry=_REG), registry=_REG)
    assert proved.status == "CLOSED"
    return lhs, Theorem("delta", "Σ_s δ^s_c = 1", lhs, _ONE, proved.chain).with_structural_requires(registry=_REG)


def _citing(record, **how):
    eng = jacopy.ExpansionEngine()  # nothing but the citation
    eng.register(TheoremDefinition(record, **how))
    return eng


def test_cited_where_the_label_is_free_the_requirement_goes_to_the_citing_result():
    for fr in (_E2, _E):
        lhs, record = _lemma(fr)
        assert [a for a in record.requires if a.kind == "index"]
        eng = _citing(record)
        for goal in ((lhs, _ONE), (Product(_F, lhs), _F)):
            results = _results(*goal, eng)
            assert [p for p, r in results.items() if getattr(r, "status", "CLOSED") == "CLOSED"] == list(PATHS), fr
            for path in ("prove", "search", "eas", "certify"):
                (requirement,) = _index_requirements(results[path])
                assert requirement.startswith("c is an index of the frame e"), (path, requirement)
                assert "assumption-free" not in results[path].summary()
        assert _closed(lhs, Integer(2), eng) == []  # the false twin


def test_cited_under_a_sum_ranging_inside_the_requirement_it_is_discharged():
    lhs, record = _lemma(_E2)
    eng = _citing(record)
    for binder in (_E2, _K2, _E2.dual(), (1, 2), (2,)):
        goal = (_sum("c", binder, lhs), _sum("c", binder, _ONE))
        results = _results(*goal, eng)
        assert [p for p, r in results.items() if getattr(r, "status", "CLOSED") == "CLOSED"] == list(PATHS), binder
        assert _index_requirements(results["prove"]) == [], binder


def test_cited_under_a_sum_ranging_elsewhere_it_does_not_fire():
    lhs, record = _lemma(_E2)
    for how in ({}, {"reverse": True}):
        eng = _citing(record, **how)
        for binder in (_H3, (1, 2, 3), (0, 1), _Z2, None, ("a", 3), frame("e", bundle=TangentBundle(dim=3))):
            # gate r9 KT S-1: the lemma holds for the two indices of e2, the sum gives c other values
            assert _closed(_sum("c", binder, lhs), _sum("c", binder, _ONE), eng) == [], (how, binder)
            assert _closed(_sum("c", binder, _ONE), _sum("c", binder, lhs), eng) == [], (how, binder)
    # an explicit range of free NAMES is inside the frame under the convention for each: stated, not dropped
    named = prove(_sum("c", ("a", "b"), lhs), _sum("c", ("a", "b"), _ONE), engine=_citing(record), registry=_REG)
    assert named.status == "CLOSED" and len(_index_requirements(named)) == 2


def test_a_citation_does_not_bring_a_bound_name_into_the_site():
    fg = Product(_F, _G)
    rhs = _sum("s", _E2, Product(kronecker_delta("s", "c"), _F, _G))
    proved = prove(fg, rhs, engine=MA.metric_affine_engine(registry=_REG), registry=_REG)
    record = Theorem("delta-lemma", "f g = Σ_s δ^s_c f g", fg, rhs, proved.chain).with_structural_requires(registry=_REG)
    eng = _citing(record)
    # gate r9 KT t4b G1 (3 f g = 2 f g): f g does not mention c; under Σ_c the citation's result would
    assert _closed(_sum("c", _H3, fg), _sum("c", _H3, rhs), eng) == []
    assert _closed(_sum("c", _E2, fg), _sum("c", _E2, rhs), eng) == []  # a capture is refused whatever the range
    free = prove(Product(fg, _F), Product(rhs, _F), engine=eng, registry=_REG)  # where c is free it fires
    assert free.status == "CLOSED" and len(_index_requirements(free)) == 1


class _Fact(Definition):
    """``e_c(f) = g`` for the ONE name c: a hypothesis about that name, no schema."""

    name = "fact: e_c(f) = g"

    def matches(self, expr):
        return expr == Act(_E2.field("c"), _F)

    def rewrite(self, expr):
        return _G


def test_a_claim_that_is_a_fact_about_one_name_is_not_cited_under_a_sum_over_it():
    eng = jacopy.ExpansionEngine()
    eng.register(_Fact())
    lhs = Act(_E2.field("c"), _F)
    proved = prove(lhs, _G, engine=eng, registry=_REG)
    record = Theorem("fact", "e_c(f) = g", lhs, _G, proved.chain).with_structural_requires(registry=_REG)
    definition = TheoremDefinition(record)
    assert definition.recorded_equality()[0] == ()  # no step states a requirement of c: no schema in c
    citing = jacopy.ExpansionEngine()
    citing.register(_Fact())
    citing.register(definition)
    assert _closed(_sum("c", _E2, lhs), _sum("c", _E2, _G), citing) == []
    assert prove(lhs, _G, engine=citing, registry=_REG).status == "CLOSED"


def test_a_book_citation_and_a_position_requirement_take_the_same_path():
    lhs, record = _lemma(_E2)
    book = TheoremBook()
    book.add(record)
    eng = jacopy.ExpansionEngine()
    cite(eng, book, "delta")
    assert prove(lhs, _ONE, engine=eng, registry=_REG).status == "CLOSED"
    assert _closed(_sum("c", _E2, lhs), _sum("c", _E2, _ONE), eng) == list(PATHS)
    assert _closed(_sum("c", _H3, lhs), _sum("c", _H3, _ONE), eng) == []
    plhs, precord = _lemma(_E, 2)  # "2 is an index of e": a requirement about the frame, carried
    cited = prove(Product(_F, plhs), _F, engine=_citing(precord), registry=_REG)
    assert cited.status == "CLOSED" and _index_requirements(cited)[0].startswith("2 is an index of the frame e")
