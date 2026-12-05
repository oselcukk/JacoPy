"""The chef's rulings of gate r10 and the small items (K-SAG F26-T fix round 10, item 5).

(a) A position is a constant: it is no free variable, and a cited claim is judged from ONE record (KY K-1).
(b) An index atom is restored through its constructor's label check (KY K-2).
(c) The label type enforces its own rules; a name does not start with a digit, a sign or a point and carries no
    white space around it (design (a); KY K-3, K-4; K1 K).
(d) A closure under two requirements no label can meet together says so (KT K-1).
(e) "The rank is at least 1" is no assumption; a requirement names its bundle with its declared rank and tells a
    coframe from a frame (KT K-3, K-4).
(f) Whether a label is a position of a component data set is asked of the one membership judgment (KY K-5).
(g) A component is read back by the label, however it is written (MK K-2).
"""

from __future__ import annotations

import pickle

import pytest

import jacopy
import jacopy.packages.metric_affine as MA
from jacopy.central.objects import functions
from jacopy.central.objects.bundle import Bundle, TangentBundle
from jacopy.central.objects.frame import FrameIndex, KroneckerDelta, coframe, frame, kronecker_delta
from jacopy.core import index as IX
from jacopy.core.binding import BoundVar, free_vars, occurs_free
from jacopy.core.expr import Integer, Product, Sum
from jacopy.core.index import IndexLabel, index_label, label_of_text
from jacopy.core.indexed_sum import IndexedSum
from jacopy.core.registry import PropertyRegistry
from jacopy.errors import JacoPyError
from jacopy.proof.chain import ProofChain
from jacopy.proof.expansion import ExpansionEngine
from jacopy.proof.result import prove
from jacopy.proof.theorems import Theorem, TheoremDefinition
from tests.test_contract_restore import _saved

_REG = PropertyRegistry()
(_F,) = functions("f", registry=_REG)
_ONE = Integer(1)
_E = frame("e")
_E1 = frame("e", bundle=TangentBundle(dim=1))
_E2 = frame("e", bundle=TangentBundle(dim=2))
_E1Z = frame("e", bundle=TangentBundle(dim=1), index_base=0)


def _engine():
    return MA.metric_affine_engine(registry=_REG)


def _sum(label, rng, body):
    return IndexedSum(FrameIndex(label), rng, body)


def _index_requirements(result):
    return [a.name for a in result.requires if a.kind == "index"]


# ---- (a) a position is a constant; one record per cited claim ------------------------------------------------- #


def test_a_position_is_no_free_variable():
    for expr in (kronecker_delta("s", 2), _E.field(2), _sum("s", _E, kronecker_delta("s", "2"))):
        assert [v for v in free_vars(expr) if v.sort == "index" and v.key == "2"] == [], expr
    assert BoundVar("index", "s") in free_vars(kronecker_delta("s", 2))
    assert not occurs_free(FrameIndex("2"), _E.field(2))


def test_a_cited_claim_keeps_a_requirement_about_a_position():
    """Gate r10, KY K-1: the linearity split mentions the position 2 with no requirement, the contraction states
    "2 is an index of e" (rank not declared). The record read by the gate lost the requirement; the citation was
    right only because a second record was asked beside it."""
    lhs = _sum("s", _E, Sum(Product(kronecker_delta("s", 2), _F), Product(kronecker_delta("s", 2), _F)))
    proved = prove(lhs, Sum(_F, _F), engine=_engine(), registry=_REG)
    assert proved.status == "CLOSED" and len(_index_requirements(proved)) == 1
    record = Theorem("pos", "Σ_s (δ^s_2 f + δ^s_2 f) = f + f", lhs, Sum(_F, _F), ProofChain(list(proved.chain.steps)))
    record = record.with_structural_requires(registry=_REG)
    stated, _about = TheoremDefinition(record).recorded_equality()
    assert [r.describe() for r in stated if r.hypothesis] == _index_requirements(proved)
    citing = ExpansionEngine()
    citing.register(TheoremDefinition(record))
    cited = prove(lhs, Sum(_F, _F), engine=citing, registry=_REG)
    assert cited.status == "CLOSED" and _index_requirements(cited) == _index_requirements(proved)
    # the citation is judged from that record alone: the second question is gone
    assert not hasattr(IX, "meets")


def test_a_claim_about_one_name_under_a_hypothesis_about_that_name_is_not_cited():
    """A chain with a step about the ONE name c (a caller's fact) and a step that assumes "c is an index of e":
    a citing step would have to record the hypothesis as "for every c", which the claim is not."""
    from jacopy.algebra.derivation import Act
    from jacopy.proof.expansion import Definition

    (g,) = functions("g", registry=_REG)
    ec = _E2.field("c")

    class _Fact(Definition):
        name = "fact: e_c(f) = g"

        def matches(self, expr):
            return expr == Act(ec, _F)

        def rewrite(self, expr):
            return g

    lhs = _sum("s", _E2, Product(kronecker_delta("s", "c"), Act(_E2.field("s"), _F)))
    eng = _engine()
    eng.register(_Fact())
    proved = prove(lhs, g, engine=eng, registry=_REG)
    assert proved.status == "CLOSED" and len(_index_requirements(proved)) == 1
    record = Theorem("mixed", "Σ_s δ^s_c e_s(f) = g", lhs, g, proved.chain).with_structural_requires(registry=_REG)
    citing = ExpansionEngine()
    citing.register(_Fact())
    citing.register(TheoremDefinition(record))
    assert prove(lhs, g, engine=citing, registry=_REG).status != "CLOSED"
    assert prove(_sum("c", _E2, lhs), _sum("c", _E2, g), engine=citing, registry=_REG).status != "CLOSED"


# ---- (b) restoration asks the label again ----------------------------------------------------------------------- #


def test_an_index_atom_is_restored_through_its_label_check():
    for text in ("01", "+1", "1.0", " a", ""):
        with pytest.raises((JacoPyError, ValueError, TypeError)):
            FrameIndex(text)
        with pytest.raises((JacoPyError, ValueError, TypeError)):
            pickle.loads(_saved(FrameIndex, {"_index_name": text, "_kind": "bound"}))
        with pytest.raises((JacoPyError, ValueError, TypeError)):
            pickle.loads(_saved(KroneckerDelta, {"_upper": "s", "_lower": text}))
    ok = FrameIndex("a")
    assert pickle.loads(pickle.dumps(ok)) == ok
    delta = kronecker_delta("s", 2)
    assert pickle.loads(pickle.dumps(delta)) == delta
    summed = _sum("s", _E2, delta)
    assert pickle.loads(pickle.dumps(summed)) == summed


# ---- (c) the label type enforces its rules ---------------------------------------------------------------------- #


@pytest.mark.parametrize("text", ["1a", "1_0", "0x1", "−1", "+a", "-a", ".a", " a", "a ", "٣", "²x", "1e0"])
def test_a_name_does_not_start_with_a_digit_a_sign_or_a_point_nor_carry_space(text):
    with pytest.raises(JacoPyError):
        label_of_text(text)
    with pytest.raises(JacoPyError):
        index_label(text)
    with pytest.raises(JacoPyError):
        IndexLabel(name=text)
    with pytest.raises((JacoPyError, ValueError)):
        kronecker_delta("s", text)
    with pytest.raises((JacoPyError, ValueError)):
        IndexedSum(FrameIndex("s"), (text,), _ONE)


def test_the_label_type_builds_only_what_the_label_constructor_builds():
    """Gate r10, KY K-3: ``IndexLabel(name="1")`` built a NAME spelled like the position 1, and an explicit range
    took it beside the position as a second label."""
    for bad in ("1", "-1", "0", "01", ""):
        with pytest.raises(JacoPyError):
            IndexLabel(name=bad)
    for bad in (True, 1.0, "1", None):
        with pytest.raises(JacoPyError):
            IndexLabel(position=bad) if bad is not None else IndexLabel()
    assert IndexLabel(position=1) == index_label(1) == index_label("1") == label_of_text("1")
    assert IndexLabel(name="a") == index_label("a") == label_of_text("a")
    assert index_label("a'").name == "a'" and index_label("a1").name == "a1" and index_label("μ").name == "μ"
    assert index_label(-1).position == -1 and index_label("-1").position == -1
    # an integer too long for a decimal string is refused as a label, by the library's own error
    huge = 10 ** 5000
    with pytest.raises(JacoPyError):
        index_label(huge)
    with pytest.raises(JacoPyError):
        label_of_text("1" + "0" * 5000)


# ---- (d) two requirements no label meets together ---------------------------------------------------------------- #


def test_a_closure_under_two_requirements_no_label_meets_says_so():
    """Gate r10, KT K-1: c in {0} (rank 1, base 0) and c in {1, 2}: the product of the two sums is 1 for no c."""
    lhs = Product(_sum("s", _E1Z, kronecker_delta("s", "c")), _sum("t", _E2, kronecker_delta("t", "c")))
    res = prove(lhs, _ONE, engine=_engine(), registry=_REG)
    assert res.status == "CLOSED" and len(_index_requirements(res)) == 2
    text = res.summary()
    assert "no label meets" in text and "vacuous" in text
    # two requirements a label can meet together: nothing is said
    h3 = frame("h", bundle=Bundle("B", dim=3))
    both = Product(_sum("s", h3, kronecker_delta("s", "c")), _sum("t", _E2, kronecker_delta("t", "c")))
    ok = prove(both, _ONE, engine=_engine(), registry=_REG)
    assert ok.status == "CLOSED" and len(_index_requirements(ok)) == 2
    assert "no label meets" not in ok.summary()
    # a frame of undeclared rank against one whose indices all lie below its base: no common index either
    low = Product(_sum("s", _E1Z, kronecker_delta("s", "c")), _sum("t", _E, kronecker_delta("t", "c")))
    res = prove(low, _ONE, engine=_engine(), registry=_REG)
    assert res.status == "CLOSED" and "no label meets" in res.summary()


# ---- (e) the requirement texts ------------------------------------------------------------------------------------ #


def test_the_first_position_of_a_frame_is_an_index_whatever_its_rank():
    """Gate r10, KT K-3: "its rank is at least 1" holds for every frame (a bundle of rank 0 is refused)."""
    with pytest.raises(ValueError):
        TangentBundle(dim=0)
    res = prove(_sum("s", _E, kronecker_delta("s", 1)), _ONE, engine=_engine(), registry=_REG)
    assert res.status == "CLOSED" and _index_requirements(res) == [] and "assumption-free" in res.summary()
    zero_based = frame("e", index_base=0)
    res = prove(_sum("s", zero_based, kronecker_delta("s", 0)), _ONE, engine=_engine(), registry=_REG)
    assert res.status == "CLOSED" and _index_requirements(res) == []
    # the second position is a requirement, as before
    res = prove(_sum("s", _E, kronecker_delta("s", 2)), _ONE, engine=_engine(), registry=_REG)
    assert res.status == "CLOSED" and len(_index_requirements(res)) == 1 and "at least 2" in _index_requirements(res)[0]


def test_a_requirement_names_its_bundle_with_its_rank_and_tells_a_coframe_from_a_frame():
    """Gate r10, KT K-4."""
    co2 = coframe("e", bundle=TangentBundle(dim=2))
    texts = {}
    for tag, rng in (("TM", _E), ("TM2", _E2), ("TM1", _E1), ("co2", co2)):
        res = prove(_sum("s", rng, kronecker_delta("s", "c")), _ONE, engine=_engine(), registry=_REG)
        (texts[tag],) = _index_requirements(res)
    assert len(set(texts.values())) == 4
    assert "the frame e of TM:" in texts["TM"]
    assert "the frame e of TM(dim=2):" in texts["TM2"] and "the frame e of TM(dim=1):" in texts["TM1"]
    assert "the coframe e of TM(dim=2):" in texts["co2"]
    # a frame and its coframe in one statement: two requirements, told apart
    both = Product(_sum("s", _E2, kronecker_delta("s", "c")), _sum("t", co2, kronecker_delta("t", "c")))
    res = prove(both, _ONE, engine=_engine(), registry=_REG)
    assert res.status == "CLOSED" and sorted(_index_requirements(res)) == sorted([texts["TM2"], texts["co2"]])


# ---- (f), (g) the component data set -------------------------------------------------------------------------------- #


def _data(fr):
    nabla = jacopy.connection()
    g = MA.metric("g")
    (h,) = functions("h", registry=_REG)
    base = fr.index_base
    gam = MA.ComponentInput(fr, dim=2, connection=nabla, total=True, holonomic=True)
    gam.set_gamma(base, base, base + 1, _F)
    met = MA.ComponentInput(fr, dim=2, connection=nabla, metric=g, total=True, holonomic=True)
    met.set_metric(base, base, 1)
    met.set_metric(base + 1, base + 1, h)
    return gam, met, h, base


def test_a_component_is_read_back_by_its_label_however_it_is_written():
    """Gate r10, MK K-2: ``metric_component((2, 2))`` and ``gamma((1, 1, 2))`` returned ``None`` ("not set")
    for a component the same integers had just set."""
    for fr in (jacopy.frame("e"), jacopy.frame("e", index_base=0), frame("e", bundle=TangentBundle(dim=2))):
        gam, met, h, b = _data(fr)
        for key in ((b + 1, b + 1), (str(b + 1), str(b + 1)), (Integer(b + 1), Integer(b + 1)), (b + 1, str(b + 1))):
            assert met.metric_component(key) == h, (fr, key)
        for key in ((b, b, b + 1), (str(b), str(b), str(b + 1)), (Integer(b), b, str(b + 1))):
            assert gam.gamma(key) == _F, (fr, key)
        # an unset component of a total data set is 0; a name, or a position the data set does not have, is no
        # component of it (not given: it stays symbolic); a key that is no label is refused
        assert met.metric_component((b, b + 1)) == Integer(0)
        assert met.metric_component((b, "a")) is None
        assert met.metric_component((b, b + 2)) is None
        with pytest.raises((JacoPyError, ValueError, TypeError)):
            met.metric_component((b, 1.0))


def test_the_positions_of_a_data_set_are_asked_of_the_membership_judgment():
    """Gate r10, KY K-5: the data set restated ``base <= k < base + dim`` and compared label texts."""
    import inspect

    from jacopy.packages.metric_affine import component_workflow

    source = inspect.getsource(component_workflow)
    assert "_indices" not in source and "base <= " not in source
    for fr in (jacopy.frame("e"), jacopy.frame("e", index_base=0)):
        gam, met, h, b = _data(fr)
        for k in (b - 1, b + 2):
            with pytest.raises((JacoPyError, ValueError)):
                met.set_metric(k, b, 1)
        assert met.evaluate(kronecker_delta(b, b + 1), registry=_REG) == Integer(0)
        # a name is no position of the data set: δ with a name stays as written
        mixed = kronecker_delta(b, "a")
        assert met.evaluate(mixed, registry=_REG) == mixed
        trace = _sum("s", fr, kronecker_delta("s", "s"))
        assert met.evaluate(trace, registry=_REG) == Integer(2)
