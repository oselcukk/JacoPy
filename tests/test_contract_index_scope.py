"""A free index label's range is a recorded requirement, and one judgment decides where a step, a chain or a theorem
may be used (K-SAG F26-T fix round 9, item 2; gate r9 findings S-a i and ii, M-a, M-b, M-c, KT K "assumption-free").

``Σ_{s∈e} δ^s_c = 1`` holds for the indices c of the frame e. For a free c the library proves it under that
hypothesis, and says so: the step carries the requirement "c is an index of e", the result lists it under
``requires``. A step made under a binder of c carries "c is in the binder's range". Wherever the step is used
again — a chain replayed for another claim, a theorem cited at a site, a step under another binder — the same
membership judgment (:mod:`jacopy.core.index`) is asked at that site: a binder there must range inside the
requirement's range, a label free there must be assumable (an index of a frame) and the requirement goes to the
result; a requirement about an explicit set is shown, never assumed. The innermost binder of a name is the one that
binds it.
"""

from __future__ import annotations

import pickle

import jacopy
import jacopy.packages.metric_affine as MA
from jacopy.central.objects import functions
from jacopy.central.objects.bundle import Bundle, TangentBundle
from jacopy.central.objects.frame import FrameIndex, frame, kronecker_delta
from jacopy.core.expr import Integer, Product
from jacopy.core.indexed_sum import IndexedSum
from jacopy.core.registry import PropertyRegistry
from jacopy.proof import certify
from jacopy.proof.chain import ProofChain
from jacopy.proof.result import Goal, prove
from jacopy.proof.strategies import ExpandAndSimplify
from jacopy.proof.theorems import Theorem, TheoremDefinition
from jacopy.proof.verifier import show_equal

PATHS = ("prove", "search", "eas", "certify", "show_equal")
_REG = PropertyRegistry()
_F, _G = functions("f g", registry=_REG)
_ONE = Integer(1)
_E2 = frame("e", bundle=TangentBundle(dim=2))
_H3 = frame("h", bundle=Bundle("B", dim=3))


def _engine():
    return MA.metric_affine_engine(registry=_REG)


def _closed(lhs, rhs, eng=None):
    eng = _engine() if eng is None else eng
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
    return [a for a in result.requires if a.kind == "index"]


def _steps(chain):
    """Every step of a chain, the local twins under the whole-expression steps included."""
    out, stack = [], list(chain.steps)
    while stack:
        s = stack.pop()
        out.append(s)
        stack.extend(s.children)
    return out


# ---- the requirement is recorded and shown ----------------------------------------------------------------------


def test_a_free_name_s_membership_is_a_requirement_of_the_result():
    res = prove(_sum("s", _E2, kronecker_delta("s", "c")), _ONE, engine=_engine(), registry=_REG)
    assert res.status == "CLOSED"
    (req,) = _index_requirements(res)
    assert "c is an index of the frame e" in req.name
    assert "assumption-free" not in str(res) and "c is an index of the frame e" in str(res)


def test_a_decided_membership_is_no_requirement():
    eng = _engine()
    # a position of a frame of known rank is decided by the rank
    res = prove(_sum("s", _E2, kronecker_delta("s", 2)), _ONE, engine=eng, registry=_REG)
    assert res.status == "CLOSED" and _index_requirements(res) == []
    # a label bound in the claim itself is discharged by its binder
    lhs = _sum("c", _E2, _sum("s", _E2, kronecker_delta("s", "c")))
    res = prove(lhs, _sum("c", _E2, _ONE), engine=eng, registry=_REG)
    assert res.status == "CLOSED" and _index_requirements(res) == []
    # a name an explicit range lists is in it
    res = prove(_sum("s", ("a", "b"), kronecker_delta("s", "a")), _ONE, engine=eng, registry=_REG)
    assert res.status == "CLOSED" and _index_requirements(res) == []


# ---- gate r9 S-a (i): a step made under a binder, used where its label is free ----------------------------------


def test_a_step_made_under_a_binder_does_not_certify_the_claim_about_a_free_label():
    """A step made under a sum over an EXPLICIT set: membership in the set is shown, never assumed of a free
    label. (The same step made under a sum over a FRAME is the free statement under "c is an index of that
    frame": the next test; fix round 10 item 2, gate r10 K1 M-3. Before, that requirement was refused of a free
    label and the pair ``(_E2, (1, 2))`` stood in this loop.)"""
    eng = _engine()
    for outer, inner in (((1, 2), (1, 2)),):
        body = _sum("s", inner, kronecker_delta("s", "c"))
        parent = prove(_sum("c", outer, body), _sum("c", outer, _ONE), engine=eng, registry=_REG)
        assert parent.status == "CLOSED"
        assert _closed(body, _ONE, eng) == []  # the direct statement: c is not known to be in (1, 2)
        local = [s for s in _steps(parent.chain) if "Kronecker" in s.rule and s.before == body]
        assert local
        for step in local:
            sliced = ProofChain([step])
            assert certify(Goal(body, _ONE), sliced, registry=_REG, engine=eng).status != "CLOSED"
            record = Theorem("local", "a contraction lifted out of its binder", body, _ONE, sliced)
            record = record.with_structural_requires(registry=_REG)
            assert not record.chain_replayed
            # the same step survives a pickle with its requirement
            again = pickle.loads(pickle.dumps(sliced))
            assert certify(Goal(body, _ONE), again, registry=_REG, engine=eng).status != "CLOSED"


def test_a_step_made_under_a_sum_over_a_frame_states_its_hypothesis_for_a_free_label():
    """``Σ_{c∈e2} Σ_{s∈(1,2)} δ^s_c = Σ_{c∈e2} 1``: the contraction is made "for every index c of e2". Read for a
    free c it is ``Σ_{s∈(1,2)} δ^s_c = 1`` UNDER that hypothesis, which the result lists; without it the statement
    is false (c = 3) and no fresh proof closes it."""
    eng = _engine()
    body = _sum("s", (1, 2), kronecker_delta("s", "c"))
    parent = prove(_sum("c", _E2, body), _sum("c", _E2, _ONE), engine=eng, registry=_REG)
    assert parent.status == "CLOSED"
    assert _closed(body, _ONE, eng) == []
    local = [s for s in _steps(parent.chain) if "Kronecker" in s.rule and s.before == body]
    assert local
    for step in local:
        for chain in (ProofChain([step]), pickle.loads(pickle.dumps(ProofChain([step])))):
            res = certify(Goal(body, _ONE), chain, registry=_REG, engine=eng)
            assert res.status in ("CLOSED", "UNVERIFIED")  # a pickled step is not minted: UNVERIFIED
            (req,) = _index_requirements(res)
            assert "c is an index of the frame e" in req.name and "assumption-free" not in str(res)
    assert certify(Goal(body, _ONE), ProofChain(local[:1]), registry=_REG, engine=eng).status == "CLOSED"


def test_a_step_made_under_a_frame_binder_carries_its_requirement_to_the_free_claim():
    # over a frame the lifted claim is the free-index statement: closed, with its requirement
    eng = _engine()
    body = _sum("s", _E2, kronecker_delta("s", "c"))
    parent = prove(_sum("c", (1, 2), body), _sum("c", (1, 2), _ONE), engine=eng, registry=_REG)
    assert parent.status == "CLOSED"
    (step,) = [s for s in _steps(parent.chain) if "Kronecker" in s.rule and s.before == body][:1]
    lifted = certify(Goal(body, _ONE), ProofChain([step]), registry=_REG, engine=eng)
    assert lifted.status != "CLOSED" or _index_requirements(lifted)


# ---- gate r9 S-a (ii): a lemma about a free label, cited under a binder of that label ---------------------------


def test_a_lemma_about_a_free_label_is_not_cited_under_a_binder_of_another_range():
    eng = _engine()
    fg = Product(_F, _G)
    rhs = _sum("s", _E2, Product(kronecker_delta("s", "c"), _F, _G))
    lemma = prove(fg, rhs, engine=eng, registry=_REG)
    assert lemma.status == "CLOSED" and _index_requirements(lemma)
    record = Theorem("delta-lemma", "f g = Σ_s δ^s_c f g", fg, rhs, lemma.chain).with_structural_requires(registry=_REG)
    assert record.chain_replayed and [a for a in record.requires if a.kind == "index"]
    citing = _engine()
    citing.register(TheoremDefinition(record))
    # c runs over the three indices of h; the lemma holds for the two indices of e
    assert _closed(_sum("c", _H3, fg), _sum("c", _H3, rhs), citing) == []
    assert _closed(_sum("c", (1, 2, 3), fg), _sum("c", (1, 2, 3), rhs), citing) == []
    # the true twin: c runs over e itself
    assert _closed(_sum("c", _E2, fg), _sum("c", _E2, rhs), citing) == list(PATHS)
    # cited where c is free, the lemma's requirement is the citing result's
    free = prove(Product(_F, _G, _F), Product(rhs, _F), engine=citing, registry=_REG)
    assert free.status != "CLOSED" or _index_requirements(free)


# ---- gate r9 M-c: the judgment is containment, not identity -----------------------------------------------------


def test_a_chain_about_a_free_label_is_replayed_under_a_binder_inside_its_range():
    eng = _engine()
    e, h = frame("e"), frame("h", bundle=Bundle("B"))
    inner = _sum("s", e, Product(kronecker_delta("s", "c"), _F))
    free = prove(inner, _F, engine=eng, registry=_REG)
    assert free.status == "CLOSED" and _index_requirements(free)
    for binder in (e, e.dual(), frame("k")):
        under = certify(Goal(_sum("c", binder, inner), _sum("c", binder, _F)), free.chain, registry=_REG, engine=eng)
        assert under.status == "CLOSED" and _index_requirements(under) == [], binder
    for binder in (h, (0, 1), ("a", 0), None):  # 0 lies below the frame's base: the range is not inside it
        under = certify(Goal(_sum("c", binder, inner), _sum("c", binder, _F)), free.chain, registry=_REG, engine=eng)
        assert under.status != "CLOSED", binder
    # the chef's ruling on the round's point (a): on a frame of undeclared rank a position beyond the first is an
    # index under a requirement, so the range (2, 3) is inside the frame under those two (was: undecided, open);
    # the first position is an index of every frame (fix round 10, item 5 (e): the range was (1, 2) with two
    # requirements, one of them "its rank is at least 1"), so (1, 2) rests on one
    under = certify(Goal(_sum("c", (2, 3), inner), _sum("c", (2, 3), _F)), free.chain, registry=_REG, engine=eng)
    assert under.status == "CLOSED" and len(_index_requirements(under)) == 2
    under = certify(Goal(_sum("c", (1, 2), inner), _sum("c", (1, 2), _F)), free.chain, registry=_REG, engine=eng)
    assert under.status == "CLOSED" and len(_index_requirements(under)) == 1
    e1 = frame("e", bundle=TangentBundle(dim=1))  # a declared rank decides: 2 is no index of it
    inner1 = _sum("s", e1, Product(kronecker_delta("s", "c"), _F))
    free1 = prove(inner1, _F, engine=eng, registry=_REG)
    decided = certify(Goal(_sum("c", (1, 2), inner1), _sum("c", (1, 2), _F)), free1.chain, registry=_REG, engine=eng)
    assert decided.status != "CLOSED"
    # the reversed and the pickled chain keep the requirement
    again = pickle.loads(pickle.dumps(free.chain))
    assert certify(Goal(_sum("c", h, inner), _sum("c", h, _F)), again, registry=_REG, engine=eng).status != "CLOSED"
    back = prove(_F, inner, engine=eng, registry=_REG)
    if back.status == "CLOSED":
        assert _index_requirements(back)
        refused = certify(Goal(_sum("c", h, _F), _sum("c", h, inner)), back.chain, registry=_REG, engine=eng)
        assert refused.status != "CLOSED"


# ---- gate r9 M-a, M-b: the innermost binder of a name binds it --------------------------------------------------


def test_a_shadowed_binder_does_not_bind():
    one = _ONE
    inner = lambda rng: _sum("s", rng, kronecker_delta("s", "c"))  # noqa: E731
    # frames (M-a) and explicit ranges (M-b): the inner binder of c ranges inside the contraction's range
    lhs = _sum("c", _H3, _sum("c", _E2, inner(_E2)))
    assert _closed(lhs, _sum("c", _H3, _sum("c", _E2, one))) == list(PATHS)
    lhs = _sum("c", (1, 2, 3), _sum("c", (1, 2), inner((1, 2))))
    assert _closed(lhs, _sum("c", (1, 2, 3), _sum("c", (1, 2), one))) == list(PATHS)
    # the other way round the inner binder ranges outside it: nothing is contracted
    lhs = _sum("c", _E2, _sum("c", _H3, inner(_E2)))
    assert _closed(lhs, _sum("c", _E2, _sum("c", _H3, one))) == []
    lhs = _sum("c", (1, 2), _sum("c", (1, 2, 3), inner((1, 2))))
    assert _closed(lhs, _sum("c", (1, 2), _sum("c", (1, 2, 3), one))) == []


# ---- the patches are gone ---------------------------------------------------------------------------------------


def test_the_scope_patches_are_removed():
    import jacopy.core.binding as binding
    from jacopy.proof.step import ProofStep

    assert not hasattr(binding, "made_under") and not hasattr(binding, "enclosing_range")
    assert not hasattr(ProofStep, "scope") and "_scope" not in ProofStep.__slots__
