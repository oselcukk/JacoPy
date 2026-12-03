"""The derived context E^∇ carries its connection (K-SAG F26-T fix round 8, item 1; gate r8 adversary S1, M2;
KT K-8).

The bracket of E^∇ is ``[u,v]_E − Σ_s L(e^s, ∇_{e_s}u, v)``: its meaning depends on ∇. Two connections C and D
of one algebroid give two derived structures (their brackets differ by ``Λ_C − Λ_D``), so the connection is an
identity field of the derived context, as its base is. Before this round the node ``[u,v]_{A^∇}`` was one node
for every connection: a bridge proved under C and cited under D, or two one-step transcripts joined, closed
``mod_C[u,v] = mod_D[u,v]``. Over a point with basis e, zero anchor and bracket, ``L(e*,e,e) = e``,
``C_e e = 0`` and ``D_e e = e``, the two sides are 0 and −e.

Each row asserts that two derived contexts of different connections are different structures with different
nodes, that nothing proved for one closes a statement of the other on any proof path, that the engine refuses
a connection, projector or frame that is not the context's own, and that "is this A's derived context" is read
from the context itself (a caller's display name changes nothing).
"""

from __future__ import annotations

import pytest

import jacopy
from jacopy.central.objects.bundle import Bundle
from jacopy.central.objects.frame import frame
from jacopy.core.registry import PropertyRegistry
from jacopy.proof import certify
from jacopy.proof.chain import ProofChain
from jacopy.proof.result import Goal, prove
from jacopy.proof.strategies import ExpandAndSimplify
from jacopy.proof.verifier import show_equal

PATHS = ("prove", "search", "eas", "certify", "show_equal")


def _run(path, lhs, rhs, eng, reg):
    try:
        if path == "prove":
            return prove(lhs, rhs, engine=eng, registry=reg)
        if path == "search":
            return prove(lhs, rhs, engine=eng, registry=reg, method="search", prefer="shortest")
        if path == "eas":
            return prove(lhs, rhs, engine=eng, registry=reg, method=ExpandAndSimplify())
        if path == "certify":
            chain = ExpandAndSimplify().prove(lhs, rhs, registry=reg, engine=eng)
            return certify(Goal(lhs, rhs), chain, registry=reg, engine=eng)
        if path == "show_equal":
            return show_equal(lhs, rhs, engine=eng, registry=reg)
    except jacopy.errors.JacoPyError:
        return None
    raise AssertionError(path)


def _closed(lhs, rhs, eng, reg):
    out = []
    for p in PATHS:
        res = _run(p, lhs, rhs, eng, reg)
        if res is not None and getattr(res, "status", "CLOSED") == "CLOSED":
            out.append(p)
    return out


def _setting():
    from jacopy.central.algebroid.context import algebroid
    from jacopy.packages.metric_affine.e_connection import e_connection

    A = algebroid("A")
    return A, e_connection(A, "C"), e_connection(A, "D"), frame("e", bundle=A.bundle)


def test_the_derived_context_carries_its_connection():
    from jacopy.packages.metric_affine.derived import derived_algebroid

    A, C, D, _ = _setting()
    dc, dd = derived_algebroid(A, C), derived_algebroid(A, D)
    assert dc != dd and hash(dc) != hash(dd)
    assert dc.carrier.base == A.carrier and dc.carrier.derivation == C
    twin = derived_algebroid(A, C)
    assert twin == dc and hash(twin) == hash(dc)
    # the default display name names the connection
    assert dc.name == "A^C" and dd.name == "A^D"
    # a display name is a notation: the same base and connection, the same derived structure's nodes apart
    # from the name
    named = derived_algebroid(A, C, name="custom")
    assert named.carrier.base == A.carrier and named.carrier.derivation == C


def test_the_nodes_of_two_connections_are_two_nodes():
    from jacopy.central.algebroid.calculus import algebroid_calculus
    from jacopy.central.algebroid.operators import jacobiator
    from jacopy.central.objects import functions
    from jacopy.packages.metric_affine.derived import derived_algebroid
    from jacopy.packages.metric_affine.e_connection import e_connection

    A, C, D, _ = _setting()
    (f,) = functions("f", registry=PropertyRegistry())
    u, v, w = A.sections("u v w")
    dc, dd = derived_algebroid(A, C), derived_algebroid(A, D)
    pairs = ((dc.anchor(u), dd.anchor(u)), (dc.bracket(u, v), dd.bracket(u, v)), (dc.D(f), dd.D(f)),
             (jacobiator(dc, u, v, w), jacobiator(dd, u, v, w)),
             (algebroid_calculus(dc).d, algebroid_calculus(dd).d),
             (e_connection(dc)(u, v), e_connection(dd)(u, v)))
    for x, y in pairs:
        assert x != y


def test_a_bridge_proved_under_one_connection_does_not_close_the_other():
    # gate r8 adversary S1: the C bridge cited under D, and the two one-step transcripts joined
    from jacopy.packages.metric_affine.admissible import modified_bracket
    from jacopy.packages.metric_affine.derived import derived_algebroid, derived_engine
    from jacopy.proof.theorems import Theorem, TheoremDefinition

    A, C, D, fr = _setting()
    reg = PropertyRegistry()
    u, v = A.sections("u v")
    dc, dd = derived_algebroid(A, C), derived_algebroid(A, D)
    ec = derived_engine(A, dc, C, fr, registry=reg)
    ed = derived_engine(A, dd, D, fr, registry=reg)
    lc, ld = modified_bracket(A, C, fr, u, v), modified_bracket(A, D, fr, u, v)
    assert _closed(lc, ld, ed, reg) == []
    # each bridge holds for its own connection on every path
    assert _closed(dc.bracket(u, v), lc, ec, reg) == list(PATHS)
    assert _closed(dd.bracket(u, v), ld, ed, reg) == list(PATHS)
    # the C bridge does not reach D's node, nor D's engine C's node
    assert _closed(dc.bracket(u, v), ld, ed, reg) == []
    assert _closed(dd.bracket(u, v), lc, ec, reg) == []
    p = prove(lc, dc.bracket(u, v), registry=reg, engine=ec)
    assert p.status == "CLOSED"
    q = prove(dc.bracket(u, v), ld, registry=reg, engine=ed)
    assert q.status != "CLOSED"
    joined = certify(Goal(lc, ld), ProofChain((*p.chain, *q.chain)), registry=reg, engine=ed)
    assert joined.status != "CLOSED"
    th = Theorem("C-bridge", "modified C bracket equals its derived bracket", lc, dc.bracket(u, v), p.chain,
                 owner=A).with_structural_requires(registry=reg)
    ed.register(TheoremDefinition(th))
    assert _closed(lc, ld, ed, reg) == []


def test_the_engine_refuses_what_is_not_the_context_s_own():
    from jacopy.central.algebroid.context import algebroid
    from jacopy.central.objects.bundle import TM
    from jacopy.packages.metric_affine.derived import derived_algebroid, derived_engine
    from jacopy.packages.metric_affine.e_connection import e_connection

    A, C, D, fr = _setting()
    reg = PropertyRegistry()
    dc = derived_algebroid(A, C)
    with pytest.raises(ValueError, match="connection"):
        derived_engine(A, dc, D, fr, registry=reg)
    # a connection of another algebroid on the same bundle is not a connection of A
    B = algebroid("B", A.bundle)
    with pytest.raises(ValueError, match="connection"):
        derived_algebroid(A, e_connection(B, "C"))
    # a frame of another bundle
    with pytest.raises(ValueError, match="frame"):
        derived_engine(A, dc, C, frame("e", bundle=TM), registry=reg)
    with pytest.raises(ValueError, match="frame"):
        derived_engine(A, dc, C, frame("e", bundle=Bundle("F")), registry=reg)
    # another base
    with pytest.raises(ValueError):
        derived_engine(B, dc, C, fr, registry=reg)


def test_a_named_derived_context_has_its_own_bridge():
    # gate r8 adversary M2: derived_algebroid(A, name="custom") was refused by its own engine
    from jacopy.central.objects import functions
    from jacopy.packages.metric_affine.admissible import modified_bracket
    from jacopy.packages.metric_affine.derived import derived_algebroid, derived_engine, derived_is_projected

    A, C, _, fr = _setting()
    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    u, v = A.sections("u v")
    named = derived_algebroid(A, C, name="custom")
    assert derived_is_projected(A, named) is False
    eng = derived_engine(A, named, C, fr, registry=reg)
    assert _closed(named.bracket(u, v), modified_bracket(A, C, fr, u, v), eng, reg) == list(PATHS)
    assert _closed(named.act(u, f), A.act(u, f), eng, reg) == list(PATHS)


def test_the_projected_context_carries_its_projector():
    from jacopy.central.algebroid.context import algebroid
    from jacopy.central.algebroid.locality import locality_projector
    from jacopy.packages.metric_affine.derived import derived_algebroid, derived_engine, derived_is_projected
    from jacopy.packages.metric_affine.e_connection import e_connection

    A = algebroid("A", declare=("regular",))
    C, fr = e_connection(A, "C"), frame("e", bundle=A.bundle)
    P, Q = locality_projector(A, "P"), locality_projector(A, "Q")
    hp, hq, plain = derived_algebroid(A, C, projector=P), derived_algebroid(A, C, projector=Q), derived_algebroid(A, C)
    assert hp != hq and hp != plain
    assert hp.name == "A^C" + chr(0x302)
    assert derived_is_projected(A, hp) is True and derived_is_projected(A, plain) is False
    reg = PropertyRegistry()
    derived_engine(A, hp, C, fr, registry=reg, projector=P)
    with pytest.raises(ValueError, match="projector"):
        derived_engine(A, hp, C, fr, registry=reg, projector=Q)
    with pytest.raises(ValueError, match="projector"):
        derived_engine(A, hp, C, fr, registry=reg)
    with pytest.raises(ValueError, match="projector"):
        derived_engine(A, plain, C, fr, registry=reg, projector=P)


def test_the_old_call_says_what_to_write():
    from jacopy.central.algebroid.context import Algebroid
    from jacopy.packages.metric_affine.derived import derived_algebroid

    A, C, _, _ = _setting()
    with pytest.raises(TypeError, match=r"derived_algebroid\(base, connection"):
        derived_algebroid(A)
    with pytest.raises(TypeError, match="projector="):
        derived_algebroid(A, C, projected=True)
    with pytest.raises(TypeError, match="connection"):
        Algebroid("A^∇", A.bundle, base=A, derivation="∇")
