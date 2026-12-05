"""Every node derived from a frame carries the frame's identity: name, bundle AND index base (K-SAG F26-T fix round
10, item 4; gate r10 findings MK S-1, M-1).

``frame("e", index_base=0)`` and ``frame("e")`` are two frames (the base is part of a frame's identity: their
indices are ``0 … n−1`` and ``1 … n``). The duality ``⟨e^a, e_b⟩ = δ^a_b`` holds between a frame and ITS OWN dual
coframe. The duality rule rebuilt the coframe's frame from the name and the bundle alone, so with the default base:
on a frame declared ``index_base=0`` the duality never fired (the 0-based user lost the definition of the dual
basis), and the coframe of the 0-based frame was paired with a field of the 1-based one. The frame a node belongs
to is read from the node by one function, :func:`jacopy.central.objects.frame.frame_of`.
"""

from __future__ import annotations

import jacopy
import jacopy.packages.metric_affine as MA
from jacopy.central.objects.frame import (
    Coframe, CoframeField, Frame, FrameField, frame_of, frame_sum, kronecker_delta,
)
from jacopy.core.expr import Integer, Product
from jacopy.proof import certify
from jacopy.proof.result import Goal, prove
from jacopy.proof.strategies import ExpandAndSimplify
from jacopy.proof.verifier import show_equal

PATHS = ("prove", "search", "eas", "certify", "show_equal")
_REG = jacopy.PropertyRegistry()
_NABLA = jacopy.connection()
_ONE = Integer(1)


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


def _frames():
    """``(tag, frame, three of its positions k, j, m)`` — bases 0 and 1, rank declared and not."""
    r3 = jacopy.tangent_bundle(dim=3)
    return (
        ("TM base 0", jacopy.frame("e", index_base=0), (0, 2, 1)),
        ("TM base 1", jacopy.frame("e"), (1, 3, 2)),
        ("rank 3 base 0", jacopy.frame("e", bundle=r3, index_base=0), (0, 2, 1)),
        ("rank 3 base 1", jacopy.frame("e", bundle=r3), (1, 3, 2)),
        ("rank 3 base 5", jacopy.frame("e", bundle=r3, index_base=5), (5, 7, 6)),
    )


def test_the_frame_of_a_node_is_read_from_the_node():
    for _tag, fr, (k, _j, _m) in _frames():
        co = fr.dual()
        assert frame_of(fr.field(k)) == fr and frame_of(co.field(k)) == fr
        assert frame_of(fr.field("a")) == fr and frame_of(co.field("a")) == fr
        assert co.dual() == fr and fr.dual().dual() == fr
        assert frame_of(MA.connection_coefficient(_NABLA, fr, k, k, k)) == fr


def _derived_nodes(fr):
    """One node of every class that carries a frame's identity, with the name ``s`` among its indices."""
    from jacopy.central.tangent.anholonomy import anholonomy_coefficient
    from jacopy.packages.poisson.core import poisson_structure
    from jacopy.packages.poisson.tilde import tilde_anholonomy_coefficient

    g = MA.metric("g", bundle=fr.bundle)
    pi = poisson_structure("π")
    return {
        "frame field": fr.field("s"),
        "coframe field": fr.dual().field("s"),
        "connection coefficient": MA.connection_coefficient(_NABLA, fr, "s", "a", "b"),
        "connection form": MA.connection_form(_NABLA, fr, "s", "a"),
        "anholonomy coefficient": anholonomy_coefficient(fr, "s", "a", "b"),
        "inverse metric component": MA.inverse_metric_component(g, fr, "a", "s"),
        "non-metricity form": MA.nonmetricity_form(_NABLA, g, fr, "a", "s"),
        "tilde anholonomy coefficient": tilde_anholonomy_coefficient(pi, fr, "a", "b", "s"),
    }


def test_every_derived_node_keeps_its_frame_when_it_is_rebuilt():
    """The sibling sweep, run: a rename of the dummy, a substitution of a position, a pickle and a copy each
    rebuild the node; the frame it belongs to (:func:`frame_of`) must be the same frame afterwards."""
    import copy
    import pickle

    from jacopy.central.objects.frame import FrameIndex

    for tag, fr, (k, _j, _m) in _frames()[:3]:
        for kind, node in _derived_nodes(fr).items():
            assert frame_of(node) == fr, (tag, kind)
            summed = frame_sum(fr, "s", node)
            renamed = summed.with_dummy(FrameIndex("t")).body
            placed = summed.substitute_dummy_with(FrameIndex(str(k)))
            for what, other in (("renamed", renamed), ("at a position", placed),
                                ("pickled", pickle.loads(pickle.dumps(node))), ("copied", copy.deepcopy(node))):
                assert frame_of(other) == fr, (tag, kind, what)
                assert type(other) is type(node), (tag, kind, what)
            # the same node on the frame of the other base is another node
            twin_frame = jacopy.frame(fr.name, bundle=fr.bundle, index_base=fr.index_base + 1)
            assert _derived_nodes(twin_frame)[kind] != node, (tag, kind)


def test_the_duality_fires_on_a_frame_of_any_declared_base():
    """Gate r10, MK M-1: on ``frame("e", index_base=0)`` these stayed open on every path."""
    for tag, fr, (k, j, m) in _frames():
        co = fr.dual()
        eng = MA.metric_affine_engine(registry=_REG, decompositions=[(_NABLA, fr)])
        assert _closed(jacopy.pairing(co.field(k), fr.field(j)), kronecker_delta(k, j), eng) == list(PATHS), tag
        assert _closed(jacopy.pairing(co.field(k), fr.field(k)), _ONE, eng) == list(PATHS), tag
        assert _closed(jacopy.pairing(co.field("a"), fr.field("b")), kronecker_delta("a", "b"), eng) == list(PATHS), tag
        gamma = lambda a: MA.connection_coefficient(_NABLA, fr, a, j, m)  # noqa: E731
        lhs = frame_sum(fr, "s", Product(gamma("s"), jacopy.pairing(co.field(k), fr.field("s"))))
        assert _closed(lhs, gamma(k), eng) == list(PATHS), tag
        # the false twin: another component
        assert _closed(lhs, gamma(j), eng) == [], tag


def test_two_frames_of_one_name_and_two_bases_are_not_dual_to_each_other():
    """Gate r10, MK S-1: ``⟨e0^1, e1_1⟩ = 1`` closed "assumption-free" (if e0 is e1 renumbered it is
    ``⟨e0^1, e0_0⟩ = 0``; if the two are unrelated the pairing is an arbitrary matrix)."""
    for bundle in (None, jacopy.tangent_bundle(dim=3)):
        kw = {} if bundle is None else {"bundle": bundle}
        e1, e0 = jacopy.frame("e", **kw), jacopy.frame("e", index_base=0, **kw)
        assert e1 != e0
        eng = MA.metric_affine_engine(registry=_REG)
        pr = jacopy.pairing
        assert _closed(pr(e0.dual().field("a"), e1.field("b")), kronecker_delta("a", "b"), eng) == []
        assert _closed(pr(e0.dual().field(1), e1.field(1)), _ONE, eng) == []
        assert _closed(pr(e1.dual().field("a"), e0.field("b")), kronecker_delta("a", "b"), eng) == []
        assert _closed(pr(e1.dual().field(1), e0.field(1)), _ONE, eng) == []
        assert _closed(pr(e0.dual().field(1), e1.field(2)), jacopy.Zero, eng) == []
        # each frame with its own dual
        assert _closed(pr(e1.dual().field("a"), e1.field("b")), kronecker_delta("a", "b"), eng) == list(PATHS)
        assert _closed(pr(e0.dual().field("a"), e0.field("b")), kronecker_delta("a", "b"), eng) == list(PATHS)


def test_no_library_code_builds_a_frame_from_a_name_and_a_bundle_alone():
    """The sibling sweep as a test: outside ``frame.py`` (where the frame, its dual and :func:`frame_of` are
    defined) no call of ``Frame(…)`` / ``Coframe(…)`` and no call of a field constructor omits ``index_base``."""
    import ast
    import pathlib

    root = pathlib.Path(jacopy.__file__).parent
    names = {Frame.__name__, Coframe.__name__, FrameField.__name__, CoframeField.__name__}
    bare = []
    for path in sorted(root.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.Call):
                continue
            fn = node.func
            called = fn.attr if isinstance(fn, ast.Attribute) else getattr(fn, "id", None)
            if called not in names:
                continue
            passed = {k.arg for k in node.keywords}
            if "index_base" not in passed and None not in passed:
                bare.append(f"{path.relative_to(root)}:{node.lineno} {called}")
    assert bare == [], bare
