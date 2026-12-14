"""An object derived from another one carries its ORIGIN in its identity
(K-SAG F26-T fix round 6, gate r6 S-1, S-2 and their siblings).

Two objects are equal only when their equality comes from a definition or a
declaration; a name is a notation. A component of a frame is the pair
(frame, index); the inverse of a metric is determined by that metric. Each
row below builds two objects of DIFFERENT origin that print alike (the same
name, or names that a join makes alike) and asserts that they are different
nodes and that no proof path closes their equality; the twin built twice from
the SAME origin stays equal and closes on every path.
"""

from __future__ import annotations

import pytest

import jacopy
from jacopy.central.objects import forms
from jacopy.central.objects.bundle import Bundle
from jacopy.central.objects.frame import coframe, frame
from jacopy.central.objects.interior import Interior
from jacopy.central.objects.metric import InverseMetric, metric
from jacopy.central.tangent.tangent_expansion import tangent_engine
from jacopy.core.order import structural_key
from jacopy.core.registry import PropertyRegistry
from jacopy.proof import certify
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


def _closed_paths(lhs, rhs):
    reg = PropertyRegistry()
    eng = tangent_engine(registry=reg)
    out = []
    for p in PATHS:
        res = _run(p, lhs, rhs, eng, reg)
        status = getattr(res, "status", None)
        if res is not None and (status == "CLOSED" if status is not None else True):
            out.append(p)
    return out


(_a,) = forms("a", degree=1)


def _distinct(u, v):
    assert u != v and v != u
    assert structural_key(u) != structural_key(v)


# --- S-1: a frame component is (frame, index) ---------------------------------------------


# (K-SAG F26-T fix round 10, item 5 (c): an index label does not start with a digit, so the rows that joined the
# frame ``e`` with the index ``1_2`` now join it with the index ``a_2``, against the frame ``e_a`` with the index
# ``2``: the same two origins that print alike.)


def test_two_frame_components_that_print_alike_are_two_sections():
    u, v = frame("e").field("a_2"), frame("e_a").field("2")
    assert repr(u) == repr(v)  # the display joins frame and index: unchanged
    _distinct(u, v)
    assert u.base_name == "e" and u.index == "a_2" and v.base_name == "e_a" and v.index == "2"
    assert _closed_paths(Interior(u)(_a), Interior(v)(_a)) == []


def test_two_coframe_components_that_print_alike_are_two_forms():
    s, t = coframe("e").field("a^2"), coframe("e^a").field("2")
    assert repr(s) == repr(t)
    _distinct(s, t)
    (X,) = jacopy.central.objects.vector_fields("X")
    assert _closed_paths(Interior(X)(s), Interior(X)(t)) == []


def test_a_frame_component_built_twice_from_one_frame_is_one_section():
    u, w = frame("e").field("a_2"), frame("e").field("a_2")
    assert u == w and hash(u) == hash(w) and structural_key(u) == structural_key(w)
    assert _closed_paths(Interior(u)(_a), Interior(w)(_a)) == list(PATHS)
    s, t = coframe("e").field("a^2"), coframe("e").field("a^2")
    assert s == t and hash(s) == hash(t)


def test_a_frame_component_of_another_bundle_is_another_section():
    E = Bundle("E")
    _distinct(frame("e").field("a"), frame("e", bundle=E).field("a"))
    _distinct(coframe("e").field("a"), coframe("e", bundle=E).field("a"))


def test_index_renaming_keeps_the_frame():
    from jacopy.central.objects.frame import FrameIndex

    u = frame("e_c").field("a")
    w = u.substitute_atom(FrameIndex("a"), FrameIndex("b"))
    assert w == frame("e_c").field("b") and w != frame("e").field("c_b")
    assert repr(w) == repr(frame("e").field("c_b"))  # the two print alike


# --- S-2: the inverse of a metric is determined by that metric ----------------------------


def test_the_inverses_of_two_metrics_under_one_name_are_two_tensors():
    g, h = metric("g"), metric("h")
    k_g, k_h = g.inverse("k"), h.inverse("k")
    assert repr(k_g) == repr(k_h) == "k"  # the chosen name still displays
    _distinct(k_g, k_h)
    assert k_g.metric == g and k_h.metric == h
    assert _closed_paths(k_g(_a, _a), k_h(_a, _a)) == []


def test_the_inverse_of_a_metric_built_twice_is_one_tensor():
    k1, k2 = metric("g").inverse("k"), metric("g").inverse("k")
    assert k1 == k2 and hash(k1) == hash(k2) and structural_key(k1) == structural_key(k2)
    assert metric("g").inverse() == metric("g").inverse()
    assert _closed_paths(k1(_a, _a), k2(_a, _a)) == list(PATHS)


def test_a_declared_inverse_metric_is_not_the_inverse_of_a_metric_it_does_not_name():
    # an inverse metric declared by name inverts no metric the library knows:
    # nothing makes it g's inverse (no definition, no declaration)
    g = metric("g")
    declared = InverseMetric("g⁻¹")
    assert declared.metric is None
    _distinct(declared, g.inverse())
    assert _closed_paths(declared(_a, _a), g.inverse()(_a, _a)) == []
    assert InverseMetric("h") == InverseMetric("h")


def test_the_inverse_of_a_metric_of_another_bundle_is_another_tensor():
    E = Bundle("E")
    _distinct(metric("g").inverse("k"), metric("g", bundle=E).inverse("k"))


# --- found by the round-6 identity sweep; closing them changes a public API or a design --------
# (strict xfail: an XPASS means the gap closed and the test must become a plain test)


def _metric_affine_closed_paths(lhs, rhs):
    from jacopy.packages.metric_affine.metric_affine_expansion import metric_affine_engine

    reg = PropertyRegistry()
    eng = metric_affine_engine(registry=reg)
    return [p for p in PATHS
            if (lambda r: r is not None and getattr(r, "status", "CLOSED") == "CLOSED")(_run(p, lhs, rhs, eng, reg))]


def _inverse_contraction(g, F, G):
    """``Σ_s g^{as} g(G_s, G_c)`` with ``g^{as}`` the component on the frame ``F``."""
    from jacopy.central.objects.frame import frame_sum
    from jacopy.core.expr import Product
    from jacopy.packages.metric_affine.metric import inverse_metric_component

    return frame_sum(G, "s", Product(inverse_metric_component(g, F, "a", "s"), g(G.field("s"), G.field("c"))))


def test_the_inverse_metric_component_is_read_in_one_frame():
    # sweep row D03b: g^{ab} := g^{-1}(e^a, e^b) is a component ON A FRAME; the components on two frames are
    # two functions, and the defining contraction Σ_s g^{as} g(e_s, e_c) = δ^a_c holds on the frame of g^{as} only
    from jacopy.central.objects.frame import kronecker_delta
    from jacopy.packages.metric_affine.metric import inverse_metric_component, metric as pmetric

    g = pmetric("g")
    e, f = frame("e"), frame("f")
    _distinct(inverse_metric_component(g, e, "a", "b"), inverse_metric_component(g, f, "a", "b"))
    assert inverse_metric_component(g, e, "a", "b").frame_identity == ("e", e.bundle, e.index_base)
    zero_based = frame("e", index_base=0)  # the index base is a field of the frame's identity, carried too
    _distinct(inverse_metric_component(g, e, "a", "b"), inverse_metric_component(g, zero_based, "a", "b"))
    # the round-6 probe: one component summed against the legs of two frames
    x, y = _inverse_contraction(g, e, e), _inverse_contraction(g, e, f)
    assert _metric_affine_closed_paths(x, y) == []
    # the component of frame e summed against the legs of frame f is not the defining contraction
    assert _metric_affine_closed_paths(y, kronecker_delta("a", "c")) == []
    # each frame's component contracts with its own legs: both sides are δ^a_c (a true equality)
    assert _metric_affine_closed_paths(x, kronecker_delta("a", "c")) == list(PATHS)
    assert _metric_affine_closed_paths(x, _inverse_contraction(g, f, f)) == list(PATHS)


def test_the_inverse_metric_component_of_one_frame_built_twice_is_one_function():
    from jacopy.packages.metric_affine.metric import inverse_metric_component, metric as pmetric

    g = pmetric("g")
    c1, c2 = inverse_metric_component(g, frame("e"), "b", "a"), inverse_metric_component(pmetric("g"), frame("e"), "a", "b")
    assert c1 == c2 and hash(c1) == hash(c2) and structural_key(c1) == structural_key(c2)
    assert _metric_affine_closed_paths(_inverse_contraction(g, frame("e"), frame("e")),
                                       _inverse_contraction(pmetric("g"), frame("e"), frame("e"))) == list(PATHS)


def test_the_inverse_metric_component_takes_a_frame_of_the_metric_bundle():
    from jacopy.packages.metric_affine.metric import inverse_metric_component, metric as pmetric

    with pytest.raises(ValueError):
        inverse_metric_component(pmetric("g"), frame("e", bundle=Bundle("E")), "a", "b")
    with pytest.raises(TypeError):
        inverse_metric_component(pmetric("g"), "e", "a", "b")


# --- round 7: the derived context E^∇ carries its base (sweep rows D15-D17; gate r7 adversary S2) -------------
# The anchor and the bracket of derived_algebroid(B) are DEFINED from B's: the derived contexts of two bases
# (one name, one bundle, anchors ρ and σ) are two structures, and so is a caller's algebroid named "A^∇". Since
# round 8 the context also records its connection (each base's own E-connection "∇" here; the connection rows are
# test_contract_derived_connection.py).


def _two_bases():
    from jacopy.central.algebroid.context import algebroid

    E = Bundle("E")
    return E, algebroid("A", E, anchor_name="ρ"), algebroid("A", E, anchor_name="σ")


def _derived(base, projector=None):
    from jacopy.packages.metric_affine.derived import derived_algebroid
    from jacopy.packages.metric_affine.e_connection import e_connection

    return derived_algebroid(base, e_connection(base), projector=projector)


def _derived_closed_paths(base, lhs, rhs, reg):
    from jacopy.packages.metric_affine.derived import derived_engine
    from jacopy.packages.metric_affine.e_connection import e_connection

    eng = derived_engine(base, _derived(base), e_connection(base), frame("e", bundle=base.bundle), registry=reg)
    return [p for p in PATHS
            if (lambda r: r is not None and getattr(r, "status", "CLOSED") == "CLOSED")(_run(p, lhs, rhs, eng, reg))]


def test_the_derived_context_carries_its_base():
    from jacopy.central.algebroid.context import algebroid
    from jacopy.central.algebroid.locality import locality_projector

    E, base, other = _two_bases()
    assert _derived(base) != _derived(other)
    assert _derived(base) != algebroid("A^∇", E)
    assert _derived(base).carrier.base == base.carrier
    assert _derived(base, locality_projector(base.with_declarations("regular"))) != _derived(base)
    twin = _derived(algebroid("A", E, anchor_name="ρ"))
    assert twin == _derived(base) and hash(twin) == hash(_derived(base))


def test_the_nodes_of_two_derived_contexts_are_two_nodes():
    from jacopy.central.algebroid.calculus import algebroid_calculus
    from jacopy.central.algebroid.context import algebroid
    from jacopy.central.algebroid.operators import jacobiator
    from jacopy.central.objects import functions
    from jacopy.packages.metric_affine.e_connection import e_connection

    E, base, other = _two_bases()
    (f,) = functions("f", registry=PropertyRegistry())
    u, v, w = base.sections("u v w")
    da, db, user = _derived(base), _derived(other), algebroid("A^∇", E)
    for x, y in ((da.anchor(u), db.anchor(u)), (da.bracket(u, v), db.bracket(u, v)), (da.D(f), db.D(f)),
                 (jacobiator(da, u, v, w), jacobiator(db, u, v, w)),
                 (algebroid_calculus(da).d, algebroid_calculus(db).d),
                 (e_connection(da)(u, v), e_connection(db)(u, v)),
                 (da.bracket(u, v), user.bracket(u, v)), (da.anchor(u), user.anchor(u))):
        _distinct(x, y)
    # the same base built twice gives the same derived nodes
    db2 = _derived(algebroid("A", E, anchor_name="σ"))
    assert db.bracket(u, v) == db2.bracket(u, v) and structural_key(db.anchor(u)) == structural_key(db2.anchor(u))
    # a copy with other declarations is the same structure (the base is kept)
    assert da.with_declarations("antisymmetric").carrier == da.carrier


def test_a_derived_context_reads_its_own_base_only():
    # gate r7 adversary S2: the engine built for A closed derived_algebroid(B).act(u,f) = A.act(u,f) and
    # derived_algebroid(B).bracket(u,v) = modified_bracket(A, ...) on five paths with no requirement; with
    # B's anchor and bracket zero and A's the transported vector-field bracket, the first reads 0 = 1
    from jacopy.central.algebroid.context import algebroid
    from jacopy.central.objects import functions
    from jacopy.packages.metric_affine.admissible import modified_bracket
    from jacopy.packages.metric_affine.e_connection import e_connection

    E, base, other = _two_bases()
    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    u, v = base.sections("u v")
    modified = modified_bracket(base, e_connection(base), frame("e", bundle=E), u, v)
    for wrong in (_derived(other), algebroid("A^∇", E)):
        assert _derived_closed_paths(base, wrong.act(u, f), base.act(u, f), reg) == []
        assert _derived_closed_paths(base, wrong.bracket(u, v), modified, reg) == []
    # the bridges of the base's own derived context still hold on every path
    own = _derived(algebroid("A", E, anchor_name="ρ"))
    assert _derived_closed_paths(base, own.act(u, f), base.act(u, f), reg) == list(PATHS)
    assert _derived_closed_paths(base, own.bracket(u, v), modified, reg) == list(PATHS)


# --- round 6b: a derived object holds EVERY identity field of its parents (second sweep) ----------------


def test_the_nonmetricity_records_the_bundle_of_its_metric():
    # sweep 2 row D04: Q(∇, g) recorded the metric by name and the CONNECTION's bundle; a metric on TM and one
    # on TM(dim=3) are two metrics, and the definition unfolds into the values of the metric it was built from
    from jacopy.central.objects import vector_fields
    from jacopy.central.objects.bundle import TangentBundle
    from jacopy.central.objects.connection import connection
    from jacopy.packages.metric_affine.metric import metric as pmetric, nonmetricity

    TM3 = TangentBundle(dim=3)
    X, Y, Z = vector_fields("X Y Z")
    nab = connection(bundle=TM3)
    q1, q2 = nonmetricity(nab, pmetric("g"), X, Y, Z), nonmetricity(nab, pmetric("g", bundle=TM3), X, Y, Z)
    _distinct(q1, q2)
    assert q1.metric_bundle == pmetric("g").bundle and q2.metric_bundle == TM3
    assert _metric_affine_closed_paths(q1, q2) == []
    twin = nonmetricity(connection(bundle=TM3), pmetric("g"), X, Y, Z)
    assert q1 == twin and hash(q1) == hash(twin)


def test_the_nonmetricity_form_records_its_connection_metric_and_frame():
    # sweep 2 rows D06-D08: Q_ab(∇, g) on a frame recorded the three parents by name only (every bundle read as TM)
    from jacopy.central.objects import vector_fields
    from jacopy.central.objects.bundle import TangentBundle
    from jacopy.central.objects.connection import connection
    from jacopy.core.pairing import Pairing
    from jacopy.packages.metric_affine.metric import metric as pmetric
    from jacopy.packages.metric_affine.nonmetricity_forms import nonmetricity_form

    TM3, TM2 = TangentBundle(dim=3), TangentBundle(dim=2)
    (X,) = vector_fields("X")
    nab, g, e = connection(), pmetric("g"), frame("e")
    q = nonmetricity_form(nab, g, e, "a", "b")
    q3 = nonmetricity_form(connection(bundle=TM3), pmetric("g", bundle=TM3), frame("e", bundle=TM3), "a", "b")
    _distinct(q, q3)
    _distinct(nonmetricity_form(nab, g, frame("e", bundle=TM3), "a", "b"),
              nonmetricity_form(nab, g, frame("e", bundle=TM2), "a", "b"))
    _distinct(q, nonmetricity_form(nab, pmetric("g", bundle=TM3), e, "a", "b"))
    _distinct(q, nonmetricity_form(connection(bundle=TM3), g, e, "a", "b"))
    assert _metric_affine_closed_paths(Pairing(q, X), Pairing(q3, X)) == []
    twin = nonmetricity_form(connection(), pmetric("g"), frame("e"), "a", "b")
    assert q == twin and hash(q) == hash(twin) and structural_key(q) == structural_key(twin)


def test_the_nonmetricity_form_refuses_a_metric_off_the_tangent_bundle():
    # Q_ab(∇, g) of a connection on TM and a metric on E is no pair (nonmetricity refuses it too); it was accepted
    # with the metric's bundle dropped: <Q_ab(∇, g_E), X> = <Q_ab(∇, g_TM), X> closed on five paths
    from jacopy.central.objects.bundle import TangentBundle
    from jacopy.central.objects.connection import connection
    from jacopy.packages.metric_affine.metric import metric as pmetric
    from jacopy.packages.metric_affine.nonmetricity_forms import nonmetricity_form

    with pytest.raises(ValueError):
        nonmetricity_form(connection(), pmetric("g", bundle=Bundle("E")), frame("e"), "a", "b")
    with pytest.raises(ValueError):  # two declared dimensions are two bundles
        nonmetricity_form(connection(bundle=TangentBundle(dim=3)), pmetric("g"), frame("e", bundle=TangentBundle(dim=2)), "a", "b")
