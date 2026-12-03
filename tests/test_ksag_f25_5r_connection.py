"""K-SAG Faz 2.5 round 5, lane R: an E-connection is bound to its algebroid.

T5-R1 (in-round S, KS-4; F25G4 T2b K-N6): two algebroids E and E2 on one
bundle with different anchors (ρ, σ) had EQUAL E-connections
(``e_connection(E) == e_connection(E2)``: a connection was name + bundle), so
``∇_u f`` was one node and each algebroid's anchored Leibniz rule
``∇_u f = ρ(u)(f)`` claimed the other's connection:
``prove(∇^{E2}_u f, ρ(u)(f))`` CLOSED with E's engine, requires=[]. The
connection (and every node recorded on it: ``∇_u``, ``T⁰``, ``R⁰``, ``Q``,
``Γ``, ``ω``) now carries the algebroid carrier, and the E-connection rules ask
that identity, not the bundle.
"""

import pickle

import pytest

from jacopy.algebra.derivation import Act
from jacopy.central.algebroid.context import algebroid, tangent_algebroid
from jacopy.central.objects import Bundle, functions
from jacopy.central.objects.bundle import TM
from jacopy.central.objects.connection import Connection
from jacopy.central.objects.frame import Frame
from jacopy.core.registry import PropertyRegistry
from jacopy.proof.result import prove
import importlib

EC = importlib.import_module("jacopy.packages.metric_affine.e_connection")
from jacopy.packages.metric_affine.frame_components import connection_coefficient
from jacopy.packages.metric_affine.metric import NonMetricityExpansionDefinition, metric, nonmetricity
from jacopy.packages.metric_affine.torsion_curvature import curvature, torsion


def _two():
    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    B = Bundle("EN")
    E, E2 = algebroid("E", B), algebroid("E2", B, anchor_name="σ")
    (u,) = E.sections("u")
    return reg, f, E, E2, u


def _scalar(alg_engine, conn_alg, anchor_alg):
    reg, f, E, E2, u = _two()
    algs = {"E": E, "E2": E2}
    n = EC.e_connection(algs[conn_alg])
    eng = EC.e_connection_engine(algs[alg_engine], registry=reg)
    return prove(n(u, f), Act(algs[anchor_alg].anchor(u), f), engine=eng, registry=reg)


def test_t5r1_one_algebroids_anchor_never_acts_through_anothers_connection():
    reg, f, E, E2, u = _two()
    assert EC.e_connection(E) != EC.e_connection(E2)
    assert EC.e_connection(E)(u, f) != EC.e_connection(E2)(u, f)
    assert _scalar("E", "E2", "E").status != "CLOSED"
    assert _scalar("E2", "E", "E2").status != "CLOSED"


def test_t5r1_twin_each_engine_on_its_own_connection():
    assert _scalar("E", "E", "E").status == "CLOSED"
    assert _scalar("E2", "E2", "E2").status == "CLOSED"


def test_t5r1_wrong_fix_the_bundle_decides(monkeypatch):
    # the old ownership test (the bundle alone) brings the false PROVED back
    monkeypatch.setattr(EC, "owns_connection_node", lambda alg, structure, bundle: EC._same_bundle_id(bundle, alg.bundle))
    assert _scalar("E", "E2", "E").status == "CLOSED"


def test_kn6_every_node_recorded_on_a_connection_keeps_its_algebroid():
    reg, f, E, E2, u = _two()
    v, w = E.sections("v w")
    n, n2 = EC.e_connection(E), EC.e_connection(E2)
    assert torsion(n, u, v) != torsion(n2, u, v) and curvature(n, u, v, w) != curvature(n2, u, v, w)
    assert not EC.ETorsionExpansionDefinition(E).matches(torsion(n2, u, v))
    assert not EC.ECurvatureExpansionDefinition(E).matches(curvature(n2, u, v, w))
    assert EC.ETorsionExpansionDefinition(E).matches(torsion(n, u, v))
    g = metric("g", bundle=E.bundle)
    Q, Q2 = nonmetricity(n, g, u, v, w), nonmetricity(n2, g, u, v, w)
    assert Q != Q2
    rule = NonMetricityExpansionDefinition(E)
    assert rule.matches(Q) and not rule.matches(Q2)
    fr = Frame("e", bundle=E.bundle, index_base=0)  # the test counts positions from 0: declared (F26-T fix round 9)
    assert connection_coefficient(n, fr, 0, 0, 1) != connection_coefficient(n2, fr, 0, 0, 1)
    for x in (n.op(u), torsion(n, u, v), Q, connection_coefficient(n, fr, 0, 0, 1)):
        assert pickle.loads(pickle.dumps(x)) == x
    # the torsion's own expansion keeps the connection: ∇ of E, not a bare one
    t = EC.ETorsionExpansionDefinition(E).rewrite(torsion(n, u, v))
    assert any(getattr(getattr(c, "op", None), "structure", None) == E.carrier for c in t.children[:1])


def test_kn6_plain_and_tangent_connections_are_unchanged():
    plain = Connection("∇", bundle=Bundle("EN"))
    assert plain.structure is None and plain == Connection("∇", bundle=Bundle("EN"))
    assert EC.e_connection(tangent_algebroid()) == Connection("∇")  # the reduction to TM is literal
    assert Connection("∇").structure is None and Connection("∇").bundle == TM
    E = algebroid("E", Bundle("EN"))
    assert EC.e_connection(E) != plain  # an E-connection is a connection OF E
    with pytest.raises(ValueError):
        Connection("∇", bundle=Bundle("Other"), algebroid=E)
