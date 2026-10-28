"""Phase 2.5 round 2, lane T item 2: the bare-name resolution types the node it builds (F25G T2a S1).

``OwnerResolutionDefinition`` rebuilt a bare-name node (``AnchoredVF("E", …)``)
with the engine's E identity without asking whether its operands are sections
of E's bundle: ``ρ_E([p,q]_E) = [ρp, ρq]`` with ``p, q ∈ Γ(F)`` closed, while
its owned spelling is INVALID. Now the resolved node is re-typed (it must be
SHOWN typed against E's bundle, else it is not resolved), and the generic
algebroid rules fire only on a node that carries an identity and is a typed
site (positive typing, T2a K1).
"""

import pytest

from jacopy.algebra.derivation import Act
from jacopy.algebra.lie_bracket_vf import LieBracketVF
from jacopy.central.algebroid import algebroid, algebroid_engine
from jacopy.central.algebroid.context import AlgebroidBracket, AnchoredVF, EMetric, resolve_bare_name
from jacopy.central.objects import functions
from jacopy.core.expr import Neg, Product, Sum
from jacopy.core.registry import PropertyRegistry
from jacopy.proof.result import prove


@pytest.fixture
def cast():
    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    E = algebroid("E", declare=("anchor-morphism", "right-leibniz", "metric", "metric-invariance"))
    F = algebroid("F")
    p, q, r = F.sections("p q r")
    u, v, w = E.sections("u v w")
    return reg, f, E, F, (p, q, r), (u, v, w), algebroid_engine(E, registry=reg)


def test_a_bare_name_over_another_structure_s_sections_is_not_resolved(cast):
    reg, f, E, F, (p, q, r), (u, v, w), eng = cast
    assert resolve_bare_name(E, AlgebroidBracket("E", p, q), reg) is None
    assert resolve_bare_name(E, AlgebroidBracket("E", u, v), reg) is not None


@pytest.mark.parametrize("which", ["anchor-morphism", "right-leibniz", "metric-invariance",
                                   "anchor-linearity", "bilinearity", "metric-bilinearity", "metric-symmetry"])
def test_the_bare_spelling_over_foreign_sections_never_closes(cast, which):
    reg, f, E, F, (p, q, r), (u, v, w), eng = cast
    B = lambda a, b: AlgebroidBracket("E", a, b)  # noqa: E731
    rho = lambda s: AnchoredVF("E", s)  # noqa: E731
    G = lambda a, b: EMetric("E", a, b)  # noqa: E731
    goals = {
        "anchor-morphism": (rho(B(p, q)), LieBracketVF(rho(p), rho(q))),
        "right-leibniz": (B(p, Product(f, q)), Sum(Product(f, B(p, q)), Product(Act(rho(p), f), q))),
        "metric-invariance": (Act(rho(p), G(q, r)), Sum(G(B(p, q), r), G(q, B(p, r)))),
        "anchor-linearity": (rho(Product(f, p)), Product(f, rho(p))),
        "bilinearity": (B(Sum(p, q), r), Sum(B(p, r), B(q, r))),
        "metric-bilinearity": (G(Product(f, p), q), Product(f, G(p, q))),
        "metric-symmetry": (G(p, q), G(q, p)),
    }
    lhs, rhs = goals[which]
    assert prove(lhs, rhs, engine=eng, registry=reg).status != "CLOSED"


def test_the_bare_spelling_over_its_own_sections_still_closes(cast):
    reg, f, E, F, (p, q, r), (u, v, w), eng = cast
    B = lambda a, b: AlgebroidBracket("E", a, b)  # noqa: E731
    rho = lambda s: AnchoredVF("E", s)  # noqa: E731
    G = lambda a, b: EMetric("E", a, b)  # noqa: E731
    for lhs, rhs in (
        (rho(B(u, v)), LieBracketVF(rho(u), rho(v))),
        (B(u, Product(f, v)), Sum(Product(f, B(u, v)), Product(Act(rho(u), f), v))),
        (rho(Product(f, u)), Product(f, rho(u))),
        (G(u, v), G(v, u)),
        (B(Sum(u, v), w), Sum(B(u, w), B(v, w))),
    ):
        res = prove(lhs, rhs, engine=eng, registry=reg)
        assert res.status == "CLOSED", lhs
        assert any("owner resolution" in a.name for a in res.requires), lhs


def test_wrong_fix_resolution_without_the_typing(cast, monkeypatch):
    import jacopy.central.algebroid.context as C

    reg, f, E, F, (p, q, r), (u, v, w), eng = cast
    monkeypatch.setattr(C, "kind_of", lambda *a, **k: type("K", (), {"known": True})(), raising=False)
    import jacopy.central.objects.kind as K

    monkeypatch.setattr(K, "kind_of", lambda *a, **k: type("K", (), {"known": True})())
    assert resolve_bare_name(E, AlgebroidBracket("E", p, q), reg) is not None
