"""K-SAG phase 2.5, root 3 (lane K): identity by identity fields, not names.

Every finding of the F2B gates on this root is a regression test here:
the WRONG identity never closes (RESIDUAL), the RIGHT one of the same
family closes, and a simulated wrong fix (the old name-based decision,
monkeypatched) turns the wrong case CLOSED again — so each test is red
under the fix it guards against. The oracle part checks that the oracle
refutes the wrong identities ON ITS OWN (it never asks the library's
identity predicates; ``test_contract_identity_by_name.py``).

Findings: T2a S2 (metric identity), S4 (Φ = ρ by name), S5 (anchor
dropped by the linearity rewrite, and its M half), T1-K1 (owner by name),
T2b L1-5 (tilde anholonomy frame), L2-2 (SymPartCollect foreign bracket),
L4-1 (bound label capture), L4-2 (Γ/ω bundle), L4-3 (sum range / frame),
L4-4 (component input without a dimension), the J-004 family
(``[v_F, 0]_E``, ``[X_E, 0]_E``, ``g_E(v_F, 0)``, ``L_E(ω₂, u, 0)``; K1
item 2, K3 K-2) and K-60 (tangency from the map).
"""

from __future__ import annotations

import pytest

from jacopy.algebra.derivation import Act
from jacopy.central.algebroid import algebroid, algebroid_engine
from jacopy.central.algebroid import context as ctx
from jacopy.central.algebroid.context import EMetric, LocalityOperator
from jacopy.central.algebroid.operators import Predator, anchor_predator, predator, section_map
from jacopy.central.objects import Bundle, forms, functions, vector_fields
from jacopy.central.objects.bundle import TM, TangentBundle
from jacopy.core.expr import Integer, Neg, Product, Sum
from jacopy.core.pairing import Pairing
from jacopy.core.registry import PropertyRegistry
from jacopy.proof.result import prove


def _status(eng, lhs, rhs, reg):
    return prove(lhs, rhs, engine=eng, registry=reg).status


def _owner_by_name(monkeypatch):
    """Wrong fix: ownership decided by the NAME again (the pre-2.5 rules)."""
    original = ctx.owner_resolution

    def by_name(alg, node):
        if getattr(node, "_algebroid_name", None) == getattr(alg, "name", None):
            return "identity"
        return original(alg, node)

    monkeypatch.setattr(ctx, "owner_resolution", by_name)


def _frame_by_name(monkeypatch):
    """Wrong fix: a frame recognised by its NAME only."""
    import importlib

    fr = importlib.import_module("jacopy.central.objects.frame")
    monkeypatch.setattr(fr, "_same_frame",
                        lambda name, bundle, index_base, node: (fr.frame_identity_of(node) or (None,))[0] == name)


@pytest.fixture
def reg():
    return PropertyRegistry()


# --------------------------------------------------------------------- #
# T2a S2: metric invariance asks the metric's identity                   #
# --------------------------------------------------------------------- #


def _s2(reg):
    M = algebroid("E", declare=("metric",))
    a, b, c = M.sections("a b c")
    rhs = Sum(M.metric(M.bracket(a, b), c), M.metric(b, M.bracket(a, c)))
    eng = algebroid_engine(M, registry=reg)
    wrong = (Act(M.anchor(a), EMetric("E", b, c, metric_name="h")), Act(M.anchor(a), algebroid("E").metric(b, c)))
    return M, eng, wrong, Act(M.anchor(a), M.metric(b, c)), rhs


def test_S2_metric_invariance_is_for_the_structures_own_metric(reg):
    M, eng, wrong, right, rhs = _s2(reg)
    for lhs in wrong:
        assert _status(eng, lhs, rhs, reg) != "CLOSED", lhs
    assert _status(eng, right, rhs, reg) == "CLOSED"


def test_S2_wrong_fix_by_name_reopens(reg, monkeypatch):
    _owner_by_name(monkeypatch)
    M, eng, wrong, right, rhs = _s2(reg)
    assert _status(eng, wrong[0], rhs, reg) == "CLOSED"


# --------------------------------------------------------------------- #
# T2a S4: Φ = ρ is the anchor itself, never a map's name                 #
# --------------------------------------------------------------------- #


def test_S4_a_section_map_named_like_the_anchor_is_not_the_anchor(reg):
    P = algebroid("E", declare=("pre-leibniz",))
    u, v = P.sections("u v")
    eng = algebroid_engine(P, registry=reg)
    assert _status(eng, predator(P, section_map("ρ", P.bundle, TM), u, v), Integer(0), reg) != "CLOSED"
    assert _status(eng, anchor_predator(P, u, v), Integer(0), reg) == "CLOSED"


def test_S4_wrong_fix_by_map_name_reopens(reg, monkeypatch):
    P = algebroid("E", declare=("pre-leibniz",))
    u, v = P.sections("u v")
    monkeypatch.setattr(Predator, "is_anchor", property(lambda self: self.map_name == "ρ"))
    assert _status(algebroid_engine(P, registry=reg), predator(P, section_map("ρ", P.bundle, TM), u, v),
                   Integer(0), reg) == "CLOSED"


# --------------------------------------------------------------------- #
# T2a S5 (+ its M half): the anchor's linearity keeps THAT anchor        #
# --------------------------------------------------------------------- #


def test_S5_anchor_linearity_keeps_the_anchor(reg):
    (g,) = functions("g", registry=reg)
    As = algebroid("E", anchor_name="σ")
    rho = algebroid("E")
    x, y = As.sections("x y")
    eng = algebroid_engine(As, registry=reg)
    assert _status(eng, As.anchor(Sum(x, y)), Sum(rho.anchor(x), rho.anchor(y)), reg) != "CLOSED"
    # the M half: the true identities of σ close
    assert _status(eng, As.anchor(Sum(x, y)), Sum(As.anchor(x), As.anchor(y)), reg) == "CLOSED"
    assert _status(eng, As.anchor(Product(g, x)), Product(g, As.anchor(x)), reg) == "CLOSED"


def test_S5_wrong_fix_dropping_the_anchor_reopens(reg, monkeypatch):
    from jacopy.central.algebroid.context import AlgebroidCarrier, AnchoredVF

    As = algebroid("E", anchor_name="σ")
    rho = algebroid("E")
    x, y = As.sections("x y")
    # the old rewrite: the image rebuilt with the DEFAULT anchor ρ (anchor_name dropped)
    monkeypatch.setattr(AnchoredVF, "with_slots",
                        lambda self, s: AnchoredVF(AlgebroidCarrier(self.algebroid_name, self.carrier.bundle, "ρ"), s))
    assert _status(algebroid_engine(As, registry=reg), As.anchor(Sum(x, y)),
                   Sum(rho.anchor(x), rho.anchor(y)), reg) == "CLOSED"


# --------------------------------------------------------------------- #
# T1-K1: an algebroid's rules never act on a same-named other algebroid  #
# --------------------------------------------------------------------- #


def _k1():
    E1 = algebroid("E", Bundle("E1"), declare=("antisymmetric",))
    E2 = algebroid("E", Bundle("E2"))
    return E1, E2


def test_T1K1_owner_is_the_carrier_not_the_name(reg):
    E1, E2 = _k1()
    p, q = E2.sections("p q")
    p1, q1 = E1.sections("p q")
    eng = algebroid_engine(E1, registry=reg)
    assert _status(eng, E2.bracket(q, p), Neg(E2.bracket(p, q)), reg) != "CLOSED"
    assert _status(eng, E1.bracket(q1, p1), Neg(E1.bracket(p1, q1)), reg) == "CLOSED"


def test_T1K1_wrong_fix_by_name_reopens(reg, monkeypatch):
    _owner_by_name(monkeypatch)
    E1, E2 = _k1()
    p, q = E2.sections("p q")
    assert _status(algebroid_engine(E1, registry=reg), E2.bracket(q, p), Neg(E2.bracket(p, q)), reg) == "CLOSED"


# --------------------------------------------------------------------- #
# J-004 family: the zero of a node is a zero of THE NODE'S bundle         #
# --------------------------------------------------------------------- #


def _j004(reg):
    E = algebroid("E", Bundle("E"), declare=("metric",))
    F = algebroid("F", Bundle("F"))
    u, u2 = E.sections("u u2")
    (vF,) = F.sections("vF")
    (XE,) = vector_fields("XE", bundle=Bundle("XE"))
    (w2,) = forms("w", degree=2)
    # D takes a FUNCTION (Df, an E-1-form): D of a section is ill-typed, INVALID under THE typing (lane Y)
    (h,) = functions("h", registry=reg)
    Z = Integer(0)
    wrong = (E.bracket(vF, Z), E.bracket(Z, vF), E.bracket(XE, Z), E.metric(vF, Z), LocalityOperator(E, w2, u, Z),
             LocalityOperator(E, E.D(h), vF, Z))
    right = (E.bracket(u, Z), E.bracket(Z, u2), E.metric(u, Z), LocalityOperator(E, E.D(h), u, Z),
             E.bracket(Z, E.bracket(Z, u)))  # a nested bracket of E is a section of E by its identity
    return E, wrong, right


@pytest.mark.parametrize("i", range(6))
def test_J004_a_foreign_operand_is_not_a_zero_of_the_node(reg, i):
    E, wrong, _ = _j004(reg)
    assert _status(algebroid_engine(E, registry=reg), wrong[i], Integer(0), reg) != "CLOSED", wrong[i]


@pytest.mark.parametrize("i", range(5))
def test_J004_the_nodes_own_sections_still_give_its_zero(reg, i):
    E, _, right = _j004(reg)
    assert _status(algebroid_engine(E, registry=reg), right[i], Integer(0), reg) == "CLOSED", right[i]


def test_J004_the_coboundary_of_a_section_is_ill_typed(reg):
    # merge of lanes K and Y: D takes a function, so L(D u2, u, 0) with u2 a SECTION is a known type error
    E = algebroid("E", Bundle("E"), declare=("metric",))
    u, u2 = E.sections("u u2")
    goal = LocalityOperator(E, E.D(u2), u, Integer(0))
    assert _status(algebroid_engine(E, registry=reg), goal, Integer(0), reg) == "INVALID"


def test_J004_wrong_fix_any_non_tm_section_reopens(reg, monkeypatch):
    import jacopy.proof.kernel.extensionality as ext

    import jacopy.central.objects.kind as kind

    # the old reading: an operand of ANY bundle counts for the node's bundle — in the zero table and (merge
    # with lane Y, M-1) in THE typing, which reads the node's bundle from its identity too: two layers
    monkeypatch.setattr(ext, "_of_bundle", lambda c, bundle, reg: True)
    monkeypatch.setattr(kind, "_node_section_bundle", lambda node, registry=None: None)
    E, wrong, _ = _j004(reg)
    assert _status(algebroid_engine(E, registry=reg), wrong[0], Integer(0), reg) == "CLOSED"


def test_J004_a_bare_name_node_has_no_bundle_outside_an_engine():
    from jacopy.central.algebroid.context import AlgebroidBracket
    from jacopy.proof.kernel.extensionality import structurally_zero

    E = algebroid("E", Bundle("E"))
    (u,) = E.sections("u")
    assert not structurally_zero(AlgebroidBracket("E", u, Integer(0)), None, "section")
    assert structurally_zero(E.bracket(u, Integer(0)), None, "section")


# --------------------------------------------------------------------- #
# T2b L2-2: the (6.11) collection is THIS algebroid's                     #
# --------------------------------------------------------------------- #


def test_L22_symmetric_part_collection_ignores_foreign_brackets(reg):
    import jacopy.packages.generalized.bourbaki_exact as X
    import jacopy.packages.generalized.bourbaki_severa as V
    import jacopy.packages.generalized.bourbaki_structure as S

    E = X.exact_bourbaki_context("E")
    F = algebroid("F")
    a, b, c = F.sections("aF bF cF")
    u, v = E.sections("u v")
    eng = V.severa_engine(E, reg)
    rhs = S.BMetric(E, S.BDop(E, S.BMetric(E, a, b)), c)
    assert _status(eng, S.BMetric(E, Sum(F.bracket(a, b), F.bracket(b, a)), c), rhs, reg) != "CLOSED"
    assert _status(eng, S.BMetric(E, Sum(E.bracket(a, b), F.bracket(b, a)), c), rhs, reg) != "CLOSED"
    rule = V.SymPartCollectDeclaration(E)
    assert rule.matches(Sum(E.bracket(u, v), E.bracket(v, u)))
    assert not rule.matches(Sum(F.bracket(a, b), F.bracket(b, a)))


def test_L22_wrong_fix_by_name_reopens(monkeypatch):
    import jacopy.packages.generalized.bourbaki_exact as X
    import jacopy.packages.generalized.bourbaki_severa as V

    E = X.exact_bourbaki_context("E")
    E2 = algebroid("E", Bundle("Eother"))
    a, b = E2.sections("a b")
    monkeypatch.setattr(V, "owned_by", lambda alg, node: node.algebroid_name == alg.name)
    assert V.SymPartCollectDeclaration(E).matches(Sum(E2.bracket(a, b), E2.bracket(b, a)))


# --------------------------------------------------------------------- #
# T2b L1-5: the tilde anholonomy coefficient is of THE frame             #
# --------------------------------------------------------------------- #


def _tilde():
    from jacopy.central.objects.frame import Frame
    from jacopy.packages.poisson import koszul_forms as kf
    from jacopy.packages.poisson import tilde as tl
    from jacopy.packages.poisson.core import poisson_structure

    P = poisson_structure("π")
    fr, frE = Frame("e"), Frame("e", bundle=algebroid("Fa").bundle)

    def site(f):
        co = f.dual()
        return Pairing(kf.koszul_bracket(P, co.field("i"), co.field("j")), f.field("k"))

    return tl.TildeAnholonomyDefinition(P, fr), site(fr), site(frE)


def test_L15_tilde_anholonomy_recognises_its_frame_by_identity():
    from jacopy.proof.expansion import ExpansionEngine

    rule, own, foreign = _tilde()
    assert rule.matches(own) and not rule.matches(foreign)
    assert prove(own, foreign, engine=ExpansionEngine([rule])).status != "CLOSED"


def test_L15_wrong_fix_frame_by_name_reopens(monkeypatch):
    _frame_by_name(monkeypatch)
    rule, own, foreign = _tilde()
    assert rule.matches(foreign)


# --------------------------------------------------------------------- #
# T2b L4-1: a library index sum never captures a free index              #
# --------------------------------------------------------------------- #


def test_L41_the_locality_sum_never_captures_a_free_index():
    from jacopy.central.objects.frame import Frame
    from jacopy.core.binding import BoundVar, free_vars
    from jacopy.packages.metric_affine.admissible import _locality_sum, modified_bracket
    from jacopy.packages.metric_affine.e_connection import e_connection
    from jacopy.errors import BinderCaptureError

    E = algebroid("E", Bundle("E"), declare=("local",))
    fr = Frame("e", bundle=E.bundle)
    nabla = e_connection(E)
    (v,) = E.sections("v")
    es = fr.field("s")
    lam = _locality_sum(E, nabla, fr, es, v)
    assert BoundVar("index", "s") in free_vars(lam)  # e_s stays FREE
    assert lam.dummy.name != "s"
    with pytest.raises(BinderCaptureError):
        modified_bracket(E, nabla, fr, es, v, bound="s")


def test_L41_wrong_fix_a_fixed_label_reopens_the_capture(monkeypatch):
    import jacopy.core.binding as binding
    from jacopy.central.objects.frame import Frame
    from jacopy.core.binding import BoundVar, free_vars
    from jacopy.packages.metric_affine.admissible import _locality_sum
    from jacopy.packages.metric_affine.e_connection import e_connection

    monkeypatch.setattr(binding, "binder_label", lambda label, outer=(), **k: label or "s")
    E = algebroid("E", Bundle("E"), declare=("local",))
    fr = Frame("e", bundle=E.bundle)
    (v,) = E.sections("v")
    lam = _locality_sum(E, e_connection(E), fr, fr.field("s"), v)
    assert BoundVar("index", "s") not in free_vars(lam)  # captured


# --------------------------------------------------------------------- #
# T2b L4-2 / L4-3: Γ, ω and contractions of THE frame                    #
# --------------------------------------------------------------------- #


def test_L42_connection_coefficients_carry_frame_and_connection_bundles():
    from jacopy.central.objects import connection
    from jacopy.central.objects.frame import Frame
    from jacopy.packages.metric_affine.frame_components import connection_coefficient, connection_form

    B = Bundle("E")
    assert connection_coefficient(connection(), Frame("e"), "a", "b", "c") != connection_coefficient(
        connection(bundle=B), Frame("e", bundle=B), "a", "b", "c")
    assert connection_form(connection(), Frame("e"), "a", "b") != connection_form(
        connection(bundle=B), Frame("e", bundle=B), "a", "b")


def test_L43_inverse_metric_contraction_runs_over_the_legs_frame(reg):
    from jacopy.central.objects.frame import Frame, FrameIndex
    from jacopy.core.indexed_sum import IndexedSum
    from jacopy.packages.metric_affine.metric import MetricInverseContractionDefinition, inverse_metric_component, metric

    g = metric("g")
    e, h = Frame("e"), Frame("h")
    body = Product(inverse_metric_component(g, e, "a", "s"), g(e.field("s"), e.field("c")))
    rule = MetricInverseContractionDefinition()
    assert rule.matches(IndexedSum(FrameIndex("s"), e, body))
    assert not rule.matches(IndexedSum(FrameIndex("s"), h, body))
    # the component of frame h against the legs of frame e, summed over e: not the contraction (sweep D03b)
    body_h = Product(inverse_metric_component(g, h, "a", "s"), g(e.field("s"), e.field("c")))
    assert not rule.matches(IndexedSum(FrameIndex("s"), e, body_h))


def test_L43_wrong_fix_frame_by_name_reopens_the_E_frame(monkeypatch):
    from jacopy.central.objects.frame import Frame

    _frame_by_name(monkeypatch)
    assert Frame("e", bundle=Bundle("E")).owns(Frame("e").field("a"))


# --------------------------------------------------------------------- #
# T2b L4-4: "every unset component is 0" needs the basis positions       #
# --------------------------------------------------------------------- #


def test_L44_a_total_component_input_needs_a_dimension():
    from jacopy.central.objects.frame import Frame
    from jacopy.packages.metric_affine.component_workflow import ComponentInput

    with pytest.raises(ValueError):
        ComponentInput(Frame("e"), total=True)
    with pytest.raises(ValueError):
        ComponentInput(Frame("e"), holonomic=True)
    from jacopy.central.objects import connection

    zero_based = Frame("e", index_base=0)  # the positions "0", "1"
    data = ComponentInput(zero_based, dim=2, total=True, connection=connection())
    assert data.gamma(("0", "0", "1")) == Integer(0)
    # Γ zeros belong to a connection: a total set without one states none (K-SAG F25-4 lane R)
    assert ComponentInput(zero_based, dim=2, total=True).gamma(("0", "0", "1")) is None
    assert data.gamma(("s", "0", "1")) is None  # a bound label is never a position
    assert ComponentInput(zero_based).gamma(("0", "0", "1")) is None
    # the default frame holds the positions 1, 2: "0" is no position of it, "1" and "2" are
    one_based = ComponentInput(Frame("e"), dim=2, total=True, connection=connection())
    assert one_based.gamma(("1", "1", "2")) == Integer(0) and one_based.gamma(("0", "0", "1")) is None


# --------------------------------------------------------------------- #
# K-60: tangency is read from the map                                    #
# --------------------------------------------------------------------- #


class _SubTM(TangentBundle):
    pass


def test_K60_a_map_into_a_tm_subclass_is_not_a_map_into_tm():
    E = algebroid("E", Bundle("E"))
    phi = section_map("Φ", E.bundle, _SubTM())
    assert not phi.targets_tangent and not phi(E.sections("u")[0]).tangent
    assert section_map("Ψ", E.bundle, TM).targets_tangent


def test_K60_wrong_fix_isinstance_reopens(monkeypatch):
    from jacopy.central.algebroid.operators import SectionMap

    monkeypatch.setattr(SectionMap, "targets_tangent", property(lambda self: isinstance(self.target, TangentBundle)))
    E = algebroid("E", Bundle("E"))
    assert section_map("Φ", E.bundle, _SubTM()).targets_tangent


# --------------------------------------------------------------------- #
# Oracle independence: the oracle refutes wrong identities on its own    #
# --------------------------------------------------------------------- #


def test_the_oracle_refutes_the_wrong_identities_even_when_the_engine_is_wrong(reg, monkeypatch):
    pytest.importorskip("sympy")  # the model oracle needs the optional ``oracle`` extra
    from jacopy.oracle import check_equal

    _owner_by_name(monkeypatch)  # a WRONG engine: the oracle must not follow it
    M, eng, wrong, right, rhs = _s2(reg)
    assert check_equal(wrong[0], rhs, registry=reg, owners=(M,)).verdict == "DISAGREE"
    assert check_equal(right, rhs, registry=reg, owners=(M,)).verdict == "AGREE"
    P = algebroid("E", declare=("pre-leibniz",))
    u, v = P.sections("u v")
    assert check_equal(predator(P, section_map("ρ", P.bundle, TM), u, v), Integer(0), registry=reg,
                       owners=(P,)).verdict == "DISAGREE"
    As, rho = algebroid("E", anchor_name="σ"), algebroid("E")
    x, y = As.sections("x y")
    assert check_equal(As.anchor(Sum(x, y)), Sum(rho.anchor(x), rho.anchor(y)), registry=reg,
                       owners=(As,)).verdict == "DISAGREE"
