"""K-SAG phase 2.5, lane R: single-rule soundness (root 6) and the merge gaps.

Every reproduction of a false CLOSED is a regression test (RESIDUAL / INVALID /
inert rule) next to a correct twin of the same family that closes, and every fix
has a wrong-fix control: with the fix switched off (monkeypatched back to the old
behaviour) the reproduction closes again.
"""

from __future__ import annotations

import pytest

from jacopy.algebra.derivation import Act
from jacopy.core.expr import FactorContext, Integer, Neg, Product, Sum
from jacopy.core.registry import PropertyRegistry
from jacopy.central.objects import forms, functions, vector_fields
from jacopy.proof.result import prove


# --------------------------------------------------------------------- #
# T2a S3: collection rules compare the ORDERED cofactor context         #
# --------------------------------------------------------------------- #


def _sym_part_setup():
    from jacopy.central.algebroid import algebroid, algebroid_engine

    reg = PropertyRegistry()
    f, g = functions("f g", registry=reg)
    h, k = functions("h k", registry=reg, degree=1)  # odd: k·h = −h·k
    al, be = forms("alpha beta", degree=1)
    M = algebroid("E", declare=("metric",))
    a, b = M.sections("a b")
    return reg, f, g, h, k, al, be, M, a, b, algebroid_engine(M, registry=reg)


def _odd_pair(M, a, b, h, k):
    return Sum(Product(h, k, M.bracket(a, b)), Product(k, h, M.bracket(b, a)))


def test_symmetric_part_does_not_collect_reordered_odd_cofactors():
    reg, f, g, h, k, al, be, M, a, b, eng = _sym_part_setup()
    gi = M.sharp(M.D(M.metric(a, b)))
    # h·k·[a,b] + k·h·[b,a] = h·k·([a,b] − [b,a]) for odd h, k: NOT h·k·g⁻¹Dg(a,b)
    assert prove(_odd_pair(M, a, b, h, k), Product(h, k, gi), engine=eng, registry=reg).status == "RESIDUAL"
    lhs = Sum(Product(al, be, M.bracket(a, b)), Product(be, al, M.bracket(b, a)))
    assert prove(lhs, Product(al, be, gi), engine=eng, registry=reg).status == "RESIDUAL"
    # the correct twins close
    twin = Product(h, k, Sum(M.bracket(a, b), Neg(M.bracket(b, a))))
    assert prove(_odd_pair(M, a, b, h, k), twin, engine=eng, registry=reg).status == "CLOSED"
    even = Sum(Product(f, g, M.bracket(a, b)), Product(g, f, M.bracket(b, a)))
    assert prove(even, Product(f, g, gi), engine=eng, registry=reg).status == "CLOSED"
    same = Sum(Product(h, k, M.bracket(a, b)), Product(h, k, M.bracket(b, a)))
    assert prove(same, Product(h, k, gi), engine=eng, registry=reg).status == "CLOSED"


def test_factor_context_is_ordered_and_positional():
    from jacopy.core.expr import Symbol

    p, q, x = Symbol("p"), Symbol("q"), Symbol("x")
    assert FactorContext.around((p, x, q), 1) == FactorContext((p,), (q,))
    assert FactorContext.around((p, q, x), 2) != FactorContext.around((q, p, x), 2)
    assert FactorContext.around((p, x, q), 1) != FactorContext.around((p, q, x), 2)
    assert FactorContext((p,), (q,)).fill(Product(x, x)) == Product(p, x, x, q)
    assert FactorContext().fill(x) is x


def _metric_affine_setup():
    from jacopy.central.algebroid import algebroid
    from jacopy.central.objects import Bundle
    from jacopy.central.objects.frame import Frame
    from jacopy.packages.metric_affine.e_connection import e_connection

    reg = PropertyRegistry()
    h, k = functions("h k", registry=reg, degree=1)
    E = algebroid("E", Bundle("E"), declare=("local", "regular", "metric"))
    u, v, w = E.sections("u v w")
    return reg, h, k, E, u, v, w, e_connection(E), Frame("e", bundle=E.bundle)


def _without_the_typing_layers(monkeypatch):
    """Switch off THE prove gate and THE typed-site question (a wrong-fix
    control that exercises a rule's own guard below them)."""
    import jacopy.proof.kernel.extensionality as ext
    import jacopy.proof.result as result

    monkeypatch.setattr(result, "goal_gate", lambda lhs, rhs, registry=None, **kw: None)
    monkeypatch.setattr(ext, "typed_site", lambda *a, **kw: True)


def test_metric_affine_collections_compare_the_ordered_context():
    from jacopy.packages.metric_affine.admissible import AdmissibilityDeclaration, MetricCompatibilityCollection
    from jacopy.packages.metric_affine.e_koszul import AdmissibilityMetricPairCollection

    from jacopy.proof.registry_facts import registry_context

    reg, h, k, E, u, v, w, nab, fr = _metric_affine_setup()
    with registry_context(reg):  # the rules type their sites in the proof's registry (K-SAG F25-3, R-7)
        _collections_compare_the_ordered_context(reg, h, k, E, u, v, w, nab, fr)


def _collections_compare_the_ordered_context(reg, h, k, E, u, v, w, nab, fr):
    from jacopy.packages.metric_affine.admissible import AdmissibilityDeclaration, MetricCompatibilityCollection
    from jacopy.packages.metric_affine.e_koszul import AdmissibilityMetricPairCollection

    g = E.metric
    pair = AdmissibilityMetricPairCollection(E, nab, fr)
    swapped = Sum(Product(h, k, g(E.bracket(u, v), w)), Product(k, h, g(E.bracket(v, u), w)))
    same = Sum(Product(h, k, g(E.bracket(u, v), w)), Product(h, k, g(E.bracket(v, u), w)))
    assert not pair.matches(swapped) and pair.matches(same)
    adm = AdmissibilityDeclaration(E, nab, fr)
    assert not adm.matches(Sum(Product(h, k, E.bracket(u, v)), Product(k, h, E.bracket(v, u))))
    assert adm.matches(Sum(Product(h, k, E.bracket(u, v)), Product(h, k, E.bracket(v, u))))
    comp = MetricCompatibilityCollection(E, nab)
    t1 = g(nab(u, v), w)
    t2 = g(v, nab(u, w))
    assert comp.matches(Sum(Product(h, k, t1), Product(h, k, t2)))
    assert not comp.matches(Sum(Product(h, k, t1), Product(k, h, t2)))
    # the collected term keeps the context's position
    out = pair.rewrite(Sum(Product(h, g(E.bracket(u, v), w), k), Product(h, g(E.bracket(v, u), w), k)))
    assert isinstance(out, Product) and out.children[0] == h and out.children[-1] == k


def test_wrong_fix_a_multiset_context_reopens_the_odd_pair(monkeypatch):
    from jacopy.core.order import structural_key

    def multiset_eq(self, other):
        return sorted(map(structural_key, self.factors)) == sorted(map(structural_key, other.factors))

    monkeypatch.setattr(FactorContext, "__eq__", multiset_eq)
    reg, f, g, h, k, al, be, M, a, b, eng = _sym_part_setup()
    gi = M.sharp(M.D(M.metric(a, b)))
    assert prove(_odd_pair(M, a, b, h, k), Product(h, k, gi), engine=eng, registry=reg).status == "CLOSED"


# --------------------------------------------------------------------- #
# T2a M1: the Cartan magic formula is a statement about FORMS           #
# --------------------------------------------------------------------- #


def _magic_setup():
    from jacopy.central.tangent.cartan_rules import MagicFormulaDefinition
    from jacopy.central.tangent.tangent_expansion import tangent_engine

    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    X, Y, Z = vector_fields("X Y Z")
    eng = tangent_engine(registry=reg)
    eng.register(MagicFormulaDefinition(reg))
    return reg, f, X, Y, Z, eng, MagicFormulaDefinition(reg)


def _lie_of_bivector_goal(f, X, Y, Z):
    from jacopy.algebra.lie_bracket_vf import LieBracketVF as LB
    from jacopy.central.tangent.exterior import CARTAN_TM
    from jacopy.core.wedge import Wedge

    lhs = Act(CARTAN_TM.lie(X), Product(f, Wedge(Y, Z)))
    rhs = Sum(Product(Act(X, f), Wedge(Y, Z)), Product(f, Wedge(LB(X, Y), Z)), Product(f, Wedge(Y, LB(X, Z))))
    return lhs, rhs


def test_magic_formula_fires_on_forms_only():
    from jacopy.central.algebroid import algebroid
    from jacopy.central.objects import p_vectors
    from jacopy.central.objects.interior import Interior
    from jacopy.central.tangent.exterior import CARTAN_TM, d
    from jacopy.core.wedge import Wedge

    reg, f, X, Y, Z, eng, magic = _magic_setup()
    L = lambda V, x: Act(CARTAN_TM.lie(V), x)  # noqa: E731
    (P,) = p_vectors("P", degree=2)
    (al,) = forms("alpha", degree=1)
    (w,) = forms("w", degree=2)
    (u,) = algebroid("E").sections("u")
    assert not magic.matches(L(X, Wedge(Y, Z))) and not magic.matches(L(X, P))
    assert not magic.matches(L(u, al))  # an E-section is no direction of the TM Cartan calculus
    assert magic.matches(L(X, al))
    # the Lie derivative of a bivector is a Schouten bracket: it closes (it raised before)
    assert prove(*_lie_of_bivector_goal(f, X, Y, Z), engine=eng, registry=reg).status == "CLOSED"
    twin = Sum(Act(Interior(X), d(w)), d(Act(Interior(X), w)))
    assert prove(L(X, w), twin, engine=eng, registry=reg).status == "CLOSED"


def _magic_on_a_bivector():
    from jacopy.central.objects.interior import Interior
    from jacopy.central.tangent.cartan_rules import MagicFormulaDefinition
    from jacopy.central.tangent.exterior import CARTAN_TM, d
    from jacopy.core.wedge import Wedge
    from jacopy.proof.expansion import ExpansionEngine

    reg = PropertyRegistry()
    X, Y, Z = vector_fields("X Y Z")
    P = Wedge(Y, Z)
    claim = Sum(Act(Interior(X), d(P)), d(Act(Interior(X), P)))  # the magic shape, meaningless on a bivector
    eng = ExpansionEngine([MagicFormulaDefinition(reg)])
    return prove(Act(CARTAN_TM.lie(X), P), claim, engine=eng, registry=reg).status


def test_magic_does_not_rewrite_a_bivector():
    assert _magic_on_a_bivector() != "CLOSED"


def test_wrong_fix_magic_by_positive_degree(monkeypatch):
    from jacopy.algebra.derivation import degree_of
    from jacopy.central.calculus.bracket_calculus import LieDerivative
    from jacopy.central.tangent.cartan_rules import MagicFormulaDefinition

    def old_matches(self, expr):  # the degree test it replaced
        if not (isinstance(expr, Act) and isinstance(expr.op, LieDerivative)):
            return False
        try:
            k = degree_of(expr.arg, self._registry).as_int()
        except ValueError:
            return False
        return k is not None and k >= 1

    monkeypatch.setattr(MagicFormulaDefinition, "matches", old_matches)
    # K-SAG F25-3: the typing now refuses this site too (kind_of mismatch, typed_site); the
    # control switches those layers off to see the rule's own guard
    _without_the_typing_layers(monkeypatch)
    assert _magic_on_a_bivector() == "CLOSED"


# --------------------------------------------------------------------- #
# T2a M2: the Schouten bracket is R-bilinear and C-infinity-Leibniz      #
# --------------------------------------------------------------------- #


def _sn_goals():
    from jacopy.central.tangent.exterior import CARTAN_TM
    from jacopy.central.tangent.schouten import sn_bracket
    from jacopy.core.wedge import Wedge

    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    X, Y, Z = vector_fields("X Y Z")
    YZ = Wedge(Y, Z)
    L = Act(CARTAN_TM.lie(X), Neg(YZ))
    true = [
        (L, Neg(Act(CARTAN_TM.lie(X), YZ))),
        (sn_bracket(X, Neg(YZ)), Neg(sn_bracket(X, YZ))),
        (sn_bracket(Neg(Wedge(X, Y)), Z), Neg(sn_bracket(Wedge(X, Y), Z))),
        (sn_bracket(X, Product(Integer(2), YZ)), Product(Integer(2), sn_bracket(X, YZ))),
        (sn_bracket(X, Product(f, YZ)), Sum(Product(f, sn_bracket(X, YZ)), Product(Act(X, f), YZ))),
    ]
    false = [(sn_bracket(X, Neg(YZ)), sn_bracket(X, YZ))]
    return reg, true, false


def test_schouten_expansion_through_negation_sums_and_coefficients():
    from jacopy.central.tangent.tangent_expansion import tangent_engine

    reg, true, false = _sn_goals()
    for lhs, rhs in true:
        assert prove(lhs, rhs, engine=tangent_engine(registry=reg), registry=reg).status == "CLOSED", lhs
    for lhs, rhs in false:
        assert prove(lhs, rhs, engine=tangent_engine(registry=reg), registry=reg).status == "RESIDUAL", lhs


def test_wrong_fix_an_inert_negated_operand_refuses_the_identity(monkeypatch):
    from jacopy.central.tangent import schouten
    from jacopy.central.tangent.tangent_expansion import tangent_engine

    real = schouten._sn_expand

    def inert(a, b, registry):  # the old shape: no linearity, no coefficient
        if any(isinstance(x, (Neg, Sum, Product)) for x in (a, b)):
            return None
        return real(a, b, registry)

    monkeypatch.setattr(schouten, "_sn_expand", inert)
    reg, true, _ = _sn_goals()
    assert prove(*true[1], engine=tangent_engine(registry=reg), registry=reg).status == "RESIDUAL"


# --------------------------------------------------------------------- #
# T2b L1-1 / L3-5: interior (anti)commutation needs ODD subscripts       #
# --------------------------------------------------------------------- #


def _interior_setup():
    from jacopy.central.objects import p_vectors
    from jacopy.central.objects.interior import Interior
    from jacopy.packages.drinfeld import tilde_calculus as tc
    from jacopy.packages.poisson.nambu import nambu_structure

    reg = PropertyRegistry()
    X, Y = vector_fields("X Y")
    (Pq,) = p_vectors("Pq", degree=2)
    (t,) = forms("t", degree=3)
    eng = tc.nambu_tilde_engine(nambu_structure("Π", p=1), reg)
    rule = [r for r in eng.definitions if isinstance(r, tc.InteriorAnticommuteDefinition)][0]
    i = lambda v, x: Act(Interior(v), x)  # noqa: E731
    return reg, X, Y, Pq, t, eng, rule, i


def test_interior_anticommutation_of_vectors_only():
    from jacopy.core.expr import Power

    reg, X, Y, Pq, t, eng, rule, i = _interior_setup()
    # T2b L1-1: closed on the merged tree by lane Y's typing (ι_Pq is ill-typed: INVALID);
    # the rule itself no longer fires on a non-vector subscript (second layer)
    assert prove(i(X, i(Pq, t)), Neg(i(Pq, i(X, t))), engine=eng, registry=reg).status == "INVALID"
    assert not rule.matches(i(Y, i(Pq, t)))
    assert not rule.matches(i(Y, i(Power(Integer(0), Integer(-1)), t)))
    assert prove(i(Y, i(X, t)), Neg(i(X, i(Y, t))), engine=eng, registry=reg).status == "CLOSED"


def test_wrong_fix_interior_anticommutation_without_both_layers(monkeypatch):
    import jacopy.proof.result as result
    from jacopy.packages.drinfeld import tilde_calculus as tc

    monkeypatch.setattr(result, "goal_gate", lambda lhs, rhs, registry=None, **kw: None)
    reg, X, Y, Pq, t, eng, rule, i = _interior_setup()
    assert prove(i(X, i(Pq, t)), Neg(i(Pq, i(X, t))), engine=eng, registry=reg).status != "CLOSED"  # the rule layer holds
    monkeypatch.setattr(tc, "_typed_vector", lambda v: True)
    # K-SAG F25-3: the typing now refuses this site too (kind_of mismatch, typed_site); the
    # control switches those layers off to see the rule's own guard
    _without_the_typing_layers(monkeypatch)
    assert prove(i(X, i(Pq, t)), Neg(i(Pq, i(X, t))), engine=eng, registry=reg).status == "CLOSED"


def _tilde_setup():
    from jacopy.central.objects.multivector import PVector
    from jacopy.central.objects.tilde_interior import TildeInterior
    from jacopy.packages.generalized.r_twisted import TildeInteriorAnticommuteDefinition
    from jacopy.proof.expansion import ExpansionEngine

    reg = PropertyRegistry()
    A, B = forms("A B", degree=2)
    om, et = forms("ω η", degree=1)
    eng = ExpansionEngine([TildeInteriorAnticommuteDefinition()])
    ti = lambda a, x: Act(TildeInterior(a), x)  # noqa: E731
    sym = lambda a, b, x: Sum(ti(a, ti(b, x)), ti(b, ti(a, x)))  # noqa: E731
    return reg, A, B, om, et, PVector("Q", degree=4), PVector("R", degree=3), eng, sym


def test_tilde_interior_anticommutation_of_one_forms_only():
    from jacopy.core.symbolic_degree import Degree

    reg, A, B, om, et, Q, R, eng, sym = _tilde_setup()
    (ga,) = forms("γ", degree=Degree.var("p"))
    assert prove(sym(A, B, Q), Integer(0), engine=eng, registry=reg).status != "CLOSED"  # 2-forms commute
    assert prove(sym(ga, om, R), Integer(0), engine=eng, registry=reg).status != "CLOSED"  # parity unknown
    assert prove(sym(om, et, R), Integer(0), engine=eng, registry=reg).status == "CLOSED"


def test_wrong_fix_tilde_anticommutation_by_order_only(monkeypatch):
    from jacopy.packages.generalized import r_twisted

    monkeypatch.setattr(r_twisted, "_one_form", lambda a: True)
    # K-SAG F25-3: the typing now refuses this site too (kind_of mismatch, typed_site); the
    # control switches those layers off to see the rule's own guard
    _without_the_typing_layers(monkeypatch)
    reg, A, B, om, et, Q, R, eng, sym = _tilde_setup()
    assert prove(sym(A, B, Q), Integer(0), engine=eng, registry=reg).status == "CLOSED"


# --------------------------------------------------------------------- #
# T2b L3-1: theta(a, i_v beta) swaps beta's slots — beta alternating     #
# --------------------------------------------------------------------- #


def _theta_setup():
    from jacopy.central.objects.interior import Interior
    from jacopy.central.objects.multivector import PVector
    from jacopy.central.objects.tensor import Tensor
    from jacopy.core.multi_eval import MultiEval
    from jacopy.packages.generalized.poisson_generalized import poisson_base
    from jacopy.packages.generalized.r_twisted import (
        ThetaEvalOfContractionInteriorDefinition,
        TildeContractionAsEvalDefinition,
        r_term,
    )
    from jacopy.proof.expansion import ExpansionEngine

    reg = PropertyRegistry()
    om, et, ze = forms("ω η ζ", degree=1)
    N = poisson_base()
    v = r_term(PVector("R", degree=3), om, et)
    g = Tensor("g", upper=0, lower=2)
    (beta,) = forms("β", degree=2)
    rule = ThetaEvalOfContractionInteriorDefinition(N, reg)
    eng = ExpansionEngine([rule, TildeContractionAsEvalDefinition(reg)])
    theta = lambda x: MultiEval(N.pi, ze, Act(Interior(v), x), alternating=True, slot_kind="covector")  # noqa: E731
    false = (theta(g), Neg(MultiEval(g, N.sharp_vf(ze), v)))
    return reg, rule, eng, theta, beta, false


def test_theta_contraction_swaps_an_alternating_two_form_only():
    reg, rule, eng, theta, beta, false = _theta_setup()
    assert prove(*false, engine=eng, registry=reg).status != "CLOSED"
    assert not rule.matches(false[0])
    assert prove(theta(beta), rule.rewrite(theta(beta)), engine=eng, registry=reg).status == "CLOSED"


def test_wrong_fix_theta_contraction_on_any_head(monkeypatch):
    from jacopy.packages.generalized.r_twisted import ThetaEvalOfContractionInteriorDefinition

    monkeypatch.setattr(ThetaEvalOfContractionInteriorDefinition, "_alternating_two_form", lambda self, b: True)
    # K-SAG F25-T4 added two more layers below this guard: ι_v g of a tensor is ill-typed, so the site is
    # no typed site, and the tilde-contraction rule asks for a form head. The wrong fix lifts the typed-site
    # question too: the guard alone then decides, and the rule fires on the symmetric tensor head again
    import jacopy.proof.kernel.extensionality as ext

    monkeypatch.setattr(ext, "typed_site", lambda *a, **k: True)
    reg, rule, eng, theta, beta, false = _theta_setup()
    assert rule.matches(false[0])
    # end to end (F25G3 K1 K-4): with the tilde rule's form-head test lifted as well, the false goal
    # closes on every method, so these layers are what keeps it open
    from jacopy.central.objects import PVector
    from jacopy.core.multi_eval import MultiEval
    from jacopy.packages.generalized.r_twisted import TildeContractionAsEvalDefinition

    shape = TildeContractionAsEvalDefinition._matches_shape

    def any_head(self, e):
        if isinstance(e, MultiEval) and e.args:
            return self._is_contraction_vector(e.args[-1]) and not isinstance(e.head, PVector)
        return shape(self, e)

    monkeypatch.setattr(TildeContractionAsEvalDefinition, "_matches_shape", any_head)
    for method in ("expand", "search"):
        assert prove(*false, engine=eng, registry=reg, method=method).status == "CLOSED", method


def test_wrong_fix_the_theta_guard_alone_keeps_the_goal_open(monkeypatch):
    """The other two layers lifted, the guard (alternating two-form head) still refuses end to end."""
    import jacopy.proof.kernel.extensionality as ext
    from jacopy.central.objects import PVector
    from jacopy.core.multi_eval import MultiEval
    from jacopy.packages.generalized.r_twisted import TildeContractionAsEvalDefinition

    shape = TildeContractionAsEvalDefinition._matches_shape

    def any_head(self, e):
        if isinstance(e, MultiEval) and e.args:
            return self._is_contraction_vector(e.args[-1]) and not isinstance(e.head, PVector)
        return shape(self, e)

    monkeypatch.setattr(ext, "typed_site", lambda *a, **k: True)
    monkeypatch.setattr(TildeContractionAsEvalDefinition, "_matches_shape", any_head)
    reg, rule, eng, theta, beta, false = _theta_setup()
    assert not rule.matches(false[0])
    for method in ("expand", "search"):
        assert prove(*false, engine=eng, registry=reg, method=method).status == "RESIDUAL", method


# --------------------------------------------------------------------- #
# T2b L2-1: the isotropy rule never uses the anchor morphism silently    #
# --------------------------------------------------------------------- #


def _isotropy_goal(alg_name, engine_alg, bracket_name=None):
    import jacopy.packages.generalized.bourbaki_exact as BX
    import jacopy.packages.generalized.bourbaki_precalculus as BP
    import jacopy.packages.generalized.bourbaki_structure as BS
    from jacopy.central.algebroid.context import AlgebroidBracket

    reg = PropertyRegistry()
    U, V = vector_fields("U V")
    (z,) = BP.BourbakiPreCalculus().z_sections("z")
    eng = BX.exact_bourbaki_engine(engine_alg, reg, isotropic=True)
    lhs = BS.BMetric(engine_alg, BX.ChiSec(engine_alg, z),
                     AlgebroidBracket(bracket_name or alg_name, BX.PhiSec(engine_alg, U), BX.PhiSec(engine_alg, V)))
    return prove(lhs, BP.BIota(BP.lie_bracket(U, V), z), engine=eng, registry=reg)


def _rests_on_anchor_morphism(res):
    from jacopy.core.trust import key_of

    return any(isinstance(key_of(a), tuple) and key_of(a)[:1] == ("AnchorMorphismDeclaration",) for a in res.requires)


def test_isotropy_reaches_the_lie_bracket_only_through_the_declared_anchor_morphism():
    import jacopy.packages.generalized.bourbaki_exact as BX
    from jacopy.central.algebroid import algebroid

    from jacopy.packages.generalized.bourbaki_structure import bourbaki_structure_context

    # declares exactness (chi, phi exist; F25G4 L2-5) but no anchor morphism:
    # rho([phi U, phi V]) = [U, V] is not available
    bare = bourbaki_structure_context("Eb", declare=("exact",))
    assert _isotropy_goal("Eb", bare).status == "RESIDUAL"
    E = BX.exact_bourbaki_context("E")
    assert _isotropy_goal("F", E, bracket_name="F").status != "CLOSED"  # a foreign bracket
    res = _isotropy_goal("E", E)
    assert res.status == "CLOSED" and _rests_on_anchor_morphism(res)


def test_wrong_fix_isotropy_with_the_lie_bracket_built_in(monkeypatch):
    import jacopy.packages.generalized.bourbaki_exact as BX
    from jacopy.central.algebroid import algebroid
    from jacopy.packages.generalized.bourbaki_precalculus import BIota
    from jacopy.central.tangent.lie_bracket import lie_bracket

    def silent(self, expr):  # the old shape: rho of a bracket of phi-sections read as the Lie bracket
        chi, other = self._chi_other(expr)
        if isinstance(other, BX.ChiSec):
            return BX.Integer(0)
        return BIota(lie_bracket(other.u.U, other.v.U), chi.z)

    monkeypatch.setattr(BX.IsotropyDeclaration, "rewrite", silent)
    monkeypatch.setattr(BX.IsotropyDeclaration, "_own_bracket", lambda self, u: True)
    from jacopy.packages.generalized.bourbaki_structure import bourbaki_structure_context

    assert _isotropy_goal("Eb", bourbaki_structure_context("Eb", declare=("exact",))).status == "CLOSED"


# --------------------------------------------------------------------- #
# T2b L2-3 / L3-2 (closed by lane Y's value typing), L2-6, L2-7, L4-6    #
# --------------------------------------------------------------------- #


def _section_atom_goals():
    import jacopy.packages.generalized.bourbaki_exact as BX
    import jacopy.packages.generalized.bourbaki_precalculus as BP
    import jacopy.packages.generalized.general_twist as GT
    from jacopy.central.algebroid import algebroid
    from jacopy.central.algebroid.context import AlgebroidBracket

    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    (U,) = vector_fields("U")
    (z,) = BP.BourbakiPreCalculus().z_sections("z")
    E = BX.exact_bourbaki_context("E")
    Eg = algebroid("G")
    (u,) = Eg.sections("u")
    psi = GT.twist_morphism(Eg)
    return [
        (BX.exact_bourbaki_engine(E, reg), AlgebroidBracket("E", BX.PhiSec(E, U), BX.ChiSec(E, z)), BX.ChiSec(E, BP.BLieZ(U, z)), reg),
        (BP.bourbaki_engine(reg), BP.BLieZ(U, Product(f, z)), Sum(Product(f, BP.BLieZ(U, z)), Product(Act(U, f), z)), reg),
        (GT.general_twist_engine(Eg, reg), GT.PsiInvSec(psi, GT.PsiSec(psi, u)), u, reg),
    ]


def test_section_atoms_are_typed_as_sections():
    # T2b L2-3 / L3-2: closed on the merged tree by lane Y's value_kind of the
    # section atoms (phi, chi, Psi, Psi^-1 type their value from their operand)
    for eng, lhs, rhs, reg in _section_atom_goals():
        assert prove(lhs, rhs, engine=eng, registry=reg).status == "CLOSED", lhs


def test_wrong_fix_section_atoms_typed_by_their_class(monkeypatch):
    import jacopy.packages.generalized.bourbaki_exact as BX
    import jacopy.packages.generalized.general_twist as GT
    from jacopy.central.objects.kind import Kind

    for cls in (BX.PhiSec, BX.ChiSec, GT.PsiSec, GT.PsiInvSec):
        monkeypatch.setattr(cls, "value_kind", lambda self, registry=None: Kind("operator"))
    goals = _section_atom_goals()
    for e, l, r, g in (goals[0], goals[2]):  # the goals whose sides are section atoms
        assert prove(l, r, engine=e, registry=g).status != "CLOSED", l


def _bourbaki_constants():
    import jacopy.packages.generalized.bourbaki_exact as BX
    import jacopy.packages.generalized.bourbaki_precalculus as BP
    import jacopy.packages.generalized.bourbaki_structure as BS

    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    (U,) = vector_fields("U")
    B = BP.BourbakiPreCalculus()
    (z,) = B.z_sections("z")
    (r,) = B.r_sections("r")
    two = Integer(2)
    eng = BP.bourbaki_engine(reg)
    Ex = BX.exact_bourbaki_context("E")
    true = [
        (eng, BP.BD(Product(two, r)), Product(two, BP.BD(r))),
        (eng, BP.BLieR(U, Product(two, r)), Product(two, BP.BLieR(U, r))),
        (eng, BP.BSymbol(Product(two, f), r), Product(two, BP.BSymbol(f, r))),
        (eng, BP.BLieZ(Product(two, U), z), Product(two, BP.BLieZ(U, z))),
        (BS.bourbaki_structure_engine(Ex, reg), BS.BDop(Ex, Product(two, r)), Product(two, BS.BDop(Ex, r))),
        (eng, BP.BLieZ(U, Product(z, f)), Sum(Product(f, BP.BLieZ(U, z)), Product(Act(U, f), z))),
        (eng, BP.BIota(U, Product(z, f)), Product(f, BP.BIota(U, z))),
    ]
    false = [
        (eng, BP.BD(Product(f, r)), Product(f, BP.BD(r))),
        (eng, BP.BLieR(U, Product(f, r)), Product(f, BP.BLieR(U, r))),
    ]
    return reg, true, false


def test_bourbaki_slots_are_real_linear_and_functions_commute_with_values():
    reg, true, false = _bourbaki_constants()
    for eng, lhs, rhs in true:
        assert prove(lhs, rhs, engine=eng, registry=reg).status == "CLOSED", lhs
    for eng, lhs, rhs in false:
        assert prove(lhs, rhs, engine=eng, registry=reg).status != "CLOSED", lhs


def test_wrong_fix_a_leading_function_only_and_no_constant_law(monkeypatch):
    from jacopy.central.calculus.scalars import scalar_split
    from jacopy.packages.generalized import bourbaki_precalculus as BP

    def leading_functions_only(expr, registry, *, passes, constants_only=False):  # the old pull-out
        return None if constants_only else scalar_split(expr, registry, passes=passes)

    monkeypatch.setattr(BP, "_split_scalar", leading_functions_only)
    monkeypatch.setattr(BP, "_slot_split_scalar", leading_functions_only)  # the slot pull (fix round 2)
    monkeypatch.setattr(BP, "_is_constant", lambda f, registry: False)
    reg, true, _ = _bourbaki_constants()
    assert prove(true[0][1], true[0][2], engine=true[0][0], registry=reg).status != "CLOSED"
    assert prove(true[5][1], true[5][2], engine=true[5][0], registry=reg).status != "CLOSED"


def test_derived_bridges_belong_to_a_derived_context():
    import importlib

    DER = importlib.import_module("jacopy.packages.metric_affine.derived")
    from jacopy.central.algebroid import algebroid
    from jacopy.proof.expansion import ExpansionEngine

    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    E = algebroid("E")
    (u,) = E.sections("u")
    F = algebroid("F", bundle=E.bundle)  # same bundle, not E's derived context
    with pytest.raises(ValueError):
        DER.DerivedAnchorBridgeDefinition(E, F)
    from jacopy.packages.metric_affine.e_connection import e_connection

    D = DER.derived_algebroid(E, e_connection(E))
    eng = ExpansionEngine([DER.DerivedAnchorBridgeDefinition(E, D)])
    assert prove(Act(D.anchor(u), f), Act(E.anchor(u), f), engine=eng, registry=reg).status == "CLOSED"


def test_wrong_fix_an_unchecked_bridge_proves_an_unrelated_anchor(monkeypatch):
    import importlib

    DER = importlib.import_module("jacopy.packages.metric_affine.derived")
    from jacopy.central.algebroid import algebroid
    from jacopy.proof.expansion import ExpansionEngine

    monkeypatch.setattr(DER, "derived_is_projected", lambda base, derived: False)
    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    E = algebroid("E")
    (u,) = E.sections("u")
    F = algebroid("F", bundle=E.bundle)
    eng = ExpansionEngine([DER.DerivedAnchorBridgeDefinition(E, F)])
    assert prove(Act(F.anchor(u), f), Act(E.anchor(u), f), engine=eng, registry=reg).status == "CLOSED"


# --------------------------------------------------------------------- #
# U open 4: an operator acts by multiplication only as a typed function  #
# T2a K6: an ungraded factor never makes prove raise                     #
# --------------------------------------------------------------------- #


def _scalar_action(op_decl):
    from jacopy.central.tangent.tangent_expansion import tangent_engine
    from jacopy.core.expr import Symbol

    reg = PropertyRegistry()
    f, g = functions("f g", registry=reg)
    A = Symbol("A")
    if op_decl is not None:
        reg.declare(A, op_decl)
    return prove(Act(A, Product(f, g)), Product(f, Act(A, g)), engine=tangent_engine(registry=reg), registry=reg), A


def _registry_record_on(res, A):
    from jacopy.proof.registry_facts import facts_of

    return any(
        a.kind == "registry" and f" on {A._repr_inner()}" in a.name
        and (" on {} (a function; acts by multiplication)".format(A._repr_inner()) in a.name or "Scalar" in a.name)
        for a in res.requires
    )


def test_an_operator_multiplies_only_when_typed_a_function():
    from jacopy.core.properties import Graded, Scalar

    res, A = _scalar_action(None)  # an undeclared operator: neither C-infinity-linear nor a crash
    assert res.status == "RESIDUAL"
    for decl in (Graded(0), Scalar()):  # typed a function by THE typing: a recorded registry declaration
        res, A = _scalar_action(decl)
        assert res.status == "CLOSED" and _registry_record_on(res, A), decl


def test_an_ungraded_factor_leaves_the_product_unsorted():
    from jacopy.algorithms.simplify import simplify
    from jacopy.algorithms.sort_product import sort_product
    from jacopy.core.expr import Symbol
    from jacopy.core.properties import NonCommuting
    from jacopy.errors import UngradedFactorError

    reg = PropertyRegistry()
    p, q = Symbol("p"), Symbol("q")
    reg.declare(p, NonCommuting())
    reg.declare(q, NonCommuting())
    with pytest.raises(UngradedFactorError):
        sort_product(Product(q, p), reg)
    assert simplify(Product(q, p), reg) == Product(q, p)  # kept as written, no exception


def test_wrong_fix_the_sort_raises_out_of_prove(monkeypatch):
    import importlib

    from jacopy.algorithms.sort_product import sort_product

    S = importlib.import_module("jacopy.algorithms.simplify")

    def raising(expr, registry):  # the old pass: the sort's error escapes
        if expr.is_atom:
            return expr
        kids = tuple(raising(c, registry) for c in expr.children)
        out = expr._rebuild(kids) if kids else expr
        if isinstance(out, Product):
            out = sort_product(out, registry)[0]
        return out

    monkeypatch.setattr(S, "_sort_all_products", raising)
    # the old pass's error no longer escapes prove (THE engine boundary, K-SAG F25 round 2): it is a RESIDUAL
    # that names it (the fixed pass answers RESIDUAL with no engine error, above)
    res, _ = _scalar_action(None)
    assert res.status == "RESIDUAL" and "the engine raised" in res.reason, res


# --------------------------------------------------------------------- #
# Y §8.4: no linearity rule pulls a zero out of its slot                 #
# --------------------------------------------------------------------- #


def _sharp_of_a_zero_form():
    from jacopy.packages.poisson.core import SharpVF, poisson_structure
    from jacopy.packages.poisson.koszul_forms import SharpVFLinearityDefinition
    from jacopy.proof.registry_facts import registry_context

    reg = PropertyRegistry()
    P = poisson_structure("π")
    (a,) = forms("a", degree=1)
    rule = SharpVFLinearityDefinition(P, reg)
    e = SharpVF(P.pi, Product(Integer(0), a))
    with registry_context(reg):
        return rule.matches(e), rule, e, reg


def test_the_sharp_linearity_keeps_a_zero_in_its_slot():
    from jacopy.packages.poisson.core import SharpVF, poisson_structure
    from jacopy.proof.registry_facts import registry_context

    fired, rule, e, reg = _sharp_of_a_zero_form()
    assert not fired
    P = poisson_structure("π")
    (a,) = forms("a", degree=1)
    (f,) = functions("f", registry=reg)
    with registry_context(reg):
        assert rule.matches(SharpVF(P.pi, Product(f, a)))  # a function still pulls out


def test_wrong_fix_the_scalar_classifier_pulls_the_zero(monkeypatch):
    from jacopy.central.calculus import scalars
    from jacopy.packages.poisson import koszul_forms

    # the rule's pull-out is THE scalar_split since MERGE-F25-6 (T5-D2): its classifier is patched there
    # (the typing half of the classifier, is_nonzero_function, since lane O split off the order half)
    monkeypatch.setattr(scalars, "is_nonzero_function", koszul_forms.is_scalar_function)
    fired, rule, e, reg = _sharp_of_a_zero_form()
    assert fired


# --------------------------------------------------------------------- #
# Item 12: 0·(X·Y) is the zero OPERATOR; a zero multivector's degree is  #
# stated, never invented                                                 #
# --------------------------------------------------------------------- #


def _zero_composite():
    from jacopy.central.tangent.tangent_expansion import tangent_engine

    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    X, Y = vector_fields("X Y")
    (a,) = forms("a", degree=1)
    return reg, f, X, Y, a, Product(Integer(0), Product(X, Y)), tangent_engine(registry=reg)


def test_zero_times_a_composition_is_the_zero_operator():
    from jacopy.central.objects.interior import Interior
    from jacopy.central.objects.kind import kind_of
    from jacopy.central.objects.multivector_interior import MultivectorInterior
    from jacopy.errors import JacoPyValueError
    from jacopy.central.objects import p_vectors

    reg, f, X, Y, a, Z0, eng = _zero_composite()
    k = kind_of(Z0, reg)
    assert k.kind == "operator" and k.zero
    # not the zero of a VECTOR slot: the interior by it is ill-typed
    assert prove(Act(Interior(Z0), a), Integer(0), engine=eng, registry=reg).status == "INVALID"
    # the zero operator on a function is zero
    assert prove(Act(Z0, f), Integer(0), engine=eng, registry=reg).status == "CLOSED"
    # a multivector slot never invents a degree for a zero OPERATOR: it is built
    # (no exception) with a symbolic degree of its own, and nothing closes on it
    from jacopy.core.symbolic_degree import Degree

    for op in (MultivectorInterior(Z0), MultivectorInterior.of(Z0, reg)):
        assert op.multivector_degree.as_int() is None and op.multivector_degree.parity() is None
        assert prove(Act(op, a), Integer(0), engine=eng, registry=reg).status != "CLOSED"
    with pytest.raises(JacoPyValueError):  # a non-zero composition: no degree at all, as before
        MultivectorInterior(Product(X, Y))
    assert MultivectorInterior(Z0, multivector_degree=2).multivector_degree == Degree.const(2)
    assert MultivectorInterior(Integer(0)).multivector_degree == 0  # the numeral: ι_0, the library's convention
    (P2,) = p_vectors("P", degree=2)
    assert MultivectorInterior(Product(Integer(0), P2)).multivector_degree == 2


def test_wrong_fix_zero_of_every_slot_closes_the_ill_typed_interior(monkeypatch):
    from jacopy.central.objects import kind as K
    from jacopy.central.objects.interior import Interior

    real = K._kind_of_impl

    def old(expr, registry=None):  # 0·(typed composite) as the zero of every slot
        out = real(expr, registry)
        return K.ZERO if out.kind == "operator" and out.zero else out

    monkeypatch.setattr(K, "_kind_of_impl", old)
    reg, f, X, Y, a, Z0, eng = _zero_composite()
    assert prove(Act(Interior(Z0), a), Integer(0), engine=eng, registry=reg).status == "CLOSED"


# --------------------------------------------------------------------- #
# MERGE25 §8.2: a declared form degree is a user declaration, not an     #
# arity reading                                                          #
# --------------------------------------------------------------------- #


def _k5_declared():
    from jacopy.algebra.lie_bracket_vf import LieBracketVF
    from jacopy.central.tangent.exterior import d
    from jacopy.central.tangent.tangent_expansion import tangent_engine
    from jacopy.core.expr import Symbol
    from jacopy.core.multi_eval import MultiEval
    from jacopy.core.pairing import Pairing

    class OneForm(Symbol):
        wedge_degree = 1

    reg = PropertyRegistry()
    X, Y = vector_fields("X Y")
    h = OneForm("h")
    pal = Sum(Act(X, Pairing(h, Y)), Neg(Act(Y, Pairing(h, X))), Neg(Pairing(h, LieBracketVF(X, Y))))
    res = prove(MultiEval(d(h), X, Y), pal, engine=tangent_engine(registry=reg), registry=reg)
    return res, [a.name for a in res.requires if a.kind == "caller"]


def test_a_declared_form_degree_is_recorded_as_the_users_declaration():
    res, names = _k5_declared()
    assert res.status == "CLOSED"
    assert not any("arity" in n for n in names)
    assert any(n.startswith("user declaration") and "wedge_degree" in n for n in names)


def test_wrong_fix_the_form_degree_ignores_the_declaration(monkeypatch):
    import jacopy.algebra.derivation as der
    from jacopy.central.calculus.bracket_calculus import BracketCalculus

    # the degree law reads a typed value's degree from THE typing, which reads the caller's
    # statement (K-SAG F25G3 T1 S-1, one degree source): the wrong fix is the operator walk alone
    monkeypatch.setattr(der, "_typed_value_degree", lambda expr, registry: None)
    monkeypatch.setattr(BracketCalculus, "form_degree", lambda self, expr, registry: der.degree_of(expr, registry))
    res, names = _k5_declared()
    # the declaration not read: the degree is not taken from the arity either (K-SAG F25-T4), so the
    # Palais expansion does not run and the goal does not close -- the CLOSED above goes red
    assert res.status != "CLOSED" and not any("arity" in n for n in names)


# --------------------------------------------------------------------- #
# MERGE25 §8.1: the declaration the prove gate typed by is recorded on   #
# every prove entry and in every record built from the chain             #
# --------------------------------------------------------------------- #


def _gate_typed_goal():
    from jacopy.core.expr import Symbol
    from jacopy.core.pairing import Pairing

    class OneForm(Symbol):
        wedge_degree = 1

    reg = PropertyRegistry()
    X, Y = vector_fields("X Y")
    h = OneForm("h")
    # no rule reads h's declaration: only the gate does
    return reg, Sum(Pairing(h, X), Pairing(h, Y)), Sum(Pairing(h, Y), Pairing(h, X))


def _caller_records(requires):
    return [a for a in requires if a.kind == "caller" and a.name.startswith("user declaration")]


def _gate_records_everywhere():
    from jacopy.central.tangent.tangent_expansion import tangent_engine
    from jacopy.proof.theorems import Theorem
    from jacopy.proof.verifier import show_equal

    reg, lhs, rhs = _gate_typed_goal()
    res = prove(lhs, rhs, engine=tangent_engine(registry=reg), registry=reg)
    chain = show_equal(lhs, rhs, registry=reg, engine=tangent_engine(registry=reg))
    return [
        (res.status == "CLOSED", _caller_records(res.requires)),
        (True, _caller_records(Theorem("p", "s", lhs, rhs, res.chain).with_structural_requires().requires)),
        (True, _caller_records(Theorem("s", "s", lhs, rhs, chain).with_structural_requires().requires)),
    ]


def test_the_gates_caller_declaration_reaches_every_record():
    for ok, records in _gate_records_everywhere():
        assert ok and records, records


def test_wrong_fix_the_gate_step_dropped(monkeypatch):
    import jacopy.proof.result as result

    monkeypatch.setattr(result, "gate_declarations_step", lambda start, log: None)
    assert any(not records for _, records in _gate_records_everywhere())


# --------------------------------------------------------------------- #
# T2a / T2b K items: the rules ask THE typing before firing; a rule      #
# never raises out of its rewrite                                        #
# --------------------------------------------------------------------- #


def _k_cast():
    from jacopy.central.objects import p_vectors
    from jacopy.central.objects.tensor import Tensor

    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    X, Y, Z = vector_fields("X Y Z")
    a, b, c = forms("a b c", degree=1)
    (om,) = forms("om", degree=2)
    (P,) = p_vectors("P", degree=2)
    T = Tensor("T", upper=0, lower=2)
    return reg, f, X, Y, Z, a, b, c, om, P, T


def _fires(rule, expr, reg):
    from jacopy.proof.registry_facts import registry_context

    with registry_context(reg):
        return rule.matches(expr)


def test_K2_a_product_with_a_multivector_is_no_wedge():
    from jacopy.central.calculus.bracket_calculus import HeadFormProductLiftDefinition
    from jacopy.central.calculus.slot_rules import FormProductToWedgeDefinition
    from jacopy.core.multi_eval import MultiEval

    reg, f, X, Y, Z, a, b, c, om, P, T = _k_cast()
    HL, FW = HeadFormProductLiftDefinition(reg), FormProductToWedgeDefinition(reg)
    assert _fires(HL, MultiEval(Product(a, b), X, Y), reg)
    assert not _fires(HL, MultiEval(Product(a, P), X, Y, Z), reg)
    assert _fires(FW, Product(a, b), reg)
    assert not _fires(FW, Product(a, P), reg) and not _fires(FW, Product(P, P), reg)


def test_K3_projections_musicals_and_covariant_evaluation_are_typed():
    from jacopy.central.calculus.partial_eval_rules import MusicalAsPartialEvalDefinition
    from jacopy.central.calculus.symmetrize_rules import SymAltEvalDefinition
    from jacopy.central.calculus.tensor_calculus import TensorCovariantEvalDefinition
    from jacopy.central.objects.connection import connection
    from jacopy.central.objects.musical import Sharp
    from jacopy.core.symmetrize import Symmetrization
    from jacopy.core.multi_eval import MultiEval

    reg, f, X, Y, Z, a, b, c, om, P, T = _k_cast()
    SA = SymAltEvalDefinition()
    assert _fires(SA, MultiEval(Symmetrization(T), X, Y, slot_kind="vector"), reg)
    assert not _fires(SA, MultiEval(Symmetrization(om), X, Y, Z, slot_kind="vector"), reg)
    assert not _fires(SA, MultiEval(Symmetrization(f), X, Y, slot_kind="vector"), reg)
    MU = MusicalAsPartialEvalDefinition()
    assert _fires(MU, Act(Sharp(P), a), reg)
    assert not _fires(MU, Act(Sharp(P), X), reg) and not _fires(MU, Act(Sharp(om), a), reg)
    nab = connection()
    TC = TensorCovariantEvalDefinition(reg)
    assert _fires(TC, MultiEval(Act(nab.op(X), T), Y, Z, slot_kind="mixed"), reg)
    assert not _fires(TC, MultiEval(Act(nab.op(f), T), Y, Z, slot_kind="mixed"), reg)


def test_K6_an_unsignable_leibniz_split_stays_inert_inside_prove():
    from jacopy.central.tangent.cartan_rules import DWedgeLeibnizDefinition
    from jacopy.central.tangent.exterior import d
    from jacopy.central.tangent.tangent_expansion import tangent_engine
    from jacopy.core.symbolic_degree import Degree
    from jacopy.core.wedge import Wedge

    reg, f, X, Y, Z, a, b, c, om, P, T = _k_cast()
    (sig,) = forms("sigma", degree=Degree.var("p"))
    eng = tangent_engine(registry=reg)
    eng.register(DWedgeLeibnizDefinition(reg))
    res = prove(d(Wedge(sig, a)), Wedge(d(sig), a), engine=eng, registry=reg)  # raised a TypeError / ValueError
    assert res.status == "RESIDUAL"
    assert prove(d(Wedge(a, b)), Sum(Wedge(d(a), b), Neg(Wedge(a, d(b)))), engine=eng, registry=reg).status == "CLOSED"


def test_K8_multivector_rules_need_a_multivector_and_one_forms():
    from jacopy.central.objects.multivector_interior import (
        MultivectorInterior,
        MultivectorInteriorDecomposableFormDefinition,
        MultivectorWedgeEvalDefinition,
    )
    from jacopy.core.multi_eval import MultiEval
    from jacopy.core.wedge import Wedge

    reg, f, X, Y, Z, a, b, c, om, P, T = _k_cast()
    DF = MultivectorInteriorDecomposableFormDefinition(reg)
    assert _fires(DF, Act(MultivectorInterior(P), Wedge(a, b, c)), reg)
    assert not _fires(DF, Act(MultivectorInterior(Wedge(a, b), multivector_degree=2), Wedge(a, b, c)), reg)
    WE = MultivectorWedgeEvalDefinition()
    assert _fires(WE, MultiEval(Wedge(X, Y), a, b, alternating=True, slot_kind="covector"), reg)
    assert not _fires(WE, MultiEval(Wedge(X, Y), om, b, alternating=True, slot_kind="covector"), reg)


def test_L1_nambu_and_koszul_legs_are_one_forms_and_rules_never_raise():
    from jacopy.algebra.lie_bracket_vf import LieBracketVF
    from jacopy.central.objects import p_vectors
    from jacopy.central.objects.multivector import PVector
    from jacopy.central.objects.tilde_interior import TildeInterior
    from jacopy.core.multi_eval import MultiEval
    from jacopy.core.pairing import Pairing
    from jacopy.errors import JacoPyValueError
    from jacopy.packages.drinfeld import roytenberg as ro
    from jacopy.packages.drinfeld import tilde_calculus as tc
    from jacopy.packages.poisson import core, koszul_forms as kf, nambu as nb, symplectic as sy, tilde as tl

    reg, f, X, Y, Z, a, b, c, om, P, T = _k_cast()
    V1 = PVector("V1", degree=1)
    N1 = nb.nambu_structure("Π", p=1)
    act = nb.NambuSharpActionDefinition(N1, reg)
    assert _fires(act, Act(N1.sharp_vf(a), f), reg)
    assert not _fires(act, Act(N1.sharp_vf(V1), f), reg)  # L1-3: a 1-vector is no 1-form
    assert not _fires(act, Act(N1.sharp_vf(a), X), reg)  # a vector field acts on functions
    pe = tc.NambuSharpPairingEvalDefinition(N1, reg)
    assert _fires(pe, Pairing(b, N1.sharp_vf(a)), reg)
    assert not _fires(pe, Pairing(om, N1.sharp_vf(om)), reg)  # L1-4: the p = 1 leg is checked
    Pp = core.poisson_structure("π")
    kb = kf.KoszulBracketDefinition(Pp)
    assert not _fires(kb, kf.KoszulBracket(Pp.pi, V1, b), reg)
    # L1-6: the tilde evaluation of a FORM head and the ψ-twisted FI on a non-1-form are inert
    ev = tl.TildeInteriorEvalDefinition(Pp, reg)
    assert _fires(ev, Pairing(Act(TildeInterior(a), P), b), reg)
    assert not _fires(ev, Pairing(Act(TildeInterior(a), om), b), reg)
    psi_host = nb.nambu_structure("ψ", p=2)
    psi = ro.PsiTwistedFIDeclaration(Pp.with_declarations(("psi-twisted-fundamental-identity", psi_host.pi)), psi_host)
    assert _fires(psi, LieBracketVF(Pp.sharp_vf(a), Pp.sharp_vf(b)), reg)
    assert not _fires(psi, LieBracketVF(Pp.sharp_vf(om), Pp.sharp_vf(b)), reg)
    # L1-7: the constructors check the twist's degree
    with pytest.raises(JacoPyValueError):
        ro.PsiTwistedFIDeclaration(Pp, nb.nambu_structure("ψ3", p=3))
    with pytest.raises(JacoPyValueError):
        ro.TwistedFIDeclaration(N1, a)
    # L1-9: the Hamiltonian evaluation of ω on exactly two vectors
    S = sy.symplectic_structure()
    ham = sy.SymplecticHamiltonianDefinition(S)
    assert _fires(ham, MultiEval(S.omega, S.hamiltonian(f), Y, alternating=True, slot_kind="vector"), reg)
    assert not _fires(ham, MultiEval(S.omega, S.hamiltonian(f), Y, Z, alternating=True, slot_kind="vector"), reg)


# --------------------------------------------------------------------- #
# Lead decision on §5.7: the gate, kind_of and the zero judgment read a  #
# caller class's own declaration from ONE source                         #
# --------------------------------------------------------------------- #


def _linear_goal(declared=True):
    from jacopy.core.expr import Symbol
    from jacopy.core.pairing import Pairing

    class OneForm(Symbol):
        wedge_degree = 1

    X, Y = vector_fields("X Y")
    h = OneForm("h") if declared else Symbol("h")
    return Pairing(h, Sum(X, Y)), Sum(Pairing(h, X), Pairing(h, Y))


def _both_entries(lhs, rhs):
    from jacopy.central.tangent.tangent_expansion import tangent_engine
    from jacopy.errors import ProofFailure
    from jacopy.proof.theorems import Theorem
    from jacopy.proof.verifier import show_equal

    reg = PropertyRegistry()
    res = prove(lhs, rhs, engine=tangent_engine(registry=reg), registry=reg)
    try:
        chain = show_equal(lhs, rhs, registry=reg, engine=tangent_engine(registry=reg))
        shown = Theorem("s", "s", lhs, rhs, chain).with_structural_requires(reg)
    except ProofFailure:
        shown = None
    return res, shown


def test_a_declared_caller_class_is_typed_on_every_entry():
    res, shown = _both_entries(*_linear_goal())
    assert res.status == "CLOSED" and _caller_records(res.requires)
    assert shown is not None and _caller_records(shown.requires)
    res, shown = _both_entries(*_linear_goal(declared=False))
    assert res.status == "RESIDUAL" and shown is None


def test_wrong_fix_the_zero_judgment_ignores_the_declaration(monkeypatch):
    from jacopy.central.objects import kind as K
    import jacopy.proof.kernel.extensionality as X

    from jacopy.core.pairing import Pairing

    # the goal reaches the zero judgment directly: ⟨h, 0⟩ = 0 (the expanded comparison of the simplifier
    # opens no slot here; it closes ⟨h, X + Y⟩ = ⟨h, X⟩ + ⟨h, Y⟩ by positive typing — K-SAG F26 name dependence)
    lhs, _ = _linear_goal()
    zero_goal = (Pairing(lhs.alpha, Integer(0)), Integer(0))  # was: _linear_goal() — no longer reaches the judgment alone
    res, shown = _both_entries(*zero_goal)
    assert res.status == "CLOSED" and shown is not None  # new: the goal closes with the declaration read
    real = K.user_declared_kind
    monkeypatch.setattr(X, "_typed", (lambda orig: (lambda c, slot, reg: False if real(c) is not None else orig(c, slot, reg)))(X._typed))
    res, shown = _both_entries(*zero_goal)  # was: _both_entries(*_linear_goal()) — see the goal above
    assert shown is None
    assert res.status != "CLOSED"  # new: the mutant leaves prove open too
# --------------------------------------------------------------------- #
# Y §8.6: simplify does not cancel an ill-typed x − x (no EQUAL claim)   #
# --------------------------------------------------------------------- #


def _sharps():
    from jacopy.central.objects import Bundle, p_vectors
    from jacopy.packages.poisson.core import SharpVF

    reg = PropertyRegistry()
    (g,) = functions("g", registry=reg)
    (a,) = forms("a", degree=1)
    (w,) = forms("w", degree=2)
    (P,) = p_vectors("P", degree=2)
    (P3,) = p_vectors("P3", degree=3)
    (PE,) = p_vectors("PE", degree=2, bundle=Bundle("E"))
    good = SharpVF(P, a)
    bad = [SharpVF(P3, a), SharpVF(PE, a), SharpVF(P, w), SharpVF(P, g)]
    return reg, good, bad


def test_simplify_cancels_only_typed_differences():
    from jacopy.algorithms.simplify import simplify
    from jacopy.core.expr import Symbol

    reg, good, bad = _sharps()
    assert simplify(Sum(good, Neg(good)), reg) == Integer(0)
    assert simplify(Sum(Symbol("x"), Neg(Symbol("x"))), reg) == Integer(0)  # free algebra: not ill-typed
    for V in bad:
        assert simplify(Sum(V, Neg(V)), reg) != Integer(0), V
        assert prove_invalid(V, reg)


def prove_invalid(V, reg):
    from jacopy.central.tangent.tangent_expansion import tangent_engine

    return prove(Sum(V, Neg(V)), Integer(0), engine=tangent_engine(registry=reg), registry=reg).status == "INVALID"


def test_wrong_fix_cancellation_by_definedness_only(monkeypatch):
    import importlib

    from jacopy.algorithms.simplify import simplify

    C = importlib.import_module("jacopy.algorithms.canonicalize")

    monkeypatch.setattr(C, "_cancels", C._is_defined)
    reg, good, bad = _sharps()
    assert simplify(Sum(bad[0], Neg(bad[0])), reg) == Integer(0)


def _independent_a_symmetric_part():
    from jacopy.central.algebroid import algebroid, algebroid_engine
    from jacopy.packages.generalized.bourbaki_precalculus import BourbakiPreCalculus, prove_standard_symmetric_part

    reg = PropertyRegistry()
    A = algebroid("A", declare=("antisymmetric",))
    a, b = A.sections("a b")
    z, y = BourbakiPreCalculus().z_sections("z y")
    return prove_standard_symmetric_part(a, z, b, y, registry=reg, bracket=A.bracket, base_engine=algebroid_engine(A, registry=reg))


def test_the_quintet_directions_are_sections_of_its_base_algebroid():
    from jacopy.central.algebroid import algebroid
    from jacopy.central.objects.kind import kind_of
    from jacopy.packages.generalized.bourbaki_precalculus import BIota, BourbakiPreCalculus

    A = algebroid("A")
    (a,) = A.sections("a")
    (X,) = vector_fields("X")
    (y,) = BourbakiPreCalculus().z_sections("y")
    assert kind_of(BIota(a, y, base=A)).kind != "mismatch"
    assert kind_of(BIota(a, y)).kind == "mismatch"  # base TM: an A-section is no direction
    assert kind_of(BIota(X, y, base=A)).kind == "mismatch"  # a TM vector is no A-section
    assert BIota(a, y, base=A) != BIota(a, y)  # the base is identity data
    # Thm 9.1 on an independent A closes for the right reason (the ill-typed x − x gate is on)
    assert all(r.status == "CLOSED" for r in _independent_a_symmetric_part())


def test_wrong_fix_the_quintet_base_fixed_to_tm(monkeypatch):
    from jacopy.packages.generalized import bourbaki_precalculus as BP
    from jacopy.errors import ProofFailure

    monkeypatch.setattr(BP._DirectedAtom, "_direction_slot", lambda self: "tangent")
    # the builder returns its verdicts (no raise): some component does not close
    assert any(r.status != "CLOSED" for r in _independent_a_symmetric_part())
