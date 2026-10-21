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
    assert prove(eng, _odd_pair(M, a, b, h, k), Product(h, k, gi), registry=reg).status == "RESIDUAL"
    lhs = Sum(Product(al, be, M.bracket(a, b)), Product(be, al, M.bracket(b, a)))
    assert prove(eng, lhs, Product(al, be, gi), registry=reg).status == "RESIDUAL"
    # the correct twins close
    twin = Product(h, k, Sum(M.bracket(a, b), Neg(M.bracket(b, a))))
    assert prove(eng, _odd_pair(M, a, b, h, k), twin, registry=reg).status == "CLOSED"
    even = Sum(Product(f, g, M.bracket(a, b)), Product(g, f, M.bracket(b, a)))
    assert prove(eng, even, Product(f, g, gi), registry=reg).status == "CLOSED"
    same = Sum(Product(h, k, M.bracket(a, b)), Product(h, k, M.bracket(b, a)))
    assert prove(eng, same, Product(h, k, gi), registry=reg).status == "CLOSED"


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


def test_metric_affine_collections_compare_the_ordered_context():
    from jacopy.packages.metric_affine.admissible import AdmissibilityDeclaration, MetricCompatibilityCollection
    from jacopy.packages.metric_affine.e_koszul import AdmissibilityMetricPairCollection

    reg, h, k, E, u, v, w, nab, fr = _metric_affine_setup()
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
    assert prove(eng, _odd_pair(M, a, b, h, k), Product(h, k, gi), registry=reg).status == "CLOSED"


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
    assert prove(eng, *_lie_of_bivector_goal(f, X, Y, Z), registry=reg).status == "CLOSED"
    twin = Sum(Act(Interior(X), d(w)), d(Act(Interior(X), w)))
    assert prove(eng, L(X, w), twin, registry=reg).status == "CLOSED"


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
    return prove(eng, Act(CARTAN_TM.lie(X), P), claim, registry=reg).status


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
        assert prove(tangent_engine(registry=reg), lhs, rhs, registry=reg).status == "CLOSED", lhs
    for lhs, rhs in false:
        assert prove(tangent_engine(registry=reg), lhs, rhs, registry=reg).status == "RESIDUAL", lhs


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
    assert prove(tangent_engine(registry=reg), *true[1], registry=reg).status == "RESIDUAL"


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
    assert prove(eng, i(X, i(Pq, t)), Neg(i(Pq, i(X, t))), registry=reg).status == "INVALID"
    assert not rule.matches(i(Y, i(Pq, t)))
    assert not rule.matches(i(Y, i(Power(Integer(0), Integer(-1)), t)))
    assert prove(eng, i(Y, i(X, t)), Neg(i(X, i(Y, t))), registry=reg).status == "CLOSED"


def test_wrong_fix_interior_anticommutation_without_both_layers(monkeypatch):
    import jacopy.proof.result as result
    from jacopy.packages.drinfeld import tilde_calculus as tc

    monkeypatch.setattr(result, "goal_gate", lambda lhs, rhs, registry=None: None)
    reg, X, Y, Pq, t, eng, rule, i = _interior_setup()
    assert prove(eng, i(X, i(Pq, t)), Neg(i(Pq, i(X, t))), registry=reg).status != "CLOSED"  # the rule layer holds
    monkeypatch.setattr(tc, "_typed_vector", lambda v: True)
    assert prove(eng, i(X, i(Pq, t)), Neg(i(Pq, i(X, t))), registry=reg).status == "CLOSED"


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
    assert prove(eng, sym(A, B, Q), Integer(0), registry=reg).status != "CLOSED"  # 2-forms commute
    assert prove(eng, sym(ga, om, R), Integer(0), registry=reg).status != "CLOSED"  # parity unknown
    assert prove(eng, sym(om, et, R), Integer(0), registry=reg).status == "CLOSED"


def test_wrong_fix_tilde_anticommutation_by_order_only(monkeypatch):
    from jacopy.packages.generalized import r_twisted

    monkeypatch.setattr(r_twisted, "_one_form", lambda a: True)
    reg, A, B, om, et, Q, R, eng, sym = _tilde_setup()
    assert prove(eng, sym(A, B, Q), Integer(0), registry=reg).status == "CLOSED"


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
    assert prove(eng, *false, registry=reg).status != "CLOSED"
    assert not rule.matches(false[0])
    assert prove(eng, theta(beta), rule.rewrite(theta(beta)), registry=reg).status == "CLOSED"


def test_wrong_fix_theta_contraction_on_any_head(monkeypatch):
    from jacopy.packages.generalized.r_twisted import ThetaEvalOfContractionInteriorDefinition

    monkeypatch.setattr(ThetaEvalOfContractionInteriorDefinition, "_alternating_two_form", lambda self, b: True)
    reg, rule, eng, theta, beta, false = _theta_setup()
    assert prove(eng, *false, registry=reg).status == "CLOSED"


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
    lhs = BS.BMetric(BX.ChiSec(z), AlgebroidBracket(bracket_name or alg_name, BX.PhiSec(U), BX.PhiSec(V)))
    return prove(eng, lhs, BP.BIota(BP.lie_bracket(U, V), z), registry=reg)


def _rests_on_anchor_morphism(res):
    from jacopy.core.trust import key_of

    return any(isinstance(key_of(a), tuple) and key_of(a)[:1] == ("AnchorMorphismDeclaration",) for a in res.requires)


def test_isotropy_reaches_the_lie_bracket_only_through_the_declared_anchor_morphism():
    import jacopy.packages.generalized.bourbaki_exact as BX
    from jacopy.central.algebroid import algebroid

    bare = algebroid("Eb")  # declares nothing: rho([phi U, phi V]) = [U, V] is not available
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
    assert _isotropy_goal("Eb", algebroid("Eb")).status == "CLOSED"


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
    return [
        (BX.exact_bourbaki_engine(E, reg), AlgebroidBracket("E", BX.PhiSec(U), BX.ChiSec(z)), BX.ChiSec(BP.BLieZ(U, z)), reg),
        (BP.bourbaki_engine(reg), BP.BLieZ(U, Product(f, z)), Sum(Product(f, BP.BLieZ(U, z)), Product(Act(U, f), z)), reg),
        (GT.general_twist_engine(Eg, reg), GT.PsiInvSec(GT.PsiSec(u)), u, reg),
    ]


def test_section_atoms_are_typed_as_sections():
    # T2b L2-3 / L3-2: closed on the merged tree by lane Y's value_kind of the
    # section atoms (phi, chi, Psi, Psi^-1 type their value from their operand)
    for eng, lhs, rhs, reg in _section_atom_goals():
        assert prove(eng, lhs, rhs, registry=reg).status == "CLOSED", lhs


def test_wrong_fix_section_atoms_typed_by_their_class(monkeypatch):
    import jacopy.packages.generalized.bourbaki_exact as BX
    import jacopy.packages.generalized.general_twist as GT
    from jacopy.central.objects.kind import Kind

    for cls in (BX.PhiSec, BX.ChiSec, GT.PsiSec, GT.PsiInvSec):
        monkeypatch.setattr(cls, "value_kind", lambda self, registry=None: Kind("operator"))
    goals = _section_atom_goals()
    for e, l, r, g in (goals[0], goals[2]):  # the goals whose sides are section atoms
        assert prove(e, l, r, registry=g).status != "CLOSED", l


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
    true = [
        (eng, BP.BD(Product(two, r)), Product(two, BP.BD(r))),
        (eng, BP.BLieR(U, Product(two, r)), Product(two, BP.BLieR(U, r))),
        (eng, BP.BSymbol(Product(two, f), r), Product(two, BP.BSymbol(f, r))),
        (eng, BP.BLieZ(Product(two, U), z), Product(two, BP.BLieZ(U, z))),
        (BS.bourbaki_structure_engine(BX.exact_bourbaki_context("E"), reg), BS.BDop(Product(two, r)), Product(two, BS.BDop(r))),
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
        assert prove(eng, lhs, rhs, registry=reg).status == "CLOSED", lhs
    for eng, lhs, rhs in false:
        assert prove(eng, lhs, rhs, registry=reg).status != "CLOSED", lhs


def test_wrong_fix_a_leading_function_only_and_no_constant_law(monkeypatch):
    from jacopy.central.calculus.scalars import scalar_split
    from jacopy.packages.generalized import bourbaki_precalculus as BP

    def leading_functions_only(expr, registry, constants_only=False):  # the old pull-out
        return None if constants_only else scalar_split(expr, registry)

    monkeypatch.setattr(BP, "_split_scalar", leading_functions_only)
    monkeypatch.setattr(BP, "_is_constant", lambda f, registry: False)
    reg, true, _ = _bourbaki_constants()
    assert prove(true[0][0], true[0][1], true[0][2], registry=reg).status != "CLOSED"
    assert prove(true[5][0], true[5][1], true[5][2], registry=reg).status != "CLOSED"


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
    D = DER.derived_algebroid(E)
    eng = ExpansionEngine([DER.DerivedAnchorBridgeDefinition(E, D)])
    assert prove(eng, Act(D.anchor(u), f), Act(E.anchor(u), f), registry=reg).status == "CLOSED"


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
    assert prove(eng, Act(F.anchor(u), f), Act(E.anchor(u), f), registry=reg).status == "CLOSED"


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
    return prove(tangent_engine(registry=reg), Act(A, Product(f, g)), Product(f, Act(A, g)), registry=reg), A


def _registry_record_on(res, A):
    from jacopy.proof.registry_facts import facts_of

    return any(getattr(fact, "subject", None) == A or A in getattr(fact, "__dict__", {}).values() for fact in facts_of(res.requires)) or any(
        a.kind == "registry" and f" on {A._repr_inner()}" in a.name for a in res.requires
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
    with pytest.raises(ValueError):
        _scalar_action(None)
