"""The ``requires`` declaration of a rewrite and THE central judgments that
admit it (K-SAG F25-6 pilot P1, design section 4; ``jacopy.proof.judgment``).

* a rule (:class:`~jacopy.proof.expansion.Definition`) that declares its
  requirements fires only when :func:`~jacopy.proof.judgment.admit` admits
  them: UNDEFINED / UNRECOGNIZED is no match, CONDITIONAL is recorded as the
  firing's own hypothesis (the step's registry facts, the proof's
  ``requires``); an undeclared rule behaves as before;
* a :class:`~jacopy.algorithms.rewrite.Rule` with ``requires`` likewise;
* a caller's own ``Requirement`` class is refused loudly (lead decision Q4);
* the undeclared-rule ratchet: every library rule class that declares nothing
  is listed in :data:`UNDECLARED_RULES`; a new undeclared library rule is red,
  and a listed rule that starts declaring must leave the list (two-way: the
  list only shrinks).
"""
from __future__ import annotations

import importlib
import pkgutil

import pytest

from jacopy.algebra.derivation import Act, Derivation
from jacopy.core.expr import Integer, Neg, Power, Product, Rational, Sum, Symbol
from jacopy.core.registry import PropertyRegistry
from jacopy.proof.expansion import Definition, ExpansionEngine
from jacopy.proof.judgment import (FULL, STRUCTURAL, Commutes, Nonzero, PowerDefined, Requirement, Status, Verdict,
                                   admit, judge)

#: every library Definition subclass that declares no requirements (module.qualname), at the pilot's start
UNDECLARED_RULES = frozenset({
    "jacopy.central.algebroid.declarations.AnchorMorphismDeclaration",
    "jacopy.central.algebroid.declarations.AntisymmetryDeclaration",
    "jacopy.central.algebroid.declarations.JacobiDeclaration",
    "jacopy.central.algebroid.declarations.LeftLeibnizDeclaration",
    "jacopy.central.algebroid.declarations.MetricInvarianceDeclaration",
    "jacopy.central.algebroid.declarations.RightLeibnizDeclaration",
    "jacopy.central.algebroid.declarations.SymmetricPartDeclaration",
    "jacopy.central.algebroid.locality.LocalityProjectorAbsorptionDefinition",
    "jacopy.central.algebroid.locality.LocalityProjectorIdempotenceDefinition",
    "jacopy.central.algebroid.locality.LocalityProjectorKernelDefinition",
    "jacopy.central.algebroid.operators.DerivatorExpansionDefinition",
    "jacopy.central.algebroid.operators.JacobiatorExpansionDefinition",
    "jacopy.central.algebroid.operators.MappedSectionLinearityDefinition",
    "jacopy.central.algebroid.operators.PredatorExpansionDefinition",
    "jacopy.central.algebroid.rules.AnchorLinearityDefinition",
    "jacopy.central.algebroid.rules.BracketBilinearityDefinition",
    "jacopy.central.algebroid.rules.CoboundaryLinearityDefinition",
    "jacopy.central.algebroid.rules.CoboundaryPairingDefinition",
    "jacopy.central.algebroid.rules.LocalityMultilinearityDefinition",
    "jacopy.central.algebroid.rules.MetricBilinearityDefinition",
    "jacopy.central.algebroid.rules.MetricSharpEvaluationDefinition",
    "jacopy.central.algebroid.rules.MetricSharpLinearityDefinition",
    "jacopy.central.algebroid.rules.MetricSymmetryDefinition",
    "jacopy.central.algebroid.rules.OwnerResolutionDefinition",
    "jacopy.central.algebroid.rules.SectionCoefficientOrderDefinition",
    "jacopy.central.calculus.bracket_calculus.ActExpansionDefinition",
    "jacopy.central.calculus.bracket_calculus.FormTensorValueDefinition",
    "jacopy.central.calculus.bracket_calculus.HeadFormProductLiftDefinition",
    "jacopy.central.calculus.bracket_calculus.HeadScalarDefinition",
    "jacopy.central.calculus.bracket_calculus.HeadSumDefinition",
    "jacopy.central.calculus.bracket_calculus.IntrinsicDDefinition",
    "jacopy.central.calculus.bracket_calculus.IntrinsicLDefinition",
    "jacopy.central.calculus.bracket_calculus.MultiEvalArgLinearityDefinition",
    "jacopy.central.calculus.bracket_calculus.OperatorSlotAdditivityDefinition",
    "jacopy.central.calculus.bracket_calculus.PairingVectorScalarDefinition",
    "jacopy.central.calculus.bracket_calculus.SlotNegDefinition",
    "jacopy.central.calculus.bracket_calculus.SlotZeroDefinition",
    "jacopy.central.calculus.bracket_calculus.ValuedHeadEvaluationDefinition",
    "jacopy.central.calculus.indexed_rules.IndexedSumEvalPushInDefinition",
    "jacopy.central.calculus.indexed_rules.IndexedSumLinearityDefinition",
    "jacopy.central.calculus.indexed_rules.KroneckerContractionDefinition",
    "jacopy.central.calculus.indexed_rules.WedgeEvalDefinition",
    "jacopy.central.calculus.interior_rules.InteriorActDefinition",
    "jacopy.central.calculus.interior_rules.InteriorEvalDefinition",
    "jacopy.central.calculus.interior_rules.InteriorVectorLinearityDefinition",
    "jacopy.central.calculus.partial_eval_rules.AlternatingPartialEvalAsInteriorDefinition",
    "jacopy.central.calculus.partial_eval_rules.MusicalAsPartialEvalDefinition",
    "jacopy.central.calculus.partial_eval_rules.PartialEvalCollapseDefinition",
    "jacopy.central.calculus.partial_eval_rules.PartialEvalLinearityDefinition",
    "jacopy.central.calculus.slot_rules.FormProductToWedgeDefinition",
    "jacopy.central.calculus.slot_rules.PairingArgSplitDefinition",
    "jacopy.central.calculus.slot_rules.TrivialZeroSumDefinition",
    "jacopy.central.calculus.slot_rules.WedgeSumScalarDefinition",
    "jacopy.central.calculus.slot_rules.WedgeZeroNegDefinition",
    "jacopy.central.calculus.symmetrize_rules.SymAltEvalDefinition",
    "jacopy.central.calculus.tensor_calculus.TensorCovariantEvalDefinition",
    "jacopy.central.calculus.tensor_calculus.TensorLieEvalDefinition",
    "jacopy.central.objects.endomorphism.EndoInverseDefinition",
    "jacopy.central.objects.endomorphism.EndoLinearityDefinition",
    "jacopy.central.objects.multivector_interior.MultivectorInteriorDecomposableDefinition",
    "jacopy.central.objects.multivector_interior.MultivectorInteriorDecomposableFormDefinition",
    "jacopy.central.objects.multivector_interior.MultivectorInteriorLinearityDefinition",
    "jacopy.central.objects.multivector_interior.MultivectorWedgeEvalDefinition",
    "jacopy.central.tangent.anholonomy.FrameBracketCoefficientDefinition",
    "jacopy.central.tangent.anholonomy.HolonomicFrameDefinition",
    "jacopy.central.tangent.cartan_rules.DSquaredZeroDefinition",
    "jacopy.central.tangent.cartan_rules.DWedgeLeibnizDefinition",
    "jacopy.central.tangent.cartan_rules.LieIotaCommutatorDefinition",
    "jacopy.central.tangent.cartan_rules.MagicFormulaDefinition",
    "jacopy.central.tangent.definitions.CovariantScalarActionDefinition",
    "jacopy.central.tangent.definitions.FrameDualityDefinition",
    "jacopy.central.tangent.lie_bracket.BracketOrientationDefinition",
    "jacopy.central.tangent.lie_bracket.LieBracketActionDefinition",
    "jacopy.central.tangent.lie_bracket.LieBracketLeibnizDefinition",
    "jacopy.central.tangent.lie_bracket.LieBracketZeroDefinition",
    "jacopy.central.tangent.lie_bracket.ScalarActAsMultiplicationDefinition",
    "jacopy.central.tangent.schouten.LieOnMultivectorDefinition",
    "jacopy.central.tangent.schouten.SNExpansionDefinition",
    "jacopy.central.tangent.schouten.SNOrientationDefinition",
    "jacopy.packages.drinfeld.roytenberg.PsiTwistedFIDeclaration",
    "jacopy.packages.drinfeld.roytenberg.SharpSlotWedgeNormalizeDefinition",
    "jacopy.packages.drinfeld.roytenberg.TwistedFIDeclaration",
    "jacopy.packages.drinfeld.tilde_calculus.FISharpPairingSwapDefinition",
    "jacopy.packages.drinfeld.tilde_calculus.InteriorAnticommuteDefinition",
    "jacopy.packages.drinfeld.tilde_calculus.NambuMorphismDeclaration",
    "jacopy.packages.drinfeld.tilde_calculus.NambuSharpPairingEvalDefinition",
    "jacopy.packages.generalized.bourbaki_exact.BLieREChiDirectionVanishes",
    "jacopy.packages.generalized.bourbaki_exact.DopViaChiDefinition",
    "jacopy.packages.generalized.bourbaki_exact.Iota99Definition",
    "jacopy.packages.generalized.bourbaki_exact.IsotropyDeclaration",
    "jacopy.packages.generalized.bourbaki_exact.LieZDefinitionRule",
    "jacopy.packages.generalized.bourbaki_exact.SplitAnchorDefinition",
    "jacopy.packages.generalized.bourbaki_exact.SymPartChiSwapDeclaration",
    "jacopy.packages.generalized.bourbaki_precalculus.Axiom914Declaration",
    "jacopy.packages.generalized.bourbaki_precalculus.BDFirstOrderDefinition",
    "jacopy.packages.generalized.bourbaki_precalculus.BIotaBilinearityDefinition",
    "jacopy.packages.generalized.bourbaki_precalculus.BLieRAdditivityDefinition",
    "jacopy.packages.generalized.bourbaki_precalculus.BLieZAdditivityDefinition",
    "jacopy.packages.generalized.bourbaki_precalculus.BLieZLawsDefinition",
    "jacopy.packages.generalized.bourbaki_precalculus.BSymbolBilinearityDefinition",
    "jacopy.packages.generalized.bourbaki_precalculus._BilinearSlots",
    "jacopy.packages.generalized.bourbaki_severa.LSymbolViaChiDefinition",
    "jacopy.packages.generalized.bourbaki_severa.LeftLeibnizTheoremRule",
    "jacopy.packages.generalized.bourbaki_severa.PhiIsotropyDeclaration",
    "jacopy.packages.generalized.bourbaki_severa.RightLeibnizTheoremRule",
    "jacopy.packages.generalized.bourbaki_severa.SplitLinearityDefinition",
    "jacopy.packages.generalized.bourbaki_severa.SymPartCollectDeclaration",
    "jacopy.packages.generalized.bourbaki_structure.BDopFirstOrderDefinition",
    "jacopy.packages.generalized.bourbaki_structure.BLieREDerivationDefinition",
    "jacopy.packages.generalized.bourbaki_structure.BMetricBilinearityDefinition",
    "jacopy.packages.generalized.bourbaki_structure.BMetricSymmetryDefinition",
    "jacopy.packages.generalized.bourbaki_structure.BSymbolLLinearityDefinition",
    "jacopy.packages.generalized.bourbaki_structure.BourbakiInvarianceDeclaration",
    "jacopy.packages.generalized.courant_axioms.C3IdentityDeclaration",
    "jacopy.packages.generalized.courant_axioms.CourantInvarianceDeclaration",
    "jacopy.packages.generalized.courant_axioms.DDZeroDefinition",
    "jacopy.packages.generalized.courant_axioms.DLeibnizDefinition",
    "jacopy.packages.generalized.courant_axioms.DNumericHomogeneityDeclaration",
    "jacopy.packages.generalized.courant_axioms.DPairingUnfoldDefinition",
    "jacopy.packages.generalized.courant_axioms.SkewSwapCompositeDefinition",
    "jacopy.packages.generalized.dialect_bridge.PoissonSharpSlotAlternatingNormalizeDefinition",
    "jacopy.packages.generalized.exact_locality_projector.ProjectorAbsorbsExactFormsDefinition",
    "jacopy.packages.generalized.general_twist.PsiInverseDefinition",
    "jacopy.packages.generalized.general_twist.PsiLinearityDefinition",
    "jacopy.packages.generalized.poisson_generalized.SharpPairingExactFoldDefinition",
    "jacopy.packages.generalized.poisson_generalized.SharpPairingSideDefinition",
    "jacopy.packages.generalized.poisson_generalized.ThetaUnfoldDefinition",
    "jacopy.packages.generalized.r_twisted.RFluxClosureDeclaration",
    "jacopy.packages.generalized.r_twisted.SharpSlotAlternatingNormalizeDefinition",
    "jacopy.packages.generalized.r_twisted.ThetaEvalOfContractionInteriorDefinition",
    "jacopy.packages.generalized.r_twisted.TildeContractionAsEvalDefinition",
    "jacopy.packages.generalized.r_twisted.TildeInteriorAnticommuteDefinition",
    "jacopy.packages.generalized.r_twisted.TildeInteriorFormLinearityDefinition",
    "jacopy.packages.metric_affine.admissible.AdmissibilityDeclaration",
    "jacopy.packages.metric_affine.admissible.CourantLocalityDefinition",
    "jacopy.packages.metric_affine.admissible.MetricCompatibilityCollection",
    "jacopy.packages.metric_affine.admissible.ModifiedTorsionFreeDeclaration",
    "jacopy.packages.metric_affine.component_workflow.ConcreteDeltaDefinition",
    "jacopy.packages.metric_affine.component_workflow.IndexedSumUnrollDefinition",
    "jacopy.packages.metric_affine.component_workflow.SubstituteComponentsDefinition",
    "jacopy.packages.metric_affine.decomposition.BracketFrameDecompositionDefinition",
    "jacopy.packages.metric_affine.decomposition.ConnectionFrameDecompositionDefinition",
    "jacopy.packages.metric_affine.decomposition.IndexedSumOperatorPushDefinition",
    "jacopy.packages.metric_affine.decomposition.MetricIndexedSumPushDefinition",
    "jacopy.packages.metric_affine.derived.DerivedAnchorBridgeDefinition",
    "jacopy.packages.metric_affine.derived.DerivedBracketBridgeDefinition",
    "jacopy.packages.metric_affine.e_connection.EConnectionScalarActionDefinition",
    "jacopy.packages.metric_affine.e_connection.ECurvatureExpansionDefinition",
    "jacopy.packages.metric_affine.e_connection.ETorsionExpansionDefinition",
    "jacopy.packages.metric_affine.e_koszul.AdmissibilityMetricPairCollection",
    "jacopy.packages.metric_affine.e_koszul.EKoszulDeclaration",
    "jacopy.packages.metric_affine.e_koszul.NullLocalityDefinition",
    "jacopy.packages.metric_affine.frame_components.ConnectionFormEvaluationDefinition",
    "jacopy.packages.metric_affine.frame_components.FrameConnectionCoefficientDefinition",
    "jacopy.packages.metric_affine.frame_components.FramePairingScalarDefinition",
    "jacopy.packages.metric_affine.frame_components.FramePairingSplitDefinition",
    "jacopy.packages.metric_affine.metric.MetricCompatibilityDefinition",
    "jacopy.packages.metric_affine.metric.MetricInverseContractionDefinition",
    "jacopy.packages.metric_affine.metric.MetricValueBilinearityDefinition",
    "jacopy.packages.metric_affine.metric.MetricValueSymmetryDefinition",
    "jacopy.packages.metric_affine.metric.NonMetricityExpansionDefinition",
    "jacopy.packages.metric_affine.metric.TorsionFreeDefinition",
    "jacopy.packages.metric_affine.modified.CoframeRecombinationDefinition",
    "jacopy.packages.metric_affine.nonmetricity_forms.NonMetricityFormEvaluationDefinition",
    "jacopy.packages.metric_affine.rules.ConnectionArgumentLeibnizDefinition",
    "jacopy.packages.metric_affine.rules.ConnectionDirectionLinearityDefinition",
    "jacopy.packages.metric_affine.torsion_curvature.CurvatureExpansionDefinition",
    "jacopy.packages.metric_affine.torsion_curvature.TorsionExpansionDefinition",
    "jacopy.packages.poisson.core.HamiltonianActionDefinition",
    "jacopy.packages.poisson.core.PVectorEvalLinearityDefinition",
    "jacopy.packages.poisson.core.PoissonBracketDefinition",
    "jacopy.packages.poisson.core.PoissonSNDeclaration",
    "jacopy.packages.poisson.core.SharpActionDefinition",
    "jacopy.packages.poisson.core.SharpEvaluationDefinition",
    "jacopy.packages.poisson.koszul_forms.KoszulBracketDefinition",
    "jacopy.packages.poisson.koszul_forms.SharpVFLinearityDefinition",
    "jacopy.packages.poisson.koszul_jacobi._InstanceOf",
    "jacopy.packages.poisson.nambu.NambuFIDeclaration",
    "jacopy.packages.poisson.nambu.NambuSharpActionDefinition",
    "jacopy.packages.poisson.nambu.NambuSharpLinearityDefinition",
    "jacopy.packages.poisson.nambu.NambuToPoissonSharpDefinition",
    "jacopy.packages.poisson.showcase.SNBivectorExactEvalDefinition",
    "jacopy.packages.poisson.showcase.SNBivectorGeneralEvalDefinition",
    "jacopy.packages.poisson.showcase.SharpPairingLinearityDefinition",
    "jacopy.packages.poisson.symplectic.PoissonOmegaBridgeDeclaration",
    "jacopy.packages.poisson.symplectic.SharpFlatIdentityDeclaration",
    "jacopy.packages.poisson.symplectic.SymplecticClosedDeclaration",
    "jacopy.packages.poisson.symplectic.SymplecticHamiltonianDefinition",
    "jacopy.packages.poisson.tilde.LieDCommutationDefinition",
    "jacopy.packages.poisson.tilde.TildeAnholonomyDefinition",
    "jacopy.packages.poisson.tilde.TildeInteriorActDefinition",
    "jacopy.packages.poisson.tilde.TildeInteriorEvalDefinition",
    "jacopy.proof.declarations.DeclaredRule",
    "jacopy.proof.expansion.ActOverSumOpDefinition",
    "jacopy.proof.expansion.ExplicitAssumption",
    "jacopy.proof.expansion.ScalarConstantContract",
    "jacopy.proof.theorems.TheoremDefinition",
    "jacopy.research.engine_assembly.WedgeGradedOrderDefinition",
    "jacopy.research.engine_assembly.WedgeScalarFactorDefinition",
    "jacopy.research.engine_assembly.ZeroProductDefinition",
})


def _library_rule_classes():
    import jacopy
    from jacopy.core.trust import is_library_class

    for m in pkgutil.walk_packages(jacopy.__path__, "jacopy."):
        importlib.import_module(m.name)

    def subs(c):
        for s in c.__subclasses__():
            yield s
            yield from subs(s)

    return {c for c in subs(Definition) if is_library_class(c)}


def test_ratchet_undeclared_library_rules_are_listed_and_only_shrink():
    undeclared = {f"{c.__module__}.{c.__qualname__}" for c in _library_rule_classes() if not c.REQUIRES_DECLARED}
    new = sorted(undeclared - UNDECLARED_RULES)
    assert not new, f"new library rules without a requirements declaration (declare them): {new}"
    gone = sorted(UNDECLARED_RULES - undeclared)
    assert not gone, f"listed rules now declare requirements (or are gone): delete them from the list: {gone}"


def test_requires_declared_flag():
    class Silent(Definition):
        def matches(self, e):
            return False

        def rewrite(self, e):
            return e

    class Loud(Silent):
        def requirements(self, e):
            return ()

    class Heir(Loud):
        pass

    assert Definition.REQUIRES_DECLARED is False
    assert Silent.REQUIRES_DECLARED is False and Loud.REQUIRES_DECLARED is True and Heir.REQUIRES_DECLARED is True
    assert Silent().requirements(Integer(1)) is None and Loud().requirements(Integer(1)) == ()


# ------------------------------------------------------------------ #
# the engine hook                                                    #
# ------------------------------------------------------------------ #


class _Inverse(Definition):
    """A test rule: ``f^(-1) -> inv(f)`` (a marker), declaring that the power is defined."""

    name = "test inverse"
    anchor = Power

    def __init__(self, declare: bool):
        self._declare = declare

    def matches(self, e):
        return type(e) is Power and e.exponent_value() == -1

    def rewrite(self, e):
        return Act(Derivation("inv", degree=0), e.base)

    def requirements(self, e):
        return [PowerDefined(e)] if self._declare else None


def _env():
    from jacopy.central.objects import functions

    reg = PropertyRegistry()
    f, g = functions("f g", registry=reg)
    return reg, f, g


def _fire(engine, expr, reg):
    from jacopy.proof.registry_facts import registry_context

    with registry_context(reg):
        return engine._firings(expr)


def test_a_declared_rule_does_not_fire_on_an_undefined_power():
    reg, f, g = _env()
    zero = Sum(f, Neg(f))
    for e in (Power(Integer(0), Integer(-1)), Power(Product(Integer(0), g), Integer(-1))):
        assert _fire(ExpansionEngine([_Inverse(True)]), e, reg) == []
        assert len(_fire(ExpansionEngine([_Inverse(False)]), e, reg)) == 1  # the undeclared path: as before
    # STRUCTURAL in the engine: f - f is no structural zero, the condition is recorded (the gate refuses the goal)
    fired = _fire(ExpansionEngine([_Inverse(True)]), Power(zero, Integer(-1)), reg)
    assert len(fired) == 1


def test_a_declared_rule_does_not_fire_on_an_unrecognized_power():
    reg, f, g = _env()

    class MyPower(Power):
        pass

    assert _fire(ExpansionEngine([_Inverse(True)]), MyPower(f, Integer(-1)), reg) == []
    # (the undeclared path does not fire on a caller's node either: the library-node gate of _firings)
    assert _fire(ExpansionEngine([_Inverse(True)]), Power(Symbol("T"), Integer(-1)), reg) == []  # unknown kind
    assert len(_fire(ExpansionEngine([_Inverse(False)]), Power(Symbol("T"), Integer(-1)), reg)) == 1


def test_a_conditional_requirement_is_the_firings_own_hypothesis():
    from jacopy.proof.registry_facts import user_facts_of

    reg, f, g = _env()
    fired = _fire(ExpansionEngine([_Inverse(True)]), Power(f, Integer(-1)), reg)
    assert len(fired) == 1
    rule, after, facts, label = fired[0]
    texts = [str(x) for x in facts]
    assert any("f is nonzero (invertible)" in t for t in texts), texts
    # the undeclared path records nothing
    _, _, facts0, _ = _fire(ExpansionEngine([_Inverse(False)]), Power(f, Integer(-1)), reg)[0]
    assert not any("nonzero" in str(x) for x in facts0)


def test_the_condition_reaches_the_proofs_requires():
    from jacopy.proof import prove

    reg, f, g = _env()
    inv = Act(Derivation("inv", degree=0), f)
    res = prove(Power(f, Integer(-1)), inv, engine=ExpansionEngine([_Inverse(True)]), registry=reg)
    assert res.status == "CLOSED", (res.status, res.reason)
    assert any("f is nonzero (invertible)" in a.name for a in res.requires), [a.name for a in res.requires]


def test_a_rule_with_requires():
    from jacopy.algorithms.rewrite import Rule
    from jacopy.core.wildcards import Wildcard
    from jacopy.proof.registry_facts import registry_context

    reg, f, g = _env()
    B = Wildcard("B")
    rule = Rule(Power(B, Integer(-1)), Act(Derivation("inv", degree=0), B), name="inv",
                requires=lambda b, registry: [PowerDefined(Power(b["B"], Integer(-1)))])
    plain = Rule(Power(B, Integer(-1)), Act(Derivation("inv", degree=0), B), name="inv")
    with registry_context(reg):
        assert rule.try_at(Power(Integer(0), Integer(-1)), reg) is None
        assert plain.try_at(Power(Integer(0), Integer(-1)), reg) is not None
        assert rule.try_at(Power(f, Integer(-1)), reg) is not None


def test_a_callers_requirement_class_is_refused_loudly():
    from jacopy.errors import JacoPyTypeError

    class Mine(Requirement):
        pass

    reg, f, g = _env()
    v = judge(Mine(), reg)
    assert v.status is Status.UNRECOGNIZED and v.code == "unknown_requirement"
    with pytest.raises(JacoPyTypeError, match="no judge"):
        admit([Mine()], reg, site="test")

    class Caller(_Inverse):
        def requirements(self, e):
            return [Mine()]

    # in the engine the error is THE engine boundary's: reported, the rule does not fire
    assert _fire(ExpansionEngine([Caller(True)]), Power(f, Integer(-1)), reg) == []


def test_judges_of_the_closed_set():
    reg, f, g = _env()
    assert judge(PowerDefined(Power(f, Rational(1, 2))), reg, mode=FULL).code == "nonnegative"
    assert judge(Nonzero(f), reg).status is Status.CONDITIONAL
    assert judge(Nonzero(Integer(0)), reg).status is Status.UNDEFINED
    assert judge(Commutes(f, g), reg).status is Status.DEFINED
    from jacopy.core.properties import NonCommuting

    reg2 = PropertyRegistry()
    h = Symbol("h")
    from jacopy.core.properties import Graded

    reg2.declare(h, Graded(0))
    reg2.declare(h, NonCommuting())
    (k,) = __import__("jacopy.central.objects", fromlist=["functions"]).functions("k", registry=reg2)
    assert judge(Commutes(h, k), reg2).code == "order_forbidden"
    assert judge(Commutes(k, h), reg2).code == "order_forbidden"


def test_admit_records_only_when_every_requirement_is_admitted():
    from jacopy.core.registry import track_reads
    from jacopy.core.trust import UserDeclaration
    from jacopy.proof.registry_facts import facts_from_log

    def assumptions(log):
        return [str(x) for x in facts_from_log(log) if isinstance(x, UserDeclaration)]

    reg, f, g = _env()
    with track_reads() as log:
        assert admit([PowerDefined(Power(f, Integer(-1))), PowerDefined(Power(Integer(0), Integer(-1)))], reg,
                     mode=STRUCTURAL, site="t") is False
    assert not assumptions(log)  # a refused admission records no assumption
    with track_reads() as log:
        assert admit([PowerDefined(Power(f, Integer(-1))), PowerDefined(Power(f, Rational(1, 2)))], reg,
                     mode=STRUCTURAL, site="t") is True
    texts = assumptions(log)
    assert any("nonzero" in t for t in texts) and any("≥ 0" in t for t in texts), texts
