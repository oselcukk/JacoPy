"""
The algebroid expansion engine.

Assembles the definitional rules valid on ANY algebroid: the generic
structural rules (operator linearity, scalar action, slot linearity)
plus the anchored-bundle definitions (anchor ``C^∞``-linearity,
bracket ℝ-bilinearity, coboundary evaluation).

**The E = TM reduction is literal**: for the tangent algebroid the
factory simply returns the tangent engine — the usual calculus IS the
instantiation, not a parallel rule set.

Declared hierarchy rules (right-Leibniz, anchor morphism, …) are
registered per algebroid instance on top of this
base, exactly like holonomic frames on the tangent engine.

Module path: formerly ``jacopy.central.algebroid.engine`` (renamed so that no two modules share
a basename); the old path is a
compatibility alias that IS this module.
"""

from __future__ import annotations
from jacopy.core.trust import is_tangent_bundle

from typing import Optional

from jacopy.core.registry import PropertyRegistry
from jacopy.proof.expansion import ActOverSumOpDefinition, ExpansionEngine
from jacopy.central.calculus import (
    HeadScalarDefinition,
    HeadSumDefinition,
    IntrinsicDDefinition,
    IntrinsicLDefinition,
    PairingVectorScalarDefinition,
    SlotNegDefinition,
    SlotZeroDefinition,
    ValuedHeadEvaluationDefinition,
    FormTensorValueDefinition,
)
from jacopy.central.calculus.interior_rules import (
    InteriorActDefinition,
    InteriorEvalDefinition,
)
from jacopy.central.calculus.indexed_rules import index_object_rules
from jacopy.central.calculus.symmetrize_rules import SymAltEvalDefinition
from jacopy.central.algebroid.context import Algebroid
from jacopy.central.algebroid.declarations import declaration_rules
from jacopy.central.algebroid.operators import (
    DerivatorExpansionDefinition,
    JacobiatorExpansionDefinition,
    MappedSectionLinearityDefinition,
    PredatorExpansionDefinition,
)
from jacopy.central.algebroid.rules import (
    AnchorLinearityDefinition,
    SectionCoefficientOrderDefinition,
    BracketBilinearityDefinition,
    CoboundaryLinearityDefinition,
    CoboundaryPairingDefinition,
    LocalityMultilinearityDefinition,
    MetricBilinearityDefinition,
    MetricSharpEvaluationDefinition,
    MetricSharpLinearityDefinition,
    MetricSymmetryDefinition,
)


def algebroid_engine(
    alg: Algebroid,
    *,
    registry: Optional[PropertyRegistry] = None,
    mode: str = "efficient",
    projectors=(),
) -> ExpansionEngine:
    """Build the engine for the algebroid ``alg``: definitional rules
    plus the rules licensed by its declarations, plus (optionally) the
    defining rules of the given locality projectors —
    the same opt-in pattern as ``tangent_engine``'s holonomic frames."""
    if not isinstance(alg, Algebroid):
        raise TypeError("algebroid_engine expects an Algebroid")
    if is_tangent_bundle(alg.bundle):
        # The E = TM reduction in code: the TM instantiation is the usual
        # machinery, not a parallel one.
        from jacopy.central.tangent.tangent_expansion import tangent_engine

        return tangent_engine(registry=registry, mode=mode)

    # Generic rules shared with the tangent layer. The Lie-bracket
    # action definition is needed because the anchor-morphism rule
    # (and the anchor-morphism theorem) produce [ρ(u), ρ(v)]_Lie nodes whose
    # action on functions must expand.
    from jacopy.central.tangent.lie_bracket import (
        LieBracketActionDefinition,
        ScalarActAsMultiplicationDefinition,
    )
    # the duality of a frame with its own coframe is the definition of the coframe, on any bundle
    from jacopy.central.tangent.definitions import FrameDualityDefinition
    from jacopy.central.algebroid.calculus import algebroid_calculus
    from jacopy.central.tangent.cartan_rules import ClosedFormDefinition

    calc = algebroid_calculus(alg)

    # Declared axioms FIRST: registration order is match precedence,
    # and e.g. the declared J -> 0 must outrank the Jacobiator's
    # definitional expansion.
    from jacopy.central.algebroid.locality import LocalityProjector

    projector_rules = []
    for proj in projectors:
        if not isinstance(proj, LocalityProjector):
            raise TypeError(
                "algebroid_engine projectors must be LocalityProjector "
                f"instances, got {proj!r}"
            )
        projector_rules.extend(proj.rules(registry))

    return ExpansionEngine(
        [
            *alg.engine_rules(registry, phase="identity"),
            *alg.engine_rules(registry, phase="declared"),
            *projector_rules,
            # a caller's Closed declaration: the de Rham d(ω) = 0 (one rule, registered by every root engine)
            ClosedFormDefinition(registry),
            ActOverSumOpDefinition(),
            LieBracketActionDefinition(registry),
            ScalarActAsMultiplicationDefinition(registry),
            IntrinsicDDefinition(calc, registry),
            IntrinsicLDefinition(calc, registry),
            InteriorActDefinition(registry),
            InteriorEvalDefinition(registry),
            SymAltEvalDefinition(),
            HeadSumDefinition(registry),
            HeadScalarDefinition(registry),
            ValuedHeadEvaluationDefinition(registry),
            FormTensorValueDefinition(registry),
            PairingVectorScalarDefinition(registry),
            SlotNegDefinition(registry),
            SlotZeroDefinition(),
            FrameDualityDefinition(),
            # the Kronecker delta and the indexed sum as objects (one list, held by every root engine)
            *index_object_rules(registry),
            AnchorLinearityDefinition(registry),
            SectionCoefficientOrderDefinition(registry),
            BracketBilinearityDefinition(registry),
            *alg.engine_rules(registry, phase="coboundary"),
            LocalityMultilinearityDefinition(registry),
            MetricBilinearityDefinition(registry),
            MetricSymmetryDefinition(registry),
            MetricSharpEvaluationDefinition(registry),
            MetricSharpLinearityDefinition(registry),
            MappedSectionLinearityDefinition(registry),
            *alg.engine_rules(registry, phase="expansion"),
        ],
        mode=mode,
        registry=registry,
    )
