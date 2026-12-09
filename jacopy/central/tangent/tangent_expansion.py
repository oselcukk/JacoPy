"""
The tangent-case expansion engine.

Assembles all **definitional** rules of the TM case landed so far
(definition policy §2): Act operator-linearity (core),
the Lie-bracket action, scalar action as multiplication,
the connection's action on functions and the frame duality.
Derived rules (proved theorems) are added behind
explicit citation.

Module path: formerly ``jacopy.central.tangent.engine`` (renamed so that no two modules share
a basename); the old path is a
compatibility alias that IS this module.
"""

from __future__ import annotations

from typing import Optional

from jacopy.core.registry import PropertyRegistry
from jacopy.proof.expansion import ActOverSumOpDefinition, ExpansionEngine
from jacopy.central.calculus import (
    IntrinsicDDefinition,
    IntrinsicLDefinition,
    InteriorActDefinition,
    HeadSumDefinition,
    HeadScalarDefinition,
    InteriorEvalDefinition,
    PairingVectorScalarDefinition,
    SlotNegDefinition,
    SlotZeroDefinition,
    ValuedHeadEvaluationDefinition,
    FormTensorValueDefinition,
)
from jacopy.central.calculus.indexed_rules import WedgeEvalDefinition, index_object_rules
from jacopy.central.calculus.symmetrize_rules import SymAltEvalDefinition
from jacopy.central.calculus.partial_eval_rules import (
    AlternatingPartialEvalAsInteriorDefinition,
    MusicalAsPartialEvalDefinition,
    PartialEvalCollapseDefinition,
    PartialEvalLinearityDefinition,
)
from jacopy.central.tangent.lie_bracket import (
    LieBracketActionDefinition,
    LieBracketZeroDefinition,
    ScalarActAsMultiplicationDefinition,
)
from jacopy.central.tangent.definitions import (
    CovariantScalarActionDefinition,
    FrameDualityDefinition,
)


def _TensorLieEval(registry):
    from jacopy.central.calculus.tensor_calculus import (
        TensorLieEvalDefinition,
    )

    return TensorLieEvalDefinition(registry)


def tangent_engine(
    *,
    registry: Optional[PropertyRegistry] = None,
    mode: str = "efficient",
    holonomic_frames=(),
    d_squared: bool = True,
) -> ExpansionEngine:
    """Build the TM-case engine with the definitional rules only.

    ``holonomic_frames``: frames declared holonomic (coordinate
    frames); their brackets rewrite to zero. ``d_squared=False``: without
    :class:`~jacopy.central.tangent.cartan_rules.DSquaredZeroTypedDefinition`
    (the engine of the provers of ``d² = 0`` that rule cites: its provenance
    is proven without it).
    """
    # Late imports: exterior.py / anholonomy.py proof helpers
    # late-import this module.
    from jacopy.central.tangent.exterior import CARTAN_TM
    from jacopy.central.tangent.anholonomy import (
        FrameBracketCoefficientDefinition,
        HolonomicFrameDefinition,
    )
    from jacopy.central.tangent.lie_bracket import BracketOrientationDefinition
    from jacopy.central.tangent.cartan_rules import ClosedFormDefinition, DSquaredZeroTypedDefinition
    from jacopy.central.tangent.schouten import (
        LieOnMultivectorDefinition,
        SNExpansionDefinition,
        SNOrientationDefinition,
    )

    engine = ExpansionEngine(
        [
            # a caller's Closed declaration: d(ω) = 0 (one rule, registered by every root engine)
            ClosedFormDefinition(registry),
            ActOverSumOpDefinition(),
            LieBracketActionDefinition(registry),
            ScalarActAsMultiplicationDefinition(registry),
            CovariantScalarActionDefinition(registry),
            FrameDualityDefinition(),
            # the Kronecker delta and the indexed sum as objects (one list, held by every root engine)
            *index_object_rules(registry),
            IntrinsicDDefinition(CARTAN_TM, registry),
            IntrinsicLDefinition(CARTAN_TM, registry),
            InteriorActDefinition(registry),
            InteriorEvalDefinition(registry),
            HeadSumDefinition(registry),
            HeadScalarDefinition(registry),
            ValuedHeadEvaluationDefinition(registry),
            FormTensorValueDefinition(registry),
            PairingVectorScalarDefinition(registry),
            SlotNegDefinition(registry),
            SlotZeroDefinition(),
            FrameBracketCoefficientDefinition(),
            SymAltEvalDefinition(),
            # the evaluation of a wedge (its definition: the shuffle /
            # determinant convention; K-SAG F25G4 K3d M-3)
            WedgeEvalDefinition(registry),
            # the zero vector field in a bracket slot (a theorem of the
            # commutator definition, before the orientation flips [X, 0])
            LieBracketZeroDefinition(registry),
            # Theorem-backed canonical form (see the class docstring):
            # orientation normalization for Lie-bracket atoms.
            BracketOrientationDefinition(registry),
            SNOrientationDefinition(registry),
            SNExpansionDefinition(registry),
            LieOnMultivectorDefinition(registry),
            # (q,r)-tensor Lie evaluation law.
            _TensorLieEval(registry),
            # partial evaluation
            # of k-linear maps and the musical atoms as its j = 1 case.
            PartialEvalCollapseDefinition(),
            PartialEvalLinearityDefinition(registry),
            AlternatingPartialEvalAsInteriorDefinition(),
            MusicalAsPartialEvalDefinition(),
        ],
        mode=mode,
        registry=registry,
    )
    for fr in holonomic_frames:
        engine.register(HolonomicFrameDefinition(fr))
    # the multivector interior's linearity in its multivector (definitional;
    # along a 0-vector f it is the multiplication ι_f x = f·x, K-SAG F25G4
    # T2a M-1)
    from jacopy.central.objects.multivector_interior import MultivectorInteriorLinearityDefinition

    engine.register(MultivectorInteriorLinearityDefinition(registry))
    if d_squared:
        # d² = 0 on functions (K-SAG F26-O r3 M-3; derived by the prover built without it)
        engine.register(DSquaredZeroTypedDefinition(registry))
    return engine
