"""Generic bracket calculus (definition policy §4).

The intrinsic-``d`` and ``L`` machinery parameterized by an
``(anchor, bracket)`` pair, plus the calculus-independent interior
slot-insertion rules. Instantiations: TM = ``(id, Lie)``,
algebroid = ``(ρ_E, [·,·]_E)``, Poisson = ``(π^♯, Koszul)``.
"""

from jacopy.central.calculus.bracket_calculus import (
    ActExpansionDefinition,
    HeadFormProductLiftDefinition,
    OperatorSlotAdditivityDefinition,
    BracketCalculus,
    ExteriorDerivative,
    IntrinsicDDefinition,
    IntrinsicLDefinition,
    HeadScalarDefinition,
    ValuedHeadEvaluationDefinition,
    FormTensorValueDefinition,
    HeadSumDefinition,
    LieDerivative,
    MultiEvalArgLinearityDefinition,
    PairingVectorScalarDefinition,
    SlotNegDefinition,
    SlotZeroDefinition,
)
from jacopy.central.calculus.symmetrize_rules import SymAltEvalDefinition
from jacopy.central.calculus.interior_rules import (
    InteriorActDefinition,
    InteriorEvalDefinition,
    InteriorVectorLinearityDefinition,
)
from jacopy.central.calculus.partial_eval_rules import (
    AlternatingPartialEvalAsInteriorDefinition,
    MusicalAsPartialEvalDefinition,
    PartialEvalCollapseDefinition,
    PartialEvalLinearityDefinition,
)
from jacopy.central.calculus.scalars import is_scalar_function

__all__ = [
    "ActExpansionDefinition",
    "HeadFormProductLiftDefinition",
    "OperatorSlotAdditivityDefinition",
    "BracketCalculus",
    "ExteriorDerivative",
    "IntrinsicDDefinition",
    "IntrinsicLDefinition",
    "LieDerivative",
    "HeadScalarDefinition",
    "ValuedHeadEvaluationDefinition",
    "FormTensorValueDefinition",
    "HeadSumDefinition",
    "MultiEvalArgLinearityDefinition",
    "PairingVectorScalarDefinition",
    "SlotNegDefinition",
    "SlotZeroDefinition",
    "SymAltEvalDefinition",
    "InteriorActDefinition",
    "InteriorEvalDefinition",
    "InteriorVectorLinearityDefinition",
    "AlternatingPartialEvalAsInteriorDefinition",
    "MusicalAsPartialEvalDefinition",
    "PartialEvalCollapseDefinition",
    "PartialEvalLinearityDefinition",
    "is_scalar_function",
]
