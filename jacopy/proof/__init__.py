"""Proof layer: step-by-step proof chains with pluggable strategies."""

from jacopy.proof.chain import ProofChain
from jacopy.proof.diagnostics import (
    DiagnosticHint,
    DiagnosticReport,
    DiagnosticRule,
    diagnose,
    register_rule,
)
# Register built-in rules by importing for side effects.
from jacopy.proof import diagnostic_rules  # noqa: F401
from jacopy.proof.result import (
    Assumption,
    Budget,
    Goal,
    ProofResult,
    Provenance,
    certify,
    check_goal,
    goal_gate,
    prove,
)
from jacopy.proof.normalize import (
    NormalForm,
    NormalizationBudgetExceeded,
    StopReason,
    normalize,
    require_normal_form,
)
from jacopy.proof.validity import GenericFunctions
from jacopy.proof.ownership import (
    AmbiguousOwnerError,
    OwnerScope,
    chain_owners,
    check_owners,
    owner_name,
    owner_of,
)
from jacopy.proof.expansion import (
    MODES,
    ActOverSumOpDefinition,
    Definition,
    ExpansionEngine,
    ExplicitAssumption,
    default_engine,
)
from jacopy.proof.recognizers import (
    AntisymmetryMatch,
    AntisymmetryRecognizer,
    CommutatorMatch,
    CommutatorRecognizer,
    LeibnizMatch,
    LeibnizRecognizer,
)
from jacopy.proof.step import ProofStep
from jacopy.proof.strategies import (
    AgreementOnGenerators,
    DerivedBracketStrategy,
    ExpandAndSimplify,
    PortfolioStrategy,
    ProofFailure,
    Strategy,
    UnrollToFoundations,
)
from jacopy.proof.search import SCORERS, SearchStrategy
from jacopy.proof.theorems import (
    GENERALITY_TAGS,
    Theorem,
    TheoremBook,
    TheoremDefinition,
    cite,
    theorem_book,
)
from jacopy.proof.verifier import (
    prove_equivalence,
    prove_jacobi,
    prove_operator_equation,
    show_equal,
    unroll_property,
)

__all__ = [
    "NormalForm",
    "NormalizationBudgetExceeded",
    "StopReason",
    "GenericFunctions",
    "normalize",
    "require_normal_form",
    "Assumption",
    "Budget",
    "Goal",
    "ProofResult",
    "Provenance",
    "certify",
    "check_goal",
    "goal_gate",
    "prove",
    "SCORERS",
    "SearchStrategy",
    "PortfolioStrategy",
    "AmbiguousOwnerError",
    "OwnerScope",
    "chain_owners",
    "check_owners",
    "owner_name",
    "owner_of",
    # core data types
    "ProofStep",
    "ProofChain",
    # diagnostics
    "DiagnosticHint",
    "DiagnosticReport",
    "DiagnosticRule",
    "diagnose",
    "register_rule",
    # expansion
    "Definition",
    "ExplicitAssumption",
    "ExpansionEngine",
    "MODES",
    "default_engine",
    "ActOverSumOpDefinition",
    # strategies
    "Strategy",
    "ExpandAndSimplify",
    "AgreementOnGenerators",
    "UnrollToFoundations",
    "DerivedBracketStrategy",
    "ProofFailure",
    # recognizers
    "CommutatorRecognizer",
    "CommutatorMatch",
    "LeibnizRecognizer",
    "LeibnizMatch",
    "AntisymmetryRecognizer",
    "AntisymmetryMatch",
    # public API
    "show_equal",
    "prove_equivalence",
    "prove_jacobi",
    "prove_operator_equation",
    "unroll_property",
]
