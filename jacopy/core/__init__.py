"""Core layer: expression tree, properties, registry."""

from jacopy.core.expr import (
    Expr,
    Atom,
    Symbol,
    Integer,
    Rational,
    Sum,
    Product,
    Power,
    Neg,
    Zero,
    One,
    NegOne,
)
from jacopy.core.symbolic_degree import (
    Degree,
    DegreeLike,
    as_degree,
)
from jacopy.core.properties import (
    Provenance,  # old name of PropertyProvenance (kept, not in __all__)
    PropertyProvenance,
    ProofRef,
    Property,
    Scalar,
    Graded,
    Symmetric,
    Antisymmetric,
    GradedAntisymmetric,
    SlotSymmetries,
    Closed,
    NonDegenerate,
    Poisson,
    NonCommuting,
    AntiCommuting,
    GradedCommutative,
    Vanishes,
    OrderRelation,
    AntiCommute,
    Commute,
)
from jacopy.core.registry import (
    PropertyRegistry,
    default_registry,
    reset_default_registry,
)
from jacopy.core.wildcards import (
    Wildcard,
    SeqWildcard,
    match,
    substitute,
)
from jacopy.core.equality import (
    structural_equal,
    alpha_equal,
    sum_bag_equal,
)
from jacopy.core.multi_eval import (
    MultiEval,
    alternation,
    has_repeated_arg,
    multi_eval,
    validate_arity,
)
from jacopy.core.traverse import (
    contains,
    iter_atoms,
    iter_nodes,
    slots_of,
)
from jacopy.core.indexed_sum import (
    IndexedSum,
    dummy_in,
    indexed_sum,
)
from jacopy.core.binding import free_vars, fresh_var, occurs_free
from jacopy.core.wedge import Wedge

__all__ = [
    "iter_nodes",
    "iter_atoms",
    "contains",
    "slots_of",
    # expr
    "Expr",
    "Atom",
    "Symbol",
    "Integer",
    "Rational",
    "Sum",
    "Product",
    "Power",
    "Neg",
    "Zero",
    "One",
    "NegOne",
    # symbolic_degree
    "Degree",
    "DegreeLike",
    "as_degree",
    # properties
    "PropertyProvenance",
    "ProofRef",
    "Property",
    "Scalar",
    "Graded",
    "Symmetric",
    "Antisymmetric",
    "GradedAntisymmetric",
    "SlotSymmetries",
    "Closed",
    "NonDegenerate",
    "Poisson",
    "NonCommuting",
    "AntiCommuting",
    "GradedCommutative",
    "Vanishes",
    "OrderRelation",
    "AntiCommute",
    "Commute",
    # registry
    "PropertyRegistry",
    "default_registry",
    "reset_default_registry",
    # wildcards
    "Wildcard",
    "SeqWildcard",
    "match",
    "substitute",
    # equality
    "structural_equal",
    "alpha_equal",
    "sum_bag_equal",
    # multilinear evaluation
    "MultiEval",
    "multi_eval",
    "has_repeated_arg",
    "alternation",
    "validate_arity",
    # indexed sum
    "IndexedSum",
    "indexed_sum",
    "dummy_in",
    # binding (the one bound-variable contract)
    "free_vars",
    "fresh_var",
    "occurs_free",
    # wedge product
    "Wedge",
]
