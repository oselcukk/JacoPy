"""
The derivation kernel (trusted base of checked proofs).

* :mod:`~jacopy.proof.kernel.record` — :class:`InferenceRecord`, the
  kernel-only description of an inference step, attached by identity
  (copies carry none), and the closed set of inference names.
* :mod:`~jacopy.proof.kernel.extensionality` — the one source of the
  preconditions of every "generic object" argument (function
  extensionality, agreement on generators, non-degeneracy): the
  :class:`GenericProbe` certificate and the structural vector-field
  allowlist.

The inference producers and the independent checker build on these
two modules.
"""

from jacopy.proof.kernel.extensionality import (
    GenericProbe,
    ProbeFunction,
    fresh_generic_function,
    fresh_generic_section,
    function_extensionality_conditions,
    generic_pairing_factor_cancel_conditions,
    is_tangent_vector_field,
    nondegeneracy_conditions,
    nondegeneracy_source,
    recheck,
    require_generic_function,
    require_generic_section,
)
from jacopy.proof.kernel.record import INFERENCE_NAMES, InferenceRecord, inference_of, is_inference

__all__ = [
    "GenericProbe",
    "INFERENCE_NAMES",
    "InferenceRecord",
    "ProbeFunction",
    "fresh_generic_function",
    "fresh_generic_section",
    "function_extensionality_conditions",
    "generic_pairing_factor_cancel_conditions",
    "inference_of",
    "is_inference",
    "is_tangent_vector_field",
    "nondegeneracy_conditions",
    "nondegeneracy_source",
    "recheck",
    "require_generic_function",
    "require_generic_section",
]
