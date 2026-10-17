"""
Inference records: what a checked derivation step IS.

A :class:`~jacopy.proof.step.ProofStep` records ``before → after``.
When the step is an INFERENCE (two legs joined, a linear combination,
a non-degeneracy strip, an instantiation …) rather than a rewrite, the
derivation kernel attaches an :class:`InferenceRecord`: the rule's
``name`` (one of the closed set :data:`INFERENCE_NAMES`), its
``params`` (the probe, the solved-for term, the coefficients …) and
its ``premises`` (the steps it concludes from). The independent
checker reads the record and re-runs the rule's checker.

Trust model — the same as minting (:mod:`jacopy.proof.step`):

* only kernel producers create records (construction needs a private
  token) and attach them (:func:`_attach`, private to the kernel);
* the attachment is by object IDENTITY of the exact step
  (``type(step) is ProofStep``), kept in a weak side table — a copied,
  pickled or subclassed step carries NO record, exactly as it carries
  no mint (a copied chain is not trusted evidence);
* patching module internals or importing the private producers on
  purpose is outside the model (the Python limit).

Records are immutable; they do not pickle or copy (a record outside
its step is meaningless and must not be re-attachable).
"""

from __future__ import annotations

import weakref
from typing import Any, Dict, Iterable, Mapping, Optional, Tuple

from jacopy.proof.step import ProofStep, _mint

#: The closed set of inference rule names (default-reject: a producer
#: cannot invent a new kind of inference; the checker has a rule for
#: each of these).
INFERENCE_NAMES = frozenset(
    {
        # equality logic
        "refl",
        "sym",
        "trans",
        "lin",
        "cancel",
        "congruence",
        "conj",
        # recorded computation
        "normalize",
        # use of a declaration / theorem
        "instantiate",
        # algebra
        "solve_for",
        # extensionality family (preconditions: jacopy.proof.kernel.extensionality)
        "nondegeneracy",
        "function_extensionality",
        "agreement_on_generators",
        "generic_pairing_factor_cancel",
    }
)

_TOKEN = object()


class InferenceRecord:
    """One inference (module docstring). Built only by the kernel."""

    __slots__ = ("_name", "_params", "_premises")

    def __init__(self, name: str, params: Tuple[Tuple[str, Any], ...], premises: Tuple[ProofStep, ...], *, _token=None) -> None:
        if _token is not _TOKEN:
            raise TypeError(
                "InferenceRecord is built by the derivation kernel only "
                "(jacopy.proof.kernel); a hand-built record is never evidence"
            )
        object.__setattr__(self, "_name", name)
        object.__setattr__(self, "_params", params)
        object.__setattr__(self, "_premises", premises)

    def __setattr__(self, name, value):
        raise AttributeError("InferenceRecord is immutable")

    def __reduce__(self):
        raise TypeError("an InferenceRecord does not pickle or copy: it is evidence only on its own step")

    def __copy__(self):
        raise TypeError("an InferenceRecord does not copy")

    def __deepcopy__(self, memo):
        raise TypeError("an InferenceRecord does not copy")

    @property
    def name(self) -> str:
        return self._name

    @property
    def params(self) -> Dict[str, Any]:
        """The parameters, as a fresh dict."""
        return dict(self._params)

    @property
    def premises(self) -> Tuple[ProofStep, ...]:
        return self._premises

    def __repr__(self) -> str:
        ps = ", ".join(f"{k}={v!r}" for k, v in self._params)
        return f"InferenceRecord({self._name}{', ' + ps if ps else ''}; {len(self._premises)} premise(s))"


def _make_record(name: str, params: Optional[Mapping[str, Any]] = None, premises: Iterable[ProofStep] = ()) -> InferenceRecord:
    """Kernel-private constructor: validates the name and the premises."""
    if name not in INFERENCE_NAMES:
        raise ValueError(f"unknown inference {name!r}; the kernel knows {sorted(INFERENCE_NAMES)}")
    prem = tuple(premises)
    for p in prem:
        if type(p) is not ProofStep:
            raise TypeError("inference premises are ProofSteps")
    items = tuple(sorted((params or {}).items()))
    for k, _ in items:
        if not isinstance(k, str):
            raise TypeError("inference parameter names are strings")
    return InferenceRecord(name, items, prem, _token=_TOKEN)


#: id(step) -> (weakref to the step, record); identity-checked like
#: the mint table, so a step that died and whose id was reused never
#: inherits a record.
_INFERENCES: Dict[int, Tuple[Any, InferenceRecord]] = {}


def _attach(step: ProofStep, record: InferenceRecord) -> ProofStep:
    """Kernel-private: attach ``record`` to the exact ``step``."""
    if type(step) is not ProofStep:
        raise TypeError("records attach to ProofStep instances only")
    if not isinstance(record, InferenceRecord):
        raise TypeError("expected an InferenceRecord")
    k = id(step)

    def _forget(ref, k=k):
        cur = _INFERENCES.get(k)
        if cur is not None and cur[0] is ref:
            del _INFERENCES[k]

    _INFERENCES[k] = (weakref.ref(step, _forget), record)
    return step


def inference_of(step) -> Optional[InferenceRecord]:
    """The kernel's record on ``step`` (``None`` for a rewrite step, a
    hand-built step, or any copy)."""
    if type(step) is not ProofStep:
        return None
    hit = _INFERENCES.get(id(step))
    if hit is None or hit[0]() is not step:
        return None
    return hit[1]


def is_inference(step) -> bool:
    """Does ``step`` carry a kernel inference record?"""
    return inference_of(step) is not None


def _infer(
    before,
    after,
    name: str,
    *,
    params: Optional[Mapping[str, Any]] = None,
    premises: Iterable[ProofStep] = (),
    rule: Optional[str] = None,
    justification: str = "",
    **step_fields,
) -> ProofStep:
    """Kernel-private producer: a minted step ``before → after`` whose
    children are the premises, carrying the inference record. The
    rule's own checker (``INFERENCE_RULES``) is the caller's to run
    BEFORE producing; this function only records."""
    premises = tuple(premises)
    record = _make_record(name, params, premises)
    step = ProofStep(before, after, rule or name, justification, list(premises), **step_fields)
    _mint(step)
    return _attach(step, record)


__all__ = ["INFERENCE_NAMES", "InferenceRecord", "inference_of", "is_inference"]
