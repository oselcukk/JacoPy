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
  purpose is outside the model (the Python limit): see
  ``docs/explanation/trust-model.md`` — modifying library internals
  voids all guarantees.

Records are immutable; they do not pickle or copy (a record outside
its step is meaningless and must not be re-attachable).
"""

from __future__ import annotations

import weakref
from typing import Any, Dict, Iterable, Mapping, Optional, Tuple

from jacopy.errors import JacoPyAttributeError, JacoPyTypeError, JacoPyValueError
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

    __slots__ = ("_name", "_params", "_premises", "_token")

    def __init__(self, name: str, params: Tuple[Tuple[str, Any], ...], premises: Tuple[ProofStep, ...], *, _token=None) -> None:
        if _token is not _TOKEN:
            raise JacoPyTypeError(
                "InferenceRecord is built by the derivation kernel only "
                "(jacopy.proof.kernel); a hand-built record is never evidence"
            )
        object.__setattr__(self, "_token", _token)
        object.__setattr__(self, "_name", name)
        object.__setattr__(self, "_params", params)
        object.__setattr__(self, "_premises", premises)

    def __setattr__(self, name, value):
        raise JacoPyAttributeError("InferenceRecord is immutable")

    def __reduce__(self):
        raise JacoPyTypeError("an InferenceRecord does not pickle or copy: it is evidence only on its own step")

    def __copy__(self):
        raise JacoPyTypeError("an InferenceRecord does not copy")

    def __deepcopy__(self, memo):
        raise JacoPyTypeError("an InferenceRecord does not copy")

    @property
    def name(self) -> str:
        return self._name

    @property
    def params(self) -> Dict[str, Any]:
        """The parameters (deep-frozen values), as a fresh dict."""
        return dict(self._params)

    @property
    def premises(self) -> Tuple[ProofStep, ...]:
        return self._premises

    def __repr__(self) -> str:
        ps = ", ".join(f"{k}={v!r}" for k, v in self._params)
        return f"InferenceRecord({self._name}{', ' + ps if ps else ''}; {len(self._premises)} premise(s))"


def _freeze(v: Any) -> Any:
    """A deep-immutable copy of a parameter value. Allowed: Exprs (immutable
    by contract), numbers, strings, bytes, ``None``, enums, types, and
    objects of verified LIBRARY classes (immutable records such as
    structures); tuples (a namedtuple keeps its type), lists (→ tuple),
    dicts (→ sorted item tuple), sets (→ frozenset) are frozen element by
    element. Anything else — a caller's object, even a hashable one — is
    refused: it could change after the record was made."""
    import enum
    from fractions import Fraction

    from jacopy.core.expr import Expr
    from jacopy.core.trust import is_library_class

    if v is None or isinstance(v, (Expr, str, bytes, bool, int, float, Fraction, enum.Enum, type)):
        return v
    if isinstance(v, tuple):
        items = tuple(_freeze(x) for x in v)
        return type(v)._make(items) if hasattr(type(v), "_make") else items
    if isinstance(v, list):
        return tuple(_freeze(x) for x in v)
    if isinstance(v, dict):
        return tuple(sorted(((k, _freeze(x)) for k, x in v.items()), key=lambda kv: repr(kv[0])))
    if isinstance(v, (set, frozenset)):
        return frozenset(_freeze(x) for x in v)
    if is_library_class(type(v)):
        return v
    raise JacoPyTypeError(f"inference parameter of type {type(v).__name__} is not known to be immutable")


def _make_record(name: str, params: Optional[Mapping[str, Any]] = None, premises: Iterable[ProofStep] = ()) -> InferenceRecord:
    """Kernel-private constructor: validates the name and the premises,
    deep-freezes the parameters."""
    if name not in INFERENCE_NAMES:
        raise JacoPyValueError(f"unknown inference {name!r}; the kernel knows {sorted(INFERENCE_NAMES)}")
    prem = tuple(premises)
    for p in prem:
        if type(p) is not ProofStep:
            raise JacoPyTypeError("inference premises are ProofSteps")
    items = tuple(sorted(((k, _freeze(v)) for k, v in (params or {}).items()), key=lambda kv: kv[0] if isinstance(kv[0], str) else ""))
    for k, _ in items:
        if not isinstance(k, str):
            raise JacoPyTypeError("inference parameter names are strings")
    return InferenceRecord(name, items, prem, _token=_TOKEN)


def _genuine(record) -> bool:
    try:
        return type(record) is InferenceRecord and object.__getattribute__(record, "_token") is _TOKEN
    except AttributeError:
        return False


#: id(step) -> (weakref to the step, record); identity-checked like
#: the mint table, so a step that died and whose id was reused never
#: inherits a record.
_INFERENCES: Dict[int, Tuple[Any, InferenceRecord]] = {}


def _attach(step: ProofStep, record: InferenceRecord) -> ProofStep:
    """Kernel-private: attach ``record`` to the exact ``step``."""
    if type(step) is not ProofStep:
        raise JacoPyTypeError("records attach to ProofStep instances only")
    if not _genuine(record):
        raise JacoPyTypeError("expected a kernel-built InferenceRecord")
    if tuple(step.children) != record.premises or any(a is not b for a, b in zip(step.children, record.premises)):
        raise JacoPyValueError("an inference step's children must be exactly its premises")
    k = id(step)

    def _forget(ref, k=k):
        cur = _INFERENCES.get(k)
        if cur is not None and cur[0] is ref:
            del _INFERENCES[k]

    _INFERENCES[k] = (weakref.ref(step, _forget), record)
    return step


def inference_of(step) -> Optional[InferenceRecord]:
    """The kernel's record on ``step`` (``None`` for a rewrite step, a
    hand-built step, any copy — and a step whose children were changed
    after the record was made: the record is valid only while the
    step's children are exactly its premises)."""
    if type(step) is not ProofStep:
        return None
    top = _own_record(step)
    if top is None:
        return None
    # a premise that carried a record must still carry a valid one (a
    # changed premise voids every conclusion drawn from it) — checked
    # ITERATIVELY over the whole premise graph (no recursion limit, K-44)
    stack = list(top.premises)
    seen = set()
    while stack:
        prem = stack.pop()
        if id(prem) in seen:
            continue
        seen.add(id(prem))
        if id(prem) not in _INFERENCES:
            continue  # a plain (rewrite) premise
        rec = _own_record(prem)
        if rec is None:
            return None
        stack.extend(rec.premises)
    return top


def _own_record(step):
    """The record attached to ``step`` if it is still attached to this
    very step and its children are exactly its premises."""
    hit = _INFERENCES.get(id(step))
    if hit is None or hit[0]() is not step:
        return None
    rec = hit[1]
    kids = step.children
    if len(kids) != len(rec.premises) or any(a is not b for a, b in zip(kids, rec.premises)):
        return None
    return rec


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
