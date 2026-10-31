"""Central judgments and the ``requires`` declaration of a rewrite (K-SAG
F25-6 pilot P, lane P1; design ``PILOT-P-TASARIM`` sections 1 and 4).

A rewrite that holds only on a domain — a power law, a merge of scalar
powers, the derivative of a power — DECLARES what it needs as data
(:class:`Requirement` instances: :class:`PowerDefined`, :class:`Nonzero`,
:class:`Commutes`) and asks ONE place, :func:`admit`, whether it may fire.
:func:`admit` hands each requirement to its judge (:data:`JUDGES`) and reads
the :class:`Verdict`:

* ``DEFINED`` — holds unconditionally;
* ``CONDITIONAL`` — holds under a condition the caller's input fixes; the
  condition is recorded where the rewrite is read
  (:func:`jacopy.core.trust.note_user_assumption`, into the reads log on top
  of the stack: the engine rule's own log, a normalizer pass's log — so it
  becomes that step's registry fact and the proof's ``requires``; no second
  recording channel, the trust-fact invariant);
* ``UNDEFINED`` — shown undefined (the inverse of a zero, the even root of a
  negative numeral, a non-scalar base): the rewrite does not fire;
* ``UNRECOGNIZED`` — not recognized (a caller's node, an unknown kind, a
  "maybe zero" with no registry, an unknown :class:`Requirement` class): the
  rewrite does not fire (default reject). Never merged with ``UNDEFINED``:
  the prove gate turns ``UNDEFINED`` into ``INVALID`` and ``UNRECOGNIZED``
  into ``RESIDUAL``; the completeness counter (:func:`judgment_stats`, on
  with ``JACOPY_JUDGMENT_STATS=1``) counts the refusals by ``(site, code)``.

Two modes (:class:`Mode`): ``STRUCTURAL`` (no normal form: the structural
zero reading and THE numeral reading) and ``FULL`` (also THE library's normal
form of a base, :func:`jacopy.proof.result.inverse_base_zero`). FULL only
REFINES STRUCTURAL: a CONDITIONAL / UNRECOGNIZED verdict may become DEFINED or
UNDEFINED; DEFINED and UNDEFINED never swap (the ratchet of
``tests/test_contract_numeral_reading.py``).
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from enum import Enum
from typing import Callable, Dict, Optional, Sequence, Type

from jacopy.core.expr import Expr

__all__ = ["Mode", "STRUCTURAL", "FULL", "Status", "Verdict", "Requirement", "PowerDefined", "Nonzero",
           "Commutes", "JUDGES", "judge", "admit", "judgment_stats", "reset_judgment_stats"]


class Mode(Enum):
    """How deep a judgment looks (module docstring)."""

    STRUCTURAL = "structural"
    FULL = "full"


STRUCTURAL = Mode.STRUCTURAL
FULL = Mode.FULL


class Status(Enum):
    DEFINED = "defined"
    CONDITIONAL = "conditional"
    UNDEFINED = "undefined"
    UNRECOGNIZED = "unrecognized"


@dataclass(frozen=True)
class Verdict:
    """A judge's answer: the status, a reason CODE (spelling-independent: the
    completeness counter and the spelling-invariance test compare it), and
    for ``CONDITIONAL`` the condition's text and subject (recorded as
    ``note_user_assumption(subject, condition)``)."""

    status: Status
    code: str
    condition: Optional[str] = None
    subject: Optional[Expr] = None

    @property
    def admits(self) -> bool:
        return self.status in (Status.DEFINED, Status.CONDITIONAL)


class Requirement:
    """What a rewrite needs (data; a closed set of library classes below).
    A caller's own subclass is UNRECOGNIZED by :func:`judge` and so never
    admitted (lead decision Q4: neither silent acceptance nor silent
    refusal — the refusal is counted and, at declaration time, loud:
    :func:`check_requirements`)."""

    __slots__ = ()


@dataclass(frozen=True)
class PowerDefined(Requirement):
    """``power`` (a :class:`~jacopy.core.expr.Power`) is defined."""

    power: Expr


@dataclass(frozen=True)
class Nonzero(Requirement):
    """``value`` is not a zero."""

    value: Expr


@dataclass(frozen=True)
class Commutes(Requirement):
    """``left`` and ``right`` may be swapped without a sign (an interface for
    lane O's order judgment; the pilot's judge wraps the order reading of
    :func:`jacopy.algorithms.sort_product._swap_behavior`)."""

    left: Expr
    right: Expr


def _judge_power(req: PowerDefined, registry, mode: Mode) -> Verdict:
    from jacopy.proof.kernel.power_domain import power_domain

    return power_domain(req.power, registry, mode=mode)


def _judge_nonzero(req: Nonzero, registry, mode: Mode) -> Verdict:
    from jacopy.proof.kernel.extensionality import may_be_zero, zero_reason

    b = req.value
    why = zero_reason(b, registry)
    if why is None and mode is FULL:
        from jacopy.proof.result import inverse_base_zero

        why = inverse_base_zero(b, registry)
    if why is not None:
        return Verdict(Status.UNDEFINED, "zero")
    if may_be_zero(b, registry):
        return Verdict(Status.UNRECOGNIZED, "maybe_zero_no_registry")
    return Verdict(Status.CONDITIONAL, "nonzero", f"{b._repr_inner()} is nonzero (invertible)", b)


def _judge_commutes(req: Commutes, registry, mode: Mode) -> Verdict:
    from jacopy.algorithms.sort_product import _swap_behavior
    from jacopy.central.calculus.scalars import _declared_noncommuting

    a, b = req.left, req.right
    if a == b:
        return Verdict(Status.DEFINED, "same_factor")
    # THE order reading of today (one function; lane O replaces it by the order judgment):
    # a NonCommuting or AntiCommuting declaration on either side forbids the move (conservative:
    # a lone AntiCommuting factor is not moved either, lead decision 3 of F25G5)
    if _declared_noncommuting(a, registry) or _declared_noncommuting(b, registry):
        return Verdict(Status.UNDEFINED, "order_forbidden")
    try:
        can, delta = _swap_behavior(a, b, registry)
    except Exception:  # noqa: BLE001 - an order the sorter cannot read is not recognized
        return Verdict(Status.UNRECOGNIZED, "order_unknown")
    if can and delta == 0:
        return Verdict(Status.DEFINED, "commutes")
    return Verdict(Status.UNRECOGNIZED, "order_unknown")


JUDGES: Dict[Type[Requirement], Callable[..., Verdict]] = {
    PowerDefined: _judge_power,
    Nonzero: _judge_nonzero,
    Commutes: _judge_commutes,
}


def judge(req: Requirement, registry, *, mode: Mode = STRUCTURAL) -> Verdict:
    """The verdict on ``req`` by its judge (:data:`JUDGES`, by exact class);
    an unknown :class:`Requirement` class is ``UNRECOGNIZED("unknown_requirement")``."""
    j = JUDGES.get(type(req))
    if j is None:
        return Verdict(Status.UNRECOGNIZED, "unknown_requirement")
    return j(req, registry, mode)


def check_requirements(reqs, site: str) -> None:
    """Loud at declaration time (lead decision Q4): every declared
    requirement is an instance of a judged library class, else
    :class:`~jacopy.errors.JacoPyTypeError`."""
    from jacopy.errors import JacoPyTypeError

    for r in reqs:
        if type(r) not in JUDGES:
            raise JacoPyTypeError(
                f"{site}: a requirement of class {type(r).__module__}.{type(r).__qualname__} has no judge "
                f"(the judged classes: {', '.join(c.__name__ for c in JUDGES)})")


_STATS: Dict[tuple, int] = {}
_STATS_ON = bool(os.environ.get("JACOPY_JUDGMENT_STATS"))


def judgment_stats() -> Dict[tuple, int]:
    """``{(site, status, code): count}`` of the requirements :func:`admit`
    refused (on with ``JACOPY_JUDGMENT_STATS=1``; the completeness counter of
    the pilot: UNRECOGNIZED entries are the completeness loss)."""
    return dict(_STATS)


def reset_judgment_stats() -> None:
    _STATS.clear()


def admit(reqs: Sequence[Requirement], registry, *, mode: Mode = STRUCTURAL, site: str = "") -> bool:
    """May the rewrite at ``site`` fire? ``False`` when any requirement is
    ``UNDEFINED`` or ``UNRECOGNIZED`` (counted); else every ``CONDITIONAL``
    condition is recorded as a caller assumption in the current reads log
    (module docstring) and ``True``."""
    from jacopy.core.trust import note_user_assumption

    check_requirements(reqs, site)  # loud (Q4): an unknown Requirement class is an error, not a silent refusal
    verdicts = [judge(r, registry, mode=mode) for r in reqs]
    for v in verdicts:
        if not v.admits:
            if _STATS_ON:
                key = (site, v.status.name, v.code)
                _STATS[key] = _STATS.get(key, 0) + 1
            return False
    for v in verdicts:
        if v.status is Status.CONDITIONAL and v.condition is not None:
            note_user_assumption(v.subject, v.condition)
    return True
