"""Central judgments and the ``requires`` declaration of a rewrite (K-SAG
F25-6 pilot P, lane P1; design ``PILOT-P-TASARIM`` sections 1 and 4).

A rewrite that holds only on a domain — a power law, a merge of scalar
powers, the derivative of a power — DECLARES what it needs as data
(:class:`Requirement` instances: :class:`PowerDefined`, :class:`Positive`,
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

__all__ = ["Mode", "STRUCTURAL", "FULL", "Status", "Verdict", "Requirement", "PowerDefined", "Positive",
           "Commutes", "Movable", "Leads", "Typed", "JUDGES", "judge", "admit", "judgment_stats",
           "reset_judgment_stats"]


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
    """``power`` (a :class:`~jacopy.core.expr.Power`) is defined.

    ``implied_by`` (optional) declares a DOMAIN-PRESERVING rewrite (K-SAG
    F25-6 pilot P1 correction round 4, S-r4): ``power`` is the power the
    rewrite CREATES, and it is defined wherever ``implied_by`` — the power
    the rewrite READS — is defined. Only a power law whose soundness test
    proves "input defined => result defined" declares it (:data:`IMPLIED_DEFINEDNESS_LAWS`);
    a value rule (``0^e -> 0``) never does. Without a record target the
    requirement is admitted exactly when the input's own definedness is
    (:func:`_own_definedness`)."""

    power: Expr
    implied_by: Optional[Expr] = None


#: The rewrites that may declare :attr:`PowerDefined.implied_by` (site -> law),
#: each with its argument; ``tests/test_contract_power_rewrite_sites.py``
#: checks every entry against the pointwise oracle ("input defined =>
#: result defined" on negative, zero and positive bases).
#:
#: * ``(b^m)^n = b^(m·n)``, ``n`` an integer or a rational with an odd
#:   denominator: ``(b^m)^n`` defined gives ``b^m`` defined (so ``b >= 0``
#:   when ``m`` has an even denominator, the only way ``m·n`` has one) and,
#:   when ``m·n < 0``, ``b != 0`` (``m < 0``: from ``b^m``; ``n < 0``: from
#:   ``b^m != 0``). ``b^r·b^s = b^(r+s)`` creates no power whose definedness
#:   it declares (its requirements are the written factors only).
IMPLIED_DEFINEDNESS_LAWS = {
    "canonicalize._canon_power": "(b^m)^n = b^(m*n), n an integer or with an odd denominator",
}


@dataclass(frozen=True)
class Positive(Requirement):
    """``value`` is a positive scalar: the precondition of the VALUE rule
    ``0^e = 0`` (K-SAG F25-6 pilot P1 correction round, S-A: a rewrite that
    needs ``e > 0`` declares ``e > 0``, never "the power is defined").
    ``power`` (optional) is the power the condition is about: the recorded
    condition then reads as the gate's record of the same power (one record)."""

    value: Expr
    power: Optional[Expr] = None


@dataclass(frozen=True)
class Commutes(Requirement):
    """``left`` and ``right`` may be swapped without a sign: THE order
    judgment (:func:`jacopy.central.calculus.scalars.order_judgment`, K-SAG
    F25-6 lane O) admits the swap and its sign exponent is even. ``module=True``
    asks it in the ``C^∞``-module of a linear slot (the judgment's ``module``
    reading: a function commutes with a value of known kind that is no
    operator factor, a tensor included)."""

    left: Expr
    right: Expr
    module: bool = False


@dataclass(frozen=True)
class Movable(Requirement):
    """``factor`` may leave its place at all — be pulled out of a linear slot
    or moved past a factor that permits it: its order declarations
    (anywhere in its tree) do not restrict a move, or it is an ℝ-constant
    (:func:`jacopy.central.calculus.scalars.order_movable`, the one-factor
    half of THE order judgment; K-SAG F25-6 lane O)."""

    factor: Expr


@dataclass(frozen=True)
class Leads(Requirement):
    """``factor``, a LEADING factor of the written expression (nothing
    order-relevant is written before it), is pulled out to the front in
    place: THE order-preserving pull admits it
    (:func:`jacopy.central.calculus.scalars.order_leads`; a function
    declared ``NonCommuting`` leads, one also declared ``AntiCommuting``
    never; K-SAG F26-KO r2 M-3, lead decision A). The rule that declares
    it vouches for the position; the judge decides the factor."""

    factor: Expr


def _judge_power(req: PowerDefined, registry, mode: Mode) -> Verdict:
    from jacopy.proof.kernel.power_domain import power_domain

    return power_domain(req.power, registry, mode=mode)


def _judge_positive(req: Positive, registry, mode: Mode) -> Verdict:
    """``e > 0``: by THE numeral reading (an exact or a signed irrational value decides; a value the
    reading cannot sign is not recognized), by THE zero judgment (a zero is not positive) and by the
    typing (a non-scalar is not positive; an untyped value is not recognized); a true symbol is
    CONDITIONAL with the record ``e > 0``."""
    from jacopy.central.objects.kind import _scalar_kind, kind_of
    from jacopy.proof.kernel.power_domain import base_value, is_zero

    e = req.value
    # the subject's own definedness first (KP K-r2): (f − f)^(−1) is no positive number; in FULL mode its
    # inner powers are judged with THE library normal form (is_defined alone reads structurally)
    from jacopy.proof.kernel.extensionality import is_defined
    from jacopy.proof.kernel.power_domain import expression_conditions

    if not is_defined(e, registry) or any(v.status is Status.UNDEFINED
                                          for _, v in expression_conditions(e, registry, mode=mode)):
        return Verdict(Status.UNDEFINED, "undefined_value")
    r = base_value(e, registry, mode=mode)
    if r.kind == "undefined":
        return Verdict(Status.UNDEFINED, "undefined_value")
    if r.kind == "unevaluated" and r.why == "budget":
        return Verdict(Status.UNRECOGNIZED, "budget")
    if r.kind == "unevaluated":
        if r.why == "foreign node":
            return Verdict(Status.UNRECOGNIZED, "foreign_node")
        if r.sign is None:
            return Verdict(Status.UNRECOGNIZED, "sign_unknown")
        return Verdict(Status.DEFINED, "positive_numeral") if r.sign > 0 else Verdict(Status.UNDEFINED, "not_positive")
    if r.kind == "exact":
        return Verdict(Status.DEFINED, "positive_numeral") if r.value > 0 else Verdict(Status.UNDEFINED, "not_positive")
    k = kind_of(e, registry)
    if k.kind == "mismatch" or (k.known and not _scalar_kind(k)):
        return Verdict(Status.UNDEFINED, "nonscalar")
    if not k.known:
        return Verdict(Status.UNRECOGNIZED, "unknown_kind")
    if is_zero(e, registry, mode):
        return Verdict(Status.UNDEFINED, "not_positive")
    es = e._repr_inner()
    if req.power is not None:
        return Verdict(Status.CONDITIONAL, "positive_symbol",
                       f"{es} > 0: {req.power._repr_inner()}, a power of a zero, is defined only then", req.power)
    return Verdict(Status.CONDITIONAL, "positive_symbol", f"{es} > 0", e)


def _judge_commutes(req: Commutes, registry, mode: Mode) -> Verdict:
    """THE order judgment of the pair (lead decision 3 of F25G5, K-SAG F25-6
    lane O): its verdict when it refuses; when it admits, DEFINED for an even
    sign exponent, UNDEFINED ``order_signed`` for an odd one (the factors
    anticommute) and UNRECOGNIZED ``order_sign_unknown`` for a symbolic one.
    Never CONDITIONAL (in either mode)."""
    from jacopy.central.calculus.scalars import order_judgment
    from jacopy.core.trust import same_value  # noqa: WPS433 - THE expression identity (no caller __eq__)

    a, b = req.left, req.right
    if same_value(a, b):
        return Verdict(Status.DEFINED, "same_factor")
    try:
        verdict, delta = order_judgment(a, b, registry, module=req.module)
    except (ValueError, TypeError, RecursionError):  # an order the judgment cannot read is not recognized
        return Verdict(Status.UNRECOGNIZED, "order_unknown")
    if not verdict.admits:
        return verdict
    parity = delta.parity()
    if parity == 0:
        return verdict
    if parity == 1:
        return Verdict(Status.UNDEFINED, "order_signed")
    return Verdict(Status.UNRECOGNIZED, "order_sign_unknown")


def _judge_movable(req: Movable, registry, mode: Mode) -> Verdict:
    """THE order judgment's one-factor half (:func:`~jacopy.central.calculus.scalars.order_movable`)."""
    from jacopy.central.calculus.scalars import order_movable

    try:
        return order_movable(req.factor, registry)
    except (ValueError, TypeError, RecursionError):
        return Verdict(Status.UNRECOGNIZED, "order_unknown")


def _judge_leads(req: Leads, registry, mode: Mode) -> Verdict:
    """THE order-preserving pull of a leading factor (:func:`~jacopy.central.calculus.scalars.order_leads`)."""
    from jacopy.central.calculus.scalars import order_leads

    try:
        return order_leads(req.factor, registry)
    except (ValueError, TypeError, RecursionError):
        return Verdict(Status.UNRECOGNIZED, "order_unknown")


@dataclass(frozen=True)
class Typed(Requirement):
    """``expr`` is SHOWN to be of a type (K-SAG F26-T T0, step 4; the
    positive-typing question of a rule, ``typed_site``, as a declared
    requirement). ``slot`` (a slot kind of THE slot judgment
    :func:`~jacopy.central.objects.kind.slot_fit`: ``"form"``,
    ``"function"``, ``"tangent"``, ...) asks that ``expr`` fits it, of
    ``degree`` when given; ``degree`` alone asks that ``expr``'s type has
    exactly that degree."""

    expr: Expr
    slot: Optional[str] = None
    degree: object = None


def _judge_typed(req: Typed, registry, mode: Mode) -> Verdict:
    """THE typing verdict (mode independent: ``mode`` is ignored, the Q8 lock —
    the typing is STRUCTURAL and FULL asks it again for the same answer):

    * a node of foreign (caller) content the engine abstracts
      (:func:`~jacopy.proof.expansion._holds_foreign_node`) — ``UNRECOGNIZED``
      ``foreign_node``; an expression too deep to type — ``budget``;
    * a known type error (a mismatch; a slot / degree that does not fit) —
      ``UNDEFINED`` ``ill_typed``;
    * a type not shown (unknown, opaque; a slot fit that cannot be decided;
      a symbolic degree — its equation is the verdict's ``condition``, never a
      CONDITIONAL: typing produces no condition) — ``UNRECOGNIZED``
      ``untyped`` / ``degree_equation``;
    * else ``DEFINED`` ``typed``.

    A library error raised by the typing (a conflicting declaration) propagates
    (Q-I1 (a)): it is a named refusal, never a silent RESIDUAL."""
    from jacopy.central.objects.kind import kind_of, slot_fit  # noqa: WPS433 - the typing sits above the judgment
    from jacopy.core.symbolic_degree import Degree, as_degree  # noqa: WPS433
    from jacopy.proof.expansion import _holds_foreign_node  # noqa: WPS433 - E's foreign-node reading (called)

    if _holds_foreign_node(req.expr):
        return Verdict(Status.UNRECOGNIZED, "foreign_node")
    try:
        k = kind_of(req.expr, registry)
    except RecursionError:
        return Verdict(Status.UNRECOGNIZED, "budget")
    if k.kind == "mismatch":
        return Verdict(Status.UNDEFINED, "ill_typed")
    if not k.known:
        return Verdict(Status.UNRECOGNIZED, "untyped")
    if req.slot is not None:
        fit = slot_fit(k, req.slot, req.degree)
        if fit == "ok":
            return Verdict(Status.DEFINED, "typed")
        return Verdict(Status.UNDEFINED, "ill_typed") if fit == "mismatch" else Verdict(Status.UNRECOGNIZED, "untyped")
    if req.degree is not None:
        if not isinstance(k.degree, Degree):
            return Verdict(Status.UNRECOGNIZED, "untyped")
        gap = k.degree - as_degree(req.degree)
        fixed = gap.as_int()
        if fixed == 0:
            return Verdict(Status.DEFINED, "typed")
        if fixed is not None or gap.parity() == 1:
            return Verdict(Status.UNDEFINED, "ill_typed")
        return Verdict(Status.UNRECOGNIZED, "degree_equation", condition=f"{gap} = 0", subject=req.expr)
    return Verdict(Status.DEFINED, "typed")


JUDGES: Dict[Type[Requirement], Callable[..., Verdict]] = {
    PowerDefined: _judge_power,
    Positive: _judge_positive,
    Commutes: _judge_commutes,
    Movable: _judge_movable,
    Leads: _judge_leads,
    Typed: _judge_typed,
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


def record_target_open() -> bool:
    """Is there a record a CONDITIONAL condition would flow into? ``False``
    inside THE library zero judgment's own normalization
    (:data:`jacopy.proof.result._IN_ZERO_JUDGMENT`: an internal computation
    whose reads are no requirement, run under
    :meth:`~jacopy.core.registry.PropertyRegistry.untracked`; its result feeds
    a verdict, never a record): there the condition would be dropped and the
    result would hold without it. A rewrite called directly through the
    public API (``canonicalize``, ``expand_product_rule``, ``Rule.try_at``)
    outside a proof records into the caller's reads log when one is open; it
    makes no proof claim, so no ``requires`` is lost."""
    from jacopy.proof.result import _IN_ZERO_JUDGMENT  # noqa: WPS433 - result sits beside the judgment

    return not _IN_ZERO_JUDGMENT.get()


def _own_definedness(req: Requirement, within: Optional[Sequence[Expr]]) -> bool:
    """``req`` is the definedness of a power WRITTEN in ``within`` (the expressions the rewrite reads):
    its condition is a condition of the judged object itself — the object is defined only where it
    holds, and the gate and the step definedness record it as that object's own condition. Only a
    :class:`PowerDefined` of a subterm; a :class:`Positive` (``0^e → 0``: ``0^0`` is defined) and the
    definedness of a power the rewrite CREATES are never the object's own (a domain-preserving
    rewrite's created power: :func:`_implied_definedness`)."""
    if within is None or type(req) is not PowerDefined:
        return False
    from jacopy.core.traverse import contains  # noqa: WPS433

    return any(contains(w, req.power) for w in within)


def _implied_definedness(req: Requirement, within: Optional[Sequence[Expr]], registry, site: str) -> bool:
    """The definedness of a power a DOMAIN-PRESERVING rewrite creates (:attr:`PowerDefined.implied_by`;
    correction round 4, S-r4): the created power is defined wherever the written input is, so without a
    record target it is admitted exactly when the input's own definedness is — only at a declared law's
    site (:data:`IMPLIED_DEFINEDNESS_LAWS`), only for an input written in ``within``
    (:func:`_own_definedness`) and only when THE judgment admits the input itself (FULL; an UNDEFINED
    input admits nothing). The gate records the input's condition; the result's follows from it."""
    if type(req) is not PowerDefined or req.implied_by is None or site not in IMPLIED_DEFINEDNESS_LAWS:
        return False
    source = PowerDefined(req.implied_by)
    if not _own_definedness(source, within):
        return False
    v = judge(source, registry, mode=STRUCTURAL)
    if v.status not in (Status.DEFINED, Status.UNDEFINED):
        v = judge(source, registry, mode=FULL)
    return v.admits


def admit(reqs: Sequence[Requirement], registry, *, mode: Mode = STRUCTURAL, site: str = "",
          record: bool = False, within: Optional[Sequence[Expr]] = None) -> bool:
    """May the rewrite at ``site`` fire? ``False`` when any requirement is
    ``UNDEFINED`` or ``UNRECOGNIZED`` (counted); else every ``CONDITIONAL``
    condition is recorded as a caller assumption in the current reads log
    (module docstring) and ``True``.

    A CONDITIONAL verdict is admitted only where its condition flows into the
    result's ``requires`` (K-SAG F25-6 pilot P1 correction round 3, S-r3):

    * in ``FULL`` mode only (correction round 2, S-α: the structural judgment
      cannot test the assumption it would record against THE library's own
      zero / sign reading — ``0^e → 0`` with ``e > 0`` recorded while the
      library knows ``e = 0``; the G4-1 rule). In ``STRUCTURAL`` mode it is a
      refusal (counted as ``conditional_structural``);
    * with a record target: the caller states it with ``record=True`` (its
      rewrite is read inside a step whose reads log becomes the step's
      hypotheses) AND the target is open (:func:`record_target_open`). An
      internal judgment — THE zero judgment's normal form, a typing, any
      computation without a record — admits no condition (counted as
      ``no_record_target``): its result is conservative, never one that holds
      only under a condition it dropped;
    * the one exception without a record target: a :class:`PowerDefined` of a
      power written in ``within`` (the expressions the rewrite reads;
      :func:`_own_definedness`). Its condition is the judged object's own
      (``f·f^(−1) − 1`` is defined only where ``f ≠ 0``, and there it is
      ``0``): the zero judgment reads the object on its domain, and the gate
      records that condition as the object's. A :class:`Positive` and the
      definedness of a power the rewrite creates are refused there, except a
      created power a declared domain-preserving law marks ``implied_by`` its
      written input (:func:`_implied_definedness`; correction round 4, S-r4)."""
    from jacopy.core.trust import note_user_assumption

    check_requirements(reqs, site)  # loud (Q4): an unknown Requirement class is an error, not a silent refusal
    verdicts = [judge(r, registry, mode=STRUCTURAL) for r in reqs]
    if mode is FULL:
        # the mode invariant (module docstring): FULL only REFINES — a structural DEFINED / UNDEFINED is final,
        # only a CONDITIONAL or UNRECOGNIZED verdict needs THE library normal form. Judging structurally first
        # saves the normal form on the common path (a natural power, an odd root, a numeral): the round-2 cost
        # of the FULL normalizers was 6.6% of the fast suite before this short circuit
        verdicts = [v if v.status in (Status.DEFINED, Status.UNDEFINED) else judge(r, registry, mode=FULL)
                    for r, v in zip(reqs, verdicts)]
    target = None  # asked once, only when a CONDITIONAL verdict needs it
    for r, v in zip(reqs, verdicts):
        conditional_structural = v.status is Status.CONDITIONAL and mode is not FULL
        no_target = False
        if v.status is Status.CONDITIONAL and not conditional_structural:
            if target is None:
                target = record and record_target_open()
            no_target = not target and not (_own_definedness(r, within)
                                            or _implied_definedness(r, within, registry, site))
        if not v.admits or conditional_structural or no_target:
            if _STATS_ON:
                why = "conditional_structural" if conditional_structural else "no_record_target" if no_target else v.code
                key = (site, v.status.name, why)
                _STATS[key] = _STATS.get(key, 0) + 1
            return False
    for v in verdicts:
        if v.status is Status.CONDITIONAL and v.condition is not None:
            note_user_assumption(v.subject, v.condition)
    return True
