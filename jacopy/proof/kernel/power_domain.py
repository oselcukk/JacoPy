"""THE definedness judgment of a power (K-SAG F25-6 pilot P, lane P1; design
``PILOT-P-TASARIM`` section 3; lead decisions F25G5 K2 S-1, K3a S-1, T1 K-4,
K4 K-1, K2 S-2 and Q1 / Q5 of the pilot).

``b^e`` with ``e`` no natural number is an operation of the SCALARS on its
domain. Every place that asked this question on its own before — the prove
gate (``undefined_goal``), the typing (``_kind_of_power``), the structural
definedness (``extensionality._defined``), the canonical form's power laws,
the product rule's power rule — asks :func:`power_domain` and reads one
:class:`~jacopy.proof.judgment.Verdict` (status, code, recorded condition).

The base and the exponent are read by THE numeral reading
(:func:`jacopy.core.numeral.numeral_value`); in ``FULL`` mode a base (or an
exponent) the reading calls symbolic is also read through THE library's
normal form (:func:`jacopy.proof.result.inverse_base_zero` and its memo; the
normal form is read by THE scalar polynomial judge,
:mod:`jacopy.proof.kernel.scalar_polynomial`, so ``f^2 − f·f`` is ``0``), so
``(f − f − 1)^(1/2)`` is the even root of ``−1``: UNDEFINED, and ``0^(0·g)``
is ``0^0 = 1``. A recorded condition never contradicts the judgment's own
normal form (G4-1, the sign case): when the base reads as a number no
CONDITIONAL is produced.

Decision table (``v(e)`` the exponent's value, ``v(b)`` the base's, ``z(b)``
the zero judgment of the base; ``p/q`` reduced):

================================================  ============  ==========================
case                                              status        code
================================================  ============  ==========================
not the library's ``Power`` class                 UNRECOGNIZED  ``foreign_node``
``v(e)`` undefined (``0^(−1)`` as exponent)       UNDEFINED     ``undefined_exponent``
``v(e) = n ≥ 1``                                  DEFINED       ``natural``
``v(e) = 0`` (any spelling, ``0·g`` included)     DEFINED       ``zero_exponent`` — ``b·b`` typed, ``b`` defined
``z(e)`` (``(2^(1/2))^2 − 2``: any reading)       DEFINED       ``zero_exponent`` (round 5, M-r5)
``p`` holds a literal no string can hold          UNRECOGNIZED  ``budget`` (round 5, K-r24)
``v(e) = 0``, ``b·b`` ill-typed                   UNDEFINED     ``no_unit`` (``(X + f)^0``)
``kind_of(b)`` unknown / mismatch                 UNRECOGNIZED  ``unknown_base_kind`` / ``mismatched_base``
``b`` a known non-scalar                          UNDEFINED     ``nonscalar_base``
``v(b)`` undefined                                UNDEFINED     ``undefined_base``
``v(b) < 0``, ``q`` even                          UNDEFINED     ``even_root_of_negative``
``v(b) < 0``, irrational ``e``                    UNDEFINED     ``irrational_power_of_negative``
``v(b) < 0``, symbolic ``e``                      CONDITIONAL   ``integer_exponent`` (``e ∈ ℤ``)
``v(b) ≠ 0`` otherwise (``q`` odd included)       DEFINED       ``numeral_base``
``z(b)``, ``e < 0``                               UNDEFINED     ``inverse_of_zero``
``z(b)``, ``e = p/q > 0``                         DEFINED       ``root_of_zero`` (``0^(1/2) = 0``)
``z(b)``, ``e`` symbolic / irrational             CONDITIONAL   ``power_of_zero`` (``e > 0``)
``b`` may be zero, no registry, ``e < 0``         UNRECOGNIZED  ``maybe_zero_no_registry``
``b`` symbolic, ``e`` a negative integer          CONDITIONAL   ``nonzero`` (``b ≠ 0``)
``b`` symbolic, ``e = p/q > 0``, ``q`` odd        DEFINED       ``odd_root`` (T1 K-4: the real odd root)
``b`` symbolic, ``e = p/q > 0``, ``q`` even       CONDITIONAL   ``nonnegative`` (``b ≥ 0``)
``b`` symbolic, ``e = p/q < 0``, ``q`` odd        CONDITIONAL   ``nonzero`` (``b ≠ 0``)
``b`` symbolic, ``e = p/q < 0``, ``q`` even       CONDITIONAL   ``positive`` (``b > 0``)
``b`` symbolic, ``e`` symbolic / irrational       CONDITIONAL   ``real_power`` (``b > 0``)
================================================  ============  ==========================

A ``FULL`` reading whose normal form ran out of budget appends ``:budget``
to a CONDITIONAL code (the base is then assumed nonzero and the assumption
recorded, as before).

Where a power stands (K-SAG F26 round 10e). :func:`power_domain` judges ONE
object. A power inside an expression is judged where it stands
(:func:`expression_conditions`): under binders of a variable it carries —
``(δ^1_c)^(−1)`` in the body of ``Σ_{c∈R}`` — it is not one object but a
family, one member for every value of ``c`` in ``R``, and the sum is an
object only if every member is: the members of a range that can be
enumerated are judged one by one (``c = 2: δ^1_2 is zero``), a family over
any other range carries one condition on all its members. A name no
enclosing binder binds is a parameter: the power is judged as written, and
its condition is the caller's.

Conditions together (K-SAG F26 round 10g). Each condition of a power that
carries a free name is the caller's, but the conditions of ONE claim are
conditions on one value of the name. :func:`conditions_together` reads the
powers that share free index names at the members of the names' range (the
positions of the frames of declared rank whose objects a name labels): when
at every member one of them is undefined, no value of the names lets the
claim be about an object — ``(γ^1_n1)^(−1)`` and ``(γ^1_n2)^(−1)`` on a
frame of rank 2.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction
from typing import Optional, Tuple

from jacopy.core.expr import Expr, Power, Product
from jacopy.core.interrupt import caller_interrupt
from jacopy.core.numeral import Reading, numeral_value, writable, written
from jacopy.errors import JacoPyError
from jacopy.proof.judgment import FULL, Mode, Status, Verdict

__all__ = ["power_domain", "Condition", "base_value", "is_zero", "expression_conditions", "non_natural_powers", "plain_base",
           "negative_exponent", "INSTANCE_BUDGET", "PointVerdict", "family_of", "family_power", "member_text",
           "power_conditions", "scoped_powers", "Together", "conditions_together"]


def plain_base(b) -> bool:
    """Is ``b`` a PLAIN base of an inverse (K-SAG F26-MEK item 5d; Oğuzhan's three verdicts of 2026-12-06): a node
    with no edge at all — no child and no slot (:func:`jacopy.core.fields.edges`): a named function, a slotless
    atom. THE one criterion between a plain and a compound base, asked of the base's type and edges only (never its
    name or its text).

    A plain base no judge shows zero is a symbol the caller may take nonzero: its inverse closes under the recorded
    condition ``b ≠ 0``. A compound base — a sum, a product, a power, an application, a bracket value with slots — may
    be a zero no judge shows (a Jacobi sum, a commutator that vanishes by a structure's axiom): a proof that rests on
    its ``b ≠ 0`` condition is not CLOSED, it is RESIDUAL and states that it closes if ``b ≠ 0``
    (:func:`jacopy.proof.result.compound_base_conditions`)."""
    from jacopy.core.fields import edges

    if not isinstance(b, Expr):
        return False
    try:
        return not edges(b)
    except Exception as exc:  # noqa: BLE001 - a node whose edges cannot be read is no plain base
        if caller_interrupt(exc):
            raise  # the caller's interrupt passes (K-SAG F26 package follow-up round 2, item 2)
        return False


def negative_exponent(p: Expr, registry) -> bool:
    """Is ``p`` a library power whose exponent THE library reads as NEGATIVE (exact, or a closed constant with a
    proved negative sign; FULL mode, :func:`base_value`)? Exactly the powers of a base that has no inverse when it is
    zero: ``b^(−1)``, ``b^(−1/2)``; never ``0^(1/2)`` (defined) nor a symbolic exponent (its zero base turns the
    condition into ``e > 0``)."""
    if type(p) is not Power:
        return False
    ev = base_value(p.exp, registry, mode=FULL)
    return (ev.kind == "exact" and ev.value < 0) or (ev.kind == "unevaluated" and ev.sign == -1)


def base_value(b: Expr, registry, *, mode: Mode) -> Reading:
    """THE numeral reading of ``b``; in ``FULL`` mode a symbolic reading is
    refined by THE library's normal form (a base the normal form reduces to
    a number IS that number: lead decision K2 S-1). A closed irrational
    whose sign the interval arithmetic did not prove (``0^((2^(1/2))^2 − 2)``)
    is refined the same way, but only to an exact value: otherwise it stays
    the unsigned constant it is (pilot P1 correction round 5, M-r5)."""
    r = numeral_value(b)
    unsigned = r.kind == "unevaluated" and r.why == "irrational" and r.sign is None
    if mode is FULL and (r.kind == "symbolic" or unsigned):
        from jacopy.proof.result import library_reading  # noqa: WPS433 - THE library normal form sits in the kernel

        lib = library_reading(b, registry)
        if r.kind == "symbolic" or lib.kind == "exact":
            return lib
    return r


def is_zero(b: Expr, registry, mode: Mode) -> bool:
    """THE zero judgment of ``b``: structural, and in ``FULL`` mode THE library's normal form."""
    from jacopy.proof.kernel.extensionality import zero_reason

    if zero_reason(b, registry) is not None:
        return True
    if mode is FULL:
        from jacopy.proof.result import inverse_base_zero  # noqa: WPS433

        return inverse_base_zero(b, registry) is not None
    return False


def _exponent_is_zero(e: Expr, ev: Reading, untyped: bool, registry, mode: Mode) -> bool:
    """THE zero judgment of an exponent whose reading ``ev`` holds no exact value: the structural zero test
    and, in ``FULL`` mode, THE library's normal form (:func:`is_zero`). Asked of a symbolic exponent with a
    known type and of a closed irrational one alike (M-r5: the reading class decides nothing about zero);
    an exact reading carries its value, an untyped exponent is not read."""
    if ev.kind not in ("symbolic", "unevaluated") or untyped:
        return False
    if ev.kind == "unevaluated" and ev.why != "irrational":
        return False
    return is_zero(e, registry, mode)


class Condition(str):
    """A condition :func:`power_domain` records: its text, and as STRUCTURAL
    fields the condition's ``code`` (the verdict code: ``positive``,
    ``nonzero``, ``nonnegative``, ``real_power``, ``power_of_zero``,
    ``integer_exponent``) and the ``operand`` it is about
    (``"base"`` or ``"exponent"``). The text is what a reader sees; the
    kernel's check of the record (:func:`refuted_record`) dispatches on the
    fields, never on the text: a function named ``-1/2`` writes the same text
    as the exponent ``-1/2`` (K-SAG F26 name dependence, item 3). The object
    travels unchanged through the record (``note_user_assumption`` →
    ``UserDeclaration.statement``) and its replay; it compares and hashes as
    its text, and pickles with its fields."""

    def __new__(cls, text: str, *, code: str, operand: str) -> "Condition":
        obj = super().__new__(cls, text)
        obj.code = code
        obj.operand = operand
        return obj

    def __reduce__(self):
        return (_condition, (str(self), self.code, self.operand))

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self


def _condition(text: str, code: str, operand: str) -> Condition:
    return Condition(text, code=code, operand=operand)


#: the operand each condition code is about
_ROLES = {"integer_exponent": "exponent", "power_of_zero": "exponent", "real_power": "base",
          "nonnegative": "base", "positive": "base", "nonzero": "base"}


def _conditional(code: str, text: str, p: Power, budget: bool) -> Verdict:
    return Verdict(Status.CONDITIONAL, code + (":budget" if budget else ""),
                   Condition(text, code=code, operand=_ROLES[code]), p)


def power_domain(p: Expr, registry, *, mode: Mode) -> Verdict:
    """THE definedness verdict of the power ``p`` (module docstring)."""
    if type(p) is not Power:
        return Verdict(Status.UNRECOGNIZED, "foreign_node")
    b, e = p.base, p.exp
    from jacopy.central.objects.kind import _scalar_kind, kind_of  # noqa: WPS433 - the typing sits above core
    from jacopy.proof.kernel.extensionality import is_defined, may_be_zero

    ev = base_value(e, registry, mode=mode)
    if ev.kind == "undefined":
        return Verdict(Status.UNDEFINED, "undefined_exponent")
    if ev.kind == "unevaluated" and ev.why == "foreign node":
        return Verdict(Status.UNRECOGNIZED, "foreign_node")  # a caller's numeral node: not read (M-E)
    if ev.kind == "unevaluated" and ev.why == "budget":
        return Verdict(Status.UNRECOGNIZED, "budget")  # over THE size budget of the reading (KP K-r1): no verdict
    n: Optional[Fraction] = ev.value if ev.kind == "exact" else None
    exponent_untyped = False
    if numeral_value(e).kind == "symbolic":
        # the exponent's own type (KP K-5), asked of the exponent AS WRITTEN (its normal form may be the
        # numeral 0 while the typing says "a zero vector": 0·X): a real power has a scalar exponent; a
        # non-scalar one is no object at once, an untyped one is not recognized — after the base's own
        # verdict below (a non-scalar base is no object whatever the exponent)
        ke = kind_of(e, registry)
        if ke.kind == "mismatch" or (ke.known and not _scalar_kind(ke)):
            return Verdict(Status.UNDEFINED, "nonscalar_exponent")
        exponent_untyped = not ke.known
    if _exponent_is_zero(e, ev, exponent_untyped, registry, mode):
        # ONE zero judgment of the exponent, asked before its sign and for every reading class (pilot P1
        # correction round 5, M-r5): 0·g, f − f (K4 K-1) and a closed irrational spelling of 0
        # ((2^(1/2))^2 − 2, 2^(1/2) − 2^(1/2)) are the exponent 0; the sign is asked only of a nonzero one
        n = Fraction(0)
    if n is not None and n.denominator == 1 and n >= 1:
        return Verdict(Status.DEFINED, "natural")
    if n == 0:
        # b^0 = 1: the unit of the algebra b's products live in (lead decision Q5), for a defined b
        if not is_defined(b, registry):
            return Verdict(Status.UNDEFINED, "undefined_base")
        square = kind_of(Product(b, b), registry)
        if square.kind == "mismatch":
            return Verdict(Status.UNDEFINED, "no_unit")
        if not square.known:
            return Verdict(Status.UNRECOGNIZED, "unknown_base_kind")
        return Verdict(Status.DEFINED, "zero_exponent")
    bv = base_value(b, registry, mode=mode)
    budget = bv.why == "budget"
    if bv.kind == "undefined":
        return Verdict(Status.UNDEFINED, "undefined_base")
    if bv.kind == "unevaluated" and bv.why == "foreign node":
        return Verdict(Status.UNRECOGNIZED, "foreign_node")
    if bv.kind == "unevaluated" and bv.why == "budget":
        return Verdict(Status.UNRECOGNIZED, "budget")
    zero = (bv.kind == "exact" and bv.value == 0) or is_zero(b, registry, mode)
    if zero and n is not None and n < 0:
        return Verdict(Status.UNDEFINED, "inverse_of_zero")  # 0^(−1), (0·T)^(−1): no object, whatever the kind
    kb = kind_of(b, registry)
    if kb.kind == "mismatch":
        return Verdict(Status.UNRECOGNIZED, "mismatched_base")
    if not kb.known:
        return Verdict(Status.UNRECOGNIZED, "unknown_base_kind")
    if not _scalar_kind(kb):
        return Verdict(Status.UNDEFINED, "nonscalar_base")
    if exponent_untyped:
        return Verdict(Status.UNRECOGNIZED, "unknown_exponent_kind")
    if not writable(p):
        # THE literal budget before any conversion (correction round 5, K-r24): a recorded condition is a
        # text about p, and p holds a literal no string can hold: no verdict (the gate says RESIDUAL)
        return Verdict(Status.UNRECOGNIZED, "budget")
    bs, ps, es = b._repr_inner(), p._repr_inner(), e._repr_inner()
    # the exponent's sign when it is a closed numeral (exact, or irrational with a proved sign); None: a symbol
    # or an unsigned constant
    e_sign = ev.sign if ev.kind in ("exact", "unevaluated") else None
    if bv.kind in ("exact", "unevaluated") and not zero:
        # a closed numeral base: exact, or irrational with a PROVED sign (S-B: no condition is ever recorded
        # about a closed constant — its sign is shown, or the power is not recognized)
        sign = bv.sign
        if sign is None:
            return Verdict(Status.UNRECOGNIZED, "sign_unknown")
        if n is None:
            if sign > 0:
                return Verdict(Status.DEFINED, "numeral_base")
            if ev.kind == "symbolic":
                return _conditional("integer_exponent", f"{es} is an integer: {ps} is defined only then", p, False)
            return Verdict(Status.UNDEFINED, "irrational_power_of_negative")
        if sign < 0 and n.denominator % 2 == 0:
            return Verdict(Status.UNDEFINED, "even_root_of_negative")
        return Verdict(Status.DEFINED, "numeral_base")
    if zero:
        if n is None:
            if ev.kind == "symbolic":
                return _conditional("power_of_zero", f"{es} > 0: {ps}, a power of a zero, is defined only then",
                                    p, False)
            if e_sign is None:
                return Verdict(Status.UNRECOGNIZED, "sign_unknown")
            return Verdict(Status.DEFINED, "root_of_zero") if e_sign > 0 else Verdict(Status.UNDEFINED, "inverse_of_zero")
        if n < 0:
            return Verdict(Status.UNDEFINED, "inverse_of_zero")
        return Verdict(Status.DEFINED, "root_of_zero")
    if n is None:
        if ev.kind == "symbolic":
            return _conditional("real_power", f"{bs} > 0 (a real power): {ps} is defined only then", p, budget)
        if e_sign is None:
            return Verdict(Status.UNRECOGNIZED, "sign_unknown")
        if e_sign > 0:  # a positive irrational exponent: 0^e = 0, so b ≥ 0 is enough (KP K-2)
            return _conditional("nonnegative", f"{bs} ≥ 0 (a real power with a positive exponent): {ps} is "
                                "defined only then", p, budget)
        return _conditional("positive", f"{bs} > 0: {ps} is defined only then (library zero test: the central "
                            "tangent calculus found no zero)", p, budget)
    if n < 0 and may_be_zero(b, registry):
        # a zero by the conservative reading only (no registry known): nothing can be shown
        return Verdict(Status.UNRECOGNIZED, "maybe_zero_no_registry")
    nonzero = (f"{bs} is nonzero (invertible): {ps} is defined only then (library zero test: the central "
               "tangent calculus found no zero)")
    if n.denominator == 1:
        return _conditional("nonzero", nonzero, p, budget)
    if n > 0:
        if n.denominator % 2 == 1:
            return Verdict(Status.DEFINED, "odd_root")
        return _conditional("nonnegative", f"{bs} ≥ 0 (a real root): {ps} is defined only then", p, budget)
    if n.denominator % 2 == 1:
        return _conditional("nonzero", nonzero, p, budget)
    return _conditional("positive", f"{bs} > 0: {ps} is defined only then (library zero test: the central "
                        "tangent calculus found no zero)", p, budget)


def _text_code(statement, es: str, bs: str) -> Optional[str]:
    """The condition code a PLAIN-TEXT record states, read by its form, or
    ``None`` when it states none or more than one (see :func:`refuted_record`)."""
    if not isinstance(statement, str):
        return None
    readings = set()
    if statement.startswith(f"{es} > 0"):
        readings.add("power_of_zero")
    if statement.startswith(f"{bs} is nonzero"):
        readings.add("nonzero")
    if statement.startswith(f"{bs} > 0"):
        readings.add("positive")
    if statement.startswith(f"{bs} ≥ 0"):
        readings.add("nonnegative")
    return readings.pop() if len(readings) == 1 else None


def refuted_record(subject: Expr, statement: str, registry) -> Optional[str]:
    """THE kernel's check of a RECORDED condition (K-SAG F25-6 pilot P1
    correction round 2, rule (ii): the record form of G4-1). ``subject`` is
    the power a judge recorded ``statement`` about (``e > 0: …``, ``b is
    nonzero …``, ``b ≥ 0 …``, ``b > 0 …``). Read in FULL mode — THE library's
    normal form of the exponent / base — the condition may be REFUTED: the
    exponent of an ``e > 0`` record is a zero or a non-positive number, the
    base of a ``b ≠ 0`` / ``b > 0`` record is a zero, the base of a
    ``b ≥ 0`` / ``b > 0`` record is a negative number. Returns why, or ``None``
    when the record stands (the library cannot read the subject: the honest
    caller assumption). A proof under a refuted assumption is no proof.

    What a condition of :func:`power_domain` is about is read from the
    record's STRUCTURAL fields (:class:`Condition`: ``code`` and
    ``operand``), never from its text — a function named ``-1/2`` writes the
    text of the exponent ``-1/2`` (K-SAG F26 name dependence, item 3). A
    plain-text statement (one written by hand, not by the judgment) is read
    by its form only when the form is unambiguous: a text that reads both as
    a condition on the exponent and as one on the base (the base and the
    exponent spelled alike) is not refuted — the record stands."""
    if not isinstance(subject, Power) or not writable(subject):
        return None  # no condition is ever recorded about an unwritable power (power_domain: budget)
    b, e = subject.base, subject.exp
    es, bs = e._repr_inner(), b._repr_inner()
    if isinstance(statement, Condition):
        code, operand = statement.code, statement.operand
        if code not in _ROLES or _ROLES[code] != operand:
            return None
    else:
        code = _text_code(statement, es, bs)
        if code is None:
            return None
    if code == "power_of_zero":  # e > 0
        ev = base_value(e, registry, mode=FULL)
        if (ev.kind == "exact" and ev.value <= 0) or (ev.kind == "unevaluated" and ev.sign == -1) \
                or is_zero(e, registry, FULL):
            return f"the recorded condition '{es} > 0' is refuted: THE library reads {es} as a zero or a non-positive number"
        return None
    if _ROLES[code] != "base":
        return None  # integer_exponent: the library refutes no such record here
    bv = base_value(b, registry, mode=FULL)
    if code in ("nonzero", "positive", "real_power"):
        if (bv.kind == "exact" and bv.value == 0) or is_zero(b, registry, FULL):
            return f"the recorded condition on {bs} is refuted: THE library reads {bs} as a zero"
    if code in ("nonnegative", "positive", "real_power"):
        if (bv.kind == "exact" and bv.value < 0) or (bv.kind == "unevaluated" and bv.sign == -1):
            return f"the recorded condition on {bs} is refuted: THE library reads {bs} as a negative number"
    return None


def non_natural_powers(e: Expr, visited: Optional[set] = None):
    """Every library power of ``e`` (children and slots) whose exponent is
    no natural number ``n ≥ 1`` and not the numeral 0 (``b^(−1)``, ``b^(1/2)``,
    ``b^k``, ``b^(0·g)``): the powers :func:`power_domain` has something to
    say about. Inner powers come before the powers holding them (the gate
    names the innermost undefined object: ``0^(−1)`` inside ``1^(0^(−1))``).
    ``visited`` (ids of the nodes already walked, shared by a caller scanning
    many expressions that share subtrees — a chain's steps) skips a subtree
    seen before: its powers were reported then."""
    from jacopy.core.fields import edges

    order, stack = [], [(e, False)]
    seen = visited if visited is not None else set()
    while stack:  # iterative post-order: a node is emitted after its edges
        n, expanded = stack.pop()
        if not isinstance(n, Expr):
            continue
        if expanded:
            # a caller's Power subclass is collected too: the judgment says UNRECOGNIZED (foreign_node), the
            # gate RESIDUAL — a node that may be undefined never closes (S-D)
            if isinstance(n, Power) and n.exponent_class() not in ("natural", "zero"):
                order.append(n)
            continue
        if id(n) in seen:
            continue
        seen.add(id(n))
        stack.append((n, True))
        try:
            stack.extend((x, False) for x in reversed(edges(n)))
        except Exception as exc:  # noqa: BLE001 - a failing slot accessor holds nothing we can see
            if caller_interrupt(exc):
                raise  # the caller's interrupt passes (K-SAG F26 package follow-up round 2, item 2)
            continue
    return iter(order)


#: how many members ONE power under binders is judged at (the product of the sizes of its binders' ranges). A
#: family with more members is not enumerated: it is judged as a family (no member is taken for defined)
INSTANCE_BUDGET = 64


@dataclass(frozen=True)
class PointVerdict(Verdict):
    """The verdict of a power that stands under binders of a variable it carries (``(δ^1_c)^(−1)`` under
    ``Σ_{c∈R}``): ``power`` is the power as it stands in the expression, ``family`` the power inside the binders
    its verdict depends on (:func:`family_of`), as one node. With ``at`` — ``(dummy, label)`` texts, outermost
    first — the verdict is the one of the MEMBER the power is there, and the subject the judgment returns it with
    is that member, a closed power (``(δ^1_2)^(−1)`` at ``c = 2``); without, it is the verdict of the family as a
    whole, a condition on every member, and its subject is the family node."""

    power: Optional[Expr] = None
    family: Optional[Expr] = None
    at: Tuple[Tuple[str, str], ...] = ()


def member_text(verdict) -> str:
    """Where a verdict was read, for a reason's text: ``" (the member c = 2 of Σ_c∈(1,2) (δ^1_c**-1))"`` for the
    verdict of a member of a power under binders (:class:`PointVerdict`), ``""`` for any other verdict."""
    if not isinstance(verdict, PointVerdict) or len(verdict.at) < 1:
        return ""
    where = ", ".join(f"{name} = {label}" for name, label in verdict.at)
    return f" (the member {where} of {written(verdict.family)})"


def family_power(subject) -> Optional[Power]:
    """The power a FAMILY condition is about, when ``subject`` is a family — a library power inside one or more
    binders, the subject :func:`power_conditions` records the condition of a whole family with — else ``None``.
    Read off the subject's nodes (never a text): a family is no plain base and no single power, so the reader of
    a record (:func:`jacopy.proof.result.compound_base_conditions`) asks here."""
    from jacopy.core.binding import is_binder

    node, depth = subject, 0
    while isinstance(node, Expr) and is_binder(node):
        node, depth = node.body, depth + 1
    return node if depth and type(node) is Power else None


def family_of(p: Expr, binders) -> Tuple[Expr, ...]:
    """The binders among ``binders`` (the binders enclosing ``p`` in an expression, outermost first) the
    definedness of ``p`` depends on, INNERMOST first: those that bind a variable occurring free in ``p``
    (:func:`jacopy.core.binding.free_vars`: by variable, never by the spelling of a name; the innermost binder
    of a name is the one that binds it), and, transitively, those that bind a name the range of such a binder
    lists (``Σ_{a∈(1,2)} Σ_{c∈(a)}``: the values of ``c`` depend on ``a``). Under them ``p`` is not one object
    but a family, one member for every value of those variables; with none, ``p`` is judged as it stands."""
    from jacopy.core.binding import BoundVar, binder_var, free_vars
    from jacopy.core.index import listed_names

    if not binders:
        return ()
    need = set(free_vars(p))
    keep = []
    for b in reversed(tuple(binders)):
        var = binder_var(b.dummy)
        if var in need:
            keep.append(b)
            need.discard(var)  # an outer binder of the same name is shadowed here
            rng = b.range_
            need.update(free_vars(rng) if isinstance(rng, Expr)
                        else (BoundVar("index", name) for name in listed_names(rng)))
    return tuple(keep)


def _family_node(p: Expr, keep) -> Expr:
    """``p`` inside the binders ``keep`` (innermost first): the family, as one node. Its identity is α-invariant
    (the binders' own), so it is THE key of the family's judgment whatever its dummies are called."""
    from jacopy.core.fields import rebuild

    node = p
    for b in keep:
        node = rebuild(b, (node,))
    return node


def _range_text(range_) -> str:
    from jacopy.core.index import UNIVERSE, FrameRange, explicit_range_text, index_range

    shown = explicit_range_text(range_)
    if shown is not None:
        return shown
    target = index_range(range_)
    if isinstance(target, FrameRange):
        return target.describe()
    return "the unrestricted range" if target is UNIVERSE else "a range the library does not read"


def _quantifier(keep) -> str:
    """``a in (1,2), c in (a)`` — the binders of a family, outermost first."""
    return ", ".join(f"{written(b.dummy)} in {_range_text(b.range_)}" for b in reversed(tuple(keep)))


def _standing(verdict: Verdict, **where) -> PointVerdict:
    """``verdict`` as the verdict of a power under binders: every field of it kept, where it stands added."""
    return PointVerdict(verdict.status, verdict.code, verdict.condition, verdict.subject, **where)


def _family_conditions(p: Power, keep, family: Expr, registry, mode: Mode):
    """THE verdicts of a power ``p`` that stands under the binders ``keep`` (:func:`family_of`, innermost first;
    ``family``: :func:`_family_node`): ``Σ_{c∈R} … b(c)^e …`` is an object only if ``b(v)^e`` is one for EVERY
    ``v`` in ``R``; a cancellation, a zero factor or a contraction elsewhere in the summand rescues no member
    (``0·0^(−1)`` is no object).

    The members the ranges are known to hold are judged one by one, each a closed object, by
    :func:`power_domain` (:func:`jacopy.core.binding.instances`: the outermost binder first, at most
    :data:`INSTANCE_BUDGET` of them):

    * a member that is UNDEFINED makes the power undefined: its verdict is returned alone, naming the member
      (``at``) — the first one in the order of the ranges;
    * else a member that is not recognized is returned alone;
    * when the members are ALL the members (every range enumerated: an explicit range, a frame of declared
      rank), each CONDITIONAL member's verdict is returned with the member as its subject: the record is about
      ``g^{11}``, ``g^{22}``, and what reads a record (a plain base, a compound one, the proving engine's zero
      query) reads a closed object. A family whose range is empty has no member and no condition;
    * when they are not (the unrestricted range, an opaque one, a frame of undeclared rank beyond its first
      position, a binder of atom sort, more members than the budget), the family is judged as written: defined,
      undefined or not recognized as the power with its names free is (THE zero judgment reads the base for
      every value of a free name), and a CONDITIONAL one becomes ONE condition on the whole family, "for every c
      in R: …", whose subject is the family node — no plain base, so a proof that rests on it is RESIDUAL and
      closes if the condition holds (Oğuzhan's decision K1 of 2026-12-07: a family is no plain symbol;
      ``γ^1_{2c}`` over a frame of undeclared rank has the member ``γ^1_{22} = 0`` when the rank reaches 2)."""
    from jacopy.core.binding import instances
    from jacopy.core.index import empty

    if any(empty(b.range_) for b in keep):
        return ()  # the empty sum: the family has no member
    try:
        found, complete = instances(family, len(keep), INSTANCE_BUDGET)
    except JacoPyError:  # a member that cannot be written (a name held where no substitution reaches): no member
        found, complete = (), False
    pending, unrecognized = [], None
    for assignment, q in found:
        at = tuple((written(dummy), label.text) for dummy, label in assignment)
        verdicts = ((q, power_domain(q, registry, mode=mode)),) if isinstance(q, Power) \
            else expression_conditions(q, registry, mode=mode)
        for member, verdict in verdicts:
            here = _standing(verdict, power=p, family=family, at=at)
            if here.status is Status.UNDEFINED:
                return ((member, here),)
            if here.status is Status.UNRECOGNIZED:
                unrecognized = unrecognized or (member, here)
            elif here.status is Status.CONDITIONAL:
                pending.append((member, here))
    if unrecognized is not None:
        return (unrecognized,)
    if complete:
        return tuple(pending)
    generic = power_domain(p, registry, mode=mode)
    if generic.status is Status.DEFINED:
        return tuple(pending)
    here = _standing(generic, power=p, family=family)
    if generic.status is not Status.CONDITIONAL or generic.condition is None:
        return ((p, here),)
    whole = replace(here, condition=f"for every {_quantifier(keep)}: {generic.condition}", subject=family)
    return ((family, whole),)


def scoped_powers(e: Expr, visited: Optional[set] = None):
    """``(power, binders)`` for every power :func:`non_natural_powers` lists in ``e``, in the same order (inner
    powers first), each with the binders that enclose it in ``e`` (outermost first; the body of a binder stands
    under it, its other edges do not).

    ``visited`` (shared by a caller scanning many expressions that share subtrees — a chain's steps) remembers
    what needs no second walk: a node walked under NO binder (its powers were reported as they stand, and stand
    so wherever the node is met under no binder again), and a subtree that holds no such power at all, under any
    binder. A node that holds one and is met under a binder is walked again: the same ``(δ^1_c)^(−1)`` under two
    sums is two judgments. The marks are ids, so the expressions must stay alive while ``visited`` is used."""
    from jacopy.core.binding import is_binder
    from jacopy.core.fields import edges

    order, stack = [], [(e, (), None)]
    seen = visited if visited is not None else set()
    while stack:
        n, binders, own = stack.pop()
        if own is not None:  # after its edges: a node is emitted, and marked, when they are done
            if isinstance(n, Power) and n.exponent_class() not in ("natural", "zero"):
                # a caller's Power subclass is collected too: the judgment says UNRECOGNIZED (foreign_node), the
                # gate RESIDUAL — a node that may be undefined never closes (S-D)
                order.append((n, binders))
            elif all((id(x),) in seen for x in own if isinstance(x, Expr)):
                seen.add((id(n),))  # no such power below: nothing to judge here, under any binder
            continue
        if not isinstance(n, Expr) or (id(n),) in seen:
            continue
        mark = (id(n), *map(id, binders)) if binders else id(n)
        if mark in seen:
            continue
        seen.add(mark)
        try:
            own = edges(n)
        except Exception as exc:  # noqa: BLE001 - a failing slot accessor holds nothing we can see
            if caller_interrupt(exc):
                raise  # the caller's interrupt passes (K-SAG F26 package follow-up round 2, item 2)
            continue
        stack.append((n, binders, own))
        if is_binder(n):
            body = n.body
            stack.extend((x, binders + (n,) if x is body else binders, None) for x in reversed(own))
        else:
            stack.extend((x, binders, None) for x in reversed(own))
    return order


def power_conditions(found, registry, *, mode: Mode, judged: Optional[dict] = None,
                     stood: Optional[dict] = None) -> Tuple[Tuple[Expr, Verdict], ...]:
    """``(subject, verdict)`` for the powers ``found`` — ``(power, the binders that enclose it, outermost
    first)`` pairs (:func:`scoped_powers`) — in their order, each judged WHERE IT STANDS:

    * a power no enclosing binder binds a variable of (:func:`family_of`) is one object: its own
      :func:`power_domain` verdict, the power the subject. A name free in the expression is a parameter: a
      condition on it is the caller's (``δ^1_c ≠ 0`` for a free ``c``);
    * a power under binders of a variable it carries is a family, judged at its members
      (:func:`_family_conditions`): the verdicts of its members (subject: the member, a closed power; verdict: a
      :class:`PointVerdict` naming it), or one condition on the whole family (subject: the family node), or
      nothing when every member is defined. A power whose variables cannot be read (an expression too deep to
      walk) is not recognized.

    The three readers — the goal gate, the step definedness, the proving engine's zero query — read the pairs
    alike: an UNDEFINED verdict refuses, a CONDITIONAL one is recorded about its subject. ``judged`` (shared by a
    caller that judges many expressions) keeps the verdicts of a family by THE identity of its node, which is
    α-invariant: one judgment per family, whatever its dummies are called and however often a chain restates
    it. ``stood`` is filled with how each power stood: ``{identity of the power: {True (under binders of its
    variables), False (as written)}}``."""
    from jacopy.core.trust import identity_key

    out: list = []
    memo = judged if judged is not None else {}
    for p, binders in found:
        try:
            keep = family_of(p, binders)
            family = _family_node(p, keep) if keep else None
        except JacoPyError:
            out.append((p, Verdict(Status.UNRECOGNIZED, "binders_not_read")))
            continue
        if stood is not None:
            stood.setdefault(identity_key(p), set()).add(family is not None)
        if family is None:
            out.append((p, power_domain(p, registry, mode=mode)))
        else:
            key = identity_key(family)
            if key not in memo:
                memo[key] = _family_conditions(p, keep, family, registry, mode)
            out.extend(memo[key])
    return tuple(out)


def expression_conditions(e: Expr, registry, *, mode: Mode, visited: Optional[set] = None,
                          judged: Optional[dict] = None, stood: Optional[dict] = None
                          ) -> Tuple[Tuple[Expr, Verdict], ...]:
    """``(subject, verdict)`` for every non-natural power of ``e`` (:func:`non_natural_powers`), in walk order —
    THE definedness of the powers of an expression, each judged where it stands (K-SAG F26 round 10e):
    :func:`power_conditions` of :func:`scoped_powers` (``visited``: the walk's marks)."""
    return power_conditions(scoped_powers(e, visited), registry, mode=mode, judged=judged, stood=stood)


@dataclass(frozen=True)
class Together:
    """What :func:`conditions_together` read of ONE set of conditional powers that share free index names
    (``powers``: the subjects the conditions are recorded about; ``names``: the names the set was read at —
    for a set that was not read, the names it shares — in the order they are met).

    ``witnesses`` — the set is REFUTED: no value of the names lets every power of it be defined. One entry for
    every member of the names' ranges, ``(at, power, member, verdict, why)``: ``at`` the ``(name, label)`` texts
    of the member, ``power`` the subject that falls there, ``member`` what that power is there, ``verdict`` THE
    power judgment's verdict on the member, and ``why`` the proving engine's reason when the zero is the
    engine's (else ``None``).

    ``untested`` — the set was not read, and why (a sentence): the range of no shared name is known, or the
    members are more than :data:`INSTANCE_BUDGET`. Its verdict is the one it had."""

    powers: Tuple[Expr, ...]
    names: Tuple[str, ...]
    witnesses: tuple = ()
    untested: Optional[str] = None

    @property
    def refuted(self) -> bool:
        return bool(self.witnesses)


def _free_label_sites(e: Expr):
    """``(name, node)`` for every index NAME a node of ``e`` carries as a label of its own and no binder of ``e``
    binds there, in walk order (children and slots; the body of a binder stands under it, its other edges do
    not): the occurrences :func:`jacopy.core.binding.free_vars` counts for the indexed atoms."""
    from jacopy.core.binding import _index_labels, binder_var, is_binder  # noqa: WPS450 - THE reading of labels
    from jacopy.core.fields import edges
    from jacopy.core.index import name_texts

    out, stack = [], [(e, ())]
    while stack:
        n, bound = stack.pop()
        if not isinstance(n, Expr):
            continue
        out.extend((name, n) for name in name_texts(_index_labels(n)) if name not in bound)
        try:
            own = edges(n)
        except Exception as exc:  # noqa: BLE001 - a failing slot accessor holds nothing we can see
            if caller_interrupt(exc):
                raise  # the caller's interrupt passes (K-SAG F26 package follow-up round 2, item 2)
            continue
        if is_binder(n):
            var = binder_var(n.dummy)
            inner = bound + (var.key,) if var.sort == "index" else bound
            body = n.body
            stack.extend((x, inner if x is body else bound) for x in reversed(own))
        else:
            stack.extend((x, bound) for x in reversed(own))
    return out


def _parameter_frames(powers) -> dict:
    """``{name: frames}`` for the index names free in ``powers``, in the order they are met: the frames of the
    nodes that carry the name as a label of their own (THE reading of a node's frame,
    :func:`jacopy.central.objects.frame.frame_of`). A name no binder binds is an index of the frame of the
    object it labels (the free-index convention), so its values are among that frame's positions. A name only
    nodes of no frame carry (``δ^1_n``) has no frame."""
    from jacopy.central.objects.frame import frame_of  # noqa: WPS433 - the frames sit above the kernel

    out: dict = {}
    for p in powers:
        for name, node in _free_label_sites(p):
            fr = frame_of(node)
            out.setdefault(name, []).extend(() if fr is None else (fr,))
    return out


def _parameter_members(frames):
    """``(labels, why)``: the positions a name takes when it is an index of every frame of ``frames`` — those
    common to the frames whose positions are all known (:func:`jacopy.core.index.members`: a declared rank; a
    frame that declares none bounds nothing) — or ``None`` and why they are not known."""
    from jacopy.core.index import members

    common, unread = None, []
    for fr in frames:
        labels, complete = members(fr, INSTANCE_BUDGET + 1)
        if complete:
            common = labels if common is None else tuple(x for x in common if any(x == y for y in labels))
        else:
            unread.append(fr)
    if common is not None:
        return common, None
    if unread:
        fr = unread[0]
        return None, (f"{fr.describe()} declares no rank" if fr.rank is None
                      else f"{fr.describe()} has more than {INSTANCE_BUDGET} positions")
    return None, "no object of a frame carries it"


def _components(powers):
    """The different powers of ``powers`` grouped by the free index names they share (transitively):
    ``[(powers, names)]``, each group and the groups in the order of ``powers``; a power with no free index
    name is in none (it is one object, judged as it stands)."""
    from jacopy.core.binding import free_vars
    from jacopy.core.trust import identity_key

    seen: set = set()
    groups: list = []  # ([(place, power), …], names)
    for place, p in enumerate(powers):
        k = identity_key(p)  # never a caller's __eq__ / __hash__
        if k in seen:
            continue
        seen.add(k)
        try:
            names = {v.key for v in free_vars(p) if v.sort == "index"}
        except JacoPyError:  # names that cannot be read (an expression too deep to walk): in no group
            names = set()
        if names:
            joined = [g for g in groups if not g[1].isdisjoint(names)]
            merged = (sorted([(place, p)] + [x for g in joined for x in g[0]], key=lambda x: x[0]),
                      names.union(*(g[1] for g in joined)))
            groups = [g for g in groups if all(g is not j for j in joined)] + [merged]
    groups.sort(key=lambda g: g[0][0][0])
    return [(tuple(p for _place, p in g[0]), g[1]) for g in groups]


def _member_fall(p: Expr, assignment, registry, mode: Mode, zero_by_engine):
    """``(member, verdict, why)`` when the power ``p`` is shown UNDEFINED at ``assignment`` (``(name, label)``
    pairs; the member of ``p`` there is ``p`` with each name replaced by its label, a capture-avoiding
    substitution, as a binder's member is) — by THE power judgment, or by the proving engine's zero query
    (``zero_by_engine``, asked of a CONDITIONAL member) — else ``None``: nothing shows the member undefined.
    Raises :class:`~jacopy.errors.JacoPyError` when the member cannot be written."""
    from jacopy.central.objects.frame import FrameIndex  # noqa: WPS433 - the index atom sits above the kernel
    from jacopy.core.binding import substitute

    q = p
    for name, label in assignment:
        q = substitute(q, FrameIndex(name), FrameIndex(label.text))
    verdicts = ((q, power_domain(q, registry, mode=mode)),) if isinstance(q, Power) \
        else expression_conditions(q, registry, mode=mode)
    for member, verdict in verdicts:
        if verdict.status is Status.UNDEFINED:
            return member, verdict, None
        if verdict.status is Status.CONDITIONAL and zero_by_engine is not None:
            why = zero_by_engine(member)
            if why is not None:
                return member, verdict, why
    return None


def _refutation(group, known, registry, mode: Mode, zero_by_engine) -> tuple:
    """The witnesses that refute ``group`` over the members of ``known`` (``(name, labels)`` pairs): one per
    member, the first power of the group that falls there; ``()`` when at some member no power falls, or a
    member cannot be written (nothing is refuted)."""
    from itertools import product

    witnesses = []
    names = tuple(name for name, _ in known)
    for labels in product(*(labels for _, labels in known)):
        assignment = tuple(zip(names, labels))
        fall = None
        try:
            for p in group:
                fall = _member_fall(p, assignment, registry, mode, zero_by_engine)
                if fall is not None:
                    break
        except JacoPyError:
            return ()
        if fall is None:
            return ()
        witnesses.append((tuple((name, label.text) for name, label in assignment), p) + fall)
    return tuple(witnesses)


def conditions_together(powers, registry, *, mode: Mode, zero_by_engine=None) -> Tuple[Together, ...]:
    """THE judgment of a SET of conditions (K-SAG F26 round 10g; Oğuzhan's decision of 2026-12-08).

    ``powers`` are the subjects of the CONDITIONAL verdicts of one claim (:func:`power_conditions`: powers as
    written, members, families). A name free in them is a parameter, and each condition alone is the caller's
    (``γ^1_n1 ≠ 0``). Together they are conditions on ONE value of the name. Where the name's range is known
    and finite, the powers that share names are read at every member of it — as a power under a binder is read
    at the members of the binder's range — and a set no member satisfies is REFUTED: with ``n`` an index of a
    frame of rank 2, ``(γ^1_n1)^(−1)`` is ``0^(−1)`` at ``n = 1`` and ``(γ^1_n2)^(−1)`` is at ``n = 2``, so a
    claim that holds both is about no object, whatever ``n``.

    * The powers are grouped by the names they share (:func:`_components`); a power with no free index name
      is one object and is not read here.
    * The range of a name: the positions common to the frames of declared rank whose objects it labels
      (:func:`_parameter_frames`, :func:`_parameter_members`). A name with no such frame stays a free name: a
      member is judged with it free (THE zero judgment reads a base for every value of a free name).
    * A group is read when at least one of its names has a known range and the members — the product of the
      known ranges — are at most :data:`INSTANCE_BUDGET`.
    * At a member a power falls when THE power judgment shows it UNDEFINED there, or ``zero_by_engine`` (the
      proving engine's zero query) gives a reason for a CONDITIONAL member. Nothing else refutes.
    * A group with a member at which no power falls is not reported: its conditions can hold together, and
      each stays the caller's. A group of ONE power is refuted the same way (no value of the name lets it be
      defined) and is never reported as untested: its own record is the whole condition.

    Returns the refuted groups and the untested groups of two or more powers, in the order of ``powers``. The
    reading is of the structure only — frames, ranks, labels — never of the text of a name."""
    out = []
    for group, shared in _components(tuple(powers)):
        try:
            frames = _parameter_frames(group)
        except JacoPyError:
            continue
        known, unknown = [], []
        for name, where in frames.items():
            labels, why = _parameter_members(where)
            if labels is None:
                unknown.append(f"the range of {name} is not known: {why}")
            else:
                known.append((name, labels))
        size = 1
        for _name, labels in known:
            size *= len(labels)
        untested = None
        if not known:
            untested = "; ".join(unknown) or "no node carries them as its labels"
        elif size > INSTANCE_BUDGET:
            untested = (f"{', '.join(name for name, _ in known)} take {size} values together, more than the "
                        f"{INSTANCE_BUDGET} that are read")
        if untested is not None:
            if len(group) > 1:
                out.append(Together(group, tuple(frames) or tuple(sorted(shared)), untested=untested))
            continue
        witnesses = _refutation(group, known, registry, mode, zero_by_engine) if size else ()
        if witnesses:
            out.append(Together(group, tuple(name for name, _ in known), witnesses=witnesses))
    return tuple(out)
