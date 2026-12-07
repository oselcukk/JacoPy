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
"""
from __future__ import annotations

from fractions import Fraction
from typing import Optional, Tuple

from jacopy.core.expr import Expr, Power, Product
from jacopy.core.numeral import Reading, numeral_value, writable
from jacopy.proof.judgment import FULL, Mode, Status, Verdict

__all__ = ["power_domain", "base_value", "is_zero", "expression_conditions", "non_natural_powers", "plain_base",
           "negative_exponent"]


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
    except Exception:  # noqa: BLE001 - a node whose edges cannot be read is no plain base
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


def _conditional(code: str, text: str, p: Power, budget: bool) -> Verdict:
    return Verdict(Status.CONDITIONAL, code + (":budget" if budget else ""), text, p)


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
    caller assumption). A proof under a refuted assumption is no proof."""
    if not isinstance(subject, Power) or not writable(subject):
        return None  # no condition is ever recorded about an unwritable power (power_domain: budget)
    b, e = subject.base, subject.exp
    es, bs = e._repr_inner(), b._repr_inner()
    if statement.startswith(f"{es} > 0"):
        ev = base_value(e, registry, mode=FULL)
        if (ev.kind == "exact" and ev.value <= 0) or (ev.kind == "unevaluated" and ev.sign == -1) \
                or is_zero(e, registry, FULL):
            return f"the recorded condition '{es} > 0' is refuted: THE library reads {es} as a zero or a non-positive number"
        return None
    about_base = (statement.startswith(f"{bs} is nonzero") or statement.startswith(f"{bs} > 0")
                  or statement.startswith(f"{bs} ≥ 0"))
    if not about_base:
        return None
    bv = base_value(b, registry, mode=FULL)
    if statement.startswith(f"{bs} is nonzero") or statement.startswith(f"{bs} > 0"):
        if (bv.kind == "exact" and bv.value == 0) or is_zero(b, registry, FULL):
            return f"the recorded condition on {bs} is refuted: THE library reads {bs} as a zero"
    if statement.startswith(f"{bs} ≥ 0") or statement.startswith(f"{bs} > 0"):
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
        except Exception:  # noqa: BLE001 - a failing slot accessor holds nothing we can see
            continue
    return iter(order)


def expression_conditions(e: Expr, registry, *, mode: Mode,
                          visited: Optional[set] = None) -> Tuple[Tuple[Power, Verdict], ...]:
    """``(power, verdict)`` for every non-natural power of ``e``
    (:func:`non_natural_powers`, with its ``visited`` set), in walk order."""
    return tuple((p, power_domain(p, registry, mode=mode)) for p in non_natural_powers(e, visited))
