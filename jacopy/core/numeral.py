"""THE numeral reading of an expression (K-SAG F25-6 pilot P, lane P1; lead
decision 1 of F25G5: one numeral reader for the base AND the exponent of a
power).

Every place that asks "what number is this expression?" asks
:func:`numeral_value`: the exponent reading of :class:`~jacopy.core.expr.Power`
(:meth:`~jacopy.core.expr.Power.exponent_value`), the base reading of the
definedness judgment (:mod:`jacopy.proof.kernel.power_domain`), the
canonical form's folding and the oracle. No second reader exists: a numeral
spelled ``Sum(1, −2)``, ``Product(−1, 1)``, ``Neg(Power(2, −1))`` or
``−ONE`` is the same number as ``Integer(−1)`` / ``Rational(−1, 2)``
everywhere (F25G5 K2 S-1, K3a S-1: the spelling of a numeral decided the
verdict).

The reading is exact (:class:`fractions.Fraction`) and total: it never
raises and never recurses on the Python stack (an explicit work list; a deep
numeral is read, not turned into a ``RecursionError`` the gate would call
RESIDUAL). It evaluates the LIBRARY's own numeral nodes only (``type(x) is``):
a caller's subclass of a numeral node is not read (``"unevaluated"``,
why ``"foreign node"``) — the library's reading never speaks for a class it
does not know (:func:`jacopy.core.trust.library_node`, lane C).
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Literal, Optional

from jacopy.core.expr import Expr, Integer, Neg, Power, Product, Rational, Sum

__all__ = ["Reading", "numeral_value", "exact_root", "literal_fits", "writable", "written"]


@dataclass(frozen=True)
class Reading:
    """What :func:`numeral_value` read.

    * ``"exact"`` — a closed numeral; ``value`` is its exact value;
    * ``"symbolic"`` — a leaf that is no numeral (a symbol, a function, any
      non-numeral node) is in it: THE only source of the class "symbolic";
    * ``"undefined"`` — a closed numeral with no value (``0^(−1)``, the even
      root of a negative numeral, ``0^(−1/2)``); ``why`` names it;
    * ``"unevaluated"`` — a closed numeral the exact arithmetic does not
      decide (``2^(1/2)``: an irrational real; a foreign node); ``why`` is
      ``"irrational"`` or ``"foreign node"``. For an irrational one ``sign``
      is its PROVED sign (``+1`` / ``−1``: shown by interval arithmetic at
      increasing precision, :func:`numeral_bounds`) or ``None`` when the
      interval never left 0 — then nothing about the number is known, and no
      judgment records an assumption about it (K-SAG F25-6 pilot P1
      correction round, S-B: a closed numeral is never the subject of a
      recorded condition).

    ``sign`` of an exact reading is the sign of its value.
    """

    kind: Literal["exact", "symbolic", "undefined", "unevaluated"]
    value: Optional[Fraction] = None
    why: str = ""
    sign: Optional[int] = None

    def __post_init__(self):
        if self.kind == "exact" and self.value is not None and self.sign is None:
            object.__setattr__(self, "sign", (self.value > 0) - (self.value < 0))

    @property
    def exact(self) -> bool:
        return self.kind == "exact"


_SYMBOLIC = Reading("symbolic")
_FOREIGN = Reading("unevaluated", why="foreign node")
_IRRATIONAL = Reading("unevaluated", why="irrational")
_NUMERAL_CLASSES = (Integer, Rational, Neg, Sum, Product, Power)
#: the decimal digits the interval arithmetic tries before it gives the sign up
_PRECISIONS = (12, 30, 60)


def _RANK(r: Reading) -> int:  # noqa: N802 - a key function
    if r.kind == "undefined":
        return 0
    if r.kind == "unevaluated" and r.why == "foreign node":
        return 1
    if r.kind == "unevaluated" and r.why == "budget":
        return 2  # over budget: nothing is known (before a symbol: the whole numeral is unreadable)
    if r.kind == "symbolic":
        return 3
    return 4


#: THE size budget of the numeral reading (K-SAG F25-6 pilot P1 correction round 2, KP K-r1): a power whose
#: result would exceed this many bits, a root of a higher degree, or an interval scale beyond it is not
#: evaluated — ``Reading("unevaluated", why="budget")``, unsigned: every consumer refuses (UNRECOGNIZED
#: ``budget``), none hangs or overflows
BUDGET_BITS = 1 << 16
BUDGET_ROOT_DEGREE = 1 << 10
_BUDGET = Reading("unevaluated", why="budget")

#: THE literal budget (correction round 3, KP K-r10): a value read within :data:`BUDGET_BITS` may still be too
#: large to WRITE as a literal (Python's integer-to-string limit, 4300 digits by default, raises in the
#: display). A rewrite materializes a value as a literal only within this many bits, checked on the bit
#: length BEFORE any conversion (:func:`literal_fits`); beyond it the power stays written
LITERAL_BITS = 1 << 13


def literal_fits(value: Fraction) -> bool:
    """May ``value`` be written as a literal? Its numerator and denominator stay within
    :data:`LITERAL_BITS` bits and within the interpreter's integer-to-string limit (bit lengths only:
    no conversion is attempted)."""
    import sys

    bits = max(abs(value.numerator).bit_length(), value.denominator.bit_length())
    limit = getattr(sys, "get_int_max_str_digits", lambda: 0)()
    # d decimal digits hold at least 3.32·(d − 1) bits: 3·(d − 1) bits is a safe lower bound
    return bits <= LITERAL_BITS and (limit == 0 or bits <= 3 * (limit - 1))


def _str_fits(n: int) -> bool:
    """May the integer ``n`` be converted to a string under the interpreter's integer-to-string limit? Its
    bit length only: no conversion is attempted."""
    import sys

    limit = getattr(sys, "get_int_max_str_digits", lambda: 0)()
    return limit == 0 or abs(n).bit_length() <= 3 * (limit - 1)


def writable(e: Expr) -> bool:
    """May ``e`` be WRITTEN (its text, ``_repr_inner``)? Every integer literal of it - a caller's too, the
    exponent ``2^20000`` written as a number - stays within the interpreter's integer-to-string limit
    (correction round 5, KP K-r24: THE literal budget is checked before every conversion, the written input
    included). Bit lengths only, on an explicit work list over children AND slots: it never raises and
    never recurses."""
    from jacopy.core.fields import edges  # noqa: WPS433 - the slot walk sits beside this module

    stack, seen = [e], set()
    while stack:
        node = stack.pop()
        if not isinstance(node, Expr) or id(node) in seen:
            continue
        seen.add(id(node))
        if isinstance(node, Integer):
            if not _str_fits(node.value):
                return False
            continue
        if isinstance(node, Rational):
            if not (_str_fits(node.p) and _str_fits(node.q)):
                return False
            continue
        try:
            stack.extend(edges(node))
        except Exception as exc:  # noqa: BLE001 - a failing slot accessor holds nothing we can see
            from jacopy.proof.expansion import caller_interrupt  # noqa: WPS433 - the caller's interrupt passes

            if caller_interrupt(exc):
                raise
            stack.extend(node.children)
    return True


def written(e: Expr) -> str:
    """The text of ``e`` where it is :func:`writable`; else a description that converts no literal (an
    unwritable literal never turns a judgment into an uncaught error)."""
    if writable(e):
        return e._repr_inner()
    return "an expression holding an integer literal over the interpreter's integer-to-string limit"


def _within_budget(b: Fraction, n: int) -> bool:
    """``b^n`` (an integer ``n``) stays under :data:`BUDGET_BITS` bits (numerator and denominator)."""
    bits = max(abs(b.numerator).bit_length(), b.denominator.bit_length())
    return bits * abs(n) <= BUDGET_BITS


def exact_root(v: Fraction, q: int) -> Optional[Fraction]:
    """The exact ``q``-th root of ``v`` (``q ≥ 1``) when it is rational, else
    ``None``: the real root — for an odd ``q`` of a negative ``v`` too
    (``(−8)^(1/3) = −2``); for an even ``q`` of a negative ``v`` there is none
    (the caller decides that it is undefined, not merely irrational). A root
    degree above :data:`BUDGET_ROOT_DEGREE` is not attempted (``None``; the
    caller reads the budget)."""
    if q == 1:
        return v
    if q > BUDGET_ROOT_DEGREE:
        return None
    if v < 0:
        if q % 2 == 0:
            return None
        r = exact_root(-v, q)
        return None if r is None else -r

    def iroot(n: int) -> Optional[int]:
        if n in (0, 1):
            return n
        # integer q-th root by bisection, then checked exactly
        lo, hi = 0, 1
        while hi ** q <= n:
            hi *= 2
        while lo < hi:
            mid = (lo + hi) // 2
            if mid ** q < n:
                lo = mid + 1
            else:
                hi = mid
        return lo if lo ** q == n else None

    p, d = iroot(v.numerator), iroot(v.denominator)
    if p is None or d is None:
        return None
    return Fraction(p, d)


def _power_value(b: Fraction, e: Fraction) -> Reading:
    """``b^e`` of two exact numerals: exact, undefined or unevaluated."""
    if e.denominator == 1:
        n = int(e)
        if b == 0 and n < 0:
            return Reading("undefined", why="the inverse of the numeral 0")
        if b == 0 and n == 0:
            return Reading("exact", Fraction(1))  # 0^0 = 1 (lead decision, K4 K-1)
        if abs(b) == 1:
            return Reading("exact", b ** (n % 2) if b < 0 else Fraction(1))
        if not _within_budget(b, n):
            return _BUDGET
        return Reading("exact", b ** n)
    if b == 0:
        if e > 0:
            return Reading("exact", Fraction(0))  # 0^(p/q) = 0
        return Reading("undefined", why="a negative power of the numeral 0")
    if b < 0 and e.denominator % 2 == 0:
        return Reading("undefined", why="an even root of a negative numeral")
    if e.denominator > BUDGET_ROOT_DEGREE or not _within_budget(b, e.numerator):
        return _BUDGET
    root = exact_root(b, e.denominator)
    if root is None:
        return _IRRATIONAL
    return Reading("exact", root ** e.numerator)


def _iroot_floor(n: int, q: int) -> int:
    """``floor(n^(1/q))`` for ``n ≥ 0``."""
    if n < 2:
        return n
    lo, hi = 0, 1
    while hi ** q <= n:
        hi *= 2
    while lo < hi - 1:
        mid = (lo + hi) // 2
        if mid ** q <= n:
            lo = mid
        else:
            hi = mid
    return lo


def _root_bounds(x: Fraction, q: int, scale: int):
    """Rational bounds ``lo ≤ x^(1/q) ≤ hi`` of width ``1/scale`` (the real root; ``x < 0`` needs an odd ``q``)."""
    if x < 0:
        lo, hi = _root_bounds(-x, q, scale)
        return -hi, -lo
    n = (x * scale ** q).numerator // (x * scale ** q).denominator  # floor(x·scale^q)
    r = _iroot_floor(n, q)
    lo = Fraction(r, scale)
    hi = lo if lo ** q == x else Fraction(r + 1, scale)
    return lo, hi


def _pow_bounds(lo: Fraction, hi: Fraction, p: int):
    """Bounds of ``x^p`` for an integer ``p`` over ``[lo, hi]``; ``None`` when ``p < 0`` and the interval holds 0."""
    if p == 0:
        return Fraction(1), Fraction(1)
    if p < 0 and lo <= 0 <= hi:
        return None
    ends = [lo ** p, hi ** p]
    if p > 0 and p % 2 == 0 and lo < 0 < hi:
        ends.append(Fraction(0))
    return min(ends), max(ends)


def numeral_bounds(e: Expr, digits: int):
    """Rational bounds ``(lo, hi)`` of the closed numeral ``e`` by interval
    arithmetic with roots to ``digits`` decimal digits, or ``None`` when ``e``
    is no closed numeral, is undefined, or an interval holding 0 is raised to
    a negative power (nothing can be said). Children before parents on an
    explicit work list."""
    if not isinstance(e, Expr):
        raise TypeError("numeral_bounds expects an Expr")
    scale = 10 ** digits
    bounds: dict = {}
    stack = [(e, False)]
    while stack:
        node, expanded = stack.pop()
        if id(node) in bounds:
            continue
        t = type(node)
        if t is Integer:
            v = Fraction(node.value)
            bounds[id(node)] = (v, v)
            continue
        if t is Rational:
            v = Fraction(node.p, node.q)
            bounds[id(node)] = (v, v)
            continue
        if not any(t is c for c in _NUMERAL_CLASSES):  # by identity, as numeral_value (MERGE-F26-OC)
            return None
        if not expanded:
            stack.append((node, True))
            stack.extend((c, False) for c in node.children)
            continue
        kids = [bounds[id(c)] for c in node.children]
        if any(k is None for k in kids):
            bounds[id(node)] = None
            continue
        if t is Neg:
            lo, hi = kids[0]
            bounds[id(node)] = (-hi, -lo)
        elif t is Sum:
            bounds[id(node)] = (sum(k[0] for k in kids), sum(k[1] for k in kids))
        elif t is Product:
            lo, hi = Fraction(1), Fraction(1)
            for klo, khi in kids:
                ends = [lo * klo, lo * khi, hi * klo, hi * khi]
                lo, hi = min(ends), max(ends)
            bounds[id(node)] = (lo, hi)
        else:  # Power: the exponent must be an exact rational (an irrational exponent: no bounds here)
            (blo, bhi), (elo, ehi) = kids
            if elo != ehi:
                bounds[id(node)] = None
                continue
            ex = elo
            widest = max(abs(blo), abs(bhi), Fraction(1))
            if ex.denominator > BUDGET_ROOT_DEGREE or ex.denominator * digits * 4 > BUDGET_BITS \
                    or not _within_budget(widest, ex.numerator):
                return None  # over THE size budget: no bounds, no sign (the reading says "budget")
            if ex.denominator == 1:
                bounds[id(node)] = _pow_bounds(blo, bhi, int(ex))
                continue
            q = ex.denominator
            if q % 2 == 0 and blo < 0:
                bounds[id(node)] = None  # an even root of an interval reaching below 0: undefined or unknown
                continue
            rlo, _ = _root_bounds(blo, q, scale)
            _, rhi = _root_bounds(bhi, q, scale)
            bounds[id(node)] = _pow_bounds(rlo, rhi, ex.numerator)
    return bounds[id(e)]


def _signed(e: Expr, reading: Reading) -> Reading:
    """The irrational reading with its sign proved by :func:`numeral_bounds` at increasing precision."""
    for digits in _PRECISIONS:
        bounds = numeral_bounds(e, digits)
        if bounds is None:
            return reading
        lo, hi = bounds
        if lo > 0:
            return Reading(reading.kind, None, reading.why, 1)
        if hi < 0:
            return Reading(reading.kind, None, reading.why, -1)
    return reading


def _caller_numeral(t) -> bool:
    """Is the class ``t`` a caller's NUMERAL: ``Integer`` or ``Rational`` in its MRO, nominally
    (:func:`jacopy.core.trust.is_nominal_class`; K-SAG F26 C, KC r2 K-2)?"""
    from jacopy.core.trust import is_nominal_class

    return is_nominal_class(t, (Integer, Rational))


def numeral_value(e: Expr) -> Reading:
    """THE numeral reading of ``e`` (module docstring).

    A closed arithmetic of the library's numeral nodes — :class:`Integer`,
    :class:`Rational`, :class:`Neg`, :class:`Sum`, :class:`Product`,
    :class:`Power` — is evaluated exactly; any other leaf makes the reading
    ``"symbolic"``; an undefined sub-numeral (``0^(−1)``) makes it
    ``"undefined"`` (an undefined value propagates: ``1 + 0^(−1)`` has no
    value); a closed numeral the exact arithmetic cannot decide
    (``2^(1/2)``) is ``"unevaluated"``. Children are read before parents on
    an explicit work list (no recursion)."""
    if not isinstance(e, Expr):
        raise TypeError("numeral_value expects an Expr")
    # post-order evaluation on an explicit stack: (node, expanded?)
    values: dict = {}
    stack = [(e, False)]
    while stack:
        node, expanded = stack.pop()
        if id(node) in values:
            continue
        t = type(node)
        if t is Integer:
            values[id(node)] = Reading("exact", Fraction(node.value))
            continue
        if t is Rational:
            values[id(node)] = Reading("exact", Fraction(node.p, node.q))
            continue
        if not any(t is c for c in _NUMERAL_CLASSES):  # by identity: a metaclass __eq__ never answers (KC r2 S-2)
            # a caller's NUMERAL (an Integer / Rational subclass) is not read (M-E); a caller's
            # COMPOUND (a Neg / Sum / Product / Power subclass) is an opaque non-numeral leaf: no value
            # is ever read from it, numeral children or not (K-SAG F26 C, KC r2 K-2: one invertibility
            # policy with every other caller node)
            values[id(node)] = _FOREIGN if _caller_numeral(t) else _SYMBOLIC
            continue
        if not expanded:
            stack.append((node, True))
            stack.extend((c, False) for c in node.children)
            continue
        kids = [values[id(c)] for c in node.children]
        bad = [k for k in kids if k.kind != "exact"]
        if bad:
            # an undefined child decides first (a value that does not exist is
            # not "unknown"), then a foreign node (the library does not read
            # it), then a symbol, then an irrational
            values[id(node)] = min(bad, key=_RANK)
            continue
        if t is Neg:
            values[id(node)] = Reading("exact", -kids[0].value)
        elif t is Sum:
            values[id(node)] = Reading("exact", sum((k.value for k in kids), Fraction(0)))
        elif t is Product:
            acc = Fraction(1)
            for k in kids:
                acc *= k.value
            values[id(node)] = Reading("exact", acc)
        else:  # Power
            values[id(node)] = _power_value(kids[0].value, kids[1].value)
    out = values[id(e)]
    if out.kind == "exact":
        return Reading("exact", out.value, "", (out.value > 0) - (out.value < 0))
    if out.kind == "unevaluated" and out.why == "irrational":
        # a closed irrational: its sign by interval arithmetic (S-B); an even root of an interval reaching
        # below 0 or a negative power of an interval holding 0 is left unsigned (nothing is recorded about it)
        signed = _signed(e, out)
        if signed.sign is None:
            return _undefined_by_bounds(e) or signed
        return signed
    return out


def _undefined_by_bounds(e: Expr) -> Optional[Reading]:
    """A closed irrational shown undefined by bounds: the even root of a numeral proved negative, or a negative
    power of a numeral proved 0 (exact zero is read exactly; this catches ``(−√2)^(1/2)``, ``0^(−√2)``)."""
    if type(e) is not Power:
        return None
    ev = numeral_value(e.exp)
    bv = numeral_value(e.base)
    if ev.kind == "exact" and ev.value.denominator % 2 == 0 and bv.sign == -1:
        return Reading("undefined", why="an even root of a negative numeral")
    if bv.kind == "exact" and bv.value == 0 and ev.sign == -1:
        return Reading("undefined", why="a negative power of the numeral 0")
    return None
