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

__all__ = ["Reading", "numeral_value", "exact_root"]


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
      ``"irrational"`` or ``"foreign node"``.
    """

    kind: Literal["exact", "symbolic", "undefined", "unevaluated"]
    value: Optional[Fraction] = None
    why: str = ""

    @property
    def exact(self) -> bool:
        return self.kind == "exact"


_SYMBOLIC = Reading("symbolic")
_FOREIGN = Reading("unevaluated", why="foreign node")
_NUMERAL_CLASSES = (Integer, Rational, Neg, Sum, Product, Power)


def _RANK(r: Reading) -> int:  # noqa: N802 - a key function
    if r.kind == "undefined":
        return 0
    if r.kind == "unevaluated" and r.why == "foreign node":
        return 1
    if r.kind == "symbolic":
        return 2
    return 3


def exact_root(v: Fraction, q: int) -> Optional[Fraction]:
    """The exact ``q``-th root of ``v`` (``q ≥ 1``) when it is rational, else
    ``None``: the real root — for an odd ``q`` of a negative ``v`` too
    (``(−8)^(1/3) = −2``); for an even ``q`` of a negative ``v`` there is none
    (the caller decides that it is undefined, not merely irrational)."""
    if q == 1:
        return v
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
        return Reading("exact", b ** n)
    if b == 0:
        if e > 0:
            return Reading("exact", Fraction(0))  # 0^(p/q) = 0
        return Reading("undefined", why="a negative power of the numeral 0")
    if b < 0 and e.denominator % 2 == 0:
        return Reading("undefined", why="an even root of a negative numeral")
    root = exact_root(b, e.denominator)
    if root is None:
        return Reading("unevaluated", why="irrational")
    return Reading("exact", root ** e.numerator)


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
        if t not in _NUMERAL_CLASSES:
            values[id(node)] = _FOREIGN if isinstance(node, _NUMERAL_CLASSES) else _SYMBOLIC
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
    return values[id(e)]
