"""THE scalar polynomial judge (K-SAG F26-MEK item 5, K5-a).

The library's normal form keeps a product of natural powers as written
(``f^2`` stays ``f^2`` next to ``f·f``; ``(f + h)^2`` is not opened), so a
base whose normal form is a polynomial zero — ``f^2 − f·f``,
``(f + h)^2 − f^2 − 2fh − h^2``, ``X(f·f·f) − 3f^2·X(f)`` after the product
rule — was read "symbolic" by THE zero judgment and its inverse passed the
definedness gate. This module decides the zero (and the constant) of the
SCALAR POLYNOMIAL subclass within two budgets: it binds every natural power
up to :data:`EXPONENT_BUDGET` to the product it is, expands, and collects
monomials. It is complete only within those budgets: a larger power is an
opaque atom (``f^65 − f^64·f`` is not read as zero; ``f^64 − f^63·f`` is),
and an expansion over :data:`MONOMIAL_BUDGET` monomials gives no answer.

Class (anything else: no answer):

* the library's numerals (:class:`~jacopy.core.expr.Integer`,
  :class:`~jacopy.core.expr.Rational`), ``Neg``, ``Sum``, ``Product`` and
  ``Power`` with a natural exponent ``1 … EXPONENT_BUDGET`` (``b^n`` is the
  ``n``-fold product), over
* ATOMS: any other node that is a library object all the way down
  (:func:`~jacopy.core.trust.library_rewrite_allowed`), that THE typing reads
  as a scalar (a function; :func:`~jacopy.central.objects.kind.kind_of`) and
  that is a VALUE — the full definedness judgment the canonical form's
  cancellation asks (:func:`jacopy.algorithms.canonicalize.is_value`: THE
  prove gate lets ``a = a`` run), in the registry the judge is asked with.

An atom is an opaque indeterminate (``X(f)``, ``ι_X a``, ``f^(−1)``,
``g(u, v)``): a polynomial that is the zero polynomial in its atoms is zero
in every commutative ring, whatever relations the atoms satisfy — so the
answer "zero" is sound. When an atom may not move past another (THE order
judgment, :func:`~jacopy.central.calculus.scalars.order_movable`, does not
say DEFINED: a ``NonCommuting`` declaration), the expansion is done in the
FREE associative algebra instead (a monomial is a word; no factor passes
another): zero there is zero in every associative algebra. A product with a
factor that is no function (an operator: ``f·X − X·f`` is a composition; a
form: the wedge is graded commutative) is out of the class, and so is a
negative or fractional power (it stays an opaque atom when it is a value).

The judge never says "nonzero": a nonzero polynomial may still vanish by a
relation among its atoms. Its answers are the zero polynomial, a constant
polynomial (a number), or nothing. The expansion is exponential in the
worst case: more than :data:`MONOMIAL_BUDGET` monomials is no answer (the
caller then keeps its own reading: the base is assumed nonzero and the
assumption recorded).

Asked by THE library zero judgment (:func:`jacopy.proof.result.library_reading`,
on the base's normal form) and by :func:`jacopy.proof.result.prove`'s final
comparison of two normal forms (K5-b): one judge, one answer.
"""

from __future__ import annotations

from fractions import Fraction
from typing import Optional

from jacopy.core.expr import Expr, Integer, Neg, Power, Product, Rational, Sum
from jacopy.core.numeral import Reading, numeral_value

__all__ = ["EXPONENT_BUDGET", "MONOMIAL_BUDGET", "polynomial_reading", "is_zero_polynomial"]

#: the most monomials an expansion may hold (an expansion over it is no answer)
MONOMIAL_BUDGET = 4096
#: the largest natural exponent expanded into its product (a larger one is an opaque atom when it is a value)
EXPONENT_BUDGET = 64

_COMMUTING, _ORDERED = "commuting", "ordered"


def _atom_class(e: Expr, registry) -> Optional[str]:
    """``"commuting"`` / ``"ordered"`` for an atom of the class (module docstring), else ``None``. Asked inside
    the registry context of ``registry`` (:func:`polynomial_reading`)."""
    from jacopy.algorithms.canonicalize import is_value  # noqa: WPS433 - the judges sit above this module
    from jacopy.central.calculus.scalars import order_movable  # noqa: WPS433
    from jacopy.central.objects.kind import _scalar_kind, kind_of  # noqa: WPS433
    from jacopy.core.trust import library_rewrite_allowed  # noqa: WPS433
    from jacopy.proof.judgment import Status  # noqa: WPS433

    if not library_rewrite_allowed(e, deep=True):
        return None  # a caller's node anywhere below: not read
    k = kind_of(e, registry)
    if not (k.known and _scalar_kind(k)):
        return None  # an operator, a form, a vector, an untyped or ill-typed node: no pointwise product
    if not is_value(e):
        return None  # not a value (undefined, ill-typed, untyped): THE canonical form does not cancel it either
    return _COMMUTING if order_movable(e, registry).status is Status.DEFINED else _ORDERED


class _Expansion:
    """One expansion: the atoms met (by THE identity key, never a caller's ``__eq__``) and their classes."""

    def __init__(self, registry) -> None:
        self.registry = registry
        self.atoms: dict = {}

    def atom(self, e: Expr):
        """The key of the atom ``e``, or ``None`` when ``e`` is no atom of the class."""
        from jacopy.core.trust import identity_key  # noqa: WPS433

        key = identity_key(e)
        if key not in self.atoms:
            self.atoms[key] = _atom_class(e, self.registry)
        return key if self.atoms[key] is not None else None

    def ordered(self) -> bool:
        return any(v == _ORDERED for v in self.atoms.values())


def _natural(e: Power) -> Optional[int]:
    """The exponent of ``e`` when it is a natural number the judge expands, else ``None``."""
    r = numeral_value(e.exp)
    if r.kind == "exact" and r.value.denominator == 1 and 1 <= r.value <= EXPONENT_BUDGET:
        return int(r.value)
    return None


def _add(p: dict, q: dict) -> dict:
    out = dict(p)
    for m, c in q.items():
        c2 = out.get(m, 0) + c
        if c2:
            out[m] = c2
        else:
            out.pop(m, None)
    return out


def _times(p: Optional[dict], q: Optional[dict], words: bool) -> Optional[dict]:
    """The product of two polynomials: commuting atoms (a monomial: ``frozenset((atom key, exponent))``) or, with
    ``words``, the FREE associative algebra (a monomial: a tuple of atom keys). ``None`` (no answer) in, or more
    than :data:`MONOMIAL_BUDGET` monomials out, is ``None``."""
    if p is None or q is None:
        return None
    out: dict = {}
    for m1, c1 in p.items():
        for m2, c2 in q.items():
            if words:
                m = m1 + m2
            else:
                d = dict(m1)
                for a, n in m2:
                    d[a] = d.get(a, 0) + n
                m = frozenset(d.items())
            c = out.get(m, 0) + c1 * c2
            if c:
                out[m] = c
            else:
                out.pop(m, None)
        if len(out) > MONOMIAL_BUDGET:
            return None
    return out


def _expand(e: Expr, x: _Expansion, words: bool) -> Optional[dict]:
    """The polynomial of ``e`` (monomial → coefficient) in its atoms — ``words``: in the free associative
    algebra — or ``None`` (out of the class, over the budget)."""
    unit = () if words else frozenset()
    t = type(e)
    if t is Integer or t is Rational:
        r = numeral_value(e)
        if r.kind != "exact":
            return None
        return {unit: r.value} if r.value else {}
    if t is Neg:
        p = _expand(e.arg, x, words)
        return None if p is None else {m: -c for m, c in p.items()}
    if t is Sum:
        out: dict = {}
        for c in e.children:
            p = _expand(c, x, words)
            if p is None:
                return None
            out = _add(out, p)
        return out
    if t is Product:
        out = {unit: Fraction(1)}
        for c in e.children:
            # every factor is expanded (its atoms judged) even after a zero one: 0·a with a no value is no zero
            out = _times(out, _expand(c, x, words), words)
            if out is None:
                return None
        return out
    if t is Power:
        n = _natural(e)
        if n is not None:
            base = _expand(e.base, x, words)
            out = {unit: Fraction(1)}
            for _ in range(n):
                out = _times(out, base, words)
                if out is None:
                    return None
            return out
    key = x.atom(e)
    if key is None:
        return None
    return {((key,) if words else frozenset({(key, 1)})): Fraction(1)}


def _polynomial(e: Expr, registry) -> Optional[dict]:
    """The polynomial of ``e`` (commuting atoms, else words in the free associative algebra), or ``None``."""
    if not isinstance(e, Expr):
        return None
    from jacopy.errors import JacoPyError  # noqa: WPS433
    from jacopy.proof.registry_facts import registry_context  # noqa: WPS433

    x = _Expansion(registry)
    try:
        with registry_context(registry):
            p = _expand(e, x, words=False)
            if p is not None and x.ordered():
                p = _expand(e, x, words=True)
    except (RecursionError, JacoPyError):
        return None  # too deep, or a documented refusal of a judgment it asked: no answer
    return p


def polynomial_reading(e: Expr, registry=None) -> Optional[Reading]:
    """THE scalar polynomial judge (module docstring), asked in ``registry``: an
    ``"exact"`` :class:`~jacopy.core.numeral.Reading` when ``e`` is in the class
    and its polynomial is constant — ``0`` for the zero polynomial — tagged
    ``why="zero polynomial"`` / ``"constant polynomial"``; ``None`` otherwise
    (out of the class, over the budget, or a polynomial that is not constant:
    never "nonzero")."""
    p = _polynomial(e, registry)
    if p is None:
        return None
    if not p:
        return Reading("exact", Fraction(0), why="zero polynomial")
    if len(p) == 1:
        (m, c), = p.items()
        if not m:
            return Reading("exact", Fraction(c), why="constant polynomial")
    return None


def is_zero_polynomial(e: Expr, registry=None) -> bool:
    """``e`` is in the class and its polynomial is the zero polynomial."""
    r = polynomial_reading(e, registry)
    return r is not None and r.value == 0
