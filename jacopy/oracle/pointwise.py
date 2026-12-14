"""A pointwise scalar model (K-SAG F25-6 pilot P1, design section 7): the
oracle of the Power rewrites.

The polynomial oracle (:mod:`jacopy.oracle.values`, ``QQ[x]``) has no place for
a non-natural power. This model evaluates the SCALAR part of an expression —
function atoms, numerals, ``Sum`` / ``Product`` / ``Neg`` / ``Power``, a
vector field acting on a function ``X(f)`` — at rational points of one real
variable ``x``: a function is a polynomial in ``x`` the caller assigns (or a
random one), a vector field is ``c(x)·d/dx`` with a polynomial ``c``, a power
``b^(p/q)`` is the REAL power (``sgn(b)^p·|b|^(p/q)`` for an odd ``q``, the
lead decision Q1; for an even ``q`` undefined on a negative base; a negative
power of 0 undefined). The evaluation walks the JacoPy tree NODE BY NODE
(never a simplified SymPy expression: ``sqrt(b)² = b`` or ``f^(−1)·f = 1``
would hide the undefined point), and the derivative is the chain rule on the
tree: ``(b^e)' = e·b^(e−1)·b'`` with the real power's definedness at the
point (``|t|^(3/2)`` is differentiable at 0, ``t^(1/3)`` and ``√t`` are not).

Verdicts (:func:`compare`): ``AGREE`` (both sides defined and equal at every
point), ``DISAGREE`` (both defined, different somewhere),
``DEFINEDNESS_MISMATCH`` (one side undefined where the other is defined),
``BOTH_UNDEFINED`` (both undefined somewhere, equal wherever defined) and
``UNSUPPORTED`` (a node outside the model: never AGREE).

Not wired into :func:`jacopy.oracle.check_equal` in the pilot: the
soundness test of the Power rewrites (``tests/test_power_rule_soundness.py``)
is its only caller (lead decision Q6).
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import sympy

from jacopy.core.expr import Expr, Integer, Neg, Power, Product, Rational, Sum
from jacopy.oracle.values import Unsupported

__all__ = ["AGREE", "DISAGREE", "DEFINEDNESS_MISMATCH", "BOTH_UNDEFINED", "UNSUPPORTED", "Unsupported",
           "Model", "random_model", "value_at", "derivative_at", "compare", "x"]

AGREE = "AGREE"
DISAGREE = "DISAGREE"
DEFINEDNESS_MISMATCH = "DEFINEDNESS_MISMATCH"
BOTH_UNDEFINED = "BOTH_UNDEFINED"
UNSUPPORTED = "UNSUPPORTED"

#: the one real variable of the model
x = sympy.Symbol("x", real=True)


def _fraction(node: Expr) -> Optional[Fraction]:
    """The exact value of a closed numeral node, else ``None``. The oracle is
    independent of the library by design (``tests/test_oracle_independence.py``:
    only node classes are imported from the library), so it reads a numeral on
    its own rather than through :func:`jacopy.core.numeral.numeral_value`."""
    t = type(node)
    if t is Integer:
        return Fraction(node.value)
    if t is Rational:
        return Fraction(node.p, node.q)
    if t is Neg:
        v = _fraction(node.arg)
        return None if v is None else -v
    if t in (Sum, Product):
        vals = [_fraction(c) for c in node.children]
        if any(v is None for v in vals):
            return None
        acc = Fraction(0 if t is Sum else 1)
        for v in vals:
            acc = acc + v if t is Sum else acc * v
        return acc
    if t is Power:
        b, e = _fraction(node.base), _fraction(node.exp)
        if b is None or e is None or e.denominator != 1 or (b == 0 and e < 0):
            return None
        return b ** int(e)
    return None


@dataclass
class Model:
    """``functions``: function atom -> SymPy expression in :data:`x` (a polynomial);
    ``vectors``: vector-field atom -> coefficient ``c(x)`` of ``c·d/dx``;
    ``points``: the rational points both sides are evaluated at."""

    functions: Dict[Expr, sympy.Expr] = field(default_factory=dict)
    vectors: Dict[Expr, sympy.Expr] = field(default_factory=dict)
    points: Sequence[Fraction] = ()
    label: str = ""


def _poly(rng: random.Random, degree: int) -> sympy.Expr:
    coeffs = [sympy.Rational(rng.randint(-5, 5), rng.randint(1, 3)) for _ in range(degree + 1)]
    if all(c == 0 for c in coeffs):
        coeffs[-1] = sympy.Integer(1)
    return sum((c * x ** i for i, c in enumerate(coeffs)), sympy.Integer(0))


def random_model(functions: Iterable[Expr], vectors: Iterable[Expr] = (), *, seed: int = 0, points: int = 4,
                 positive: bool = False) -> Model:
    """Random polynomial assignments and random rational points. ``positive``
    makes every function a positive polynomial (``1 + p(x)²``): every
    condition ``f ≥ 0``, ``f > 0``, ``f ≠ 0`` holds."""
    rng = random.Random(seed)
    fs = {}
    for f in functions:
        p = _poly(rng, rng.randint(1, 2))
        fs[f] = 1 + p ** 2 if positive else p
    vs = {v: _poly(rng, rng.randint(0, 2)) for v in vectors}
    pts = [Fraction(rng.randint(-7, 7), rng.randint(1, 4)) for _ in range(points)]
    return Model(fs, vs, pts, label=f"random(seed={seed}{', positive' if positive else ''})")


def _at(poly: sympy.Expr, point: Fraction) -> sympy.Expr:
    return sympy.nsimplify(poly.subs(x, sympy.Rational(point.numerator, point.denominator)))


def real_power(b: sympy.Expr, e: Fraction) -> Optional[sympy.Expr]:
    """The REAL value of ``b^e`` for an exact real ``b`` (module docstring), ``None`` when undefined."""
    ex = sympy.Rational(e.numerator, e.denominator)
    if b == 0:
        if e < 0:
            return None  # a negative power of 0
        return sympy.Integer(1) if e == 0 else sympy.Integer(0)
    if e.denominator == 1:
        return b ** ex
    if e.denominator % 2 == 1:
        return sympy.sign(b) ** e.numerator * sympy.Abs(b) ** ex  # the real odd root (lead decision Q1)
    if b < 0:
        return None  # the even root of a negative number
    return b ** ex


def _exponent(p: Power) -> Fraction:
    v = _fraction(p.exp)
    if v is None:
        raise Unsupported("Power[exponent not a closed numeral]", (), "the pointwise model")
    return v


def value_at(e: Expr, model: Model, point: Fraction) -> Optional[sympy.Expr]:
    """The exact real value of ``e`` at ``x = point`` in ``model``, ``None``
    when undefined there; raises :class:`Unsupported` outside the model."""
    from jacopy.algebra.derivation import Act

    t = type(e)
    if t is Integer:
        return sympy.Integer(e.value)
    if t is Rational:
        return sympy.Rational(e.p, e.q)
    if e in model.functions:
        return _at(model.functions[e], point)
    if t is Neg:
        v = value_at(e.arg, model, point)
        return None if v is None else -v
    if t in (Sum, Product):
        vals = [value_at(c, model, point) for c in e.children]
        if any(v is None for v in vals):
            return None
        return sympy.Add(*vals) if t is Sum else sympy.Mul(*vals)
    if t is Power:
        ex = _exponent(e)
        b = value_at(e.base, model, point)
        return None if b is None else real_power(b, ex)
    if t is Act and e.op in model.vectors:
        d = derivative_at(e.arg, model, point)
        return None if d is None else _at(model.vectors[e.op], point) * d
    raise Unsupported(t.__name__, (), "outside the pointwise model")


def derivative_at(e: Expr, model: Model, point: Fraction) -> Optional[sympy.Expr]:
    """``d/dx`` of ``e`` at ``x = point`` by the chain rule on the tree (module
    docstring); ``None`` when ``e`` is undefined or not differentiable there."""
    from jacopy.algebra.derivation import Act

    t = type(e)
    if t in (Integer, Rational):
        return sympy.Integer(0)
    if e in model.functions:
        return _at(sympy.diff(model.functions[e], x), point)
    if t is Neg:
        d = derivative_at(e.arg, model, point)
        return None if d is None else -d
    if t is Sum:
        ds = [derivative_at(c, model, point) for c in e.children]
        return None if any(d is None for d in ds) else sympy.Add(*ds)
    if t is Product:
        vals = [value_at(c, model, point) for c in e.children]
        ds = [derivative_at(c, model, point) for c in e.children]
        if any(v is None for v in vals) or any(d is None for d in ds):
            return None
        total = sympy.Integer(0)
        for i, d in enumerate(ds):
            total += sympy.Mul(*[vals[j] if j != i else d for j in range(len(vals))])
        return total
    if t is Power:
        ex = _exponent(e)
        b, db = value_at(e.base, model, point), derivative_at(e.base, model, point)
        if b is None or db is None or real_power(b, ex) is None:
            return None
        if ex == 0:
            return sympy.Integer(0)
        if ex.denominator == 1 and ex > 0:
            return ex.numerator * b ** (ex.numerator - 1) * db
        # (b^e)' = e·b^(e−1)·b': the real power b^(e−1) must exist at the point (t^(1/3), √t at 0: no)
        if b != 0:
            lowered = real_power(b, ex - 1)
            return None if lowered is None else sympy.Rational(ex.numerator, ex.denominator) * lowered * db
        if db != 0:
            # a simple zero of the base: f^e ~ c·(x − x0) to the e: differentiable only for e > 1 (then 0),
            # and for an even root only on the side where f ≥ 0 (KP K-r6): no two-sided derivative
            return sympy.Integer(0) if ex > 1 and ex.denominator % 2 == 1 else None
        if b == 0 and db == 0:
            # the base has a zero of order m ≥ 2 at the point: f ~ c·(x − x0)^m, so f^e ~ c^e·(x − x0)^(m·e)
            # (the real power); differentiable there with derivative 0 when m·e > 1, with derivative c^e
            # when m·e = 1 and m is odd (|x − x0| when m is even: not differentiable), not when m·e < 1
            # (KP K-6: |x|^(4/3) has derivative 0 at 0). Read off the polynomial model of the base.
            g = _symbolic(e.base, model)
            if g is None:
                return None
            x0 = sympy.Rational(point.numerator, point.denominator)
            degree = sympy.Poly(sympy.expand(g), x).degree()
            m, c = 0, None
            while m <= degree:
                d = sympy.diff(g, x, m).subs(x, x0)
                if d != 0:
                    c = d / sympy.factorial(m)
                    break
                m += 1
            if c is None:
                return sympy.Integer(0)  # the zero polynomial: f^e = 0 identically
            if ex.denominator % 2 == 0 and not (m % 2 == 0 and c > 0):
                # an even root: the real power exists where f ≥ 0 only; with f ~ c·(x − x0)^m that is a
                # one-sided neighbourhood (m odd) or the point alone (m even, c < 0) — no two-sided
                # derivative (KP K-r6: the model is honest about the domain, not only about the value)
                return None
            me = Fraction(m) * ex
            if me > 1:
                return sympy.Integer(0)
            if me == 1 and m % 2 == 1:
                return real_power(sympy.nsimplify(c), ex)
        return None
    if t is Act and e.op in model.vectors:
        # (c·g')' = c'·g' + c·g'' for a polynomial model of g: symbolic, exact
        g = _symbolic(e.arg, model)
        if g is None:
            raise Unsupported("Act[second derivative]", (), "a non-polynomial argument")
        c = model.vectors[e.op]
        return _at(sympy.diff(c * sympy.diff(g, x), x), point)
    raise Unsupported(t.__name__, (), "outside the pointwise model (derivative)")


def _symbolic(e: Expr, model: Model) -> Optional[sympy.Expr]:
    """The symbolic polynomial of ``e`` when it is built from functions and natural powers only."""
    t = type(e)
    if t is Integer:
        return sympy.Integer(e.value)
    if t is Rational:
        return sympy.Rational(e.p, e.q)
    if e in model.functions:
        return model.functions[e]
    if t is Neg:
        v = _symbolic(e.arg, model)
        return None if v is None else -v
    if t in (Sum, Product):
        vals = [_symbolic(c, model) for c in e.children]
        if any(v is None for v in vals):
            return None
        return sympy.Add(*vals) if t is Sum else sympy.Mul(*vals)
    if t is Power:
        ex = _exponent(e)
        b = _symbolic(e.base, model)
        if b is None or ex.denominator != 1 or ex < 0:
            return None
        return b ** ex.numerator
    return None


def compare(lhs: Expr, rhs: Expr, model: Model) -> Tuple[str, str]:
    """``(verdict, detail)`` of ``lhs = rhs`` in ``model`` at its points (module docstring)."""
    if not model.points:
        return UNSUPPORTED, "no points"
    both_undefined: List[Fraction] = []
    try:
        for p in model.points:
            lv, rv = value_at(lhs, model, p), value_at(rhs, model, p)
            if lv is None and rv is None:
                both_undefined.append(p)
                continue
            if lv is None or rv is None:
                side = "left" if lv is None else "right"
                return DEFINEDNESS_MISMATCH, f"the {side}-hand side is undefined at x = {p} ({model.label})"
            if sympy.simplify(lv - rv) != 0:
                return DISAGREE, f"{lv} != {rv} at x = {p} ({model.label})"
    except Unsupported as exc:
        return UNSUPPORTED, str(exc)
    if both_undefined:
        return BOTH_UNDEFINED, f"both sides undefined at x = {both_undefined[0]} ({model.label})"
    return AGREE, f"{len(model.points)} points ({model.label})"
