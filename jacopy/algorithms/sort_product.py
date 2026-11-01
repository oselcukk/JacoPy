"""
Graded-commutative sorting of Product factors.

A :class:`Product` in the core layer is non-commutative, factor order is
preserved verbatim. Many proofs need the *graded-commutative* reading
instead: adjacent factors may be swapped, each swap producing a Koszul
sign ``(-1)^{|a||b|}``. :func:`sort_product` performs that re-ordering
and returns the accumulated sign as a :class:`Degree` polynomial so the
caller can inspect it (even when the sign is symbolic like
``(-1)^{|α||β|}``).

Every factor must be registered as :class:`Scalar` or :class:`Graded`
(:func:`~jacopy.central.calculus.scalars.is_real_constant` decides the
former). Scalars (ℝ-constants by contract) sort to the front and contribute no
sign: an ℝ-constant commutes with every ℝ-linear operator, a
:class:`NonCommuting` one included. Graded factors sort by a stable
structural key and contribute ``|a||b|`` per swap. Unclassified factors
raise :class:`~jacopy.errors.UngradedFactorError` (a ``ValueError``); the fix is to declare their grading, not to
silently paper over the missing information.

The sign is returned as a *polynomial in the degree variables*. Call
:meth:`Degree.parity` to collapse to ``0``/``1`` when the parity is
decidable; use :func:`apply_sign` to fold a decidable sign into an
:class:`Expr` directly. When the parity is symbolic, as in
Schouten/Courant Jacobi proofs, the Degree polynomial is the right
thing to keep.
"""

from __future__ import annotations

from typing import List, Tuple

from jacopy.algebra.derivation import Derivation
from jacopy.core.expr import Expr, Integer, Neg, Product, Rational
from jacopy.core.trust import library_instance  # THE operand class test (K-SAG F26 C, KC S-2 / M-2)
from jacopy.core.properties import (
    AntiCommuting,
    Graded,
    GradedCommutative,
    NonCommuting,
)
from jacopy.core.registry import PropertyRegistry, order_properties
from jacopy.core.symbolic_degree import Degree


# --------------------------------------------------------------------- #
# Classification helpers                                                 #
# --------------------------------------------------------------------- #


def _peel_neg(factor: Expr) -> Tuple[Expr, int]:
    """Strip leading :class:`Neg` wrappers, returning ``(inner, parity)``.

    A :class:`Neg` node has the same degree as its argument and the same
    commutativity behaviour, it is a pure scalar sign in front of the
    factor. Pulling it out lets the rest of :func:`sort_product` run on
    the bare factor (which the registry knows how to grade) and fold the
    accumulated sign back into the Koszul exponent at the end. Double
    negations simply cancel their parity contribution.
    """
    parity = 0
    while library_instance(factor, Neg):
        parity ^= 1
        factor = factor.arg
    return factor, parity


def _explode_factor(factor: Expr) -> Tuple[List[Expr], int]:
    """Return ``(flat_factors, parity)`` for a factor appearing under a Product.

    Peels any :class:`Neg` layers and splices an inner :class:`Product`
    into the surrounding factor list. The ordinary :mod:`flatten` pass
    merges nested :class:`Product` nodes only when they appear
    directly; a :class:`Neg` between the outer and inner product acts
    as a barrier that flatten leaves alone. :func:`sort_product` needs
    to see bare factors for registry lookup, so we handle the
    flatten-through-Neg case here inline, recursing through both
    sides until every emitted factor is a non-Product, non-Neg atom
    (or at worst a composite node that the registry has explicitly
    graded).
    """
    inner, parity = _peel_neg(factor)
    if not library_instance(inner, Product):
        return ([inner], parity)
    result: List[Expr] = []
    for child in inner.children:
        sub_factors, sub_parity = _explode_factor(child)
        result.extend(sub_factors)
        parity ^= sub_parity
    return (result, parity)


_IS_REAL_CONSTANT = None


def _is_real_constant(factor: Expr, registry: PropertyRegistry) -> bool:
    """The Scalar contract's ℝ-constant — THE predicate
    :func:`~jacopy.central.calculus.scalars.is_real_constant` (a numeral
    or a certified Scalar atom), resolved once: the only factors that
    swap past ANYTHING (operators included) and the only ones that are
    degree 0 without a Graded declaration."""
    global _IS_REAL_CONSTANT
    if _IS_REAL_CONSTANT is None:
        from jacopy.central.calculus.scalars import is_real_constant  # noqa: WPS433

        _IS_REAL_CONSTANT = is_real_constant
    return _IS_REAL_CONSTANT(factor, registry)


def _degree_of(factor: Expr, registry: PropertyRegistry) -> Degree:
    """Return the grading of ``factor``, or raise if unclassified.

    Scalars have degree ``0``; :class:`Graded` factors carry their own
    Degree. A :class:`Derivation` used as an operator factor carries
    its grading intrinsically. Compound factors that aren't directly
    registered, ``Act(d, f)``, ``Act(ι_X, ω)``, nested ``Product``
    operator chains, ``Pairing``, ``BracketApply``, delegate to
    :func:`jacopy.algebra.derivation.degree_of`, which walks the tree
    and resolves ``|Act(D, x)| = |D| + |x|`` and friends. Anything
    that still can't be classified raises with a hint about the
    missing declaration.
    """
    # THE degree law (one source, K1-8): the algebra-layer walker
    # (own degree of a Derivation / graded atom, Act / Product / Neg /
    # Power / Pairing / BracketApply recursion, registry constants and
    # Graded declarations); only the error text is the sorter's
    from jacopy.algebra.derivation import degree_of
    from jacopy.errors import UngradedFactorError

    try:
        degree = degree_of(factor, registry)
        if degree is None:
            # an ill-typed value has no degree (THE degree law refuses a mismatch):
            # it stops commutation like an undeclared one, never a default parity
            raise ValueError("no degree")
        return degree
    except ValueError:
        raise UngradedFactorError(
            f"Factor {factor!r} is neither Scalar nor Graded; "
            f"declare its grading before sorting"
        ) from None


def _factor_key(
    factor: Expr, registry: PropertyRegistry, constants=None, cache=None
) -> Tuple[int, tuple]:
    """Ordering key: ℝ-constants first (bucket 0, the SAME predicate as
    the free swap — :func:`_is_real_constant`), then THE structural
    order (:func:`jacopy.core.order.structural_key`: consistent with
    ``==``, names decide last; K1-10). ``cache`` maps ``id(factor)`` to
    its key within one sort."""
    from jacopy.core.order import structural_key

    if cache is not None:
        hit = cache.get(id(factor))
        if hit is not None:
            return hit[1]
    if constants is None:
        const = _is_real_constant(factor, registry)
    else:
        const = factor in constants
    key = (0 if const else 1, structural_key(factor))
    if cache is not None:
        cache[id(factor)] = (factor, key)  # the factor stays alive: its id is not reused
    return key


def _should_swap(
    a: Expr, b: Expr, registry: PropertyRegistry, constants=None, cache=None
) -> bool:
    return _factor_key(a, registry, constants, cache) > _factor_key(b, registry, constants, cache)


def _swap_behavior(
    a: Expr, b: Expr, registry: PropertyRegistry, constants=None
) -> Tuple[bool, Degree]:
    """Return ``(can_swap, sign_exp_delta)`` for adjacent ``a``, ``b``.

    The commutativity law between the pair governs whether the swap is
    permitted and, if so, the Koszul exponent it contributes:

    * Either factor is an ℝ-CONSTANT (a numeral or a Scalar atom,
      :func:`~jacopy.central.calculus.scalars.is_real_constant`),
      free swap, no sign — checked FIRST: a constant commutes with
      every ℝ-linear operator, also a :class:`NonCommuting` one (the
      contract Scalar = ℝ-constant; ``D∘c = c∘D + D(c) =
      c∘D``, consistent with :func:`product_rule` killing ``D(c)``).
    * Either factor carries :class:`NonCommuting`, swap forbidden.
    * Both carry :class:`AntiCommuting`, swap produces a flat ``-1``
      (parity delta ``1``).
    * Both carry :class:`GradedCommutative`, swap produces
      ``(-1)^{|a||b|}``.
    * Either factor is not a certified graded VALUE
      (:func:`_swap_class`: a Derivation, a commutator, a vector /
      multivector, a vector applied to a vector, …) with no explicit
      marker pair above: swap FORBIDDEN. A Product of
      operators is a composition, and composition is not governed by
      the Koszul rule — degree alone would silently "prove"
      ``X∘Y = Y∘X`` for degree-0 operators. Order is preserved;
      commutativity must be opted
      into via the markers.
    * Both plain :class:`Graded` VALUES (forms, functions,
      multivectors — the implicit Koszul default), swap produces
      ``(-1)^{|a||b|}``.
    """
    order = order_properties()
    if registry.hides(a, order) or registry.hides(b, order):
        # a factor whose ORDER declarations (what it is, whether it commutes) are
        # hidden by the visibility filters (strict mode, axioms()): no default
        # ("functions commute") stands in for the hidden declaration — it is never
        # moved (K-SAG F25-4 T5); a hidden declaration of another type (Closed)
        # changes nothing here (F25G4 K4 M-1)
        return (False, Degree.const(0))
    if constants is None:
        a_const = _is_real_constant(a, registry)
        b_const = _is_real_constant(b, registry)
    else:  # classified once per factor by sort_product
        a_const, b_const = a in constants, b in constants
    if a_const or b_const:
        return (True, Degree.const(0))
    if registry.has(a, NonCommuting) or registry.has(b, NonCommuting):
        return (False, Degree.const(0))
    if registry.has(a, AntiCommuting) and registry.has(b, AntiCommuting):
        return (True, Degree.const(1))
    if registry.has(a, GradedCommutative) and registry.has(b, GradedCommutative):
        return (True, _degree_of(a, registry) * _degree_of(b, registry))
    ca, cb = _swap_class(a, registry), _swap_class(b, registry)
    if "op" in (ca, cb):
        # Operator composition (a Derivation, a commutator, a vector
        # field, a vector applied to a vector, …): no implicit
        # commutativity — only certified VALUES swap.
        return (False, Degree.const(0))
    if "scalar" in (ca, cb):
        return (True, Degree.const(0))  # a C∞ function commutes with values
    if ca == "value" and cb == "value":
        # Implicit default: both Graded VALUES → Koszul. The sign reads
        # THE degree law, which grades a typed value by THE typing
        # (degree_of → kind_of; K-SAG F25G3 T1 S-1): the "value" class
        # and the sign come from one degree source.
        return (True, _degree_of(a, registry) * _degree_of(b, registry))
    # a multivector-type element next to another non-scalar: the
    # Product reading (wedge vs composition) and the grading are not
    # certified — keep the order.
    return (False, Degree.const(0))


def _swap_class(e: Expr, registry: PropertyRegistry) -> str:
    """Default-reject classification for the implicit swap:
    ``scalar`` (kind_of function/zero), ``value``
    (a form, or an untyped vector-free value such as ``D(x)`` for a
    declared ``Graded`` x), ``elem`` (a multivector-type element with a
    certified exterior degree, e.g. ``d̃X``), else ``op`` — vectors
    and commutators read as operators in a Product, so they never
    move."""
    from jacopy.central.objects.kind import (  # noqa: WPS433
        has_vector_content,
        kind_of,
        wedge_factor_degree,
    )

    k = kind_of(e, registry).kind
    if k in ("function", "zero"):
        return "scalar"
    if k == "form":
        return "value"
    if k == "multivector":
        return "elem"
    if k != "unknown":
        return "op"  # vector, operator, tensor, mismatch
    if _has_operator_content(e):
        if has_vector_content(e, registry):
            try:
                wedge_factor_degree(e, registry)
                return "elem"
            except ValueError:
                return "op"
        return "op"
    return "value"


def _has_operator_content(e: Expr) -> bool:
    from jacopy.algebra.commutator import Commutator
    from jacopy.algebra.derivation import Act

    if isinstance(e, (Derivation, Commutator)):
        return True
    if isinstance(e, Act):
        return _has_operator_content(e.arg)  # the op slot is an application
    return any(_has_operator_content(c) for c in e.children)


# --------------------------------------------------------------------- #
# Public API                                                             #
# --------------------------------------------------------------------- #


def _opaque_factors_movable(factors, registry: PropertyRegistry) -> bool:
    """May the sort move the factors that hold a caller's COMPOUND (a node
    that is not the library's, :func:`jacopy.core.trust.library_node`, and
    not an atom: ``MySum(f2, g2)``, ``MyNeg(f2)``)? The sort carries such a
    compound as one opaque term, but its ORDER profile is its content's
    (K-SAG F26 C, KC r2 S-3): the factor is not moved — the product is left
    unchanged — when a node of its tree is declared ``NonCommuting`` /
    ``AntiCommuting`` (a conflicting function declaration included) or has
    its order declarations hidden (THE reading of
    :func:`jacopy.central.calculus.scalars._declared_noncommuting`, lane O's
    order profile at the merge), or when an edge of its tree cannot be read.
    When it may move, the absence of those declarations on its library
    leaves is read TRACKED: the step records what the move rests on."""
    return all(_opaque_factor_movable(f, registry) for f in factors)


def _opaque_factor_movable(f: Expr, registry: PropertyRegistry) -> bool:
    """:func:`_opaque_factors_movable` for one factor ``f``."""
    from jacopy.central.calculus.scalars import _declared_noncommuting  # noqa: WPS433 - THE order reading
    from jacopy.core.expr import Atom
    from jacopy.core.fields import edges
    from jacopy.core.trust import library_node

    stack, seen, leaves, holds_caller_compound = [f], {}, [], False
    while stack:
        n = stack.pop()
        if not isinstance(n, Expr) or seen.get(id(n)) is n:
            continue
        seen[id(n)] = n
        if not library_node(n) and not isinstance(n, Atom):
            holds_caller_compound = True
        try:
            kids = edges(n)
        except Exception:  # noqa: BLE001 - an unreadable edge: its order profile is not known
            return False
        if not kids and not isinstance(n, (Integer, Rational)):
            leaves.append(n)
        stack.extend(kids)
    if holds_caller_compound:
        if _declared_noncommuting(f, registry):
            return False
        # read TRACKED (the library leaves first, then the compound nodes): a refusal moves nothing; a
        # move rests on these absences, and its step records them
        leaf_ids = {id(x) for x in leaves}
        inner = [n for n in seen.values() if id(n) not in leaf_ids and not isinstance(n, (Integer, Rational))]
        if any(registry.has(n, NonCommuting) or registry.has(n, AntiCommuting) for n in leaves + inner):
            return False
    return True


def sort_product(
    expr: Expr, registry: PropertyRegistry
) -> Tuple[Expr, Degree]:
    """Sort a Product's factors into canonical order with a Koszul sign.

    Returns ``(sorted_expr, sign_exponent)``. The sign is the exponent
    of ``-1``, held as a :class:`Degree` polynomial so symbolic cases
    like ``|α|*|β|`` survive intact.

    Non-:class:`Product` inputs pass through unchanged with exponent
    ``0``. Single-factor products collapse to the lone factor. Two equal
    adjacent factors with an odd self-swap sign (``a·a`` for a 1-form)
    make the product ``Integer(0)``.

    A caller's subclass of ``Product``, or a product whose factors (read
    through ``Neg`` / ``Product``) hold a caller's subclass of a concrete
    library class, passes through unchanged with exponent ``0`` (THE gate
    :func:`jacopy.core.trust.library_rewrite_allowed`, K-SAG F26 C).
    """
    if not library_instance(expr, Product):
        return (expr, Degree.const(0))
    from jacopy.core.trust import library_rewrite_allowed  # noqa: WPS433

    if not library_rewrite_allowed(expr):
        return (expr, Degree.const(0))

    raw_factors: List[Expr] = list(expr.children)
    # Peel off any :class:`Neg` wrappers and splice nested
    # :class:`Product` children up into the parent factor list. Negs
    # only contribute a sign, so their parity is tallied and folded
    # back into the Koszul exponent at the end. Flattening through the
    # Neg barrier is what lets bracket-expanded shapes (which routinely
    # produce ``Product(a, Neg(Product(b, c)))``) reach the sort layer
    # as ``Product(a, b, c)`` with a ``−1`` sign attached.
    factors: List[Expr] = []
    neg_parity = 0
    for f in raw_factors:
        sub_factors, parity = _explode_factor(f)
        factors.extend(sub_factors)
        neg_parity ^= parity
    if not _opaque_factors_movable(factors, registry):
        return (expr, Degree.const(0))

    # Up-front classification check so an unclassified factor is
    # reported even when it happens to already be in canonical
    # position, missing a grading is a modelling error, not a perf issue.
    for f in factors:
        _degree_of(f, registry)
    # the ℝ-constant classification, once per distinct factor
    constants = {f for f in set(factors) if _is_real_constant(f, registry)}
    sign_exp = Degree.const(neg_parity)
    n = len(factors)
    keys: dict = {}
    # Bubble sort: stable enough for our size, and each swap's sign
    # contribution is easy to track. A NonCommuting pair blocks the
    # swap entirely, the factors stay adjacent in whatever order they
    # started, and later passes can still re-run the sort after the
    # blocker is removed.
    for i in range(n):
        for j in range(n - 1 - i):
            a, b = factors[j], factors[j + 1]
            if not _should_swap(a, b, registry, constants, keys):
                continue
            can_swap, delta = _swap_behavior(a, b, registry, constants)
            if not can_swap:
                continue
            factors[j], factors[j + 1] = b, a
            sign_exp = sign_exp + delta

    # two equal adjacent factors whose swap sign is odd: x·x = −x·x, so
    # the product is zero (K-SAG gate 2 K-5: a·a = 0 for a 1-form, as
    # a·b + b·a already is)
    for j in range(len(factors) - 1):
        a, b = factors[j], factors[j + 1]
        if a == b:
            can_swap, delta = _swap_behavior(a, b, registry, constants)
            if can_swap and delta.parity() == 1:
                from jacopy.algorithms.symmetry_canon import zero_admitted  # noqa: WPS433

                # the zero drops every OTHER factor: only when each is defined and
                # typed (K4X-D K-1; THE predicate of the definedness rule, lane T5)
                if zero_admitted(factors, registry):
                    return (Integer(0), Degree.const(0))
    if not factors:
        return (expr, sign_exp)
    if len(factors) == 1:
        return (factors[0], sign_exp)
    return (Product(*factors), sign_exp)


def apply_sign(expr: Expr, sign_exp: Degree) -> Expr:
    """Fold a decidable sign exponent into the expression.

    Returns ``expr`` for even parity, ``Neg(expr)`` for odd. Raises
    :class:`ValueError` when parity depends on unknown variables, the
    caller should keep the :class:`Degree` around in that case (or
    eventually wrap in a ``(-1)^{…}`` node once the package has one).
    """
    parity = sign_exp.parity()
    if parity is None:
        raise ValueError(
            f"Parity of {sign_exp!r} is not decidable; cannot fold sign"
        )
    if parity == 0:
        return expr
    return Neg(expr)
