r"""
Wedge product Expr node, the graded-antisymmetric counterpart of
:class:`~jacopy.core.expr.Product`.

In differential geometry the wedge ``α ∧ β`` is distinct from a plain
product even when both factors are forms: it carries graded antisymmetry
``α ∧ β = (−1)^{|α|·|β|} β ∧ α`` and a degree law
``|α ∧ β| = |α| + |β|``. In this codebase :class:`~jacopy.core.expr.Product`
is reserved for the non-commutative scalar/operator product (used for
both ``f · g`` and ``D_1 ∘ D_2``), so we need a separate node to keep
the two semantics from leaking into one another.

One could defer a dedicated Wedge node on the
basis that wedges that surface inside an :class:`IndexedSum` body
already behave like a structural product for the rules that fire
there. That deferral is only local: the moment Cartan I/II structure
equations expose ``α ∧ β`` to a :class:`~jacopy.core.multi_eval.MultiEval`
and ask "what is its action on two vector fields?", a real Wedge node
is needed: the alternating expansion ``(α ∧ β)(U, V) = α(U)·β(V) −
α(V)·β(U)`` cannot be derived from Product semantics without further
input. Hence this node.

The Expr node itself is purely structural, the action axiom
``MultiEval(Wedge(α₁, …, α_p), X_1, …, X_p) → det[α_i(X_j)]`` lives in
:mod:`jacopy.calculus.wedge_axioms`. Smart-constructor handling here
covers only the trivial identities a Product would (associativity,
a ``0`` factor kept as the coefficient ``0·(the rest)``, ``1`` removal);
graded-antisymmetric reordering and
``α ∧ α = 0`` for degree-1 ``α`` need degree information and live in
the algorithms layer.
"""

from __future__ import annotations

from typing import Any, Tuple

from jacopy.core.expr import Expr, One, Zero, _is_integer_value


class Wedge(Expr):
    r"""n-ary wedge product ``α_1 ∧ α_2 ∧ … ∧ α_p``.

    Children are stored in the order given. No graded reordering is
    applied at construction, that requires degree information and
    lives in :mod:`jacopy.algorithms.sort_product` (or a dedicated
    wedge-sort pass added when needed).

    The smart constructor :meth:`make` flattens nested wedges
    (associativity), keeps a ``0`` factor as the coefficient
    ``0·(the other factors)`` (the simplifier's typed zero judgment
    absorbs it), drops integer-``1`` factors (the wedge unit), and
    collapses to a single factor when only one remains. Degree-aware identities such as ``α ∧ α = 0``
    for a degree-1 ``α`` are not applied here; a graded-canonicalize
    pass is responsible for those.
    """

    __slots__ = ("_children",)

    def __init__(self, *children: Expr) -> None:
        if len(children) < 2:
            raise ValueError(
                "Wedge requires at least two factors; use the factor "
                "directly for a single-element 'wedge'"
            )
        for c in children:
            if not isinstance(c, Expr):
                raise TypeError("Wedge children must be Expr")
        self._children = tuple(children)

    @property
    def children(self) -> Tuple[Expr, ...]:
        return self._children

    @classmethod
    def make(cls, *args: Expr) -> Expr:
        """Smart constructor.

        * Flattens nested wedges (associativity).
        * A factor equal to the integer ``0`` stays a FACTOR of the wedge
          (``a ∧ 0``), for THE typed zero judgment: the untyped zero takes its
          slot's degree, so the wedge is the zero of degree ``|a| + k`` for
          whatever ``k`` its context asks — never ``0·a``, which would fix
          the degree at ``|a|`` (K-SAG F25-5, the single zero rule); with
          numerals only (always defined) it is ``0``, as in
          :meth:`~jacopy.core.expr.Product.make`.
        * Drops integer-``1`` factors (the wedge unit).
        * Collapses an empty wedge to :data:`~jacopy.core.expr.One`
          and a one-factor wedge to that factor.
        """
        flat: list[Expr] = []
        from jacopy.core.expr import _library_instance

        for a in args:
            if _library_instance(a, Wedge):  # a caller's subclass is one factor, never flattened (K-SAG F26 C)
                flat.extend(a._children)
            else:
                flat.append(a)
        if any(_is_integer_value(x, 0) for x in flat):
            from jacopy.core.expr import Integer, Product, Rational

            rest = [x for x in flat if not _is_integer_value(x, 0) and not _is_integer_value(x, 1)]
            if not rest or all(isinstance(x, (Integer, Rational)) for x in rest):
                # a numeral is always defined: 0 ∧ 2 is 0, as Product.make's
                # 0·2 (one rule for both smart constructors; K-SAG F25G3 K4X-B K-5)
                return Zero

            kept = [x for x in flat if not _is_integer_value(x, 1)]
            return cls(*kept)  # the zero factor in place (its position carries no sign)
        flat = [x for x in flat if not _is_integer_value(x, 1)]
        if not flat:
            return One
        if len(flat) == 1:
            return flat[0]
        return cls(*flat)

    def slot_symmetry(self, registry=None):
        """THE slot-symmetry declaration of the wedge
        (:mod:`jacopy.core.symmetry`): graded-commutative,
        ``α ∧ β = (−1)^{|α||β|} β ∧ α``, with the factors' exterior
        degrees (:func:`jacopy.central.objects.kind.wedge_factor_degree`, possibly
        symbolic; a swap whose sign they do not decide leaves the order
        as it is)."""
        from jacopy.central.objects.kind import wedge_factor_degree  # noqa: WPS433 - the type source sits above core
        from jacopy.core.symbolic_degree import Degree
        from jacopy.core.symmetry import SlotSymmetry, SymmetryView

        def degree(c):
            # THE exterior degree of a wedge factor (kind_of's degree, or the
            # certified shift of an operator applied to a factor: d̃u of
            # another calculus has degree 1 although its kind is opaque)
            try:
                return wedge_factor_degree(c, registry)
            except (ValueError, TypeError):
                return None

        n = len(self._children)
        degs = (degree(c) for c in self._children)
        parities = tuple(d if isinstance(d, Degree) else None for d in degs)
        return SymmetryView(
            SlotSymmetry("graded", n), self._children, lambda items: Wedge(*items), parities
        )

    def _key(self) -> Any:
        return self._children

    def _repr_inner(self) -> str:
        return "(" + " ∧ ".join(c._repr_inner() for c in self._children) + ")"


def wedge(*args: Expr) -> Expr:
    """Build the wedge product ``α ∧ β ∧ …`` (smart constructor :meth:`Wedge.make`).

    Function-style helper; positioned symmetrically to
    ``tensor_product`` / ``symmetrize``. Flattens nested wedges, handles
    the ``0``/``1`` units, and collapses to a single factor.
    """
    return Wedge.make(*args)
