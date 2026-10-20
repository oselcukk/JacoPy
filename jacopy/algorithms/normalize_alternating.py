"""
Symmetry-aware canonical form for alternating multilinear evaluations.

An alternating :class:`~jacopy.core.multi_eval.MultiEval` satisfies

    ω(…, Y_i, …, Y_j, …) = −ω(…, Y_j, …, Y_i, …),
    ω(…, Y, …, Y, …) = 0,

so every such node has a canonical representative: arguments sorted by
THE structural order (:func:`jacopy.core.order.structural_key`), with the permutation's parity folded out as an
overall sign, and a structural zero whenever two arguments coincide.
Normalizing to that representative makes term cancellation *free* in
``collect_terms`` — ``ω(X, Y) + ω(Y, X)`` becomes
``ω(X, Y) − ω(X, Y)`` and dies — instead of requiring a dedicated
engine rule per orientation.

Only nodes the ONE judgment :func:`~jacopy.core.multi_eval.alternation`
certifies (in the caller's registry) are touched. ``alternating=False``
declares *no* symmetry (a symmetric evaluation like a metric is merely
not anti-symmetric), so reordering those arguments would assert an
equation nobody stated.
"""

from __future__ import annotations

from jacopy.core.expr import Expr, Integer, Neg
from jacopy.core.multi_eval import MultiEval


def _sort_key(expr: Expr):
    """THE structural ordering key (:func:`jacopy.core.order.structural_key`):
    a total order consistent with ``==``; display names decide last
    (K1-10)."""
    from jacopy.core.order import structural_key

    return structural_key(expr)


#: Public name of :func:`_sort_key` — the simplifier's structural ordering key
#: (used across packages and by the example notebooks); it IS
#: :func:`jacopy.core.order.structural_key`.
structural_sort_key = _sort_key




def _certainly_scalar(child: Expr, registry) -> bool:
    """True when ``child`` certainly has exterior degree exactly 0 (a
    function): such factors turn ``∧`` into plain multiplication and
    commute freely."""
    from jacopy.algebra.grading import exterior_degree
    from jacopy.core.symbolic_degree import Degree

    return exterior_degree(child, registry) == Degree.const(0)


def _normalize_wedge(node: Expr, registry=None) -> Expr:
    """Canonical form for a Wedge: pull child Negs out (multilinearity),
    extract certainly-scalar factors as ordinary coefficients
    (``f ∧ X = f·X`` — degree-0 factors commute freely), and, when
    every remaining child is certainly of odd wedge-degree, sort the
    children antisymmetrically (adjacent swaps flip the sign; a
    repeated child kills the node)."""
    from jacopy.core.expr import Product
    from jacopy.core.wedge import Wedge

    sign = 0
    children = []
    scalars = []
    stack = list(node.children)
    flattened_nested = False
    idx = 0
    while idx < len(stack):
        c = stack[idx]
        idx += 1
        while isinstance(c, Neg):
            sign ^= 1
            c = c.arg
        if isinstance(c, Wedge):
            # Associativity: flatten nested wedges (sign-free) —
            # the SN wedge-Leibniz
            # recursion builds (a ∧ b) ∧ c shapes.
            stack[idx:idx] = list(c.children)
            flattened_nested = True
            continue
        if c == Integer(0):
            # Multilinearity: a zero factor is the scalar 0 pulled out,
            # 0·(the other factors) — whether that is the zero is THE typed
            # zero judgment's decision (simplify.absorb_zero_products)
            scalars.append(c)
            continue
        if _certainly_scalar(c, registry):
            scalars.append(c)
            continue
        children.append(c)

    changed_neg = (
        sign == 1
        or bool(scalars)
        or flattened_nested
        or any(isinstance(c0, Neg) for c0 in node.children)
    )

    if len(children) >= 2:
        # THE wedge declaration (Wedge.slot_symmetry: graded-commutative
        # by exterior parity) and THE canonical slot order
        from jacopy.algorithms.symmetry_canon import ZERO, canonical_slots

        from jacopy.core.symmetry import symmetry_of

        view = symmetry_of(Wedge(*children), registry)
        r = canonical_slots(view.items, view.symmetry, parities=view.parities, registry=registry)
        if r == ZERO:
            return Integer(0)
        if r is not None:
            s, ordered = r
            if any(a is not b for a, b in zip(ordered, children)):
                children = list(ordered)
                changed_neg = True
            if s == -1:
                sign ^= 1

    if not changed_neg:
        return node
    if not children:
        core: Expr = Product(*scalars) if len(scalars) > 1 else scalars[0]
    else:
        wedge_part: Expr = (
            children[0] if len(children) == 1 else Wedge(*children)
        )
        core = Product(*scalars, wedge_part) if scalars else wedge_part
    return Neg(core) if sign else core


def normalize_alternating(expr: Expr, registry=None) -> Expr:
    """Rewrite every :class:`MultiEval` with a declared slot symmetry
    (:func:`jacopy.core.symmetry.symmetry_of`) and every
    :class:`~jacopy.core.wedge.Wedge` (graded-commutative by exterior
    parity) to canonical slot order.

    Bottom-up: children first, so nested evaluations are canonical
    before their parents are inspected. ``registry`` (optional) only
    sharpens scalar-factor detection inside wedges.
    """
    from jacopy.core.wedge import Wedge

    if expr.is_atom:
        return expr
    new_children = tuple(
        normalize_alternating(c, registry) for c in expr.children
    )
    rebuilt = expr._rebuild(new_children)
    if isinstance(rebuilt, Wedge):
        return _normalize_wedge(rebuilt, registry)
    if not isinstance(rebuilt, MultiEval):
        return rebuilt
    # THE declaration (MultiEval.slot_symmetry: alternating by THE
    # judgment ``alternation`` in this registry, or a declared
    # Symmetric / SlotSymmetries head) and THE canonical slot order
    # (algorithms.symmetry_canon): sorted arguments with the sign of the
    # symmetry, zero on a repeated argument of an alternating evaluation
    from jacopy.algorithms.symmetry_canon import canonicalize_by_symmetry

    return canonicalize_by_symmetry(rebuilt, registry)
