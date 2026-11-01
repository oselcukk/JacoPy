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


def product_wedge_split(node: Expr, registry):
    """A :class:`~jacopy.core.expr.Product` read as an exterior product:
    ``(scalars, factors)`` when its certainly-scalar factors
    (:func:`_certainly_scalar`) are coefficients and the rest is ONE
    factor (``f·α``, ``2·X``) or two or more FORMS whose wedge THE typing
    types a form (a product of forms IS their wedge, in that order: the
    library's canonical graded product of forms is :class:`Wedge`, a raw
    product of forms is its transient spelling). ``None`` otherwise — a
    product of vectors / multivectors / operators is a composition, and a
    numeral zero factor is left to THE typed zero judgment."""
    from jacopy.core.expr import Product

    if not isinstance(node, Product) or len(node.children) < 2:
        return None
    if any(c == Integer(0) for c in node.children):
        return None
    # the coefficients are THE scalar pull-out's (central.calculus.scalars.scalar_split):
    # a function declared NonCommuting / AntiCommuting, or one behind an operator,
    # is never moved; when nothing may be pulled, a degree-0 factor left in place
    # makes no exterior product
    from jacopy.central.calculus.scalars import scalar_split  # noqa: WPS433 - calculus sits above algorithms

    split = scalar_split(node, registry, anywhere=True)
    if split is not None:
        scalar, rest = split
        scalars = list(scalar.children) if isinstance(scalar, Product) else [scalar]
        factors = list(rest.children) if isinstance(rest, Product) else [rest]
    elif any(_certainly_scalar(c, registry) for c in node.children):
        return None
    else:
        scalars, factors = [], list(node.children)
    if not factors:
        return None
    if len(factors) == 1:
        return scalars, factors
    from jacopy.central.objects.kind import kind_of  # noqa: WPS433 - the type source sits above algorithms
    from jacopy.core.wedge import Wedge

    if all(kind_of(c, registry).kind == "form" for c in factors) \
            and kind_of(Wedge(*factors), registry).kind == "form":
        return scalars, factors
    return None


def _one_slot_pairing(node: MultiEval, registry):
    """THE normal form of a 1-form evaluated on ONE vector: the pairing
    ``α(X) = ⟨α, X⟩`` (the spelling every engine rule produces — the
    intrinsic ``d``, the wedge evaluation, ι; K-SAG F25G4 K3a M-1: the
    Palais and Lie-derivative identities written with ``α(X)`` were
    another element). Only where THE typing types the head a 1-form and
    BOTH spellings a function (the slot fits); otherwise ``None``."""
    if len(node.args) != 1:
        return None
    from jacopy.central.objects.kind import kind_of  # noqa: WPS433 - the type source sits above algorithms
    from jacopy.core.pairing import Pairing

    head = kind_of(node.head, registry)
    if head.kind != "form" or head.concrete_degree != 1:
        return None
    pairing = Pairing(node.head, node.args[0])
    if kind_of(node, registry).kind != "function" or kind_of(pairing, registry).kind != "function":
        return None
    return pairing


def _normalize_wedge(node: Expr, registry=None) -> Expr:
    """Canonical form for a Wedge: pull child Negs out (multilinearity),
    extract certainly-scalar factors as ordinary coefficients
    (``f ∧ X = f·X`` — degree-0 factors commute freely), and, when
    every remaining child is certainly of odd wedge-degree, sort the
    children antisymmetrically (adjacent swaps flip the sign; a
    repeated child kills the node)."""
    from jacopy.central.calculus.scalars import (  # noqa: WPS433 - THE order judgment
        order_leading_pull,
        order_movable,
        order_permits_permutation,
        record_order_permutation,
    )
    from jacopy.core.expr import Product
    from jacopy.core.wedge import Wedge

    first, lead_sign = node.children[0], 0
    while isinstance(first, Neg):
        first, lead_sign = first.arg, lead_sign ^ 1
    if isinstance(first, Product) and len(first.children) >= 2:
        # THE order-preserving pull (scalars.order_leading_pull): the LEADING functions of the
        # leading child are already the wedge's leading factors: ``(f·α) ∧ β = f·(α ∧ β)``,
        # ``(−(f·α)) ∧ β = −f·(α ∧ β)``, ``(g·f·α) ∧ β = g·f·(α ∧ β)`` move nothing, so a function
        # declared NonCommuting still leads, in its written order, as in the product spelling
        # (K-SAG F26-KO K-2, r2 M-2, KS-7); the rest is normalized on its own. Taken only when
        # the order judgment would not move one of them (otherwise the general path pulls).
        n = order_leading_pull(first.children[:-1], registry)
        if n and not all(order_movable(c, registry).admits for c in first.children[:n]):
            lead, tail = first.children[:n], first.children[n:]
            inner = _normalize_wedge(Wedge(tail[0] if len(tail) == 1 else Product(*tail), *node.children[1:]),
                                     registry)
            if isinstance(inner, Neg):
                inner, lead_sign = inner.arg, lead_sign ^ 1
            core = Product(*lead, inner)
            return Neg(core) if lead_sign else core
    if not order_permits_permutation(node.children, registry):
        # THE order judgment refuses a reordering of the children (a conflicting, a
        # NonCommuting, an AntiCommuting factor of no shown parity): the wedge is left as it
        # is; consistently odd AntiCommuting factors sort with THE degree law's sign
        return node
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
        split = product_wedge_split(c, registry)
        if split is not None:
            # a scalar prefix of a factor is a coefficient of the wedge
            # ((f·α) ∧ β = f·(α ∧ β), multilinearity), and a product of forms
            # is their wedge (K-SAG F25G4 K3c M-3, M-4)
            scalars.extend(split[0])
            stack[idx:idx] = split[1]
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
        # by exterior parity) and THE canonical slot order; THE order
        # judgment admitted every pair of the written children with THE
        # degree law's exponent above (order_permits_permutation: a child
        # holding a NonCommuting node is refused beside any other child,
        # and beside a copy of itself by the exponent)
        from jacopy.algorithms.symmetry_canon import ZERO, canonical_slots

        from jacopy.core.symmetry import symmetry_of

        view = symmetry_of(Wedge(*children), registry)
        r = canonical_slots(view.items, view.symmetry, parities=view.parities, registry=registry)
        if r == ZERO:
            record_order_permutation(children, registry)  # the zero rests on the factors' order reading
            return Integer(0)
        if r is not None:
            s, ordered = r
            if any(a is not b for a, b in zip(ordered, children)) or s == -1:
                record_order_permutation(children, registry)  # an accepted move records (KS-8, r2 M-1)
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
    split = product_wedge_split(rebuilt, registry)
    if split is not None and len(split[1]) >= 2:
        # THE normal form of a product of forms is their wedge (``df·α`` and
        # ``df ∧ α`` are one element; K-SAG F25G4 K3c M-4, K3a M-1)
        from jacopy.core.expr import Product

        scalars, factors = split
        wedge = _normalize_wedge(Wedge(*factors), registry)
        return Product(*scalars, wedge) if scalars else wedge
    if not isinstance(rebuilt, MultiEval):
        return rebuilt
    as_pairing = _one_slot_pairing(rebuilt, registry)
    if as_pairing is not None:
        return as_pairing
    # THE declaration (MultiEval.slot_symmetry: alternating by THE
    # judgment ``alternation`` in this registry, or a declared
    # Symmetric / SlotSymmetries head) and THE canonical slot order
    # (algorithms.symmetry_canon): sorted arguments with the sign of the
    # symmetry, zero on a repeated argument of an alternating evaluation
    from jacopy.algorithms.symmetry_canon import canonicalize_by_symmetry

    return canonicalize_by_symmetry(rebuilt, registry)
