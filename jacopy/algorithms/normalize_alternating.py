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
from jacopy.core.trust import library_instance  # THE operand class test (K-SAG F26 C, KC S-2 / M-2)


def _sort_key(expr: Expr):
    """THE structural ordering key (:func:`jacopy.core.order.order_key`):
    a total order consistent with ``==``; display names decide last
    (K1-10); under a binder its bound variable is read by its binding
    position, not its name (K-SAG F26-MEK item 7)."""
    from jacopy.core.order import order_key

    return order_key(expr)


#: Public name of :func:`_sort_key` — the simplifier's structural ordering key
#: (used across packages and by the example notebooks); it IS
#: :func:`jacopy.core.order.order_key` (:func:`jacopy.core.order.structural_key`
#: outside every binder).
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

    if not library_instance(node, Product) or len(node.children) < 2:
        return None
    from jacopy.core.trust import library_rewrite_allowed  # noqa: WPS433

    if not library_rewrite_allowed(node):
        return None  # a caller's node, or one among the factors: not the library's product
    if any(c == Integer(0) for c in node.children):
        return None
    # the coefficients are THE scalar pull-out's (central.calculus.scalars.scalar_split):
    # a function declared NonCommuting, or one behind an operator,
    # is never moved; when nothing may be pulled, a degree-0 factor left in place
    # makes no exterior product
    from jacopy.central.calculus.scalars import scalar_split  # noqa: WPS433 - calculus sits above algorithms

    split = scalar_split(node, registry, passes=(), anywhere=True)  # the whole product: nothing outside it
    if split is not None:
        scalar, rest = split
        scalars = list(scalar.children) if library_instance(scalar, Product) else [scalar]
        factors = list(rest.children) if library_instance(rest, Product) else [rest]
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


def _valued_form_normal(node: Expr, registry) -> Expr:
    """THE normal form of a product THE typing reads as a valued form (Ω(M; E) = Ω(M) ⊗_{C∞(M)} Γ(E), a
    C∞(M)-module): its function coefficients first, wherever they are written (C∞(M) is central in the module;
    a function the caller declared NonCommuting stays, :func:`~jacopy.central.calculus.scalars.is_pullable_scalar`),
    then its form part in the normal form of a product of forms (their wedge), then the value. So α·(β·u),
    α·β·u, (α∧β)·u and α·β·u·f / f·α·β·u are one element each; the value is not moved past a form."""
    from jacopy.central.calculus.scalars import is_pullable_scalar  # noqa: WPS433 - calculus sits above algorithms
    from jacopy.core.expr import Product
    from jacopy.core.wedge import Wedge

    coeffs, rest = [], []
    for c in node.children:
        (coeffs if is_pullable_scalar(c, registry, passes=()) else rest).append(c)
    head = rest[:-1]
    split = product_wedge_split(Product(*head), registry) if len(head) >= 2 else None
    if split is not None and len(split[1]) >= 2:
        head = [*split[0], _normalize_wedge(Wedge(*split[1]), registry)]
    out = coeffs + head + rest[-1:]
    return node if tuple(out) == tuple(node.children) else Product(*out)


def _one_slot_pairing(node: MultiEval, registry):
    """THE normal form of a 1-form evaluated on ONE vector: the pairing
    ``α(X) = ⟨α, X⟩`` (the spelling every engine rule produces — the
    intrinsic ``d``, the wedge evaluation, ι; K-SAG F25G4 K3a M-1: the
    Palais and Lie-derivative identities written with ``α(X)`` were
    another element). Only where THE typing types the head a 1-form and
    BOTH spellings a function (the slot fits); otherwise ``None`` — also for
    a caller's ``MultiEval`` subclass or a caller's head / argument (THE gate
    :func:`jacopy.core.trust.library_rewrite_allowed`)."""
    if len(node.args) != 1:
        return None
    from jacopy.core.trust import library_rewrite_allowed  # noqa: WPS433

    if not library_rewrite_allowed(node):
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
    flatten nested wedges, extract certainly-scalar factors as ordinary
    coefficients (``f ∧ X = f·X``) where THE order judgment lets them pass
    the factors written before them, and sort the children by THE order
    judgment (adjacent swaps with the degree law's sign; a refused pair is
    never swapped; a repeated child kills the node only by an odd
    exponent). The move-free rewrites run whatever the factors declare
    (K-SAG F26-KO r3 M-1)."""
    from jacopy.central.calculus.scalars import (  # noqa: WPS433 - THE order judgment
        order_leading_pull,
        order_leads,
        order_movable,
        order_passes,
        order_permits_permutation,
        order_sorted_factors,
        record_order_permutation,
    )
    from jacopy.core.expr import Product
    from jacopy.core.wedge import Wedge

    # The MOVE-FREE pre-pass runs whatever the factors declare (K-SAG F26-KO r3 M-1): Neg
    # pull-out, associativity, a product of forms read as their wedge and the coefficients
    # that move nothing; a coefficient passes the factors written before it only when THE
    # order judgment admits each pass (scalars.order_passes). A LEADING function is pulled
    # in place (THE order-preserving pull, lead decision A); a function that may not pass is
    # left in place, the wedge spelled as the product around it (``β ∧ f·α = β·f·α``: the
    # product of forms is their wedge, in that order; r3 K-1, K-2).
    sign = 0
    children = []
    scalars = []
    stack = list(node.children)
    flattened_nested = False
    idx = 0

    def pulls(cs) -> bool:
        if children:
            return all(order_passes(children, s, registry) for s in cs)
        return all(order_movable(s, registry).admits or order_leads(s, registry).admits for s in cs)

    def in_place(run, tail) -> Expr:
        # the coefficients ``run`` stay where they are written: the wedge is the product
        # (written before) · run · (written after), each side normalized on its own
        left = children[0] if len(children) == 1 else _normalize_wedge(Wedge(*children), registry)
        rest = list(tail) + stack[idx:]
        parts = [left, *run]
        s = sign
        if rest:
            right = rest[0] if len(rest) == 1 else _normalize_wedge(Wedge(*rest), registry)
            parts.append(right)
        out = []
        for p in parts:
            while library_instance(p, Neg):
                p, s = p.arg, s ^ 1
            out.append(p)
        core = Product(*scalars, *out)
        return Neg(core) if s else core

    while idx < len(stack):
        c = stack[idx]
        idx += 1
        while library_instance(c, Neg):
            sign ^= 1
            c = c.arg
        if library_instance(c, Wedge):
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
        split = product_wedge_split(c, registry)
        if split is not None:
            # a scalar prefix of a factor is a coefficient of the wedge
            # ((f·α) ∧ β = f·(α ∧ β), multilinearity), and a product of forms
            # is their wedge (K-SAG F25G4 K3c M-3, M-4)
            if split[0] and not pulls(split[0]):
                return in_place(split[0], split[1])
            scalars.extend(split[0])
            stack[idx:idx] = split[1]
            flattened_nested = True
            continue
        if _certainly_scalar(c, registry):
            if pulls([c]):
                scalars.append(c)
                continue
            if children and order_leads(c, registry).admits:
                return in_place([c], [])
            children.append(c)
            continue
        if library_instance(c, Product) and len(c.children) >= 2:
            # THE order-preserving pull (scalars.order_leading_pull): the leading functions of
            # a factor ``(f·α) ∧ β = f·(α ∧ β)`` move nothing when nothing is written before them
            # (taken only where the order judgment would not move one of them: otherwise the
            # product is no business of the order rules)
            n = order_leading_pull(c.children[:-1], registry)
            if n and not all(order_movable(x, registry).admits for x in c.children[:n]):
                run, tail = c.children[:n], c.children[n:]
                tail = tail[0] if len(tail) == 1 else Product(*tail)
                if children:
                    return in_place(run, [tail])
                scalars.extend(run)
                stack[idx:idx] = [tail]
                flattened_nested = True
                continue
        children.append(c)

    changed_neg = (
        sign == 1
        or bool(scalars)
        or flattened_nested
        or any(library_instance(c0, Neg) for c0 in node.children)
    )

    if len(children) >= 2:
        # THE wedge declaration (Wedge.slot_symmetry: graded-commutative
        # by exterior parity) and THE canonical order of the factors by THE
        # order judgment (scalars.order_sorted_factors: every pair admitted
        # with THE degree law's exponent → the slot canonicalization; else
        # adjacent swaps, each one judged, a refused pair never swapped, a
        # zero only by an odd exponent; the move or zero records)
        from jacopy.algorithms.symmetry_canon import ZERO, canonical_slots

        from jacopy.core.symmetry import symmetry_of

        view = symmetry_of(Wedge(*children), registry)
        if order_permits_permutation(view.items, registry):
            # the parities are THE degree law's (a parity is read from the degree alone; K-SAG F26-T)
            r = canonical_slots(view.items, view.symmetry, parities=view.parities, registry=registry)
            if r == ZERO or (r is not None and (r[0] == -1 or any(a is not b for a, b in zip(r[1], children)))):
                record_order_permutation(children, registry)  # an accepted move or zero records (KS-8)
        else:
            # the judged adjacent sort; its zero asks zero_admitted (scalars.order_sorted_factors)
            r = order_sorted_factors(view.items, view.symmetry, view.parities, registry)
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


#: ``id(class) -> (class, does it declare a slot symmetry)`` for the LIBRARY classes of the leaves the pass met
#: (bounded by the library's classes; a caller's class is never entered: its claim grants nothing)
_SYMMETRIC_LEAF: dict = {}


def _leaf_slot_order(expr: Expr, registry) -> Expr:
    """A leaf in canonical slot order by its class's declared slot symmetry
    (:func:`jacopy.core.symmetry.symmetry_of`: a LIBRARY class's declaration only), or the leaf itself: THE
    canonical order of :func:`~jacopy.algorithms.symmetry_canon.canonicalize_by_symmetry`, read where the leaf
    stands (below a binder the bound variable orders by its binding position). The leaves that declare one are
    the atoms that carry index labels: the labels are their slots."""
    cls = type(expr)
    known = _SYMMETRIC_LEAF.get(id(cls))
    if known is None or known[0] is not cls:
        from jacopy.core.trust import class_grant, is_library_class  # noqa: WPS433

        if not is_library_class(cls):
            return expr
        known = _SYMMETRIC_LEAF[id(cls)] = (cls, class_grant(expr, "slot_symmetry") is not None)
    if known[1] is False:
        return expr
    from jacopy.algorithms.symmetry_canon import canonicalize_by_symmetry

    return canonicalize_by_symmetry(expr, registry)


def _exchange_sign_out(old: Expr, new: Expr, registry) -> Expr:
    """``new`` — the library power ``old`` with its edges in slot order — with the sign of a slot exchange out of
    the power. When the base of ``new`` is a sign over a LEAF that declares an ALTERNATING slot symmetry
    (``−γ^t_{ab}``: the coefficient ``γ^t_{ba}`` in slot order, whoever wrote the sign — this pass a moment ago
    (:func:`_leaf_slot_order`), the constructor's order of two positions, a caller) and the exponent is an
    integer numeral ``n`` (THE numeral reading), ``(−x)^n`` is ``(−1)^n·x^n``: ``−(x^n)`` for an odd ``n``,
    ``x^n`` for an even one. The two are one value and are defined together; what changes is that the base is
    the atom, and a judgment that reads a base by its edges (a plain base against a compound one:
    :func:`jacopy.proof.kernel.power_domain.plain_base`) reads the same thing whichever of two exchangeable
    labels the order judgment puts first.

    The rewrite builds a power, so it DECLARES what it needs to THE central judgment, as every power rewrite of
    the library does (:func:`jacopy.algorithms.canonicalize._admit`): the power as written (``old``) and the
    power it creates are defined. The law is domain-preserving for an integer ``n`` — ``x^n`` is defined exactly
    where ``(−x)^n`` is, and the written base is ``−x`` — so the created power's definedness is declared implied
    by the written one's (:data:`jacopy.proof.judgment.IMPLIED_DEFINEDNESS_LAWS`): THE zero judgment's own
    normal form reads through the exchange as the simplifier's step does, and a base that is zero by it is
    shown zero under every name. Where the judgment admits nothing (an undefined power) the sign stays on the
    base. Any other power is ``new`` itself: a sign over anything else (``(−f)^(−1)`` is the inverse of the
    compound base it is written as), an exponent that is no integer numeral (a fractional or a symbolic one: the
    law is not stated for it)."""
    from jacopy.algorithms.base import pass_edges  # noqa: WPS433
    from jacopy.algorithms.canonicalize import _admit, _PowerDefined  # noqa: WPS433 - THE judgment of a power rewrite
    from jacopy.core.expr import Power  # noqa: WPS433
    from jacopy.core.numeral import numeral_value  # noqa: WPS433
    from jacopy.core.symmetry import symmetry_of  # noqa: WPS433

    base = new.base
    if type(base) is not Neg or pass_edges(base.arg):
        return new
    view = symmetry_of(base.arg, registry)  # a LIBRARY class's declaration only
    if view is None or view.symmetry.kind != "alternating":
        return new
    exponent = numeral_value(new.exp)
    if exponent.kind != "exact" or exponent.value.denominator != 1:
        return new
    core = Power(base.arg, new.exp)
    if not _admit([_PowerDefined(old), _PowerDefined(core, implied_by=old)],
                  "normalize_alternating._exchange_sign_out", within=(old,)):
        return new
    return Neg(core) if exponent.value.numerator % 2 else core


def normalize_alternating(expr: Expr, registry=None) -> Expr:
    """Rewrite every :class:`MultiEval` with a declared slot symmetry
    (:func:`jacopy.core.symmetry.symmetry_of`) and every
    :class:`~jacopy.core.wedge.Wedge` (graded-commutative by exterior
    parity) to canonical slot order.

    Bottom-up through EVERY edge (THE node field contract,
    :func:`jacopy.core.fields.edges`: the children and the
    ``rewritable_slots`` alike, rebuilt with
    :func:`jacopy.core.fields.rebuild`), so nested evaluations are
    canonical before their parents are inspected — the operand of ``ι_X``,
    ``L_X``, ``ρ``, a sharp or a bracket of vector fields included. An
    evaluation the walk did not reach kept the orientation it was written
    in, and an orientation pair there cancelled only when the names happened
    to order it (K-SAG F26-MEK item 3: compat JC1 closed with the 1-forms
    named ``eta mu`` and not with ``b a``). Reference fields, a node of
    opaque identity and a binder's bound marker are no edges: never
    entered. ``registry`` (optional) only sharpens scalar-factor detection
    inside wedges.

    A LEAF that declares a slot symmetry is put in slot order too, by the
    same declaration and the same order judgment as every other node
    (:func:`_leaf_slot_order`; K-SAG F26 round 10e): an atom that carries
    index labels — ``γ^c_ab`` and ``γ̃_c^{ab}``, alternating in two labels,
    ``g^{ab}``, symmetric — keeps the labels in THE order judgment's order
    where it stands. Its constructor writes only the order the structure
    gives (two positions, a label a sum of the site binds:
    :func:`jacopy.core.binding.out_of_order`); an atom built outside a sum
    and then put under it (``γ^t_{bz}`` under ``Σ_z``, where ``z`` is read
    by its binding position and stands first), and an atom with two names
    no sum binds (``γ^t_{ba}``), is put in order here, so the written form,
    and with it a verdict, does not follow a name.

    The sign of such an exchange does not stay on the base of an integer
    power: ``(γ^t_{ba})⁻¹`` is ``−(γ^t_{ab})⁻¹``, and so is ``(−γ^t_{ab})⁻¹``
    whoever wrote the sign over the alternating atom (the constructor's
    order of two positions, a caller) (:func:`_exchange_sign_out`; K-SAG F26
    round 10f). Left on the base it would turn a plain base into a compound
    one — for one of two writings that differ only in their names — and
    hide a base that is zero through the exchange from the zero judgment.

    A caller's subclass of a concrete library class (``MyPairing``,
    ``MyMultiEval``, ``MyWedge``) is rebuilt with its normalized edges,
    never put in the library's normal form, and a node whose read operands
    hold one is left as it is (THE gate
    :func:`jacopy.core.trust.library_rewrite_allowed`, K-SAG F26 C).
    """
    from jacopy.algorithms.base import pass_edges, pass_scope  # noqa: WPS433 - THE descent of the tree passes
    from jacopy.core.fields import rebuild  # noqa: WPS433
    from jacopy.core.trust import library_rewrite_allowed  # noqa: WPS433
    from jacopy.core.wedge import Wedge

    old = pass_edges(expr)  # a caller's node whose slot accessor fails: () — left as it is
    if not old:
        return _leaf_slot_order(expr, registry)
    with pass_scope(expr):  # below a binder its variable orders by its binding position (F26-MEK item 7)
        new = tuple(normalize_alternating(e, registry) for e in old)
    rebuilt = rebuild(expr, new)
    from jacopy.core.expr import Power, Product  # noqa: WPS433

    if type(expr) is Power and type(rebuilt) is Power:
        return _exchange_sign_out(expr, rebuilt, registry)
    if library_instance(rebuilt, (Wedge, Product)) and not library_rewrite_allowed(rebuilt):
        return rebuilt
    # an evaluation's slot order reads the head's RECORDED symmetry only (a registry declaration;
    # a caller's class grants none): a caller's atom head is an opaque operand there, while the
    # pairing spelling below (_one_slot_pairing) reads the head's semantics and asks strictly
    if library_instance(rebuilt, MultiEval) and not library_rewrite_allowed(rebuilt, declared_head=True):
        return rebuilt
    if library_instance(rebuilt, Wedge):
        return _normalize_wedge(rebuilt, registry)
    split = product_wedge_split(rebuilt, registry)
    if split is None and library_instance(rebuilt, Product) and len(rebuilt.children) > 2:
        from jacopy.central.objects.kind import kind_of  # noqa: WPS433 - the type source sits above algorithms

        if kind_of(rebuilt, registry).kind == "valued_form":
            return _valued_form_normal(rebuilt, registry)
    if split is not None and len(split[1]) >= 2:
        # THE normal form of a product of forms is their wedge (``df·α`` and
        # ``df ∧ α`` are one element; K-SAG F25G4 K3c M-4, K3a M-1)
        scalars, factors = split
        wedge = _normalize_wedge(Wedge(*factors), registry)
        return Product(*scalars, wedge) if scalars else wedge
    from jacopy.core.pairing import Pairing, form_first  # noqa: WPS433

    if library_instance(rebuilt, Pairing):
        if registry is None or not library_rewrite_allowed(rebuilt):
            return rebuilt
        # THE pairing reads form first (KO S-2): a vector-first spelling the registry-free
        # construction kept (``⟨f·X, a⟩``, f a function by declaration) is the same element
        canonical = form_first(rebuilt, registry)
        return rebuilt if canonical is None else canonical
    if not library_instance(rebuilt, MultiEval):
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
