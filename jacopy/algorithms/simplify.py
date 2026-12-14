"""
Full simplification pipeline.

Composes the canonicalization passes into a single fix-point driver.
One round runs, in this order:

    flatten → canonicalize → normalize_alternating → distribute → flatten
    → vanishing_commutators* → absorb_zero_products → sort_product*
    → collect_terms

(* only when a registry is given). Rounds repeat until one makes no
change. Then the expanded comparison asks whether the expression is zero
once every evaluation slot is opened (sums distributed, typed scalars
pulled out of any slot; :func:`_expanded_comparison`) — a comparison the
name order of the atoms does not decide. Otherwise two collecting phases
run outside the loop, ``factor_common`` and then ``collect_pairings``;
each result is kept only when it makes the tree smaller.

The canonicalize step (:mod:`jacopy.algorithms.canonicalize`) folds
constants and Neg (``−(−x) → x``, ``−(a + b) → (−a) + (−b)``),
collapses Power trivialities, moves numeric factors of a Product to
the front, merges like terms in a Sum (``x + x → 2·x``) and sorts the
children of a Sum into the structural term order; ``collect_terms``
at the end of the round is its narrowest slice. The Neg-over-Sum distribution in particular is what allows
cancellations trapped inside a ``Neg(Sum(...))`` envelope to reach
``collect_terms``, without it, identities like Lie Jacobi fail to
close even after full expansion.

The Koszul sort step requires a :class:`PropertyRegistry`, pass one
to enable it, or leave ``registry=None`` to skip sorting entirely (the
vanishing-commutator step is skipped as well; the other passes run
without one). Skipping sort is useful when
factors are intentionally left in non-canonical order or when grading
hasn't been declared yet.

The pipeline iterates until a full pass makes no change, with a
configurable :attr:`max_iterations` safeguard against a misbehaving
rule cycling forever. The default of 64 is deliberately generous for
the algorithm mix we have, each pass is monotone enough in practice
that two or three rounds suffice.
"""

from __future__ import annotations

from typing import Optional

from jacopy.algorithms.base import iter_pass_nodes, pass_edges, pass_scope  # THE descent of the tree passes (F26-MEK 6)
from jacopy.algorithms.canonicalize import canonicalize
from jacopy.algorithms.collect_terms import collect_terms
from jacopy.algorithms.distribute import distribute
from jacopy.algorithms.factor_terms import collect_pairings, factor_common
from jacopy.algorithms.flatten import flatten
from jacopy.algorithms.normalize_alternating import normalize_alternating
from jacopy.algorithms.sort_product import apply_sign, sort_product
from jacopy.core.expr import Expr, Integer, Neg, Product, library_numeral
from jacopy.core.fields import rebuild  # THE rebuild (K-SAG F26 C, KC S-3)
from jacopy.core.registry import PropertyRegistry


def _node_count(expr: Expr) -> int:
    # the size of the tree the passes rewrite (THE descent: a slot counted as a child, K-SAG F26-MEK
    # item 6 — factoring inside ``ι_(f·A + f·B)`` makes it smaller, as it does outside a slot)
    return sum(1 for _ in iter_pass_nodes(expr))


def simplify(
    expr: Expr,
    registry: Optional[PropertyRegistry] = None,
    *,
    max_iterations: int = 64,
) -> Expr:
    """Run the full simplification pipeline to a fix-point.

    If ``registry`` is provided, every :class:`Product` subtree is
    passed through :func:`sort_product` with decidable signs folded
    via :func:`apply_sign`. Symbolic signs are left as-is for now,
    the caller should run :func:`sort_product` directly if they need
    the :class:`Degree` polynomial.

    After the expansion-oriented fix-point, a **factoring phase**
    (:func:`factor_common`) is attempted: it is the inverse direction
    of ``distribute``, so it runs outside the loop and its result is
    kept only when strictly smaller (or structurally zero). This
    catches residuals of the shape ``f·A + f·B`` without ever
    ping-ponging against ``distribute``. A pairing-collecting phase
    (:func:`collect_pairings`) follows under the same rule.

    An expression nested too deeply for the recursive passes raises
    :class:`~jacopy.errors.ExpressionDepthError` (a ``RecursionError``
    and a library error: a resource limit, nothing decided), never a
    bare ``RecursionError`` from inside a pass.

    A compound whose own ``Graded`` declaration contradicts the type its
    operands give it (``Graded(1)`` on ``f + g`` of two functions, a
    caller's subclass alike) raises
    :class:`~jacopy.errors.ConflictingDeclarationError` naming the node: the
    declaration is checked when the typing first reads it, and neither
    reading is chosen. A proof of such a goal is ``RESIDUAL``.

    Outside a proof, a rewrite may use generic conditions (e.g. k > 0) that
    are not recorded; only prove/certify results carry recorded requirements.
    """
    from jacopy.errors import ExpressionDepthError  # noqa: WPS433
    from jacopy.proof.registry_facts import current_context, registry_context  # noqa: WPS433 - the judgment's context

    try:
        if registry is not None and current_context() is None:
            # the registry the definedness / zero judgments read in the
            # registry-free passes (canonicalization); without one they are
            # conservative (K-SAG F25)
            with registry_context(registry):
                return _simplify(expr, registry, max_iterations)
        return _simplify(expr, registry, max_iterations)
    except ExpressionDepthError:
        raise
    except RecursionError:
        # the stack is unwound here: report the limit as what it is
        raise ExpressionDepthError(
            "simplify: the expression is nested too deeply for the recursive passes "
            "(Python's recursion limit); nothing about it was decided") from None


def _simplify(expr: Expr, registry, max_iterations: int) -> Expr:
    from jacopy.core.trust import library_rewrite_allowed  # noqa: WPS433

    if not library_rewrite_allowed(expr, pipeline=True):
        return _simplify_around(expr, registry, max_iterations)
    current = _expansion_loop(expr, registry, max_iterations)

    # The expanded comparison (before the collecting phases; see
    # :func:`_expanded_comparison`): the name order decides nothing there.
    if _expanded_comparison(current, registry, max_iterations):
        return Integer(0)

    # Final collecting phases (outside the expansion loop; see
    # docstring). Both run in the reverse direction of ``distribute``,
    # so they only keep their result under the smaller-or-zero
    # acceptance criterion.
    for pass_fn in (
        factor_common,
        lambda e: collect_pairings(e, registry),
    ):
        for _ in range(8):
            candidate = pass_fn(current)
            if candidate == current:
                break
            candidate = canonicalize(collect_terms(flatten(candidate)))
            if _node_count(candidate) < _node_count(current):
                current = candidate
            else:
                break
    return current


#: The largest number of terms the expanded comparison may build (a
#: name-independent estimate: the product of the slot sums' lengths, summed
#: over the terms); a larger expression keeps its largest sites closed (see
#: :func:`_closed_sites`) or the collected comparison only.
#:
#: The value is measured (K-SAG F26 ADBAGLI limit measurement): the comparison
#: costs about 1.5 ms per opened term per call, linear in the size, so one call
#: stays within about 1 s at 512. Up to the limit the verdict does not depend
#: on symbol names. Above it, the verdict of a true identity may still depend on
#: them (it may stay RESIDUAL under some names); a false identity never closes.
#: The root fix (a name-independent collecting phase) is deferred.
EXPANDED_COMPARISON_LIMIT = 512


def _expanded_comparison(expr: Expr, registry, max_iterations: int) -> bool:
    """Is ``expr`` zero once every evaluation slot is opened? The comparison
    phase that no name order decides (K-SAG F26 name dependence, items 1
    and 2).

    The collecting phases below group evaluations by their written shape —
    by all slots but the last, with a coefficient folded into the last slot,
    and products by their leading factor — and which atom stands last or
    leads is the structural order's, so the names decide it: ``B(X, f·V)``
    and ``f·B(X, V)`` met or missed by the spelling of ``X`` and ``V``. Here,
    before those phases, the expression is opened instead: in every
    :class:`~jacopy.core.multi_eval.MultiEval` argument slot and in either
    operand of a :class:`~jacopy.core.pairing.Pairing`, a sum is distributed
    (multilinearity) and a typed scalar factor is pulled out of ANY slot
    (``C^∞``-linearity; THE pull-out
    :func:`~jacopy.central.calculus.scalars.scalar_split` with what is
    written before the slot, so only a pull THE order judgment admits without
    a condition moves — the principle of the collecting direction,
    :func:`~jacopy.algorithms.factor_terms.collect_pairings`). Only a typed
    site is opened (:func:`~jacopy.proof.kernel.extensionality.typed_site`).
    The opened expression runs through the expansion loop once more; its
    signed monomials, coefficients outside, cancel whatever the names.

    Only the verdict "zero" is taken from here: otherwise the collected form
    of the expression stands (the shape a cited bracket identity needs), and
    the opened form is never fed back to the collecting phases (no
    split / collect cycle). Within a proof this is part of the recorded
    simplifier step, which the kernel replays. When opening every site would
    build more than :data:`EXPANDED_COMPARISON_LIMIT` terms (a
    name-independent size estimate), the largest sites stay closed
    (:func:`_closed_sites`; gate r12 SA S2: above the limit the collecting
    phases decided again, by the names); when no choice fits, nothing opens."""
    from jacopy.core.expr import Sum  # noqa: WPS433
    from jacopy.core.trust import library_instance  # noqa: WPS433

    if not library_instance(expr, Sum) or not _has_evaluation(expr):
        return False
    closed = _closed_sites(expr)
    if closed is None:
        return False
    opened = _open_slots(expr, registry, closed)
    if opened is expr:
        return False
    return _expansion_loop(opened, registry, max_iterations) == Integer(0)


def _closed_sites(expr: Expr):
    """The evaluation sites the expanded comparison leaves closed: none when
    opening every site fits :data:`EXPANDED_COMPARISON_LIMIT`; otherwise every
    site whose own opened size (:func:`_site_size`) is at least ``t``, for the
    largest ``t`` with which the estimate fits; ``None`` when none fits.

    Leaving a site closed is sound (opening is an equivalence; a zero reached
    with a closed site is a zero) and costs only completeness. The set is read
    from sizes and structural equality alone (every occurrence of an equal
    site is closed alike), so no name order chooses it: ``u·⟨b, U⟩ + u·⟨b, W⟩
    − u·⟨b, U + W⟩`` with a large ``u = ⟨a, X₀ + … + Xₙ₋₁⟩`` cancels with ``u``
    closed under every name order (K-SAG F26 gate r12 SA S2)."""
    closed = frozenset()
    if _opened_size(expr, closed) <= EXPANDED_COMPARISON_LIMIT:
        return closed
    sizes = {}
    for n in _evaluation_sites(expr, closed):
        if n not in sizes:
            sizes[n] = _site_size(n)
    for t in sorted({s for s in sizes.values() if s > 1}, reverse=True):
        closed = frozenset(n for n, s in sizes.items() if s >= t)
        if _opened_size(expr, closed) <= EXPANDED_COMPARISON_LIMIT:
            return closed
    return None


def _evaluation_sites(expr: Expr, closed):
    """The evaluation sites (MultiEval, Pairing) in ``expr`` outside the
    ``closed`` ones (a closed site and everything below it are skipped)."""
    from jacopy.core.multi_eval import MultiEval  # noqa: WPS433
    from jacopy.core.pairing import Pairing  # noqa: WPS433
    from jacopy.core.trust import library_instance  # noqa: WPS433

    stack = [expr]
    while stack:
        node = stack.pop()
        if closed and node in closed:
            continue
        if library_instance(node, (MultiEval, Pairing)):
            yield node
        stack.extend(e for e in reversed(pass_edges(node)) if isinstance(e, Expr))


def _slot_growth(site: Expr) -> int:
    """The product of the slot sums' lengths of one evaluation site."""
    from jacopy.core.expr import Sum  # noqa: WPS433
    from jacopy.core.multi_eval import MultiEval  # noqa: WPS433
    from jacopy.core.trust import library_instance  # noqa: WPS433

    slots = site.args if library_instance(site, MultiEval) else (site.alpha, site.X)
    size = 1
    for s in slots:
        if library_instance(s, Sum):
            size *= len(s.children)
    return size


def _site_size(site: Expr) -> int:
    """The number of terms opening ``site`` and every site below it builds at
    most (the count of :func:`_opened_size` for one site)."""
    size = 1
    for n in _evaluation_sites(site, frozenset()):
        size *= _slot_growth(n)
    return size


def _has_evaluation(expr: Expr) -> bool:
    from jacopy.core.multi_eval import MultiEval  # noqa: WPS433
    from jacopy.core.pairing import Pairing  # noqa: WPS433
    from jacopy.core.trust import library_instance  # noqa: WPS433

    return any(library_instance(n, (MultiEval, Pairing)) for n in iter_pass_nodes(expr))


def _opened_size(expr: Expr, closed=frozenset()) -> int:
    """The number of terms opening ``expr`` builds at most: per summand, the
    product over its evaluation slots of the slot sum's length (a site in
    ``closed``, and everything below it, counts as nothing to open)."""
    total = 0
    for term in expr.children:
        size = 1
        for n in _evaluation_sites(term, closed):
            size *= _slot_growth(n)
        total += size
    return total


def _open_slots(expr: Expr, registry, closed=frozenset()) -> Expr:
    """``expr`` with every evaluation slot opened (bottom-up; see
    :func:`_expanded_comparison`): ``ω(…, U + V, …) → ω(…, U, …) + ω(…, V, …)``,
    ``ω(…, f·V, …) → f·ω(…, V, …)``, ``ω(…, −V, …) → −ω(…, V, …)`` in any
    argument slot, and the same for either operand of a pairing. A site in
    ``closed`` is left as it is, with everything below it. ``expr`` itself when nothing opens."""
    from jacopy.algorithms.base import map_edges  # noqa: WPS433
    from jacopy.core.multi_eval import MultiEval  # noqa: WPS433
    from jacopy.core.pairing import Pairing  # noqa: WPS433
    from jacopy.core.trust import library_instance  # noqa: WPS433

    from jacopy.core.trust import library_rewrite_allowed  # noqa: WPS433

    if closed and expr in closed:
        return expr
    e = map_edges(expr, lambda c: _open_slots(c, registry, closed))
    if not library_instance(e, (MultiEval, Pairing)) or not library_rewrite_allowed(e, deep=True):
        # an evaluation site is opened only when the site and everything below it are the library's own
        # (the engine's gate of a rule site: a caller's node, numeral or atom is not read through)
        return e
    if library_instance(e, MultiEval):
        opened = _open_multi_eval(e, registry)
    elif library_instance(e, Pairing):
        opened = _open_pairing(e, registry)
    else:
        return e
    return e if opened is None else _open_slots(opened, registry, closed)


def _open_multi_eval(e: Expr, registry):
    from jacopy.central.calculus.scalars import written_before_slot  # noqa: WPS433
    from jacopy.core.expr import Sum  # noqa: WPS433
    from jacopy.core.trust import library_instance  # noqa: WPS433
    from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

    args = list(e.args)
    for i, a in enumerate(args):
        if library_instance(a, Sum):
            if not typed_site(e, registry):
                return None
            return Sum(*(e.with_args(*(args[:i] + [t] + args[i + 1:])) for t in a.children))
    for i, a in enumerate(args):
        passed = written_before_slot(e, i, registry)
        negated = _unconditional_negation(a, passed, registry)
        if negated is not None:
            if not typed_site(e, registry):
                return None
            return Neg(e.with_args(*(args[:i] + [negated] + args[i + 1:])))
        split = _unconditional_pull(a, passed, registry)
        if split is not None:
            if not typed_site(e, registry):
                return None
            scalar, rest = split
            return Product(scalar, e.with_args(*(args[:i] + [rest] + args[i + 1:])))
    return None


def _open_pairing(e: Expr, registry):
    from jacopy.central.objects.kind import kind_of  # noqa: WPS433
    from jacopy.core.expr import Sum  # noqa: WPS433
    from jacopy.core.pairing import Pairing, with_role_replaced  # noqa: WPS433
    from jacopy.core.trust import library_instance  # noqa: WPS433
    from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

    for slot in (e.alpha, e.X):
        if library_instance(slot, Sum):
            if not typed_site(e, registry):
                return None
            return Sum(*(with_role_replaced(e, slot, t) for t in slot.children))
    for slot in (e.alpha, e.X):
        # as PairingVectorScalarDefinition reads it: the factor leaving a slot passes the other
        # operand unless that operand is a vector (a section of the slot's module)
        other = e.X if slot is e.alpha else e.alpha
        passed = () if kind_of(other, registry).kind in ("vector", "multivector") else (other,)
        negated = _unconditional_negation(slot, passed, registry)
        if negated is not None:
            if not typed_site(e, registry):
                return None
            return Neg(with_role_replaced(e, slot, negated))
        split = _unconditional_pull(slot, passed, registry)
        if split is not None:
            if not typed_site(e, registry):
                return None
            scalar, rest = split
            return Product(scalar, with_role_replaced(e, slot, rest))
    return None


def _unconditional_negation(slot: Expr, passed, registry):
    """The negated operand of a negation in a slot, read as the scalar ``−1`` pulled out
    (``ω(…, −V, …) = −ω(…, V, …)``; an explicit ``−1`` coefficient is a negation after canonicalize), under
    the rule of :func:`_unconditional_pull`: ``−1`` passes ``passed`` only when every requirement of the
    pass is ``DEFINED`` by THE order judgment (K-SAG F26 gate r12 SA S1: a negation left in a slot went to
    the collecting phases, whose grouping the names decide). The operand or ``None``."""
    from jacopy.central.calculus.scalars import slot_pass_requirements  # noqa: WPS433
    from jacopy.core.trust import library_instance  # noqa: WPS433
    from jacopy.proof.judgment import Status, judge  # noqa: WPS433

    if not library_instance(slot, Neg):
        return None
    reqs = slot_pass_requirements(tuple(passed), (Integer(-1),), registry)
    if all(judge(r, registry).status is Status.DEFINED for r in reqs):
        return slot.arg
    return None


def _unconditional_pull(slot: Expr, passed, registry):
    """THE pull-out of ``slot`` (:func:`~jacopy.central.calculus.scalars.scalar_split`: the moves inside the
    product) whose pulled factors pass ``passed`` — what is written before the slot — with no condition:
    every requirement of the pass (:func:`~jacopy.central.calculus.scalars.slot_pass_requirements`) is
    ``DEFINED`` by THE order judgment, so the simplifier step needs no declaration (a conditional or refused
    pass leaves the slot closed). ``(scalar, rest)`` or ``None``."""
    from jacopy.central.calculus.scalars import scalar_split, slot_pass_requirements  # noqa: WPS433
    from jacopy.core.trust import library_instance  # noqa: WPS433
    from jacopy.proof.judgment import Status, judge  # noqa: WPS433

    split = scalar_split(slot, registry, passes=(), anywhere=True, single_core=True)  # the moves inside the slot
    if split is None:
        return None
    scalar, _ = split
    pulled = scalar.children if library_instance(scalar, Product) else (scalar,)
    if all(judge(r, registry).status is Status.DEFINED for r in slot_pass_requirements(tuple(passed), pulled, registry)):
        return split
    return None


def _expansion_loop(expr: Expr, registry, max_iterations: int) -> Expr:
    """The expansion-oriented fix-point of :func:`simplify` (one round: the
    module docstring's order)."""
    current = expr
    for _ in range(max_iterations):
        # 1. Flatten associative chains.
        step = flatten(current)
        # 2. Normalize Neg / numeric folds. In particular, Neg-over-Sum
        #    distribution here produces new Sums that the subsequent
        #    ``distribute`` pass then pushes through any enclosing
        #    Products. Running canonicalize *before* distribute is what
        #    lets identities like Lie Jacobi close.
        step = canonicalize(step)
        # 2b. Alternating canonical form: sorted arguments + parity
        #     sign + repeated-argument zero. Makes orientation-flipped
        #     evaluation terms cancel in collect_terms for free.
        step = normalize_alternating(step, registry)
        # 3. Multiply out Products over Sums.
        step = distribute(step)
        # 4. Re-flatten, distribute can leave freshly exposed
        #    associative chains (a * (b*c) branches that were behind
        #    a Sum) that would confuse sort_product.
        step = flatten(step)
        if registry is not None:
            step = vanishing_commutators(step, registry)
        step = absorb_zero_products(step, registry)
        if registry is not None:
            step = _sort_all_products(step, registry)
        step = collect_terms(step)
        if step == current:
            break
        current = step
    return current


def _simplify_around(expr: Expr, registry, max_iterations: int) -> Expr:
    """``expr`` holds a caller's subclass of a concrete library class (K-SAG
    F26 C, THE gate :func:`jacopy.core.trust.library_rewrite_allowed`): the
    pipeline runs on each edge (a subtree of library nodes only is simplified
    whole), the node is rebuilt with them — a caller's node in its own class,
    never read or rewritten as the library class — and a library node around a
    caller's node gets only the gated canonical form at its own level (the
    caller's node an opaque operand: ``MyFlat(g)(X) + a`` is ordered)."""
    from jacopy.core.trust import library_node  # noqa: WPS433

    old = pass_edges(expr)  # THE descent; a caller node whose accessor fails: () — left as it is
    if not old:
        return expr
    with pass_scope(expr):
        new = tuple(_simplify(e, registry, max_iterations) if isinstance(e, Expr) else e for e in old)
    out = rebuild(expr, new)
    if library_node(out) and not out.is_atom:
        out = canonicalize(out)
    return out


def is_zero_product(expr: Expr, registry: Optional[PropertyRegistry] = None, *, operator: bool = False) -> bool:
    """Is ``expr``, a :class:`Product` with a zero factor, the zero? THE
    typed structural zero judgment
    (:func:`jacopy.proof.kernel.extensionality.structurally_zero`): in
    OPERATOR position (the operator of an ``Act``) the slots
    ``"operator"`` and ``"vector_field"``; in value position the zero of
    ANY slot. ``0·x``
    with ``x`` undefined or untyped (``0·0^(−1)``, ``0·⟨α,β⟩``, an
    undeclared ``h·0``) is not."""
    from jacopy.proof.kernel.extensionality import ZERO_SLOTS, structurally_zero  # noqa: WPS433 - the judgment sits above algorithms

    slots = ("operator", "vector_field") if operator else ZERO_SLOTS
    return any(structurally_zero(expr, registry, s) for s in slots)


def _has_zero_factor(expr: Expr) -> bool:
    from jacopy.core.trust import library_instance  # noqa: WPS433

    return library_instance(expr, Product) and any(c == Integer(0) for c in expr.children)


def absorb_zero_products(expr: Expr, registry: Optional[PropertyRegistry] = None, *, operator: bool = False) -> Expr:
    """``0·x → 0`` wherever :func:`is_zero_product` holds (bottom-up; the
    operator of an ``Act`` is judged in operator position). A node the
    typing knows to be ILL-TYPED (``kind_of`` mismatch: ``ω(X, 0·β)`` holds
    the zero 1-form in a vector slot) is left as it is: absorbing its zero
    operand into the numeral 0 would make it look typed (K-SAG F25, T2a S6
    — the position's slot decides, not "a zero of some slot")."""
    from jacopy.central.objects.kind import kind_cache  # noqa: WPS433

    with kind_cache(registry):
        return _absorb(expr, registry, operator)


def _ill_typed(expr: Expr, registry) -> bool:
    from jacopy.central.objects.kind import is_ill_typed  # noqa: WPS433

    return is_ill_typed(expr, registry)


def _absorb(expr: Expr, registry, operator: bool) -> Expr:
    old = pass_edges(expr)  # THE descent of the tree passes (K-SAG F26-MEK item 6)
    if not old:
        return expr
    out = _absorb_inside(expr, old, registry, operator)
    if out is not expr and _ill_typed(expr, registry):
        return expr  # an ill-typed node keeps its operands (checked only when something was absorbed)
    return out


def _operator_edge(expr: Expr):
    """The index of the edge of ``expr`` that stands in OPERATOR position —
    the operator of an application ``D(a)`` (edge 0 of an ``Act``) — or
    ``None``. A position, not a descent: every edge is descended alike."""
    from jacopy.algebra.derivation import Act  # noqa: WPS433

    return 0 if isinstance(expr, Act) else None


def _absorb_inside(expr: Expr, old, registry, operator: bool) -> Expr:
    from jacopy.core.trust import library_rewrite_allowed  # noqa: WPS433

    # every edge, the operand slots of a parametric node (ρ(0·u), [0·u, v]_E)
    # as a child: a typed zero there is absorbed like a child's — the node is
    # typed, so the zero fits its slot (K-SAG F25: THE traversal,
    # core.fields.edges); the operator of an application is judged in
    # operator position
    head = _operator_edge(expr)
    with pass_scope(expr):
        new = tuple(_absorb(x, registry, i == head) if isinstance(x, Expr) else x for i, x in enumerate(old))
    out = expr if all(a is b for a, b in zip(new, old)) else rebuild(expr, new)
    if head is not None:
        op, arg = new
        if op == Integer(0):
            from jacopy.proof.kernel.extensionality import zero_by_linearity  # noqa: WPS433

            if library_rewrite_allowed(expr, (op, arg)) and zero_by_linearity(op, "operator", ((arg, "any"),), registry):
                return Integer(0)  # the zero operator on a typed argument (as in algorithms.product_rule)
        return out
    if _has_zero_factor(out) and library_rewrite_allowed(out) and is_zero_product(out, registry, operator=operator):
        return Integer(0)
    if _zero_linear_node(out, registry, operator):
        return Integer(0)
    return out


def _zero_linear_node(expr: Expr, registry, operator: bool) -> bool:
    """A library node LINEAR in an operand that is the numeral 0 after the
    absorption below it — ``ι_0``, ``L_0``, ``[X, 0]_VF``, ``ρ(0)``,
    ``[0, u]_E`` — is the zero by THE typed structural zero judgment
    (:func:`is_zero_product` → :func:`~jacopy.proof.kernel.extensionality.structurally_zero`:
    its table of linear operands, the other operands typed for their slots).
    Asked only when an edge IS the numeral 0, so the walk stays linear
    (K-SAG F25-3, F25G2 K3 M-1: ``ι_0(B)``, ``[X, 0·Y]_VF``, ``L_{0·X} a``
    were left standing, and the prove gate typed them as zero)."""
    from jacopy.core.fields import edges  # noqa: WPS433

    from jacopy.core.expr import Neg, Sum  # noqa: WPS433
    from jacopy.core.trust import library_instance  # noqa: WPS433

    if library_instance(expr, (Integer, Product, Sum, Neg)):
        return False  # sums / negations of zeros are the canonical form's (collect_terms)
    try:
        es = edges(expr)
    except Exception as exc:  # noqa: BLE001 - a failing slot accessor holds nothing we can see
        from jacopy.proof.expansion import caller_interrupt  # noqa: WPS433 - the caller's interrupt passes

        if caller_interrupt(exc):
            raise
        return False
    if not any(library_numeral(x) and x == Integer(0) for x in es):
        return False
    from jacopy.core.trust import library_rewrite_allowed  # noqa: WPS433

    if not library_rewrite_allowed(expr, es):
        return False  # a caller's node is not the library's linear node (K-SAG F26 C)
    return is_zero_product(expr, registry, operator=operator)


def vanishing_commutators(expr: Expr, registry: PropertyRegistry) -> Expr:
    """``[a, b] → 0`` (bottom-up) for every graded commutator THE order
    judgment reads as zero
    (:func:`~jacopy.central.calculus.scalars.commutator_vanishes`: the
    caller's order relation of the pair, of the commutator's own sign; read
    and recorded there, so the verdict's ``requires`` carry the axiom).
    K-SAG F26-T fix round 4 (K1 r4 K-2, KT r4 K-3): the relation a caller
    declares as ``Commutator(D, E)`` + ``Vanishes()`` — or as
    ``AntiCommute`` / ``Commute`` of that sign — closes in its own spelling
    ``[D, E] = 0`` too. A caller's commutator node is not rewritten.

    Not inside the OPERATOR of an application (``[D, E](a)``, ``(2·[D, E])(a)``):
    an applied commutator is unfolded by the product rule into nested
    applications (``D(E(a)) + E(D(a))``), which no relation reaches yet
    (K1 r4 K-7 / KT r4 K-2, recorded); rewriting it here would close it on
    the paths that simplify before they unfold and leave it open on the
    others — two verdicts for one statement."""
    from jacopy.algebra.commutator import Commutator  # noqa: WPS433 - the algebra layer
    from jacopy.central.calculus.scalars import commutator_vanishes  # noqa: WPS433 - THE order judgment
    from jacopy.core.trust import library_instance  # noqa: WPS433 - a caller's commutator is no library one

    # (the pipeline runs on a tree of library nodes only: _simplify's gate, library_rewrite_allowed(pipeline=True))
    # Every edge (THE descent, K-SAG F26-MEK item 6: ``ρ([D, E]·u)`` as ``[D, E]·u``); the operator of an
    # application and everything below it, its slots included, is "applied".
    def walk(e: Expr, applied: bool) -> Expr:
        old = pass_edges(e)
        if not old:
            return e
        head = _operator_edge(e)
        with pass_scope(e):
            kids = tuple(walk(x, applied or i == head) if isinstance(x, Expr) else x for i, x in enumerate(old))
        out = e if all(a is b for a, b in zip(kids, old)) else rebuild(e, kids)
        if applied:
            return out  # in the operator of an application: left to the product rule's unfolding
        if library_instance(out, Commutator) and commutator_vanishes(out.a, out.b, registry):
            return Integer(0)
        return out

    return walk(expr, False)


def _sort_all_products(expr: Expr, registry: PropertyRegistry) -> Expr:
    """Apply :func:`sort_product` recursively, folding decidable signs.

    A Product whose sign parity is symbolic is left unsorted: we
    cannot fold an unknown ``(-1)^{|α||β|}`` into the tree without a
    dedicated representation, and silently dropping it would be
    wrong. :func:`sort_product` still gets called so grading is
    validated even in that case. Through every edge, the slots as the
    children (THE descent, K-SAG F26-MEK item 6).
    """
    old = pass_edges(expr)
    if not old:
        return expr
    with pass_scope(expr):
        new = tuple(_sort_all_products(e, registry) if isinstance(e, Expr) else e for e in old)
    rebuilt = rebuild(expr, new)
    from jacopy.core.trust import library_instance, library_rewrite_allowed  # noqa: WPS433

    if library_instance(rebuilt, Product) and not library_rewrite_allowed(rebuilt):
        return rebuilt  # a caller's node among the factors (K-SAG F26 C): not sorted
    if library_instance(rebuilt, Product) and _has_zero_factor(rebuilt):
        return rebuilt  # a zero product the typed zero judgment did not absorb: left inert
    if library_instance(rebuilt, Product):
        from jacopy.errors import UngradedFactorError  # noqa: WPS433

        try:
            sorted_expr, sign_exp = sort_product(rebuilt, registry)
        except UngradedFactorError:
            # a factor with no grading (an undeclared operator's value
            # A(g), a NonCommuting symbol): its place in the graded order
            # is unknown — the product stays as written, never reordered
            # (a normalizer does not raise on a modelling gap: the goal
            # stays open; K-SAG F25-R, T2a K6)
            return rebuilt
        parity = sign_exp.parity()
        if parity is None:
            # Sign is symbolic, leave the Product in its pre-sort
            # order. An unsorted-but-valid product is strictly better
            # than a wrong one.
            return rebuilt
        return apply_sign(sorted_expr, sign_exp)
    return rebuilt
