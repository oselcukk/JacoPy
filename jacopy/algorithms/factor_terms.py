"""
Common-factor collection over sums.

The main pipeline is expansion-oriented (``distribute`` always
multiplies out), which is the right default for cancellation — but it
leaves sums like ``f·A + f·B`` in fully expanded form. This pass pulls
the shared *leading* factor back out: ``f·A + f·B → f·(A + B)``.

Only the leading (leftmost) factor is grouped, which is always sound
for the non-commutative graded products in this codebase: factoring
from the left never reorders anything.

The pass itself is order-reversing w.r.t. ``distribute``, so it must
NOT run inside the same fix-point loop (they would ping-pong). It is
applied by :func:`~jacopy.algorithms.simplify.simplify` as a *final
phase* with an acceptance criterion — the factored candidate (after a
cheap re-collect) is kept only when it is strictly smaller or reaches
structural zero.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

from jacopy.core.expr import Expr, Neg, Product, Sum
from jacopy.core.fields import library_rebuild  # THE rebuild (K-SAG F26 C, KC S-3)
from jacopy.core.trust import library_instance  # THE operand class test (K-SAG F26 C, KC S-2 / M-2)


def _split_term(term: Expr) -> Tuple[int, Tuple[Expr, ...]]:
    """Decompose ``term`` into ``(sign, factors)``; sign is 0/1 for +/−."""
    sign = 0
    while library_instance(term, Neg):
        sign ^= 1
        term = term.arg
    if library_instance(term, Product):
        return sign, tuple(term.children)
    return sign, (term,)


def _rebuild_term(sign: int, factors: Tuple[Expr, ...]) -> Expr:
    if len(factors) == 1:
        core = factors[0]
    else:
        core = Product(*factors)
    return Neg(core) if sign else core


def factor_common(expr: Expr) -> Expr:
    """Group sum terms sharing a leading factor: ``f·A + f·B → f·(A+B)``.

    Bottom-up over the tree. Terms whose whole body *is* the candidate
    factor (no remaining factors) are left ungrouped — ``f + f·A`` is
    not rewritten to ``f·(1 + A)``, that shape rarely helps and would
    need a unit literal.
    """
    if expr.is_atom:
        return expr
    new_children = tuple(factor_common(c) for c in expr.children)
    rebuilt = library_rebuild(expr, new_children)
    if not library_instance(rebuilt, Sum):
        return rebuilt

    groups: Dict[Expr, List[Tuple[int, Tuple[Expr, ...]]]] = {}
    order: List[Expr] = []
    passthrough: List[Expr] = []
    for term in rebuilt.children:
        sign, factors = _split_term(term)
        if len(factors) < 2:
            passthrough.append(term)
            continue
        lead = factors[0]
        if lead not in groups:
            groups[lead] = []
            order.append(lead)
        groups[lead].append((sign, factors[1:]))

    changed = False
    new_terms: List[Expr] = []
    for lead in order:
        members = groups[lead]
        if len(members) < 2:
            new_terms.extend(_rebuild_term(s, (lead,) + rest) for s, rest in members)
            continue
        changed = True
        inner = Sum.make(*(_rebuild_term(s, rest) for s, rest in members))
        new_terms.append(Product(lead, inner))
    new_terms.extend(passthrough)

    if not changed:
        return rebuilt
    return Sum.make(*new_terms)


def _passes(factors, evaluation, registry) -> bool:
    """Every factor written BEHIND ``evaluation`` commutes with it without a
    sign (THE order judgment, :func:`~jacopy.central.calculus.scalars.order_judgment`)."""
    from jacopy.central.calculus.scalars import order_judgment

    behind = False
    for c in factors:
        if c is evaluation:
            behind = True
            continue
        if behind:
            verdict, delta = order_judgment(evaluation, c, registry, module=True)
            if not verdict.admits or delta is None or delta.parity() != 0:
                return False
    return True


def _enters_slot(coeffs, evaluation, registry) -> bool:
    """Every coefficient folded into the VECTOR slot of ``evaluation`` passes
    what is written before that slot: the evaluated head (``f·⟨α, V⟩ =
    ⟨α, f·V⟩``: ``f`` passes ``α``) and, the collected slot of a
    :class:`MultiEval` being its last, every earlier argument slot
    (``f·ω(X, V) = ω(X, f·V)``: ``f`` passes ``ω`` and ``X``). Passing one is
    a move (THE order judgment, the one helper of the pulling direction:
    :func:`~jacopy.central.calculus.scalars.slot_pass_admits`; K-SAG F26-KO r3
    M-2 and r4 M-1, lead decision A: ``f·⟨α_n, X⟩`` is no ``⟨α_n, f·X⟩``,
    ``f·ω(X_n, V)`` no ``ω(X_n, f·V)``). A pairing's head typed a vector is
    no evaluated form (nothing is passed)."""
    from jacopy.central.calculus.scalars import slot_pass_admits, written_before_slot
    from jacopy.central.objects.kind import kind_of
    from jacopy.core.pairing import Pairing

    if library_instance(evaluation, Pairing):
        if kind_of(evaluation.alpha, registry).kind in ("vector", "multivector"):
            return True
        passed = (evaluation.alpha,)
    else:
        # a head declared symmetric / alternating is passed alone (K-SAG F26-KO r5 M-1)
        passed = written_before_slot(evaluation, len(evaluation.args) - 1, registry)
    return slot_pass_admits(passed, coeffs, registry)


def collect_pairings(expr: Expr, registry=None) -> Expr:
    """Collect evaluations sharing a head: ``Σ sᵢ⟨α, Vᵢ⟩ → ⟨α, Σ sᵢVᵢ⟩``
    and ``Σ sᵢ η(Y…, Vᵢ) → η(Y…, Σ sᵢVᵢ)`` (last slot).

    Multilinearity of the pairing / evaluation primitives, applied in
    the collecting direction, on VECTOR slots (a Pairing's vector, a
    vector-slot evaluation). This is what turns a residual like
    ``⟨ω,[[X,Y],Z]⟩ − ⟨ω,[[X,Z],Y]⟩ + ⟨ω,[[Y,Z],X]⟩`` into
    ``⟨ω, (Jacobi sum)⟩`` — a shape a cited vector-level bracket
    identity can then rewrite away. MultiEval terms group by
    ``(head, all-but-last args)`` — after the alternating canonical
    sort (:func:`jacopy.core.order.structural_key`: a leaf before a node
    with edges), compound (bracket) slots land last, so the varying slot
    is the last one. Like :func:`factor_common` it runs in simplify's
    *final phase* with a smaller-or-zero acceptance criterion.

    A coefficient ``s`` is folded into the slot ONLY when it is a
    certified C∞ scalar function
    (:func:`~jacopy.central.calculus.scalars.is_scalar_function` with
    ``registry``): bilinearity is ``C∞(M)``-linearity. A vector field
    or other operator factor is not a coefficient — ``⟨α,U⟩·A`` is the
    vector field ``⟨α,U⟩A``, and moving ``A`` into the slot built the
    non-vector ``A∘U``. Without a registry
    only self-certifying scalars qualify (numerals, evaluations,
    degree-0 non-derivation atoms); declared symbols need the registry.
    A certified scalar commutes with the (scalar-valued) evaluation, so
    it may stand on either side. The certificate is by TYPE, not degree
    (``ι_X α``, ``f²`` fold; the degree-0 vector ``Λ♯(dh)`` or ``m̃(X)``
    does not).
    """
    from jacopy.central.calculus.scalars import is_scalar_function, order_movable
    from jacopy.core.multi_eval import MultiEval
    from jacopy.core.pairing import Pairing

    if expr.is_atom:
        return expr
    new_children = tuple(collect_pairings(c, registry) for c in expr.children)
    rebuilt = library_rebuild(expr, new_children)
    if not library_instance(rebuilt, Sum):
        return rebuilt

    # Group key -> (rebuilder, [(sign, varying slot)]).
    groups: Dict[Tuple, List[Tuple[int, Expr]]] = {}
    keyinfo: Dict[Tuple, Expr] = {}
    order: List[Tuple] = []
    passthrough: List[Expr] = []
    from jacopy.core.expr import Product as _Product

    for term in rebuilt.children:
        sign = 0
        core = term
        while library_instance(core, Neg):
            sign ^= 1
            core = core.arg
        # Scalar COEFFICIENTS fold into the varying slot
        # (``s·⟨α,V⟩`` contributes ``s·V`` — the full bilinearity
        # the docstring promises; the Dorfman right-Leibniz
        # residual needs the coefficient case).
        coeffs: tuple = ()
        if library_instance(core, _Product) and len(core.children) >= 2:
            evals = [
                c
                for c in core.children
                if library_instance(c, (Pairing, MultiEval))
            ]
            rest = [
                c
                for c in core.children
                if not library_instance(c, (Pairing, MultiEval))
            ]
            # a coefficient enters the slot only when THE order judgment lets it move
            # (order_movable; K-SAG F25-6 lane O, KP K-r4: a function also declared
            # NonCommuting / AntiCommuting is moved from neither side into a slot), and a
            # coefficient BEHIND the evaluation first passes it (S-r2: f·w(X, nc·Y)·f^(−1))
            if len(evals) == 1 and all(
                is_scalar_function(c, registry) and order_movable(c, registry).admits for c in rest
            ) and _passes(core.children, evals[0], registry) and _enters_slot(rest, evals[0], registry):
                coeffs = tuple(rest)
                core = evals[0]
        if library_instance(core, Pairing):
            key = ("pairing", core.alpha)
            varying = core.X
        elif library_instance(core, MultiEval) and core.arity >= 1 and core.slot_kind == "vector":
            # VECTOR slots only: the collected slot is a vector-level
            # combination a cited bracket identity can rewrite (the
            # purpose of this pass); collecting a covector / mixed slot
            # builds a form combination no identity targets, which the
            # engine's slot linearity immediately splits again — the
            # collected shape would then hide an exact-form citation
            # from the engine (K1-10: the structural order may put a
            # common compound argument first)
            key = (
                "multieval",
                core.head,
                core.args[:-1],
                core.slot_kind,
            )
            varying = core.args[-1]
        else:
            passthrough.append(term)
            continue
        if coeffs:
            varying = _Product(*coeffs, varying)
        if key not in groups:
            groups[key] = []
            keyinfo[key] = core
            order.append(key)
        groups[key].append((sign, varying))

    def _rebuild_one(key: Tuple, slot: Expr) -> Expr:
        proto = keyinfo[key]
        if key[0] == "pairing":
            return Pairing(proto.alpha, slot)
        return proto.with_args(*(proto.args[:-1] + (slot,)))

    changed = False
    new_terms: List[Expr] = []
    for key in order:
        members = groups[key]
        if len(members) < 2:
            for s, v in members:
                node = _rebuild_one(key, v)
                new_terms.append(Neg(node) if s else node)
            continue
        changed = True
        inner = Sum.make(*((Neg(v) if s else v) for s, v in members))
        new_terms.append(_rebuild_one(key, inner))
    new_terms.extend(passthrough)

    if not changed:
        return rebuilt
    return Sum.make(*new_terms)
