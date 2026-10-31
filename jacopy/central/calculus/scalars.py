"""
Conservative scalar-function recognition (shared by calculus rules).

Moved here from :mod:`jacopy.central.tangent.definitions` (which
re-exports it) so the generic calculus layer can use it without
importing the tangent instantiation.
"""

from __future__ import annotations

from typing import Optional

from jacopy.algebra.commutator import is_certified_derivation
from jacopy.core.expr import Expr, Integer, Neg, Product, Rational, Sum
from jacopy.core.properties import (
    AntiCommuting,
    Graded,
    NonCommuting,
    Scalar,
    plain_degree_zero,
    scalar_contract_certified,
)
from jacopy.core.registry import PropertyRegistry


def is_scalar_function(
    expr: Expr, registry: Optional[PropertyRegistry] = None
) -> bool:
    """Conservative check: is ``expr`` certainly a ``C^∞(M)`` function?

    A thin wrapper over the ONE type source,
    :func:`~jacopy.central.objects.kind.kind_of` (a single source
    avoids two type sources disagreeing): ``True`` exactly when the
    kind is ``"function"`` (or the zero function). There, recursively:
    numerals; symbols declared ``Scalar``/``Graded(0)``; degree-0
    atoms that are not operators (0-forms, Kronecker delta, …);
    evaluations ``⟨α, X⟩``, ``ω(Y…)``; a degree-0 derivation or a
    vector field applied to a function; ``ι_X α`` for a certified
    vector ``X`` and a 1-form ``α``; ``f^n`` with ``n ≥ 0`` an integer;
    bracket values of a bracket declared ``function_valued`` on
    functions; and sums / products / negations of these. Anything
    unrecognized is ``False`` — soundness over completeness.
    """
    from jacopy.central.objects.kind import kind_of  # noqa: WPS433 - central objects sit above this module

    return kind_of(expr, registry).kind in ("function", "zero")


def is_pullable_scalar(
    c: Expr, registry: Optional[PropertyRegistry] = None
) -> bool:
    """May ``c``, a FACTOR of a product in a linear slot, be pulled out of
    the slot as a scalar coefficient? Exactly when it is a ``C^∞(M)``
    function by THE type source
    (:func:`~jacopy.central.objects.kind.kind_of`) and NOT a zero: the
    numeral ``0`` (or any zero ``0·x``) stays in its slot, where THE
    typed zero judgment of that slot decides whether the node is zero
    (``π♯(0·a)`` is not ``0·π♯(a)``: pulled out, the zero would be
    absorbed by the typing of the coefficient, not of the slot —
    K-SAG MERGE2 §9.4, F25 lane R)."""
    from jacopy.central.objects.kind import kind_of  # noqa: WPS433 - central objects sit above this module

    k = kind_of(c, registry)
    return k.kind == "function" and not k.zero


def scalar_split(
    expr: Expr,
    registry: Optional[PropertyRegistry] = None,
    *,
    anywhere: bool = False,
    single_core: bool = False,
    constants_only: bool = False,
):
    """THE scalar pull-out of a product in a ``C^∞``-linear slot:
    ``(scalar, rest)`` with ``expr = scalar · rest``, or ``None``.

    * ``anywhere=False``: only a LEADING pullable factor
      (:func:`is_pullable_scalar`) — ``f·x·y → (f, x·y)``;
    * ``anywhere=True``: every pullable factor, whatever its position
      (degree-0 functions are central), ``scalar`` their product in
      order; ``single_core=True`` asks for exactly ONE remaining factor.

    ``constants_only=True`` pulls ℝ-constants only (THE ℝ-constant test
    :func:`is_real_constant`): the scalar pull-out of a slot that is
    ℝ-linear but not ``C^∞``-linear (a first-order operator's argument,
    ``ℒ^R``'s slots).

    A product of pullable factors only has nothing to pull out of
    (``None``). One function for every linearity rule: a zero factor is
    never a scalar here (it stays in the slot for THE typed zero
    judgment)."""
    if not (isinstance(expr, Product) and len(expr.children) >= 2):
        return None
    kids = expr.children

    def pullable(c):
        return is_pullable_scalar(c, registry) and (not constants_only or is_real_constant(c, registry))

    if not anywhere:
        if not pullable(kids[0]):
            return None
        rest = kids[1:]
        return kids[0], (rest[0] if len(rest) == 1 else Product(*rest))
    flags = [pullable(c) for c in kids]
    scalars = [c for c, ok in zip(kids, flags) if ok]
    rest = [c for c, ok in zip(kids, flags) if not ok]
    if not scalars or not rest or (single_core and len(rest) != 1):
        return None
    if not constants_only and not all(flags[: len(scalars)]):
        # a function factor BEHIND a non-scalar one: it commutes past VALUES
        # (forms, multivectors, tensors, sections of another bundle), never
        # past an OPERATOR — ``D·f`` and ``X·f`` (X a vector field of M) are
        # the compositions D∘f, X∘f (THE order test,
        # kind.commutes_with_functions; K-SAG F25G K3 S-1) — nor past a factor
        # of unknown kind (an ℝ-constant commutes with every ℝ-linear operator)
        from jacopy.central.objects.kind import commutes_with_functions, kind_of  # noqa: WPS433

        for i, ok in enumerate(flags):
            if not ok:
                continue
            constant = is_real_constant(kids[i], registry)
            if any(not flags[j] for j in range(i)) and _declared_noncommuting(kids[i], registry):
                # a degree-0 factor the caller ALSO declared NonCommuting /
                # AntiCommuting: the declarations disagree on whether it may
                # move, and neither is silently chosen — it is never moved
                # past another factor (K-SAG F25-3, F25G2 T2a M-1: a·f2 = f2·a
                # closed on the Graded(0) reading alone); the goal stays open
                return None
            for j in range(i):
                if flags[j]:
                    continue
                if not kind_of(kids[j], registry).known:
                    return None
                if not constant and not commutes_with_functions(kids[j], registry):
                    return None
    scalar = scalars[0] if len(scalars) == 1 else Product(*scalars)
    return scalar, (rest[0] if len(rest) == 1 else Product(*rest))


def _declared_noncommuting(c: Expr, registry: Optional[PropertyRegistry]) -> bool:
    """Does ``c`` hold, anywhere in its tree (children and slots: a product's
    factors, a power's base, a sum's terms, an operator's argument, a slot),
    a symbol the registry declares ``NonCommuting`` or ``AntiCommuting``?
    Such a factor is never moved (conservative; one function — lane O's order
    judgment replaces its body; K-SAG F25-6 pilot P1 correction round S-C:
    ``(f + nc)^(−1)·h·(f + nc)`` and ``f·X(nc)·f^(−1)`` hid the symbol in a
    sum / an application)."""
    if registry is None:
        return False
    from jacopy.core.expr import Symbol
    from jacopy.core.fields import edges
    from jacopy.core.registry import order_properties

    stack, seen = [c], set()
    with registry.untracked():
        while stack:
            n = stack.pop()
            if not isinstance(n, Expr) or id(n) in seen:
                continue
            seen.add(id(n))
            if isinstance(n, Symbol):
                # ONE reading with the product sort (K-SAG F25-4 T5, KS-2): a symbol whose
                # declarations are hidden by the visibility filters is never moved either
                if registry.hides(n, order_properties()) or any(registry.get(n, cls) is not None
                                                               for cls in (NonCommuting, AntiCommuting)):
                    return True
                continue
            try:
                stack.extend(edges(n))
            except Exception:  # noqa: BLE001 - a failing slot accessor holds no symbol we can see
                continue
    return False


def order_conflicts(expr: Expr, registry: Optional[PropertyRegistry]) -> tuple:
    """The symbols of ``expr`` whose declarations disagree on whether they may
    move past another factor: a ``C^∞(M)`` function by THE type source
    (:func:`is_pullable_scalar`) that the caller ALSO declared
    ``NonCommuting`` / ``AntiCommuting`` (:func:`_declared_noncommuting`).
    :func:`scalar_split` never moves such a factor (K-SAG F25-3, F25G2 T2a
    M-1); a verdict that leaves the goal open names them. Sorted by display;
    reads the registry untracked (a report, never a licence)."""
    if registry is None:
        return ()
    from jacopy.core.expr import Symbol
    from jacopy.core.fields import edges

    found, stack, seen = {}, [expr], set()
    with registry.untracked():
        while stack:
            n = stack.pop()
            if not isinstance(n, Expr) or id(n) in seen:
                continue
            seen.add(id(n))
            if isinstance(n, Symbol):
                if _declared_noncommuting(n, registry) and is_pullable_scalar(n, registry):
                    found.setdefault(n._repr_inner(), n)
                continue
            stack.extend(edges(n))
    return tuple(found[k] for k in sorted(found))


def declared_real_constant(
    expr: Expr, registry: Optional[PropertyRegistry], *, record: bool = True
) -> bool:
    """The REGISTRY half of :func:`is_real_constant` (the type source
    :func:`~jacopy.central.objects.kind.kind_of` calls this one, since
    the structural half is ``kind_of`` itself): the effective answers
    for ``expr`` certify an ℝ-constant —
    :func:`~jacopy.core.properties.scalar_contract_certified` on
    ``Scalar`` (shadowing already applied by the registry), ``Graded``,
    ``NonCommuting``, ``AntiCommuting``.

    Reads. A NEGATIVE Scalar answer is pre-filtered with
    :meth:`~jacopy.core.registry.PropertyRegistry.peek` and NOT
    recorded as a hypothesis; a positive one is re-queried with ``get``
    (the visible Scalar) and the three clash answers are read RAW
    (:meth:`~jacopy.core.registry.PropertyRegistry.lookup`, recorded as
    raw facts — a visibility filter never hides a clash), so
    all four become the hypotheses of the step that relies on them. Why the negative is not
    a hypothesis (the documented contract, locked by
    ``test_m1_1_negative_scalar_answers_are_not_hypotheses``): constants
    are functions, so every rewrite the engine performs for a
    non-constant atom stays valid when that atom is later declared
    Scalar — the only rule a Scalar declaration switches ON is the
    contract step ``D(c) = 0``, which runs before every other rule and
    records "``c`` is Scalar"; nothing fires BECAUSE an atom is not a
    constant. The converse direction (a step that used "``c`` is
    Scalar", cited where ``c`` is a function) is refused by the recorded
    positive fact. ``record=False`` (the model oracle) records nothing.
    """
    if registry is None:
        return False
    from contextlib import nullcontext

    with (nullcontext() if record else registry.untracked()):
        if registry.peek(expr, Scalar) is None:
            return False
        # the clash is decided on the RAW declarations: a
        # visibility filter (axioms whitelist / strict mode) narrows
        # which Scalar declaration may be USED, it never hides the
        # Graded / NonCommuting / AntiCommuting that make the
        # expression a non-constant — shadowing in the registry uses
        # the raw declarations for the same reason
        scalar = registry.get(expr, Scalar)  # the visible Scalar: a recorded hypothesis
        raw = tuple(
            registry.lookup(expr, cls, record=record).prop  # recorded as RAW facts
            for cls in (Graded, NonCommuting, AntiCommuting)
        )
        return scalar_contract_certified(scalar, *raw)


def is_real_constant(
    expr: Expr, registry: Optional[PropertyRegistry] = None, *, record: bool = True
) -> bool:
    """THE ℝ-constant test of the Scalar contract (ONE meaning,
    ONE predicate). Every consumer calls
    it: product_rule's ``D(c) = 0`` and the engine's contract step
    (through :func:`annihilates`), sort_product (the free swap and the
    degree), :func:`~jacopy.algebra.derivation.degree_of`,
    AgreementOnGenerators (dropped generators, ``f·D`` coefficients),
    the diagnostics, the Koszul generic-function minting and the model
    oracle (``record=False``).

    ``True`` for a numeral, or for an ATOM that is (1) certified by the
    registry (:func:`declared_real_constant`: effective ``Scalar`` —
    shadowing applied — and no ``Graded(k ≠ 0)`` / symbolic degree /
    ``NonCommuting`` / ``AntiCommuting``) and (2) of ``function`` kind
    for the ONE type source :func:`~jacopy.central.objects.kind.kind_of`
    (a vector field, an operator or a form of non-zero degree declared
    Scalar is NOT a constant — default-reject). Anything else: ``False``.
    """
    if isinstance(expr, (Integer, Rational)):
        return True
    if isinstance(expr, (Neg, Sum, Product)):
        # structural closure: a negation / sum / product
        # whose every leaf is an ℝ-constant is one (constants form a
        # ring) — unless the node ITSELF carries a raw declaration that
        # contradicts constancy (e.g. ``declare(c·k, Graded(1))``)
        if not all(is_real_constant(c, registry, record=record) for c in expr.children):
            return False  # (a negative answer records nothing)
        if registry is not None:
            own = tuple(registry.lookup(expr, cls, record=record).prop
                        for cls in (Graded, NonCommuting, AntiCommuting))
            if not plain_degree_zero(*own):
                return False
        return True
    if registry is None or not expr.is_atom:
        return False
    if not declared_real_constant(expr, registry, record=record):
        return False
    from contextlib import nullcontext
    from jacopy.central.objects.kind import kind_of  # noqa: WPS433 - central objects sit above this module

    with (nullcontext() if record else registry.untracked()):
        return kind_of(expr, registry).kind == "function"


def annihilates(
    op: Expr, arg: Expr, registry: Optional[PropertyRegistry] = None
) -> bool:
    """``op(arg) = 0`` by the Scalar contract: ``op`` a certified
    derivation (:func:`~jacopy.algebra.commutator.is_certified_derivation`)
    and ``arg`` an ℝ-constant (:func:`is_real_constant`). The ONE
    predicate behind product_rule's ``D(c) = 0`` and the engine's
    :class:`~jacopy.proof.expansion.ScalarConstantContract`. The cheap
    structural test runs first."""
    return is_certified_derivation(op, registry) and is_real_constant(arg, registry)
