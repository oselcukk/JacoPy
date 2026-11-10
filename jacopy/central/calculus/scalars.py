"""
Conservative scalar-function recognition (shared by calculus rules).

Moved here from :mod:`jacopy.central.tangent.definitions` (which
re-exports it) so the generic calculus layer can use it without
importing the tangent instantiation.
"""

from __future__ import annotations

from typing import Optional

from jacopy.algebra.commutator import is_certified_derivation
from jacopy.core.expr import Atom, Expr, Integer, Neg, Product, Rational, Sum
from jacopy.core.properties import (
    AntiCommuting,
    Graded,
    NonCommuting,
    Scalar,
    plain_degree_zero,
    scalar_contract_certified,
)
from jacopy.core.registry import PropertyRegistry
from jacopy.core.trust import library_instance  # THE operand class test (K-SAG F26 C; MERGE-F26-OC)
from jacopy.core.trust import opaque_identity  # an opaque compound hides its content (MERGE-F26-OC fix round 1)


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
    c: Expr, registry: Optional[PropertyRegistry] = None, *, passes
) -> bool:
    """May ``c``, a FACTOR of a product in a linear slot, be pulled out of
    the slot as a scalar coefficient? Exactly when it is a ``C^∞(M)``
    function by THE type source
    (:func:`~jacopy.central.objects.kind.kind_of`) and NOT a zero: the
    numeral ``0`` (or any zero ``0·x``) stays in its slot, where THE
    typed zero judgment of that slot decides whether the node is zero
    (``π♯(0·a)`` is not ``0·π♯(a)``: pulled out, the zero would be
    absorbed by the typing of the coefficient, not of the slot —
    K-SAG MERGE2 §9.4, F25 lane R) — and THE order judgment lets it leave
    its place (:func:`order_movable`: a function the caller also declared
    ``NonCommuting`` / ``AntiCommuting`` stays in its slot; K-SAG F25-6
    lane O). The typing half alone is :func:`is_nonzero_function`.

    ``passes`` (required, no default; MERGE-F26-OC fix round 2, item 1): the
    operands written OUTSIDE the factor's product, before its slot, that the
    pulled factor passes (a head, earlier slots: :func:`written_before_slot`);
    ``()`` when it passes nothing outside its product. Passing one is a move:
    THE order judgment (:func:`slot_pass_admits`), the judgment a rule's
    declared requirements ask (:func:`pull_requirements` ``passes=``)."""
    return (is_nonzero_function(c, registry) and order_movable(c, registry).admits
            and (not passes or slot_pass_admits(passes, (c,), registry)))


def is_nonzero_function(
    c: Expr, registry: Optional[PropertyRegistry] = None
) -> bool:
    """THE typing half of :func:`is_pullable_scalar`: ``c`` is a ``C^∞(M)``
    function by THE type source and not a zero (no order question)."""
    from jacopy.central.objects.kind import kind_of  # noqa: WPS433 - central objects sit above this module

    k = kind_of(c, registry)
    return k.kind == "function" and not k.zero


def scalar_split(
    expr: Expr,
    registry: Optional[PropertyRegistry] = None,
    *,
    passes,
    anywhere: bool = False,
    single_core: bool = False,
    constants_only: bool = False,
    leads: bool = False,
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
    judgment).

    ``leads=True``: the slot LEADS the written expression (the head slot of
    an evaluation, ``⟨f·α, X⟩``): its leading functions are pulled out in
    their written order by THE order-preserving pull
    (:func:`order_leading_pull`), a function declared ``NonCommuting``
    included — nothing is passed (K-SAG F26-KO r2 M-3, lead decision A).

    ``passes`` (required, no default; MERGE-F26-OC fix round 2, item 1): the
    operands written OUTSIDE ``expr`` before its slot that a pulled factor
    passes — the head and the earlier slots of an evaluation
    (:func:`written_before_slot`), the evaluated form of ``⟨α, f·X⟩`` — or
    ``()``, nothing outside the product (a product read as a wedge, a degree
    reading). The moves inside the product are judged here; passing an
    operand of ``passes`` is a move too, judged by THE same order judgment
    (:func:`slot_pass_admits`) the rule's declared requirements ask
    (:func:`pull_requirements` ``passes=``): a split whose factor may not
    pass is ``None``. A leading slot passes nothing: ``leads=True`` with a
    non-empty ``passes`` is refused (``ValueError``)."""
    passes = tuple(passes)
    if leads and passes:
        raise ValueError("scalar_split: a leading slot passes nothing (leads=True with passes)")
    if not (isinstance(expr, Product) and len(expr.children) >= 2):
        return None
    kids = expr.children
    lead_n = order_leading_pull(kids[:-1], registry) if leads and not constants_only else 0

    def pullable(c):
        # THE order judgment's one-factor half (order_movable): a function the caller ALSO declared
        # NonCommuting / AntiCommuting (anywhere in its tree) is never pulled out of its slot, the
        # LEADING one included (K-SAG F25-6 lane O; F25G5 K3d K-1, K3e M-2: ⟨a, nc·X⟩ = nc·a(X))
        return (is_nonzero_function(c, registry) and (not constants_only or is_real_constant(c, registry))
                and order_movable(c, registry).admits)

    if not anywhere:
        if not (lead_n or pullable(kids[0])):
            return None
        if passes and not slot_pass_admits(passes, (kids[0],), registry):
            return None  # the pulled factor would pass an operand written before the slot
        rest = kids[1:]
        return kids[0], (rest[0] if len(rest) == 1 else Product(*rest))
    flags = [i < lead_n or pullable(c) for i, c in enumerate(kids)]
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
        from jacopy.central.objects.kind import kind_of  # noqa: WPS433

        for i, ok in enumerate(flags):
            if not ok:
                continue
            # a degree-0 factor the caller ALSO declared NonCommuting / AntiCommuting is not pullable
            # (order_movable, above); every move past a factor before it is THE order judgment's
            # (K-SAG F25-3, F25G2 T2a M-1; the legacy guard retired in lane O step 9)
            for j in range(i):
                if flags[j]:
                    continue
                if not kind_of(kids[j], registry).known:
                    return None
                # THE order judgment of the pair, read in the C∞-module (a linear slot)
                verdict, delta = order_judgment(kids[j], kids[i], registry, module=True)
                if verdict.status is not _defined() or delta.parity() != 0:
                    return None
    if passes and not slot_pass_admits(passes, scalars, registry):
        return None  # a pulled factor would pass an operand written before the slot
    scalar = scalars[0] if len(scalars) == 1 else Product(*scalars)
    return scalar, (rest[0] if len(rest) == 1 else Product(*rest))


# --------------------------------------------------------------------- #
# THE order judgment (K-SAG F25-6 lane O; lead decision 3 of F25G5)      #
# --------------------------------------------------------------------- #

#: The node budget of one order scan: a factor whose tree is larger is not
#: read (UNRECOGNIZED ``budget``, never a permission).
ORDER_SCAN_BUDGET = 4096


class OrderProfile:
    """What the order declarations of ONE factor say, read over its whole
    identity graph (children, slots, references, payload: a power's base, a
    sum's terms, an operator's argument, a slot of an evaluation).

    * ``conflicting`` — nodes typed a ``C^∞(M)`` function by THE type source
      (:func:`is_pullable_scalar`) that the caller ALSO declared
      ``NonCommuting`` / ``AntiCommuting``: the declarations disagree on
      whether the node may move, and neither reading is chosen;
    * ``noncommuting`` — the other ``NonCommuting`` declared nodes;
    * ``even`` — ``AntiCommuting`` nodes that are graded VALUES (a form, a
      multivector, a ``Graded`` element) of a concrete EVEN degree by THE
      degree law (:func:`~jacopy.algebra.derivation.degree_of`): the
      product of values is graded commutative, so the declaration
      contradicts the degree (like ``Graded(0)`` + ``AntiCommuting``) and
      neither reading is chosen;
    * ``odd_nodes`` — the other ``AntiCommuting`` nodes that are
      consistently odd: a graded value of a concrete odd degree (the
      declaration agrees with the degree law), or an operator / an
      ungraded symbol whose ``AntiCommuting`` is the caller's own
      statement (``Graded`` absent or a concrete odd degree): inside a
      factor their sign is THE degree law's;
    * ``anticommuting`` — the remaining ``AntiCommuting`` nodes (a
      symbolic degree, an operator of even declared degree): no parity is
      shown;
    * ``odd`` — the factor ITSELF is a consistently odd ``AntiCommuting``
      node and holds no other order declaration; ``lawful`` — and it is a
      graded value whose odd degree THE degree law gives (its
      ``AntiCommuting`` says no more than that law: its partner's typing
      decides the sign);
    * ``hidden`` — a node whose order declarations the visibility filters
      hide (strict mode, ``axioms()``): no default stands in for it; or a
      COMPOUND (no :class:`~jacopy.core.expr.Atom`) of an OPAQUE identity
      (:func:`jacopy.core.trust.opaque_identity`) in the tree: the identity
      walk stops at it, but the typing reads its content
      (:mod:`jacopy.central.objects.kind`), so its content's declarations
      exist and are not read here. One view of the node (MERGE-F26-OC fix
      round 1, KC M-1 = KO S-1): never moved, passed, signed or zeroed. An
      opaque ATOM has no hidden content: its own declarations are read;
    * ``budget`` — the tree exceeded :data:`ORDER_SCAN_BUDGET`.

    Read RAW (a visibility filter never hides a declaration that forbids a
    move) and untracked; a verdict records what it relies on: the positive
    declarations found, and on an accepted move the absent ones of every
    node of the factor's tree (:func:`record_order_scan`)."""

    __slots__ = ("conflicting", "noncommuting", "anticommuting", "odd_nodes", "odd", "hidden", "budget", "even",
                 "lawful", "ambiguous", "contradictions")

    def __init__(self, conflicting=(), noncommuting=(), anticommuting=(), odd_nodes=(), odd=False, hidden=False,
                 budget=False, even=(), lawful=False, ambiguous=(), contradictions=()):
        self.conflicting = tuple(conflicting)
        # ``(node, why)`` of the AntiCommuting nodes (also in ``even``: never moved) whose declarations THE degree
        # judge found contradictory when the factor was read (no common integer solution, an even degree)
        self.contradictions = tuple(contradictions)
        # the conflicting nodes ALSO declared AntiCommuting: a function whose declarations give it no one
        # degree (Graded(0) and odd); a function declared only NonCommuting keeps its degree 0
        self.ambiguous = tuple(ambiguous)
        self.noncommuting = tuple(noncommuting)
        self.anticommuting = tuple(anticommuting)
        self.odd_nodes = tuple(odd_nodes)
        self.odd = odd
        self.hidden = hidden
        self.budget = budget
        self.even = tuple(even)
        self.lawful = lawful

    @property
    def restricts(self) -> bool:
        """Does a node's declaration restrict a move (THE order judgment's
        refusals: a conflict, an even-degree ``AntiCommuting`` value,
        ``NonCommuting``, an ``AntiCommuting`` node of no shown parity, the
        factor itself odd, a hidden declaration, the budget)?"""
        return bool(self.conflicting or self.even or self.noncommuting or self.anticommuting or self.odd
                    or self.hidden or self.budget)

    @property
    def declared(self) -> bool:
        """Does any node carry a ``NonCommuting`` / ``AntiCommuting`` or a
        hidden order declaration (the legacy guards' question)?"""
        return bool(self.restricts or self.odd_nodes)


_CLEAN = OrderProfile()
_PROFILE_CACHE: dict = {}
_PROFILE_CACHE_LIMIT = 8192


def _defined():
    from jacopy.proof.judgment import Status  # noqa: WPS433 - the judgment sits above this module

    return Status.DEFINED


def _value_degree_parity(n: Expr, registry: PropertyRegistry):
    """The parity THE degree law gives a graded VALUE ``n`` (a form, a
    multivector, a ``Graded`` element: the product sort's ``value`` /
    ``elem`` classes, whose products are graded commutative): ``0`` / ``1``
    for a concrete degree, ``"symbolic"`` for a symbolic one, ``None`` when
    ``n`` is no graded value (an operator, a vector field, an ungraded
    symbol: there an ``AntiCommuting`` declaration is the caller's own
    statement)."""
    from jacopy.algebra.derivation import degree_of
    from jacopy.central.objects.kind import product_factor_class  # noqa: WPS433 - THE type judge's factor class

    try:
        if product_factor_class(n, registry) not in ("value", "elem"):
            return None
    except Exception:  # noqa: BLE001 - an unreadable class shows no parity (never a permission)
        return "symbolic"
    try:
        deg = degree_of(n, registry)
    except (ValueError, TypeError):
        return None  # an ungraded value: no degree law reading; its AntiCommuting is the caller's statement
    except Exception:  # noqa: BLE001
        return "symbolic"
    if deg is None:
        return None
    k = deg.as_int()
    return "symbolic" if k is None else k % 2


def _consistently_odd(n: Expr, registry: PropertyRegistry) -> bool:
    """``n`` declared ``AntiCommuting`` and no graded value
    (:func:`_value_degree_parity` ``None``: an operator, an ungraded symbol)
    reads as an odd element only as far as THE degree judge certifies it
    with the registry (:func:`~jacopy.central.objects.kind.anticommuting_parity`,
    K-SAG F26-T T0.0 gate r1, K1 S-1; gate r2 ruling 1): its degrees — its
    type's operator and exterior degree and its declared ``Graded`` — are
    odd, jointly with the registry's degree equations (a contradiction:
    the judge raises, the profile reads no permission); a node with no
    degree at all (a bare symbol, no ``Graded``) is odd when it is not a
    function by THE type source."""
    from jacopy.central.objects.kind import anticommuting_parity, kind_of  # noqa: WPS433 - central objects sit above this module

    certified = anticommuting_parity(n, registry)
    if certified is not None:
        return certified
    return kind_of(n, registry).kind not in ("function", "zero")


def order_profile(c: Expr, registry: Optional[PropertyRegistry]) -> OrderProfile:
    """THE order reading of one factor (:class:`OrderProfile`); cached per
    registry version. No registry: nothing is declared. The engine's opaque
    operand (K-SAG lane E) answers its source's reading, copied when it was
    made, wherever it stands in the tree; a tree holding one is not cached."""
    from jacopy.core.opaque_operand import OpaqueOperand

    if type(c) is OpaqueOperand:
        return c.profile
    if registry is None or not isinstance(c, Expr):
        return _CLEAN
    key = (id(registry), registry.version, id(c))
    hit = _PROFILE_CACHE.get(key)
    if hit is not None and hit[0] is c and hit[1] is registry:
        return hit[2]
    from jacopy.central.objects.kind import declared_graded, hides_declarations  # noqa: WPS433 - central objects sit above this module
    from jacopy.core.fields import iter_identity_nodes
    from jacopy.core.registry import order_properties

    from jacopy.errors import ConflictingDeclarationError  # noqa: WPS433

    conflicting, noncommuting, anticommuting, odd_nodes, even, lawful_nodes = [], [], [], [], [], []
    ambiguous, contradictions = [], []
    hidden = budget = held = False
    order = order_properties()
    with registry.untracked():
        count = 0
        try:
            for n in iter_identity_nodes(c):
                count += 1
                if count > ORDER_SCAN_BUDGET:
                    budget = True
                    break
                if type(n) is OpaqueOperand:  # its source's reading (lane E); the tree is never kept
                    held, hidden, budget = True, hidden or n.profile.hidden, budget or n.profile.budget
                    for into, part in zip((conflicting, ambiguous, noncommuting, anticommuting, even, odd_nodes,
                                           lawful_nodes), n.profile_parts()):
                        into.extend(part)
                    continue
                if hides_declarations(n, registry, order):  # THE degree judge's read of the filter (Graded)
                    hidden = True
                if not isinstance(n, Atom) and opaque_identity(n) is not None:
                    hidden = True  # its content is typed but not walked: no clean reading of it
                if isinstance(n, (Integer, Rational)):
                    # a numeral the caller declared of a non-zero degree: its type says degree 0, the
                    # declaration says otherwise (KC r4 M-3, the Graded(0) + NonCommuting rule): no one
                    # degree, never moved, never a sign or a zero
                    g = declared_graded(n, registry, read="raw")  # THE degree judge (K-SAG F26-T T0.0)
                    if g is not None and not plain_degree_zero(g, None, None):
                        conflicting.append(n)
                        ambiguous.append(n)
                        continue
                nc = registry.lookup(n, NonCommuting).prop is not None
                ac = registry.lookup(n, AntiCommuting).prop is not None
                if not (nc or ac):
                    continue
                if is_nonzero_function(n, registry):
                    conflicting.append(n)
                    if ac:
                        ambiguous.append(n)
                elif nc:
                    noncommuting.append(n)
                else:
                    # ONE degree source (K-SAG F26-KO S-1): a graded value's parity is THE degree law's
                    parity = _value_degree_parity(n, registry)
                    if parity == 0:
                        even.append(n)
                    elif parity == 1:
                        odd_nodes.append(n)
                        lawful_nodes.append(n)
                    elif parity in (None, "symbolic"):
                        # an operator / an ungraded symbol (None), or a graded value of a SYMBOLIC degree: odd as
                        # far as THE degree judge certifies it with the registry — an exact declaration under the
                        # condition "its degree is odd" (K-SAG F26-T T0 gate r3, KT K-3: the wedge's sign reads
                        # the same condition as the product's order)
                        try:
                            odd_n = _consistently_odd(n, registry)
                        except ConflictingDeclarationError as exc:
                            # the declarations contradict the node (no common integer solution, an even
                            # degree): a conflict like an even AntiCommuting value — never moved — and NAMED
                            # (K-SAG F26-T T0 gate r3, K1 K-3 / KT K-2: never swallowed as the budget)
                            even.append(n)
                            contradictions.append((n, str(exc).splitlines()[0] if str(exc) else repr(exc)))
                            continue
                        (odd_nodes if odd_n else anticommuting).append(n)
                    else:
                        anticommuting.append(n)
        except RecursionError:
            budget = True
        except Exception:  # noqa: BLE001 - a tree the walk cannot read is not read: never a permission
            budget = True
    odd = any(n is c for n in odd_nodes)
    lawful = odd and any(n is c for n in lawful_nodes)
    if odd:
        odd_nodes = [n for n in odd_nodes if n is not c]
        # the factor itself odd: its sign is the AntiCommuting law's only when nothing else is declared inside
        if odd_nodes or conflicting or noncommuting or anticommuting or even:
            anticommuting.append(c)
            odd = lawful = False
    profile = OrderProfile(conflicting, noncommuting, anticommuting, odd_nodes, odd, hidden, budget, even, lawful,
                           ambiguous, contradictions)
    if not profile.declared:
        profile = _CLEAN
    if held:
        return profile  # a tree holding a placeholder is never kept (lane E)
    if len(_PROFILE_CACHE) >= _PROFILE_CACHE_LIMIT:
        _PROFILE_CACHE.clear()
    _PROFILE_CACHE[key] = (c, registry, profile)  # c and registry stay alive: their ids are not reused
    return profile


def _record_order_reads(profile: OrderProfile, registry: PropertyRegistry) -> None:
    """The declarations a verdict relies on become the reading step's
    hypotheses (raw facts, KS-8: the order reading lands in ``requires``)."""
    from jacopy.central.objects.kind import declared_graded  # noqa: WPS433 - THE degree judge (F26-T T0.0)

    for n in profile.conflicting + profile.even + profile.noncommuting + profile.anticommuting + profile.odd_nodes:
        for cls in (NonCommuting, AntiCommuting):
            registry.lookup(n, cls, record=True)
        if isinstance(n, (Integer, Rational)):
            declared_graded(n, registry, read="raw_recorded")
    _note_odd(profile.odd_nodes, registry)


def _note_odd(nodes, registry) -> None:
    """A verdict that relies on the oddness of ``AntiCommuting`` nodes
    records what THE degree judge certified it under: the ``Graded`` it read
    (a raw fact) and, for a symbolic degree, the condition "its degree is
    odd" (K-SAG F26-T T0.0 gate r1, K1 S-1; gate r2 ruling 1)."""
    from jacopy.central.objects.kind import anticommuting_parity  # noqa: WPS433 - THE degree judge
    from jacopy.errors import JacoPyError  # noqa: WPS433

    for n in nodes:
        try:
            anticommuting_parity(n, registry, note=True)
        except JacoPyError:  # a contradiction never made the node odd: nothing to state
            continue


def order_constant(c: Expr, registry: Optional[PropertyRegistry]) -> bool:
    """THE order judgment's ℝ-constant: :func:`is_real_constant` AND no node
    of ``c`` carries an order declaration. The judgment reads the caller's
    declarations BEFORE the type (KC r4 M-3, lead decision "what the caller
    gave"): a numeral the caller declared ``NonCommuting`` /
    ``AntiCommuting`` / of a non-zero degree is a conflicting declaration
    (:class:`OrderProfile` ``conflicting``), never the free swap of a
    constant."""
    return is_real_constant(c, registry) and not order_profile(c, registry).declared


_SCAN_RECORDED: dict = {}
_SCAN_RECORDED_LIMIT = 4096


def record_order_scan(c: Expr, registry: Optional[PropertyRegistry]) -> None:
    """An ACCEPTED move of ``c`` (THE order judgment's ``DEFINED``) rests on
    what the scan of ``c``'s tree found — above all on what it did NOT find:
    no node of the tree is declared ``NonCommuting`` / ``AntiCommuting``.
    Those answers become the step's hypotheses: the RAW ``NonCommuting`` /
    ``AntiCommuting`` read of every node of the identity graph, recorded
    (``lookup(record=True)``; KS-8, K-SAG F26-KO K-3). A citing registry that
    declares one of them later answers differently, so the certificate is
    unmet there. The absent answers aggregate into the one "relies on
    undeclared properties" record. Once per factor per open read log (no
    log: nothing to record)."""
    if registry is None or not isinstance(c, Expr):
        return
    from jacopy.core.registry import _READS  # noqa: WPS433 - the registry's own read log (as kind.py)

    stack = getattr(_READS, "stack", None)
    if not stack:
        return
    log = stack[-1]
    key = (id(log), id(c), id(registry), registry.version)
    hit = _SCAN_RECORDED.get(key)
    if hit is not None and hit[0] is log and hit[1] is c and hit[2] is registry:
        return
    from jacopy.core.fields import iter_identity_nodes

    count = 0
    try:
        for n in iter_identity_nodes(c):
            count += 1
            if count > ORDER_SCAN_BUDGET:
                break  # the verdict itself refused a tree this large (budget): nothing was accepted on it
            for cls in (NonCommuting, AntiCommuting):
                registry.lookup(n, cls, record=True)
    except Exception:  # noqa: BLE001 - the profile read the same graph; a failing accessor read nothing
        pass
    from jacopy.core.opaque_operand import abstraction_open  # noqa: WPS433

    if abstraction_open():
        return  # the log / factor may hold a placeholder: never kept (K-SAG lane E)
    if len(_SCAN_RECORDED) >= _SCAN_RECORDED_LIMIT:
        _SCAN_RECORDED.clear()
    _SCAN_RECORDED[key] = (log, c, registry)  # kept alive: their ids are not reused while the key stands


def record_order_declarations(n: Expr, registry: PropertyRegistry) -> bool:
    """Record the RAW ``NonCommuting`` / ``AntiCommuting`` reads of ONE node
    as hypotheses (present or absent: a certificate that relies on their
    absence states it); ``True`` when one is declared."""
    nc = registry.lookup(n, NonCommuting, record=True).prop is not None
    ac = registry.lookup(n, AntiCommuting, record=True).prop is not None
    return nc or ac


def _same_base(a: Expr, b: Expr) -> bool:
    """``a`` and ``b`` are powers (or the bare factor) of ONE base: powers of
    one element commute, whatever the element (``nc·nc^(−1) = 1``)."""
    from jacopy.core.expr import Power
    from jacopy.core.trust import same_value  # noqa: WPS433 - THE expression identity (no caller __eq__)

    ba = a.base if library_instance(a, Power) else a
    bb = b.base if library_instance(b, Power) else b
    return same_value(ba, bb)


def order_movable(c: Expr, registry: Optional[PropertyRegistry]):
    """The one-factor half of THE order judgment: may ``c`` be moved past
    another factor or out of a slot at all? A :class:`~jacopy.proof.judgment.Verdict`:
    ``DEFINED`` for an ℝ-constant or a factor without order declarations;
    ``UNRECOGNIZED`` ``order_conflict`` (a function the caller also declared
    ``NonCommuting`` / ``AntiCommuting``), ``order_hidden``, ``budget``,
    ``order_parity_unknown`` (an ``AntiCommuting`` node: its partner decides);
    ``UNDEFINED`` ``order_forbidden`` (a ``NonCommuting`` node). Records the
    positive declarations it relies on."""
    from jacopy.proof.judgment import Status, Verdict  # noqa: WPS433 - the judgment sits above this module

    if order_constant(c, registry):  # the declarations before the type (KC r4 M-3)
        return Verdict(Status.DEFINED, "real_constant")
    p = order_profile(c, registry)
    if not p.restricts:
        record_order_scan(c, registry)  # the accepted move rests on the tree's absent declarations
        return Verdict(Status.DEFINED, "no_order_declaration")
    _record_order_reads(p, registry)
    if p.budget:
        return Verdict(Status.UNRECOGNIZED, "budget")
    if p.hidden:
        return Verdict(Status.UNRECOGNIZED, "order_hidden")
    if p.conflicting or p.even:
        return Verdict(Status.UNRECOGNIZED, "order_conflict")
    if p.noncommuting:
        return Verdict(Status.UNDEFINED, "order_forbidden")
    return Verdict(Status.UNRECOGNIZED, "order_parity_unknown")


def order_passable(c: Expr, registry: Optional[PropertyRegistry]):
    """May a GRADED operator pass ``c`` with the Koszul sign THE degree law
    gives ``c`` (a Leibniz rule's ``D(a·b) = D(a)·b ± a·D(b)``: the second
    term moves ``D`` past ``a``)? The order judgment's question for a
    passed factor (K-SAG F25-6 lane O): ``DEFINED`` unless the factor holds
    a conflicting node (UNRECOGNIZED ``order_conflict``: a function also
    declared ``AntiCommuting`` has no one degree), an ``AntiCommuting`` node
    of no shown parity, a hidden order declaration or exceeds the budget. A
    ``NonCommuting`` or consistently odd node leaves the sign to the degree
    law. Records the declarations it relies on."""
    from jacopy.proof.judgment import Status, Verdict  # noqa: WPS433 - the judgment sits above this module

    p = order_profile(c, registry)
    if not p.declared:
        record_order_scan(c, registry)
        return Verdict(Status.DEFINED, "no_order_declaration")
    _record_order_reads(p, registry)
    if p.budget:
        return Verdict(Status.UNRECOGNIZED, "budget")
    if p.hidden:
        return Verdict(Status.UNRECOGNIZED, "order_hidden")
    if p.ambiguous or p.even:
        # a function also declared AntiCommuting, an even value also declared AntiCommuting: no one
        # degree, no sign (a function declared only NonCommuting keeps degree 0: D passes it with +,
        # the order of the factors is kept; K-SAG F26-KO r2 M-3, lead decision A)
        return Verdict(Status.UNRECOGNIZED, "order_conflict")
    if p.anticommuting:
        return Verdict(Status.UNRECOGNIZED, "order_parity_unknown")
    record_order_scan(c, registry)
    return Verdict(Status.DEFINED, "degree_law")


def written_before_operand(op: Expr) -> tuple:
    """The content of the operator ``op`` written BEFORE its operand in THE
    canonical reading (pairing order, form first): ``ι̃_α V`` IS ``⟨α, V⟩``,
    so ``(α,)``; ``ι_X α = ⟨α, X⟩``, ``L_X``, ``∇_X``, a vector field: ``()``.
    Declared by the operator class (``written_before_operand``: the
    positions in its ``rewritable_slots`` of that content; default none).
    A factor a Leibniz split moves in front of ``op`` passes this content
    too (MERGE-F26-OC fix round 1, lead decision "canonical-reading pass
    set"; KS-7: ``ι̃_a(f·X) = f·ι̃_a X`` is ``⟨a, f·X⟩ = f·⟨a, X⟩``). An
    operator that is no :class:`~jacopy.algebra.derivation.Derivation` (a sum
    or a product of operators) writes nothing of its own. The library nodes
    that hold content but are no derivation (a metric value, a bracket value,
    ``♯``, ``♭``, ``⋆`` …) never enter a Leibniz split: none states
    ``splits_over_product`` or ``leibniz``, and a non-derivation is certified
    only as a commutator of derivations (MERGE-F26-OC fix round 2, K1 r2 K-5;
    locked by a test that derives the classes from the code)."""
    from jacopy.algebra.derivation import Derivation  # noqa: WPS433

    if not isinstance(op, Derivation) or not op.written_before_operand:
        return ()
    slots = tuple(op.rewritable_slots)
    return tuple(slots[i] for i in op.written_before_operand if i < len(slots) and isinstance(slots[i], Expr))


def passes_written_content(op: Expr, passed, registry: Optional[PropertyRegistry]) -> bool:
    """Do the factors ``passed``, moved in front of ``op`` by a Leibniz split,
    pass the content ``op`` writes before its operand
    (:func:`written_before_operand`; THE order judgment, :func:`order_passes`)?
    ``True`` when ``op`` writes none. Asked beside :func:`order_passable`."""
    before = written_before_operand(op)
    return not before or all(order_passes(before, c, registry) for c in passed)


def order_leading_pull(factors, registry: Optional[PropertyRegistry]) -> int:
    """THE order-preserving pull (K-SAG F26-KO r2 M-2/M-3, lead decision A):
    how many LEADING factors of ``factors`` (the children of a product
    that itself leads the written expression: nothing order-relevant is
    written before it) may be pulled out to the front as coefficients,
    in their written order. Nothing is passed, so a function declared
    ``NonCommuting`` (degree 0, no order law with anything) is pulled
    like a plain one: ``(f·α) ∧ β = f·(α ∧ β)``, ``⟨f·α, X⟩ = f·⟨α, X⟩``.
    The run stops at the first factor that is no nonzero function by THE
    type source, or whose tree holds a function also declared
    ``AntiCommuting`` (no one degree: never pulled), an even-degree
    ``AntiCommuting`` value, an ``AntiCommuting`` node of no shown parity,
    a hidden declaration or exceeds the budget. A factor NOT leading (one
    written behind another, or behind a slot's head) is no business of
    this helper: its pull is a move, THE order judgment's. Records what
    the accepted pull relies on."""
    n = 0
    for c in factors:
        if not order_leads(c, registry).admits:
            break
        n += 1
    return n


def order_leads(c: Expr, registry: Optional[PropertyRegistry]):
    """The one-factor verdict of :func:`order_leading_pull`: may ``c``, a
    LEADING factor (nothing order-relevant written before it), be pulled
    out to the front in place? ``DEFINED`` (``real_constant``,
    ``leading_pull``) for a nonzero function by THE type source whose tree
    holds no ambiguous function, even-degree ``AntiCommuting`` value,
    ``AntiCommuting`` node of no shown parity, hidden declaration and fits
    the budget; ``UNRECOGNIZED`` otherwise (``not_a_function``,
    ``order_conflict``, ``order_parity_unknown``, ``order_hidden``,
    ``budget``). Never CONDITIONAL."""
    from jacopy.proof.judgment import Status, Verdict  # noqa: WPS433 - the judgment sits above this module

    if not is_nonzero_function(c, registry):
        return Verdict(Status.UNRECOGNIZED, "not_a_function")
    if order_constant(c, registry):  # the declarations before the type (KC r4 M-3)
        return Verdict(Status.DEFINED, "real_constant")
    p = order_profile(c, registry)
    if p.declared:
        _record_order_reads(p, registry)
        if p.budget:
            return Verdict(Status.UNRECOGNIZED, "budget")
        if p.hidden:
            return Verdict(Status.UNRECOGNIZED, "order_hidden")
        if p.ambiguous or p.even:
            return Verdict(Status.UNRECOGNIZED, "order_conflict")
        if p.anticommuting:
            return Verdict(Status.UNRECOGNIZED, "order_parity_unknown")
    record_order_scan(c, registry)
    return Verdict(Status.DEFINED, "leading_pull")


def order_judgment(a: Expr, b: Expr, registry: Optional[PropertyRegistry], *, constants=None,
                   module: bool = False):
    """THE order judgment (K-SAG F25-6 lane O; lead decision 3 of F25G5,
    K3c S-2): may the adjacent factors ``a·b`` trade places, and with which
    sign? ``(verdict, delta)``: a :class:`~jacopy.proof.judgment.Verdict`
    and, when it is ``DEFINED``, the exponent ``delta`` (a
    :class:`~jacopy.core.symbolic_degree.Degree`) of the sign
    ``(-1)^delta`` of ``a·b = (-1)^delta · b·a``; ``None`` otherwise. The
    sign is this return value, never read off the verdict's code.

    In this order:

    1. a side whose order declarations are hidden (UNRECOGNIZED
       ``order_hidden``) or whose tree exceeds the scan budget
       (``budget``) never moves;
    2. an ℝ-constant on either side: free swap, no sign (an ℝ-constant
       commutes with every ℝ-linear operator, a ``NonCommuting`` one
       included);
    3. a side holding a CONFLICTING node (a function also declared
       ``NonCommuting`` / ``AntiCommuting``, anywhere in its tree): never
       moved, never a sign or a zero (UNRECOGNIZED ``order_conflict``) —
       except past a power of its own base (``same_base``); so is a graded
       value of even degree also declared ``AntiCommuting``
       (:class:`OrderProfile` ``even``);
    4. a ``NonCommuting`` node on ONE side suffices: UNDEFINED
       ``order_forbidden`` (again except ``same_base``);
    5. ``AntiCommuting``: ``-1`` only when BOTH sides are themselves
       consistently odd (:class:`OrderProfile` ``odd``) and THE type judge
       reads the product ``a·b`` as one a signed swap may reorder
       (:func:`~jacopy.central.objects.kind.signed_swap_reading`: two
       non-operators, or two abstract derivation atoms; else UNRECOGNIZED
       ``order_operator`` — K-SAG F26-T T0 gate r3, ruling 1); one
       ``AntiCommuting`` side commutes only past a partner SHOWN of even
       degree that holds no ``AntiCommuting`` node; else UNRECOGNIZED
       ``order_parity_unknown`` — unless that side is a graded value of odd
       degree (``lawful``: the declaration says what THE degree law says),
       which the typing of step 6 signs;
    6. the typing (THE type judge's factor classes, :func:`_order_by_typing`):
       ``GradedCommutative`` pairs (under the same reading as step 5) and graded values swap with the Koszul
       sign, a function commutes with a value, operator compositions keep
       their order. ``module=True`` asks the question of a ``C^∞``-module
       (a linear slot's scalar pull-out): a function commutes with every
       value of known kind that is not an operator factor
       (:func:`~jacopy.central.objects.kind.commutes_with_functions`).

    THE written order of an evaluation (K-SAG F26-KO r4 M-2, lead decision):
    an evaluation is read FORM FIRST, its vector arguments after it, in their
    slot order: ``⟨α, f·X⟩``, ``ω(X, f·Y)``. The interior product is the same
    object, read the same way: ``ι_{f·X} α`` IS ``⟨α, f·X⟩`` (one object, one
    verdict, KS-7), whatever order the ``ι`` spelling puts on the page. So a
    factor pulled out of a vector argument passes the form (and every earlier
    argument): ``ι_{f·X} α_n = f·ι_X α_n`` is refused for a ``NonCommuting``
    ``α_n``, as ``⟨α_n, f·X⟩ = f·⟨α_n, X⟩`` is; and
    ``ι_{f·X}(f_2·α) = f_2·f·α(X)`` is admitted (``f_2`` leads the form and
    is pulled in place; ``f`` passes only the plain ``α``).

    ``STRUCTURAL``: no verdict is ``CONDITIONAL`` (nothing is recorded as a
    condition); the declarations read on a refusal or a permission are
    recorded as raw facts. ``constants`` (optional) is the set of factors the
    caller already classified as ℝ-constants."""
    from jacopy.core.symbolic_degree import Degree
    from jacopy.proof.judgment import Status, Verdict  # noqa: WPS433 - the judgment sits above this module

    if registry is None:
        registry = PropertyRegistry()
    pa, pb = order_profile(a, registry), order_profile(b, registry)
    for p, x in ((pa, a), (pb, b)):
        if p.declared:
            _record_order_reads(p, registry)
        if p.odd:
            _note_odd((x,), registry)
    if pa.budget or pb.budget:
        return Verdict(Status.UNRECOGNIZED, "budget"), None
    if pa.hidden or pb.hidden:
        return Verdict(Status.UNRECOGNIZED, "order_hidden"), None
    if constants is None:
        a_const, b_const = is_real_constant(a, registry), is_real_constant(b, registry)
    else:
        a_const, b_const = a in constants, b in constants
    # the declarations before the type (KC r4 M-3): a constant carrying an order declaration (a numeral
    # declared NonCommuting / AntiCommuting / of a non-zero degree) is no free swap; its profile decides
    a_const, b_const = a_const and not pa.declared, b_const and not pb.declared
    if a_const or b_const:
        return Verdict(Status.DEFINED, "real_constant"), Degree.const(0)
    # the factor's own declarations, read TRACKED as the product sort always did (an absent one is a
    # recorded hypothesis "relies on undeclared properties"); the tree's are in the profile
    own_nc = registry.has(a, NonCommuting) or registry.has(b, NonCommuting)
    if pa.conflicting or pb.conflicting or pa.even or pb.even:
        if _same_base(a, b):
            return Verdict(Status.DEFINED, "same_base"), Degree.const(0)
        return Verdict(Status.UNRECOGNIZED, "order_conflict"), None
    if own_nc or pa.noncommuting or pb.noncommuting:
        if _same_base(a, b):
            return Verdict(Status.DEFINED, "same_base"), Degree.const(0)
        return Verdict(Status.UNDEFINED, "order_forbidden"), None
    if pa.anticommuting or pb.anticommuting:
        return Verdict(Status.UNRECOGNIZED, "order_parity_unknown"), None
    own_ac = (registry.has(a, AntiCommuting), registry.has(b, AntiCommuting))
    if pa.odd or pb.odd or any(own_ac):
        if pa.odd and pb.odd:
            # THE type judge reads the product a·b (K-SAG F26-T T0 gate r3, ruling 1): the declared
            # anticommutation is a SIGNED swap, admitted only for two non-operators (the wedge reading) or two
            # abstract derivation atoms (the caller's axiom); an operator whose action the library knows passes
            # nothing with a sign (``d·a = −a·d`` is no consequence: [d, a∧] = (da)∧)
            from jacopy.central.objects.kind import signed_swap_reading  # noqa: WPS433 - THE type judge

            if signed_swap_reading(a, b, registry) == "composition":
                return Verdict(Status.UNRECOGNIZED, "order_operator"), None
            return Verdict(Status.DEFINED, "anticommute"), Degree.const(1)
        if (pa.odd or own_ac[0]) and (pb.odd or own_ac[1]):
            return Verdict(Status.UNRECOGNIZED, "order_parity_unknown"), None
        lone_a = pa.odd or own_ac[0]
        other = b if lone_a else a
        # a graded value whose AntiCommuting agrees with its odd degree (lawful): THE degree law, through
        # the typing below, signs it against its partner; the caller's own AntiCommuting (an operator, an
        # ungraded symbol) frees it only past a partner shown even
        if not (pa if lone_a else pb).lawful and not _shown_even(other, registry):
            return Verdict(Status.UNRECOGNIZED, "order_parity_unknown"), None
    # an odd AntiCommuting node INSIDE a factor (o(X), a power of o): THE degree law signs it
    verdict, delta = _order_by_typing(a, b, registry, module=module)
    if verdict.status is Status.DEFINED:
        # the typing's permission rests on the absent order declarations of both trees (KS-8)
        record_order_scan(a, registry)
        record_order_scan(b, registry)
    return verdict, delta


def _shown_even(e: Expr, registry: PropertyRegistry) -> bool:
    """THE degree law certifies ``e`` a concrete even degree."""
    from jacopy.algebra.derivation import degree_of

    try:
        deg = degree_of(e, registry)
    except (ValueError, TypeError):
        return False
    k = deg.as_int() if deg is not None else None
    return k is not None and k % 2 == 0


def _order_by_typing(a: Expr, b: Expr, registry: PropertyRegistry, *, module: bool = False):
    """Step 6 of :func:`order_judgment`: the order the TYPING gives two
    factors without order declarations (the product sort's classes)."""
    from jacopy.core.properties import GradedCommutative
    from jacopy.core.symbolic_degree import Degree
    from jacopy.proof.judgment import Status, Verdict  # noqa: WPS433

    from jacopy.algorithms.sort_product import _degree_of  # noqa: WPS433 - THE degree law (the sort's reader)
    from jacopy.central.objects.kind import product_factor_class, signed_swap_reading  # noqa: WPS433 - THE type judge

    try:
        # THE type judge's reading of the product a·b (gate r3 ruling 1 / 1b): every signed swap below rests on it
        reading = signed_swap_reading(a, b, registry)
        if registry.has(a, GradedCommutative) and registry.has(b, GradedCommutative):
            # the declared Koszul swap is a SIGNED swap: only where THE type judge reads the product as one
            # a signed swap may reorder (no operator factor, or two abstract derivation atoms)
            if reading == "composition":
                return Verdict(Status.UNRECOGNIZED, "order_operator"), None
            return Verdict(Status.DEFINED, "koszul"), _degree_of(a, registry) * _degree_of(b, registry)
        ca, cb = product_factor_class(a, registry), product_factor_class(b, registry)
        if module and "scalar" in (ca, cb):
            from jacopy.central.objects.kind import commutes_with_functions  # noqa: WPS433

            other = b if ca == "scalar" else a
            if (ca == "scalar" and cb == "scalar") or commutes_with_functions(other, registry):
                return Verdict(Status.DEFINED, "function"), Degree.const(0)
            return Verdict(Status.UNRECOGNIZED, "order_operator"), None
        if "op" in (ca, cb):
            # operator composition (a Derivation, a commutator, a vector field, …): no implicit
            # commutativity — only certified VALUES swap
            return Verdict(Status.UNRECOGNIZED, "order_operator"), None
        if "scalar" in (ca, cb):
            return Verdict(Status.DEFINED, "function"), Degree.const(0)  # a C∞ function commutes with values
        if ca == "value" and cb == "value" and reading == "graded":
            # implicit default: both graded VALUES → Koszul, the sign read by THE degree law
            return Verdict(Status.DEFINED, "koszul"), _degree_of(a, registry) * _degree_of(b, registry)
    except ValueError:  # an ungraded factor (UngradedFactorError) has no order
        return Verdict(Status.UNRECOGNIZED, "order_ungraded"), None
    # a multivector-type element next to another non-scalar: the Product reading (wedge vs
    # composition) and the grading are not certified — keep the order
    return Verdict(Status.UNRECOGNIZED, "order_unknown"), None


def pull_requirements(product: Expr, scalars, *, leads: bool = False, registry=None, passes=(),
                      module: bool = False) -> list:
    """What pulling ``scalars`` (factors of ``product``) out of a linear slot
    NEEDS, as data for :meth:`~jacopy.proof.expansion.Definition.requirements`
    (K-SAG F25-6 lane O): each pulled factor may move at all
    (:class:`~jacopy.proof.judgment.Movable`) and commutes with every
    remaining factor written before it (:class:`~jacopy.proof.judgment.Commutes`;
    ``module=True``: asked in the slot's ``C^∞``-module, as
    :func:`scalar_split` asks it).
    ``leads=True`` (the slot leads the expression, :func:`scalar_split`):
    a factor of the leading run (:func:`order_leading_pull`) that the order
    judgment would not move is pulled in place
    (:class:`~jacopy.proof.judgment.Leads`). ``passes``: the operands written
    BEFORE the slot (the evaluated form of ``⟨α, f·Y⟩``; the head and the
    earlier argument slots of ``ω(X, f·Y)``, :func:`written_before_slot`):
    passing one is a move (:func:`slot_pass_requirements`; K-SAG F26-KO r3
    M-2 and r4 M-1, lead decision A: neither ``⟨α_n, f·X⟩ = f·⟨α_n, X⟩`` nor
    ``ω(X_n, f·Y) = f·ω(X_n, Y)`` is a permission)."""
    from jacopy.proof.judgment import Commutes, Leads, Movable  # noqa: WPS433 - the judgment sits above this module

    # the declaration MIRRORS the rule's own split (scalar_split, a rule's rewrite read the slot by its class):
    # reading a caller's product subclass here as one opaque factor would declare less than the split pulls.
    # A caller's node never reaches a rule site (the engine's deep gate, library_rewrite_allowed); MERGE-F26-OC
    kids = product.children if isinstance(product, Product) else (product,)
    pulled = []
    for s in scalars:  # the product scalar_split builds of several pulled factors: its factors
        pulled.extend(s.children if isinstance(s, Product) and s not in kids else (s,))
    lead_n = order_leading_pull(kids[:-1], registry) if leads else 0
    reqs = []
    for i, c in enumerate(kids):
        if c not in pulled:
            continue
        # a factor of the leading run the order judgment would not move is pulled IN PLACE
        in_place = i < lead_n and not order_movable(c, registry).admits
        reqs.append(Leads(c) if in_place else Movable(c))
        reqs.extend(Commutes(kids[j], c, module=module) for j in range(i) if kids[j] not in pulled)
    reqs.extend(Movable(s) for s in pulled if s not in kids)  # a pulled factor not written as one factor
    reqs.extend(slot_pass_requirements(passes, pulled, registry))  # what it passes (r3 M-2, r4 M-1)
    return reqs


def slot_split(slot: Expr, registry: Optional[PropertyRegistry] = None, *, passes, anywhere: bool = False,
               single_core: bool = False, constants_only: bool = False):
    """THE pull-out of a linear SLOT of a node (MERGE-F26-OC fix round 2,
    item 3; lead decision A): :func:`scalar_split` of ``slot`` with the
    operands ``passes`` written before it in THE canonical reading (a head
    operand, the earlier slots). A slot nothing is written before LEADS the
    written expression (the first slot of ``L(f·D, u, v)``, ``g(f·u, v)``,
    ``ι(f·X, z)``; the operand of ``ι_P w = ⟨w, P⟩``): its leading functions
    are pulled in place (:func:`order_leading_pull`, a function declared
    ``NonCommuting`` included). Any other slot's pulled factor passes
    ``passes`` (THE order judgment). The declaration of the same pull is
    :func:`slot_pull_requirements`."""
    passes = tuple(passes)
    return scalar_split(slot, registry, passes=passes, anywhere=anywhere, single_core=single_core,
                        constants_only=constants_only, leads=not passes)


def slot_pull_requirements(slot: Expr, scalars, *, passes, registry=None) -> list:
    """What the pull :func:`slot_split` makes NEEDS (:func:`pull_requirements`
    with the same reading: a slot nothing is written before leads; asked in
    the slot's ``C^∞``-module)."""
    passes = tuple(passes)
    return pull_requirements(slot, scalars, leads=not passes, registry=registry, passes=passes, module=True)


def written_before_slot(evaluation: Expr, slot: int, registry: Optional[PropertyRegistry] = None) -> tuple:
    """The operands of a :class:`~jacopy.core.multi_eval.MultiEval` that a
    factor leaving its argument slot ``slot`` PASSES: the head and the
    earlier argument slots (``ω(X, f·Y)``: ``f`` leaving the second slot
    passes ``ω`` and ``X``; K-SAG F26-KO r4 M-1, lead decision A).

    A head whose slots are DECLARED fully symmetric or alternating
    (THE reader :func:`~jacopy.core.symmetry.symmetry_of`, kinds
    ``symmetric`` / ``alternating``) is passed alone (K-SAG F26-KO r5 M-1,
    lead decision a): the earlier slots trade places with ``slot`` by the
    declaration, which moves no factor, and the pull then leaves the FIRST
    slot — ``ω(A, f·B) = −ω(f·B, A) = −f·ω(B, A) = f·ω(A, B)``: ``f`` passes
    ``ω`` only. The verdict reads the declaration, never a symbol's name.
    A head with no such declaration (a tensor) has its earlier slots
    passed. A declaration that cannot be read passes everything."""
    from jacopy.core.symmetry import symmetry_of  # noqa: WPS433 - THE reader of slot-symmetry declarations

    passed = (evaluation.head, *evaluation.args[:slot])
    if slot == 0:
        return passed
    try:
        view = symmetry_of(evaluation, registry)
    except Exception:  # noqa: BLE001 - a declaration the reading refuses frees nothing
        return passed
    if view is not None and view.symmetry.kind in ("symmetric", "alternating") and \
            tuple(view.symmetry.slots) == tuple(range(len(evaluation.args))):
        return (evaluation.head,)
    return passed


def written_before_fixed_slot(partial: Expr, position: int, registry: Optional[PropertyRegistry] = None) -> tuple:
    """:func:`written_before_slot` for a partial evaluation
    ``T(a₁, ·, a₃, ·)`` (:class:`~jacopy.central.objects.partial_eval.PartialEval`):
    a factor leaving the fixed slot ``position`` passes the head and the
    fixed values written before it (an open slot holds nothing). The same
    symmetry reading as the full evaluation: a head whose slots are declared
    symmetric / alternating is passed alone (the reading is asked of the
    full evaluation, the open slots filled with the value that leaves)."""
    fixed = dict(partial.fixed)
    passed = (partial.head, *(v for p, v in sorted(fixed.items()) if p < position))
    if len(passed) == 1:
        return passed
    try:
        full = partial(*(fixed[position] for _ in range(partial.n_open)))
    except Exception:  # noqa: BLE001 - an evaluation that cannot be built frees nothing
        return passed
    if written_before_slot(full, position, registry) == (full.head,):
        return (partial.head,)
    return passed


def slot_pass_requirements(passed, pulled, registry: Optional[PropertyRegistry] = None) -> list:
    """What a factor of ``pulled``, moved out of (or folded into) a linear
    slot, NEEDS to pass each operand of ``passed`` written before that slot
    (THE order judgment; K-SAG F26-KO r3 M-2, r4 M-1, lead decision A:
    passing a head or an earlier slot is a move). An operand typed a vector
    or a multivector is an element of the slot's ``C^∞``-module (a section,
    not an operator factor of a product): a function passes it when the
    operand's own order declarations do not restrict a move
    (:class:`~jacopy.proof.judgment.Movable`, the one-factor half; the pulled
    factor is itself :class:`~jacopy.proof.judgment.Movable`, an ℝ-constant
    passes everything). Any other operand (a form, a tensor): the pair's
    :class:`~jacopy.proof.judgment.Commutes`, asked in the module."""
    from jacopy.central.objects.kind import kind_of  # noqa: WPS433 - central objects sit above this module
    from jacopy.proof.judgment import Commutes, Movable  # noqa: WPS433 - the judgment sits above this module

    reqs = []
    for p in passed:
        section = kind_of(p, registry).kind in ("vector", "multivector")
        for s in pulled:
            if section and not order_constant(s, registry):
                if Movable(p) not in reqs:
                    reqs.append(Movable(p))
            else:
                reqs.append(Commutes(p, s, module=True))
    return reqs


def slot_pass_admits(passed, pulled, registry: Optional[PropertyRegistry]) -> bool:
    """THE order judgment admits every requirement of
    :func:`slot_pass_requirements` (the collecting direction of a slot's
    linearity, which declares no requirements of its own: the pairing
    collection folding ``f·ω(X, Y)`` into ``ω(X, f·Y)``)."""
    from jacopy.proof.judgment import judge  # noqa: WPS433 - the judgment sits above this module

    return all(judge(r, registry).admits for r in slot_pass_requirements(passed, pulled, registry))


def order_permits_permutation(factors, registry: Optional[PropertyRegistry]) -> bool:
    """May a normal form reorder ``factors`` (the children of one graded
    product, a wedge) by THE degree law's signs? When no factor holds an
    order declaration: yes (the typing's question, not this one). Otherwise
    THE order judgment of EVERY pair must be ``DEFINED``: a consistently odd
    ``AntiCommuting`` factor sorts with its ``-1`` (the degree law's sign),
    a conflicting one (a function, or an even-degree value, also declared
    ``AntiCommuting``), a ``NonCommuting`` one, one of no shown parity
    stops the reordering (K-SAG F26-KO M-1, lane O step 9).

    The normal form then signs and zeroes by THE degree law, so the
    judgment's sign must BE the degree law's for every pair: a pair the
    judgment admits with another exponent (``same_base``: a ``NonCommuting``
    1-form with itself, ``an·an = an·an`` with exponent 0, never the
    degree law's 1) stops the reordering, and no repeated factor is
    zeroed (K-SAG F26-KO r2 S-1: ``an ∧ an`` is no zero; a matrix-valued
    connection form has ``A ∧ A ≠ 0``)."""
    factors = tuple(factors)
    if not any(order_profile(c, registry).declared for c in factors):
        return True
    status = _defined()
    for i in range(len(factors)):
        for j in range(i + 1, len(factors)):
            verdict, delta = order_judgment(factors[i], factors[j], registry)
            if verdict.status is not status:
                return False
            law = _degree_law_parity(factors[i], factors[j], registry)
            if law is None or delta is None or delta.parity() != law:
                return False
    return True


def _degree_law_parity(a: Expr, b: Expr, registry: Optional[PropertyRegistry]):
    """The parity of THE degree law's exponent ``|a|·|b|`` (``None`` when a
    degree is unknown or symbolic)."""
    from jacopy.algorithms.sort_product import _degree_of  # noqa: WPS433 - THE degree law (the sort's reader)

    try:
        law = (_degree_of(a, registry) * _degree_of(b, registry)).parity()
        if law is not None:
            return law
        pa, pb = _certified_parity(a, registry), _certified_parity(b, registry)
    except Exception:  # noqa: BLE001 - an unreadable degree shows no parity (never a permission)
        return None
    return None if pa is None or pb is None else pa * pb


def _certified_parity(x: Expr, registry: Optional[PropertyRegistry]):
    """The parity of ``x``'s degree: THE degree law's when decided, else ``1``
    for a factor THE order judgment reads as a consistently odd
    ``AntiCommuting`` element (a symbolic degree under the condition "it is
    odd", which the verdict records; K-SAG F26-T T0 gate r3, KT K-3), else
    ``None``."""
    from jacopy.algorithms.sort_product import _degree_of  # noqa: WPS433

    p = _degree_of(x, registry).parity()
    if p is not None:
        return p
    return 1 if order_profile(x, registry).odd else None


def _judged_swap_parity(a: Expr, b: Expr, registry: Optional[PropertyRegistry]):
    """The parity of the sign of the adjacent swap ``a·b → b·a`` of two
    factors of a graded product, by THE order judgment: its exponent, and
    only when it IS THE degree law's (the normal form signs by that law;
    K-SAG F26-KO r2 S-1). ``None`` when the judgment refuses the swap or
    gives another exponent."""
    verdict, delta = order_judgment(a, b, registry)
    if verdict.status is not _defined() or delta is None:
        return None
    law = _degree_law_parity(a, b, registry)
    if law is None or delta.parity() != law:
        return None
    return law


def order_passes(passed, c: Expr, registry: Optional[PropertyRegistry]) -> bool:
    """May ``c``, a coefficient of a graded product written behind the
    factors ``passed``, move to the front past every one of them without a
    sign (``a ∧ (f·b) = f·(a ∧ b)``)? When no factor holds an order
    declaration: yes (the typing's question, not this one). Otherwise THE
    order judgment of every pair ``(p, c)`` must be ``DEFINED`` with an
    even exponent (K-SAG F26-KO r3 M-1: ``α_n ∧ (f·β)`` keeps ``f`` behind
    ``α_n``). An accepted pass records what it rests on."""
    passed = tuple(passed)
    if not passed:
        return True
    if any(order_profile(x, registry).declared for x in (*passed, c)):
        status = _defined()
        for p in passed:
            verdict, delta = order_judgment(p, c, registry)
            if verdict.status is not status or delta is None or delta.parity() != 0:
                return False
    record_order_permutation((*passed, c), registry)
    return True


def order_sorted_factors(items, symmetry=None, parities=None, registry: Optional[PropertyRegistry] = None, *,
                         admit_zero: bool = True):
    """THE canonical order of the factors of ONE graded product (a wedge),
    the answer of :func:`~jacopy.algorithms.symmetry_canon.canonical_slots`:
    ``None`` (left as it is), ``ZERO`` or ``(sign, new_items)``.

    When THE order judgment admits every pair (:func:`order_permits_permutation`),
    the slot canonicalization of the wedge's declaration (``symmetry``,
    ``parities``) answers. Otherwise the factors are sorted by adjacent
    swaps, each one THE order judgment's (:func:`_judged_swap_parity`):
    a refused pair is never swapped, the factors on either side of it sort
    on their own (``α_n ∧ a ∧ b = −α_n ∧ b ∧ a``), and two equal adjacent
    factors are a zero only when the judgment's exponent of the pair is odd
    (``α_n ∧ a ∧ a = 0``; ``α_n ∧ α_n`` is no zero, K-SAG F26-KO r3 M-1,
    r2 S-1). ``admit_zero=False``: the combinatorial answer (the zero is
    not asked :func:`~jacopy.algorithms.symmetry_canon.zero_admitted`).
    A move or a zero records what it rests on."""
    from jacopy.algorithms.symmetry_canon import ZERO, canonical_order, canonical_slots, zero_admitted
    from jacopy.core.order import structural_key

    items = list(items)
    if order_permits_permutation(items, registry):
        if symmetry is None:
            return None
        parities = order_parities(items, parities, registry)
        if admit_zero:
            r = canonical_slots(items, symmetry, parities=parities, registry=registry)
        else:
            r = canonical_order(items, symmetry, parities=parities)
    else:
        keys = [structural_key(x) for x in items]
        order = list(range(len(items)))
        sign = 0
        for i in range(1, len(order)):
            j = i
            while j > 0 and keys[order[j - 1]] > keys[order[j]]:
                p = _judged_swap_parity(items[order[j - 1]], items[order[j]], registry)
                if p is None:
                    break
                sign ^= p
                order[j - 1], order[j] = order[j], order[j - 1]
                j -= 1
        r = (-1 if sign else 1), [items[k] for k in order]
        for k in range(len(order) - 1):
            x, y = items[order[k]], items[order[k + 1]]
            if keys[order[k]] == keys[order[k + 1]] and _judged_swap_parity(x, y, registry) == 1:
                r = ZERO if (not admit_zero or zero_admitted(items, registry)) else None
                break
    if r == ZERO or (r is not None and (r[0] == -1 or any(a is not b for a, b in zip(r[1], items)))):
        record_order_permutation(items, registry)  # an accepted move or zero records (KS-8, r2 M-1)
    return r


def order_parities(items, parities, registry: Optional[PropertyRegistry]):
    """The degree parities a graded product's slot canonicalization signs by,
    once THE order judgment admitted the permutation of ``items``
    (:func:`order_permits_permutation`): ``parities`` (the wedge's degrees),
    with each slot whose degree is symbolic of an undecided parity replaced by
    ``1`` where the judgment reads the factor as a consistently odd
    ``AntiCommuting`` element (:func:`_certified_parity`; its condition "the
    degree is odd" was recorded by the judgment). One reading for the wedge
    and the product spellings (K-SAG F26-T T0 gate r3, KT K-3:
    ``bk ∧ cm = −cm ∧ bk`` as ``bk·cm = −cm·bk``)."""
    from jacopy.core.symbolic_degree import Degree

    if parities is None:
        return None
    out = []
    for x, p in zip(items, parities):
        if isinstance(p, Degree) and p.parity() is None:
            try:
                if _certified_parity(x, registry) == 1:
                    p = Degree.const(1)
            except Exception:  # noqa: BLE001 - an unreadable degree keeps the wedge's own (undecided) reading
                pass
        out.append(p)
    return tuple(out)


def record_order_permutation(factors, registry: Optional[PropertyRegistry]) -> None:
    """A normal form that DID reorder or zero ``factors`` (the children of a
    graded product) records what the move rests on: the absent / present
    order declarations of every factor's tree (:func:`record_order_scan`;
    K-SAG F26-KO r2 M-1: ``a ∧ b = −b ∧ a`` is unmet once ``a`` is declared
    ``NonCommuting``). Once per factor per read log."""
    for c in factors:
        record_order_scan(c, registry)


def order_agreement_refusal(lhs: Expr, rhs: Expr, registry: Optional[PropertyRegistry]) -> Optional[str]:
    """Why a SECOND reader of a side's order may not judge ``lhs = rhs``:
    a strategy that decides the goal from a model of its own (agreement on
    generic sections evaluates the sides by the degree law alone) asks THE
    order judgment first (K-SAG F26-KO S-1 (b), K-5; K1 K-1). ``None`` when
    no node of either side holds an order declaration, or when every one is
    a consistently odd ``AntiCommuting`` node and THE order judgment admits
    the reordering of every product / wedge of the sides
    (:func:`order_permits_permutation`): there the degree law and the
    declarations agree. Otherwise the reason (a conflicting declaration, an
    even-degree ``AntiCommuting`` value, ``NonCommuting``, an
    ``AntiCommuting`` node of no shown parity, a hidden declaration, the
    budget): the strategy refuses, it never picks one reading."""
    from jacopy.core.expr import Product as _Product
    from jacopy.core.fields import iter_identity_nodes
    from jacopy.core.wedge import Wedge

    for side in (lhs, rhs):
        p = order_profile(side, registry)
        if p.declared:  # a side without order declarations: nothing for the judgment to refuse
            _record_order_reads(p, registry)
            if p.budget or p.hidden or p.conflicting or p.even or p.noncommuting or p.anticommuting:
                return (f"the order declarations of {side._repr_inner()} are THE order judgment's "
                        "(conflicting, NonCommuting, no shown parity or hidden): no second reading")
            for n in iter_identity_nodes(side):
                # a REFUSAL reads a caller's product / wedge subclass as one too (stricter, never a
                # permission; the rewriting reads ask library_instance)
                if isinstance(n, (_Product, Wedge)) and not order_permits_permutation(n.children, registry):
                    return (f"THE order judgment refuses to reorder {n._repr_inner()}: "
                            "no second reading of its AntiCommuting factors")
    for side in (lhs, rhs):
        record_order_scan(side, registry)  # the accepted reading rests on the absent declarations too
    return None


def _declared_noncommuting(c: Expr, registry: Optional[PropertyRegistry]) -> bool:
    """Does ``c`` hold, anywhere in its tree, an order declaration that
    restricts a move (``NonCommuting``, ``AntiCommuting``, a hidden order
    declaration; :func:`order_profile`)? The legacy guard of
    :func:`scalar_split` and of the wedge normal form, retired in lane O step 9
    (both now ask THE order judgment); kept as a report; reads untracked."""
    return order_profile(c, registry).declared


def order_conflicts(expr: Expr, registry: Optional[PropertyRegistry]) -> tuple:
    """The nodes of ``expr`` whose declarations disagree on whether they may
    move past another factor, each with what disagrees: ``(node, why)``.
    A ``C^∞(M)`` function by THE type source (:func:`is_pullable_scalar`)
    that the caller ALSO declared ``NonCommuting`` / ``AntiCommuting``, a
    numeral declared of a non-zero degree (:class:`OrderProfile`
    ``conflicting``), a graded value of an even degree declared
    ``AntiCommuting`` (``even``: its degree says it commutes). THE order
    judgment never moves such a factor (K-SAG F25-6 lane O); a verdict that
    leaves the goal open names them and the conflicting declaration
    (MERGE-F26-OC: an even-degree value is no "function"). Sorted by
    display; reads the registry untracked (a report, never a licence)."""
    if registry is None:
        return ()
    found = {}
    with registry.untracked():
        profile = order_profile(expr, registry)
        for n in profile.conflicting:
            if isinstance(n, (Integer, Rational)):
                why = "a numeral also declared of a non-zero degree"
            elif any(m is n for m in profile.ambiguous):
                why = "a function (Graded(0)) also declared AntiCommuting"
            else:
                why = "a function (Graded(0)) also declared NonCommuting"
            found.setdefault(n._repr_inner(), (n, why))
        named = {id(n): why for n, why in profile.contradictions}
        for n in profile.even:
            why = named.get(id(n), "a value of even degree also declared AntiCommuting")
            found.setdefault(n._repr_inner(), (n, why))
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
        from jacopy.central.objects.kind import declared_graded  # noqa: WPS433 - THE degree judge (F26-T T0.0)

        scalar = registry.get(expr, Scalar)  # the visible Scalar: a recorded hypothesis
        raw = (  # recorded as RAW facts
            declared_graded(expr, registry, read="raw_recorded" if record else "raw"),
            registry.lookup(expr, NonCommuting, record=record).prop,
            registry.lookup(expr, AntiCommuting, record=record).prop,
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
            from jacopy.central.objects.kind import declared_graded  # noqa: WPS433 - THE degree judge (F26-T T0.0)

            own = (declared_graded(expr, registry, read="raw_recorded" if record else "raw"),
                   registry.lookup(expr, NonCommuting, record=record).prop,
                   registry.lookup(expr, AntiCommuting, record=record).prop)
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
