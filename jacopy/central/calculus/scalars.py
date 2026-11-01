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
    K-SAG MERGE2 §9.4, F25 lane R) — and THE order judgment lets it leave
    its place (:func:`order_movable`: a function the caller also declared
    ``NonCommuting`` / ``AntiCommuting`` stays in its slot; K-SAG F25-6
    lane O). The typing half alone is :func:`is_nonzero_function`."""
    return is_nonzero_function(c, registry) and order_movable(c, registry).admits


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
        # THE order judgment's one-factor half (order_movable): a function the caller ALSO declared
        # NonCommuting / AntiCommuting (anywhere in its tree) is never pulled out of its slot, the
        # LEADING one included (K-SAG F25-6 lane O; F25G5 K3d K-1, K3e M-2: ⟨a, nc·X⟩ = nc·a(X))
        return (is_nonzero_function(c, registry) and (not constants_only or is_real_constant(c, registry))
                and order_movable(c, registry).admits)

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
        from jacopy.central.objects.kind import kind_of  # noqa: WPS433

        for i, ok in enumerate(flags):
            if not ok:
                continue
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
                # THE order judgment of the pair, read in the C∞-module (a linear slot)
                verdict, delta = order_judgment(kids[j], kids[i], registry, module=True)
                if verdict.status is not _defined() or delta.parity() != 0:
                    return None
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
    * ``odd_nodes`` — the other ``AntiCommuting`` nodes that are
      consistently odd (not a function, ``Graded`` absent or a concrete odd
      degree): inside a factor their sign is THE degree law's;
    * ``anticommuting`` — the remaining ``AntiCommuting`` nodes (an even or
      a symbolic declared degree): no parity is shown;
    * ``odd`` — the factor ITSELF is a consistently odd ``AntiCommuting``
      node and holds no other order declaration;
    * ``hidden`` — a node whose order declarations the visibility filters
      hide (strict mode, ``axioms()``): no default stands in for it;
    * ``budget`` — the tree exceeded :data:`ORDER_SCAN_BUDGET`.

    Read RAW (a visibility filter never hides a declaration that forbids a
    move) and untracked; :func:`order_judgment` records the positive
    declarations it relies on."""

    __slots__ = ("conflicting", "noncommuting", "anticommuting", "odd_nodes", "odd", "hidden", "budget")

    def __init__(self, conflicting=(), noncommuting=(), anticommuting=(), odd_nodes=(), odd=False, hidden=False,
                 budget=False):
        self.conflicting = tuple(conflicting)
        self.noncommuting = tuple(noncommuting)
        self.anticommuting = tuple(anticommuting)
        self.odd_nodes = tuple(odd_nodes)
        self.odd = odd
        self.hidden = hidden
        self.budget = budget

    @property
    def restricts(self) -> bool:
        """Does a node's declaration restrict a move (THE order judgment's
        refusals: a conflict, ``NonCommuting``, an ``AntiCommuting`` node of
        no shown parity, the factor itself odd, a hidden declaration, the
        budget)?"""
        return bool(self.conflicting or self.noncommuting or self.anticommuting or self.odd or self.hidden
                    or self.budget)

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


def _consistently_odd(n: Expr, registry: PropertyRegistry) -> bool:
    """``n`` declared ``AntiCommuting`` reads as an odd element: not a function
    by THE type source and its raw ``Graded`` absent or a concrete odd
    degree (a symbolic or an even degree is no shown parity)."""
    from jacopy.central.objects.kind import kind_of  # noqa: WPS433 - central objects sit above this module

    if kind_of(n, registry).kind in ("function", "zero"):
        return False
    graded = registry.lookup(n, Graded).prop
    if graded is None:
        return True
    k = graded.degree.as_int()
    return k is not None and k % 2 == 1


def order_profile(c: Expr, registry: Optional[PropertyRegistry]) -> OrderProfile:
    """THE order reading of one factor (:class:`OrderProfile`); cached per
    registry version. No registry: nothing is declared."""
    if registry is None or not isinstance(c, Expr):
        return _CLEAN
    key = (id(registry), registry.version, id(c))
    hit = _PROFILE_CACHE.get(key)
    if hit is not None and hit[0] is c and hit[1] is registry:
        return hit[2]
    from jacopy.core.fields import iter_identity_nodes
    from jacopy.core.registry import order_properties

    conflicting, noncommuting, anticommuting, odd_nodes = [], [], [], []
    hidden = budget = False
    order = order_properties()
    with registry.untracked():
        count = 0
        try:
            for n in iter_identity_nodes(c):
                count += 1
                if count > ORDER_SCAN_BUDGET:
                    budget = True
                    break
                if registry.hides(n, order):
                    hidden = True
                nc = registry.lookup(n, NonCommuting).prop is not None
                ac = registry.lookup(n, AntiCommuting).prop is not None
                if not (nc or ac):
                    continue
                if is_nonzero_function(n, registry):
                    conflicting.append(n)
                elif nc:
                    noncommuting.append(n)
                elif _consistently_odd(n, registry):
                    odd_nodes.append(n)
                else:
                    anticommuting.append(n)
        except RecursionError:
            budget = True
        except Exception:  # noqa: BLE001 - a tree the walk cannot read is not read: never a permission
            budget = True
    odd = any(n is c for n in odd_nodes)
    if odd:
        odd_nodes = [n for n in odd_nodes if n is not c]
        # the factor itself odd: its sign is the AntiCommuting law's only when nothing else is declared inside
        if odd_nodes or conflicting or noncommuting or anticommuting:
            anticommuting.append(c)
            odd = False
    profile = OrderProfile(conflicting, noncommuting, anticommuting, odd_nodes, odd, hidden, budget)
    if not profile.declared:
        profile = _CLEAN
    if len(_PROFILE_CACHE) >= _PROFILE_CACHE_LIMIT:
        _PROFILE_CACHE.clear()
    _PROFILE_CACHE[key] = (c, registry, profile)  # c and registry stay alive: their ids are not reused
    return profile


def _record_order_reads(profile: OrderProfile, registry: PropertyRegistry) -> None:
    """The declarations a verdict relies on become the reading step's
    hypotheses (raw facts, KS-8: the order reading lands in ``requires``)."""
    for n in profile.conflicting + profile.noncommuting + profile.anticommuting + profile.odd_nodes:
        for cls in (NonCommuting, AntiCommuting):
            registry.lookup(n, cls, record=True)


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

    ba = a.base if isinstance(a, Power) else a
    bb = b.base if isinstance(b, Power) else b
    return ba == bb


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

    if is_real_constant(c, registry):
        return Verdict(Status.DEFINED, "real_constant")
    p = order_profile(c, registry)
    if not p.restricts:
        return Verdict(Status.DEFINED, "no_order_declaration")
    _record_order_reads(p, registry)
    if p.budget:
        return Verdict(Status.UNRECOGNIZED, "budget")
    if p.hidden:
        return Verdict(Status.UNRECOGNIZED, "order_hidden")
    if p.conflicting:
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
        return Verdict(Status.DEFINED, "no_order_declaration")
    _record_order_reads(p, registry)
    if p.budget:
        return Verdict(Status.UNRECOGNIZED, "budget")
    if p.hidden:
        return Verdict(Status.UNRECOGNIZED, "order_hidden")
    if p.conflicting:
        return Verdict(Status.UNRECOGNIZED, "order_conflict")
    if p.anticommuting:
        return Verdict(Status.UNRECOGNIZED, "order_parity_unknown")
    return Verdict(Status.DEFINED, "degree_law")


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
       except past a power of its own base (``same_base``);
    4. a ``NonCommuting`` node on ONE side suffices: UNDEFINED
       ``order_forbidden`` (again except ``same_base``);
    5. ``AntiCommuting``: ``-1`` only when BOTH sides are themselves
       consistently odd (:class:`OrderProfile` ``odd``); one
       ``AntiCommuting`` side commutes only past a partner SHOWN of even
       degree that holds no ``AntiCommuting`` node; else UNRECOGNIZED
       ``order_parity_unknown``;
    6. the typing (the product sort's classes, :func:`_order_by_typing`):
       ``GradedCommutative`` pairs and graded values swap with the Koszul
       sign, a function commutes with a value, operator compositions keep
       their order. ``module=True`` asks the question of a ``C^∞``-module
       (a linear slot's scalar pull-out): a function commutes with every
       value of known kind that is not an operator factor
       (:func:`~jacopy.central.objects.kind.commutes_with_functions`).

    ``STRUCTURAL``: no verdict is ``CONDITIONAL`` (nothing is recorded as a
    condition); the declarations read on a refusal or a permission are
    recorded as raw facts. ``constants`` (optional) is the set of factors the
    caller already classified as ℝ-constants."""
    from jacopy.core.symbolic_degree import Degree
    from jacopy.proof.judgment import Status, Verdict  # noqa: WPS433 - the judgment sits above this module

    if registry is None:
        registry = PropertyRegistry()
    pa, pb = order_profile(a, registry), order_profile(b, registry)
    for p in (pa, pb):
        if p.declared:
            _record_order_reads(p, registry)
    if pa.budget or pb.budget:
        return Verdict(Status.UNRECOGNIZED, "budget"), None
    if pa.hidden or pb.hidden:
        return Verdict(Status.UNRECOGNIZED, "order_hidden"), None
    if constants is None:
        a_const, b_const = is_real_constant(a, registry), is_real_constant(b, registry)
    else:
        a_const, b_const = a in constants, b in constants
    if a_const or b_const:
        return Verdict(Status.DEFINED, "real_constant"), Degree.const(0)
    # the factor's own declarations, read TRACKED as the product sort always did (an absent one is a
    # recorded hypothesis "relies on undeclared properties"); the tree's are in the profile
    own_nc = registry.has(a, NonCommuting) or registry.has(b, NonCommuting)
    if pa.conflicting or pb.conflicting:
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
            return Verdict(Status.DEFINED, "anticommute"), Degree.const(1)
        if (pa.odd or own_ac[0]) and (pb.odd or own_ac[1]):
            return Verdict(Status.UNRECOGNIZED, "order_parity_unknown"), None
        other = b if (pa.odd or own_ac[0]) else a
        if not _shown_even(other, registry):
            return Verdict(Status.UNRECOGNIZED, "order_parity_unknown"), None
    # an odd AntiCommuting node INSIDE a factor (o(X), a power of o): THE degree law signs it
    return _order_by_typing(a, b, registry, module=module)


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

    from jacopy.algorithms.sort_product import _degree_of, _swap_class  # noqa: WPS433 - the sort's classes

    try:
        if registry.has(a, GradedCommutative) and registry.has(b, GradedCommutative):
            return Verdict(Status.DEFINED, "koszul"), _degree_of(a, registry) * _degree_of(b, registry)
        ca, cb = _swap_class(a, registry), _swap_class(b, registry)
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
        if ca == "value" and cb == "value":
            # implicit default: both graded VALUES → Koszul, the sign read by THE degree law
            return Verdict(Status.DEFINED, "koszul"), _degree_of(a, registry) * _degree_of(b, registry)
    except ValueError:  # an ungraded factor (UngradedFactorError) has no order
        return Verdict(Status.UNRECOGNIZED, "order_ungraded"), None
    # a multivector-type element next to another non-scalar: the Product reading (wedge vs
    # composition) and the grading are not certified — keep the order
    return Verdict(Status.UNRECOGNIZED, "order_unknown"), None


def pull_requirements(product: Expr, scalars) -> list:
    """What pulling ``scalars`` (factors of ``product``) out of a linear slot
    NEEDS, as data for :meth:`~jacopy.proof.expansion.Definition.requirements`
    (K-SAG F25-6 lane O): each pulled factor may move at all
    (:class:`~jacopy.proof.judgment.Movable`) and commutes with every
    remaining factor written before it (:class:`~jacopy.proof.judgment.Commutes`)."""
    from jacopy.proof.judgment import Commutes, Movable  # noqa: WPS433 - the judgment sits above this module

    kids = product.children if isinstance(product, Product) else (product,)
    pulled = []
    for s in scalars:  # the product scalar_split builds of several pulled factors: its factors
        pulled.extend(s.children if isinstance(s, Product) and s not in kids else (s,))
    reqs = []
    for i, c in enumerate(kids):
        if c not in pulled:
            continue
        reqs.append(Movable(c))
        reqs.extend(Commutes(kids[j], c) for j in range(i) if kids[j] not in pulled)
    reqs.extend(Movable(s) for s in pulled if s not in kids)  # a pulled factor not written as one factor
    return reqs


def _declared_noncommuting(c: Expr, registry: Optional[PropertyRegistry]) -> bool:
    """Does ``c`` hold, anywhere in its tree, an order declaration that
    restricts a move (``NonCommuting``, ``AntiCommuting``, a hidden order
    declaration; :func:`order_profile`)? The legacy guard of
    :func:`scalar_split` and of the wedge normal form, kept until the order
    judgment's equivalence is shown (lane O step 9); reads untracked."""
    return order_profile(c, registry).declared


def order_conflicts(expr: Expr, registry: Optional[PropertyRegistry]) -> tuple:
    """The nodes of ``expr`` whose declarations disagree on whether they may
    move past another factor: a ``C^∞(M)`` function by THE type source
    (:func:`is_pullable_scalar`) that the caller ALSO declared
    ``NonCommuting`` / ``AntiCommuting`` (:class:`OrderProfile`
    ``conflicting``). THE order judgment never moves such a factor (K-SAG
    F25-6 lane O); a verdict that leaves the goal open names them. Sorted by
    display; reads the registry untracked (a report, never a licence)."""
    if registry is None:
        return ()
    found = {}
    with registry.untracked():
        for n in order_profile(expr, registry).conflicting:
            found.setdefault(n._repr_inner(), n)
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
