"""
Canonical pairing ``⟨α, X⟩`` — evaluation of a 1-form against a vector
field into a scalar.

This is a core *evaluation primitive* (just like
:class:`~jacopy.core.multi_eval.MultiEval`): it takes two arguments and
produces a degree-0 (scalar) expression. The pairing is symmetric in
meaning, so it has ONE node: a vector given beside a 1-form is stored
1-form first (``Pairing(X, a)`` is ``⟨a, X⟩``; K-SAG F25-5 lane T, K3e
K-1, merged at MERGE-F25-6). Any other pair is stored in the order given;
rules read the slots by role (:func:`pairing_roles`), never by position.

The pairing is bilinear; algorithms that distribute over
:class:`~jacopy.core.expr.Sum` or pull out scalar factors process this
node like any other Expr by visiting its children. From the
product-rule layer's point of view it is a leaf.

Why it lives in ``core``: ``degree_of`` (the algebra layer) recognises
it as a scalar-producer; keeping it in the core avoids making it
depend on any geometry package.
"""

from __future__ import annotations

from typing import Any, Optional, Tuple

from jacopy.core.expr import Expr


class Pairing(Expr):
    """Canonical pairing ``⟨α, X⟩``.

    Children ``(alpha, X)``: a vector (1-vector) given first beside a 1-form
    is swapped to the canonical order (1-form, vector field), so ``⟨X, a⟩``
    and ``⟨a, X⟩`` are one node; otherwise stored in the order given.
    Equality is structural.
    """

    __slots__ = ("_alpha", "_X")
    linear_edges = ((0, "any"), (1, "any"))

    def __init__(self, alpha: Expr, X: Expr) -> None:
        if not isinstance(alpha, Expr):
            raise TypeError("Pairing first argument must be an Expr")
        if not isinstance(X, Expr):
            raise TypeError("Pairing second argument must be an Expr")
        if _vector_beside_one_form(alpha, X):
            alpha, X = X, alpha
        self._alpha = alpha
        self._X = X

    @property
    def alpha(self) -> Expr:
        return self._alpha

    @property
    def X(self) -> Expr:
        return self._X

    @property
    def children(self) -> Tuple[Expr, ...]:
        return (self._alpha, self._X)

    def _key(self) -> Any:
        return (self._alpha, self._X)

    def _repr_inner(self) -> str:
        return f"⟨{self._alpha._repr_inner()}, {self._X._repr_inner()}⟩"


def pairing_roles(node: "Pairing", is_role) -> Optional[Tuple[Expr, Expr]]:
    """THE role read of a pairing: ``(x, other)`` where ``x`` is the operand
    for which ``is_role(x)`` holds (the operator-headed slot a rule unrolls,
    the covector of a calculus …) — first the stored first slot, then the
    second: the storage order of ``⟨·, ·⟩`` carries no meaning, a rule never
    reads a slot by position. ``None`` when neither operand has the role."""
    for x, other in ((node.alpha, node.X), (node.X, node.alpha)):
        if is_role(x):
            return x, other
    return None


def with_role_replaced(node: "Pairing", old: Expr, new: Expr) -> "Pairing":
    """``node`` with the operand ``old`` (one :func:`pairing_roles` returned)
    replaced by ``new``, in its own slot: a role rewrite keeps the pairing's
    storage order (the order decides identity only)."""
    if node.alpha is old:
        return Pairing(new, node.X)
    return Pairing(node.alpha, new)


def form_first(node: "Pairing", registry) -> Optional["Pairing"]:
    """THE canonical reading of a pairing in a registry: FORM FIRST
    (K-SAG MERGE-F26-OC fix round 1, KO S-2). The construction swaps a vector
    given first only where the registry-free typing reads both slots
    (``⟨X, a⟩``); ``⟨f·X, a⟩`` with ``f`` a function by declaration stays
    vector-first there. Where THE typing in ``registry`` reads the stored first
    slot a vector (a 1-vector) and the second a 1-form, the pairing with the
    slots exchanged (one element, two spellings: ``⟨f·X, a⟩`` IS
    ``⟨a, f·X⟩``); else ``None``. The reads are tracked: the normal form rests
    on the typing."""
    from jacopy.central.objects.kind import kind_of  # noqa: WPS433 - the type source sits above core

    def slot(x):
        k = kind_of(x, registry)
        if k.kind == "vector" or (k.kind == "multivector" and k.concrete_degree == 1):
            return "vector"
        if k.kind == "form" and k.concrete_degree == 1:
            return "1-form"
        return None

    if slot(node.alpha) == "vector" and slot(node.X) == "1-form":
        return Pairing(node.X, node.alpha)
    return None


def _vector_beside_one_form(first: Expr, second: Expr) -> bool:
    """Is ``first`` a vector (a 1-vector) and ``second`` a 1-form, by THE
    typing (:func:`~jacopy.central.objects.kind.kind_of`, no registry: the
    types the nodes themselves carry)?"""
    return _slot_class(first) == "vector" and _slot_class(second) == "1-form"


def _slot_class(x: Expr) -> Optional[str]:
    """``"vector"`` / ``"1-form"`` / ``None`` for ``x`` by THE registry-free
    typing. Only the storage ORDER of the symmetric pairing depends on it, never
    a verdict, so the reading is not a proof dependency: it is asked outside the
    proof's read log. Not remembered per node (a cache would keep every node
    ever paired alive; K-SAG F26 C, K4 K-7). A caller's typing hook that raises
    while the pairing is built leaves the order as given (``None``: the
    construction never breaks on the caller's code, THE engine boundary
    :func:`jacopy.proof.result.raised_in_callers_code`); a library error
    propagates.

    Performance (K-SAG PERF O2): the answer for a PURE library tree
    (:func:`jacopy.core.trust.pure_library_tree`: every node a library
    class's, honest, edges readable) is kept in a bounded table keyed by the
    node (its ``==`` / ``hash`` are the library's code), with the proof
    context the typing ran in: a calculus hook (the tilde calculi) reads the
    context's registry, so an entry answers only in the same context
    registry (a library registry, held weakly) at the same ``version``. A
    tree holding a caller's node is never kept (its classes are re-read at
    every construction), nor is an answer from the absorbed caller error."""
    from jacopy.central.objects.kind import kind_of  # noqa: WPS433 - the type source sits above core
    from jacopy.core import registry as _registry  # noqa: WPS433

    memo_ctx = _memo_context(x)
    if memo_ctx is not None:
        hit = _SLOT_MEMO.get(x)
        if hit is not None and _same_context(hit[0], memo_ctx):
            return hit[1]
    stack = getattr(_registry._READS, "stack", None)
    _registry._READS.stack = None
    try:
        k = kind_of(x)
    except Exception as exc:  # noqa: BLE001 - THE engine boundary: only a caller's code is absorbed
        from jacopy.proof.expansion import caller_interrupt  # noqa: WPS433 - the caller's interrupt passes
        from jacopy.proof.result import raised_in_callers_code  # noqa: WPS433

        if raised_in_callers_code(exc) and not caller_interrupt(exc):
            return None
        raise
    finally:
        _registry._READS.stack = stack
    if k.kind == "vector" or (k.kind == "multivector" and k.concrete_degree == 1):
        answer = "vector"
    elif k.kind == "form" and k.concrete_degree == 1:
        answer = "1-form"
    else:
        answer = None
    from jacopy.core.opaque_operand import abstraction_open  # noqa: WPS433

    if memo_ctx is not None and not abstraction_open():  # a placeholder tree is never kept (K-SAG lane E)
        if len(_SLOT_MEMO) >= _SLOT_MEMO_MAX:
            _SLOT_MEMO.clear()
        _SLOT_MEMO[x] = (memo_ctx, answer)
    return answer


#: pure library tree -> ((weak reference to the context registry or None, its version), answer) of
#: :func:`_slot_class` (K-SAG PERF O2). Bounded: cleared when it grows large. Only pure library
#: trees are keys: no caller's node or class is kept alive here.
_SLOT_MEMO: dict = {}
_SLOT_MEMO_MAX = 8192


def _memo_context(x):
    """``(weak reference to the context registry or None, its version)``
    when ``x`` is a pure library tree whose answer may be kept, else
    ``None`` (never kept)."""
    import weakref

    from jacopy.core.trust import is_library_class, pure_library_tree  # noqa: WPS433
    from jacopy.proof.registry_facts import current_context  # noqa: WPS433

    if not pure_library_tree(x):
        return None
    ctx = current_context()
    reg = ctx[0] if ctx is not None else None
    if reg is None:
        return (None, None)
    if not is_library_class(type(reg)):
        return None  # a caller's registry class: never kept
    try:
        return (weakref.ref(reg), reg.version)
    except (TypeError, AttributeError):
        return None


def _same_context(kept, now) -> bool:
    if kept[0] is None or now[0] is None:
        return kept[0] is None and now[0] is None
    reg = kept[0]()
    return reg is not None and reg is now[0]() and kept[1] == now[1]


def pairing(alpha: Expr, X: Expr) -> Pairing:
    """Build the pairing ``⟨α, X⟩`` (readable helper function)."""
    return Pairing(alpha, X)
