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
    propagates."""
    from jacopy.central.objects.kind import kind_of  # noqa: WPS433 - the type source sits above core
    from jacopy.core import registry as _registry  # noqa: WPS433

    stack = getattr(_registry._READS, "stack", None)
    _registry._READS.stack = None
    try:
        k = kind_of(x)
    except Exception as exc:  # noqa: BLE001 - THE engine boundary: only a caller's code is absorbed
        from jacopy.proof.result import raised_in_callers_code  # noqa: WPS433

        if raised_in_callers_code(exc):
            return None
        raise
    finally:
        _registry._READS.stack = stack
    if k.kind == "vector" or (k.kind == "multivector" and k.concrete_degree == 1):
        return "vector"
    if k.kind == "form" and k.concrete_degree == 1:
        return "1-form"
    return None


def pairing(alpha: Expr, X: Expr) -> Pairing:
    """Build the pairing ``⟨α, X⟩`` (readable helper function)."""
    return Pairing(alpha, X)
