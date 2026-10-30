"""
Canonical pairing ``⟨α, X⟩`` — evaluation of a 1-form against a vector
field into a scalar.

This is a core *evaluation primitive* (just like
:class:`~jacopy.core.multi_eval.MultiEval`): it takes two arguments and
produces a degree-0 (scalar) expression. Structurally it stores the
pair symmetrically — the semantic order (first slot: 1-form; second
slot: vector field) is the caller's responsibility.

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

    Children ``(alpha, X)`` are stored in the order given; equality is
    structural. The semantic order (1-form, vector field) is under the
    caller's control.
    """

    __slots__ = ("_alpha", "_X")

    def __init__(self, alpha: Expr, X: Expr) -> None:
        if not isinstance(alpha, Expr):
            raise TypeError("Pairing first argument must be an Expr")
        if not isinstance(X, Expr):
            raise TypeError("Pairing second argument must be an Expr")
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


def pairing(alpha: Expr, X: Expr) -> Pairing:
    """Build the pairing ``⟨α, X⟩`` (readable helper function)."""
    return Pairing(alpha, X)
