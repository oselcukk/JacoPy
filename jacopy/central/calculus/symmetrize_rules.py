"""
Permutation unfolding for (anti)symmetrization under evaluation.

The canonical definitions, with the ``1/k!`` normalization fixed by the
object layer (``T_(ab) = ½(T_ab + T_ba)``, ``T_[ab] = ½(T_ab − T_ba)``):

    Sym(T)(Y_1, …, Y_k) = (1/k!) Σ_σ T(Y_σ(1), …, Y_σ(k)),
    Alt(T)(Y_1, …, Y_k) = (1/k!) Σ_σ sgn(σ) T(Y_σ(1), …, Y_σ(k)).

On a single slot both are the identity (``⟨Sym(T), X⟩ = ⟨T, X⟩``).
Calculus-independent (no anchor/bracket involved).
"""

from __future__ import annotations

from itertools import permutations
from math import factorial

from jacopy.core.expr import Expr, Neg, Product, Rational, Sum
from jacopy.core.multi_eval import MultiEval
from jacopy.core.pairing import Pairing, pairing_roles, with_role_replaced
from jacopy.core.symmetrize import Antisymmetrization, Symmetrization
from jacopy.proof.expansion import Definition


def _perm_sign(perm) -> int:
    """Parity (0 even / 1 odd) of an index permutation tuple."""
    perm = list(perm)
    swaps = 0
    for i in range(len(perm)):
        while perm[i] != i:
            j = perm[i]
            perm[i], perm[j] = perm[j], perm[i]
            swaps += 1
    return swaps % 2


class SymAltEvalDefinition(Definition):
    """Unfold ``Sym(T)(Y…)`` / ``Alt(T)(Y…)`` into the permutation sum."""

    name = (
        "(anti)symmetrization: Sym/Alt(T)(Y_1,…,Y_k) = "
        "(1/k!) Σ_σ (±) T(Y_σ(1),…,Y_σ(k))"
    )
    anchor = (Pairing, MultiEval)

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr, getattr(self, "_registry", getattr(self, "_r", None)))

    def _matches_shape(self, expr: Expr) -> bool:
        if isinstance(expr, Pairing):
            # the projection-headed slot by ROLE (pairing_roles)
            roles = pairing_roles(expr, lambda x: isinstance(x, (Symmetrization, Antisymmetrization)))
            if roles is None:
                return False
            head, arity = roles[0], 1
        elif isinstance(expr, MultiEval):
            head, arity = expr.head, expr.arity
        else:
            return False
        if not isinstance(head, (Symmetrization, Antisymmetrization)):
            return False
        # the projection permutes the slots of a k-slot map: the inner map
        # has exactly as many slots as the evaluation fills, by THE typing
        # (T2a K3: Sym(f)(X, Y), Sym(ω₂)(X, Y, Z) unfolded)
        return _slot_count(head.arg) == arity


    def rewrite(self, expr: Expr) -> Expr:
        if isinstance(expr, Pairing):
            # One slot: both projections are the identity.
            head, _ = pairing_roles(expr, lambda x: isinstance(x, (Symmetrization, Antisymmetrization)))
            return with_role_replaced(expr, head, head.arg)
        head = expr.head
        inner = head.arg
        args = expr.args
        k = len(args)
        signed = isinstance(head, Antisymmetrization)
        terms = []
        for perm in permutations(range(k)):
            permuted = tuple(args[i] for i in perm)
            node: Expr = MultiEval(
                inner,
                *permuted,
                # The projection's own symmetry is what we are
                # unfolding; the inner evaluation carries no declared
                # symmetry of its own.
                alternating=False,
                slot_kind=expr.slot_kind,
            )
            if signed and _perm_sign(perm):
                node = Neg(node)
            terms.append(node)
        return Product(Rational(1, factorial(k)), Sum(*terms))


def _slot_count(inner: Expr):
    """The number of slots of ``inner`` by THE typing: a (q,r)-tensor q + r,
    a p-form / p-vector p; ``None`` otherwise."""
    from jacopy.central.objects.kind import kind_of
    from jacopy.proof.registry_facts import current_context

    ctx = current_context()
    k = kind_of(inner, ctx[0] if ctx is not None else None)
    if k.kind == "tensor" and k.signature is not None:
        return sum(k.signature)
    if k.kind in ("form", "multivector"):
        return k.concrete_degree
    return None
