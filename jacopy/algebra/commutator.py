"""
Graded commutator as a first-class Expr node.

``[A, B] := A*B − (−1)^{|A||B|} B*A``.

Kept as an opaque node (:class:`Commutator`) at build time; callers
that want the explicit signed Sum call :func:`expand`, which consults
degrees via :func:`jacopy.algebra.derivation.degree_of` and folds the
Koszul sign when its parity is decidable.

The commutator of two graded derivations is itself a graded derivation
of degree ``|A| + |B|``, that statement is a *theorem* that belongs in
the proof layer, not here. This module only provides the syntactic
object and its definitional expansion.
"""

from __future__ import annotations

from typing import Any, Optional, Tuple

from jacopy.algebra.derivation import degree_of
from jacopy.core.expr import Expr, Neg, Product, Sum
from jacopy.core.registry import PropertyRegistry
from jacopy.core.symbolic_degree import Degree


# --------------------------------------------------------------------- #
# Node                                                                   #
# --------------------------------------------------------------------- #


class Commutator(Expr):
    """``[A, B]``, graded commutator node.

    Inert by construction. :meth:`expand` produces the signed Sum when
    the degrees of ``A`` and ``B`` combine to a decidable parity.
    """

    __slots__ = ("_a", "_b")

    def __init__(self, a: Expr, b: Expr) -> None:
        if not isinstance(a, Expr):
            raise TypeError("Commutator left operand must be an Expr")
        if not isinstance(b, Expr):
            raise TypeError("Commutator right operand must be an Expr")
        self._a = a
        self._b = b

    @property
    def a(self) -> Expr:
        return self._a

    @property
    def b(self) -> Expr:
        return self._b

    @property
    def children(self) -> Tuple[Expr, ...]:
        return (self._a, self._b)

    def _key(self) -> Any:
        return (self._a, self._b)

    def _repr_inner(self) -> str:
        return f"[{self._a._repr_inner()}, {self._b._repr_inner()}]"

    # ---- expansion ------------------------------------------------- #

    def expand(
        self, registry: Optional[PropertyRegistry] = None
    ) -> Expr:
        """Return ``A*B − (−1)^{|A||B|} B*A`` with the sign folded in.

        Falls back to :func:`expand_commutator`, which handles the
        decidable / symbolic-parity distinction. Raises
        :class:`ValueError` when the parity is undecidable, the caller
        is expected to keep the Commutator node around in that case.
        """
        return expand_commutator(self, registry)


# --------------------------------------------------------------------- #
# Helpers                                                                #
# --------------------------------------------------------------------- #


def commutator(a: Expr, b: Expr) -> Commutator:
    """Shorthand factory for :class:`Commutator`."""
    return Commutator(a, b)


def expand_commutator(
    node: Commutator, registry: Optional[PropertyRegistry] = None
) -> Expr:
    """Expand a single commutator node.

    Strategy:

    * Compute ``|A|`` and ``|B|`` via :func:`degree_of`.
    * The sign exponent is ``|A| * |B|``. If parity is even, the result
      is ``A*B − B*A``; if odd, it's ``A*B + B*A``.
    * Undecidable parity raises :class:`ValueError`, representing a
      half-concrete sign would require a ``(−1)^{…}`` expression type
      that the core layer doesn't yet offer.
    """
    deg_a = degree_of(node.a, registry)
    deg_b = degree_of(node.b, registry)
    parity = (deg_a * deg_b).parity()
    if parity is None:
        raise ValueError(
            f"Cannot expand {node!r}: sign parity of "
            f"|{node.a!r}|*|{node.b!r}| is symbolic. Keep the "
            "Commutator node or supply more specific degrees."
        )
    ab = Product(node.a, node.b)
    ba = Product(node.b, node.a)
    if parity == 0:
        return Sum(ab, Neg(ba))
    return Sum(ab, ba)


def unfolded_commutator(node: Commutator, registry: Optional[PropertyRegistry] = None) -> Optional[Expr]:
    """THE definitional unfolding of an ACTING commutator,
    ``A·B − (−1)^{|A||B|} B·A`` (:func:`expand_commutator`), or ``None``
    when it is not licensed: an operand tree holding a CALLER's class (its
    degree is the caller's word, and a class vetoing its own splitting is
    left as it is; K-SAG A review 3 (6)) or a symbolic sign parity. One
    predicate for the product rule (that unfolds it) and THE typing (that
    types it as the unfolding)."""
    from jacopy.core.fields import edges
    from jacopy.core.trust import is_library_class

    stack = [node.a, node.b]
    while stack:
        x = stack.pop()
        if not isinstance(x, Expr):
            continue
        if not is_library_class(type(x)):
            return None
        stack.extend(edges(x))
    try:
        return expand_commutator(node, registry)
    except ValueError:
        return None


def is_certified_derivation(op: Expr, registry=None) -> bool:
    """Leibniz certificate, DEFAULT-REJECT — ONE judgment with the kernel
    (K-SAG F25, T1-M1): a LIBRARY operator is certified exactly when THE
    derivation judgment :func:`jacopy.proof.kernel.extensionality.derivation_signature`
    certifies it (its table condition — ``ι_X``/``L_X`` along a vector field
    on M, ``ρ(u)`` of a section, ``h·X``, a granted vector field … — so an
    operator with an undefined or untyped parameter, ``L_(0^(−1))``, is not
    one: T2a S1); a library :class:`Commutator` whose two operands are
    certified (the graded commutator of graded derivations is one; the
    kernel itself refuses only to SAMPLE composite commutators). A caller's
    class is decided by its own declaration (``leibniz``; the user
    declaration path of the trust model). A ``section_value`` atom (a
    Derivation only for slot plumbing) is never one. ``registry`` ``None``:
    the proof context's registry. Lives here, below the algorithms and the
    calculus layer, so :func:`jacopy.central.calculus.scalars.annihilates`
    and :mod:`jacopy.algorithms.product_rule` import it without a cycle."""
    from jacopy.algebra.derivation import Derivation  # noqa: WPS433 - derivation imports this module lazily
    from jacopy.core.trust import is_library_class  # noqa: WPS433

    if getattr(op, "section_value", False):
        return False
    if is_library_class(type(op)):
        if isinstance(op, Commutator):
            return is_certified_derivation(op.a, registry) and is_certified_derivation(op.b, registry)
        from jacopy.proof.kernel.extensionality import ZERO_SIGNATURE, derivation_signature  # noqa: WPS433

        reg = registry
        if reg is None:
            from jacopy.proof.registry_facts import current_context  # noqa: WPS433

            ctx = current_context()
            reg = ctx[0] if ctx is not None else None
        sig = derivation_signature(op, reg)
        if sig is not None:
            return sig != ZERO_SIGNATURE
        # a library Derivation the kernel does not certify (another
        # calculus' d / L, ι̃_α, ∇_X, a frame field, ρ(D f) of a section the
        # node does not give a bundle — J-004 …) splits by its CLASS contract,
        # but only with its parameters TYPED by THE typing (kind_of:
        # ι_(0^(−1)), L_T, ι_P for a bivector P are not operators; T2a S1)
        from jacopy.core.trust import declared_attr  # noqa: WPS433

        # a library class: the reading records nothing (core.trust)
        if not isinstance(op, Derivation) or declared_attr(op, "leibniz", statement="is Leibniz") is False:
            return False
        from jacopy.central.objects.kind import kind_of  # noqa: WPS433

        from jacopy.errors import JacoPyError  # noqa: WPS433

        try:
            return kind_of(op, reg).known
        except JacoPyError:
            # the library's NAMED refusal (a contradiction, a slot error, a depth
            # limit) of typing the operator: not certified. Any other exception is
            # a bug and is not hidden (F25-4 T5 broad-except list, F25-5 lane D)
            return False
    # a caller's class (outside the library; K-SAG F25 lane U, kept by lane Y §7)
    from jacopy.core.trust import declared_attr, note_user_declaration  # noqa: WPS433

    # a caller's class states Leibniz as ITS declaration: used, and
    # recorded as a caller requirement (jacopy.core.trust, T1-S1)
    marker = declared_attr(op, "leibniz", statement="is Leibniz")
    if isinstance(op, Derivation):
        if marker is None:
            note_user_declaration(op, "a Derivation subclass: a derivation (Leibniz)")
        return marker is not False
    if marker is True:
        return True
    return False

