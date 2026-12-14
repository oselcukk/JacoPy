"""
Vector-field Lie bracket as a :class:`Derivation` atom.

Two vector fields' Lie bracket ``[X, Y]_VF`` is itself a vector field
(degree-0 derivation on functions). This module provides
:class:`LieBracketVF`: an opaque Derivation parametric in the two
vector fields, equipped with structural ``(X, Y)`` identity so two
brackets with the same arguments compare equal regardless of display
name choice.

Why a dedicated atom (instead of expanding to ``X*Y − Y*X``)
-----------------------------------------------------------

The 2f-deep / 2g-deep proof chain folds an *operator-commutator*
shape ``L_X ∘ L_Y − L_Y ∘ L_X`` into a single ``L_{[X,Y]_VF}`` step
(the vector-field Lie bracket axiom). After that fold the resulting Lie
derivative
must be applicable to a form just like any ordinary ``L_W``, in
particular, downstream Cartan-style rewrites need to see a single
:class:`~jacopy.algebra.derivation.Derivation` operand, not a
2-term commutator expansion. Keeping ``[X, Y]_VF`` opaque is what
preserves that uniformity. The literal expansion is available
through :func:`~jacopy.brackets.lie.LieBracket.expand` on the
existing :class:`~jacopy.brackets.lie.LieBracket` for callers that
need the algebraic ``X*Y − Y*X`` shape.
"""

from __future__ import annotations

from typing import Any, Optional

from jacopy.algebra.derivation import Derivation
from jacopy.core.expr import Expr


class LieBracketVF(Derivation):
    """``[X, Y]_VF``, vector-field Lie bracket as a Derivation atom.

    A degree-0 named derivation parametric in the two vector fields.
    Equality / hash are structural over ``(degree, X, Y)`` (the
    display name is presentation only and survives every rebuild) so
    two brackets built from the same arguments compare equal even
    when separately constructed; brackets over different fields
    remain distinct.
    """

    __slots__ = ("_X", "_Y")

    #: Parametric operator: ``(X, Y)`` is the identity, the name only displays it (K1-16).
    display_name_is_identity = False

    def __init__(
        self,
        X: Expr,
        Y: Expr,
        *,
        name: Optional[str] = None,
    ) -> None:
        if not isinstance(X, Expr):
            raise TypeError("LieBracketVF first argument must be an Expr")
        if not isinstance(Y, Expr):
            raise TypeError("LieBracketVF second argument must be an Expr")
        super().__init__("[,]_VF", degree=0)
        self._init_display(name, f"[{X._repr_inner()},{Y._repr_inner()}]_VF")
        self._X = X
        self._Y = Y

    @property
    def X(self) -> Expr:
        return self._X

    @property
    def Y(self) -> Expr:
        return self._Y

    @property
    def section_value(self) -> bool:
        """Not a vector field — so not a derivation of C∞(M) — when an
        operand is section-valued (a section of E ≠ TM, [u,v]_E, …) or
        is KNOWN (without a registry) to be something other than a
        vector (a form, a multivector, a function). An operand of
        unknown type stays accepted (no registry here)."""
        from jacopy.central.objects.kind import is_section_valued, kind_of

        for op in (self._X, self._Y):
            if is_section_valued(op):
                return True
            k = kind_of(op, None)
            if k.kind == "multivector" and k.concrete_degree == 1:
                continue  # a 1-vector is a vector
            if k.known and k.kind not in ("vector", "zero"):
                return True  # (the zero is the zero vector field: [V, 0] = 0 is a bracket of vector fields)
        return False

    @property
    def wedge_degree(self):
        """Multivector-grading contribution inside a Wedge: the Lie
        bracket of vector fields is again a 1-vector."""
        from jacopy.core.symbolic_degree import Degree

        return Degree.const(1)

    #: a vector field (a derivation): nothing is written before its operand
    written_before_operand = ()

    @property
    def rewritable_slots(self):
        """Engine slot protocol: rules may fire inside the bracket's
        operand slots (see ExpansionEngine.expand_once)."""
        return (self._X, self._Y)

    def slot_symmetry(self, registry=None):
        """THE slot-symmetry declaration (:mod:`jacopy.core.symmetry`):
        the Lie bracket of vector fields is alternating."""
        from jacopy.core.symmetry import SlotSymmetry, SymmetryView

        return SymmetryView(SlotSymmetry("alternating", 2), (self._X, self._Y), lambda items: self.with_slots(*items))

    def with_slots(self, X: Expr, Y: Expr) -> "LieBracketVF":
        from jacopy.core.fields import rebuilt_as  # noqa: WPS433 - THE class-keeping rebuild

        from jacopy.core.fields import rebuilt_display_name

        return rebuilt_as(self, LieBracketVF(X, Y, name=rebuilt_display_name(self, (X, Y))))

    def _key(self) -> Any:
        return (self._degree, self._X, self._Y)


def lie_bracket_vf(
    X: Expr, Y: Expr, *, name: Optional[str] = None
) -> LieBracketVF:
    """Build the vector-field Lie bracket atom ``[X, Y]_VF``."""
    return LieBracketVF(X, Y, name=name)
