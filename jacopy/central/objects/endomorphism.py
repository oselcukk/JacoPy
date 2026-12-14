"""
Invertible bundle endomorphisms — the primitive behind
the frame-change twist ``Ψ_m = [[m, 0], [0, m̃]]`` [TW (7.11),
arXiv:2409.11973].

An endomorphism pair is identified by NAME: ``EndoVF("m", X)`` is
``m(X) ∈ TM`` and ``EndoForm("m", ω)`` is ``m̃(ω) ∈ Λᵖ``; the
``inverted`` flag marks ``m⁻¹`` / ``m̃⁻¹``. Two definitional rule
families give them semantics:

* :class:`EndoLinearityDefinition` — ``m`` and ``m̃`` are
  C∞-linear bundle maps: sums, negations, zeros and scalar factors
  pull out of the argument slot (tensoriality — unlike the Lie
  direction, a bundle map has no derivative anomaly).
* :class:`EndoInverseDefinition` — ``m⁻¹(m(x)) → x`` and
  ``m(m⁻¹(x)) → x`` (same name, opposite flags), on both sides.

Everything else about ``Ψ_m`` (the conjugated brackets and calculus,
TW (7.13)-(7.16)) is a theorem in :mod:`jacopy.packages.drinfeld.twist`.
The atoms are inert otherwise — an opaque automorphism has nothing
more to expand into (honest-fail policy)."""

from __future__ import annotations

from typing import Any, Optional

from jacopy.algebra.derivation import Derivation
from jacopy.core.expr import Atom, Expr, Integer, Neg, Product, Sum
from jacopy.core.registry import PropertyRegistry
from jacopy.core.symbolic_degree import Degree
from jacopy.proof.expansion import Definition


class EndoVF(Derivation):
    """``m(X)`` — the image of a vector field under the bundle
    endomorphism named ``name`` (``m⁻¹(X)`` when ``inverted``). A
    vector field itself: degree-0 derivation, wedge degree 1."""

    __slots__ = ("_endo_name", "_arg", "_inverted")
    linear_edges = ((0, "any"),)

    #: Parametric value: (endomorphism, X, inverted) is the identity, the
    #: display is spelled from it (K1-16).
    display_name_is_identity = False

    def __init__(
        self, name: str, X: Expr, *, inverted: bool = False
    ) -> None:
        if not isinstance(X, Expr):
            raise TypeError("EndoVF requires an Expr vector field")
        tag = f"{name}⁻¹" if inverted else name
        super().__init__(f"{tag}({X._repr_inner()})", degree=0)
        self._endo_name = name
        self._arg = X
        self._inverted = inverted

    @property
    def endo_name(self) -> str:
        return self._endo_name

    @property
    def arg(self) -> Expr:
        return self._arg

    @property
    def inverted(self) -> bool:
        return self._inverted

    @property
    def wedge_degree(self) -> Degree:
        return Degree.const(1)

    @property
    def rewritable_slots(self):
        return (self._arg,)

    #: a vector field (a derivation): nothing is written before its operand
    written_before_operand = ()

    def with_slots(self, X: Expr) -> "EndoVF":
        from jacopy.core.fields import rebuilt_as  # noqa: WPS433 - THE class-keeping rebuild

        return rebuilt_as(self, EndoVF(self._endo_name, X, inverted=self._inverted))

    def _key(self) -> Any:
        return (
            self._degree,
            self._endo_name,
            self._arg,
            self._inverted,
        )


class EndoForm(Atom):
    """``m̃(ω)`` — the image of a form under the ``Λᵖ``-side of the
    endomorphism pair named ``name`` (``m̃⁻¹(ω)`` when ``inverted``).
    Degree follows the argument."""

    __slots__ = ("_endo_name", "_arg", "_inverted", "_degree_cache")
    linear_edges = ((0, "any"),)

    def __init__(
        self, name: str, omega: Expr, *, inverted: bool = False
    ) -> None:
        self._degree_cache = None
        if not isinstance(omega, Expr):
            raise TypeError("EndoForm requires an Expr form")
        self._endo_name = name
        self._arg = omega
        self._inverted = inverted

    @property
    def endo_name(self) -> str:
        return self._endo_name

    @property
    def arg(self) -> Expr:
        return self._arg

    @property
    def inverted(self) -> bool:
        return self._inverted

    @property
    def degree(self) -> Degree:
        # The Λᵖ-side acts on FORMS only: a
        # vector field's instance degree is its OPERATOR degree 0, so
        # reading it made m̃(X) a "0-form", i.e. a scalar function.
        # Anything not typed as a form (or a 0-form) has no degree here.
        if self._degree_cache is not None:
            return self._degree_cache  # the argument is immutable
        from jacopy.central.objects.kind import kind_of  # noqa: WPS433

        k = kind_of(self._arg, None)
        if k.kind in ("form", "function", "zero") and isinstance(
            k.degree, Degree
        ):
            self._degree_cache = k.degree
            return k.degree
        raise AttributeError(
            "EndoForm degree undetermined: the argument is not a form"
        )

    @property
    def rewritable_slots(self):
        return (self._arg,)

    def with_slots(self, omega: Expr) -> "EndoForm":
        from jacopy.core.fields import rebuilt_as  # noqa: WPS433 - THE class-keeping rebuild

        return rebuilt_as(self, EndoForm(
            self._endo_name, omega, inverted=self._inverted
        ))

    def _key(self) -> Any:
        return (
            self._endo_name,
            self._arg,
            self._inverted,
        )

    def _repr_inner(self) -> str:
        tag = (
            f"{self._endo_name}̃⁻¹"
            if self._inverted
            else f"{self._endo_name}̃"
        )
        return f"{tag}({self._arg._repr_inner()})"


class EndoLinearityDefinition(Definition):
    """C∞-linearity of a bundle endomorphism in its argument slot:
    ``m(X + Y) → m(X) + m(Y)``, ``m(−X) → −m(X)``, ``m(0) → 0``,
    ``m(f·X) → f·m(X)`` — tensoriality of a bundle map (both the
    vector and the form side)."""

    name = "endomorphism linearity: m(fX + Y) = f·m(X) + m(Y)"
    anchor = (EndoVF, EndoForm)

    def __init__(
        self, registry: Optional[PropertyRegistry] = None
    ) -> None:
        self._registry = registry

    def _split(self, arg: Expr):
        from jacopy.central.calculus.scalars import slot_split

        # THE slot pull-out: a zero factor stays, and a product of scalars only has nothing to pull
        # out of (T2a K7: m(f·g) became f·g·m(()); the map's one slot leads (MERGE-F26-OC fix
        # round 2, items 1 and 3)
        return slot_split(arg, self._registry, passes=(), anywhere=True)

    def _splits(self, arg: Expr) -> bool:
        if isinstance(arg, (Sum, Neg)) or arg == Integer(0):
            return True
        return self._split(arg) is not None

    def requirements(self, expr: Expr):
        """THE slot pull's declaration (a sum, a negation and the zero move nothing)."""
        from jacopy.central.calculus.scalars import slot_pull_requirements

        if not isinstance(expr, (EndoVF, EndoForm)):
            return ()
        split = self._split(expr.arg)
        if split is None:
            return ()
        scalar, _ = split
        return slot_pull_requirements(expr.arg, list(scalar.children) if isinstance(scalar, Product) else [scalar],
                                      passes=(), registry=self._registry)

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr, getattr(self, "_registry", getattr(self, "_r", None)))

    def _matches_shape(self, expr: Expr) -> bool:
        return isinstance(
            expr, (EndoVF, EndoForm)
        ) and self._splits(expr.arg)

    def rewrite(self, expr: Expr) -> Expr:
        arg = expr.arg
        if arg == Integer(0):
            return Integer(0)
        if isinstance(arg, Sum):
            return Sum(*(expr.with_slots(c) for c in arg.children))
        if isinstance(arg, Neg):
            return Neg(expr.with_slots(arg.arg))
        scalar, core = self._split(arg)
        return Product(scalar, expr.with_slots(core))


class EndoInverseDefinition(Definition):
    """``m⁻¹(m(x)) → x`` and ``m(m⁻¹(x)) → x`` — the defining laws
    of an invertible pair (matched by name, opposite flags), on both
    the vector and the form side."""

    name = "endomorphism inverse: m⁻¹(m(x)) = x = m(m⁻¹(x))"
    anchor = (EndoVF, EndoForm)

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr)

    def _matches_shape(self, expr: Expr) -> bool:
        if not isinstance(expr, (EndoVF, EndoForm)):
            return False
        inner = expr.arg
        return (
            type(inner) is type(expr)
            and inner.endo_name == expr.endo_name
            and inner.inverted != expr.inverted
        )

    def rewrite(self, expr: Expr) -> Expr:
        return expr.arg.arg
