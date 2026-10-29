"""
The locality projector [MC Def 3.10].

On a REGULAR anchored bundle (``ρ`` of locally constant rank, so
``ker(ρ)`` is a subbundle [MC Def 3.9]), a **locality projector** is a
``C^∞``-linear map ``𝒫: 𝔛(E) → 𝔛(E)`` such that ``L̂ := 𝒫 ∘ L`` stays
in the locality structure ``[L̃]`` and ``im(L̂) ⊂ ker(ρ)``. It is the
ingredient that upgrades the pseudo-E-curvature to a genuine
``C^∞``-multilinear E-curvature operator [MC Cor 3.3] — that operator
itself belongs to the metric-affine package; here we mechanize the projector's two
defining properties:

* **Absorption** (``L̂ ∈ [L̃]``): on coboundary forms the projected
  operator agrees with the original — ``𝒫(L(Df, u, v)) → L(Df, u, v)``.
* **Kernel** (``im(L̂) ⊂ ker(ρ)``): ``ρ(𝒫(L(ω, u, v))) → 0`` for an
  arbitrary form slot ``ω``.

For ``ω = Df`` the two compose to ``ρ(L(Df,u,v)) = 0`` — which is NOT
an extra assumption: on a local pre-Leibniz algebroid it is a theorem
[MC Section 3, remark before Definition 3.10], mechanized as
:func:`~jacopy.central.algebroid.theorems.prove_locality_anchor_annihilation`
and enterable by citation. The projector context therefore requires
the ``regular`` declaration (its literal precondition) and nothing
else; consistency of the ``Df`` case is the cited theorem's job.

The projector reuses the :class:`SectionMap`/:class:`MappedSection`
machinery, so ``C^∞``-linearity of ``𝒫`` is already definitional.
"""

from __future__ import annotations
from jacopy.core.trust import is_tangent_bundle

from jacopy.bibliography import cite
from jacopy.core.expr import Expr, Integer
from jacopy.proof.expansion import Definition
from jacopy.central.algebroid.context import (
    Algebroid,
    AnchoredVF,
    CoboundaryForm,
    LocalityOperator,
    owned_by,
)
from jacopy.central.algebroid.operators import MappedSection, SectionMap


class LocalityProjector(SectionMap):
    """``𝒫`` — a locality projector on a regular algebroid
    [MC Def 3.10]; a ``C^∞``-linear ``E → E`` map context whose
    defining rules are supplied to the engine via
    ``algebroid_engine(alg, projectors=(P,))``.

    DEFINITION VARIANTS: the
    metric-connection paper [MC Def 3.10] requires only absorption +
    kernel; the admissible-connections paper [ADM Def 3.8] (Dereli-Doğan,
    JGP 186 (2023)) additionally requires ``𝒫|_{ker ρ} = id``. The only
    ker-ρ membership the engine can certify structurally is
    ``im(𝒫L)`` itself, so the mechanizable content of the extra
    condition is IDEMPOTENCE on projected locality values,
    ``𝒫(𝒫(L(ω,u,v))) → 𝒫(L(ω,u,v))``. Pass ``admissible=True`` to
    adopt the stronger definition; the default stays [MC Def 3.10]
    (the extra rule is NOT derivable from it, so defaulting it on
    would smuggle an axiom)."""

    __slots__ = ("_algebroid", "_admissible")

    def __init__(
        self,
        alg: Algebroid,
        name: str = "P",
        *,
        admissible: bool = False,
    ) -> None:
        if not isinstance(alg, Algebroid):
            raise TypeError("LocalityProjector expects an Algebroid")
        if is_tangent_bundle(alg.bundle):
            raise ValueError(
                "the tangent algebroid has no locality operator, hence "
                "no locality projector"
            )
        if not alg.declares("regular"):
            raise ValueError(
                "a locality projector needs ker(ρ) to be a subbundle: "
                "declare 'regular' (anchor of locally constant rank, "
                "MC Def 3.9) on the algebroid first"
            )
        super().__init__(name, alg.bundle, alg.bundle)
        self._algebroid = alg
        self._admissible = bool(admissible)

    @property
    def algebroid(self) -> Algebroid:
        return self._algebroid

    def _key(self):
        # a projector is a map OF ITS ALGEBROID: another algebroid's (or a
        # plain section map's) "P" is another map (T2a-K4)
        return SectionMap._key(self) + (self._algebroid.carrier, self._admissible)

    def is_map_of(self, node) -> bool:
        """``node`` is an image under THIS projector (map identity, not its name)."""
        return isinstance(node, MappedSection) and node.map == self

    @property
    def admissible(self) -> bool:
        return self._admissible

    def rely_on_regularity(self) -> None:
        """A verdict that uses this projector uses its EXISTENCE, i.e. the
        algebroid's ``regular`` declaration (ker ρ a subbundle, MC Def 3.9):
        recorded through THE channel :func:`jacopy.core.trust.rely_on` (the
        structure's declaration; were it not declared, the caller's
        assumption — never silent). K-SAG F25-S."""
        from jacopy.core.trust import rely_on  # noqa: WPS433
        from jacopy.proof.declarations import Licence  # noqa: WPS433

        rely_on(Licence(self._algebroid, "regular"), self._algebroid, self,
                f"exists: ker(rho) of {self._algebroid.name} is a subbundle (the regular precondition)",
                claim="regular")

    def rules(self, registry=None):
        """The projector's defining engine rules (two for
        [MC Def 3.10]; plus idempotence under the admissible-paper
        definition)."""
        base = (
            LocalityProjectorAbsorptionDefinition(self, registry),
            LocalityProjectorKernelDefinition(self, registry),
        )
        if self._admissible:
            return base + (
                LocalityProjectorIdempotenceDefinition(self, registry),
            )
        return base


def locality_projector(
    alg: Algebroid, name: str = "P", *, admissible: bool = False
) -> LocalityProjector:
    """Create a locality projector context on a regular algebroid."""
    return LocalityProjector(alg, name, admissible=admissible)


class LocalityProjectorAbsorptionDefinition(Definition):
    """``𝒫(L(Df, u, v)) → L(Df, u, v)`` — the projected operator is
    locally equivalent to the original (``L̂ ∈ [L̃]``: agreement on
    coboundary forms is exactly the equivalence [MC Def 3.6])."""

    anchor = MappedSection
    source = (
        cite("DereliDogan2020", "Definition 3.10"),
        cite("DereliDogan2020", "Definition 3.6"),
    )

    def __init__(self, projector: LocalityProjector, registry=None) -> None:
        self._registry = registry  # THE typing's registry (positive site typing, K-SAG F25G)
        self._projector = projector
        alg = projector.algebroid
        self.name = (
            f"locality projector {projector.name} ({alg.name}): "
            "P(L(Df,u,v)) = L(Df,u,v)  (L̂ ∈ [L̃])"
        )

    def matches(self, expr: Expr) -> bool:
        # positive typing (K-SAG F25G, lane T): the rule fires only on a TYPED
        # site — asked after the (cheap) shape test, where the rule would fire
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr, getattr(self, "_registry", None))

    def _matches_shape(self, expr: Expr) -> bool:
        alg = self._projector.algebroid
        if not self._projector.is_map_of(expr):
            return False
        inner = expr.section
        return (
            isinstance(inner, LocalityOperator)
            and owned_by(alg, inner)  # carrier, not name
            and isinstance(inner.form, CoboundaryForm)
            and owned_by(alg, inner.form)
        )


    def rewrite(self, expr: Expr) -> Expr:
        self._projector.rely_on_regularity()
        return expr.section


class LocalityProjectorIdempotenceDefinition(Definition):
    """``𝒫(𝒫(L(ω,u,v))) → 𝒫(L(ω,u,v))`` — the mechanizable face of
    ``𝒫|_{ker ρ} = id`` (admissible-connections paper, Def 3.8):
    projected locality values are certified to lie in ``ker ρ``, and
    the stronger definition makes ``𝒫`` fix them. Registered only
    for projectors created with ``admissible=True``."""

    anchor = MappedSection
    source = cite("DereliDogan2023", "Definition 3.8, condition 2")

    def __init__(self, projector: LocalityProjector, registry=None) -> None:
        self._registry = registry  # THE typing's registry (positive site typing; K-SAG F25G3 K4X-D A-5)
        self._projector = projector
        alg = projector.algebroid
        self.name = (
            f"locality projector {projector.name} ({alg.name}): "
            "P(P(L(ω,u,v))) = P(L(ω,u,v))  (P|_ker ρ = id)"
        )

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr, self._registry)

    def _matches_shape(self, expr: Expr) -> bool:
        alg = self._projector.algebroid
        if not self._projector.is_map_of(expr):
            return False
        inner = expr.section
        return (
            self._projector.is_map_of(inner)
            and isinstance(inner.section, LocalityOperator)
            and owned_by(alg, inner.section)  # carrier, not name
        )


    def rewrite(self, expr: Expr) -> Expr:
        self._projector.rely_on_regularity()
        return expr.section


class LocalityProjectorKernelDefinition(Definition):
    """``ρ(𝒫(L(ω, u, v))) → 0`` — the projected locality values lie in
    the anchor's kernel (``im(L̂) ⊂ ker(ρ)``), for an ARBITRARY form
    slot ``ω``. (For ``ω = Df`` absorption fires first and the
    vanishing is the cited pre-Leibniz theorem instead.)"""

    anchor = AnchoredVF
    source = (
        cite("DereliDogan2020", "Definition 3.10"),
        cite("DereliDogan2023", "Definition 3.8, condition 1"),
    )

    def __init__(self, projector: LocalityProjector, registry=None) -> None:
        self._registry = registry  # THE typing's registry (positive site typing; K-SAG F25G3 K4X-D A-5)
        self._projector = projector
        alg = projector.algebroid
        self.name = (
            f"locality projector {projector.name} ({alg.name}): "
            "ρ(P(L(ω,u,v))) = 0  (im(L̂) ⊂ ker ρ)"
        )

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr, self._registry)

    def _matches_shape(self, expr: Expr) -> bool:
        alg = self._projector.algebroid
        if not (
            isinstance(expr, AnchoredVF)
            and owned_by(alg, expr)  # the algebroid's own anchor (carrier + anchor)
        ):
            return False
        sec = expr.section
        return (
            self._projector.is_map_of(sec)
            and isinstance(sec.section, LocalityOperator)
            and owned_by(alg, sec.section)
        )


    def rewrite(self, expr: Expr) -> Expr:
        self._projector.rely_on_regularity()
        return Integer(0)
