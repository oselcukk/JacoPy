"""
Algebroid defect operators.

Three operators, each measuring the failure of a structural property
(so ``≡ 0`` characterizes the property):

* **Jacobiator** (Leibniz form):
  ``J^E(u,v,w) := [u,[v,w]]_E − [[u,v]_E,w]_E − [v,[u,w]_E]_E``;
  ``J^E ≡ 0`` ⟺ Leibniz-Jacobi (the carrier of the ``jacobi``
  declaration — a bracket-level Jacobi rewrite would not terminate).
* **Derivator** (defined in [DD (4.39), arXiv:2312.06584]):
  ``D^E_Φ(u,v) := Φ[u,v]_E − [Φu,v]_E − [u,Φv]_E`` for a
  ``C^∞``-linear ``Φ: E → E``; ``D^E_Φ ≡ 0`` ⟺ Φ derives the bracket.
* **Predator** ([DD footnote 5, arXiv:2312.06584] — note
  that [TW (6.9)/(A.6), arXiv:2409.11973] uses the opposite sign
  ``[ρu, ρv] − ρ[u,v]``):
  ``P^E_Φ(u,v) := Φ[u,v]_E − [Φu, Φv]_Lie`` for a ``C^∞``-linear
  ``Φ: E → TM``; ``P^E_Φ ≡ 0`` ⟺ Φ is a morphism onto the Lie
  bracket. **In particular ``P^E_ρ ≡ 0`` ⟺ the pre-Leibniz
  (anchor-morphism) property** — proved as ``prove_anchor_predator_vanishes`` in :mod:`jacopy.central.algebroid.theorems`.

``C^∞``-linear maps are modelled like the anchor: a :class:`SectionMap`
context produces opaque :class:`MappedSection` atoms ``Φ(u)`` (again
sections, so again degree-0 derivation atoms), with linearity as a
definitional rule — a bundle-morphism is ``C^∞``-linear by definition.

Every operator node has a definitional expansion into brackets; the
declared vanishings (``jacobi``) register at higher precedence.
"""

from __future__ import annotations
from jacopy.core.expr import slots_reduce_ex
from jacopy.core.trust import same_bundle as _same_bundle_id
from jacopy.core.trust import is_tangent_bundle

from typing import Any, Optional, Tuple

from jacopy.algebra.derivation import Derivation
from jacopy.algebra.lie_bracket_vf import LieBracketVF
from jacopy.bibliography import cite
from jacopy.core.expr import Expr, Integer, Neg, Product, Sum
from jacopy.core.registry import PropertyRegistry
from jacopy.core.symbolic_degree import Degree
from jacopy.proof.expansion import Definition
from jacopy.central.calculus.scalars import is_scalar_function
from jacopy.central.algebroid.context import (
    Algebroid,
    AlgebroidCarrier,
    _structure_fields,
    owned_by,
)
from jacopy.central.objects.bundle import Bundle, TangentBundle


def _map_fields(phi) -> Tuple[str, Optional["SectionMap"]]:
    """``(display name, map)`` of a map argument: a :class:`SectionMap`
    (identity: name, source, target) or a bare name ``str`` (no identity:
    never a map into TM, default reject)."""
    if isinstance(phi, SectionMap):
        return phi._name, phi
    if isinstance(phi, str) and phi:
        return phi, None
    raise TypeError(f"expected a SectionMap or a map name str; got {type(phi).__name__}")




def _mapped_slots(phi_map, sections):
    """THE typing (K-SAG F25-3) of a node built from sections through a
    ``C^∞``-linear map ``Φ`` (``Φ(u)``, the derivator ``D_Φ(u, v)``, the
    predator): ``(value, slots)`` for
    :func:`~jacopy.central.objects.kind.typed_from_operands` — its sections
    are sections of the map's SOURCE bundle (vector fields of M when the
    source is TM) and its value a section of the TARGET; a bare-name map (no
    identity) types its sections as vectors and its value as a section of an
    unnamed bundle. A function, a form, a section of another bundle is a
    mismatch (``Φ(f)``, ``Φ(α)``)."""
    from jacopy.central.objects.kind import Kind
    from jacopy.core.trust import is_tangent_bundle

    from jacopy.central.algebroid.context import AlgebroidCarrier

    if phi_map is None:
        want, value = "vector", Kind("vector")
    elif type(phi_map) is AlgebroidCarrier:
        # the ANCHOR itself (anchor_predator): ρ: E → TM — its sections are
        # sections of the carrier's bundle, its value a vector field of M (K-SAG
        # F25-T4: the carrier has no source / target attribute, so the typing
        # raised and the predator was silently untyped)
        from jacopy.central.objects.bundle import TM

        src = phi_map.bundle
        want = "tangent" if is_tangent_bundle(src) else ("section", src)
        value = Kind("vector", bundle=TM)
    else:
        src = phi_map.source
        want = "tangent" if is_tangent_bundle(src) else ("section", src)
        value = Kind("vector", bundle=phi_map.target)
    return value, tuple((x, want) for x in sections)


class MappedSection(Derivation):
    """``Φ(u)`` — the image of a section under a ``C^∞``-linear map,
    itself a section (of the map's target bundle). The exact pattern of
    :class:`~jacopy.central.algebroid.context.AnchoredVF` (the anchor
    is the special case ``Φ = ρ: E → TM``).

    ``phi`` is the :class:`SectionMap` (its identity — name, source,
    target — is the node's; ``Φ(u)`` is a vector field exactly when the
    target is TM) or a bare map name ``str`` (no identity: a section
    value, never a vector field). Tangency is read from the map, never
    passed in (K-60)."""

    __slots__ = ("_map_name", "_section", "_map")
    linear_edges = ((0, "any"),)

    #: Parametric operator: its parameters are the identity, the name only
    #: displays them (field contract, K1-16).
    display_name_is_identity = False

    def __init__(
        self,
        phi,
        section: Expr,
        *,
        name: Optional[str] = None,
    ) -> None:
        if not isinstance(section, Expr):
            raise TypeError("MappedSection requires an Expr section")
        map_name, phi_map = _map_fields(phi)
        super().__init__("MappedSection", degree=0)
        self._init_display(name, f"{map_name}({section._repr_inner()})")
        self._map_name = map_name
        self._section = section
        self._map = phi_map

    # A derivation only when Φ targets TM (Φ(u) is then a vector
    # field); otherwise Φ(u) is a section of the target bundle, not an
    # operator on functions (default reject).
    @property
    def section_value(self) -> bool:
        return not self.tangent

    @property
    def tangent(self) -> bool:
        """Φ targets TM — read from the map's target by THE tangent-bundle
        test; a bare-name map is not a map into TM."""
        return self._map is not None and self._map.targets_tangent

    @property
    def map(self) -> Optional["SectionMap"]:
        return self._map

    @property
    def map_name(self) -> str:
        return self._map_name

    @property
    def section(self) -> Expr:
        return self._section

    @property
    def wedge_degree(self) -> Degree:
        return Degree.const(1)

    def value_kind(self, registry=None):
        """THE typing (K-SAG F25-3): a section of the map's target bundle for a
        section of its source (:func:`_mapped_slots`)."""
        from jacopy.central.objects.kind import typed_from_operands

        value, slots = _mapped_slots(self._map, (self._section,))
        return typed_from_operands(value, slots, registry)

    @property
    def rewritable_slots(self):
        return (self._section,)

    #: a vector field (a derivation): nothing is written before its operand
    written_before_operand = ()

    def with_slots(self, section: Expr) -> "MappedSection":
        from jacopy.core.fields import rebuilt_as  # noqa: WPS433 - THE class-keeping rebuild

        from jacopy.core.fields import rebuilt_display_name

        return rebuilt_as(self, MappedSection(self._map or self._map_name, section, name=rebuilt_display_name(self, (section,))))

    def _key(self) -> Any:
        return (self._degree, self._map_name, self._map, self._section)


class SectionMap:
    """A named ``C^∞``-linear bundle map ``Φ: source → target``
    (context object; the derivator wants ``E → E``, the predator
    ``E → TM``). Its identity is name, source and target; it is never
    an algebroid's anchor (``anchor_predator`` builds the anchor's own
    predator), even under the anchor's name (T2a-S4)."""

    __slots__ = ("_name", "_source", "_target")
    __reduce_ex__ = slots_reduce_ex  # every pickle protocol (review K-65)

    def __init__(self, name: str, source: Bundle, target: Bundle) -> None:
        if not isinstance(name, str) or not name:
            raise ValueError("SectionMap name must be a non-empty str")
        if not isinstance(source, Bundle) or not isinstance(target, Bundle):
            raise TypeError("SectionMap source/target must be Bundles")
        self._name = name
        self._source = source
        self._target = target

    @property
    def name(self) -> str:
        return self._name

    @property
    def source(self) -> Bundle:
        return self._source

    @property
    def target(self) -> Bundle:
        return self._target

    @property
    def targets_tangent(self) -> bool:
        """THE tangent-bundle test on the target (the library
        ``TangentBundle`` class exactly, never a subclass; K-60)."""
        return is_tangent_bundle(self._target)

    def __call__(self, u: Expr) -> MappedSection:
        """``Φ(u)`` — the opaque mapped section."""
        if not isinstance(u, Expr):
            raise TypeError("SectionMap expects an Expr section")
        return MappedSection(self, u)

    def _key(self) -> Any:
        return (self._name, Bundle._key(self._source), Bundle._key(self._target))

    def _map_identity(self) -> Any:
        # the class's own key, read through the LIBRARY class that defines it
        # (a caller's subclass cannot redefine a map's identity)
        from jacopy.core.trust import is_library_class

        cls = type(self)
        if not is_library_class(cls):
            return ("object", id(self))
        return (cls,) + cls._key(self)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, SectionMap) and SectionMap._map_identity(self) == SectionMap._map_identity(other)

    def __hash__(self) -> int:
        return hash(("section-map",) + SectionMap._map_identity(self))

    def __repr__(self) -> str:
        return (
            f"SectionMap({self._name!r}: {self._source!r} → "
            f"{self._target!r})"
        )


def section_map(name: str, source: Bundle, target: Bundle) -> SectionMap:
    """Create a named ``C^∞``-linear bundle map."""
    return SectionMap(name, source, target)


class MappedSectionLinearityDefinition(Definition):
    """``C^∞``-linearity of a bundle map (definitional):
    ``Φ(fu + v) = f·Φ(u) + Φ(v)``, ``Φ(−u) = −Φ(u)``, ``Φ(0) = 0``."""

    name = "section-map linearity: Φ(fu + v) = f·Φ(u) + Φ(v)"
    anchor = MappedSection

    def __init__(self, registry: Optional[PropertyRegistry] = None) -> None:
        self._registry = registry

    def _scalar_split(self, expr: Expr):
        from jacopy.central.calculus.scalars import slot_split

        # THE slot pull-out (a zero factor stays in the slot): the map's one slot, nothing written
        # before it (it leads; MERGE-F26-OC fix round 2, items 1 and 3)
        return slot_split(expr, self._registry, passes=())

    def requirements(self, expr: Expr):
        """The pulled factor of the slot: THE slot pull's declaration (it leads; a sum, a negation and
        the zero move nothing)."""
        from jacopy.central.calculus.scalars import slot_pull_requirements

        if not isinstance(expr, MappedSection):
            return ()
        split = self._scalar_split(expr.section)
        return () if split is None else slot_pull_requirements(expr.section, [split[0]], passes=(),
                                                               registry=self._registry)

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr, getattr(self, "_registry", getattr(self, "_r", None)))

    def _matches_shape(self, expr: Expr) -> bool:
        if not isinstance(expr, MappedSection):
            return False
        sec = expr.section
        if isinstance(sec, (Sum, Neg)) or sec == Integer(0):
            return True
        return self._scalar_split(sec) is not None

    def rewrite(self, expr: Expr) -> Expr:
        sec = expr.section

        def phi(s: Expr) -> Expr:
            return expr.with_slots(s)  # the same map (identity kept)

        if sec == Integer(0):
            return Integer(0)
        if isinstance(sec, Sum):
            return Sum(*(phi(c) for c in sec.children))
        if isinstance(sec, Neg):
            return Neg(phi(sec.arg))
        scalar, rest = self._scalar_split(sec)
        return Product(scalar, phi(rest))


class Jacobiator(Derivation):
    """``J^E(u, v, w)`` — the Leibniz-Jacobi defect, itself a section
    of ``E`` (degree-0 atom acting through the anchor only).

    ``algebroid`` is the :class:`Algebroid` (or its carrier); a bare name
    ``str`` builds a node without identity."""

    # A derivation only on the tangent algebroid (J(X,Y,Z) is then a
    # vector field); otherwise a section of E acting on functions only
    # through ρ. Tangency is read from the carrier's bundle (K-60), never
    # passed in; a bare-name node is not tangent (default reject).
    __slots__ = ("_algebroid_name", "_u", "_v", "_w", "_carrier")
    linear_edges = ((0, "any"), (1, "any"), (2, "any"))

    #: Parametric operator: its parameters are the identity, the name only
    #: displays them (field contract, K1-16).
    display_name_is_identity = False

    def __init__(
        self,
        algebroid,
        u: Expr,
        v: Expr,
        w: Expr,
        *,
        name: Optional[str] = None,
    ) -> None:
        for s in (u, v, w):
            if not isinstance(s, Expr):
                raise TypeError("Jacobiator requires Expr sections")
        alg_name, carrier, _ = _structure_fields(algebroid)
        super().__init__("Jacobiator", degree=0)
        self._init_display(name, (
                f"J_{alg_name}({u._repr_inner()},"
                f"{v._repr_inner()},{w._repr_inner()})"
            ))
        self._algebroid_name = alg_name
        self._u = u
        self._v = v
        self._w = w
        self._carrier = carrier

    @property
    def tangent(self) -> bool:
        return self._carrier is not None and is_tangent_bundle(self._carrier.bundle)

    @property
    def section_value(self) -> bool:
        return not self.tangent

    @property
    def algebroid_name(self) -> str:
        return self._algebroid_name

    @property
    def carrier(self):
        return self._carrier

    @property
    def sections(self):
        return (self._u, self._v, self._w)

    @property
    def wedge_degree(self) -> Degree:
        return Degree.const(1)

    @property
    def rewritable_slots(self):
        return (self._u, self._v, self._w)

    #: nothing of the operator is written before its operand (canonical reading; Leibniz pass set)
    written_before_operand = ()

    def with_carrier(self, alg) -> "Jacobiator":
        """The same node built by ``alg`` (identity resolution)."""
        from jacopy.core.fields import rebuilt_as  # noqa: WPS433 - THE class-keeping rebuild

        return rebuilt_as(self, Jacobiator(alg, self._u, self._v, self._w, name=self.custom_name))

    def with_slots(self, u: Expr, v: Expr, w: Expr) -> "Jacobiator":
        from jacopy.core.fields import rebuilt_as  # noqa: WPS433 - THE class-keeping rebuild

        from jacopy.core.fields import rebuilt_display_name

        return rebuilt_as(self, Jacobiator(self._carrier or self._algebroid_name, u, v, w, name=rebuilt_display_name(self, (u, v, w))))

    def _key(self) -> Any:
        return (
            self._degree,
            self._algebroid_name,
            self._carrier,
            self._u,
            self._v,
            self._w,
        )


def jacobiator(alg: Algebroid, u: Expr, v: Expr, w: Expr) -> Jacobiator:
    """``J^E(u, v, w)`` for the given algebroid context."""
    if not isinstance(alg, Algebroid):
        raise TypeError("jacobiator expects an Algebroid")
    return Jacobiator(alg, u, v, w)


class JacobiatorExpansionDefinition(Definition):
    """Definitional expansion
    ``J^E(u,v,w) → [u,[v,w]] − [[u,v],w] − [v,[u,w]]``."""

    anchor = Jacobiator
    source = cite("CatalOzerDoganYetismisoglu2025", "Eq. (3.20)")

    def __init__(self, alg: Algebroid) -> None:
        if not isinstance(alg, Algebroid):
            raise TypeError(
                "JacobiatorExpansionDefinition expects an Algebroid"
            )
        self._alg = alg
        self.owner = alg
        self.name = (
            f"Jacobiator definition ({alg.name}): "
            "J(u,v,w) = [u,[v,w]] − [[u,v],w] − [v,[u,w]]"
        )

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr)

    def _matches_shape(self, expr: Expr) -> bool:
        return isinstance(expr, Jacobiator) and owned_by(self._alg, expr)  # carrier, not name


    def rewrite(self, expr: Expr) -> Expr:
        u, v, w = expr.sections
        br = self._alg.bracket
        return Sum(
            br(u, br(v, w)),
            Neg(br(br(u, v), w)),
            Neg(br(v, br(u, w))),
        )


class Derivator(Derivation):
    """``D^E_Φ(u, v)`` — the bracket-derivation defect of a
    ``C^∞``-linear ``Φ: E → E``, itself a section of E.

    ``algebroid``: the :class:`Algebroid` (or carrier) or a bare name;
    ``phi``: the :class:`SectionMap` or a bare map name."""

    # A derivation only when Φ: E → E targets TM (E = TM: D_Φ(X,Y) is
    # a vector field); otherwise a section of E. Tangency is read from the
    # SectionMap (K-60), the one source of Φ's target.
    __slots__ = ("_algebroid_name", "_map_name", "_u", "_v", "_carrier", "_map")
    linear_edges = ((0, "any"), (1, "any"))

    #: Parametric operator: its parameters are the identity, the name only
    #: displays them (field contract, K1-16).
    display_name_is_identity = False

    def __init__(
        self,
        algebroid,
        phi,
        u: Expr,
        v: Expr,
        *,
        name: Optional[str] = None,
    ) -> None:
        for s in (u, v):
            if not isinstance(s, Expr):
                raise TypeError("Derivator requires Expr sections")
        alg_name, carrier, _ = _structure_fields(algebroid)
        map_name, phi_map = _map_fields(phi)
        if carrier is not None and phi_map is not None and (
                not _same_bundle_id(phi_map.source, carrier.bundle) or not _same_bundle_id(phi_map.target, carrier.bundle)):
            # THE construction check (K-SAG F25-4 T5, F25G3 K4X-D2 K-1: only the
            # factory asked it, so D^E_Φ(p, q) with Φ: F → F was a typed section)
            raise ValueError(
                f"Derivator needs Φ: E → E on {carrier.bundle!r}; got {phi_map.source!r} → {phi_map.target!r}")
        super().__init__("Derivator", degree=0)
        self._init_display(name, (
                f"D_{map_name}({u._repr_inner()},{v._repr_inner()})"
            ))
        self._algebroid_name = alg_name
        self._map_name = map_name
        self._u = u
        self._v = v
        self._carrier = carrier
        self._map = phi_map

    @property
    def tangent(self) -> bool:
        return self._map is not None and self._map.targets_tangent

    @property
    def section_value(self) -> bool:
        return not self.tangent

    @property
    def algebroid_name(self) -> str:
        return self._algebroid_name

    @property
    def carrier(self):
        return self._carrier

    @property
    def map(self) -> Optional[SectionMap]:
        return self._map

    @property
    def map_name(self) -> str:
        return self._map_name

    @property
    def sections(self):
        return (self._u, self._v)

    @property
    def wedge_degree(self) -> Degree:
        return Degree.const(1)

    def value_kind(self, registry=None):
        """THE typing (K-SAG F25-3): ``D_Φ(u, v)`` of two sections of the map's
        source is a section of its target (:func:`_mapped_slots`)."""
        from jacopy.central.objects.kind import typed_from_operands

        value, slots = _mapped_slots(self._map, (self._u, self._v))
        return typed_from_operands(value, slots, registry)

    @property
    def rewritable_slots(self):
        return (self._u, self._v)

    #: nothing of the operator is written before its operand (canonical reading; Leibniz pass set)
    written_before_operand = ()

    def with_carrier(self, alg) -> "Derivator":
        """The same node built by ``alg`` (identity resolution; the map is kept)."""
        from jacopy.core.fields import rebuilt_as  # noqa: WPS433 - THE class-keeping rebuild

        return rebuilt_as(self, Derivator(alg, self._map or self._map_name, self._u, self._v, name=self.custom_name))

    def with_slots(self, u: Expr, v: Expr) -> "Derivator":
        from jacopy.core.fields import rebuilt_as  # noqa: WPS433 - THE class-keeping rebuild

        from jacopy.core.fields import rebuilt_display_name

        return rebuilt_as(self, Derivator(
            self._carrier or self._algebroid_name, self._map or self._map_name, u, v,
            name=rebuilt_display_name(self, (u, v))))

    def _key(self) -> Any:
        return (
            self._degree,
            self._algebroid_name,
            self._map_name,
            self._carrier,
            self._map,
            self._u,
            self._v,
        )


def derivator(
    alg: Algebroid, phi: SectionMap, u: Expr, v: Expr
) -> Derivator:
    """``D^E_Φ(u, v)`` — requires ``Φ: E → E``."""
    if not isinstance(alg, Algebroid):
        raise TypeError("derivator expects an Algebroid")
    if not isinstance(phi, SectionMap):
        raise TypeError("derivator expects a SectionMap")
    return Derivator(alg, phi, u, v)  # Φ: E → E is asked by the constructor (one check)


class DerivatorExpansionDefinition(Definition):
    """``D_Φ(u,v) → Φ[u,v]_E − [Φu, v]_E − [u, Φv]_E``."""

    anchor = Derivator
    source = (
        cite("CatalOzerDoganYetismisoglu2024", "Eq. (4.39)"),
    )

    def __init__(self, alg: Algebroid) -> None:
        self._alg = alg
        self.owner = alg
        self.name = (
            f"Derivator definition ({alg.name}): "
            "D_Φ(u,v) = Φ[u,v] − [Φu,v] − [u,Φv]"
        )

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr)

    def _matches_shape(self, expr: Expr) -> bool:
        return isinstance(expr, Derivator) and owned_by(self._alg, expr)  # carrier, not name


    def rewrite(self, expr: Expr) -> Expr:
        u, v = expr.sections
        m = expr.map or expr.map_name  # the node's own map (identity kept)
        br = self._alg.bracket

        def phi(s: Expr) -> Expr:
            return MappedSection(m, s)

        return Sum(
            phi(br(u, v)),
            Neg(br(phi(u), v)),
            Neg(br(u, phi(v))),
        )


class Predator(Derivation):
    """``P^E_Φ(u, v) := Φ[u,v]_E − [Φu, Φv]_Lie`` — the
    Lie-morphism defect of ``Φ: E → TM``. ``Φ = ρ`` gives
    the pre-Leibniz defect: ``P^E_ρ ≡ 0 ⟺ anchor-morphism``.

    Sign convention: the defect formulas of
    :mod:`jacopy.central.algebroid.defect_formulas` use the opposite sign,
    ``𝒫_ρ(u,v) = [ρu, ρv]_Lie − ρ([u,v]) = −P^E_ρ(u,v)``, which that
    module's comment gives as the convention of its source (according to
    the source's definition as the module records it). A formula read
    from the source is therefore stated with ``−P^E_ρ`` here.

    ``phi`` is a :class:`SectionMap`, a bare map name, or — built only by
    :func:`anchor_predator` — the algebroid's :class:`AlgebroidCarrier`,
    which means the anchor ITSELF. A section map is never the anchor,
    whatever its name (T2a-S4)."""

    # A derivation only when Φ targets TM (read from the map; the anchor
    # targets TM by definition): then P_Φ(u,v) is a vector field. A bare
    # Predator(...) of a bare-name map is NOT certified — default reject.
    __slots__ = ("_algebroid_name", "_map_name", "_u", "_v", "_carrier", "_map")
    linear_edges = ((0, "any"), (1, "any"))

    #: Parametric operator: its parameters are the identity, the name only
    #: displays them (field contract, K1-16).
    display_name_is_identity = False

    def __init__(
        self,
        algebroid,
        phi,
        u: Expr,
        v: Expr,
        *,
        name: Optional[str] = None,
    ) -> None:
        for s in (u, v):
            if not isinstance(s, Expr):
                raise TypeError("Predator requires Expr sections")
        alg_name, carrier, _ = _structure_fields(algebroid)
        if type(phi) is AlgebroidCarrier:
            if carrier is None or phi != carrier:
                raise ValueError("Predator: the anchor map must be the algebroid's own (its carrier)")
            map_name, phi_map = phi.anchor_name, phi
        else:
            map_name, phi_map = _map_fields(phi)
            if carrier is not None and phi_map is not None and (
                    not _same_bundle_id(phi_map.source, carrier.bundle) or not phi_map.targets_tangent):
                # THE construction check (K-SAG F25-4 T5, F25G3 K4X-D2 K-1)
                raise ValueError(
                    f"Predator needs Φ: E → TM on {carrier.bundle!r}; got {phi_map.source!r} → {phi_map.target!r}")
        super().__init__("Predator", degree=0)
        self._init_display(name, (
                f"P_{map_name}({u._repr_inner()},{v._repr_inner()})"
            ))
        self._algebroid_name = alg_name
        self._map_name = map_name
        self._u = u
        self._v = v
        self._carrier = carrier
        self._map = phi_map

    @property
    def is_anchor(self) -> bool:
        """Φ is the algebroid's anchor itself (built by :func:`anchor_predator`)."""
        return type(self._map) is AlgebroidCarrier

    @property
    def tangent(self) -> bool:
        if self.is_anchor:
            return True
        return isinstance(self._map, SectionMap) and self._map.targets_tangent

    @property
    def section_value(self) -> bool:
        return not self.tangent

    @property
    def algebroid_name(self) -> str:
        return self._algebroid_name

    @property
    def carrier(self):
        return self._carrier

    @property
    def map(self):
        return self._map

    @property
    def map_name(self) -> str:
        return self._map_name

    @property
    def sections(self):
        return (self._u, self._v)

    @property
    def wedge_degree(self) -> Degree:
        return Degree.const(1)

    def value_kind(self, registry=None):
        """THE typing (K-SAG F25-3): the predator of two sections of the
        anchor's source is a section of its target (:func:`_mapped_slots`)."""
        from jacopy.central.objects.kind import typed_from_operands

        value, slots = _mapped_slots(self._map, (self._u, self._v))
        return typed_from_operands(value, slots, registry)

    @property
    def rewritable_slots(self):
        return (self._u, self._v)

    #: nothing of the operator is written before its operand (canonical reading; Leibniz pass set)
    written_before_operand = ()

    def with_carrier(self, alg) -> "Predator":
        """The same node built by ``alg`` (identity resolution). A bare map
        NAME stays a name — never the anchor, whatever it spells (T2a-S4)."""
        from jacopy.core.fields import rebuilt_as  # noqa: WPS433 - THE class-keeping rebuild

        return rebuilt_as(self, Predator(alg, self._map or self._map_name, self._u, self._v, name=self.custom_name))

    def with_slots(self, u: Expr, v: Expr) -> "Predator":
        from jacopy.core.fields import rebuilt_as  # noqa: WPS433 - THE class-keeping rebuild

        from jacopy.core.fields import rebuilt_display_name

        return rebuilt_as(self, Predator(
            self._carrier or self._algebroid_name, self._map or self._map_name, u, v,
            name=rebuilt_display_name(self, (u, v))))

    def _key(self) -> Any:
        return (
            self._degree,
            self._algebroid_name,
            self._map_name,
            self._carrier,
            self._map,
            self._u,
            self._v,
        )


def predator(
    alg: Algebroid, phi: SectionMap, u: Expr, v: Expr
) -> Predator:
    """``P^E_Φ(u, v)`` — requires ``Φ: E → TM``."""
    if not isinstance(alg, Algebroid):
        raise TypeError("predator expects an Algebroid")
    if not isinstance(phi, SectionMap):
        raise TypeError("predator expects a SectionMap")
    return Predator(alg, phi, u, v)  # Φ: E → TM is asked by the constructor (one check)


def anchor_predator(alg: Algebroid, u: Expr, v: Expr) -> Predator:
    """``P^E_ρ(u, v)`` — the predator of the anchor itself; its
    vanishing is exactly the pre-Leibniz property."""
    if not isinstance(alg, Algebroid):
        raise TypeError("anchor_predator expects an Algebroid")
    # the anchor IS the map: recorded as the algebroid's carrier (identity),
    # never as a name a section map could share (T2a-S4)
    return Predator(alg, alg.carrier, u, v)


class PredatorExpansionDefinition(Definition):
    """``P_Φ(u,v) → Φ[u,v]_E − [Φu, Φv]_Lie``; for ``Φ = ρ`` (the
    anchor ITSELF, recorded by :func:`anchor_predator` — never decided by
    a map's name) the images are built with the algebroid's anchor, so
    the pre-Leibniz declaration can act on them."""

    anchor = Predator
    source = cite("CatalOzerDoganYetismisoglu2024", "footnote 5")

    def __init__(self, alg: Algebroid) -> None:
        self._alg = alg
        self.owner = alg
        self.name = (
            f"Predator definition ({alg.name}): "
            "P_Φ(u,v) = Φ[u,v] − [Φu, Φv]_Lie"
        )

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr)

    def _matches_shape(self, expr: Expr) -> bool:
        return isinstance(expr, Predator) and owned_by(self._alg, expr)  # carrier, not name


    def rewrite(self, expr: Expr) -> Expr:
        u, v = expr.sections
        if expr.is_anchor:
            image = self._alg.anchor  # the carrier equals the owner's (owned_by)
        else:
            m = expr.map or expr.map_name

            def image(s: Expr) -> Expr:
                # a vector field only for a section map INTO TM (read from
                # the map); a bare-name map's image is a section value
                return MappedSection(m, s)
        return Sum(
            image(self._alg.bracket(u, v)),
            Neg(LieBracketVF(image(u), image(v))),
        )
