"""
The algebroid context: anchored vector bundles, the opaque algebroid
bracket, and the coboundary map.

Source papers (bibliography keys in :mod:`jacopy.bibliography`):
MC = Dereli & Doğan,
arXiv:2006.05957 (``DereliDogan2020``) and B = Çatal-Özer, Dereli &
Doğan, arXiv:2210.00548 (``CatalOzerDereliDogan2022``). Definitions
follow them exactly.

An **anchored vector bundle** is a pair ``(E, ρ)`` with a bundle
morphism ``ρ: E → TM`` [MC Section 3, paragraph before Definition
3.2; B Definition 3.1]. Being a bundle morphism,
``ρ`` is ``C^∞(M)``-linear **by definition** — that linearity is a
definitional rule here, not a declared axiom. The anchor lets
sections of ``E`` act on functions:

    u(f) := ρ(u)(f),

and induces the **coboundary** ``D := ρ* ∘ d`` with
``(Df)(u) = ρ(u)(f)`` [MC Def 3.5] — the first-order operator of the
symmetric-part decomposition in the Bourbaki hierarchy
(``D_E := ρ*d`` [B §4]).

The bracket ``[·,·]_E`` is an **ℝ-bilinear** map on sections [B Def
4.1] with NO canonical formula — hence the opaque
:class:`AlgebroidBracket` atom. Everything beyond ℝ-bilinearity
(right-Leibniz, anchor morphism, Leibniz-Jacobi, …) belongs to the
declared hierarchy: unlike the TM case, algebroid proofs
run from *assumptions*, and this module encodes only what holds by
definition.

**The E = TM reduction.** :func:`tangent_algebroid`
returns the context with the identity anchor and the Lie bracket; its
anchor is the identity *literally* (``anchor(u) is u``), its bracket
IS :func:`~jacopy.central.tangent.lie_bracket.lie_bracket`, and its
coboundary is the usual ``df``. The algebroid engine delegates to the
tangent engine for it — the usual calculus is the instantiation, not
a parallel code path. By the library's convention an algebroid on a
tangent bundle (the class ``TangentBundle``: ``TM`` or a dimension-tagged
one) has the identity anchor and behaves as this reduction, whatever its
name (the name stays in its identity). Where the bracket is an anchor
morphism — an axiom of the levels ``pre-leibniz`` and ``pre-courant``, a
consequence of right Leibniz with Jacobi (``leibniz``, ``lie``) — this is a
theorem (an anchor-morphism bracket with the identity anchor is the Lie
bracket); where it is not (``almost-leibniz``, ``local``,
``almost-courant``, ``metric``), the library's convention. The
``algebroid()`` constructor does not build another anchor on TM (``(TM, 0,
0)`` exists mathematically): it refuses one with what to write instead —
the calculus of the bracket, ``BracketCalculus(name, anchor=…, bracket=…,
bundle=TM)``, which the library does express, or an abstract structure on
a :class:`Bundle` (not a ``TangentBundle``). The derived context of an
algebroid on TM is built: on TM the locality operator is forced to vanish
(``L(df, X, Y) = 0`` and the differentials span ``T*M``), so it is the
tangent reduction again.
"""

from __future__ import annotations
from jacopy.core.expr import slots_reduce_ex
from jacopy.core.trust import same_bundle as _same_bundle_id
from jacopy.core.trust import is_tangent_bundle
from jacopy.core.trust import _bind_structure

from typing import Any, Optional, Tuple

from jacopy.algebra.derivation import Act, Derivation
from jacopy.core.expr import Atom, Expr
from jacopy.core.fields import rebuilt_display_name
from jacopy.core.symbolic_degree import Degree
from jacopy.central.objects.bundle import Bundle, TM, TangentBundle
from jacopy.central.objects.vector_field import VectorField, vector_fields


# --------------------------------------------------------------------- #
# Structure identity of a node (K-SAG phase 2.5, root 3)                  #
# --------------------------------------------------------------------- #


class AlgebroidCarrier:
    """The tree-visible IDENTITY of an algebroid: its name, its bundle and
    its anchor. Two nodes are of one algebroid only when these three agree;
    the name alone never identifies a structure (two algebroids called
    ``"E"`` over different bundles, or with different anchors, are
    different structures).

    The declarations are NOT part of the carrier: they are hypotheses
    about the same bracket, and their bookkeeping is the ownership layer's
    (:mod:`jacopy.proof.ownership`: a structure with fewer declarations is
    a sub-structure of one with more). An algebroid's carrier is
    :attr:`Algebroid.carrier`; a node built by an algebroid records it.

    A structure DEFINED from another one (the derived context ``E^∇`` of
    :func:`jacopy.packages.metric_affine.derived.derived_algebroid`: its
    anchor is the base's and its bracket ``[u,v]_E − Σ_s L(e^s, ∇_{e_s}u, v)``)
    also records what defines it: ``base``, the base's carrier,
    ``derivation``, the connection ∇ of the base, and ``projector``, the
    locality projector 𝒫 of the projected context ``E^∇̂`` (``None``
    otherwise). The derived structures of two bases, of two connections or
    of two projectors are two structures, whatever they are called."""

    __slots__ = ("_name", "_bundle", "_anchor_name", "_base", "_derivation", "_projector")
    __reduce_ex__ = slots_reduce_ex

    def __init__(
        self,
        name: str,
        bundle: Bundle,
        anchor_name: str,
        base: Optional["AlgebroidCarrier"] = None,
        derivation=None,
        projector=None,
    ) -> None:
        if not isinstance(name, str) or not name:
            raise ValueError("AlgebroidCarrier name must be a non-empty str")
        if not isinstance(bundle, Bundle):
            raise TypeError("AlgebroidCarrier bundle must be a Bundle")
        if not isinstance(anchor_name, str) or not anchor_name:
            raise ValueError("AlgebroidCarrier anchor_name must be a non-empty str")
        if (base is None) != (derivation is None) or (base is None and projector is not None):
            raise ValueError("AlgebroidCarrier: a base, its connection (derivation) and a projector are given together")
        if base is not None:
            _check_derivation(bundle, anchor_name, base, derivation, projector)
        if not anchor_expressible(bundle, anchor_name):
            raise ValueError(_tangent_refusal(name, bundle, anchor_name))
        self._name = name
        self._bundle = bundle
        self._anchor_name = anchor_name
        self._base = base
        self._derivation = derivation
        self._projector = projector

    def __setstate__(self, state) -> None:
        # a restored carrier (pickle, copy) is BUILT: the fields an older version did not save take today's
        # defaults (no base, no connection, no projector) and the constructor's judgment is asked of the result
        # with the constructor's own code; what the constructor refuses is refused here with the same message
        # (gate r8 SA S3 / M1, K1 S-1 / K-1)
        from jacopy.core.expr import state_slots

        saved = state_slots(state)
        AlgebroidCarrier.__init__(self, saved.get("_name"), saved.get("_bundle"), saved.get("_anchor_name"),
                                  saved.get("_base"), saved.get("_derivation"), saved.get("_projector"))

    @property
    def name(self) -> str:
        return self._name

    @property
    def bundle(self) -> Bundle:
        return self._bundle

    @property
    def anchor_name(self) -> str:
        return self._anchor_name

    @property
    def base(self) -> Optional["AlgebroidCarrier"]:
        """The carrier of the structure this one is defined from (``None``
        for a structure of its own)."""
        return self._base

    @property
    def derivation(self):
        """The connection of :attr:`base` the structure is derived with
        (``None`` without a base)."""
        return self._derivation

    @property
    def projector(self):
        """The locality projector of a projected derived structure
        ``E^∇̂`` (``None`` otherwise)."""
        return self._projector

    def _derivation_fields(self) -> Tuple:
        # the connection (name, bundle: its structure is the base, checked at
        # construction) and the projector (name, definition variant; its
        # algebroid is the base, checked) — always four fields
        conn, proj = self._derivation, self._projector
        return (conn.name, conn.bundle) + ((None, None) if proj is None else (proj.name, proj.admissible))

    def _key(self) -> Any:
        # THE bundle identity (jacopy.core.trust.bundle_identity reads the same
        # library key; called as the library function, a subclass cannot change it)
        own = (self._name, Bundle._key(self._bundle), self._anchor_name)
        if self._base is None:
            return own
        name, bundle, proj, variant = AlgebroidCarrier._derivation_fields(self)
        return own + (AlgebroidCarrier._key(self._base), name, Bundle._key(bundle), proj, variant)

    def identity_fields(self) -> Tuple:
        """``(name, bundle, anchor)``, followed for a derived structure by
        the base's identity fields, the connection's (name, bundle) and the
        projector's (name, variant; ``None, None`` without one) — compared by
        THE identity-fields core (:func:`jacopy.core.order.same_identity`),
        shared with frames and connections."""
        own = (self._name, self._bundle, self._anchor_name)
        if self._base is None:
            return own
        return own + AlgebroidCarrier.identity_fields(self._base) + AlgebroidCarrier._derivation_fields(self)

    def __eq__(self, other: object) -> bool:
        from jacopy.core.order import same_identity

        # the LIBRARY fields of both sides (a subclass cannot redefine identity)
        return type(other) is AlgebroidCarrier and same_identity(
            AlgebroidCarrier.identity_fields(self), AlgebroidCarrier.identity_fields(other)
        )

    def __hash__(self) -> int:
        from jacopy.core.order import identity_fields_key

        return hash(("algebroid-carrier",) + identity_fields_key(*AlgebroidCarrier.identity_fields(self)))

    def __repr__(self) -> str:
        base = "" if self._base is None else f", base={self._base!r}, derivation={self._derivation!r}"
        proj = "" if self._projector is None else f", projector={self._projector.name!r}"
        return f"AlgebroidCarrier({self._name!r}, bundle={self._bundle!r}, anchor={self._anchor_name!r}{base}{proj})"


#: the derived structure's definition, when a carrier is given something else
_DERIVED_BY_A_CONNECTION = (
    "a derived structure is defined by a connection of its base (derivation=), and the projected one also by "
    "a locality projector of its base (projector=): write derived_algebroid(base, connection) or "
    "derived_algebroid(base, connection, projector=P) (jacopy.packages.metric_affine)"
)


def _check_derivation(bundle: Bundle, anchor_name: str, base, derivation, projector) -> None:
    """THE invariants of a derived structure (one place, every constructor
    path reaches it): it lives on its base's bundle with its base's anchor
    (``ρ_{E^∇} = ρ_E``), its connection is a connection OF the base, and its
    projector, if any, is a locality projector OF the base."""
    from jacopy.central.algebroid.locality import LocalityProjector
    from jacopy.central.objects.connection import Connection, connection_structure, same_connection_structure

    if type(base) is not AlgebroidCarrier or type(derivation) is not Connection:
        raise TypeError(f"AlgebroidCarrier base must be an AlgebroidCarrier and derivation a Connection: "
                        f"{_DERIVED_BY_A_CONNECTION}")
    from jacopy.core.order import same_identity

    if not same_identity((bundle, anchor_name), (base.bundle, base.anchor_name)):
        raise ValueError(f"a structure derived from {base!r} lives on its bundle with its anchor "
                         f"(ρ_{{E^∇}} = ρ_E): {_DERIVED_BY_A_CONNECTION}")
    if not (_same_bundle_id(derivation.bundle, base.bundle)
            and same_connection_structure(derivation.structure, connection_structure(base, base.bundle))):
        raise ValueError(f"the connection {derivation!r} is not a connection of {base!r} "
                         f"(e_connection(base, name) gives one): {_DERIVED_BY_A_CONNECTION}")
    if projector is not None and not (type(projector) is LocalityProjector and projector.algebroid.carrier == base):
        raise ValueError(f"the projector {projector!r} is not a locality projector of {base!r}: "
                         f"{_DERIVED_BY_A_CONNECTION}")


#: the name of an algebroid's anchor when none is given (``ρ``); on a tangent bundle it names the identity map
DEFAULT_ANCHOR = "ρ"


def anchor_expressible(bundle: Bundle, anchor_name: str) -> bool:
    """THE judgment "the ``algebroid()`` constructor can build this anchor
    on this bundle": every anchor on a :class:`Bundle`; on a tangent bundle
    (the class ``TangentBundle``) only the identity anchor, which the
    constructor writes by the default name :data:`DEFAULT_ANCHOR` — any
    other name (``σ``, ``N``, ``"id"`` included) would be a second anchor
    of TM (another map, or a second name of the identity), which an
    :class:`Algebroid` does not record (the calculus of such a bracket is
    expressible: :func:`_tangent_refusal` says how). The one place both the
    refusal and its message read."""
    return not is_tangent_bundle(bundle) or anchor_name == DEFAULT_ANCHOR


def _tangent_refusal(name: str, bundle: Bundle, anchor_name: str) -> str:
    """Why ``algebroid()`` does not build another anchor on a tangent
    bundle, and the two things to write instead, both of which build: the
    calculus of the bracket on TM itself, and an abstract structure on a
    ``Bundle`` (under a name other than the tangent bundle's, whose calculus
    name is reserved)."""
    other = name if name != bundle.name else f"{name}_{anchor_name}"
    return (
        f"algebroid() does not build an algebroid on the tangent bundle {bundle!r} with the anchor {anchor_name!r}: "
        f"on a TangentBundle it writes only the identity anchor, by leaving anchor_name at its default "
        f"{DEFAULT_ANCHOR!r} (another name, 'id' included, would name a second anchor of TM), and such an algebroid "
        f"behaves as the tangent algebroid (tangent_algebroid()). A bracket on TM with another anchor, such as "
        f"(TM, 0, 0), is written as a calculus: jacopy.central.calculus.BracketCalculus({other!r}, anchor=…, "
        f"bracket=…, bundle=<this tangent bundle>) with the anchor and the bracket as functions of sections (its "
        f"exterior derivative is .d; register IntrinsicDDefinition(calculus, registry) on tangent_engine(registry=…) "
        f"to expand it). As an abstract structure with declared axioms, without the identification with TM, it is "
        f"built on a Bundle (the class Bundle, not TangentBundle): "
        f"algebroid({other!r}, Bundle({other!r}), anchor_name={anchor_name!r})"
    )


def _structure_fields(algebroid) -> Tuple[str, Optional[AlgebroidCarrier], Optional["Algebroid"]]:
    """``(name, carrier, structure)`` of a node's ``algebroid`` argument:
    an :class:`Algebroid` (full identity, and the structure itself), an
    :class:`AlgebroidCarrier` (identity), or a bare name ``str`` (no
    identity: the node is resolved only inside a proof whose engine binds
    that name to one owner — :func:`owned_by`)."""
    if isinstance(algebroid, Algebroid):
        c = Algebroid.carrier.fget(algebroid)
        return c.name, c, algebroid
    if type(algebroid) is AlgebroidCarrier:
        return algebroid.name, algebroid, None
    if isinstance(algebroid, str) and algebroid:
        return algebroid, None, None
    raise TypeError(
        "an algebroid node needs its algebroid (an Algebroid, an AlgebroidCarrier, or a bare name str); "
        f"got {type(algebroid).__name__}"
    )


def structure_carrier(structure) -> Optional[AlgebroidCarrier]:
    """The carrier of a STRUCTURE object: an :class:`Algebroid`'s
    (read through the library property); ``None`` for any other object."""
    if isinstance(structure, Algebroid):
        return Algebroid.carrier.fget(structure)
    return None


def node_carrier(node) -> Optional[AlgebroidCarrier]:
    """THE identity of an algebroid node: the carrier it was built with
    (``None`` for a node built from a bare name, or for anything that is
    not an algebroid node)."""
    c = getattr(node, "_carrier", None) if isinstance(node, Expr) else None
    return c if type(c) is AlgebroidCarrier else None


def section_bundle(node, registry=None) -> Optional[Bundle]:
    """The bundle whose SECTIONS an algebroid node's section slots take
    (and whose section a section-valued node is): the bundle of the node's
    carrier; ``None`` when the node has no identity (a bare-name node) —
    the caller default-rejects. ``registry`` is accepted for the typing
    judgment's call signature; identity does not depend on it."""
    c = node_carrier(node)
    return c.bundle if c is not None else None


def owner_resolution(alg, node) -> Optional[str]:
    """How algebroid node ``node`` relates to ``alg`` — THE identity
    decision of the algebroid layer:

    * ``"identity"`` — the node carries a carrier equal to ``alg``'s (and,
      for a node that also references a whole structure — the metric
      family, J-512 — that structure IS ``alg``: the metric of a structure
      declaring less is another metric). Only this answer licenses a rule
      (:func:`owned_by`);
    * ``"name"`` — a bare-name node (built from a name only) whose name,
      and every identity field it does record (anchor, bundle, metric
      name), is ``alg``'s. It is resolved to ``alg`` by ONE rule,
      :class:`~jacopy.central.algebroid.rules.OwnerResolutionDefinition`,
      inside an engine — which binds one structure per name
      (:func:`jacopy.proof.ownership.check_owners`) — and the resolution is
      a step of the proof;
    * ``None`` — not ``alg``'s (another carrier, another name, another
      anchor, bundle or metric)."""
    if not isinstance(alg, Algebroid) or not isinstance(node, Expr):
        return None
    name = getattr(node, "_algebroid_name", None)
    mine = Algebroid.carrier.fget(alg)
    if not isinstance(name, str) or name != mine.name:
        return None
    c = node_carrier(node)
    if c is not None:
        if c != mine:
            return None
        verdict = "identity"
    else:
        # a bare-name node may still record fields that identify it
        anchor = getattr(node, "_anchor_name", None)
        if anchor is not None and anchor != mine.anchor_name:
            return None
        bundle = getattr(node, "_bundle", None)
        if bundle is not None and not _same_bundle_id(bundle, mine.bundle):
            return None
        verdict = "name"
    metric = getattr(node, "_metric_name", None)
    if metric is not None and metric != METRIC_NAME:
        return None  # an algebroid has ONE fibre metric, g
    struct = getattr(node, "_algebroid", None)
    if struct is not None:
        from jacopy.core.trust import same_structure

        # a node that references its whole structure (the metric family,
        # J-512) is that structure's only: a sub-structure's metric is
        # another metric (EMetric identity), so neither direction is owned
        if not same_structure(struct, alg):
            return None
    return verdict


def owned_by(alg, node) -> bool:
    """THE ownership test of the algebroid rules: ``node`` carries
    ``alg``'s identity (:func:`owner_resolution` is ``"identity"``). A
    bare-name node is owned only after the engine's resolution step has
    given it ``alg``'s carrier — never by its name."""
    return owner_resolution(alg, node) == "identity"


def scope_owns(scope, node) -> bool:
    """A rule SCOPE's ownership test: an :class:`Algebroid` scope is
    :func:`owned_by`; ``None`` is an unscoped rule (every algebroid node of
    its shape). Anything else is refused (``TypeError``): a bare-name
    ``str`` scope (the retired legacy signature) would own nodes by their
    NAME, and identity is never a name (F25-4 O)."""
    if scope is None:
        return True
    if isinstance(scope, Algebroid):
        return owned_by(scope, node)
    raise TypeError(
        "a rule scope is an Algebroid (its identity) or None (unscoped); a bare name owns "
        f"nothing (got {type(scope).__name__})"
    )


def resolve_bare_name(alg, node, registry=None):
    """The node ``alg`` owns by NAME (:func:`owner_resolution` ``"name"``)
    rebuilt with ``alg``'s identity (its ``with_carrier`` protocol), or
    ``None``."""
    if owner_resolution(alg, node) != "name":
        return None
    build = getattr(type(node), "with_carrier", None)
    if build is None:
        return None
    from jacopy.core.trust import is_library_class

    if not is_library_class(type(node)):
        return None  # a caller's class: its identity is not resolved by name
    resolved = build(node, alg)
    # the resolved node carries alg's identity, so THE typing now judges its
    # operands against alg's bundle: a bare name over ANOTHER structure's
    # sections ([p, q]_E with p, q in Γ(F)) is not alg's node — it is not
    # resolved (default reject; K-SAG F25G T2a S1). Positive typing: the
    # resolved node must be SHOWN typed, not merely not ill-typed.
    from jacopy.central.objects.kind import kind_of  # noqa: WPS433
    from jacopy.proof.registry_facts import current_context  # noqa: WPS433

    reg = registry
    if reg is None:
        ctx = current_context()
        reg = ctx[0] if ctx is not None else None
    if not kind_of(resolved, reg).known:
        return None
    return resolved


#: The one fibre metric of an algebroid (``Algebroid.metric`` builds ``g``).
METRIC_NAME = "g"

#: what the tangent algebroid's structure methods give instead of an opaque node of that class
_ON_THE_TANGENT_ALGEBROID = {
    "AnchoredVF": "the anchor is the identity, alg.anchor(X) is X itself",
    "AlgebroidBracket": "the bracket is the Lie bracket, alg.bracket(X, Y)",
    "CoboundaryForm": "the coboundary is d, alg.D(f) is d(f)",
    "EMetric": "there is no fibre E-metric at this layer (alg.metric refuses it)",
    "MetricSharp": "there is no fibre E-metric at this layer (alg.sharp refuses it)",
}


def _not_on_the_tangent_algebroid(node: str, carrier) -> None:
    """THE refusal of an opaque algebroid node on the tangent algebroid: its
    structure methods give name-free nodes there (the identity anchor, the Lie
    bracket, ``df``), so an opaque node of that structure would be a second,
    untyped reading of the same value. Asked by the node's constructor and by
    its restoration (pickle, copy)."""
    if carrier is not None and is_tangent_bundle(carrier.bundle):
        raise ValueError(f"{node}: on the tangent algebroid {_ON_THE_TANGENT_ALGEBROID[node]}; "
                         "no opaque node is built")


class _RestoredOnCarrier:
    """A node recorded on an algebroid carrier whose constructor refuses some
    carriers: its restoration (:meth:`jacopy.core.expr.Expr._restored`) asks
    the same judgment (:func:`_not_on_the_tangent_algebroid`), so a node an
    older version saved is refused as a fresh one would be. A subclass is
    judged as the library class it extends."""

    __slots__ = ()

    def _restored(self) -> None:
        node = next(k.__name__ for k in type(self).__mro__ if k.__name__ in _ON_THE_TANGENT_ALGEBROID)
        _not_on_the_tangent_algebroid(node, getattr(self, "_carrier", None))


class AnchoredVF(_RestoredOnCarrier, Derivation):
    """``ρ(u)`` — the anchored image of a section, a genuine vector
    field (degree-0 derivation on functions).

    Opaque, like :class:`~jacopy.algebra.lie_bracket_vf.LieBracketVF`:
    the anchor has no formula, so ``ρ(u)`` is an atom carrying the
    algebroid identity (its :class:`AlgebroidCarrier`: name, bundle and
    anchor) and the section. Its ``C^∞``-linearity
    (``ρ(fu) = f·ρ(u)``) is definitional and lives in
    :mod:`jacopy.central.algebroid.rules`.

    ``algebroid`` is the :class:`Algebroid` (or its carrier); a bare name
    ``str`` builds a node without identity (``anchor_name`` then names the
    anchor), owned by a rule only through the engine's one structure of
    that name (:func:`owner_resolution`).
    """

    # A derivation: ρ(u) is a genuine vector field on M (Leibniz on C∞(M)).
    __slots__ = ("_algebroid_name", "_section", "_anchor_name", "_carrier")

    #: Parametric operator: its parameters are the identity, the name only
    #: displays them (field contract, K1-16).
    display_name_is_identity = False

    def __init__(
        self,
        algebroid,
        section: Expr,
        *,
        anchor_name: Optional[str] = None,
        name: Optional[str] = None,
    ) -> None:
        if not isinstance(section, Expr):
            raise TypeError("AnchoredVF requires an Expr section")
        alg_name, carrier, _ = _structure_fields(algebroid)
        _not_on_the_tangent_algebroid("AnchoredVF", carrier)
        if carrier is not None:
            if anchor_name is not None and anchor_name != carrier.anchor_name:
                raise ValueError(
                    f"AnchoredVF: anchor_name {anchor_name!r} is not the algebroid's anchor {carrier.anchor_name!r}"
                )
            anchor_name = carrier.anchor_name
        elif anchor_name is None:
            anchor_name = DEFAULT_ANCHOR
        super().__init__("AnchoredVF", degree=0)
        self._init_display(name, f"{anchor_name}({section._repr_inner()})")
        self._algebroid_name = alg_name
        self._section = section
        self._anchor_name = anchor_name
        self._carrier = carrier

    @property
    def algebroid_name(self) -> str:
        return self._algebroid_name

    @property
    def anchor_name(self) -> str:
        return self._anchor_name

    @property
    def carrier(self) -> Optional[AlgebroidCarrier]:
        return self._carrier

    @property
    def section(self) -> Expr:
        return self._section

    @property
    def wedge_degree(self) -> Degree:
        """``ρ(u)`` is a 1-vector in the multivector grading."""
        return Degree.const(1)

    @property
    def rewritable_slots(self):
        return (self._section,)

    #: a vector field (a derivation): nothing is written before its operand
    written_before_operand = ()

    def with_carrier(self, alg) -> "AnchoredVF":
        """The same node built by ``alg`` (identity resolution)."""
        from jacopy.core.fields import rebuilt_as  # noqa: WPS433 - THE class-keeping rebuild

        return rebuilt_as(self, AnchoredVF(alg, self._section, name=self.custom_name))

    def with_slots(self, section: Expr) -> "AnchoredVF":
        from jacopy.core.fields import rebuilt_as  # noqa: WPS433 - THE class-keeping rebuild

        name = rebuilt_display_name(self, (section,))
        if self._carrier is not None:
            return rebuilt_as(self, AnchoredVF(self._carrier, section, name=name))
        return rebuilt_as(self, AnchoredVF(self._algebroid_name, section, anchor_name=self._anchor_name, name=name))

    def _key(self) -> Any:
        # the ANCHOR MAP is identity data (ρ(u) and σ(u) of two anchors are
        # different vector fields), and so is the carrier (bundle); only the
        # display string is not
        return (self._degree, self._algebroid_name, self._anchor_name, self._carrier, self._section)


class AlgebroidBracket(_RestoredOnCarrier, Derivation):
    """``[u, v]_E`` — the opaque algebroid bracket of two sections.

    Again a section of ``E`` (so again a degree-0 atom that the anchor
    can be applied to); ℝ-bilinear by definition [B Def 4.1], with all
    further structure declared. Note the contrast with
    :class:`LieBracketVF`: an algebroid bracket does NOT act on
    functions directly — only through the anchor.

    ``algebroid`` is the :class:`Algebroid` (or its carrier); a bare name
    ``str`` builds a node without identity (:func:`owner_resolution`).
    """

    # Not a derivation: a section of E, acting on functions only through ρ.
    section_value = True

    __slots__ = ("_algebroid_name", "_u", "_v", "_carrier")

    #: Parametric operator: its parameters are the identity, the name only
    #: displays them (field contract, K1-16).
    display_name_is_identity = False

    def __init__(
        self,
        algebroid,
        u: Expr,
        v: Expr,
        *,
        name: Optional[str] = None,
    ) -> None:
        if not isinstance(u, Expr) or not isinstance(v, Expr):
            raise TypeError("AlgebroidBracket requires Expr sections")
        alg_name, carrier, _ = _structure_fields(algebroid)
        _not_on_the_tangent_algebroid("AlgebroidBracket", carrier)
        super().__init__("AlgebroidBracket", degree=0)
        self._init_display(name, f"[{u._repr_inner()},{v._repr_inner()}]_{alg_name}")
        self._algebroid_name = alg_name
        self._u = u
        self._v = v
        self._carrier = carrier

    @property
    def algebroid_name(self) -> str:
        return self._algebroid_name

    @property
    def carrier(self) -> Optional[AlgebroidCarrier]:
        return self._carrier

    @property
    def u(self) -> Expr:
        return self._u

    @property
    def v(self) -> Expr:
        return self._v

    @property
    def wedge_degree(self) -> Degree:
        """A bracket of sections is again a section (1-vector)."""
        return Degree.const(1)

    @property
    def rewritable_slots(self):
        return (self._u, self._v)

    #: nothing of the operator is written before its operand (canonical reading; Leibniz pass set)
    written_before_operand = ()

    def with_carrier(self, alg) -> "AlgebroidBracket":
        """The same node built by ``alg`` (identity resolution)."""
        from jacopy.core.fields import rebuilt_as  # noqa: WPS433 - THE class-keeping rebuild

        return rebuilt_as(self, AlgebroidBracket(alg, self._u, self._v, name=self.custom_name))

    def with_slots(self, u: Expr, v: Expr) -> "AlgebroidBracket":
        from jacopy.core.fields import rebuilt_as  # noqa: WPS433 - THE class-keeping rebuild

        return rebuilt_as(self, AlgebroidBracket(self._carrier or self._algebroid_name, u, v, name=rebuilt_display_name(self, (u, v))))

    def _key(self) -> Any:
        return (
            self._degree,
            self._algebroid_name,
            self._carrier,
            self._u,
            self._v,
        )


class CoboundaryForm(_RestoredOnCarrier, Atom):
    """``Df`` — the coboundary of a function, an E-1-form.

    ``D := ρ* ∘ d`` with the defining evaluation
    ``⟨Df, u⟩ = ρ(u)(f)`` [MC Def 3.5]; that evaluation is the
    definitional rule :class:`CoboundaryPairingDefinition`. On the
    tangent algebroid ``D`` is the usual ``d`` and this atom is never
    built (see :meth:`Algebroid.D`).

    ``algebroid`` is the :class:`Algebroid` (or its carrier: then the
    bundle is the carrier's and ``bundle`` may be omitted); a bare name
    ``str`` needs ``bundle`` and builds a node without identity (``D``
    depends on the anchor, which a name does not fix).
    """

    __slots__ = ("_algebroid_name", "_function", "_bundle", "_carrier")
    linear_edges = ((0, "any"),)

    def __init__(
        self, algebroid, f: Expr, bundle: Optional[Bundle] = None
    ) -> None:
        if not isinstance(f, Expr):
            raise TypeError("CoboundaryForm requires an Expr function")
        alg_name, carrier, _ = _structure_fields(algebroid)
        _not_on_the_tangent_algebroid("CoboundaryForm", carrier)
        if carrier is not None:
            if bundle is not None and not _same_bundle_id(bundle, carrier.bundle):
                raise ValueError("CoboundaryForm: bundle is not the algebroid's bundle")
            bundle = carrier.bundle
        elif not isinstance(bundle, Bundle):
            raise TypeError("CoboundaryForm built from a bare name needs its bundle")
        self._algebroid_name = alg_name
        self._function = f
        self._bundle = bundle
        self._carrier = carrier

    @property
    def algebroid_name(self) -> str:
        return self._algebroid_name

    @property
    def carrier(self) -> Optional[AlgebroidCarrier]:
        return self._carrier

    @property
    def function(self) -> Expr:
        return self._function

    @property
    def bundle(self) -> Bundle:
        return self._bundle

    @property
    def degree(self) -> Degree:
        return Degree.const(1)

    @property
    def rewritable_slots(self):
        return (self._function,)

    def with_carrier(self, alg) -> "CoboundaryForm":
        """The same node built by ``alg`` (identity resolution)."""
        from jacopy.core.fields import rebuilt_as  # noqa: WPS433 - THE class-keeping rebuild

        return rebuilt_as(self, CoboundaryForm(alg, self._function))

    def with_slots(self, f: Expr) -> "CoboundaryForm":
        from jacopy.core.fields import rebuilt_as  # noqa: WPS433 - THE class-keeping rebuild

        if self._carrier is not None:
            return rebuilt_as(self, CoboundaryForm(self._carrier, f))
        return rebuilt_as(self, CoboundaryForm(self._algebroid_name, f, self._bundle))

    def _key(self) -> Any:
        return (self._algebroid_name, self._function, self._bundle, self._carrier)

    def _repr_inner(self) -> str:
        return f"D{self._function._repr_inner()}"


class LocalityOperator(Derivation):
    """``L(ω, u, v)`` — the locality operator [MC Def 3.5], itself a
    section of ``E``.

    The general node: the first slot is an arbitrary ``E``-1-form
    (a :class:`CoboundaryForm` ``Df`` in the left-Leibniz rule — build
    that case with :func:`locality_term`). ``L`` is ``C^∞``-multilinear
    in all three slots BY DEFINITION [MC Def 3.5]; the corresponding
    rules live in :class:`~jacopy.central.algebroid.rules.\
LocalityMultilinearityDefinition`. The locality *structure* (the
    ``Df``-equivalence class) and the projector live in
    :mod:`jacopy.central.algebroid.locality`.

    ``algebroid`` is the :class:`Algebroid` (or its carrier); a bare name
    ``str`` builds a node without identity (:func:`owner_resolution`).
    """

    # Not a derivation: L(ω,u,v) is a section of E (C∞-trilinear value), not an operator on functions.
    section_value = True

    __slots__ = ("_algebroid_name", "_form", "_u", "_v", "_carrier")

    #: Parametric operator: its parameters are the identity, the name only
    #: displays them (field contract, K1-16).
    display_name_is_identity = False

    def __init__(
        self,
        algebroid,
        form: Expr,
        u: Expr,
        v: Expr,
        *,
        name: Optional[str] = None,
    ) -> None:
        for s in (form, u, v):
            if not isinstance(s, Expr):
                raise TypeError("LocalityOperator requires Expr arguments")
        alg_name, carrier, _ = _structure_fields(algebroid)
        super().__init__("LocalityOperator", degree=0)
        self._init_display(name, (
                f"L({form._repr_inner()},{u._repr_inner()},"
                f"{v._repr_inner()})"
            ))
        self._algebroid_name = alg_name
        self._form = form
        self._u = u
        self._v = v
        self._carrier = carrier

    @property
    def algebroid_name(self) -> str:
        return self._algebroid_name

    @property
    def carrier(self) -> Optional[AlgebroidCarrier]:
        return self._carrier

    @property
    def form(self) -> Expr:
        return self._form

    @property
    def wedge_degree(self) -> Degree:
        return Degree.const(1)

    @property
    def rewritable_slots(self):
        return (self._form, self._u, self._v)

    #: nothing of the operator is written before its operand (canonical reading; Leibniz pass set)
    written_before_operand = ()

    def with_carrier(self, alg) -> "LocalityOperator":
        """The same node built by ``alg`` (identity resolution)."""
        from jacopy.core.fields import rebuilt_as  # noqa: WPS433 - THE class-keeping rebuild

        return rebuilt_as(self, LocalityOperator(alg, self._form, self._u, self._v, name=self.custom_name))

    def with_slots(self, form: Expr, u: Expr, v: Expr) -> "LocalityOperator":
        from jacopy.core.fields import rebuilt_as  # noqa: WPS433 - THE class-keeping rebuild

        return rebuilt_as(self, LocalityOperator(
            self._carrier or self._algebroid_name, form, u, v, name=rebuilt_display_name(self, (form, u, v))))

    def _key(self) -> Any:
        return (
            self._degree,
            self._algebroid_name,
            self._carrier,
            self._form,
            self._u,
            self._v,
        )


def locality_term(alg: "Algebroid", f: Expr, u: Expr, v: Expr) -> LocalityOperator:
    """``L(Df, u, v)`` — the locality correction of the left-Leibniz
    rule, with the coboundary of ``f`` in the form slot."""
    if not isinstance(alg, Algebroid):
        raise TypeError("locality_term expects an Algebroid")
    if is_tangent_bundle(alg.bundle):
        raise ValueError(
            "the tangent algebroid has no locality operator: the Lie "
            "bracket's left-Leibniz rule needs no correction term"
        )
    return LocalityOperator(alg, alg.D(f), u, v)


class EMetric(_RestoredOnCarrier, Atom):
    """``g(u, v)`` — evaluation of the fibre E-metric on two sections,
    a ``C^∞(M)`` function [MC Def 3.1; B §4].

    An E-metric is BY DEFINITION symmetric and non-degenerate
    [MC Def 3.1]; symmetry is the canonical-slot-order rule
    :class:`~jacopy.central.algebroid.rules.MetricSymmetryDefinition`,
    ``C^∞``-bilinearity (g is a (0,2)-tensor) is
    :class:`~jacopy.central.algebroid.rules.MetricBilinearityDefinition`,
    and non-degeneracy licenses the generic-section agreement step of
    the metric-family tactics (it is never a rewrite).

    Identity: the carrier (name, bundle, anchor), the metric name and —
    when given — the structure itself (J-512: the metrics of a rank-0
    and of a rank ≥ 1 algebroid differ). An algebroid's own metric is
    ``g`` (:meth:`Algebroid.metric`); a node with another ``metric_name``
    is not that algebroid's metric.
    """

    __slots__ = ("_algebroid_name", "_metric_name", "_u", "_v", "_algebroid", "_carrier")

    #: non-degenerate by definition [MC Def 3.1] (jacopy.proof.kernel.extensionality)
    definitionally_nondegenerate = True

    #: the structure (the algebroid whose fibre metric this is) is
    #: identity: two algebroids of one name and bundle that differ in what
    #: they declare (a rank-0 and a rank ≥ 1 one) have different metrics
    #: (field contract reference: identity, never walked nor substituted;
    #: J-512 / K-7 gate 3)
    reference_fields = ("_algebroid",)

    def __init__(
        self,
        algebroid_name,
        u: Expr,
        v: Expr,
        *,
        metric_name: str = METRIC_NAME,
        algebroid: Optional["Algebroid"] = None,
    ) -> None:
        for s in (u, v):
            if not isinstance(s, Expr):
                raise TypeError("EMetric requires Expr sections")
        alg_name, carrier, struct = _structure_fields(algebroid_name)
        if algebroid is not None:
            if not isinstance(algebroid, Algebroid):
                raise TypeError("EMetric: algebroid must be an Algebroid")
            if Algebroid.carrier.fget(algebroid).name != alg_name:
                raise ValueError("EMetric: the algebroid's name must be algebroid_name")
            if carrier is not None and carrier != Algebroid.carrier.fget(algebroid):
                raise ValueError("EMetric: algebroid is not the structure the node names")
            if struct is not None and struct is not algebroid and struct != algebroid:
                raise ValueError("EMetric: two different structures given")
            struct = algebroid
        if struct is not None:
            carrier = Algebroid.carrier.fget(struct)
        if not isinstance(metric_name, str) or not metric_name:
            raise ValueError("EMetric: metric_name must be a non-empty str")
        _not_on_the_tangent_algebroid("EMetric", carrier)
        self._algebroid_name = alg_name
        self._metric_name = metric_name
        self._u = u
        self._v = v
        self._algebroid = struct
        self._carrier = carrier

    @property
    def algebroid(self) -> Optional["Algebroid"]:
        """The algebroid this metric belongs to (``None`` for a bare node)."""
        return self._algebroid

    @property
    def carrier(self) -> Optional[AlgebroidCarrier]:
        return self._carrier

    @property
    def algebroid_name(self) -> str:
        return self._algebroid_name

    @property
    def metric_name(self) -> str:
        return self._metric_name

    @property
    def u(self) -> Expr:
        return self._u

    @property
    def v(self) -> Expr:
        return self._v

    @property
    def degree(self) -> Degree:
        """A metric evaluation is a scalar function."""
        return Degree.const(0)

    @property
    def rewritable_slots(self):
        return (self._u, self._v)

    def slot_symmetry(self, registry=None):
        """THE slot-symmetry declaration (:mod:`jacopy.core.symmetry`):
        a metric is symmetric BY DEFINITION."""
        from jacopy.core.symmetry import SlotSymmetry, SymmetryView

        slots = tuple(self.rewritable_slots)
        return SymmetryView(SlotSymmetry("symmetric", 2), slots, lambda items: self.with_slots(*items))

    def with_carrier(self, alg) -> "EMetric":
        """The same node built by ``alg`` (identity resolution)."""
        from jacopy.core.fields import rebuilt_as  # noqa: WPS433 - THE class-keeping rebuild

        return rebuilt_as(self, EMetric(alg, self._u, self._v, metric_name=self._metric_name))

    def with_slots(self, u: Expr, v: Expr) -> "EMetric":
        from jacopy.core.fields import rebuilt_as  # noqa: WPS433 - THE class-keeping rebuild

        return rebuilt_as(self, EMetric(
            self._carrier or self._algebroid_name, u, v, metric_name=self._metric_name, algebroid=self._algebroid
        ))

    def substitute_atom(self, dummy: Expr, target: Expr) -> Expr:
        """Slot-walking substitution (Kronecker
        contraction must reach ``∇_{e_s}`` inside a metric slot)."""
        if self == dummy:
            return target
        new_u = self._u.substitute_atom(dummy, target)
        new_v = self._v.substitute_atom(dummy, target)
        if new_u is self._u and new_v is self._v:
            return self
        return self.with_slots(new_u, new_v)

    def _key(self) -> Any:
        return (
            self._algebroid_name,
            self._metric_name,
            self._u,
            self._v,
            self._algebroid,
            self._carrier,
        )

    def _repr_inner(self) -> str:
        return (
            f"{self._metric_name}({self._u._repr_inner()},"
            f"{self._v._repr_inner()})"
        )


class MetricSharp(_RestoredOnCarrier, Derivation):
    """``g⁻¹(ω)`` — the inverse-metric image of an E-1-form, itself a
    section of ``E`` (the metric analogue of a musical sharp).

    Defining evaluation: ``g(g⁻¹(ω), w) = ⟨ω, w⟩``
    (:class:`~jacopy.central.algebroid.rules.MetricSharpEvaluationDefinition`);
    well-defined because the E-metric is non-degenerate by definition.
    Appears in the symmetric-part axiom ``[u,v] + [v,u] = g⁻¹D g(u,v)``
    [B Def 4.2-4.3].

    Identity as for :class:`EMetric`: the carrier, the metric name and the
    structure whose metric is inverted (``Algebroid.sharp`` records it).
    """

    # Not a derivation: g⁻¹(ω) is a section of E; it reaches functions only through ρ.
    section_value = True

    __slots__ = ("_algebroid_name", "_metric_name", "_form", "_algebroid", "_carrier")
    linear_edges = ((0, "any"),)

    #: Parametric operator: its parameters are the identity, the name only
    #: displays them (field contract, K1-16).
    display_name_is_identity = False

    #: the structure whose metric is inverted is identity (as for EMetric)
    reference_fields = ("_algebroid",)

    def __init__(
        self,
        algebroid_name,
        form: Expr,
        *,
        metric_name: str = METRIC_NAME,
        name: Optional[str] = None,
    ) -> None:
        if not isinstance(form, Expr):
            raise TypeError("MetricSharp requires an Expr form")
        alg_name, carrier, struct = _structure_fields(algebroid_name)
        if not isinstance(metric_name, str) or not metric_name:
            raise ValueError("MetricSharp: metric_name must be a non-empty str")
        _not_on_the_tangent_algebroid("MetricSharp", carrier)
        super().__init__("MetricSharp", degree=0)
        self._init_display(name, f"{metric_name}⁻¹({form._repr_inner()})")
        self._algebroid_name = alg_name
        self._metric_name = metric_name
        self._form = form
        self._algebroid = struct
        self._carrier = carrier

    @property
    def algebroid_name(self) -> str:
        return self._algebroid_name

    @property
    def algebroid(self) -> Optional["Algebroid"]:
        return self._algebroid

    @property
    def carrier(self) -> Optional[AlgebroidCarrier]:
        return self._carrier

    @property
    def metric_name(self) -> str:
        return self._metric_name

    @property
    def form(self) -> Expr:
        return self._form

    @property
    def wedge_degree(self) -> Degree:
        return Degree.const(1)

    @property
    def rewritable_slots(self):
        return (self._form,)

    #: nothing of the operator is written before its operand (canonical reading; Leibniz pass set)
    written_before_operand = ()

    def with_carrier(self, alg) -> "MetricSharp":
        """The same node built by ``alg`` (identity resolution)."""
        from jacopy.core.fields import rebuilt_as  # noqa: WPS433 - THE class-keeping rebuild

        return rebuilt_as(self, MetricSharp(alg, self._form, metric_name=self._metric_name, name=self.custom_name))

    def with_slots(self, form: Expr) -> "MetricSharp":
        from jacopy.core.fields import rebuilt_as  # noqa: WPS433 - THE class-keeping rebuild

        return rebuilt_as(self, MetricSharp(
            self._algebroid or self._carrier or self._algebroid_name,
            form,
            metric_name=self._metric_name, name=rebuilt_display_name(self, (form,))))

    def _key(self) -> Any:
        return (
            self._degree,
            self._algebroid_name,
            self._metric_name,
            self._form,
            self._algebroid,
            self._carrier,
        )


#: Atomic declarable properties (the paper hierarchy's axioms, plus
#: the bundle-level regularity assumption). ``regular`` [MC Def 3.9]
#: states that the anchor has locally constant rank — it carries NO
#: rewrite rule; it licenses structure that needs ``ker(ρ)`` to be a
#: subbundle (the locality projector).
#:
#: Three more flags carry NO rewrite rule. They license the
#: theorem-citing package rules: a
#: rule that cites a theorem proved from one of these axioms fires only
#: on a structure that declares the axiom.
#:
#: * ``bourbaki-invariance``: the R-valued metric invariance
#:   [B Definition 7.1, Eq. (7.8)].
#: * ``courant-invariance``: the LWX pairing invariance
#:   [Uchino Section 1, axiom [C5]; original definition LWX 1997].
#: * ``exact``: the sequence 0 → Z → E → TM → 0 is exact, i.e.
#:   ker ρ = im χ [B Definition 8.1, Eq. (8.5)]. It also licenses the
#:   splitting data: χ exists only on an exact structure (it is a datum of
#:   the Def 8.1 nonet) and the right splitting φ (ρφ = id) exists because
#:   (8.5) splits [B Section 8, after Definition 8.1, Eq. (8.6)]; ``ChiSec``
#:   / ``PhiSec`` of any other structure are refused, and the splitting
#:   rules are declared rules with this licence.
#: * ``positive-rank``: E has rank ≥ 1 (every fibre E_p ≠ 0). Implicit in
#:   the LWX / Uchino definitions, never written there; it licenses the
#:   kernel's generic pairing-factor cancellation (the ε-perturbation
#:   argument needs a fibre pairing ⟨v, w⟩ ≠ 0; on the rank-0 bundle
#:   every identity ⟨x, y⟩·Z = 0 holds vacuously).
DECLARATIONS = (
    "right-leibniz",
    "left-leibniz",
    "anchor-morphism",
    "jacobi",
    "antisymmetric",
    "symmetric-part",
    "metric-invariance",
    "regular",
    "bourbaki-invariance",
    "courant-invariance",
    "exact",
    "positive-rank",
)

#: Hierarchy levels bundling their axioms [B §4, MC §3]. Derivable
#: properties are deliberately ABSENT from the levels that prove them
#: (definition policy: a derived property enters by proof or explicit
#: declaration, never silently):
#:
#: * "leibniz" does NOT include "anchor-morphism" — it follows from
#:   right-Leibniz + Jacobi (the anchor-morphism theorem).
#: * "metric" / "pre-courant" / "courant" do NOT include
#:   "right-leibniz" — it follows from metric invariance + the
#:   E-metric's definitional non-degeneracy [B (4.11)].
#: * "courant" does NOT include "anchor-morphism" — it follows via
#:   [B (4.11)] + the anchor-morphism theorem.
#:
#: The metric family [B Def 4.2-4.4]: almost-Courant = almost-Leibniz
#: + E-metric + symmetric part; metric = anchored + ℝ-bilinear +
#: symmetric part + metric invariance; pre-Courant (resp. Courant) =
#: metric + pre-Leibniz (resp. Leibniz), minus the derivable axioms.
LEVELS = {
    "almost-leibniz": ("right-leibniz",),
    "local": ("right-leibniz", "left-leibniz"),
    "pre-leibniz": ("right-leibniz", "anchor-morphism"),
    "leibniz": ("right-leibniz", "jacobi"),
    # Lie algebroid: the antisymmetric Leibniz algebroid. The
    # ``antisymmetric`` axiom ([u,v] = −[v,u]) is what upgrades the
    # conditional Cartan structure to the classical one — d_E² = 0
    # beyond functions genuinely needs it.
    "lie": ("right-leibniz", "antisymmetric", "jacobi"),
    "almost-courant": ("right-leibniz", "symmetric-part"),
    "metric": ("symmetric-part", "metric-invariance"),
    "pre-courant": (
        "symmetric-part",
        "metric-invariance",
        "anchor-morphism",
    ),
    "courant": ("symmetric-part", "metric-invariance", "jacobi"),
}


def _normalize_declarations(declare) -> frozenset:
    out = set()
    for item in declare:
        if item in LEVELS:
            out.update(LEVELS[item])
        elif item in DECLARATIONS:
            out.add(item)
        else:
            raise ValueError(
                f"unknown declaration {item!r}; atomic: {DECLARATIONS}, "
                f"levels: {tuple(LEVELS)}"
            )
    return frozenset(out)


class Algebroid:
    """The algebroid context ``(E, ρ, [·,·]_E)``.

    A context object (like Bundle/Frame/Connection, not an Expr). At
    this layer it carries only the *definitional* structure: sections,
    the anchor, the ℝ-bilinear bracket, the induced action
    ``u(f) := ρ(u)(f)`` and the coboundary ``D``. The property
    hierarchy (almost-Leibniz → … → Courant) is declared per instance.

    Parameters
    ----------
    name
        The algebroid's name (displays: ``[u,v]_E``); part of its
        identity, never the whole of it.
    bundle
        The underlying vector bundle ``E`` (identity).
    anchor_name
        The anchor (``"ρ"``; identity: ``ρ(u)`` and ``σ(u)`` of two
        anchors are different vector fields).
    base, derivation, projector
        For a structure defined from another one (a derived context,
        :func:`jacopy.packages.metric_affine.derived.derived_algebroid`):
        that algebroid (or its carrier), the connection of it the structure
        is derived with, and the locality projector of a projected one
        (identity, :class:`AlgebroidCarrier`).

    Notes
    -----
    The identity a node records is :attr:`carrier` (name + bundle +
    anchor, and the base, connection and projector of a derived
    structure); the declarations are hypotheses, not identity.

    On a tangent bundle (the class ``TangentBundle``) the library writes only
    the identity anchor (the default ``anchor_name``) and the algebroid
    behaves as the tangent algebroid (bracket the Lie bracket,
    :func:`tangent_algebroid`) — a theorem where the bracket is an anchor
    morphism, the library's convention where it is not (the module
    docstring names the levels). This class does not record another anchor
    there: another ``anchor_name`` is refused (``ValueError``,
    :func:`anchor_expressible`) with the two things to write instead — the
    calculus ``BracketCalculus(name, anchor=…, bracket=…, bundle=TM)``, or
    an abstract algebroid on a :class:`Bundle`. A derived structure
    (``base``) on TM is built: it is the tangent algebroid again.
    """

    __slots__ = ("_carrier", "_declarations")
    __reduce_ex__ = slots_reduce_ex  # every pickle protocol (review K-65)

    def __init__(
        self,
        name: str,
        bundle: Bundle,
        *,
        anchor_name: str = DEFAULT_ANCHOR,
        declare=(),
        base=None,
        derivation=None,
        projector=None,
    ) -> None:
        if not isinstance(name, str) or not name:
            raise ValueError("Algebroid name must be a non-empty str")
        if not isinstance(bundle, Bundle):
            raise TypeError("Algebroid bundle must be a Bundle")
        if not isinstance(anchor_name, str) or not anchor_name:
            raise ValueError("Algebroid anchor_name must be a non-empty str")
        # THE identity, built (and validated) once: every node, ``==`` and
        # ``hash`` read this one carrier (K4X-D2 K-2)
        base_carrier = structure_carrier(base) if isinstance(base, Algebroid) else base
        self._carrier = AlgebroidCarrier(name, bundle, anchor_name, base_carrier, derivation, projector)
        self._declarations = _normalize_declarations(declare)

    # ---- identity ----------------------------------------------------- #

    @property
    def name(self) -> str:
        return self._carrier.name

    @property
    def bundle(self) -> Bundle:
        return self._carrier.bundle

    @property
    def anchor_name(self) -> str:
        return self._carrier.anchor_name

    @property
    def carrier(self) -> AlgebroidCarrier:
        """The tree-visible identity (name, bundle, anchor) every node this
        algebroid builds records (:class:`AlgebroidCarrier`, built once at
        construction)."""
        return self._carrier

    def identity_fields(self) -> Tuple:
        """The structure's IDENTITY FIELDS — its carrier's (name, bundle,
        anchor); the declarations are hypotheses, not identity. Read by the
        calculus identity (:meth:`~jacopy.central.calculus.BracketCalculus.identity_fields`)."""
        return AlgebroidCarrier.identity_fields(Algebroid.carrier.fget(self))

    def owns(self, node: Expr) -> bool:
        """THE ownership test of a node (:func:`owned_by`): the node's
        carrier is this algebroid's, or a bare-name node of this name
        (resolved to this structure inside an engine)."""
        return owned_by(self, node)

    @property
    def declarations(self) -> frozenset:
        """The declared axiom set (normalized: levels expanded)."""
        return self._declarations

    def declares(self, prop: str) -> bool:
        return prop in self._declarations

    def with_declarations(self, *declare) -> "Algebroid":
        """A copy of this context with additional declarations."""
        return Algebroid.declaring(self, *self._declarations, *declare)

    def declaring(self, *declare) -> "Algebroid":
        """The same structure (this carrier, a derived structure's base,
        connection and projector included) declaring exactly ``declare``."""
        c = Algebroid.carrier.fget(self)
        return Algebroid(c.name, c.bundle, anchor_name=c.anchor_name, declare=declare, base=c.base,
                         derivation=c.derivation, projector=c.projector)

    @property
    def is_tangent(self) -> bool:
        """The ``E = TM, ρ = id, [·,·] = Lie`` reduction (decided by the
        one tangent-bundle test, :func:`jacopy.core.trust.is_tangent_bundle`)."""
        return is_tangent_bundle(self._carrier.bundle)

    def engine_rules(self, registry=None, *, phase=None):
        """The rules THIS algebroid contributes to an engine, all
        owned by it: phase ``"identity"`` — the bare-name resolution
        (:class:`~jacopy.central.algebroid.rules.OwnerResolutionDefinition`);
        phase ``"declared"`` — the rules
        licensed by its declarations; phase ``"coboundary"`` — the
        coboundary pairing/linearity definitions; phase
        ``"expansion"`` — the Jacobiator / derivator / predator
        definitional expansions. Structure-free rules are the engine
        builder's (:func:`~jacopy.central.algebroid.algebroid_expansion.algebroid_engine`)."""
        from jacopy.central.algebroid.declarations import declaration_rules
        from jacopy.central.algebroid.operators import (
            DerivatorExpansionDefinition,
            JacobiatorExpansionDefinition,
            PredatorExpansionDefinition,
        )
        from jacopy.central.algebroid.rules import (
            CoboundaryLinearityDefinition,
            CoboundaryPairingDefinition,
        )

        from jacopy.central.algebroid.rules import OwnerResolutionDefinition

        groups = {
            # bare-name nodes of THIS structure get its identity (K-SAG 2.5)
            "identity": lambda: [OwnerResolutionDefinition(self, registry)],
            "declared": lambda: declaration_rules(self, registry),
            "coboundary": lambda: [CoboundaryPairingDefinition(self, registry), CoboundaryLinearityDefinition(self, registry)],
            "expansion": lambda: [
                JacobiatorExpansionDefinition(self),
                DerivatorExpansionDefinition(self),
                PredatorExpansionDefinition(self),
            ],
        }
        if phase is not None and phase not in groups:
            raise ValueError(f"unknown phase {phase!r}; known: {tuple(groups)}")
        out = []
        for ph in ([phase] if phase is not None else list(groups)):
            for rule in groups[ph]():
                _bind_structure(rule, self)  # the rule's owner is sealed: bound once, never replaced
                out.append(rule)
        return out

    def _identity_key(self) -> Any:
        """The structure's identity (the same data as ``==``): name,
        bundle, anchor, declarations (and a derived structure's carrier,
        whose key holds its base, connection and projector) — read by the
        node field contract when a node references this algebroid."""
        from jacopy.core.trust import structure_declarations

        c = self._carrier
        base = () if c.base is None else (c,)
        return ("algebroid", c.name, c.bundle, c.anchor_name, structure_declarations(self)) + base

    def __eq__(self, other: object) -> bool:
        # the carrier (name, bundle, anchor; THE identity-fields core) and the
        # declarations: two contexts of one carrier declaring differently are
        # different structures (ownership treats the smaller as a sub-structure)
        return (
            isinstance(other, Algebroid)
            and Algebroid.carrier.fget(self) == Algebroid.carrier.fget(other)
            and self._declarations == other._declarations
        )

    def __hash__(self) -> int:
        # the anchor is part of the structure (A-1 gate 2 round 10, J-512):
        # two algebroids differing only in their anchor are different. The
        # carrier hashes by THE library identity key, as ``==`` compares
        # (a Bundle subclass overriding _key cannot split equal algebroids)
        return hash(("algebroid", Algebroid.carrier.fget(self), self._declarations))

    def __repr__(self) -> str:
        # every identity field is shown when it is not the default: two
        # same-named algebroids with another anchor read apart in a
        # diagnostic (K-SAG F25-I, K-2)
        c = self._carrier
        anchor = "" if c.anchor_name == DEFAULT_ANCHOR else f", anchor={c.anchor_name!r}"
        base = "" if c.base is None else f", base={c.base!r}, derivation={c.derivation!r}"
        proj = "" if c.projector is None else f", projector={c.projector.name!r}"
        return f"Algebroid({c.name!r}, bundle={c.bundle!r}{anchor}{base}{proj})"

    # ---- structure ---------------------------------------------------- #

    def sections(self, names: str) -> Tuple[VectorField, ...]:
        """Sections of ``E`` (paper convention: ``u v w``)."""
        return vector_fields(names, bundle=self._carrier.bundle)

    def anchor(self, u: Expr) -> Expr:
        """``ρ(u)`` — the acting vector field of the section ``u``.

        On the tangent algebroid the anchor is the identity map, so
        ``anchor(u) is u`` — the reduction is literal, not simulated.
        """
        if not isinstance(u, Expr):
            raise TypeError("anchor expects an Expr section")
        if is_tangent_bundle(self._carrier.bundle):
            return u
        return AnchoredVF(self, u)

    def bracket(self, u: Expr, v: Expr) -> Expr:
        """``[u, v]_E`` — the Lie bracket on the tangent algebroid,
        the opaque :class:`AlgebroidBracket` otherwise."""
        if not isinstance(u, Expr) or not isinstance(v, Expr):
            raise TypeError("bracket expects Expr sections")
        if is_tangent_bundle(self._carrier.bundle):
            from jacopy.central.tangent.lie_bracket import lie_bracket

            return lie_bracket(u, v)
        return AlgebroidBracket(self, u, v)

    def act(self, u: Expr, f: Expr) -> Act:
        """``u(f) := ρ(u)(f)`` — the anchored action (the general
        form of the action in :mod:`~jacopy.central.objects.vector_field`)."""
        if not isinstance(f, Expr):
            raise TypeError("act expects an Expr function")
        return Act(self.anchor(u), f)

    def metric(self, u: Expr, v: Expr) -> EMetric:
        """``g(u, v)`` — the fibre E-metric evaluated on two sections
        (a scalar function). One canonical metric ``g`` per context;
        symmetric and non-degenerate BY DEFINITION [MC Def 3.1]."""
        if not isinstance(u, Expr) or not isinstance(v, Expr):
            raise TypeError("metric expects Expr sections")
        if is_tangent_bundle(self._carrier.bundle):
            raise ValueError(
                "the tangent algebroid carries no fibre E-metric at "
                "this layer; Riemannian structure is the metric-affine "
                "package"
            )
        return EMetric(self, u, v)

    def sharp(self, form: Expr) -> MetricSharp:
        """``g⁻¹(ω)`` — the inverse-metric image of an E-1-form, a
        section (well-defined by non-degeneracy)."""
        if not isinstance(form, Expr):
            raise TypeError("sharp expects an Expr form")
        if is_tangent_bundle(self._carrier.bundle):
            raise ValueError(
                "the tangent algebroid carries no fibre E-metric at "
                "this layer; musical maps live in the metric-affine and "
                "Poisson packages"
            )
        return MetricSharp(self, form)

    def D(self, f: Expr) -> Expr:
        """The coboundary ``Df`` (``D = ρ* ∘ d``); the usual ``df`` on
        the tangent algebroid."""
        if not isinstance(f, Expr):
            raise TypeError("D expects an Expr function")
        if is_tangent_bundle(self._carrier.bundle):
            from jacopy.central.tangent.exterior import d

            return d(f)
        return CoboundaryForm(self, f)


def algebroid(
    name: str,
    bundle: Optional[Bundle] = None,
    *,
    anchor_name: str = DEFAULT_ANCHOR,
    declare=(),
) -> Algebroid:
    """Create an algebroid context on ``bundle`` (default: a fresh
    abstract bundle named after the algebroid).

    ``declare`` opts into the property hierarchy: atomic axioms
    (:data:`DECLARATIONS`) or bundled levels (:data:`LEVELS`), e.g.
    ``declare=("leibniz",)`` for right-Leibniz + Leibniz-Jacobi.
    ``anchor_name`` names the anchor map (identity); on a tangent bundle
    the library expresses only the identity anchor (:class:`Algebroid`).
    """
    if bundle is None:
        bundle = Bundle(name)
    return Algebroid(name, bundle, anchor_name=anchor_name, declare=declare)


def tangent_algebroid() -> Algebroid:
    """``(TM, id, [·,·]_Lie)`` — the E = TM reduction.

    Carries no declarations: on TM every hierarchy property is a
    *proved theorem* of the tangent layer, not an assumption.
    """
    return Algebroid("TM", TM)
