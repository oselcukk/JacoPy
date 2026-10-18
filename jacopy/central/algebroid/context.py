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
a parallel code path.
"""

from __future__ import annotations
from jacopy.core.expr import slots_reduce_ex
from jacopy.core.trust import same_bundle as _same_bundle_id
from jacopy.core.trust import is_tangent_bundle
from jacopy.core.trust import _bind_structure

from typing import Any, Optional, Tuple

from jacopy.algebra.derivation import Act, Derivation
from jacopy.core.expr import Atom, Expr
from jacopy.core.symbolic_degree import Degree
from jacopy.central.objects.bundle import Bundle, TM, TangentBundle
from jacopy.central.objects.vector_field import VectorField, vector_fields


class AnchoredVF(Derivation):
    """``ρ(u)`` — the anchored image of a section, a genuine vector
    field (degree-0 derivation on functions).

    Opaque, like :class:`~jacopy.algebra.lie_bracket_vf.LieBracketVF`:
    the anchor has no formula, so ``ρ(u)`` is an atom carrying the
    algebroid identity and the section. Its ``C^∞``-linearity
    (``ρ(fu) = f·ρ(u)``) is definitional and lives in
    :mod:`jacopy.central.algebroid.rules`.
    """

    # A derivation: ρ(u) is a genuine vector field on M (Leibniz on C∞(M)).
    __slots__ = ("_algebroid_name", "_section", "_anchor_name")

    #: Parametric operator: its parameters are the identity, the name only
    #: displays them (field contract, K1-16).
    display_name_is_identity = False

    def __init__(
        self,
        algebroid_name: str,
        section: Expr,
        *,
        anchor_name: str = "ρ",
        name: Optional[str] = None,
    ) -> None:
        if not isinstance(section, Expr):
            raise TypeError("AnchoredVF requires an Expr section")
        super().__init__("AnchoredVF", degree=0)
        self._init_display(name, f"{anchor_name}({section._repr_inner()})")
        self._algebroid_name = algebroid_name
        self._section = section
        self._anchor_name = anchor_name

    @property
    def algebroid_name(self) -> str:
        return self._algebroid_name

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

    def with_slots(self, section: Expr) -> "AnchoredVF":
        return AnchoredVF(
            self._algebroid_name, section, anchor_name=self._anchor_name, name=self.custom_name)

    def _key(self) -> Any:
        # the ANCHOR MAP is identity data (ρ(u) and σ(u) of two anchors are
        # different vector fields); only the display string is not
        return (self._degree, self._algebroid_name, self._anchor_name, self._section)


class AlgebroidBracket(Derivation):
    """``[u, v]_E`` — the opaque algebroid bracket of two sections.

    Again a section of ``E`` (so again a degree-0 atom that the anchor
    can be applied to); ℝ-bilinear by definition [B Def 4.1], with all
    further structure declared. Note the contrast with
    :class:`LieBracketVF`: an algebroid bracket does NOT act on
    functions directly — only through the anchor.
    """

    # Not a derivation: a section of E, acting on functions only through ρ.
    section_value = True

    __slots__ = ("_algebroid_name", "_u", "_v")

    #: Parametric operator: its parameters are the identity, the name only
    #: displays them (field contract, K1-16).
    display_name_is_identity = False

    def __init__(
        self,
        algebroid_name: str,
        u: Expr,
        v: Expr,
        *,
        name: Optional[str] = None,
    ) -> None:
        if not isinstance(u, Expr) or not isinstance(v, Expr):
            raise TypeError("AlgebroidBracket requires Expr sections")
        super().__init__("AlgebroidBracket", degree=0)
        self._init_display(name, f"[{u._repr_inner()},{v._repr_inner()}]_{algebroid_name}")
        self._algebroid_name = algebroid_name
        self._u = u
        self._v = v

    @property
    def algebroid_name(self) -> str:
        return self._algebroid_name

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

    def with_slots(self, u: Expr, v: Expr) -> "AlgebroidBracket":
        return AlgebroidBracket(self._algebroid_name, u, v, name=self.custom_name)

    def _key(self) -> Any:
        return (
            self._degree,
            self._algebroid_name,
            self._u,
            self._v,
        )


class CoboundaryForm(Atom):
    """``Df`` — the coboundary of a function, an E-1-form.

    ``D := ρ* ∘ d`` with the defining evaluation
    ``⟨Df, u⟩ = ρ(u)(f)`` [MC Def 3.5]; that evaluation is the
    definitional rule :class:`CoboundaryPairingDefinition`. On the
    tangent algebroid ``D`` is the usual ``d`` and this atom is never
    built (see :meth:`Algebroid.D`).
    """

    __slots__ = ("_algebroid_name", "_function", "_bundle")

    def __init__(
        self, algebroid_name: str, f: Expr, bundle: Bundle
    ) -> None:
        if not isinstance(f, Expr):
            raise TypeError("CoboundaryForm requires an Expr function")
        self._algebroid_name = algebroid_name
        self._function = f
        self._bundle = bundle

    @property
    def algebroid_name(self) -> str:
        return self._algebroid_name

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

    def with_slots(self, f: Expr) -> "CoboundaryForm":
        return CoboundaryForm(self._algebroid_name, f, self._bundle)

    def _key(self) -> Any:
        return (self._algebroid_name, self._function, self._bundle)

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
    """

    # Not a derivation: L(ω,u,v) is a section of E (C∞-trilinear value), not an operator on functions.
    section_value = True

    __slots__ = ("_algebroid_name", "_form", "_u", "_v")

    #: Parametric operator: its parameters are the identity, the name only
    #: displays them (field contract, K1-16).
    display_name_is_identity = False

    def __init__(
        self,
        algebroid_name: str,
        form: Expr,
        u: Expr,
        v: Expr,
        *,
        name: Optional[str] = None,
    ) -> None:
        for s in (form, u, v):
            if not isinstance(s, Expr):
                raise TypeError("LocalityOperator requires Expr arguments")
        super().__init__("LocalityOperator", degree=0)
        self._init_display(name, (
                f"L({form._repr_inner()},{u._repr_inner()},"
                f"{v._repr_inner()})"
            ))
        self._algebroid_name = algebroid_name
        self._form = form
        self._u = u
        self._v = v

    @property
    def algebroid_name(self) -> str:
        return self._algebroid_name

    @property
    def form(self) -> Expr:
        return self._form

    @property
    def wedge_degree(self) -> Degree:
        return Degree.const(1)

    @property
    def rewritable_slots(self):
        return (self._form, self._u, self._v)

    def with_slots(self, form: Expr, u: Expr, v: Expr) -> "LocalityOperator":
        return LocalityOperator(self._algebroid_name, form, u, v, name=self.custom_name)

    def _key(self) -> Any:
        return (
            self._degree,
            self._algebroid_name,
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
    return LocalityOperator(alg.name, alg.D(f), u, v)


class EMetric(Atom):
    """``g(u, v)`` — evaluation of the fibre E-metric on two sections,
    a ``C^∞(M)`` function [MC Def 3.1; B §4].

    An E-metric is BY DEFINITION symmetric and non-degenerate
    [MC Def 3.1]; symmetry is the canonical-slot-order rule
    :class:`~jacopy.central.algebroid.rules.MetricSymmetryDefinition`,
    ``C^∞``-bilinearity (g is a (0,2)-tensor) is
    :class:`~jacopy.central.algebroid.rules.MetricBilinearityDefinition`,
    and non-degeneracy licenses the generic-section agreement step of
    the metric-family tactics (it is never a rewrite).
    """

    __slots__ = ("_algebroid_name", "_metric_name", "_u", "_v", "_algebroid")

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
        algebroid_name: str,
        u: Expr,
        v: Expr,
        *,
        metric_name: str = "g",
        algebroid: Optional["Algebroid"] = None,
    ) -> None:
        for s in (u, v):
            if not isinstance(s, Expr):
                raise TypeError("EMetric requires Expr sections")
        if algebroid is not None and getattr(algebroid, "name", None) != algebroid_name:
            raise ValueError("EMetric: the algebroid's name must be algebroid_name")
        self._algebroid_name = algebroid_name
        self._metric_name = metric_name
        self._u = u
        self._v = v
        self._algebroid = algebroid

    @property
    def algebroid(self) -> Optional["Algebroid"]:
        """The algebroid this metric belongs to (``None`` for a bare node)."""
        return self._algebroid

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

    def with_slots(self, u: Expr, v: Expr) -> "EMetric":
        return EMetric(
            self._algebroid_name, u, v, metric_name=self._metric_name, algebroid=self._algebroid
        )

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
        )

    def _repr_inner(self) -> str:
        return (
            f"{self._metric_name}({self._u._repr_inner()},"
            f"{self._v._repr_inner()})"
        )


class MetricSharp(Derivation):
    """``g⁻¹(ω)`` — the inverse-metric image of an E-1-form, itself a
    section of ``E`` (the metric analogue of a musical sharp).

    Defining evaluation: ``g(g⁻¹(ω), w) = ⟨ω, w⟩``
    (:class:`~jacopy.central.algebroid.rules.MetricSharpEvaluationDefinition`);
    well-defined because the E-metric is non-degenerate by definition.
    Appears in the symmetric-part axiom ``[u,v] + [v,u] = g⁻¹D g(u,v)``
    [B Def 4.2-4.3].
    """

    # Not a derivation: g⁻¹(ω) is a section of E; it reaches functions only through ρ.
    section_value = True

    __slots__ = ("_algebroid_name", "_metric_name", "_form")

    #: Parametric operator: its parameters are the identity, the name only
    #: displays them (field contract, K1-16).
    display_name_is_identity = False

    def __init__(
        self,
        algebroid_name: str,
        form: Expr,
        *,
        metric_name: str = "g",
        name: Optional[str] = None,
    ) -> None:
        if not isinstance(form, Expr):
            raise TypeError("MetricSharp requires an Expr form")
        super().__init__("MetricSharp", degree=0)
        self._init_display(name, f"{metric_name}⁻¹({form._repr_inner()})")
        self._algebroid_name = algebroid_name
        self._metric_name = metric_name
        self._form = form

    @property
    def algebroid_name(self) -> str:
        return self._algebroid_name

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

    def with_slots(self, form: Expr) -> "MetricSharp":
        return MetricSharp(
            self._algebroid_name,
            form,
            metric_name=self._metric_name, name=self.custom_name)

    def _key(self) -> Any:
        return (
            self._degree,
            self._algebroid_name,
            self._metric_name,
            self._form,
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
#:   ker ρ = im χ [B Definition 8.1, Eq. (8.5)].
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
        Identity of the algebroid (used in displays: ``[u,v]_E``).
    bundle
        The underlying vector bundle ``E``.
    anchor_name
        Display name of the anchor (``"ρ"``).
    """

    __slots__ = ("_name", "_bundle", "_anchor_name", "_declarations")
    __reduce_ex__ = slots_reduce_ex  # every pickle protocol (review K-65)

    def __init__(
        self,
        name: str,
        bundle: Bundle,
        *,
        anchor_name: str = "ρ",
        declare=(),
    ) -> None:
        if not isinstance(name, str) or not name:
            raise ValueError("Algebroid name must be a non-empty str")
        if not isinstance(bundle, Bundle):
            raise TypeError("Algebroid bundle must be a Bundle")
        self._name = name
        self._bundle = bundle
        self._anchor_name = anchor_name
        self._declarations = _normalize_declarations(declare)

    # ---- identity ----------------------------------------------------- #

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
    def declarations(self) -> frozenset:
        """The declared axiom set (normalized: levels expanded)."""
        return self._declarations

    def declares(self, prop: str) -> bool:
        return prop in self._declarations

    def with_declarations(self, *declare) -> "Algebroid":
        """A copy of this context with additional declarations."""
        return Algebroid(
            self._name,
            self._bundle,
            anchor_name=self._anchor_name,
            declare=tuple(self._declarations) + tuple(declare),
        )

    @property
    def is_tangent(self) -> bool:
        """The ``E = TM, ρ = id, [·,·] = Lie`` reduction (decided by the
        one tangent-bundle test, :func:`jacopy.core.trust.is_tangent_bundle`)."""
        return is_tangent_bundle(self._bundle)

    def engine_rules(self, registry=None, *, phase=None):
        """The rules THIS algebroid contributes to an engine, all
        owned by it: phase ``"declared"`` — the rules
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

        groups = {
            "declared": lambda: declaration_rules(self, registry),
            "coboundary": lambda: [CoboundaryPairingDefinition(self), CoboundaryLinearityDefinition(self, registry)],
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
        bundle, anchor, declarations — read by the node field contract
        when a node references this algebroid."""
        from jacopy.core.trust import structure_declarations

        return ("algebroid", self._name, self._bundle, self._anchor_name, structure_declarations(self))

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, Algebroid)
            and self._name == other._name
            and _same_bundle_id(self._bundle, other._bundle)
            and self._anchor_name == other._anchor_name
            and self._declarations == other._declarations
        )

    def __hash__(self) -> int:
        # the anchor is part of the structure (A-1 gate 2 round 10, J-512):
        # two algebroids differing only in their anchor are different
        return hash(
            ("algebroid", self._name, self._bundle, self._anchor_name, self._declarations)
        )

    def __repr__(self) -> str:
        return f"Algebroid({self._name!r}, bundle={self._bundle!r})"

    # ---- structure ---------------------------------------------------- #

    def sections(self, names: str) -> Tuple[VectorField, ...]:
        """Sections of ``E`` (paper convention: ``u v w``)."""
        return vector_fields(names, bundle=self._bundle)

    def anchor(self, u: Expr) -> Expr:
        """``ρ(u)`` — the acting vector field of the section ``u``.

        On the tangent algebroid the anchor is the identity map, so
        ``anchor(u) is u`` — the reduction is literal, not simulated.
        """
        if not isinstance(u, Expr):
            raise TypeError("anchor expects an Expr section")
        if is_tangent_bundle(self._bundle):
            return u
        return AnchoredVF(self._name, u, anchor_name=self._anchor_name)

    def bracket(self, u: Expr, v: Expr) -> Expr:
        """``[u, v]_E`` — the Lie bracket on the tangent algebroid,
        the opaque :class:`AlgebroidBracket` otherwise."""
        if not isinstance(u, Expr) or not isinstance(v, Expr):
            raise TypeError("bracket expects Expr sections")
        if is_tangent_bundle(self._bundle):
            from jacopy.central.tangent.lie_bracket import lie_bracket

            return lie_bracket(u, v)
        return AlgebroidBracket(self._name, u, v)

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
        if is_tangent_bundle(self._bundle):
            raise ValueError(
                "the tangent algebroid carries no fibre E-metric at "
                "this layer; Riemannian structure is the metric-affine "
                "package"
            )
        return EMetric(self._name, u, v, algebroid=self)

    def sharp(self, form: Expr) -> MetricSharp:
        """``g⁻¹(ω)`` — the inverse-metric image of an E-1-form, a
        section (well-defined by non-degeneracy)."""
        if not isinstance(form, Expr):
            raise TypeError("sharp expects an Expr form")
        if is_tangent_bundle(self._bundle):
            raise ValueError(
                "the tangent algebroid carries no fibre E-metric at "
                "this layer; musical maps live in the metric-affine and "
                "Poisson packages"
            )
        return MetricSharp(self._name, form)

    def D(self, f: Expr) -> Expr:
        """The coboundary ``Df`` (``D = ρ* ∘ d``); the usual ``df`` on
        the tangent algebroid."""
        if not isinstance(f, Expr):
            raise TypeError("D expects an Expr function")
        if is_tangent_bundle(self._bundle):
            from jacopy.central.tangent.exterior import d

            return d(f)
        return CoboundaryForm(self._name, f, self._bundle)


def algebroid(
    name: str,
    bundle: Optional[Bundle] = None,
    *,
    anchor_name: str = "ρ",
    declare=(),
) -> Algebroid:
    """Create an algebroid context on ``bundle`` (default: a fresh
    abstract bundle named after the algebroid).

    ``declare`` opts into the property hierarchy: atomic axioms
    (:data:`DECLARATIONS`) or bundled levels (:data:`LEVELS`), e.g.
    ``declare=("leibniz",)`` for right-Leibniz + Leibniz-Jacobi.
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
