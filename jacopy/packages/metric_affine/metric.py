"""
The metric layer of the metric-affine package.

* :class:`Metric` — a pseudo-Riemannian metric context ``g`` on TM;
  ``g(X, Y)`` is a scalar :class:`MetricValue` atom. Symmetry and
  ``C^∞``-bilinearity are definitional (g is a symmetric (0,2)-tensor
  by definition); non-degeneracy is definitional too and licenses the
  generic-section agreement steps of the tactics (never a rewrite).
* :class:`NonMetricity` — the canonical definition
  ``Q(X, Y, Z) := X(g(Y,Z)) − g(∇_X Y, Z) − g(Y, ∇_X Z)``.
* Two OPT-IN declared rules (the package analogue of the algebroid
  declaration system; passed to ``metric_affine_engine``):

  - :class:`MetricCompatibilityDefinition` — ``∇ g = 0`` as the
    rewrite ``X(g(Y,Z)) → g(∇_X Y, Z) + g(Y, ∇_X Z)``;
  - :class:`TorsionFreeDefinition` — ``T(∇) = 0`` as the rewrite
    ``[X, Y] → ∇_X Y − ∇_Y X``.

* Theorems: ``Q`` is tensorial and ``(Y,Z)``-symmetric (definitional);
  ``Q = 0`` under compatibility and ``T = 0`` under torsion-freeness
  (consistency); the **generalized Koszul formula** (the Schouten
  decomposition in identity form — holds for ANY connection, purely
  definitionally); the **classical Koszul formula** under the two
  declarations; and **Levi-Civita uniqueness** (a tactic: both
  connections satisfy the same Koszul right-hand side, then
  non-degeneracy cancels the generic section).
"""

from __future__ import annotations
from jacopy.core.order import precedes
from jacopy.core.expr import slots_reduce_ex
from jacopy.core.old_call import refuses_old_call
from jacopy.central.objects.operand import unify_bundles as _unify_bundles  # KS-9 (K-SAG F25-5 B)

from typing import Any, Optional, Tuple

from jacopy.algebra.derivation import Act, Derivation
from jacopy.bibliography import cite
from jacopy.core.expr import Atom, Expr, Integer, Neg, Product, Sum
from jacopy.core.registry import PropertyRegistry
from jacopy.core.symbolic_degree import Degree
from jacopy.proof.expansion import Definition
from jacopy.central.calculus.scalars import is_scalar_function
from jacopy.central.objects.bundle import Bundle, TM
from jacopy.central.objects.connection import Connection, CovariantOp
from jacopy.algebra.lie_bracket_vf import LieBracketVF


class MetricValue(Atom):
    """``g(X, Y)`` — a metric evaluation, a scalar ``C^∞`` function
    (degree-0 atom, NOT a derivation; slot protocol on ``X, Y``)."""

    __slots__ = ("_metric_name", "_X", "_Y", "_bundle")
    linear_edges = ((0, "any"), (1, "any"))

    def __init__(self, metric_name: str, X: Expr, Y: Expr, *, bundle: Optional[Bundle] = None) -> None:
        for s in (X, Y):
            if not isinstance(s, Expr):
                raise TypeError("MetricValue requires Expr arguments")
        if bundle is not None and not isinstance(bundle, Bundle):
            raise TypeError("bundle must be a Bundle instance")
        self._metric_name = metric_name
        self._X = X
        self._Y = Y
        # the FULL metric identity is (name, bundle), as for the Metric
        # context and the inverse components (K-SAG 2.5 lane K, T2b L4-7)
        self._bundle = bundle if bundle is not None else TM

    @property
    def metric_name(self) -> str:
        return self._metric_name

    @property
    def bundle(self) -> Bundle:
        """The metric's bundle (identity)."""
        return self._bundle

    @property
    def X(self) -> Expr:
        return self._X

    @property
    def Y(self) -> Expr:
        return self._Y

    @property
    def degree(self) -> Degree:
        """A metric evaluation is a scalar function."""
        return Degree.const(0)

    @property
    def rewritable_slots(self):
        return (self._X, self._Y)

    def slot_symmetry(self, registry=None):
        """THE slot-symmetry declaration (:mod:`jacopy.core.symmetry`):
        a metric is symmetric BY DEFINITION."""
        from jacopy.core.symmetry import SlotSymmetry, SymmetryView

        slots = tuple(self.rewritable_slots)
        return SymmetryView(SlotSymmetry("symmetric", 2), slots, lambda items: self.with_slots(*items))

    def with_slots(self, X: Expr, Y: Expr) -> "MetricValue":
        from jacopy.core.fields import rebuilt_as  # noqa: WPS433 - THE class-keeping rebuild

        return rebuilt_as(self, MetricValue(self._metric_name, X, Y, bundle=self._bundle))

    def value_kind(self, registry=None):
        """THE typing (K-SAG F25): ``g(X, Y)`` of two vectors of the METRIC's
        bundle is a function (K-SAG F25-4 T5: ``g_TM(u, v)`` of E-sections is
        no value)."""
        from jacopy.central.objects.kind import FUNCTION, typed_from_operands

        return typed_from_operands(FUNCTION, ((self._X, "vector"), (self._Y, "vector")), registry,
                                   one_bundle=True, bundle=self._bundle)

    def _key(self) -> Any:
        return (self._metric_name, self._X, self._Y, self._bundle)

    def _repr_inner(self) -> str:
        return (
            f"{self._metric_name}({self._X._repr_inner()},"
            f"{self._Y._repr_inner()})"
        )

    def substitute_atom(self, dummy: Expr, target: Expr) -> Expr:
        """Slot-walking substitution (the base Atom walk sees no
        children; the metric's arguments live in slots — needed for
        index renaming under an IndexedSum)."""
        if self == dummy:
            return target
        new_X = self._X.substitute_atom(dummy, target)
        new_Y = self._Y.substitute_atom(dummy, target)
        if new_X is self._X and new_Y is self._Y:
            return self
        return MetricValue(self._metric_name, new_X, new_Y, bundle=self._bundle)


class Metric:
    """``g`` — a (pseudo-)Riemannian metric context on TM (symmetric,
    non-degenerate (0,2)-tensor BY DEFINITION).

    Carries its owning ``bundle`` (default: the tangent bundle
    ``TM``) so the round-trip through the central ATOM
    representation loses neither the bundle nor its dimension."""

    __slots__ = ("_name", "_bundle")
    __reduce_ex__ = slots_reduce_ex  # every pickle protocol (review K-65)

    def __init__(self, name: str = "g", *, bundle=None) -> None:
        from jacopy.central.objects.bundle import TM, Bundle

        if not isinstance(name, str) or not name:
            raise ValueError("Metric name must be a non-empty str")
        if bundle is not None and not isinstance(bundle, Bundle):
            raise TypeError("bundle must be a Bundle instance")
        self._name = name
        self._bundle = bundle if bundle is not None else TM

    @property
    def name(self) -> str:
        return self._name

    @property
    def bundle(self):
        return self._bundle

    def __call__(self, X: Expr, Y: Expr) -> MetricValue:
        if not isinstance(X, Expr) or not isinstance(Y, Expr):
            raise TypeError("Metric expects Expr arguments")
        return MetricValue(self._name, X, Y, bundle=self._bundle)

    def owns(self, node) -> bool:
        """THE metric identity test: ``node`` (a value ``g(X,Y)``, an
        inverse component ``g^{ab}``, a non-metricity datum …, exposing
        ``metric_name`` and the metric's bundle: ``metric_bundle`` on a node
        that records several bundles, else ``bundle``) is of THIS metric —
        name AND bundle, by the one identity-fields core
        (:func:`jacopy.core.order.same_identity`)."""
        from jacopy.core.order import same_identity

        name = getattr(node, "metric_name", None) if isinstance(node, Expr) else None
        bundle = getattr(node, "metric_bundle", None)
        bundle = getattr(node, "bundle", None) if bundle is None else bundle
        if not isinstance(name, str) or not isinstance(bundle, Bundle):
            return False
        return same_identity((self._name, self._bundle), (name, bundle))

    def __eq__(self, other: object) -> bool:
        from jacopy.core.order import same_identity  # THE identity-fields core

        return isinstance(other, Metric) and same_identity((self._name, self._bundle), (other._name, other._bundle))

    def __hash__(self) -> int:
        return hash(("tm-metric", self._name, self._bundle))

    def __repr__(self) -> str:
        return f"Metric({self._name!r}, bundle={self._bundle!r})"


def metric(name: str = "g", *, bundle=None) -> Metric:
    """Create a metric context (default bundle: ``TM``)."""
    return Metric(name, bundle=bundle)


def as_metric_context(g) -> Metric:
    """COERCE a metric object into this package's context (the
    compatibility bridge).

    Accepts either this package's :class:`Metric` context or the
    central :class:`jacopy.central.objects.metric.Metric` ATOM — the
    two carry the same defining semantics (a symmetric,
    non-degenerate (0,2)-tensor BY DEFINITION), differing only in
    their role (Expr atom for Hodge/musical vs evaluation context
    here). The bridge preserves the FULL identity — name AND bundle
    (same-named metrics on different bundles stay distinct,
    dimensions survive the round trip).
    Anything else raises."""
    if isinstance(g, Metric):
        return g
    from jacopy.central.objects.metric import (
        Metric as CentralMetric,
    )

    if isinstance(g, CentralMetric):
        return Metric(g.name, bundle=g.bundle)
    raise TypeError(
        "expected a metric (metric_affine context or the central "
        f"Metric atom), got {type(g).__name__}"
    )


# --------------------------------------------------------------------- #
# Definitional rules for g                                               #
# --------------------------------------------------------------------- #


class MetricValueSymmetryDefinition(Definition):
    """``g(Y, X) → g(X, Y)`` — canonical slot order (symmetric by
    definition; canonical-form family)."""

    name = "metric symmetry: g(Y, X) = g(X, Y) (canonical order)"
    anchor = MetricValue

    def __init__(self, registry: Optional[PropertyRegistry] = None) -> None:
        # THE typing's registry for the positive site check (K-SAG F25G)
        self._registry = registry
    source = cite("DereliDogan2020", "Section 2, definition of metric-affine geometries")

    def matches(self, expr: Expr) -> bool:
        # positive typing (K-SAG F25G, lane T): the rule fires only on a TYPED
        # site — asked after the (cheap) shape test, where the rule would fire
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr, getattr(self, "_registry", None))

    def _matches_shape(self, expr: Expr) -> bool:
        return (
            isinstance(expr, MetricValue)
            and precedes(expr.Y, expr.X)  # THE structural order (jacopy.core.order)
        )

    def rewrite(self, expr: Expr) -> Expr:
        return expr.with_slots(expr.Y, expr.X)


class MetricValueBilinearityDefinition(Definition):
    """``C^∞``-bilinearity of ``g`` (a (0,2)-tensor by definition)."""

    name = "metric bilinearity: g(fX + W, Y) = f·g(X,Y) + g(W,Y) (both slots)"
    anchor = MetricValue
    source = cite("DereliDogan2020", "Section 2, definition of metric-affine geometries")

    def __init__(self, registry: Optional[PropertyRegistry] = None) -> None:
        self._registry = registry

    def _scalar_split(self, expr: Expr, first: bool):
        from jacopy.central.calculus.scalars import scalar_split, slot_split

        # THE pull-out (a zero factor stays in the slot): the symmetric library metric's head is
        # passed alone and holds no order declaration, nothing is passed (requirements below). The
        # FIRST slot leads (THE slot pull, MERGE-F26-OC fix round 2, item 3: ``g(f_2·X, Y) =
        # f_2·g(X, Y)``, as the algebroid metric); the second keeps the pull of a moved factor
        if first:
            return slot_split(expr, self._registry, passes=())
        return scalar_split(expr, self._registry, passes=())

    def _splittable(self, slot: Expr, first: bool) -> bool:
        if isinstance(slot, (Sum, Neg)):
            return True
        return self._scalar_split(slot, first) is not None

    def _zero(self, expr: Expr) -> bool:
        # THE multilinear zero (the other slot typed; K-SAG MERGE2)
        from jacopy.proof.kernel.extensionality import multilinear_zero

        return multilinear_zero(expr.rewritable_slots, self._registry)

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr, getattr(self, "_registry", getattr(self, "_r", None)))

    def _matches_shape(self, expr: Expr) -> bool:
        return isinstance(expr, MetricValue) and (
            any(self._splittable(s, i == 0) for i, s in enumerate(expr.rewritable_slots)) or self._zero(expr)
        )

    def requirements(self, expr: Expr):
        """The slot :meth:`rewrite` splits: a sum, a negation, the zero move
        nothing; a pulled factor may move (THE order judgment; K-SAG F26-KO r5
        item 1). The metric is symmetric by definition, so the factor passes
        its head alone (lead decision a: the earlier slot trades places by
        the symmetry, which moves no factor); the head is the library metric
        named by the node, no expression of the caller and no order
        declaration on it: nothing is passed."""
        from jacopy.central.calculus.scalars import pull_requirements, slot_pull_requirements

        if not isinstance(expr, MetricValue) or self._zero(expr):
            return ()
        for i, slot in enumerate(expr.rewritable_slots):
            first = not i  # the first slot leads
            if not self._splittable(slot, first):
                continue
            if isinstance(slot, (Sum, Neg)):
                return ()
            scalar, _ = self._scalar_split(slot, first)
            if first:
                return slot_pull_requirements(slot, [scalar], passes=(), registry=self._registry)
            return pull_requirements(slot, [scalar], registry=self._registry, passes=(), module=True)
        return ()

    def rewrite(self, expr: Expr) -> Expr:
        slots = tuple(expr.rewritable_slots)
        if self._zero(expr):
            return Integer(0)
        for i, slot in enumerate(slots):
            if not self._splittable(slot, i == 0):
                continue

            def rebuild(sub: Expr) -> Expr:
                new = slots[:i] + (sub,) + slots[i + 1 :]
                return expr.with_slots(*new)

            if isinstance(slot, Sum):
                return Sum(*(rebuild(c) for c in slot.children))
            if isinstance(slot, Neg):
                return Neg(rebuild(slot.arg))
            scalar, rest = self._scalar_split(slot, i == 0)
            return Product(scalar, rebuild(rest))
        raise AssertionError("rewrite called without a splittable slot")


# --------------------------------------------------------------------- #
# Non-metricity                                                          #
# --------------------------------------------------------------------- #


class InverseMetricComponent(Atom):
    """``g^{ab} := g⁻¹(e^a, e^b)`` — a component of the inverse metric on
    the frame ``(e_a)``; a scalar function. Symmetric: the factory
    :func:`inverse_metric_component` canonicalizes the index order.
    Its DEFINING property is the contraction
    ``Σ_s g^{as}·g(e_s, e_c) = δ^a_c`` over the legs of ITS frame
    (:class:`MetricInverseContractionDefinition`), well-posed by the
    metric's definitional non-degeneracy. The components on two frames
    are two functions: the identity holds the metric (name, bundle) and
    the frame (name, bundle, index base), as their context objects (sweep
    D03b)."""

    __slots__ = ("_metric_name", "_frame_name", "_first", "_second", "_bundle", "_frame_bundle", "_index_base")

    @refuses_old_call(lambda *args, **kw: _old_named_call(
        "InverseMetricComponent(metric_name, frame_name, first, second, *, bundle=None, frame_bundle=None, "
        "index_base=None)", args[1:], kw))
    def __init__(
        self,
        metric_name: str,
        frame_name: str,
        first: str,
        second: str,
        *,
        bundle=None,
        frame_bundle=None,
        index_base=None,
    ) -> None:
        from jacopy.central.objects.bundle import TM
        from jacopy.central.objects.frame import _index_base, check_frame_indices, frame_index_str
        from jacopy.central.objects.operand import same_bundle  # noqa: WPS433  (THE typing identity)

        if not isinstance(frame_name, str) or not frame_name:
            raise TypeError("InverseMetricComponent: the frame name must be a non-empty str")
        bundle = bundle if bundle is not None else TM
        frame_bundle = frame_bundle if frame_bundle is not None else bundle
        if not same_bundle(frame_bundle, bundle):
            raise ValueError(f"InverseMetricComponent: the frame {frame_name} lives on {frame_bundle!r}, "
                             f"the metric {metric_name} on {bundle!r}")
        self._metric_name = metric_name
        self._frame_name = frame_name
        self._first = frame_index_str(first)
        self._second = frame_index_str(second)
        # The FULL metric identity is (name, bundle): same-named
        # metrics on different bundles have different inverse
        # components. The frame is (name, bundle, index base) too; its
        # bundle defaults to the metric's, and it is a frame of the
        # metric's bundle (checked above, by the node itself).
        self._bundle = bundle
        self._frame_bundle = frame_bundle
        self._index_base = _index_base(index_base)
        check_frame_indices(frame_name, frame_bundle, self._index_base, (self._first, self._second),
                            f"inverse metric component {metric_name}^{{{self._first} {self._second}}}")

    @property
    def metric_name(self) -> str:
        return self._metric_name

    @property
    def frame_name(self) -> str:
        return self._frame_name

    @property
    def frame_identity(self):
        """``(frame name, frame bundle, index base)`` — read by :meth:`Frame.owns`."""
        from jacopy.central.objects.frame import stored_index_base

        return (self._frame_name, self._frame_bundle, stored_index_base(self))

    @property
    def bundle(self):
        return self._bundle

    @property
    def upper(self) -> Tuple[str, str]:
        return (self._first, self._second)

    @property
    def degree(self) -> Degree:
        return Degree.const(0)

    def _restored(self) -> None:
        # the constructor itself judges the saved fields (the bundles agree; the positions are the frame's)
        from jacopy.central.objects.frame import stored_index_base

        InverseMetricComponent.__init__(self, self._metric_name, self._frame_name, self._first, self._second,
                                        bundle=self._bundle, frame_bundle=self._frame_bundle,
                                        index_base=stored_index_base(self))

    @property
    def index_names(self) -> Tuple[str, ...]:
        return (self._first, self._second)

    def slot_symmetry(self, registry=None):
        """THE slot-symmetry declaration (:mod:`jacopy.core.symmetry`): ``g^{ab}`` is symmetric in its two
        labels. The items are the labels as index atoms, so the simplifier's slot-order pass writes them in THE
        order judgment's order where the atom stands (a label a sum binds by its binding position; no view for
        an atom of the key encoder's own, with a nameless marker for a label)."""
        from jacopy.central.objects.frame import FrameIndex, stored_index_base
        from jacopy.core.binding import marker_level
        from jacopy.core.symmetry import SlotSymmetry, SymmetryView

        if marker_level(self._first) is not None or marker_level(self._second) is not None:
            return None
        return SymmetryView(
            SlotSymmetry("symmetric", 2), (FrameIndex(self._first), FrameIndex(self._second)),
            lambda items: InverseMetricComponent(
                self._metric_name, self._frame_name, items[0].name, items[1].name, bundle=self._bundle,
                frame_bundle=self._frame_bundle, index_base=stored_index_base(self)))

    def substitute_atom(self, dummy: Expr, target: Expr) -> Expr:
        from jacopy.central.objects.frame import stored_index_base, substituted_index_names

        if self == dummy:
            return target
        renamed = substituted_index_names(
            self.index_names, dummy, target
        )
        if renamed is None:
            return self
        return inverse_metric_component_named(
            self._metric_name, self._frame_name, *renamed, bundle=self._bundle, frame_bundle=self._frame_bundle,
            index_base=stored_index_base(self),
        )

    def _key(self) -> Any:
        from jacopy.central.objects.frame import stored_index_base

        return (
            self._metric_name,
            self._frame_name,
            self._first,
            self._second,
            self._bundle,
            self._frame_bundle,
            stored_index_base(self),
        )

    def _repr_inner(self) -> str:
        # the frame is printed when it is not the default one, as for Γ (connection_coefficient):
        # two frames' components are two functions and must not print alike
        frame = "" if self._frame_name == "e" else f"({self._frame_name})"
        return f"{self._metric_name}{frame}^{self._first}{self._second}"


#: the refusal of the call without a frame (an earlier signature; no shim: the frame cannot be guessed)
_OLD_CALL = ("{call}: an inverse-metric component is taken on a frame, which the old call (g, a, b) does not give; "
             "write inverse_metric_component(g, fr, a, b) with the frame fr you contract it with")

#: a call that binds, with something that is no Frame where the frame goes (a frame's name, say)
_NOT_A_FRAME = ("inverse_metric_component(g, fr, a, b): fr must be the Frame the component is taken on, got {fr!r}; "
                "write frame(name, bundle=…) there, or inverse_metric_component_named(metric_name, frame_name, a, b) "
                "for names")


def _old_named_call(call: str, args, kwargs):
    """The message for a by-name call with three positionals: it is the old
    call ``(name, a, b)`` (no frame) or a forgotten second index — the two are
    spelled alike, so the message names both."""
    if len(args) == 3 and "second" not in kwargs:
        return (f"{call} takes a metric name, a frame name and two indices; three were given: an index is missing, "
                "or it is the old call (name, a, b), which gave no frame — " + _OLD_CALL.format(call="").lstrip(": "))
    return None


def _old_component_call(g=None, fr=None, *args, **kwargs):
    """The message for :func:`inverse_metric_component` called the old way
    ``(g, a, b)`` (an index where the frame goes), or with a coframe; a Frame
    with a forgotten index gets Python's own error."""
    from jacopy.central.objects.frame import Coframe, Frame

    if isinstance(fr, Coframe):
        return _COFRAME
    if not isinstance(fr, Frame):
        return _OLD_CALL.format(call="inverse_metric_component(g, fr, a, b) expects a Frame fr")
    return None


#: a coframe where the frame goes
_COFRAME = ("inverse_metric_component(g, fr, a, b): fr is the frame (e_a) the component is taken on, not its "
            "coframe; write inverse_metric_component(g, cf.dual(), a, b) for the coframe cf")


@refuses_old_call(lambda *args, **kw: _old_named_call(
    "inverse_metric_component_named(metric_name, frame_name, a, b, *, bundle=None, frame_bundle=None, "
    "index_base=None)", args, kw))
def inverse_metric_component_named(
    metric_name: str, frame_name: str, first: str, second: str, *, bundle=None, frame_bundle=None, index_base=None
) -> InverseMetricComponent:
    """``g^{ab}`` on the frame ``frame_name`` in canonical (sorted) index
    order — the symmetry of the inverse metric as a canonical form."""
    from jacopy.central.objects.frame import frame_index_str

    first, second = frame_index_str(first), frame_index_str(second)
    if first > second:
        first, second = second, first
    return InverseMetricComponent(
        metric_name, frame_name, first, second, bundle=bundle, frame_bundle=frame_bundle, index_base=index_base
    )


@refuses_old_call(_old_component_call)
def inverse_metric_component(
    g: Metric, fr, first, second
) -> InverseMetricComponent:
    """``g^{ab}`` of the metric ``g`` on the frame ``fr`` (canonical index
    order); the metric and the frame travel into the component's
    identity. The frame is a frame of the metric's bundle, checked by the
    component itself with the typing's bundle test
    (:func:`~jacopy.central.objects.operand.same_bundle`, for which ``TM``
    and ``TM(dim=3)`` are one bundle, so the pair is accepted); the
    component records the bundles it was given, so components on frames of
    ``TM`` and of ``TM(dim=3)`` are two nodes."""
    from jacopy.central.objects.frame import Coframe, Frame, frame_index_str

    g = as_metric_context(g)
    if not isinstance(fr, Frame):  # the call binds: it is not the earlier call, and is not called one
        raise TypeError(_old_component_call(g, fr) if isinstance(fr, Coframe) else _NOT_A_FRAME.format(fr=fr))
    return inverse_metric_component_named(
        g.name,
        fr.name,
        frame_index_str(first),
        frame_index_str(second),
        bundle=g.bundle,
        frame_bundle=fr.bundle,
        index_base=fr.index_base,
    )


class MetricInverseContractionDefinition(Definition):
    """``Σ_s g^{as}·g(e_s, e_c)·rest → δ^a_c·rest`` — the defining
    contraction of the inverse metric (rest must be free of the bound
    index)."""

    name = "inverse metric contraction: Σ_s g^{as} g(e_s, e_c) = δ^a_c"

    def __init__(self) -> None:
        from jacopy.core.indexed_sum import IndexedSum

        self.anchor = IndexedSum

    def _split(self, expr):
        from jacopy.core.indexed_sum import IndexedSum
        from jacopy.central.calculus.indexed_rules import contains_index
        from jacopy.central.objects.frame import FrameField

        if not isinstance(expr, IndexedSum):
            return None
        from jacopy.core.binding import binder_var

        bv = binder_var(expr.dummy)
        if bv.sort != "index":
            return None  # a Symbol dummy binds no index label (jacopy.core.binding)
        dummy = bv.key
        body = expr.body
        sign = False
        if isinstance(body, Neg):
            sign = True
            body = body.arg
        factors = (
            list(body.children) if isinstance(body, Product) else [body]
        )
        inv = None
        val = None
        for k, c in enumerate(factors):
            if (
                inv is None
                and isinstance(c, InverseMetricComponent)
                and dummy in c.index_names
            ):
                inv = k
            elif (
                val is None
                and isinstance(c, MetricValue)
                and isinstance(c.X, FrameField)
                and isinstance(c.Y, FrameField)
                and dummy in (c.X.index, c.Y.index)
            ):
                val = k
        if inv is None or val is None:
            return None
        g_inv = factors[inv]
        g_val = factors[val]
        if not Metric(g_inv.metric_name, bundle=g_inv.bundle).owns(g_val):
            return None  # one metric: name AND bundle (THE metric identity test)
        from jacopy.central.calculus.indexed_rules import multiplies_between

        if not multiplies_between(factors, inv, val):
            return None  # a derivative between them acts on the second factor (gate r8 adversary S2)
        # the legs are fields of the FRAME of the component g^{as} (T2b L4-3, sweep D03b), and the summation
        # runs over exactly that frame's index set, written as that frame itself or as an explicit range
        # listing exactly its positions (THE range judgment, jacopy.core.index.same_set)
        from jacopy.central.objects.frame import frame_of
        from jacopy.core.index import IN, FrameRange, same_set

        fr = frame_of(g_inv)
        rng = expr.range_
        # a FRAME range is that frame itself (the identity discipline of T2b L4-3: a sum written over another
        # frame is not rewritten as this frame's contraction); an explicit range holds exactly its positions
        over_the_frame = rng == fr if isinstance(rng, FrameRange) else same_set(rng, fr) == IN
        if not (over_the_frame and fr.owns(g_val.X) and fr.owns(g_val.Y)):
            return None
        # identity check reaches the bundle too: g^{as} of one
        # bundle must not contract a same-named metric's values on
        # another bundle's frame.
        if not _unify_bundles([g_inv.bundle, g_val.X.bundle, g_val.Y.bundle])[0]:  # ONE bundle (KS-9)
            return None
        up = [n for n in g_inv.index_names if n != dummy]
        low = [
            leg.index
            for leg in (g_val.X, g_val.Y)
            if leg.index != dummy
        ]
        if len(up) != 1 or len(low) != 1:
            return None
        rest = [
            c for k, c in enumerate(factors) if k not in (inv, val)
        ]
        if any(contains_index(c, dummy) for c in rest):
            return None
        from jacopy.central.calculus.indexed_rules import index_in_range

        if not (index_in_range(up[0], fr) and index_in_range(low[0], fr)):
            return None  # g^{as} g_{sc} = δ^a_c is stated for indices a, c of the frame (THE membership judgment)
        return sign, rest, up[0], low[0]

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr)

    def _matches_shape(self, expr: Expr) -> bool:
        return self._split(expr) is not None

    def rewrite(self, expr: Expr) -> Expr:
        from jacopy.central.objects.frame import kronecker_delta

        sign, rest, up, low = self._split(expr)
        delta = kronecker_delta(up, low)
        out: Expr = (
            delta if not rest else Product(delta, *rest)
        )
        return Neg(out) if sign else out


class NonMetricity(Atom):
    """``Q(X, Y, Z)`` — the non-metricity of ``(∇, g)``, a scalar
    ``C^∞`` function (canonical definition
    ``Q(X,Y,Z) := X(g(Y,Z)) − g(∇_X Y, Z) − g(Y, ∇_X Z)``). Its identity
    holds both parents whole: the connection (name, ``bundle``, structure)
    and the metric (name, ``metric_bundle``; default: the connection's)."""

    __slots__ = ("_connection_name", "_bundle", "_metric_name", "_X", "_Y", "_Z", "_structure", "_metric_bundle")
    linear_edges = ((0, "any"), (1, "any"), (2, "any"))  # Q(X, Y, Z) = (∇_X g)(Y, Z) is a tensor: linear in X, Y, Z

    def __init__(
        self,
        connection_name: str,
        metric_name: str,
        X: Expr,
        Y: Expr,
        Z: Expr,
        *,
        bundle: Optional[Bundle] = None,
        structure=None,
        metric_bundle: Optional[Bundle] = None,
    ) -> None:
        from jacopy.central.objects.connection import connection_structure

        for s in (X, Y, Z):
            if not isinstance(s, Expr):
                raise TypeError("NonMetricity requires Expr arguments")
        self._connection_name = connection_name
        self._bundle = bundle if bundle is not None else TM
        # the connection's structure (an E-connection's algebroid carrier):
        # the anchor that differentiates g (K-SAG F25-5 lane R, T2b K-N6)
        self._structure = connection_structure(structure, self._bundle)
        self._metric_name = metric_name
        self._metric_bundle = metric_bundle if metric_bundle is not None else self._bundle
        self._X = X
        self._Y = Y
        self._Z = Z

    @property
    def connection_name(self) -> str:
        return self._connection_name

    @property
    def metric_name(self) -> str:
        return self._metric_name

    @property
    def metric_bundle(self) -> Bundle:
        """The metric's bundle (its identity with ``metric_name``)."""
        return self._metric_bundle

    @property
    def connection_structure(self):
        """The connection's structure (an algebroid carrier, or ``None``)."""
        return self._structure

    @property
    def bundle(self) -> Bundle:
        return self._bundle

    @property
    def arguments(self) -> Tuple[Expr, Expr, Expr]:
        return (self._X, self._Y, self._Z)

    @property
    def rewritable_slots(self):
        return (self._X, self._Y, self._Z)

    def with_slots(self, X: Expr, Y: Expr, Z: Expr) -> "NonMetricity":
        from jacopy.core.fields import rebuilt_as  # noqa: WPS433 - THE class-keeping rebuild

        return rebuilt_as(self, NonMetricity(
            self._connection_name,
            self._metric_name,
            X,
            Y,
            Z,
            bundle=self._bundle,
            structure=self._structure,
            metric_bundle=self._metric_bundle,
        ))

    def value_kind(self, registry=None):
        """THE typing (K-SAG F25): ``Q(X, Y, Z)`` of three vectors of the
        connection's bundle is a function (K-SAG F25-4 T5)."""
        from jacopy.central.objects.kind import FUNCTION, typed_from_operands

        return typed_from_operands(FUNCTION, ((self._X, "vector"), (self._Y, "vector"), (self._Z, "vector")), registry,
                                   bundle=self._bundle)

    @property
    def degree(self) -> Degree:
        """Non-metricity evaluations are scalar functions."""
        return Degree.const(0)

    def _key(self) -> Any:
        return (
            self._connection_name,
            self._bundle,
            self._structure,
            self._metric_name,
            self._metric_bundle,
            self._X,
            self._Y,
            self._Z,
        )

    def _repr_inner(self) -> str:
        return (
            f"Q({self._X._repr_inner()},{self._Y._repr_inner()},"
            f"{self._Z._repr_inner()})"
        )


def nonmetricity(
    conn: Connection, g: Metric, X: Expr, Y: Expr, Z: Expr
) -> NonMetricity:
    """``Q(X, Y, Z)`` of the pair ``(∇, g)``."""
    if not isinstance(conn, Connection):
        raise TypeError("nonmetricity expects a Connection")
    g = as_metric_context(g)
    from jacopy.central.objects.operand import same_bundle  # noqa: WPS433  (THE typing identity, lane T5)

    gb = getattr(g, "bundle", None)
    if gb is not None and not same_bundle(gb, conn.bundle):
        # Q of the PAIR (∇, g): one bundle, the metric's own (its values are
        # g(Y, Z) of that bundle; K-SAG F25-4 lane R)
        raise ValueError(f"nonmetricity: the metric {g.name} lives on {gb!r}, the connection on {conn.bundle!r}")
    return NonMetricity(
        conn.name, g.name, X, Y, Z, bundle=conn.bundle, structure=conn.structure, metric_bundle=g.bundle
    )


class NonMetricityExpansionDefinition(Definition):
    """``Q(X,Y,Z) → X(g(Y,Z)) − g(∇_X Y, Z) − g(Y, ∇_X Z)``
    (canonical definition)."""

    name = "non-metricity definition: Q(X,Y,Z) = X(g(Y,Z)) − g(∇_X Y,Z) − g(Y,∇_X Z)"
    anchor = NonMetricity
    source = cite("DereliDogan2020", "Eqs. (2.6)–(2.7)")

    def __init__(self, algebroid=None) -> None:
        # the algebroid whose anchor differentiates g on a NON-tangent bundle
        # (Q(u,v,w) = ρ(u)(g(v,w)) − …) — for the Q of ITS E-connection only
        # (structure identity, not the bundle: two algebroids on one bundle
        # have different anchors; T2b K-N6); on TM the direction acts itself
        self._alg = algebroid

    def _direction(self, expr: Expr, X: Expr):
        """What differentiates ``g(Y, Z)`` along ``X``: ``X`` itself on a
        tangent bundle, ``ρ(X)`` of THE algebroid of the bundle, else
        ``None`` (an E-section acts on nothing without its anchor: the rule
        stays inert instead of writing an ill-typed ``u(g(v,w))``)."""
        from jacopy.core.trust import is_tangent_bundle  # noqa: WPS433
        from jacopy.packages.metric_affine.e_connection import owns_connection_node  # noqa: WPS433

        B = expr.bundle
        if B is None or is_tangent_bundle(B):
            return X
        if self._alg is not None and owns_connection_node(self._alg, expr.connection_structure, B):
            return self._alg.anchor(X)
        return None

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr)

    def _matches_shape(self, expr: Expr) -> bool:
        return isinstance(expr, NonMetricity) and self._direction(expr, expr.arguments[0]) is not None

    def rewrite(self, expr: Expr) -> Expr:
        X, Y, Z = expr.arguments
        g = expr.metric_name

        def nabla(a: Expr, b: Expr) -> Expr:
            return Act(
                CovariantOp(expr.connection_name, a, bundle=expr.bundle, structure=expr.connection_structure), b
            )

        B = expr.metric_bundle  # the values of THE metric of the pair (its name and bundle)
        return Sum(
            Act(self._direction(expr, X), MetricValue(g, Y, Z, bundle=B)),
            Neg(MetricValue(g, nabla(X, Y), Z, bundle=B)),
            Neg(MetricValue(g, Y, nabla(X, Z), bundle=B)),
        )


# --------------------------------------------------------------------- #
# Opt-in declared rules (compatibility, torsion-freeness)                #
# --------------------------------------------------------------------- #


def _is_vector_direction(op: Expr) -> bool:
    """A section acting as a derivation (wedge-degree-1 protocol) —
    NOT a composite operator like ``∇_X`` or ``L_X``."""
    from jacopy.central.objects.kind import kind_of  # noqa: WPS433
    from jacopy.proof.registry_facts import current_context  # noqa: WPS433

    ctx = current_context()
    # a vector by THE typing (one source, K-SAG F25G T1 R-4)
    return isinstance(op, Derivation) and kind_of(op, ctx[0] if ctx is not None else None).kind == "vector"


class MetricCompatibilityDefinition(Definition):
    """Declared ``∇g = 0``:
    ``X(g(Y,Z)) → g(∇_X Y, Z) + g(Y, ∇_X Z)`` for the declared
    ``(∇, g)`` pair (the tangent analogue of the algebroid C1)."""

    role = "assumption"  # a declared / opt-in hypothesis, not a definition
    source = cite("DereliDogan2020", "Section 2, remark after Eq. (2.7)")

    anchor = Act

    def __init__(self, conn: Connection, g: Metric) -> None:
        if not isinstance(conn, Connection):
            raise TypeError("MetricCompatibilityDefinition expects a Connection")
        g = as_metric_context(g)
        self._conn = conn
        self._g = g
        self.name = (
            f"metric compatibility ({conn.name}, {g.name}): "
            "X(g(Y,Z)) = g(∇_X Y, Z) + g(Y, ∇_X Z)"
        )

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr)

    def _matches_shape(self, expr: Expr) -> bool:
        return (
            isinstance(expr, Act)
            and _is_vector_direction(expr.op)
            and isinstance(expr.arg, MetricValue)
            and self._g.owns(expr.arg)  # THE metric identity test (name + bundle; T2b L4-7)
        )

    def rewrite(self, expr: Expr) -> Expr:
        X = expr.op
        Y, Z = expr.arg.X, expr.arg.Y
        g = self._g
        nabla = self._conn
        return Sum(
            g(nabla(X, Y), Z),
            g(Y, nabla(X, Z)),
        )


class TorsionFreeDefinition(Definition):
    """Declared ``T(∇) = 0``:
    ``[X, Y] → ∇_X Y − ∇_Y X`` (the bracket expressed through the
    declared torsion-free connection)."""

    role = "assumption"  # a declared / opt-in hypothesis, not a definition
    source = cite("DereliDogan2020", "Section 2, remark after Eq. (2.9)")

    anchor = LieBracketVF

    def __init__(self, conn: Connection) -> None:
        if not isinstance(conn, Connection):
            raise TypeError("TorsionFreeDefinition expects a Connection")
        self._conn = conn
        self.name = (
            f"torsion-free ({conn.name}): [X, Y] = ∇_X Y − ∇_Y X"
        )

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr)

    def _matches_shape(self, expr: Expr) -> bool:
        return isinstance(expr, LieBracketVF)

    def rewrite(self, expr: Expr) -> Expr:
        nabla = self._conn
        return Sum(
            nabla(expr.X, expr.Y), Neg(nabla(expr.Y, expr.X))
        )
