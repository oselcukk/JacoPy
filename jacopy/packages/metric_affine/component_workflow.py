"""
The GIVEN-INPUT evaluation workflow: the user supplies concrete
COMPONENT DATA — connection coefficients ``Γ^a_{bc}``, metric
components ``g_{ab}``, anholonomy coefficients ``γ^c_{ab}``, Poisson
bivector components ``θ^{ab}`` — and the engine EVALUATES the
package's symbolic component expressions against them.

Usage sketch::

    fr = frame()
    data = ComponentInput(fr, dim=2, connection=conn, metric=g)
    data.set_gamma(1, 1, 2, f)        # Γ^1_{12} = f
    data.set_metric(1, 1, Integer(1))   # g_11 = 1
    data.set_metric(2, 2, h)            # g_22 = h
    value = data.evaluate(some_component_expr, registry=reg)

Rules of the game:

* every coefficient NOT set defaults to ``0`` **only when the input
  is declared** ``total=True`` (the user asserts the data is
  complete); otherwise unset coefficients stay SYMBOLIC —
  soundness over convenience;
* the frame is declared over ``dim`` concrete positions, so
  Kronecker deltas with distinct concrete labels evaluate to ``0``
  and equal labels to ``1`` (fixed basis positions);
* the values may be numbers or registered scalar functions —
  derivatives of given functions (``e_0(h)``) remain symbolic
  first-class output, expressed purely in the given data.
"""

from __future__ import annotations
from jacopy.core.trust import same_bundle as _same_bundle_id
from jacopy.core.trust import same_value

from typing import Any, Dict, Optional, Tuple

from jacopy.core.expr import Expr, Integer
from jacopy.core.multi_eval import MultiEval
from jacopy.core.registry import PropertyRegistry
from jacopy.proof.expansion import Definition, ExpansionEngine
from jacopy.central.objects.frame import (
    CoframeField,
    Frame,
    KroneckerDelta,
)
from jacopy.central.tangent.anholonomy import (
    AnholonomyCoefficient,
)
from jacopy.packages.metric_affine.frame_components import (
    ConnectionCoefficient,
)
from jacopy.packages.metric_affine.metric import MetricValue


class ComponentInput:
    """A bundle of user-supplied component data on a frame."""

    def __init__(
        self,
        fr: Frame,
        *,
        dim: Optional[int] = None,
        connection=None,
        metric=None,
        pi=None,
        total: bool = False,
        holonomic: bool = False,
    ) -> None:
        known = getattr(getattr(fr, "bundle", None), "dim", None)
        if dim is not None and known is not None and known != dim:
            raise ValueError(
                f"declared dim {dim} contradicts the frame's bundle dimension {known}"
            )
        if dim is None:
            dim = known  # the frame's bundle dimension, when declared
        if (total or holonomic) and dim is None:
            # T2b L4-4: "every unset component is 0" needs the basis
            # positions; without a dimension no label is a position (a bound
            # index would be zeroed under its sum)
            raise ValueError(
                "total=True / holonomic=True need the dimension: pass dim= (or a frame on a bundle with dim)"
            )
        self._frame = fr
        self._dim = dim
        self._connection = connection
        self._metric = metric
        self._pi = pi
        self._total = bool(total)
        self._holonomic = bool(holonomic)
        self._gamma: Dict[Tuple[str, str, str], Expr] = {}
        self._anholonomy: Dict[
            Tuple[str, str, str], Expr
        ] = {}
        self._metric_components: Dict[
            Tuple[str, str], Expr
        ] = {}
        self._pi_components: Dict[Tuple[str, str], Expr] = {}

    # ---- data entry ------------------------------------------------ #

    @staticmethod
    def _value(v) -> Expr:
        if isinstance(v, int):
            return Integer(v)
        if not isinstance(v, Expr):
            raise TypeError(
                "component values must be Expr or int"
            )
        return v

    @property
    def positions(self) -> Tuple[int, ...]:
        """The positions of the data set, as an explicit range: the frame's declared index base on, ``dim`` of
        them (``dim`` is the DATA SET's declaration: a frame of undeclared rank gets its positions from it; a
        frame built with ``index_base=0`` enumerates ``0 … dim−1``); the empty range without a dimension.
        Whether a label is one of them is asked of THE membership judgment
        (:func:`jacopy.core.index.member`), by :meth:`_is_position` and nowhere else."""
        if self._dim is None:
            return ()
        base = self._frame.index_base
        return tuple(range(base, base + self._dim))

    def _membership(self, label) -> str:
        from jacopy.core.index import EMPTY_SCOPE, member

        return member(label, self.positions, EMPTY_SCOPE)

    def _labels(self, *indices) -> Tuple[str, ...]:
        """The stored texts of the labels a setter is given (THE label
        constructor, :func:`jacopy.core.index.index_label`); a position that
        is not one of the data set's declared positions is refused — it would
        name a component the frame does not have."""
        from jacopy.core.index import OUT, index_label

        labels = tuple(index_label(i) for i in indices)
        if self._dim is not None:
            base = self._frame.index_base
            for label in labels:
                if self._membership(label) == OUT:
                    raise ValueError(
                        f"{label.text} is not a position of this data set: the frame {self._frame.name!r} holds "
                        f"the positions {base} … {base + self._dim - 1} (index_base={base}, dim {self._dim}); "
                        "declare another first position with frame(..., index_base=…)"
                    )
        return tuple(label.text for label in labels)

    @staticmethod
    def _key(key) -> Tuple[str, ...]:
        """The stored key of the labels ``key`` names: one label, one key, however it is written (``2``,
        ``"2"`` and ``Integer(2)``; THE label constructor)."""
        from jacopy.core.index import index_label

        return tuple(index_label(k).text for k in key)

    def set_gamma(self, upper, first, second, value) -> None:
        """``Γ^upper_{first second} := value`` — the coefficients of THE
        connection of this data set: Γ components belong to one connection
        (``connection=``); without one they would be handed to every
        connection on the frame (K-SAG F25-4 lane R: two different
        connections were proved equal)."""
        if self._connection is None:
            raise ValueError(
                "Γ components belong to a connection: pass connection= to ComponentInput"
            )
        self._gamma[self._labels(upper, first, second)] = self._value(value)

    def set_anholonomy(
        self, upper, first, second, value
    ) -> None:
        """``γ^upper_{first second} := value``.

        ``γ^c_{ab} := ⟨e^c, [e_a, e_b]⟩`` (``anholonomy.py``)
        is ANTISYMMETRIC in its two lower indices because
        the bracket is, so both orders are written together
        (``γ^c_{ba} := −value``, as :meth:`set_pi` does) and either order
        may be given. The lookup reads the key of the atom as it stands
        (``(upper,) + lower``): :func:`anholonomy_coefficient` puts two
        positions into their canonical order but keeps a pair of free
        names as written, so either key can be asked for; writing one
        order only used to leave the other unset (``total=True`` then
        read it as ``0``).
        Like the other setters a later call OVERWRITES — both
        orders at once, so the pair stays antisymmetric.
        ``first == second`` forces ``value == 0`` (:class:`ValueError`
        otherwise)."""
        from jacopy.algorithms.simplify import simplify
        from jacopy.core.expr import Neg

        c, a, b = self._labels(upper, first, second)
        v = self._value(value)
        if a == b:
            if v != Integer(0) and simplify(v) != Integer(0):
                raise ValueError(
                    f"γ^{c}_{{{a}{b}}} is antisymmetric in its lower "
                    f"indices, so it must be 0 (got {v!r})"
                )
            self._anholonomy[(c, a, b)] = Integer(0)
            return
        if isinstance(v, Integer):
            neg = Integer(-v.value)
        elif isinstance(v, Neg):
            neg = v.arg
        else:
            neg = Neg(v)
        self._anholonomy[(c, a, b)] = v
        self._anholonomy[(c, b, a)] = neg

    def set_metric(self, a, b, value) -> None:
        """``g_{ab} := value`` (symmetric: both orders stored)."""
        v = self._value(value)
        a, b = self._labels(a, b)
        self._metric_components[(a, b)] = v
        self._metric_components[(b, a)] = v

    def set_pi(self, a, b, value) -> None:
        """``θ^{ab} := value`` (antisymmetric: the swapped order
        stores the negated value)."""
        from jacopy.core.expr import Neg

        v = self._value(value)
        a, b = self._labels(a, b)
        self._pi_components[(a, b)] = v
        self._pi_components[(b, a)] = (
            Integer(0) if v == Integer(0) else Neg(v)
        )

    # ---- lookups (None = stay symbolic) ---------------------------- #

    def _concrete(self, key) -> bool:
        """True when every label of the stored key denotes a declared basis
        position (THE membership judgment, of each label in :attr:`positions`;
        without declared positions nothing is concrete: default reject, T2b
        L4-4) — bound (dummy) labels stay symbolic so IndexedSum bodies are
        unrolled BEFORE substitution, never zeroed under them."""
        from jacopy.core.index import IN, label_of_text

        return all(self._membership(label_of_text(k)) == IN for k in key)

    # A lookup key names labels: an index pair / triple however it is written (``(2, 2)``, ``("2", "2")``,
    # ``(Integer(2), 2)`` are one component: :meth:`_key`). ``None`` = not given (stays symbolic).

    def gamma(self, key) -> Optional[Expr]:
        if self._connection is None:
            return None  # Γ values (a total set's zeros included) belong to a connection
        key = self._key(key)
        if key in self._gamma:
            return self._gamma[key]
        if self._total and self._concrete(key):
            return Integer(0)
        return None

    def anholonomy_value(self, key) -> Optional[Expr]:
        key = self._key(key)
        if key in self._anholonomy:
            return self._anholonomy[key]
        if (
            self._holonomic or self._total
        ) and self._concrete(key):
            return Integer(0)
        return None

    def metric_component(self, key) -> Optional[Expr]:
        key = self._key(key)
        if key in self._metric_components:
            return self._metric_components[key]
        if self._total and self._concrete(key):
            return Integer(0)
        return None

    def pi_component(self, key) -> Optional[Expr]:
        key = self._key(key)
        if key in self._pi_components:
            return self._pi_components[key]
        if self._total and self._concrete(key):
            return Integer(0)
        return None

    @property
    def frame(self) -> Frame:
        return self._frame

    def __repr__(self) -> str:
        return f"ComponentInput(frame {self._frame.name}" + (
            f", connection {self._connection.name})" if self._connection is not None else ")")

    def statement(self) -> str:
        """The data set as the caller's assumption, in plain words: its frame,
        its connection / metric / bivector and whether unset components are 0."""
        parts = [f"frame {self._frame.name}"]
        if self._connection is not None:
            parts.append(f"connection {self._connection.name}")
        if self._metric is not None:
            parts.append(f"metric {getattr(self._metric, 'name', self._metric)}")
        if self._pi is not None:
            parts.append(f"bivector {self._pi._repr_inner()}")
        total = "; every unset component 0" if self._total else (
            "; holonomic frame" if self._holonomic else "")
        return "user-supplied component data (" + ", ".join(parts) + total + ")"

    def _metric_context(self):
        from jacopy.packages.metric_affine.metric import as_metric_context

        return as_metric_context(self._metric)

    # ---- evaluation ------------------------------------------------ #

    def evaluate(
        self,
        expr: Expr,
        *,
        registry: Optional[PropertyRegistry] = None,
        engine: Optional[ExpansionEngine] = None,
    ) -> Expr:
        """Normalize ``expr`` with the package engine PLUS the
        substitution rules for this data set.

        The caller's ``engine`` is NEVER mutated: a fresh engine is
        layered per call, so data-set rules cannot accumulate in a
        shared engine and leak between evaluations (the result must depend on the expression
        and THIS data set only, not on prior calls).

        The order of the layered engine: what the delta and a contracted
        sum ARE whatever the data set says — the base engine's value rule
        of the delta, its Kronecker contraction and its inverse-metric
        contraction — then the data set's three rules (unroll a sum over
        the declared frame, substitute the components, "both labels are
        concrete basis positions": the last two are assumptions of the
        data set and are recorded as such), then the rest of the base
        engine in its own order. So ``δ^1_2 = 0`` needs no assumption, and
        a sum that contracts (``Σ_s δ^s_a·t(s)``, ``Σ_s g^{as} g(e_s,
        e_b)``) is contracted, not unrolled."""
        from jacopy.central.calculus.indexed_rules import (
            KroneckerContractionDefinition,
            KroneckerDeltaValueDefinition,
        )
        from jacopy.proof.expansion import ExpansionEngine
        from jacopy.packages.metric_affine.metric import MetricInverseContractionDefinition
        from jacopy.packages.metric_affine.metric_affine_expansion import (
            metric_affine_engine,
        )
        from jacopy.packages.poisson.tilde import (
            normalized_by,
        )

        base = (
            engine
            if engine is not None
            else metric_affine_engine(registry=registry)
        )
        definitional = (KroneckerDeltaValueDefinition, KroneckerContractionDefinition,
                        MetricInverseContractionDefinition)
        first = [d_ for d_ in base.definitions if type(d_) in definitional]
        eng = ExpansionEngine(
            [
                *first,
                IndexedSumUnrollDefinition(self),
                SubstituteComponentsDefinition(self),
                ConcreteDeltaDefinition(self),
            ],
            registry=registry,
        )
        for d_ in base.definitions:
            if not any(d_ is f for f in first):
                eng.register(d_)
        return normalized_by(eng, expr, registry)


class SubstituteComponentsDefinition(Definition):
    """Rewrite the coefficient atoms of THIS input's frame (and
    connection/metric/bivector names) to their given values; unset
    coefficients stay symbolic unless the input is total."""

    anchor = (
        ConnectionCoefficient,
        AnholonomyCoefficient,
        MetricValue,
        MultiEval,
    )

    def __init__(self, data: ComponentInput) -> None:
        self._d = data
        self.name = (
            f"substitute given components ({data.frame.name})"
        )

    def _lookup(self, expr: Expr) -> Optional[Expr]:
        d = self._d
        fr = d.frame
        if isinstance(expr, ConnectionCoefficient):
            if not fr.owns(expr):  # THE frame identity test (name + bundle; T2b L4-2)
                return None
            if d._connection is None or not d._connection.owns(expr):
                # Γ data (and a total set's zeros) belong to THE data set's
                # connection only (THE connection identity test: name + bundle)
                return None
            return d.gamma((expr.upper,) + expr.lower)
        if isinstance(expr, AnholonomyCoefficient):
            if not fr.owns(expr):  # THE frame identity test (name + bundle)
                return None
            return d.anholonomy_value(
                (expr.upper,) + expr.lower
            )
        if isinstance(expr, MetricValue):
            if d._metric is None:
                return None
            if not d._metric_context().owns(expr):
                return None  # THE metric identity test (name + bundle)
            X, Y = expr.X, expr.Y
            from jacopy.central.objects.frame import (
                FrameField,
            )

            # identity includes the BUNDLE: a same-named frame on
            # another bundle must not receive this data set's
            # values
            if not (
                isinstance(X, FrameField)
                and isinstance(Y, FrameField)
                and fr.owns(X)
                and fr.owns(Y)
            ):
                return None
            return d.metric_component(
                (X.index, Y.index)
            )
        if isinstance(expr, MultiEval):
            if d._pi is None or expr.arity != 2:
                return None
            if not same_value(expr.head, d._pi):  # THE value identity (S-21 family)
                return None
            a, b = expr.args
            if not (
                isinstance(a, CoframeField)
                and isinstance(b, CoframeField)
                and fr.dual().owns(a)
                and fr.dual().owns(b)
            ):
                return None
            return d.pi_component(
                (a.index, b.index)
            )
        return None

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr)

    def _matches_shape(self, expr: Expr) -> bool:
        return self._lookup(expr) is not None

    def rewrite(self, expr: Expr) -> Expr:
        # the substituted value is the CALLER's datum: a recorded user
        # assumption (one per data set, whatever atom it fills)
        from jacopy.core.trust import note_user_assumption  # noqa: WPS433

        note_user_assumption(self._d, self._d.statement())
        return self._lookup(expr)


class ConcreteDeltaDefinition(Definition):
    """On a DECLARED finite frame the index labels denote distinct
    basis positions: ``δ^a_b → 0`` when BOTH labels are declared
    concrete positions (equal labels already collapse to ``1`` at
    construction). A BOUND (dummy) label is structurally distinct
    from a concrete one without denoting a different position, so
    it stays symbolic until the enclosing sum is unrolled —
    zeroing it under the sum falsifies ``Σ_s δ^s_0 = 1``."""

    role = "assumption"  # a declared / opt-in hypothesis, not a definition

    anchor = KroneckerDelta

    def __init__(self, data: ComponentInput) -> None:
        self._d = data
        self.name = (
            "concrete basis positions: δ^a_b = [a = b] "
            "(both labels concrete)"
        )

    def matches(self, expr: Expr) -> bool:
        if not isinstance(expr, KroneckerDelta):
            return False
        # both labels are positions of the data set (THE membership judgment, ComponentInput._concrete)
        return self._d._concrete((expr.upper, expr.lower))

    def rewrite(self, expr: Expr) -> Expr:
        return (
            Integer(1)
            if expr.upper == expr.lower
            else Integer(0)
        )


class IndexedSumUnrollDefinition(Definition):
    """Unroll ``Σ_s body`` over the DECLARED finite frame:
    the bound index takes every concrete basis label. Fires only
    when the input carries a dimension; substitution rules then see
    concrete labels only (bound labels are guarded out of the
    zero-defaults)."""

    role = "assumption"  # a declared / opt-in hypothesis, not a definition

    def __init__(self, data: ComponentInput) -> None:
        from jacopy.core.indexed_sum import IndexedSum

        self._d = data
        self.anchor = IndexedSum
        self.name = (
            f"unroll Σ over the {len(data.positions)}-dim frame "
            f"({data.frame.name})"
        )

    def matches(self, expr: Expr) -> bool:
        from jacopy.core.indexed_sum import IndexedSum

        if not self._d.positions:
            return False
        if not isinstance(expr, IndexedSum):
            return False
        # FULL frame identity (name, bundle, index base), never name alone: the sum runs over THE data set's
        # frame (whose positions the data set declares); a same-named frame on another bundle, or of another
        # base, keeps its own indices and stays symbolic here.
        return expr._range is self._d.frame or (
            expr._range == self._d.frame
        )

    def rewrite(self, expr: Expr) -> Expr:
        from jacopy.central.objects.frame import FrameIndex
        from jacopy.core.expr import Sum as _Sum
        from jacopy.core.index import index_label

        terms = [
            expr._body.substitute_atom(
                expr._dummy, FrameIndex(index_label(k).text)
            )
            for k in self._d.positions
        ]
        if not terms:
            return Integer(0)
        return terms[0] if len(terms) == 1 else _Sum(*terms)
