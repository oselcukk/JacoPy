"""
Non-metricity 1-forms ``Q_ab(∇, g)``
[ADM Eqs. (2.4), (2.5), (2.12), (2.13)].

Definition [ADM (2.12)]: on a frame ``(e_a)``,

    Q_ab(∇, g)(v) := Q(∇, g)(v, e_a, e_b),

i.e. the frame indices sit in the two METRIC slots and the 1-form
argument is the DIRECTION slot of ``Q(∇,g) = ∇g``
(``Q(X,Y,Z) = X(g(Y,Z)) − g(∇_X Y, Z) − g(Y, ∇_X Z)``). Hence the
components [ADM (2.13)] ``Q_ab(∇,g)_c = Q(∇,g)_cab`` and, with
[ADM (2.5)],

    Q_ab(e_c) = e_c(g_ab) − Σ_s Γ^s_ca g_sb − Σ_s Γ^s_cb g_as.

Mechanical theorems (all through the package engine, no hand step):

* :func:`prove_nonmetricity_form_symmetric` — ``Q_ab = Q_ba``
  evaluated on an ARBITRARY vector (metric symmetry; declaration-free);
* :func:`prove_nonmetricity_form_tensorial` — ``Q_ab(f·X) = f·Q_ab(X)``
  (declaration-free);
* :func:`prove_nonmetricity_form_components` — the frame component
  formula above (needs the frame-decomposition declaration
  ``∇_{e_c}e_a = Σ_s Γ^s_ca e_s``);
* :func:`prove_nonmetricity_form_cartan` — the form-language version
  ``Q_ab(e_c) = e_c(g_ab) − Σ_s ω^s_a(e_c) g_sb − Σ_s ω^s_b(e_c) g_as``
  (``Q_ab = dg_ab − ω_ba − ω_ab`` evaluated on the frame), connecting
  the non-metricity forms with the connection 1-forms ``ω^a_b``.

Scope: tangent bundle (``TM``) only; the algebroid analogue (an
E-non-metricity 1-form, ADM Def 3.14) is not built — the package's
E-non-metricity is an explicit expression
(:func:`~jacopy.packages.metric_affine.e_koszul.e_nonmetricity`),
not an atom.
"""

from __future__ import annotations
from jacopy.core.trust import is_tangent_bundle

from typing import Any, Optional, Tuple

from jacopy.algebra.derivation import Act
from jacopy.bibliography import cite
from jacopy.core.expr import Atom, Expr, Neg, Product, Sum
from jacopy.core.pairing import Pairing
from jacopy.core.registry import PropertyRegistry
from jacopy.core.symbolic_degree import Degree
from jacopy.proof.chain import ProofChain
from jacopy.proof.expansion import Definition
from jacopy.proof.strategies import ExpandAndSimplify
from jacopy.central.objects.connection import Connection
from jacopy.central.objects.frame import Frame, IndexLike, frame_index_str, stored_index_base
from jacopy.packages.metric_affine.metric import (
    Metric,
    MetricValue,
    as_metric_context,
    nonmetricity,
)
from jacopy.proof.result import ProofResult, prove as _kernel_prove, prover


class NonMetricityForm(Atom):
    """``Q_ab(∇, g)`` — the non-metricity 1-form on a frame (degree 1),
    defined by its evaluation ``Q_ab(v) := Q(∇,g)(v, e_a, e_b)``
    [ADM (2.12)]. Its identity holds its three parents whole: the
    connection (name, bundle; on TM a connection has no structure), the
    metric (name, bundle) and the frame (name, bundle, index base)."""

    __slots__ = ("_connection_name", "_metric_name", "_frame_name", "_a", "_b",
                 "_connection_bundle", "_metric_bundle", "_frame_bundle", "_index_base")

    #: one slot — trivially alternating (``admits_alternation``)
    alternating_values = True

    def __init__(
        self,
        connection_name: str,
        metric_name: str,
        frame_name: str,
        a: str,
        b: str,
        *,
        connection_bundle=None,
        metric_bundle=None,
        frame_bundle=None,
        index_base=None,
    ) -> None:
        from jacopy.central.objects.bundle import TM
        from jacopy.central.objects.frame import _index_base, check_frame_indices
        from jacopy.central.objects.operand import unify_bundles  # noqa: WPS433  (THE typing identity, KS-9)

        bundles = tuple(B if B is not None else TM for B in (connection_bundle, metric_bundle, frame_bundle))
        # built on TM only; the three parents live on one TM for the typing (TM and TM(dim=3) unify), and the
        # node records the three bundles it was given (identity: TM and TM(dim=3) give two nodes)
        if not all(is_tangent_bundle(B) for B in bundles):
            raise ValueError("a non-metricity 1-form is built on TM only (the E-non-metricity 1-form is not an atom "
                             f"in this package); got the bundles {bundles!r}")
        if not unify_bundles(list(bundles))[0]:
            raise ValueError(f"a non-metricity 1-form: the connection, the metric and the frame live on {bundles!r}, "
                             "not one TM")
        self._connection_name = connection_name
        self._metric_name = metric_name
        self._frame_name = frame_name
        self._a = frame_index_str(a)
        self._b = frame_index_str(b)
        self._connection_bundle, self._metric_bundle, self._frame_bundle = bundles
        self._index_base = _index_base(index_base)
        check_frame_indices(frame_name, self._frame_bundle, self._index_base, (self._a, self._b),
                            "non-metricity 1-form")

    @property
    def connection_name(self) -> str:
        return self._connection_name

    @property
    def metric_name(self) -> str:
        return self._metric_name

    @property
    def frame_name(self) -> str:
        return self._frame_name

    # identity of the connection / metric / frame the form is recorded on
    # (read by Connection.owns, Metric.owns and Frame.owns)
    @property
    def bundle(self):
        """The bundle the form lives on: ``Q_ab(v)`` is evaluated on the
        directions ``v`` of ∇, so the connection's (read by the typing)."""
        return self._connection_bundle

    @property
    def metric_bundle(self):
        """The metric's bundle (with ``metric_name``: the metric identity)."""
        return self._metric_bundle

    @property
    def connection_bundle(self):
        return self._connection_bundle

    @property
    def frame_identity(self):
        return (self._frame_name, self._frame_bundle, stored_index_base(self))

    @property
    def lower(self) -> Tuple[str, str]:
        return (self._a, self._b)

    @property
    def degree(self) -> Degree:
        return Degree.const(1)

    def _key(self) -> Any:
        return (
            self._connection_name,
            self._metric_name,
            self._frame_name,
            self._a,
            self._b,
            self._connection_bundle,
            self._metric_bundle,
            self._frame_bundle,
            stored_index_base(self),
        )

    def _repr_inner(self) -> str:
        return f"Q_{self._a}{self._b}"

    def _restored(self) -> None:
        from jacopy.central.objects.frame import restored_on_frame

        restored_on_frame(self)

    @property
    def index_names(self) -> Tuple[str, ...]:
        return (self._a, self._b)

    def substitute_atom(self, dummy: Expr, target: Expr) -> Expr:
        from jacopy.central.objects.frame import substituted_index_names

        if self == dummy:
            return target
        renamed = substituted_index_names(self.index_names, dummy, target)
        if renamed is None:
            return self
        return NonMetricityForm(
            self._connection_name,
            self._metric_name,
            self._frame_name,
            *renamed,
            connection_bundle=self._connection_bundle,
            metric_bundle=self._metric_bundle,
            frame_bundle=self._frame_bundle,
            index_base=stored_index_base(self),
        )


def nonmetricity_form(
    conn: Connection, g: Metric, fr: Frame, a: IndexLike, b: IndexLike
) -> NonMetricityForm:
    """``Q_ab(∇, g)`` of the connection and metric on the frame (all three
    on TM, one tangent bundle; checked by :class:`NonMetricityForm`)."""
    if not isinstance(conn, Connection):
        raise TypeError("nonmetricity_form expects a Connection")
    if not isinstance(fr, Frame):
        raise TypeError("nonmetricity_form expects a Frame")
    g = as_metric_context(g)
    return NonMetricityForm(
        conn.name, g.name, fr.name, frame_index_str(a), frame_index_str(b),
        connection_bundle=conn.bundle, metric_bundle=g.bundle, frame_bundle=fr.bundle, index_base=fr.index_base,
    )


class NonMetricityFormEvaluationDefinition(Definition):
    """``⟨Q_ab, v⟩ → Q(∇,g)(v, e_a, e_b)`` — the defining evaluation
    of the non-metricity 1-form [ADM (2.12)] (per connection/metric/
    frame triple, so the rewrite can rebuild the frame legs)."""

    anchor = Pairing
    source = cite("DereliDogan2023", "Eq. (2.12)")

    def __init__(self, conn: Connection, g: Metric, fr: Frame) -> None:
        if not isinstance(conn, Connection):
            raise TypeError(
                "NonMetricityFormEvaluationDefinition expects a Connection"
            )
        if not isinstance(fr, Frame):
            raise TypeError(
                "NonMetricityFormEvaluationDefinition expects a Frame"
            )
        self._conn = conn
        self._g = as_metric_context(g)
        self._frame = fr
        self.name = (
            f"non-metricity form ({conn.name}, {self._g.name}, {fr.name}): "
            "⟨Q_ab, v⟩ = Q(v, e_a, e_b)"
        )

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr)

    def _matches_shape(self, expr: Expr) -> bool:
        return (
            isinstance(expr, Pairing)
            and isinstance(expr.alpha, NonMetricityForm)
            and self._conn.owns(expr.alpha)  # THE identity tests: connection, metric, frame
            and self._g.owns(expr.alpha)  # (each by name AND bundle; K-SAG 2.5 lane K)
            and self._frame.owns(expr.alpha)
        )

    def rewrite(self, expr: Expr) -> Expr:
        a, b = expr.alpha.lower
        return nonmetricity(
            self._conn,
            self._g,
            expr.X,
            self._frame.field(a),
            self._frame.field(b),
        )


def _engine(registry, conn, g, fr, *, decomposed: bool = False):
    from jacopy.packages.metric_affine.metric_affine_expansion import metric_affine_engine
    from jacopy.packages.metric_affine.frame_components import (
        ConnectionFormEvaluationDefinition,
    )

    engine = metric_affine_engine(
        registry=registry,
        decompositions=((conn, fr),) if decomposed else (),
    )
    engine.register(NonMetricityFormEvaluationDefinition(conn, g, fr))
    engine.register(ConnectionFormEvaluationDefinition(conn, fr))
    return engine


@prover()
def prove_nonmetricity_form_symmetric(
    conn: Connection,
    g: Metric,
    fr: Frame,
    a: IndexLike,
    b: IndexLike,
    X: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> ProofResult:
    """``Q_ab(X) = Q_ba(X)`` for an ARBITRARY vector ``X`` — the
    non-metricity forms are symmetric in the frame indices (``g`` is
    symmetric); declaration-free."""
    return _kernel_prove(Pairing(nonmetricity_form(conn, g, fr, a, b), X), Pairing(nonmetricity_form(conn, g, fr, b, a), X), method=ExpandAndSimplify(), registry=registry, engine=_engine(registry, conn, g, fr))


@prover()
def prove_nonmetricity_form_tensorial(
    conn: Connection,
    g: Metric,
    fr: Frame,
    a: IndexLike,
    b: IndexLike,
    X: Expr,
    f: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> ProofResult:
    """``Q_ab(f·X) = f·Q_ab(X)`` — ``Q_ab`` is a genuine 1-form
    (``C^∞(M)``-linear in its argument); declaration-free."""
    q = nonmetricity_form(conn, g, fr, a, b)
    return _kernel_prove(Pairing(q, Product(f, X)), Product(f, Pairing(q, X)), method=ExpandAndSimplify(), registry=registry, engine=_engine(registry, conn, g, fr))


def nonmetricity_form_component_formula(
    conn: Connection,
    g: Metric,
    fr: Frame,
    a: IndexLike,
    b: IndexLike,
    c: IndexLike,
    *,
    bound: Optional[str] = None,
) -> Expr:
    """``e_c(g_ab) − Σ_s Γ^s_ca g_sb − Σ_s Γ^s_cb g_as`` [ADM (2.5),
    (2.13)]."""
    from jacopy.core.indexed_sum import IndexedSum
    from jacopy.central.objects.frame import FrameIndex
    from jacopy.packages.metric_affine.frame_components import (
        bound_index_label,
        connection_coefficient,
    )

    bound = bound_index_label(bound, a, b, c)
    g = as_metric_context(g)
    ea, eb, ec, es = (fr.field(i) for i in (a, b, c, bound))
    dummy = FrameIndex(bound)
    return Sum(
        Act(ec, MetricValue(g.name, ea, eb, bundle=g.bundle)),
        Neg(
            IndexedSum(
                dummy,
                fr,
                Product(
                    connection_coefficient(conn, fr, bound, c, a),
                    MetricValue(g.name, es, eb, bundle=g.bundle),
                ),
            )
        ),
        Neg(
            IndexedSum(
                dummy,
                fr,
                Product(
                    connection_coefficient(conn, fr, bound, c, b),
                    MetricValue(g.name, ea, es, bundle=g.bundle),
                ),
            )
        ),
    )


@prover()
def prove_nonmetricity_form_components(
    conn: Connection,
    g: Metric,
    fr: Frame,
    a: IndexLike,
    b: IndexLike,
    c: IndexLike,
    *,
    bound: Optional[str] = None,
    registry: Optional[PropertyRegistry] = None,
) -> ProofResult:
    """``Q_ab(e_c) = e_c(g_ab) − Σ_s Γ^s_ca g_sb − Σ_s Γ^s_cb g_as``
    [ADM (2.5), (2.13)] — needs the frame-decomposition declaration
    for ``(∇, frame)``."""
    return _kernel_prove(Pairing(nonmetricity_form(conn, g, fr, a, b), fr.field(c)), nonmetricity_form_component_formula(
            conn, g, fr, a, b, c, bound=bound
        ), method=ExpandAndSimplify(), registry=registry, engine=_engine(registry, conn, g, fr, decomposed=True))


@prover()
def prove_nonmetricity_form_cartan(
    conn: Connection,
    g: Metric,
    fr: Frame,
    a: IndexLike,
    b: IndexLike,
    c: IndexLike,
    *,
    bound: Optional[str] = None,
    registry: Optional[PropertyRegistry] = None,
) -> ProofResult:
    """``Q_ab(e_c) = e_c(g_ab) − Σ_s ω^s_a(e_c) g_sb − Σ_s ω^s_b(e_c) g_as``
    — the non-metricity forms in terms of the connection 1-forms
    (``Q_ab = dg_ab − ω_ba − ω_ab`` with ``ω_ab := g_as ω^s_b``,
    evaluated on the frame). Needs the frame-decomposition
    declaration."""
    from jacopy.core.indexed_sum import IndexedSum
    from jacopy.central.objects.frame import FrameIndex
    from jacopy.packages.metric_affine.frame_components import (
        bound_index_label,
        connection_form,
    )

    bound = bound_index_label(bound, a, b, c)
    gctx = as_metric_context(g)
    gname, gbundle = gctx.name, gctx.bundle
    ea, eb, ec, es = (fr.field(i) for i in (a, b, c, bound))
    dummy = FrameIndex(bound)
    rhs = Sum(
        Act(ec, MetricValue(gname, ea, eb, bundle=gbundle)),
        Neg(
            IndexedSum(
                dummy,
                fr,
                Product(
                    Pairing(connection_form(conn, fr, bound, a), ec),
                    MetricValue(gname, es, eb, bundle=gbundle),
                ),
            )
        ),
        Neg(
            IndexedSum(
                dummy,
                fr,
                Product(
                    Pairing(connection_form(conn, fr, bound, b), ec),
                    MetricValue(gname, ea, es, bundle=gbundle),
                ),
            )
        ),
    )
    return _kernel_prove(Pairing(nonmetricity_form(conn, g, fr, a, b), ec), rhs, method=ExpandAndSimplify(), registry=registry, engine=_engine(registry, conn, g, fr, decomposed=True))
