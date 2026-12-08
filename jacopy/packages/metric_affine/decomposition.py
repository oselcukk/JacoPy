"""
Frame-decomposition axioms and IndexedSum operator pushes.

**Decompositions** (opt-in via ``metric_affine_engine(...,
decompositions=((conn, fr), ...))``) — the completeness of a frame,
stated on the two section-producing shapes the component layer meets:

    ∇_{e_b} e_c → Σ_s Γ^s_{bc} e_s,
    [e_a, e_b]  → Σ_s γ^s_{ab} e_s.

Both pick a bound-index name FRESH for the matched node (cycling
``s, t, u, v, w, x``), so nested decompositions cannot capture an
outer bound index; α-equivalence of :class:`IndexedSum` makes the
choice irrelevant to equality.

**Pushes** (:class:`IndexedSumOperatorPushDefinition`, always-on with
the indexed layer): linear operators commute with the finite sum —

    D(Σ_s t_s)        → Σ_s D(t_s)          (operator argument),
    ∇_{Σ_s V_s} T     → Σ_s ∇_{V_s} T       (connection direction),
    ⟨α, Σ_s V_s⟩      → Σ_s ⟨α, V_s⟩        (pairing argument slot),
    g(Σ_s V_s, W)     → Σ_s g(V_s, W)       (metric slots,
                                            :class:`MetricIndexedSumPushDefinition`,
                                            registered with the frame
                                            decompositions).

All pushes are capture-guarded (the other operand must be free of the
bound index).
"""

from __future__ import annotations
from jacopy.core.trust import same_bundle as _same_bundle_id

from typing import Optional, Tuple

from jacopy.algebra.derivation import Act, Derivation
from jacopy.bibliography import cite
from jacopy.algebra.lie_bracket_vf import LieBracketVF
from jacopy.core.expr import Expr, Product
from jacopy.core.indexed_sum import IndexedSum
from jacopy.core.pairing import Pairing
from jacopy.proof.expansion import Definition
from jacopy.central.objects.connection import Connection, CovariantOp
from jacopy.central.objects.frame import Frame, FrameField, FrameIndex
from jacopy.central.tangent.anholonomy import anholonomy_coefficient
from jacopy.packages.metric_affine.metric import MetricValue
from jacopy.packages.metric_affine.frame_components import (
    ConnectionCoefficient,
)

def _fresh_label(*exprs: Expr) -> str:
    """A bound index label free in ``exprs`` — THE fresh-name service
    (:mod:`jacopy.core.fresh`; index pool ``s, t, u, …``, never
    exhausted)."""
    from jacopy.core.binding import INDEX_POOL
    from jacopy.core.fresh import fresh_name

    return fresh_name("s", avoid=exprs, pool=INDEX_POOL)


class ConnectionFrameDecompositionDefinition(Definition):
    """``∇_{e_b} e_c → Σ_s Γ^s_{bc} e_s`` — completeness of the frame
    for the declared ``(∇, frame)`` pair (opt-in axiom)."""

    role = "assumption"  # a declared / opt-in hypothesis, not a definition
    # the frame is a local basis and Γ^a_bc := ⟨e^a, ∇_{X_b}X_c⟩
    # [MC (2.4); (3.3) on an E-frame] — expanding ∇_{e_b}e_c in it
    source = cite("DereliDogan2020", "Section 2, Eq. (2.4); Eq. (3.3) on an E-frame")

    anchor = Act

    def __init__(self, conn: Connection, fr: Frame) -> None:
        if not isinstance(conn, Connection):
            raise TypeError(
                "ConnectionFrameDecompositionDefinition expects a Connection"
            )
        if not isinstance(fr, Frame):
            raise TypeError(
                "ConnectionFrameDecompositionDefinition expects a Frame"
            )
        self._conn = conn
        self._frame = fr
        self.name = (
            f"frame decomposition ({conn.name}, {fr.name}): "
            "∇_{e_b} e_c = Σ_s Γ^s_bc e_s"
        )

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr)

    def _matches_shape(self, expr: Expr) -> bool:
        if not (isinstance(expr, Act) and isinstance(expr.op, CovariantOp)):
            return False
        if not self._conn.owns(expr.op):  # THE connection identity test (name + bundle)
            return False
        direction, arg = expr.op.vector, expr.arg
        return (
            isinstance(direction, FrameField)
            and isinstance(arg, FrameField)
            and all(self._frame.owns(leg) for leg in (direction, arg))  # THE frame identity test
        )

    def rewrite(self, expr: Expr) -> Expr:
        b = expr.op.vector.index
        c = expr.arg.index
        s = _fresh_label(expr)
        return IndexedSum(
            FrameIndex(s),
            self._frame,
            Product(
                ConnectionCoefficient(
                    self._conn.name, self._frame.name, s, b, c,
                    bundle=self._frame.bundle, connection_bundle=self._conn.bundle,
                    connection_structure=self._conn.structure, index_base=self._frame.index_base,
                ),
                self._frame.field(s),
            ),
        )


class BracketFrameDecompositionDefinition(Definition):
    """``[e_a, e_b] → Σ_s γ^s_{ab} e_s`` — completeness of the frame
    for the bracket (opt-in axiom; the summed counterpart of the frame
    coefficient extraction)."""

    role = "assumption"  # a declared / opt-in hypothesis, not a definition
    # "[X_a, X_b] = γ^c_ab X_c for some {γ^c_ab}" [MC Section 2]
    source = cite("DereliDogan2020", "Section 2, anholonomy coefficients")

    anchor = LieBracketVF

    def __init__(self, fr: Frame) -> None:
        if not isinstance(fr, Frame):
            raise TypeError(
                "BracketFrameDecompositionDefinition expects a Frame"
            )
        self._frame = fr
        self.name = (
            f"frame decomposition ({fr.name}): [e_a, e_b] = Σ_s γ^s_ab e_s"
        )

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr)

    def _matches_shape(self, expr: Expr) -> bool:
        if not isinstance(expr, LieBracketVF):
            return False
        legs = (expr.X, expr.Y)
        return all(isinstance(leg, FrameField) and self._frame.owns(leg) for leg in legs)  # THE frame identity test

    def rewrite(self, expr: Expr) -> Expr:
        a = expr.X.index
        b = expr.Y.index
        s = _fresh_label(expr)
        # γ^s_ab from anholonomy_coefficient, legs in the bracket's order: the factory puts two positions
        # (or labels a sum binds) into its canonical order, with the sign, and keeps a pair of free names as
        # written (the simplifier orders that pair where it stands). The bracket's orientation is THE
        # structural order, which below a binder reads the bound label by its position (K-SAG F26-MEK
        # item 7), not by its text
        return IndexedSum(
            FrameIndex(s),
            self._frame,
            Product(anholonomy_coefficient(self._frame, s, a, b), self._frame.field(s)),
        )


class IndexedSumOperatorPushDefinition(Definition):
    """Linear operators commute with the finite indexed sum:
    operator arguments, connection directions and pairing argument
    slots all push inside (capture-guarded)."""

    name = (
        "indexed sum push: D(Σ t_s) = Σ D(t_s), ∇_{Σ V_s} = Σ ∇_{V_s}, "
        "⟨α, Σ V_s⟩ = Σ ⟨α, V_s⟩"
    )
    anchor = (Act, Pairing)

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr)

    def _matches_shape(self, expr: Expr) -> bool:
        from jacopy.central.algebroid.context import AnchoredVF

        if isinstance(expr, Pairing):
            return isinstance(expr.X, IndexedSum)
        if isinstance(expr, Act):
            if isinstance(expr.arg, IndexedSum):
                return True
            op = expr.op
            if isinstance(op, CovariantOp) and isinstance(
                op.vector, IndexedSum
            ):
                return True
            # ρ(Σ_s V_s)(f) = Σ_s ρ(V_s)(f) — the anchor's section
            # slot (d̂² needs ρ(Σ𝒫L) to meet the
            # projector's kernel rule termwise).
            return isinstance(op, AnchoredVF) and isinstance(
                op.section, IndexedSum
            )
        return False

    def rewrite(self, expr: Expr) -> Expr:
        # THE push-in of the binding contract (jacopy.core.binding):
        # a bound index occurring free in the outer operands is α-renamed
        # first, never captured
        from jacopy.core.binding import push_into_binder

        if isinstance(expr, Pairing):
            return push_into_binder(expr.X, (expr.alpha,), lambda b: Pairing(expr.alpha, b))
        if isinstance(expr.arg, IndexedSum):
            return push_into_binder(expr.arg, (expr.op,), lambda b: Act(expr.op, b))
        from jacopy.central.algebroid.context import AnchoredVF

        op = expr.op
        if isinstance(op, AnchoredVF):
            return push_into_binder(op.section, (expr.arg,), lambda b: Act(op.with_slots(b), expr.arg))
        return push_into_binder(op.vector, (expr.arg,), lambda b: Act(op.with_slots(b), expr.arg))


class MetricIndexedSumPushDefinition(Definition):
    """``g(Σ_s V_s, Y) = Σ_s g(V_s, Y)`` (either slot) — additivity of
    the metric over a FINITE indexed sum (capture-guarded: the sum is
    α-renamed first when the other slot mentions its bound index)."""

    name = "metric over indexed sum: g(Σ_s V_s, Y) = Σ_s g(V_s, Y) (both slots)"
    anchor = MetricValue
    source = cite("DereliDogan2020", "Section 2, definition of metric-affine geometries")

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr)

    def _matches_shape(self, expr: Expr) -> bool:
        from jacopy.core.indexed_sum import IndexedSum

        return isinstance(expr, MetricValue) and any(
            isinstance(s, IndexedSum) for s in (expr.X, expr.Y)
        )

    def rewrite(self, expr: Expr) -> Expr:
        from jacopy.core.binding import push_into_binder
        from jacopy.core.indexed_sum import IndexedSum

        first = isinstance(expr.X, IndexedSum)
        inner, other = (expr.X, expr.Y) if first else (expr.Y, expr.X)
        return push_into_binder(
            inner,
            (other,),
            lambda b: expr.with_slots(b, other) if first else expr.with_slots(other, b),
        )
