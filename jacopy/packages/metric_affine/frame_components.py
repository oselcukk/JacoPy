"""
Frame components of the connection.

The frame coefficient-extraction pattern applied to the connection:

    Γ^a_{bc} := ⟨e^a, ∇_{e_b} e_c⟩

(:class:`ConnectionCoefficient` — no index symmetry is imposed: a
general connection has none). On top of it:

* the **connection 1-form** ``ω^a_b`` with its defining evaluation
  ``ω^a_b(X) := ⟨e^a, ∇_X e_b⟩`` (so ``ω^a_b(e_c) = Γ^a_{cb}``),
* the **torsion components theorem**
  ``⟨e^a, T(e_b, e_c)⟩ = Γ^a_{bc} − Γ^a_{cb} − γ^a_{bc}``,
* the **first Cartan structure equation in frame-evaluated form**
  ``T^a(e_b, e_c) = de^a(e_b, e_c) + ω^a_c(e_b) − ω^a_b(e_c)``
  (the wedge term evaluated against the frame; the form-VALUED
  equations with genuine ``Σ_d ω^a_d ∧ e^d`` need the
  IndexedSum/Wedge layer).

Splitting a coframe pairing over a sum is GUARDED
(:class:`FramePairingSplitDefinition`): it fires only when a summand
is extraction-eligible, so it cannot ping-pong against the
pairing-collection phase of ``simplify`` (which regroups what the
split leaves behind — with no eligible summand left, the split stays
quiet).
"""

from __future__ import annotations
from jacopy.core.trust import same_bundle as _same_bundle_id

from typing import Any, Optional, Tuple

from jacopy.algebra.derivation import Act
from jacopy.bibliography import cite
from jacopy.algebra.lie_bracket_vf import LieBracketVF
from jacopy.core.expr import Atom, Expr, Integer, Neg, Product, Sum
from jacopy.core.multi_eval import MultiEval
from jacopy.core.pairing import Pairing
from jacopy.core.registry import PropertyRegistry
from jacopy.core.symbolic_degree import Degree
from jacopy.proof.chain import ProofChain
from jacopy.proof.expansion import Definition
from jacopy.proof.strategies import ExpandAndSimplify
from jacopy.central.objects.bundle import Bundle
from jacopy.central.objects.connection import Connection, CovariantOp
from jacopy.central.objects.frame import (
    CoframeField,
    Frame,
    FrameField,
    IndexLike,
    _index_base,
    check_frame_indices,
    frame_index_str,
    frame_of,
    stored_index_base,
)
from jacopy.central.tangent.anholonomy import anholonomy_coefficient
from jacopy.central.tangent.exterior import d
from jacopy.packages.metric_affine.torsion_curvature import (
    curvature,
    torsion,
)
from jacopy.proof.result import ProofResult, prove as _kernel_prove, prover


def _bundle_or_tm(b) -> Bundle:
    from jacopy.central.objects.bundle import TM

    if b is None:
        return TM
    if not isinstance(b, Bundle):
        raise TypeError("bundle must be a Bundle instance")
    return b


def _of_connection(node, conn) -> bool:
    """THE connection identity test of a frame coefficient: the connection's
    name AND bundle (a same-named connection of another bundle is another
    connection)."""
    return isinstance(conn, Connection) and conn.owns(node)


class ConnectionCoefficient(Atom):
    """``Γ^a_{bc}`` — a connection coefficient on a frame; a genuine
    function on the base (degree 0, not constant). No index symmetry
    is imposed."""

    __slots__ = ("_connection_name", "_frame_name", "_upper", "_first", "_second", "_bundle", "_connection_bundle",
                 "_connection_structure", "_index_base")

    def __init__(
        self,
        connection_name: str,
        frame_name: str,
        upper: str,
        first: str,
        second: str,
        *,
        bundle: Optional[Bundle] = None,
        connection_bundle: Optional[Bundle] = None,
        connection_structure=None,
        index_base: Optional[int] = None,
    ) -> None:
        self._connection_name = connection_name
        self._frame_name = frame_name
        self._upper = frame_index_str(upper)
        self._first = frame_index_str(first)
        self._second = frame_index_str(second)
        # identity (K-SAG 2.5 lane K, T2b L4-2): the FRAME is (name, bundle,
        # index base) and the CONNECTION is (name, bundle), as their context
        # objects; the defaults are TM, the default of Frame / Connection
        self._bundle = _bundle_or_tm(bundle)
        self._connection_bundle = _bundle_or_tm(connection_bundle)
        # the connection's structure (an E-connection's algebroid carrier;
        # K-SAG F25-5 lane R T5-R1, KS-4)
        from jacopy.central.objects.connection import connection_structure as _structure

        self._connection_structure = _structure(connection_structure, self._connection_bundle)
        self._index_base = _index_base(index_base)
        check_frame_indices(frame_name, self._bundle, self._index_base, self.index_names, "connection coefficient")

    @property
    def connection_name(self) -> str:
        return self._connection_name

    @property
    def frame_name(self) -> str:
        return self._frame_name

    @property
    def bundle(self) -> Bundle:
        """The frame's bundle (identity)."""
        return self._bundle

    @property
    def connection_bundle(self) -> Bundle:
        return self._connection_bundle

    @property
    def connection_structure(self):
        """The connection's structure (an algebroid carrier, or ``None``)."""
        return self._connection_structure

    @property
    def frame_identity(self):
        """``(frame name, bundle, index base)`` — read by :meth:`Frame.owns`."""
        return (self._frame_name, self._bundle, stored_index_base(self))

    def of_connection(self, conn) -> bool:
        """``Γ`` of THIS connection (name and bundle)."""
        return _of_connection(self, conn)

    @property
    def upper(self) -> str:
        return self._upper

    @property
    def lower(self) -> Tuple[str, str]:
        return (self._first, self._second)

    @property
    def degree(self) -> Degree:
        return Degree.const(0)

    def _key(self) -> Any:
        return (
            self._connection_name,
            self._frame_name,
            self._upper,
            self._first,
            self._second,
            self._bundle,
            self._connection_bundle,
            self._connection_structure,
            stored_index_base(self),
        )

    def _repr_inner(self) -> str:
        base = f"Γ^{self._upper}_{self._first}{self._second}"
        if self._connection_name == "∇" and self._frame_name == "e":
            return base
        return f"Γ({self._connection_name},{self._frame_name})" + base[1:]

    def _restored(self) -> None:
        from jacopy.central.objects.frame import restored_on_frame

        restored_on_frame(self)

    @property
    def index_names(self) -> Tuple[str, ...]:
        return (self._upper, self._first, self._second)

    def substitute_atom(self, dummy: Expr, target: Expr) -> Expr:
        from jacopy.central.objects.frame import substituted_index_names

        if self == dummy:
            return target
        renamed = substituted_index_names(
            self.index_names, dummy, target
        )
        if renamed is None:
            return self
        return ConnectionCoefficient(
            self._connection_name, self._frame_name, *renamed,
            bundle=self._bundle, connection_bundle=self._connection_bundle,
            connection_structure=self._connection_structure, index_base=stored_index_base(self),
        )


def connection_coefficient(
    conn: Connection,
    fr: Frame,
    upper: IndexLike,
    first: IndexLike,
    second: IndexLike,
) -> ConnectionCoefficient:
    """``Γ^a_{bc}`` of the connection on the frame."""
    if not isinstance(conn, Connection):
        raise TypeError("connection_coefficient expects a Connection")
    if not isinstance(fr, Frame):
        raise TypeError("connection_coefficient expects a Frame")
    return ConnectionCoefficient(
        conn.name,
        fr.name,
        frame_index_str(upper),
        frame_index_str(first),
        frame_index_str(second),
        bundle=fr.bundle,
        connection_bundle=conn.bundle,
        connection_structure=conn.structure,
        index_base=fr.index_base,
    )


class ConnectionForm(Atom):
    """``ω^a_b`` — the connection 1-form on a frame (degree 1), defined
    by its evaluation ``ω^a_b(X) := ⟨e^a, ∇_X e_b⟩``."""

    __slots__ = ("_connection_name", "_frame_name", "_upper", "_lower", "_bundle", "_connection_bundle",
                 "_connection_structure", "_index_base")

    #: Alternation certificate (``admits_alternation``): ω^a_b is a
    #: 1-form — one slot, so trivially alternating; its tensoriality
    #: (∇_{hX} = h∇_X) is certified separately in ``modified.py``.
    #: Without it wedges of connection forms evaluated plain-
    #: multilinearly (completeness).
    alternating_values = True

    def __init__(
        self,
        connection_name: str,
        frame_name: str,
        upper: str,
        lower: str,
        *,
        bundle: Optional[Bundle] = None,
        connection_bundle: Optional[Bundle] = None,
        connection_structure=None,
        index_base: Optional[int] = None,
    ) -> None:
        self._connection_name = connection_name
        self._frame_name = frame_name
        self._upper = frame_index_str(upper)
        self._lower = frame_index_str(lower)
        # identity (T2b L4-2): frame (name, bundle, index base) and connection (name, bundle)
        self._bundle = _bundle_or_tm(bundle)
        self._connection_bundle = _bundle_or_tm(connection_bundle)
        # the connection's structure (an E-connection's algebroid carrier;
        # K-SAG F25-5 lane R T5-R1, KS-4)
        from jacopy.central.objects.connection import connection_structure as _structure

        self._connection_structure = _structure(connection_structure, self._connection_bundle)
        self._index_base = _index_base(index_base)
        check_frame_indices(frame_name, self._bundle, self._index_base, self.index_names, "connection 1-form")

    @property
    def connection_name(self) -> str:
        return self._connection_name

    @property
    def frame_name(self) -> str:
        return self._frame_name

    @property
    def bundle(self) -> Bundle:
        """The frame's bundle (identity; ω^a_b is an E-1-form on it)."""
        return self._bundle

    @property
    def connection_bundle(self) -> Bundle:
        return self._connection_bundle

    @property
    def connection_structure(self):
        """The connection's structure (an algebroid carrier, or ``None``)."""
        return self._connection_structure

    @property
    def frame_identity(self):
        """``(frame name, bundle, index base)`` — read by :meth:`Frame.owns`."""
        return (self._frame_name, self._bundle, stored_index_base(self))

    def of_connection(self, conn) -> bool:
        """``ω`` of THIS connection (name and bundle)."""
        return _of_connection(self, conn)

    @property
    def upper(self) -> str:
        return self._upper

    @property
    def lower(self) -> str:
        return self._lower

    @property
    def degree(self) -> Degree:
        return Degree.const(1)

    def _key(self) -> Any:
        return (
            self._connection_name,
            self._frame_name,
            self._upper,
            self._lower,
            self._bundle,
            self._connection_bundle,
            self._connection_structure,
            stored_index_base(self),
        )

    def _repr_inner(self) -> str:
        return f"ω^{self._upper}_{self._lower}"

    def _restored(self) -> None:
        from jacopy.central.objects.frame import restored_on_frame

        restored_on_frame(self)

    @property
    def index_names(self) -> Tuple[str, ...]:
        return (self._upper, self._lower)

    def substitute_atom(self, dummy: Expr, target: Expr) -> Expr:
        from jacopy.central.objects.frame import substituted_index_names

        if self == dummy:
            return target
        renamed = substituted_index_names(
            self.index_names, dummy, target
        )
        if renamed is None:
            return self
        return ConnectionForm(
            self._connection_name, self._frame_name, *renamed,
            bundle=self._bundle, connection_bundle=self._connection_bundle,
            connection_structure=self._connection_structure, index_base=stored_index_base(self),
        )


def check_bound_index(bound: str, *labels: IndexLike) -> None:
    """Refuse a bound (summation) index name that collides with a free
    index label — the one shared guard of the indexed-sum provers."""
    for label in labels:
        if frame_index_str(label) == bound:
            raise ValueError(
                f"bound index {bound!r} collides with a free index; "
                "pass a different `bound` name"
            )


def bound_index_label(bound: Optional[str], *labels: IndexLike, on_capture: str = "raise") -> str:
    """THE bound (summation) index label of a library index sum whose free
    indices are ``labels``: ``None`` a fresh label, an explicit one checked
    against capture (:func:`jacopy.core.binding.binder_label`; a free ``s``
    of the caller is no reason to refuse the formula, K-SAG F25-4 lanes R
    and D). ``on_capture="fresh"``: a colliding PREFERRED label is replaced
    by a fresh one (α-equivalent) instead of refused. The one helper of the
    frame-component builders."""
    from jacopy.core.binding import binder_label

    return binder_label(bound, tuple(frame_index_str(x) for x in labels), on_capture=on_capture)


def connection_form(
    conn: Connection, fr: Frame, upper: IndexLike, lower: IndexLike
) -> ConnectionForm:
    """``ω^a_b`` of the connection on the frame."""
    if not isinstance(conn, Connection):
        raise TypeError("connection_form expects a Connection")
    if not isinstance(fr, Frame):
        raise TypeError("connection_form expects a Frame")
    return ConnectionForm(
        conn.name, fr.name, frame_index_str(upper), frame_index_str(lower),
        bundle=fr.bundle, connection_bundle=conn.bundle, connection_structure=conn.structure,
        index_base=fr.index_base,
    )


# --------------------------------------------------------------------- #
# Definitional rules                                                     #
# --------------------------------------------------------------------- #


def _is_frame_covariant(node: Expr, alpha: CoframeField):
    """``(conn_name, conn_bundle, conn_structure, b, c)`` for ``∇_{e_b} e_c`` on the
    coframe's frame (THE frame identity test, :meth:`Frame.owns`), else
    ``None``."""
    if not (isinstance(node, Act) and isinstance(node.op, CovariantOp)):
        return None
    direction = node.op.vector
    arg = node.arg
    if not (
        isinstance(direction, FrameField) and isinstance(arg, FrameField)
    ):
        return None
    fr = _frame_of(alpha)
    if not all(fr.owns(leg) for leg in (direction, arg)):
        return None
    return node.op.connection_name, node.op.bundle, node.op.structure, direction.index, arg.index


def _frame_of(alpha: CoframeField) -> Frame:
    """The frame dual to the coframe field's coframe (its name, bundle AND index base)."""
    return frame_of(alpha)


class FrameConnectionCoefficientDefinition(Definition):
    """``⟨e^a, ∇_{e_b} e_c⟩ → Γ^a_{bc}`` — the definition of the
    connection coefficient (the frame extraction pattern)."""

    name = "connection coefficient: ⟨e^a, ∇_{e_b} e_c⟩ = Γ^a_bc"
    anchor = Pairing

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr)

    def _matches_shape(self, expr: Expr) -> bool:
        if not isinstance(expr, Pairing):
            return False
        if not isinstance(expr.alpha, CoframeField):
            return False
        return _is_frame_covariant(expr.X, expr.alpha) is not None

    def rewrite(self, expr: Expr) -> Expr:
        alpha = expr.alpha
        conn_name, conn_bundle, conn_structure, b, c = _is_frame_covariant(expr.X, alpha)
        return ConnectionCoefficient(
            conn_name, alpha.base_name, alpha.index, b, c,
            bundle=alpha.bundle, connection_bundle=conn_bundle, connection_structure=conn_structure,
            index_base=alpha.index_base,
        )


class ConnectionFormEvaluationDefinition(Definition):
    """``⟨ω^a_b, X⟩ → ⟨e^a, ∇_X e_b⟩`` — the defining evaluation of the
    connection 1-form (constructed per connection/frame pair so the
    rewrite can rebuild ``∇`` and the coframe). Bundle-agnostic: on an
    algebroid frame it is the E-connection 1-form of ADM (3.38)."""

    anchor = Pairing
    source = cite("DereliDogan2023", "Eq. (2.12); Eq. (3.38) on an E-frame")

    def __init__(self, conn: Connection, fr: Frame) -> None:
        if not isinstance(conn, Connection):
            raise TypeError(
                "ConnectionFormEvaluationDefinition expects a Connection"
            )
        if not isinstance(fr, Frame):
            raise TypeError(
                "ConnectionFormEvaluationDefinition expects a Frame"
            )
        self._conn = conn
        self._frame = fr
        self.name = (
            f"connection form ({conn.name}, {fr.name}): "
            "⟨ω^a_b, X⟩ = ⟨e^a, ∇_X e_b⟩"
        )

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr)

    def _matches_shape(self, expr: Expr) -> bool:
        return (
            isinstance(expr, Pairing)
            and isinstance(expr.alpha, ConnectionForm)
            and expr.alpha.of_connection(self._conn)  # name AND bundle (T2b L4-2)
            and self._frame.owns(expr.alpha)  # THE frame identity test
        )

    def rewrite(self, expr: Expr) -> Expr:
        omega = expr.alpha
        return Pairing(
            self._frame.dual().field(omega.upper),
            self._conn(expr.X, self._frame.field(omega.lower)),
        )


#: Shapes a coframe pairing may be split over (extraction-eligible).
def _scalar_core_split(term: Expr, registry=None, *, passes):
    """``(sign, scalars, core)`` — strip a sign and the certainly-
    scalar factors; ``core`` is the single non-scalar factor (or the
    whole term). ``passes``: what a pulled factor passes outside ``term``
    (the coframe of ``⟨e^a, f·V⟩``; MERGE-F26-OC fix round 2, item 1)."""
    from jacopy.central.calculus.scalars import is_pullable_scalar

    sign = False
    core = term
    if isinstance(core, Neg):
        sign = True
        core = core.arg
    if isinstance(core, Product) and len(core.children) >= 2:
        scalars = [
            c for c in core.children if is_pullable_scalar(c, registry, passes=passes)
        ]
        rest = [
            c
            for c in core.children
            if not is_pullable_scalar(c, registry, passes=passes)
        ]
        if len(rest) == 1:
            return sign, scalars, rest[0]
        return sign, [], core
    return sign, [], core


def _eligible(term: Expr, alpha: CoframeField) -> bool:
    from jacopy.core.indexed_sum import IndexedSum

    _, _, core = _scalar_core_split(term, passes=())  # a shape read of the summand: nothing is moved
    if isinstance(core, IndexedSum):
        return True
    if isinstance(core, FrameField):
        return _frame_of(alpha).owns(core)
    if isinstance(core, LieBracketVF):
        return isinstance(core.X, FrameField) and isinstance(
            core.Y, FrameField
        )
    return _is_frame_covariant(core, alpha) is not None


class FramePairingScalarDefinition(Definition):
    """``⟨e^a, f·V⟩ → f·⟨e^a, V⟩`` — ``C^∞``-linearity of the pairing
    in the vector slot, GUARDED to extraction-eligible cores (so it
    cannot ping-pong with the pairing-collection phase: after pulling,
    the pairing extracts to an atom and the collector has nothing to
    regroup)."""

    name = "frame pairing scalar: ⟨e^a, f·V⟩ = f·⟨e^a, V⟩ (eligible core)"
    anchor = Pairing

    def __init__(self, registry: Optional[PropertyRegistry] = None) -> None:
        self._registry = registry

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr, getattr(self, "_registry", getattr(self, "_r", None)))

    def _matches_shape(self, expr: Expr) -> bool:
        if not isinstance(expr, Pairing):
            return False
        if not isinstance(expr.alpha, CoframeField):
            return False
        sign, scalars, core = _scalar_core_split(expr.X, self._registry, passes=(expr.alpha,))
        return bool(scalars or sign) and _eligible(core, expr.alpha)

    def requirements(self, expr: Expr):
        """A factor pulled out of the vector slot may move, commutes with the
        factors of the slot written before it, and passes the coframe written
        before the slot (``⟨e^a, f·V⟩``: THE written order of an evaluation,
        form first; K-SAG F26-KO r4 M-2, r5 item 1). A sign moves nothing."""
        from jacopy.central.calculus.scalars import pull_requirements

        if not isinstance(expr, Pairing):
            return ()
        _, scalars, _ = _scalar_core_split(expr.X, self._registry, passes=(expr.alpha,))
        if not scalars:
            return ()
        slot = expr.X.arg if isinstance(expr.X, Neg) else expr.X
        return pull_requirements(slot, scalars, registry=self._registry, passes=(expr.alpha,), module=True)

    def rewrite(self, expr: Expr) -> Expr:
        sign, scalars, core = _scalar_core_split(expr.X, self._registry, passes=(expr.alpha,))
        out: Expr = Pairing(expr.alpha, core)
        if scalars:
            out = Product(*scalars, out)
        return Neg(out) if sign else out


class FramePairingSplitDefinition(Definition):
    """``⟨e^a, Σ tᵢ⟩ → Σ ⟨e^a, tᵢ⟩`` — GUARDED: only when a summand is
    extraction-eligible (frame field, frame bracket, or frame
    covariant derivative). The guard is what keeps this from
    ping-ponging with the pairing-collection phase of ``simplify``:
    once the eligible summands are extracted, the leftovers regroup
    and the split stays quiet."""

    name = "frame pairing split: ⟨e^a, Σtᵢ⟩ = Σ⟨e^a, tᵢ⟩ (eligible summand)"
    anchor = Pairing

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr)

    def _matches_shape(self, expr: Expr) -> bool:
        if not isinstance(expr, Pairing):
            return False
        if not isinstance(expr.alpha, CoframeField):
            return False
        if not isinstance(expr.X, Sum):
            return False
        return any(_eligible(t, expr.alpha) for t in expr.X.children)

    def rewrite(self, expr: Expr) -> Expr:
        return Sum(
            *(Pairing(expr.alpha, t) for t in expr.X.children)
        )


# --------------------------------------------------------------------- #
# Theorems                                                               #
# --------------------------------------------------------------------- #


def _engine(registry: Optional[PropertyRegistry], conn=None, fr=None):
    from jacopy.packages.metric_affine.metric_affine_expansion import metric_affine_engine

    engine = metric_affine_engine(registry=registry)
    if conn is not None and fr is not None:
        engine.register(ConnectionFormEvaluationDefinition(conn, fr))
    return engine


@prover()
def prove_torsion_components(
    conn: Connection,
    fr: Frame,
    upper: IndexLike,
    b: IndexLike,
    c: IndexLike,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> ProofResult:
    """``⟨e^a, T(e_b, e_c)⟩ = Γ^a_{bc} − Γ^a_{cb} − γ^a_{bc}`` — the
    torsion components on the frame."""
    e_up = fr.dual().field(upper)
    lhs = Pairing(e_up, torsion(conn, fr.field(b), fr.field(c)))
    rhs = Sum(
        connection_coefficient(conn, fr, upper, b, c),
        Neg(connection_coefficient(conn, fr, upper, c, b)),
        Neg(anholonomy_coefficient(fr, upper, b, c)),
    )
    return _kernel_prove(lhs, rhs, method=ExpandAndSimplify(), registry=registry, engine=_engine(registry))


@prover()
def prove_connection_form_on_frame(
    conn: Connection,
    fr: Frame,
    upper: IndexLike,
    lower: IndexLike,
    at: IndexLike,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> ProofResult:
    """``ω^a_b(e_c) = Γ^a_{cb}`` — the connection form evaluated on
    the frame yields the coefficients."""
    lhs = Pairing(connection_form(conn, fr, upper, lower), fr.field(at))
    rhs = connection_coefficient(conn, fr, upper, at, lower)
    return _kernel_prove(lhs, rhs, method=ExpandAndSimplify(), registry=registry, engine=_engine(registry, conn, fr))


@prover()
def prove_cartan_first_structure(
    conn: Connection,
    fr: Frame,
    upper: IndexLike,
    b: IndexLike,
    c: IndexLike,
    *,
    bound: Optional[str] = None,
    registry: Optional[PropertyRegistry] = None,
) -> ProofResult:
    """The first Cartan structure equation with the GENUINE indexed
    wedge sum, evaluated on frame arguments:

    ``⟨e^a, T(e_b,e_c)⟩ = de^a(e_b,e_c) + (Σ_s ω^a_s ∧ e^s)(e_b,e_c)``

    The proof drives the whole IndexedSum/Wedge layer: evaluation pushes into the
    indexed sum, the wedge expands by the determinant convention, the
    coframe pairings become Kronecker deltas, and the bound index
    contracts onto the connection coefficients — meeting the torsion
    components from the left-hand side. ``bound`` names the bound
    index (must not collide with ``a, b, c``).
    """
    from jacopy.core.indexed_sum import IndexedSum
    from jacopy.core.wedge import Wedge
    from jacopy.central.objects.frame import FrameIndex

    bound = bound_index_label(bound, upper, b, c)
    e_up = fr.dual().field(upper)
    eb, ec = fr.field(b), fr.field(c)
    dummy = FrameIndex(bound)
    wedge_sum = IndexedSum(
        dummy,
        fr,
        Wedge(
            connection_form(conn, fr, upper, bound),
            fr.dual().field(bound),
        ),
    )
    lhs = Pairing(e_up, torsion(conn, eb, ec))
    rhs = Sum(
        MultiEval(d(e_up), eb, ec, alternating=True, slot_kind="vector"),
        MultiEval(wedge_sum, eb, ec, alternating=True, slot_kind="vector"),
    )
    return _kernel_prove(lhs, rhs, method=ExpandAndSimplify(), registry=registry, engine=_engine(registry, conn, fr))


def _decomposed_engine(conn: Connection, fr: Frame, registry):
    from jacopy.packages.metric_affine.metric_affine_expansion import metric_affine_engine

    engine = metric_affine_engine(
        registry=registry, decompositions=((conn, fr),)
    )
    engine.register(ConnectionFormEvaluationDefinition(conn, fr))
    return engine


def curvature_component_formula(
    conn: Connection,
    fr: Frame,
    a: IndexLike,
    b: IndexLike,
    c: IndexLike,
    d: IndexLike,
    *,
    bound: Optional[str] = None,
) -> Expr:
    """The classical component formula

    ``R^a_{bcd} = e_c(Γ^a_db) − e_d(Γ^a_cb)
                + Σ_s Γ^a_cs Γ^s_db − Σ_s Γ^a_ds Γ^s_cb
                − Σ_s Γ^a_sb γ^s_cd``

    (anholonomic frame; the γ term is the frame correction). The bound
    label never captures a free index (THE binding service
    :func:`jacopy.core.binding.binder_label`): ``None`` or a colliding
    preferred label gives a fresh one (α-equivalent)."""
    from jacopy.core.indexed_sum import IndexedSum
    from jacopy.central.objects.frame import FrameIndex

    G = lambda u, m, n: connection_coefficient(conn, fr, u, m, n)  # identity: frame + connection bundles
    s = bound_index_label(bound, a, b, c, d, on_capture="fresh")
    dummy = FrameIndex(s)
    return Sum(
        Act(fr.field(c), G(a, d, b)),
        Neg(Act(fr.field(d), G(a, c, b))),
        IndexedSum(dummy, fr, Product(G(a, c, s), G(s, d, b))),
        Neg(IndexedSum(dummy, fr, Product(G(a, d, s), G(s, c, b)))),
        Neg(
            IndexedSum(
                dummy,
                fr,
                Product(
                    G(a, s, b),
                    anholonomy_coefficient(fr, s, c, d),
                ),
            )
        ),
    )


@prover()
def prove_curvature_components(
    conn: Connection,
    fr: Frame,
    a: IndexLike,
    b: IndexLike,
    c: IndexLike,
    d: IndexLike,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> ProofResult:
    """``⟨e^a, R(e_c, e_d) e_b⟩ =`` the classical component formula —
    requires the frame-decomposition axioms (the ΓΓ terms come from
    decomposing the inner covariant derivative)."""
    lhs = Pairing(
        fr.dual().field(a),
        curvature(conn, fr.field(c), fr.field(d), fr.field(b)),
    )
    return _kernel_prove(lhs, curvature_component_formula(conn, fr, a, b, c, d), method=ExpandAndSimplify(), registry=registry, engine=_decomposed_engine(conn, fr, registry))


@prover()
def prove_cartan_second_structure(
    conn: Connection,
    fr: Frame,
    a: IndexLike,
    b: IndexLike,
    c: IndexLike,
    d: IndexLike,
    *,
    bound: Optional[str] = None,
    registry: Optional[PropertyRegistry] = None,
) -> ProofResult:
    """The second Cartan structure equation, frame-evaluated with the
    genuine indexed wedge sum:

    ``⟨e^a, R(e_c,e_d)e_b⟩ = (dω^a_b + Σ_s ω^a_s ∧ ω^s_b)(e_c, e_d)``

    Needs the frame-decomposition axioms (the ω∧ω evaluation and the
    curvature expansion meet in the ΓΓ component form); nested sums
    α-convert on capture automatically.
    """
    from jacopy.core.indexed_sum import IndexedSum
    from jacopy.core.wedge import Wedge
    from jacopy.central.objects.frame import FrameIndex
    from jacopy.central.tangent.exterior import d as exterior_d

    bound = bound_index_label(bound, a, b, c, d)
    lhs = Pairing(
        fr.dual().field(a),
        curvature(conn, fr.field(c), fr.field(d), fr.field(b)),
    )
    dummy = FrameIndex(bound)
    rhs = Sum(
        MultiEval(
            exterior_d(connection_form(conn, fr, a, b)),
            fr.field(c),
            fr.field(d),
            alternating=True,
            slot_kind="vector",
        ),
        MultiEval(
            IndexedSum(
                dummy,
                fr,
                Wedge(
                    connection_form(conn, fr, a, bound),
                    connection_form(conn, fr, bound, b),
                ),
            ),
            fr.field(c),
            fr.field(d),
            alternating=True,
            slot_kind="vector",
        ),
    )
    return _kernel_prove(lhs, rhs, method=ExpandAndSimplify(), registry=registry, engine=_decomposed_engine(conn, fr, registry))


def ricci_component(
    conn: Connection,
    fr: Frame,
    b: IndexLike,
    d: IndexLike,
    *,
    bound: Optional[str] = None,
) -> Expr:
    """``Ric_{bd} := Σ_s ⟨e^s, R(e_s, e_b) e_d⟩`` — the trace of the
    curvature over its first slot (the canonical definition). ``bound``
    omitted: a fresh label free in ``b``, ``d``
    (:func:`jacopy.core.binding.binder_label`); an explicit colliding one
    is refused."""
    from jacopy.core.indexed_sum import IndexedSum
    from jacopy.central.objects.frame import FrameIndex

    if bound is not None:
        check_bound_index(bound, b, d)
    bound = bound_index_label(bound, b, d)
    dummy = FrameIndex(bound)
    return IndexedSum(
        dummy,
        fr,
        Pairing(
            fr.dual().field(bound),
            curvature(
                conn, fr.field(bound), fr.field(b), fr.field(d)
            ),
        ),
    )


@prover()
def prove_ricci_components(
    conn: Connection,
    fr: Frame,
    b: IndexLike,
    d: IndexLike,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> ProofResult:
    """``Ric_{bd} = Σ_s [ e_s(Γ^s_bd) − e_b(Γ^s_sd) + Σ_t Γ^s_st Γ^t_bd
    − Σ_t Γ^s_bt Γ^t_sd − Σ_t Γ^s_td γ^t_sb ]`` — the trace of the
    component formula (nested sums; shadowing and capture handled by
    the α-machinery)."""
    from jacopy.core.indexed_sum import IndexedSum
    from jacopy.central.objects.frame import FrameIndex

    # both bound labels fresh for the caller's free b, d (never a fixed
    # "s" / "t" that would capture them; K-SAG F25G3 K4X-F M-2)
    s = bound_index_label(None, b, d)
    dummy = FrameIndex(s)
    body = curvature_component_formula(conn, fr, s, d, s, b)
    rhs = IndexedSum(dummy, fr, body)
    return _kernel_prove(ricci_component(conn, fr, b, d), rhs, method=ExpandAndSimplify(), registry=registry, engine=_decomposed_engine(conn, fr, registry))


def ricci_scalar(
    conn: Connection,
    fr: Frame,
    g,
    *,
    bounds: Tuple[str, str, str] = ("s", "t", "u"),
) -> Expr:
    """``R := Σ_s Σ_t g^{st} · Ric_{st}`` — the Ricci scalar as its
    canonical contraction (``bounds``: the three bound names — outer
    two for the metric contraction, inner one for the Ricci trace)."""
    from jacopy.core.indexed_sum import IndexedSum
    from jacopy.central.objects.frame import FrameIndex
    from jacopy.packages.metric_affine.metric import (
        Metric,
        inverse_metric_component,
    )

    from jacopy.packages.metric_affine.metric import as_metric_context

    g = as_metric_context(g)
    s, t, u = bounds
    if len({s, t, u}) != 3:
        raise ValueError("the three bound names must be distinct")
    return IndexedSum(
        FrameIndex(s),
        fr,
        IndexedSum(
            FrameIndex(t),
            fr,
            Product(
                inverse_metric_component(g, fr, s, t),
                ricci_component(conn, fr, s, t, bound=u),
            ),
        ),
    )


def einstein_component(
    conn: Connection,
    fr: Frame,
    g,
    b: IndexLike,
    d: IndexLike,
) -> Expr:
    """``G_{bd} := Ric_{bd} − ½·R·g(e_b, e_d)`` — the Einstein tensor
    components (canonical definition; trace identities like
    ``G^a_a = (1 − n/2)·R`` need the symbolic dimension ``n`` and are
    deliberately out of scope here)."""
    from jacopy.core.expr import Rational
    from jacopy.packages.metric_affine.metric import Metric

    from jacopy.packages.metric_affine.metric import as_metric_context

    g = as_metric_context(g)
    return Sum(
        ricci_component(conn, fr, b, d),
        Neg(
            Product(
                Rational(1, 2),
                ricci_scalar(conn, fr, g),
                g(fr.field(b), fr.field(d)),
            )
        ),
    )


@prover()
def prove_ricci_scalar_components(
    conn: Connection,
    fr: Frame,
    g,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> ProofResult:
    """The Ricci scalar unfolds to the ``Γ``-component form:
    ``R = Σ_s Σ_t g^{st} · Σ_u [component-formula trace]`` — the
    triple-sum computation, mechanical end to end."""
    from jacopy.core.indexed_sum import IndexedSum
    from jacopy.central.objects.frame import FrameIndex
    from jacopy.packages.metric_affine.metric import (
        inverse_metric_component,
    )

    rhs = IndexedSum(
        FrameIndex("s"),
        fr,
        IndexedSum(
            FrameIndex("t"),
            fr,
            Product(
                inverse_metric_component(g, fr, "s", "t"),
                IndexedSum(
                    FrameIndex("u"),
                    fr,
                    curvature_component_formula(
                        conn, fr, "u", "t", "u", "s", bound="v"
                    ),
                ),
            ),
        ),
    )
    return _kernel_prove(ricci_scalar(conn, fr, g), rhs, method=ExpandAndSimplify(), registry=registry, engine=_decomposed_engine(conn, fr, registry))


@prover()
def prove_cartan_first_evaluated(
    conn: Connection,
    fr: Frame,
    upper: IndexLike,
    b: IndexLike,
    c: IndexLike,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> ProofResult:
    """The first Cartan structure equation, frame-evaluated:

    ``⟨e^a, T(e_b,e_c)⟩ = de^a(e_b,e_c) + ω^a_c(e_b) − ω^a_b(e_c)``

    (the ``Σ_d ω^a_d ∧ e^d`` wedge term evaluated against the frame
    collapses to the two ω-values; the form-valued equation itself is
    in the IndexedSum/Wedge layer). Everything mechanical: torsion expansion, Palais on
    ``de^a``, the coefficient extractions, γ-cancellation.
    """
    e_up = fr.dual().field(upper)
    eb, ec = fr.field(b), fr.field(c)
    lhs = Pairing(e_up, torsion(conn, eb, ec))
    rhs = Sum(
        MultiEval(d(e_up), eb, ec, alternating=True, slot_kind="vector"),
        Pairing(connection_form(conn, fr, upper, c), eb),
        Neg(Pairing(connection_form(conn, fr, upper, b), ec)),
    )
    return _kernel_prove(lhs, rhs, method=ExpandAndSimplify(), registry=registry, engine=_engine(registry, conn, fr))
