"""
Connection ``∇`` and its action on a (q, r)-type tensor.

An affine connection ``∇`` yields, for a vector field ``X``, the
**covariant derivative** ``∇_X``. It maps a (q, r)-tensor to a tensor
of the same type — the type/degree is **preserved** (``∇_X`` has
degree 0). Special cases:

* ``∇_X f = X(f)`` (function; scalar → scalar),
* ``∇_X Y`` (vector → vector),
* ``∇_X ω`` (1-form → 1-form),
* Leibniz: ``∇_X(f·T) = X(f)·T + f·∇_X T``.

Implementation: :class:`CovariantOp` (``∇_X``) is a
:class:`~jacopy.algebra.derivation.Derivation` (degree 0), so the node
``∇_X T = Act(∇_X, T)`` keeps degree ``|T|``. :class:`Connection`
itself is a context (like a Bundle), not an Expr; it produces the
``∇_X`` operator and the ``∇_X T`` node. Type preservation on tensors
outside the form grading is tracked by
:func:`~jacopy.central.objects.tensor.signature_of`, which maps
``Act(∇_X, T)`` to the signature of ``T``.

**Only the degree/type algebra is encoded at this layer**
(``|∇_X T| = |T|``, signature preserved); NONE of the covariant
derivative's *computational* (rewrite) rules are active yet.
Specifically:

* ``∇_X f = X(f)`` (anchor / directional derivative) — the node is
  built but does not expand,
* Leibniz ``∇_X(f·T) = X(f)·T + f·∇_X T`` — since ``∇_X`` is a
  Derivation, :mod:`jacopy.algorithms.product_rule` CAN apply to it,
  but the purified :func:`~jacopy.proof.expansion.default_engine` does
  not yet *invoke* that rule (it contains only ``ActOverSumOp``),
* ``∇_X e_b = ω^a_b(X) e_a`` (connection 1-forms / Christoffel data)
  and the full action on a (q, r)-tensor
  ``(∇_X T)(…) = X(T(…)) − Σ T(…, ∇_X e_i, …)``.

These expansion rules (definitions) live alongside d/L in
the engine layer; torsion/curvature/non-metricity and the total
covariant derivative ``∇T`` ((q, r) → (q, r+1)) come with the
metric-affine package.

**Central-code view.** On ``TM`` this is the ordinary affine
connection; for a general bundle ``E`` it is an ``E``-connection
(``∇_u: Γ(E) → Γ(E)``, with the anchor ``ρ_E`` supplying the function
action).
"""

from __future__ import annotations
from jacopy.core.expr import slots_reduce_ex
from jacopy.core.trust import same_bundle as _same_bundle_id

from typing import Any, Optional

from jacopy.algebra.derivation import Act, Derivation
from jacopy.core.expr import Expr
from jacopy.central.objects.bundle import Bundle, TM


class CovariantOp(Derivation):
    """``∇_X`` — covariant-derivative operator in the direction ``X``
    (degree 0).

    Parameters
    ----------
    connection_name
        Name of the owning connection (display + identity).
    X
        Direction of differentiation (a vector field).
    bundle
        Bundle of the owning connection; part of the operator's
        identity so that same-named connections on different bundles
        yield distinct operators. Defaults to :data:`TM`.
    name
        Optional display name; defaults to ``"∇_X"``.
    structure
        The algebroid CARRIER an E-connection is a connection of (its
        anchor supplies the function action ``∇_u f = ρ(u)(f)``), or
        ``None`` (a connection identified by name and bundle only — every
        affine / TM connection). Part of the identity: two algebroids on one
        bundle with different anchors have different E-connections
        (K-SAG F25-5 lane R, T5-R1 / F25G4 T2b K-N6, KS-4).
    """

    __slots__ = ("_connection_name", "_vector", "_bundle", "_structure")
    linear_edges = ((0, "any"),)

    #: Parametric operator: (connection, X, bundle) is the identity, the name only displays it (K1-16).
    display_name_is_identity = False

    def __init__(
        self,
        connection_name: str,
        X: Expr,
        *,
        bundle: Optional[Bundle] = None,
        name: Optional[str] = None,
        structure=None,
    ) -> None:
        if not isinstance(X, Expr):
            raise TypeError("CovariantOp requires an Expr direction vector")
        if bundle is not None and not isinstance(bundle, Bundle):
            raise TypeError("bundle must be a Bundle instance")
        super().__init__(connection_name or "∇", degree=0)
        self._init_display(name, f"{connection_name}_{X._repr_inner()}")
        self._connection_name = connection_name
        self._vector = X
        self._bundle = bundle if bundle is not None else TM
        self._structure = connection_structure(structure, self._bundle)

    @property
    def vector(self) -> Expr:
        return self._vector

    @property
    def connection_name(self) -> str:
        return self._connection_name

    @property
    def bundle(self) -> Bundle:
        return self._bundle

    @property
    def structure(self):
        """The algebroid carrier of an E-connection, or ``None``."""
        return self._structure

    #: a derivation: nothing of ``∇_X`` is written before its operand (lead decision A)
    written_before_operand = ()

    @property
    def rewritable_slots(self):
        """Slot protocol: rules fire on the direction —
        e.g. the bracket module structure inside ``∇_{[fX,Y]}``."""
        return (self._vector,)

    def with_slots(self, X: Expr) -> "CovariantOp":
        from jacopy.core.fields import rebuilt_as  # noqa: WPS433 - THE class-keeping rebuild

        from jacopy.core.fields import rebuilt_display_name

        return rebuilt_as(self, CovariantOp(
            self._connection_name, X, bundle=self._bundle, name=rebuilt_display_name(self, (X,)),
            structure=self._structure,
        ))

    def _key(self) -> Any:
        return (
            self._degree,
            self._connection_name,
            self._vector,
            self._bundle,
            self._structure,
        )


def connection_structure(structure, bundle: Bundle):
    """THE normalization of a connection's structure field: ``None``, or
    the :class:`~jacopy.central.algebroid.context.AlgebroidCarrier` of the
    algebroid (an ``Algebroid`` is reduced to its carrier: the declarations
    are hypotheses, not identity) whose bundle is ``bundle``. The tangent
    algebroid's connection IS the ordinary affine connection (the
    reduction is literal): ``None``."""
    if structure is None:
        return None
    from jacopy.central.algebroid.context import Algebroid, AlgebroidCarrier
    from jacopy.core.trust import is_tangent_bundle

    if isinstance(structure, Algebroid):
        structure = Algebroid.carrier.fget(structure)
    if not isinstance(structure, AlgebroidCarrier):
        raise TypeError(f"a connection's structure is an Algebroid (or its carrier); got {type(structure).__name__}")
    if not _same_bundle_id(structure.bundle, bundle):
        raise ValueError("a connection's structure must be an algebroid on the connection's bundle")
    return None if is_tangent_bundle(bundle) else structure


def same_connection_structure(a, b) -> bool:
    """THE structure comparison of two connection-bound nodes / connections
    (their ``structure`` fields: carriers, or ``None``)."""
    if a is None or b is None:
        return a is None and b is None
    return a == b


class Connection:
    """``∇`` — an affine connection.

    A context object (not an Expr). Produces the ``∇_X`` operator
    (:meth:`op`) and the covariant derivative ``∇_X T`` (call syntax).

    Parameters
    ----------
    name
        Display name; defaults to ``"∇"``.
    bundle
        Bundle the connection lives on; defaults to :data:`TM`.
    algebroid
        For an E-connection: the algebroid it is a connection OF (its anchor
        acts on functions, ``∇_u f = ρ(u)(f)``). Its carrier enters the
        identity, so two algebroids on one bundle have different
        E-connections (:func:`~jacopy.packages.metric_affine.e_connection.e_connection`
        passes it). ``None`` (default): a connection identified by name and
        bundle; the tangent algebroid's connection is the ordinary one.
    """

    __slots__ = ("_name", "_bundle", "_structure")
    __reduce_ex__ = slots_reduce_ex  # every pickle protocol (review K-65)

    def __init__(self, name: str = "∇", *, bundle: Optional[Bundle] = None, algebroid=None) -> None:
        if not isinstance(name, str) or not name:
            raise ValueError("Connection name must be a non-empty str")
        if bundle is not None and not isinstance(bundle, Bundle):
            raise TypeError("bundle must be a Bundle instance")
        if bundle is None and algebroid is not None:
            bundle = getattr(algebroid, "bundle", None)
        self._name = name
        self._bundle = bundle if bundle is not None else TM
        # an E-connection is a connection OF one algebroid (its anchor acts
        # on functions): bound to its carrier (KS-4; ``None`` otherwise)
        self._structure = connection_structure(algebroid, self._bundle)

    @property
    def name(self) -> str:
        return self._name

    @property
    def bundle(self) -> Bundle:
        return self._bundle

    @property
    def structure(self):
        """The algebroid carrier of an E-connection, or ``None``."""
        return self._structure

    def op(self, X: Expr) -> CovariantOp:
        """Build the operator ``∇_X`` (direction ``X``)."""
        return CovariantOp(self._name, X, bundle=self._bundle, structure=self._structure)

    def __call__(self, X: Expr, T: Expr) -> Act:
        """``∇_X T`` — covariant derivative along ``X`` (degree ``|T|``)."""
        if not isinstance(X, Expr) or not isinstance(T, Expr):
            raise TypeError("∇(X, T) arguments must be Expr")
        return Act(self.op(X), T)

    def owns(self, node) -> bool:
        """THE connection identity test: ``node`` is THIS connection's
        ``∇_X`` (a :class:`CovariantOp`) or a coefficient recorded on it
        (exposing ``connection_name`` and ``connection_bundle``: Γ, ω …) —
        the name AND the bundle, by the one identity-fields core
        (:func:`jacopy.core.order.same_identity`). A same-named connection
        of another bundle is another connection (K-SAG phase 2.5 lane K)."""
        from jacopy.core.order import same_identity

        if isinstance(node, CovariantOp):
            fields = (node.connection_name, node.bundle)
            structure = node.structure
        else:
            name = getattr(node, "connection_name", None) if isinstance(node, Expr) else None
            bundle = getattr(node, "connection_bundle", None)
            if not isinstance(name, str) or not isinstance(bundle, Bundle):
                return False
            fields = (name, bundle)
            structure = getattr(node, "connection_structure", None)
        if not same_connection_structure(self._structure, structure):
            return False
        if not isinstance(fields[1], Bundle):
            return False
        return same_identity((self._name, self._bundle), fields)

    def __eq__(self, other: object) -> bool:
        from jacopy.core.order import same_identity  # THE identity-fields core

        return (
            isinstance(other, Connection)
            and same_identity((self._name, self._bundle), (other._name, other._bundle))
            and same_connection_structure(self._structure, other._structure)
        )

    def __hash__(self) -> int:
        return hash((self._name, self._bundle, self._structure))

    def __repr__(self) -> str:
        of = "" if self._structure is None else f", algebroid={self._structure.name!r}"
        return f"Connection({self._name!r}, bundle={self._bundle!r}{of})"


def connection(name: str = "∇", *, bundle: Optional[Bundle] = None) -> Connection:
    """Create an affine connection ``∇``."""
    return Connection(name, bundle=bundle)


def covariant_derivative(conn: Connection, X: Expr, T: Expr) -> Act:
    """``∇_X T`` — readable call helper."""
    if not isinstance(conn, Connection):
        raise TypeError("covariant_derivative first argument must be a Connection")
    return conn(X, T)
