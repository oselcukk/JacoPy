"""
Torsion and curvature.

Canonical definitions (definition policy §1 — one
definition, everything else a theorem):

    T(X, Y)   := ∇_X Y − ∇_Y X − [X, Y],
    R(X, Y)Z  := ∇_X ∇_Y Z − ∇_Y ∇_X Z − ∇_{[X,Y]} Z.

Both are opaque section-valued atoms with an always-on definitional
expansion; the classical facts about them are THEOREMS proved from
the expansion:

* ``C^∞``-multilinearity in every slot (tensoriality) — the proofs
  drive the Leibniz terms against each other; the section-level
  bracket module structure
  (:class:`~jacopy.central.tangent.lie_bracket.LieBracketLeibnizDefinition`,
  itself a derived rule) supplies the ``[fX, Y]`` splits.
* Antisymmetry ``T(X,Y) = −T(Y,X)``, ``R(X,Y)Z = −R(Y,X)Z``.
* The difference tensor ``Δ(∇,∇')(X,Y) := ∇_X Y − ∇'_X Y`` is
  ``C^∞``-bilinear — no node needed, the statement is about the
  explicit difference (:func:`prove_connection_difference_tensorial`).
"""

from __future__ import annotations

from jacopy.core.trust import is_tangent_bundle

from typing import Any, Optional, Tuple

from jacopy.algebra.derivation import Act, Derivation
from jacopy.bibliography import cite
from jacopy.core.expr import Expr, Neg, Product, Sum
from jacopy.core.registry import PropertyRegistry
from jacopy.core.symbolic_degree import Degree
from jacopy.proof.chain import ProofChain
from jacopy.proof.expansion import Definition
from jacopy.proof.strategies import ExpandAndSimplify
from jacopy.central.objects.bundle import Bundle, TM, TangentBundle
from jacopy.central.objects.connection import Connection, connection_structure
from jacopy.central.tangent.lie_bracket import lie_bracket
from jacopy.proof.result import ProofResult, prove as _kernel_prove, prover


class Torsion(Derivation):
    """``T(X, Y)`` — the torsion of a connection, itself a section
    (degree-0 atom, wedge degree 1; slot protocol on ``X, Y``)."""

    __slots__ = ("_connection_name", "_bundle", "_X", "_Y", "_structure")
    linear_edges = ((0, "any"), (1, "any"))  # T(X, Y) = ∇_X Y − ∇_Y X − [X, Y] is a tensor: linear in X and Y

    #: Parametric operator: its parameters are the identity, the name only
    #: displays them (field contract, K1-16).
    display_name_is_identity = False

    def __init__(
        self,
        connection_name: str,
        X: Expr,
        Y: Expr,
        *,
        bundle: Optional[Bundle] = None,
        name: Optional[str] = None,
        structure=None,
    ) -> None:
        for s in (X, Y):
            if not isinstance(s, Expr):
                raise TypeError("Torsion requires Expr arguments")
        super().__init__("Torsion", degree=0)
        self._init_display(name, f"T({X._repr_inner()},{Y._repr_inner()})")
        self._connection_name = connection_name
        self._bundle = bundle if bundle is not None else TM
        # the connection's structure (an E-connection's algebroid carrier;
        # KS-4, K-SAG F25-5 lane R T5-R1)
        self._structure = connection_structure(structure, self._bundle)
        self._X = X
        self._Y = Y

    # A derivation only on TM (then the value is a vector field); for a
    # connection on another bundle it is a section, not an operator on
    # functions (default reject).
    @property
    def section_value(self) -> bool:
        return not is_tangent_bundle(self._bundle)  # THE tangent-bundle test (K-60)

    @property
    def connection_name(self) -> str:
        return self._connection_name

    @property
    def bundle(self) -> Bundle:
        return self._bundle

    @property
    def connection_structure(self):
        """The connection's structure (an algebroid carrier, or ``None``)."""
        return self._structure

    @property
    def arguments(self) -> Tuple[Expr, Expr]:
        return (self._X, self._Y)

    @property
    def wedge_degree(self) -> Degree:
        return Degree.const(1)

    @property
    def rewritable_slots(self):
        return (self._X, self._Y)

    #: nothing of the operator is written before its operand (canonical reading; Leibniz pass set)
    written_before_operand = ()

    def with_slots(self, X: Expr, Y: Expr) -> "Torsion":
        from jacopy.core.fields import rebuilt_as  # noqa: WPS433 - THE class-keeping rebuild

        from jacopy.core.fields import rebuilt_display_name

        return rebuilt_as(self, Torsion(
            self._connection_name, X, Y, bundle=self._bundle, name=rebuilt_display_name(self, (X, Y)),
            structure=self._structure))

    def value_kind(self, registry=None):
        """THE typing (K-SAG F25): ``T(X, Y)`` of two sections of the connection's bundle is a section there."""
        from jacopy.central.objects.kind import Kind, typed_from_operands

        return typed_from_operands(Kind("vector", bundle=self._bundle), ((self._X, "vector"), (self._Y, "vector")),
                                   registry, bundle=self._bundle)

    def _key(self) -> Any:
        return (
            self._degree,
            self._connection_name,
            self._bundle,
            self._structure,
            self._X,
            self._Y,
        )


class Curvature(Derivation):
    """``R(X, Y)Z`` — the curvature of a connection applied to ``Z``,
    itself a section (degree-0 atom, wedge degree 1)."""

    __slots__ = ("_connection_name", "_bundle", "_X", "_Y", "_Z", "_structure")
    linear_edges = ((0, "any"), (1, "any"), (2, "any"))

    #: Parametric operator: its parameters are the identity, the name only
    #: displays them (field contract, K1-16).
    display_name_is_identity = False

    def __init__(
        self,
        connection_name: str,
        X: Expr,
        Y: Expr,
        Z: Expr,
        *,
        bundle: Optional[Bundle] = None,
        name: Optional[str] = None,
        structure=None,
    ) -> None:
        for s in (X, Y, Z):
            if not isinstance(s, Expr):
                raise TypeError("Curvature requires Expr arguments")
        super().__init__("Curvature", degree=0)
        self._init_display(name, (
                f"R({X._repr_inner()},{Y._repr_inner()})"
                f"{Z._repr_inner()}"
            ))
        self._connection_name = connection_name
        self._bundle = bundle if bundle is not None else TM
        # the connection's structure (an E-connection's algebroid carrier;
        # KS-4, K-SAG F25-5 lane R T5-R1)
        self._structure = connection_structure(structure, self._bundle)
        self._X = X
        self._Y = Y
        self._Z = Z

    # A derivation only on TM (then the value is a vector field); for a
    # connection on another bundle it is a section, not an operator on
    # functions (default reject).
    @property
    def section_value(self) -> bool:
        return not is_tangent_bundle(self._bundle)  # THE tangent-bundle test (K-60)

    @property
    def connection_name(self) -> str:
        return self._connection_name

    @property
    def bundle(self) -> Bundle:
        return self._bundle

    @property
    def connection_structure(self):
        """The connection's structure (an algebroid carrier, or ``None``)."""
        return self._structure

    @property
    def arguments(self) -> Tuple[Expr, Expr, Expr]:
        return (self._X, self._Y, self._Z)

    @property
    def wedge_degree(self) -> Degree:
        return Degree.const(1)

    @property
    def rewritable_slots(self):
        return (self._X, self._Y, self._Z)

    #: nothing of the operator is written before its operand (canonical reading; Leibniz pass set)
    written_before_operand = ()

    def with_slots(self, X: Expr, Y: Expr, Z: Expr) -> "Curvature":
        from jacopy.core.fields import rebuilt_as  # noqa: WPS433 - THE class-keeping rebuild

        from jacopy.core.fields import rebuilt_display_name

        return rebuilt_as(self, Curvature(
            self._connection_name, X, Y, Z, bundle=self._bundle, name=rebuilt_display_name(self, (X, Y, Z)),
            structure=self._structure))

    def value_kind(self, registry=None):
        """THE typing (K-SAG F25): ``R(X, Y)Z`` of three sections of the connection's bundle is a section
        there (K-SAG F25-4 T5: the directions X, Y were not asked — R = [∇_X, ∇_Y] − ∇_[X,Y] differentiates
        along the connection's bundle, as the torsion does)."""
        from jacopy.central.objects.kind import Kind, typed_from_operands

        return typed_from_operands(Kind("vector", bundle=self._bundle),
                                   ((self._X, "vector"), (self._Y, "vector"), (self._Z, "vector")), registry,
                                   bundle=self._bundle)

    def _key(self) -> Any:
        return (
            self._degree,
            self._connection_name,
            self._bundle,
            self._structure,
            self._X,
            self._Y,
            self._Z,
        )


def torsion(conn: Connection, X: Expr, Y: Expr) -> Torsion:
    """``T(X, Y)`` of the given connection."""
    if not isinstance(conn, Connection):
        raise TypeError("torsion expects a Connection")
    return Torsion(conn.name, X, Y, bundle=conn.bundle, structure=conn.structure)


def curvature(conn: Connection, X: Expr, Y: Expr, Z: Expr) -> Curvature:
    """``R(X, Y)Z`` of the given connection."""
    if not isinstance(conn, Connection):
        raise TypeError("curvature expects a Connection")
    return Curvature(conn.name, X, Y, Z, bundle=conn.bundle, structure=conn.structure)


def _nabla(node, X: Expr, T: Expr) -> Expr:
    from jacopy.central.objects.connection import CovariantOp

    return Act(
        CovariantOp(node.connection_name, X, bundle=node.bundle, structure=node.connection_structure), T
    )


class TorsionExpansionDefinition(Definition):
    """``T(X, Y) → ∇_X Y − ∇_Y X − [X, Y]`` (canonical definition —
    the TANGENT case: the bracket emitted is the Lie bracket, so the
    rule guards on the tangent bundle; algebroid torsion expands via
    :class:`~jacopy.packages.metric_affine.e_connection.\
ETorsionExpansionDefinition` with the algebroid bracket)."""

    name = "torsion definition: T(X,Y) = ∇_X Y − ∇_Y X − [X,Y]"
    anchor = Torsion
    source = cite("DereliDogan2020", "Eq. (2.9)")

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr)

    def _matches_shape(self, expr: Expr) -> bool:
        return isinstance(expr, Torsion) and is_tangent_bundle(expr.bundle)  # THE tangent-bundle test (K-60)

    def rewrite(self, expr: Expr) -> Expr:
        X, Y = expr.arguments
        return Sum(
            _nabla(expr, X, Y),
            Neg(_nabla(expr, Y, X)),
            Neg(lie_bracket(X, Y)),
        )


class CurvatureExpansionDefinition(Definition):
    """``R(X, Y)Z → ∇_X ∇_Y Z − ∇_Y ∇_X Z − ∇_{[X,Y]} Z``
    (canonical definition)."""

    name = (
        "curvature definition: R(X,Y)Z = ∇_X∇_Y Z − ∇_Y∇_X Z − ∇_{[X,Y]}Z"
    )
    anchor = Curvature
    source = cite("DereliDogan2020", "Eq. (2.12)")

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr)

    def _matches_shape(self, expr: Expr) -> bool:
        return isinstance(expr, Curvature) and is_tangent_bundle(expr.bundle)  # THE tangent-bundle test (K-60)

    def rewrite(self, expr: Expr) -> Expr:
        X, Y, Z = expr.arguments
        return Sum(
            _nabla(expr, X, _nabla(expr, Y, Z)),
            Neg(_nabla(expr, Y, _nabla(expr, X, Z))),
            Neg(_nabla(expr, lie_bracket(X, Y), Z)),
        )


# --------------------------------------------------------------------- #
# Theorems                                                               #
# --------------------------------------------------------------------- #


def _engine(registry: Optional[PropertyRegistry]):
    from jacopy.packages.metric_affine.metric_affine_expansion import metric_affine_engine

    return metric_affine_engine(registry=registry)


@prover()
def prove_torsion_tensorial(
    conn: Connection,
    X: Expr,
    Y: Expr,
    f: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> Tuple[ProofResult, ProofResult]:
    """``T(fX, Y) = f·T(X,Y)`` and ``T(X, fY) = f·T(X,Y)`` — the
    Leibniz terms of ``∇`` cancel against the bracket's module
    structure (both derived, not assumed). Returns one
    :class:`~jacopy.proof.result.ProofResult` per slot, each with its own
    goal."""
    first = _kernel_prove(
        torsion(conn, Product(f, X), Y),
        Product(f, torsion(conn, X, Y)),
        method=ExpandAndSimplify(),
        registry=registry,
        engine=_engine(registry),
    )
    second = _kernel_prove(
        torsion(conn, X, Product(f, Y)),
        Product(f, torsion(conn, X, Y)),
        method=ExpandAndSimplify(),
        registry=registry,
        engine=_engine(registry),
    )
    return first, second


@prover()
def prove_torsion_antisymmetry(
    conn: Connection,
    X: Expr,
    Y: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> ProofResult:
    """``T(X, Y) = −T(Y, X)``."""
    return _kernel_prove(torsion(conn, X, Y), Neg(torsion(conn, Y, X)), method=ExpandAndSimplify(), registry=registry, engine=_engine(registry))


@prover()
def prove_curvature_tensorial(
    conn: Connection,
    X: Expr,
    Y: Expr,
    Z: Expr,
    f: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> Tuple[ProofResult, ProofResult, ProofResult]:
    """``R(fX,Y)Z = R(X,fY)Z = R(X,Y)(fZ) = f·R(X,Y)Z`` — slot by
    slot. The third slot is the classical double-Leibniz computation:
    the ``X(Y(f))`` second derivatives cancel against the commutator
    ``[X,Y](f)``. Returns one :class:`~jacopy.proof.result.ProofResult`
    per slot, each with its own goal."""
    target = Product(f, curvature(conn, X, Y, Z))
    chains = []
    for lhs in (
        curvature(conn, Product(f, X), Y, Z),
        curvature(conn, X, Product(f, Y), Z),
        curvature(conn, X, Y, Product(f, Z)),
    ):
        chains.append(
            _kernel_prove(
                lhs,
                target,
                method=ExpandAndSimplify(),
                registry=registry,
                engine=_engine(registry),
            )
        )
    return tuple(chains)


@prover()
def prove_curvature_antisymmetry(
    conn: Connection,
    X: Expr,
    Y: Expr,
    Z: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> ProofResult:
    """``R(X, Y)Z = −R(Y, X)Z``."""
    return _kernel_prove(curvature(conn, X, Y, Z), Neg(curvature(conn, Y, X, Z)), method=ExpandAndSimplify(), registry=registry, engine=_engine(registry))


@prover()
def prove_connection_difference_tensorial(
    conn1: Connection,
    conn2: Connection,
    X: Expr,
    Y: Expr,
    f: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> Tuple[ProofResult, ProofResult]:
    """``Δ(∇,∇')(X,Y) := ∇_X Y − ∇'_X Y`` is ``C^∞``-bilinear: the
    direction slot by connection linearity, the argument slot because
    the two Leibniz terms ``X(f)·Y`` cancel between the connections
    [MC Prop 3.1 pattern]. Returns one
    :class:`~jacopy.proof.result.ProofResult` per slot, each with its own
    goal."""

    def delta(a: Expr, b: Expr) -> Expr:
        return Sum(conn1(a, b), Neg(conn2(a, b)))

    first = _kernel_prove(
        delta(Product(f, X), Y),
        Product(f, delta(X, Y)),
        method=ExpandAndSimplify(),
        registry=registry,
        engine=_engine(registry),
    )
    second = _kernel_prove(
        delta(X, Product(f, Y)),
        Product(f, delta(X, Y)),
        method=ExpandAndSimplify(),
        registry=registry,
        engine=_engine(registry),
    )
    return first, second
