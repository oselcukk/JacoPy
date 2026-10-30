"""
Linear E-connections and E-torsion/E-curvature
[MC Definition 3.2, Eqs. (3.8)–(3.9); last-slot tensoriality from
MC (3.19) + the proof of Proposition 3.3].

A **linear E-connection** on an anchored bundle ``(E, ρ)`` is a map
``∇: 𝔛(E) × 𝔛(E) → 𝔛(E)`` that is ``C^∞``-linear in the direction and
satisfies the ANCHORED Leibniz rule

    ∇_u (f·v) = ρ(u)(f)·v + f·∇_u v.

The context reuses :class:`~jacopy.central.objects.connection.Connection`
on the algebroid's bundle; the only genuinely new definitional rule is
the anchored scalar action ``∇_u f = ρ(u)(f)``
(:class:`EConnectionScalarActionDefinition`) — direction linearity and
the argument Leibniz come from the connection structure rules + ``product_rule``
unchanged.

**E-torsion / E-curvature** are the torsion/curvature nodes with the ALGEBROID
bracket in their expansions:

    T⁽⁰⁾(u,v)  = ∇_u v − ∇_v u − [u,v]_E,
    R⁽⁰⁾(u,v)w = ∇_u ∇_v w − ∇_v ∇_u w − ∇_{[u,v]_E} w.

The superscript ⁰ is deliberate [MC Section 3, Eqs. (3.8)–(3.9)]: on a general local algebroid
these are only PSEUDO-tensors —

* ``T⁽⁰⁾(u, f·v) = f·T⁽⁰⁾(u,v)`` holds (right-Leibniz), but
* ``T⁽⁰⁾(f·u, v) = f·T⁽⁰⁾(u,v) − L(Df, u, v)`` — the locality term
  survives as the tensoriality DEFECT
  (:func:`prove_pseudo_torsion_first_slot_defect`), which is exactly
  why the MODIFIED torsion ``ᴸT`` exists;
* ``R⁽⁰⁾(u,v)(f·w) = f·R⁽⁰⁾(u,v)w`` holds IFF the anchor is a bracket
  morphism — MC (3.19) + Proposition 3.3 (its proof's ``f·w``
  computation), mechanized as the conditional theorem
  :func:`prove_e_curvature_last_slot_conditional` (honest failure
  without ``anchor-morphism``).
"""

from __future__ import annotations
from jacopy.core.trust import same_bundle as _same_bundle_id

from typing import Optional, Tuple

from jacopy.algebra.derivation import Act
from jacopy.bibliography import cite
from jacopy.core.expr import Expr, Neg, Product, Sum
from jacopy.core.registry import PropertyRegistry
from jacopy.proof.chain import ProofChain
from jacopy.proof.expansion import Definition, ExpansionEngine
from jacopy.proof.strategies import ExpandAndSimplify
from jacopy.central.calculus.scalars import is_scalar_function
from jacopy.central.objects.connection import Connection, CovariantOp
from jacopy.central.algebroid.context import Algebroid, locality_term
from jacopy.packages.metric_affine.torsion_curvature import (
    Curvature,
    Torsion,
    curvature,
    torsion,
)
from jacopy.proof.result import ProofResult, prove as _kernel_prove, prover


def e_connection(alg: Algebroid, name: str = "∇") -> Connection:
    """A linear E-connection context on the algebroid's bundle
    [MC Def 3.2]. On the tangent algebroid this IS an ordinary affine
    connection (the reduction is literal)."""
    if not isinstance(alg, Algebroid):
        raise TypeError("e_connection expects an Algebroid")
    # bound to the algebroid (its carrier: name, bundle, ANCHOR): two
    # algebroids on one bundle have different E-connections — the anchored
    # Leibniz rule ∇_u f = ρ(u)(f) is the anchor's (K-SAG F25-5 lane R T5-R1,
    # F25G4 T2b K-N6, KS-4)
    return Connection(name, bundle=alg.bundle, algebroid=alg)


def owns_connection_node(alg: Algebroid, structure, bundle) -> bool:
    """THE ownership test of the E-connection rules: a connection-bound node
    (``∇_u``, ``T⁰``, ``R⁰``, ``Q``) whose connection is an E-connection OF
    ``alg`` — its structure is ``alg``'s carrier (the tangent algebroid: its
    connection is the ordinary affine one, structure ``None`` on TM). The
    bundle alone does not decide: two algebroids on one bundle share it."""
    from jacopy.central.objects.connection import connection_structure, same_connection_structure

    return _same_bundle_id(bundle, alg.bundle) and same_connection_structure(
        structure, connection_structure(alg, alg.bundle)
    )


class EConnectionScalarActionDefinition(Definition):
    """``∇_u f → ρ(u)(f)`` — the anchored scalar action of an
    E-connection (the algebroid counterpart of the tangent
    rule ``∇_X f = X(f)``)."""

    anchor = Act
    source = (
        cite("DereliDogan2020", "Definition 3.2, Eq. (3.2)"),
        cite("DereliDogan2020", "Section 3, remark after Proposition 3.1"),
    )

    def __init__(
        self,
        alg: Algebroid,
        registry: Optional[PropertyRegistry] = None,
    ) -> None:
        if not isinstance(alg, Algebroid):
            raise TypeError(
                "EConnectionScalarActionDefinition expects an Algebroid"
            )
        self._alg = alg
        self.owner = alg
        self._registry = registry
        self.name = (
            f"E-connection scalar action ({alg.name}): ∇_u f = ρ(u)(f)"
        )

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr, getattr(self, "_registry", getattr(self, "_r", None)))

    def _matches_shape(self, expr: Expr) -> bool:
        return (
            isinstance(expr, Act)
            and isinstance(expr.op, CovariantOp)
            and owns_connection_node(self._alg, expr.op.structure, expr.op.bundle)
            and is_scalar_function(expr.arg, self._registry)
        )

    def rewrite(self, expr: Expr) -> Expr:
        return Act(self._alg.anchor(expr.op.vector), expr.arg)


class ETorsionExpansionDefinition(Definition):
    """``T⁽⁰⁾(u,v) → ∇_u v − ∇_v u − [u,v]_E`` — the E-torsion
    definition (the algebroid bracket in the correction slot)."""

    anchor = Torsion
    source = cite("DereliDogan2020", "Eq. (3.8)")

    def __init__(self, alg: Algebroid) -> None:
        self._alg = alg
        self.owner = alg
        self.name = (
            f"E-torsion definition ({alg.name}): "
            "T⁰(u,v) = ∇_u v − ∇_v u − [u,v]_E"
        )

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr)

    def _matches_shape(self, expr: Expr) -> bool:
        return (
            isinstance(expr, Torsion)
            and owns_connection_node(self._alg, expr.connection_structure, expr.bundle)
        )

    def rewrite(self, expr: Expr) -> Expr:
        u, v = expr.arguments

        def nabla(a: Expr, b: Expr) -> Expr:
            return Act(
                CovariantOp(
                    expr.connection_name, a, bundle=expr.bundle, structure=expr.connection_structure
                ),
                b,
            )

        return Sum(
            nabla(u, v),
            Neg(nabla(v, u)),
            Neg(self._alg.bracket(u, v)),
        )


class ECurvatureExpansionDefinition(Definition):
    """``R⁽⁰⁾(u,v)w → ∇_u∇_v w − ∇_v∇_u w − ∇_{[u,v]_E} w`` — the
    E-curvature definition."""

    anchor = Curvature
    source = cite("DereliDogan2020", "Eq. (3.9)")

    def __init__(self, alg: Algebroid) -> None:
        self._alg = alg
        self.owner = alg
        self.name = (
            f"E-curvature definition ({alg.name}): "
            "R⁰(u,v)w = ∇_u∇_v w − ∇_v∇_u w − ∇_{[u,v]_E} w"
        )

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr)

    def _matches_shape(self, expr: Expr) -> bool:
        return (
            isinstance(expr, Curvature)
            and owns_connection_node(self._alg, expr.connection_structure, expr.bundle)
        )

    def rewrite(self, expr: Expr) -> Expr:
        u, v, w = expr.arguments

        def nabla(a: Expr, b: Expr) -> Expr:
            return Act(
                CovariantOp(
                    expr.connection_name, a, bundle=expr.bundle, structure=expr.connection_structure
                ),
                b,
            )

        return Sum(
            nabla(u, nabla(v, w)),
            Neg(nabla(v, nabla(u, w))),
            Neg(nabla(self._alg.bracket(u, v), w)),
        )


def e_connection_engine(
    alg: Algebroid,
    *,
    registry: Optional[PropertyRegistry] = None,
    mode: str = "efficient",
    projectors=(),
) -> ExpansionEngine:
    """The algebroid engine extended with the E-connection layer: the
    connection structure rules plus the anchored scalar action and
    the E-torsion/E-curvature expansions."""
    from jacopy.central.algebroid.algebroid_expansion import algebroid_engine
    from jacopy.packages.metric_affine.rules import (
        ConnectionArgumentLeibnizDefinition,
        ConnectionDirectionLinearityDefinition,
    )

    engine = algebroid_engine(
        alg, registry=registry, mode=mode, projectors=projectors
    )
    engine.register(EConnectionScalarActionDefinition(alg, registry))
    engine.register(ConnectionDirectionLinearityDefinition(registry))
    engine.register(ConnectionArgumentLeibnizDefinition(registry))
    engine.register(ETorsionExpansionDefinition(alg))
    engine.register(ECurvatureExpansionDefinition(alg))
    return engine


# --------------------------------------------------------------------- #
# Theorems [MC Definition 3.2, Eqs. (3.8)–(3.9), (3.19)]                 #
# --------------------------------------------------------------------- #


@prover()
def prove_e_connection_anchored_leibniz(
    alg: Algebroid,
    conn: Connection,
    u: Expr,
    v: Expr,
    f: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> ProofResult:
    """``∇_u(f·v) = ρ(u)(f)·v + f·∇_u v`` — the anchored Leibniz rule,
    inherited from ``product_rule`` + the anchored scalar action (no
    new axiom)."""
    return _kernel_prove(conn(u, Product(f, v)), Sum(
            Product(Act(alg.anchor(u), f), v),
            Product(f, conn(u, v)),
        ), method=ExpandAndSimplify(), registry=registry, engine=e_connection_engine(alg, registry=registry))


@prover()
def prove_e_torsion_second_slot_tensorial(
    alg: Algebroid,
    conn: Connection,
    u: Expr,
    v: Expr,
    f: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> ProofResult:
    """``T⁽⁰⁾(u, f·v) = f·T⁽⁰⁾(u, v)`` — the second slot IS tensorial
    (the anchored Leibniz cancels against the declared right-Leibniz
    of the bracket)."""
    return _kernel_prove(torsion(conn, u, Product(f, v)), Product(f, torsion(conn, u, v)), method=ExpandAndSimplify(), registry=registry, engine=e_connection_engine(alg, registry=registry))


@prover()
def prove_pseudo_torsion_first_slot_defect(
    alg: Algebroid,
    conn: Connection,
    u: Expr,
    v: Expr,
    f: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> ProofResult:
    """``T⁽⁰⁾(f·u, v) = f·T⁽⁰⁾(u, v) − L(Df, u, v)`` — the PSEUDO
    tensor's first-slot defect on a local algebroid: the bracket's
    left-Leibniz locality term survives. This is exactly why the
    modified torsion ``ᴸT`` exists."""
    return _kernel_prove(torsion(conn, Product(f, u), v), Sum(
            Product(f, torsion(conn, u, v)),
            Neg(locality_term(alg, f, u, v)),
        ), method=ExpandAndSimplify(), registry=registry, engine=e_connection_engine(alg, registry=registry))


@prover()
def prove_e_curvature_last_slot_conditional(
    alg: Algebroid,
    conn: Connection,
    u: Expr,
    v: Expr,
    w: Expr,
    f: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> ProofResult:
    """[MC (3.19) + Proposition 3.3] ``R⁽⁰⁾(u,v)(f·w) = f·R⁽⁰⁾(u,v)w`` — holds exactly
    when the anchor is a bracket morphism: the obstruction is
    ``(ρ(u)ρ(v) − ρ(v)ρ(u) − ρ([u,v]))(f)·w``. Closes under a
    declared ``anchor-morphism``; fails honestly otherwise."""
    return _kernel_prove(curvature(conn, u, v, Product(f, w)), Product(f, curvature(conn, u, v, w)), method=ExpandAndSimplify(), registry=registry, engine=e_connection_engine(alg, registry=registry))
