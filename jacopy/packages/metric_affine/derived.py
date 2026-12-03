"""
The derived algebroid and the two exterior derivatives
[ADM Defs 3.14-3.16, eqs (3.41)-(3.43)].

DESIGN: ``d(∇)`` / ``d̂(∇)`` are the exterior derivatives keyed to
the (projected) modified bracket. Instead of parallel operator code,
a **derived algebroid context** ``E^∇`` is created on the SAME
bundle, whose bracket and anchor BRIDGE definitionally to the base:

    [u,v]_{E^∇} → [u,v]_E − Λ(u,v)      (or − Λ̂ when projected),
    ρ_{E^∇}(u)  → ρ_E(u),

and the whole abstract Cartan machinery (Palais ``d``, intrinsic
``L``, ``ι``) applies to ``E^∇`` verbatim — legitimized by the
admissibility-module theorem that the modified pair is an almost-dull algebroid.

Mechanical theorems:

* **Cartan magic on functions for d(∇)** — declaration-free (the
  generic Cartan magic, inherited by the derived context).
* **[ADM eq (3.43)]** ``d̂(∇)²f = 0`` evaluated on ``(u,v)`` — needs
  the base ``anchor-morphism`` declaration plus the projector's
  kernel rule (``ρ(𝒫L) = 0``): the projected modified bracket has
  the SAME anchor image as the base bracket, so the function-level
  ``d²`` obstruction is inherited from the base. Honest fail without
  ``anchor-morphism`` (tested). For the UNPROJECTED ``d(∇)`` the
  same statement honestly FAILS (``ρ(Λ) ≠ 0`` in general) — also
  tested; this asymmetry is exactly why ADM introduces ``d̂``.
"""

from __future__ import annotations

from jacopy.central.algebroid.context import owned_by  # THE ownership test (K-SAG 2.5 lane K)

from typing import Optional

from jacopy.algebra.derivation import Act
from jacopy.bibliography import cite
from jacopy.core.expr import Expr, Integer, Neg, Sum
from jacopy.core.multi_eval import MultiEval
from jacopy.core.registry import PropertyRegistry
from jacopy.proof.chain import ProofChain
from jacopy.proof.expansion import Definition
from jacopy.proof.strategies import ExpandAndSimplify
from jacopy.central.calculus import (
    IntrinsicDDefinition,
    IntrinsicLDefinition,
)
from jacopy.central.objects.connection import Connection
from jacopy.central.objects.frame import Frame
from jacopy.central.algebroid.context import (
    Algebroid,
    AlgebroidBracket,
    AnchoredVF,
)
from jacopy.central.algebroid.calculus import algebroid_calculus
from jacopy.central.algebroid.locality import LocalityProjector
from jacopy.packages.metric_affine.e_bianchi import (
    _lam,
    _lam_hat,
)
from jacopy.packages.metric_affine.modified import _engine
from jacopy.core.old_call import refuses_old_call
from jacopy.proof.result import ProofResult, prove as _kernel_prove, prover


class DerivedBracketBridgeDefinition(Definition):
    """``[u,v]_{E^∇} → [u,v]_E − Λ(u,v)`` (or ``− Λ̂`` when
    projected) — the derived context's bracket is DEFINED by the
    (projected) modified bracket of the base."""

    anchor = AlgebroidBracket

    def __init__(
        self,
        base: Algebroid,
        derived: Algebroid,
        conn: Connection,
        fr: Frame,
        projector: Optional[LocalityProjector] = None,
    ) -> None:
        # the bridge is the DEFINITION of a derived context of ``base``: an
        # unrelated algebroid (another name, another bundle) is refused
        # here, and the connection, projector and frame must be the context's
        # own (K-SAG F25-R, T2b L4-6; F26-T fix round 8)
        _own_projector(base, derived, conn, fr, projector, exact=True)
        self._base = base
        self._derived = derived
        self._conn = conn
        self._fr = fr
        self._projector = projector
        hat = "̂" if projector is not None else ""
        # the (projected) modified bracket [ADM (3.22) / (3.12)]
        self.source = cite(
            "DereliDogan2023",
            "Eq. (3.22)" if projector is not None else "Eq. (3.12)",
        )
        self.name = (
            f"derived bracket ({derived.name}): "
            f"[u,v] = [u,v]_{base.name} − Λ{hat}(u,v)"
        )

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr)

    def _matches_shape(self, expr: Expr) -> bool:
        return (
            isinstance(expr, AlgebroidBracket)
            and owned_by(self._derived, expr)
        )

    def rewrite(self, expr: Expr) -> Expr:
        u, v = expr.u, expr.v
        if self._projector is not None:
            correction = _lam_hat(
                self._base,
                self._conn,
                self._fr,
                self._projector,
                u,
                v,
            )
        else:
            correction = _lam(self._base, self._conn, self._fr, u, v)
        return Sum(self._base.bracket(u, v), Neg(correction))


class DerivedAnchorBridgeDefinition(Definition):
    """``ρ_{E^∇}(u) → ρ_E(u)`` — same bundle, same anchor."""

    anchor = AnchoredVF

    def __init__(self, base: Algebroid, derived: Algebroid) -> None:
        derived_is_projected(base, derived)  # a derived context of base, else refused (T2b L4-6)
        self._base = base
        self._derived = derived
        self.name = (
            f"derived anchor ({derived.name}): ρ = ρ_{base.name}"
        )

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr)

    def _matches_shape(self, expr: Expr) -> bool:
        return (
            isinstance(expr, AnchoredVF)
            and owned_by(self._derived, expr)
        )

    def rewrite(self, expr: Expr) -> Expr:
        return self._base.anchor(expr.section)


#: what a derived context is made of, and how it is written (the two refusals below end with it)
_DERIVED_CALL = (
    "the derived context is defined by a connection ∇ of its base (its bracket is [u,v]_E − Σ_s L(e^s, ∇_{e_s}u, v)) "
    "and the projected one also by a locality projector of its base; both are part of its identity. Write "
    "derived_algebroid(base, connection) for E^∇, with connection = jacopy.packages.metric_affine.e_connection(base, "
    "'∇'), and derived_algebroid(base, connection, projector=P) for E^∇̂, and give derived_engine the same connection "
    "and projector"
)


def _old_derived_call(*args, **kwargs) -> Optional[str]:
    """The message for the earlier call (no connection, or ``projected=``):
    the connection cannot be guessed."""
    if "projected" in kwargs or (len(args) < 2 and "connection" not in kwargs):
        gone = " (the projected= argument is gone)" if "projected" in kwargs else ""
        return f"derived_algebroid(base, connection, *, projector=None, name=None){gone}: {_DERIVED_CALL}"
    return None


@refuses_old_call(_old_derived_call)
def derived_algebroid(
    base: Algebroid,
    connection: Connection,
    *,
    projector: Optional[LocalityProjector] = None,
    name: Optional[str] = None,
) -> Algebroid:
    """The derived context ``E^∇`` of ``base`` and its connection
    ``connection`` (with ``projector``: the projected context ``E^∇̂``) on
    the base's bundle. Carries NO hierarchy declarations of its own — every
    property must be bridged or proven.

    Its anchor and bracket are DEFINED from the base, the connection and
    the projector, so its identity records all three: the derived contexts
    of two bases, of two connections of one base or of two projectors are
    two structures, and so is a caller's algebroid of the same name. Its
    anchor is the base's (``ρ_{E^∇} = ρ_E``). ``name`` (default
    ``"<base>^<connection>"``, with a hat when projected) is the
    algebroid's name and, like every algebroid's name, part of its
    identity: the same base, connection and projector under two names are
    two structures, and their bracket nodes differ."""
    if not isinstance(connection, Connection):
        raise TypeError(f"derived_algebroid(base, connection): connection must be a Connection of the base, got "
                        f"{connection!r}; {_DERIVED_CALL}")
    hat = "̂" if projector is not None else ""
    return Algebroid(
        name if name is not None else f"{base.name}^{connection.name}{hat}",
        base.bundle,
        anchor_name=base.anchor_name,
        base=base,
        derivation=connection,
        projector=projector,
    )


def derived_parts(base: Algebroid, derived: Algebroid):
    """``(connection, projector)`` of ``derived``, a derived context of
    ``base`` — read from its identity (its carrier records the base, the
    connection and the projector); any other structure is refused: the
    bridge a derived context gets must be its own."""
    c = Algebroid.carrier.fget(derived) if isinstance(derived, Algebroid) else None
    if c is None or c.base is None or c.base != Algebroid.carrier.fget(base):
        raise ValueError(
            f"{getattr(derived, 'name', derived)!r} is not a derived context of {base.name!r} "
            "(use derived_algebroid(base, connection, projector=…))"
        )
    return c.derivation, c.projector


def derived_is_projected(base: Algebroid, derived: Algebroid) -> bool:
    """``True`` for ``E^∇̂``, ``False`` for ``E^∇`` (a context
    :func:`derived_algebroid` builds on ``base``, whatever its display
    name); anything else is refused."""
    return derived_parts(base, derived)[1] is not None


def _own_projector(base, derived, conn, fr, projector, *, exact: bool):
    """THE check that an engine or bridge of ``derived`` is given the
    context's own connection, a frame of the base's bundle and (``exact``)
    exactly its projector — without ``exact`` an unprojected context may be
    given the base's projector for its rules. Returns the context's
    projector."""
    from jacopy.central.objects.operand import same_bundle

    own_conn, own_proj = derived_parts(base, derived)
    if not (type(conn) is Connection and conn == own_conn):
        raise ValueError(
            f"{derived.name!r} is derived with the connection {own_conn!r}, not {conn!r}: its bracket is that "
            "connection's (derived_algebroid(base, connection) builds the context of another connection)"
        )
    if not (isinstance(fr, Frame) and same_bundle(fr.bundle, base.bundle)):
        raise ValueError(f"the frame must be a frame of {base.name!r}'s bundle {base.bundle!r}; got {fr!r}")
    if (own_proj is None and projector is not None and exact) or (
            own_proj is not None and (projector is None or projector != own_proj)):
        own = "not projected" if own_proj is None else f"projected with {own_proj.name!r}"
        given = "no projector" if projector is None else f"the projector {projector.name!r}"
        raise ValueError(f"derived context and projector disagree: {derived.name!r} is {own}, given {given}")
    return own_proj


def derived_engine(
    base: Algebroid,
    derived: Algebroid,
    conn: Connection,
    fr: Frame,
    *,
    registry: Optional[PropertyRegistry] = None,
    projector: Optional[LocalityProjector] = None,
):
    """The base metric-affine engine + the derived context's Cartan
    rules (``IntrinsicD/L`` of ``calc_{E^∇}``) + the two bridges.
    ``conn`` and ``projector`` must be the context's own (the ones
    :func:`derived_algebroid` was given) and ``fr`` a frame of the base's
    bundle; anything else is refused."""
    _own_projector(base, derived, conn, fr, projector, exact=True)
    projectors = (projector,) if projector is not None else ()
    engine = _engine(base, fr, registry, projectors=projectors)
    calc = algebroid_calculus(derived)
    engine.register(IntrinsicDDefinition(calc, registry))
    engine.register(IntrinsicLDefinition(calc, registry))
    engine.register(
        DerivedBracketBridgeDefinition(
            base, derived, conn, fr, projector
        )
    )
    engine.register(DerivedAnchorBridgeDefinition(base, derived))
    return engine


def d_derived(derived: Algebroid, omega: Expr) -> Act:
    """``d(∇) ω`` (or ``d̂(∇) ω``) — inert node, Palais-expanded by
    the derived engine."""
    return Act(algebroid_calculus(derived).d, omega)


def lie_derived(derived: Algebroid, u: Expr):
    """``ℒ^∇_u`` — the derived Lie derivative operator."""
    return algebroid_calculus(derived).lie(u)


@prover()
def prove_derived_magic_on_functions(
    base: Algebroid,
    conn: Connection,
    fr: Frame,
    u: Expr,
    f: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
    projector: Optional[LocalityProjector] = None,
) -> ProofResult:
    """Cartan magic on functions for the derived calculus,
    ``ℒ^∇_u f = (d(∇) ι_u + ι_u d(∇)) f`` — declaration-free (the
    generic Cartan magic, inherited through the bridges)."""
    from jacopy.central.objects.interior import Interior

    derived = derived_algebroid(base, conn, projector=projector)
    iota = Interior(u)
    lhs = Act(lie_derived(derived, u), f)
    rhs = Sum(
        Act(
            algebroid_calculus(derived).d,
            Act(iota, f),
        ),
        Act(iota, d_derived(derived, f)),
    )
    return _kernel_prove(lhs, rhs, method=ExpandAndSimplify(), registry=registry, engine=derived_engine(
            base,
            derived,
            conn,
            fr,
            registry=registry,
            projector=projector,
        ))


@prover()
def prove_projected_d_squared_on_functions(
    base: Algebroid,
    conn: Connection,
    fr: Frame,
    projector: LocalityProjector,
    f: Expr,
    u: Expr,
    v: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> ProofResult:
    """[ADM eq (3.43)]: ``(d̂(∇)² f)(u, v) = 0`` — the projected
    modified bracket's anchor image equals the base bracket's
    (kernel rule ``ρ(𝒫L) = 0``), so the base ``anchor-morphism``
    declaration closes the function-level ``d²``. The UNPROJECTED
    ``d(∇)`` version honestly fails (``ρ(Λ) ≠ 0`` in general)."""
    derived = derived_algebroid(base, conn, projector=projector)
    node = MultiEval(
        d_derived(derived, d_derived(derived, f)),
        u,
        v,
        alternating=True,
        slot_kind="vector",
    )
    return _kernel_prove(node, Integer(0), method=ExpandAndSimplify(), registry=registry, engine=derived_engine(
            base,
            derived,
            conn,
            fr,
            registry=registry,
            projector=projector,
        ))


@prover()
def prove_derived_magic_on_forms(
    base: Algebroid,
    conn: Connection,
    fr: Frame,
    u: Expr,
    omega: Expr,
    slots,
    *,
    registry: Optional[PropertyRegistry] = None,
    projector: Optional[LocalityProjector] = None,
) -> ProofResult:
    """Cartan magic for the derived calculus on a p-FORM, evaluated
    against the given section slots (``len(slots) == p``):

        (ℒ^∇_u ω)(v₁,…,v_p) = ((d(∇) ι_u + ι_u d(∇)) ω)(v₁,…,v_p)

    — declaration-free at every degree (the generic Cartan magic; the
    p ≥ 2 cases exercise the arity-general Palais/interior rules
    through the bridges)."""
    from jacopy.core.pairing import Pairing
    from jacopy.central.objects.interior import Interior

    derived = derived_algebroid(base, conn, projector=projector)
    calc = algebroid_calculus(derived)
    iota = Interior(u)

    def ev(expr: Expr) -> Expr:
        if len(slots) == 1:
            return Pairing(expr, slots[0])
        return MultiEval(
            expr, *slots, alternating=True, slot_kind="vector"
        )

    lhs = ev(Act(lie_derived(derived, u), omega))
    rhs = Sum(
        ev(Act(calc.d, Act(iota, omega))),
        ev(Act(iota, d_derived(derived, omega))),
    )
    return _kernel_prove(lhs, rhs, method=ExpandAndSimplify(), registry=registry, engine=derived_engine(
            base,
            derived,
            conn,
            fr,
            registry=registry,
            projector=projector,
        ))


@prover()
def prove_projected_d_squared_associator(
    base: Algebroid,
    conn: Connection,
    fr: Frame,
    projector: LocalityProjector,
    alpha: Expr,
    u: Expr,
    v: Expr,
    w: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> ProofResult:
    """[ADM eqs (3.44)-(3.45)]: on E-1-forms the projected ``d̂²``
    does NOT vanish — it measures the ASSOCIATOR (Jacobiator
    combination, in the calculus orientation) of the projected
    modified bracket:

        (d̂(∇)² α)(u,v,w)
            = ⟨α, b̂(b̂(u,v),w) − b̂(b̂(u,w),v) + b̂(b̂(v,w),u)⟩

    (under the base ``anchor-morphism`` declaration, which kills the
    predator part). Identity form — ARBITRARY connection; the
    combination is exactly the abstract-calculus ``d²α`` obstruction shape,
    now for ``b̂``.

    Sign conventions: in JacoPy's sign conventions (the Palais
    formula as implemented by ``d_derived``; at ``ρ = 0``, a Lie
    algebra, ``d(dα)(u,v,w) = α([[u,v],w] − [[u,w],v] + [[v,w],u])``,
    consistent with [TW (A.5), arXiv:2409.11973]:
    ``d²μ(U,V,W) = … − μ(J(U,V,W))``) the identity closes in the form
    above; the opposite overall sign does not close
    (regression-tested in ``tests/test_citations.py``). The structure
    follows ADM (3.44)-(3.45)."""
    from jacopy.core.pairing import Pairing
    from jacopy.packages.metric_affine.e_bianchi import (
        projected_modified_bracket,
    )

    derived = derived_algebroid(base, conn, projector=projector)

    def bhat(p, q):
        return projected_modified_bracket(
            base, conn, fr, projector, p, q
        )

    node = MultiEval(
        d_derived(derived, d_derived(derived, alpha)),
        u,
        v,
        w,
        alternating=True,
        slot_kind="vector",
    )
    assoc = Sum(
        bhat(bhat(u, v), w),
        Neg(bhat(bhat(u, w), v)),
        bhat(bhat(v, w), u),
    )
    return _kernel_prove(node, Pairing(alpha, assoc), method=ExpandAndSimplify(), registry=registry, engine=derived_engine(
            base,
            derived,
            conn,
            fr,
            registry=registry,
            projector=projector,
        ))
