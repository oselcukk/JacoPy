"""
Public proof API.

High-level entry points that select a :class:`Strategy`, feed it a
pair of expressions, and hand the proposed chain to THE proof kernel
(:func:`jacopy.proof.result.certify`): :func:`prove_jacobi` (with
automatic dispatch to :class:`DerivedBracketStrategy` for derived
brackets), :func:`prove_equivalence` and :func:`prove_operator_equation`
(uses :class:`AgreementOnGenerators`) return a
:class:`~jacopy.proof.result.ProofResult`; :func:`show_equal` is the
assertion form — the kernel-sealed chain, or :class:`ProofFailure`;
:func:`unroll_property` reads a :class:`Property`'s provenance and
surfaces the axioms it rests on (a record, not a proof).

The verifier module is the intended entry point for application
code, strategies and engines are plumbing that callers rarely name
directly.
"""

from __future__ import annotations

from typing import Any, Optional

from jacopy.brackets.base import BracketApply, GradedBracket
from jacopy.brackets.derived import DerivedBracket, VanishingCondition
from jacopy.core.expr import Expr, Integer
from jacopy.core.properties import Property, Provenance
from jacopy.core.registry import PropertyRegistry
from jacopy.oracle.hook import oracle_mode
from jacopy.proof.chain import ProofChain
from jacopy.proof.expansion import ExpansionEngine
from jacopy.proof.step import ProofStep, _mint
from jacopy.proof.strategies import (
    AgreementOnGenerators,
    DerivedBracketStrategy,
    ExpandAndSimplify,
    ProofFailure,
    Strategy,
)


def show_equal(
    lhs: Expr,
    rhs: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
    strategy: Optional[Strategy] = None,
    engine: Optional[ExpansionEngine] = None,
    oracle: Optional[str] = None,
) -> ProofChain:
    """Assert ``lhs == rhs``: the transcript THE kernel sealed CLOSED
    (:func:`jacopy.proof.result.certify`), else :class:`ProofFailure`.

    The default strategy is :class:`ExpandAndSimplify` with the standard
    expansion engine; the strategy only proposes the chain. A goal the
    gate refuses, a residual, an UNVERIFIED chain (not replayable) and an
    exception raised by a rule all raise :class:`ProofFailure` (message
    and ``residual`` say which). ``oracle`` overrides ``JACOPY_ORACLE``
    for this call (model-oracle falsifier on the closure; default off).
    :func:`jacopy.proof.prove` is the non-raising form (a
    :class:`~jacopy.proof.result.ProofResult`)."""
    from jacopy.proof.result import Goal, certify

    from jacopy.proof.expansion import rule_incidents
    from jacopy.proof.result import incidents_text

    from jacopy.proof.strategies import check_strategy

    strat = check_strategy(strategy) if strategy is not None else ExpandAndSimplify()
    with oracle_mode(oracle), rule_incidents() as incidents:
        try:
            # a strategy's prove raises only ProofFailure (THE engine
            # boundary, jacopy.proof.strategies.gated_prove)
            chain = strat.prove(lhs, rhs, registry=registry, engine=engine)
        except ProofFailure as exc:
            text = incidents_text(incidents)
            if text:
                raise ProofFailure(f"{exc}\n{text}", report=exc.report, residual=exc.residual) from exc
            raise
        result = certify(Goal(lhs, rhs), chain, registry=registry, engine=engine, oracle=oracle,
                         oracle_kw={"source": f"show_equal:{type(strat).__name__}"})
    if not result.closed:
        raise ProofFailure(f"{result.status}: {result.reason or 'the chain does not close the goal'}",
                           residual=result.residual)
    return result.chain


def prove_jacobi(
    bracket: GradedBracket,
    a: Expr,
    b: Expr,
    c: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
    engine: Optional[ExpansionEngine] = None,
    strategy: Optional[Strategy] = None,
) -> "ProofResult":
    """Prove the graded Jacobi identity on ``(a, b, c)`` for ``bracket``;
    THE kernel's :class:`~jacopy.proof.result.ProofResult` (goal: the
    cyclic Jacobi sum ``= 0``).

    Dispatches on the bracket type:

    * a :class:`DerivedBracket` is handled by
      :class:`DerivedBracketStrategy`, one theorem step replaces the
      triple Jacobi sum with the universal obstruction ``[Q, Q]_base``,
      which is then simplified to zero.
    * any other :class:`GradedBracket` falls back to
      :meth:`GradedBracket.graded_jacobi_obstruction` and runs
      :class:`ExpandAndSimplify` (or a caller-supplied ``strategy``)
      against :class:`Integer` ``0``.

    ``strategy`` is only consulted on the generic path; passing one
    together with a :class:`DerivedBracket` has no effect, since the
    derived-bracket theorem is preferred whenever it applies. A path that
    does not close is a ``RESIDUAL`` (its reason says why); the
    derived-bracket path's theorem step is a citation the kernel cannot
    replay, so that path is ``UNVERIFIED``.
    """
    from jacopy.proof.result import Goal, certify, engine_failure
    from jacopy.proof.strategies import check_strategy

    if strategy is not None:
        check_strategy(strategy)
    if isinstance(bracket, DerivedBracket):
        try:
            jacobi_sum = bracket.graded_jacobi_obstruction(a, b, c, registry)
        except ValueError as exc:
            return engine_failure(Goal(BracketApply(bracket, a, b), Integer(0)), exc)
        goal = Goal(jacobi_sum, Integer(0))
        try:
            chain = DerivedBracketStrategy().prove_jacobi(bracket, a, b, c, registry=registry)
        except Exception as exc:  # noqa: BLE001 - THE engine boundary
            return engine_failure(goal, exc)
        return certify(goal, chain, registry=registry, oracle_kw={"source": "prove_jacobi:derived"})
    try:
        obstruction = bracket.graded_jacobi_obstruction(a, b, c, registry)
    except ValueError as exc:
        return engine_failure(Goal(BracketApply(bracket, a, b), Integer(0)), exc)
    goal = Goal(obstruction, Integer(0))
    try:
        return certify(goal, _jacobi_chain(bracket, obstruction, registry, engine, strategy), registry=registry,
                       engine=engine, oracle_kw={"source": "prove_jacobi"})
    except Exception as exc:  # noqa: BLE001 - THE engine boundary
        return engine_failure(goal, exc)


def _jacobi_chain(bracket, obstruction, registry, engine, strategy) -> ProofChain:
    """The generic Jacobi chain: unfold the bracket nodes, then the
    strategy's proposal for ``flattened = 0``."""
    # `product_rule` can't reconstruct a :class:`BracketApply` from its
    # children alone (the bracket reference isn't one of them), so any
    # residual bracket node downstream breaks the ExpandAndSimplify
    # pipeline. Unfold every bracket node to its definitional form here
    #, the pipeline then only sees ordinary :class:`Sum` / :class:`Neg`
    # / :class:`Product` / atom shapes. Once a bracket-aware
    # definition is added to :class:`ExpansionEngine`, this pre-pass can move
    # into the engine and drop from the verifier layer.
    from jacopy.core.registry import track_reads
    from jacopy.proof.registry_facts import facts_from_log

    with track_reads() as _log:
        flattened = _expand_all_brackets(obstruction, registry)
    chain = ProofChain()
    if flattened != obstruction:
        chain.append(
            _mint(ProofStep(
                obstruction,
                flattened,
                rule="bracket-expand",
                key=("strategy", "bracket-expand"),
                registry_facts=facts_from_log(_log),
                justification="expand bracket nodes by definition",
            ))
        )
    strat = strategy if strategy is not None else ExpandAndSimplify()
    inner = strat.prove(flattened, Integer(0), registry=registry, engine=engine)
    chain.extend(inner)
    return chain


def prove_equivalence(
    stmt1: Any,
    stmt2: Any,
    *operands: Expr,
    registry: Optional[PropertyRegistry] = None,
    engine: Optional[ExpansionEngine] = None,
    strategy: Optional[Strategy] = None,
) -> "ProofResult":
    """Prove two definitions (or statements) are equivalent; THE kernel's
    :class:`~jacopy.proof.result.ProofResult`.

    The helper dispatches on the type pair so that callers can use a
    single verb regardless of whether they're comparing brackets,
    vanishing conditions, or raw expressions:

    * ``GradedBracket, GradedBracket`` with two trailing :class:`Expr`
      operands ``a, b``, expands each bracket on ``(a, b)`` and proves
      the two expansions equal. This is the classical-vs-derived
      bracket equivalence the package uses for Koszul, Poisson, and
      Courant identifications.
    * ``VanishingCondition, VanishingCondition``, proves the two
      obstructions are equal as expressions. Two conditions with equal
      obstructions describe the same constraint even when their display
      names differ; callers typically use this to relate e.g.
      ``[Θ + H, Θ + H]_SN = 0`` to ``dH = 0``.
    * ``Expr, Expr``, straight aliasing of :func:`show_equal`, provided
      so a caller can write ``prove_equivalence`` without switching
      verbs mid-file.

    The sub-proof uses :class:`ExpandAndSimplify` by default;
    ``strategy`` overrides it (it proposes, the kernel decides). A
    residual is a ``RESIDUAL`` result; unsupported type combinations
    raise :class:`TypeError`.
    """
    from jacopy.proof.result import prove
    from jacopy.proof.strategies import check_strategy

    if strategy is not None:
        check_strategy(strategy)
    if isinstance(stmt1, GradedBracket) and isinstance(stmt2, GradedBracket):
        if len(operands) != 2:
            raise TypeError(
                "prove_equivalence on two GradedBrackets requires exactly "
                "two trailing Expr operands (a, b)"
            )
        a, b = operands
        if not isinstance(a, Expr) or not isinstance(b, Expr):
            raise TypeError(
                "prove_equivalence bracket operands must be Expr instances"
            )
        lhs = stmt1.expand(a, b, registry)
        rhs = stmt2.expand(a, b, registry)
        # Both sides may still contain nested BracketApply nodes that
        # product_rule can't rebuild (same limitation as prove_jacobi),
        # so flatten before handing off.
        lhs_flat = _expand_all_brackets(lhs, registry)
        rhs_flat = _expand_all_brackets(rhs, registry)
        strat = strategy if strategy is not None else ExpandAndSimplify()
        return prove(lhs_flat, rhs_flat, method=strat, registry=registry, engine=engine)

    if isinstance(stmt1, VanishingCondition) and isinstance(stmt2, VanishingCondition):
        if operands:
            raise TypeError(
                "prove_equivalence on VanishingConditions takes no operands"
            )
        strat = strategy if strategy is not None else ExpandAndSimplify()
        return prove(stmt1.obstruction, stmt2.obstruction, method=strat, registry=registry, engine=engine)

    if isinstance(stmt1, Expr) and isinstance(stmt2, Expr):
        if operands:
            raise TypeError(
                "prove_equivalence on Expr pair takes no additional operands"
            )
        strat = strategy if strategy is not None else ExpandAndSimplify()
        return prove(stmt1, stmt2, method=strat, registry=registry, engine=engine)

    raise TypeError(
        f"prove_equivalence: unsupported pair "
        f"({type(stmt1).__name__}, {type(stmt2).__name__}); "
        f"expected two GradedBrackets, two VanishingConditions, or two Exprs"
    )


def _expand_all_brackets(
    expr: Expr, registry: Optional[PropertyRegistry]
) -> Expr:
    """Recursively replace every :class:`BracketApply` with its expansion.

    Walks the tree bottom-up; on a :class:`BracketApply` node the
    bracket's own :meth:`~jacopy.brackets.base.GradedBracket.expand`
    produces the defining formula, which is then re-walked so nested
    bracket nodes inside the expansion get unfolded too. Non-bracket
    nodes rebuild structurally via :meth:`Expr._rebuild`.
    """
    if isinstance(expr, BracketApply):
        expanded = expr.expand(registry)
        if expanded != expr:
            return _expand_all_brackets(expanded, registry)
        # an INERT bracket (unsupported shape: expand() returns the
        # node itself) — re-walking it would never terminate
        # (RecursionError). Expand its operands; if they
        # changed, the rebuilt bracket gets ONE more expansion attempt
        # (its operands may now have a supported shape). Terminates:
        # every recursive call is on a strictly expanded operand or on
        # an expansion result, as in the non-inert case.
        a = _expand_all_brackets(expr.a, registry)
        b = _expand_all_brackets(expr.b, registry)
        if a == expr.a and b == expr.b:
            return expr
        rebuilt = BracketApply(expr.bracket, a, b)
        again = rebuilt.expand(registry)
        if again != rebuilt:
            return _expand_all_brackets(again, registry)
        return rebuilt
    if expr.is_atom:
        return expr
    new_children = tuple(_expand_all_brackets(c, registry) for c in expr.children)
    if new_children == tuple(expr.children):
        return expr
    return expr._rebuild(new_children)


def prove_operator_equation(
    op1: Expr,
    op2: Expr,
    algebra: Any,
    *,
    registry: Optional[PropertyRegistry] = None,
    engine: Optional[ExpansionEngine] = None,
    sub_strategy: Optional[Strategy] = None,
) -> "ProofResult":
    """Prove the operator equation ``op1 == op2`` on ``algebra``; THE
    kernel's :class:`~jacopy.proof.result.ProofResult`.

    ``prove(op1, op2, method=AgreementOnGenerators(algebra, …))``: two
    graded derivations that agree on a generating set extend uniquely to
    equal operators; the goal gate types the APPLIED sides ``op(g)`` on
    each generator. ``algebra`` must expose a ``generators`` property,
    :class:`~jacopy.calculus.exterior_algebra.ExteriorAlgebra` is the
    canonical example. ``sub_strategy`` is forwarded to
    :class:`AgreementOnGenerators` and controls the per-generator
    element-level proof (defaults to :class:`ExpandAndSimplify`). A
    degree mismatch or a failing generator is a ``RESIDUAL`` with its
    reason.
    """
    from jacopy.proof.result import prove

    strat = AgreementOnGenerators(algebra, sub_strategy=sub_strategy)
    return prove(op1, op2, method=strat, registry=registry, engine=engine)


def unroll_property(prop: Property) -> ProofChain:
    """Surface the axioms / rule a :class:`Property` depends on.

    Behaviour:

    * :attr:`Provenance.AXIOM`, returns a one-step chain whose single
      :class:`ProofStep` is tagged ``"axiom"`` with a justification
      recording that the property is declared, not derived.
    * :attr:`Provenance.DERIVED`, returns a one-step chain tagged
      ``"theorem"`` whose justification names the
      :class:`~jacopy.core.properties.ProofRef` rule and lists the
      sources the property depends on.

    The chain is intentionally shallow. A :class:`ProofRef` today only
    carries a rule name and a tuple of source specifiers, there is
    no rehydratable proof tree to expand. Once the Theorem Book
    lets a :class:`ProofRef` resolve to a concrete proof builder,
    this helper will delegate to it and return the full unrolled
    chain; until then the one-step summary is the contract.
    """
    if not isinstance(prop, Property):
        raise TypeError("unroll_property requires a Property")

    # Build a marker Expr pair purely for the transcript's sake. The
    # ``before``/``after`` positions on a property-level step are a
    # bit artificial, the step isn't a rewrite, so we reuse the
    # property's repr on both sides to make the chain displayable.
    marker = _PropertyMarker(prop)

    chain = ProofChain()
    if prop.provenance is Provenance.AXIOM:
        chain.append(
            ProofStep(
                marker,
                marker,
                rule="axiom",
                justification=f"{type(prop).__name__} declared axiomatically",
                provenance_tag="axiom",
            )
        )
        return chain

    if prop.provenance is Provenance.DERIVED:
        ref = prop.proof
        assert ref is not None, "DERIVED property must carry a ProofRef"
        sources = ", ".join(ref.sources) if ref.sources else "no recorded sources"
        chain.append(
            ProofStep(
                marker,
                marker,
                rule=ref.rule,
                justification=(
                    f"{type(prop).__name__} derived by {ref.rule}; "
                    f"sources: {sources}"
                ),
                provenance_tag="theorem",
            )
        )
        return chain

    raise ProofFailure(
        f"unknown provenance on property {prop!r}"
    )


class _PropertyMarker(Expr):
    """Placeholder :class:`Expr` that labels a :class:`ProofStep` whose
    subject is a :class:`Property`, not an expression rewrite.

    :func:`unroll_property` records a property-level fact as a single
    :class:`ProofStep`. Step construction requires both ``before`` and
    ``after`` to be :class:`Expr`, so we wrap the property in this
    minimal atom-like node. Its only job is to render the property
    name when :meth:`~jacopy.proof.step.ProofStep.format` asks.
    """

    __slots__ = ("_prop",)

    def __init__(self, prop: Property) -> None:
        self._prop = prop

    @property
    def prop(self) -> Property:
        return self._prop

    @property
    def children(self) -> tuple:
        return ()

    def _key(self) -> Any:
        return (type(self._prop).__name__, self._prop)

    def _repr_inner(self) -> str:
        return type(self._prop).__name__
