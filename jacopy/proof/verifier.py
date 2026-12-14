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
from jacopy.core.trust import same_value as _same  # THE Expr identity (never a caller's __eq__; K1 r2 K-1)
from jacopy.oracle.hook import oracle_mode
from jacopy.proof.chain import ProofChain
from jacopy.proof.expansion import ExpansionEngine
from jacopy.proof.replay import SealedChain
from jacopy.proof.step import ProofStep, _mint
from jacopy.proof.strategies import (
    AgreementOnGenerators,
    DerivedBracketStrategy,
    ExpandAndSimplify,
    ProofFailure,
    Strategy,
)


class CertifiedChain(SealedChain):
    """The chain :func:`show_equal` returns: THE kernel's sealed CLOSED
    transcript, carrying the conditions the verdict rests on — its
    ``requires`` (registry declarations, caller assumptions such as the
    equation a symbolic ``Graded`` declaration states), exactly the
    :class:`~jacopy.proof.result.ProofResult` ``requires`` of the same
    certification (K-SAG F26-T T0.0 gate r1, K1 K-6: every verdict path
    exposes its recorded conditions). Still a :class:`ProofChain`, but
    sealed (:class:`~jacopy.proof.replay.SealedChain`; K-SAG F26 core round,
    mk-A1): no step is appended after the verdict, and ``requires`` is
    read-only."""

    __slots__ = ("_requires",)

    def __init__(self, steps=(), requires=()) -> None:
        self._requires = tuple(requires)
        super().__init__(steps)

    @property
    def requires(self) -> tuple:
        return self._requires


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
    (:func:`jacopy.proof.result.certify`), as a :class:`CertifiedChain`
    carrying the verdict's ``requires``, else :class:`ProofFailure`.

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
    from jacopy.proof.result import engine_failure, incidents_text, with_incidents

    from jacopy.central.objects.kind import typing_run
    from jacopy.proof.strategies import check_strategy

    strat = check_strategy(strategy) if strategy is not None else ExpandAndSimplify()
    with typing_run(), oracle_mode(oracle), rule_incidents() as incidents:
        try:
            # a strategy's prove raises only ProofFailure (THE engine
            # boundary, jacopy.proof.strategies.gated_prove)
            chain = strat.prove(lhs, rhs, registry=registry, engine=engine)
        except ProofFailure as exc:
            from jacopy.proof.expansion import caller_interrupt  # noqa: WPS433
            from jacopy.proof.result import strategy_cause  # noqa: WPS433

            inner = strategy_cause(exc)
            if caller_interrupt(inner):
                raise inner  # the caller's interrupt reaches the caller (K-SAG F26 core round, caller-interrupt)
            # a library rule that raised makes prove's verdict ERROR (with_incidents): the same verdict and reason
            # here (K-SAG F26 package follow-up round 2, item 5)
            failed = with_incidents(engine_failure(Goal(lhs, rhs), exc), incidents)
            if failed.status == "ERROR":
                raise ProofFailure(f"ERROR: {failed.reason}", report=exc.report, residual=exc.residual) from exc
            text = incidents_text(incidents)
            if text:
                raise ProofFailure(f"{exc}\n{text}", report=exc.report, residual=exc.residual) from exc
            raise
        result = with_incidents(certify(Goal(lhs, rhs), chain, registry=registry, engine=engine, oracle=oracle,
                                        oracle_kw={"source": f"show_equal:{type(strat).__name__}"}), incidents)
    if not result.closed:
        raise ProofFailure(f"{result.status}: {result.reason or 'the chain does not close the goal'}",
                           residual=result.residual)
    return CertifiedChain(result.chain.steps, result.requires)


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
        goal, failure = _jacobi_goal(bracket, a, b, c, registry)
        if failure is not None:
            return failure
        jacobi_sum = goal.lhs
        try:
            chain = DerivedBracketStrategy().prove_jacobi(bracket, a, b, c, registry=registry)
        except Exception as exc:  # noqa: BLE001 - THE engine boundary
            return engine_failure(goal, exc)
        return certify(goal, chain, registry=registry, oracle_kw={"source": "prove_jacobi:derived"})
    goal, failure = _jacobi_goal(bracket, a, b, c, registry)
    if failure is not None:
        return failure
    obstruction = goal.lhs
    try:
        return certify(goal, _jacobi_chain(bracket, obstruction, registry, engine, strategy), registry=registry,
                       engine=engine, oracle_kw={"source": "prove_jacobi"})
    except Exception as exc:  # noqa: BLE001 - THE engine boundary
        return engine_failure(goal, exc)


def _jacobi_goal(bracket, a, b, c, registry):
    """THE goal of :func:`prove_jacobi`, built once (K4X-A K-1): ``(Goal(the
    signed cyclic Jacobi sum, 0), None)``; when the signed sum cannot be built
    (undeterminable Koszul signs, a bracket that raises), ``(goal,
    RESIDUAL result)`` whose goal is still the JACOBI statement on ``(a, b,
    c)`` — the three cyclic terms ``[x, [y, z]]`` with their signs left
    undetermined, named in the reason — never another identity the caller
    did not ask about. Any exception is THE engine boundary's to report."""
    from jacopy.core.expr import Sum
    from jacopy.proof.result import Goal, engine_failure

    try:
        return Goal(bracket.graded_jacobi_obstruction(a, b, c, registry), Integer(0)), None
    except Exception as exc:  # noqa: BLE001 - THE engine boundary (prove's)
        cyclic = Sum(*(BracketApply(bracket, x, BracketApply(bracket, y, z)) for x, y, z in ((a, b, c), (b, c, a), (c, a, b))))
        goal = Goal(cyclic, Integer(0))
        failure = engine_failure(goal, exc)  # re-raises the caller's interrupt
        import dataclasses

        # the goal could not be STATED (its signs): no proof ran, and the documented answer is a RESIDUAL on the
        # Jacobi statement naming why — an exception of the library's own code keeps that answer here (the
        # ERROR status of K-SAG F26 core round, mk-A2, is for an exception raised while a proof RUNS)
        return goal, dataclasses.replace(
            failure, status="RESIDUAL", error=None, residual=failure.residual if failure.residual is not None
            else cyclic,
            reason=f"the cyclic Jacobi sum on ({a._repr_inner()}, {b._repr_inner()}, {c._repr_inner()}) "
                   f"could not be built with its Koszul signs (its terms are shown unsigned): {failure.reason}")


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
    flattened, unfold = _recorded_unfold(obstruction, registry)
    chain = ProofChain([unfold] if unfold is not None else [])
    strat = strategy if strategy is not None else ExpandAndSimplify()
    from jacopy.proof.result import certified_chain

    # the embedded sub-proof is the kernel's to judge (KS-5), not the strategy's word
    inner = certified_chain(strat, flattened, Integer(0), registry=registry, engine=engine)
    chain.extend(inner)
    return chain


def _recorded_unfold(expr: Expr, registry):
    """THE recorded bracket unfolding (K-SAG F25-4, K4X-A K-3; one helper for
    :func:`prove_jacobi` and :func:`prove_equivalence`): ``(flattened, step)``
    — every :class:`BracketApply` in ``expr`` replaced by its definition
    (:func:`_expand_all_brackets`) as ONE minted ``bracket-expand`` step whose
    registry facts are the reads the unfolding made; ``step`` is ``None``
    when nothing unfolds.

    A bracket whose class is the CALLER's (a caller subclass of a library
    bracket included) unfolds by the caller's own definition: the step
    records it as a ``caller`` requirement and names the class, exactly as
    the engine records a caller's rule class (K-SAG F25G4 S-2 / K2 K-4; one
    caller-code test, :func:`jacopy.proof.declarations.caller_code_classes`).
    The library's definition never stands in for the caller's."""
    from jacopy.core.registry import track_reads
    from jacopy.proof.registry_facts import facts_from_log

    callers: list = []
    with track_reads() as _log:
        flattened = _expand_all_brackets(expr, registry, callers)
    if _same(flattened, expr):
        return flattened, None
    justification = "expand bracket nodes by definition"
    if callers:
        justification += f" [caller bracket {', '.join(callers)}]"
    return flattened, _mint(ProofStep(
        expr,
        flattened,
        rule="bracket-expand",
        key=("strategy", "bracket-expand"),
        registry_facts=facts_from_log(_log),
        justification=justification,
    ))


class _UnfoldBracketsThen(Strategy):
    """The bracket-equivalence proposal: unfold both sides' brackets as
    recorded steps (:func:`_recorded_unfold`), then the inner strategy's
    chain between the unfolded sides — in whichever endpoint form it
    proposes (``lhs→rhs``: the right side's unfolding read backwards closes
    it; ``lhs−rhs→0``: both unfoldings rewrite the difference first)."""

    name = "UnfoldBrackets"

    def __init__(self, inner: Strategy) -> None:
        self._inner = inner

    def prove(self, lhs, rhs, *, registry=None, engine=None):
        from jacopy.core.expr import Neg, Sum
        from jacopy.proof.result import _is_gate_step, _reversed_step

        lf, unfold_l = _recorded_unfold(lhs, registry)
        rf, unfold_r = _recorded_unfold(rhs, registry)
        from jacopy.proof.result import certified_chain

        inner = list(certified_chain(self._inner, lf, rf, registry=registry, engine=engine).steps)
        work = [s for s in inner if not _is_gate_step(s)]
        lead = [s for s in (unfold_l, unfold_r) if s is not None]
        if work and _same(work[0].before, Sum(lf, Neg(rf))) and not _same(lf, rf):
            return ProofChain(lead + inner)  # the obstruction form
        tail = [_reversed_step(unfold_r)] if unfold_r is not None else []
        return ProofChain(([unfold_l] if unfold_l is not None else []) + inner + tail)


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
        # the goal is the ASKED statement [a, b]_1 = [a, b]_2; the unfolding
        # (nested BracketApply nodes product_rule can't rebuild, as in
        # prove_jacobi) is a recorded step whose registry reads are the
        # result's hypotheses (K4X-A K-3)
        strat = strategy if strategy is not None else ExpandAndSimplify()
        return prove(BracketApply(stmt1, a, b), BracketApply(stmt2, a, b), method=_UnfoldBracketsThen(strat),
                     registry=registry, engine=engine)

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
    expr: Expr, registry: Optional[PropertyRegistry], callers: Optional[list] = None
) -> Expr:
    """Recursively replace every :class:`BracketApply` with its expansion.

    Walks the tree bottom-up; on a :class:`BracketApply` node the
    bracket's own :meth:`~jacopy.brackets.base.GradedBracket.expand`
    produces the defining formula, which is then re-walked so nested
    bracket nodes inside the expansion get unfolded too. Every other node
    is walked through EVERY edge, the ``rewritable_slots`` as the children
    (THE descent of the tree passes,
    :func:`jacopy.algorithms.base.pass_edges`; K-SAG F26-MEK item 6: a
    bracket node in the slot of ``[·,·]_VF`` — what an SN bracket of two
    vector fields unfolds to — is unfolded as one in a child is), and
    rebuilt with THE rebuild (:func:`jacopy.core.fields.rebuild`). A caller's
    bracket that unfolds is noted on the open read log (a ``caller``
    requirement) and its class name appended to ``callers``.
    """
    from jacopy.algorithms.base import pass_edges, pass_scope
    from jacopy.core.fields import rebuild

    if callers is None:
        callers = []
    bracket = isinstance(expr, BracketApply)
    if bracket:
        expanded = _unfold_once(expr, registry, callers)
        if not _same(expanded, expr):
            return _expand_all_brackets(expanded, registry, callers)
        # an INERT bracket (unsupported shape: expand() returns the
        # node itself) — re-walking it would never terminate
        # (RecursionError). Expand its operands (its edges, as any
        # node's below); if they changed, the rebuilt bracket gets ONE
        # more expansion attempt (its operands may now have a supported
        # shape). Terminates: every recursive call is on a strictly
        # expanded operand or on an expansion result, as in the
        # non-inert case.
    old = pass_edges(expr)
    if not old:
        return expr
    with pass_scope(expr):
        new = tuple(_expand_all_brackets(e, registry, callers) if isinstance(e, Expr) else e for e in old)
    if all(_same(n, o) for n, o in zip(new, old)):
        return expr
    rebuilt = rebuild(expr, new)
    if bracket:
        again = _unfold_once(rebuilt, registry, callers)
        if not _same(again, rebuilt):
            return _expand_all_brackets(again, registry, callers)
    return rebuilt


def _unfold_once(node: BracketApply, registry, callers: list) -> Expr:
    """``node`` by its bracket's definition; a caller's bracket that
    unfolds is noted (a ``caller`` requirement on the read log, its class
    name in ``callers``)."""
    from jacopy.core.trust import note_user_declaration
    from jacopy.proof.declarations import caller_code_classes

    out = node.expand(registry)
    if not _same(out, node):
        for name in caller_code_classes((node.bracket,)):
            note_user_declaration(node.bracket, "defines the expansion of its bracket nodes")
            if name not in callers:
                callers.append(name)
    return out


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
