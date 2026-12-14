"""
Proof strategies, algorithms that take two expressions and close the
gap between them with a :class:`ProofChain`.

The base :class:`Strategy` interface and :class:`ExpandAndSimplify`
are complemented by :class:`AgreementOnGenerators` (operator-level equality via
derivation-extension), :class:`UnrollToFoundations`
(theorem-mode unrolling), and :class:`DerivedBracketStrategy`
(bracket-level Jacobi via the derived-bracket theorem).

The convention: a strategy either returns a non-empty
:class:`ProofChain` whose final step witnesses closure (typically
``after == 0``), or raises :class:`ProofFailure` with the residual. A
caller can then inspect the residual to understand what axiom or
grading declaration is missing.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Optional, Protocol, Tuple, runtime_checkable

from jacopy.algebra.derivation import Act, degree_of
from jacopy.algorithms.product_rule import product_rule
from jacopy.algorithms.simplify import simplify
from jacopy.brackets.derived import DerivedBracket
from jacopy.core.expr import Expr, Integer, Neg, Sum
from jacopy.core.trust import same_value
from jacopy.errors import ProofFailure
from jacopy.core.registry import PropertyRegistry
from jacopy.proof.registry_facts import in_registry_context
from jacopy.core.symbolic_degree import Degree
from jacopy.proof.chain import ProofChain
from jacopy.proof.expansion import ExpansionEngine, caller_interrupt, default_engine
from jacopy.proof.step import ProofStep, _mint


# ProofFailure lives in the error hierarchy (jacopy.errors); re-exported here.


def gated_prove(method):
    """THE entry of a strategy's ``prove(self, lhs, rhs, *, registry=…)``:
    the body runs in its registry context
    (:func:`~jacopy.proof.registry_facts.in_registry_context`) and only
    after THE prove gate (:func:`jacopy.proof.result.goal_gate`, shared
    with :func:`jacopy.proof.result.prove` and the kernel
    :func:`jacopy.proof.result.certify`; K-SAG F25): an ill-typed goal
    or one that cannot be typed fails with :class:`ProofFailure` (never
    closes) before any rewrite runs. An operator equation
    (:meth:`Strategy.gate_generators`) is typed applied to each
    generator. Every :class:`Strategy` subclass's ``prove`` is wrapped
    automatically (:meth:`Strategy.__init_subclass__`) — a caller's own
    strategy included; applying it twice is a no-op."""
    import functools

    if getattr(method, "__jacopy_gated__", False):
        return method

    @functools.wraps(method)
    def wrapper(self, lhs, rhs, *args, **kwargs):
        from jacopy.core.registry import track_reads  # noqa: WPS433
        from jacopy.proof.result import entry_gate, gate_declarations_step  # noqa: WPS433 - result imports this module

        with track_reads() as gate_log:
            gate = entry_gate(lhs, rhs, kwargs.get("registry"), strategy=self)
        if gate is not None:
            status, reason = gate
            residual = lhs if same_value(rhs, Integer(0)) else Sum(lhs, Neg(rhs))
            raise ProofFailure(f"{status}: {reason}", residual=residual)
        try:
            chain = method(self, lhs, rhs, *args, **kwargs)
        except ProofFailure:
            raise
        except Exception as exc:  # noqa: BLE001 - THE engine boundary: a strategy raises only ProofFailure
            if caller_interrupt(exc):
                raise  # the caller's interrupt is no failure of the strategy: it reaches the caller as itself
            if isinstance(exc, TypeError) and not _binds(method, self, lhs, rhs, args, kwargs):
                raise  # a call that does not match the strategy's signature is the caller's error
            residual = lhs if same_value(rhs, Integer(0)) else Sum(lhs, Neg(rhs))
            raise ProofFailure(_boundary_verdict(lhs, rhs, exc), residual=residual) from exc
        if not isinstance(chain, ProofChain):
            _proposed_no_chain(self, lhs, rhs, chain)
        # the caller declarations the gate typed by: THE gate step first in the
        # transcript, where every record built from the chain sees it
        # (K-SAG F25-R, MERGE25 §8.1)
        start = chain.initial if len(chain) else lhs
        step = gate_declarations_step(start, gate_log)
        if step is None:
            return chain
        return ProofChain([step, *chain.steps])

    gated = in_registry_context(wrapper)
    gated.__jacopy_gated__ = True
    return gated


def check_strategy(obj, what: str = "strategy"):
    """``obj`` when it is a :class:`Strategy` instance (THE entry contract
    every prove entry shares with :func:`jacopy.proof.result.prove`'s
    ``method=``: only a Strategy's ``prove`` is gated automatically), else
    ``ValueError``."""
    if not isinstance(obj, Strategy):
        raise ValueError(f"{what} must be a Strategy instance, got {type(obj).__name__}")
    return obj


def _binds(method, *args) -> bool:
    """Does ``method(self, lhs, rhs, *args, **kwargs)`` match its signature?"""
    import inspect

    self, lhs, rhs, a, kw = args
    try:
        inspect.signature(method).bind(self, lhs, rhs, *a, **kw)
    except TypeError:
        return False
    return True


def _boundary_verdict(lhs, rhs, exc: BaseException) -> str:
    """The message of the :class:`ProofFailure` the strategy boundary raises for ``exc``: ``prove``'s own verdict
    on it (:func:`jacopy.proof.result.engine_failure`), as ``"<STATUS>: <reason>"`` — the library's own exception
    is ``ERROR: the library raised <type>: <message>``, a caller's code and a documented refusal ``RESIDUAL: the
    engine raised …`` (K-SAG F26 package follow-up round, item 3: ``show_equal`` and a direct ``strategy.prove``
    call show what ``prove`` shows)."""
    from jacopy.proof.result import Goal, engine_failure  # noqa: WPS433 - result imports this module

    try:
        goal = Goal(lhs, rhs)
    except (TypeError, ValueError):  # sides no goal holds (a direct call's own argument): the exception named
        return f"RESIDUAL: the engine raised {type(exc).__name__}: {exc}"
    verdict = engine_failure(goal, exc)
    return f"{verdict.status}: {verdict.reason}"


def _proposed_no_chain(strategy, lhs, rhs, value) -> None:
    """Raise the strategy boundary's :class:`ProofFailure` for a ``prove`` that returned ``value``, no
    :class:`ProofChain` — the verdict :func:`jacopy.proof.result.prove` gives (K-SAG F26 package follow-up round,
    item 3; audit finding cd1-show-equal-none): a caller's strategy proposed no chain (``RESIDUAL``); the library's
    own strategy is a library bug (``ERROR``, a ``TypeError``)."""
    from jacopy.core.trust import is_library_class  # noqa: WPS433

    text = f"{type(strategy).__name__}.prove must return a ProofChain, got {type(value).__name__}"
    residual = lhs if same_value(rhs, Integer(0)) else Sum(lhs, Neg(rhs))
    if is_library_class(type(strategy)):
        bug = TypeError(text)
        raise ProofFailure(_boundary_verdict(lhs, rhs, bug), residual=residual) from bug
    raise ProofFailure(f"the caller's strategy proposed no chain: {text}", residual=residual)


class Strategy(ABC):
    """Abstract base for equality proof strategies.

    A strategy PROPOSES a chain (``prove`` returns a
    :class:`ProofChain` or raises :class:`ProofFailure`); the verdict is
    THE kernel's (:func:`jacopy.proof.result.certify`, reached through
    :func:`jacopy.proof.prove` with ``method=<strategy>``). Every
    subclass's ``prove`` runs behind THE goal gate (:func:`gated_prove`,
    applied automatically): no strategy — a caller's own included —
    proposes a chain for a goal the gate refuses."""

    name: str = "strategy"

    def __init_subclass__(cls, **kwargs) -> None:
        super().__init_subclass__(**kwargs)
        own = cls.__dict__.get("prove")
        if own is not None and callable(own) and not getattr(own, "__isabstractmethod__", False):
            cls.prove = gated_prove(own)

    def gate_generators(self, lhs: Expr, rhs: Expr):
        """The generators an OPERATOR equation is claimed on (the goal gate
        types ``lhs(g) = rhs(g)`` for each), or ``None`` for an object
        equality (the default)."""
        return None

    @abstractmethod
    def prove(
        self,
        lhs: Expr,
        rhs: Expr,
        *,
        registry: Optional[PropertyRegistry] = None,
        engine: Optional[ExpansionEngine] = None,
    ) -> ProofChain:
        """Propose a :class:`ProofChain` witnessing ``lhs == rhs``.

        Raises :class:`ProofFailure` if the strategy cannot close the
        gap. Implementations may ignore either ``registry`` or
        ``engine`` depending on how they work.
        """


class ExpandAndSimplify(Strategy):
    """Default strategy: form the obstruction, expand, simplify, check ``0``.

    The plan names this `ExpandAndSimplify`: unfold every definition
    the engine knows about, then drive the canonical-form pipeline
    (``flatten`` / ``canonicalize`` / ``distribute`` / ``sort_product``
    / ``collect_terms``) until the residual settles. If it lands on
    :class:`Integer` ``0`` the proof closes; otherwise
    :class:`ProofFailure` carries the surviving residual.

    :mod:`product_rule` is run in between, definition rewrites often
    leave :class:`Act` over :class:`Product` composition and
    :class:`Act` over :class:`Sum` shapes that :func:`simplify` alone
    doesn't unfold. Running Leibniz / linearity expansion once is the
    minimum needed to reduce everyday Cartan-calculus equalities to
    cancellation.
    """

    name = "ExpandAndSimplify"

    @gated_prove
    def prove(
        self,
        lhs: Expr,
        rhs: Expr,
        *,
        registry: Optional[PropertyRegistry] = None,
        engine: Optional[ExpansionEngine] = None,
        max_steps: int = 1024,
    ) -> ProofChain:
        eng = engine if engine is not None else default_engine(registry=registry)
        chain = ProofChain()

        # Reflexive shortcut, syntactically identical, nothing to do.
        if same_value(lhs, rhs):
            chain.append(
                ProofStep(
                    lhs,
                    rhs,
                    rule="reflexive",
                    justification="lhs and rhs are syntactically identical",
                )
            )
            return chain

        obstruction: Expr = Sum(lhs, Neg(rhs))
        # the common normalization contract with this strategy's shape
        # (8 outer rounds, 64 inner, early stop at 0) and its one
        # convergence policy: a budget overrun of any kind raises
        # NormalizationBudgetExceeded (a ProofFailure)
        from jacopy.proof.normalize import normalize

        nf = normalize(
            eng, obstruction, registry, rounds=8, inner_rounds=64, max_steps=max_steps,
            record=True, stop_when=lambda e: same_value(e, Integer(0)),
        )
        chain.extend(nf.chain)
        if not nf.converged:
            from jacopy.proof.diagnostics import diagnose

            nf.require(
                f"ExpandAndSimplify on {lhs._repr_inner()[:200]} == {rhs._repr_inner()[:200]}",
                report=diagnose(nf.expr, registry=registry, engine=eng),
            )
        reduced = nf.expr
        if not same_value(reduced, Integer(0)):
            # Attach a structural diagnostic report so callers (and the
            # agent driving the proof) can see why the pipeline stalled
            # without re-deriving the residual by eye. Imported locally
            # to avoid a cycle with the diagnostics package import-time
            # rule-registration side effects.
            from jacopy.proof.diagnostics import diagnose

            report = diagnose(reduced, registry=registry, engine=eng)
            raise ProofFailure(
                f"ExpandAndSimplify left residual {reduced._repr_inner()} "
                f"when proving {lhs._repr_inner()} == {rhs._repr_inner()}",
                report=report,
                residual=reduced,
            )

        # If no intermediate step recorded a change (everything cancelled
        # inside ``Sum(lhs, Neg(rhs))`` via trivial ctor folds) still
        # log a closing step so the chain is non-empty.
        if not chain:
            chain.append(
                ProofStep(
                    obstruction,
                    reduced,
                    rule="simplify",
                    justification="obstruction cancels under canonical form",
                )
            )

        return chain


# --------------------------------------------------------------------- #
# AgreementOnGenerators                                                  #
# --------------------------------------------------------------------- #


@runtime_checkable
class _HasGenerators(Protocol):
    """Duck type for algebras AgreementOnGenerators can consume."""

    @property
    def generators(self) -> Tuple[Expr, ...]: ...  # pragma: no cover


def _operator_degree(op: Expr, registry: Optional[PropertyRegistry]) -> Degree:
    """Degree of an operator expression, handling a Sum of operators.

    :func:`degree_of` deliberately refuses to walk :class:`Sum` since a
    Sum has a single degree only when every term's degree agrees. For
    operator-level arguments to :class:`AgreementOnGenerators` that
    homogeneity is exactly the well-formedness condition we want to
    check, so this helper performs the walk and raises
    :class:`ValueError` when the summands disagree.
    """
    if isinstance(op, Sum):
        degrees = [_operator_degree(c, registry) for c in op.children]
        first = degrees[0]
        for other in degrees[1:]:
            if other != first:
                raise ValueError(
                    f"Operator sum has inhomogeneous degrees: {degrees}"
                )
        return first
    return degree_of(op, registry)


def _plain_atom(e: Expr, registry, kinds) -> bool:
    """The kernel's plain-symbol certificate
    (:func:`jacopy.proof.kernel.extensionality.plain_symbol`)."""
    from jacopy.proof.kernel.extensionality import plain_symbol

    return plain_symbol(e, registry, kinds)


def _is_derivation_expr(
    expr: Expr, registry: Optional[PropertyRegistry], generators=None
) -> bool:
    """Is ``expr`` a DERIVATION of the algebra ``generators`` produce?
    THE kernel decides (gate 3 K-2: one source): a derivation by
    :func:`~jacopy.proof.kernel.extensionality.derivation_signature`
    (library table operators, sums of one degree, ℝ-constant multiples,
    commuting function coefficients to the LEFT, graded commutators), and
    — when it carries a function coefficient — an algebra none of whose
    generators is declared non-commuting (an unknown algebra refuses). A
    composition, a caller's operator class, a coefficient to the right, a
    coefficient with a non-commuting leaf: refused."""
    from jacopy.proof.kernel.extensionality import derivation_signature, function_coefficients
    from jacopy.proof.validity import EmptyDomain, OnDomain, generators_validity

    if derivation_signature(expr, registry) is None:
        return False
    if generators is None:
        return not function_coefficients(expr, registry)  # a coefficient needs a known algebra

    class _Algebra:
        pass

    algebra = _Algebra()
    algebra.generators = tuple(generators)
    v = generators_validity(algebra, expr, expr, registry=registry)
    return not (isinstance(v, OnDomain) and isinstance(v.domain, EmptyDomain))


class AgreementOnGenerators(Strategy):
    """Operator equality from agreement on algebra generators.

    Two graded derivations of the same degree that agree on a
    generating set of the algebra extend uniquely to equal operators
    everywhere. This strategy discharges that uniqueness argument
    automatically:

    1. Both operators must have the same (well-defined, homogeneous)
       degree.
    2. For each generator ``g`` in ``algebra.generators``, a sub-proof
       closes the element-level equality ``lhs(g) == rhs(g)``.
    3. The parent :class:`ProofStep` records the conclusion, with each
       sub-proof's top step attached as a child so the transcript
       reads hierarchically.

    The sub-strategy defaults to :class:`ExpandAndSimplify`; callers
    who need a more specialized per-generator tactic can pass any
    :class:`Strategy`. A :class:`ProofFailure` in the sub-proof on any
    generator is re-raised, annotated with which generator failed,
    that pointer is usually the shortest path to the missing grading
    declaration or axiom.
    """

    name = "AgreementOnGenerators"

    def __init__(
        self,
        algebra: _HasGenerators,
        *,
        sub_strategy: Optional[Strategy] = None,
    ) -> None:
        if not hasattr(algebra, "generators"):
            raise TypeError(
                "AgreementOnGenerators requires an algebra with a "
                "'generators' property"
            )
        self._algebra = algebra
        self._sub = check_strategy(sub_strategy, "sub_strategy") if sub_strategy is not None else ExpandAndSimplify()

    def gate_generators(self, lhs: Expr, rhs: Expr):
        """An operator equation on the algebra: the goal gate types
        ``lhs(g) = rhs(g)`` for every generator (K-SAG F25 round 2,
        F25G K1 M-1: ``L_X = X`` on functions is well typed)."""
        return tuple(self._algebra.generators)

    @gated_prove
    def prove(
        self,
        lhs: Expr,
        rhs: Expr,
        *,
        registry: Optional[PropertyRegistry] = None,
        engine: Optional[ExpansionEngine] = None,
    ) -> ProofChain:
        # Degree well-formedness. The zero operator Integer(0) is
        # polymorphic in degree, it sits in every graded slot as the
        # unique element that vanishes, so an equality against it only
        # requires the non-zero side to have a well-defined homogeneous
        # degree.
        lhs_is_zero = same_value(lhs, Integer(0))
        rhs_is_zero = same_value(rhs, Integer(0))
        # SOUNDNESS GUARD: agreement on
        # generators determines an operator on the whole algebra ONLY
        # for derivations (first-order Leibniz operators). A
        # composition like D∘D has the degree of a derivation but is
        # NOT one — D²(x) = 0 on the generator x of ℝ[x] while
        # D²(x·x) = 2 for D(x) = 1. Refuse anything not certified as
        # a derivation expression.
        # the certificate's registry reads (the coefficient's kind and
        # commutativity, the generators' NonCommuting /
        # Graded answers) are HYPOTHESES of the step: a
        # theorem c·D = E proved with c a function must not be cited
        # where c is NonCommuting
        from jacopy.core.registry import track_reads
        from jacopy.proof.registry_facts import facts_from_log
        from jacopy.proof.validity import EmptyDomain, GeneratedSubalgebra, OnDomain, generators_validity

        # THE certificate is the kernel's (gate 3 K-2: one source): what
        # agreement on these generators concludes for these operators. An
        # empty conclusion — a side that is not a derivation of this algebra
        # (a composition, a caller's operator class, a coefficient that does
        # not commute with the algebra) — is a refusal, never a "proof" of
        # an identity valid nowhere. Its reads are the step's hypotheses.
        with track_reads() as _cert_log:
            validity = generators_validity(self._algebra, lhs, rhs, registry=registry)
        cert_facts = facts_from_log(_cert_log)
        if isinstance(validity, OnDomain) and isinstance(validity.domain, EmptyDomain):
            bad = [(label, side) for side, is_zero, label in ((lhs, lhs_is_zero, "lhs"), (rhs, rhs_is_zero, "rhs"))
                   if not is_zero and not _is_derivation_expr(side, registry, self._algebra.generators)]
            label, side = bad[0] if bad else ("lhs", lhs)
            raise ProofFailure(
                "AgreementOnGenerators applies to DERIVATIONS "
                f"only; {label} = {side!r} is not certified as "
                "one of this algebra (compositions of derivations are not "
                "derivations — prove the identity on the whole "
                "algebra instead, or supply a derivation-"
                "certified form)"
            )
        try:
            deg_lhs = (
                _operator_degree(lhs, registry) if not lhs_is_zero else None
            )
            deg_rhs = (
                _operator_degree(rhs, registry) if not rhs_is_zero else None
            )
        except ValueError as exc:
            raise ProofFailure(
                f"AgreementOnGenerators needs determinable degrees: {exc}"
            )
        if deg_lhs is not None and deg_rhs is not None and deg_lhs != deg_rhs:
            raise ProofFailure(
                f"Operators have distinct degrees: "
                f"|lhs| = {deg_lhs}, |rhs| = {deg_rhs}"
            )
        deg_for_step = deg_lhs if deg_lhs is not None else deg_rhs

        generators = self._algebra.generators
        if not generators:
            raise ProofFailure(
                "Algebra has no generators, cannot apply agreement strategy"
            )
        # SCALAR CONTRACT: an ℝ-constant
        # generator (numeral or exact Scalar atom) is annihilated by
        # every derivation and lies in the ground field — agreement on
        # it is automatic and certifies nothing, so it is dropped from
        # the certificate; the remaining generators must carry it.
        # The decision depends on registry answers ("g is Scalar", its
        # Graded): they are recorded as the parent step's hypotheses,
        # so a citation only works where the same facts hold.
        from jacopy.central.calculus.scalars import is_real_constant  # noqa: WPS433 - central imports this module

        constant, kept = [], []
        with track_reads() as _log:
            for g in generators:  # one pass
                (constant if is_real_constant(g, registry) else kept).append(g)
        generators = tuple(kept)
        # WHERE the conclusion may be substituted (J-002): agreement on
        # generators proves the APPLIED equality lhs(a) = rhs(a) for a in
        # the subalgebra the (kept) generators produce — an object
        # equality only for a certified generic function and two tangent
        # vector fields (the kernel's validity above); the constants
        # dropped above lie in every subalgebra
        if isinstance(validity, OnDomain) and isinstance(validity.domain, GeneratedSubalgebra):
            validity = OnDomain(GeneratedSubalgebra(generators))
        drop_facts = tuple(dict.fromkeys(cert_facts + facts_from_log(_log)))
        if not generators:
            raise ProofFailure(
                "AgreementOnGenerators: every generator is an ℝ-constant "
                f"({', '.join(g._repr_inner() for g in constant)} declared "
                "Scalar) — derivations vanish on them, agreement there "
                "certifies nothing; declare function generators Graded(0)"
            )

        # minted AFTER its children are attached (a minted step is sealed)
        parent = (ProofStep(
            lhs,
            rhs,
            key=("strategy", "agreement-on-generators"),
            registry_facts=drop_facts,
            validity=validity,
            rule=self.name,
            justification=(
                f"both of degree {deg_for_step}; agree on "
                f"{len(generators)} generator(s)"
                + (
                    f" (ℝ-constant generator(s) "
                    f"{', '.join(g._repr_inner() for g in constant)} "
                    "omitted: annihilated by every derivation)"
                    if constant else ""
                )
            ),
        ))

        for g in generators:
            lhs_on_g = Act(lhs, g)
            rhs_on_g = Act(rhs, g)
            try:
                sub_chain = self._sub.prove(
                    lhs_on_g,
                    rhs_on_g,
                    registry=registry,
                    engine=engine,
                )
            except ProofFailure as exc:
                raise ProofFailure(
                    f"AgreementOnGenerators failed on generator "
                    f"{g._repr_inner()}: {exc}"
                )
            # the premise lhs(g) = rhs(g) is THE kernel's to judge, not the
            # sub-strategy's word (K-SAG F25-4, K4X-A S-1): the conclusion
            # below is minted only over a certified sub-proof
            from jacopy.proof.result import Goal, certified_premise  # noqa: WPS433 - result imports this module

            try:
                sub_chain = certified_premise(
                    Goal(lhs_on_g, rhs_on_g), sub_chain, registry=registry, engine=engine,
                    what=f"the sub-proof on generator {g._repr_inner()}",
                )
            except ProofFailure as exc:
                raise ProofFailure(f"AgreementOnGenerators failed on generator {g._repr_inner()}: {exc}",
                                   residual=getattr(exc, "residual", None))
            # Attach the sub-proof under a per-generator child step so
            # the transcript tree reads as "agreement ← on g1, on g2, …".
            gen_step = ProofStep(
                lhs_on_g,
                rhs_on_g,
                rule="check-on-generator",
                key=("strategy", "check-on-generator"),
                justification=f"generator g = {g._repr_inner()}",
            )
            for s in sub_chain:
                gen_step.add_child(s)
            parent.add_child(_mint(gen_step))

        _mint(parent)
        chain = ProofChain([parent])
        return chain


# --------------------------------------------------------------------- #
# UnrollToFoundations                                                    #
# --------------------------------------------------------------------- #


class UnrollToFoundations(Strategy):
    """Meta-strategy: run an inner strategy against a foundational engine.

    The wrapped :class:`Strategy` sees an :class:`ExpansionEngine`
    switched into ``"foundational"`` mode, every theorem-classified
    :class:`Definition` fires as usual, but the resulting
    :class:`ProofStep` carries the theorem's own sub-proof attached as
    children rather than being taken as given. Axioms still appear as
    leaves, so the transcript bottoms out exactly at the declared
    foundations of the theory — and at the library theorems CITED without
    a mechanized general proof (:attr:`Definition.cited_theorem`), whose
    step says "cited theorem, no derivation inlined" with its literature
    citation instead of a derivation.

    This is the proof mode the plan calls "full unroll": you pay the
    construction cost of every theorem's justification, but the chain
    is self-contained. When a caller passes an ``engine`` that is
    already foundational the strategy uses it verbatim; an efficient
    engine is rebuilt via :meth:`ExpansionEngine.with_mode`, and
    ``engine=None`` falls back to :func:`default_engine` in
    foundational mode.
    """

    name = "UnrollToFoundations"

    def __init__(self, inner: Strategy) -> None:
        if not isinstance(inner, Strategy):
            raise TypeError("UnrollToFoundations requires an inner Strategy")
        self._inner = inner

    @property
    def inner(self) -> Strategy:
        return self._inner

    @gated_prove
    def prove(
        self,
        lhs: Expr,
        rhs: Expr,
        *,
        registry: Optional[PropertyRegistry] = None,
        engine: Optional[ExpansionEngine] = None,
    ) -> ProofChain:
        if engine is None:
            eng = default_engine(registry=registry, mode="foundational")
        elif engine.mode == "foundational":
            eng = engine
        else:
            eng = engine.with_mode("foundational")
        return self._inner.prove(lhs, rhs, registry=registry, engine=eng)


# --------------------------------------------------------------------- #
# DerivedBracketStrategy                                                 #
# --------------------------------------------------------------------- #


class DerivedBracketStrategy:
    """Apply the Derived Bracket Theorem to discharge Jacobi.

    The theorem [Kosmann-Schwarzbach; the year of the original reference (1996 or 2004) is not yet confirmed, see https://oselcukk.github.io/JacoPy/development/citations.html]: over a graded LIE base
    with an ODD shifted generator, ``[Q, Q]_base = 0`` makes the
    derived bracket ``{a, b}_Q = [[a, Q], b]`` a LODAY
    (left-Leibniz-Jacobi) bracket. The CYCLIC Lie-form Jacobi that
    :meth:`prove_jacobi` certifies additionally requires genuine
    skewness on every slot the supplied triple exercises — checked
    per-triple, in the derived bracket's own degree-shifted sign
    convention. The conclusion is therefore for THIS triple under
    the verified hypotheses, not a universal ``⟺``:
    :meth:`prove_jacobi` verifies the preconditions, cites
    the theorem to reduce the cyclic check to the obstruction
    ``[Q, Q]_base``, expands and simplifies. If the obstruction
    collapses to :class:`Integer` ``0`` the proof closes; otherwise
    the residue is carried in a :class:`ProofFailure`.

    The strategy isn't a :class:`Strategy` subclass: ``Strategy.prove``
    is a binary interface (``lhs == rhs``), but this tactic is
    parameterised by a bracket and a triple. It is the first entry
    point invoked by the verifier's :func:`prove_jacobi` when the
    supplied bracket is a derived bracket.
    """

    name = "DerivedBracketStrategy"

    @in_registry_context
    def prove_jacobi(
        self,
        bracket: DerivedBracket,
        a: Expr,
        b: Expr,
        c: Expr,
        *,
        registry: Optional[PropertyRegistry] = None,
    ) -> ProofChain:
        if not isinstance(bracket, DerivedBracket):
            raise TypeError(
                "DerivedBracketStrategy requires a DerivedBracket"
            )

        # MATHEMATICAL PRECONDITIONS of the Derived Bracket Theorem
        # (``[Q,Q] = 0`` alone proves nothing):
        #
        # 1. the BASE bracket must be a graded LIE bracket (graded
        #    antisymmetry + graded Jacobi actually asserted);
        # 2. the generator must be ODD in the shifted grading:
        #    parity(|Q| + |base|) = 1. For an even shifted generator
        #    ``[Q, Q] = 0`` is vacuous (e.g. any commutator with
        #    |Q| = |base| = 0) and controls no identity — the matrix
        #    counterexample Q = A = E₁₁ has [Q,Q] = 0 with a
        #    non-vanishing Jacobiator.
        #
        # Undecidable parity is refused too: soundness over
        # completeness.
        base = bracket.base
        if (
            base.satisfies_graded_jacobi is not True
            or not base.is_graded_antisymmetric
        ):
            raise ProofFailure(
                "DerivedBracketStrategy: the base bracket "
                f"{base.name!r} is not asserted to be a graded Lie "
                "bracket (graded antisymmetry + graded Jacobi) — "
                "the Derived Bracket Theorem does not apply"
            )
        # parity of Q in the base's SHIFTED grading, from the same
        # hook as every skew/Jacobi sign (``operand_shift``: SN counts
        # −1 in the multivector grading, not its recorded degree 0)
        # the generator degree VALIDATED against the registry (a
        # declared degree_Q contradicting the registry is refused,
        # an undeclared one is derived from it)
        try:
            degree_q = bracket.generator_degree(registry)
        except ValueError as exc:
            raise ProofFailure(f"DerivedBracketStrategy: {exc}")
        if bracket.acting_on is not None and not all(
            bracket.koszul_well_typed(x, y, registry)
            for x, y in ((a, b), (b, c), (c, a))
        ):
            raise ProofFailure(
                "DerivedBracketStrategy: Koszul (acting_on) mode needs a "
                "bivector generator and 1-form operands; got "
                f"|Q| = {degree_q!r} on ({a!r}, {b!r}, {c!r})"
            )
        shifted = degree_q + base.operand_shift
        parity = shifted.parity()
        if parity != 1:
            raise ProofFailure(
                "DerivedBracketStrategy: the generator must be ODD "
                "in the shifted grading — parity(|Q| + k_base) = "
                f"{parity!r} for |Q| = {degree_q!r}, "
                f"k_base = {base.operand_shift!r} (the base's degree "
                "in its own grading); with an even shifted "
                "generator [Q,Q] = 0 is vacuous and Jacobi does "
                "not follow"
            )

        # 3. the CYCLIC (Lie-form) Jacobi claimed by
        #    ``graded_jacobi_obstruction`` needs MORE than 1-2: a
        #    derived bracket under those hypotheses is only LODAY
        #    (left-Leibniz Jacobi); the cyclic form is equivalent
        #    only where the derived bracket is genuinely skew on
        #    every slot the triple exercises (a supercommutator
        #    counterexample exists with a graded-Lie base and odd
        #    square-zero Q). Each skew
        #    defect, on the operand pairs AND on the (inner result,
        #    outer operand) pairs, is engine-checked to literal 0;
        #    anything short of that refuses the cyclic claim.
        def _skew_defect(x: Expr, y: Expr) -> Expr:
            # Signs in the DERIVED bracket's own shifted convention
            # (k = |Q| + 2|base|) — the same convention as the
            # cyclic goal below; mixing conventions would let six
            # unshifted checks certify a non-zero unshifted goal.
            # (the CLAIMED sign comes from the bracket's own hook,
            # ``claimed_swap_sign``: ε = −(−1)^{s(x)s(y)}, s from
            # ``operand_degree`` — the derived bracket is not asserted
            # skew, so its rewrite licence ``pair_swap_sign`` declines)
            try:
                eps = bracket.claimed_swap_sign(x, y, registry)
            except ValueError as exc:
                raise ProofFailure(
                    "DerivedBracketStrategy: cannot certify "
                    "skewness — undeterminable degree in pair "
                    f"({x!r}, {y!r}): {exc}"
                )
            if eps is None:
                raise ProofFailure(
                    "DerivedBracketStrategy: cannot certify "
                    "skewness — symbolic sign parity for pair "
                    f"({x!r}, {y!r})"
                )
            xy = bracket.expand(x, y, registry)
            yx = bracket.expand(y, x, registry)
            return simplify(
                Sum(xy, yx if eps == -1 else Neg(yx)), registry
            )

        skew_pairs = [
            (a, b),
            (b, c),
            (c, a),
            (bracket.expand(b, c, registry), a),
            (bracket.expand(c, a, registry), b),
            (bracket.expand(a, b, registry), c),
        ]
        for (x, y) in skew_pairs:
            defect = _skew_defect(x, y)
            if not same_value(defect, Integer(0)):
                raise ProofFailure(
                    "DerivedBracketStrategy: the derived bracket "
                    "is not certified skew on this triple — skew "
                    f"defect of ({x._repr_inner()}, "
                    f"{y._repr_inner()}) is "
                    f"{defect._repr_inner()[:100]}; only the "
                    "LODAY (left-Leibniz) Jacobi is licensed by "
                    "[Q,Q] = 0, not the cyclic Lie form"
                )

        try:
            jacobi_sum = bracket.graded_jacobi_obstruction(a, b, c, registry)
        except ValueError as exc:
            raise ProofFailure(
                f"DerivedBracketStrategy: Jacobi obstruction ill-formed "
                f"on ({a._repr_inner()}, {b._repr_inner()}, "
                f"{c._repr_inner()}): {exc}"
            )

        obstruction_raw = bracket.jacobi_obstruction_raw()
        obstruction = bracket.jacobi_obstruction(registry)
        from jacopy.core.registry import track_reads
        from jacopy.proof.registry_facts import facts_from_log, pass_facts

        with track_reads() as _log:
            reduced = simplify(obstruction, registry)
        simplify_facts = pass_facts(obstruction, reduced, facts_from_log(_log))

        chain = ProofChain()
        # Step 1: apply the derived bracket theorem, the triple Jacobi
        # check reduces to the universal obstruction [Q, Q]_base.
        chain.append(
            ProofStep(
                jacobi_sum,
                obstruction_raw,
                rule="DerivedBracketTheorem",
                justification=(
                    f"Jacobi on {bracket.name} for this triple "
                    "reduces to [Q, Q]_base = 0 (Derived Bracket "
                    "Theorem under the verified preconditions: "
                    "graded-Lie base, odd shifted generator, "
                    "per-slot skewness)"
                ),
                provenance_tag="theorem",
            )
        )
        # Step 2: expand the base bracket on (Q, Q) using its own rule.
        if not same_value(obstruction, obstruction_raw):
            chain.append(
                _mint(ProofStep(
                    obstruction_raw,
                    obstruction,
                    rule="base-bracket-expand",
                    key=("strategy", "base-bracket-expand"),
                    justification=(
                        f"apply {bracket.base.name} definition to [Q, Q]"
                    ),
                ))
            )
        # Step 3: canonical simplification of the obstruction.
        if not same_value(reduced, obstruction):
            chain.append(
                _mint(ProofStep(
                    obstruction,
                    reduced,
                    rule="simplify",
                    justification="canonical-form pipeline",
                    key=("pass", "simplify"),
                    registry_facts=simplify_facts,
                ))
            )

        if not same_value(reduced, Integer(0)):
            raise ProofFailure(
                f"DerivedBracketStrategy: obstruction [Q, Q]_base "
                f"simplifies to {reduced._repr_inner()}, not 0; "
                f"Jacobi fails on {bracket.name}"
            )

        return chain


# --------------------------------------------------------------------- #
# PortfolioStrategy                                                      #
# --------------------------------------------------------------------- #


class PortfolioStrategy(Strategy):
    """Try a sequence of strategies; the first that closes wins.

    The mechanized form of the symbolic-p policy ("try the
    operator-level route first, fall back to unrolling"): each member
    strategy gets a chance in order, and only when *all* of them fail
    does the portfolio raise — with a combined message naming every
    member's failure so the caller sees the whole picture, and carrying
    the last member's diagnostic report.
    """

    name = "Portfolio"

    def __init__(self, strategies) -> None:
        strategies = list(strategies)
        if not strategies:
            raise ValueError("PortfolioStrategy needs at least one strategy")
        for s in strategies:
            if not isinstance(s, Strategy):
                raise TypeError(
                    "PortfolioStrategy members must be Strategy instances"
                )
        self._strategies = strategies

    @property
    def strategies(self):
        return tuple(self._strategies)

    @gated_prove
    def prove(
        self,
        lhs: Expr,
        rhs: Expr,
        *,
        registry: Optional[PropertyRegistry] = None,
        engine: Optional[ExpansionEngine] = None,
    ) -> ProofChain:
        failures = []
        last_report = None
        for s in self._strategies:
            try:
                return s.prove(lhs, rhs, registry=registry, engine=engine)
            except ProofFailure as exc:
                failures.append(f"{s.name}: {exc}")
                if getattr(exc, "report", None) is not None:
                    last_report = exc.report
        raise ProofFailure(
            "all portfolio strategies failed:\n  " + "\n  ".join(failures),
            report=last_report,
        )
