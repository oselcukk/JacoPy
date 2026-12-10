"""
The common normalization contract.

Every proof in the package drives an expression to an engine
"normal form" with the same loop — definitional expansion, the
graded product rule, the algebraic simplifier, repeated — and fifteen
private copies of that loop had grown, each with its own round and
step defaults and its own idea of what happens when a budget runs
out (a silent return, a ``RuntimeError``, a ``ProofFailure``).
This module is the ONE loop; the old helpers are adapters that keep
their own defaults (documented at each) and delegate here.

Two layers, ONE convergence policy:

* :func:`normalize` never raises for a budget: it returns a
  :class:`NormalForm` that says what it reached and WHY it stopped — a
  :class:`StopReason`: ``FIXPOINT`` (one more round provably changes
  nothing), ``TARGET`` (the caller's early-stop predicate held),
  ``ROUNDS`` (the outer round budget ran out while the expression was
  still changing), ``INNER_ROUNDS`` (the inner expansion/product-rule
  loop of the nested shape did not settle) or ``STEPS`` (an expansion
  pass ran out of rewrite steps). The reason is STRUCTURAL; ``detail``
  is human text only and no code reads it. ``converged`` means a
  FIXPOINT OF THIS PIPELINE — not a unique canonical form and not a
  proof that nothing else would reduce it — and it is always honest:
  a round budget that runs out without a fixpoint witness is followed
  by one unrecorded verification round (same step budget), so a
  fixpoint reached in the last round is labelled ``FIXPOINT``, never
  ``ROUNDS``.
* :meth:`NormalForm.require` (and :func:`require_normal_form`, its
  one-call form) is the policy every library normal-form helper uses: a
  result that did not converge raises
  :class:`NormalizationBudgetExceeded` (a :class:`ProofFailure` and a
  ``RuntimeError``), which carries the partial :class:`NormalForm`.
  Using a partial result is an explicit choice of the caller
  (:func:`normalize`), never a helper's silent default.

The pipeline is assumed to be a FUNCTION of the expression (the
library engines and passes are): the fixpoint witnesses below rely on
it.

Two loop shapes cover the package: the FLAT loop (each round is one
expansion pass, then the passes), and the NESTED loop
(``inner_rounds``: expansion + product rule to their own fixpoint,
then the simplifier, repeated) used by the strategies and the
algebroid provers. Steps are recorded on request (``record=True``) in
the engine's own LOCAL-step convention, so a recorded normalization
can extend a :class:`~jacopy.proof.chain.ProofChain` exactly as the
old loops did.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, List, Optional, Sequence, Tuple

from jacopy.core.expr import Expr
from jacopy.core.trust import same_value
from jacopy.errors import JacoPyTypeError, JacoPyValueError, ProofFailure
from jacopy.proof.step import ProofStep, _mint


class StopReason(str, Enum):
    """Why a normalization stopped (a ``str`` enum: a reason compares
    equal to its value, e.g. ``StopReason.ROUNDS == "rounds"``)."""

    FIXPOINT = "fixpoint"
    TARGET = "target"
    ROUNDS = "rounds"
    INNER_ROUNDS = "inner-rounds"
    STEPS = "steps"

    @property
    def converged(self) -> bool:
        return self in (StopReason.FIXPOINT, StopReason.TARGET)

    @property
    def label(self) -> str:
        return _LABELS[self]

    def __str__(self) -> str:
        return self.value


_LABELS = {
    StopReason.FIXPOINT: "fixpoint of the pipeline",
    StopReason.TARGET: "target reached",
    StopReason.ROUNDS: "round budget exhausted",
    StopReason.INNER_ROUNDS: "inner loop did not settle",
    StopReason.STEPS: "step budget exhausted",
}

#: The stop reasons by value.
STOP_REASONS = tuple(r.value for r in StopReason)

Pass = Callable[[Expr, object], Expr]


def _product_rule_pass(expr: Expr, registry) -> Expr:
    from jacopy.algorithms.product_rule import product_rule

    return product_rule(expr, registry)


def _simplify_pass(expr: Expr, registry) -> Expr:
    from jacopy.algorithms.simplify import simplify

    return simplify(expr, registry)


#: The two standard passes by name.
PASSES = {"product_rule": _product_rule_pass, "simplify": _simplify_pass}
PASS_RULES = {"product_rule": ("product-rule", "graded Leibniz + linearity"), "simplify": ("simplify", "canonical-form pipeline")}


@dataclass(frozen=True)
class NormalForm:
    """What a normalization reached and why it stopped."""

    expr: Expr
    stopped_by: StopReason
    rounds: int
    steps: int
    chain: Tuple[ProofStep, ...] = field(default=(), compare=False)
    detail: str = ""

    def __post_init__(self) -> None:
        try:
            reason = StopReason(self.stopped_by)
        except ValueError:
            raise JacoPyValueError(f"stopped_by must be one of {STOP_REASONS}, got {self.stopped_by!r}") from None
        object.__setattr__(self, "stopped_by", reason)

    @property
    def converged(self) -> bool:
        """A fixpoint of the pipeline (or the caller's target) — NOT a
        claim of a unique canonical form."""
        return self.stopped_by.converged

    def require(self, what: str = "", *, report: Any = None) -> "NormalForm":
        """The convergence policy: ``self`` when it converged, else
        :class:`NormalizationBudgetExceeded` carrying ``self``
        (``report``: an optional diagnostic attached to the error)."""
        if not self.converged:
            raise NormalizationBudgetExceeded(self, what, report=report)
        return self

    def __str__(self) -> str:
        extra = f" ({self.detail})" if self.detail else ""
        return f"{self.expr._repr_inner()}  [{self.stopped_by.label}{extra}; {self.rounds} rounds, {self.steps} steps]"


class NormalizationBudgetExceeded(ProofFailure, RuntimeError):
    """The convergence policy's error: the normalization did not reach a
    fixpoint within its budget. ``normal_form`` is the partial result
    (the expression where it stopped, and why); ``residual`` is that
    expression. A :class:`ProofFailure` (a proof that cannot be closed
    under the budget) and a ``RuntimeError`` (what ``engine.expand``
    raises for its step budget). The carried chain is diagnostic, not
    evidence: after a copy or a pickle round trip its steps are not
    minted."""

    def __init__(self, normal_form: NormalForm, what: str = "", *, report: Any = None) -> None:
        head = f"{what}: " if what else ""
        super().__init__(
            f"{head}normalization stopped by {normal_form.stopped_by.value} at {normal_form.expr._repr_inner()[:200]}",
            report=report,
            residual=normal_form.expr,
        )
        self.normal_form = normal_form


def _expand(engine, expr: Expr, max_steps: int, record: bool, wrap=None):
    """One expansion pass keeping its partial steps: ``(expr, steps,
    exhausted)``. Unlike ``engine.expand`` it does not raise on the
    step budget — the caller decides. ``wrap(before, after, local, scope)``
    turns the engine's LOCAL step into the recorded one (whole-expression
    transcripts); ``scope`` is the site the library engine fired at
    (:meth:`~jacopy.proof.expansion.ExpansionEngine.expand_site`), ``None``
    for another engine's step.

    The pass keeps the library engine's pass memo (K-SAG F26 I3,
    :mod:`jacopy.proof.empty_memo`; off unless enabled): a local of this
    call, given to every step of the pass and to the final budget probe,
    never to a nested computation."""
    from jacopy.proof.expansion import _empty_memo_open, is_library_engine

    memo = None
    if is_library_engine(engine):
        memo = _empty_memo_open(engine)
        if memo is not None:
            def fire(e):
                return engine.expand_site(e, _memo=memo)
        else:
            fire = engine.expand_site
    else:
        def fire(e):
            return (*engine.expand_once(e), None)
    steps: List[ProofStep] = []
    cur = expr
    n = 0
    for _ in range(max_steps):
        nxt, step, scope = fire(cur)
        if step is None:
            return cur, steps, n, False
        n += 1
        if record:
            steps.append(step if wrap is None else wrap(cur, nxt, step, scope))
        cur = nxt
    if memo is not None:
        nxt, step, _scope = fire(cur)
    else:
        nxt, step = engine.expand_once(cur)
    if step is None:
        return cur, steps, n, False
    return cur, steps, n, True


def normalize(
    engine,
    expr: Expr,
    registry=None,
    *,
    rounds: int = 10,
    max_steps: int = 1024,
    passes: Sequence = ("product_rule", "simplify"),
    inner_rounds: Optional[int] = None,
    record: bool = False,
    stop_when: Optional[Callable[[Expr], bool]] = None,
    whole_steps: bool = False,
) -> NormalForm:
    """Drive ``expr`` to a fixpoint of ``engine`` + ``passes``.

    ``rounds`` — outer rounds; ``max_steps`` — rewrite steps per
    expansion pass; ``passes`` — names from :data:`PASSES` or
    callables ``(expr, registry) -> expr`` applied after each expansion
    (flat loop) or after the inner fixpoint (nested loop);
    ``inner_rounds`` — when given, each outer round first iterates
    expansion + the FIRST pass to a fixpoint (at most ``inner_rounds``
    times) and then applies the remaining passes (the strategies'
    shape); ``record`` — keep the steps; ``stop_when`` — early stop
    (``stopped_by="target"``); ``whole_steps`` — record every engine
    step as a WHOLE-expression step carrying the engine's local step as
    its child (the transcript shape of :func:`jacopy.proof.result.prove`)
    instead of the local step itself.

    Never raises for a budget; see :func:`require_normal_form`."""
    if not isinstance(expr, Expr):
        raise JacoPyTypeError("normalize expects an Expr")
    if rounds < 1 or max_steps < 1 or (inner_rounds is not None and inner_rounds < 1):
        raise JacoPyValueError("rounds, max_steps and inner_rounds must be positive")
    fns = []
    for p in passes:
        if isinstance(p, str):
            if p not in PASSES:
                raise JacoPyValueError(f"unknown pass {p!r}; known: {tuple(PASSES)}")
            fns.append((p, PASSES[p]))
        elif callable(p):
            fns.append((getattr(p, "__name__", "pass"), p))
        else:
            raise JacoPyTypeError("passes must be names or callables")

    from jacopy.proof.registry_facts import registry_context

    wrap = None
    if whole_steps:
        from jacopy.proof.expansion import is_library_engine
        from jacopy.proof.result import _whole_step

        at_site = is_library_engine(engine)

        def wrap(before, after, local, scope):
            return _whole_step(before, after, local, at_site=at_site, scope=scope)

    with registry_context(registry):
        return _normalize(engine, expr, registry, rounds, max_steps, fns, inner_rounds, record, stop_when, wrap)


def _normalize(engine, expr, registry, rounds, max_steps, fns, inner_rounds, record, stop_when, wrap=None) -> NormalForm:
    chain: List[ProofStep] = []
    total = [0]

    def apply(name, fn, before, rec):
        if not rec:
            return fn(before, registry)
        from jacopy.core.registry import track_reads
        from jacopy.proof.registry_facts import facts_from_log, pass_facts

        with track_reads() as log:
            after = fn(before, registry)
        if not same_value(after, before):
            rule, why = PASS_RULES.get(name, (name, "normalization pass"))
            if PASSES.get(name) is fn:
                # a LIBRARY pass: keyed and minted; it does not read a label, so its step is a schema in the
                # index names it mentions and says so (jacopy.proof.registry_facts.schema_records)
                chain.append(_mint(ProofStep(before, after, rule=rule, justification=why, key=("pass", rule),
                                             registry_facts=pass_facts(before, after, facts_from_log(log)))))
            else:
                # a caller-supplied callable is the caller's word: no key,
                # not minted — a hand-built step
                chain.append(ProofStep(before, after, rule=rule, justification=why,
                                       registry_facts=facts_from_log(log)))
        return after

    def expand(cur, rec, live):
        expanded, steps, n, exhausted = _expand(engine, cur, max_steps, rec, wrap)
        if live:  # a verification round is neither recorded nor counted
            chain.extend(steps)
            total[0] += n
        return expanded, n, exhausted

    def one_round(cur, r, live):
        """One outer round from ``cur``: ``(after, reason, fixpoint, detail)``;
        ``reason`` is ``STEPS`` / ``INNER_ROUNDS`` when the round itself
        stopped, else None; ``fixpoint`` is a WITNESS that one more
        round would change nothing."""
        rec = record and live
        if inner_rounds is None:
            expanded, n, exhausted = expand(cur, rec, live)
            if exhausted:
                return expanded, StopReason.STEPS, False, f"expansion pass of round {r} used all {max_steps} steps"
            after = expanded
            for name, fn in fns:
                after = apply(name, fn, after, rec)
            # ``expanded`` admits no rewrite (the pass did not run out) and
            # the passes fix it: the next round is the identity
            return after, None, same_value(after, cur) or same_value(after, expanded), ""
        inner = cur
        settled = False
        for i in range(inner_rounds + 1):
            verify = i == inner_rounds  # one unrecorded check of the last inner value
            expanded, n, exhausted = expand(inner, rec and not verify, live and not verify)
            if exhausted:
                if verify:
                    break
                return expanded, StopReason.STEPS, False, f"expansion pass of round {r}.{i + 1} used all {max_steps} steps"
            after_first = apply(*fns[0], expanded, rec and not verify) if fns else expanded
            if same_value(after_first, inner):
                settled = True
                break
            if verify:
                break
            inner = after_first
        if not settled:
            return inner, StopReason.INNER_ROUNDS, False, f"inner loop of round {r} did not settle in {inner_rounds} rounds"
        after = inner
        for name, fn in fns[1:]:
            after = apply(name, fn, after, rec)
        # the inner loop settled on ``inner`` and the remaining passes fix
        # it: the next round settles at once and returns it again
        return after, None, same_value(after, inner), ""

    def done(cur, stopped_by, used_rounds, detail=""):
        return NormalForm(cur, stopped_by, used_rounds, total[0], tuple(chain), detail)

    cur = expr
    for r in range(1, rounds + 1):
        after, reason, fixpoint, detail = one_round(cur, r, True)
        if reason is not None:
            return done(after, reason, r, detail)
        if stop_when is not None and stop_when(after):
            return done(after, StopReason.TARGET, r)
        if fixpoint:
            return done(after, StopReason.FIXPOINT, r)
        cur = after
    # the round budget ran out without a witness: one unrecorded
    # verification round decides whether ``cur`` is a fixpoint
    again, reason, _, _ = one_round(cur, rounds + 1, False)
    if reason is None and same_value(again, cur):
        return done(cur, StopReason.FIXPOINT, rounds, "fixpoint confirmed by a verification round")
    return done(cur, StopReason.ROUNDS, rounds, f"still changing after {rounds} rounds")


def require_normal_form(engine, expr: Expr, registry=None, *, what: str = "", **kw) -> NormalForm:
    """:func:`normalize`, raising :class:`NormalizationBudgetExceeded`
    unless the result converged (a fixpoint, or the target)."""
    return normalize(engine, expr, registry, **kw).require(what)


__all__ = [
    "PASSES",
    "STOP_REASONS",
    "StopReason",
    "NormalForm",
    "NormalizationBudgetExceeded",
    "normalize",
    "require_normal_form",
]
