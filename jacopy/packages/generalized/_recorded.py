"""The recorded normalization the package's ``prove_*`` builders share
(K-SAG F25 round 2, lane P: "prove_* builders: convert, do not remove").

The builders used to normalize a difference with their engine and then
write ONE hand step ``diff -> 0`` (``_zero_theorem`` /
``_component_theorem``). The engine's own transcript is the proof: the
normalization is RECORDED (whole-expression steps, the same engine and the
same budget as :func:`jacopy.packages.poisson.tilde.normalized_by`) and THE
proof kernel (:func:`jacopy.proof.result.certify`) decides the verdict.

A claim made of several components (a vector and a form component) is
several goals: each component gets its own result and, when the result
reaches its goal, its own theorem record whose ``lhs`` is that component
(J-019: one theorem never stands for two claims).
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

from jacopy.core.expr import Expr, Integer
from jacopy.proof.chain import ProofChain
from jacopy.proof.result import Goal, ProofResult, certify


def recorded_normal_form(engine, expr: Expr, registry, *, rounds: int = 10, max_steps: int = 1024,
                         partial: bool = False):
    """The engine normal form of ``expr`` with its transcript (the defaults
    of ``normalized_by``: 10 rounds, 1024 steps per expansion pass). A run
    that is not a fixpoint raises
    :class:`~jacopy.proof.normalize.NormalizationBudgetExceeded`, as
    ``normalized_by`` does, unless ``partial=True``: the caller then decides
    by ``converged`` itself (a BUDGET verdict)."""
    from jacopy.proof.normalize import normalize

    nf = normalize(engine, expr, registry, rounds=rounds, max_steps=max_steps, record=True, whole_steps=True)
    if not (partial or nf.converged):
        nf.require("recorded normal form")
    return nf


def certify_recorded(
    lhs: Expr,
    rhs: Expr,
    chain: ProofChain,
    registry,
    *,
    theorem: Optional[dict] = None,
    exhausted: bool = False,
    max_steps: Optional[int] = None,
    generality: str = "generic-function",
    lemmas: Sequence[object] = (),
) -> ProofResult:
    """THE kernel's verdict on ``lhs = rhs`` with ``chain``; when the result
    reaches its goal (CLOSED or UNVERIFIED) and ``theorem`` gives the
    record's fields (``name``, ``statement``, ``from_axioms``, ``notes``,
    ``source`` …), the theorem — ``lhs``/``rhs`` the goal, ``proof`` the
    sealed chain — is carried on the result."""
    goal = Goal(lhs, rhs)
    res = certify(goal, chain, registry=registry, exhausted=exhausted, max_steps=max_steps,
                  generality=generality, lemmas=tuple(lemmas))
    if theorem is None or res.status not in ("CLOSED", "UNVERIFIED"):
        return res
    from jacopy.proof.theorems import Theorem

    fields = dict(theorem)
    fields.setdefault("generality", generality)
    thm = Theorem(lhs=lhs, rhs=rhs, proof=res.chain, **fields).with_structural_requires(registry)
    return certify(goal, res.chain, registry=registry, max_steps=max_steps, generality=generality,
                   theorem=thm, lemmas=tuple(lemmas))


def zero_result(
    diff: Expr,
    engine,
    registry,
    *,
    theorem: Optional[dict] = None,
    generality: str = "generic-function",
    rounds: int = 10,
    max_steps: int = 1024,
) -> ProofResult:
    """``diff = 0`` by the recorded engine normalization of ``diff``:
    CLOSED where the normalization reaches literal ``0`` (and the kernel
    replays it), RESIDUAL with the surviving normal form otherwise, BUDGET
    when the normalization did not converge."""
    nf = recorded_normal_form(engine, diff, registry, rounds=rounds, max_steps=max_steps, partial=True)
    return certify_recorded(diff, Integer(0), ProofChain(list(nf.chain)), registry, theorem=theorem,
                            exhausted=not nf.converged, max_steps=max_steps, generality=generality)


def component_results(
    name: str,
    statement: str,
    diffs: Sequence[Expr],
    labels: Sequence[str],
    engine,
    registry,
    *,
    generality: str = "generic-function",
    **fields,
) -> Tuple[ProofResult, ...]:
    """One result per component difference (each its own goal
    ``diff_i = 0`` and its own theorem ``<name>_c<i>``). A single
    component keeps ``name`` and ``statement`` unchanged."""
    if len(diffs) == 1:
        return (zero_result(diffs[0], engine, registry, generality=generality,
                            theorem=dict(name=name, statement=statement, **fields)),)
    out = []
    for i, (label, diff) in enumerate(zip(labels, diffs), 1):
        out.append(zero_result(diff, engine, registry, generality=generality, theorem=dict(
            name=f"{name}_c{i}", statement=f"{statement} [component {i}: {label}]", **fields)))
    return tuple(out)


__all__ = ["certify_recorded", "component_results", "recorded_normal_form", "zero_result"]
