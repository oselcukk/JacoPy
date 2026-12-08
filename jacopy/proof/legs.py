"""THE verdict of a theorem builder (``prove_*``) whose leg fails.

A ``@prover`` builder returns a :class:`~jacopy.proof.result.ProofResult` ON
ITS OWN GOAL in every outcome after the pre-kernel refusals (wrong arguments,
a missing declaration): a leg of a multi-leg argument that does not reach its
own goal makes the builder's verdict, never the leg's result (whose goal is
another equation) and never an exception. THE one helper for that verdict, so
the builders of central and of every package agree (K-SAG F25G3 K4X-F K-2,
K4X-E K-1/K-2). The verdict is built by the ordinary result constructors:
never CLOSED (that is :func:`~jacopy.proof.result.certify`'s alone).
"""
from __future__ import annotations

from typing import Optional

from jacopy.core.expr import Neg, Sum
from jacopy.proof.result import Goal, ProofResult


def reached(sub: Optional[ProofResult]) -> bool:
    """Did the leg ``sub`` reach its own goal (``CLOSED`` or ``UNVERIFIED``)?
    A builder calls :func:`leg_failed` exactly when it did not."""
    return sub is not None and sub.status in ("CLOSED", "UNVERIFIED")


def leg_failed(goal: Goal, leg: str, sub: Optional[ProofResult], *, owner=None) -> ProofResult:
    """The builder's verdict on ``goal`` when its ``leg`` did not reach its
    own goal: ``sub`` is the leg's result (``None``: the leg is a declared rule
    that does not fire where the argument applies it). ``INVALID`` stays
    ``INVALID`` (the builder's goal rests on an ill-typed leg); every other
    outcome (RESIDUAL, BUDGET, ERROR) is that status on the builder's goal,
    with the leg's surviving difference as residual (the goal's own difference
    when the leg has none) and the leg named in the reason; an ``ERROR`` leg's
    ``error`` (the exception the library raised) is the builder's ``error``
    (K-SAG F26 package follow-up round, item 2). A leg that reached its goal
    (:func:`reached`) is refused: the builder continues with it."""
    if not isinstance(goal, Goal):
        raise TypeError("leg_failed expects the builder's Goal")
    if sub is None:
        why = f"the {leg} leg did not apply"
        return ProofResult(goal=goal, status="RESIDUAL", residual=Sum(goal.lhs, Neg(goal.rhs)), reason=why,
                           owner=owner)
    if reached(sub):
        # a leg that reaches its goal (CLOSED, or UNVERIFIED: unreplayed) is
        # part of the argument: the builder goes on and THE kernel seals its
        # verdict (a sealed status is never built here; R-8)
        raise ValueError(f"leg_failed: the {leg} leg reached its goal ({sub.status})")
    why = f"the {leg} leg did not close ({sub.status}: {sub.reason or sub.goal})"
    if sub.status == "INVALID":
        return ProofResult.invalid(goal, why, owner=owner)
    residual = sub.residual if sub.residual is not None else Sum(goal.lhs, Neg(goal.rhs))
    error = sub.error if sub.status == "ERROR" else None
    return ProofResult(goal=goal, status=sub.status, residual=residual, reason=why, chain=sub.chain,
                       budget=sub.budget, owner=owner, error=error)


__all__ = ["leg_failed", "reached"]
