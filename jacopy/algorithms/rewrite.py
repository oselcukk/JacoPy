"""
Rule-based rewriting.

A :class:`Rule` pairs a pattern (``lhs``) with a rewrite (``rhs``).
Applying a rule finds bindings that match the lhs, optionally checks
a guard predicate, and substitutes into the rhs.

Rules compose via small strategies:

* :func:`apply_once_at_root`, try each rule at the root exactly once.
* :func:`apply_bottomup`, rewrite children first, then the node.
* :func:`apply_topdown`, rewrite the node first, then the new children.
* :func:`normalize`, iterate a strategy until a fixed point.

Strategies here are deliberately simple. The "no reordering" stance from
:mod:`jacopy.core.wildcards` is preserved: if a rule wants commutative
matching, the caller is expected to canonicalize first.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence, Tuple

from jacopy.core.expr import Expr
from jacopy.core.registry import PropertyRegistry
from jacopy.core.wildcards import (
    Bindings,
    PayloadSubstitutionError,
    binder_violation,
    has_sigma_wildcard_dummy,
    rule_occurrences,
    wildcard_names,
    match,
    substitute,
)


Guard = Callable[[Bindings, Optional[PropertyRegistry]], bool]
#: ``(bindings, registry) -> Sequence[Requirement]`` (:mod:`jacopy.proof.judgment`): what a rule needs to fire
Requires = Callable[[Bindings, Optional[PropertyRegistry]], Sequence[object]]


# --------------------------------------------------------------------- #
# Internal rebuilding                                                    #
# --------------------------------------------------------------------- #


def _rebuild(old: Expr, new_edges: Tuple[Expr, ...]) -> Expr:
    """Rebuild ``old`` with ``new_edges`` (its children, then its slots:
    THE descent of the tree passes, :func:`jacopy.algorithms.base.pass_edges`),
    preferring smart constructors.

    When the underlying class exposes a ``make`` classmethod (Sum,
    Product), use it so a child rewrite that produces, say, a nested
    Product collapses the way it would have if the user had built the
    expression from scratch with ``*``. Every other node is rebuilt with
    THE rebuild (:func:`jacopy.core.fields.rebuild`: a child with its
    ``_rebuild``, a slot with its ``with_slots``; a caller's subclass stays
    in its class, K-SAG F26 C).
    """
    from jacopy.core.fields import rebuild, slots_of
    from jacopy.core.trust import library_node

    make = getattr(type(old), "make", None)
    if make is not None and library_node(old) and not slots_of(old):
        return make(*new_edges)  # a node with children only: its edges are its children
    return rebuild(old, new_edges)


# --------------------------------------------------------------------- #
# Rule                                                                   #
# --------------------------------------------------------------------- #


@dataclass(frozen=True)
class Rule:
    """A single rewrite rule: if ``lhs`` matches, produce ``rhs``.

    ``guard`` is an optional predicate on bindings; it lets a rule fire
    only when a side condition holds ("only if ?n is an odd integer",
    "only if ?f is scalar"). It receives the bindings dict and the
    registry, and returning ``False`` rejects the match.

    ``requires`` (K-SAG F25-6 pilot P1) is an optional callable
    ``(bindings, registry) -> Sequence[Requirement]`` declaring what the
    rewrite NEEDS (:mod:`jacopy.proof.judgment`: ``PowerDefined``,
    ``Positive``, ``Commutes``); after the guard, THE central judgments
    :func:`~jacopy.proof.judgment.admit` them — an undefined or unrecognized
    requirement is no match, a conditional one is recorded as a caller
    assumption in the current reads log. ``None`` declares nothing.
    """

    lhs: Expr
    rhs: Expr
    name: str = ""
    guard: Optional[Guard] = field(default=None, compare=False)
    requires: Optional[Requires] = field(default=None, compare=False)

    _rhs_names: frozenset = field(default=frozenset(), init=False, repr=False, compare=False)
    _occurrences: dict = field(default_factory=dict, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        # Σ patterns match only a same-named concrete dummy; a wildcard
        # dummy is not supported (narrow binder contract — see
        # jacopy.core.wildcards)
        if has_sigma_wildcard_dummy(self.lhs) or has_sigma_wildcard_dummy(self.rhs):
            raise ValueError(
                "a Σ with a wildcard dummy is not supported in a Rule; "
                "use the concrete dummy name of the target"
            )
        # per-rule precomputation (never shared by Expr equality, which is
        # α-canonical for Σ): the RHS wildcard names, the binder contexts
        object.__setattr__(self, "_rhs_names", wildcard_names(self.rhs))
        object.__setattr__(self, "_occurrences", rule_occurrences(self.lhs, self.rhs))

    def try_at(
        self, expr: Expr, registry: Optional[PropertyRegistry] = None
    ) -> Optional[Expr]:
        """Attempt to rewrite ``expr`` at its root. ``None`` on no match.

        Outside a proof, a rewrite may use generic conditions (e.g. k > 0)
        that are not recorded; only prove/certify results carry recorded
        requirements."""
        bindings = match(self.lhs, expr, registry)
        if bindings is None:
            return None
        if self.guard is not None and not self.guard(bindings, registry):
            return None
        if self.requires is not None:
            from jacopy.proof.judgment import FULL, admit  # noqa: WPS433 - the judgment sits above algorithms

            if not admit(self.requires(bindings, registry), registry, mode=FULL, site=self.name or "Rule",
                         record=True):
                return None
        # a right-hand-side wildcard the match did not bind would be
        # left literal: the rule does not fire, whatever the target
        # contains; nor does it when a
        # payload hole cannot be filled or a bound term would escape
        # its Σ binder
        if not self._rhs_names <= set(bindings):
            return None
        # a bound term would escape its Σ, or a free one be captured
        if binder_violation(self.lhs, self.rhs, bindings, self._occurrences) is not None:
            return None
        try:
            return substitute(self.rhs, bindings)
        except PayloadSubstitutionError:
            # a payload hole that cannot be filled, a sequence binding
            # in a single hole, or a bound term escaping its Σ binder
            return None


# --------------------------------------------------------------------- #
# Strategies                                                             #
# --------------------------------------------------------------------- #


def apply_once_at_root(
    rules: Sequence[Rule],
    expr: Expr,
    registry: Optional[PropertyRegistry] = None,
) -> Optional[Expr]:
    """Try each rule in order at the root. Return first rewrite, else ``None``."""
    for rule in rules:
        result = rule.try_at(expr, registry)
        if result is not None:
            return result
    return None


def apply_bottomup(
    rules: Sequence[Rule],
    expr: Expr,
    registry: Optional[PropertyRegistry] = None,
) -> Expr:
    """Rewrite the edges first, then the node itself, once.

    A single bottom-up pass. No fixed-point iteration, use
    :func:`normalize` when a rule set may cascade. Every edge is rewritten,
    the ``rewritable_slots`` as the children (THE descent of the tree
    passes, :func:`jacopy.algorithms.base.pass_edges`; K-SAG F26-MEK item
    6: a rule fires on ``a`` inside ``ι_(a·X)`` as inside ``a·X``).
    """
    from jacopy.algorithms.base import pass_edges, pass_scope

    old = pass_edges(expr)
    if old:
        with pass_scope(expr):
            new = tuple(apply_bottomup(rules, e, registry) if isinstance(e, Expr) else e for e in old)
        if any(a is not b for a, b in zip(new, old)):
            expr = _rebuild(expr, new)
    rewritten = apply_once_at_root(rules, expr, registry)
    return rewritten if rewritten is not None else expr


def apply_topdown(
    rules: Sequence[Rule],
    expr: Expr,
    registry: Optional[PropertyRegistry] = None,
) -> Expr:
    """Rewrite the node first, then recurse into the (possibly new) edges —
    every edge, the slots as the children (THE descent, as
    :func:`apply_bottomup`)."""
    from jacopy.algorithms.base import pass_edges, pass_scope

    rewritten = apply_once_at_root(rules, expr, registry)
    if rewritten is not None:
        expr = rewritten
    old = pass_edges(expr)
    if not old:
        return expr
    with pass_scope(expr):
        new = tuple(apply_topdown(rules, e, registry) if isinstance(e, Expr) else e for e in old)
    if any(a is not b for a, b in zip(new, old)):
        expr = _rebuild(expr, new)
    return expr


# --------------------------------------------------------------------- #
# Fixed-point iteration                                                  #
# --------------------------------------------------------------------- #


def normalize(
    rules: Sequence[Rule],
    expr: Expr,
    registry: Optional[PropertyRegistry] = None,
    *,
    max_iter: int = 100,
    strategy: str = "bottomup",
) -> Expr:
    """Apply ``rules`` until a fixed point is reached or ``max_iter`` exceeds.

    ``strategy`` selects the per-iteration pass: ``"bottomup"`` or
    ``"topdown"``. Non-converging rule sets raise :class:`RuntimeError`
    rather than looping silently, catching divergence early is more
    useful than hanging a proof.
    """
    if strategy == "bottomup":
        step = apply_bottomup
    elif strategy == "topdown":
        step = apply_topdown
    else:
        raise ValueError(f"Unknown strategy: {strategy!r}")

    for _ in range(max_iter):
        new = step(rules, expr, registry)
        if new == expr:
            return new
        expr = new
    raise RuntimeError(
        f"normalize did not converge after {max_iter} iterations"
    )


#: Unambiguous name of the rule-list fixed-point driver:
#: ``normalize`` alone is also
#: :func:`jacopy.proof.normalize.normalize` (``jacopy.normalize``), the
#: engine normal form. Same function object.
rewrite_to_fixpoint = normalize
