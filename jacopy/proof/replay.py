"""
Chain-shape replay.

A theorem record claims ``lhs = rhs`` and stores a :class:`ProofChain`
as its evidence. The record is only as good as the chain is
*connected*: every step must rewrite the expression the previous step
left behind, and the chain must run between the two sides of the
claim. This module replays that SHAPE — it does not re-run the rules
(a step's ``before = after`` is the rule's responsibility; see
:mod:`jacopy.proof.step`), but it refuses a chain whose steps do not
compose into the claimed equation (an empty chain for ``1 = 0``, a
step lifted from another proof, a chain that stops short).

Replay model. The running expression ``W`` starts at an endpoint
form (below). Each top-level step either

* is a WHOLE-expression step: ``step.before == W`` → ``W := step.after``;
* or a LOCAL step (the expansion engine records the rewritten
  subterm): ``step.before`` occurs in ``W`` and its FIRST occurrence
  in the engine's own traversal order (children left to right, an
  atom's ``rewritable_slots``, then the node — the leftmost-innermost
  site :meth:`ExpansionEngine.expand_once` fires at) is replaced by
  ``step.after``, rebuilt with the node's own ``_rebuild`` /
  ``with_slots``. Replacing an occurrence of ``b`` by ``a`` is a
  congruence step for the local equation ``b = a`` whichever
  occurrence is chosen — for an OBJECT equality. A step whose equality
  is APPLIED (``validity`` ``OnDomain``: agreement on generators) is
  replayed locally only at an occurrence ``Act(b, x)`` with ``x`` in its
  domain, as ``Act(a, x)`` (:func:`jacopy.proof.validity.apply_at`, the
  one substitution decision); a whole-expression step states the
  (restricted) claim itself, and the record's validity is the meet of
  its steps' (:func:`jacopy.proof.validity.derive_validity`). The
  engine's order is used so the replay tracks the recorded transcript.

Accepted endpoint forms (:data:`ENDPOINT_FORMS`):

* ``"lhs→rhs"`` — ``W`` starts at ``lhs`` and ends at ``rhs``
  (:func:`~jacopy.proof.result.prove`'s ``lhs → NF ← rhs``);
* ``"rhs→lhs"`` — the same read backwards;
* ``"lhs−rhs→0"`` — ``W`` starts at the obstruction
  ``Sum(lhs, Neg(rhs))`` (as :class:`~jacopy.proof.strategies.ExpandAndSimplify`
  builds it) and ends at ``0``;
* ``"rhs−lhs→0"`` — the same with the sides swapped.

``lhs == rhs`` with an empty chain is the reflexive form. Anything
else is ``broken``: the record's chain does not establish its claim.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

from jacopy.core.expr import Expr, Integer, Neg, Sum
from jacopy.core.trust import same_value

ENDPOINT_FORMS = ("reflexive", "lhs→rhs", "rhs→lhs", "lhs−rhs→0", "rhs−lhs→0")


@dataclass(frozen=True)
class ChainShape:
    """The replay verdict: ``ok`` with the endpoint ``form`` it matched,
    or not ok with the ``reason`` of the first failure. ``requires``: the
    label requirements the replayed chain carries to its claim
    (:class:`~jacopy.core.index.IndexRequirement`: a name free in the claim
    is an index of a frame). ``claim`` (collected on request,
    ``chain_shape(claim=True)``): what the replayed chain as ONE recorded
    equality was established under — for every variable its steps leave
    free and ALL state a requirement of, those requirements; a variable some
    step mentions with none is absent (the claim is a fact about that one
    name); ``None`` when the claim is no usable record
    (:func:`jacopy.core.index.claim_requirements`). A citation of the claim
    is judged from it, and from nothing else, by THE scope check, as a
    replayed step is from its own (:func:`jacopy.core.index.usable`)."""

    ok: bool
    form: Optional[str] = None
    reason: str = ""
    requires: Tuple = ()
    claim: Optional[Tuple] = ()

    def __str__(self) -> str:
        return f"connected ({self.form})" if self.ok else f"not a proof of the claim: {self.reason}"


def _used_at(old: Expr, new: Expr, requirements, binders, claim: Optional[dict] = None) -> Optional[tuple]:
    """THE scope check of a replayed step (:func:`jacopy.core.index.usable`):
    may the equality ``old = new``, established under ``requirements`` (the
    step's :class:`~jacopy.core.index.IndexRequirement` records), be used at
    a site under ``binders``? ``None`` when it may not — a binder there
    captures a variable the step is not a schema in, or ranges outside the
    step's requirement, or a label free there does not meet it; otherwise
    the requirements the use carries on to the claim. ``claim`` (a
    collector, :attr:`ChainShape.claim`): what the use states of each
    variable it leaves free — its requirements, or ``None`` once a step
    mentions the variable with none."""
    from jacopy.core.index import scope_under, state_claim, usable

    scope = scope_under(binders)
    if not scope and not requirements and claim is None:
        return ()
    from jacopy.core.binding import free_vars

    free = free_vars(old) | free_vars(new)
    carried = usable(requirements, scope, free) if scope or requirements else ()
    if carried is not None and claim is not None:
        state_claim(claim, requirements, scope, free)
    return carried


def _replace_first(expr: Expr, old: Expr, new: Expr, validity=None, requirements=(), carried=None, claim=None):
    """``expr`` with the first site of ``old`` (engine traversal order)
    rewritten to ``new``; ``None`` when there is none. ``validity`` (the
    step's; ``None`` = an object equality) decides what a site is
    (:func:`jacopy.proof.validity.apply_at`), membership read in the
    current proof's registry context (unknown → none: registry-free
    members only). A site is one only where the step may be USED
    (:func:`_used_at`, ``requirements``: the step's label requirements):
    an equality about a free label (``Σ_{s∈e} δ^s_c = 1``, c an index of e)
    is not an equality for every value a binder of another range gives c,
    and one made under a sum over an explicit set is not one about a free
    label (made under a sum over a frame it is the free statement under "c
    is an index of that frame", which the use carries on). The requirements
    the use carries on are appended to ``carried``."""
    from jacopy.core.traverse import iter_sites
    from jacopy.proof.registry_facts import current_context
    from jacopy.proof.validity import UNIVERSAL, apply_at

    v = UNIVERSAL if validity is None else validity
    ctx = current_context()
    registry = ctx[0] if ctx is not None else None
    for site, rebuild, binders in iter_sites(expr, binders=True):
        hit = apply_at(v, old, new, site, registry)
        if hit is None:
            continue
        more = _used_at(old, new, requirements, binders, claim)
        if more is None:
            continue
        if carried is not None:
            carried.extend(more)
        return rebuild(hit)
    return None


def _requirements(step) -> tuple:
    from jacopy.core.index import requirements_among

    return requirements_among(getattr(step, "registry_facts", ()))


def replay(start: Expr, steps, carried: Optional[list] = None,
           claim: Optional[dict] = None) -> Tuple[Optional[Expr], str]:
    """Run ``steps`` from ``start``; ``(final, "")`` or ``(None, reason)``.
    Every step — one that restates the whole running expression too — is
    asked whether it may be used where it is replayed (:func:`_used_at`);
    the label requirements the chain carries to its claim are appended to
    ``carried``, what the chain states of its free variables is collected in
    ``claim``."""
    cur = start
    for i, s in enumerate(steps):
        asked = _requirements(s)
        if same_value(s.before, cur):
            more = _used_at(s.before, s.after, asked, (), claim)
            if more is None:
                return None, (
                    f"step {i} [{s.rule}] was established under a requirement that does not hold where it is "
                    "used: " + "; ".join(r.describe() for r in asked)[:240]
                )
            if carried is not None:
                carried.extend(more)
            cur = s.after
            continue
        try:
            nxt = _replace_first(cur, s.before, s.after, s.validity, asked, carried, claim)
        except Exception as exc:  # a rebuild refused the substitution
            return None, f"step {i} [{s.rule}] could not be replayed: {type(exc).__name__}: {exc}"
        if nxt is None:
            return None, (
                f"step {i} [{s.rule}] rewrites {s.before._repr_inner()[:120]}, which does not occur in "
                f"the running expression {cur._repr_inner()[:120]} at a site where it may be used"
            )
        cur = nxt
    return cur, ""


def chain_shape(lhs: Expr, rhs: Expr, chain, claim: bool = False) -> ChainShape:
    """Does ``chain`` replay into a proof of ``lhs = rhs``
    (module docstring)? The first matching endpoint form wins. ``claim``:
    also collect what the chain as one recorded equality was established
    under (:attr:`ChainShape.claim`; asked by a citation of the claim)."""
    steps = tuple(getattr(chain, "steps", chain))
    if not steps:
        if same_value(lhs, rhs):
            return ChainShape(True, "reflexive")
        return ChainShape(False, reason="empty chain for a non-trivial claim")
    candidates = (
        ("lhs→rhs", lhs, rhs),
        ("rhs→lhs", rhs, lhs),
        ("lhs−rhs→0", Sum(lhs, Neg(rhs)), Integer(0)),
        ("rhs−lhs→0", Sum(rhs, Neg(lhs)), Integer(0)),
    )
    first_reason = ""
    for form, start, end in candidates:
        if not same_value(steps[0].before, start) and _replace_first(
                start, steps[0].before, steps[0].after, steps[0].validity, _requirements(steps[0])) is None:
            continue
        from jacopy.core.index import claim_requirements, new_claim  # noqa: WPS433

        carried: list = []
        stated = new_claim() if claim else None
        final, reason = replay(start, steps, carried, stated)
        if final is None:
            first_reason = first_reason or f"{form}: {reason}"
            continue
        if same_value(final, end):
            return ChainShape(True, form, requires=tuple(dict.fromkeys(carried)), claim=claim_requirements(stated))
        first_reason = first_reason or (
            f"{form}: the chain ends at {final._repr_inner()[:120]}, not at {end._repr_inner()[:120]}"
        )
    if not first_reason:
        first_reason = (
            f"the first step [{steps[0].rule}] starts at {steps[0].before._repr_inner()[:120]}, "
            "which is neither side of the claim nor their difference"
        )
    return ChainShape(False, reason=first_reason)


__all__ = ["ChainShape", "ENDPOINT_FORMS", "chain_shape", "replay"]


# ------------------------------------------------------------------ #
# accountability of the steps                                        #
# ------------------------------------------------------------------ #


def accountable(step) -> bool:
    """A step is ACCOUNTABLE when something other than its author's word
    licenses it: it was MINTED by a library producer — the expansion
    engine's fired rule, a library normalization pass, a library
    strategy's inference (:func:`jacopy.proof.step.is_minted`; threat
    model there) — or it is an identity (``before == after``). Any step
    built through the public ``ProofStep`` constructor is a hand-built
    claim, whatever tag or key it carries."""
    from jacopy.proof.step import is_minted

    # the caller-supplied tag / key are NOT
    # evidence: anyone can write them. Only a step minted by a library
    # producer — or an identity, which proves nothing — is accountable
    return is_minted(step) or same_value(step.before, step.after)


def unaccountable_steps(steps) -> Tuple[str, ...]:
    """Rule names of the unaccountable steps (children included; the
    sub-proof under a theorem CITATION is the cited record's business)."""
    out = []

    def walk(seq):
        for s in seq:
            if not accountable(s):
                out.append(s.rule)
            if getattr(s, "cites", None) is None:
                walk(s.children)

    walk(steps)
    return tuple(out)


def _any_accountable(steps) -> bool:
    for s in steps:
        if accountable(s) and not same_value(s.before, s.after):
            return True
        if _any_accountable(s.children):
            return True
    return False


@dataclass(frozen=True)
class ChainVerdict:
    """What a theorem record's chain establishes.

    * ``hard`` — a reason the record is NOT a proof at all (empty chain
      for a non-trivial claim; no machine-produced step anywhere): the
      record is legacy (refused by a TheoremBook, cited only explicitly).
    * ``soft`` — reasons the chain does not replay into the claim
      mechanically (disconnected / other endpoints / hand-built steps):
      the record's requirements are still derived, but it is
      "requirements-derived", not "replayed"; it is cited only with
      ``allow_legacy=True`` and every citing result carries the marker.
    """

    shape: ChainShape
    unaccountable: Tuple[str, ...] = ()
    hard: str = ""

    @property
    def replayed(self) -> bool:
        return not self.hard and self.shape.ok and not self.unaccountable

    @property
    def soft(self) -> Tuple[str, ...]:
        out = []
        if not self.shape.ok:
            out.append(self.shape.reason)
        if self.unaccountable:
            names = sorted(set(self.unaccountable))
            shown = ", ".join(repr(n[:60]) for n in names[:4]) + (f", … ({len(names)} rules)" if len(names) > 4 else "")
            out.append(f"{len(self.unaccountable)} hand-built step(s) not produced by a library producer: {shown}")
        return tuple(out)


def chain_verdict(lhs: Expr, rhs: Expr, chain) -> ChainVerdict:
    steps = tuple(getattr(chain, "steps", chain))
    shape = chain_shape(lhs, rhs, steps)
    hard = ""
    trivial = same_value(lhs, rhs)
    if not steps and not trivial:
        hard = "empty chain for a non-trivial claim"
    elif steps and not trivial and not _any_accountable(steps):
        hard = "no step of the chain is machine-produced (every step is a hand-built claim)"
    return ChainVerdict(shape, unaccountable_steps(steps), hard)


__all__ += ["ChainVerdict", "accountable", "chain_verdict", "unaccountable_steps"]
