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
from jacopy.proof.chain import ProofChain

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
    free and ALL state a requirement of, those requirements, the ones in
    ``requires`` among them (what the use of a step under a binder rests
    on is a hypothesis of the claim: one answer, read twice); a variable
    some step mentions with none is absent (the claim is a fact about that
    one name); ``None`` when the claim is no usable record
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


def _used_at(old: Expr, new: Expr, requirements, binders) -> Optional[tuple]:
    """THE scope check of a replayed step (:func:`jacopy.core.index.usable`):
    may the equality ``old = new``, established under ``requirements`` (the
    step's :class:`~jacopy.core.index.IndexRequirement` records), be used at
    a site under ``binders``? ``None`` when it may not — a binder there
    captures a variable the step is not a schema in, or ranges outside the
    step's requirement, or a label free there does not meet it; otherwise
    the requirements the use carries on to the claim."""
    from jacopy.core.index import scope_under, usable

    scope = scope_under(binders)
    if not scope and not requirements:
        return ()
    from jacopy.core.binding import free_vars

    return usable(requirements, scope, free_vars(old) | free_vars(new))


def _state(claim: dict, old: Expr, new: Expr, requirements, binders, whole=None) -> None:
    """Collect in ``claim`` (:attr:`ChainShape.claim`) what the admitted use
    of ``old = new`` at a site under ``binders`` states of each variable the
    running expression leaves free — what the use carries on (the answer
    of the scope check :func:`_used_at` got, asked of the same judgment by
    the collector), or that the chain is a fact about that one name once a
    step mentions the variable with no requirement
    (:func:`jacopy.core.index.state_claim`). ``whole``: ``(before, after)``
    of the running expression when an OBJECT equality was used at a site
    INSIDE it — the replayed equality is the one of the whole expression,
    a schema in every name only the context of the site mentions and the
    use carries nothing about; ``None``
    when the step restates the whole running expression, and for an
    applied equality (it holds on its domain only; ``old = new`` is then
    the equality as applied, ``Act(lhs, a) = Act(rhs, a)``, so the names
    of the argument are names the use mentions — one-name facts, never
    context)."""
    from jacopy.core.binding import free_vars
    from jacopy.core.index import scope_under, state_claim

    inside = None if whole is None else free_vars(whole[0]) | free_vars(whole[1])
    state_claim(claim, requirements, scope_under(binders), free_vars(old) | free_vars(new), inside)


def _replace_first(expr: Expr, old: Expr, new: Expr, validity=None, requirements=(), carried=None, claim=None):
    """``expr`` with the first site of ``old`` (engine traversal order)
    rewritten to ``new``; ``None`` when there is none. ``validity`` (the
    step's; ``None`` = an object equality) decides what a site is
    (:func:`jacopy.proof.validity.apply_at`), membership read in the
    current proof's registry context (unknown → none: registry-free
    members only). A site is one only where the step may be USED
    (:func:`_used_at`, ``requirements``: the step's label requirements),
    and what is used there is the equality AS IT STANDS AT THE SITE — the
    site and what replaces it: for an applied equality ``Act(old, a) =
    Act(new, a)``, which mentions the variables of ``a`` (under a sum over
    one of them the use is a capture: ``X = Y`` on the algebra generated by
    ``Γ^a_bc`` says nothing of ``Σ_b X(Γ^a_bc)``). So
    an equality about a free label (``Σ_{s∈e} δ^s_c = 1``, c an index of e)
    is not an equality for every value a binder of another range gives c,
    and one made under a sum over an explicit set is not one about a free
    label (made under a sum over a frame it is the free statement under "c
    is an index of that frame", which the use carries on). The requirements
    the use carries on are appended to ``carried``; what the use states of
    the variables of the whole expression is collected in ``claim``
    (:func:`_state`)."""
    from jacopy.core.traverse import iter_sites
    from jacopy.proof.registry_facts import current_context
    from jacopy.proof.validity import UNIVERSAL, Universal, apply_at

    v = UNIVERSAL if validity is None else validity
    ctx = current_context()
    registry = ctx[0] if ctx is not None else None
    for site, rebuild, binders in iter_sites(expr, binders=True):
        hit = apply_at(v, old, new, site, registry)
        if hit is None:
            continue
        # the equality USED at the site is ``site = hit``: ``old = new`` itself for an object equality,
        # ``Act(old, a) = Act(new, a)`` for an applied one. That one is judged and collected, so the
        # variables of the argument ``a`` are variables the use mentions: the agreement holds for that ``a``
        # (a member of the domain), not for every value of a name in it, and a binder of the site that binds
        # such a name captures it
        more = _used_at(site, hit, requirements, binders)
        if more is None:
            continue
        out = rebuild(hit)
        if claim is not None:
            # an OBJECT equality used at a site is the equality of the whole expression for every value of a
            # name only the context mentions (congruence): the collector derives that record. For an applied
            # equality it derives none (the names of the argument are one-name facts by the line above; a
            # name of the context beyond the argument is left without a record, the careful side)
            inside = (expr, out) if isinstance(v, Universal) else None
            _state(claim, site, hit, requirements, binders, whole=inside)
        if carried is not None:
            carried.extend(more)
        return out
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
            more = _used_at(s.before, s.after, asked, ())
            if more is None:
                return None, (
                    f"step {i} [{s.rule}] was established under a requirement that does not hold where it is "
                    "used: " + "; ".join(r.describe() for r in asked)[:240]
                )
            if claim is not None:
                _state(claim, s.before, s.after, asked, ())
            if carried is not None:
                carried.extend(more)
            cur = s.after
            continue
        try:
            nxt = _replace_first(cur, s.before, s.after, s.validity, asked, carried, claim)
        except Exception as exc:  # a rebuild refused the substitution
            from jacopy.proof.expansion import caller_interrupt  # noqa: WPS433 - the engine imports the kernel's modules

            if caller_interrupt(exc):
                raise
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


# ------------------------------------------------------------------ #
# the sealed transcript                                              #
# ------------------------------------------------------------------ #


class SealedChain(ProofChain):
    """A transcript that no longer changes once it is built (K-SAG F26,
    core round, mk-A1): the chain of a :class:`~jacopy.proof.result.ProofResult`,
    the :class:`~jacopy.proof.verifier.CertifiedChain` of
    :func:`~jacopy.proof.verifier.show_equal` and the proof of a
    :class:`~jacopy.proof.theorems.Theorem` whose requirements were derived.
    A verdict read from a chain (THE kernel's status, a record's
    ``chain_replayed``) is read once; a chain that could grow a step
    afterwards would carry a verdict it was never judged by. ``append`` /
    ``extend`` raise :class:`~jacopy.errors.JacoPyValueError` (a chain has no
    item assignment); build a new :class:`ProofChain` from ``chain.steps`` to
    extend a transcript (it is judged again wherever it is used)."""

    __slots__ = ("_sealed",)

    def __init__(self, steps=()) -> None:
        super().__init__(steps)
        self._sealed = True

    def append(self, step) -> None:
        if getattr(self, "_sealed", False):
            from jacopy.errors import JacoPyValueError  # noqa: WPS433

            raise JacoPyValueError(
                f"a {type(self).__name__} is sealed: its verdict was read from it as it is; "
                "build a new ProofChain(chain.steps) to extend the transcript")
        super().append(step)


def sealed(chain) -> "SealedChain":
    """``chain`` itself when it is sealed, else a :class:`SealedChain` of its
    steps (the caller's chain stays as it is: changing it later changes
    nothing that was read from the sealed copy)."""
    if isinstance(chain, SealedChain):
        return chain
    return SealedChain(getattr(chain, "steps", chain))


__all__ += ["SealedChain", "sealed"]
