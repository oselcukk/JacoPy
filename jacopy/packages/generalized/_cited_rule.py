"""
Theorem-citing rewrite rules.

A rule that rewrites by a PROVEN result (Uchino Prop 2.2, the
right-Leibniz of B Eq. (7.2), ...) is a citation, not a definitional
unfolding: its steps must carry the cited :class:`~jacopy.proof.theorems.Theorem` so
the theorem's own requirements (the declared axioms it was proved
from) flow transitively into every result that uses the rule.

:class:`CitedTheoremMixin` gives a ``Definition`` subclass that
contract:

* ``role = "theorem"`` and a non-``None`` :meth:`theorem_proof_builder`
  (the engine then tags the step ``"theorem"`` and records
  ``cites=rule.theorem``; foundational mode inlines the cited chain);
* the cited theorem is PROVED ON THE RULE'S OWN STRUCTURE, lazily, on
  the first candidate match — and when that proof fails (the structure
  does not support the theorem) the rule never fires: default reject.

The mixin is deliberately NOT a ``Definition`` subclass (it is not a
rule by itself, so it has no entry in the role inventory).
"""

from __future__ import annotations

from typing import Optional

from jacopy.proof.chain import ProofChain
from jacopy.proof.strategies import ProofFailure

_UNBUILT = object()


class CitedTheoremMixin:
    """Mixin for theorem-citing rules; subclasses implement
    :meth:`_prove_cited` (returning the cited ``Theorem``) and call
    :meth:`_licensed` inside ``matches``."""

    role = "theorem"

    _cited_theorem = _UNBUILT

    def _prove_cited(self):  # pragma: no cover - abstract
        raise NotImplementedError

    def _cited(self):
        if self._cited_theorem is _UNBUILT:
            from jacopy.core.registry import evidence_reads

            try:
                # an EVIDENCE read scope (J-012): the registry answers the
                # lazy proof consults are the cited THEOREM's requirements
                # (its chain records them; every citing step inherits
                # them through ``cites``), not hypotheses of whichever
                # step first asked for the theorem — so the steps' records
                # do not depend on the order the rule is consulted in. For
                # the same reason the proof runs at no site: like every
                # computation a rule starts while it is asked, it begins
                # under the empty scope with no collector of the asking
                # firing (jacopy.core.index.scope_under), so the binders of
                # the site that first asked are not its own
                with evidence_reads():
                    self._cited_theorem = self._prove_cited()
            except (NotImplementedError, RecursionError):
                # programming errors (both are RuntimeError subclasses):
                # never swallowed into an inert rule
                raise
            except (ProofFailure, ValueError, RuntimeError):
                # the structure does not support the cited theorem, or
                # the lazy prover did not converge (RuntimeError): the
                # verdict is cached and the rule stays inert (default
                # reject) — never re-attempted on every candidate
                self._cited_theorem = None
        return self._cited_theorem

    def _licensed(self) -> bool:
        """The rule may fire: the cited theorem was proved on this
        structure AND is an object equality. A mixin rule rewrites by its
        own ``matches`` / ``rewrite``, which no validity check governs, so
        a theorem whose validity is restricted (an applied equality,
        :mod:`jacopy.proof.validity`) keeps the rule inert (default
        reject); such a theorem is cited through ``TheoremDefinition``,
        which decides each site."""
        from jacopy.proof.validity import Universal

        t = self._cited()
        return t is not None and isinstance(t.validity, Universal)

    @property
    def theorem(self):
        """The cited :class:`Theorem` (``None`` when it could not be
        proved on this structure — the rule then never matches)."""
        return self._cited()

    def theorem_proof_builder(self):
        def build(_expr) -> ProofChain:
            t = self._cited()
            return t.proof if t is not None else ProofChain([])

        return build


def private_function(name: str = "f"):
    """Generic scalar functions for proving a cited theorem without writing
    helper symbols into the caller's registry: one FRESH, CERTIFIED generic
    probe per name (:func:`~jacopy.proof.kernel.extensionality.fresh_generic_function`,
    THE probe judge), in a fresh private registry that declares nothing.
    A fixed name declared in a private registry put that private declaration
    (``Graded(0) on h``) into every citing result's requirements and relied
    on the name not meeting the caller's (K-SAG F25-5 lane R, lane C sweep).
    Returns ``(functions, registry)``."""
    from jacopy.core.registry import PropertyRegistry
    from jacopy.proof.kernel.extensionality import fresh_generic_function

    reg = PropertyRegistry()
    out = []
    for hint in name.split():
        out.append(fresh_generic_function(avoid=tuple(out), hint=hint, registry=reg).atom)
    return tuple(out), reg


def try_fire_declared(rule, start):
    """The step of a DECLARED rule applied at ``start``, produced by a
    library engine (so it carries provenance), never hand-built: a
    hand-made step must not turn a record's legacy requirement into a
    declared one. ``None`` when the rule does not fire at the root (a
    builder then returns its verdict on its own goal,
    :func:`jacopy.proof.legs.leg_failed`)."""
    from jacopy.proof.expansion import ExpansionEngine

    return ExpansionEngine([rule]).fire_at_root(rule, start)


def fire_declared(rule, start):
    """:func:`try_fire_declared` for a site the builder's own construction
    fixes (a pre-kernel refusal): raises :class:`ProofFailure` unless the
    rule fires at the root."""
    step = try_fire_declared(rule, start)
    if step is None:
        raise ProofFailure(f"{rule.name} does not fire at the root of {start._repr_inner()[:100]}")
    return step


def cited_record(result):
    """The theorem record a prover's :class:`~jacopy.proof.result.ProofResult`
    carries, for a citing rule: the record of a result that REACHES its
    goal (``CLOSED``, or ``UNVERIFIED`` — the record then keeps its
    unreplayed marker, which every citing step inherits), else
    :class:`ProofFailure` (the citing rule stays inert)."""
    if result.status in ("CLOSED", "UNVERIFIED") and result.theorem is not None:
        return result.theorem
    raise ProofFailure(f"the cited theorem did not reach its goal: {result.status}: {result.reason}")


__all__ = ["CitedTheoremMixin", "cited_record", "fire_declared", "private_function", "try_fire_declared"]
