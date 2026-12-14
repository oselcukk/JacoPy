"""
THE derived instance of an identity at given arguments (K-SAG F26 MEK-instance).

A builder often needs an identity ``L = R`` at arguments it chooses, in a
FACE the identity's rule does not fire on: the declared fundamental identity
fires on ``[Πω, Πη]`` but a builder needs it as the composed action
``Πω(Πη s) − Πη(Πω s) − Π[ω,η](s)``; ``[π,π]_SN = 0`` fires on the
evaluation ``[π,π](df, dg, dh)`` but a builder needs the cyclic sum of
nested brackets it expands to. The builder used to write such an instance
as ONE hand-built step ``seed → 0`` (an axiom-instance record the kernel
does not replay: the verdict was UNVERIFIED). This module derives it.

The builder says WHICH identity and WHICH arguments; everything else is
library producers, and THE kernel replays the result:

* :func:`proved` — ``lhs = rhs`` by :class:`~jacopy.proof.strategies.ExpandAndSimplify`
  over the rules the caller names (typically the identity's own rule
  restricted to ONE node, and the definition that changes the face);
* :func:`normal_form_record` — ``expr = NF(expr)``, the citing engine's
  recorded normalization;
* :func:`zero_in_face` — ``NF(seed) = 0`` under the citing engine, from
  zero records ``Z_i = 0`` the caller derived: the normalization is cited
  backwards (``NF(seed) → seed``), then the ``Z_i`` where they occur, then
  simplification. A lift of an instance (``W(S)``, ``d(S)``, ``±S``, ``S``
  paired) is the same call with the lifted seed.

Trust. Nothing here is a new kind of step or a new replay rule: every record
is a :class:`~jacopy.proof.theorems.Theorem` whose chain a library producer
wrote and whose requirements are DERIVED (``with_structural_requires``), so
a declaration the instance rests on is named in ``requires`` by the
declaration rule's own name. A declaration rule is used only as the engine
holds it (the engine's firing gate checks the licence when it fires): a
structure that does not declare the identity yields no rule and therefore no
instance. A face the engine does not connect to the identity is not forced:
:func:`zero_in_face` raises :class:`~jacopy.proof.strategies.ProofFailure`
and the caller drops the instance (its verdict then says what is missing).
"""

from __future__ import annotations

from typing import Iterable, Optional, Sequence

from jacopy.core.expr import Expr, Integer

__all__ = ["citing_rules", "negated", "normal_form_record", "proved", "zero_in_face"]


def citing_rules(engine) -> list:
    """The declarations of ``engine`` (rules of role ``assumption``): a
    record that rests on one is citable only where it is present."""
    from jacopy.proof.expansion import effective_role

    return [r for r in getattr(engine, "definitions", ()) if effective_role(r) == "assumption"]


def _slot_zero() -> list:
    from jacopy.central.calculus.bracket_calculus import SlotZeroDefinition

    return [SlotZeroDefinition()]


def proved(name: str, lhs: Expr, rhs: Expr, rules: Iterable, *, registry=None, statement: Optional[str] = None,
           source=None, max_steps: int = 20000, generality: str = "instance"):
    """``lhs = rhs`` by :class:`~jacopy.proof.strategies.ExpandAndSimplify`
    over an engine of exactly ``rules`` (THE kernel certifies the chain:
    :func:`jacopy.proof.result.certified_chain`), as a
    :class:`~jacopy.proof.theorems.Theorem` with derived requirements. A
    strategy that does not reach ``rhs`` raises
    :class:`~jacopy.proof.strategies.ProofFailure`."""
    from jacopy.proof.expansion import ExpansionEngine
    from jacopy.proof.result import certified_chain
    from jacopy.proof.strategies import ExpandAndSimplify
    from jacopy.proof.theorems import Theorem

    engine = ExpansionEngine(list(rules), registry=registry)
    chain = certified_chain(ExpandAndSimplify(), lhs, rhs, registry=registry, engine=engine, max_steps=max_steps,
                            what=f"the derived instance '{name}'")
    return Theorem(name=name, statement=statement or name, lhs=lhs, rhs=rhs, proof=chain, generality=generality,
                   source=source).with_structural_requires(registry)


def normal_form_record(engine, expr: Expr, registry=None, *, name: str = "recorded normal form", rounds: int = 10,
                       max_steps: int = 1024):
    """``expr = NF(expr)``: the recorded normalization of ``expr`` by
    ``engine`` (the defaults of ``normalized_by``) as a theorem. A run that
    does not reach a fixpoint raises
    :class:`~jacopy.proof.normalize.NormalizationBudgetExceeded`."""
    from jacopy.proof.chain import ProofChain
    from jacopy.proof.normalize import normalize
    from jacopy.proof.theorems import Theorem

    nf = normalize(engine, expr, registry, rounds=rounds, max_steps=max_steps, record=True, whole_steps=True)
    nf.require(name)
    return Theorem(name=name, statement=name, lhs=expr, rhs=nf.expr, proof=ProofChain(list(nf.chain)),
                   generality="instance").with_structural_requires(registry)


def zero_in_face(name: str, seed: Expr, zeros: Sequence, *, engine, registry=None, statement: Optional[str] = None,
                 source=None, extra: Sequence = (), max_steps: int = 20000, face=None):
    """``NF(seed) = 0`` under ``engine`` (the citing engine), derived from
    the caller's zero records ``zeros`` (theorems ``Z_i = 0`` with replaying
    chains): the recorded normalization ``seed = NF(seed)`` is cited
    backwards, the ``Z_i`` where they occur, then the engine's declarations
    and slot-zero linearity (``extra``: further rules the caller names).
    Returns the theorem (``lhs`` = ``NF(seed)``, the side the citing engine
    meets), or ``None`` when ``NF(seed)`` is ``0`` already (nothing to
    cite). A seed the zeros do not account for raises
    :class:`~jacopy.proof.strategies.ProofFailure`: the caller drops it,
    never replaces it by a hand-built record. ``face``: the
    :func:`normal_form_record` of ``seed`` under ``engine`` when the caller
    already holds it (it must be that record: its ``lhs`` is ``seed``)."""
    from jacopy.errors import JacoPyValueError
    from jacopy.proof.theorems import TheoremDefinition

    if face is None:
        face = normal_form_record(engine, seed, registry, name=f"{name}: recorded normal form")
    elif face.lhs != seed:
        raise JacoPyValueError("zero_in_face: the given normal-form record is not the seed's")
    if face.rhs == Integer(0):
        return None
    rules = [TheoremDefinition(face, reverse=True)] + [TheoremDefinition(z) for z in zeros]
    rules += list(extra) + citing_rules(engine) + _slot_zero()
    direct = next((z for z in zeros if z.lhs == seed), None)
    if direct is not None:
        # a zero record OF the seed itself: the two citations at the root, in this order
        # (NF(seed) → seed → 0), each fired through the engine's one firing gate — no search, so
        # no other rule of the citing engine rewrites the seed first
        found = _at_root(name, face, direct, rules, registry=registry, statement=statement, source=source)
        if found is not None:
            return found
    return proved(name, face.rhs, Integer(0), rules, registry=registry, statement=statement, source=source,
                  max_steps=max_steps)


def _at_root(name, face, zero, rules, *, registry=None, statement=None, source=None):
    """``NF(seed) = 0`` as the two root citations ``NF(seed) → seed`` (``face``
    read backwards) and ``seed → 0`` (``zero``), certified by THE kernel; ``None``
    when a citation does not fire there or the kernel does not close it."""
    from jacopy.proof.chain import ProofChain
    from jacopy.proof.expansion import ExpansionEngine
    from jacopy.proof.result import Goal, certify
    from jacopy.proof.theorems import Theorem, TheoremDefinition

    engine = ExpansionEngine(list(rules), registry=registry)
    back = engine.fire_at_root(TheoremDefinition(face, reverse=True), face.rhs)
    if back is None or back.after != face.lhs:
        return None
    kill = engine.fire_at_root(TheoremDefinition(zero), face.lhs)
    if kill is None or kill.after != Integer(0):
        return None
    # the engine is passed for its owners: the kernel (and the model oracle) see the declared structures
    res = certify(Goal(face.rhs, Integer(0)), ProofChain([back, kill]), registry=registry, engine=engine)
    if res.status != "CLOSED":
        return None
    return Theorem(name=name, statement=statement or name, lhs=face.rhs, rhs=Integer(0), proof=res.chain,
                   generality="instance", source=source).with_structural_requires(registry)


def negated(theorem, *, name: str, registry=None, declared: Sequence = ()):
    """``−lhs = 0`` (``−lhs`` simplified) from ``theorem`` (``lhs = 0``), by
    :func:`zero_in_face` over the simplifier alone: the simplification
    cited backwards, ``theorem`` inside the negation, ``−0 → 0``.
    ``name``: the caller's name for the new record (a record's name is
    only displayed here). ``declared``: the declaration rules the theorem's
    citation needs (those of the engine that will cite the result).
    ``None`` when ``−lhs`` simplifies to 0."""
    from jacopy.core.expr import Neg
    from jacopy.proof.expansion import ExpansionEngine

    return zero_in_face(name, Neg(theorem.lhs), [theorem],
                        engine=ExpansionEngine([], registry=registry), registry=registry, extra=declared,
                        statement=f"−({theorem.statement})", source=theorem.source)
