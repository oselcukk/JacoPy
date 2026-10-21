"""
The result / assumption / provenance model.

A proof attempt answers three different questions, and this module
keeps the answers apart:

* WHAT was attempted — :class:`Goal` (``lhs = rhs``) and the
  :class:`ProofResult.status`: ``CLOSED`` (the two sides met),
  ``RESIDUAL`` (the engine reached a fix-point with a surviving
  difference — NOT a disproof, see below), ``BUDGET`` (the step budget
  ran out before a fix-point) or ``INVALID`` (the goal is ill-typed:
  a 1-form equated to a 2-form, a vector to a function …; nothing was
  run). There is no ``DISPROVED``: an unreduced residual is never a
  certificate of non-zero.
* WHAT IT DEPENDS ON — ``requires``: the :class:`Assumption` records.
  ``declared`` — a declared axiom of a structure that actually fired
  (with its owner and the number of instances); ``structure`` — the
  structure objects those axioms belong to; ``scope`` — the proof's
  generality when it is an instance proof (an instance certificate is
  never upgraded to a general one); ``legacy`` — an assumption that is
  RECORDED but not structurally verified: a step whose rule carries no
  role, an unverified citation. ``textual`` — a ``from_axioms`` prose
  entry no step accounts for: kept visible, NOT a verification input
  (prose is not a trust boundary; the structural record is). Also a
  theorem record whose chain does not literally run ``lhs → rhs``.
  Legacy entries are kept, never dropped (the citation check decides
  what may cite them).
* HOW it was derived — ``provenance``: cited theorems, definitional
  unfoldings, canonicalizations, plain engine steps, computations.
  These are not assumptions: a definition assumes nothing.

``CLOSED`` is always shown "under" its assumptions (:meth:`summary`).
The result carries the build version from the package metadata (no
``.git`` needed) and the step :class:`Budget`.

The old ``(chain, theorem)`` returns of the provers are untouched:
:meth:`ProofResult.from_theorem` and :meth:`ProofResult.from_chain`
wrap them, and :func:`prove` is the small driver that produces a
result directly from an engine.
"""

from __future__ import annotations
from jacopy.core.trust import record_kind as _t_record_kind
from jacopy.core.trust import key_of as _t_key_of
from jacopy.core.trust import owner_of as _t_owner_of, step_label as _t_step_label, step_role as _t_step_role, structure_declarations as _t_structure_declarations
from jacopy.core.trust import same_bundle as _same_bundle_id
from jacopy.core.trust import same_structure as _same_structure

from dataclasses import dataclass, field
from typing import Iterable, List, Optional, Sequence, Tuple

from jacopy.algorithms.simplify import simplify
from jacopy.central.objects.kind import kind_of
from jacopy.core.expr import Expr, Integer, Neg, Sum
from jacopy.core.registry import track_reads
from jacopy.proof.expansion import is_library_engine
from jacopy.proof.ownership import chain_owners, owner_name
from jacopy.proof.registry_facts import facts_from_log, facts_of, registry_context, requirement_records, step_facts
from jacopy.proof.registry_facts import user_facts_of
from jacopy.proof.replay import chain_verdict, replay, unaccountable_steps
from jacopy.proof.theorems import GENERALITY_TAGS, Theorem
from jacopy.proof.validity import OnDomain, derive_validity
from jacopy.oracle.hook import on_closed
from jacopy.proof.chain import ProofChain
from jacopy.proof.step import ProofStep, _mint, is_minted

STATUSES = ("CLOSED", "RESIDUAL", "BUDGET", "INVALID")
ASSUMPTION_KINDS = ("declared", "hypothesis", "caller", "structure", "scope", "legacy", "textual", "registry", "unreplayed", "domain")
PROVENANCE_KINDS = ("theorem", "definition", "canonicalization", "engine-step", "computation")

_CANONICAL_RULES = ("simplify", "canonicalize", "normalize", "collect", "sort", "flatten", "distribute")


def package_version() -> str:
    """The installed package version from the build metadata (the
    ``jacopy.__version__`` fallback when not installed)."""
    try:
        from importlib.metadata import version

        return version("jacopy")
    except Exception:  # pragma: no cover - not installed as a distribution
        import jacopy

        return getattr(jacopy, "__version__", "unknown")


@dataclass(frozen=True)
class Goal:
    lhs: Expr
    rhs: Expr

    def __post_init__(self) -> None:
        if not isinstance(self.lhs, Expr) or not isinstance(self.rhs, Expr):
            raise TypeError("Goal sides must be Exprs")

    def __str__(self) -> str:
        return f"{self.lhs._repr_inner()} = {self.rhs._repr_inner()}"


@dataclass(frozen=True)
class Assumption:
    """One logical dependency of a result (module docstring)."""

    kind: str
    name: str
    owner: object = field(default=None, compare=False)
    instances: int = field(default=0, compare=False)
    example: Optional[Expr] = field(default=None, compare=False)
    #: structural key of the licensing rule (``Definition.key``); a
    #: ``declared`` entry always has one — a citation checks that a rule
    #: with the same key is registered in the citing engine
    key: object = field(default=None, compare=False)

    def __post_init__(self) -> None:
        if self.kind not in ASSUMPTION_KINDS:
            raise ValueError(f"Assumption.kind must be one of {ASSUMPTION_KINDS}, got {self.kind!r}")

    @property
    def legacy(self) -> bool:
        return self.kind == "legacy"

    def __str__(self) -> str:
        who = f" [{self.owner!r}]" if self.owner is not None else ""
        times = f" ×{self.instances}" if self.instances > 1 else ""
        return f"{self.kind}: {self.name}{who}{times}"


@dataclass(frozen=True)
class Provenance:
    """One derivation ingredient (not an assumption)."""

    kind: str
    name: str
    owner: object = field(default=None, compare=False)
    count: int = field(default=1, compare=False)

    def __post_init__(self) -> None:
        if self.kind not in PROVENANCE_KINDS:
            raise ValueError(f"Provenance.kind must be one of {PROVENANCE_KINDS}, got {self.kind!r}")

    def __str__(self) -> str:
        times = f" ×{self.count}" if self.count > 1 else ""
        return f"{self.kind}: {self.name}{times}"


@dataclass(frozen=True)
class Budget:
    steps: int
    max_steps: Optional[int] = None
    exhausted: bool = False

    def __str__(self) -> str:
        cap = f"/{self.max_steps}" if self.max_steps is not None else ""
        return f"{self.steps}{cap} steps" + (" (exhausted)" if self.exhausted else "")


# ------------------------------------------------------------------ #
# classification of a chain                                          #
# ------------------------------------------------------------------ #


def _dominant(owner, candidates):
    """The structure among ``candidates`` that ``owner`` is a
    SUB-STRUCTURE of — same tree-visible name and bundle, declarations
    a subset of the candidate's — with the most declarations; a proof
    run under fewer axioms of the same structure (the provers' reduced
    twins, e.g. "E without jacobi") depends on that structure, not on a
    second same-named owner. ``owner`` itself when none dominates."""

    decl = _t_structure_declarations(owner)
    if decl is None:
        return owner
    best, best_size = owner, len(decl)
    for c in candidates:
        cdecl = _t_structure_declarations(c)
        if cdecl is None or c is owner:
            continue
        if (
            owner_name(c) == owner_name(owner)
            and _same_bundle_id(getattr(c, "bundle", None), getattr(owner, "bundle", None))
            and set(decl) <= set(cdecl)
            and len(cdecl) >= best_size
        ):
            best, best_size = c, len(cdecl)
    return best


def _classify(steps: Iterable[ProofStep], principal=None):
    """Walk the steps (children included) and bucket them into
    assumptions and provenance, aggregated by (kind, name, owner).
    Owners that are sub-structures of another owner seen in the proof
    (or of ``principal``) are folded into it (:func:`_dominant`)."""
    assumptions: dict = {}
    provenance: dict = {}
    owners_seen: list = [] if principal is None else [principal]

    def collect(seq):
        for s in seq:
            o = _t_owner_of(s)
            if o is not None and not any(o is x for x in owners_seen):
                owners_seen.append(o)
            collect(s.children)

    collect(steps)
    canon = {id(o): _dominant(o, owners_seen) for o in owners_seen}

    def bump(table, kind, name, owner, example=None, rkey=None):
        owner = canon.get(id(owner), owner) if owner is not None else None
        key = (kind, name, id(owner) if owner is not None else None, _hashable(rkey))
        if key in table:
            k, n, o, c, ex, rk = table[key]
            table[key] = (k, n, o, c + 1, ex, rk)
        else:
            table[key] = (kind, name, owner, 1, example, rkey)

    def declared_or_legacy(s, owner):
        # a declared assumption must name its licensing rule (key); a
        # hand-built assumption step without one cannot be located in
        # another engine and stays a legacy record
        rkey = _t_key_of(s)
        label = _t_step_label(s)
        if rkey is None:
            bump(assumptions, "legacy", f"assumption instance without a licensing rule: {s.rule}", owner, s.before)
        elif label == "declared":
            # "declared" ONLY where the engine's firing gate found the
            # owner's declaration (jacopy.core.trust invariant)
            bump(assumptions, "declared", s.rule, owner, s.before, rkey)
        elif label in ("caller", "hypothesis"):
            bump(assumptions, label, s.rule, owner, s.before, rkey)
        else:
            # no gate label (a hand-built step) or an assumption no
            # declaration licenses: recorded, never "declared"
            bump(assumptions, "legacy", f"assumption not licensed by a declaration: {s.rule}", owner, s.before, rkey)

    def inherit(cited):
        # every requirement kind of the cited record flows to the citing
        # proof — "textual" from_axioms entries included and
        # "structure" (also a structure no inherited declared record
        # names); an unknown kind
        # is kept as legacy, never dropped
        for a in getattr(cited, "requires", ()) or ():
            kind = _t_record_kind(a)
            if kind == "domain":
                # NOT inherited: a restricted theorem is cited only at a
                # site ``Act(lhs, a)`` with ``a`` in its domain, and the
                # citing step's claim ``Act(lhs, a) = Act(rhs, a)`` is an
                # object equality — the restriction is discharged at the
                # citation (jacopy.proof.validity.admits)
                continue
            if kind in ASSUMPTION_KINDS:
                bump(assumptions, kind, a.name, _t_owner_of(a), a.example, _t_key_of(a))
            else:
                bump(assumptions, "legacy", f"unrecognized requirement kind {kind!r} of theorem "
                     f"{getattr(cited, 'name', '?')}: {getattr(a, 'name', a)!r}", _t_owner_of(a))

    def visit(seq):
        for s in seq:
            tag, role = s.provenance_tag, _t_step_role(s)
            owner = _t_owner_of(s)
            if role == "assumption":
                declared_or_legacy(s, owner)
                if tag == "theorem":
                    bump(provenance, "theorem", s.rule, owner)
            elif tag == "theorem":
                bump(provenance, "theorem", s.rule, owner)
                cited = getattr(s, "cites", None)
                if role == "unverified-citation":
                    # a TheoremBook record cited under its explicit
                    # ``unverified`` flag
                    bump(assumptions, "legacy", f"unverified citation (record marked unverified): {s.rule}", owner, s.before)
                    if cited is not None:
                        inherit(cited)
                elif cited is not None and type(cited) is _theorem_class():
                    # TRANSITIVE requirements: a citation
                    # contributes ALL its own requirements; an unverified
                    # (legacy) one is, in addition, a legacy assumption
                    if getattr(cited, "legacy", True):
                        bump(assumptions, "legacy", f"unverified citation: theorem {cited.name}", _t_owner_of(cited), s.before)
                    inherit(cited)
                elif cited is not None:
                    # not an exact Theorem record: its verdict properties
                    # are not trusted — legacy, its
                    # requirements still carried
                    bump(assumptions, "legacy", f"unverified citation: {type(cited).__name__} is not a Theorem record: {s.rule}", owner, s.before)
                    inherit(cited)
                elif _t_key_of(s) is None and not s.children:
                    # a HAND-BUILT theorem claim with neither the cited object
                    # nor an attached derivation: not verifiable here.
                    # A step fired by a registered theorem-
                    # classified rule carries the rule's key: its derivation
                    # is the rule's proof builder (foundational mode inlines
                    # it) — provenance, not an assumption.
                    bump(assumptions, "legacy", f"unverified citation: {s.rule}", owner, s.before)
            elif tag == "axiom":
                if role == "definition":
                    bump(provenance, "definition", s.rule, owner)
                    rk = _t_key_of(s)
                    if type(rk) is tuple and rk[:1] == ("OwnerResolutionDefinition",):
                        # K-SAG 2.5 lane K (decision log §6): a bare-name node was bound to this owner by
                        # name — a structure requirement. Decided by the step's SEALED rule key
                        # (a library rule's key names its class), never by the display name (M-4)
                        bump(assumptions, "structure", s.rule, owner, s.before)
                else:
                    # the rule recorded no role: a hand-built or unmigrated
                    # step — kept as an assumption, marked legacy
                    bump(assumptions, "legacy", s.rule, owner, s.before)
            elif tag == "computation":
                bump(provenance, "computation", s.rule, owner)
            else:
                low = s.rule.lower()
                kind = "canonicalization" if any(low.startswith(c) or f" {c}" in low for c in _CANONICAL_RULES) else "engine-step"
                bump(provenance, kind, s.rule, owner)
            # a whole-expression wrapper carries its local step as the only
            # child: that child is the SAME event (same rule and metadata)
            # and is not counted twice — but ITS children (a modulo
            # citation's recorded normalization, a foundational sub-proof)
            # are always visited: skipping the wrapper's twin must never
            # drop a sub-step's requirements
            kids = []
            for c in s.children:
                if len(s.children) == 1 and _same_event(c, s):
                    kids.extend(c.children)
                else:
                    kids.append(c)
            visit(kids)

    visit(steps)
    # registry answers the steps relied on:
    # recorded on the steps by their producers; a cited theorem's own
    # registry records arrived through its requires above

    cited_registry = []
    for key in [k for k in assumptions if k[0] == "registry"]:
        k_, n_, o_, c_, ex_, rk_ = assumptions[key]
        parsed = facts_of([Assumption(k_, n_, o_, c_, ex_, rk_)])
        if parsed:
            cited_registry.extend(parsed)
            del assumptions[key]
        else:
            # a registry record whose facts cannot be read back cannot be
            # checked at a citation: never dropped silently — legacy
            del assumptions[key]
            bump(assumptions, "legacy", f"unverifiable registry requirement (no readable facts): {n_}", o_, ex_)
    # caller declarations a cited theorem carries: merged with the
    # steps' own (one record per declaration)
    for key in [k for k in assumptions if k[0] == "caller"]:
        k_, n_, o_, c_, ex_, rk_ = assumptions[key]
        parsed = user_facts_of([Assumption(k_, n_, o_, c_, ex_, rk_)])
        if parsed:
            cited_registry.extend(parsed)
            del assumptions[key]
    cited_registry = tuple(cited_registry)
    req = [Assumption(k, n, o, c, ex, rk) for (k, n, o, c, ex, rk) in assumptions.values()]
    req.extend(requirement_records(tuple(step_facts(steps)) + cited_registry))
    prov = [Provenance(k, n, o, c) for (k, n, o, c, _, _) in provenance.values()]
    # the structures behind the declared axioms are assumptions too
    seen_owners: list = []
    for a in req:
        if a.kind == "declared" and _t_owner_of(a) is not None and not any(_same_structure(_t_owner_of(a), o) for o in seen_owners):
            seen_owners.append(_t_owner_of(a))
    for o in seen_owners:
        decl = _t_structure_declarations(o)
        text = f"{o!r}" + (f" declaring {sorted(decl)}" if decl is not None else "")
        # the proof's OWN structure record is always produced; only an
        # exact duplicate (same text, same owner) of an inherited one is
        # dropped (proof-trust-2 #5: an inherited record of the same
        # owner with other declarations no longer suppresses it)
        if any(a.kind == "structure" and a.name == text and _t_owner_of(a) is o for a in req):
            continue
        req.append(Assumption("structure", text, o))
    # WHERE the chain's equality may be used is part of what it proves
    # (J-002): every result / record built from a chain carries it
    req.extend(domain_requirements(steps, principal))
    return tuple(req), tuple(prov)


def domain_requirements(steps, owner=None) -> Tuple[Assumption, ...]:
    """THE domain record of a chain: an applied (restricted) equality —
    the meet of the chain's step validities is ``OnDomain`` — is stated
    as a ``"domain"`` requirement. One helper for every constructor that
    derives requirements from a chain (``ProofResult.from_chain``,
    ``ProofResult.from_theorem``, ``Theorem.with_structural_requires``,
    ``prove`` …, all through :func:`_classify`)."""
    validity = derive_validity(steps)
    if isinstance(validity, OnDomain):
        return (Assumption("domain", f"applied equality: {validity.describe()} only", owner,
                           key=("domain", validity.key)),)
    return ()


def _theorem_class():

    return Theorem


def _same_event(child: ProofStep, parent: ProofStep) -> bool:
    """``child`` is the local twin of the whole-expression wrapper
    ``parent`` (:func:`_whole_step`): identical rule and metadata."""
    return (
        child.rule == parent.rule
        and child.provenance_tag == parent.provenance_tag
        and _t_step_role(child) == _t_step_role(parent)
        and _t_key_of(child) == _t_key_of(parent)
        and _t_owner_of(child) is _t_owner_of(parent)
        and getattr(child, "cites", None) is getattr(parent, "cites", None)
    )


def _hashable(x):
    try:
        hash(x)
        return x
    except TypeError:
        return repr(x)


def _whole_step(before: Expr, after: Expr, local: ProofStep, *, at_site: bool = False) -> ProofStep:
    """A whole-expression step carrying the engine's local step (a
    subterm rewrite) as its child; the same rule, tag, owner, role and
    citation, so classification is unchanged."""
    if local.before == before and local.after == after:
        return local
    wrapper = ProofStep(
        before, after, rule=local.rule, justification=local.justification, children=[local],
        provenance_tag=local.provenance_tag, owner=_t_owner_of(local), role=_t_step_role(local),
        cites=getattr(local, "cites", None), key=_t_key_of(local),
        registry_facts=getattr(local, "registry_facts", ()),
        source=getattr(local, "source", None),
        validity=local.validity,
    )
    # minted only when the local step is AND the caller's own rewrite
    # produced ``after`` at the local step's site (``at_site``: the
    # engine's expand_once / the search's path rewrite): no
    # first-occurrence guess, no extra walk
    if at_site and is_minted(local):
        # the same gate's step at a larger site: the gate's licence
        # label travels with it (an unminted wrapper carries none)
        wrapper._licence = _t_step_label(local)
        _mint(wrapper)
    return wrapper


def _reversed_step(s: ProofStep) -> ProofStep:
    """The step read backwards, with ALL its semantic metadata (owner,
    role, citation, key, children) — reversing an equation must not
    drop what it depends on."""
    rev = ProofStep(
        s.after, s.before, rule=s.rule, justification=(s.justification + " (reversed)").strip(),
        children=list(s.children), provenance_tag=s.provenance_tag, owner=_t_owner_of(s), role=_t_step_role(s),
        cites=getattr(s, "cites", None), key=_t_key_of(s),
        registry_facts=getattr(s, "registry_facts", ()),
        source=getattr(s, "source", None),
        validity=s.validity,
    )
    if is_minted(s):
        rev._licence = _t_step_label(s)
        _mint(rev)
    return rev


# ------------------------------------------------------------------ #
# the result                                                         #
# ------------------------------------------------------------------ #


@dataclass(frozen=True)
class ProofResult:
    goal: Goal
    status: str
    requires: Tuple[Assumption, ...] = ()
    provenance: Tuple[Provenance, ...] = ()
    chain: Optional[ProofChain] = field(default=None, compare=False)
    residual: Optional[Expr] = None
    budget: Budget = field(default_factory=lambda: Budget(0))
    generality: str = "generic-function"
    owner: object = field(default=None, compare=False)
    reason: str = ""
    version: str = field(default_factory=package_version, compare=False)

    def __post_init__(self) -> None:
        if self.status not in STATUSES:
            raise ValueError(f"ProofResult.status must be one of {STATUSES}, got {self.status!r}")

        if self.generality not in GENERALITY_TAGS:
            raise ValueError(f"ProofResult.generality must be one of {GENERALITY_TAGS}, got {self.generality!r}")
        if self.status == "CLOSED" and self.residual is not None:
            raise ValueError("a CLOSED result has no residual")
        if self.status in ("RESIDUAL", "BUDGET") and self.residual is None:
            raise ValueError(f"a {self.status} result must record its residual")

    # ---- views ------------------------------------------------------- #

    @property
    def closed(self) -> bool:
        return self.status == "CLOSED"

    @property
    def declared(self) -> Tuple[Assumption, ...]:
        return tuple(a for a in self.requires if a.kind == "declared")

    @property
    def caller(self) -> Tuple[Assumption, ...]:
        """The assumptions the CALLER stated (explicit assumptions, the
        caller's own rule classes) — never a structure's declaration."""
        return tuple(a for a in self.requires if a.kind == "caller")

    @property
    def legacy(self) -> Tuple[Assumption, ...]:
        """The recorded-but-unverified assumptions (never dropped)."""
        return tuple(a for a in self.requires if a.legacy)

    @property
    def textual(self) -> Tuple[Assumption, ...]:
        """The record's ``from_axioms`` prose no step accounts for:
        visible, never dropped, NOT a verification input (prose is not
        a trust boundary; the chain's structural record is)."""
        return tuple(a for a in self.requires if a.kind == "textual")

    @property
    def theorems_cited(self) -> Tuple[Provenance, ...]:
        return tuple(p for p in self.provenance if p.kind == "theorem")

    def summary(self) -> str:
        """``CLOSED`` always reads "under" its assumptions; an instance
        proof says so; a residual is shown as a residual, not as a
        counterexample."""
        lines = [f"{self.status}: {self.goal}"]
        if self.status == "CLOSED":
            lines[0] += "  — under the assumptions below" if self.requires else "  — assumption-free"
        if self.status in ("RESIDUAL", "BUDGET"):
            lines.append(f"  residual (unreduced, NOT a disproof): {self.residual._repr_inner()}")
        if self.status == "INVALID" or (self.reason and self.status == "RESIDUAL"):
            lines.append(f"  reason: {self.reason}")
        if self.generality == "instance":
            lines.append("  generality: instance — this certificate is not a general theorem")
        else:
            lines.append(f"  generality: {self.generality}")
        for a in self.requires:
            lines.append(f"  requires {a}")
        for p in self.provenance:
            lines.append(f"  via {p}")
        lines.append(f"  budget: {self.budget}; jacopy {self.version}")
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.summary()

    # ---- constructors ------------------------------------------------ #

    @classmethod
    def invalid(cls, goal: Goal, reason: str, **kw) -> "ProofResult":
        return cls(goal=goal, status="INVALID", reason=reason, **kw)

    @classmethod
    def from_chain(
        cls,
        chain: ProofChain,
        goal: Goal,
        *,
        status: Optional[str] = None,
        max_steps: Optional[int] = None,
        generality: str = "generic-function",
        owner=None,
        extra: Sequence[Assumption] = (),
        reason: str = "",
        side_steps: Sequence[ProofStep] = (),
    ) -> "ProofResult":
        """Classify ``chain`` against ``goal``. The chain must start at
        ``goal.lhs``; its final expression decides ``CLOSED`` (equal to
        ``goal.rhs``) or ``RESIDUAL``; ``status="BUDGET"`` records an
        exhausted budget. ``side_steps`` are a SEPARATE computation
        (e.g. the right-hand side's normalization) whose assumptions and
        provenance count but which is not part of the transcript.
        Assumptions the chain does not record structurally are kept as
        ``legacy``, never ignored."""
        if not isinstance(chain, ProofChain):
            raise TypeError("from_chain expects a ProofChain")
        if not isinstance(goal, Goal):
            raise TypeError("from_chain expects a Goal")
        if status not in (None, "CLOSED", "RESIDUAL", "BUDGET"):
            raise ValueError(
                f"from_chain status must be None, 'CLOSED', 'RESIDUAL' or 'BUDGET', got {status!r} "
                "(an ill-typed goal is ProofResult.invalid)"
            )
        if len(chain) and chain.initial != goal.lhs:
            raise ValueError(
                f"the chain starts at {chain.initial._repr_inner()}, not at the goal's "
                f"left-hand side {goal.lhs._repr_inner()}"
            )
        # the transcript must be CONNECTED: every step rewrites what the
        # previous one left (a
        # whole-expression step, or a local step at its first site)

        replayed, why = replay(goal.lhs, chain.steps)
        if replayed is None:
            raise ValueError(f"the chain is not connected: {why}")
        if status == "CLOSED" and replayed != goal.rhs:
            # a CLOSED status is a claim the transcript must carry, not a
            # flag the caller sets
            raise ValueError(
                f"status='CLOSED' but the chain ends at {replayed._repr_inner()[:200]}, "
                f"not at the goal's right-hand side {goal.rhs._repr_inner()[:200]}"
            )
        final = replayed
        req, prov = _classify(tuple(chain.steps) + tuple(side_steps), principal=owner)
        # a hand-built step (not minted by a library producer) is the
        # author's word, not a licensed rewrite: a legacy assumption
        # never silent provenance

        hand: dict = {}
        for rule in unaccountable_steps(tuple(chain.steps) + tuple(side_steps)):
            hand[rule] = hand.get(rule, 0) + 1
        req = req + tuple(
            Assumption("legacy", f"hand-built step (not produced by a library producer): {rule}", instances=n)
            for rule, n in hand.items()
        )
        # a caller declaration already recorded by a step is one record (its key)
        have = {(_t_record_kind(a), _t_key_of(a)) for a in req if user_facts_of((a,))}
        req = req + tuple(a for a in extra
                          if not (user_facts_of((a,)) and (_t_record_kind(a), _t_key_of(a)) in have))
        if generality == "instance":
            req = req + (Assumption("scope", "instance proof — the certificate is not generalized"),)
        exhausted = status == "BUDGET"
        if status is None:
            status = "CLOSED" if final == goal.rhs else "RESIDUAL"
        residual = None if status == "CLOSED" else final
        return cls(
            goal=goal, status=status, requires=req, provenance=prov, chain=chain, residual=residual,
            budget=Budget(len(chain) + len(side_steps), max_steps, exhausted), generality=generality, owner=owner, reason=reason,
        )

    @classmethod
    def from_theorem(cls, theorem, *, registry=None, owners=None) -> "ProofResult":
        """Wrap a :class:`~jacopy.proof.theorems.Theorem` (the old
        ``(chain, theorem)`` return shape). The record's closure is
        taken as CLOSED; textual ``from_axioms`` entries no step
        accounts for, and a chain that does not literally run
        ``lhs → rhs``, are kept as ``legacy`` assumptions. ``registry`` /
        ``owners`` only inform the model oracle (default off)."""

        if not isinstance(theorem, Theorem):
            raise TypeError("from_theorem expects a Theorem")
        goal = Goal(theorem.lhs, theorem.rhs)
        chain = theorem.proof
        # the record's requirements, its chain verdict included: a chain
        # that does not replay into
        # ``lhs = rhs`` is an ``unreplayed`` record, an empty / purely
        # hand-built one a legacy record
        req, prov = _theorem_requirements(theorem)
        if owners is None:
            # the structures the record itself names (its owner and the
            # owners of its steps); none at all → unknown to the oracle

            found = ([_t_owner_of(theorem)] if _t_owner_of(theorem) is not None else []) + [
                o for o in chain_owners(chain) if o is not _t_owner_of(theorem)]
            owners = found or None
        on_closed(theorem.lhs, theorem.rhs, source="from_theorem", registry=registry, owners=owners, requires=req)
        return cls(
            goal=goal, status="CLOSED", requires=req, provenance=prov, chain=chain, residual=None,
            budget=Budget(len(chain)), generality=theorem.generality, owner=_t_owner_of(theorem),
        )


def _theorem_requirements(theorem):
    """``(requires, provenance)`` of a theorem record derived from its
    OWN chain (shared by :func:`structural_requires` and
    :meth:`ProofResult.from_theorem`)."""

    req, prov = _classify(theorem.proof.steps, principal=_t_owner_of(theorem))
    known = {a.name for a in req} | {p.name for p in prov}
    out = list(req)
    for text in theorem.from_axioms:
        if text not in known and not any(text in k for k in known):
            out.append(Assumption("textual", f"from_axioms: {text}", _t_owner_of(theorem)))
    if theorem.generality == "instance" and not any(a.kind == "scope" for a in out):
        out.append(Assumption("scope", "instance proof — the certificate is not generalized"))
    verdict = chain_verdict(theorem.lhs, theorem.rhs, theorem.proof)
    if verdict.hard:
        out.append(Assumption("legacy", f"theorem {theorem.name}: not a proof of its claim — {verdict.hard}", _t_owner_of(theorem)))
    elif not verdict.replayed:
        out.append(Assumption(
            "unreplayed",
            f"theorem {theorem.name}: chain does not replay into its claim — " + "; ".join(verdict.soft),
            _t_owner_of(theorem), key=("unreplayed", theorem.name),
        ))
    return tuple(out), prov


def structural_requires(theorem) -> Tuple[Assumption, ...]:
    """The requirement records of a theorem derived from its OWN chain:
    declared axiom instances, the structures behind
    them, the transitive requirements of cited theorems, the registry
    answers the steps relied on (``registry``), a scope entry for an
    instance proof, a legacy entry for every ``from_axioms`` text no step
    accounts for — and the chain
    verdict (:func:`jacopy.proof.replay.chain_verdict`):
    ``legacy`` for an empty / purely hand-built chain, ``unreplayed``
    for a chain that does not replay into ``lhs = rhs``."""
    return _theorem_requirements(theorem)[0]


# ------------------------------------------------------------------ #
# the driver                                                         #
# ------------------------------------------------------------------ #


def _walk(e: Expr):
    """Every node of ``e`` (children and slots: :func:`jacopy.core.fields.edges`),
    parents before children."""
    from jacopy.core.fields import edges

    stack, seen = [e], set()
    while stack:
        n = stack.pop()
        if not isinstance(n, Expr) or n in seen:
            continue
        seen.add(n)
        yield n
        try:
            stack.extend(reversed(edges(n)))
        except Exception:  # noqa: BLE001 - a failing slot accessor holds nothing we can see
            pass


def _deepest(e: Expr, registry, want) -> Optional[Expr]:
    """The deepest node of ``e`` whose kind ``want`` accepts (the place to
    point at in a message), or ``None``."""
    from jacopy.central.objects.kind import kind_cache

    found = None
    with kind_cache(registry):
        for n in _walk(e):
            if want(n):
                found = n
    return found


def check_goal(lhs: Expr, rhs: Expr, registry=None) -> Optional[str]:
    """The reason a goal is ILL-TYPED, or ``None``. THE goal typing (K-SAG
    F25, root 1) judges EVERY node of both sides
    (:func:`~jacopy.central.objects.kind.kind_of` types a composite node from
    its operands and carries a known type error up as ``mismatch``): a
    1-form in a vector slot, a TM vector in an E-section slot, too many
    arguments, a sum of different known types anywhere make the goal
    ill-typed; then the two sides must have compatible kinds (zero fits
    every kind). An UNKNOWN type is not an error here — it is judged by
    :func:`untyped_goal` (the goal cannot close)."""
    from jacopy.central.objects.kind import kind_cache

    with kind_cache(registry):
        a, b = kind_of(lhs, registry), kind_of(rhs, registry)
        for side, e, k in (("left", lhs, a), ("right", rhs, b)):
            if k.kind == "mismatch":
                bad = _deepest(e, registry, lambda n: kind_of(n, registry).kind == "mismatch")
                where = f" at {bad._repr_inner()}" if bad is not None and bad is not e else ""
                if isinstance(bad, Sum):
                    return f"the {side}-hand side is a sum of different known types{where}"
                return f"the {side}-hand side is ill-typed{where} (an operand of a known wrong kind, degree, bundle or arity)"
    if a.kind == "zero" or b.kind == "zero" or not (a.known and b.known):
        return None
    from jacopy.central.objects.kind import Kind

    # a 1-vector IS a vector (the multivector grading's degree-1 part)
    a, b = (Kind("vector", bundle=k.bundle) if k.kind == "multivector" and k.concrete_degree == 1 else k for k in (a, b))
    if a.kind != b.kind:
        return f"the sides have different kinds: {a.kind} vs {b.kind}"
    ca, cb = a.concrete_degree, b.concrete_degree
    if ca is not None and cb is not None and ca != cb and not (a.zero or b.zero):
        return f"the sides have different degrees: {ca} vs {cb}"
    if a.signature is not None and b.signature is not None and a.signature != b.signature:
        return f"the sides have different tensor signatures: {a.signature} vs {b.signature}"
    if a.bundle is not None and b.bundle is not None and not _same_bundle_id(a.bundle, b.bundle):
        return f"the sides live in different bundles: {a.bundle!r} vs {b.bundle!r}"
    return None


def _declares_its_type(n: Expr) -> bool:
    """A caller's class (outside the library) that STATES a type-giving
    protocol attribute of its own — ``is_constant``, ``degree``,
    ``wedge_degree`` — has a type at the goal gate:
    its declaration, read only through
    :func:`jacopy.core.trust.declared_attr`, which records it as the
    caller's ``user declaration`` (K-SAG F25 merge, lead decision (c):
    lane U's rule holds at the gate too). A library class states nothing
    here; a plain ``Symbol`` states nothing, and a degree read from an
    evaluation's arity is no declaration — it stays untyped (lane Y D1)."""
    from jacopy.core.trust import declared_attr, is_library_class

    if is_library_class(type(n)):
        return False
    return any((
        declared_attr(n, "is_constant", False, statement="is constant") is True,
        declared_attr(n, "degree", statement="has this degree") is not None,
        declared_attr(n, "wedge_degree", statement="has this form degree") is not None,
    ))


def _untyped_leaf(n: Expr, registry) -> bool:
    """A value that has NO type of its own: an undeclared symbol (no
    registry declaration, no structural kind) or an undefined value
    (:func:`~jacopy.proof.kernel.extensionality.is_defined`: ``0^(−1)``)."""
    from jacopy.core.expr import Power, Symbol
    from jacopy.proof.kernel.extensionality import is_defined

    if type(n) is Power:
        return not is_defined(n, registry)
    if not (isinstance(n, Symbol) and kind_of(n, registry).kind == "unknown"):
        return False
    if _declares_its_type(n):
        return False
    # a symbol the caller DECLARED something about (a slot symmetry —
    # Antisymmetric, SlotSymmetries — that makes it a multilinear map) is
    # an opaque value of the caller's, recorded as a requirement where it
    # is used; only a symbol nothing is said about has no type at all
    return registry is None or not tuple(registry.all_for(n))


def untyped_goal(lhs: Expr, rhs: Expr, registry=None) -> Optional[str]:
    """Why the goal CANNOT be typed (and so cannot close), or ``None``: a
    node whose library class types its value from its operands
    (:func:`~jacopy.central.objects.kind.has_typing_contract`) is of
    UNKNOWN kind BECAUSE an operand holds a value with no type of its own
    — an undeclared symbol, an undefined value (``ρ(T)``, ``[0^(−1), u]_E``,
    ``⟨T, X⟩``) — or holds an undefined value anywhere
    (:func:`~jacopy.proof.kernel.extensionality.is_defined`). Unknown is
    never "fits" (K-SAG F25, default reject).

    A contract node that is unknown only because an operand is OPAQUE to
    the typing table — a value of another bracket calculus (``L̃_α X``,
    ``d̃ f``), an abstract derivation's application, a composition —
    while every leaf under it is typed, is not refused here: nothing in it
    lacks a type, the table just does not compute that operator's value
    (decision D5 of the lane's ledger; a KNOWN wrong kind there is still a
    mismatch, :func:`check_goal`)."""
    from jacopy.central.objects.kind import has_typing_contract, kind_cache

    def untyped_under(node) -> bool:
        return any(_untyped_leaf(x, registry) for x in _walk(node) if x is not node)

    from jacopy.proof.kernel.extensionality import is_defined

    for side, e in (("left", lhs), ("right", rhs)):
        if not is_defined(e, registry):
            # an UNDEFINED value anywhere (0^(−1), (0·g)^(−1), a slot holding
            # one): nothing about it can be shown — not even U = U
            return f"the {side}-hand side holds an undefined value (a non-natural power of a possible zero)"
    with kind_cache(registry):
        for side, e in (("left", lhs), ("right", rhs)):
            bad = _deepest(e, registry, lambda n: has_typing_contract(n, registry)
                           and kind_of(n, registry).kind == "unknown" and untyped_under(n))
            if bad is not None:
                return (f"the {side}-hand side cannot be typed at {bad._repr_inner()}: an operand has no shown "
                        "type for its slot (declare it — e.g. functions(..., registry=…), forms(..., degree=…), "
                        "the bundle of a section)")
    return None


def goal_gate(lhs: Expr, rhs: Expr, registry=None):
    """THE prove gate (every public prove entry point asks it once):
    ``("INVALID", reason)`` for an ill-typed goal (:func:`check_goal`),
    ``("RESIDUAL", reason)`` for a goal that cannot be typed
    (:func:`untyped_goal`), ``None`` when the goal may run."""
    reason = check_goal(lhs, rhs, registry)
    if reason is not None:
        return ("INVALID", reason)
    reason = untyped_goal(lhs, rhs, registry)
    if reason is not None:
        return ("RESIDUAL", reason)
    return None


def prove(
    engine,
    lhs: Expr,
    rhs: Expr = Integer(0),
    *,
    registry=None,
    max_steps: int = 1024,
    generality: str = "generic-function",
    owner=None,
    simplify_normal_forms: bool = True,
    oracle: Optional[str] = None,
) -> "ProofResult":
    """Normalize both sides with ``engine`` through THE pipeline every
    prove entry point shares (expansion and the product rule to their
    fixpoint, then the algebraic simplifier unless
    ``simplify_normal_forms=False``; :func:`jacopy.proof.normalize.normalize`,
    the strategies' shape) and compare — two normal forms whose difference
    cancels under the canonical form close too. Returns a :class:`ProofResult`:
    ``INVALID`` without running when the goal is ill-typed, ``BUDGET``
    when ``max_steps`` runs out, ``CLOSED`` when the normal forms
    agree, else ``RESIDUAL`` with the surviving difference. The chain
    runs ``lhs → normal form ← rhs`` (the right side's steps reversed).
    ``oracle`` overrides ``JACOPY_ORACLE`` for this call (model-oracle
    falsifier on CLOSED results; default off, :mod:`jacopy.oracle`)."""
    goal = Goal(lhs, rhs)
    # a decision scope (the reads still reach an enclosing log, as before)
    with track_reads() as gate_log:
        gate = goal_gate(lhs, rhs, registry)
    # a caller class's own declaration the gate typed by (K-SAG F25 merge,
    # lead decision (c)): a step of the transcript (THE gate step), so the
    # result AND every record built from the chain carry it
    gate_step = gate_declarations_step(lhs, gate_log)
    if gate is not None:
        status, reason = gate
        if status == "INVALID":
            return ProofResult.invalid(goal, reason, generality=generality, owner=owner)
        # an untyped goal does not run: it cannot close (K-SAG F25, D1)
        residual = lhs if rhs == Integer(0) else Sum(lhs, Neg(rhs))
        return ProofResult(goal=goal, status="RESIDUAL", residual=residual, reason=reason, chain=ProofChain([]),
                           budget=Budget(0, max_steps), generality=generality, owner=owner)
    # the citing registry context: a cited
    # theorem's registry requirements are checked against ``registry``

    with registry_context(registry):
        return _prove(engine, goal, lhs, rhs, registry, max_steps, generality, owner, simplify_normal_forms, oracle,
                      gate_step=gate_step)


def _is_user_fact(f) -> bool:
    from jacopy.core.trust import UserDeclaration  # noqa: WPS433

    return type(f) is UserDeclaration


def gate_declarations_step(start: Expr, gate_log) -> Optional[ProofStep]:
    """THE gate step (K-SAG F25-R, MERGE25 §8.1): the caller-class
    declarations the prove gate (:func:`goal_gate`) typed the goal by — read
    in ``gate_log`` (a :func:`~jacopy.core.registry.track_reads` log) — as
    a library step ``start → start`` that changes nothing and carries them
    as its registry facts. Every prove entry (:func:`prove` and the
    strategies' :func:`~jacopy.proof.strategies.gated_prove`) puts it first
    in its transcript, so the ONE place requirements are derived from a
    chain (:func:`_classify`: :meth:`ProofResult.from_chain`,
    :meth:`~jacopy.proof.theorems.Theorem.with_structural_requires`) records
    them. The gate itself states no fact; it passes on the declaration it
    read. ``None`` when the gate read none."""
    facts = tuple(f for f in facts_from_log(gate_log) if _is_user_fact(f))
    if not facts:
        return None
    return _mint(ProofStep(
        start, start, rule="prove gate: the goal is typed by the caller's declarations",
        justification="the caller-class declarations the typing gate read (recorded, not used to rewrite)",
        key=("pass", "gate"), registry_facts=facts,
    ))


def _tracked_simplify(expr: Expr, registry):
    """``simplify(expr, registry)`` and the registry facts it consulted."""

    with track_reads() as log:
        out = simplify(expr, registry)
    return out, facts_from_log(log)


def _prove(engine, goal, lhs, rhs, registry, max_steps, generality, owner, simplify_normal_forms, oracle,
           gate_step=None):
    extra = ()


    # ONE normalization pipeline for every prove entry point (gate 3 K-3):
    # the strategies' shape — expansion and the product rule to their
    # fixpoint, then the simplifier, repeated — recorded as a
    # WHOLE-expression transcript (each engine step wraps its local step,
    # minted only for the library engine: one gate with the search). Any
    # budget overrun of a side is the result's BUDGET status.
    from jacopy.proof.normalize import normalize

    passes = ("product_rule", "simplify") if simplify_normal_forms else ("product_rule",)

    def run(expr: Expr, cap: int):
        nf = normalize(engine, expr, registry, rounds=8, inner_rounds=64, max_steps=cap,
                       passes=passes, record=True, whole_steps=True)
        exhausted = not nf.converged or nf.steps > cap
        return nf.expr, list(nf.chain), exhausted, nf.steps

    left, lsteps, lexh, lused = run(lhs, max_steps)
    if gate_step is not None:
        lsteps = [gate_step] + lsteps  # the transcript starts with THE gate step
    if lexh:
        chain = ProofChain(lsteps)
        return ProofResult.from_chain(chain, goal, status="BUDGET", max_steps=max_steps, generality=generality, owner=owner, extra=extra)
    remaining = max(max_steps - lused, 1)
    right, rsteps, rexh, _ = run(rhs, remaining)
    if rexh:
        # the right-hand side ran out of budget: the goal is unchanged, the
        # left computation is the transcript, the right one a side
        # computation whose assumptions still count
        chain = ProofChain(lsteps)
        return ProofResult.from_chain(
            chain, goal, status="BUDGET", max_steps=max_steps, generality=generality, owner=owner, extra=extra,
            side_steps=rsteps, reason=f"the right-hand side's normalization exhausted the budget at {right._repr_inner()}",
        )
    if left == right:
        chain = ProofChain(lsteps + [_reversed_step(s) for s in reversed(rsteps)])
        result = ProofResult.from_chain(chain, goal, status="CLOSED", max_steps=max_steps, generality=generality, owner=owner, extra=extra)
        on_closed(lhs, rhs, registry=registry, source="prove", engine=engine, requires=result.requires, mode=oracle)
        return result

    diff = Sum(left, Neg(right)) if right != Integer(0) else left
    facts = ()
    if simplify_normal_forms:
        diff, facts = _tracked_simplify(diff, registry)
    if diff == Integer(0):
        # the two normal forms differ in shape only: their difference
        # cancels under the canonical form (the strategies' closing
        # criterion, lhs − rhs → 0) — a library pass step joins them
        bridge = _mint(ProofStep(left, right, rule="simplify", justification="lhs − rhs cancels under canonical form",
                                 key=("pass", "simplify"), registry_facts=facts))
        chain = ProofChain(lsteps + [bridge] + [_reversed_step(s) for s in reversed(rsteps)])
        result = ProofResult.from_chain(chain, goal, status="CLOSED", max_steps=max_steps, generality=generality, owner=owner, extra=extra)
        on_closed(lhs, rhs, registry=registry, source="prove", engine=engine, requires=result.requires, mode=oracle)
        return result
    steps = list(lsteps)
    if diff != left:
        # the right-hand side's normalization is attached to the residual
        # step so its assumptions and citations count
        steps.append(_mint(ProofStep(left, diff, rule="residual: lhs − rhs", justification="normal forms differ; the difference is the residual",
                               key=("pass", "residual"),
                               children=list(rsteps), registry_facts=facts)))
        rside = ()
    else:
        rside = tuple(rsteps)
    chain = ProofChain(steps)
    return ProofResult.from_chain(chain, goal, status="RESIDUAL", max_steps=max_steps, generality=generality, owner=owner, extra=extra, side_steps=rside)


__all__ = [
    "ASSUMPTION_KINDS",
    "Assumption",
    "Budget",
    "Goal",
    "PROVENANCE_KINDS",
    "ProofResult",
    "Provenance",
    "STATUSES",
    "check_goal",
    "goal_gate",
    "package_version",
    "prove",
    "structural_requires",
    "untyped_goal",
]
