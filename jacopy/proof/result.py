"""
The result / assumption / provenance model.

A proof attempt answers three different questions, and this module
keeps the answers apart:

* WHAT was attempted — :class:`Goal` (``lhs = rhs``) and the
  :class:`ProofResult.status`: ``CLOSED`` (the two sides met and the
  proof kernel re-checked it: the goal passed the typing gate and the
  chain replays into the goal with machine-produced steps only),
  ``UNVERIFIED`` (a chain claims the goal but cannot be replayed: a
  narrative or hand-built step, a cited record that is itself
  unverified — NOT a proof),
  ``RESIDUAL`` (the engine reached a fix-point with a surviving
  difference — NOT a disproof, see below), ``BUDGET`` (the step budget
  ran out before a fix-point) or ``INVALID`` (the goal is ill-typed:
  a 1-form equated to a 2-form, a vector to a function …; nothing was
  run) or ``ERROR`` (the library's own code raised while the proof ran:
  no verdict at all — the result names the exception, :class:`RaisedError`).
  There is no ``DISPROVED``: an unreduced residual is never a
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
  what may cite them). ``accepted`` — a theorem the library states as a
  rewrite rule and accepts without deriving it
  (:attr:`~jacopy.proof.expansion.Definition.accepted_theorem`), listed
  where its rule fired and carried through a citation: the result relies
  on it, this chain does not prove it. Not an assumption of the caller
  and NOT a verification input (no citation check, gate or kernel reads
  it; it never changes a verdict).
* HOW it was derived — ``provenance``: cited theorems, definitional
  unfoldings, canonicalizations, plain engine steps, computations.
  These are not assumptions: a definition assumes nothing.

``CLOSED`` is always shown "under" its assumptions (:meth:`summary`).
A ``CLOSED`` or ``UNVERIFIED`` result is built in ONE place, the proof
kernel :func:`certify` (K-SAG F25 round 2, "one prove, one kernel"):
every entry — :func:`prove` with any ``method``, :meth:`ProofResult.from_chain`,
:meth:`ProofResult.from_theorem`, the package provers — hands it a goal
and a chain; constructing either status directly raises.
The result carries the build version from the package metadata (no
``.git`` needed) and the step :class:`Budget`.

:func:`prove` is THE public proof entry: ``prove(lhs, rhs, *, engine=…,
method="expand" | "search" | Strategy(...), prefer=…, oracle=…,
registry=…)`` always returns a :class:`ProofResult` (its transcript is
``result.chain``); a strategy or the search only PROPOSES a chain, the
kernel decides.
"""

from __future__ import annotations
from jacopy.core.trust import record_kind as _t_record_kind
from jacopy.core.trust import key_of as _t_key_of
from jacopy.core.trust import owner_of as _t_owner_of, step_label as _t_step_label, step_role as _t_step_role, structure_declarations as _t_structure_declarations
from jacopy.core.trust import same_bundle as _same_bundle_id  # trust identity (structures)
from jacopy.core.trust import same_structure as _same_structure
from jacopy.core.trust import identity_key as _identity_key, same_value as _same  # trust identity (expressions)

import contextvars
from dataclasses import dataclass, field
from typing import Iterable, List, Optional, Sequence, Tuple

from jacopy.algorithms.simplify import simplify
from jacopy.central.objects.kind import kind_of
from jacopy.core.expr import Expr, Integer, Neg, Sum
from jacopy.core.registry import PropertyRegistry, track_reads
from jacopy.errors import JacoPyError
from jacopy.proof import empty_memo as _empty_memo
from jacopy.proof.empty_memo import kernel_entry
from jacopy.proof.expansion import caller_interrupt, callers_rewrite, is_library_engine
from jacopy.proof.ownership import chain_owners, owner_name
from jacopy.proof.registry_facts import facts_from_log, facts_of, registry_context, requirement_records, step_facts
from jacopy.proof.registry_facts import index_records, is_structure_declaration, stated_requirements, user_facts_of
from jacopy.proof.registry_facts import pass_facts, schema_records
from jacopy.proof.replay import SealedChain, chain_shape, chain_verdict, replay, sealed, unaccountable_steps
from jacopy.proof.theorems import GENERALITY_TAGS, Theorem
from jacopy.proof.validity import OnDomain, derive_validity
from jacopy.oracle.hook import on_closed
from jacopy.proof.chain import ProofChain
from jacopy.proof.step import ProofStep, _mint, is_minted

#: ``ERROR`` (K-SAG F26 core round, mk-A2; the owner's decision of 2026-12-08): the library's own code raised
#: while the proof ran — a library bug or a refusal the library did not turn into a verdict, the model oracle's
#: strict refutation of a closure. Not a verdict on the goal: never cited, never "closes if", never counted
#: as a residual or a budget. A caller's code that raised stays a RESIDUAL (:func:`caller_code_failure`).
STATUSES = ("CLOSED", "UNVERIFIED", "RESIDUAL", "BUDGET", "INVALID", "ERROR")
#: requirement kinds that make a chain that reaches its goal UNVERIFIED,
#: not CLOSED: a record the chain does not account for (a hand-built
#: step, an unlicensed assumption, an unverified citation) and a cited
#: record whose own chain does not replay (``allow_legacy``)
UNVERIFYING_KINDS = ("legacy", "unreplayed")
#: the proof kernel's seal: set only inside :func:`certify` while it
#: builds its verdict (a CLOSED / UNVERIFIED result is never built
#: anywhere else)
_SEAL = contextvars.ContextVar("jacopy_proof_kernel_seal", default=None)
#: "the registry of the current proof context" (a keyword default)
FROM_CONTEXT = object()
ASSUMPTION_KINDS = ("declared", "hypothesis", "caller", "structure", "scope", "legacy", "textual", "registry", "unreplayed", "domain",
                    "index", "accepted")
PROVENANCE_KINDS = ("theorem", "definition", "canonicalization", "engine-step", "computation")

_CANONICAL_RULES = ("simplify", "canonicalize", "normalize", "collect", "sort", "flatten", "distribute")


def package_version() -> str:
    """The installed package version from the build metadata (the
    ``jacopy.__version__`` fallback when not installed)."""
    try:
        from importlib.metadata import version

        return version("jacopy")
    except Exception as exc:  # noqa: BLE001 - not installed as a distribution
        if caller_interrupt(exc):
            raise  # the caller's interrupt is never swallowed here (K-SAG F26 core fix 1, ck-alarm-114)
        import jacopy

        return getattr(jacopy, "__version__", "unknown")


def goal_side(side, name: str = "side") -> Expr:
    """A side of a :class:`Goal` as an :class:`~jacopy.core.expr.Expr`: an ``Expr`` as it is; a Python ``int`` as
    :class:`~jacopy.core.expr.Integer`; a ``fractions.Fraction`` as :class:`~jacopy.core.expr.Rational`. A
    ``bool`` (not a number here), a ``float`` (not exact) and anything else raise ``TypeError``."""
    import fractions

    from jacopy.core.expr import Rational  # noqa: WPS433

    if isinstance(side, Expr):
        return side
    if isinstance(side, bool):
        raise TypeError(f"Goal sides must be Exprs or exact numbers: the {name} is a bool ({side!r}), which is no "
                        "number here; write jacopy.One / jacopy.Zero or an int")
    if isinstance(side, int):
        return Integer(int(side))
    if isinstance(side, fractions.Fraction):
        return Rational(side.numerator, side.denominator)
    if isinstance(side, float):
        raise TypeError(f"Goal sides must be Exprs or exact numbers: the {name} is a float ({side!r}), which is not "
                        "exact; write an int, a fractions.Fraction or jacopy.Rational(p, q)")
    raise TypeError(f"Goal sides must be Exprs or exact numbers (int, fractions.Fraction): the {name} is a "
                    f"{type(side).__name__}")


@dataclass(frozen=True)
class Goal:
    """``lhs = rhs``. A side is an :class:`~jacopy.core.expr.Expr`, or an exact Python number — an ``int`` or a
    ``fractions.Fraction`` — which is read as the library's number (``Integer`` / ``Rational``; K-SAG F26 core
    round, mk-40: ``prove(f - f, 0)``). A ``bool``, a ``float`` and a ``str`` are refused with a ``TypeError``
    naming the side and what to write instead."""

    lhs: Expr
    rhs: Expr

    def __post_init__(self) -> None:
        object.__setattr__(self, "lhs", goal_side(self.lhs, "lhs"))
        object.__setattr__(self, "rhs", goal_side(self.rhs, "rhs"))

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
    """The step record of a result: ``steps`` used of ``max_steps`` allowed, and whether the budget ran out.

    THE meaning of a step (K-SAG F26 core round, mk-A3): for :func:`prove`'s own pipeline (``method="expand"``)
    a step is one RULE APPLICATION of the expansion engine — both sides and their difference together, as the
    documentation of ``max_steps`` says; the normalization passes (the simplifier, the polynomial judge), the gate
    step and the right-hand side's steps read backwards in the transcript are not rule applications, so the
    transcript can be longer than ``steps``. ``prove`` never lets ``steps`` exceed ``max_steps``: a proof that
    needs more is ``BUDGET``. For a chain another producer proposes (a strategy, a package prover, a theorem
    record) ``steps`` is the number of its steps; ``prove`` with a strategy records no ``max_steps`` on a verdict
    the kernel reached (the bound it hands the strategy is the strategy's own: ``ExpandAndSimplify`` reads it per
    expansion pass), so no record compares a count with a bound of another meaning."""

    steps: int
    max_steps: Optional[int] = None
    exhausted: bool = False

    def __str__(self) -> str:
        cap = f"/{self.max_steps}" if self.max_steps is not None else ""
        return f"{self.steps}{cap} steps" + (" (exhausted)" if self.exhausted else "")


@dataclass(frozen=True)
class RaisedError:
    """What an ``ERROR`` result carries: the exception the library's own code raised while the proof ran — its
    type (``type_name``: the class name; ``module``: where the class is defined) and its message (the first line,
    at most 300 characters)."""

    type_name: str
    message: str = ""
    module: str = ""

    @classmethod
    def of(cls, exc: BaseException) -> "RaisedError":
        text = str(exc).splitlines()[0][:300] if str(exc) else ""
        return cls(type(exc).__name__, text, type(exc).__module__ or "")

    def __str__(self) -> str:
        return f"{self.type_name}: {self.message}" if self.message else self.type_name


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
            if kind == "index":
                # NOT inherited: the label requirements of the cited record are asked again at the citation's
                # site (the firing gate, of the record's claim: jacopy.core.index.usable) — met by a binder
                # there, or recorded on the citing step and carried to the citing claim by the replay
                continue
            if kind in ASSUMPTION_KINDS:
                bump(assumptions, kind, a.name, _t_owner_of(a), a.example, _t_key_of(a))
            else:
                bump(assumptions, "legacy", f"unrecognized requirement kind {kind!r} of theorem "
                     f"{getattr(cited, 'name', '?')}: {getattr(a, 'name', a)!r}", _t_owner_of(a))

    from jacopy.proof.expansion import accepted_theorem_note  # noqa: WPS433

    def visit(seq):
        for s in seq:
            tag, role = s.provenance_tag, _t_step_role(s)
            owner = _t_owner_of(s)
            accepted = accepted_theorem_note(s)
            if accepted is not None:
                # a theorem the library accepts without deriving it (K-SAG F26 labelling round): recorded where
                # its rule fired, never a verification input (no citation check, gate or kernel reads the kind)
                bump(assumptions, "accepted", accepted, None, s.before, ("accepted", _t_key_of(s)[0]))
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
    # a structure's declaration a decision used (jacopy.core.trust.rely_on): the
    # SAME record its own declared rule makes when it fires — one record on
    # every path (simplify <= prove, records included); with no such rule, the
    # structure record alone
    facts = tuple(step_facts(steps))
    declared_structures: list = []
    for f in facts:
        if not is_structure_declaration(f):
            continue
        if f.key is not None:
            bump(assumptions, "declared", f.name, f.structure, None, f.key)
        elif not any(_same_structure(f.structure, o) for o in declared_structures):
            declared_structures.append(f.structure)
    req = [Assumption(k, n, o, c, ex, rk) for (k, n, o, c, ex, rk) in assumptions.values()]
    req.extend(requirement_records(facts + cited_registry))
    prov = [Provenance(k, n, o, c) for (k, n, o, c, _, _) in provenance.values()]
    # the structures behind the declared axioms are assumptions too
    seen_owners: list = []
    for a in req:
        if a.kind == "declared" and _t_owner_of(a) is not None and not any(_same_structure(_t_owner_of(a), o) for o in seen_owners):
            seen_owners.append(_t_owner_of(a))
    for o in declared_structures:
        if not any(_same_structure(o, x) for x in seen_owners):
            seen_owners.append(o)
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


def _facts_under(local: ProofStep, scope, before: Expr, after: Expr) -> tuple:
    """The facts of the local step ``local`` as the step ``before → after``
    of the WHOLE expression states them, ``scope`` being the binders between
    the root and the local step's site: every registry fact as it is, and
    the index record of the whole step — THE derivation
    (:func:`jacopy.core.index.restated`): of the local step's label
    requirements (:class:`~jacopy.core.index.IndexRequirement`) those the
    binders do not meet (a requirement about a variable a binder of the
    scope binds, with that binder's range inside the requirement's, is
    discharged; one about a name free in the whole expression is carried
    on), and a schema record for every free index name of the whole step
    the local step does not mention (it stands in the context the rewrite
    leaves as it is). ``scope`` ``None`` (a caller that does not know the
    site): the facts as they are."""
    from jacopy.core.binding import free_vars
    from jacopy.core.index import IndexRequirement, requirements_among, restated

    facts = tuple(getattr(local, "registry_facts", ()) or ())
    if scope is None:
        return facts
    record = restated(requirements_among(facts), scope, free_vars(local.before) | free_vars(local.after),
                      free_vars(before) | free_vars(after))
    if record is None:  # not reached for a step the gate just admitted at this site: nothing is dropped
        return facts
    return tuple(dict.fromkeys(tuple(f for f in facts if type(f) is not IndexRequirement) + record))


def _whole_step(before: Expr, after: Expr, local: ProofStep, *, at_site: bool = False, scope=None) -> ProofStep:
    """A whole-expression step carrying the engine's local step (a
    subterm rewrite) as its child; the same rule, tag, owner, role and
    citation, so classification is unchanged. ``scope``: the binders of the
    whole expression enclosing the local step's site
    (:meth:`~jacopy.proof.expansion.ExpansionEngine.expand_site`) — the
    whole step carries the label requirements they do not meet
    (:func:`_facts_under`)."""
    if _same(local.before, before) and _same(local.after, after):
        return local
    wrapper = ProofStep(
        before, after, rule=local.rule, justification=local.justification, children=[local],
        provenance_tag=local.provenance_tag, owner=_t_owner_of(local), role=_t_step_role(local),
        cites=getattr(local, "cites", None), key=_t_key_of(local),
        registry_facts=_facts_under(local, scope, before, after),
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
    #: the citable record a prover built from this verdict (its chain is
    #: ``chain``; a package ``prove_*`` that registers its result in a
    #: TheoremBook returns it here) — metadata, not part of the verdict
    theorem: object = field(default=None, compare=False)
    #: the auxiliary records the proof established and cited on the way
    #: (a repair loop's bracket identities) — metadata
    lemmas: Tuple[object, ...] = field(default=(), compare=False)
    #: a RESIDUAL whose chain reaches the goal under conditions no judge discharged: the ``b ≠ 0`` / ``b > 0``
    #: records of a COMPOUND base's inverse (:func:`compound_base_conditions`; K-SAG F26-MEK item 5d) — the goal
    #: closes if they hold. Also in ``requires``; empty for every other verdict
    closes_if: Tuple[Assumption, ...] = ()
    #: an ``ERROR`` result: the exception the library's own code raised (its type and message; K-SAG F26 core
    #: round, mk-A2). ``None`` for every other status. A builder's ``ERROR`` built from an ``ERROR`` leg by
    #: :func:`jacopy.proof.legs.leg_failed` carries the leg's ``error``; a builder that builds its ``ERROR``
    #: result itself may leave it ``None`` and name the exception only in its reason
    error: Optional[RaisedError] = None

    def __post_init__(self) -> None:
        if self.chain is None:
            # every result has a transcript (empty when nothing ran)
            object.__setattr__(self, "chain", SealedChain([]))
        elif isinstance(self.chain, ProofChain) and not isinstance(self.chain, SealedChain):
            # the verdict was read from this transcript: it no longer changes (K-SAG F26 core round, mk-A1); the
            # chain the caller passed stays the caller's
            object.__setattr__(self, "chain", sealed(self.chain))
        if self.status not in STATUSES:
            raise ValueError(f"ProofResult.status must be one of {STATUSES}, got {self.status!r}")

        if self.generality not in GENERALITY_TAGS:
            raise ValueError(f"ProofResult.generality must be one of {GENERALITY_TAGS}, got {self.generality!r}")
        if self.status in ("CLOSED", "UNVERIFIED") and _SEAL.get() is not self.goal:
            raise ValueError(
                f"a {self.status} ProofResult is built only by the proof kernel "
                "(jacopy.proof.result.certify: the goal gate and the chain replay); "
                "use prove(...), ProofResult.from_chain or ProofResult.from_theorem"
            )
        if self.status in ("CLOSED", "UNVERIFIED") and self.residual is not None:
            raise ValueError(f"a {self.status} result has no residual")
        if self.status == "UNVERIFIED" and not self.reason:
            raise ValueError("an UNVERIFIED result states why its chain cannot be replayed (reason)")
        if self.status in ("RESIDUAL", "BUDGET") and self.residual is None:
            raise ValueError(f"a {self.status} result must record its residual")
        if self.status == "ERROR" and not self.reason:
            raise ValueError("an ERROR result states what the library raised (reason)")
        if self.error is not None and not isinstance(self.error, RaisedError):
            raise TypeError("ProofResult.error is a RaisedError")
        if self.error is not None and self.status != "ERROR":
            raise ValueError(f"only an ERROR result carries the exception the library raised; a {self.status} "
                             "result does not")
        if not isinstance(self.closes_if, tuple) or not all(isinstance(a, Assumption) for a in self.closes_if):
            raise TypeError("ProofResult.closes_if is a tuple of Assumption records")
        if self.closes_if and self.status != "RESIDUAL":
            raise ValueError("only a RESIDUAL result closes under conditions (closes_if); "
                             f"a {self.status} result carries its records in requires")

    # ---- views ------------------------------------------------------- #

    @property
    def closed(self) -> bool:
        return self.status == "CLOSED"

    def __bool__(self) -> bool:
        """A verdict has no truth value (F25G2 K2 K-2): ``bool(result)``
        raises :class:`TypeError`. Five statuses do not fold into one bit —
        an ``UNVERIFIED`` chain reaches the goal but is not a proof, an
        ``INVALID`` goal is not even a question — and ``if prove(…):``
        written for the former chain-or-raise API would otherwise be
        silently true for every verdict. Ask what is meant:
        ``result.closed``, ``result.status``, or ``result.require()``."""
        raise TypeError(
            "a ProofResult has no truth value: use result.closed (CLOSED only), "
            "result.status, or result.require() (the chain, else ProofFailure)"
        )

    def require(self) -> ProofChain:
        """The assertion form: the kernel-sealed transcript of a CLOSED
        result, else :class:`~jacopy.errors.ProofFailure` stating the status
        and reason (an UNVERIFIED chain is not a proof either); the
        exception carries ``residual``."""
        if self.status == "CLOSED":
            return self.chain
        from jacopy.errors import ProofFailure

        raise ProofFailure(f"{self.status}: {self.reason or 'the goal did not close'} ({self.goal})",
                           residual=self.residual)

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
        counterexample. Two ``index`` requirements that no label meets
        together are named: the statement then holds vacuously
        (:func:`jacopy.core.index.unmeetable`)."""
        lines = [f"{self.status}: {self.goal}"]
        if self.status == "CLOSED":
            # an accepted library theorem is not an assumption of the caller: named apart (K-SAG F26 labelling round)
            from jacopy.proof.expansion import ACCEPTED_NO_CALLER_TEXT, ACCEPTED_SUMMARY_TEXT  # noqa: WPS433

            accepted = {_t_key_of(a) for a in self.requires if _t_record_kind(a) == "accepted"}
            others = any(_t_record_kind(a) != "accepted" for a in self.requires)
            if not accepted:
                lines[0] += "  — under the assumptions below" if self.requires else "  — assumption-free"
            else:
                lines[0] += ("  — under the assumptions below; " if others else f"  — {ACCEPTED_NO_CALLER_TEXT}; ") + \
                    ACCEPTED_SUMMARY_TEXT.format(n=len(accepted))
        if self.status == "UNVERIFIED":
            lines[0] += "  — NOT a proof: the chain cannot be replayed"
            lines.append(f"  reason: {self.reason}")
        if self.status == "ERROR":
            lines[0] += "  — NO verdict: the library raised an error while the proof ran"
        if self.status in ("RESIDUAL", "BUDGET"):
            lines.append(f"  residual (unreduced, NOT a disproof): {self.residual._repr_inner()}")
        if self.status in ("INVALID", "ERROR") or (self.reason and self.status == "RESIDUAL"):
            lines.append(f"  reason: {self.reason}")
        if self.error is not None:
            where = f"{self.error.module}." if self.error.module and self.error.module != "builtins" else ""
            lines.append(f"  error: {where}{self.error}")
        for a in self.closes_if:
            # the conditions the reached chain rests on: the goal closes if they hold (K-SAG F26-MEK item 5d)
            lines.append(f"  closes if: {a}")
        if self.generality == "instance":
            lines.append("  generality: instance — this certificate is not a general theorem")
        else:
            lines.append(f"  generality: {self.generality}")
        for a in self.requires:
            lines.append(f"  requires {a}")
        from jacopy.core.index import unmeetable  # noqa: WPS433
        from jacopy.proof.registry_facts import index_requirements_of  # noqa: WPS433

        for first, second in unmeetable(index_requirements_of(self.requires)):
            lines.append(f"  note: no label meets both \"{first.describe()}\" and \"{second.describe()}\": "
                         "under these two requirements the statement holds vacuously")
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
        registry=FROM_CONTEXT,
        status: Optional[str] = None,
        max_steps: Optional[int] = None,
        generality: str = "generic-function",
        owner=None,
        extra: Sequence[Assumption] = (),
        reason: str = "",
        side_steps: Sequence[ProofStep] = (),
    ) -> "ProofResult":
        """Classify ``chain`` against ``goal`` through THE proof kernel
        (:func:`certify`). The chain must start at ``goal.lhs`` and be
        connected (every step rewrites what the previous one left); the
        kernel then decides: the goal gate (``INVALID`` / ``RESIDUAL``),
        ``CLOSED`` (the chain replays into ``goal.rhs`` with
        machine-produced steps only), ``UNVERIFIED`` (it reaches
        ``goal.rhs`` but a step or a cited record is not replayable) or
        ``RESIDUAL`` (it ends elsewhere). ``status="BUDGET"`` records an
        exhausted budget; ``status="CLOSED"`` is a claim the transcript
        must carry (else ``ValueError``), never a verdict the caller sets.
        ``registry`` is the goal's registry (default: the current proof
        context's). ``side_steps`` are a SEPARATE computation (e.g. the
        right-hand side's normalization) whose assumptions and
        provenance count but which is not part of the transcript."""
        if not isinstance(chain, ProofChain):
            raise TypeError("from_chain expects a ProofChain")
        if not isinstance(goal, Goal):
            raise TypeError("from_chain expects a Goal")
        if status not in (None, "CLOSED", "RESIDUAL", "BUDGET"):
            raise ValueError(
                f"from_chain status must be None, 'CLOSED', 'RESIDUAL' or 'BUDGET', got {status!r} "
                "(an ill-typed goal is ProofResult.invalid)"
            )
        steps = [s for s in chain.steps if not _is_gate_step(s)]
        if steps and not _same(steps[0].before, goal.lhs):
            raise ValueError(
                f"the chain starts at {steps[0].before._repr_inner()}, not at the goal's "
                f"left-hand side {goal.lhs._repr_inner()}"
            )
        replayed, why = replay(goal.lhs, chain.steps)
        if replayed is None:
            raise ValueError(f"the chain is not connected: {why}")
        if status == "CLOSED" and not _same(replayed, goal.rhs):
            # a CLOSED status is a claim the transcript must carry, not a
            # flag the caller sets
            raise ValueError(
                f"status='CLOSED' but the chain ends at {replayed._repr_inner()[:200]}, "
                f"not at the goal's right-hand side {goal.rhs._repr_inner()[:200]}"
            )
        result = certify(goal, chain, registry=registry, side_steps=side_steps, extra=extra, generality=generality,
                         owner=owner, max_steps=max_steps, exhausted=status == "BUDGET", reason=reason)
        if status == "RESIDUAL" and result.status in ("CLOSED", "UNVERIFIED"):
            # the caller may always claim LESS than the kernel would grant
            import dataclasses

            return dataclasses.replace(result, status="RESIDUAL", residual=replayed)
        return result

    @classmethod
    def from_theorem(cls, theorem, *, registry=FROM_CONTEXT, owners=None) -> "ProofResult":
        """The verdict on a :class:`~jacopy.proof.theorems.Theorem` record
        from THE proof kernel (:func:`certify`): ``CLOSED`` only when the
        record's claim passes the goal gate and its chain replays into it
        with machine-produced steps (cited records included); a narrative
        / hand-built / unreplayed record is ``UNVERIFIED``. Textual
        ``from_axioms`` entries no step accounts for are kept visible.
        ``registry`` is the claim's registry (default: the current proof
        context's); ``owners`` only inform the model oracle."""

        if not isinstance(theorem, Theorem):
            raise TypeError("from_theorem expects a Theorem")
        goal = Goal(theorem.lhs, theorem.rhs)
        chain = theorem.proof
        reg = _context_registry(registry)
        req, prov = _theorem_requirements(theorem, reg)
        if owners is None:
            # the structures the record itself names (its owner and the
            # owners of its steps); none at all → unknown to the oracle

            found = ([_t_owner_of(theorem)] if _t_owner_of(theorem) is not None else []) + [
                o for o in chain_owners(chain) if o is not _t_owner_of(theorem)]
            owners = found or None
        return certify(goal, chain, registry=reg, generality=theorem.generality, owner=_t_owner_of(theorem),
                       derived=(req, prov), oracle_kw={"source": "from_theorem", "owners": owners})


def _is_gate_step(s: ProofStep) -> bool:
    """THE gate step (:func:`gate_declarations_step`): an identity step
    that only carries the caller declarations the gate read."""
    return _same(s.before, s.after) and _t_key_of(s) == ("pass", "gate") and is_minted(s)


def _context_registry(registry):
    """``registry``, or the current proof context's registry for
    :data:`FROM_CONTEXT` (``None`` when no context is set)."""
    if registry is not FROM_CONTEXT:
        return registry
    from jacopy.proof.registry_facts import current_context

    ctx = current_context()
    return ctx[0] if ctx is not None else None


def _theorem_requirements(theorem, registry=FROM_CONTEXT):
    """``(requires, provenance)`` of a theorem record derived from its
    OWN chain (shared by :func:`structural_requires` and
    :meth:`ProofResult.from_theorem`). The record's claim goes through
    THE goal gate (:func:`goal_gate`, in ``registry`` — default the
    current proof context's): a claim the gate refuses is an
    ``unreplayed`` record (never citable as replayed), like a chain that
    does not replay into it."""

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
    # the label requirements of the claim: what the replay carries to it; for a chain that does not replay,
    # every requirement its top-level steps state of a free variable (asked again at every citation)
    out.extend(index_records(verdict.shape.requires if verdict.shape.ok
                             else stated_requirements(theorem.proof.steps)))
    reg = _context_registry(registry)
    if reg is None:
        # no registry given and no proof context: the claim is typed under
        # exactly the registry declarations the record itself depends on (its
        # ``registry`` requirements, checked again at every citation)
        reg = _registry_of_requirements(out)
    with track_reads() as gate_log:
        gate = goal_gate(theorem.lhs, theorem.rhs, reg, on=applied_generators(theorem.proof.steps))
    # the declarations the gate typed the claim by reach the record (K-SAG F25-R
    # §8.1, K4X-A K-2): THE gate step, classified by THE classifier — the same
    # records a chain that starts with the gate step gets (one helper, no copy)
    gate_step = gate_declarations_step(theorem.lhs, gate_log)
    if gate_step is not None:
        have = {(_t_record_kind(a), _t_key_of(a)) for a in out}
        out.extend(a for a in _classify((gate_step,), principal=_t_owner_of(theorem))[0]
                   if (_t_record_kind(a), _t_key_of(a)) not in have)
    if gate is not None:
        out.append(Assumption(
            "unreplayed",
            f"theorem {theorem.name}: the goal gate refuses its claim — {gate[0]}: {gate[1]}",
            _t_owner_of(theorem), key=("unreplayed", theorem.name, "gate"),
        ))
    return tuple(out), prov


def _registry_of_requirements(requires):
    """A registry declaring exactly the declared registry facts among
    ``requires`` (``None`` when there are none or one cannot be rebuilt:
    the gate then types without a registry — default reject). The facts
    are declared operands first (by the size of their subject, the record's
    own order among equals): a compound's ``Graded`` is judged against the
    degree its operands' declarations give it, so the rebuilt registry does
    not depend on the order the record lists them in (K-SAG F26-T T0.0 gate
    r1; lane E note)."""
    facts = [f for f in facts_of(requires) if f.declared and not f.raw]
    if not facts:
        return None
    from jacopy.core.fields import iter_identity_nodes
    from jacopy.core.registry import PropertyRegistry

    reg = PropertyRegistry()
    try:
        facts.sort(key=lambda f: sum(1 for _ in iter_identity_nodes(f.expr)))
        for f in facts:
            cls, payload = f.value
            reg.declare(f.expr, cls(**dict(payload)))
    except Exception as exc:  # noqa: BLE001 - a fact whose property cannot be rebuilt: no registry
        if caller_interrupt(exc):
            raise
        return None
    return reg


def structural_requires(theorem, registry=FROM_CONTEXT) -> Tuple[Assumption, ...]:
    """The requirement records of a theorem derived from its OWN chain:
    declared axiom instances, the structures behind
    them, the transitive requirements of cited theorems, the registry
    answers the steps relied on (``registry``), a scope entry for an
    instance proof, a legacy entry for every ``from_axioms`` text no step
    accounts for — and the kernel's verdict on the record
    (:func:`jacopy.proof.replay.chain_verdict` and the goal gate):
    ``legacy`` for an empty / purely hand-built chain, ``unreplayed``
    for a chain that does not replay into ``lhs = rhs`` or a claim the
    goal gate refuses."""
    return _theorem_requirements(theorem, registry)[0]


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
        if not isinstance(n, Expr):
            continue
        k = _identity_key(n)  # never a caller's __eq__ / __hash__ (K-SAG F26 C, K1 r2 K-1)
        if k in seen:
            continue
        seen.add(k)
        yield n
        try:
            stack.extend(reversed(edges(n)))
        except Exception as exc:  # noqa: BLE001 - a failing slot accessor holds nothing we can see
            if caller_interrupt(exc):
                raise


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
    from jacopy.central.objects.operand import tangent_dimension_clash  # one M: K-SAG F25-5 B (KS-9)

    if (clash := tangent_dimension_clash((lhs, rhs))) is not None:
        return clash

    with kind_cache(registry):
        a: "Kind"
        b: "Kind"
        a, b = kind_of(lhs, registry), kind_of(rhs, registry)
        for side, e, k in (("left", lhs, a), ("right", rhs, b)):
            if k.kind == "mismatch":
                bad = _deepest(e, registry, lambda n: kind_of(n, registry).kind == "mismatch")
                where = f" at {bad._repr_inner()}" if bad is not None and bad is not e else ""
                from jacopy.central.objects.kind import degree_equation_reason

                symbolic = degree_equation_reason(bad, registry) if bad is not None else None
                if symbolic is not None:
                    # a slot fit that depends on a symbolic degree equation (K-SAG F25-T4)
                    return f"the {side}-hand side is ill-typed: {symbolic}"
                if isinstance(bad, Sum):
                    return f"the {side}-hand side is a sum of different known types{where}"
                return f"the {side}-hand side is ill-typed{where} (an operand of a known wrong kind, degree, bundle or arity)"
    if a.kind == "zero" or b.kind == "zero" or not (a.known and b.known):
        return None
    from jacopy.algebra.grading import is_unknown
    from jacopy.central.objects.kind import _as_vector, _graded_terms, _merge

    if any(k.kind == "tensor" and k.parts is not None for k in (a, b)):
        # a side that is an element of T(M) = ⊕ T^{q,r} (X + a, T + S): the other
        # side is compared in the SAME algebra, by THE reading the sum typing makes
        # (kind._merge: a function, a vector, a form, a tensor over the base are
        # its elements) — the inclusion Ω^• / Λ^• get below, for T(M) (K-SAG
        # F25-5 P, F25G4 K2 M-1 / K3b M-1: (X + a) − a = X is well typed)
        if not _merge([a, b]).known:
            return f"the sides are values no sum types together: {a.kind} vs {b.kind}"
        return None
    # a 1-vector IS a vector (the multivector grading's degree-1 part): THE
    # identification the sum typing reads (kind._as_vector)
    a, b = _as_vector(a), _as_vector(b)
    if {a.kind, b.kind} == {"tensor", "valued_form"}:
        # a TM-valued p-form beside a tensor is the (1, p) tensor it is: THE identification
        # the sum typing reads (kind._valued_as_tensor; lane T, F25G4 K3b K-1, MERGE-F25-6)
        from jacopy.central.objects.kind import _valued_as_tensor

        a, b = ((_valued_as_tensor(k) or k) if k.kind == "valued_form" else k for k in (a, b))
    from jacopy.central.objects.kind import kind_degree  # THE read of a typing's degree (F26-T gate r2, ruling 4)

    if any(k.kind in ("form", "multivector") and is_unknown(kind_degree(k)) for k in (a, b)):
        # an INHOMOGENEOUS side (an element of Ω^• or Λ^• of no single degree):
        # the other side is compared in the SAME graded algebra, by THE reading
        # the sum typing makes (kind._graded_terms: beside a form a function is a
        # 0-form; beside a multivector a function is a 0-vector, a vector a
        # 1-vector) — one judgment (K-SAG F25-4, T2a M-1 / K3 M-1)
        a, b = _graded_terms([a, b])
    if a.kind != b.kind:
        return f"the sides have different kinds: {a.kind} vs {b.kind}"
    ca, cb = a.concrete_degree, b.concrete_degree
    if ca is not None and cb is not None and ca != cb and not (a.zero or b.zero):
        return f"the sides have different degrees: {ca} vs {cb}"
    from jacopy.core.symbolic_degree import Degree as _Degree

    da, db = kind_degree(a), kind_degree(b)
    if isinstance(da, _Degree) and isinstance(db, _Degree) and da != db and not (a.zero or b.zero):
        # a symbolic degree on a side (K-SAG F25-T4): the sides agree in degree
        # only under an equation — no degree is assumed for it
        return (f"the sides have the degrees {da!r} and {db!r}: the goal is well typed only "
                f"when {da!r} = {db!r} (a symbolic degree; declare it to prove the goal)")
    if a.signature is not None and b.signature is not None and a.signature != b.signature:
        return f"the sides have different tensor signatures: {a.signature} vs {b.signature}"
    if a.values is not None and b.values is not None and not a.values.same_type(b.values):
        return f"the sides take values in different bundles: {a.values.kind} vs {b.values.kind}"
    if a.kind == "tensor" and (a.sym_signature is not None or b.sym_signature is not None) \
            and (a.signature, a.sym_signature) != (b.signature, b.sym_signature):
        # a symbolic tensor signature on a side (K-SAG F25-T4): equal only under an equation
        sa = a.sym_signature or a.signature
        sb = b.sym_signature or b.signature
        return f"the sides have the tensor signatures {sa!r} and {sb!r}: well typed only when they are equal"
    from jacopy.central.objects.operand import same_bundle as _same_bundle_typing

    # THE typing bundle identity (one source with kind_of: the tangent bundle in
    # every dimension flavour is one bundle), not the structures' trust identity
    if a.bundle is not None and b.bundle is not None and not _same_bundle_typing(a.bundle, b.bundle):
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
    from jacopy.central.objects.kind import user_declared_kind

    # THE reading kind_of types the value by too (one source, K-SAG F25-R)
    return user_declared_kind(n) is not None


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
    # a symbol whose registry declarations give it NO value type — nothing, or
    # only a slot symmetry (Antisymmetric, Symmetric, SlotSymmetries): a
    # symmetry does not determine the value type (a vector-valued
    # antisymmetric map satisfies it too), so reading one would be a guess
    # (K-SAG F25-T4, lead decision 2026-10-29 (B)) — no type of its own
    return True


def _symmetry_only(n: Expr, registry) -> bool:
    """``n`` is a symbol whose registry declarations are only slot symmetries
    (the reason the gate names, K-SAG F25-T4)."""
    from jacopy.central.objects.kind import declared_properties  # noqa: WPS433 - THE judge's enumeration
    from jacopy.core.expr import Symbol

    return isinstance(n, Symbol) and registry is not None and bool(declared_properties(n, registry))


def _undeclared_structure(side: str, node: Expr) -> str:
    """The reason a contract node whose leaves are all typed is still untyped:
    an operand is a caller's structure that declares no output kind or degree
    (K-SAG F25-T4: no value is "opaque" any more — the D5 exemption is gone)."""
    return (f"the {side}-hand side cannot be typed at {node._repr_inner()}: an operand is a caller's structure "
            # the attributes THE typing reads (kind.user_declared_kind; K-SAG F26 C, KC K-5: value_kind
            # is a slot-class protocol, never an output kind)
            "that declares no output kind or degree (declare it — e.g. wedge_degree, degree, is_constant)")


def _non_natural_powers(e: Expr):
    """Every power of ``e`` (children and slots) whose exponent is no natural
    number (``b^(−1)``, ``b^(1/2)``, ``b^k``): defined only on its domain
    (THE judgment, :mod:`jacopy.proof.kernel.power_domain`)."""
    from jacopy.proof.kernel.power_domain import non_natural_powers

    return non_natural_powers(e)


#: inside THE library zero judgment's own normalization (nested gate questions —
#: the canonical form asks :func:`goal_gate` before it cancels — read the
#: structural zero only: no judgment re-enters itself)
_IN_ZERO_JUDGMENT: contextvars.ContextVar = contextvars.ContextVar("jacopy_in_zero_judgment", default=False)

#: ``registry -> {(version, base): Reading}`` (and ``None``'s own map): the
#: judgment is a function of the base and the registry's declarations
#: (:func:`library_reading`)
_ZERO_MEMO: "weakref.WeakKeyDictionary" = None  # built on first use
_ZERO_MEMO_NONE: dict = {}

#: the budget of THE library zero judgment (fixed: the verdict is the goal's,
#: never the caller's choice)
ZERO_JUDGMENT_STEPS = 256


def inverse_base_zero(b: Expr, registry=None) -> Optional[str]:
    """THE zero judgment of a base whose non-natural power a goal holds (K-SAG
    F25-5 P, F25G4 K4 S-1 / K2 S-1, lead decision on K2 K-3: definedness is a
    property of the GOAL, not of the method): why ``b`` IS a zero, or
    ``None``.

    Structurally (:func:`~jacopy.proof.kernel.extensionality.zero_reason`:
    ``0``, ``0·g``, ``ι_X ι_X w``), else by THE LIBRARY's normal form of ``b``
    in ``registry`` — the central calculus' definitional rules
    (:func:`~jacopy.central.tangent.tangent_expansion.tangent_engine`), the
    product rule and the simplifier, with a fixed budget
    (:data:`ZERO_JUDGMENT_STEPS`) — never the engine a caller proves with: one
    verdict for every method, every engine (``None``, an empty one, a
    caller's) and every entry (:func:`prove`, :func:`certify`, a strategy's
    ``prove``, :func:`~jacopy.proof.verifier.show_equal`, a theorem record),
    because every one of them asks it through :func:`goal_gate`. A budget that
    runs out shows no zero (``None``: the base is assumed nonzero and the
    assumption recorded). Its reads are no requirement: nothing rests on a
    zero that was not found, and a zero found refuses the goal."""
    from jacopy.proof.kernel.extensionality import zero_reason

    why = zero_reason(b, registry)
    if why is not None:
        return why
    r = library_reading(b, registry)
    if r.kind == "exact" and r.value == 0:
        return library_zero_text(r)
    return None


def library_zero_text(reading) -> str:
    """Why THE library zero judgment read a base as 0 (:func:`library_reading`'s ``reading``)."""
    if reading.why == "zero polynomial":
        return "THE library's normal form of it is the zero polynomial in its atoms"
    return "THE library's normal form of it is 0"


def library_reading(b: Expr, registry=None):
    """THE library's numeral reading of ``b`` through its normal form (the
    motor of :func:`inverse_base_zero`, generalized for the definedness
    judgment, K-SAG F25-6 pilot P1 / lead decision K2 S-1: a base the normal
    form reduces to a number IS that number — ``(f − f − 1)`` is ``−1``,
    ``0·g`` is ``0``): a :class:`~jacopy.core.numeral.Reading` — ``"exact"``
    when the normal form is a closed numeral with a value, or when THE scalar
    polynomial judge reads the normal form as the zero / a constant
    polynomial in its atoms (:mod:`jacopy.proof.kernel.scalar_polynomial`,
    K-SAG F26-MEK item 5: ``f^2 − f·f`` is ``0``, ``X(f·f·f) − 3f^2·X(f)`` is
    ``0`` after the product rule; ``why`` names the polynomial), else
    ``"symbolic"`` (``why`` ``"budget"`` when the fixed budget ran out or the
    base was too deep: no zero and no number is shown, the base is read as
    it stands). Not asked inside the judgment's own normalization
    (:data:`_IN_ZERO_JUDGMENT`) nor of an undefined base. Memoized per
    ``(registry version, base)`` (and in ``None``'s own map); its reads are no
    requirement (:func:`inverse_base_zero`)."""
    from jacopy.core.numeral import Reading, numeral_value
    from jacopy.proof.kernel.extensionality import is_defined

    if _IN_ZERO_JUDGMENT.get() or not is_defined(b, registry):
        return Reading("symbolic")
    global _ZERO_MEMO
    if registry is None:
        memo, key = _ZERO_MEMO_NONE, _identity_key(b)
    else:
        import weakref

        if _ZERO_MEMO is None:
            _ZERO_MEMO = weakref.WeakKeyDictionary()
        memo, key = _ZERO_MEMO.setdefault(registry, {}), (registry.version, _identity_key(b))
    if key in memo:
        return memo[key]
    if _empty_memo.memo_answers():
        # computed by passes that take the pass memo's answers: kept apart, never read by THE kernel (K-SAG F26 I3)
        key = (_empty_memo.MEMO_ANSWERED, key)
        if key in memo:
            return memo[key]
    from contextlib import nullcontext

    from jacopy.central.tangent.tangent_expansion import tangent_engine
    from jacopy.proof.normalize import normalize

    from jacopy.proof.kernel.scalar_polynomial import polynomial_reading

    poly = None
    token = _IN_ZERO_JUDGMENT.set(True)
    try:
        with (registry.untracked() if registry is not None else nullcontext()), registry_context(registry):
            try:
                nf = normalize(tangent_engine(registry=registry), b, registry, rounds=8, inner_rounds=64,
                               max_steps=ZERO_JUDGMENT_STEPS, passes=("product_rule", "simplify"), record=True)
            except RecursionError:
                nf = None  # a base too deep to normalize shows no zero (the gate types it as it stands)
            if nf is not None and _rests_on_an_index_hypothesis(nf.chain, b):
                # a step took a name the base leaves free for an index of a frame: the normal form is the
                # base's only under that hypothesis, which nobody records here. The base is read as it stands
                reading = Reading("symbolic")
                if len(memo) > 4096:
                    memo.clear()
                memo[key] = reading
                return reading
            if nf is not None and numeral_value(nf.expr).kind == "symbolic":
                # the normal form keeps natural powers as written (f^2 next to f·f): THE scalar polynomial
                # judge decides its zero / constant completely (K-SAG F26-MEK item 5, K5-a). Asked of the
                # normal form — where the product rule and the cancellations already ran — also when the
                # budget ran out: every normal-form step is an equality, a polynomial zero there is a zero of b
                poly = polynomial_reading(nf.expr, registry)
    finally:
        _IN_ZERO_JUDGMENT.reset(token)
    if poly is not None:
        reading = poly
    elif nf is None or not nf.converged:
        reading = Reading("symbolic", why="budget")
    else:
        value = numeral_value(nf.expr)
        reading = value if value.kind == "exact" else Reading("symbolic")
    if len(memo) > 4096:
        memo.clear()
    memo[key] = reading
    return reading


def _rests_on_an_index_hypothesis(steps, b: Expr) -> bool:
    """Does a step of THE library zero judgment's normalization of ``b`` rest on a hypothesis about an index
    ``b`` leaves free: a free name taken for an index of a frame (the free-index convention; the contraction
    ``Σ_s δ^s_c·t(s) = t(c)`` asks it of ``c``), or a position taken for an index of a frame of undeclared rank?
    The judgment reads the base at no site and its reads are no requirement: a name the base leaves free may be
    bound over another range where the base stands, so "the base IS this number" would rest on a requirement
    nobody records (the refusal of the proving engine's zero query, :data:`_ENGINE_ZERO_REFUSED`, for the same
    reason). A requirement about a variable a sum of ``b`` itself binds is met inside ``b``; one over the
    unrestricted range restricts nothing."""
    from jacopy.core.binding import free_vars
    from jacopy.core.index import requirements_among

    # a variable is read by THE identity (an index by its label, an atom by identity_key): a caller's
    # __eq__ / __hash__ never decides which free variable a requirement is about (K1 r2 K-1)
    free = {(v.sort, _identity_key(v.key)) for v in free_vars(b)}
    stack = list(steps)
    while stack:
        step = stack.pop()
        for requirement in requirements_among(step.registry_facts):
            if not requirement.hypothesis:
                continue
            if requirement.position is not None:
                return True
            key = (requirement.var.sort, _identity_key(requirement.var.key))
            if key in free:
                return True
        stack.extend(step.children)
    return False


#: the budget of the proving engine's zero query (:func:`engine_zero`; fixed, like THE library zero judgment's)
ENGINE_ZERO_STEPS = 256
#: how deep the proving engine's zero query nests: the inner proof's own gate does not ask the engine again
#: (a denominator inside the base is asked by the outer gate itself: it walks the innermost power first)
ENGINE_ZERO_DEPTH = 1
#: the kinds of record an inner zero proof may NOT rest on: it runs at no site, so a free name it took for an index
#: of a frame may be bound over another range in the goal; a restricted validity or an instance proof is no zero
_ENGINE_ZERO_REFUSED = ("index", "domain", "scope", "legacy", "unreplayed", "textual")
_ENGINE_ZERO_LEVEL: contextvars.ContextVar = contextvars.ContextVar("jacopy_engine_zero_level", default=0)
#: the answers of :func:`engine_zero` during ONE entry run (:func:`_typing_run`: ``prove`` / ``certify``, the
#: outermost one opens it): ``{key: (engine, registry, result)}``, the objects held for the run and compared by
#: identity on a hit (an id is never trusted alone)
_ENGINE_ZERO_RUN: contextvars.ContextVar = contextvars.ContextVar("jacopy_engine_zero_run", default=None)


def engine_zero_reason(p, registry, engine) -> Optional[str]:
    """Why the power ``p`` — a CONDITIONAL verdict of THE power judgment: THE library zero judgment left its
    base symbolic — is undefined because the ENGINE that proves the goal proves its base zero
    (:func:`engine_zero`), or ``None``. Asked only of a NEGATIVE exponent (THE library's reading of it,
    :func:`~jacopy.proof.kernel.power_domain.base_value`): a zero base has no negative power, while ``0^(1/2)``
    is defined and a zero base of a symbolic exponent turns the condition into ``e > 0``.

    The reason is a :class:`GateReason`: it carries the records the zero rests on (a ``hypothesis`` the engine was
    built with, a caller's rule, a structure's declaration, a registry answer …), and its text names each with its
    kind, so the INVALID verdict built from it states them in ``requires`` (K-SAG F26-MEK item 5d, K3)."""
    from jacopy.core.numeral import written
    from jacopy.proof.kernel.power_domain import negative_exponent

    if not negative_exponent(p, registry):
        return None
    zero = engine_zero(p.base, registry, engine)
    if zero is None:
        return None
    rests = "; ".join(f"{_t_record_kind(a)}: {a.name}" for a in zero.requires)
    if len(rests) > 400:
        rests = rests[:400] + " …"
    kinds = ", ".join(dict.fromkeys(_t_record_kind(a) for a in zero.requires))
    how = "proves it zero" if not isinstance(zero, CitedZero) else "cites a theorem stating it zero"
    return GateReason(f"a negative power of {written(p.base)}, which is zero: the engine proving the goal {how}"
                      + (f" (the zero rests on {len(zero.requires)} record(s) of kind {kinds}: {rests})" if rests
                         else ""), zero.requires)


class GateReason(str):
    """The reason of a gate verdict together with the records it rests on (K-SAG F26-MEK item 5d, K3): a zero the
    proving engine shows under a premise — a ``hypothesis``, a ``caller`` rule, a ``declared`` axiom, a
    ``structure``, a ``registry`` answer — makes the goal INVALID only under that premise, and the INVALID result
    states it in ``requires`` (:func:`gate_requires`), as a CLOSED one states its own. A ``str`` everywhere else:
    the gate's ``(status, reason)`` verdict keeps its shape."""

    def __new__(cls, text: str, requires=()):
        obj = super().__new__(cls, text)
        obj.requires = tuple(requires)
        return obj


def gate_requires(reason) -> Tuple[Assumption, ...]:
    """The records a gate verdict's ``reason`` rests on (:class:`GateReason`), ``()`` for a plain reason."""
    return tuple(getattr(reason, "requires", ()) or ()) if isinstance(reason, GateReason) else ()


@dataclass(frozen=True)
class CitedZero:
    """A base shown zero by a theorem the proving engine cites (:func:`cited_zero`): the theorem and the records
    the zero rests on — the theorem's own requirements and, for a record cited with ``allow_legacy``, the
    unverified-citation marker the citing proof would carry."""

    theorem: object
    requires: Tuple[Assumption, ...]


def _engine_citations(engine) -> tuple:
    """The theorem citations the engine holds and may use under its current settings
    (:class:`~jacopy.proof.theorems.TheoremDefinition`, bound to it at registration: :attr:`citable` is THE
    citation check against its structures, ``allow_legacy`` as the caller registered it)."""
    from jacopy.proof.theorems import TheoremDefinition

    return tuple(r for r in (getattr(engine, "definitions", ()) or ()) if type(r) is TheoremDefinition and r.citable)


def cited_zero(b: Expr, registry, engine) -> Optional[CitedZero]:
    """``b`` is zero by a theorem the proving engine cites (K-SAG F26-MEK item 5d; Oğuzhan's decision of 2026-12-06:
    the definedness gate looks at registered theorems too). A citation of the engine whose theorem states
    ``X = 0`` (either side the numeral 0), with ``X`` the base itself or its canonical form α-equal to ``b``'s
    (:func:`~jacopy.algorithms.simplify.simplify`, compared by THE identity of values: bound names are α-equal),
    shows the zero — only when THE citation rules admit it here: cited under the engine's settings
    (:func:`_engine_citations`; an unreplayed record only where the caller cited it with ``allow_legacy``), the
    registry requirements met in ``registry``
    (:func:`~jacopy.proof.theorems.check_citation`), an object equality (no restricted validity) and no label
    requirement (the gate asks at no site). ``None`` otherwise."""
    from jacopy.core.trust import rule_unverified

    canon = []  # b's canonical form, computed once and only when a claim is not b itself
    for rule in _engine_citations(engine):
        side = _citable_zero_claim(rule, engine, registry)
        if side is not None and (_same(side, b) or _same_canonical(side, b, registry, canon)):
            thm = rule.theorem
            marker = ()
            if thm.legacy or rule_unverified(rule):
                marker = (Assumption("legacy", f"unverified citation: theorem {thm.name}", _t_owner_of(thm)),)
            return CitedZero(thm, tuple(thm.requires) + marker)
    return None


def _citable_zero_claim(rule, engine, registry) -> Optional[Expr]:
    """``X`` when the citation ``rule`` states ``X = 0`` (either side the numeral 0) as an object equality with no
    label requirement and THE citation check admits it in ``registry`` (:func:`cited_zero`), else ``None``."""
    from jacopy.proof.theorems import check_citation
    from jacopy.proof.validity import Universal

    thm = rule.theorem
    side = thm.lhs if _same(thm.rhs, Integer(0)) else thm.rhs if _same(thm.lhs, Integer(0)) else None
    admitted = (side is not None and isinstance(thm.validity, Universal)
                and not any(_t_record_kind(a) == "index" for a in thm.requires)
                and check_citation(thm, engine, allow_legacy=rule.allow_legacy, registry=registry).ok)
    return side if admitted else None


def _same_canonical(x: Expr, b: Expr, registry, memo: list) -> bool:
    """``x`` and ``b`` have one canonical form (:func:`~jacopy.algorithms.simplify.simplify`; THE identity of
    values, so bound names are α-equal); ``memo`` keeps ``b``'s."""
    if not memo:
        memo.append(simplify(b, registry))
    return _same(simplify(x, registry), memo[0])


def _unverified_by_citations_only(inner: "ProofResult", b: Expr, engine) -> bool:
    """Is the UNVERIFIED inner proof ``b = 0`` of :func:`engine_zero` a replayed chain that is unverified ONLY
    because of theorems the engine cites (K-SAG F26-MEK item 5d, path (b))? Its chain must run ``b → 0``
    (:func:`~jacopy.proof.replay.chain_shape`) and hold at least one citation step — a step of the chain whose
    ``cites`` IS (by identity) the theorem of one of the engine's citable citations (:func:`_engine_citations`) —
    and every OTHER step must be a verified one: no hand-built step (:func:`~jacopy.proof.replay.unaccountable_steps`)
    and no record of a kind the inner query refuses or that unverifies a chain (:data:`_ENGINE_ZERO_REFUSED`,
    :data:`UNVERIFYING_KINDS`; derived by :func:`_classify`). Decided by step identity and record KINDS only (no
    record is compared by its text); the inner result's records, the citation's included, all stay on it. An
    ``index`` record anywhere is never accepted (the query runs at no site)."""
    theorems = tuple(r.theorem for r in _engine_citations(engine))
    steps = tuple(inner.chain.steps)
    if not theorems or not chain_shape(b, Integer(0), steps).ok:
        return False
    if any(_t_record_kind(a) == "index" for a in inner.requires):
        return False
    cited, own = [], []
    for s in steps:
        c = getattr(s, "cites", None)
        (cited if s.provenance_tag == "theorem" and any(c is t for t in theorems) else own).append(s)
    if not cited or unaccountable_steps(tuple(own)):
        return False
    refused = set(_ENGINE_ZERO_REFUSED) | set(UNVERIFYING_KINDS)
    return not any(_t_record_kind(a) in refused for a in _classify(tuple(own))[0])


def engine_zero(b: Expr, registry, engine):
    """The engine that proves a goal, asked whether the base ``b`` is zero (K-SAG F26-MEK item 5, K5-m;
    Oğuzhan's decision of 2026-12-06): THE library zero judgment reads the central calculus only, so a base zero
    by a structure's own rule (the Leibniz rule of a Poisson bracket) or by a caller's rule was assumed nonzero.

    The engine's normal form of ``b`` first (THE prove pipeline, :data:`ENGINE_ZERO_STEPS`); only when it is 0 or
    the zero polynomial (:mod:`jacopy.proof.kernel.scalar_polynomial`) is the zero CERTIFIED by an inner
    :func:`prove` ``b = 0`` with the same engine and registry, and that proof's result is returned when it is
    CLOSED and rests on no record of :data:`_ENGINE_ZERO_REFUSED` (else ``None``: no zero shown). The theorems the
    engine cites count too (K-SAG F26-MEK item 5d): first a citation of ``b = 0`` itself (:func:`cited_zero`, a
    :class:`CitedZero`), then an inner proof that is UNVERIFIED only by the engine's citations
    (:func:`_unverified_by_citations_only`; an unreplayed record cited with ``allow_legacy``): its records, the
    citation's included, are what the zero rests on. The inner work
    runs at no site (like every computation, it starts under the empty scope with no collector of an asking
    firing, :func:`jacopy.core.index.scope_under`: no binder of the goal binds its names, no firing collects its
    requirements), with the registry reads suspended (they do not reach the outer result; what
    the zero rests on is shown in the refusal's reason), the model oracle off, never inside THE library zero
    judgment, and at most :data:`ENGINE_ZERO_DEPTH` deep. A computation that raises shows no zero (the outer
    proof meets the engine on its own). Remembered for the entry run only (:data:`_ENGINE_ZERO_RUN`, keyed by
    the engine's and the registry's versions and THE identity key of ``b``): an engine is no weakly referenced
    key and may gain rules, so nothing is kept across entries."""
    if engine is None or _IN_ZERO_JUDGMENT.get() or _ENGINE_ZERO_LEVEL.get() >= ENGINE_ZERO_DEPTH:
        return None
    if not isinstance(b, Expr):
        return None
    run = _ENGINE_ZERO_RUN.get()
    key = (id(engine), getattr(engine, "version", None), id(registry), getattr(registry, "version", None),
           _identity_key(b))
    for marked in ((False, True) if _empty_memo.memo_answers() else (False,)):
        if marked:
            # computed by passes that take the pass memo's answers: kept apart, never read by THE kernel (K-SAG
            # F26 I3)
            key = (_empty_memo.MEMO_ANSWERED, key)
        if run is not None and key in run:
            held_engine, held_registry, held = run[key]
            if held_engine is engine and held_registry is registry:
                return held
    from contextlib import nullcontext

    from jacopy.proof.kernel.scalar_polynomial import is_zero_polynomial
    from jacopy.proof.normalize import normalize

    result = None
    level = _ENGINE_ZERO_LEVEL.set(_ENGINE_ZERO_LEVEL.get() + 1)
    try:
        with (registry.untracked() if registry is not None else nullcontext()), registry_context(registry):
            # a registered theorem ``b = 0`` this engine may cite (K-SAG F26-MEK item 5d, path (a))
            result = cited_zero(b, registry, engine)
            if result is None:
                nf = normalize(engine, b, registry, rounds=8, inner_rounds=64, max_steps=ENGINE_ZERO_STEPS,
                               passes=("product_rule", "simplify"))
            if result is None and nf.converged and (_same(nf.expr, Integer(0))
                                                    or is_zero_polynomial(nf.expr, registry)):
                inner = prove(b, Integer(0), engine=engine, registry=registry, max_steps=ENGINE_ZERO_STEPS,
                              oracle="off")
                if inner.status == "CLOSED" and not any(_t_record_kind(a) in _ENGINE_ZERO_REFUSED
                                                        for a in inner.requires):
                    result = inner
                elif inner.status == "UNVERIFIED" and _unverified_by_citations_only(inner, b, engine):
                    # the engine's normal form reaches 0 through a theorem it cites (path (b)): the zero rests on
                    # that citation, every record of it shown
                    result = inner
    except Exception as exc:  # noqa: BLE001 - a query that fails shows no zero; the outer proof meets the engine itself
        if caller_interrupt(exc):
            raise
        result = None
    finally:
        _ENGINE_ZERO_LEVEL.reset(level)
    if run is not None:
        run[key] = (engine, registry, result)
    return result


def undefined_goal(lhs: Expr, rhs: Expr, registry=None, *, engine=None):
    """THE definedness judgment of a goal's non-natural powers (K-SAG F25-4
    T5, F25-5 P; Oğuzhan's defined-object rule of 2026-10-29). ``b^e`` with
    ``e`` no natural number is an operation of the SCALARS on its domain
    (:meth:`~jacopy.core.expr.Power.exponent_class`):

    * ``b`` a KNOWN non-scalar (a form, a vector, a section, a tensor, an
      operator): no object at all — ``("INVALID", reason)`` (no unit, no
      inverse, no root: ``a^(−1)``, ``X^(1/2)``, ``u^k``);
    * a negative exponent of a ``b`` that IS a zero (:func:`inverse_base_zero`:
      structurally or by THE library's normal form, whatever engine the caller
      proves with): ``("INVALID", reason)`` naming why;
    * a negative exponent of a ``b`` that MAY be a zero by the conservative
      reading only (no registry known): ``("RESIDUAL", reason)``;
    * a negative numeral with an even root (``(−1)^(1/2)``): ``INVALID``;
    * otherwise the power's CONDITION is a caller assumption recorded where
      the gate is read (the prove gate's step: ``requires``) and ``None``:
      ``b ≠ 0`` for a negative integer, ``b ≥ 0`` for a real root (``0^(1/2) =
      0`` needs nothing), ``b > 0`` for a negative root or a symbolic
      exponent, ``e > 0`` for a symbolic power of a zero.

    Before the conditions are recorded they are read TOGETHER (:func:`conditions_refuted`, K-SAG F26 round 10g):
    those that share a free index name are conditions on one value of it, and when no value of the name's range
    satisfies them all — ``(γ^1_n1)^(−1)`` and ``(γ^1_n2)^(−1)`` on a frame of rank 2 — the goal is about no
    object: ``("INVALID", reason)``, the reason naming the power that falls at each member.

    A base of UNKNOWN kind is not judged here: the power is then untyped
    (:func:`untyped_goal`). Asked before any method runs, inside
    :func:`goal_gate`: one verdict for every method and every entry,
    :func:`certify` included. ``engine`` — the engine that proves the goal,
    given by THE kernel and the prove entry — is asked too before a ``b ≠ 0``
    / ``b > 0`` condition is recorded (:func:`engine_zero_reason`, K-SAG
    F26-MEK item 5, K5-m): a base that engine proves zero makes the goal
    INVALID, so the verdict on such a goal depends on the engine (Oğuzhan,
    2026-12-06: the Poisson engine refuses what the plain tangent engine
    records as a condition)."""
    from jacopy.core.numeral import written
    from jacopy.core.trust import note_user_assumption
    from jacopy.proof.judgment import FULL, Status
    from jacopy.proof.kernel.power_domain import expression_conditions, member_text

    pending = []
    for side, e in (("left", lhs), ("right", rhs)):
        # each power judged where it stands (K-SAG F26 round 10e): under binders of a variable it carries, p is a
        # MEMBER of the family (a closed power, named by member_text) or the family node
        for p, v in expression_conditions(e, registry, mode=FULL):
            # the reason's text converts no literal over THE literal budget (correction round 5, K-r24)
            if v.status is Status.UNDEFINED:
                return ("INVALID", f"the {side}-hand side holds {written(p)}{member_text(v)}, which is undefined: "
                                   f"{undefined_power_reason(p, v.code, registry)}")
            if v.status is Status.UNRECOGNIZED:
                if v.code in ("unknown_base_kind", "mismatched_base"):
                    continue  # untyped (untyped_goal) or ill-typed (check_goal): judged there
                return ("RESIDUAL", f"the {side}-hand side holds {written(p)}{member_text(v)}, whose definedness "
                                    f"is not recognized ({v.code})")
            if v.status is Status.CONDITIONAL:
                pending.append((side, p, v))
    if engine is not None:
        # THE engine that proves the goal is asked too (K-SAG F26-MEK item 5, K5-m): a base zero by a rule only
        # that engine knows (a structure's own axiom, a caller's rule) has no inverse either
        for side, p, v in pending:
            why = engine_zero_reason(p, registry, engine)
            if why is not None:
                # the records the zero rests on ride with the reason (K-SAG F26-MEK item 5d, K3)
                return ("INVALID", GateReason(f"the {side}-hand side holds {written(p)}{member_text(v)}, which is "
                                              f"undefined: {why}", gate_requires(why)))
    # THE set judgment (K-SAG F26 round 10g; Oğuzhan's decision of 2026-12-08): each condition alone is the
    # caller's, but the conditions that share a free index name are conditions on ONE value of it. They are read
    # together at the members of the name's range: a set no member satisfies refuses the goal, and a set that
    # could not be read (a range that is not known, more members than the budget) is recorded as such
    untested: list = []
    together = conditions_refuted(tuple(p for _side, p, _v in pending), registry, engine, untested,
                                  lambda member, v: undefined_power_reason(member, v.code, registry))
    if together is not None:
        return ("INVALID", together)
    for side, p, v in pending:
        note_user_assumption(p, v.condition)
    for found in untested:
        note_user_assumption(found.powers, _untested_statement(found.names, found.untested))
    return None


#: how many members the reason of a refuted set of conditions names (the rest are counted)
TOGETHER_SHOWN = 4


def conditions_refuted(powers, registry, engine, untested: list, reason_of,
                       held: str = "the goal holds") -> Optional["GateReason"]:
    """THE set judgment of the conditions a set of powers carries (K-SAG F26 round 10g;
    :func:`~jacopy.proof.kernel.power_domain.conditions_together`, FULL mode, the proving engine's zero query
    asked of a member as :func:`undefined_goal` asks it of a power as written): the reason of the first set of
    ``powers`` that no value of the free index names they share satisfies — at every member of the names' range
    one of them is undefined, and the reason names it member by member (the first :data:`TOGETHER_SHOWN`) — or
    ``None``. A :class:`GateReason`: it carries the records an engine's zero rests on. ``reason_of(member,
    verdict)`` words why a member is undefined. ``untested`` is filled with the sets that were not read: their
    verdict stays, and the caller records why. ``held`` words whose powers they are.

    Two readers (K-SAG F26 round 10h): the gate reads the goal's own powers (:func:`undefined_goal`), the kernel
    the records of the result — a condition born in the chain, or inherited from a cited theorem
    (:func:`records_refuted`).

    The members are read in an EVIDENCE scope (:func:`~jacopy.core.registry.evidence_reads`; round 10h): what
    the reading of a member asks — the declarations of ``kedi_2,1``, a member of ``kedi_n1`` the claim does not
    hold — is no requirement of the claim. A reading that refutes nothing changes no verdict, and one that
    refutes carries what it rests on in its reason (:func:`gate_requires`).

    A set that was not read is named in an order no renaming changes (:func:`_structural_order`): its record
    is the same record under every naming of the free indices."""
    from jacopy.core.numeral import written
    from jacopy.core.registry import evidence_reads
    from jacopy.proof.judgment import FULL
    from jacopy.proof.kernel.power_domain import conditions_together

    by_engine = None if engine is None else (lambda member: engine_zero_reason(member, registry, engine))
    refuted = None
    with evidence_reads():
        for found in conditions_together(powers, registry, mode=FULL, zero_by_engine=by_engine):
            if found.refuted:
                refuted = refuted or found
            else:
                # read again in the structural order: the kernel names a set in the order its powers come
                again = conditions_together(_structural_order(found.powers), registry, mode=FULL,
                                            zero_by_engine=by_engine)
                untested.extend(again if len(again) == 1 and again[0].untested is not None else (found,))
    if refuted is None:
        return None
    parts, rests = [], []
    for at, power, member, verdict, why in refuted.witnesses:
        rests.extend(gate_requires(why))
        if len(parts) < TOGETHER_SHOWN:
            where = ", ".join(f"{name} = {label}" for name, label in at)
            parts.append(f"at {where}, {written(power)} is {written(member)}: "
                         + (why if why is not None else reason_of(member, verdict)))
    if len(refuted.witnesses) > len(parts):
        parts.append(f"… ({len(refuted.witnesses)} members in all, a power undefined at each)")
    shown = " and ".join(dict.fromkeys(written(p) for p in refuted.powers))
    defined = "are defined together" if len(refuted.powers) > 1 else "is defined"
    return GateReason(f"{held} {shown}, which {defined} for no value of {', '.join(refuted.names)}: "
                      f"{'; '.join(parts)}", tuple(dict.fromkeys(rests)))


def _untested_statement(names, why: str) -> str:
    """The statement of the record of a set of conditions that was not read together (K-SAG F26 rounds 10g,
    10h): one wording for the gate's record and the kernel's."""
    return f"are defined together for some value of {', '.join(names)}: not tested ({why})"


def _structural_order(powers) -> tuple:
    """``powers`` — conditional powers that share free index names — in an order no renaming of those names
    changes (K-SAG F26 round 10h). A name is ranked by where it stands: the class of every node that carries it
    free and its place among that node's labels, a position read as itself and every other name as one name. A
    power is then placed by the nodes that carry its names, each name read as its rank. Nothing reads the text
    of a name, and nothing the order the powers were met in — that order follows how the expression is written
    and sorted. Powers this reading does not tell apart are placed by their text."""
    from jacopy.core.binding import _index_labels  # noqa: WPS450 - THE reading of labels
    from jacopy.core.index import name_texts
    from jacopy.core.numeral import written
    from jacopy.proof.kernel.power_domain import _free_label_sites  # noqa: WPS450 - the free labels of a power

    powers = tuple(powers)
    try:
        sites = [tuple(_free_label_sites(p)) for p in powers]
    except JacoPyError:  # names that cannot be read (an expression too deep to walk): the order they came in
        return powers
    free: dict = {}  # id of a node -> the names it carries free
    carried: dict = {}  # a name -> the nodes that carry it free
    for found in sites:
        for name, node in found:
            free.setdefault(id(node), set()).update((name,))
            carried.setdefault(str(name), []).append(node)

    def shape(node, read):
        # a node: its class and its labels — a position as its text, a free name through ``read``, a bound name
        labels = _index_labels(node)
        bound = set(name_texts(labels)) - free[id(node)]
        return (type(node).__module__, type(node).__qualname__,
                tuple((1, read(x)) if str(x) in free[id(node)] else (2, 0) if str(x) in bound else (0, x)
                      for x in labels))

    def alone(name):
        mine = {name: 0}
        return lambda x: mine.get(str(x), 1)

    standing = {name: tuple(sorted(shape(node, alone(name)) for node in nodes)) for name, nodes in carried.items()}
    levels = sorted(set(standing.values()))
    rank = {name: levels.index(where) for name, where in standing.items()}
    placed = [tuple(sorted({id(node): shape(node, lambda x: rank[str(x)]) for _name, node in found}.values()))
              for found in sites]
    # powers the reading does not tell apart (two exponents of one base): by their text, so that one set has one
    # order wherever it is read
    return tuple(powers[i] for i in sorted(range(len(powers)), key=lambda i: (placed[i], written(powers[i]), i)))


def _power_condition(fact) -> bool:
    """Is ``fact`` a caller condition a judge recorded about a power — as written, a member, or a family (the
    subjects :func:`~jacopy.proof.kernel.power_domain.power_conditions` records a condition with)?"""
    from jacopy.core.expr import Power
    from jacopy.core.trust import UserDeclaration
    from jacopy.proof.kernel.power_domain import family_power

    return (type(fact) is UserDeclaration and fact.attr is None and isinstance(fact.statement, str)
            and (type(fact.subject) is Power or family_power(fact.subject) is not None))


def _bound_index_names(expressions) -> set:
    """The index variables some binder binds anywhere in ``expressions`` (read off the binder nodes)."""
    from jacopy.core.binding import binder_var, is_binder

    out: set = set()
    for e in expressions:
        if isinstance(e, Expr):
            out.update(binder_var(n.dummy) for n in _walk(e) if is_binder(n))
    return {v for v in out if v.sort == "index"}


def _chain_objects(lhs: Expr, rhs: Expr, steps) -> list:
    """The two sides of a claim and the ends of every step of ``steps``, children included: the objects a chain
    passes through, as stated."""
    out = [lhs, rhs]

    def collect(seq):
        for s in seq:
            out.extend((s.before, s.after))
            collect(s.children)

    collect(steps)
    return out


def records_refuted(req, unplaced, steps, lhs: Expr, rhs: Expr, registry, engine, gate_facts, reason_of):
    """``(reason, notes)`` — THE set judgment of the conditions a RESULT carries (K-SAG F26 round 10h; Oğuzhan's
    decision of 2026-12-08: a set of conditions no value satisfies refuses the goal).

    The gate reads the goal's own powers together (:func:`undefined_goal`, round 10g). A condition can also be
    BORN in the chain — a caller's rule ``ia_nk := (γ^1_nk)^(−1)`` turns ``ia_n1·γ^1_n1·ia_n2·γ^1_n2`` into
    two inverses no ``n`` of a frame of rank 2 lets exist together — or INHERITED from a cited theorem whose
    statement does not show the power. The records of ``req`` (after :func:`standing_requirements`) about a power
    or a family are read together here, by the same kernel (:func:`conditions_refuted`), when they are
    conditions on the PARAMETERS of the result. That is decided by structure, never by the text of a name:

    * every index name free in the record's power is free in the goal (a record of ``unplaced`` is about a name
      the goal does not leave free: the result does not close on it, and it is not read here);
    * no binder of the goal or of an object the chain passes through (the ends of ``steps``, children and side
      steps included) binds one of them. The name is then one variable in every step, and every record is about
      one value of it. A name some binder binds too may stand for the bound variable in one record and for the
      free one in another (a theorem cited under ``Σ_n`` in a goal that leaves its own ``n`` free);
    * the record is a step's own (the gate's, the step definedness's, a rewrite's), or it comes from a cited
      theorem whose STATEMENT leaves its names free: a citation matches its site by structure, without renaming,
      so a name free in the statement is the name at the site. A name only the cited theorem's own chain holds
      is that chain's.

    ``reason``: a :class:`GateReason` when a set of them holds together for no value of the names it shares —
    the proof rests on no object: INVALID. ``notes``: the ``caller`` records to add to the result, one for
    every set of records that share a name and were not read together — a range that is not known or more
    members than the budget (the gate's own record when the gate recorded the same set), a record the rule
    above leaves out — saying why. ``gate_facts`` are the facts the gate of this run recorded: when every
    record is one of them the gate read exactly this set, and nothing is read again. ``reason_of(member,
    verdict)`` words why a member is undefined.

    Limits. A chain that never opens the definition that carries the power meets no condition (a search that
    closes ``h·ia_n1·ia_n2 = ia_n2·h·ia_n1`` by the order of the factors): nothing is read. The names of a record
    inherited through two citations are checked against the statement of the theorem the chain cites, not
    against the statement that theorem cited."""
    from jacopy.core.binding import free_vars
    from jacopy.core.numeral import written
    from jacopy.core.trust import UserDeclaration
    from jacopy.proof.kernel.power_domain import _components, _parameter_frames  # noqa: WPS450 - THE grouping
    from jacopy.proof.registry_facts import USER_TAG

    held = [(a, f) for a in req for f in user_facts_of((a,)) if _power_condition(f)]
    if {_t_key_of(a) for a, _f in held} <= {(USER_TAG, f) for f in gate_facts}:
        return None, ()  # no record about a power, or the gate of this run read exactly these together

    def names_of(e):
        return {v for v in free_vars(e) if v.sort == "index"}

    try:
        free = names_of(lhs) | names_of(rhs)
        named = [(a, f.subject, names_of(f.subject)) for a, f in held]
    except JacoPyError:  # names that cannot be read (an expression too deep to walk): nothing is read together
        return None, ()
    steps = tuple(steps)
    parameters = free - _bound_index_names(_chain_objects(lhs, rhs, steps))
    own = {(USER_TAG, f) for f in step_facts(steps)}
    sources: dict = {}  # the key of a cited record -> (the theorem that carries it, the names its statement shows)

    def cited(seq):
        for s in seq:
            record = getattr(s, "cites", None)
            if record is not None:
                who = f"the cited theorem {getattr(record, 'name', '?')}"
                sides = [x for x in (getattr(record, "lhs", None), getattr(record, "rhs", None))
                         if isinstance(x, Expr)]
                try:
                    shown = names_of(sides[0]) | names_of(sides[1]) if len(sides) == 2 else set()
                except JacoPyError:  # a statement whose names cannot be read shows none
                    shown = set()
                for x in getattr(record, "requires", ()) or ():
                    for _f in user_facts_of((x,)):
                        sources.setdefault(_t_key_of(x), []).append((who, shown))
            cited(s.children)

    cited(steps)
    loose = {_t_key_of(a) for a, _p in unplaced}
    read: list = []  # the powers of the records read together
    left: dict = {}  # the identity of the power of a record that is not read -> why
    seen: list = []  # the powers of every record about parameters of the goal
    for a, power, names in named:
        if names and names <= free and _t_key_of(a) not in loose:
            seen.append(power)
            carriers = sources.get(_t_key_of(a), ())
            if names <= parameters and (_t_key_of(a) in own or any(names <= shown for _who, shown in carriers)):
                read.append(power)
            elif names <= parameters and carriers:
                left[_identity_key(power)] = (f"the condition of {written(power)} is {carriers[0][0]}'s, whose "
                                              "statement does not leave its names free")
            elif names <= parameters:
                left[_identity_key(power)] = f"no step of the chain carries the condition of {written(power)}"
            else:
                left[_identity_key(power)] = f"a binder of the chain binds a name of {written(power)}"
    untested: list = []
    reason = conditions_refuted(tuple(read), registry, engine, untested, reason_of, held="the proof rests on")
    if reason is not None:
        return reason, ()
    unread = {_identity_key(found.powers[0]): found.untested for found in untested}
    notes = []
    for group, shared in _components(tuple(seen)):
        ordered = _structural_order(group)
        whys = [left[_identity_key(p)] for p in ordered if _identity_key(p) in left]
        whys += [unread[_identity_key(p)] for p in ordered if _identity_key(p) in unread]
        if whys and len(ordered) > 1:
            try:
                names = tuple(_parameter_frames(ordered))
            except JacoPyError:
                names = ()
            notes.append(UserDeclaration(ordered, None, None, None, _untested_statement(
                names or tuple(sorted(shared)), "; ".join(dict.fromkeys(whys))), cls=tuple))
    have = {_t_key_of(a) for a in req if user_facts_of((a,))}
    return None, tuple(a for a in requirement_records(notes) if _t_key_of(a) not in have)


def undefined_power_reason(p, code: str, registry=None) -> str:
    """The sentence behind an UNDEFINED verdict ``code`` of
    :func:`~jacopy.proof.kernel.power_domain.power_domain` on ``p``."""
    from jacopy.core.numeral import written

    b = p.base
    bs = written(b)
    if code == "nonscalar_base":
        k = kind_of(b, registry)
        return (f"a non-natural power of {bs}, which is a {k.kind}: a non-natural power is defined for a scalar "
                "(a function) only")
    if code == "even_root_of_negative":
        return "an even root of a negative numeral"
    if code == "irrational_power_of_negative":
        return "an irrational power of a negative numeral"
    if code == "inverse_of_zero":
        from jacopy.proof.kernel.extensionality import zero_reason

        why = zero_reason(b, registry) or library_zero_text(library_reading(b, registry))
        return f"a negative power of {bs}, which is zero ({why})"
    if code == "undefined_exponent":
        return f"its exponent {written(p.exp)} has no value"
    if code == "undefined_base":
        return f"its base {bs} has no value"
    if code == "no_unit":
        return f"{bs}·{bs} is ill-typed: {bs}^0 is the unit of no algebra"
    return code.replace("_", " ")


def untyped_goal(lhs: Expr, rhs: Expr, registry=None) -> Optional[str]:
    """Why the goal CANNOT be typed (and so cannot close), or ``None``: a
    node whose library class types its value from its operands
    (:func:`~jacopy.central.objects.kind.has_typing_contract`) is of
    UNKNOWN kind BECAUSE an operand holds a value with no type of its own
    — an undeclared symbol, an undefined value (``ρ(T)``, ``[0^(−1), u]_E``,
    ``⟨T, X⟩``) — or holds an undefined value anywhere
    (:func:`~jacopy.proof.kernel.extensionality.is_defined`). Unknown is
    never "fits" (K-SAG F25, default reject).

    A contract node that is unknown while every leaf under it is typed is
    untyped too when an operand is a caller's structure that declares no output
    kind or degree (:func:`~jacopy.central.objects.kind.undeclared_structure_in`,
    K-SAG F25-T4). No value is exempt: decision D5 is retired (every library
    value is typed), so a contract node of unknown kind is always refused here;
    a KNOWN wrong kind is a mismatch (:func:`check_goal`)."""
    from jacopy.central.objects.kind import has_typing_contract, kind_cache, unshown_sum_type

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
            # a contract node of unknown kind is untyped, whatever made it so (K-SAG
            # F25-T4: the D5 exemption for "opaque" operands is gone — every library
            # value is typed, so an operand the table cannot type is an undeclared
            # leaf or a caller's structure that declares no output kind)
            bad = _deepest(e, registry, lambda n: has_typing_contract(n, registry)
                           and kind_of(n, registry).kind == "unknown")
            if bad is not None and not untyped_under(bad):
                # no value is "opaque" any more (K-SAG F25-T4: decision D5 retired —
                # every library value is typed): a contract node of unknown kind
                # whose leaves are typed holds a caller's structure that declares
                # no output kind
                return _undeclared_structure(side, bad)
            if bad is not None:
                sym = next((x for x in _walk(bad) if x is not bad and _untyped_leaf(x, registry)
                            and _symmetry_only(x, registry)), None)
                if sym is not None:
                    return (f"the {side}-hand side cannot be typed at {bad._repr_inner()}: {sym._repr_inner()} "
                            "declares a slot symmetry but no value type (declare it — e.g. a tensor or form, "
                            "Graded, functions(..., registry=…))")
                return (f"the {side}-hand side cannot be typed at {bad._repr_inner()}: an operand has no shown "
                        "type for its slot (declare it — e.g. functions(..., registry=…), forms(..., degree=…), "
                        "the bundle of a section)")
    return unshown_sum_type((lhs, rhs), registry)  # a sum of typed terms of no shown type (K-SAG F25-5 B)


def applied_generators(steps) -> Optional[Tuple[Expr, ...]]:
    """The generators of an APPLIED equality: when the meet of the
    chain's step validities (:func:`jacopy.proof.validity.derive_validity`)
    is ``OnDomain`` of a generated subalgebra, the claim is
    ``lhs(g) = rhs(g)`` for ``g`` in it — what :func:`goal_gate` types
    (``on=``). ``None`` for an object equality."""
    from jacopy.proof.validity import GeneratedSubalgebra
    from jacopy.core.order import sorted_structurally

    validity = derive_validity(steps)
    if isinstance(validity, OnDomain) and isinstance(validity.domain, GeneratedSubalgebra):
        return tuple(sorted_structurally(validity.domain.generators))
    return None


def goal_gate(lhs: Expr, rhs: Expr, registry=None, *, on=None, engine=None):
    """THE prove gate (every prove entry and THE kernel :func:`certify`
    ask it): ``("INVALID", reason)`` for an ill-typed goal
    (:func:`check_goal`) or one holding the inverse of a zero
    (:func:`undefined_goal`: THE library zero judgment, whatever engine the
    caller proves with), ``("RESIDUAL", reason)`` for a goal that
    cannot be typed (:func:`untyped_goal`), ``None`` when the goal may run.

    ``on`` (a sequence of generators) makes the goal an OPERATOR equation
    on the algebra they generate (agreement on generators): what is
    claimed — and so what is typed — is the APPLIED equality
    ``lhs(g) = rhs(g)`` for every generator ``g`` (``L_X = X`` on
    functions: ``L_X(f)`` and ``X(f)`` are both functions), not the
    operators against each other (K-SAG F25 round 2, F25G K1 M-1).

    ``engine`` (THE kernel's and the prove entry's: the engine that proves
    the goal) is asked whether a base the library zero judgment leaves
    symbolic is zero (:func:`undefined_goal`, K-SAG F26-MEK item 5, K5-m);
    without it the gate is the library's alone, as every other asker (the
    canonical form's :func:`~jacopy.algorithms.canonicalize.is_value`) reads it.

    The gate is inside THE engine boundary (F25G2 K2 K-1): a goal it cannot
    type because typing raised — an expression too deep for the recursive
    judgments (``RecursionError``), a caller's node whose kind query
    raises — is ``("RESIDUAL", reason)`` naming the exception (a caller's
    exception by THE named caller boundary, :func:`caller_code_failure`),
    never an escaped exception and never a goal that may run."""
    if not isinstance(lhs, Expr) or not isinstance(rhs, Expr):
        raise TypeError("goal_gate expects two Expr sides")
    try:
        if on is not None:
            from jacopy.algebra.derivation import Act

            gens = tuple(on)
            if not gens:
                return ("RESIDUAL", "an operator equation on no generators states nothing that can be typed")
            for g in gens:
                pair = tuple(Integer(0) if _same(side, Integer(0)) else Act(side, g) for side in (lhs, rhs))
                verdict = goal_gate(pair[0], pair[1], registry, engine=engine)
                if verdict is not None:
                    return (verdict[0], GateReason(f"on the generator {g._repr_inner()}: {verdict[1]}",
                                                   gate_requires(verdict[1])))
            return None
        verdict = undefined_goal(lhs, rhs, registry, engine=engine)
        if verdict is not None:
            return verdict
        reason = check_goal(lhs, rhs, registry)
        if reason is not None:
            return ("INVALID", reason)
        reason = untyped_goal(lhs, rhs, registry)
        if reason is not None:
            return ("RESIDUAL", reason)
        return None
    except (RecursionError, JacoPyError) as exc:
        # a goal too deep for the recursive judgments; a documented refusal of the
        # typing (a conflicting declaration …): a RESIDUAL naming it
        return ("RESIDUAL", f"the goal could not be typed: the gate raised {_exc_text(exc)}")
    except Exception as exc:  # noqa: BLE001 - narrowed below: only an exception a caller's code raised
        if not raised_in_callers_code(exc) or caller_interrupt(exc):
            raise  # a library typing bug is never a verdict: seen, not swallowed; nor is the caller's interrupt
        # THE named caller boundary's verdict (K-SAG F26-T T0.0 gate r1, KT K-6 / K1 r4 K-1: a caller's
        # ``degree`` that raises while the judge reads it is the caller's code failing, named as such)
        return ("RESIDUAL", caller_code_failure(Goal(lhs, rhs), exc).reason)


def _library_roots() -> Tuple[str, ...]:
    import os
    import sysconfig

    import jacopy

    roots = {os.path.dirname(os.path.abspath(jacopy.__file__))}
    for key in ("stdlib", "platstdlib"):
        path = sysconfig.get_paths().get(key)
        if path:
            roots.add(os.path.abspath(path))
    return tuple(r.rstrip(os.sep) + os.sep for r in roots)


def raised_in_callers_code(exc: BaseException) -> bool:
    """Did a CALLER's code take part in raising ``exc`` — a frame of its
    traceback outside the library (the ``jacopy`` package) and the standard
    library: a caller's node class, hook or property? THE engine boundary of
    the prove gate covers exactly that (F25G2 K2 K-1; K-SAG F25-5 P narrowed
    it, F25-4 T5's broad-except list): an exception raised in library code
    alone is a library bug and propagates. A frame of an INSTALLED third-party
    package (``site-packages``: SymPy under the oracle, a numeric library) is
    not the caller's either (K-SAG F26 C, K4 A-2): a third-party error under
    library code is the library's and propagates; one under a caller's hook
    still has the caller's frame above it. A caller's code also took part
    when the value the library refused was RETURNED by it: a caller's rule
    whose rewrite is no expression (K-SAG F26 core fix 1, the caller's
    returned value), which THE firing gate refuses and marks on the exception
    it raises (:func:`~jacopy.proof.expansion.callers_rewrite`; K-SAG F26
    package follow-up round, item 4)."""
    import os
    import sysconfig

    if callers_rewrite(exc) is not None:
        return True
    roots = _library_roots()
    paths = sysconfig.get_paths()
    third = tuple(os.path.abspath(p).rstrip(os.sep) + os.sep
                  for p in {paths.get("purelib"), paths.get("platlib")} if p)
    tb = exc.__traceback__
    while tb is not None:
        raw = tb.tb_frame.f_code.co_filename
        # generated code (``<string>``: a dataclass's methods; ``<frozen …>``) is
        # its generator's, never a caller's file
        if not raw.startswith("<") and not os.path.abspath(raw).startswith(roots + third):
            return True
        tb = tb.tb_next
    return False


def _exc_text(exc: BaseException) -> str:
    text = str(exc).splitlines()[0][:200] if str(exc) else ""
    return f"{type(exc).__name__}: {text}" if text else type(exc).__name__


def entry_gate(lhs: Expr, rhs: Expr, registry=None, *, strategy=None, engine=None):
    """THE gate of a prove entry (:func:`prove`, every strategy's gated
    ``prove``): the strategy's operator-equation generators
    (:meth:`~jacopy.proof.strategies.Strategy.gate_generators`, possibly a
    caller's code) and :func:`goal_gate`, all inside THE engine boundary —
    a ``gate_generators`` that raises is ``("RESIDUAL", reason)``."""
    try:
        on = strategy.gate_generators(lhs, rhs) if strategy is not None else None
    except Exception as exc:  # noqa: BLE001 - THE engine boundary covers the strategy's gate
        if caller_interrupt(exc):
            raise
        return ("RESIDUAL", f"the goal could not be typed: {type(strategy).__name__}.gate_generators raised "
                            f"{_exc_text(exc)}")
    return goal_gate(lhs, rhs, registry, on=on, engine=engine)


def _difference(lhs: Expr, rhs: Expr) -> Expr:
    return lhs if _same(rhs, Integer(0)) else Sum(lhs, Neg(rhs))


def _replay_any(lhs: Expr, rhs: Expr, steps):
    """Where a chain that does not prove ``lhs = rhs`` ends: the final
    expression of the first endpoint form it replays from (``lhs``,
    ``lhs − rhs``, ``rhs``, ``rhs − lhs``), or ``None``."""
    for start in (lhs, Sum(lhs, Neg(rhs)), rhs, Sum(rhs, Neg(lhs))):
        if steps and not _same(steps[0].before, start):
            continue
        final, _ = replay(start, steps)
        if final is not None:
            return final
    return None


def caller_code_failure(goal: Goal, exc: BaseException, **kw) -> "ProofResult":
    """THE named boundary for an exception a CALLER's code raised inside the
    engine (:func:`raised_in_callers_code`; MERGE-F26-OC fix round 2, KC r2
    K-2): the engine boundary's verdict (:func:`engine_failure`: ``RESIDUAL``
    "the engine raised …", never CLOSED), with the opaque-node records. One
    helper for every entry: :func:`prove` reports it as its result,
    :func:`certify` returns it, :func:`~jacopy.proof.verifier.show_equal`
    raises it as its :class:`~jacopy.errors.ProofFailure`. An exception raised
    in library code alone is a library bug and propagates (re-raised)."""
    if not raised_in_callers_code(exc) or caller_interrupt(exc):
        raise exc  # the caller's interrupt is never a verdict either (K-SAG F26 core round, caller-interrupt)
    return with_opaque_nodes(engine_failure(goal, exc, **kw), goal.lhs, goal.rhs)


def _caller_code_boundary(fn):
    """:func:`certify` behind :func:`caller_code_failure` (its first argument is the goal)."""
    import functools

    @functools.wraps(fn)
    def wrapper(goal, chain, *args, **kwargs):
        try:
            return fn(goal, chain, *args, **kwargs)
        except Exception as exc:  # noqa: BLE001 - narrowed by caller_code_failure: the caller's code only
            if not isinstance(goal, Goal) or caller_interrupt(exc):
                raise
            return caller_code_failure(goal, exc, generality=kwargs.get("generality", "generic-function"),
                                       owner=kwargs.get("owner"), max_steps=kwargs.get("max_steps"))

    return wrapper


def _typing_run(fn=None, *, fresh: bool = False):
    """The entry runs as ONE typing run (:class:`~jacopy.central.objects.kind.typing_run`, K-SAG F26-T
    T0.2): a node keeps its typing for this run only. ``fresh=True`` (:func:`certify`): always a run of its
    own, also inside another entry's run — THE kernel re-walks a chain independently and reads no typing
    the producer's search left (the enclosing run is resumed afterwards; K-SAG F26 speed phase 2,
    correction 1)."""
    import functools

    if fn is None:
        return functools.partial(_typing_run, fresh=fresh)

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        from jacopy.central.objects.kind import typing_run  # noqa: WPS433 - the typing sits above the kernel

        # the run's answers of the proving engine's zero query (engine_zero): the entry gate, THE kernel's gate and
        # the step definedness of one entry ask one engine once per base
        token = _ENGINE_ZERO_RUN.set({}) if _ENGINE_ZERO_RUN.get() is None else None
        try:
            with typing_run(fresh=fresh):
                return fn(*args, **kwargs)
        finally:
            if token is not None:
                _ENGINE_ZERO_RUN.reset(token)

    return wrapper


@kernel_entry  # THE kernel: no pass memo under it (K-SAG F26 I3)
@_typing_run(fresh=True)
@_caller_code_boundary
def certify(
    goal: Goal,
    chain: ProofChain,
    *,
    registry=FROM_CONTEXT,
    side_steps: Sequence[ProofStep] = (),
    extra: Sequence[Assumption] = (),
    generality: str = "generic-function",
    owner=None,
    max_steps: Optional[int] = None,
    exhausted: bool = False,
    spent: Optional[int] = None,
    reason: str = "",
    derived=None,
    oracle: Optional[str] = None,
    engine=None,
    oracle_kw=None,
    theorem=None,
    lemmas: Sequence[object] = (),
    residual: Optional[Expr] = None,
) -> "ProofResult":
    """THE proof kernel (K-SAG F25 round 2, "one prove, one kernel"): the
    ONE place a ``CLOSED`` (or ``UNVERIFIED``) :class:`ProofResult` is
    built. Every prove entry hands it the goal and a PROPOSED chain — the
    expansion pipeline's, the search's, any strategy's (the caller's own
    included), a package prover's, a theorem record's — and it decides:

    1. THE goal gate (:func:`goal_gate`, in ``registry``; an applied
       chain — agreement on generators — types the applied sides):
       ``INVALID`` / ``RESIDUAL`` whatever the chain says;
    2. ``BUDGET`` when ``exhausted``;
    3. the chain REPLAY (:func:`jacopy.proof.replay.chain_shape`, every
       endpoint form): a chain that runs between the two sides is a
       proof only when every step is machine-produced and no requirement
       is unverified (:data:`UNVERIFYING_KINDS`: a hand-built step, an
       unlicensed assumption, a cited record that does not replay —
       ``allow_legacy`` carries it here) — ``CLOSED``; otherwise
       ``UNVERIFIED``. A chain that replays but ends elsewhere is
       ``RESIDUAL``; one that does not replay at all is ``UNVERIFIED``
       (a narrative chain).

    ``derived`` = ``(requires, provenance)`` precomputed by the caller
    (a theorem record's); ``extra`` are caller assumptions added to the
    chain's. ``oracle`` / ``engine`` / ``oracle_kw`` feed the model
    oracle on a CLOSED verdict (default off). ``theorem`` / ``lemmas``
    are carried on the result as metadata (a prover's citable record and
    the records it cited on the way). ``residual`` is the producer's REPORT
    of what is left when the chain does not reach the goal (e.g. the
    simplified difference of two normal forms): shown on a ``RESIDUAL`` /
    ``BUDGET`` verdict, never read for the verdict — what remains is not a
    step (every step is a ``before = after`` claim; :func:`jacopy.proof.step._mint`)."""
    if not isinstance(goal, Goal):
        raise TypeError("certify expects a Goal")
    if not isinstance(chain, ProofChain):
        raise TypeError("certify expects a ProofChain")
    if residual is not None and not isinstance(residual, Expr):
        raise TypeError("certify's residual is an Expr (a report, not a step)")
    lhs, rhs = goal.lhs, goal.rhs
    reg = _context_registry(registry)
    steps = tuple(chain.steps)
    with track_reads() as gate_log:
        gate = goal_gate(lhs, rhs, reg, on=applied_generators(steps), engine=engine)
    if gate is not None:
        status, why = gate
        # an early exit names the opaque nodes too (whatever the status; MERGE-F26-OC fix round 1, KC M-2)
        if status == "INVALID":
            # a refusal that rests on a premise states it (K-SAG F26-MEK item 5d, K3)
            return with_opaque_nodes(ProofResult.invalid(
                goal, why, chain=chain, generality=generality, owner=owner, requires=gate_requires(why),
                budget=Budget(len(chain), max_steps), theorem=theorem, lemmas=tuple(lemmas)), lhs, rhs)
        return with_opaque_nodes(ProofResult(
            goal=goal, status="RESIDUAL", residual=_difference(lhs, rhs), reason=why, chain=chain,
            budget=Budget(len(chain), max_steps), generality=generality, owner=owner,
            theorem=theorem, lemmas=tuple(lemmas)), lhs, rhs)
    gate_step = gate_declarations_step(steps[0].before if steps else lhs, gate_log)
    if gate_step is not None and not (steps and _is_gate_step(steps[0])
                                      and set(steps[0].registry_facts) >= set(gate_step.registry_facts)):
        chain = ProofChain([gate_step, *steps])
        steps = tuple(chain.steps)
    # THE step definedness (K-SAG F25-6 pilot P1, design section 5; G5-3 / K2 S-2, T1 K-4): every step's
    # ends, children and side steps included, hold defined objects — judged like the goal (FULL); the
    # conditions of the powers born and dissolved on the way are recorded as a step of the chain
    stood: dict = {}
    with track_reads() as step_log:
        bad = step_definedness(steps + tuple(side_steps), reg, engine=engine, goal=(lhs, rhs, len(steps)),
                               stood=stood)
    if bad is not None:
        from jacopy.proof.judgment import Status
        from jacopy.proof.kernel.power_domain import member_text

        where, p, verdict = bad
        return with_opaque_nodes(ProofResult(
            goal=goal, status="RESIDUAL", residual=_difference(lhs, rhs), chain=chain,
            reason=f"step {where} holds {p._repr_inner()}{member_text(verdict)}, which is "
                   f"{'undefined' if verdict.status is Status.UNDEFINED else 'not recognized'} "
                   f"({verdict.code}): the chain passes through no object",
            budget=Budget(len(chain), max_steps), generality=generality, owner=owner,
            theorem=theorem, lemmas=tuple(lemmas)), lhs, rhs)
    cond_step = step_conditions_step(steps[0].before if steps else lhs, step_log, steps)
    if cond_step is not None:
        at = 1 if steps and _is_gate_step(steps[0]) else 0
        chain = ProofChain([*steps[:at], cond_step, *steps[at:]])
        steps = tuple(chain.steps)
    if derived is not None:
        req, prov = derived
        req = tuple(req)
    else:
        req, prov = _classify(steps + tuple(side_steps), principal=owner)
        # a hand-built step (not minted by a library producer) is the
        # author's word, not a licensed rewrite: a legacy assumption,
        # never silent provenance
        hand: dict = {}
        for rule in unaccountable_steps(steps + tuple(side_steps)):
            hand[rule] = hand.get(rule, 0) + 1
        req = req + tuple(
            Assumption("legacy", f"hand-built step (not produced by a library producer): {rule}", instances=n)
            for rule, n in hand.items()
        )
    # THE record check (K-SAG F25-6 pilot P1 correction round 2, rule (ii) — G4-1 in its record form): every
    # caller condition a judge recorded about a power is read again in FULL mode; one THE library refutes
    # (``e > 0`` of a zero exponent, ``b ≠ 0`` of a zero base, ``b ≥ 0`` of a negative base) makes the goal no
    # proof — the chain used an object that does not exist — INVALID, whatever the chain says. Before it: a
    # condition recorded about a power as written is judged where the power stood (K-SAG F26 round 10e, K2)
    req, unplaced = standing_requirements(req, stood, lhs, rhs, steps, tuple(side_steps))
    refuted = _refuted_requirement(req, reg)
    if refuted is not None:
        return with_opaque_nodes(ProofResult.invalid(
            goal, refuted, chain=chain, generality=generality, owner=owner,
            budget=Budget(len(chain), max_steps), theorem=theorem, lemmas=tuple(lemmas)), lhs, rhs)
    # THE set judgment of the records (K-SAG F26 round 10h; Oğuzhan's decision of 2026-12-08): the conditions born
    # in the chain or inherited from a cited theorem are read TOGETHER with the goal's own, as the gate reads the
    # goal's (round 10g). A set no value of the names it shares satisfies is no proof either — INVALID; a set
    # that was not read is recorded as such
    together, unread = records_refuted(
        req, unplaced, steps + tuple(side_steps), lhs, rhs, reg, engine,
        gate_step.registry_facts if gate_step is not None else (),
        lambda member, v: undefined_power_reason(member, v.code, reg))
    if together is not None:
        return with_opaque_nodes(ProofResult.invalid(
            goal, together, chain=chain, generality=generality, owner=owner, requires=gate_requires(together),
            budget=Budget(len(chain), max_steps), theorem=theorem, lemmas=tuple(lemmas)), lhs, rhs)
    req = req + unread
    # a caller declaration already recorded by a step is one record (its key)
    have = {(_t_record_kind(a), _t_key_of(a)) for a in req if user_facts_of((a,))}
    req = req + tuple(a for a in extra
                      if not (user_facts_of((a,)) and (_t_record_kind(a), _t_key_of(a)) in have))
    if generality == "instance" and not any(a.kind == "scope" for a in req):
        req = req + (Assumption("scope", "instance proof — the certificate is not generalized"),)
    # a node of an OPAQUE identity in the goal: visible in requires (lead decision, MERGE-F26-OC)
    req = req + opaque_node_records(lhs, rhs, req)
    # ``spent``: the producer's count of what ``max_steps`` bounds (prove's rule applications; Budget), else the
    # number of steps it proposed
    budget = Budget(len(chain) + len(side_steps) if spent is None else spent, max_steps, exhausted)
    common = dict(goal=goal, requires=req, provenance=prov, chain=chain, budget=budget,
                  generality=generality, owner=owner, theorem=theorem, lemmas=tuple(lemmas))
    if exhausted:
        # a budget verdict needs no shape judgment (the transcript stopped short)
        final = residual if residual is not None else _replay_any(lhs, rhs, steps)
        return ProofResult(status="BUDGET", residual=final if final is not None else _difference(lhs, rhs),
                           reason=reason, **common)
    shape = chain_shape(lhs, rhs, steps)
    if not shape.ok:
        final = _replay_any(lhs, rhs, steps)
        if final is not None and not _same(final, rhs):
            return ProofResult(status="RESIDUAL", residual=residual if residual is not None else final,
                               reason=reason, **common)
        unverified = [f"the chain does not replay into the goal: {shape.reason}"]
    else:
        unverified = [a.name for a in req if _t_record_kind(a) in UNVERIFYING_KINDS]
        # the label requirements the replayed chain carries to the claim (a name free in the goal is an index
        # of a frame: the free-index convention, stated), and those of a separate side computation
        have = {_t_key_of(a) for a in req if _t_record_kind(a) == "index"}
        req = req + tuple(a for a in index_records(shape.requires + stated_requirements(side_steps))
                          if _t_key_of(a) not in have)
        common["requires"] = req
    if reg is not None:
        # the chain's registry hypotheses against THE goal's registry — the
        # same judgment a citation makes (K-SAG F25-4, K2 K-2): a chain whose
        # steps relied on declarations this registry does not make (a chain
        # carried from another registry) is no proof here
        from jacopy.proof.theorems import unmet_registry_reasons

        unmet_why = unmet_registry_reasons(_own_registry_facts(steps), reg)
        if unmet_why:
            return ProofResult(
                status="RESIDUAL", residual=residual if residual is not None else _difference(lhs, rhs),
                reason="the chain relies on registry declarations the goal's registry does not make: "
                       + "; ".join(unmet_why), **common)
    if not unverified:
        # THE third verdict of an inverse (K-SAG F26-MEK item 5d; Oğuzhan, 2026-12-06): a chain that reaches the goal
        # only under ``b ≠ 0`` for a COMPOUND base no judge showed nonzero (nor zero: that refused the goal above) is
        # no CLOSED proof — the base may be a zero no judge shows (a Jacobi sum). RESIDUAL, with the conditions it
        # closes under; with or without the proving engine (an engineless entry included: K2)
        # the same verdict for a condition on a whole FAMILY (a power under binders of a variable it carries, whose
        # members no judge read one by one) and for a condition about an index name the goal does not leave free
        # that was judged at no standing (K-SAG F26 round 10e; Oğuzhan's decisions K1, K2 of 2026-12-07)
        from jacopy.proof.kernel.power_domain import family_power, negative_exponent

        compound = compound_base_conditions(req, reg)
        loose = tuple((a, p) for a, p in unplaced if negative_exponent(p, reg))
        if compound or loose:
            from jacopy.core.numeral import written

            bases = "; ".join(dict.fromkeys(written(b) for _, b in compound if family_power(b) is None))
            families = "; ".join(dict.fromkeys(written(b) for _, b in compound if family_power(b) is not None))
            names = "; ".join(dict.fromkeys(written(p.base) for _, p in loose))
            only_if = []
            if bases:
                only_if.append(f"{bases} is nonzero, and no judge shows that compound base nonzero (nor zero)")
            if families:
                only_if.append(f"every member of {families} is defined, and no judge read the members one by one")
            if names:
                only_if.append(f"{names} is nonzero for every value of an index name the goal does not leave free, "
                               "and the chain does not show the power where it stands")
            return ProofResult(
                status="RESIDUAL", residual=residual if residual is not None else _difference(lhs, rhs),
                reason=f"the chain reaches the goal only if {'; and only if '.join(only_if)}: the goal closes if the "
                       "conditions below hold",
                closes_if=tuple(dict.fromkeys(a for a, _ in compound + loose)), **common)
    token = _SEAL.set(goal)
    try:
        if unverified:
            names = "; ".join(unverified[:4]) + (f"; … ({len(unverified)} records)" if len(unverified) > 4 else "")
            result = ProofResult(status="UNVERIFIED", residual=None,
                                 reason=f"the chain cannot be replayed (not a proof): {names}", **common)
        else:
            result = ProofResult(status="CLOSED", residual=None, reason=reason, **common)
    finally:
        _SEAL.reset(token)
    # the model oracle falsifies every claim that reaches its goal — CLOSED, and UNVERIFIED too (an
    # unreplayable chain is exactly where a falsifier helps)
    kw = {"source": "certify"}
    kw.update(oracle_kw or {})
    on_closed(lhs, rhs, registry=reg, engine=engine, requires=result.requires, mode=oracle, chain=chain, **kw)
    return result


def certified_chain(strategy, lhs: Expr, rhs: Expr, *, registry=None, engine=None, what: Optional[str] = None,
                    **kwargs) -> ProofChain:
    """THE way library code obtains a sub-chain it EMBEDS (as children of a
    step, as a :class:`~jacopy.proof.theorems.Theorem`'s proof, as legs of a
    larger transcript; K-SAG F25-4, KS-5): ``strategy`` PROPOSES the chain
    for ``lhs = rhs``, THE kernel judges it (:func:`certified_premise`), and
    only a certified transcript is returned — a CLOSED one, or an UNVERIFIED
    one that replays into its goal (its records ride along). Anything else
    raises :class:`~jacopy.errors.ProofFailure`, exactly as the strategy's
    own refusal does, so the embedding is never made over a chain the kernel
    did not check."""
    chain = strategy.prove(lhs, rhs, registry=registry, engine=engine, **kwargs)
    return certified_premise(Goal(lhs, rhs), chain, registry=registry, engine=engine,
                             what=what or f"the {type(strategy).__name__} sub-proof")


def _own_registry_facts(steps):
    """The registry answers the chain's OWN steps relied on (children
    included) — the hypotheses it states about its goal's registry. The
    derivation under a theorem-tagged step (a cited record's proof, a
    theorem rule's foundational sub-proof) is NOT walked: it ran in the
    record's own registry (often a private one holding fresh helper
    symbols), and it is the record's business — judged at its citation
    (:func:`jacopy.proof.theorems.check_citation`), exactly as
    :func:`jacopy.proof.replay.unaccountable_steps` leaves a citation's
    sub-proof to the cited record."""
    from jacopy.proof.registry_facts import RegistryFact

    out: dict = {}

    def walk(seq):
        for s in seq:
            for f in getattr(s, "registry_facts", ()) or ():
                if type(f) is RegistryFact:
                    out.setdefault(f, None)
            if s.provenance_tag != "theorem":
                walk(s.children)

    walk(steps)
    return tuple(out)


def certified_premise(goal: Goal, chain, *, registry=FROM_CONTEXT, engine=None, what: str = "the sub-proof"):
    """THE kernel's verdict on a PREMISE of a composite inference (K-SAG
    F25-4, K4X-A S-1): a strategy that concludes from sub-proofs
    (:class:`~jacopy.proof.strategies.AgreementOnGenerators`: ``lhs(g) =
    rhs(g)`` for every generator) hands each proposed sub-chain to
    :func:`certify` before it attaches it under a step it produces. The
    top-level replay sees only the conclusion; the premises are judged
    here, by the same kernel — never taken from the proposer's word.

    Returns the certified transcript (the gate step included) to attach:
    a ``CLOSED`` premise, or an ``UNVERIFIED`` one whose chain replays into
    the premise (its unverifying records live on its own steps, and the
    conclusion's classification walks them: the conclusion is
    ``UNVERIFIED`` too). Anything else — a premise the gate refuses, a
    chain that ends elsewhere, an empty chain for a non-trivial premise,
    a chain that does not replay into it, not a :class:`ProofChain` —
    raises :class:`~jacopy.errors.ProofFailure` naming ``what``."""
    from jacopy.errors import ProofFailure

    residual = _difference(goal.lhs, goal.rhs)
    if not isinstance(chain, ProofChain):
        raise ProofFailure(f"RESIDUAL: {what} is not a ProofChain (got {type(chain).__name__})", residual=residual)
    verdict = certify(goal, chain, registry=registry, engine=engine, oracle_kw={"source": "premise"})
    if verdict.status == "CLOSED":
        return verdict.chain
    if verdict.status == "UNVERIFIED" and chain_shape(goal.lhs, goal.rhs, verdict.chain.steps).ok:
        return verdict.chain
    raise ProofFailure(
        f"{verdict.status}: {what} does not establish {goal}: {verdict.reason or 'the chain does not reach it'}",
        residual=verdict.residual if verdict.residual is not None else residual,
    )


# ------------------------------------------------------------------ #
# the package provers: declared verdicts (the UNVERIFIED census)      #
# ------------------------------------------------------------------ #

def negated_chain(lhs: Expr, chain: ProofChain, registry=None):
    """``(−lhs simplified, chain)`` from a chain proving ``lhs = 0``: the
    recorded simplification ``−lhs → (−lhs simplified)`` read backwards,
    the given steps inside the negation, then the recorded ``−0 → 0`` — a
    replayable record of ``−lhs = 0`` (the provers' "negate both sides"
    instances; K-SAG F25 round 2: no hand-written step)."""
    from jacopy.errors import ProofFailure
    from jacopy.proof.expansion import ExpansionEngine
    from jacopy.proof.normalize import normalize

    def simplified(expr):
        nf = normalize(ExpansionEngine([], registry=registry), expr, registry, rounds=4, passes=("simplify",), record=True,
                       whole_steps=True)
        nf.require("negated record")
        return nf.expr, list(nf.chain)

    neg_lhs, down = simplified(Neg(lhs))
    zero, tail = simplified(Neg(Integer(0)))
    if not _same(zero, Integer(0)):  # pragma: no cover - the canonical form of −0
        raise ProofFailure("negated record: −0 does not simplify to 0")
    return neg_lhs, ProofChain([_reversed_step(s) for s in reversed(down)] + list(chain.steps) + tail)


#: census mismatches of the library provers: ``(module, qualname, what, goal text)`` —
#: an UNVERIFIED verdict returned by a prover that does not declare
#: ``unverified``. The test suite asserts it stays empty (tests/conftest.py).
CENSUS_MISMATCHES: List[tuple] = []
#: the depth of library provers running (only the OUTERMOST one's verdict is
#: the census entry: a helper prover called by another builder is part of
#: that builder's argument)
_PROVER_DEPTH = contextvars.ContextVar("jacopy_prover_depth", default=0)


def prover(*, unverified: Optional[str] = None):
    """Mark a library theorem builder (``prove_*``): it builds its goal,
    has THE proof entry or THE kernel decide, and returns the
    :class:`ProofResult` (or a tuple of them, one per component claim;
    K-SAG F25 round 2, "prove_* builders: convert, do not remove").
    ``unverified`` states WHY the builder's chain cannot be replayed yet (a
    narrative / hand-built argument the engine does not derive): the
    builder returns ``UNVERIFIED``. The declarations are THE census of
    UNVERIFIED builders (:data:`CENSUS_MISMATCHES`): an undeclared builder
    returning UNVERIFIED is a mismatch (unless the caller supplied the
    engine — its citations are the caller's); only the OUTERMOST builder of
    a call is judged (a builder called by another is part of its argument).
    A declaration is an upper bound: a declared builder may still return
    CLOSED on an instance its narrative step is not needed for (a degenerate
    argument). ``fn.unverified_reason`` is the declaration."""
    if unverified is not None and (not isinstance(unverified, str) or not unverified.strip()):
        raise ValueError("prover(unverified=...) takes the reason the chain cannot be replayed (a non-empty str)")

    def decorate(fn):
        import functools

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            depth = _PROVER_DEPTH.get()
            token = _PROVER_DEPTH.set(depth + 1)
            try:
                out = fn(*args, **kwargs)
            finally:
                _PROVER_DEPTH.reset(token)
            if depth:
                return out  # nested: the outermost builder's verdict is the census entry
            results = out if isinstance(out, tuple) else (out,)
            # a caller-supplied engine's rules and citations are the caller's
            # (an allow_legacy citation there makes the verdict UNVERIFIED,
            # not the builder's argument)
            callers_engine = kwargs.get("engine") is not None
            for r in results:
                if not isinstance(r, ProofResult) or len(CENSUS_MISMATCHES) >= 256:
                    continue
                if r.status == "UNVERIFIED" and unverified is None and not callers_engine:
                    CENSUS_MISMATCHES.append((fn.__module__, fn.__qualname__, "undeclared UNVERIFIED", str(r.goal)[:160]))
            return out

        wrapper.__jacopy_prover__ = True
        wrapper.unverified_reason = unverified
        return wrapper

    return decorate


#: the proof methods :func:`prove` accepts by name
METHODS = ("expand", "search")


@_typing_run
def prove(
    lhs: Expr,
    rhs: Expr = Integer(0),
    *,
    engine=None,
    method="expand",
    prefer: Optional[str] = None,
    oracle: Optional[str] = None,
    registry=None,
    max_steps: int = 1024,
    generality: str = "generic-function",
    owner=None,
    simplify_normal_forms: bool = True,
) -> "ProofResult":
    """THE proof entry (K-SAG F25 round 2, "one prove, one kernel"): try
    to prove ``lhs = rhs`` and return a :class:`ProofResult` — always,
    never a bare chain and never a raise for a goal that does not close
    (its transcript is ``result.chain``). A side may be a plain ``int`` or
    ``fractions.Fraction`` (``prove(f - f, 0)``): it is the library's number
    (:func:`goal_side`); a ``bool``, a ``float`` or a ``str`` is a ``TypeError``.

    ``method`` chooses who PROPOSES the chain; THE kernel
    (:func:`certify`) decides:

    * ``"expand"`` (default) — normalize both sides with ``engine``
      through THE pipeline every entry shares (expansion and the product
      rule to their fixpoint, then the algebraic simplifier unless
      ``simplify_normal_forms=False``) and compare; two normal forms whose
      difference cancels under the canonical form close too. The chain
      runs ``lhs → normal form ← rhs``.
    * ``"search"`` — :class:`~jacopy.proof.search.SearchStrategy` with the
      scorer ``prefer`` (``"shortest"`` default, ``"readable"``,
      ``"elementary"``; :data:`~jacopy.proof.search.SCORERS`): an optimal
      proof among the rule orders within its budget. Search options:
      pass ``method=SearchStrategy(prefer=…, max_depth=…)``.
    * a :class:`~jacopy.proof.strategies.Strategy` instance — its chain
      (``ExpandAndSimplify()``, ``AgreementOnGenerators(algebra)``,
      ``PortfolioStrategy([...])``, a caller's own subclass …).

    ``prefer`` applies to ``method="search"`` only (anything else is a
    ``ValueError``). ``engine`` defaults to
    :func:`~jacopy.proof.expansion.default_engine` for ``registry``.
    ``oracle`` overrides ``JACOPY_ORACLE`` for this call (model-oracle
    falsifier on CLOSED results; default off, :mod:`jacopy.oracle`).

    Statuses: ``INVALID`` (ill-typed goal, nothing run), ``RESIDUAL``
    (untyped goal, or the surviving difference; a CALLER's rule or
    strategy that raised is a RESIDUAL with its reason, never an escaped
    exception), ``BUDGET`` (``max_steps`` ran out; the search's label
    budget ran out before it found a proof), ``UNVERIFIED`` (the proposed chain reaches the goal but
    cannot be replayed), ``CLOSED``, and ``ERROR``: the library's own code
    raised while the proof ran (a rule of the library, the model oracle's
    strict refutation …) — no verdict; ``result.error`` names the
    exception (:func:`engine_failure`, :func:`with_incidents`). The
    caller's interrupt (a time limit, ``KeyboardInterrupt``) is re-raised."""
    from jacopy.oracle.hook import oracle_mode
    from jacopy.proof.kernel.form_agreement import with_form_agreement
    from jacopy.proof.strategies import Strategy

    goal = Goal(lhs, rhs)
    lhs, rhs = goal.lhs, goal.rhs  # a plain int / Fraction side is the library's number from here on (mk-40)
    if isinstance(method, Strategy):
        strategy = method
    elif method in METHODS:
        strategy = None
    else:
        raise ValueError(f"method must be one of {METHODS} or a Strategy instance, got {method!r}")
    if prefer is not None and method != "search":
        raise ValueError("prefer chooses the search's scorer: it applies to method='search' only "
                         "(pass method='search', prefer=…; or method=SearchStrategy(prefer=…))")
    if engine is None:
        from jacopy.proof.expansion import default_engine

        engine = default_engine(registry=registry)
    elif registry is None and isinstance(getattr(engine, "registry", None), PropertyRegistry):
        # no registry given: the engine's registry is the proof's context (its
        # rules read it) — the gate, the kernel and the rules judge the goal in
        # ONE registry, so a goal is not judged twice by the same engine
        # (K-SAG F25-5 P, F25G4 T2a K-3)
        registry = engine.registry
    # THE gate before anything runs (the kernel asks it again on the
    # proposed chain: one function, one answer — its definedness judgment is
    # THE library's, never this entry's engine: one verdict for every method)
    with track_reads() as gate_log:
        gate = entry_gate(lhs, rhs, registry, strategy=strategy, engine=engine)
    if gate is not None:
        status, reason = gate
        # an early exit names the opaque nodes too (whatever the status; MERGE-F26-OC fix round 1, KC M-2)
        if status == "INVALID":
            # a refusal that rests on a premise states it (K-SAG F26-MEK item 5d, K3)
            return with_opaque_nodes(ProofResult.invalid(goal, reason, generality=generality, owner=owner,
                                                         requires=gate_requires(reason)), lhs, rhs)
        # an untyped goal does not run: it cannot close (K-SAG F25, D1); its reason names the conflicting
        # declarations and the failed caller predicates as every RESIDUAL of prove does (gate r3, K1 K-4)
        return with_opaque_nodes(with_order_conflicts(ProofResult(
            goal=goal, status="RESIDUAL", residual=_difference(lhs, rhs), reason=reason,
            chain=ProofChain([]), budget=Budget(0, max_steps), generality=generality, owner=owner),
            lhs, rhs, registry), lhs, rhs)
    gate_step = gate_declarations_step(lhs, gate_log)
    from jacopy.proof.expansion import rule_incidents

    with registry_context(registry), oracle_mode(oracle), rule_incidents() as incidents:
        try:
            if method == "expand":
                result = _prove(engine, goal, lhs, rhs, registry, max_steps, generality, owner,
                                simplify_normal_forms, oracle, gate_step=gate_step)
                result = with_form_agreement(result, goal, engine, registry, max_steps, generality, owner, oracle)
            else:
                if strategy is None:
                    from jacopy.proof.search import SearchStrategy

                    strategy = SearchStrategy(prefer=prefer or "shortest")
                result = _prove_by(strategy, goal, registry, engine, max_steps, generality, owner, oracle)
        except Exception as exc:  # noqa: BLE001 - THE engine boundary: what raised is named, never a residual
            inner = strategy_cause(exc)
            if caller_interrupt(inner):
                raise inner  # the caller's interrupt reaches the caller (K-SAG F26 core round, caller-interrupt)
            kw = {"generality": generality, "owner": owner, "max_steps": max_steps}
            # a caller's code that raised: THE named boundary, as certify and show_equal report it (a strategy's
            # boundary converts what its prove raised into ProofFailure: the exception it carries is judged);
            # the library's own exception: ERROR (engine_failure; K-SAG F26 core round, mk-A2)
            result = caller_code_failure(goal, inner, **kw) if raised_in_callers_code(inner) else \
                engine_failure(goal, exc, **kw)
            if inner is exc and result.status == "RESIDUAL":
                result = _search_budget(result, strategy, exc)
    return with_opaque_nodes(with_order_conflicts(with_incidents(result, incidents), lhs, rhs, registry), lhs, rhs)


def _search_budget(result: "ProofResult", strategy, exc) -> "ProofResult":
    """A library search that gave up BECAUSE its label budget ran out (its ``last_stats["budget_exhausted"]``)
    is ``BUDGET``, not ``RESIDUAL`` (K-SAG F26 core round, mk-A4): the search stopped before it finished. A
    search that explored every state its depth allows and found no proof stays ``RESIDUAL``."""
    import dataclasses

    from jacopy.errors import ProofFailure  # noqa: WPS433
    from jacopy.proof.search import SearchStrategy  # noqa: WPS433

    if not isinstance(strategy, SearchStrategy) or not isinstance(exc, ProofFailure):
        return result
    stats = getattr(strategy, "last_stats", None)
    if not isinstance(stats, dict) or stats.get("budget_exhausted") is not True:
        return result
    created = stats.get("labels_created")
    return dataclasses.replace(
        result, status="BUDGET", budget=dataclasses.replace(result.budget, exhausted=True),
        reason=f"the search's label budget ran out ({created} labels): {result.reason}")


def documented_refusal(exc: BaseException) -> bool:
    """Is ``exc`` one of the library's DOCUMENTED refusals about the caller's declarations or the size of the
    goal — not a failure of the library (K-SAG F26 core round, mk-A2)? Such an exception keeps the verdict it
    had, a ``RESIDUAL`` naming it, as each class's own contract says: two declarations that contradict each
    other (:class:`~jacopy.errors.ConflictingDeclarationError`: "a goal that needs them stays open on this
    named contradiction"; the slot kinds of :class:`~jacopy.errors.MultiEvalSlotError`, a
    :class:`~jacopy.errors.ScalarContractError` declaration), a declaration key outside the vocabulary
    (:class:`~jacopy.errors.UnknownDeclarationError`), two structures under one name
    (:class:`~jacopy.errors.AmbiguousOwnerError`), a factor with no grading
    (:class:`~jacopy.errors.UngradedFactorError`), a goal nested beyond the recursion limit
    (``RecursionError``, :class:`~jacopy.errors.ExpressionDepthError`: "the proof entries report such a goal
    RESIDUAL"). Every other exception of the library's own code is ``ERROR``."""
    from jacopy.errors import (  # noqa: WPS433
        AmbiguousOwnerError, ConflictingDeclarationError, MultiEvalSlotError, ScalarContractError,
        UngradedFactorError, UnknownDeclarationError)

    return isinstance(exc, (RecursionError, ConflictingDeclarationError, MultiEvalSlotError, ScalarContractError,
                            UnknownDeclarationError, AmbiguousOwnerError, UngradedFactorError))


def strategy_cause(exc: BaseException) -> BaseException:
    """The exception a strategy's boundary (:func:`jacopy.proof.strategies.gated_prove`: "a strategy raises
    only ProofFailure") converted into the :class:`~jacopy.errors.ProofFailure` ``exc`` — its ``__cause__`` —
    else ``exc`` itself. A strategy that gave up raises a ProofFailure of its own, without such a cause."""
    from jacopy.errors import ProofFailure  # noqa: WPS433

    cause = getattr(exc, "__cause__", None)
    if isinstance(exc, ProofFailure) and isinstance(cause, BaseException) and not isinstance(cause, ProofFailure):
        return cause
    return exc


def incidents_text(incidents) -> str:
    """The engine boundary's events, for a verdict's reason."""
    if not incidents:
        return ""
    names = []
    for name, exc in incidents:
        item = f"{name} ({type(exc).__name__}: {str(exc).splitlines()[0][:120] if str(exc) else ''})"
        if item not in names:
            names.append(item)
    shown = "; ".join(names[:3]) + (f"; … ({len(names)} rules)" if len(names) > 3 else "")
    return f"rules that raised and were not applied: {shown}"


def with_incidents(result: "ProofResult", incidents) -> "ProofResult":
    """``result`` with the engine boundary's events added to the reason of
    a goal that did not close (a rule that raised was not applied — that
    may be why). A CLOSED / UNVERIFIED verdict is the kernel's and stays.
    A RESIDUAL one of whose rules raised in the LIBRARY's own code (not a
    caller's rule, :func:`raised_in_callers_code`) is ``ERROR``: the
    surviving difference may be the library's failure, not the goal's
    (K-SAG F26 core round, mk-A2); the first such exception is its
    ``error``."""
    import dataclasses

    text = incidents_text(incidents)
    if not text or result.status not in ("RESIDUAL", "BUDGET"):
        return result
    reason = (result.reason + "; " if result.reason else "") + text
    if result.status == "RESIDUAL":
        raised = next((exc for _, exc in incidents
                       if not raised_in_callers_code(exc) and not documented_refusal(exc)), None)
        if raised is not None:
            name = next(n for n, exc in incidents if exc is raised)
            return dataclasses.replace(
                result, status="ERROR", error=RaisedError.of(raised), closes_if=(),
                reason=f"the library raised {_exc_text(raised)} in the rule {name}, which was not applied; "
                       f"the difference that survived is no verdict ({reason})")
    return dataclasses.replace(result, reason=reason)


def with_order_conflicts(result: "ProofResult", lhs, rhs, registry) -> "ProofResult":
    """``result`` with the goal's CONFLICTING DECLARATIONS named in the reason
    of a goal that did not close, each with the declarations that conflict:
    a factor declared both a function (``Graded(0)``) and ``NonCommuting``, a
    numeral declared of a non-zero degree, is never moved past another
    factor — neither declaration is silently chosen
    (:func:`jacopy.central.calculus.scalars.order_conflicts`, the judgment
    :func:`~jacopy.central.calculus.scalars.scalar_split` asks; K-SAG F25-3,
    F25G2 T2a M-1). A CLOSED / UNVERIFIED / INVALID verdict stays."""
    import dataclasses

    if result.status not in ("RESIDUAL", "BUDGET"):
        return result
    from jacopy.central.calculus.scalars import order_conflicts  # noqa: WPS433

    reg = _context_registry(registry)
    named = {}
    for side in (lhs, rhs):
        for s, why in order_conflicts(side, reg):
            named.setdefault(s._repr_inner(), why)
    texts = []
    if named:
        # each factor with the declarations that conflict
        texts.append("conflicting declarations: " + ", ".join(f"{n} ({why})" for n, why in named.items())
                     + "; such a factor is never moved past another one")
    failed = predicate_failures_text(lhs, rhs, reg)
    if failed:
        texts.append(failed)
    if not texts:
        return result
    text = "; ".join(texts)
    return dataclasses.replace(result, reason=(result.reason + "; " if result.reason else "") + text)


def predicate_failures_text(lhs, rhs, registry) -> str:
    """The nodes of the goal on which a CALLER's predicate declaration raised
    (read there as not matching: its declaration is not used for the node;
    K-SAG F26-T T0 gate r2 ruling 3, gate r3 K1 K-4), named for the reason of
    a goal that did not close, where it may be why. ``""`` when none."""
    if registry is None:
        return ""
    from jacopy.core.fields import iter_identity_nodes
    from jacopy.errors import JacoPyValueError

    texts = []
    for side in (lhs, rhs):
        if not isinstance(side, Expr):
            continue
        try:
            nodes = list(iter_identity_nodes(side))
        except JacoPyValueError:
            continue
        for n in nodes:
            texts.extend(f"{n._repr_inner()} (the predicate declaring {prop} raised {exc})"
                         for prop, exc in registry.predicate_failures(n))
    if not texts:
        return ""
    items = sorted(set(texts))  # the report's texts, each once (never a key of an expression)
    shown = ", ".join(items[:4]) + (f", … ({len(items)} in all)" if len(items) > 4 else "")
    return f"caller predicates that failed and were read as not matching: {shown}"


#: the key tag of the record a node of an OPAQUE identity adds to ``requires`` (MERGE-F26-OC)
OPAQUE_CALLER_TAG = "caller-opaque"


def opaque_node_records(lhs, rhs, existing=()) -> tuple:
    """One ``caller`` record per distinct node of the goal whose class
    overrides the library identity protocol (an OPAQUE identity,
    :func:`jacopy.core.trust.opaque_identity`; K-SAG F26 C, lead decision at
    MERGE-F26-OC), not already among ``existing``: the library treated it as
    an opaque operand and did not check its own semantics. A node of a
    library identity (an honest caller subclass included: its proof rests on
    the inherited type) adds nothing. THE kernel (:func:`certify`) adds them
    to a CLOSED / UNVERIFIED result, :func:`with_opaque_nodes` to the others."""
    from jacopy.core.fields import iter_identity_nodes
    from jacopy.core.trust import identity_key, opaque_identity_reads

    from jacopy.errors import JacoPyValueError

    have = {a.key for a in existing if isinstance(a.key, tuple) and a.key[:1] == (OPAQUE_CALLER_TAG,)}
    added = []
    for side in (lhs, rhs):
        if not isinstance(side, Expr):
            continue
        try:
            nodes = list(iter_identity_nodes(side))
        except JacoPyValueError:
            # a goal nested beyond the identity walk's depth limit: the gate already reported it (it cannot
            # close), and its nodes are not walked here either (MERGE-F26-OC fix round 1, the early exits)
            continue
        for n in nodes:
            names = opaque_identity_reads(n)  # () for a node of a library identity: no record (not a zero)
            key = (OPAQUE_CALLER_TAG, identity_key(n)) if names else None
            if names and key not in have:
                have.add(key)
                added.append(Assumption(
                    "caller",
                    f"caller's class {type(n).__name__} overrides the library identity protocol "
                    f"({', '.join(names)}); the node is treated as an opaque operand and its own semantics "
                    "are not checked",
                    example=n, key=key))
    return tuple(added)


def with_opaque_nodes(result: "ProofResult", lhs, rhs) -> "ProofResult":
    """``result`` with :func:`opaque_node_records`, whatever its status: a
    sealed (CLOSED / UNVERIFIED) result carries them from the kernel
    already."""
    import dataclasses

    if result.status in ("CLOSED", "UNVERIFIED"):
        return result
    added = opaque_node_records(lhs, rhs, result.requires)
    if not added:
        return result
    return dataclasses.replace(result, requires=tuple(result.requires) + added)


def engine_failure(goal: Goal, exc: BaseException, *, generality="generic-function", owner=None, max_steps=None):
    """THE engine boundary's verdict on an exception raised while a proof
    ran (K-SAG F25 round 2, item 5): never CLOSED, never an escaped
    exception. An exhausted normalization or expansion
    (:class:`~jacopy.errors.NormalizationBudgetExceeded`,
    :class:`~jacopy.errors.ExpansionBudgetExceeded`) is ``BUDGET``; a
    strategy that gave up (:class:`~jacopy.errors.ProofFailure` of its own)
    leaves its residual and its message, a ``RESIDUAL``; an exception a
    CALLER's code raised (:func:`raised_in_callers_code`: a caller's rule,
    node class, strategy) is a ``RESIDUAL`` stating it, and so is a
    documented refusal about the caller's declarations or the goal's depth
    (:func:`documented_refusal`). Any other exception
    — raised in the library's own code: a rule that could not build its
    result, a constructor that refused a rewritten node, the model oracle's
    strict refutation of a closure (``OracleDisagreement``) — is ``ERROR``
    (K-SAG F26 core round, mk-A2): no verdict, the exception named in
    ``reason`` and ``error``. An exception the strategy boundary converted
    into ``ProofFailure`` (:func:`strategy_cause`) is judged as itself. The
    caller's interrupt (:func:`~jacopy.proof.expansion.caller_interrupt`: a
    time limit, ``KeyboardInterrupt``, a caller's signal handler) is no
    verdict: it is re-raised."""
    from jacopy.errors import ExpansionBudgetExceeded, ProofFailure
    from jacopy.oracle.hook import OracleDisagreement
    from jacopy.proof.normalize import NormalizationBudgetExceeded

    inner = strategy_cause(exc)
    if caller_interrupt(inner):
        raise inner
    residual = getattr(exc, "residual", None)
    if not isinstance(residual, Expr):
        residual = _difference(goal.lhs, goal.rhs)
    budget = (NormalizationBudgetExceeded, ExpansionBudgetExceeded)
    common = dict(goal=goal, chain=ProofChain([]), generality=generality, owner=owner)
    if isinstance(exc, budget) or isinstance(inner, budget):
        reason = str(exc).split("\n\n")[0][:600]
        return ProofResult(status="BUDGET", residual=residual, reason=reason, budget=Budget(0, max_steps, True),
                           **common)
    if inner is exc and isinstance(exc, ProofFailure):
        return ProofResult(status="RESIDUAL", residual=residual, reason=str(exc).split("\n\n")[0][:600],
                           budget=Budget(0, max_steps), **common)
    text = str(inner).splitlines()[0][:300] if str(inner) else ""
    if raised_in_callers_code(inner) or documented_refusal(inner):
        # a caller's rule whose rewrite the library refused: the engine's message names the rule and the type it
        # returned (expansion.callers_rewrite)
        return ProofResult(status="RESIDUAL", residual=residual, budget=Budget(0, max_steps),
                           reason=f"the engine raised {type(inner).__name__}: {text}", **common)
    if isinstance(inner, OracleDisagreement):
        # the model oracle refuted the closure in strict mode: named as such, never "did not close"
        reason = f"the model oracle refuted the closure (oracle='strict'): {type(inner).__name__}: {text}"
    else:
        reason = f"the library raised {type(inner).__name__}: {text}"
    return ProofResult(status="ERROR", reason=reason, error=RaisedError.of(inner), budget=Budget(0, max_steps),
                       **common)


def _accepts(method, name: str) -> bool:
    import inspect

    try:
        return name in inspect.signature(method).parameters
    except (TypeError, ValueError):
        return False


def _prove_by(strategy, goal, registry, engine, max_steps, generality, owner, oracle):
    """A strategy PROPOSES the chain; THE kernel decides. A strategy that
    gives up raises; :func:`prove`'s engine boundary
    (:func:`engine_failure`) turns that into its residual."""
    kwargs = {}
    if _accepts(strategy.prove, "max_steps"):
        kwargs["max_steps"] = max_steps  # the strategy's own step budget (ExpandAndSimplify)
    chain = strategy.prove(goal.lhs, goal.rhs, registry=registry, engine=engine, **kwargs)
    if not isinstance(chain, ProofChain):
        from jacopy.core.trust import is_library_class  # noqa: WPS433

        text = f"{type(strategy).__name__}.prove must return a ProofChain, got {type(chain).__name__}"
        if is_library_class(type(strategy)):
            raise TypeError(text)  # the library's own strategy: a library bug (ERROR)
        # a caller's strategy that proposes no chain: the caller's code failed, a RESIDUAL naming it, as an
        # exception the caller's strategy raised is (K-SAG F26 core fix 1, the caller's returned value)
        return ProofResult(goal=goal, status="RESIDUAL", residual=_difference(goal.lhs, goal.rhs),
                           reason=f"the caller's strategy proposed no chain: {text}", chain=ProofChain([]),
                           budget=Budget(0, max_steps), generality=generality, owner=owner)
    # no max_steps on the kernel's record: the bound above is the strategy's own (ExpandAndSimplify reads it per
    # expansion pass), not a count of the proposed chain's steps (Budget; K-SAG F26 core round, mk-A3)
    return certify(goal, chain, registry=registry, generality=generality, owner=owner,
                   oracle=oracle, engine=engine, oracle_kw={"source": f"prove:{type(strategy).__name__}"})


def _is_user_fact(f) -> bool:
    """A declaration the gate passes on: the caller's (a caller-class
    attribute, an assumption its input fixes) or a structure's
    (:func:`jacopy.core.trust.rely_on`)."""
    from jacopy.core.trust import UserDeclaration  # noqa: WPS433

    return type(f) is UserDeclaration or is_structure_declaration(f)


def _plain_payload(value) -> bool:
    """Is ``value`` (a field of a declaration's payload) plain data whose hash runs no caller code: ``None``,
    a ``bool`` / ``int`` / ``str``, a :class:`~jacopy.core.symbolic_degree.Degree` of named monomials, or a
    tuple of such?"""
    from jacopy.core.symbolic_degree import Degree  # noqa: WPS433

    t = type(value)
    if value is None or t is bool or t is int or t is str:
        return True
    if t is tuple:
        return all(_plain_payload(v) for v in value)
    if t is Degree:
        return all(type(c) is int and type(m) is tuple
                   and all(type(p) is tuple and len(p) == 2 and type(p[0]) is str and type(p[1]) is int for p in m)
                   for m, c in value._terms)
    return False


def _library_read(entry) -> bool:
    """Is ``entry`` a registry read (the registry's own entry shape) whose
    conversion to a :class:`~jacopy.proof.registry_facts.RegistryFact` runs
    no caller code and raises nothing — a subject KNOWN to be a pure library
    tree (no walk is run here), a library property class, and no visible
    property or a library one with a plain payload (K-SAG F26 speed phase 1,
    item 1)? Such a read only ever becomes a ``RegistryFact``, which
    :func:`_is_user_fact` never passes on, so the gate steps skip it. Any
    other entry is converted as before (a caller's accessor or ``__hash__``
    may run there)."""
    from jacopy.central.objects.kind import declaration_payload  # noqa: WPS433
    from jacopy.core.registry import RAW_READ  # noqa: WPS433
    from jacopy.core.trust import _known_pure, is_library_class  # noqa: WPS433

    if type(entry) is not tuple:
        return False
    if len(entry) == 4:
        if type(entry[3]) is not str or entry[3] != RAW_READ:
            return False
    elif len(entry) != 3:
        return False
    subject, prop_cls, visible = entry[:3]
    if not (isinstance(prop_cls, type) and is_library_class(prop_cls)):
        return False
    if not (is_library_class(type(subject)) and _known_pure(subject)):
        return False
    if visible is None:
        return True
    return is_library_class(type(visible)) and all(_plain_payload(v) for _, v in declaration_payload(visible))


def _passed_on_declarations(log) -> tuple:
    """The declarations of ``log`` a gate step passes on (:func:`_is_user_fact`), in first-seen order:
    ``tuple(f for f in facts_from_log(log) if _is_user_fact(f))``, the library reads that could only
    become registry facts left unconverted (:func:`_library_read`; asked once per entry object, the log
    holding it meanwhile)."""
    known: dict = {}
    kept = []
    for entry in log:
        skip = known.get(id(entry))
        if skip is None:
            skip = known[id(entry)] = _library_read(entry)
        if not skip:
            kept.append(entry)
    return tuple(f for f in facts_from_log(kept) if _is_user_fact(f))


def gate_declarations_step(start: Expr, gate_log) -> Optional[ProofStep]:
    """THE gate step (K-SAG F25-R, MERGE25 §8.1): the caller-class
    declarations the prove gate (:func:`goal_gate`) typed the goal by — read
    in ``gate_log`` (a :func:`~jacopy.core.registry.track_reads` log) — as
    a library step ``start → start`` that changes nothing and carries them
    as its registry facts. THE kernel (:func:`certify`) puts it first in
    every transcript it seals, so the ONE place requirements are derived
    from a chain (:func:`_classify`) records them. The gate itself states
    no fact; it passes on the declaration it read. ``None`` when the gate
    read none. An identity holds for every value of the index names it
    mentions, and the step says so (:func:`~jacopy.proof.registry_facts.schema_records`):
    without the record every claim sealed through it would read as a fact
    about those names."""
    facts = _passed_on_declarations(gate_log)
    if not facts:
        return None
    whose = ("the caller's", "the caller-class") if not all(is_structure_declaration(f) for f in facts) \
        else ("a structure's", "the structure")
    return _mint(ProofStep(
        start, start, rule=f"prove gate: the goal is typed by {whose[0]} declarations",
        justification=f"{whose[1]} declarations the typing gate read (recorded, not used to rewrite)",
        key=("pass", "gate"), registry_facts=facts + schema_records(start, start),
    ))


STEP_DEFINEDNESS_KEY = ("pass", "step-definedness")


def step_definedness(steps: Sequence[ProofStep], registry, *, engine=None, goal=None, stood: Optional[dict] = None):
    """THE definedness of a chain's intermediate objects (K-SAG F25-6 pilot
    P1, design section 5): every non-natural power at the ends (``before``,
    ``after``) of every step — children and side steps included — is judged
    like the goal's (:func:`~jacopy.proof.kernel.power_domain.power_conditions`,
    FULL mode: THE library normal form of the base; a power under binders of
    a variable it carries is judged at its members). A CONDITIONAL verdict is
    recorded as a caller assumption into the current reads log (the caller
    wraps the call in :func:`~jacopy.core.registry.track_reads`, so the
    conditions become :func:`step_conditions_step`); the first UNDEFINED or
    UNRECOGNIZED power is returned as ``(step index, power, verdict)`` — the
    chain passes through no object, the result is RESIDUAL (not INVALID: the
    goal may hold; Oğuzhan's defined-object rule). An untyped or ill-typed
    base is the typing's business (the gate's), not reported here.
    ``engine`` (THE kernel's: the engine of the chain) is asked too before a
    ``b ≠ 0`` / ``b > 0`` condition is recorded (:func:`engine_zero`, K-SAG
    F26-MEK item 5, K5-m): a base it proves zero is UNDEFINED
    (``inverse_of_zero_by_engine``). ``None`` when every object is defined.

    Where a power stands (K-SAG F26 round 10e). The ends of a step that restates the whole running expression
    show every binder around a power. A step stated on a SITE does not (``Σ_{c∈(1)} δ^a_c·(δ^a_c)^(−1) → 1^(−1)``
    used under ``Σ_{a∈(1,2)}``: ``a`` looks free there). ``goal`` — ``(lhs, rhs, n)``: the chain's claim and how
    many of ``steps``, from the first, are the chain (the rest are side steps) — lets the judgment read the
    objects the chain passes through: when an end of the chain's steps holds a power and an index name the goal
    does not leave free, the chain is replayed into the goal and the RUNNING expressions are judged in place of
    the stated ends (:func:`_running_ends`). A child's ends are a site of its parent's step: a power of theirs
    that stood in a whole step's end was judged there, and is not judged again as written. ``stood`` is filled
    with how each power stood in the ends of the whole steps
    (:func:`~jacopy.proof.kernel.power_domain.power_conditions`), for :func:`standing_requirements`."""
    from jacopy.core.trust import note_user_assumption
    from jacopy.proof.judgment import FULL, Status, Verdict
    from jacopy.proof.kernel.power_domain import PointVerdict, power_conditions, scoped_powers

    stood = {} if stood is None else stood
    seen: set = set()
    visited: set = set()  # marks of the nodes walked (a chain's steps share their subtrees: walked once)
    judged: dict = {}  # the verdicts of a power under binders, by THE identity of the family (α-invariant)
    listed: list = []  # (number of the whole step, an end of it?, label, the end, its powers), in chain order

    def collect(seq, prefix, number):
        for i, s in enumerate(seq):
            label = f"{prefix}{i + 1}"
            for e in (s.before, s.after):
                if isinstance(e, Expr):
                    powers = scoped_powers(e, visited)
                    if powers:
                        listed.append((i + 1 if number is None else number, number is None, label, e, powers))
            collect(s.children, label + ".", i + 1 if number is None else number)

    def walk(entries):
        for _number, whole, label, _end, powers in entries:
            for p, v in power_conditions(powers, registry, mode=FULL, judged=judged, stood=stood if whole else None):
                k = _identity_key(p)  # never a caller's __eq__ / __hash__ (K1 r2 K-1)
                if k in seen:
                    continue
                seen.add(k)
                if whole or _identity_key(v.power if isinstance(v, PointVerdict) else p) not in stood:
                    if v.status is Status.CONDITIONAL and v.condition is not None:
                        if engine is not None and engine_zero_reason(p, registry, engine) is not None:
                            # the engine of the chain proves the base zero (K5-m): no object
                            if isinstance(v, PointVerdict):  # of a member: the verdict keeps naming it
                                return (label, p, PointVerdict(Status.UNDEFINED, "inverse_of_zero_by_engine",
                                                               power=v.power, family=v.family, at=v.at))
                            return (label, p, Verdict(Status.UNDEFINED, "inverse_of_zero_by_engine"))
                        note_user_assumption(p, v.condition)
                    elif v.status is Status.UNDEFINED:
                        return (label, p, v)
                    elif v.status is Status.UNRECOGNIZED and v.code not in ("unknown_base_kind", "mismatched_base"):
                        return (label, p, v)
        return None

    collect(tuple(steps), "", None)
    return walk(_running_ends(listed, tuple(steps), goal) if goal is not None else listed)


def _running_ends(listed, steps, goal):
    """``listed`` (:func:`step_definedness`) with the stated ends of the chain's steps replaced by the RUNNING
    expressions of the chain replayed into its goal — when a stated end that holds a power holds an index name the
    goal does not leave free: the step is stated on a site, under a binder of the goal, and the power's standing
    is not in the step. A chain that does not replay keeps its stated ends (it seals nothing), and so does one
    whose names cannot be read."""
    from jacopy.core.binding import free_vars
    from jacopy.proof.kernel.power_domain import scoped_powers

    lhs, rhs, n = goal
    try:
        free = {v for side in (lhs, rhs) for v in free_vars(side) if v.sort == "index"}
        sited = any(whole and number <= n and not {v for v in free_vars(e) if v.sort == "index"} <= free
                    for number, whole, _label, e, _powers in listed)
    except JacoPyError:
        sited = False
    running = _running_expressions(lhs, rhs, steps[:n]) if sited else None
    if running is None:
        return listed
    out, marks, done = [], set(), 0

    def ends_through(number):
        # the running ends of the chain's steps not yet written, up to step ``number``: before that step's children
        nonlocal done
        while done < min(number, n):
            done += 1
            for e in (running[done - 1], running[done]):
                powers = scoped_powers(e, marks)
                if powers:
                    out.append((done, True, str(done), e, powers))

    for entry in listed:  # in chain order: a step's ends, then its children; the side steps last
        number, whole = entry[0], entry[1]
        ends_through(number)
        if whole and number <= n:
            continue  # a stated end of the chain: read in the running expressions
        out.append(entry)
    ends_through(n)
    return out


def _running_expressions(lhs: Expr, rhs: Expr, steps) -> Optional[Tuple[Expr, ...]]:
    """The expressions the chain passes through when it is replayed into ``lhs = rhs``
    (:func:`~jacopy.proof.replay.chain_shape`: the endpoint form it matches, then
    :func:`~jacopy.proof.replay.replay` step by step): the start, then the running expression after each step — a
    step stated on a site rewritten in place. ``None`` when the chain does not replay into the goal."""
    shape = chain_shape(lhs, rhs, steps)
    if not shape.ok:
        return None
    if shape.form == "lhs→rhs":
        start = lhs
    elif shape.form == "rhs→lhs":
        start = rhs
    elif shape.form == "lhs−rhs→0":
        start = Sum(lhs, Neg(rhs))
    elif shape.form == "rhs−lhs→0":
        start = Sum(rhs, Neg(lhs))
    else:
        return None
    out, cur = [start], start
    for s in steps:
        cur, _ = replay(cur, (s,))
        if cur is None:
            return None
        out.append(cur)
    return tuple(out)


def _standings(whole: Expr, site: Expr) -> list:
    """How ``site`` stands in ``whole``: for every occurrence of it (THE identity, :func:`same_value`), the index
    variables the binders around that occurrence bind (the body of a binder stands under it, its range does
    not)."""
    from jacopy.core.binding import binder_var, is_binder
    from jacopy.core.fields import edges

    out, stack = [], [(whole, frozenset())]
    while stack:
        n, bound = stack.pop()
        if isinstance(n, Expr):
            if _same(n, site):
                out.append(bound)
            else:
                try:
                    own = edges(n)
                except Exception as exc:  # noqa: BLE001 - a failing slot accessor holds nothing we can see
                    if caller_interrupt(exc):
                        raise
                    own = ()
                inner = bound
                if is_binder(n):
                    var = binder_var(n.dummy)
                    inner = bound.union((var,)) if var.sort == "index" else bound
                stack.extend((x, inner if is_binder(n) and x is n.body else bound) for x in own)
    return out


def _cited_standing(lhs: Expr, rhs: Expr, steps, sides=()):
    """``(cited, unshown)`` for the conditions a chain inherits from the theorems it cites (K-SAG F26 round
    10h): the keys of the records about a power that a cited record carries, and those among them the chain
    shows at no free standing. A citation matches its site by structure, without renaming, so a name free in
    the cited statement is the name at the site; the inherited condition is a condition on the goal's
    parameter only when the site stands under no binder of that name. ``unshown`` holds a record when

    * one of its names is not free in the cited statement (the name is the cited theorem's own chain's), or
    * a site of the citation stands under a binder that binds one of its names — read in the running
      expression of the chain replayed into its goal (a step may be stated on a site), else in the stated end
      of the top-level step that holds the citing step —, or
    * the site is found in neither, and some binder of the goal or of the chain's objects binds one of its
      names: nothing shows which variable the record is about."""
    from jacopy.core.binding import free_vars

    def names_of(e):
        return {v for v in free_vars(e) if v.sort == "index"}

    steps, sides = tuple(steps), tuple(sides)
    cited: set = set()
    unshown: set = set()
    memo: dict = {}

    def whole_of(top, place):
        if place is not None:
            if "running" not in memo:
                memo["running"] = _running_expressions(lhs, rhs, steps)
            if memo["running"] is not None:
                return memo["running"][place]
        return top.before

    def bound_somewhere():
        if "bound" not in memo:
            memo["bound"] = _bound_index_names(_chain_objects(lhs, rhs, steps + sides))
        return memo["bound"]

    def visit(seq, top, place):
        for i, s in enumerate(seq):
            first, at = (s, i if place is True else None) if top is None else (top, place)
            record = getattr(s, "cites", None)
            held = [x for x in (getattr(record, "requires", ()) or ())
                    if any(_power_condition(f) for f in user_facts_of((x,)))]
            if held:
                whole = whole_of(first, at)
                stands = _standings(whole, s.before) if isinstance(whole, Expr) else []
                if len(stands) < 1 and isinstance(first.before, Expr):
                    stands = _standings(first.before, s.before)
                ends = [x for x in (getattr(record, "lhs", None), getattr(record, "rhs", None))
                        if isinstance(x, Expr)]
                for x in held:
                    cited.add(_t_key_of(x))
                    try:
                        names = set().union(*(names_of(f.subject) for f in user_facts_of((x,))))
                        shown = names <= names_of(ends[0]) | names_of(ends[1]) if len(ends) == 2 else False
                    except JacoPyError:  # names that cannot be read: no standing is shown
                        shown = False
                    if shown and stands:
                        shown = all(names.isdisjoint(around) for around in stands)
                    elif shown:
                        shown = names.isdisjoint(bound_somewhere())
                    if shown is False:
                        unshown.add(_t_key_of(x))
            visit(s.children, first, at)

    visit(steps, None, True)
    visit(sides, None, False)
    return cited, unshown


def standing_requirements(req, stood, lhs: Expr, rhs: Expr, steps=(), sides=()):
    """``(kept, unplaced)`` (K-SAG F26 round 10e; Oğuzhan's decision K2 of 2026-12-07): a condition a rewrite or a
    cited theorem recorded about a power AS WRITTEN (``δ^1_c ≠ 0``, the names of the power free) is a condition on
    the PARAMETERS of the result — the names the goal leaves free. Where the result is used under a binder of such
    a name, the condition is judged again where the power stands:

    * a record whose power stood, in the objects the chain passes through, only under binders of its variables
      (``stood``: :func:`step_definedness`) is dropped — every standing was judged there (its members, or the
      family), and that judgment's records are the result's;
    * a record about a power that carries an index name the goal does not leave free, and that did not stand so
      (the end of a child step or of a side computation, a theorem whose statement does not show the power), has
      no standing it was judged at: it is kept and returned in ``unplaced`` too, as ``(record, power)`` — the
      result does not close on it (the third verdict of an inverse, :func:`compound_base_conditions`).

    A name the goal leaves free is not the goal's parameter everywhere (K-SAG F26 round 10h): a binder of the
    goal, or of an object the chain passes through, may bind a variable of the same name, and the text of a
    name decides nothing. ``steps`` are the chain's steps and ``sides`` the side steps:

    * the condition of a theorem cited under ``Σ_n`` is about the bound ``n``, also when the goal has a free
      ``n`` of its own (and its own record of the same power). Where the citation stands is read off the chain
      (:func:`_cited_standing`); a record it shows at no free standing is ``unplaced``, like a record about a
      name the goal does not hold at all;
    * a record no citation brings whose power stood NOWHERE in the ends of the whole steps (the end of a child
      step, of a side computation) and that carries a name some binder of those objects binds shows no
      standing either: ``unplaced``."""
    from jacopy.core.binding import free_vars
    from jacopy.core.expr import Power
    from jacopy.core.trust import UserDeclaration

    free = bound = cited = unshown = None
    kept, unplaced = [], []
    for a in req:
        subject = None
        for fact in user_facts_of((a,)):
            if type(fact) is UserDeclaration and fact.attr is None and type(fact.subject) is Power:
                subject = fact.subject
        where = stood.get(_identity_key(subject), ()) if subject is not None else (False,)
        if True in where and False not in where:
            continue  # the power stood under binders only: judged there
        kept.append(a)
        if subject is not None:
            try:
                if free is None:
                    free = {v for side in (lhs, rhs) for v in free_vars(side) if v.sort == "index"}
                names = {v for v in free_vars(subject) if v.sort == "index"}
                placed = names <= free
                if placed and names:
                    # a name the goal leaves free is no parameter under a binder of the same name (round 10h)
                    if cited is None:
                        cited, unshown = _cited_standing(lhs, rhs, steps, sides)
                    if _t_key_of(a) in unshown:
                        placed = False  # a cited theorem's condition, and the citation stands under a binder
                    elif len(where) < 1 and _t_key_of(a) not in cited:
                        if bound is None:
                            bound = _bound_index_names(_chain_objects(lhs, rhs, tuple(steps) + tuple(sides)))
                        placed = names.isdisjoint(bound)  # the power stood nowhere: nothing shows which variable
            except JacoPyError:  # names that cannot be read (an expression too deep to walk): no standing shown
                placed = False
            if placed is False:
                unplaced.append((a, subject))
    return tuple(kept), tuple(unplaced)


def _refuted_requirement(req, registry) -> Optional[str]:
    """The first caller record of ``req`` whose condition THE library refutes
    (:func:`~jacopy.proof.kernel.power_domain.refuted_record`), as the
    INVALID reason, or ``None``."""
    from jacopy.core.trust import UserDeclaration
    from jacopy.proof.kernel.power_domain import refuted_record

    for a in req:
        for fact in user_facts_of((a,)):
            if type(fact) is UserDeclaration and fact.attr is None and isinstance(fact.statement, str):
                why = refuted_record(fact.subject, fact.statement, registry)
                if why is not None:
                    return why
    return None


def compound_base_conditions(requires, registry) -> Tuple[Tuple["Assumption", Expr], ...]:
    """The records of ``requires`` that state the condition of an inverse of a COMPOUND base — a caller condition a
    judge recorded about a power whose exponent THE library reads negative
    (:func:`~jacopy.proof.kernel.power_domain.negative_exponent`: ``b ≠ 0``, ``b > 0``) and whose base is not plain
    (:func:`~jacopy.proof.kernel.power_domain.plain_base`) — as ``(record, base)`` pairs (K-SAG F26-MEK item 5d).
    Read off the record's typed subject (the power), never its text. A record about a FAMILY — its subject a
    negative power inside binders of a variable it carries
    (:func:`~jacopy.proof.kernel.power_domain.family_power`; K-SAG F26 round 10e) — is one too, whatever the
    base: a family is no plain symbol (``δ^1_c`` under ``Σ_c`` has the member ``δ^1_2 = 0``); its pair is
    ``(record, family)``."""
    from jacopy.core.expr import Power
    from jacopy.core.trust import UserDeclaration
    from jacopy.proof.kernel.power_domain import family_power, negative_exponent, plain_base

    out = []
    for a in requires:
        for fact in user_facts_of((a,)):
            if type(fact) is UserDeclaration and fact.attr is None and isinstance(fact.statement, str):
                subject = fact.subject
                member = family_power(subject)
                if member is not None:
                    if negative_exponent(member, registry):
                        out.append((a, subject))
                elif type(subject) is Power and not plain_base(subject.base) and negative_exponent(subject, registry):
                    out.append((a, subject.base))
    return tuple(out)


def step_conditions_step(start: Expr, step_log, steps: Sequence[ProofStep] = ()) -> Optional[ProofStep]:
    """THE step-definedness step (:func:`step_definedness`; the pattern of
    :func:`gate_declarations_step`): the conditions under which the chain's
    intermediate powers are defined, read in ``step_log``, as a library step
    ``start → start`` carrying them as its registry facts, so the ONE place
    requirements are derived from a chain (:func:`_classify`) records them.
    A fact a step of the chain already carries (the gate step's record of
    the same power, an earlier step-definedness step) is not repeated;
    ``None`` when nothing new was read."""
    facts = _passed_on_declarations(step_log)
    carried = set()
    for s in steps:
        if _is_gate_step(s) or _is_step_conditions_step(s):
            carried.update(s.registry_facts)
    facts = tuple(f for f in facts if f not in carried)
    if not facts:
        return None
    return _mint(ProofStep(
        start, start, rule="step definedness: the chain's intermediate powers are defined only under conditions",
        justification="the conditions of the non-natural powers at the steps' ends (recorded, not used to rewrite)",
        key=STEP_DEFINEDNESS_KEY, registry_facts=facts + schema_records(start, start),
    ))


def _is_step_conditions_step(s: ProofStep) -> bool:
    return _same(s.before, s.after) and _t_key_of(s) == STEP_DEFINEDNESS_KEY and is_minted(s)


def _tracked_simplify(expr: Expr, registry):
    """``simplify(expr, registry)`` and the registry facts it consulted."""

    with track_reads() as log:
        out = simplify(expr, registry)
    return out, facts_from_log(log)


def _zero_polynomial_facts(expr: Expr, registry):
    """The registry facts THE scalar polynomial judge read when it found ``expr`` to be the zero polynomial
    (:func:`~jacopy.proof.kernel.scalar_polynomial.is_zero_polynomial`: the typing of its atoms, the order
    judgment), or ``None`` when it did not."""
    from jacopy.proof.kernel.scalar_polynomial import is_zero_polynomial

    with track_reads() as log:
        zero = is_zero_polynomial(expr, registry)
    return facts_from_log(log) if zero else None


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
    # THE kernel knows the engine on every verdict (K5-m: its gate and step definedness ask it about zero bases)
    seal = dict(registry=registry, max_steps=max_steps, generality=generality, owner=owner, extra=extra,
                engine=engine)

    def run(expr: Expr, allowed: int):
        # ``max_steps`` is THE number of rule applications of both sides and their difference together (Budget;
        # K-SAG F26 core round, mk-A3): a side is held to what the other left, the right-hand side included (no
        # extra step when the left used them all). normalize takes a positive cap per expansion pass
        nf = normalize(engine, expr, registry, rounds=8, inner_rounds=64, max_steps=max(allowed, 1),
                       passes=passes, record=True, whole_steps=True)
        exhausted = not nf.converged or nf.steps > allowed
        return nf.expr, list(nf.chain), exhausted, nf.steps

    left, lsteps, lexh, lused = run(lhs, max_steps)
    if gate_step is not None:
        lsteps = [gate_step] + lsteps  # the transcript starts with THE gate step
    if lexh:
        return certify(goal, ProofChain(lsteps), exhausted=True, spent=lused, **seal)
    right, rsteps, rexh, rused = run(rhs, max_steps - lused)
    if rexh:
        # the right-hand side ran out of budget: the goal is unchanged, the
        # left computation is the transcript, the right one a side
        # computation whose assumptions still count
        return certify(
            goal, ProofChain(lsteps), exhausted=True, side_steps=rsteps, spent=lused + rused,
            reason=f"the right-hand side's normalization exhausted the budget at {right._repr_inner()}", **seal,
        )
    spent = lused + rused
    closing = dict(oracle=oracle, oracle_kw={"source": "prove"})
    if _same(left, right):
        chain = ProofChain(lsteps + [_reversed_step(s) for s in reversed(rsteps)])
        return certify(goal, chain, spent=spent, **seal, **closing)

    diff = Sum(left, Neg(right)) if not _same(right, Integer(0)) else left
    facts = ()
    if simplify_normal_forms:
        diff, facts = _tracked_simplify(diff, registry)
    if _same(diff, Integer(0)):
        # the two normal forms differ in shape only: their difference
        # cancels under the canonical form (the strategies' closing
        # criterion, lhs − rhs → 0) — a library pass step joins them
        bridge = _mint(ProofStep(left, right, rule="simplify", justification="lhs − rhs cancels under canonical form",
                                 key=("pass", "simplify"), registry_facts=pass_facts(left, right, facts)))
        chain = ProofChain(lsteps + [bridge] + [_reversed_step(s) for s in reversed(rsteps)])
        return certify(goal, chain, spent=spent, **seal, **closing)
    poly_facts = _zero_polynomial_facts(diff, registry)
    if poly_facts is not None:
        # the normal forms keep natural powers as written (f^2, f·f): their difference is the zero polynomial in
        # its atoms — THE scalar polynomial judge, the one THE zero judgment asks (K-SAG F26-MEK item 5, K5-b:
        # a base the zero judgment reads as 0 is proved 0 here too). A library pass step joins them; it carries
        # the reads the judge (and the simplification of the difference) rested on
        bridge = _mint(ProofStep(left, right, rule="scalar polynomial",
                                 justification="lhs − rhs is the zero polynomial in its atoms (natural powers "
                                               "expanded, monomials collected)",
                                 key=("pass", "scalar-polynomial"),
                                 registry_facts=tuple(dict.fromkeys(tuple(facts) + tuple(poly_facts)))))
        chain = ProofChain(lsteps + [bridge] + [_reversed_step(s) for s in reversed(rsteps)])
        return certify(goal, chain, spent=spent, **seal, **closing)
    # the two normal forms differ: the verdict is the kernel's on the
    # left transcript ``lhs → left`` alone. The difference is REPORTED as
    # the result's residual, never recorded as a step: ``left → diff`` is
    # not an equality, and a step is a licensed ``before = after`` claim
    # (K-SAG F25 round 3, gate K2 S-1 — such a step joined ``2·g`` to
    # ``g`` and sealed a false CLOSED). The right-hand side's
    # normalization and the simplification of the difference are side
    # computations: their assumptions still count.
    # the side-by-side comparison failed: THE difference ``lhs − rhs`` is one value
    # of the space both sides live in (the gate typed them compatible: Ω^•, Λ^•,
    # T(M)), so its own normal form 0 proves the goal — a term rule may fire on the
    # sum that fires on neither side (K-SAG F25-5 P, F25G4 K3d M-2:
    # [u,u]_E = ½ g⁻¹Dg(u,u)). The chain runs ``lhs − rhs → 0`` (an endpoint form
    # the kernel replays), inside the remaining budget; a run that exhausts it or
    # recurses too deep proves nothing and the goal keeps its residual.
    budget_left = max_steps - spent  # the difference is held to what both sides left (no extra step)
    if not _same(rhs, Integer(0)) and budget_left >= 1:
        try:
            dnf = normalize(engine, _difference(lhs, rhs), registry, rounds=8, inner_rounds=64, max_steps=budget_left,
                            passes=passes, record=True, whole_steps=True)
        except RecursionError:
            dnf = None
        if dnf is not None:
            # an attempt that ran past what was left is counted at its allowance: it proves nothing, and the
            # verdict stays the comparison of the two sides, which finished inside the budget
            spent += min(dnf.steps, budget_left)
        if dnf is not None and dnf.converged and dnf.steps <= budget_left and _same(dnf.expr, Integer(0)):
            return certify(goal, ProofChain(list(dnf.chain)), spent=spent, **seal, **closing)
    side = list(rsteps)
    if not _same(diff, _difference(left, right)) or facts:
        side.append(_mint(ProofStep(_difference(left, right), diff, rule="simplify",
                                    justification="canonical-form pipeline on the difference of the normal forms",
                                    key=("pass", "simplify"),
                                    registry_facts=pass_facts(_difference(left, right), diff, facts))))
    return certify(goal, ProofChain(lsteps), side_steps=side, residual=diff, spent=spent, **seal)


__all__ = [
    "ASSUMPTION_KINDS",
    "Assumption",
    "Budget",
    "Goal",
    "PROVENANCE_KINDS",
    "ProofResult",
    "Provenance",
    "RaisedError",
    "STATUSES",
    "goal_side",
    "FROM_CONTEXT",
    "certified_chain",
    "certified_premise",
    "METHODS",
    "UNVERIFYING_KINDS",
    "applied_generators",
    "certify",
    "check_goal",
    "engine_failure",
    "entry_gate",
    "goal_gate",
    "negated_chain",
    "package_version",
    "prove",
    "prover",
    "structural_requires",
    "untyped_goal",
]
