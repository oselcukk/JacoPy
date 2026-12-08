"""
Theorem Book — registry of proven results + the derived-rule bridge
(extended for the definition policy of the canonicalization layer).

A :class:`Theorem` stores, besides the human-readable record, the
**equation itself** (``lhs``/``rhs`` Exprs) and a **generality tag**
declaring at which level the proof closed (an operator-level identity
holds for every degree; a ``p=2`` unroll only witnesses that instance).

The bridge to the engine is :class:`TheoremDefinition`: a *derived*
:class:`~jacopy.proof.expansion.Definition` built from a proven
theorem. It rewrites ``lhs → rhs``, carries the stored proof as its
``theorem_proof_builder`` (so ``mode="foundational"`` inlines the full
derivation under the step), and is tagged ``"theorem"`` in the
resulting :class:`ProofStep`. Per the definition policy, such rules are
NEVER part of the always-on definitional engine — they enter a proof
only through explicit citation::

    eng = tangent_engine(registry=reg)
    cite(eng, book, "cartan_magic", "d_squared_zero")
    ExpandAndSimplify().prove(lhs, rhs, engine=eng, ...)

Matching is structural in v1: the rule fires on nodes structurally
equal to ``lhs`` (or, when ``both_directions`` is set, to ``rhs``,
rewriting the other way). Wildcard/pattern lhs matching is a planned
extension once the first genuinely schematic theorem needs it.
"""

from __future__ import annotations
from jacopy.core.expr import slots_reduce_ex
from jacopy.core.trust import record_kind as _t_record_kind
from jacopy.core.trust import key_of as _t_key_of
from jacopy.core.trust import claimed_declarations as _t_claimed_declarations, owner_of as _t_owner_of

import contextvars
from dataclasses import dataclass, field
from typing import Iterator, Optional, Tuple

from jacopy.core.expr import Expr, Integer, Sum, Neg
from jacopy.proof.chain import ProofChain
from jacopy.proof.expansion import Definition, ExpansionEngine


def _sum_multiset_contains(
    haystack: Tuple[Expr, ...], needles: Tuple[Expr, ...]
) -> bool:
    """Is every term of ``needles`` present in ``haystack`` (with
    multiplicity)?"""
    pool = list(haystack)
    for n in needles:
        try:
            pool.remove(n)
        except ValueError:
            return False
    return True


#: Recognized proof-generality tags (definition policy §3).
GENERALITY_TAGS = (
    "operator-level",   # holds for all degrees, proved on operators
    "generic-function", # proved via action on a generic scalar function
    "symbolic-p",       # proved with symbolic degree (IndexedSum route)
    "instance",         # proved for a concrete instance (e.g. p=2)
)


#: the requirement tuple :meth:`Theorem.with_structural_requires` is
#: installing right now (identity-checked: it was derived by the call)
_JUST_DERIVED = contextvars.ContextVar("jacopy_theorem_just_derived", default=None)


def _requirement_signature(reqs):
    """A multiset of the requirement records with ALL their content."""
    from collections import Counter

    def norm(x):
        try:
            hash(x)
            return x
        except TypeError:
            return repr(x)

    return Counter(
        (a.kind, a.name, norm(_t_key_of(a)), id(_t_owner_of(a)) if _t_owner_of(a) is not None else None,
         norm(a.example), a.instances)
        for a in reqs
    )


def _applied_terms(e: Expr):
    """The top-level terms of ``e`` (through Sum, Neg and products with
    numeric factors): each an ``Act(op, h)`` gives ``h``; ``0`` gives
    nothing; anything else gives ``None`` (not a probe application)."""
    from jacopy.algebra.derivation import Act
    from jacopy.core.expr import Integer, Neg, Product, Rational, Sum

    if isinstance(e, Integer) and e == Integer(0):
        return []
    if isinstance(e, Sum):
        out = []
        for c in e.children:
            sub = _applied_terms(c)
            if sub is None:
                return None
            out.extend(sub)
        return out
    if isinstance(e, Neg):
        return _applied_terms(e.arg)
    if isinstance(e, Product):
        rest = [c for c in e.children if not isinstance(c, (Integer, Rational))]
        return _applied_terms(rest[0]) if len(rest) == 1 else None
    if isinstance(e, Act) and not isinstance(e.arg, Act) and e.arg.is_atom and not isinstance(e.arg, (Integer, Rational)):
        return [e.arg]
    return None


def probe_function_of(lhs: Expr, rhs: Expr):
    """The ONE function ``h`` a goal ``lhs = rhs`` is an operator identity
    applied to (every top-level term on both sides ``Act(op, h)`` with the
    same atom ``h``, or ``0``), else ``None``."""
    hs = []
    for side in (lhs, rhs):
        terms = _applied_terms(side)
        if terms is None:
            return None
        hs.extend(terms)
    if not hs or any(h != hs[0] for h in hs):
        return None
    return hs[0]


def probe_qualifier(lhs: Expr, rhs: Expr) -> str:
    """The statement qualifier of a probe-application goal (``""`` for any
    other goal): the operator identity is CLAIMED only for a certified
    generic probe (THE probe judge: a fresh :class:`ProbeFunction` that
    :func:`~jacopy.proof.kernel.extensionality.function_probe_conditions`
    accepts); for any other function the record is about that function."""
    h = probe_function_of(lhs, rhs)
    if h is None:
        return ""
    from jacopy.central.objects.probe import ProbeFunction
    from jacopy.proof.kernel.extensionality import function_probe_conditions

    name = h._repr_inner()
    if isinstance(h, ProbeFunction) and not function_probe_conditions(h, avoid=(), registry=None):
        return f" [applied to the certified generic probe {name}: the operator identity]"
    return f" [proved applied to the given function {name}]"


def qualified_statement(statement: str, lhs: Expr, rhs: Expr) -> str:
    """``statement`` with the goal's probe qualifier appended (once)."""
    q = probe_qualifier(lhs, rhs)
    if q and q not in statement:
        statement = statement + q
    return statement


@dataclass(frozen=True)
class Theorem:
    """A named, proven equation.

    Parameters
    ----------
    name
        Unique short handle (``"cartan_magic"``), the Book lookup key.
    statement
        Human-readable statement, e.g. ``"L_X = d ι_X + ι_X d"``.
    lhs, rhs
        The two sides of the proven equation, as Exprs. ``lhs`` is the
        side a citation rewrites *from* by default.
    proof
        The :class:`ProofChain` establishing ``lhs = rhs``.
    generality
        One of :data:`GENERALITY_TAGS` — at which level the proof
        closed.
    from_axioms
        Descriptive tuple of the definitional-rule names the proof
        relies on.
    notes
        Optional exposition.
    """

    name: str
    statement: str
    lhs: Expr
    rhs: Expr
    proof: ProofChain
    generality: str = "generic-function"
    from_axioms: Tuple[str, ...] = field(default_factory=tuple)
    notes: str = ""
    #: The structure the theorem was proved in;
    #: ``None`` = unowned / legacy record (:attr:`legacy` marks these).
    owner: object = field(default=None, compare=False)
    #: STRUCTURAL requirements: the
    #: :class:`~jacopy.proof.result.Assumption` records the proof
    #: depends on — declared axiom instances with their owners, the
    #: structures behind them, the scope, and anything legacy —
    #: including, transitively, the requirements of every theorem the
    #: proof cites. Derived from the chain by
    #: :meth:`with_structural_requires`; never parsed from text.
    requires: Tuple[object, ...] = field(default=(), compare=False)
    #: True only when ``requires`` was derived structurally (or supplied
    #: as such by a 3b-aware prover). A record without it is a LEGACY /
    #: unverified-requirements record: it is not cited automatically
    #: (``TheoremDefinition(..., allow_legacy=True)`` is the explicit
    #: opt-in, and the result then carries the marker).
    requires_verified: bool = field(default=False, compare=False)
    #: Literature source of the result (metadata only): a
    #: :class:`jacopy.bibliography.Citation` or a tuple of them. A
    #: citation of this theorem (:class:`TheoremDefinition`) carries it
    #: onto its proof steps; nothing in the proof logic reads it.
    source: object = field(default=None, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("Theorem.name must be a non-empty string")
        if not isinstance(self.statement, str):
            raise TypeError("Theorem.statement must be a string")
        if not isinstance(self.lhs, Expr) or not isinstance(self.rhs, Expr):
            raise TypeError("Theorem.lhs / Theorem.rhs must be Exprs")
        from jacopy.bibliography import check_source  # validation only: a plain-text source is refused here

        check_source(self.source)
        # the statement says no more than the goal: a goal that is an
        # operator identity APPLIED to one function says so (appended, from
        # the goal, idempotent; K-SAG F25-5 lane R, lane C sweep)
        qualified = qualified_statement(self.statement, self.lhs, self.rhs)
        if qualified != self.statement:
            object.__setattr__(self, "statement", qualified)
        if not isinstance(self.proof, ProofChain):
            raise TypeError("Theorem.proof must be a ProofChain")
        if self.generality not in GENERALITY_TAGS:
            raise ValueError(
                f"Theorem.generality must be one of {GENERALITY_TAGS}, "
                f"got {self.generality!r}"
            )
        if not isinstance(self.from_axioms, tuple) or not all(
            isinstance(a, str) for a in self.from_axioms
        ):
            raise TypeError("Theorem.from_axioms must be a tuple of strings")
        if not isinstance(self.notes, str):
            raise TypeError("Theorem.notes must be a string")
        from jacopy.proof.result import Assumption

        if not isinstance(self.requires, tuple) or not all(isinstance(a, Assumption) for a in self.requires):
            raise TypeError("Theorem.requires must be a tuple of Assumption records")
        if not isinstance(self.requires_verified, bool):
            raise TypeError("Theorem.requires_verified must be a bool")
        if self.requires_verified and _JUST_DERIVED.get() is not self.requires:
            # "derived" is a property of the record, not a flag a caller
            # sets: the requirements must be
            # EXACTLY what the chain yields — kind, name, key, owner,
            # example and count of every record, structures included
            # (otherwise a registry record with its key set to None
            # would keep requires_verified and lose its facts)
            from jacopy.proof.result import structural_requires

            if _requirement_signature(self.requires) != _requirement_signature(structural_requires(self)):
                raise ValueError(
                    "Theorem.requires_verified=True but `requires` is not what the chain yields; "
                    "use Theorem.with_structural_requires()"
                )

    def __copy__(self) -> "Theorem":
        """A shallow copy shares the (immutable) record and its minted
        steps: the record itself, no re-derivation (proof-trust-2 #6)."""
        return self

    def __reduce__(self):
        """Copies and pickles are REBUILT: a
        verdict copied as data (``chain_replayed`` …) could be stale. A deep
        copy's or a pickle's chain holds new step objects, which are not
        minted (a copy is no producer's record; the gate's licence label is
        copied with the step), so the copy re-derives conservatively. A
        record with derived requirements is re-derived from its copied
        chain — consistently requirements-derived / unreplayed / legacy
        as the copy's provenance allows; an underived one keeps its
        requirements as recorded."""
        import dataclasses as _dc

        fields = {f.name: getattr(self, f.name) for f in _dc.fields(self)}
        return (_rebuild_theorem, (fields,))

    # ---- structural requirements -------------------------------------- #

    @property
    def legacy(self) -> bool:
        """True when the requirements are not structurally verified —
        an unmigrated record, or one whose verified requirements
        contain a legacy entry (a hand-built assumption step, an
        unmatched ``from_axioms`` text, an unverified citation)."""
        return (not self.requires_verified) or any(getattr(a, "legacy", False) for a in self.requires)

    def with_structural_requires(self, registry=None) -> "Theorem":
        """The record with ``requires`` derived from its own chain:
        declared axiom instances (owner + count), the structures behind
        them, the scope, the transitive requirements of cited theorems,
        and legacy entries for what the chain does not account for —
        and THE kernel's verdict on the claim: the goal gate in
        ``registry`` (default: the current proof context's registry) and
        the chain replay; a claim the gate refuses or a chain that does
        not replay is an ``unreplayed`` record (:attr:`chain_replayed`
        False). Marks ``requires_verified``; the record is still
        ``legacy`` if a legacy entry survives — that is the honest
        state. The record's ``proof`` is then SEALED
        (:class:`~jacopy.proof.replay.SealedChain`, the steps it was judged
        on; K-SAG F26 core round, mk-A1): a step appended later to the chain
        the record was built from changes neither the record nor its
        :attr:`chain_replayed`."""
        import dataclasses

        from jacopy.proof.replay import sealed
        from jacopy.proof.result import FROM_CONTEXT, structural_requires

        derived = structural_requires(self, FROM_CONTEXT if registry is None else registry)
        # the tuple just derived here is installed without re-deriving it
        # in __post_init__; any other tuple is checked
        token = _JUST_DERIVED.set(derived)
        try:
            return dataclasses.replace(self, proof=sealed(self.proof), requires=derived, requires_verified=True)
        finally:
            _JUST_DERIVED.reset(token)

    @property
    def requirements_derived(self) -> bool:
        """The honest name of ``requires_verified``: the requirement
        records were DERIVED from the chain — it
        says nothing about whether the chain proves the claim (that is
        :attr:`chain_replayed`)."""
        return self.requires_verified

    @property
    def chain_replayed(self) -> bool:
        """True when the requirements were derived AND THE kernel accepts
        the record: its claim passes the goal gate and the chain (and,
        transitively, every cited record's chain) replays into
        ``lhs = rhs`` with accountable steps only
        (:func:`jacopy.proof.replay.chain_verdict`)."""
        return self.requires_verified and not any(
            _t_record_kind(a) in ("unreplayed", "legacy") for a in self.requires
        )

    def unreplayed_reasons(self) -> Tuple[str, ...]:
        return tuple(a.name for a in self.requires if _t_record_kind(a) == "unreplayed")

    @property
    def registry_facts(self) -> tuple:
        """The registry answers the proof relied on: a citation must happen
        in a registry that agrees."""
        from jacopy.proof.registry_facts import facts_of

        return facts_of(self.requires)

    @property
    def validity(self):
        """Where the theorem may be substituted
        (:mod:`jacopy.proof.validity`): DERIVED from the chain — the meet of
        every restricted step (agreement on generators), never supplied
        by the caller. ``Universal`` for an object equality, ``OnDomain``
        for an applied one (cited only at ``Act(lhs, a)``, ``a`` in the
        domain). Derived also for a legacy record: the restriction is a
        bound of the claim itself, not a requirement ``allow_legacy``
        could lift."""
        from jacopy.proof.validity import derive_validity

        return derive_validity(self.proof)

    def unverified_reasons(self) -> Tuple[str, ...]:
        if not self.requires_verified:
            return ("requirements were never derived structurally (pre-3b record); "
                    "call Theorem.with_structural_requires() in the prover",)
        return tuple(a.name for a in self.requires if getattr(a, "legacy", False))


def _rebuild_theorem(fields: dict) -> "Theorem":
    """Inverse of :meth:`Theorem.__reduce__`."""
    fields = dict(fields)
    if fields.get("requires_verified"):
        fields["requires"], fields["requires_verified"] = (), False
        return Theorem(**fields).with_structural_requires()
    return Theorem(**fields)


class TheoremBook:
    """Ordered registry of :class:`Theorem` records keyed by name.

    Insertion order is preserved (a rendered "table of results" reads
    in registration order). Duplicate names raise on :meth:`add`; use
    :meth:`replace` for a deliberate override.
    """

    __slots__ = ("_theorems", "_unverified")
    __reduce_ex__ = slots_reduce_ex  # every pickle protocol (review K-65)

    def __init__(self) -> None:
        self._theorems: dict = {}
        self._unverified: set = set()

    def add(self, theorem: Theorem, *, unverified: bool = False) -> None:
        """Register ``theorem``; raise :class:`KeyError` on name clash.

        A ``legacy`` record (requirements not structurally verified)
        is NOT accepted as a verified theorem: it raises
        :class:`LegacyTheoremError` unless ``unverified=True`` records
        it explicitly as an unverified assumption — every result that
        cites it then depends on that assumption visibly."""
        if type(theorem) is not Theorem:
            # exact type: a subclass could override the verdict
            # properties (legacy, chain_replayed, requires)
            raise TypeError("TheoremBook.add expects a Theorem (not a subclass)")
        if theorem.name in self._theorems:
            raise KeyError(
                f"Theorem {theorem.name!r} is already registered; "
                f"use replace() to override"
            )
        if theorem.legacy and not unverified:
            raise LegacyTheoremError(
                f"theorem {theorem.name!r} has unverified requirements "
                f"({'; '.join(theorem.unverified_reasons())}); a TheoremBook takes "
                "it only as an explicit unverified assumption: add(theorem, unverified=True)"
            )
        self._theorems[theorem.name] = theorem
        if theorem.legacy or unverified:
            self._unverified.add(theorem.name)

    def replace(self, theorem: Theorem, *, unverified: bool = False) -> None:
        """Register ``theorem``, overwriting an existing same-name entry."""
        if type(theorem) is not Theorem:
            # exact type: a subclass could override the verdict
            # properties (legacy, chain_replayed, requires)
            raise TypeError("TheoremBook.replace expects a Theorem (not a subclass)")
        if theorem.legacy and not unverified:
            # validate BEFORE touching the existing record
            raise LegacyTheoremError(
                f"theorem {theorem.name!r} has unverified requirements "
                f"({'; '.join(theorem.unverified_reasons())}); replace(theorem, unverified=True) "
                "records it as an explicit unverified assumption; the existing record is kept"
            )
        self._theorems.pop(theorem.name, None)
        self._unverified.discard(theorem.name)
        self.add(theorem, unverified=unverified)

    def is_verified(self, name: str) -> bool:
        """True when the record was accepted with DERIVED requirements
        (not as an explicit unverified assumption). Historical name:
        it does not mean the chain was replayed — see
        :meth:`is_chain_replayed`."""
        if name not in self._theorems:
            raise KeyError(f"no theorem named {name!r}; known: {self.names()}")
        return name not in self._unverified

    def is_requirements_derived(self, name: str) -> bool:
        """The honest name of :meth:`is_verified`."""
        return self.is_verified(name)

    def is_chain_replayed(self, name: str) -> bool:
        """Accepted with derived requirements AND a chain that replays
        into its claim (:attr:`Theorem.chain_replayed`)."""
        return self.is_verified(name) and self._theorems[name].chain_replayed

    def unverified_names(self) -> Tuple[str, ...]:
        return tuple(n for n in self._theorems if n in self._unverified)

    def get(self, name: str, *, owner=None) -> Theorem:
        """The theorem ``name``; with ``owner`` given, only when the
        record is owned by that structure (an owned record asked for
        under a different same-named structure is refused, never
        silently reused)."""
        if name not in self._theorems:
            raise KeyError(f"no theorem named {name!r}; known: {self.names()}")
        thm = self._theorems[name]
        if owner is not None and _t_owner_of(thm) is not None and _t_owner_of(thm) is not owner and not _same_structure(_t_owner_of(thm), owner):
            from jacopy.proof.ownership import AmbiguousOwnerError

            raise AmbiguousOwnerError(
                f"theorem {name!r} is owned by {_t_owner_of(thm)!r}, not by {owner!r}; "
                "the same-named structures are different — transfer it explicitly"
            )
        return thm

    def names(self) -> Tuple[str, ...]:
        return tuple(self._theorems)

    def remove(self, name: str) -> None:
        if name not in self._theorems:
            raise KeyError(f"no theorem named {name!r}")
        del self._theorems[name]
        self._unverified.discard(name)

    def clear(self) -> None:
        self._theorems.clear()
        self._unverified.clear()

    def __contains__(self, name: object) -> bool:
        return isinstance(name, str) and name in self._theorems

    def __len__(self) -> int:
        return len(self._theorems)

    def __iter__(self) -> Iterator[Theorem]:
        return iter(self._theorems.values())

    def __repr__(self) -> str:
        return f"TheoremBook({len(self)} theorems: {', '.join(self.names())})"


from jacopy.errors import JacoPyError, JacoPyValueError, LegacyTheoremError  # noqa: E402


#: Per-call state of a citation (a modulo match's normalization between
#: ``matches`` and ``rewrite``, the side derivation between ``rewrite`` and
#: ``side_steps``): never on the rule — a rule is an immutable value shared
#: by every thread and task — but in the CALLER's context, an immutable
#: mapping replaced on write (a copied context, e.g. an asyncio task, never
#: shares a mutation). Gate 2 S-2: threads sharing one engine overwrote
#: instance state and lost a step's recorded children.
_PENDING = contextvars.ContextVar("jacopy_theorem_pending", default=None)


def _pending_put(key, value) -> None:
    new = dict(_PENDING.get() or {})
    new[key] = value
    _PENDING.set(new)


def _pending_take(key):
    current = _PENDING.get()
    if not current or key not in current:
        return None
    new = dict(current)
    value = new.pop(key)
    _PENDING.set(new)
    return value


def _context_registry():
    """The citing registry of the current proof context (``None`` when
    unknown or empty: membership then admits only registry-free members)."""
    from jacopy.proof.registry_facts import current_context

    ctx = current_context()
    return ctx[0] if ctx is not None else None

#: Re-entrancy guard for modulo-normalization matching (per thread /
#: task): while a nested modulo normalization runs, every
#: TheoremDefinition falls back to exact matching.
_IN_MODULO = contextvars.ContextVar("jacopy_theorem_in_modulo", default=False)
from jacopy.core.trust import same_structure as _same_structure  # noqa: E402  # noqa: E402 - the error hierarchy is the single source


@dataclass(frozen=True)
class CitationCheck:
    """Whether ``theorem`` may be cited in an engine."""

    ok: bool
    reasons: Tuple[str, ...] = ()
    legacy: bool = False
    missing: Tuple[object, ...] = ()
    #: where a citation may rewrite (the theorem's derived validity;
    #: decided per site at match time, never a reason to refuse)
    validity: object = None

    def __str__(self) -> str:
        if not self.ok:
            return "not citable: " + "; ".join(self.reasons)
        from jacopy.proof.validity import OnDomain

        if isinstance(self.validity, OnDomain):
            return f"citable at D(a) only, {self.validity.describe()}"
        return "citable"


#: ``check_citation(registry=…)`` sentinels: use the current proof
#: registry context / skip the registry requirements (the engine-bound
#: verdict; the registry part is checked per proof at match time).
REGISTRY_FROM_CONTEXT = object()
REGISTRY_SKIP = object()


def check_citation(theorem: Theorem, engine, *, allow_legacy: bool = False, registry=REGISTRY_FROM_CONTEXT) -> CitationCheck:
    """Compare the theorem's STRUCTURAL requirements with the engine's
    structures and declared rules.

    * a legacy record is citable only with ``allow_legacy=True`` (and
      then the citing result carries the marker);
    * every ``declared`` / ``structure`` requirement with an owner must
      be met by an engine structure of the same tree-visible name that
      the owner is a sub-structure of (same bundle, declarations ⊆) —
      the right NAME on a different structure is not enough;
    * a requirement without an owner (a structure-free declared rule)
      must be present as a registered assumption rule of the same name;
    * requirements are already transitive (``with_structural_requires``
      folds cited theorems' requirements in);
    * a record whose chain does not replay into its claim (``unreplayed``)
      is citable only with ``allow_legacy=True``;
    * every ``registry`` requirement (a registry answer the proof relied
      on) must be answered the same way by the
      citing ``registry`` — by default the current proof context
      (:func:`jacopy.proof.registry_facts.registry_context`); when no
      context is known a registry-dependent theorem is NOT citable."""
    from jacopy.proof.ownership import is_substructure, owner_name

    reasons = []
    missing = []
    legacy = theorem.legacy
    if legacy and not allow_legacy:
        reasons.append(
            f"theorem {theorem.name!r} has unverified requirements "
            f"({'; '.join(theorem.unverified_reasons())}); pass allow_legacy=True to cite "
            "it explicitly — the result will carry the 'unverified citation' marker"
        )
    unreplayed = theorem.unreplayed_reasons()
    if unreplayed and not legacy:
        legacy = True  # (reported like a legacy record: explicit opt-in only)
        if not allow_legacy:
            reasons.append(
                f"theorem {theorem.name!r} is requirements-derived but its chain is not replayed "
                f"({'; '.join(unreplayed)}); pass allow_legacy=True to cite it explicitly — "
                "every citing result carries the 'unreplayed' record"
            )
    if registry is not REGISTRY_SKIP:
        reasons.extend(_registry_reasons(theorem, registry))
    owners = dict(getattr(engine, "owners", {}) or {})
    rules = tuple(getattr(engine, "definitions", ()) or ())
    from jacopy.proof.expansion import effective_role

    keys = {_t_key_of(r) for r in rules if effective_role(r) == "assumption"}
    for a in theorem.requires:
        kind = _t_record_kind(a)
        if kind not in ("declared", "hypothesis", "caller", "structure"):
            continue
        if kind == "caller":
            from jacopy.proof.registry_facts import user_facts_of

            user = user_facts_of((a,))
            if user:
                # a caller declaration (jacopy.core.trust.UserDeclaration):
                # citable where the caller's class still states it; it is
                # inherited by the citing proof as the same caller record
                if not all(f.holds() for f in user):
                    reasons.append(f"requires {a.name}, which the caller's class no longer states")
                    missing.append(a)
                continue
        owner = _t_owner_of(a)
        if owner is not None:
            name = owner_name(owner)
            have = owners.get(name)
            if have is None:
                reasons.append(f"requires {a.name} of {owner!r}, but this engine has no structure named {name!r}")
                missing.append(a)
                continue
            if not is_substructure(owner, have):
                reasons.append(
                    f"requires {a.name} of {owner!r}; the engine's {name!r} is {have!r}"
                    + (f" with declarations {sorted(_t_claimed_declarations(have))}" if _t_claimed_declarations(have) is not None else "")
                    + " — the right name on a different or weaker structure does not satisfy it"
                )
                missing.append(a)
                continue
        if kind in ("declared", "hypothesis", "caller"):
            # the owner is necessary, not sufficient: the SAME licensing
            # rule (its structural key — class, structure, parameters such
            # as a connection or a frame) must be registered here
            rkey = _t_key_of(a)
            if rkey is None or rkey not in keys:
                reasons.append(
                    f"requires the declared rule {a.name!r}"
                    + (f" of {owner!r}" if owner is not None else "")
                    + ", which this engine does not register (the structure alone does not license it)"
                )
                missing.append(a)
    return CitationCheck(ok=not reasons, reasons=tuple(reasons), legacy=legacy, missing=tuple(missing),
                         validity=theorem.validity)


def _registry_reasons(theorem: Theorem, registry=REGISTRY_FROM_CONTEXT) -> Tuple[str, ...]:
    """Why the citing registry does not satisfy the theorem's registry
    requirements (``()`` when it does)."""
    from jacopy.proof.registry_facts import current_context

    facts = theorem.registry_facts
    if not facts:
        return ()
    if registry is REGISTRY_FROM_CONTEXT:
        ctx = current_context()
        if ctx is None:
            shown = "; ".join(f.describe() for f in facts[:3])
            return (
                f"theorem {theorem.name!r} depends on registry declarations ({shown}"
                + (f"; … {len(facts)} in all" if len(facts) > 3 else "")
                + ") but the citing registry is unknown — cite it under prove/normalize/a strategy "
                "with registry=…, or check_citation(..., registry=…)",
            )
        registry = ctx[0]
    return unmet_registry_reasons(facts, registry)


def _claim_of(theorem: Theorem) -> tuple:
    """``(requirements, free variables)`` of ``theorem``'s claim as ONE
    recorded equality (:meth:`TheoremDefinition.recorded_equality`): the
    requirements are read off the theorem's chain by the kernel's replay (a
    computation about the theorem's own claim: like every computation it
    starts at no site, also when a rule builds the citation while it is
    asked at one). THE one record a citation is judged from
    (:func:`jacopy.core.index.claim_requirements`).

    The requirements are ``None`` when the claim cannot be used as a
    recorded equality: it is a fact about one name (some step mentions the
    name with no requirement) under a hypothesis about that same name. A
    chain that does not replay into the claim states nothing by a replay:
    the record's own ``index`` requirements stand as written (those of
    :func:`~jacopy.proof.registry_facts.stated_requirements`, which the
    record's ``requires`` list) — about a position (the frame alone) or a
    variable outside the claim; one about a NAME of the claim is again a
    hypothesis about one name."""
    from jacopy.core.binding import free_vars
    from jacopy.core.index import requirements_among
    from jacopy.proof.registry_facts import index_requirements_of

    about = free_vars(theorem.lhs) | free_vars(theorem.rhs)
    steps = tuple(getattr(theorem.proof, "steps", theorem.proof) or ())
    if any(requirements_among(getattr(s, "registry_facts", ())) for s in steps):
        from jacopy.proof.replay import chain_shape

        shape = chain_shape(theorem.lhs, theorem.rhs, steps, claim=True)
        if shape.ok:
            return shape.claim, about
    written = index_requirements_of(theorem.requires)
    if any(r.position is None and r.var in about for r in written):
        return None, about
    return tuple(written), about


def unmet_registry_reasons(facts, registry) -> Tuple[str, ...]:
    """THE judgment of registry hypotheses against a registry (``()`` when
    ``registry`` answers every fact the same way): shared by a citation
    (:func:`check_citation`, the cited record's facts against the citing
    registry) and THE kernel (:func:`jacopy.proof.result.certify`, a
    chain's facts against its goal's registry; K-SAG F25-4, K2 K-2) — one
    question, one answer."""
    from jacopy.proof.registry_facts import answer, unmet

    bad = unmet(facts, registry)
    if not bad:
        return ()
    out = []
    for f in bad[:5]:
        here = answer(registry, f)
        now = "nothing declared" if here is None else f"{here[0].__name__}{dict(here[1]) or ''}"
        out.append(f"registry declaration missing: the proof relied on {f.describe()}; the citing registry has {now}")
    if len(bad) > 5:
        out.append(f"… {len(bad)} registry requirements unmet in all")
    return tuple(out)


# --------------------------------------------------------------------- #
# Derived-rule bridge                                                    #
# --------------------------------------------------------------------- #


class TheoremDefinition(Definition):
    """A derived rewrite rule backed by a proven :class:`Theorem`.

    Rewrites nodes structurally equal to ``theorem.lhs`` into
    ``theorem.rhs``. With ``reverse=True`` the orientation flips
    (``rhs → lhs``) — some citations close a proof only in the other
    direction. ``theorem_proof_builder`` returns the stored chain, so
    the engine tags the step ``"theorem"`` and, in foundational mode,
    inlines the derivation.
    """

    role = "theorem"

    def __init__(
        self,
        theorem: Theorem,
        *,
        reverse: bool = False,
        modulo=None,
        modulo_max_steps: int = 4096,
        allow_legacy: bool = False,
        unverified: bool = False,
    ) -> None:
        if type(theorem) is not Theorem:
            # exact type: a subclass could override the verdict
            # properties (legacy, chain_replayed, requires)
            raise TypeError("TheoremDefinition expects a Theorem (not a subclass)")
        self._theorem = theorem
        self._reverse = bool(reverse)
        self._modulo = modulo
        self._modulo_max_steps = modulo_max_steps
        self._allow_legacy = bool(allow_legacy)
        # the record was taken from a TheoremBook under its explicit
        # ``unverified`` flag: the citation is a legacy assumption of the
        # citing proof, whatever the record's own requirements say
        self.unverified = bool(unverified)
        # citation check: None = not bound to an engine
        # yet — only the legacy rule applies; a bound copy carries the
        # engine's verdict
        # the engine-bound verdict memo: ONE value ``(key, CitationCheck)``
        # replaced atomically (a reader never sees one verdict with another
        # engine state's key)
        self._verdict = None
        self._engine = None
        # what the cited claim was established under (:meth:`recorded_equality`): a function of the record
        # alone, read off its chain here, once (no state is written after construction)
        self._claim = _claim_of(theorem)
        direction = "⇐" if self._reverse else "⇒"
        self.name = f"theorem {theorem.name} {direction}: {theorem.statement}"
        if theorem.legacy:
            self.name += "  [LEGACY: unverified requirements]"
        elif unverified:
            self.name += "  [UNVERIFIED: recorded as an assumption]"
        self.owner = _t_owner_of(theorem)  # a citation is owned by the theorem's structure
        from jacopy.proof.validity import OnDomain, anchor_of

        src = theorem.rhs if self._reverse else theorem.lhs
        # where the theorem may be substituted is derived from its chain:
        # an applied equality (agreement on generators) rewrites only
        # ``Act(lhs, a)`` with ``a`` in its domain (J-002)
        self._validity = theorem.validity
        if isinstance(self._validity, OnDomain):
            self.name += f"  [{self._validity.describe()}]"
        self.anchor = anchor_of(self._validity, src)

    @property
    def theorem(self) -> Theorem:
        return self._theorem

    @property
    def allow_legacy(self) -> bool:
        return self._allow_legacy

    def recorded_equality(self):
        """The cited claim as ONE recorded equality: ``(requirements, free
        variables)`` (:meth:`jacopy.proof.expansion.Definition.recorded_equality`).
        The requirements are read off the theorem's own chain by the kernel's
        replay (:attr:`jacopy.proof.replay.ChainShape.claim`): for every
        variable all of whose steps state a requirement, those requirements —
        the claim holds for every value in their ranges, so the citation may
        be used under a sum ranging inside them, and where the variable is
        free under the convention they record. A variable some step mentions
        with no requirement has none: the claim is a fact about that one
        name, usable only where the name is free. The requirements are
        ``None`` for a claim that is no usable record (:func:`_claim_of`: a
        hypothesis about a name the claim is a one-name fact about). This is
        THE record of the citation: the firing gate asks the scope check of
        it and records what the use rests on; nothing else is asked of the
        theorem's label requirements."""
        return self._claim

    # ---- binding to an engine ------------------------------------------- #

    def bound_to(self, engine) -> "TheoremDefinition":
        """A copy bound to ``engine``, with the citation check run
        against that engine's structures (the caller's object stays
        unbound and reusable). A blocked citation stays inert and the
        engine's ``assembly_report`` says why."""
        import copy

        from jacopy.core.trust import _rebuild_from_recipe, _rule_recipe

        # a NEW citation built by the public constructor from the same
        # arguments (a rule is an immutable value: copying it gives itself)
        recipe = _rule_recipe(self)
        bound = _rebuild_from_recipe(*recipe) if recipe is not None else copy.copy(self)
        bound._engine = engine
        bound._verdict = None
        bound._recheck()
        return bound

    def _recheck(self) -> CitationCheck:
        """(Re)run the check when the bound engine's structures changed
        since the last verdict — citations are often registered BEFORE
        the structure's own rules, so the verdict must follow the
        engine's current owners, not the registration moment."""
        engine = self._engine
        owners = getattr(engine, "owners", {}) or {}
        key = (getattr(engine, "version", None), tuple((n, id(o)) for n, o in owners.items()))
        memo = self._verdict
        if memo is not None and memo[0] == key:
            return memo[1]
        check = check_citation(self._theorem, engine, allow_legacy=self._allow_legacy, registry=REGISTRY_SKIP)
        self._verdict = (key, check)
        report = getattr(engine, "assembly_report", None)
        if report is not None:
            if not check.ok:
                report.append(f"theorem {self._theorem.name!r}: NOT citable here — " + "; ".join(check.reasons))
            elif check.legacy:
                report.append(f"theorem {self._theorem.name!r}: LEGACY citation allowed explicitly (unverified requirements)")
            else:
                report.append(f"theorem {self._theorem.name!r}: citable (requirements met)")
        return check

    @property
    def check(self) -> CitationCheck:
        """The citation verdict: the bound engine's (against its current
        structures), or (unbound) the legacy rule alone."""
        if self._engine is not None:
            return self._recheck()
        if self._theorem.legacy and not self._allow_legacy:
            return CitationCheck(False, (f"theorem {self._theorem.name!r} has unverified requirements; "
                                         "pass allow_legacy=True to cite it explicitly",), legacy=True)
        if self._theorem.unreplayed_reasons() and not self._allow_legacy:
            return CitationCheck(False, (f"theorem {self._theorem.name!r}: chain not replayed; "
                                         "pass allow_legacy=True to cite it explicitly",), legacy=True)
        return CitationCheck(True, legacy=self._theorem.legacy or bool(self._theorem.unreplayed_reasons()))

    @property
    def citable(self) -> bool:
        return self.check.ok

    @property
    def blocked(self) -> Tuple[str, ...]:
        return self.check.reasons

    @property
    def source(self):
        """The cited theorem's literature source (display metadata)."""
        return getattr(self._theorem, "source", None)

    def _source(self) -> Expr:
        return self._theorem.rhs if self._reverse else self._theorem.lhs

    def _target(self) -> Expr:
        return self._theorem.lhs if self._reverse else self._theorem.rhs

    def matches(self, expr: Expr) -> bool:
        # An identity rewrite (lhs == rhs — degenerate instances can
        # normalize to 0 = 0) would fire forever; stay inert instead.
        if self._source() == self._target():
            return False
        if not self.citable:
            return False  # requirements not met here, or a legacy record without the opt-in
        if not self._matches_site(expr):
            return False
        # the registry requirements are checked per PROOF against the
        # citing registry context: a theorem
        # proved with ``x`` Scalar does not fire where ``x`` is not
        if _registry_reasons(self._theorem):
            _pending_take(("modulo", id(self), expr))
            return False
        # the LABEL requirements are checked per SITE, by the firing gate, from the one record of the claim
        # (recorded_equality): a record proved for an index c of a frame is cited where c is free (the
        # requirement becomes the citing step's) or under a binder of c that ranges inside that frame — THE
        # scope check at the citing site (jacopy.core.index.usable), asked once
        return True

    def _matches_site(self, expr: Expr) -> bool:
        """THE substitution decision (:func:`jacopy.proof.validity.admits`)
        for an object equality's site (the theorem's side itself, or the
        sum-subset / modulo recognitions of it — congruence, so only for
        a ``Universal`` theorem) or an applied equality's site
        ``Act(side, a)`` with ``a`` in the domain (membership reads are
        the citing step's hypotheses)."""
        from jacopy.proof.validity import Universal, admits

        if isinstance(self._validity, Universal):
            return (admits(self._validity, self._source(), expr) is not None
                    or self._matches_sum_subset(expr) or self._matches_modulo(expr))
        return admits(self._validity, self._source(), expr, _context_registry()) is not None

    @staticmethod
    def _term_count(expr: Expr) -> int:
        if expr == Integer(0):
            return 0
        if isinstance(expr, Sum):
            return len(expr.children)
        return 1

    def _matches_sum_subset(self, expr: Expr) -> bool:
        # Sum-subset citation: a proven Sum instance
        # covers a subset of a larger Sum's terms —
        # Σ(A ∪ B) = Σ(A) + Σ(B) and Σ(A) = rhs replaces A by rhs.
        # Admitted only when the rhs has STRICTLY FEWER terms than
        # the covered subset (rhs = 0, or e.g. a 2→1 bracket
        # rearrangement), so the total term count strictly decreases
        # and the rewrite terminates.
        src = self._source()
        return (
            isinstance(src, Sum)
            and isinstance(expr, Sum)
            and self._term_count(self._target())
            < len(src.children)
            and len(expr.children) > len(src.children)
            and _sum_multiset_contains(expr.children, src.children)
        )



    def _matches_modulo(self, expr: Expr) -> bool:
        """MODULO-NORMALIZATION matching: the candidate
        Sum matches when ``NF(expr − lhs)`` (normalized by the
        ``modulo`` engine) has STRICTLY fewer terms than ``expr``
        (counting the rhs about to be added back). Soundness: the
        rewrite emits ``NF(expr − lhs) + rhs``, and
        ``expr = (expr − lhs) + lhs = NF(expr − lhs) + rhs`` — every
        equality is a registered-rule application plus the cited
        theorem. Termination: strict term-count decrease. No new
        mathematical content: this only lets an already-proven
        instance be RECOGNIZED where normal-form timing hid it."""
        if self._modulo is None or _IN_MODULO.get():
            return False
        src = self._source()
        if not (isinstance(expr, Sum) and isinstance(src, Sum)):
            return False
        if len(expr.children) < 2:
            return False
        # Cost gate: modulo matching runs a full normalization per
        # attempt, so restrict it to STALL-SIZED sums (residual
        # shapes) — never the giant intermediate sums of a hot
        # expansion loop (measured: minutes instead of seconds).
        if len(expr.children) > len(src.children) + 4:
            return False
        diff_seed = Sum(
            *expr.children,
            *(Neg(t) for t in src.children),
        )
        # the ONE normalization loop, in the citing registry context, every
        # step RECORDED with its registry facts: the modulo engine's rules
        # may be explicit assumptions and the passes registry-aware — the
        # recorded steps become children of the citation step, so the
        # citing result's requirements include exactly what the equality
        # ``expr = NF(expr − lhs) + rhs`` depends on. The normalization
        # runs in an EVIDENCE read scope: the answers that only steered it
        # (candidates of the modulo engine that did not fire) are not
        # hypotheses of the citing step (J-012). While it runs every
        # TheoremDefinition falls back to exact matching (sound — the
        # nested pass just sees fewer rewrites; no regress).
        # The normalized expression is BUILT FROM THE SITE this citation is
        # asked at, and its normal form becomes this citation's rewrite: the
        # one computation a rule starts that is about the asking site. It
        # says so (inherit_site): a label the site's binders bind stays
        # bound in it, and what its membership judgments assume, this
        # firing assumes.
        from jacopy.core.index import inherit_site
        from jacopy.core.registry import evidence_reads
        from jacopy.proof.normalize import normalize
        from jacopy.proof.registry_facts import current_context

        ctx = current_context()
        registry = ctx[0] if ctx is not None else None
        token = _IN_MODULO.set(True)
        try:
            with evidence_reads(), inherit_site():
                nf = normalize(self._modulo, diff_seed, registry, rounds=12,
                               max_steps=self._modulo_max_steps, record=True)
        except (JacoPyError, RuntimeError):
            # the modulo engine cannot normalize the candidate (a refused
            # rule, a budget): no match — sound, the citation stays exact
            return False
        finally:
            _IN_MODULO.reset(token)
        if not nf.converged:
            return False
        diff, recorded = nf.expr, tuple(nf.chain)
        if (
            self._term_count(diff)
            + self._term_count(self._target())
            >= len(expr.children)
        ):
            return False
        _pending_put(("modulo", id(self), expr), (diff, diff_seed, tuple(recorded)))
        return True

    def rewrite(self, expr: Expr) -> Expr:
        from jacopy.proof.validity import Universal, apply_at

        if not isinstance(self._validity, Universal):
            out = apply_at(self._validity, self._source(), self._target(), expr, _context_registry())
            if out is None:
                raise JacoPyValueError(f"theorem {self._theorem.name!r}: {expr._repr_inner()[:120]} is not a site "
                                       f"of the applied equality ({self._validity.describe()})")
            return out
        if expr == self._source():
            return self._target()
        pending = _pending_take(("modulo", id(self), expr))
        if pending is not None:
            diff, seed, recorded = pending
            from jacopy.proof.step import ProofStep, _mint

            _pending_put(("side", id(self), expr), (_mint(ProofStep(
                seed, diff, rule=f"modulo normalization for theorem {self._theorem.name}",
                justification="NF(expr − lhs) by the modulo engine; expr = NF(expr − lhs) + rhs",
                children=list(recorded), key=("theorem-modulo", self._theorem.name),
            )),))
            target = self._target()
            parts = []
            for piece in (diff, target):
                if piece == Integer(0):
                    continue
                parts.extend(
                    piece.children
                    if isinstance(piece, Sum)
                    else [piece]
                )
            return Sum.make(*parts)
        if not self._matches_sum_subset(expr):
            # no match decided here: never guess a branch (gate 2 S-2)
            raise JacoPyValueError(
                f"theorem {self._theorem.name!r}: rewrite at {expr._repr_inner()[:120]} without a matching site"
            )
        remaining = list(expr.children)
        for t in self._source().children:
            remaining.remove(t)
        target = self._target()
        if target == Integer(0):
            return Sum.make(*remaining)
        extra = (
            list(target.children)
            if isinstance(target, Sum)
            else [target]
        )
        return Sum.make(*remaining, *extra)

    def side_steps(self, expr: Expr):
        """The recorded modulo normalization of the rewrite just made at
        ``expr`` (attached under the citation step by the engine)."""
        side = _pending_take(("side", id(self), expr))
        return side if side is not None else ()

    def theorem_proof_builder(self):
        chain = self._theorem.proof

        def _builder(_matched: Expr) -> ProofChain:
            return chain

        return _builder


def cite(
    engine: ExpansionEngine,
    book: TheoremBook,
    *names: str,
    reverse: bool = False,
    allow_legacy: bool = False,
) -> ExpansionEngine:
    """Register the named theorems on ``engine`` as derived rules.

    Mutates and returns ``engine`` for chaining. Citation is the ONLY
    sanctioned way a proven result enters a proof (definition policy
    §2) — derived rules are never part of the always-on engines.

    A record the book holds as UNVERIFIED (legacy requirements) is
    cited only with ``allow_legacy=True`` — explicitly, never silently
    (:class:`LegacyTheoremError` otherwise); the citing result then
    carries the "unverified citation" marker.
    """
    for n in names:
        thm = book.get(n)
        unverified = not book.is_verified(n)
        unreplayed = thm.unreplayed_reasons()
        if (thm.legacy or unverified or unreplayed) and not allow_legacy:
            why = (
                "; ".join(thm.unverified_reasons()) if thm.legacy
                else "the book holds it as an explicit unverified assumption" if unverified
                else "its chain is not replayed: " + "; ".join(unreplayed)
            )
            raise LegacyTheoremError(
                f"theorem {n!r} is not a verified record ({why}); "
                "cite it explicitly with allow_legacy=True — the result will carry the marker"
            )
        engine.register(TheoremDefinition(thm, reverse=reverse, allow_legacy=allow_legacy, unverified=unverified))
    return engine


#: Process-wide default book. Central-code modules register their
#: proven theorems here; proofs cite them by name.
theorem_book = TheoremBook()
