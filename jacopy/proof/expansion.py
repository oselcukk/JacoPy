"""
Definition-based expansion.

A :class:`Definition` is a local rewrite rule keyed to a predicate on
an expression subtree: *if this shape appears, replace it with this*.
The :class:`ExpansionEngine` walks an expression bottom-up, fires
registered definitions at the first matching site, and records each
rewrite as a :class:`ProofStep` so the caller can reconstruct the
sequence of unfolds.

The engine is deliberately narrow: it only expands definitions. Koszul
signs, Leibniz distribution, and collecting like terms are *not* its
job, those live in :mod:`jacopy.algorithms` and the strategies layer
runs them afterward. Keeping the two concerns separate matches the
plan's "expand definitions first, then simplify" proof shape, and it
means a strategy can choose when to interleave or defer each pass.

Built-in definitions live in this module. More can be plugged in via
:meth:`ExpansionEngine.register`.
"""

from __future__ import annotations
from jacopy.core.trust import key_of as _t_key_of

from abc import ABC, abstractmethod
from typing import List, Optional, Tuple

from jacopy.algebra.derivation import Act, Derivation, compose, degree_of
from jacopy.core.traverse import iter_sites
from jacopy.core.expr import Expr, Integer, Neg, Product, Sum
from jacopy.core.registry import PropertyRegistry
from jacopy.core.symbolic_degree import Degree
from jacopy.proof.registry_facts import current_context
from jacopy.proof.step import ProofStep, _mint, classification_label
from jacopy.core.trust import rule_owner as _trust_rule_owner
from jacopy.bibliography import rule_source as _rule_source



# --------------------------------------------------------------------- #
# Definition base class                                                  #
# --------------------------------------------------------------------- #


#: Rule attributes that carry trust and are fixed once construction ends.
_SEALED_RULE_ATTRS = ("role", "unverified", "owner", "identity")

import contextlib as _contextlib  # noqa: E402
import contextvars as _contextvars  # noqa: E402

#: THE engine boundary's log (K-SAG F25 round 2, item 5): a rule whose
#: ``matches`` / ``rewrite`` raised does not fire there (the site stays
#: inert — not firing never proves anything); the event is recorded
#: here so the verdict can state it (:func:`rule_incidents`)
_INCIDENTS = _contextvars.ContextVar("jacopy_rule_incidents", default=None)

#: THE engine epoch (K-SAG F26 I3): one process-wide counter that moves with
#: every rule registration on ANY engine (a rule's own modulo engine
#: included); the expansion pass memo (:mod:`jacopy.proof.empty_memo`)
#: compares it instead of enumerating the engines a rule may run
_ENGINE_EPOCH = [0]

#: the observation the pass memo hands to the NEXT firing-gate call on this
#: thread (``.obs``; taken and cleared at the gate's entry)
import threading as _threading  # noqa: E402

_OBSERVING = _threading.local()


def _empty_memo_open(engine):
    """The pass memo of one expansion pass of ``engine``
    (:func:`jacopy.proof.empty_memo.open_memo`), or ``None`` (off)."""
    from jacopy.proof import empty_memo  # noqa: WPS433

    if not (empty_memo.ENABLED or empty_memo.SHADOW):
        return None
    return empty_memo.open_memo(engine)


@_contextlib.contextmanager
def rule_incidents():
    """Collect, as a list of ``(rule name, exception)``, every rule that
    raised inside the block and was therefore not applied (THE engine
    boundary, :meth:`ExpansionEngine._firings`)."""
    log: list = []
    token = _INCIDENTS.set(log)
    try:
        yield log
    finally:
        _INCIDENTS.reset(token)


#: THE caller's interrupt test, defined below the engine (:mod:`jacopy.core.interrupt`, so that the core modules and
#: the model oracle ask it without importing the engine) and re-exported here (K-SAG F26 package follow-up round 2,
#: item 1)
from jacopy.core.interrupt import caller_interrupt  # noqa: E402


def _rule_raised(d, exc: BaseException) -> None:
    """Record that the rule ``d`` raised ``exc`` (it does not fire there) — unless ``exc`` is the caller's
    interrupt (:func:`caller_interrupt`), which is re-raised: the engine boundary never swallows it."""
    if caller_interrupt(exc):
        raise exc
    log = _INCIDENTS.get()
    if log is not None and len(log) < 64:
        log.append((getattr(d, "name", None) or type(d).__name__, exc))


def _no_expression(d, value) -> BaseException:
    """THE firing gate's refusal of a rewrite that is no :class:`~jacopy.core.expr.Expr` (a ``str``, ``None``):
    a :class:`~jacopy.errors.JacoPyTypeError` naming the rule and the type it returned, raised right after the
    rule returned it. When ``d`` is a CALLER's rule (not one of the library's rule classes,
    :func:`is_library_rule`) the exception carries ``callers_rewrite`` = (the rule's name, the type's name): the
    caller's code took part in the failure, though no frame of it is on the traceback (K-SAG F26 package
    follow-up round, item 4: before, the proof entry read the gate frame's local variables to tell). A library
    rule's value is the library's failure (no mark)."""
    from jacopy.errors import JacoPyTypeError  # noqa: WPS433

    name = getattr(d, "name", None) or type(d).__name__
    exc = JacoPyTypeError(f"the rule {name} returned a {type(value).__name__}, not an expression")
    if not is_library_rule(d):
        exc.callers_rewrite = (str(name), type(value).__name__)
    return exc


def callers_rewrite(exc: BaseException):
    """``(rule name, type name)`` when ``exc`` is THE firing gate's refusal of a CALLER's rule's rewrite that is
    no expression (:func:`_no_expression`), else ``None``."""
    from jacopy.errors import JacoPyTypeError  # noqa: WPS433

    if not isinstance(exc, JacoPyTypeError):
        return None
    mark = getattr(exc, "callers_rewrite", None)
    if isinstance(mark, tuple) and len(mark) == 2:
        return mark
    return None


def _one_shot(init):
    """``init`` guarded so that it runs only while the rule is being
    BUILT: calling ``__init__`` again on a constructed rule (or a copy of
    one) raises, before any field changes — what a rule rewrites and the
    record sealed for it at construction are one thing (review S-22/S-23)."""

    def __init__(self, *args, **kwargs):
        from jacopy.core.trust import rule_is_sealed

        if rule_is_sealed(self):
            from jacopy.errors import JacoPyAttributeError

            raise JacoPyAttributeError(
                f"{type(self).__name__} is already constructed: a rule is built once (re-initialising it "
                "would change what it rewrites while its sealed record stays)"
            )
        return init(self, *args, **kwargs)

    for attr in ("__doc__", "__name__", "__qualname__", "__module__"):
        try:
            setattr(__init__, attr, getattr(init, attr))
        except (AttributeError, TypeError):
            pass
    _ONE_SHOT_INITS.add(__init__)
    return __init__


#: the guarded constructors (identity, never an attribute the function reports)
import weakref as _weakref  # noqa: E402

_ONE_SHOT_INITS: "_weakref.WeakSet" = _weakref.WeakSet()


def is_one_shot_init(fn) -> bool:
    return fn in _ONE_SHOT_INITS


class _RuleMeta(type(ABC)):
    """Marks a rule constructed once its whole ``__init__`` chain has run:
    from then on its trust-carrying attributes cannot be reassigned, and
    its ``__init__`` cannot run again."""

    def __new__(mcls, name, bases, ns, **kw):
        init = ns.get("__init__")
        if init is not None and not is_one_shot_init(init):
            ns["__init__"] = _one_shot(init)
        cls = super().__new__(mcls, name, bases, ns, **kw)
        # does the rule class (or a rule base of it) declare its requirements? (the undeclared-rule
        # ratchet, tests/test_contract_rule_requirements.py; K-SAG F25-6 pilot P1)
        req = getattr(cls, "requirements", None)
        type.__setattr__(cls, "REQUIRES_DECLARED", req is not None and not getattr(req, "_undeclared", False))
        # an __init__ inherited from a mixin that is not a rule: guard it here
        for klass in cls.__mro__:
            if "__init__" in klass.__dict__:
                resolved = klass.__dict__["__init__"]
                if klass is not object and not is_one_shot_init(resolved):
                    type.__setattr__(cls, "__init__", _one_shot(resolved))
                break
        return cls

    def __setattr__(cls, name, value):
        if name == "__init__" and not is_one_shot_init(value):
            value = _one_shot(value)
        super().__setattr__(name, value)

    def __call__(cls, *args, **kwargs):
        from jacopy.core.trust import _seal_rule

        # the arguments a rule is built from are its pickle recipe. The
        # recipe is a snapshot of the builtin containers among them, taken
        # BEFORE construction (a constructor that consumes its list still
        # rebuilds the same rule); everything else — iterators and
        # user-defined iterables included — is kept as given and never
        # consumed (round 11, K-86/K-87/C6: pickling then works or fails on
        # that object's own terms)
        recipe = (_snapshot(args, {}), _snapshot(kwargs, {}))
        obj = super().__call__(*args, **kwargs)
        # a constructed rule is an immutable VALUE: its public containers
        # are frozen (list -> FrozenList, set -> FrozenSet, dict ->
        # FrozenDict, recursively: still a list / set / dict for reads), so
        # no public attribute value can change in place, and a live rule's
        # public attribute values equal its pickle's (rounds 11-12, K-88/M-13)
        _freeze_public_state(obj)
        object.__setattr__(obj, "_constructed", True)
        # owner, citation key and "unverified" are snapshotted here: every
        # trust decision reads the snapshot (jacopy.core.trust)
        _seal_rule(obj, *recipe)
        return obj


def _snapshot(value, memo):
    """A copy of the BUILTIN containers in ``value`` (list / tuple / dict /
    set / frozenset, recursively, same types, exact types only); every other
    object is kept as is — the structures, Exprs and theorems a rule is
    built from are values, and an iterator or a user iterable is never
    consumed. ``memo`` keeps shared and self-containing containers."""
    t = type(value)
    if t not in (list, tuple, dict, set, frozenset):
        return value
    key = id(value)
    if key in memo:
        return memo[key]
    if t is list:
        new = []
        memo[key] = new
        new.extend(_snapshot(v, memo) for v in value)
        return new
    if t is dict:
        new = {}
        memo[key] = new
        for k, v in value.items():
            new[k] = _snapshot(v, memo)
        return new
    # tuple / set / frozenset: their items cannot contain the container itself
    # except through a list or dict, which the memo already holds
    new = t(_snapshot(v, memo) for v in value)
    memo[key] = new
    return new


from jacopy.core.frozen import FrozenDict, FrozenList, FrozenSet  # noqa: E402 - the frozen containers


def slot_names(cls) -> tuple:
    """THE slot names of ``cls`` along its MRO, as stored on the instance:
    a string ``__slots__`` is one name, a private ``__x`` slot is its
    mangled ``_Class__x`` (``copyreg._slotnames``, the names pickle uses);
    ``__dict__`` / ``__weakref__`` are not state (round 12, M-12 / K-92)."""
    import copyreg

    return tuple(n for n in copyreg._slotnames(cls) if n not in ("__dict__", "__weakref__"))


def _freeze(value, memo, active):
    """``value`` with its builtin containers made read-only (exact types):
    ``list`` -> :class:`FrozenList`, ``set`` -> :class:`FrozenSet`, ``dict``
    -> :class:`FrozenDict`, tuples rebuilt around frozen items; ``memo``
    (id -> frozen) makes a shared DAG linear and keeps a list / dict that
    contains itself (round 12, M-13 / K-94). A cycle that passes through a
    TUPLE cannot be rebuilt (a tuple is built after its items): refused,
    naming the freeze, whichever container the walk meets first (rounds
    12-13, K-95 / K-102). ``active``: the containers being frozen, in walk
    order, as ``[(id, is_tuple)]``."""
    t = type(value)
    if t not in (list, tuple, dict, set):
        return value
    key = id(value)
    for i, (k, _) in enumerate(active):
        if k == key:
            if any(is_tuple for _, is_tuple in active[i:]):
                from jacopy.errors import JacoPyValueError

                raise JacoPyValueError(
                    "a rule's public containers are frozen at construction: a cycle through a tuple "
                    "cannot be frozen (hold lists instead)"
                )
            return memo[key]  # a list / dict cycle: the frozen container being filled
    if key in memo:
        return memo[key]
    active.append((key, t in (tuple, set)))
    try:
        if t is list:
            new = FrozenList.__new__(FrozenList)
            memo[key] = new
            list.extend(new, [_freeze(v, memo, active) for v in value])
            object.__setattr__(new, "_sealed", True)
        elif t is dict:
            new = FrozenDict.__new__(FrozenDict)
            memo[key] = new
            dict.update(new, [(k, _freeze(v, memo, active)) for k, v in value.items()])
            object.__setattr__(new, "_sealed", True)
        elif t is set:
            new = FrozenSet(_freeze(v, memo, active) for v in value)
        else:
            new = tuple(_freeze(v, memo, active) for v in value)
    finally:
        active.pop()
    memo[key] = new
    return new


def _freeze_public_state(obj) -> None:
    memo, active = {}, []
    try:
        d = object.__getattribute__(obj, "__dict__")
    except AttributeError:
        d = {}
    for k, v in list(d.items()):
        if not k.startswith("_"):
            frozen = _freeze(v, memo, active)
            if frozen is not v:
                d[k] = frozen
    for slot in slot_names(type(obj)):
        if slot.startswith("_") or slot in d:
            continue  # a private (or name-mangled) slot is internal
        try:
            v = object.__getattribute__(obj, slot)
        except AttributeError:
            continue
        frozen = _freeze(v, memo, active)
        if frozen is not v:
            object.__setattr__(obj, slot, frozen)


def _rebuild_unsealed(cls, state):
    """Inverse of :meth:`Definition.__reduce_ex__` for a rule that never
    completed construction (it stays unsealed: no licence)."""
    new = cls.__new__(cls)
    object.__getattribute__(new, "__dict__").update(state)
    return new


#: class name -> the classes of that name marked :attr:`Definition.accepted_theorem`
#: or :attr:`Definition.cited_theorem` (filled by ``Definition.__init_subclass__``;
#: the lookup honours a LIBRARY class only)
_ACCEPTED_THEOREMS: dict = {}


class Definition(ABC, metaclass=_RuleMeta):
    """A single rewrite rule keyed to a local pattern.

    Subclasses provide :meth:`matches` (does ``expr`` fit the left-hand
    side?) and :meth:`rewrite` (produce the right-hand side). The
    :attr:`name` is used verbatim in the :class:`ProofStep` rule field.

    A definition is classified as an **axiom** by default, the engine
    tags its :class:`ProofStep` with ``provenance_tag="axiom"``. A
    subclass that represents a *theorem* overrides
    :meth:`theorem_proof_builder` to return a callable producing the
    sub-proof; in foundational mode the engine then attaches that
    sub-proof under the step as children. Efficient mode still tags the
    step ``"theorem"`` but skips sub-proof construction, so the same
    definition serves both proof modes.
    """

    name: str = "definition"

    def __setattr__(self, name, value):
        # the trust invariant (jacopy.core.trust): a rule's role, its
        # "unverified" marker, its licence owner and its identity are fixed
        # when it is built; a later assignment would turn an assumption
        # into a silent definition or move its licence to another structure
        if getattr(self, "_constructed", False) and (name in _SEALED_RULE_ATTRS or not name.startswith("_")):
            from jacopy.errors import JacoPyAttributeError

            if name in _SEALED_RULE_ATTRS:
                raise JacoPyAttributeError(
                    f"{type(self).__name__}.{name} is fixed once the rule is constructed "
                    "(its role comes from its class; its owner is the structure it was built for)"
                )
            # a constructed rule is an immutable VALUE (round 10): its public
            # state is what its constructor made — the only state a copy shares
            # and a pickle rebuilds (private ``_`` caches are internal)
            raise JacoPyAttributeError(
                f"{type(self).__name__}.{name}: a constructed rule is an immutable value "
                "(set it in the constructor)"
            )
        object.__setattr__(self, name, value)

    def __delattr__(self, name):
        # deleting is changing (gate 2 round 11, K-89): the same gate as an assignment
        if getattr(self, "_constructed", False) and (name in _SEALED_RULE_ATTRS or not name.startswith("_")):
            from jacopy.errors import JacoPyAttributeError

            raise JacoPyAttributeError(
                f"{type(self).__name__}.{name}: a constructed rule is an immutable value (it cannot be deleted)"
            )
        object.__delattr__(self, name)

    # -- a constructed rule is an immutable VALUE (jacopy.core.trust) --- #
    # copy / deepcopy return the rule itself (they never consult a memo);
    # pickling rebuilds it through its public constructor, so its seal is
    # minted again, never transported (gate rounds 8-9: memo redirection
    # is no longer a concept).

    def __copy__(self):
        from jacopy.core.trust import rule_is_sealed

        if rule_is_sealed(self):
            return self
        cls = type(self)
        new = cls.__new__(cls)
        object.__getattribute__(new, "__dict__").update(object.__getattribute__(self, "__dict__"))
        return new

    def __deepcopy__(self, memo):
        import copy as _copy

        from jacopy.core.trust import rule_is_sealed

        if rule_is_sealed(self):
            return self
        cls = type(self)
        new = cls.__new__(cls)
        memo[id(self)] = new
        object.__getattribute__(new, "__dict__").update(
            _copy.deepcopy(object.__getattribute__(self, "__dict__"), memo)
        )
        return new

    def __reduce_ex__(self, protocol):
        record = _pickle_record(self)
        if record is not None:
            # ONE record per rule object (round 13, K-97): every place a pickle
            # meets this rule — an engine's rule list, its state, outside it —
            # resolves to the same rebuilt rule
            return (_build_record, (record,))
        return (_rebuild_unsealed, (type(self), dict(object.__getattribute__(self, "__dict__"))))

    #: Optional dispatch anchor: the Expr class (or tuple of classes)
    #: this definition's LHS is rooted at. When set, the engine only
    #: consults the rule on nodes of that type (via an MRO-indexed
    #: lookup) instead of trying every rule at every node. ``None``
    #: keeps the rule in the always-consulted fallback list.
    anchor = None

    #: The structure this rule was built for: the
    #: algebroid of a declared axiom, the theorem's owner for a cited
    #: theorem, … ``None`` for structure-free rules. The engine refuses
    #: two rules whose owners share a tree-visible name but differ
    #: (:mod:`jacopy.proof.ownership`).
    owner = None

    #: What the rule IS, logically: ``"definition"`` —
    #: a definitional unfolding or a structural law (no assumption);
    #: ``"assumption"`` — a DECLARED axiom of a structure (the
    #: ``*Declaration`` rules), i.e. a hypothesis the proof depends on;
    #: ``"theorem"`` — a cited proven result. ``ProofResult.from_chain``
    #: reads it from the fired steps; a step whose rule recorded no
    #: role is kept as a LEGACY assumption, never dropped.
    role = "definition"

    #: Explicitly-unverified citation (a TheoremBook record marked
    #: ``unverified``): its steps are classified as legacy assumptions.
    unverified = False

    #: Structural IDENTITY of the rule:
    #: ``None`` by default — the rule is never deduplicated by identity
    #: and its :attr:`key` falls back to ``(class name, display name)``.
    #: A rule that gives one returns ``(class, structure identity,
    #: mathematical parameters)``: two rules with equal identity are the
    #: same rule (an explicit assumption instance, a declared axiom of
    #: a structure with its parameters …).
    identity = None

    #: Literature source of the rule (metadata only): a
    #: :class:`jacopy.bibliography.Citation` — or a tuple of them —
    #: built with :func:`jacopy.bibliography.cite`, e.g.
    #: ``cite("Uchino2002", "Section 1, axiom [C5]")``. The engine
    #: copies it onto every :class:`ProofStep` the rule produces and the
    #: display layer prints it; no matching, rewriting or
    #: classification reads it. ``None``: the rule names no source.
    source = None

    def __init_subclass__(cls, **kw):
        super().__init_subclass__(**kw)
        # a class-level source is validated where it is declared (a plain-text
        # source is refused here, not at the first proof step); validation only
        src = cls.source  # a property (a subclass computing it) is not a declared value
        if src is not None and not hasattr(type(src), "__get__"):
            from jacopy.bibliography import check_source

            check_source(src)
        if cls.accepted_theorem is True or cls.cited_theorem is True:
            mod = cls.__module__
            if isinstance(mod, str) and (mod == "jacopy" or mod.startswith("jacopy.")):
                # a candidate only: the lookup honours a verified LIBRARY class (accepted_theorem_note)
                _ACCEPTED_THEOREMS.setdefault(cls.__name__, []).append(cls)

    #: A LIBRARY theorem the engine cites WITHOUT a derivation to inline (K-SAG
    #: F25-4, C M-2): theorem-tagged, but its general proof is not mechanized
    #: (open completeness work), so it has no :meth:`theorem_proof_builder`. In
    #: foundational mode its step says so — a "cited theorem, no derivation
    #: inlined" entry naming the rule and its :attr:`source` — and never
    #: reads as derived from foundations. Honoured on library classes only (a
    #: caller's class states its theorem with a builder).
    cited_theorem = False

    #: A LIBRARY rule that states a THEOREM the library accepts without
    #: deriving it (K-SAG F26 labelling round): written as a rewrite rule, but
    #: mathematically a theorem. Every result whose chain fires it lists an
    #: ``accepted`` requirement naming the rule (:func:`accepted_theorem_note`):
    #: the result relies on it; the chain does not prove it. Display and record
    #: only: the verdict, the step's tag and role, the kernel and every citation
    #: check are unchanged. A rule with :attr:`cited_theorem` is an accepted
    #: theorem too. Honoured on library classes only. A rule may name the cases
    #: the library derives separately (:meth:`accepted_case`).
    accepted_theorem = False

    @classmethod
    def accepted_case(cls, site):
        """``None``, or the library prover that derives the case at ``site``
        separately (an accepted theorem the library proves for some cases):
        named in the ``accepted`` requirement's text, never a verification
        input."""
        return None

    @property
    def key(self):
        """The rule's structural key, SEALED when construction ends
        (:func:`jacopy.core.trust.rule_key`): :attr:`identity` when given,
        else ``(class name, display name)``; a caller's rule class's key
        names its class. Recorded on every fired
        :class:`ProofStep` and on the resulting requirement records, so a
        citation can check that the SAME licensing rule is registered in
        the citing engine."""
        from jacopy.core.trust import rule_key

        return rule_key(self)

    @abstractmethod
    def matches(self, expr: Expr) -> bool:
        """True when ``expr`` is an instance of this definition's LHS."""

    @abstractmethod
    def rewrite(self, expr: Expr) -> Expr:
        """Return the RHS. Caller guarantees ``matches(expr)`` is True."""

    def theorem_proof_builder(self):
        """Return a callable producing this definition's sub-proof, or ``None``.

        The returned callable has signature
        ``(matched_expr: Expr) -> ProofChain`` and is only invoked by the
        engine when ``mode="foundational"``. ``None`` (the default)
        marks the definition as a pure axiom.
        """
        return None

    def recorded_equality(self):
        """``None``: the rule's rewrite is computed by its code (the firing
        gate checks by a trial match that it is a schema in the variables a
        binder binds). A rule that USES ONE RECORDED EQUALITY (a citation of a
        proved claim) returns ``(requirements, free variables)``: what that
        equality was established under
        (:class:`~jacopy.core.index.IndexRequirement` records, as a proof
        step carries them) and the variables free in it. The gate then asks
        THE scope check (:func:`jacopy.core.index.usable`) of the record for
        those variables, as the replay asks it of a recorded step, and the
        firing's step records what that use rests on; the trial match covers
        only the variables outside the record. ``requirements`` ``None``: the
        equality is no usable record and the rule does not fire. Read for
        library rules only (a caller's rule is held to the trial)."""
        return None

    def requirements(self, expr: Expr):
        """What this rule NEEDS to fire at ``expr`` (K-SAG F25-6 pilot P1,
        :mod:`jacopy.proof.judgment`): a sequence of
        :class:`~jacopy.proof.judgment.Requirement` instances — asked after
        :meth:`matches` said yes and before :meth:`rewrite`; the engine fires
        the rule only when :func:`~jacopy.proof.judgment.admit` admits them
        all (an UNDEFINED or UNRECOGNIZED requirement is no match; a
        CONDITIONAL one is recorded as the firing's own hypothesis).
        ``()`` declares "no precondition"; ``None`` (the default) declares
        NOTHING — the undeclared path, unchanged. A rule that needs its
        bindings reads them off ``expr`` again, as :meth:`rewrite` does.
        :attr:`REQUIRES_DECLARED` (set by the metaclass) says whether a rule
        class overrides this method."""
        return None

    requirements._undeclared = True  # the base method: "nothing declared" (the metaclass reads it)
    REQUIRES_DECLARED: bool = False

    @property
    def is_theorem(self) -> bool:
        """True when this definition carries a sub-proof builder, or is a
        library theorem cited without one (:attr:`cited_theorem`)."""
        return self.theorem_proof_builder() is not None or is_cited_theorem(self)


class ExplicitAssumption(Definition):
    """An EXPLICIT assumption instance: ``instance → target`` (default
    ``0``), declared by the caller for one concrete expression. Role
    ``assumption``; identity ``("ExplicitAssumption", owner name,
    instance, target)`` so that the same declaration in two engines is
    the same licensing rule — a theorem that used it is citable only
    where it is registered again. The seed of ``assume_zero``: an
    exact-instance hypothesis, never a general identity. ``source`` (a
    :class:`jacopy.bibliography.Citation`) is metadata carried onto the
    fired step."""

    role = "assumption"
    anchor = None

    def __init__(self, instance: Expr, target: Optional[Expr] = None, *, owner=None, name: Optional[str] = None,
                 source=None) -> None:
        if not isinstance(instance, Expr):
            raise TypeError("ExplicitAssumption expects an Expr instance")
        from jacopy.core.expr import Integer as _Int

        self._instance = instance
        self._target = target if target is not None else _Int(0)
        if not isinstance(self._target, Expr):
            raise TypeError("ExplicitAssumption target must be an Expr")
        self.owner = owner
        self.anchor = type(instance)
        self.name = name or f"explicit assumption: {instance._repr_inner()} = {self._target._repr_inner()}"
        #: the literature source of the assumed law (metadata carried onto the step; no proof reads it)
        from jacopy.bibliography import check_source

        check_source(source)
        self.source = source

    @property
    def instance(self) -> Expr:
        return self._instance

    @property
    def target(self) -> Expr:
        return self._target

    @property
    def identity(self):
        from jacopy.proof.ownership import owner_name

        return ("ExplicitAssumption", owner_name(self.owner) if self.owner is not None else None, self._instance, self._target)

    def matches(self, expr: Expr) -> bool:
        return expr == self._instance and expr != self._target

    def rewrite(self, expr: Expr) -> Expr:
        return self._target


# --------------------------------------------------------------------- #
# Built-in definitions                                                   #
# --------------------------------------------------------------------- #


class ScalarConstantContract(Definition):
    """``D(c) = 0`` for a certified derivation ``D`` and an ℝ-constant
    ``c`` (a Scalar atom, :func:`~jacopy.central.calculus.scalars.is_real_constant`)
    — the Scalar contract. Built
    into every engine and consulted BEFORE the registered rules, so no
    rule ever sees ``Act(D, c)``: a user rule giving a Scalar a non-zero
    derivative is simply never used (the declaration wins; declare a
    function ``Graded(0)``). The step records "``c`` is Scalar" as its
    registry hypothesis."""

    name = "Scalar contract: D(c)=0 (c declared ℝ-constant)"
    role = "definition"

    def matches(self, expr: Expr) -> bool:
        if not isinstance(expr, Act) or not (
            expr.arg.is_atom or isinstance(expr.arg, (Neg, Sum, Product))
        ):
            return False
        ctx = current_context()
        registry = ctx[0] if ctx is not None else None
        if not isinstance(registry, PropertyRegistry):
            return False
        # the ONE predicate, resolved through product_rule's cached
        # late import (jacopy.central imports the proof layer)
        from jacopy.algorithms.product_rule import _annihilates

        return _annihilates(expr.op, expr.arg, registry)

    def rewrite(self, expr: Expr) -> Expr:
        return Integer(0)


_SCALAR_CONTRACT = ScalarConstantContract()


def _is_degree_zero(expr: Expr, registry: Optional[PropertyRegistry]) -> bool:
    """Safe degree-zero check: returns False on any undecidable case."""
    try:
        return degree_of(expr, registry) == Degree.const(0)
    except ValueError:
        return False


class ActOverSumOpDefinition(Definition):
    """Linearity of application in the OPERATOR — the one definitional
    rule for operator-space linear combinations:

    * ``(A + B)(x) → A(x) + B(x)``;
    * ``(−A)(x) → −A(x)``;
    * ``0(x) → 0`` (the zero operator);
    * ``(c·A)(x) → c·A(x)`` for ℝ-constant factors ``c``
      (:func:`~jacopy.central.calculus.scalars.is_real_constant` in the
      citing registry context — its reads are the step's hypotheses),
      wherever they stand in the operator product (an ℝ-constant commutes
      with every ℝ-linear operator); a ZERO multiple ``(0·A)(x)`` is left
      to the typed-zero judgment (zero absorption asks the operator slot).

    ``product_rule`` peels the same shapes; the rule makes every proof
    path (``jacopy.proof.result.prove``, the strategies, the search) see
    them, so a proof does not depend on whether a sign or a constant sits
    in operator position — e.g. the bracket-orientation rule turning
    ``[Y1, Y]`` into ``−[Y, Y1]`` (K-SAG lane A, J-512 (f): renaming
    must not change a verdict). A composition of operators (a product
    with two non-constant factors) is not linearity and is left to
    ``product_rule``.
    """

    name = "Act linearity in the operator: (A + B)(x), (−A)(x), (c·A)(x)"
    anchor = Act

    @staticmethod
    def _split(op: Expr):
        """``(constants, operator)`` of an ℝ-constant multiple, or ``None``."""
        from jacopy.central.calculus.scalars import is_pullable_scalar, is_real_constant
        from jacopy.proof.registry_facts import current_context

        if not isinstance(op, Product):
            return None
        ctx = current_context()
        registry = ctx[0] if ctx is not None else None
        consts, rest = [], []
        for c in op.children:
            # THE pull-out judgment (a zero stays) of an ℝ-constant; the operator product is the
            # whole operator of the application, nothing outside it is passed
            (consts if is_pullable_scalar(c, registry, passes=()) and is_real_constant(c, registry)
             else rest).append(c)
        if len(rest) != 1 or not consts:
            return None
        from jacopy.proof.kernel.extensionality import structurally_zero

        if any(structurally_zero(c, registry, "function") for c in consts):
            # a ZERO multiple is not pulled out of operator position: whether
            # (0·A)(x) is 0 is the typed-zero judgment's (the simplifier's
            # zero absorption / product_rule, which ask the operator slot);
            # 0·A(x) in value position would hide a typed operator behind an
            # application the value slots cannot type (K-SAG MERGE2)
            return None
        return consts, rest[0]

    def matches(self, expr: Expr) -> bool:
        if not isinstance(expr, Act):
            return False
        op = expr.op
        if op == Integer(0):
            from jacopy.proof.kernel.extensionality import zero_by_linearity

            # 0(x) = 0 drops x: THE multilinear zero (x typed; K-SAG MERGE2)
            return zero_by_linearity(op, "operator", ((expr.arg, "any"),))
        return isinstance(op, (Sum, Neg)) or self._split(op) is not None

    def rewrite(self, expr: Expr) -> Expr:
        op = expr.op
        if isinstance(op, Sum):
            return Sum(*(Act(o, expr.arg) for o in op.children))
        if isinstance(op, Neg):
            return Neg(Act(op.arg, expr.arg))
        if op == Integer(0):
            return Integer(0)
        consts, inner = self._split(op)
        return Product(*consts, Act(inner, expr.arg))


#: The two classifications a :class:`DSquaredZeroDefinition` can carry.
D_SQUARED_CLASSIFICATIONS = ("axiom", "theorem")


















# --------------------------------------------------------------------- #
# Engine                                                                 #
# --------------------------------------------------------------------- #


#: The two proof modes recognised by :class:`ExpansionEngine`.
MODES = ("efficient", "foundational")


def _assert_licensed(d) -> None:
    """The firing gate of the declaration licence (the declarations
    module builds on this one; it is bound at the end of the module)."""
    return _declarations.assert_fire_licensed(d)


def _schema_requirements(rule, site: Expr, after: Expr, scope, claimed=()):
    """THE capture check of the firing gate. ``None`` when ``rule``'s firing
    ``site → after`` under ``scope`` CAPTURES; otherwise the requirements the
    gate records on the step (:class:`~jacopy.core.index.IndexRequirement`):
    for every variable the firing is ABOUT that a binder of the scope binds,
    "the variable takes its values in that binder's range"; for every other
    free index name it is about and is a schema in, "the variable takes its
    values in the unrestricted range" (no hypothesis: the step holds for
    every such label, and may be used under a binder of it).

    The variables a firing is about (:meth:`jacopy.core.index.Scope.reach`):
    those the site and the result mention and, for each one a binder binds,
    the names its binder's range lists (``Σ_{c∈e} Σ_{a∈(c,)}``: a step about
    ``a`` is a step about ``c`` too), and so on. A record names its
    variables: a firing about a variable whose name is shadowed at the site,
    or that claimed a range for a free name the site binds again, has no
    record and is not made.

    * A firing whose OUTPUT brings a bound variable of the scope into a site
      that does not mention it is a capture (a lemma about a free label
      ``c`` cited inside ``Σ_c``: the citation's result is about one name).
    * Each bound variable the firing is about — and each free name the
      firing made a membership claim about (``claimed``: the labels the
      judgment took to be indices of a frame, in the site or in a range of
      the scope) — is renamed fresh, in the site and in the scope, and the
      rule must still match the renamed site: a match that depends on the literal
      name (``e_a = Y`` at the bound ``e_a``) is a fact about one name, not
      a schema. A caller's rule is also held to its output — the renamed
      site must rewrite to the renamed result (up to α-equivalence) — since
      a name-dependent rewrite of unreviewed code could smuggle the capture
      through a uniform match. A library rule may rewrite differently on
      different names (a capture guard α-renames only when names clash):
      both rewrites are equalities, the rule's own responsibility.
    * The other free index names the firing is about are tried in the same
      renaming (one trial match). A firing that is no schema in all of them
      together is tried again with them added one at a time, in the order
      of the names (these are FREE names; a bound variable is ordered by its
      binding position and was renamed above): a name stays when the rule
      still fires alike with it renamed beside those already kept, so what
      is recorded passed one trial together. A name that does not stay is a
      fact about that name —
      admitted where it is free, recorded without it — and takes no other
      name with it (a rule about the one name ``c`` at a site that also
      mentions ``b`` is a schema in ``b``).

    ``scope`` is the site's :class:`~jacopy.core.index.Scope`: a variable is
    renamed ONCE, at the binder that binds it there (the innermost one; a
    shadowed outer binder of the same name binds nothing at the site), and
    the renamed variable keeps that binder's range."""
    from jacopy.central.objects.frame import FrameIndex  # noqa: WPS433 - THE index atom (a fresh name's carrier)
    from jacopy.core.binding import free_vars
    from jacopy.core.index import IndexRequirement, index_names, usable

    in_site, in_after = free_vars(site), free_vars(after)
    reach = scope.reach(in_site | in_after)  # in a fixed order: the binders' order, then the free names by name
    if reach is None or any(scope.binder_of(var) is not None for var in claimed):
        return None
    bound = [(var, hit[1], hit[2]) for var, hit in reach.items() if hit is not None]
    if any(var in in_after and var not in in_site for var, _, _ in bound):
        return None
    # A rule that USES ONE RECORDED EQUALITY (a citation of a proved claim) is, for the variables of that
    # equality, judged from its record by THE scope check — as the replay judges a recorded step — and not by
    # a trial: the record is one equality, and what it holds for is what its proof established (a binder of
    # the site must range inside the record's requirement; a variable the record has no requirement for is a
    # fact about that one name, which a binder would capture). A name a range was CLAIMED for must be one the
    # record is a schema in: the claim is recorded on the step as "for every value in the range". The record
    # is the ONE thing asked about the cited claim's labels: what its use rests on here (``carried``: the
    # requirements of the variables left free, a position's requirement) is what the citing step records.
    record = rule.recorded_equality() if is_library_rule(rule) else None
    stated, about = record if record is not None else ((), frozenset())
    carried: tuple = ()
    if record is not None:
        if stated is None:
            return None  # no usable record: a hypothesis about a name the claim is a one-name fact about
        carried = usable(stated, scope, about)
        schema = {r.var for r in stated}
        if carried is None or any(var in about and var not in schema for var in claimed):
            return None
    # MUST be schemas: the bound variables the firing is about, and the free names it claimed a range for
    must = {var: dummy for var, dummy, _ in bound if var not in about}
    must.update((var, FrameIndex(var.key)) for var in claimed if var not in about)
    # MAY be schemas: every other free index NAME the firing is about (a position is a constant) — one the SITE
    # mentions, or one a binder's range lists; where the firing is one, the step says so (the unrestricted
    # range: no hypothesis), and may later be used under a binder of it. A free name only the RESULT mentions
    # is not tried: the trial asks the rule at the site, which does not hold that name, so the step records
    # nothing for it (a fact about that one name).
    others = {var: FrameIndex(var.key) for var in index_names(reach)
              if var not in must and reach[var] is None and var not in about
              and (var in in_site or var not in in_after)}
    if _alpha_invariant(rule, site, after, scope, {**must, **others}):
        free_schema = tuple(others)
    else:
        # not a schema in all of them together: the other names are added one at a time, in their fixed order,
        # and one stays when the rule still fires alike with it renamed beside those already kept. What is
        # recorded is the last set that passed ONE trial together (a rule about the one name ``c`` at a site
        # that also mentions ``b`` is a schema in ``b``: ``b`` is kept, ``c`` stays a fact about that name)
        kept: dict = {}
        for var, dummy in others.items():
            if _alpha_invariant(rule, site, after, scope, {**must, **kept, var: dummy}):
                kept[var] = dummy
        if must and not kept and not (others and _alpha_invariant(rule, site, after, scope, must)):
            return None  # no schema in the variables it must be one in: the firing captures
        free_schema = tuple(kept)
    return (tuple(IndexRequirement(var, range_) for var, _, range_ in bound)
            + tuple(IndexRequirement(var, None) for var in free_schema)
            + carried)


def _alpha_invariant(rule, site: Expr, after: Expr, scope, variables) -> bool:
    """Does ``rule`` fire at ``site`` alike when ``variables`` (``{variable:
    its dummy atom}``) are renamed fresh — THE trial match of the capture
    check (:func:`_schema_requirements`)? The variables are renamed in the
    site and in the scope (:meth:`jacopy.core.index.Scope.renamed`: a renamed
    bound variable keeps its binder's range, and a range that lists a
    renamed variable lists its new name).

    The renaming KEEPS THE ORDER the variables stand in
    (:func:`jacopy.core.binding.fresh_vars_in_order`; THE order judgment,
    :mod:`jacopy.core.order`): a canonical-direction rule
    (``[e_u, e_s] → −[e_s, e_u]``) fires by the order of what it meets and
    holds for every value of it, so it fires alike exactly on variables in
    the same order. A variable a binder of the scope binds is ordered by its
    binding position, never by its name: it keeps its binder, so it stands
    where it stood whatever fresh name it takes. Free names are ordered by
    their names, and their fresh names are handed out in that order. The
    answer does not depend on the order ``variables`` come in. A fresh name
    is fresh for the scope too (its dummies, the names its ranges list)."""
    from jacopy.core.binding import canonical_binder_key, fresh_vars_in_order, substitute
    from jacopy.core.index import enter_site, leave_site

    renamed_site, renamed_after, renames = site, after, {}
    by_dummy = {dummy: var for var, dummy in variables.items()}
    for dummy, fresh in fresh_vars_in_order(by_dummy, avoid=(site, after), avoid_names=scope.names()).items():
        renamed_site = substitute(renamed_site, dummy, fresh)
        renamed_after = substitute(renamed_after, dummy, fresh)
        renames[by_dummy[dummy]] = fresh
    renamed_scope = scope.renamed(renames)
    if renamed_site is site and renamed_scope is scope:
        return True
    token = enter_site(renamed_scope)
    try:
        if not rule.matches(renamed_site):
            return False
        if is_library_rule(rule):
            _discard_pending(rule, renamed_site)
            return True
        out = rule.rewrite(renamed_site)
    finally:
        leave_site(token)
    _discard_side(rule, renamed_site)
    return out == renamed_after or canonical_binder_key(out) == canonical_binder_key(renamed_after)


def _gate_requirements(rule, site: Expr, after: Expr, scope, claims):
    """The requirements of the firing ``site → after`` (``None``: it
    captures): the convention requirements its membership judgments rest on
    (``claims``, collected by the gate: :func:`jacopy.core.index.open_claims`)
    and what the gate records itself (:func:`_schema_requirements`). The
    membership claims the check's own trial match makes are about fresh
    names: they are collected by nobody."""
    from jacopy.core.index import close_claims, mute_claims

    claims = tuple(dict.fromkeys(claims))
    token = mute_claims()
    try:
        # the NAMES a range was claimed for must be schemas; a claim about a position (an index of a frame of
        # undeclared rank) is about a constant: there is no name to rename
        claimed = [r.var for r in claims if r.var.sort == "index" and r.position is None]
        recorded = _schema_requirements(rule, site, after, scope, claimed)
    finally:
        close_claims(token)
    return None if recorded is None else claims + recorded


def _stated_of(expr: Expr, restored: Expr, site: Expr, after: Expr, recorded, reads) -> tuple:
    """The record of the step ``expr → restored`` of a caller's site, the
    firing having been judged on its ABSTRACT site ``site → after`` (the
    caller's nodes replaced by typed placeholders:
    :mod:`jacopy.proof.operand_abstraction`) with the record ``recorded``.
    The firing is about the variables of the abstract site. A name that
    occurs only inside a caller's node was never before the rule — it read
    the node's type and order profile, whose registry reads are among
    ``reads`` — so the step holds for every value of it, unless a DECLARED
    answer among those reads is about a subject that carries the name (a
    fact about that one name, as for a normalization pass). THE derivation:
    :func:`jacopy.core.index.step_record`."""
    from jacopy.core.binding import free_vars
    from jacopy.core.index import step_record
    from jacopy.proof.registry_facts import declared_subjects

    about = free_vars(site) | free_vars(after) | declared_subjects(reads)
    return step_record(free_vars(expr) | free_vars(restored), recorded, about)


def _discard_pending(rule, expr: Expr) -> None:
    """Drop what a rule's ``matches`` kept for a ``rewrite`` that is not made
    (a modulo citation's normalization)."""
    from jacopy.proof.theorems import _pending_take

    _pending_take(("modulo", id(rule), expr))


def _discard_side(rule, expr: Expr) -> None:
    """Drop the side derivation a rule recorded for a rewrite that is not
    used (a rule exposing ``side_steps`` keeps it per call)."""
    side = getattr(rule, "side_steps", None)
    if side is not None:
        side(expr)


def is_library_engine(engine) -> bool:
    """True when ``engine`` is the library's own engine — EXACTLY
    :class:`ExpansionEngine` (default reject): the single minting gate
    for engine-produced steps and the whole-step wrappers built around
    them (proof-trust-2 #4). A subclass may override any part of the
    matching / rewriting / step-building path (a list of method names
    is never complete: ``_fire_and_build`` was missing from the old
    one, J-012), so its steps are the caller's word — recorded, not
    minted; a chain built from them is not replayed."""
    return type(engine) is ExpansionEngine


def _holds_foreign_node(expr) -> bool:
    """Does ``expr`` (the site and everything under it, edge by edge) hold an
    object that is not the library's own: a caller's subclass of a concrete
    library node class? THE gate of a library rewrite
    (:func:`jacopy.core.trust.library_rewrite_allowed`, ``deep``: a rule may
    rewrite anything below its site). A caller node whose edges cannot be read
    is not seen through (the gate refuses). Memoized per node object there."""
    from jacopy.core.trust import library_rewrite_allowed

    return not library_rewrite_allowed(expr, deep=True)


def is_library_rule(d) -> bool:
    """True when ``d``'s class is one of the package's own rule classes
    (the reviewed role inventory, ``tests/test_rule_roles.py``) — decided
    by THE trust helper :func:`jacopy.core.trust.is_library_class`
    (module identity verified by import path, not by the ``__module__``
    string)."""
    from jacopy.core.trust import is_library_class

    return is_library_class(type(d))


def effective_role(d) -> Optional[str]:
    """The role a rule's steps are classified under. A library rule
    keeps its reviewed role; a rule class defined OUTSIDE the package is
    the caller's own claim — whatever ``role`` it
    declares (the base default ``"definition"`` included) its rewrites
    are an ``"assumption"``: visible in every result's requirements,
    never a silent definitional unfolding. Derived by THE helper
    :func:`jacopy.core.trust.rule_role` from the library-verified CLASS
    (an instance's ``role`` attribute is never read)."""
    from jacopy.core.trust import rule_role

    return rule_role(d)


def is_cited_theorem(d) -> bool:
    """``d`` is a LIBRARY rule that states a theorem cited without a derivation
    (:attr:`Definition.cited_theorem`, no builder)."""
    from jacopy.core.trust import is_library_class

    return (getattr(type(d), "cited_theorem", False) is True and is_library_class(type(d))
            and d.theorem_proof_builder() is None)


def cited_theorem_note(d) -> str:
    """The foundational transcript's entry for a cited theorem: the rule and
    its literature citation (APA, :func:`jacopy.bibliography.in_text`), or
    "none recorded" — visible, never a derivation."""
    source = getattr(d, "source", None)
    if source:
        from jacopy.bibliography import in_text

        cited = in_text(source)
    else:
        cited = "none recorded"
    return f"cited theorem, no derivation inlined: {d.name}; literature citation: {cited}"


#: The user-visible text of an accepted theorem (K-SAG F26 labelling round), kept
#: in ONE place: the ``accepted`` requirement reads ``accepted: <rule name>
#: (ACCEPTED_THEOREM_TEXT[; ACCEPTED_CASE_TEXT][; literature: …])``; the summary's
#: first line adds ACCEPTED_SUMMARY_TEXT — after ACCEPTED_NO_CALLER_TEXT when the
#: result lists nothing else (an accepted theorem is not an assumption of the
#: caller: the caller declared nothing).
ACCEPTED_THEOREM_TEXT = "a theorem the library accepts; not derived in this chain"
ACCEPTED_CASE_TEXT = "this case is proved separately by {prover}"
ACCEPTED_NO_CALLER_TEXT = "no assumptions of the caller"
ACCEPTED_SUMMARY_TEXT = "rests on {n} accepted library theorem(s), not derived in this chain"


def accepted_theorem_note(step) -> Optional[str]:
    """The ``accepted`` requirement's text for a step fired by a LIBRARY rule
    marked :attr:`Definition.accepted_theorem` (or :attr:`Definition.cited_theorem`),
    else ``None``. Recognised by the step's SEALED rule key, whose first element
    is the rule's class name (a caller's rule's key names the caller's class: it
    never matches); never by a display name."""
    from jacopy.core.trust import is_library_class
    from jacopy.core.trust import key_of

    key = key_of(step)
    if type(key) is not tuple or not key or type(key[0]) is not str:
        return None
    for cls in _ACCEPTED_THEOREMS.get(key[0], ()):
        if is_library_class(cls):
            break
    else:
        return None
    text = f"{step.rule} ({ACCEPTED_THEOREM_TEXT}"
    try:
        prover = cls.accepted_case(step.before)
    except Exception as exc:  # noqa: BLE001 - reading the case decides nothing: no case named
        if caller_interrupt(exc):
            raise
        prover = None
    if prover:
        text += "; " + ACCEPTED_CASE_TEXT.format(prover=prover)
    source = cls.source
    if source is not None and not hasattr(type(source), "__get__"):
        from jacopy.bibliography import in_text

        text += f"; literature: {in_text(source)}"
    return text + ")"


def _step_role(d: Definition, tag: str) -> str:
    role = effective_role(d)
    if role == "assumption":
        return "assumption"
    from jacopy.core.trust import rule_unverified

    if rule_unverified(d):
        return "unverified-citation"
    return "theorem" if tag == "theorem" else role


class ExpansionEngine:
    """Apply registered :class:`Definition` rules bottom-up to fix-point.

    On each iteration :meth:`expand_once` finds the leftmost-innermost
    matching site and rewrites it, recording a :class:`ProofStep`.
    :meth:`expand` loops until no definition fires. A ``max_steps``
    guard protects against a misbehaving rule that produces an
    ever-growing expression.

    The engine's :attr:`mode` controls how theorem-classified
    definitions are recorded:

    * ``"efficient"``, theorems fire like axioms; the resulting step
      is tagged ``"theorem"`` but carries no sub-proof, matching the
      "property taken as given" mode of the plan.
    * ``"foundational"``, theorems fire and their
      :meth:`Definition.theorem_proof_builder` is invoked; the
      resulting sub-proof is attached under the step as children,
      exposing the derivation down to axioms.
    """

    __slots__ = (
        "_definitions",
        "_mode",
        "_index",
        "_unanchored",
        "_owners",
        "_version",
        "assembly_report",
        "_registry",
    )

    def __init__(
        self,
        definitions: Optional[List[Definition]] = None,
        *,
        mode: str = "efficient",
        registry: Optional[PropertyRegistry] = None,
    ) -> None:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        if registry is not None and not isinstance(registry, PropertyRegistry):
            raise TypeError("ExpansionEngine registry must be a PropertyRegistry or None")
        self._definitions: List[Definition] = []
        self._mode = mode
        # THE registry of the engine's questions (K-SAG F25-4 lane R): a rule
        # built without its own registry asks the proof context's, and outside
        # a proof the engine's expansion IS that context — so a rule gives the
        # same verdict in prove() and in a bare engine.expand
        self._registry = registry
        # Filled by jacopy.research.engine_assembly.assemble_engine:
        # one line per detected family / added rule. Lives ON the
        # engine so no side registry keeps discarded engines alive.
        self.assembly_report: List[str] = []
        # tree-visible name -> owning structure of the registered rules
        # (see jacopy.proof.ownership)
        self._owners: dict = {}
        # bumped on every registration: bound citations re-check their
        # verdict when it changes
        self._version = 0
        # Dispatch index: Expr class -> [(registration order, rule)].
        # Rules without an anchor stay in the always-consulted fallback
        # list. Registration order is preserved across both so the
        # first-registered-wins semantics is unchanged.
        self._index: dict = {}
        self._unanchored: List[tuple] = []
        for d in definitions or []:
            self.register(d)

    # -- copies / pickles: ONE path for every engine class ----------------- #
    # The standard protocol, shared by copy, deepcopy and pickle:
    # construct (cls.__new__ with empty rule tables) -> restore ALL the
    # engine's state through ``__setstate__`` (a subclass's own
    # ``__getstate__`` / ``__setstate__`` are honoured) -> re-register the
    # same immutable rules through the BASE ``ExpansionEngine.register``, so
    # a theorem citation is bound to the NEW engine and checked against its
    # structures (rounds 10-11: K-81, K-82, M-11, K-85, E-1). A subclass's
    # own ``register`` override is not re-run: its effects are part of the
    # state just restored. Pickle memoizes the new engine before its state
    # is loaded, so a state that refers back to the engine round-trips.

    def __getstate__(self) -> dict:
        """Every slot along the MRO and every ``__dict__`` entry except the
        rule tables (rebuilt by registration, never copied as data)."""
        state = {}
        for slot in slot_names(type(self)):
            if slot in _ENGINE_TABLES or slot in state:
                continue
            try:
                state[slot] = object.__getattribute__(self, slot)
            except AttributeError:
                continue
        try:
            for k, v in object.__getattribute__(self, "__dict__").items():
                if k not in _ENGINE_TABLES:
                    state.setdefault(k, v)
        except AttributeError:
            pass
        return state

    def __setstate__(self, state) -> None:
        # an instance rebuilt WITHOUT _engine_new (a subclass that replaced
        # the reduce protocol, gate 2 round 11 G7) still gets its empty rule
        # tables: it is an engine with no rules, never a broken one
        _engine_defaults(self)
        for k, v in state.items():
            if k not in _ENGINE_TABLES:
                object.__setattr__(self, k, v)

    def __copy__(self):
        state = self.__getstate__()
        if isinstance(state, dict):
            # a shallow copy gets its OWN top-level mutable containers (the
            # items, and containers nested inside them, are shared): the
            # engine's report (K-84) and a subclass's own lists / dicts / sets
            # / deques, defaultdicts, Counters, OrderedDicts … (rounds 12-13,
            # K-90 / K-100), each copied once so two names for one container
            # stay one container in the copy (K-101)
            own = {}

            def _own(v):
                import collections
                import copy as _copy

                from jacopy.core.frozen import is_frozen_container

                if is_frozen_container(v) or not isinstance(v, (list, dict, set, collections.deque, bytearray)):
                    return v
                if id(v) not in own:
                    own[id(v)] = _copy.copy(v)
                return own[id(v)]

            state = {k: _own(v) for k, v in state.items()}
        return _engine_restore(_engine_new(type(self)), (list(self._definitions), state))

    def __deepcopy__(self, memo):
        import copy as _copy

        new = _engine_new(type(self))
        memo[id(self)] = new  # a state that refers back to the engine
        reg = getattr(self, "_registry", None)
        if reg is not None:
            memo.setdefault(id(reg), reg)  # the registry is the caller's, shared (never cloned with the engine)
        state = _copy.deepcopy(self.__getstate__(), memo)
        return _engine_restore(new, (list(self._definitions), state))

    def __reduce_ex__(self, protocol):
        # each rule travels as its constructor RECIPE and is rebuilt when its
        # turn comes in _engine_restore — after the state and the rules before
        # it are in place — so a rule whose constructor reads the engine sees
        # the restored engine, never a half-built one (round 12, K-91)
        return (_engine_new, (type(self),), ([_pickle_record(d) or d for d in self._definitions], self.__getstate__()),
                None, None, _engine_restore)

    def register(self, definition: Definition) -> None:
        """Append ``definition`` to the rule list (and dispatch index)."""
        if not isinstance(definition, Definition):
            raise TypeError("ExpansionEngine.register expects a Definition")
        # A theorem citation is bound to THIS engine (a bound copy: the
        # caller's object stays reusable elsewhere) and checked against
        # the engine's structures; a blocked citation is registered
        # inert, reported, and claims no owner.
        bind = getattr(definition, "bound_to", None)
        citable = True
        if bind is not None:
            definition = bind(self)
            citable = definition.citable
        _assert_licensed(definition)  # the declaration licence, at registration (and at every firing)
        owner = _trust_rule_owner(definition) if citable else None
        if owner is not None:
            from jacopy.proof.ownership import check_owners

            # refuses a second, different structure under a name already
            # owned in this engine (ambiguous: the tree cannot tell them
            # apart); a sub-structure's rule is covered by the owner
            # already present, a super-structure's rule STRENGTHENS the
            # engine and becomes the name's owner
            self._owners = check_owners([*self._owners.values(), definition])
        order = len(self._definitions)
        self._definitions.append(definition)
        self._version += 1
        _ENGINE_EPOCH[0] += 1
        anchor = definition.anchor
        if anchor is None:
            self._unanchored.append((order, definition))
            return
        anchors = anchor if isinstance(anchor, tuple) else (anchor,)
        for cls in anchors:
            self._index.setdefault(cls, []).append((order, definition))

    @property
    def definitions(self) -> Tuple[Definition, ...]:
        return tuple(self._definitions)

    @property
    def version(self) -> int:
        """Registration counter (changes whenever a rule is added)."""
        return self._version

    @property
    def owners(self) -> dict:
        """``{tree-visible name: structure}`` for the owned rules of
        this engine."""
        return dict(self._owners)

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def registry(self) -> Optional[PropertyRegistry]:
        """The engine's registry: the proof context of its expansions when no
        proof context is active (``None``: none)."""
        return getattr(self, "_registry", None)

    def _context(self):
        """The registry context of one expansion: the active proof context
        when one is set (a proof's registry is THE registry), else the
        engine's own registry."""
        reg = getattr(self, "_registry", None)
        if reg is None or current_context() is not None:
            return _contextlib.nullcontext()
        from jacopy.proof.registry_facts import registry_context  # noqa: WPS433

        return registry_context(reg)

    def with_mode(self, mode: str) -> "ExpansionEngine":
        """Return a new engine with the same definitions but a different mode."""
        return ExpansionEngine(list(self._definitions), mode=mode, registry=self.registry)

    # -- single-step ----------------------------------------------------- #

    def _candidates(self, expr: Expr):
        # Gather anchored candidates via the expression's MRO so a rule
        # anchored at a base class also fires on subclasses, then merge
        # with the unanchored fallback list in registration order.
        candidates = list(self._unanchored)
        for cls in type(expr).__mro__:
            candidates.extend(self._index.get(cls, ()))
        candidates.sort(key=lambda pair: pair[0])
        return candidates

    def _fire(self, expr: Expr, candidates=None, *, scope=None, _observe=None):
        """``(rule, rewritten, registry facts, licence label)`` for the
        first matching rule at ``expr`` (among ``candidates`` when given,
        else the engine's own), or ``None`` — the first of
        :meth:`_firings`."""
        if _observe is not None:
            # handed to the gate beside its arguments (a wrapper of the gate keeps its signature)
            _OBSERVING.obs = _observe
            try:
                fired = self._firings(expr, candidates, first_only=True, scope=scope)
            finally:
                _OBSERVING.obs = None
        else:
            fired = self._firings(expr, candidates, first_only=True, scope=scope)
        return fired[0] if fired else None

    def _firings(self, expr: Expr, candidates=None, *, first_only: bool = False, scope=None):
        """Every matching rule at ``expr`` in candidate order, as
        ``(rule, rewritten, registry facts, licence label)`` — THE firing
        gate (the expansion engine takes the first, the proof search all
        of them; J-015). The registry answers each FIRED rule consulted —
        its match decision and its rewrite — are that firing's
        hypotheses, recorded during the one ``matches`` call that decided
        (no second call: a modulo match is a full normalization). Every
        rule is an equality on its own: a firing never depends on an
        earlier candidate NOT having matched (a rule whose truth would is
        a rule bug; its own ``matches`` must say so). With every firing
        requested, a candidate the declaration gate refuses is not a move
        (its error is raised only for the first-match engine).

        ``scope`` — the :class:`~jacopy.core.index.Scope` of the site
        (:func:`jacopy.core.index.scope_under` of the binders enclosing it,
        :func:`jacopy.core.traverse.iter_sites` with ``binders=True``;
        ``None``: no binder of the expression encloses the site). The gate
        makes it THE scope the rules are asked in (a rule that judges a
        label's membership reads the label's binder there,
        :func:`jacopy.core.index.member`) — at every site, so a rule never
        reads the binders of another site of the same traversal. A
        computation a rule STARTS while it is asked here (an engine, a
        proof, a replay) starts with nothing of this site; only one that
        says it is about an expression built from the site
        (:class:`jacopy.core.index.inherit_site`: the normalization of a
        modulo citation) keeps this firing's scope, adds its own binders to
        it, and shares its collector. A firing is a move only when it does not CAPTURE the
        scope's variables — when the site mentions a bound variable the
        rule must fire the same way on the site with that variable renamed
        fresh (an α-invariant, schematic rewrite); a fact about one literal
        name (``e_a = Y``) does not reach the bound occurrence of ``a``
        (lane B gate 2 S-1).

        The expansion pass memo (K-SAG F26 I3) may hand this call an
        :class:`jacopy.proof.empty_memo.Observation` (:data:`_OBSERVING`, taken
        at entry so no nested call sees it): told, when the call returns
        normally, whether its answer was a PURE refusal (no candidate matched,
        no read, no claim, no rule event, no abstraction, nothing moved). It
        changes nothing in the answer."""
        from jacopy.core.index import close_claims, enter_site, leave_site, open_claims, scope_under

        _observe = getattr(_OBSERVING, "obs", None)
        if _observe is not None:
            _OBSERVING.obs = None
            _observe.begin()
        scope = scope_under(()) if scope is None else scope
        bound = scope.dummies()
        own = candidates is None
        candidates = self._candidates(expr) if own else [(None, d) for d in candidates]
        if own and isinstance(expr, Act):
            # the Scalar contract precedes every registered rule
            candidates = [(None, _SCALAR_CONTRACT)] + list(candidates)
        if not candidates:
            if _observe is not None:
                _observe.end((), False, False, 0, 0, None)
            return []
        from jacopy.core.registry import begin_reads, end_reads
        from jacopy.errors import MissingDeclarationError
        from jacopy.proof.registry_facts import facts_from_log

        from jacopy.errors import ProofFailure

        budget = ProofFailure  # a budget (ExpansionBudgetExceeded, NormalizationBudgetExceeded) / refusal keeps its meaning
        out = []
        log = begin_reads()
        from jacopy.central.objects.kind import kind_cache  # noqa: WPS433 - the typing sits above the engine

        # one kind_of memo for this matching pass (the candidates' shape
        # tests, degree reads and typed-site gates ask the same nodes): it
        # replays each answer's registry reads into the asking rule's log,
        # and drops itself when a rewrite declares (registry version); a plain library
        # node's typing is shared with the run's later passes (K-SAG F26 speed phase 2, B)
        ctx = current_context()
        memo = kind_cache(ctx[0] if ctx else None, run=True)
        memo.__enter__()
        # the convention requirements the candidates' membership judgments rest on (a free name taken for an
        # index of a frame), collected like the reads: a firing's own are those from its ``claimed`` mark on.
        # Opened BEFORE the site is entered: the collector of a computation that inherits an outer site stays
        # beside the outer firing's, and entering the site makes whatever starts inside it stand alone
        claims_token, claims = open_claims()
        site_token = enter_site(scope)
        foreign = None  # does the site hold a caller's subclass of a concrete library class? (asked once)
        abstraction = None  # the site with its caller nodes abstracted (K-SAG lane E), made once
        matched = raised = False  # what the pass memo's observation needs (K-SAG F26 I3)
        try:
            for _, d in candidates:
                site = expr
                claimed = len(claims)
                if is_library_rule(d):
                    # a LIBRARY rule rewrites only the library's own objects (K-SAG F25-5 C,
                    # THE predicate jacopy.core.trust.library_node): a caller's subclass of a
                    # concrete library class keeps its typing, never the library's rules. Such a
                    # node below the site is given to the rule as a typed placeholder (lane E,
                    # jacopy.proof.operand_abstraction): the rule reads its inherited type and its
                    # order profile, never the node; no abstraction, no firing (the site is inert)
                    if foreign is None:
                        foreign = _holds_foreign_node(expr)
                        if foreign:
                            from jacopy.proof import operand_abstraction as _operand_abstraction  # noqa: WPS433

                            abstraction = _operand_abstraction.abstract_site(
                                expr, ctx[0] if ctx else None, bound=bound)
                    if foreign:
                        if abstraction is None:
                            continue
                        site = abstraction.expr
                start = len(log)
                if site is not expr:
                    # the abstract site: the same steps as below, on the placeholder tree; a rule that
                    # raises there is no move and no incident (before lane E it never ran here); the
                    # result and the reads are mapped back, else the firing is dropped. Placeholder
                    # trees live only inside the abstraction scope (no long-lived memo keeps one)
                    with _operand_abstraction.abstraction_scope():
                        try:
                            with _operand_abstraction.abstract_typing(abstraction):
                                try:
                                    if not d.matches(site):
                                        continue
                                    matched = True
                                    try:
                                        label = _assert_licensed(d)
                                    except MissingDeclarationError:
                                        if first_only:
                                            raise
                                        continue
                                    reqs = d.requirements(site)
                                    if reqs is not None:
                                        from jacopy.proof.judgment import FULL, admit  # noqa: WPS433

                                        if not admit(reqs, ctx[0] if ctx else None, mode=FULL, site=d.name,
                                                     record=True):
                                            _discard_side(d, site)
                                            continue
                                    after = d.rewrite(site)
                                    gate = _gate_requirements(d, site, after, scope, claims[claimed:])
                                    captures = gate is None
                                except budget:
                                    raise
                                except Exception as exc:  # noqa: BLE001 - THE engine boundary on the abstract site
                                    if caller_interrupt(exc):
                                        raise
                                    _discard_side(d, site)
                                    continue
                            if captures or getattr(d, "side_steps", None) is not None:
                                # a side derivation is recorded per matched site, over the placeholder
                                # tree: its steps would need a new minting site to be stated of the
                                # caller's site (no firing rather than a lost or unminted record)
                                _discard_side(d, site)
                                continue
                            restored = _operand_abstraction.restore(after, abstraction)
                            reads = _operand_abstraction.translate_reads(log[start:], abstraction)
                            if restored is None or reads is None:
                                continue
                            _operand_abstraction.note_result(restored)
                        finally:
                            # the log this gate hands on never holds a placeholder read, nor does a
                            # citation's per-call state keyed by the abstract site
                            _operand_abstraction.scrub_log(log, start, abstraction)
                            _operand_abstraction.drop_call_state(d, site)
                    # the firing was judged on the abstract site; its step is stated of the caller's site,
                    # which also mentions the names inside the caller's nodes
                    gate = _stated_of(expr, restored, site, after, gate, abstraction.reads + reads)
                    out.append((d, restored, tuple(dict.fromkeys(abstraction.reads + reads + gate)), label))
                    if first_only:
                        break
                    continue
                try:
                    hit = d.matches(expr)
                except budget:
                    raise  # a nested normalization's budget / refusal keeps its meaning
                except Exception as exc:  # noqa: BLE001 - THE engine boundary (item 5)
                    raised = True
                    _rule_raised(d, exc)
                    continue
                if hit:
                    matched = True
                    # the declaration licence is checked every time a rule FIRES
                    # (jacopy.proof.declarations), and the step's licence label is
                    # computed in the SAME check, before the rule rewrites
                    try:
                        label = _assert_licensed(d)
                    except MissingDeclarationError:
                        if first_only:
                            raise
                        continue
                    # the rule's DECLARED requirements (K-SAG F25-6 pilot P1): judged by THE central
                    # judgments before the rewrite; a refusal is "no match" (first_only raises nothing);
                    # the recorded conditions land in this firing's own log (its hypotheses below)
                    try:
                        reqs = d.requirements(expr)
                        if reqs is not None:
                            from jacopy.proof.judgment import FULL, admit  # noqa: WPS433

                            # FULL: a conditional requirement is admitted only against THE library's own
                            # reading of its subject (correction round 2, S-α), recorded into this
                            # firing's log (record=True; correction round 3, S-r3)
                            admitted = admit(reqs, ctx[0] if ctx else None, mode=FULL, site=d.name, record=True)
                        else:
                            admitted = True
                    except budget:
                        raise
                    except Exception as exc:  # noqa: BLE001 - THE engine boundary (a caller's requirements, an
                        # unknown Requirement class): reported, the rule does not fire
                        raised = True
                        _rule_raised(d, exc)
                        _discard_side(d, expr)
                        continue
                    if not admitted:
                        _discard_side(d, expr)
                        continue
                    try:
                        after = d.rewrite(expr)
                    except budget:
                        raise
                    except Exception as exc:  # noqa: BLE001 - THE engine boundary: a rule that cannot build
                        # its result does not fire here (the site stays inert); the event is reported
                        raised = True
                        _rule_raised(d, exc)
                        _discard_side(d, expr)
                        continue
                    if not isinstance(after, Expr):
                        # a rewrite that is no expression: refused here, naming the rule (and marking a caller's)
                        raise _no_expression(d, after)
                    # THE capture check: the firing is a schema in every variable the scope binds and in every
                    # free name it claimed a range for; the gate records what it was established under
                    gate = _gate_requirements(d, expr, after, scope, claims[claimed:])
                    if gate is None:
                        _discard_side(d, expr)
                        continue
                    # the STEP's hypotheses: the fired rule's own reads (registry answers, the ranges its
                    # membership judgments rest on) and the binders it was made under
                    out.append((d, after, tuple(dict.fromkeys(facts_from_log(log[start:]) + gate)), label))
                    if first_only:
                        break
            if _observe is not None:
                _observe.end(out, matched, raised, len(log), len(claims), foreign)
            return out
        finally:
            leave_site(site_token)
            close_claims(claims_token)
            memo.__exit__(None, None, None)
            # the WHOLE log reaches an enclosing log: when this engine
            # runs inside another rule's decision, that decision also
            # depends on which candidates did NOT fire here
            # (proof-trust-2 #1; the earlier r3 #6 slice dropped them)
            end_reads(log)

    def _build_step(self, expr: Expr, after: Expr, d: Definition, label=None) -> ProofStep:
        """Create the :class:`ProofStep` for a fired rewrite, with mode-dependent children.

        The engine's opaque operand (K-SAG lane E) never enters a step: a
        ``before`` / ``after`` holding one is a library bug, raised here. A
        placeholder enters a tree only through a firing on an abstract site,
        so the whole result of such a firing is walked; any other step is
        checked at its top edges (no walk on a caller-free corpus)."""
        from jacopy.proof import operand_abstraction as _operand_abstraction  # noqa: WPS433

        if _operand_abstraction.made_any() and (_operand_abstraction.leaks_into_step(expr)
                                                or _operand_abstraction.leaks_into_step(after)):
            from jacopy.errors import JacoPyValueError  # noqa: WPS433

            raise JacoPyValueError("internal: an opaque operand reached a proof step (lane E leak check)")
        tag = "theorem" if d.is_theorem else "axiom"
        role = _step_role(d, tag)
        if label is None:
            label = _declarations.rule_licence_label(d)
        name = d.name
        if label == "declared":
            caller = _declarations.caller_declared_rule_classes(d)
            if caller:
                # a caller's own DeclaredRule licensed by a structure's flag:
                # the record names the rule class, so it cannot pass for the
                # library's rule of the same name (review K-48)
                name = f"{name} [caller rule {', '.join(caller)}]"
        step = ProofStep(
            expr,
            after,
            rule=name,
            # the justification names the step as ProofResult counts it
            # ("apply definition: …", "apply assumption: …"), not by the
            # bare provenance tag
            justification=f"apply {classification_label(tag, role)}: {name}",
            provenance_tag=tag,
            owner=_trust_rule_owner(d),
            # an assumption stays an assumption even when theorem-tagged
            # (a theorem-classified consequence of a declared axiom); an
            # explicitly-unverified citation is marked as such
            role=role,
            cites=(getattr(d, "theorem", None) if tag == "theorem" else None),
            key=_t_key_of(d),
            # the rule's own source, else its owning structure's (display metadata only)
            source=_rule_source(getattr(d, "source", None), _trust_rule_owner(d)),
        )
        # a rule's recorded side derivation (a modulo citation's
        # normalization) is ALWAYS attached:
        # its assumptions are the step's assumptions
        side = getattr(d, "side_steps", None)
        if side is not None:
            for sub_step in side(expr):
                step.add_child(sub_step)
        if self._mode == "foundational" and d.is_theorem:
            builder = d.theorem_proof_builder()
            if builder is not None:
                sub_chain = builder(expr)
                for sub_step in sub_chain:
                    step.add_child(sub_step)
            elif is_cited_theorem(d):
                # no derivation to inline: the transcript SAYS so, as a named
                # provenance entry (C M-2) — an identity step that rewrites
                # nothing and is never a derivation from foundations
                step.add_child(_mint(ProofStep(
                    expr, expr, rule=cited_theorem_note(d),
                    justification="the general proof of this theorem is not mechanized; it is cited",
                    provenance_tag="theorem", key=("cited-theorem", _t_key_of(d)),
                    source=getattr(d, "source", None),
                )))
        # the licence label from the firing gate (sealed into the step's state)
        step._licence = label
        if is_library_engine(self):
            # minted only by the library engine's own matching/rewriting
            # path (an engine subclass could hand any ``after``) — and only
            # once its children are attached: a minted step is sealed
            _mint(step)
        return step

    def expand_once(self, expr: Expr) -> Tuple[Expr, Optional[ProofStep]]:
        """Apply a single rewrite at the leftmost-innermost matching site.

        Children are visited first, so the rule that fires is the one
        closest to the leaves. Returns the (possibly unchanged)
        expression and the :class:`ProofStep` produced by the fired
        rule, or ``None`` when no definition matches anywhere.

        **Slot protocol**: operator-like atoms that carry expressions
        in private slots (an algebroid bracket's sections, a mapped
        section's argument, …) may expose them via a
        ``rewritable_slots`` tuple plus a ``with_slots(*subs)``
        rebuilder. The engine recurses into those slots exactly like
        children, so rules fire *inside* opaque atoms — the structural
        fix for the slot-opacity limitation that would otherwise need
        targeted pre-passes. The site order is THE traversal
        :func:`jacopy.core.traverse.iter_sites` (shared with the proof
        search and the chain replay).
        """
        out, step, _scope = self.expand_site(expr)
        return out, step

    def expand_site(self, expr: Expr, *, _memo=None):
        """:meth:`expand_once`, with the scope of the site the rule fired at:
        ``(rewritten expression, step, scope)``. The step is the LOCAL one
        (``site → rewritten site``) with the requirements it was established
        under; the scope (:class:`~jacopy.core.index.Scope`: the binders
        enclosing the site) is what a caller that restates the step of the
        whole expression needs to know which of them those binders meet
        (:func:`jacopy.proof.result._whole_step`).

        ``_memo`` — the pass memo of the expansion pass this call belongs to
        (:func:`jacopy.proof.empty_memo.open_memo`, K-SAG F26 I3): a site it
        knows as a pure refusal under the same key and stamp is not asked
        again. ``None`` (default): every site is asked."""
        from jacopy.core.index import scope_under

        if _memo is not None:
            return self._expand_site_memo(expr, _memo)
        with self._context():
            for site, rebuild, binders in iter_sites(expr, binders=True):
                # the site's scope: what a rule asks of a label bound outside its site, and what a firing
                # there must not capture (the gate, _firings)
                scope = scope_under(binders)
                step = self._fire_and_build(site, scope=scope) if binders else self._fire_and_build(site)
                if step is not None:
                    return rebuild(step.after), step, scope
        return expr, None, scope_under(())

    def _expand_site_memo(self, expr: Expr, memo):
        """:meth:`expand_site` with the pass memo: the same walk and the same
        calls; a site the memo answers is skipped (it was a pure refusal
        under the same key and stamp). The stamp is read at the start and
        after every query the memo did not answer (the memo empties itself
        when it moved)."""
        from jacopy.core.index import scope_under

        with self._context():
            memo.refresh()
            for site, rebuild, binders in iter_sites(expr, binders=True):
                scope = scope_under(binders)
                key = memo.key(site, scope)
                if memo.skips(key):
                    continue
                obs = memo.observation(key)
                try:
                    if binders:
                        step = self._fire_and_build(site, scope=scope, _observe=obs)
                    else:
                        step = self._fire_and_build(site, _observe=obs)
                except BaseException as exc:
                    memo.failed(site, scope, key, exc)
                    raise
                memo.after(site, scope, key, obs, step)
                if step is not None:
                    return rebuild(step.after), step, scope
        return expr, None, scope_under(())

    def _fire_and_build(self, expr: Expr, candidates=None, scope=None, _observe=None) -> Optional[ProofStep]:
        if _observe is not None:
            fired = self._fire(expr, candidates, scope=scope, _observe=_observe)
        else:
            fired = self._fire(expr, candidates, scope=scope) if scope else self._fire(expr, candidates)
        if fired is None:
            return None
        d, after, facts, label = fired
        step = self._build_step(expr, after, d, label)
        if facts:
            step._registry_facts = facts
        return step

    def fire_at_root(self, rule: Definition, expr: Expr) -> Optional[ProofStep]:
        """The step of ``rule`` applied at the ROOT of ``expr`` through the
        engine's one firing gate (licence checked and labelled before the
        rewrite, step minted by a library engine), or ``None`` when the
        rule does not match there. A derivation that applies an axiom at
        a chosen composite site uses this instead of calling ``rewrite``
        and hand-building the step: a hand-built step carries no licence
        label and so is never ``"declared"``."""
        bind = getattr(rule, "bound_to", None)
        if bind is not None:
            # a theorem citation is checked against THIS engine's
            # structures exactly as at registration (review K-62): a
            # blocked citation is inert here too
            rule = bind(self)
            if not rule.citable:
                return None
        _assert_licensed(rule)
        with self._context():
            return self._fire_and_build(expr, (rule,))

    # -- driver ---------------------------------------------------------- #

    def expand(
        self, expr: Expr, *, max_steps: int = 1024
    ) -> Tuple[Expr, List[ProofStep]]:
        """Apply definitions repeatedly until no rule fires.

        Returns the fully expanded expression and the list of steps
        taken. Raises :class:`RuntimeError` if the fix-point isn't
        reached within ``max_steps`` iterations, that would indicate a
        cyclic or divergent rule set. (The default is 1024: a ``d²``
        Palais double-expansion of a 5-form on 7 slots legitimately
        exceeds 256 rewrites; a true cycle still trips the bound, just
        later.)"""
        steps: List[ProofStep] = []
        current = expr
        # the pass memo of this loop (K-SAG F26 I3; off unless enabled, never for an engine subclass)
        memo = _empty_memo_open(self)
        with self._context():
            for _ in range(max_steps):
                if memo is not None:
                    nxt, step, _scope = self.expand_site(current, _memo=memo)
                else:
                    nxt, step = self.expand_once(current)
                if step is None:
                    return current, steps
                steps.append(step)
                current = nxt
        from jacopy.errors import ExpansionBudgetExceeded

        raise ExpansionBudgetExceeded(
            f"ExpansionEngine did not converge within {max_steps} steps; "
            "check for cyclic definitions"
        )




#: the rule tables an engine rebuilds by registration (never copied as data)
_ENGINE_TABLES = ("_definitions", "_index", "_unanchored", "_owners", "_version")


def _engine_defaults(eng) -> None:
    """Empty rule tables and default state for every piece ``eng`` lacks."""
    for slot, make in (("_definitions", list), ("_index", dict), ("_unanchored", list), ("_owners", dict),
                       ("_version", int), ("_mode", lambda: "efficient"), ("assembly_report", list),
                       ("_registry", lambda: None)):
        try:
            object.__getattribute__(eng, slot)
        except AttributeError:
            object.__setattr__(eng, slot, make())


def _engine_new(cls):
    """An engine of class ``cls`` with empty rule tables and default state,
    not yet restored (first step of every copy and unpickle)."""
    eng = cls.__new__(cls)
    _engine_defaults(eng)
    return eng


class _DeferredRule:
    """A rule in a pickle: its constructor recipe, built ONCE when first
    needed — by the restored engine registering it, or where the pickle
    first meets the rule outside an engine's rule list (rounds 12-13, K-91 /
    K-97). One record per rule object, so identity is kept across the pickle."""

    __slots__ = ("recipe", "built")

    def __init__(self, recipe):
        self.recipe = recipe
        self.built = None

    def __reduce__(self):
        return (_DeferredRule, (self.recipe,))

    def build(self):
        if self.built is None:
            from jacopy.core.trust import _rebuild_from_recipe

            self.built = _rebuild_from_recipe(*self.recipe)
        return self.built


def _pickle_record(rule):
    """The rule's one pickle record (cached on the rule; ``None`` for an
    unsealed rule, which has no recipe)."""
    from jacopy.core.trust import _rule_recipe

    try:
        return object.__getattribute__(rule, "_pickle_rec")
    except AttributeError:
        pass
    recipe = _rule_recipe(rule)
    if recipe is None:
        return None
    record = _DeferredRule(recipe)
    object.__setattr__(rule, "_pickle_rec", record)
    return record


def _build_record(record):
    return record.build()


def _engine_restore(eng, payload):
    """THE way a copied / unpickled engine gets its content: ALL state
    first (the class's ``__setstate__``), then the rules re-registered in
    order through the base ``ExpansionEngine.register`` (a bound citation
    re-binds to ``eng``). The re-registration's report lines are not kept:
    the restored report is the original's."""
    definitions, state = payload
    eng.__setstate__(state)
    definitions = list(definitions)
    try:
        report = object.__getattribute__(eng, "assembly_report")
    except AttributeError:
        report = None
    object.__setattr__(eng, "assembly_report", [])
    try:
        for d in definitions:
            if type(d) is _DeferredRule:
                d = d.build()
            ExpansionEngine.register(eng, d)
    finally:
        if report is None:
            object.__delattr__(eng, "assembly_report")
        else:
            object.__setattr__(eng, "assembly_report", report)
    return eng


def default_engine(
    *,
    registry: Optional[PropertyRegistry] = None,
    mode: str = "efficient",
) -> ExpansionEngine:
    """Minimal, calculus-independent default engine.

    Contains the degree-independent structural rule
    ``ActOverSumOpDefinition`` (``Act(op, Sum(...)) -> Sum(Act(op, ...))``)
    and what the index objects ARE, whatever calculus an expression is
    about: the rules of the Kronecker delta and of the indexed sum
    (:func:`jacopy.central.calculus.indexed_rules.index_object_rules`:
    the delta's value and idempotence, the sum's linearity, the
    contraction ``Σ_s δ^s_c·t(s) = t(c)``, the evaluation of a sum) and
    the duality of a frame with its own coframe (``⟨e^a, e_b⟩ = δ^a_b``:
    the definition of the coframe), and the reading of a caller's
    ``Closed`` declaration (``dω = 0`` for ``ω`` declared closed,
    :class:`~jacopy.central.tangent.cartan_rules.ClosedFormDefinition`:
    one verdict in every root engine, the declaration in ``requires``).
    In this architecture the Cartan-calculus rules (``d² = 0``,
    ``ι² = 0``, Cartan magic, ``ι(df) = X(f)`` …) are supplied by the
    **central code** (``jacopy.central.tangent``); each
    package adds its own rule set via ``ExpansionEngine.register``.
    That way the proof engine stays independent of any geometry
    package.

    ``registry`` is the engine's registry (:attr:`ExpansionEngine.registry`):
    the context of its expansions outside a proof.
    """
    # the index objects' own rules are part of the objects, not a calculus (late imports: the central layer
    # imports this module)
    from jacopy.central.calculus.indexed_rules import index_object_rules  # noqa: WPS433
    from jacopy.central.tangent.cartan_rules import ClosedFormDefinition  # noqa: WPS433
    from jacopy.central.tangent.definitions import FrameDualityDefinition  # noqa: WPS433

    return ExpansionEngine(
        [ClosedFormDefinition(registry), ActOverSumOpDefinition(), *index_object_rules(registry),
         FrameDualityDefinition()],
        mode=mode,
        registry=registry,
    )


# the declaration licence builds on Definition (imported last: circular by design)
import jacopy.proof.declarations as _declarations  # noqa: E402
