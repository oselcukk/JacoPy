"""
Property registry, the binding between expressions and their properties.

The registry answers two questions:

1. *Does this expression have property X?* Asked constantly by
   algorithms: ``is this a scalar?``, ``what's this operator's
   degree?``, ``is this bracket graded-antisymmetric?``.
2. *Why does it have property X?* Asked when writing proofs: was it
   an axiom the user declared, or derived earlier? If derived, by
   what rule?

Three ways to attach a property:

* :meth:`declare`, exact expression → property. Highest priority.
* :meth:`declare_for_class`, every instance of an :class:`Expr`
  subclass carries the property. Subclasses inherit via MRO.
* :meth:`declare_for_predicate`, any expression matching a
  user-supplied predicate carries the property. Checked last, in
  registration order.

Two scoping mechanisms support the foundational / custom proof modes:

* :meth:`scope`, rolls back every mutation inside the block on exit.
  Useful for hypothetical experiments and bracketing a proof inside a
  temporary declaration.
* :meth:`axioms`, narrows the visible property types to a whitelist.
  Within the block, any property whose type is not in the whitelist
  looks as if it had never been declared. This is how the ``custom``
  axiom mode is implemented.

``strict_axioms_only`` is orthogonal to :meth:`axioms`: the former
filters by provenance (axiom vs derived), the latter by property
type.
"""

from __future__ import annotations

import threading
from contextlib import contextmanager
from typing import Callable, Iterable, Iterator, List, NamedTuple, Optional, Tuple, Type, TypeVar

from jacopy.core.expr import Expr
from jacopy.core.properties import Property, Provenance

P = TypeVar("P", bound=Property)

#: Read tracking: a proof step's
#: validity can depend on registry ANSWERS (``x`` is Scalar, ``p`` has
#: no Graded declaration …). :meth:`PropertyRegistry.get` is the single
#: query choke point; while a :func:`track_reads` block is open on this
#: thread, every answer is appended to the block's log as
#: ``(expr, property class, visible property or None)``. Off by
#: default: one attribute lookup per query.
_READS = threading.local()

#: the explicit marker of a RAW read-log entry ``(expr, cls, prop, RAW_READ)``
#: written by :meth:`PropertyRegistry.lookup`
RAW_READ = "raw"

#: THE registry epoch (K-SAG F26 İ3): one process-wide counter that moves
#: whenever ANY registry's ``version`` moves. A memo that rests on registry
#: answers it cannot enumerate (a rule's own registry, a structure's, a
#: read that goes unlogged) compares this one number instead.
_EPOCH = [0]


def registry_epoch() -> int:
    """The registry epoch: changes whenever any registry's answers may
    change (read-only; :data:`_EPOCH`)."""
    return _EPOCH[0]


def _bump(registry) -> None:
    """THE version bump of a registry mutation: the registry's own version
    and the process-wide epoch move together."""
    registry._version += 1
    _EPOCH[0] += 1


def begin_reads() -> list:
    """Open a read log on this thread without a context manager (the
    expansion engine's hot path); close it with :func:`end_reads`."""
    stack = getattr(_READS, "stack", None)
    if stack is None:
        stack = _READS.stack = []
    log: list = []
    stack.append(log)
    return log


def unique_reads(entries) -> list:
    """``entries`` with each entry OBJECT once, first-seen order (K-SAG F26
    speed phase 1, item 2). The key is the object's identity (``id``; the
    caller holds the entries meanwhile, so no id is reused), never value
    equality: an entry's ``__eq__`` / ``__hash__`` is not asked. A log is
    consumed in SLICES (``log[start:]``: a rule's firing, a typing memo's
    computation), so this is applied to ONE slice or one handed block, never
    against the entries before it."""
    seen: set = set()
    out = []
    for entry in entries:
        k = id(entry)
        if k not in seen:
            seen.add(k)
            out.append(entry)
    return out


def _close(log: list, hand_over: bool) -> None:
    stack = getattr(_READS, "stack", None) or []
    # find THIS log by identity (list.remove compares by value — an
    # equal, e.g. empty, log would go); a log that is not open (never
    # opened, or closed twice) hands nothing to anyone
    for i in range(len(stack) - 1, -1, -1):
        if stack[i] is log:
            del stack[i]
            if hand_over and i > 0:
                # the log it was opened INSIDE — not a later-opened one. The block goes on with each entry
                # once (speed phase 1, item 2): every slice of the enclosing log that is open now starts at or
                # before the block's start, so it holds the whole block; an entry the enclosing log held BEFORE the block
                # is handed again (a later slice rests on it too). The closed log itself is left as it was
                stack[i - 1].extend(unique_reads(log))
            return


def end_reads(log: list) -> None:
    """Close the log opened by :func:`begin_reads` and hand its reads to
    the enclosing log (a DECISION scope: the enclosing computation's
    result may depend on every answer given inside, including the
    answers of candidates that did not fire). A read is appended only
    to the innermost open log."""
    _close(log, True)


@contextmanager
def track_reads():
    """Record every :meth:`PropertyRegistry.get` answer given inside the
    block (on this thread, any registry); yields the log list. On exit
    the block's reads are handed to the enclosing log, so nested blocks
    are seen by the outer ones (a DECISION scope)."""
    log = begin_reads()
    try:
        yield log
    finally:
        end_reads(log)


@contextmanager
def evidence_reads():
    """An EVIDENCE scope: record the reads given inside the block (yields
    the log) and, on exit, do NOT hand them to the enclosing log. The
    block runs a computation whose result is justified by a RECORDED
    sub-proof — steps that carry their own registry facts, or a theorem
    whose requirements carry them — so the enclosing decision depends
    on that record, not on these answers. The caller must put every
    answer the record's correctness depends on into the record; an
    answer that only steered the search (a candidate rule that did not
    fire) is dropped. Opened only by the library callers listed in
    :data:`EVIDENCE_SCOPE_CALLERS` (enforced by a test)."""
    log = begin_reads()
    try:
        yield log
    finally:
        _close(log, False)


#: The library functions that open an :func:`evidence_reads` scope (a
#: test checks the package against this list): each records the
#: sub-proof whose answers it keeps out of the enclosing log.
EVIDENCE_SCOPE_CALLERS = (
    "jacopy.proof.theorems.TheoremDefinition._matches_modulo",
    "jacopy.packages.generalized._cited_rule.CitedTheoremMixin._cited",
    "jacopy.proof.result.conditions_refuted",
)

Predicate = Callable[[Expr], bool]


def same_fact(a: Property, b: Property) -> bool:
    """Do two declarations state the SAME fact — the same property type with
    the same parameters (provenance and proof aside)? Exact structural
    equality, never "compatible" (K-SAG F25-4 T5)."""
    import dataclasses

    if type(a) is not type(b):
        return False
    if not dataclasses.is_dataclass(a):
        return a == b
    plain = dict(provenance=Provenance.AXIOM, proof=None)
    return dataclasses.replace(a, **plain) == dataclasses.replace(b, **plain)


class Declaration(NamedTuple):
    """A RAW declaration as :meth:`PropertyRegistry.lookup` reports it:
    the property (or ``None``), its ``level`` (``"exact"``, ``"class"``,
    ``"predicate"`` or ``None``) and its comparable specificity ``rank``
    (smaller = more specific; the class level carries the MRO depth;
    ``None`` when undeclared). Stable public structure for consumers
    that restate the Scalar contract independently (the model oracle)."""

    prop: Optional[Property]
    level: Optional[str]
    rank: Optional[tuple]


#: Declaration LEVELS, most specific first: exact ``(0, 0)``, class
#: ``(1, mro index)``, predicate ``(2, 0)`` — every predicate is the
#: same level (registration order is a tie-break of the lookup, not a
#: specificity, so shadowing stays order-independent). A smaller tuple
#: is a strictly more specific declaration (the registry's own lookup
#: priority, applied ACROSS the Scalar-contract property types for
#: shadowing — see :class:`~jacopy.core.properties.Scalar`).
_EXACT = (0, 0)
_PREDICATE = (2, 0)


def _predicate_matches(pred, prop, expr, *, note: bool = False) -> bool:
    """Does the predicate ``pred`` (declaring ``prop``) match ``expr``? A
    CALLER's predicate that raises on ``expr`` (a partial one: ``e.name`` on
    a node without a name) does NOT match it — a declaration only adds facts,
    so losing it there is the cautious side (K-SAG F26-T T0 gate r2, ruling
    3). With ``note`` (a recorded read) the loss is stated in the open read
    log, so the ``requires`` of a verdict that read the node show it. A
    library predicate's failure is a bug and propagates."""
    try:
        return bool(pred(expr))
    except Exception as exc:  # noqa: BLE001 - a CALLER's predicate that fails on a node does not match it
        from jacopy.core.interrupt import caller_interrupt  # noqa: WPS433 - the caller's interrupt passes

        if str(getattr(pred, "__module__", "") or "").startswith("jacopy.") or caller_interrupt(exc):
            raise
        if note:
            from jacopy.core.trust import note_user_assumption  # noqa: WPS433

            note_user_assumption(expr, f"the predicate declaring {type(prop).__name__} raised "
                                       f"{type(exc).__name__} on it: read as not matching (its declaration "
                                       "is not used for it)")
        return False


def _contract_types():
    from jacopy.core.properties import Graded, NonCommuting, Scalar

    return Scalar, Graded, NonCommuting


def type_properties():
    """The property types that state what an expression IS (its kind, its
    degree, whether it is an ℝ-constant): the ones THE typing
    (:func:`~jacopy.central.objects.kind.kind_of`) reads of a declared
    symbol. A reader of the type asks :meth:`PropertyRegistry.hides` of
    exactly these (K-SAG F25G4 K4 M-1)."""
    return _contract_types()


def order_properties():
    """The property types the product sort reads to decide whether two
    factors may trade places and with which sign: the type properties
    (K-SAG F25G4 K4 M-1; :func:`~jacopy.algorithms.sort_product._swap_behavior`)
    and the stored :class:`~jacopy.core.properties.OrderRelation` of two
    operator atoms (K-SAG F26-T: read by THE order judgment, hidden like any
    other declaration by strict mode and :meth:`PropertyRegistry.axioms`)."""
    from jacopy.core.properties import OrderRelation

    return _contract_types() + (OrderRelation,)


# --------------------------------------------------------------------- #
# THE table of declaration readers (K-SAG F26-T T0.0, Q-T00-4)          #
# --------------------------------------------------------------------- #
#
# Every library property a caller can declare is either READ by some judge
# on the subject's shape, an ORDER declaration (its own guard,
# :meth:`PropertyRegistry._order_declaration_conflict`), or an ANNOTATION.
# A declaration that RESTRICTS or CONTRADICTS a move the library would
# otherwise make must be read where it is accepted: an ignored restriction
# yields a false CLOSED (KE r3 K-3 / K-4: ``Scalar`` on a compound,
# ``Symmetric`` on a wedge). An annotation only GRANTS and no rule reads it,
# so it licenses nothing: it is accepted (refused only where the object's
# own type contradicts it) and grants nothing until a reader exists. A
# family that adds a reader relaxes a row here, never the guard.


def _atom_subject(expr=None, cls=None) -> bool:
    from jacopy.core.expr import Atom

    return issubclass(cls, Atom) if cls is not None else isinstance(expr, Atom)


def _scalar_shape(expr=None, cls=None, registry=None) -> Optional[str]:
    """``Scalar``: read on an ATOM by THE constant predicate
    (:func:`~jacopy.central.calculus.scalars.is_real_constant`); a compound
    is constant by its leaves, its own ``Scalar`` is read by nobody. An
    atom whose OWN type is known and is no function (a form, a vector
    field, an operator, a tensor) is not a constant function: the constant
    predicate reads its type and never the declaration, which contradicts
    it (K-SAG F26-T T0.0 gate r1, K1 K-5 / KT K-5: refused like ``Closed``
    on a vector field)."""
    if not _atom_subject(expr, cls):
        return ("the constant judgment reads a compound by its leaves, never its own Scalar; declare it on "
                "the leaves")
    return _typed_against(expr, cls, ("function", "zero"),
                          "a constant is a function, and its type is not one: the constant judgment reads the "
                          "type, never the declaration")


def _slot_symmetry_shape(expr=None, cls=None, registry=None) -> Optional[str]:
    """``Symmetric`` / ``Antisymmetric`` / ``SlotSymmetries`` /
    ``GradedAntisymmetric``: read on the ATOM head of an evaluation
    (:class:`~jacopy.core.multi_eval.MultiEval`): as the head's slot
    symmetry, or — where the head's class grants one of its own (a metric is
    symmetric, a form alternating) — compared with it (``_symmetric_conflict``:
    a contradicting declaration is diagnosed, an agreeing one closes what it
    entitles). A compound head (``T + U``, ``a ∧ b``) is never read."""
    if not _atom_subject(expr, cls):
        return "an evaluation reads the slot symmetry of an atom head only; a compound head is never read"
    return None


def _antisymmetric_shape(expr=None, cls=None, registry=None) -> Optional[str]:
    """``Antisymmetric``: as every slot symmetry, and refused on a head its
    class grants SYMMETRIC (a metric, its inverse): with the definition it
    says the map is zero (K-SAG F26-T fix round 7, gate r7 KT K-5)."""
    from jacopy.core.trust import class_grant  # noqa: WPS433 - trust imports this module lazily

    if expr is not None and class_grant(expr, "symmetric_values") is True:
        return _Contradiction(
            "a metric is symmetric by definition, and nondegenerate; an antisymmetric one is jacopy.forms(n, degree=2)")
    return _slot_symmetry_shape(expr, cls, registry)


class _Contradiction(str):
    """A refusal reason that says the object's own type CONTRADICTS the
    declaration (the other reasons say no judge would read it)."""

    __slots__ = ()


def _anything(expr=None, cls=None, registry=None) -> Optional[str]:
    return None


def _closed_shape(expr=None, cls=None, registry=None) -> Optional[str]:
    """``Closed``: only a form can be closed (a function is a closed 0-form).
    Read by :class:`~jacopy.central.tangent.cartan_rules.ClosedFormDefinition`
    (``d(ω) = 0`` for the de Rham ``d``) on a form of ``TM`` or a function;
    on a form of another bundle it is accepted and not yet read (closed for
    an algebroid differential the bundle alone does not fix), and never
    zeroes the de Rham ``d``."""
    return _typed_against(expr, cls, ("form", "function", "zero"), "only a form can be closed")


def _poisson_annotation(expr=None, cls=None, registry=None) -> Optional[str]:
    """``Poisson`` (an annotation): only a bivector can be Poisson."""
    return _typed_against(expr, cls, ("multivector",), "only a bivector can be a Poisson structure", degree=2)


def _typed_against(expr, cls, kinds, why, *, degree=None) -> Optional[str]:
    """``why`` when the object's OWN type (registry-free: a symbol typed only
    by its registry ``Graded`` contradicts nothing) is KNOWN and none of
    ``kinds`` (of ``degree`` when given); a class is typed by a generic
    instance only where the class fixes the kind."""
    why = _Contradiction(why)
    if cls is not None:
        from jacopy.algebra.derivation import Derivation
        from jacopy.central.objects.metric import InverseMetric, Metric
        from jacopy.central.objects.multivector import PVector
        from jacopy.central.objects.tensor import Tensor
        from jacopy.central.objects.vector_field import VectorField
        from jacopy.core.expr import Integer, Rational

        fixed = {Derivation: "operator", Tensor: "tensor", Metric: "tensor", InverseMetric: "tensor",
                 Integer: "function", Rational: "function", PVector: "multivector", VectorField: "vector"}
        for klass, kind in fixed.items():
            if issubclass(cls, klass) and kind not in kinds:
                return why
        return None
    from jacopy.central.objects.kind import kind_of
    from jacopy.errors import JacoPyError

    try:
        typed = kind_of(expr, None)
    except (JacoPyError, RecursionError):
        return None  # a type that cannot be read contradicts nothing
    if not typed.known:
        return None
    if typed.kind not in kinds:
        return why
    if degree is not None and typed.concrete_degree is not None and typed.concrete_degree != degree:
        return why
    return None


_ANTICOMMUTING_OPERATOR = ("anticommuting is a relation between two operators, not a property of one: declare "
                            "it with registry.declare(AntiCommute(D, E)) (D∘D = 0: AntiCommute(D, D); several "
                            "at once: registry.declare_anticommuting(D, E, F))")
_ANTICOMMUTING_GRADED = ("the parity of a graded value is read from its degree: give it an odd degree (a form "
                         "built with degree=2*j + 1 for a symbolic odd one; on a symbol typed by its declaration, "
                         "Graded(2*j + 1)) — a Graded declared on a form of another symbolic degree is an "
                         "equation, not its parity")
_ANTICOMMUTING_SYMBOL = ("a plain symbol anticommutes by its degree: declare an odd Graded degree (Graded(1), or "
                         "Graded(2*j + 1) for a symbolic one), an element of that degree of a "
                         "graded-commutative algebra; for a graded algebra that is not graded commutative (Clifford "
                         "generators, matrix-valued forms) declare NonCommuting too")


def _subject_reads_as_operator(expr=None, cls=None) -> Optional[bool]:
    """Does the subject read as an OPERATOR factor in a product (a derivation,
    a vector field, an operator-typed symbol: a composition), ``False`` for a
    value of known kind, ``None`` when its kind is not known (a bare symbol, a
    class that fixes no kind)? The type source is THE typing, without a
    registry (a symbol typed only by its registry ``Graded`` reads as a
    value)."""
    if cls is not None:
        from jacopy.algebra.derivation import Derivation
        from jacopy.central.objects.multivector import PVector
        from jacopy.central.objects.vector_field import VectorField
        from jacopy.core.expr import Integer, Rational

        if issubclass(cls, (Derivation, VectorField)):
            return True
        from jacopy.central.objects.form import Form

        if issubclass(cls, (Form, PVector, Integer, Rational)):
            return False
        return None
    from jacopy.central.objects.kind import is_operator_factor, kind_of
    from jacopy.errors import JacoPyError

    try:
        typed = kind_of(expr, None)
    except (JacoPyError, RecursionError):
        return None  # a type that cannot be read: no kind
    if not typed.known:
        return None
    return is_operator_factor(typed, expr)


def _anticommuting_removed(expr=None, cls=None, registry=None) -> str:
    """Why the removed per-object ``AntiCommuting`` is refused on this subject,
    naming what to declare instead (K-SAG F26-T, design note §4): an operator
    states the relation itself; a form, a multivector or a function its
    degree; a plain symbol an odd ``Graded`` degree."""
    operator = _subject_reads_as_operator(expr, cls) if (expr is not None or cls is not None) else None
    if operator:
        return _ANTICOMMUTING_OPERATOR
    if operator is False:
        return _ANTICOMMUTING_GRADED
    if cls is None and expr is not None:
        return _ANTICOMMUTING_SYMBOL
    return f"{_ANTICOMMUTING_OPERATOR}; {_ANTICOMMUTING_GRADED}; {_ANTICOMMUTING_SYMBOL}"


_GRADED_COMMUTATIVE_REMOVED = (
    "the Koszul sign rule is a law of the product of a graded algebra, not a property of one element: two forms or "
    "graded symbols trade places with the sign their degrees give (a form built with forms(..., degree=k); a plain "
    "symbol declared Graded(k), an element of degree k of a graded-commutative algebra, with NonCommuting too for one "
    "that is not graded commutative); two operators compose and trade places only by a relation you declare, "
    "registry.declare(AntiCommute(D, E)) or registry.declare(Commute(D, E)); for a multivector and a form no swap "
    "of their product is certified (none of its laws is canonical), and its factors keep their order")


def _graded_commutative_removed(expr=None, cls=None, registry=None) -> str:
    """Why the removed ``GradedCommutative`` is refused on every subject
    (K-SAG F26-T fix round 5, the owner's ruling of 2026-12-02): the Koszul
    rule belongs to a graded algebra and its product, not to an element;
    which pairs swap, and why the mixed multivector-form product does not, is
    :func:`~jacopy.central.calculus.scalars._order_by_typing`'s."""
    return _GRADED_COMMUTATIVE_REMOVED


def _relation_only(expr=None, cls=None, registry=None) -> Optional[str]:
    """``Vanishes`` / ``OrderRelation``: read only as an order relation of two
    operator atoms, declared with :meth:`PropertyRegistry.declare` (a
    ``Commutator(D, E)`` that vanishes, or a statement ``AntiCommute(D, E)`` /
    ``Commute(D, E)``); never by class or by predicate."""
    return ("read only as an order relation of two operator atoms: declare registry.declare(Commutator(D, E), "
            "Vanishes()), registry.declare(AntiCommute(D, E)) or registry.declare(Commute(D, E))")


def declaration_readers():
    """THE table ``{property class: (role, readers, shape)}``: ``role`` is
    ``"read"``, ``"order"`` (:meth:`PropertyRegistry._order_declaration_conflict`),
    ``"annotation"`` or ``"removed"`` (refused on every subject, naming what to
    declare instead); ``readers`` names the judges that read it;
    ``shape(expr=…, cls=…, registry=…)`` is ``None`` where the declaration is
    accepted and the reason it is refused otherwise."""
    from jacopy.core.properties import (
        AntiCommuting, Antisymmetric, Closed, Graded, GradedAntisymmetric, GradedCommutative, NonCommuting,
        NonDegenerate, OrderRelation, Poisson, Scalar, SlotSymmetries, Symmetric, Vanishes,
    )

    slots = ("core.multi_eval.MultiEval.slot_symmetry", "core.multi_eval.admits_alternation",
             "core.multi_eval._symmetric_conflict", "core.multi_eval._graded_swap")
    return {
        Scalar: ("read", ("central.calculus.scalars.is_real_constant",), _scalar_shape),
        Graded: ("order", ("central.objects.kind.degree_reading",), _anything),
        NonCommuting: ("order", ("central.calculus.scalars.order_profile",), _anything),
        AntiCommuting: ("removed", (), _anticommuting_removed),
        Symmetric: ("read", slots, _slot_symmetry_shape),
        Antisymmetric: ("read", slots, _antisymmetric_shape),
        SlotSymmetries: ("read", slots, _slot_symmetry_shape),
        GradedAntisymmetric: ("read", slots, _slot_symmetry_shape),
        NonDegenerate: ("read", ("proof.kernel.extensionality.nondegeneracy_source",), _anything),
        GradedCommutative: ("removed", (), _graded_commutative_removed),
        OrderRelation: ("order", ("central.objects.kind.operator_relation",), _relation_only),
        Vanishes: ("order", ("central.objects.kind.operator_relation",), _relation_only),
        Closed: ("read", ("central.tangent.cartan_rules.ClosedFormDefinition",), _closed_shape),
        Poisson: ("annotation", (), _poisson_annotation),
    }


class _ExprTable:
    """THE registry's exact-expression table (K-SAG F26 C, KC S-1): a mapping
    ``expr -> {property type: property}`` filed under THE identity key
    (:func:`jacopy.core.trust.identity_key`), so a caller's ``__eq__`` /
    ``__hash__`` never decides which expression's declarations a lookup
    reads. Iteration, ``keys`` and ``items`` give the declared expressions
    themselves; indexing a missing expression opens an empty bucket (the
    ``defaultdict(dict)`` the table replaces); ``get`` / ``in`` never do."""

    __slots__ = ("_d",)

    def __init__(self, items=()) -> None:
        self._d: dict = {}
        for e, bucket in (items.items() if hasattr(items, "items") else items):
            self[e] = bucket if isinstance(bucket, _ClassTable) else _ClassTable(bucket)

    def __reduce__(self):
        # a copy or a pickle carries the (expression, bucket) pairs and files them again where it is loaded
        return (_ExprTable, (self.items(),))

    def __setstate__(self, state) -> None:
        # a pickle written before the table reduced to its pairs (keys of the saving process): filed again
        self.__init__(list(state[1]["_d"].values()))

    @staticmethod
    def _key(e):
        from jacopy.core.trust import identity_key  # noqa: WPS433 - trust imports this module lazily

        return identity_key(e)

    def __getitem__(self, e) -> dict:
        k = self._key(e)
        hit = self._d.get(k)
        if hit is None:
            hit = self._d[k] = (e, _bucket())
        return hit[1]

    def __setitem__(self, e, bucket) -> None:
        self._d[self._key(e)] = (e, bucket)

    def __delitem__(self, e) -> None:
        del self._d[self._key(e)]

    def get(self, e, default=None):
        hit = self._d.get(self._key(e))
        return default if hit is None else hit[1]

    def __contains__(self, e) -> bool:
        return self._key(e) in self._d

    def __iter__(self):
        return iter([e for e, _ in self._d.values()])

    def __len__(self) -> int:
        return len(self._d)

    def keys(self):
        return [e for e, _ in self._d.values()]

    def values(self):
        return [b for _, b in self._d.values()]

    def items(self):
        return list(self._d.values())


class _ClassTable:
    """THE registry's class-keyed table (K-SAG F26 C, KC r2 S-2 / M-1; merge
    MERGE-F26-OC): ``id(class) -> (class, value)`` in insertion order, so no
    class's (or metaclass's) ``__eq__`` / ``__hash__`` decides which entry a
    read finds. An entry holds its class (its id is not reused while it
    stands). The library's own reads use :meth:`of` / :meth:`holds` /
    :meth:`put` / :meth:`drop` / :meth:`opened`; the mapping protocol
    (``[]``, ``in``, ``get``, ``pop``, iteration over the classes) answers by
    identity alike. ``factory``: indexing a missing class opens
    ``factory()`` (the ``defaultdict`` the table replaces).

    An ``id`` is an address of ONE process: a pickle carries the ``(class,
    value)`` pairs and the table is filed again where it is loaded (pickled
    as it stood, every read missed in another process: gate r9 MK M-1)."""

    __slots__ = ("_d", "_factory")

    def __init__(self, items=(), factory=None) -> None:
        self._d: dict = {}
        self._factory = factory
        for cls, value in (items.items() if hasattr(items, "items") else items):
            self.put(cls, value)

    def __reduce__(self):
        return (_ClassTable, (self.items(), self._factory))

    def __setstate__(self, state) -> None:
        # a pickle written before the table reduced to its pairs (addresses of the saving process): filed again
        self.__init__(list(state[1]["_d"].values()), state[1].get("_factory"))

    # the library's reads and writes
    def of(self, cls, default=None):
        hit = self._d.get(id(cls))
        return default if hit is None or hit[0] is not cls else hit[1]

    def holds(self, cls) -> bool:
        hit = self._d.get(id(cls))
        return hit is not None and hit[0] is cls

    def put(self, cls, value) -> None:
        self._d[id(cls)] = (cls, value)

    def drop(self, cls, default=None):
        if not self.holds(cls):
            return default
        return self._d.pop(id(cls))[1]

    def opened(self, cls):
        """The value of ``cls``, a fresh ``factory()`` filed under it when absent."""
        if not self.holds(cls):
            self.put(cls, self._factory())
        return self.of(cls)

    def copy(self) -> "_ClassTable":
        out = _ClassTable(factory=self._factory)
        out._d = dict(self._d)
        return out

    # the mapping protocol, by identity
    def __getitem__(self, cls):
        if self.holds(cls):
            return self.of(cls)
        if self._factory is not None:
            return self.opened(cls)
        raise KeyError(cls)

    def __setitem__(self, cls, value) -> None:
        self.put(cls, value)

    def __delitem__(self, cls) -> None:
        if not self.holds(cls):
            raise KeyError(cls)
        self.drop(cls)

    def __contains__(self, cls) -> bool:
        return self.holds(cls)

    def get(self, cls, default=None):
        return self.of(cls, default)

    def pop(self, cls, default=None):
        return self.drop(cls, default)

    def __iter__(self):
        return iter([c for c, _ in self._d.values()])

    def __len__(self) -> int:
        return len(self._d)

    def keys(self):
        return [c for c, _ in self._d.values()]

    def values(self):
        return [v for _, v in self._d.values()]

    def items(self):
        return list(self._d.values())

    def __eq__(self, other) -> bool:
        if not isinstance(other, _ClassTable):
            return NotImplemented
        return len(self._d) == len(other._d) and all(
            other.holds(c) and other.of(c) == v for c, v in self._d.values())

    __hash__ = None  # a mutable table

    def __repr__(self) -> str:
        # its contents, like the dict it replaces (a snapshot's repr compares states, never addresses)
        return "{" + ", ".join(f"{c!r}: {v!r}" for c, v in self._d.values()) + "}"


def _bucket() -> "_ClassTable":
    """An empty ``{property class: property}`` table (exact and class buckets)."""
    return _ClassTable()


class PropertyRegistry:
    """Stores properties keyed by expression, class, or predicate.

    Lookup order in :meth:`get`:

    1. Exact expression match.
    2. Class-based: walks :attr:`type.__mro__` from most specific to
       :class:`Expr`.
    3. Predicate-based: first registered predicate whose property type
       matches wins.

    An expression or class may hold multiple *distinct* property types,
    but at most one of any given property-type from the same source
    (exact / class / predicate). Duplicate declarations at the same
    source raise :class:`ValueError`, the intended fix is an explicit
    :meth:`retract`.
    """

    def __init__(self, *, strict_axioms_only: bool = False) -> None:
        self._props: _ExprTable = _ExprTable()
        # expression class -> {property class: property}, both keyed by identity (MERGE-F26-OC)
        self._by_class: _ClassTable = _ClassTable(factory=_bucket)
        self._by_predicate: List[Tuple[Predicate, Property]] = []
        self._strict = strict_axioms_only
        # the axioms() whitelist: {property class: True} by identity, or None
        self._axiom_whitelist: Optional[_ClassTable] = None
        # bumped by EVERY mutation path (declarations, retractions, the
        # strict mode, the axioms() whitelist, a scope's rollback): a memo
        # of answers keyed by it is never read across a change
        self._version = 0

    @property
    def version(self) -> int:
        """A counter that changes whenever the registry's answers may
        change (read-only; for memos of registry-dependent judgments)."""
        return self._version

    # ---- mode ------------------------------------------------------ #

    @property
    def strict_axioms_only(self) -> bool:
        return self._strict

    @property
    def axiom_whitelist(self) -> Optional["_ClassTable"]:
        """The active :meth:`axioms` whitelist (``None``: everything
        visible) — public read access for independent restatements of
        the visibility rule (the model oracle). A table of property
        classes whose ``in`` answers by identity (iteration gives the
        classes)."""
        return self._axiom_whitelist

    def set_strict(self, strict: bool) -> None:
        _bump(self)
        self._strict = bool(strict)

    # ---- mutation: exact --------------------------------------------- #

    def declare(self, expr, prop: Optional[Property] = None) -> None:
        """Attach ``prop`` to the exact expression ``expr``.

        ORDER RELATIONS (K-SAG F26-T): ``declare(AntiCommute(D, E))``,
        ``declare(Commute(D, E))`` and ``declare(Commutator(D, E),
        Vanishes())`` state the caller's axiom ``D∘E = ∓E∘D`` about two
        operator atoms (:meth:`_declare_relation`); the removed per-object
        ``AntiCommuting`` is refused on every subject, naming what to declare
        instead.

        A ``NonCommuting`` / ``Graded(k ≠ 0)`` declaration
        on a NUMERAL (a library or a caller's ``Integer`` / ``Rational``, or a
        CLOSED arithmetic of them: every node a library ``Neg`` / ``Sum`` /
        ``Product`` / ``Power`` over such leaves) contradicts the numeral's
        type (an ℝ-constant: degree 0, commuting with everything):
        :class:`~jacopy.errors.ConflictingDeclarationError`, never a silent
        override or refusal (K-SAG F26-KC r4 M-3, lead decision: "what the
        caller gave"; THE guard :meth:`_numeral_order_conflict`, which
        :meth:`declare_for_class` asks too). A node with a symbol anywhere
        (``v + 0^(−1)``) or a caller's compound node (``MySum(v, v)``) is no
        numeral: its declaration is the caller's own and the order judgment
        reads it before the type. ``Graded(0)`` and the other declarations
        the type allows are accepted.

        An ORDER declaration (``NonCommuting``, ``Graded``
        of any degree) on a LIBRARY node passes THE guard
        :meth:`_order_declaration_conflict` (which :meth:`declare_for_class`
        asks too; :meth:`declare_for_predicate` takes none):
        ``NonCommuting`` only on a LEAF (no Expr edge:
        ``f``, ``X``, ``g``), never on a node with Expr edges (a compound
        ``Sum(f, g)``, ``Product(k, m)``, ``X(f)``, a slot-carrying atom
        ``g(X, Y)``, ``{f, g}``, ``Flat(g)``); ``Graded`` must agree with the
        degree the library reads from the node's type (a function: 0, a
        1-form: 1, ``X ∧ Y``: 2), and where no degree is read it is accepted
        on a leaf only. Otherwise
        :class:`~jacopy.errors.ConflictingDeclarationError`: a rule or a
        normalizer that rewrites the node, or a judge that reads the type,
        would never see the declaration, so a move it forbids would be made.
        A caller's node is a leaf for the library (never rewritten): its
        declaration stands.

        The engine's opaque operand (:class:`~jacopy.core.opaque_operand.OpaqueOperand`,
        K-SAG lane E) is never a subject, alone or anywhere inside one:
        :class:`~jacopy.errors.JacoPyValueError`, before anything changes."""
        from jacopy.core.properties import RelationStatement  # noqa: WPS433

        if isinstance(expr, RelationStatement) and prop is None:
            self._declare_relation(expr.left, expr.right, expr.sign)
            return
        if not isinstance(expr, Expr):
            raise TypeError("Registry key must be an Expr")
        if not isinstance(prop, Property):
            raise TypeError("Can only declare Property instances")
        from jacopy.core.opaque_operand import refuse_registry_subject  # noqa: WPS433

        refuse_registry_subject(expr=expr)
        if self._vanishing_commutator(expr, prop):
            return
        self._removed_declaration_refusal(prop, expr=expr)
        self._numeral_order_conflict(prop, expr=expr)
        self._order_declaration_conflict(prop, expr=expr)
        self._unread_declaration_conflict(prop, expr=expr)
        _bump(self)
        bucket = self._props[expr]
        kind = type(prop)
        if bucket.holds(kind):
            if bucket.of(kind) == prop:
                return  # the SAME declaration again: a no-op (J-013; re-run cells, retried loads)
            raise ValueError(
                f"conflicting {kind.__name__} already declared on {expr!r}: "
                f"{bucket.of(kind)!r} vs {prop!r}; retract first"
            )
        bucket.put(kind, prop)
        if self._contract_relevant(prop):
            # the EFFECTIVE state after the mutation is validated; on a
            # contradiction the mutation is undone (order-independent:
            # whichever declaration comes last is the one refused)
            try:
                self._validate_contract(exprs=(expr,))
                self._degree_system_conflict(prop, expr=expr)
            except Exception:
                bucket.drop(kind)
                raise

    # ---- order relations of operator atoms (K-SAG F26-T) -------------- #

    @staticmethod
    def _removed_declaration_refusal(prop: Property, *, expr: Optional[Expr] = None,
                                     cls: Optional[Type[Expr]] = None, predicate: bool = False) -> None:
        """THE refusal of a removed per-object declaration (the ``"removed"``
        rows of :func:`declaration_readers`: ``AntiCommuting``,
        ``GradedCommutative``; a caller's subclass of one included), on every
        declaration route, naming what to declare instead (the row's text)."""
        removed = next(((klass, row[2]) for klass, row in declaration_readers().items()
                        if row[0] == "removed" and isinstance(prop, klass)), None)
        if removed is None:
            return
        from jacopy.errors import ConflictingDeclarationError  # noqa: WPS433

        klass, shape = removed
        why = shape(expr=None if predicate else expr, cls=cls)
        subject = ("a predicate" if predicate else
                   f"the class {cls.__name__}" if cls is not None else repr(expr))
        raise ConflictingDeclarationError(
            f"{klass.__name__} declared on {subject}: the per-object {klass.__name__} declaration was removed; {why}"
        )

    @staticmethod
    def _relation_key(left: Expr, right: Expr) -> Expr:
        """THE key an order relation of ``left`` and ``right`` is stored on: the
        graded commutator of the two, in THE structural order (one key for
        ``AntiCommute(D, E)`` and ``AntiCommute(E, D)``)."""
        from jacopy.algebra.commutator import Commutator  # noqa: WPS433 - the algebra layer sits above core
        from jacopy.core.order import structural_key  # noqa: WPS433

        if structural_key(right) < structural_key(left):
            left, right = right, left
        return Commutator(left, right)

    def _vanishing_commutator(self, expr: Expr, prop: Property) -> bool:
        """``declare(Commutator(D, E), Vanishes())``: the graded commutator
        ``[D, E] = D∘E − (−1)^{|D||E|} E∘D`` vanishes, so ``D∘E = (−1)^{|D||E|}
        E∘D`` — the order relation of that sign, when THE degree judge decides
        the parity of ``|D||E|`` (:func:`~jacopy.central.objects.kind.commutator_sign`);
        otherwise :class:`~jacopy.errors.ConflictingDeclarationError` ("declare
        AntiCommute / Commute"). ``True`` when the declaration was this one
        (stored as the relation); ``False`` for every other declaration."""
        from jacopy.core.properties import Vanishes  # noqa: WPS433
        from jacopy.core.trust import library_instance  # noqa: WPS433

        if type(prop) is not Vanishes:
            return False
        from jacopy.algebra.commutator import Commutator  # noqa: WPS433

        if not library_instance(expr, Commutator):
            return False  # judged as every other declaration: no judge reads it there (refused)
        from jacopy.central.objects.kind import commutator_sign  # noqa: WPS433 - THE degree judge
        from jacopy.errors import ConflictingDeclarationError  # noqa: WPS433

        sign = commutator_sign(expr.a, expr.b)
        if sign is None:
            raise ConflictingDeclarationError(
                f"Vanishes() declared on {expr!r}: the degrees of {expr.a!r} and {expr.b!r} do not decide the "
                "parity of the sign (−1)^{|D||E|} of the graded commutator; declare the relation itself, "
                "registry.declare(AntiCommute(D, E)) or registry.declare(Commute(D, E))"
            )
        self._declare_relation(expr.a, expr.b, sign, commutator=True)
        return True

    @staticmethod
    def _relation_statement(key: Expr, sign: int, *, commutator: bool = False) -> str:
        """THE text of the relation stored on ``key`` (``Commutator(a, b)`` in
        THE structural order): ``a∘b = −b∘a``, ``a∘a = 0``, ``a∘b = b∘a``;
        ``[a, b] = 0, so …`` when stated as a vanishing commutator."""
        from jacopy.core.trust import same_value  # noqa: WPS433

        a, b = key.a._repr_inner(), key.b._repr_inner()
        if sign < 0:
            text = f"{a}∘{a} = 0" if same_value(key.a, key.b) else f"{a}∘{b} = −{b}∘{a}"
        else:
            text = f"{a}∘{b} = {b}∘{a}"
        return f"[{a}, {b}] = 0, so {text}" if commutator else text

    def _declare_relation(self, left, right, sign: int, *, commutator: bool = False) -> None:
        """Store the caller's axiom ``left∘right = sign · right∘left`` as an
        :class:`~jacopy.core.properties.OrderRelation` on THE key
        (:meth:`_relation_key`), after THE type judge accepts the pair
        (:func:`~jacopy.central.objects.kind.relation_refusal`, design note §4:
        two abstract operator atoms, or an abstract one and a library operator;
        refused between two library operators, an operator and a value, two
        values, a compound and anything, and ``Commute(D, D)``, which states
        nothing). The SAME relation again is a no-op; another relation of the
        same pair raises :class:`ValueError` (retract first)."""
        from jacopy.central.objects.kind import relation_refusal  # noqa: WPS433 - THE type judge
        from jacopy.core.opaque_operand import refuse_registry_subject  # noqa: WPS433
        from jacopy.core.properties import OrderRelation  # noqa: WPS433
        from jacopy.errors import ConflictingDeclarationError  # noqa: WPS433

        for x in (left, right):
            if not isinstance(x, Expr):
                raise TypeError("an order relation relates two expressions")
            refuse_registry_subject(expr=x)
        key = self._relation_key(left, right)
        statement = self._relation_statement(key, sign, commutator=commutator)
        why = relation_refusal(left, right, sign)
        if why is not None:
            raise ConflictingDeclarationError(f"the relation {statement} is refused: {why}")
        _bump(self)
        bucket = self._props[key]
        held = bucket.of(OrderRelation)
        if held is not None:
            if held.sign == sign:
                return  # the SAME relation again (in either spelling): a no-op (J-013)
            raise ValueError(
                f"conflicting order relation already declared on {key!r}: {held.statement} vs {statement}; "
                "retract first"
            )
        bucket.put(OrderRelation, OrderRelation(sign, statement))

    def retract_relation(self, left: Expr, right: Expr, sign: Optional[int]) -> Optional[Property]:
        """Withdraw the order relation ``left∘right = sign · right∘left`` (either
        order): every verdict that rests on it is withdrawn with it (its
        ``requires`` name it; the registry's version changes). Only the
        relation NAMED is withdrawn (K-SAG F26-T fix round 4, K1 r4 K-5): a
        relation of the pair with the other sign stays, and the retract
        returns ``None`` as for any property that is not there; ``sign``
        ``None`` (a vanishing commutator whose sign the degrees do not decide)
        names no relation."""
        from jacopy.core.properties import OrderRelation  # noqa: WPS433

        _bump(self)
        bucket = self._props.get(self._relation_key(left, right))
        if bucket is None or sign is None:
            return None
        held = bucket.of(OrderRelation)
        if held is None or held.sign != sign:
            return None
        return bucket.drop(OrderRelation)

    def declare_anticommuting(self, *operators) -> None:
        """Shorthand: ``AntiCommute(D, E)`` for every pair and
        ``AntiCommute(D, D)`` for every square of ``operators``, each its own
        axiom record. All or nothing: a refused relation leaves the registry
        unchanged."""
        from jacopy.core.properties import AntiCommute  # noqa: WPS433

        if not operators:
            raise TypeError("declare_anticommuting needs at least one operator")
        snap = self._snapshot()
        try:
            for i, a in enumerate(operators):
                for b in operators[i:]:
                    self.declare(AntiCommute(a, b))
        except BaseException:
            self._restore(snap)
            raise

    def _order_declaration_conflict(self, prop: Property, *, expr: Optional[Expr] = None,
                                    cls: Optional[Type[Expr]] = None) -> None:
        """THE order-declaration guard of both declaration paths (:meth:`declare`
        and :meth:`declare_for_class`; K-SAG lane E: KE K-5a, KE r2 S-1 / K-3,
        KE r3 S-1). An ORDER declaration is ``NonCommuting`` or ``Graded`` of
        any degree (``Graded(0)`` too: on a 1-form it would permit a swap the
        type forbids). Every one a judge would not read is refused with
        :class:`~jacopy.errors.ConflictingDeclarationError`:

        * ``NonCommuting``: only of a library LEAF, an
          atom with no Expr edge (a symbol, a form, a vector field, a
          metric; a leaf class: an Atom class whose nodes carry no slot). A
          node with Expr edges (``Sum(f, g)``, ``X(f)``, ``g(X, Y)``,
          ``{f, g}``, ``Flat(g)``; the classes ``Sum``, ``Expr``,
          ``MetricValue``) is rewritten by rules and normalizers that
          derive its order from its parts, and the restriction is lost.
        * ``Graded``: the declaration is compared with the degree THE
          degree judge reads from the node's TYPE (:meth:`_type_degree`:
          a function 0, a form / p-vector its degree, a vector 1, an
          operator atom its own degree, a compound operator the degree its
          operands give it, a tensor leaf 0); the judges read the type,
          never the declaration, so the declaration must agree with it: on
          a node with edges it must be that very degree (a symbolic one
          identically); on a leaf its difference must not be a nonzero
          constant nor odd (a symbolic gap of an undecided parity is an
          equation on the degree variables, and the equations of all the
          registry's declarations must have a common solution). Where no
          degree is read from the type (a bare symbol) the declaration is
          the reading of a leaf only: a node with edges refuses it. A
          library class whose instances carry a degree of their own
          (``Form``, ``PVector``, ``EndoForm``, a derivation class, a class
          stating a ``degree``, and a class above them such as ``Atom``)
          states one degree of instances of several: refused; a
          vector-field class (every instance of degree 1), a numeral class
          (degree 0) and a tensor class (degree 0) are compared like a
          leaf.

        A caller's node or class is a leaf for the library (never rewritten,
        its declaration stands). A node whose edges or type cannot be read
        is no leaf and has no read degree."""
        from jacopy.core.properties import Graded, NonCommuting  # noqa: WPS433
        from jacopy.core.trust import is_library_class  # noqa: WPS433

        if not isinstance(prop, (NonCommuting, Graded)):
            return
        own = None
        if cls is not None:
            if not (isinstance(cls, type) and is_library_class(cls)):
                return
            leaf = self._leaf_class(cls)
            subject = f"the library class {cls.__name__}"
            if leaf:
                varies, own = self._class_degree(cls)
                if not isinstance(prop, Graded):
                    return
                else:
                    why = ("its instances carry degrees of their own, which the library reads from their type"
                           if varies else self._graded_disagreement(prop, own, leaf=True))
            else:
                why = "its nodes carry Expr edges; declare it on the leaf objects"
        else:
            if not is_library_class(type(expr)):
                return
            leaf = self._leaf_node(expr)
            subject = f"the library node {expr!r}"
            if not isinstance(prop, Graded):
                if leaf:
                    return
                why = "a node with Expr edges; declare it on the leaf objects"
            else:
                own = self._type_degree(expr, leaf=leaf)
                why = self._graded_disagreement(prop, own, leaf=leaf)
        # the equations of the symbolic declarations must have a common integer solution: judged once the
        # declaration is stored (:meth:`_degree_system_conflict`, every route)
        if why is None:
            return
        from jacopy.errors import ConflictingDeclarationError  # noqa: WPS433

        raise ConflictingDeclarationError(
            f"{prop!r} declared on {subject}: {why}. The library reads the order of such a node from its "
            "parts and its type, and a declaration it does not read would be lost"
        )

    def _unread_declaration_conflict(self, prop: Property, *, expr: Optional[Expr] = None,
                                     cls: Optional[Type[Expr]] = None) -> None:
        """THE unread-declaration guard of both declaration paths (K-SAG
        F26-T T0.0, Q-T00-4): a library property is accepted only on a
        subject shape some judge reads, or as an annotation the object's
        type does not contradict (:func:`declaration_readers`); otherwise
        :class:`~jacopy.errors.ConflictingDeclarationError`. A caller's
        property class is the caller's business (no library reader is
        asked of it)."""
        row = None
        for klass, entry in declaration_readers().items():
            if type(prop) is klass:  # by identity: a caller's subclass is its own property
                row = entry
                break
        if row is None:
            return
        why = row[2](expr=expr, cls=cls, registry=self)
        if why is None:
            return
        from jacopy.errors import ConflictingDeclarationError  # noqa: WPS433

        subject = f"the class {cls.__name__}" if cls is not None else repr(expr)
        tail = "" if type(why) is _Contradiction else ". A declaration no judge reads would be lost"
        raise ConflictingDeclarationError(f"{prop!r} declared on {subject}: {why}{tail}")

    def predicate_declaration_conflict(self, expr: Expr) -> None:
        """THE unread-declaration guard of the PREDICATE route (K-SAG F26-T
        T0.0 gate r1, K1 K-4). A predicate's subjects cannot be judged when it
        is declared (the nodes it matches include those an engine builds
        mid-proof), so the guard runs where a node is READ: THE typing asks
        it of every node it types under this registry
        (:func:`~jacopy.central.objects.kind.kind_of`). A library property a
        predicate declares on a node of a shape no judge reads (``Symmetric``
        on a wedge, ``Scalar`` on a sum or on a 1-form, ``Closed`` on a vector
        field: :func:`declaration_readers`) contradicts that node:
        :class:`~jacopy.errors.ConflictingDeclarationError`, and no verdict
        holding the node is reached. A caller's property class is the
        caller's business."""
        if not self._by_predicate:
            return
        rows = None
        for pred, prop in tuple(self._by_predicate):
            if rows is None:
                rows = declaration_readers()
            row = next((entry for klass, entry in rows.items() if type(prop) is klass), None)
            if row is None or row[2] is _anything:
                continue
            if not _predicate_matches(pred, prop, expr):
                continue  # a caller's predicate that raises on the node does not match it (gate r2 ruling 3)
            why = row[2](expr=expr, registry=self)
            if why is None:
                continue
            from jacopy.errors import ConflictingDeclarationError  # noqa: WPS433

            raise ConflictingDeclarationError(
                f"{prop!r} declared by a predicate that matches {expr!r}: {why}. A declaration no judge "
                "reads would be lost"
            )

    @staticmethod
    def _leaf_node(expr: Expr) -> bool:
        """Is the library node ``expr`` a LEAF: an atom with no Expr edge (an
        edge set that cannot be read: no leaf)? THE leaf reading the degree
        judge asks too (:func:`~jacopy.central.objects.kind.leaf_node`)."""
        from jacopy.core.expr import Atom  # noqa: WPS433
        from jacopy.core.fields import edges  # noqa: WPS433

        if not isinstance(expr, Atom):
            return False
        try:
            return not edges(expr)
        except Exception as exc:  # noqa: BLE001 - edges that cannot be read: no leaf
            from jacopy.core.interrupt import caller_interrupt  # noqa: WPS433 - the caller's interrupt passes

            if caller_interrupt(exc):
                raise
            return False

    @staticmethod
    def _leaf_class(cls: Type[Expr]) -> bool:
        """Is the library class ``cls`` a LEAF class: an Atom class whose nodes
        carry no slot (class-level ``rewritable_slots``)?"""
        from jacopy.core.expr import Atom  # noqa: WPS433

        slots = getattr(cls, "rewritable_slots", None)
        return issubclass(cls, Atom) and (slots is None or (type(slots) is tuple and not slots))

    def _type_degree(self, expr: Expr, *, leaf: bool):
        """The degree the library reads from the TYPE of the library node
        ``expr``, or ``None`` when its type reads none: a leaf by its own
        registry-free typing (a form, a p-vector, a vector field; a bare
        symbol is typed by its declarations, so it reads none), a node with
        edges by the typing its operands give it under this registry (THE
        reading of the order judgments: ``f + g`` of two functions is a
        function, ``f·X`` a vector). A function reads 0; a form, a valued
        form, a vector and a multivector their degree; a type of any degree
        and every other kind read none. A typing that answers with its
        documented signal (a :class:`~jacopy.errors.JacoPyError`, a node too
        deep to walk) reads none; any other exception is a bug and propagates
        (the typing-query ratchet: no broad handler around ``kind_of``)."""
        from jacopy.central.objects.kind import kind_of, type_degree  # noqa: WPS433 - the type source sits above core
        from jacopy.errors import JacoPyError  # noqa: WPS433

        try:
            typed = kind_of(expr, None if leaf else self)
            if typed.any_degree:
                return None
            # THE degree judge's exterior reading (K-SAG F26-T T0.0; its operands read under this registry,
            # gate r2 ruling 7): the declaration is not read here
            return type_degree(expr, typed, None if leaf else self)
        except (JacoPyError, RecursionError):  # the documented signals: no degree is read
            return None

    @staticmethod
    def _class_degree(cls: Type[Expr]):
        """``(varies, degree)`` of the instances of the library leaf class
        ``cls``: ``varies`` when its instances carry degrees of their own
        that the class does not fix (a ``Form``, ``PVector`` or ``EndoForm``
        class, or a class above one of the graded leaf classes such as
        ``Atom``); else the one degree all instances are typed with (a
        vector-field class: 1, a numeral class: 0, a tensor class: 0) or
        ``None`` (no degree read: ``Symbol``) — THE degree judge's class
        reading (:func:`~jacopy.central.objects.kind.class_degree_reading`,
        K-SAG F26-T T0.0: a class whose instances carry a ``degree`` of their
        own, ``ConnectionCoefficient``, ``ExteriorDerivative``, varies)."""
        from jacopy.central.objects.kind import class_degree_reading  # noqa: WPS433 - the type source sits above core

        return class_degree_reading(cls)

    @staticmethod
    def _graded_disagreement(prop: Property, own, *, leaf: bool) -> Optional[str]:
        """Why ``Graded(prop.degree)`` disagrees with the degree ``own`` read
        from the subject's type (``None``: none read), or ``None`` when it
        is accepted (the rule of :meth:`_order_declaration_conflict`)."""
        from jacopy.central.objects.kind import graded_degree  # noqa: WPS433 - THE degree judge (F26-T T0.0 r1)

        declared = graded_degree(prop)
        try:
            symbolic = declared.as_int() is None
        except Exception as exc:  # noqa: BLE001 - an unreadable degree is no concrete one
            from jacopy.core.interrupt import caller_interrupt  # noqa: WPS433 - the caller's interrupt passes

            if caller_interrupt(exc):
                raise
            symbolic = True
        if own is None:
            if leaf:
                return None
            return "no degree is read from its type and it carries Expr edges; declare it on the leaf objects"
        if not leaf:
            if (declared - own).as_int() == 0:
                return None  # exactly the degree its type gives it (a symbolic one too: an + bn, Graded(n))
            if symbolic:
                return f"a symbolic degree on a node with Expr edges, whose type is read (degree {own})"
            return f"its type gives it degree {own}"
        try:
            gap = declared - own
            fixed, parity = gap.as_int(), gap.parity()
        except Exception as exc:  # noqa: BLE001 - a gap that cannot be read is no agreement
            from jacopy.core.interrupt import caller_interrupt  # noqa: WPS433 - the caller's interrupt passes

            if caller_interrupt(exc):
                raise
            return f"its type gives it degree {own}"
        if (fixed is not None and fixed != 0) or (fixed is None and parity == 1):
            return f"its type gives it degree {own}"
        return None

    def _degree_system_conflict(self, prop: Property, *, expr: Optional[Expr] = None,
                                cls: Optional[Type[Expr]] = None) -> None:
        """THE joint check of the degree declarations, on EVERY declaration
        route (a library or a caller's node or class; K-SAG F26-T T0 gate r2,
        ruling 2): once a ``Graded`` declaration is stored, the integer
        equations of the registry's symbolic degree declarations (THE degree
        judge's :func:`~jacopy.central.objects.kind.degree_declaration_conflict`)
        must have a common integer solution in the part the declared
        subject touches; otherwise :class:`~jacopy.errors.ConflictingDeclarationError`
        names THIS declaration (the caller undoes the store)."""
        from jacopy.core.properties import Graded  # noqa: WPS433

        if not isinstance(prop, Graded):
            return
        from jacopy.central.objects.kind import degree_declaration_conflict  # noqa: WPS433

        try:
            why = degree_declaration_conflict(self, expr=expr, cls=cls)
        except Exception as exc:  # noqa: BLE001 - only a CALLER's code that raised while read (re-raised otherwise)
            from jacopy.core.interrupt import caller_interrupt  # noqa: WPS433 - the caller's interrupt passes
            from jacopy.proof.result import raised_in_callers_code  # noqa: WPS433 - THE caller-code boundary

            if not raised_in_callers_code(exc) or caller_interrupt(exc):
                raise
            return  # a caller's degree that cannot be read is judged where it is read (its failure named there)
        if why is None:
            return
        from jacopy.errors import ConflictingDeclarationError  # noqa: WPS433

        subject = f"the class {cls.__name__}" if cls is not None else repr(expr)
        raise ConflictingDeclarationError(f"{prop!r} declared on {subject}: {why}")

    @staticmethod
    def _numeral_order_conflict(prop: Property, *, expr: Optional[Expr] = None,
                                cls: Optional[Type[Expr]] = None) -> None:
        """THE numeral guard of both declaration paths (:meth:`declare` and
        :meth:`declare_for_class`): a ``NonCommuting`` /
        ``Graded(k ≠ 0)`` declaration on a numeral (an exact ``expr`` that is
        a library or a caller's ``Integer`` / ``Rational``, or a CLOSED
        arithmetic of them: every node a library ``Neg`` / ``Sum`` /
        ``Product`` / ``Power`` over such leaves; a ``cls`` that is
        ``Integer``, ``Rational`` or a caller's subclass of them) contradicts
        the numeral's type: :class:`~jacopy.errors.ConflictingDeclarationError`
        (K-SAG F26-KC r4 M-3). Not a numeral: a node with a symbol anywhere
        (``v + 0^(−1)``), a caller's compound node (``MySum(v, v)``, a node
        the library's numeral reading does not read: the caller's own
        declaration, read by the order judgment before the type), and a
        class above the numerals (``Atom``, ``Expr``: its declaration
        answers for numerals only through the cascade, where the order
        judgment reads it before the type)."""
        from jacopy.central.objects.kind import graded_degree  # noqa: WPS433 - THE degree judge (F26-T T0.0 r1)
        from jacopy.core.properties import Graded, NonCommuting  # noqa: WPS433

        if not (isinstance(prop, NonCommuting) or (
                isinstance(prop, Graded) and graded_degree(prop).as_int() not in (None, 0))):
            return
        from jacopy.core.expr import Integer, Neg, Power, Product, Rational, Sum  # noqa: WPS433

        if cls is not None:
            if not issubclass(cls, (Integer, Rational)):
                return
            subject = f"the numeral class {cls.__name__}"
        else:
            # closedness, not the value: THE numeral reading ranks a foreign node and an undefined
            # sub-numeral before a symbol, so its kind does not say whether a symbol is present
            stack, seen = [expr], set()
            while stack:
                node = stack.pop()
                if id(node) in seen or isinstance(node, (Integer, Rational)):
                    continue
                seen.add(id(node))
                if not any(type(node) is c for c in (Neg, Sum, Product, Power)):
                    return  # a symbol or a caller's node: not a numeral (class by identity)
                stack.extend(node.children)
            subject = f"the numeral {expr!r}"
        from jacopy.errors import ConflictingDeclarationError  # noqa: WPS433

        raise ConflictingDeclarationError(
            f"{prop!r} declared on {subject}: the declaration contradicts the numeral's "
            "type (an R-constant of degree 0 that commutes with everything)"
        )

    # ---- Scalar contract: levels, shadowing, validation -------------- #

    @staticmethod
    def _contract_relevant(prop) -> bool:
        return isinstance(prop, _contract_types())

    def _cascade(self, expr, prop_cls, mro=None, note=False):
        """THE lookup cascade: every declaration of EXACTLY type
        ``prop_cls`` that answers for ``expr`` (or for a generic
        instance of the class whose ``mro`` is given when ``expr`` is
        ``None`` — predicates cannot be evaluated then), as
        ``(property, level)`` in specificity order: exact → class
        (MRO order) → predicate (registration order). Every level
        matches the property type exactly (a subclass of ``prop_cls``
        is another property, at every level alike; K1-11). A caller's
        predicate that raises on ``expr`` does not match it
        (:func:`_predicate_matches`; noted in the open read log with
        ``note``: a recorded read)."""
        if expr is not None:
            bucket = self._props.get(expr)
            prop = None if bucket is None else bucket.of(prop_cls)
            if prop is not None:
                yield prop, _EXACT
            if mro is None:
                mro = type(expr).__mro__
        for i, klass in enumerate(mro):
            bucket = self._by_class.of(klass)
            prop = None if bucket is None else bucket.of(prop_cls)
            if prop is not None:
                yield prop, (1, i)
        if expr is not None:
            for pred, p in self._by_predicate:
                if type(p) is prop_cls and _predicate_matches(pred, p, expr, note=note):
                    yield p, _PREDICATE

    def _raw(self, expr, prop_cls, mro=None, note=False):
        """``(property, level)`` of the most specific UNFILTERED
        declaration (the head of :meth:`_cascade`), ``(None, None)``
        when nothing is declared — the raw data the Scalar contract is
        decided on."""
        for hit in self._cascade(expr, prop_cls, mro, note=note):
            return hit
        return None, None

    def lookup(self, expr: Expr, prop_cls: Type[P], *, record: bool = False):
        """The :class:`Declaration` ``(prop, level, rank)`` of the RAW declaration (no
        visibility filter, no shadowing) that answers ``prop_cls`` for
        ``expr``: ``level`` is ``"exact"``, ``"class"`` or
        ``"predicate"``, ``rank`` the comparable specificity tuple
        (smaller = more specific; class level carries the MRO depth),
        or ``(None, None, None)``. Public read access to the
        declaration data for consumers that must restate the Scalar
        contract independently (the model oracle) or decide it on the
        raw answers (the predicate's clash check: a visibility filter
        never turns a declared graded element into a constant). With
        ``record=True`` the raw answer is appended to the open read log
        as a RAW fact — a hypothesis checked against the raw
        declarations of the citing registry."""
        prop, rank = self._raw(expr, prop_cls, note=record)
        if record:
            stack = getattr(_READS, "stack", None)
            if stack:
                stack[-1].append((expr, prop_cls, prop, RAW_READ))
        if prop is None:
            return Declaration(None, None, None)
        return Declaration(prop, ("exact", "class", "predicate")[rank[0]], rank)

    def lookup_all(self, expr: Expr, prop_cls: Type[P]) -> Tuple["Declaration", ...]:
        """Every RAW declaration of exactly ``prop_cls`` answering for
        ``expr``, in cascade order (exact → class by MRO → predicate),
        as :class:`Declaration` triples — public read access for an
        independent restatement of :meth:`get`'s cascade (the model
        oracle); not recorded as a read."""
        names = ("exact", "class", "predicate")
        return tuple(Declaration(p, names[rank[0]], rank) for p, rank in self._cascade(expr, prop_cls))

    def _scalar_shadowed(self, expr, mro, level) -> bool:
        """Is a Scalar found at ``level`` shadowed by a STRICTLY more
        specific Graded / NonCommuting declaration?
        (Raw declarations: a visibility filter must not turn a declared
        function into a constant.)"""
        if level == _EXACT:
            return False
        from jacopy.central.objects.kind import declared_graded  # noqa: WPS433 - THE degree judge (F26-T T0.0)
        from jacopy.core.properties import NonCommuting  # noqa: WPS433

        levels = (declared_graded(expr, self, read="raw", mro=mro, level=True)[1],
                  self._raw(expr, NonCommuting, mro)[1])
        return any(other_level is not None and other_level < level for other_level in levels)

    def _effective_scalar(self, expr, mro=None):
        """The effective (shadowing applied, unfiltered) Scalar answer."""
        from jacopy.core.properties import Scalar  # noqa: WPS433

        prop, level = self._raw(expr, Scalar, mro)
        if prop is None or self._scalar_shadowed(expr, mro, level):
            return None
        return prop

    def _check_contract(self, expr, mro=None) -> None:
        """Refuse the EFFECTIVE answers for ``expr`` (or a generic
        instance of ``mro[0]``) when an unshadowed Scalar meets a
        clashing declaration (:func:`~jacopy.core.properties.scalar_contract_clash`)."""
        from jacopy.central.objects.kind import declared_graded  # noqa: WPS433 - THE degree judge (F26-T T0.0)
        from jacopy.core.properties import NonCommuting, ScalarContractError, scalar_contract_clash

        if expr is not None and mro is None:
            mro = type(expr).__mro__
        scalar = self._effective_scalar(expr, mro)
        if scalar is None:
            return
        clash = scalar_contract_clash(
            declared_graded(expr, self, read="raw", mro=mro),
            self._raw(expr, NonCommuting, mro)[0],
        )
        if clash is not None:
            where = expr if expr is not None else f"<{mro[0].__name__}>"
            raise ScalarContractError(
                f"{where!r}: Scalar contradicts {clash!r} — Scalar means an "
                "ℝ-constant (degree 0, commutes with every operator); "
                "declare a function Graded(0) instead of Scalar"
            )

    def _validate_contract(self, *, exprs=(), classes=()) -> None:
        """Validate the effective state for the given exact expressions
        and for generic instances of the given classes (plus every
        registered subclass and every exact-declared instance)."""
        for e in exprs:
            self._check_contract(e)
        for cls in classes:
            seen = _ClassTable()  # by identity (MERGE-F26-OC)
            for sub in [cls] + [c for c in self._by_class if issubclass(c, cls)]:
                if not seen.holds(sub):
                    seen.put(sub, True)
                    self._check_contract(None, mro=sub.__mro__)
            for e in list(self._props):
                if isinstance(e, cls):
                    self._check_contract(e)

    def retract(
        self, expr, prop_cls: Optional[Type[Property]] = None
    ) -> Optional[Property]:
        """Remove the exact-expression property of type ``prop_cls``.
        A retract that would EXPOSE a Scalar contradiction (the removed
        declaration was shadowing one, or was the ``Graded(0)`` hiding
        a class-level ``Graded(k)``) is refused and leaves the registry
        unchanged. ``retract(AntiCommute(D, E))`` / ``retract(Commute(D,
        E))`` / ``retract(Commutator(D, E), Vanishes)`` withdraw the order
        relation they name (:meth:`retract_relation`): the one of their sign,
        never the pair's relation of the other sign."""
        from jacopy.core.properties import RelationStatement, Vanishes  # noqa: WPS433

        if isinstance(expr, RelationStatement) and prop_cls is None:
            return self.retract_relation(expr.left, expr.right, expr.sign)
        if prop_cls is Vanishes:
            from jacopy.algebra.commutator import Commutator  # noqa: WPS433
            from jacopy.core.trust import library_instance  # noqa: WPS433

            if library_instance(expr, Commutator):
                from jacopy.central.objects.kind import commutator_sign  # noqa: WPS433 - THE degree judge

                return self.retract_relation(expr.a, expr.b, commutator_sign(expr.a, expr.b))
        if prop_cls is None:
            raise TypeError("retract(expr, prop_cls) needs the property class")
        _bump(self)
        bucket = self._props.get(expr)
        if bucket is None:
            return None
        prop = bucket.drop(prop_cls)
        if prop is not None and self._contract_relevant(prop):
            try:
                self._validate_contract(exprs=(expr,))
            except Exception:
                bucket.put(prop_cls, prop)
                raise
        return prop

    # ---- mutation: class-based -------------------------------------- #

    def declare_for_class(
        self, cls: Type[Expr], prop: Property
    ) -> None:
        """Attach ``prop`` to every instance of ``cls`` (subclasses inherit).

        Exact-expression declarations still take priority over class-based
        ones. An explicit :meth:`retract` on a particular expression does
        NOT remove the class-based fallback, it only clears an exact
        binding. The engine's opaque operand class is never a subject
        (:class:`~jacopy.errors.JacoPyValueError`).
        """
        from jacopy.core.opaque_operand import refuse_registry_subject  # noqa: WPS433

        refuse_registry_subject(cls=cls)
        _bump(self)
        if not (isinstance(cls, type) and issubclass(cls, Expr)):
            raise TypeError("declare_for_class: `cls` must be an Expr subclass")
        if not isinstance(prop, Property):
            raise TypeError("declare_for_class: `prop` must be a Property")
        self._removed_declaration_refusal(prop, cls=cls)
        self._numeral_order_conflict(prop, cls=cls)
        self._order_declaration_conflict(prop, cls=cls)
        self._unread_declaration_conflict(prop, cls=cls)
        bucket = self._by_class.opened(cls)
        kind = type(prop)
        if bucket.holds(kind):
            if bucket.of(kind) == prop:
                return  # the SAME declaration again: a no-op (J-013)
            raise ValueError(
                f"conflicting {kind.__name__} already declared for class "
                f"{cls.__name__}: {bucket.of(kind)!r} vs {prop!r}; retract_for_class first"
            )
        bucket.put(kind, prop)
        if self._contract_relevant(prop):
            # the EFFECTIVE answers after this declaration: a generic
            # instance of cls and of every registered subclass, and
            # every exact-declared instance (exact entries shadow)
            try:
                self._validate_contract(classes=(cls,))
                self._degree_system_conflict(prop, cls=cls)
            except Exception:
                bucket.drop(kind)
                raise

    def retract_for_class(
        self, cls: Type[Expr], prop_cls: Type[Property]
    ) -> Optional[Property]:
        _bump(self)
        bucket = self._by_class.of(cls)
        if bucket is None:
            return None
        prop = bucket.drop(prop_cls)
        if prop is not None and self._contract_relevant(prop):
            try:
                self._validate_contract(classes=(cls,))
            except Exception:
                bucket.put(prop_cls, prop)
                raise
        return prop

    # ---- mutation: predicate-based ---------------------------------- #

    def declare_for_predicate(
        self, predicate: Predicate, prop: Property
    ) -> None:
        """Attach ``prop`` to every expression satisfying ``predicate``.

        Predicates are matched in registration order; the first matching
        entry whose property type is being queried wins. Use sparingly,
        a badly-written predicate is the usual way to silently poison a
        registry.

        .. warning::

           A library property is read only on the subject shapes some
           judge reads (``Scalar``: an atom typed a function; the symmetry
           family: an atom head; ``Closed``: a form; ``Poisson``: a
           bivector — :func:`declaration_readers`). A predicate is judged
           where a node is read, so one that also matches a node of another
           shape (``Symmetric`` on every wedge, ``Scalar`` on every symbol
           whose name starts with ``a`` when ``a`` is a 1-form) makes every
           goal holding that node RESIDUAL, naming the declaration. Write the
           predicate as narrowly as the property: ``lambda e: isinstance(e,
           Symbol) and e.name.startswith("k")``. A predicate that raises on a
           node (``e.name`` on a node without a name) does not match it: the
           declaration is not used there, and the ``requires`` of a verdict
           that read the node say so.

        An ORDER declaration (``NonCommuting``, ``Graded`` of any degree, an
        order relation) is never made by a predicate:
        :class:`~jacopy.errors.ConflictingDeclarationError`, before anything
        changes (K-SAG lane E, E-FIX-3). Whether such a declaration is read
        depends on the node it answers (a leaf, a node with Expr edges, the
        degree its type gives it, :meth:`_order_declaration_conflict`), and
        a predicate cannot be judged when it is made: the nodes it matches
        include sub-groupings and forms an engine builds mid-proof. Declare
        it with :meth:`declare` or :meth:`declare_for_class`.
        """
        if not callable(predicate):
            raise TypeError(
                "declare_for_predicate: `predicate` must be callable"
            )
        if not isinstance(prop, Property):
            raise TypeError(
                "declare_for_predicate: `prop` must be a Property"
            )
        self._removed_declaration_refusal(prop, predicate=True)
        self._predicate_order_refusal(prop)
        _bump(self)
        if any(p is predicate and q == prop for p, q in self._by_predicate):
            return  # the SAME predicate declaring the same property again: a no-op (J-013)
        # no Scalar-contract check: of the contract's declarations only a
        # Scalar reaches this level, the least specific one, so every
        # Graded / NonCommuting answering for the same
        # expression (exact or class level) shadows it (E-FIX-3)
        self._by_predicate.append((predicate, prop))

    def has_predicate_declarations(self) -> bool:
        """Does this registry hold a declaration made by
        :meth:`declare_for_predicate`? Such a declaration answers by the
        caller's code, which may read a node's identity or outside state
        (the pass memo steps aside for it: :mod:`jacopy.proof.empty_memo`)."""
        return bool(self._by_predicate)

    @staticmethod
    def _predicate_order_refusal(prop: Property) -> None:
        """THE predicate-route guard (K-SAG lane E, E-FIX-3): an ORDER
        declaration (``NonCommuting``, ``Graded`` of any degree, an order
        relation: ``OrderRelation`` / ``Vanishes``) by a predicate:
        :class:`~jacopy.errors.ConflictingDeclarationError`."""
        from jacopy.core.properties import Graded, NonCommuting, OrderRelation, Vanishes  # noqa: WPS433

        if isinstance(prop, (NonCommuting, Graded, OrderRelation, Vanishes)):
            from jacopy.errors import ConflictingDeclarationError  # noqa: WPS433

            raise ConflictingDeclarationError(
                f"{prop!r} declared by a predicate: an order declaration is made with declare(expr, ...) on "
                "a leaf object or declare_for_class(cls, ...) on a leaf class, never by a predicate (the "
                "nodes a predicate matches cannot be judged when it is declared)"
            )

    # ---- query ----------------------------------------------------- #

    def _filter(self, prop: Optional[Property]) -> Optional[Property]:
        """Apply strict-mode and axiom-whitelist visibility filters."""
        if prop is None:
            return None
        if self._strict and prop.provenance is Provenance.DERIVED:
            return None
        if (
            self._axiom_whitelist is not None
            and not self._axiom_whitelist.holds(type(prop))
        ):
            return None
        return prop

    def get(
        self, expr: Expr, prop_cls: Type[P]
    ) -> Optional[P]:
        """Return the property of type ``prop_cls`` on ``expr``, or ``None``.

        Lookup cascades: exact → class (MRO) → predicate, each level
        matching the property type exactly. The MOST SPECIFIC declaration
        answers, if it is VISIBLE (strict mode, :meth:`axioms` whitelist);
        a hidden one answers ``None`` — it never falls back to a less
        specific visible one (K-SAG F25-4 T5, revising K1-11): the more
        specific declaration OVERRIDES the general rule for ``expr``, so the
        general fact is false there (an exact ``Graded(2)`` hidden in strict
        mode must not make ``x`` the ``Graded(1)`` of its class); a reader
        sees the symbol as declared but hidden (:meth:`hides`) — except
        that a class/predicate-level :class:`~jacopy.core.properties.Scalar`
        shadowed by a strictly more specific ``Graded`` / ``NonCommuting``
        declaration answers ``None`` (the Scalar
        contract's specificity rule).
        """
        visible = None
        hidden = []
        for prop, level in self._cascade(expr, prop_cls, note=True):
            if (
                level != _EXACT
                and isinstance(prop, _contract_types()[0])
                and self._scalar_shadowed(expr, None, level)
            ):
                # Scalar contract: a generic-level Scalar is shadowed
                # by a strictly more specific Graded / NonCommuting
                # declaration — the expression is a graded
                # element (a function for Graded(0)), not a constant;
                # the shadow is decided on RAW data and stops the cascade
                break
            seen = self._filter(prop)
            if seen is None:
                hidden.append(prop)
                continue
            # a less specific visible declaration answers only when it states the
            # SAME fact as every hidden, more specific one (same property, same
            # parameters): then it holds for expr too; otherwise the hidden one
            # overrides it and nothing answers
            visible = seen if all(same_fact(h, seen) for h in hidden) else None
            break
        stack = getattr(_READS, "stack", None)
        if stack:
            stack[-1].append((expr, prop_cls, visible))
        return visible  # type: ignore[return-value]

    def hides(self, expr: Expr, prop_classes) -> bool:
        """Does ``expr`` carry a declaration of one of ``prop_classes`` (a
        property type or an iterable of them; at any level) whose most
        specific instance the visibility filters hide (strict mode,
        :meth:`axioms`)? For a reader of those types the expression is
        DECLARED BUT HIDDEN: it falls back neither to a less specific
        declaration nor to a default (functions commute, a symbol is a
        scalar …) — it does nothing with it (K-SAG F25-4 T5).

        The question is asked PER TYPE (K-SAG F25G4 K4 M-1, KS-7): a reader
        names the property types it reads (:func:`type_properties`,
        :func:`order_properties`), and a hidden declaration of another
        type (``Closed`` under ``axioms([Graded])``) hides nothing from it.
        There is no "any type" form of the question: ``prop_classes`` is
        required and must name at least one :class:`Property` subclass."""
        if isinstance(prop_classes, type):
            prop_classes = (prop_classes,)
        wanted = tuple(prop_classes)
        if not wanted or not all(isinstance(c, type) and issubclass(c, Property) for c in wanted):
            raise TypeError("hides(expr, prop_classes) needs one or more Property types")
        if not self._strict and self._axiom_whitelist is None:
            return False
        with self.untracked():
            for prop_cls in wanted:
                first = next(iter(self._cascade(expr, prop_cls)), None)
                if first is not None and self._filter(first[0]) is None and self.get(expr, prop_cls) is None:
                    return True
        return False

    def has(self, expr: Expr, prop_cls: Type[Property]) -> bool:
        return self.get(expr, prop_cls) is not None

    def peek(self, expr: Expr, prop_cls: Type[P]) -> Optional[P]:
        """:meth:`get`'s answer WITHOUT recording a read: a pre-filter
        for a caller whose result depends only on a POSITIVE answer,
        which it then re-queries with :meth:`get` so the answer becomes
        the step's hypothesis (negative answers do not pile up)."""
        with self.untracked():
            return self.get(expr, prop_cls)

    @contextmanager
    def untracked(self):
        """Suspend read recording on this thread for the block (the
        model oracle restates registry data without minting
        hypotheses; :meth:`peek`)."""
        stack = getattr(_READS, "stack", None)
        _READS.stack = None
        try:
            yield self
        finally:
            _READS.stack = stack

    def all_for(self, expr: Expr) -> Iterator[Property]:
        """Yield every property visible for ``expr`` (after filters).

        Collects candidate property types across all three sources and
        resolves each via :meth:`get` so priority and filters apply
        uniformly.
        """
        candidate_types = _ClassTable()  # by identity (MERGE-F26-OC)
        for klass in (self._props.get(expr) or _ClassTable()).keys():
            candidate_types.put(klass, True)
        for klass in type(expr).__mro__:
            for kind in (self._by_class.of(klass) or _ClassTable()).keys():
                candidate_types.put(kind, True)
        for pred, p in self._by_predicate:
            if _predicate_matches(pred, p, expr):
                candidate_types.put(type(p), True)
        for prop_cls in candidate_types.keys():
            prop = self.get(expr, prop_cls)
            if prop is not None:
                yield prop

    # ---- scope / axiom context managers ----------------------------- #

    def _snapshot(self):
        return (
            [(k, v.copy()) for k, v in self._props.items()],
            [(k, v.copy()) for k, v in self._by_class.items()],
            list(self._by_predicate),
            self._strict,
            self._axiom_whitelist,
        )

    def _restore(self, snap) -> None:
        _bump(self)
        props, by_class, preds, strict, whitelist = snap
        self._props = _ExprTable(props)
        self._by_class = _ClassTable(by_class, factory=_bucket)
        self._by_predicate = preds
        self._strict = strict
        self._axiom_whitelist = whitelist

    @contextmanager
    def scope(self):
        """Roll back every registry mutation made inside the block.

        Designed for hypothetical edits: declare a property, run a proof,
        and have the declaration vanish afterwards even if the proof
        raised. Safe to nest.
        """
        snap = self._snapshot()
        try:
            yield self
        finally:
            self._restore(snap)

    @contextmanager
    def axioms(self, allowed: Iterable[Type[Property]]):
        """Narrow the visible property types to ``allowed`` during the block.

        Within the block, :meth:`get` returns ``None`` for any property
        whose type is not in ``allowed``, as if it had not been
        declared. Complements :attr:`strict_axioms_only`, which filters
        by provenance rather than type.

        Nests correctly: an inner ``axioms()`` overrides the outer
        whitelist for its scope and restores on exit.
        """
        allowed_set = _ClassTable()  # by identity (MERGE-F26-OC)
        for c in allowed:
            if not (isinstance(c, type) and issubclass(c, Property)):
                raise TypeError(
                    "axioms: every entry must be a Property subclass"
                )
            allowed_set.put(c, True)
        prev = self._axiom_whitelist
        _bump(self)
        self._axiom_whitelist = allowed_set
        try:
            yield self
        finally:
            _bump(self)
            self._axiom_whitelist = prev

    # ---- dunder ---------------------------------------------------- #

    def __len__(self) -> int:
        return (
            sum(len(b) for b in self._props.values())
            + sum(len(b) for b in self._by_class.values())
            + len(self._by_predicate)
        )

    def claimed_names(self, *, besides: Optional[Tuple[Expr, Property]] = None) -> "frozenset[str]":
        """Every name an EXACT declaration is about: the names reachable
        from the expressions declared on (:func:`jacopy.core.fresh.names_in`),
        read from the raw records — independent of strict mode and of an
        :meth:`axioms` whitelist, which decide what a proof may USE, not
        whose a name is. Class and predicate declarations claim no name
        (they answer for every expression of a class or a test, so no name
        could avoid them). The ownership question of
        :func:`jacopy.core.fresh.fresh_unclaimed_name` (J-013 / K3-1);
        not recorded as a read.

        ``besides=(expr, prop)`` leaves out that ONE exact declaration
        (``prop`` on ``expr`` itself, compared by :func:`same_fact`): the
        question "does anything ELSE claim a name?" — a generic probe's own
        ``Graded(0)`` (:func:`jacopy.proof.kernel.extensionality.function_probe_conditions`;
        K-SAG F25-4, merge of lanes O and P4). Read-only."""
        from jacopy.core.fresh import names_in

        from jacopy.core.trust import same_value  # noqa: WPS433 - THE expression identity (no caller __eq__)

        def left_out(e, props) -> bool:
            return besides is not None and same_value(e, besides[0]) and all(
                same_fact(p, besides[1]) for p in props.values())

        keys = tuple(e for e, props in self._props.items() if props and not left_out(e, props))
        return names_in(*keys) if keys else frozenset()

    def predicate_failures(self, expr: Expr) -> tuple:
        """``(property type name, exception text)`` of each CALLER predicate
        (:meth:`declare_for_predicate`) that raises on ``expr`` — read there
        as not matching (:func:`_predicate_matches`), so its declaration is
        not used for ``expr``. A report for a verdict's reason (K-SAG F26-T T0
        gate r3, K1 K-4): not recorded, never a licence."""
        out = []
        for pred, p in self._by_predicate:
            if str(getattr(pred, "__module__", "") or "").startswith("jacopy."):
                continue  # a library predicate's failure is a bug: it propagates where it is read
            try:
                pred(expr)
            except Exception as exc:  # noqa: BLE001 - the caller's predicate failing on this node is the report
                from jacopy.core.interrupt import caller_interrupt  # noqa: WPS433 - the caller's interrupt passes

                if caller_interrupt(exc):
                    raise
                text =str(exc).splitlines()[0][:120] if str(exc) else ""
                item = (type(p).__name__, f"{type(exc).__name__}: {text}" if text else type(exc).__name__)
                if item not in out:
                    out.append(item)
        return tuple(out)

    def __contains__(self, expr: object) -> bool:
        """Does ``expr`` have any VISIBLE property (the answer of
        :meth:`all_for`, with the same filters and shadowing; not
        recorded as a read)? A visibility question: whose a NAME is
        is :meth:`claimed_names`."""
        if not isinstance(expr, Expr):
            return False
        with self.untracked():
            return any(True for _ in self.all_for(expr))


# --------------------------------------------------------------------- #
# Module-level default                                                  #
# --------------------------------------------------------------------- #

_default_registry: PropertyRegistry = PropertyRegistry()


def default_registry() -> PropertyRegistry:
    """Return the process-wide default registry.

    Convenient for quick interactive use. For serious work, construct
    an explicit :class:`PropertyRegistry` so contexts don't bleed
    across computations.
    """
    return _default_registry


def reset_default_registry() -> None:
    """Replace the default registry with a fresh, empty one."""
    global _default_registry
    _default_registry = PropertyRegistry()
