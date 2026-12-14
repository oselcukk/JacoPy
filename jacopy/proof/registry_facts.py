"""
Registry declarations as proof requirements.

A proof step's validity can depend on what the property registry
ANSWERS: ``x`` is :class:`~jacopy.core.properties.Scalar` (so it
commutes past an operator), ``p`` carries ``Graded(0)`` (so ``pq = qp``),
``q`` has NO grading declared (so it defaults to degree 0) … Such an
answer is a hypothesis of the proof exactly like a declared axiom; a
theorem proved under it must not be cited where the registry answers
differently.

Model.

* :class:`RegistryFact` — one answer ``(expr, property class, visible
  value)``; the value is the property's mathematical content (its
  class and payload fields; provenance / proof references are not
  content) or ``None`` for "not declared".
* Producers that run registry-aware computations record the answers
  their computation consulted on the step they emit
  (:attr:`ProofStep.registry_facts`): the expansion engine for the
  rule that fired (its ``matches`` and ``rewrite``), the
  normalization passes and :func:`~jacopy.proof.result.prove`'s
  simplify steps. The recording is :func:`jacopy.core.registry.track_reads`.
* :func:`~jacopy.proof.result._classify` turns them into requirement
  records of kind ``"registry"`` — a record per declared property, one
  aggregated record for the "not declared" answers.
* A citation is valid only in a registry context that answers every
  recorded query the same way (:func:`unmet`). The citing context is
  the registry the citing driver runs under (:func:`registry_context`,
  entered by ``prove`` / ``normalize`` / the strategies); when it is
  unknown, a registry-dependent theorem is NOT citable (default
  reject). ``None`` as the context registry means "nothing declared".

Soundness argument: a recorded step depends on the registry only
through the answers its producer consulted; a context that gives the
same answers reproduces the same step.
"""

from __future__ import annotations
from jacopy.core.trust import record_kind as _t_record_kind
from jacopy.core.trust import key_of as _t_key_of

import contextvars
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterable, Optional, Tuple

from jacopy.core.expr import Expr

_UNSET = object()
_CONTEXT = contextvars.ContextVar("jacopy_proof_registry_context", default=_UNSET)

#: Assumption key tags for the two record shapes.
DECLARED_TAG = "registry"
UNDECLARED_TAG = "registry-undeclared"
#: key tag of a ``caller`` record carrying a caller declaration
#: (:class:`jacopy.core.trust.UserDeclaration`)
USER_TAG = "user-declaration"
#: key tag of an ``index`` record: ``("index", IndexRequirement)``
INDEX_TAG = "index"


def _is_user(f) -> bool:
    from jacopy.core.trust import UserDeclaration

    return type(f) is UserDeclaration


def _is_index_requirement(f) -> bool:
    from jacopy.core.index import IndexRequirement

    return type(f) is IndexRequirement


def is_structure_declaration(f) -> bool:
    """Is ``f`` a structure declaration a decision used
    (:class:`jacopy.core.trust.StructureDeclaration`)? Its record is the
    structure's own ``declared`` requirement, made by
    :func:`~jacopy.proof.result._classify`, never a registry record."""
    from jacopy.core.trust import StructureDeclaration

    return type(f) is StructureDeclaration


def _hashable(x):
    try:
        hash(x)
        return x
    except TypeError:
        return repr(x)


def property_content(prop) -> Optional[tuple]:
    """The mathematical content of a visible property, ``None`` for
    "not declared": its class and payload fields (``provenance`` /
    ``proof`` are bookkeeping, not content)."""
    if prop is None:
        return None
    from jacopy.central.objects.kind import declaration_payload  # noqa: WPS433 - THE degree judge reads a Graded's

    payload = tuple((name, _hashable(value)) for name, value in declaration_payload(prop))
    return (type(prop), payload)


def same_content(a: Optional[tuple], b: Optional[tuple]) -> bool:
    """Do two :func:`property_content` answers state the same content? The
    property CLASS is compared by identity (no class's or metaclass's
    ``__eq__`` is asked; K-SAG F26 C, merge MERGE-F26-OC), the payload by
    value."""
    if a is None or b is None:
        return a is None and b is None
    return a[0] is b[0] and a[1] == b[1]


@dataclass(frozen=True, eq=False)
class RegistryFact:
    """One registry answer a proof step relied on.

    Equality and hash read the subject by THE expression identity
    (:func:`jacopy.core.trust.identity_key` / ``same_value``: a caller's
    ``__eq__`` / ``__hash__`` never merges two facts) and the property class
    by identity (K-SAG F26 C, KC r2 S-2 and K1 r3 K-1; merge
    MERGE-F26-OC)."""

    expr: Expr
    prop_cls: type
    value: Optional[tuple]
    #: a RAW-declaration fact (:meth:`PropertyRegistry.lookup`): the
    #: Scalar contract's clash check reads the raw declarations, so its
    #: hypotheses are checked against the raw declarations of the
    #: citing registry, not its filtered view
    raw: bool = False

    def __eq__(self, other) -> bool:
        if type(other) is not RegistryFact:
            return NotImplemented
        from jacopy.core.trust import same_value  # noqa: WPS433

        return (self.prop_cls is other.prop_cls and self.raw == other.raw
                and same_content(self.value, other.value) and same_value(self.expr, other.expr))

    def __hash__(self) -> int:
        from jacopy.core.trust import identity_key  # noqa: WPS433

        content = None if self.value is None else (id(self.value[0]), self.value[1])
        return hash((identity_key(self.expr), id(self.prop_cls), content, self.raw))

    @property
    def declared(self) -> bool:
        return self.value is not None

    def describe(self) -> str:
        what = self.prop_cls.__name__
        tag = " (raw declaration)" if self.raw else ""
        if self.value is None:
            return f"{self.expr._repr_inner()} has no {what} declared{tag}"
        from jacopy.core.properties import OrderRelation  # noqa: WPS433

        if self.prop_cls is OrderRelation:
            # an order relation of two operators is the caller's axiom, stated as the caller wrote it (K-SAG F26-T)
            return f"caller axiom: {dict(self.value[1]).get('statement', '?')}{tag}"
        payload = ", ".join(f"{k}={v}" for k, v in self.value[1])
        return f"{what}({payload}) on {self.expr._repr_inner()}{tag}"

    def __str__(self) -> str:
        return self.describe()


def facts_from_log(log: Iterable[tuple]) -> Tuple[RegistryFact, ...]:
    """Deduplicated facts of a :func:`track_reads` log (first-seen order)."""
    out: dict = {}
    from jacopy.core.registry import RAW_READ
    from jacopy.core.trust import STRUCTURE_READ, USER_READ

    for entry in log:
        if len(entry) > 3 and entry[3] in (USER_READ, STRUCTURE_READ):
            # a caller's declaration the decision used (jacopy.core.trust.declared_attr),
            # or a structure's declaration (jacopy.core.trust.rely_on)
            out.setdefault(entry[2], None)
            continue
        expr, prop_cls, visible = entry[:3]
        raw = len(entry) > 3 and entry[3] == RAW_READ
        f = RegistryFact(expr, prop_cls, property_content(visible), raw=raw)
        out.setdefault(f, None)
    return tuple(out)


def answer(registry, fact: RegistryFact) -> Optional[tuple]:
    """What ``registry`` answers to ``fact``'s query (``None`` registry:
    nothing declared)."""
    if registry is None:
        return None
    from jacopy.central.objects.kind import declared_graded  # noqa: WPS433 - THE degree judge (F26-T T0.0)
    from jacopy.core.properties import Graded  # noqa: WPS433

    if fact.prop_cls is Graded:
        return property_content(declared_graded(fact.expr, registry, read="raw" if fact.raw else "get"))
    else:  # noqa: RET505 - the else branch states that the judge took the Graded reads
        if fact.raw:
            return property_content(registry.lookup(fact.expr, fact.prop_cls).prop)
        return property_content(registry.get(fact.expr, fact.prop_cls))


def unmet(facts: Iterable[RegistryFact], registry) -> Tuple[RegistryFact, ...]:
    """The facts ``registry`` answers differently."""
    return tuple(f for f in facts if not same_content(answer(registry, f), f.value))


# ------------------------------------------------------------------ #
# the citing context                                                 #
# ------------------------------------------------------------------ #


@contextmanager
def registry_context(registry):
    """Run the block with ``registry`` as the proof's registry context
    (the registry a citation's registry requirements are checked
    against). ``None`` is a valid context: nothing declared."""
    token = _CONTEXT.set((registry,))
    try:
        yield registry
    finally:
        _CONTEXT.reset(token)


def in_registry_context(method):
    """Decorator for a strategy's ``prove(self, lhs, rhs, *, registry=…)``:
    the body runs with its ``registry`` keyword as the proof context."""
    import functools

    @functools.wraps(method)
    def wrapper(*args, **kwargs):
        with registry_context(kwargs.get("registry")):
            return method(*args, **kwargs)

    return wrapper


def current_context():
    """``(registry,)`` when a context is set, else ``None`` (unknown)."""
    v = _CONTEXT.get()
    return None if v is _UNSET else v


# ------------------------------------------------------------------ #
# requirement records                                                #
# ------------------------------------------------------------------ #


def _reading(f) -> str:
    """What the library READS a declaration as, when it says more than its
    name: ``Graded(0)`` on a symbol makes it a function, and a function in
    operator position acts by multiplication (K-SAG F25-R, U open 4 — a
    degree-0 OPERATOR is a ``Derivation`` subclass). Another degree says no
    more than its name: the assumption a Koszul swap of a graded symbol rests
    on (the algebra is graded commutative) is the absence of ``NonCommuting``,
    which the swap records of each factor (K-SAG F26-T fix round 5, K1 r5
    K-6: the gloss "typed a form of degree k: graded commutative" missed a
    caller's symbol class, stood on a ``NonCommuting`` symbol and named a
    form of negative degree)."""
    from jacopy.core.properties import Graded
    from jacopy.core.symbolic_degree import Degree

    if f.prop_cls is not Graded:
        return ""
    degree = dict(f.value[1]).get("degree")
    if degree in (0, Degree.const(0)):
        return " (a function; acts by multiplication)"
    return ""


def requirement_records(facts: Iterable[RegistryFact]):
    """The ``"registry"`` :class:`~jacopy.proof.result.Assumption`
    records of a set of facts: one per declared property, one
    aggregate for the "not declared" answers."""
    from jacopy.proof.result import Assumption

    facts = tuple(dict.fromkeys(facts))
    # caller declarations (a caller class's protocol attribute, an
    # undeclared degree read from the caller's input): one ``caller``
    # record each, never a registry record
    out = [
        Assumption("caller", f.describe(), example=f.subject if hasattr(f.subject, "_repr_inner") else None,
                   key=(USER_TAG, f))
        for f in facts if _is_user(f)
    ]
    # an index requirement is no registry answer either: its record is made where the chain is replayed
    # (jacopy.proof.result.index_records), from the requirements the replay carries to the claim
    facts = tuple(f for f in facts if not _is_user(f) and not is_structure_declaration(f)
                  and not _is_index_requirement(f))
    out += [
        Assumption("registry", f"registry declaration: {f.describe()}{_reading(f)}", example=f.expr, key=(DECLARED_TAG, f))
        for f in facts if f.declared
    ]
    undeclared = tuple(f for f in facts if not f.declared)
    if undeclared:
        shown = "; ".join(f.describe() for f in undeclared[:3])
        more = f"; … ({len(undeclared)} in all)" if len(undeclared) > 3 else ""
        out.append(Assumption(
            "registry", f"registry: relies on undeclared properties ({shown}{more})",
            key=(UNDECLARED_TAG, undeclared),
        ))
    return tuple(out)


def facts_of(requires) -> Tuple[RegistryFact, ...]:
    """The facts carried by the ``"registry"`` records of ``requires``."""
    out: dict = {}
    for a in requires or ():
        if _t_record_kind(a) != "registry":
            continue
        key = _t_key_of(a)
        if not isinstance(key, tuple) or len(key) != 2:
            continue
        if key[0] == DECLARED_TAG:
            out.setdefault(key[1], None)
        elif key[0] == UNDECLARED_TAG:
            for f in key[1]:
                out.setdefault(f, None)
    return tuple(out)


def index_records(requirements):
    """The ``"index"`` :class:`~jacopy.proof.result.Assumption` records of
    label requirements (:class:`~jacopy.core.index.IndexRequirement`): "c is
    an index of the frame e". One record per HYPOTHESIS (a requirement over
    the unrestricted range restricts nothing: it says the step is a schema in
    the name and is no assumption of a result). They DISPLAY what a claim
    rests on where its variables are free; a citation is judged from the
    claim's one record (:meth:`jacopy.proof.theorems.TheoremDefinition.recorded_equality`)."""
    from jacopy.proof.result import Assumption

    return tuple(Assumption("index", r.describe(), key=(INDEX_TAG, r))
                 for r in dict.fromkeys(requirements) if r.hypothesis)


def index_requirements_of(requires) -> tuple:
    """The label requirements carried by the ``"index"`` records of ``requires``."""
    out: dict = {}
    for a in requires or ():
        if _t_record_kind(a) != "index":
            continue
        key = _t_key_of(a)
        if isinstance(key, tuple) and len(key) == 2 and key[0] == INDEX_TAG and _is_index_requirement(key[1]):
            out.setdefault(key[1], None)
    return tuple(out)


def stated_requirements(steps) -> tuple:
    """The label requirements a computation states that is NOT replayed
    against a goal (side steps; the chain of a record that does not
    replay): those of its top-level steps about a variable free in the step
    — each such step states its two sides as written — and those about a
    position of a frame (a constant: a hypothesis about the frame alone)."""
    from jacopy.core.binding import free_vars
    from jacopy.core.index import requirements_among

    out: dict = {}
    for s in steps:
        asked = requirements_among(getattr(s, "registry_facts", ()))
        free = free_vars(s.before) | free_vars(s.after) if asked else frozenset()
        for r in asked:
            if r.var in free or r.position is not None:
                out.setdefault(r, None)
    return tuple(out)


def schema_records(before: Expr, after: Expr, facts=()) -> tuple:
    """The records "this step is a SCHEMA in the index name v" of a step ``before = after`` whose producer does
    not read a label — a library normalization pass, an identity: one
    :class:`~jacopy.core.index.IndexRequirement` over the unrestricted range (no hypothesis: the step holds for
    every value of ``v``) for every index NAME free in its two sides. Such a producer meets a name only through
    node equality and the structural order — a choice between two spellings that are equal for every value —
    and through a registry answer about an expression that carries the name: a name in the subject of a
    DECLARED answer among ``facts`` (the answers the producer read) gets no record, the step rests on a
    declaration about that one name. A "nothing declared" answer is the generic case and excludes nothing. The
    firing gate records the same of a rule's firing after trying it on a fresh name; with the record a step
    may be used under a sum over ``v``, and a claim proved through it is a claim for every ``v``. THE derivation
    of a step's record from its expression is :func:`jacopy.core.index.step_record`: this producer's own
    equality is about no name but those of :func:`declared_subjects`."""
    from jacopy.core.binding import free_vars
    from jacopy.core.index import step_record

    return step_record(free_vars(before) | free_vars(after), (), declared_subjects(facts))


def declared_subjects(facts) -> frozenset:
    """The variables in the subjects of the DECLARED registry answers among ``facts``: what a producer that
    reads no label still learned about single names (a declaration about ``e_c`` is about the one name
    ``c``)."""
    from jacopy.core.binding import free_vars

    about: set = set()
    for f in facts:
        if type(f) is RegistryFact and f.declared:
            about |= free_vars(f.expr)
    return frozenset(about)


def pass_facts(before: Expr, after: Expr, facts=()) -> tuple:
    """The facts a LIBRARY pass step ``before → after`` carries: the registry answers the pass read (``facts``)
    and the record of the index names it is a schema in (:func:`schema_records`)."""
    facts = tuple(facts)
    return facts + schema_records(before, after, facts)


def user_facts_of(requires) -> tuple:
    """The caller declarations carried by the ``"caller"`` records of
    ``requires`` (:data:`USER_TAG` keys)."""
    out: dict = {}
    for a in requires or ():
        if _t_record_kind(a) != "caller":
            continue
        key = _t_key_of(a)
        if isinstance(key, tuple) and len(key) == 2 and key[0] == USER_TAG and _is_user(key[1]):
            out.setdefault(key[1], None)
    return tuple(out)


def step_facts(steps) -> Tuple[RegistryFact, ...]:
    """Every fact recorded on ``steps`` and their children."""
    out: dict = {}

    def walk(seq):
        for s in seq:
            for f in getattr(s, "registry_facts", ()) or ():
                out.setdefault(f, None)
            walk(s.children)

    walk(steps)
    return tuple(out)


__all__ = [
    "RegistryFact",
    "answer",
    "current_context",
    "declared_subjects",
    "facts_from_log",
    "facts_of",
    "index_records",
    "index_requirements_of",
    "is_structure_declaration",
    "pass_facts",
    "property_content",
    "registry_context",
    "requirement_records",
    "schema_records",
    "stated_requirements",
    "step_facts",
    "unmet",
    "user_facts_of",
]
