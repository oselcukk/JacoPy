"""
Index labels, summation ranges and THE membership judgments.

One module answers the three questions every rule about an indexed sum
asks, and answers them from typed data, never from the spelling of a
label:

* is this label in this range? — :func:`member`;
* is every label of this range in that one? — :func:`subset`;
* is this range empty? — :func:`empty`.

Labels. An :class:`IndexLabel` is a POSITION (an integer) or a NAME (a
symbol). :func:`index_label` is the one constructor from what a caller
writes: ``1``, ``"1"`` and ``Integer(1)`` are the position 1, ``-1`` is
the position −1, ``"a"`` and ``FrameIndex("a")`` are the name ``a``. A
string that looks like a number without being the canonical decimal of
an integer (``"01"``, ``"+1"``, ``" 1"``, ``"1.0"``, ``"²"``) is
refused: it would be a name that reads as a position. An indexed atom
stores a label as its canonical text (:attr:`IndexLabel.text`);
:func:`label_of_text` is the one reader of that text. A position is a
constant: the dummy of a sum is a name (:func:`dummy_label`).

Ranges. :func:`index_range` reads the range an
:class:`~jacopy.core.indexed_sum.IndexedSum` stores as one of four typed
values:

* :data:`UNIVERSE` (``None``, "no range given"): every label is in it;
  it is not empty and not known to be finite;
* a :class:`FrameRange` — a frame or coframe: its bundle, the rank
  ``bundle.dim`` (``None`` when not declared) and the declared
  ``index_base`` (default :data:`DEFAULT_INDEX_BASE`); its index set is
  the positions ``base … base+rank−1``;
* a :class:`LabelSet` — an explicit tuple or frozenset of labels
  (:func:`explicit_range` builds its stored form and refuses an element
  that is not a label and a repeated label);
* :data:`OPAQUE` — any other hashable object: nothing is decided.

Verdicts are three-valued: :data:`IN`, :data:`OUT`, :data:`UNKNOWN`; a
rule contracts only on :data:`IN`.

A label bound by a sum ENCLOSING the site a rule is asked about is in a
range when its binder's whole range is (:func:`subset`); the binders are
the site's :class:`Scope`, set by the engine's firing gate
(:func:`at_site`) — the innermost binder of a name is the one that
binds it. A name no enclosing sum binds is an index of a frame by the
free-index convention.
"""

from __future__ import annotations

import contextvars
import re
import unicodedata
from typing import Any, Optional, Tuple

from jacopy.errors import JacoPyTypeError, JacoPyValueError

#: the first position of a frame that does not declare its own ``index_base`` (the owner's decision, 2026-12-03)
DEFAULT_INDEX_BASE = 1

_CANONICAL_INTEGER = re.compile(r"0|-?[1-9][0-9]*", re.ASCII)


class IndexLabel:
    """An index label: a position (``position`` an ``int``, ``name``
    ``None``) or a name (``name`` a ``str``, ``position`` ``None``).
    Built by :func:`index_label` / :func:`label_of_text` only."""

    __slots__ = ("_value", "_is_position")

    def __init__(self, *, position: Optional[int] = None, name: Optional[str] = None) -> None:
        if (position is None) == (name is None):
            raise JacoPyTypeError("an IndexLabel is a position or a name")
        if position is not None and type(position) is not int:
            raise JacoPyTypeError("a position is an int")
        if name is not None and (type(name) is not str or not name):
            raise JacoPyTypeError("a name is a non-empty str")
        self._is_position = position is not None
        self._value = position if self._is_position else name

    @property
    def position(self) -> Optional[int]:
        return self._value if self._is_position else None

    @property
    def name(self) -> Optional[str]:
        return None if self._is_position else self._value

    @property
    def is_position(self) -> bool:
        return self._is_position

    @property
    def text(self) -> str:
        """The canonical text an indexed atom stores (read back by :func:`label_of_text`)."""
        return str(self._value)

    @property
    def value(self):
        """The canonical Python value an explicit range stores: the ``int`` of a position, the ``str`` of a name."""
        return self._value

    def __eq__(self, other: object) -> bool:
        return (type(other) is IndexLabel and self._is_position == other._is_position
                and self._value == other._value)

    def __hash__(self) -> int:
        return hash((self._is_position, self._value))

    def __reduce__(self):
        return (_restore_label, (self.position, self.name))

    def __repr__(self) -> str:
        return f"IndexLabel({self.text})"


def _restore_label(position, name) -> IndexLabel:
    return IndexLabel(position=position, name=name)


#: a number as it may be spelled: sign, decimal digits of any script, a decimal point, an exponent
_NUMBER = re.compile(r"[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?")


def _number_like(text: str) -> bool:
    """Is ``text`` a spelling of a number once compatibility characters are folded and the space around it is
    dropped (``"01"``, ``"+1"``, ``" 1"``, ``"1.0"``, a full-width or superscript digit, a digit of another
    script)? A label
    that only starts with a digit (``"1_2"``, ``"1a"``) is a name."""
    folded = unicodedata.normalize("NFKC", text).strip()
    return not folded or _NUMBER.fullmatch(folded) is not None


def label_of_text(text: str) -> IndexLabel:
    """THE reader of a label's text: the canonical decimal of an integer is that position, a spelling that looks
    like a number without being one is refused, anything else is a name."""
    if type(text) is not str:
        raise JacoPyTypeError(f"an index label's text is a str, got {type(text).__name__}")
    if not text:
        raise JacoPyValueError("an index label is not empty")
    if _CANONICAL_INTEGER.fullmatch(text):
        return IndexLabel(position=int(text))
    if _number_like(text):
        raise JacoPyValueError(
            f"index label {text!r} is the spelling of a number but not the canonical decimal of an integer: write "
            "the integer (1, \"1\", -1) for a position, or a name that is not a number"
        )
    return IndexLabel(name=text)


def index_label(value) -> IndexLabel:
    """THE label a caller's ``value`` names: an ``int`` or a library ``Integer`` is that position, a ``str`` is
    read by :func:`label_of_text`, an index atom (a ``FrameIndex``) is its own label; anything else (a ``bool``,
    a ``float``, a tuple, ``None``) is not a label."""
    if type(value) is IndexLabel:
        return value
    if type(value) is int:
        return IndexLabel(position=value)
    if type(value) is str:
        return label_of_text(value)
    from jacopy.core.expr import Integer  # noqa: WPS433 - the numeral node

    if type(value) is Integer:
        return IndexLabel(position=value.value)
    from jacopy.core.binding import binds_index_label  # noqa: WPS433

    if binds_index_label(value):
        return label_of_text(value.name)
    raise JacoPyTypeError(
        f"an index label is an int, a str or an index atom (FrameIndex), got {type(value).__name__}"
    )


def dummy_label(dummy) -> Optional[IndexLabel]:
    """The label an index-binding ``dummy`` binds (``None`` for an atom that binds no index label). A sum binds a
    VARIABLE: a position is refused (``Σ_{2∈…}`` would bind a constant)."""
    from jacopy.core.binding import binds_index_label  # noqa: WPS433

    if not binds_index_label(dummy):
        return None
    label = label_of_text(dummy.name)
    if label.is_position:
        raise JacoPyValueError(
            f"the dummy of a sum is a name, not the position {label.text}: an integer label is a constant, a sum "
            "binds a variable"
        )
    return label


# --------------------------------------------------------------------- #
# Ranges                                                                #
# --------------------------------------------------------------------- #


class FrameRange:
    """The range "the indices of a frame": the base class of
    :class:`~jacopy.central.objects.frame.Frame` and
    :class:`~jacopy.central.objects.frame.Coframe`. A subclass states its
    ``bundle`` (rank ``bundle.dim``, ``None`` when not declared) and its
    declared ``index_base``; the index set is ``base … base+rank−1``."""

    __slots__ = ()

    @property
    def rank(self) -> Optional[int]:
        return self.bundle.dim

    def describe_indices(self) -> str:
        """``positions 1 … 3 (index_base=1, rank 3)`` — what a refusal says of the frame."""
        base, rank = self.index_base, self.rank
        if rank is None:
            return f"positions from {base} on (index_base={base}, rank not declared)"
        return f"positions {base} … {base + rank - 1} (index_base={base}, rank {rank})"


class LabelSet:
    """The typed view of an EXPLICIT range: the labels it lists (in the order written for a tuple)."""

    __slots__ = ("labels", "_members")

    def __init__(self, labels: Tuple[IndexLabel, ...]) -> None:
        self.labels = tuple(labels)
        self._members = frozenset(self.labels)

    def __contains__(self, label: IndexLabel) -> bool:
        return label in self._members

    def __len__(self) -> int:
        return len(self.labels)

    @property
    def all_positions(self) -> bool:
        return all(x.is_position for x in self.labels)


class _Universe:
    __slots__ = ()

    def __repr__(self) -> str:
        return "UNIVERSE"


class _Opaque:
    __slots__ = ()

    def __repr__(self) -> str:
        return "OPAQUE"


#: the unrestricted range (an ``IndexedSum`` built with ``None``): every label is in it
UNIVERSE = _Universe()
#: a range the library knows nothing about: no judgment decides
OPAQUE = _Opaque()

#: the builtin containers an explicit range may be written as
_EXPLICIT = (tuple, frozenset)


def explicit_range(range_):
    """The STORED form of a range a caller wrote: a Python ``range`` of positions is the tuple of them; a tuple
    or frozenset is the tuple / frozenset of its labels' canonical values (:attr:`IndexLabel.value`), refused
    when an element is not a label (:func:`index_label`) or a label is repeated — a range is a SET of labels,
    and ``1``, ``"1"`` and ``Integer(1)`` are one label; any other range is returned as it is."""
    if type(range_) is range:
        range_ = tuple(range_)
    if type(range_) not in _EXPLICIT:
        return range_
    labels = [index_label(x) for x in range_]
    if len(set(labels)) != len(labels):
        raise JacoPyValueError(f"IndexedSum: the range {range_!r} repeats a label; a range is a set of labels")
    return type(range_)(x.value for x in labels)


def index_range(range_):
    """THE typed reading of a stored range (module docstring): :data:`UNIVERSE`, a :class:`FrameRange`, a
    :class:`LabelSet` or :data:`OPAQUE`."""
    if range_ is None:
        return UNIVERSE
    if isinstance(range_, FrameRange):
        return range_
    if type(range_) is tuple:
        return LabelSet(tuple(index_label(x) for x in range_))
    if type(range_) is frozenset:
        return LabelSet(tuple(sorted((index_label(x) for x in range_), key=_label_order)))
    return OPAQUE


def _label_order(label: IndexLabel):
    return (0, label.position, "") if label.is_position else (1, 0, label.name)


def explicit_range_text(range_) -> Optional[str]:
    """The display of an EXPLICIT range — ``(1,2)`` for a tuple, ``{1,2}`` for a frozenset — or ``None`` for any
    other range: the verdict of a finite sum depends on its range, so the range is shown (the empty one too)."""
    listed = index_range(range_)
    if type(listed) is not LabelSet:
        return None
    inner = ",".join(x.text for x in listed.labels)
    return "{" + inner + "}" if type(range_) is frozenset else "(" + inner + ")"


# --------------------------------------------------------------------- #
# The site scope                                                        #
# --------------------------------------------------------------------- #


class Scope:
    """The binders enclosing a site: ``(variable, range)`` pairs, outermost first. The innermost binder of a
    variable is the one that binds it at the site (:meth:`binder_of`): shadowing is decided here and nowhere
    else."""

    __slots__ = ("_bindings",)

    def __init__(self, bindings: Tuple = ()) -> None:
        self._bindings = tuple(bindings)

    def __bool__(self) -> bool:
        return bool(self._bindings)

    def binder_of(self, var) -> Optional[Tuple[int, Any]]:
        """``(depth, range)`` of the innermost binder of ``var``, or ``None`` when no enclosing binder binds it."""
        for i in range(len(self._bindings) - 1, -1, -1):
            if self._bindings[i][0] == var:
                return i, self._bindings[i][2]
        return None

    def below(self, depth: int) -> "Scope":
        """The scope OUTSIDE the binder at ``depth`` (what that binder's own range is read in)."""
        return Scope(self._bindings[:depth])

    def innermost(self) -> dict:
        """``{variable: (depth, dummy atom, range)}`` of the binders that bind at the site (a shadowed outer
        binder of the same variable is not listed)."""
        out: dict = {}
        for i, (var, dummy, range_) in enumerate(self._bindings):
            out[var] = (i, dummy, range_)
        return out

    def dummies(self) -> Tuple:
        """The dummy atoms of every enclosing binder, outermost first."""
        return tuple(b[1] for b in self._bindings)

    def renamed(self, renames: dict) -> "Scope":
        """The scope with the innermost binder of each variable in ``renames`` (``{variable: new dummy}``)
        binding the new dummy instead: the renamed variable keeps its binder's range."""
        from jacopy.core.binding import binder_var  # noqa: WPS433

        inner = self.innermost()
        out = list(self._bindings)
        for var, new_dummy in renames.items():
            hit = inner.get(var)
            if hit is not None:
                out[hit[0]] = (binder_var(new_dummy), new_dummy, hit[2])
        return Scope(tuple(out))

    def __repr__(self) -> str:
        return "Scope(" + ", ".join(f"{b[1]!r}∈{b[2]!r}" for b in self._bindings) + ")"


#: the scope of a site no binder encloses
EMPTY_SCOPE = Scope(())


def scope_under(binders) -> Scope:
    """The scope of a site under the binder NODES ``binders`` (outermost first;
    :func:`jacopy.core.traverse.iter_sites` with ``binders=True``) of an expression examined at the current
    site: the current site's scope (:func:`site_scope`; empty outside a firing), then ``binders``. A
    computation a rule runs inside its own firing — a nested normalization of an expression built from its
    site, the replay of a sub-proof — keeps the binders of the site it runs at: a label they bind is bound
    there too, never a free name taken for an index of a frame."""
    outer = site_scope()
    if not binders:
        return outer
    from jacopy.core.binding import binder_var  # noqa: WPS433

    return Scope(outer._bindings + tuple((binder_var(b.dummy), b.dummy, getattr(b, "range_", None))
                                         for b in binders))

#: the scope of the site the rules are being asked about (set by the engine's firing gate; the root elsewhere)
_SITE = contextvars.ContextVar("jacopy_site_scope", default=EMPTY_SCOPE)


def enter_site(scope: Scope):
    """Make ``scope`` the scope of the site the rules are asked about; returns the token for :func:`leave_site`."""
    return _SITE.set(scope)


def leave_site(token) -> None:
    _SITE.reset(token)


def site_scope() -> Scope:
    """The scope of the site the rules are being asked about."""
    return _SITE.get()


# --------------------------------------------------------------------- #
# The three judgments                                                   #
# --------------------------------------------------------------------- #

IN, OUT, UNKNOWN = "in", "out", "unknown"


def empty(range_) -> bool:
    """Is the range known to hold no label? Only an explicit range that lists none: the sum over it is the empty
    sum, ``0``, whatever is summed. The unrestricted range, a frame and an opaque range are not empty."""
    listed = index_range(range_)
    return type(listed) is LabelSet and not len(listed)


def _position_in_frame(k: int, frame: FrameRange) -> str:
    """Is the position ``k`` one of ``base … base+rank−1``? With a rank that is not declared nothing is DECIDED
    from the base on (below it the position is in no frame): the membership judgment then answers under a
    requirement (:func:`_member`)."""
    base, rank = frame.index_base, frame.rank
    if k < base:
        return OUT
    if rank is None:
        return UNKNOWN
    return IN if k < base + rank else OUT


def member(label: IndexLabel, range_, scope: Optional[Scope] = None) -> str:
    """THE membership judgment: is ``label`` in ``range_`` at a site of ``scope`` (default: the current site's,
    :func:`site_scope`)? :data:`IN`, :data:`OUT` or :data:`UNKNOWN`.

    * every label is in the unrestricted range;
    * a POSITION is in a frame of declared rank exactly when it is one of ``base … base+rank−1``; below the
      base it is in no frame; from the base on, in a frame of UNDECLARED rank, it is an index when the rank
      reaches it — a REQUIREMENT of whatever rests on the answer, recorded and carried like the convention
      for a free name below ("k is an index of the frame": the rank is at least ``k − base + 1``); it is in
      an explicit range that lists it, out of one that lists positions only, unknown otherwise (a listed
      name may denote it);
    * a NAME bound by a sum enclosing the site is in the range when its binder's whole range is
      (:func:`subset`), unknown otherwise;
    * a NAME no enclosing sum binds is an index of a frame — the free-index convention, a REQUIREMENT of
      whatever rests on the answer (:func:`holds` records it, :func:`usable` carries it); it is in an explicit
      range that lists it, unknown otherwise."""
    return _member(label, range_, site_scope() if scope is None else scope)[0]


def _member(label: IndexLabel, range_, scope: Scope, assume: bool = True) -> Tuple[str, Tuple]:
    """``(verdict, the requirements an "in" rests on)`` — :func:`member`. ``assume`` false: no
    requirement is taken (a free name, and a position of a frame of undeclared rank, is an index only where
    that is shown)."""
    from jacopy.core.binding import BoundVar  # noqa: WPS433

    target = index_range(range_)
    if target is UNIVERSE:
        return IN, ()
    if target is OPAQUE:
        return UNKNOWN, ()
    if label.is_position:
        if isinstance(target, FrameRange):
            verdict = _position_in_frame(label.position, target)
            if verdict != UNKNOWN or not assume:
                return verdict, ()
            # from the base on, rank not declared: an index exactly when the rank reaches it
            return IN, (IndexRequirement(BoundVar("index", label.text), range_, convention=True),)
        if label in target:
            return IN, ()
        return (OUT if target.all_positions else UNKNOWN), ()
    var = BoundVar("index", label.name)
    bound = scope.binder_of(var)
    if bound is not None:
        depth, binder_range = bound
        verdict, rests_on = _subset(binder_range, range_, scope.below(depth))
        return (IN, rests_on) if verdict == IN else (UNKNOWN, ())
    if isinstance(target, FrameRange):
        return (IN, (IndexRequirement(var, range_, convention=True),)) if assume else (UNKNOWN, ())
    return (IN if label in target else UNKNOWN), ()


def _same_index_set(a: FrameRange, b: FrameRange) -> bool:
    from jacopy.core.trust import same_bundle  # noqa: WPS433 - THE bundle identity

    return a.index_base == b.index_base and same_bundle(a.bundle, b.bundle)


def subset(inner, outer, scope: Optional[Scope] = None) -> str:
    """Is every label of the range ``inner`` in the range ``outer``? :data:`IN` or :data:`UNKNOWN` (never
    decided :data:`OUT`: no rule needs it). Everything is inside the unrestricted range; an equal range is
    inside itself; a frame or coframe is inside a frame or coframe of the same bundle with the same index base
    (one index set), and inside an explicit range that lists every one of its positions; an explicit range is
    inside ``outer`` when each of its labels is (:func:`member`). A frame of another bundle decides nothing:
    a δ between the indices of two bundles' frames is a component of a bundle map."""
    return _subset(inner, outer, site_scope() if scope is None else scope)[0]


def _subset(inner, outer, scope: Scope) -> Tuple[str, Tuple]:
    """``(verdict, the requirements an "in" rests on)`` — :func:`subset`."""
    target, source = index_range(outer), index_range(inner)
    if target is UNIVERSE:
        return IN, ()
    if source is UNIVERSE:
        return UNKNOWN, ()
    if type(inner) is type(outer) and inner == outer:
        return IN, ()  # one stored range: one set of labels
    if source is OPAQUE or target is OPAQUE:
        return UNKNOWN, ()
    if isinstance(source, FrameRange):
        if isinstance(target, FrameRange):
            return (IN if _same_index_set(source, target) else UNKNOWN), ()
        rank, base = source.rank, source.index_base
        if rank is not None and all(IndexLabel(position=k) in target for k in range(base, base + rank)):
            return IN, ()
        return UNKNOWN, ()
    rests_on: list = []
    for x in source.labels:
        verdict, more = _member(x, outer, scope)
        if verdict != IN:
            return UNKNOWN, ()
        rests_on.extend(more)
    return IN, tuple(rests_on)


# --------------------------------------------------------------------- #
# Requirements and THE scope check                                      #
# --------------------------------------------------------------------- #

class IndexRequirement:
    """"The variable ``var`` takes its values in ``range_``": the hypothesis an equality was established under.

    Two sources. THE CONVENTION (``convention`` true): the membership judgment, when it answers "in" for a
    NAME no enclosing sum binds — the name is an index of the frame it is asked against (the free-index
    convention; :func:`holds`) — and for a POSITION, from the base on, of a frame whose rank is not declared:
    the position is an index of that frame, i.e. its rank is at least ``k − base + 1`` (``var`` then carries
    the position's text and is no variable: :attr:`position`). THE GATE (``convention`` false): the engine's firing gate, for every variable a
    binder of the site binds and the site mentions — the firing was made for the values that binder gives it
    — and, with the unrestricted range, for every other free name the firing is a schema in. Either way the
    firing was checked to be a schema in ``var`` (it fires alike on a fresh name), so the requirement reads
    "for every ``var`` in ``range_``".

    A requirement travels with the step (:attr:`jacopy.proof.step.ProofStep.registry_facts`: recorded on the
    read log, kept by every copy, reversal and pickle of the step) and is asked again wherever the step is
    used (:func:`usable`). Only a convention requirement may be ASSUMED of a free name — it is then a
    requirement of the result; a gate requirement is met by a binder ranging inside it (or shown: the
    unrestricted range, a listed label), so a step made under a binder never certifies a claim about a free
    label.
    """

    __slots__ = ("var", "range_", "convention", "_k")

    def __init__(self, var, range_, convention: bool = False) -> None:
        from jacopy.core.binding import BoundVar, range_key  # noqa: WPS433

        if type(var) is not BoundVar:
            raise JacoPyTypeError("an IndexRequirement is about a bound variable (jacopy.core.binding.BoundVar)")
        object.__setattr__(self, "var", var)
        object.__setattr__(self, "range_", range_)
        object.__setattr__(self, "convention", bool(convention))
        object.__setattr__(self, "_k", (var, range_key(range_), bool(convention)))

    def __setattr__(self, name, value):
        raise AttributeError("an IndexRequirement is immutable")

    def __eq__(self, other: object) -> bool:
        return type(other) is IndexRequirement and self._k == other._k

    def __hash__(self) -> int:
        return hash(self._k)

    def __reduce__(self):
        return (IndexRequirement, (self.var, self.range_, self.convention))

    @property
    def position(self) -> Optional[int]:
        """The position the requirement is about (``None``: it is about a variable). A position is a
        constant: no binder binds it and no equality has it among its free variables, so the requirement is
        a hypothesis about the frame alone and is carried wherever the step goes."""
        return label_of_text(self.var.key).position if self.var.sort == "index" else None

    def describe(self) -> str:
        who = self.var.key if self.var.sort == "index" else self.var.key._repr_inner()
        target = index_range(self.range_)
        if isinstance(target, FrameRange) and self.position is not None:
            return (f"{who} is an index of the frame {target.name} of {target.bundle.name}: its rank, which is "
                    f"not declared, is at least {self.position - target.index_base + 1} "
                    f"(index_base={target.index_base})")
        if isinstance(target, FrameRange):
            return (f"{who} is an index of the frame {target.name} of {target.bundle.name}: one of the "
                    f"{target.describe_indices()}")
        if target is UNIVERSE:
            return f"{who} is an index (the unrestricted range)"
        shown = explicit_range_text(self.range_)
        return f"{who} is in the range {shown if shown is not None else repr(self.range_)}"

    __str__ = describe

    def __repr__(self) -> str:
        return f"IndexRequirement({self.describe()})"


def index_names(variables) -> Tuple:
    """The index NAMES among ``variables`` (:func:`jacopy.core.binding.free_vars`): the variables of index sort
    that are names — a position is a constant, never a variable."""
    return tuple(v for v in variables if v.sort == "index" and label_of_text(v.key).name is not None)


def requirements_among(facts) -> Tuple[IndexRequirement, ...]:
    """The :class:`IndexRequirement` records among the facts a step carries."""
    return tuple(f for f in facts or () if type(f) is IndexRequirement)


#: the open collectors of convention requirements: one list per firing in progress, outermost first
_CLAIMS = contextvars.ContextVar("jacopy_index_claims", default=())


def open_claims():
    """Start collecting the convention requirements judged from here on: ``(token, sink)``; the firing gate
    opens one per site and closes it with :func:`close_claims`. A requirement judged while several collectors
    are open (an engine a rule runs inside its own firing) reaches every one of them: what a nested computation
    assumed of a free name, the firing that ran it assumed too."""
    sink: list = []
    return _CLAIMS.set(_CLAIMS.get() + (sink,)), sink


def mute_claims():
    """Collect nothing until :func:`close_claims` (the gate's trial match on fresh names; a standalone proof a
    rule runs for a record of its own): returns the token."""
    return _CLAIMS.set(())


def close_claims(token) -> None:
    _CLAIMS.reset(token)


class standalone:
    """``with standalone():`` — a computation that is NOT about the site the rules are being asked at: a record
    a rule proves once for itself (a lazily proved theorem it cites). It runs at no site (no binder of the
    asking site binds its labels) and its requirements are its own record's, not the asking firing's — so the
    record does not depend on where it was first asked for."""

    __slots__ = ("_tokens",)

    def __enter__(self):
        self._tokens = (_SITE.set(EMPTY_SCOPE), _CLAIMS.set(()))
        return self

    def __exit__(self, *exc) -> None:
        site, claims = self._tokens
        _CLAIMS.reset(claims)
        _SITE.reset(site)


def _note(requirement: IndexRequirement) -> None:
    """Record ``requirement`` with every firing in progress (:func:`open_claims`)."""
    for sink in _CLAIMS.get():
        sink.append(requirement)


def holds(label: IndexLabel, range_) -> bool:
    """THE question a rule asks at its site: is ``label`` in ``range_``? :func:`member` at the current site's
    scope, decided "in"; an answer that rests on the free-index convention is recorded as a requirement of the
    firing (:class:`IndexRequirement`)."""
    verdict, rests_on = _member(label, range_, site_scope())
    if verdict != IN:
        return False
    for requirement in rests_on:
        _note(requirement)
    return True


def meets(requirement: IndexRequirement) -> bool:
    """Does ``requirement`` hold at the current site (the question a citation asks of each requirement of the
    cited record, :func:`holds` for the variable itself)? A variable the site's scope binds needs its binder's
    range inside the requirement's; a free NAME is asked by :func:`holds`; a free variable of another sort
    meets only the unrestricted range."""
    scope = site_scope()
    bound = scope.binder_of(requirement.var)
    if bound is not None:
        verdict, rests_on = _subset(bound[1], requirement.range_, scope.below(bound[0]))
        if verdict != IN:
            return False
        for r in rests_on:
            _note(r)
        return True
    if requirement.var.sort != "index":
        return index_range(requirement.range_) is UNIVERSE
    verdict, rests_on = _member(label_of_text(requirement.var.key), requirement.range_, scope,
                                assume=requirement.convention)
    if verdict != IN:
        return False
    for r in rests_on:
        _note(r)
    return True


def usable(requirements, scope: Scope, free) -> Optional[Tuple[IndexRequirement, ...]]:
    """THE scope check: may an equality established under ``requirements`` be used at a site of ``scope``?
    ``free`` are the free variables of its two sides (:func:`jacopy.core.binding.free_vars`). ``None`` when it
    may not; otherwise the requirements the use carries on (those of the variables free at the site).

    * A variable of the equality that a binder of the site BINDS must have a requirement — without one the
      equality is a fact about that one name, and the binder would capture it — and the binder's range must be
      inside the requirement's range (:func:`subset`).
    * A variable that stays free must satisfy its requirement there (:func:`member`): a CONVENTION
      requirement ("an index of a frame", taken by the membership judgment for a free name) is carried on as
      a requirement of the result; any other must be shown (the unrestricted range, a listed label) — a
      requirement a binder made is not assumed of a free label.
    * A requirement about a variable the equality does not mention says nothing of the equality; a
      convention requirement about a name free at the site stays a hypothesis of the result (the firing
      rested on it: a label the explicit range of a binder lists)."""
    by_var: dict = {}
    for r in requirements:
        by_var.setdefault(r.var, []).append(r)
    carried: list = []
    for var, (depth, _dummy, binder_range) in scope.innermost().items():
        if var not in free:
            continue
        asked = by_var.get(var)
        if not asked:
            return None
        for r in asked:
            verdict, rests_on = _subset(binder_range, r.range_, scope.below(depth))
            if verdict != IN:
                return None
            carried.extend(rests_on)
    for var, asked in by_var.items():
        if scope.binder_of(var) is not None:
            continue
        for r in asked:
            if var not in free and r.position is None:
                if r.convention:
                    # a hypothesis about a name OUTSIDE the equality (a label the explicit range of an
                    # enclosing binder lists, taken for an index of a frame): it stays one
                    carried.append(r)
                continue
            if var.sort != "index":
                if index_range(r.range_) is not UNIVERSE:
                    return None
                continue
            # a free name, or a position (a constant: asked again of its frame, as recorded)
            verdict, rests_on = _member(label_of_text(var.key), r.range_, scope, assume=r.convention)
            if verdict != IN:
                return None
            carried.extend(rests_on)
    return tuple(dict.fromkeys(carried))


def new_claim() -> dict:
    """A collector of what a chain, replayed as ONE recorded equality, states of its free variables
    (:func:`state_claim`, :func:`claim_requirements`)."""
    return {}


def state_claim(claim: dict, requirements, scope: Scope, free) -> None:
    """Record in ``claim`` what one replayed step — established under ``requirements``, used at a site of
    ``scope``, with the free variables ``free`` — states of each variable it leaves free: its requirements about
    the variable, or, once a step mentions the variable with none, that the chain is a fact about that one name
    (``None``, kept whatever later steps state)."""
    for var in free:
        if scope.binder_of(var) is not None or claim.get(var, ()) is None:
            continue
        asked = tuple(r for r in requirements if r.var == var)
        claim[var] = claim.get(var, ()) + asked if asked else None


def claim_requirements(claim: Optional[dict]) -> Tuple[IndexRequirement, ...]:
    """The requirements a replayed chain was established under as one equality: those of every variable ALL of
    whose steps state one (the claim holds for every value in their ranges: :func:`usable` lets a binder
    ranging inside them bind it). A variable some step mentions with none has none (a binder would capture it)."""
    return tuple(dict.fromkeys(r for asked in (claim or {}).values() for r in asked or ()))


def same_set(a, b, scope: Optional[Scope] = None) -> str:
    """Do the ranges ``a`` and ``b`` hold the same labels, each once (a sum over one is the sum over the other)?
    :data:`IN` or :data:`UNKNOWN`: each is inside the other (:func:`subset`), and neither is an explicit range
    listing a NAME — a name may denote a position listed beside it, so the number of terms is not known."""
    for r in (a, b):
        listed = index_range(r)
        if type(listed) is LabelSet and not listed.all_positions:
            return UNKNOWN
    return IN if subset(a, b, scope) == IN and subset(b, a, scope) == IN else UNKNOWN


def refuse_outside(label: IndexLabel, frame: FrameRange, what: str) -> None:
    """THE construction refusal of an index a frame does not have: a position :func:`member` judges
    :data:`OUT` of the frame — beyond a declared rank, or below the frame's base whatever the rank (a name
    passes, and so does a position from the base on of a frame of undeclared rank: an index under a
    requirement)."""
    if not label.is_position or _position_in_frame(label.position, frame) != OUT:
        return
    raise JacoPyValueError(
        f"{what}: {label.text} is not an index of the frame {frame.name!r}, whose indices are the "
        f"{frame.describe_indices()}; declare another first position with frame(..., index_base=…)"
    )


__all__ = [
    "DEFAULT_INDEX_BASE",
    "EMPTY_SCOPE",
    "FrameRange",
    "IN",
    "IndexLabel",
    "IndexRequirement",
    "LabelSet",
    "OPAQUE",
    "OUT",
    "Scope",
    "UNIVERSE",
    "UNKNOWN",
    "claim_requirements",
    "close_claims",
    "dummy_label",
    "empty",
    "enter_site",
    "explicit_range",
    "explicit_range_text",
    "holds",
    "index_label",
    "index_names",
    "index_range",
    "label_of_text",
    "leave_site",
    "meets",
    "member",
    "mute_claims",
    "new_claim",
    "open_claims",
    "refuse_outside",
    "requirements_among",
    "same_set",
    "scope_under",
    "site_scope",
    "standalone",
    "state_claim",
    "subset",
    "usable",
]
