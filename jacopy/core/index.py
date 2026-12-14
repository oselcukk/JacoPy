"""
Index labels, summation ranges and THE membership judgments.

One module answers the questions every rule and every judgment about an
indexed sum asks, and answers them from typed data, never from the
spelling of a label:

* is this label in this range? — :func:`member`;
* is every label of this range in that one? — :func:`subset`;
* is this range empty, and how many labels does it hold? — :func:`empty`,
  :func:`count`;
* which labels is this range known to hold, and are they all of them? —
  :func:`members`.

Labels. An :class:`IndexLabel` is a POSITION (an integer) or a NAME (a
symbol). :func:`index_label` is the one constructor from what a caller
writes: ``1``, ``"1"`` and ``Integer(1)`` are the position 1, ``-1`` is
the position −1, ``"a"`` and ``FrameIndex("a")`` are the name ``a``. A
string that starts like a number — with a digit of any script, a sign or
a point — without being the canonical decimal of an integer (``"01"``,
``"+1"``, ``"1.0"``, ``"²"``, ``"1a"``, ``"1_0"``, ``"0x1"``, the minus
sign U+2212 before a digit) and one with white space around it (``" 1"``,
``"a "``) is refused: it would be a name that reads as a position, or as
another name. The label TYPE holds these rules (:class:`IndexLabel`), so
no path builds a label around them. An indexed atom stores a label as its
canonical text (:attr:`IndexLabel.text`); :func:`label_of_text` is the
one reader of that text. A position is a constant: it is no free variable
of an expression, and the dummy of a sum is a name (:func:`dummy_label`).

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
  that is not a label and a repeated label). A NAME it lists is an
  occurrence of a variable (:func:`listed_names`), read outside the sum
  whose range it is: bound by a sum enclosing that one, or free;
* :data:`OPAQUE` — any other hashable object: nothing is decided.

Verdicts are three-valued: :data:`IN`, :data:`OUT`, :data:`UNKNOWN`; a
rule contracts only on :data:`IN`.

A label bound by a sum ENCLOSING the site a rule is asked about is in a
range when its binder's whole range is (:func:`subset`); the binders are
the site's :class:`Scope`, set by the engine's firing gate
(:func:`enter_site`) — the innermost binder of a name is the one that
binds it. A name no enclosing sum binds is an index of a frame by the
free-index convention. A computation a rule starts while it is asked at a
site (a proof, a replay, a normalization) is about its own expression and
starts under the empty scope; one about an expression built from the
site says so (:class:`inherit_site`).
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

#: what a number is spelled with beside digits — plus, hyphen-minus, point, and the minus sign, plus-minus and
#: minus-plus signs (code points 0x2212, 0x00B1, 0x2213): a NAME starts with none of them
_SIGNS_AND_POINT = "+-." + "".join(map(chr, (0x2212, 0x00B1, 0x2213)))


def is_position_text(text: str) -> bool:
    """Is ``text`` the canonical text of a POSITION (the canonical decimal of an integer: what
    :func:`label_of_text` reads as one)?"""
    return _CANONICAL_INTEGER.fullmatch(text) is not None


def name_texts(texts) -> Tuple[str, ...]:
    """The NAMES among the canonical label texts ``texts`` (what indexed atoms store): the variables an
    expression's labels can be. The texts of positions are left out: a position is a constant."""
    return tuple(t for t in texts if _CANONICAL_INTEGER.fullmatch(t) is None)


def _not_a_name(text: str) -> Optional[str]:
    """Why ``text`` is not the text of a NAME, or ``None`` when it is one. A name is not empty, is not the
    decimal of an integer (that is a position), does not START like a number — with a digit of any script, a
    sign or a point (``"01"``, ``"1a"``, ``"1_0"``, ``"0x1"``, ``"+1"``, ``"-a"``, ``".5"``, the minus sign
    U+2212) — and has no white space around it: a label that reads as a number, or as another label, is
    refused instead of being a name nobody can tell from it."""
    if not text:
        return "an index label is not empty"
    if is_position_text(text):
        return "it is the decimal of an integer: a position, not a name"
    if text != text.strip():
        return "it has white space around it"
    head = unicodedata.normalize("NFKC", text[0])[:1]
    if unicodedata.category(text[0])[0] == "N" or unicodedata.category(head)[0] == "N":
        return "it starts with a digit"
    if head in _SIGNS_AND_POINT or unicodedata.category(text[0]) == "Pd":
        return "it starts with a sign or a point"
    return None


class IndexLabel:
    """An index label: a position (``position`` an ``int``, ``name``
    ``None``) or a name (``name`` a ``str``, ``position`` ``None``). The
    type holds its own rules, whoever builds it (:func:`index_label` and
    :func:`label_of_text` are the constructors from a caller's value and
    from a stored text): a position is an ``int`` (not a ``bool``) that
    can be written in decimal, a name is a text that does not read as a
    number (:func:`_not_a_name`)."""

    __slots__ = ("_value", "_is_position")

    def __init__(self, *, position: Optional[int] = None, name: Optional[str] = None) -> None:
        if (position is None) == (name is None):
            raise JacoPyTypeError("an IndexLabel is a position or a name")
        if position is not None:
            if type(position) is not int:
                raise JacoPyTypeError("a position is an int")
            try:
                str(position)
            except ValueError:
                raise JacoPyValueError(
                    "a position is an integer that can be written in decimal: this one has more digits than "
                    "the interpreter converts"
                ) from None
        else:
            if type(name) is not str:
                raise JacoPyTypeError("a name is a str")
            why = _not_a_name(name)
            if why is not None:
                raise JacoPyValueError(
                    f"index label {name!r} is not a name: {why}. Write the integer (1, \"1\", -1) for a "
                    "position, or a name that does not start like a number"
                )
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


def label_of_text(text: str) -> IndexLabel:
    """THE reader of a label's text: the canonical decimal of an integer is that position; anything else is a
    name, or refused by the label type (a text that starts like a number without being the integer, white
    space around it: :class:`IndexLabel`)."""
    if type(text) is not str:
        raise JacoPyTypeError(f"an index label's text is a str, got {type(text).__name__}")
    if is_position_text(text):
        try:
            return IndexLabel(position=int(text))
        except ValueError:  # the interpreter's limit on the digits of an integer text
            raise JacoPyValueError(
                "a position is an integer that can be written in decimal: this text has more digits than the "
                "interpreter converts"
            ) from None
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

    #: what the range is called in a text: a coframe says so (one index set, two objects)
    noun = "frame"

    def describe(self) -> str:
        """``the frame e of TM(dim=2)`` — WHICH range a text is about: a frame or a coframe, its name, and its
        bundle with the rank it declares (``TM`` and ``TM(dim=2)`` are two bundles, their frames two frames)."""
        rank = self.rank
        bundle = self.bundle.name if rank is None else f"{self.bundle.name}(dim={rank})"
        return f"the {self.noun} {self.name} of {bundle}"

    def describe_indices(self) -> str:
        """``positions 1 … 3 (index_base=1, rank 3)`` — what a refusal or a requirement says of the frame's
        index set; with a rank that is not declared, ``positions 1 … n (index_base=1; n is its rank, which is
        not declared)``: the first position on, as far as the rank goes (not "every position from 1 on")."""
        base, rank = self.index_base, self.rank
        if rank is None:
            last = "n" if base == 1 else (f"n+{base - 1}" if base > 1 else f"n−{1 - base}")
            return f"positions {base} … {last} (index_base={base}; n is its rank, which is not declared)"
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
    and ``1``, ``"1"`` and ``Integer(1)`` are one label; any other range is returned as it is. A listed name is
    an occurrence of a variable (:func:`listed_names`): like every index label a caller writes it may not use
    the prefix of the nameless binder markers (:func:`jacopy.core.binding.check_label`)."""
    if type(range_) is range:
        range_ = tuple(range_)
    if type(range_) not in _EXPLICIT:
        return range_
    from jacopy.core.binding import check_label  # noqa: WPS433

    labels = [index_label(x) for x in range_]
    for x in labels:
        check_label(x.text)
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


def listed_names(range_) -> Tuple[str, ...]:
    """The NAMES an explicit range lists (in the order written for a tuple; none for any other range). A listed
    name is an OCCURRENCE OF A VARIABLE: ``Σ_{a∈(c,)}`` sums over the set ``{c}`` and depends on ``c``. The range
    of a sum is read outside its own binder, so the name is bound by a sum ENCLOSING that one, or free. THE
    reading of every question about variables: the free variables, the substitution and the α-canonical key
    (:mod:`jacopy.core.binding`), the fresh-name service (:mod:`jacopy.core.fresh`), the membership judgment
    and the scope check below."""
    listed = index_range(range_)
    if type(listed) is not LabelSet:
        return ()
    return tuple(x.name for x in listed.labels if x.name is not None)


def substituted_range(range_, name: str, label: IndexLabel):
    """``range_[name := label]``: the explicit range with the listed name ``name`` replaced by ``label`` (any
    range that does not list the name is returned as it is). A range is a SET of labels: a label the
    replacement makes listed twice is listed once (``{s, 1}[s := 1] = {1}``)."""
    listed = index_range(range_)
    old = IndexLabel(name=name)
    if type(listed) is not LabelSet or old not in listed:
        return range_
    return type(range_)(x.value for x in dict.fromkeys(label if x == old else x for x in listed.labels))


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

    def variable(self, var):
        """WHICH variable the name ``var`` denotes at a site of this scope: the entry of its innermost binder,
        or ``None`` for a free name. Two sites of one expression see one variable under a name exactly when
        this is the same object (:func:`_one_variable`)."""
        hit = self.binder_of(var)
        return None if hit is None else self._bindings[hit[0]]

    def reach(self, variables) -> Optional[dict]:
        """The variables a site of this scope that mentions ``variables`` is ABOUT: those, and for each one a
        binder binds the names its binder's range lists (:func:`listed_names`, read outside that binder), and
        so on — ``{variable: (depth, dummy atom, range) of its binder, or None when it is free}``. ``None``
        when one of them is not the variable its name denotes at the site (a name shadowed between the site
        and the range that lists it): a record names its variables, so such a site has no record.

        The mapping comes in a FIXED order, whatever order ``variables`` come in (they are a set): the bound
        variables in their binders' order (outermost first), then the free index names by name, then the
        other free variables in the structural order of their atoms (:mod:`jacopy.core.order`). What a step
        records and what the trial match renames follow it, so neither changes from one process to the
        next."""
        from jacopy.core.binding import BoundVar  # noqa: WPS433

        out: dict = {}
        todo = [(var, self) for var in variables]
        while todo:
            var, where = todo.pop()
            if where.variable(var) is not self.variable(var):
                return None
            if var in out:
                continue
            hit = self.binder_of(var)
            if hit is None:
                out[var] = None
                continue
            depth, range_ = hit
            out[var] = (depth, self._bindings[depth][1], range_)
            outside = self.below(depth)
            todo.extend((BoundVar("index", name), outside) for name in listed_names(range_))
        from jacopy.core.order import sorted_structurally  # noqa: WPS433

        bound = sorted((var for var, hit in out.items() if hit is not None), key=lambda var: out[var][0])
        names = index_names(var for var, hit in out.items() if hit is None)
        atoms = {var.key: var for var, hit in out.items() if hit is None and var.sort != "index"}
        rest = [atoms[key] for key in sorted_structurally(atoms)]
        return {var: out[var] for var in (*bound, *names, *rest)}

    def renamed(self, renames: dict) -> "Scope":
        """The scope with each variable of ``renames`` (``{variable: new dummy}``) renamed as the site sees it:
        its innermost binder binds the new dummy and keeps its range, and every range of the scope that lists
        THAT variable (the same binder's, or the free name where no binder binds it) lists the new name. The
        scope itself when it mentions none of them."""
        from jacopy.core.binding import BoundVar, binder_var  # noqa: WPS433

        out = []
        for i, entry in enumerate(self._bindings):
            var, dummy, range_ = entry
            outside = self.below(i)
            for name in listed_names(range_):
                listed = BoundVar("index", name)
                if listed in renames and outside.variable(listed) is self.variable(listed):
                    range_ = substituted_range(range_, name, index_label(renames[listed]))
            if var in renames and self.variable(var) is entry:
                dummy = renames[var]
                var = binder_var(dummy)
            out.append(entry if dummy is entry[1] and range_ is entry[2] else (var, dummy, range_))
        return self if all(a is b for a, b in zip(out, self._bindings)) else Scope(tuple(out))

    def names(self) -> Tuple[str, ...]:
        """Every index name the scope uses: the labels its dummies bind and the names its ranges list (what a
        fresh name made for a site of the scope must avoid)."""
        out: list = []
        for var, _dummy, range_ in self._bindings:
            if var.sort == "index":
                out.append(var.key)
            out.extend(listed_names(range_))
        return tuple(dict.fromkeys(out))

    def __repr__(self) -> str:
        return "Scope(" + ", ".join(f"{b[1]!r}∈{b[2]!r}" for b in self._bindings) + ")"


#: the scope of a site no binder encloses
EMPTY_SCOPE = Scope(())


def scope_under(binders) -> Scope:
    """The scope of a site under the binder NODES ``binders`` (outermost first;
    :func:`jacopy.core.traverse.iter_sites` with ``binders=True``) of the expression a computation examines:
    the scope the computation STARTED under, then ``binders``. A computation starts under the empty scope —
    a proof, a replay, a normalization is about its own expression, also when a rule starts it while the
    firing gate is asking that rule at a site: the binders of the asking site are not its own. Only a
    computation that says it is about an expression built from the asking site starts under that site's scope
    (:class:`inherit_site`): there a label the site's binders bind is bound too, never a free name taken for
    an index of a frame."""
    outer = _STARTS.get()[0]
    if not binders:
        return outer
    from jacopy.core.binding import binder_var  # noqa: WPS433

    return Scope(outer._bindings + tuple((binder_var(b.dummy), b.dummy, getattr(b, "range_", None))
                                         for b in binders))

#: the scope of the site the rules are being asked about (set by the engine's firing gate; the root elsewhere)
_SITE = contextvars.ContextVar("jacopy_site_scope", default=EMPTY_SCOPE)

#: what a computation started at this point begins with: ``(the scope it starts under, the open collectors its
#: membership claims also reach)``. Nothing, unless it asked for the site it is started at (:class:`inherit_site`)
_STARTS = contextvars.ContextVar("jacopy_nested_start", default=(EMPTY_SCOPE, ()))


def enter_site(scope: Scope):
    """Make ``scope`` the scope of the site the rules are asked about; returns the token for :func:`leave_site`.
    Whatever a rule STARTS while it is asked there begins with nothing of the site (:func:`scope_under`,
    :func:`open_claims`), unless it asks (:class:`inherit_site`)."""
    return _SITE.set(scope), _STARTS.set((EMPTY_SCOPE, ()))


def leave_site(token) -> None:
    site, starts = token
    _STARTS.reset(starts)
    _SITE.reset(site)


def site_scope() -> Scope:
    """The scope of the site the rules are being asked about."""
    return _SITE.get()


class inherit_site:
    """``with inherit_site():`` — the computations started inside the block are ABOUT the site the rules are
    being asked at: an engine a rule runs on an expression it built from its site, whose result becomes part
    of that rule's own rewrite (the normalization of a modulo citation). They start under the site's scope (a
    label the site's binders bind stays bound) and what their membership judgments assume, the asking firing
    assumes too (its collector is theirs). Everything else a rule starts — a proof of a record of its own, the
    replay of a chain — is a computation about its own expression and starts with nothing: the default."""

    __slots__ = ("_token",)

    def __enter__(self):
        self._token = _STARTS.set((_SITE.get(), _CLAIMS.get()))
        return self

    def __exit__(self, *exc) -> None:
        _STARTS.reset(self._token)


# --------------------------------------------------------------------- #
# The three judgments                                                   #
# --------------------------------------------------------------------- #

IN, OUT, UNKNOWN = "in", "out", "unknown"


def count(range_) -> Optional[int]:
    """THE counting judgment: how many labels does the range hold — the number of terms of a sum over it — or
    ``None`` when that is not known. An explicit range is a SET of labels (a label is listed once), so its
    number of labels is the number of DIFFERENT values its labels denote:

    * it lists no label: 0 (the empty sum);
    * it lists exactly one label: 1 — a position, or a NAME: ``{c}`` has one element whatever ``c`` denotes,
      free or bound, an index of some frame or not;
    * it lists positions only: as many as it lists (two positions are two labels);
    * a name beside another label: not known. ``(c, d)`` has one element where ``c`` and ``d`` denote one
      position and two otherwise, ``(c, 1)`` one where ``c`` is 1; nothing here says two labels differ, so
      such a range is not counted (``(c, c)`` cannot be written: the second ``c`` is the same label).

    A frame of DECLARED rank holds the positions ``base … base+rank−1``: rank labels (the trace
    ``Σ_{a∈e} δ^a_a = n``, ``Σ_{a∈e} f = n·f``). A frame whose rank is not declared, the unrestricted range and
    an opaque range hold an unknown number of labels."""
    listed = index_range(range_)
    if isinstance(listed, FrameRange):
        return listed.rank
    if type(listed) is not LabelSet:
        return None
    if len(listed) <= 1 or listed.all_positions:
        return len(listed)
    return None


def empty(range_) -> bool:
    """Is the range known to hold no label (:func:`count` 0)? Only an explicit range that lists none: the sum
    over it is the empty sum, ``0``, whatever is summed. The unrestricted range, a frame and an opaque range
    are not empty."""
    return count(range_) == 0


def members(range_, limit: Optional[int] = None) -> Tuple[Tuple[IndexLabel, ...], bool]:
    """THE enumeration judgment: ``(labels, complete)`` — the labels the range is KNOWN to hold, and whether they
    are all of them. What a statement "for every label of the range" is checked on, one label at a time (the
    definedness of a power under a sum: :mod:`jacopy.proof.kernel.power_domain`):

    * an explicit range holds the labels it lists, all of them — positions and NAMES alike: a listed name is one
      label whatever it denotes (two names may denote one position; a statement about every label is asked of
      each all the same, only the NUMBER of labels is then unknown: :func:`count`);
    * a frame of declared rank holds the positions ``base … base+rank−1``, all of them;
    * a frame of undeclared rank is known to hold its first position (a bundle has rank at least 1), and that is
      not all of them;
    * the unrestricted range and an opaque range are known to hold no particular label, and nothing is all of
      them.

    ``limit``: at most that many labels are returned; a range that holds more is not complete."""
    listed = index_range(range_)
    if type(listed) is LabelSet:
        shown = len(listed) if limit is None else min(len(listed), limit)
        return listed.labels[:shown], shown == len(listed)
    if isinstance(listed, FrameRange):
        base, rank = listed.index_base, listed.rank
        if rank is None:
            return (IndexLabel(position=base),), False
        shown = rank if limit is None else min(rank, limit)
        return tuple(IndexLabel(position=k) for k in range(base, base + shown)), shown == rank
    return (), False


def _position_in_frame(k: int, frame: FrameRange) -> str:
    """Is the position ``k`` one of ``base … base+rank−1``? Below the base it is in no frame. The base itself is
    an index of every frame: a bundle has rank at least 1 (rank 0 is refused when a bundle is built), so "the
    rank is at least 1" is no hypothesis. Beyond it, with a rank that is not declared, nothing is DECIDED: the
    membership judgment then answers under a requirement (:func:`_member`)."""
    base, rank = frame.index_base, frame.rank
    if k < base:
        return OUT
    if rank is None:
        return IN if k == base else UNKNOWN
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
    * a NAME is in an explicit range that lists it — lists THAT variable: the name the range lists (read where
      the range stands) and the label denote one variable (one binder binds both, or none binds either);
    * a NAME bound by a sum enclosing the site is in the range when its binder's whole range is
      (:func:`subset`; the binder's range is read outside that binder), unknown otherwise;
    * a NAME no enclosing sum binds is an index of a frame — the free-index convention, a REQUIREMENT of
      whatever rests on the answer (:func:`holds` records it, :func:`usable` carries it); unknown otherwise.

    This answer carries no requirement, so it is :data:`IN` only when the membership rests on none: an "in"
    under a requirement (a position beyond the base of a frame of undeclared rank, a free name and the
    free-index convention) is :data:`UNKNOWN` here (K-SAG F26 core round, mk-36: a caller reading ``== IN`` would
    otherwise close on a condition it never saw). Ask :func:`holds` (it records the requirement) or
    :func:`usable` for the conditional answer."""
    scope = site_scope() if scope is None else scope
    verdict, rests_on = _member(label, scope, range_, scope)
    return UNKNOWN if verdict == IN and rests_on else verdict


def _one_variable(var, a: Scope, b: Scope) -> bool:
    """Does the name ``var`` denote ONE variable at a site of scope ``a`` and at a site of scope ``b`` (two
    sites of one expression: one binder binds it at both, or it is free at both)?"""
    return a.variable(var) is b.variable(var)


def _member(label: IndexLabel, where: Scope, range_, scope: Scope) -> Tuple[str, Tuple]:
    """``(verdict, the requirements an "in" rests on)`` — :func:`member`, the label read at a site of scope
    ``where`` and the range at a site of scope ``scope`` (the range of a binder stands outside that binder, a
    label under it). ONE answer, whoever asks: a rule at its site, the scope check of a reused step, a
    citation."""
    from jacopy.core.binding import BoundVar  # noqa: WPS433

    target = index_range(range_)
    if target is UNIVERSE:
        return IN, ()
    if target is OPAQUE:
        return UNKNOWN, ()
    if label.is_position:
        if isinstance(target, FrameRange):
            verdict = _position_in_frame(label.position, target)
            if verdict != UNKNOWN:
                return verdict, ()
            # from the base on, rank not declared: an index exactly when the rank reaches it
            return IN, (IndexRequirement(BoundVar("index", label.text), range_),)
        if label in target:
            return IN, ()
        return (OUT if target.all_positions else UNKNOWN), ()
    var = BoundVar("index", label.name)
    if type(target) is LabelSet and label in target and _one_variable(var, where, scope):
        return IN, ()
    bound = where.binder_of(var)
    if bound is not None:
        depth, binder_range = bound
        verdict, rests_on = _subset(binder_range, where.below(depth), range_, scope)
        return (IN, rests_on) if verdict == IN else (UNKNOWN, ())
    if isinstance(target, FrameRange):
        return IN, (IndexRequirement(var, range_),)
    return UNKNOWN, ()


def _same_index_set(a: FrameRange, b: FrameRange) -> bool:
    from jacopy.core.trust import same_bundle  # noqa: WPS433 - THE bundle identity

    return a.index_base == b.index_base and same_bundle(a.bundle, b.bundle)


def subset(inner, outer, scope: Optional[Scope] = None) -> str:
    """Is every label of the range ``inner`` in the range ``outer``? :data:`IN` or :data:`UNKNOWN` (never
    decided :data:`OUT`: no rule needs it). Everything is inside the unrestricted range; an opaque range is
    inside itself; a frame or coframe is inside a frame or coframe of the same bundle with the same index base
    (one index set), and inside an explicit range that lists every one of its positions; an explicit range is
    inside ``outer`` when each of its labels is (:func:`member`). A frame of another bundle decides nothing:
    a δ between the indices of two bundles' frames is a component of a bundle map."""
    scope = site_scope() if scope is None else scope
    return _subset(inner, scope, outer, scope)[0]


def _subset(inner, inner_scope: Scope, outer, outer_scope: Scope) -> Tuple[str, Tuple]:
    """``(verdict, the requirements an "in" rests on)`` — :func:`subset`, each range read at a site of its own
    scope: two explicit ranges spelled alike under two binders of a name they list are two sets."""
    target, source = index_range(outer), index_range(inner)
    if target is UNIVERSE:
        return IN, ()
    if source is UNIVERSE:
        return UNKNOWN, ()
    if source is OPAQUE or target is OPAQUE:
        # an opaque range lists no name the library reads: one stored object is one set, whatever encloses it
        return (IN if type(inner) is type(outer) and inner == outer else UNKNOWN), ()
    if isinstance(source, FrameRange):
        if isinstance(target, FrameRange):
            return (IN if _same_index_set(source, target) else UNKNOWN), ()
        rank, base = source.rank, source.index_base
        if rank is not None and all(IndexLabel(position=k) in target for k in range(base, base + rank)):
            return IN, ()
        return UNKNOWN, ()
    rests_on: list = []
    for x in source.labels:
        verdict, more = _member(x, inner_scope, outer, outer_scope)
        if verdict != IN:
            return UNKNOWN, ()
        rests_on.extend(more)
    return IN, tuple(rests_on)


# --------------------------------------------------------------------- #
# Requirements and THE scope check                                      #
# --------------------------------------------------------------------- #

class IndexRequirement:
    """"The variable ``var`` takes its values in ``range_``": the hypothesis an equality was established under.

    Who writes one. The membership judgment, when it answers "in" for a NAME no enclosing sum binds — the name
    is an index of the frame it is asked against (the free-index convention; :func:`holds`) — and for a
    POSITION, from the base on, of a frame whose rank is not declared: the position is an index of that frame,
    i.e. its rank is at least ``k − base + 1`` (``var`` then carries the position's text and is no variable:
    :attr:`position`). The engine's firing gate, for every variable a firing is about that a binder of the site
    binds — the firing was made for the values that binder gives it — and, with the unrestricted range, for
    every other free name the firing is a schema in. A normalization pass, with the unrestricted range, for the
    free names of its step; and whoever states an equality as a step of a larger expression, for the names the
    equality itself does not mention (:func:`step_record`). Either way the step is a schema in ``var`` (the
    gate tried the rule on a fresh name; a pass does not read a label; a name of the context is only carried
    along), so the requirement reads "for every ``var`` in ``range_``", whoever wrote it: one statement, one
    record.

    A requirement travels with the step (:attr:`jacopy.proof.step.ProofStep.registry_facts`: kept by every
    copy, reversal and pickle of the step) and is asked again wherever the step is used (:func:`usable`), of
    the one membership judgment: under a sum over ``var`` that sum must range inside ``range_``; where ``var``
    is free it is an index of a frame by the convention — "c takes its values in the frame e", written under
    ``Σ_{c∈e}``, IS "c is an index of e" for a free ``c``, and becomes a requirement of the result — while
    membership in an explicit range is shown (a listed label), never assumed.
    """

    __slots__ = ("var", "range_", "_k")

    def __init__(self, var, range_, source=None) -> None:
        # ``source``: read and dropped. A record saved by the first layout of this class (fix round 9) carried
        # a flag for who wrote it; the two kinds are one statement, so nothing reads it.
        from jacopy.core.binding import BoundVar, range_key  # noqa: WPS433

        if type(var) is not BoundVar:
            raise JacoPyTypeError("an IndexRequirement is about a bound variable (jacopy.core.binding.BoundVar)")
        object.__setattr__(self, "var", var)
        object.__setattr__(self, "range_", range_)
        object.__setattr__(self, "_k", (var, range_key(range_)))

    def __setattr__(self, name, value):
        raise AttributeError("an IndexRequirement is immutable")

    def __eq__(self, other: object) -> bool:
        return type(other) is IndexRequirement and self._k == other._k

    def __hash__(self) -> int:
        return hash(self._k)

    def __reduce__(self):
        return (IndexRequirement, (self.var, self.range_))

    @property
    def position(self) -> Optional[int]:
        """The position the requirement is about (``None``: it is about a variable). A position is a
        constant: no binder binds it and no equality has it among its free variables, so the requirement is
        a hypothesis about the frame alone and is carried wherever the step goes."""
        return label_of_text(self.var.key).position if self.var.sort == "index" else None

    @property
    def hypothesis(self) -> bool:
        """Does the requirement restrict its variable? One over the unrestricted range does not: it only says
        the step is a schema in the variable ("for every value"), and is no assumption of a result."""
        return index_range(self.range_) is not UNIVERSE

    def describe(self) -> str:
        who = self.var.key if self.var.sort == "index" else self.var.key._repr_inner()
        target = index_range(self.range_)
        if isinstance(target, FrameRange) and self.position is not None:
            return (f"{who} is an index of {target.describe()}: its rank, which is "
                    f"not declared, is at least {self.position - target.index_base + 1} "
                    f"(index_base={target.index_base})")
        if isinstance(target, FrameRange):
            return f"{who} is an index of {target.describe()}: one of the {target.describe_indices()}"
        if target is UNIVERSE:
            return f"{who} is an index (the unrestricted range)"
        shown = explicit_range_text(self.range_)
        return f"{who} is in the range {shown if shown is not None else repr(self.range_)}"

    __str__ = describe

    def __repr__(self) -> str:
        return f"IndexRequirement({self.describe()})"


def index_names(variables) -> Tuple:
    """The index NAMES among ``variables``, in the order of the names: the variables of index sort. (A position
    is a constant and never a variable: :func:`jacopy.core.binding.free_vars` does not hold one.) ``variables``
    are mostly a set; the answer comes in the names' own order, so nothing built from it follows the order a
    set happens to be walked in."""
    return tuple(sorted((v for v in variables if v.sort == "index"), key=lambda v: v.key))


def requirements_among(facts) -> Tuple[IndexRequirement, ...]:
    """The :class:`IndexRequirement` records among the facts a step carries."""
    return tuple(f for f in facts or () if type(f) is IndexRequirement)


#: the open collectors of convention requirements: one list per firing in progress, outermost first
_CLAIMS = contextvars.ContextVar("jacopy_index_claims", default=())


def open_claims():
    """Start collecting the convention requirements judged from here on: ``(token, sink)``; the firing gate
    opens one per site, BEFORE it enters the site (:func:`enter_site`), and closes it with
    :func:`close_claims`. The new collector stands alone — what a computation assumes of a free name is its
    own result's requirement — unless the computation was started as one about the asking site
    (:class:`inherit_site`): then the collectors of that firing stay open beside it, and a requirement judged
    inside reaches every one of them (what the nested computation assumed, the firing that ran it assumed
    too)."""
    sink: list = []
    return _CLAIMS.set(_STARTS.get()[1] + (sink,)), sink


def mute_claims():
    """Collect nothing until :func:`close_claims` (the gate's trial match on fresh names): returns the token."""
    return _CLAIMS.set(())


def close_claims(token) -> None:
    _CLAIMS.reset(token)


def _note(requirement: IndexRequirement) -> None:
    """Record ``requirement`` with every firing in progress (:func:`open_claims`)."""
    for sink in _CLAIMS.get():
        sink.append(requirement)


def holds(label: IndexLabel, range_) -> bool:
    """THE question a rule asks at its site: is ``label`` in ``range_``? :func:`member` at the current site's
    scope, decided "in"; an answer that rests on the free-index convention is recorded as a requirement of the
    firing (:class:`IndexRequirement`)."""
    scope = site_scope()
    verdict, rests_on = _member(label, scope, range_, scope)
    if verdict != IN:
        return False
    for requirement in rests_on:
        _note(requirement)
    return True


def _asked(requirement: IndexRequirement, scope: Scope) -> Optional[Tuple]:
    """THE question of one requirement where the equality it belongs to is used, a site of ``scope``: ``None``
    when it does not hold there, otherwise the requirements its "in" rests on. The requirement's variable and
    the names its range lists are the variables those names denote at the site.

    * A variable a binder of the site BINDS: the binder's range (read outside that binder) must be inside
      the requirement's range (:func:`subset`).
    * A variable that stays free is asked of :func:`member`: a free name is an index of a frame by the
      convention (the requirement is taken, and rests on itself: it goes on to the result), a position of a
      frame of undeclared rank likewise; membership in an explicit range must be shown (a listed label). A
      free variable of another sort meets only the unrestricted range."""
    var = requirement.var
    bound = scope.binder_of(var)
    if bound is not None:
        depth, binder_range = bound
        verdict, rests_on = _subset(binder_range, scope.below(depth), requirement.range_, scope)
    elif var.sort != "index":
        verdict, rests_on = (IN if index_range(requirement.range_) is UNIVERSE else UNKNOWN), ()
    else:
        verdict, rests_on = _member(label_of_text(var.key), scope, requirement.range_, scope)
    return rests_on if verdict == IN else None


def mentioned(requirements, free) -> set:
    """The variables an equality established under ``requirements`` MENTIONS: the free variables of its two
    sides (``free``) and the names the ranges of its requirements list (:func:`listed_names`)."""
    from jacopy.core.binding import BoundVar  # noqa: WPS433

    out = set(free)
    for r in requirements:
        out.update(BoundVar("index", name) for name in listed_names(r.range_))
    return out


def usable(requirements, scope: Scope, free) -> Optional[Tuple[IndexRequirement, ...]]:
    """THE scope check: may an equality established under ``requirements`` be used at a site of ``scope``?
    ``free`` are the free variables of its two sides (:func:`jacopy.core.binding.free_vars`). ``None`` when it
    may not; otherwise what the use states of the variables free at the site, the requirements it carries on:
    the hypotheses its answers rest on (an index of a frame, by the convention) and, unchanged, the records
    over the unrestricted range (no hypothesis: "a schema in this name", which the equality stays wherever it
    is restated).

    * A variable the equality mentions (in its sides, or in the range of one of its requirements) that a
      binder of the site BINDS must have a requirement — without one the equality is a fact about that one
      name, and the binder would capture it.
    * EVERY requirement is asked at the site (:func:`_asked`), whether or not its variable occurs in the two
      sides: a hypothesis about a name only a range lists is a hypothesis all the same."""
    stated = {r.var for r in requirements}
    if any(var not in stated and scope.binder_of(var) is not None for var in mentioned(requirements, free)):
        return None
    carried: list = []
    for r in requirements:
        rests_on = _asked(r, scope)
        if rests_on is None:
            return None
        carried.extend(rests_on)
        if not r.hypothesis and scope.binder_of(r.var) is None:
            carried.append(r)
    return tuple(dict.fromkeys(carried))


def step_record(free, stated=(), about=()) -> Tuple[IndexRequirement, ...]:
    """THE index record of a step ``before = after``, derived from its expression: ``free`` are the free
    variables of its two sides (:func:`jacopy.core.binding.free_vars`), ``stated`` what its producer
    established of the variables its OWN equality is about, ``about`` those variables — the ones it examined:
    one of them with nothing stated is a fact about that one name. Every other free index NAME of the step is
    only carried along: the producer's equality does not mention it. The step then is the same equality for
    every value of that name, and says so — one record over the unrestricted range per such name, in the
    order of the names, after ``stated``.

    Who derives a record here, and why its other names are carried along:

    * the step of a WHOLE expression restating a rewrite made at a site of it (:func:`restated`: the name
      stands in the context the rewrite leaves as it is — congruence);
    * the replay of a step at a site of the running expression, collecting what the chain states
      (:func:`state_claim`: the same congruence, read instead of written — for an object equality; an
      equality that holds only applied to the members of a domain is no congruence in its argument);
    * a normalization pass and an identity step (:func:`jacopy.proof.registry_facts.schema_records`: the
      producer reads no label; ``about`` are the names in the subjects of the declarations it read);
    * a rule fired on a site whose caller nodes were replaced by typed placeholders, stated of the caller's
      site (the firing gate: the rule never held the node a name stands in).

    A producer that examines EVERY name it mentions (the firing gate's trial of a rule at its own site) does
    not come here: there a name with no record is a fact about that name, never a schema by default."""
    stated = tuple(stated)
    settled = set(about)
    settled.update(r.var for r in stated)
    return stated + tuple(IndexRequirement(var, None) for var in index_names(free) if var not in settled)


def _about_at(requirements, scope: Scope, free) -> set:
    """The variables an equality established under ``requirements`` (free variables ``free``) is about where
    it is used at a site of ``scope``, as the WHOLE expression sees them: those it mentions
    (:func:`mentioned`) or has a requirement about, that no binder of the scope binds."""
    out = mentioned(requirements, free)
    out.update(r.var for r in requirements)
    return {var for var in out if scope.binder_of(var) is None}


def restated(requirements, scope: Scope, free, whole) -> Optional[Tuple[IndexRequirement, ...]]:
    """THE record of an equality used INSIDE a larger one: the equality was established under ``requirements``
    (``free``: the free variables of its two sides) and is used at a site of ``scope`` — the binders between
    the root of the larger expression and the site — of an expression whose step has the free variables
    ``whole``. ``None`` when it may not be used there (:func:`usable`); otherwise what the use carries on
    (the hypotheses the binders do not meet, the schema records of the names left free) and, for every free
    index name of ``whole`` the equality itself does not mention and the use carries nothing about, a schema
    record (:func:`step_record`): the larger step is ``C[x] = C[y]`` for the context ``C`` of the site, and
    holds for every value of a name only ``C`` mentions — unless a binder of ``C`` hands that name's value to
    the equality (``Σ_{c∈(m)}``: the carried hypothesis about ``m`` is its record). The record a replay READS
    for the same use is this one (:func:`state_claim`)."""
    carried = usable(requirements, scope, free)
    if carried is None:
        return None
    return step_record(whole, carried, _about_at(requirements, scope, free))


def new_claim() -> dict:
    """A collector of what a chain, replayed as ONE recorded equality, states of its free variables
    (:func:`state_claim`, :func:`claim_requirements`): the requirements its steps state of each, the
    variables some step mentions with none, and whether a step was collected where it may not be used."""
    return {"stated": {}, "facts": set(), "refused": False}


def state_claim(claim: dict, requirements, scope: Scope, free, whole=None) -> None:
    """Record in ``claim`` what one replayed step — established under ``requirements``, used at a site of
    ``scope``, with the free variables ``free`` — states of the variables the running expression leaves free:
    what THE scope check answers for that use (:func:`usable`, asked here: the collector takes the answer of
    the one judgment, never a copy its caller holds), i.e. what the use CARRIES ON —

    * the step's own requirements about the variables it leaves free;
    * the hypotheses the use rests on because of a BINDER: under ``Σ_{c∈(m)}`` a step established for an
      index ``c`` of the frame ``e`` holds where ``m`` is an index of ``e``; under ``Σ_{c∈(1,2,7)}``, with a
      frame of undeclared rank, where the rank reaches 7. The equality the chain replays there was
      established for those values of ``m`` and for no others: the claim says so, and a citation of it lists
      the hypothesis where ``m`` is free and asks it of a sum that binds ``m``.

    A variable the step mentions with no requirement of its own is a fact about that one name. ``whole``: the
    free variables of the running expression before and after the step, when the step was used at a site
    INSIDE it — the replayed equality is then the larger one, and its record is the one the step of a whole
    expression is WRITTEN with (:func:`restated`): what the use carries on and, for a name only the context
    mentions that the use carries NOTHING about, a schema record. A name is a schema only where the equality
    was established for all its values: a name a binder's range lists, whose values the use rests on, has
    the carried hypothesis instead. ``None`` for a step that restates the whole running expression.

    A use the scope check refuses states no claim: collected all the same, it makes the claim no usable
    record (:func:`claim_requirements`).

    The collector is filled in the order of what the use carries (the step's own record, each requirement
    with what its answer rests on), then of the names: the variables the step mentions are a SET, and nothing
    here follows the order a set is walked in (the record of the claim, and the requirements a citation of it
    lists, come out the same in every process)."""
    record = usable(requirements, scope, free) if whole is None else restated(requirements, scope, free, whole)
    if record is None:
        claim["refused"] = True
        return
    stated = claim["stated"]
    for r in record:
        stated[r.var] = stated.get(r.var, ()) + (r,)
    claim["facts"].update(_about_at(requirements, scope, free).difference(r.var for r in requirements))


def claim_requirements(claim: Optional[dict]) -> Optional[Tuple[IndexRequirement, ...]]:
    """THE record of a replayed chain as one equality: the requirements it was established under — those of
    every variable ALL of whose steps state one (the claim holds for every value in their ranges:
    :func:`usable` lets a binder ranging inside them bind it; a position's requirement is about the frame and
    always kept). A variable some step mentions with none has none: the claim is a fact about that one name,
    which a binder would capture. ``None`` when such a one-name variable also carries a HYPOTHESIS (some other
    step assumes it is an index of a frame, or the use of a step under a binder rests on it): the claim then
    holds for one name under a hypothesis about that name, which no step that used the claim could record — a
    requirement on a step reads "for every value" — so the claim is not usable as a recorded equality.
    ``None`` too when a step was collected at a site where it may not be used (:func:`state_claim`)."""
    if claim is None:
        return ()
    stated, facts = claim["stated"], claim["facts"]
    if claim.get("refused"):
        return None
    if any(r.hypothesis for var in facts for r in stated.get(var, ())):
        return None
    return tuple(dict.fromkeys(r for var, asked in stated.items() if var not in facts for r in asked))


def unmeetable(requirements) -> Tuple[Tuple[IndexRequirement, IndexRequirement], ...]:
    """The pairs among ``requirements`` that NO label meets together: two requirements about one name, each
    "an index of a frame", whose index sets are known to have no common position — the positions of one all lie
    below the other's first position (``{0}`` of a frame of rank 1 and base 0 against ``{1, 2}``; against a
    frame of undeclared rank and base 1 too, whose indices start at 1 whatever its rank). A statement closed
    under such a pair holds for no label: vacuously. (Two frames whose ranks leave the question open, and
    every pair with a common position, are not listed.)"""
    by_name: dict = {}
    for r in requirements:
        target = index_range(r.range_)
        if isinstance(target, FrameRange) and r.position is None and r.var.sort == "index":
            by_name.setdefault(r.var, []).append((r, target))
    out = []
    for asked in by_name.values():
        for i, (r1, f1) in enumerate(asked):
            for r2, f2 in asked[i + 1:]:
                if _all_below(f1, f2) or _all_below(f2, f1):
                    out.append((r1, r2))
    return tuple(out)


def _all_below(low: FrameRange, high: FrameRange) -> bool:
    """Do all the positions of ``low`` (its rank declared) lie below the first position of ``high``?"""
    return low.rank is not None and low.index_base + low.rank - 1 < high.index_base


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
    "count",
    "dummy_label",
    "empty",
    "enter_site",
    "explicit_range",
    "explicit_range_text",
    "holds",
    "index_label",
    "index_names",
    "index_range",
    "inherit_site",
    "is_position_text",
    "label_of_text",
    "leave_site",
    "listed_names",
    "member",
    "members",
    "mentioned",
    "mute_claims",
    "name_texts",
    "new_claim",
    "open_claims",
    "refuse_outside",
    "requirements_among",
    "restated",
    "same_set",
    "scope_under",
    "site_scope",
    "state_claim",
    "step_record",
    "subset",
    "substituted_range",
    "unmeetable",
    "usable",
]
