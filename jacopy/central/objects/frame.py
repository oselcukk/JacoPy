"""
Frame ``(e_a)`` and coframe ``(e^a)``.

A **frame** ``(e_a)`` is a local basis of sections of a bundle — the
usual vector-field frame on ``TM``, a local basis of ``E`` for a
general algebroid. The dual **coframe** ``(e^a)`` is the basis of
1-forms satisfying ``e^a(e_b) = ⟨e^a, e_b⟩ = δ^a_b`` (Kronecker).

Implementation:

* :class:`FrameField` — ``e_a``, a
  :class:`~jacopy.central.objects.vector_field.VectorField` (degree 0)
  carrying an index label (displayed ``"e_a"``).
* :class:`CoframeField` — ``e^a``, a
  :class:`~jacopy.central.objects.form.Form` (degree 1) carrying an
  upper index (displayed ``"e^a"``).
* :class:`Frame` / :class:`Coframe` — context objects (like a Bundle);
  they produce the indexed fields and each other's dual. A frame and
  its dual coframe share the same name and bundle.

Duality ``⟨e^a, e_b⟩ = δ^a_b``: the pairing node
(:class:`~jacopy.core.pairing.Pairing`) is built by
:meth:`Frame.pairing`; its *evaluation* to ``δ^a_b`` is an expansion
rule (definition) in the engine layer, alongside d/L.
:func:`kronecker_delta` supplies the scalar directly
(``δ^a_b``; ``1`` for equal labels).
"""

from __future__ import annotations
from jacopy.core.expr import slots_reduce_ex
from jacopy.core.trust import same_bundle as _same_bundle_id

from typing import Any, Optional, Tuple, Union

from jacopy.core.expr import Atom, Expr, One, Symbol
from jacopy.core.index import DEFAULT_INDEX_BASE, FrameRange, index_label, label_of_text, refuse_outside
from jacopy.core.pairing import Pairing
from jacopy.central.objects.bundle import Bundle, TM
from jacopy.central.objects.form import Form
from jacopy.central.objects.vector_field import VectorField

class FrameIndex(Atom):
    """A frame-index ATOM — the bound dummy of an
    :class:`~jacopy.core.indexed_sum.IndexedSum` over frame labels
    and the target of index substitution.

    Index substitution is NAME-BASED: indexed atoms (frame fields,
    coefficients, deltas) store their indices as strings; their
    ``substitute_atom`` overrides rename a slot whose string equals
    the dummy's name. ``FrameIndex`` therefore never needs to be
    STORED inside those atoms — it exists as the binder and as the
    substitution carrier. Binding is the library's, not the caller's:
    :mod:`jacopy.core.binding` α-renames a binder before a substitution
    or a push-in would capture a free label, and a label starting with
    the reserved marker prefix ``"\x00"`` is refused.
    """

    __slots__ = ("_index_name", "_kind")

    #: binding contract (jacopy.core.binding): a frame index binds a string label
    binds_index_label = True

    def __init__(self, name: str, kind: str = "bound") -> None:
        from jacopy.core.binding import check_label

        if not isinstance(name, str) or not name:
            raise ValueError("FrameIndex name must be a non-empty str")
        self._index_name = check_label(label_of_text(name).text)
        self._kind = kind

    @property
    def name(self) -> str:
        return self._index_name

    @property
    def kind(self) -> str:
        return self._kind

    def _key(self) -> Any:
        return ("frame-index", self._index_name)

    def _restored(self) -> None:
        # the constructor's judgment of the saved label (THE reader of a label's text, the reserved prefix)
        from jacopy.core.binding import check_label

        check_label(label_of_text(self._index_name).text)

    def _repr_inner(self) -> str:
        return self._index_name


IndexLike = Union[str, int, FrameIndex]


def _index_str(index: IndexLike) -> str:
    """The canonical text of the label ``index`` names (THE label
    constructor, :func:`jacopy.core.index.index_label`: ``1``, ``"1"`` and
    ``Integer(1)`` are one label; a value that is no label is refused)."""
    from jacopy.core.binding import check_label

    return check_label(index_label(index).text)


def _index_base(index_base) -> int:
    """A frame's declared first position (default
    :data:`~jacopy.core.index.DEFAULT_INDEX_BASE`)."""
    if index_base is None:
        return DEFAULT_INDEX_BASE
    if type(index_base) is not int or index_base < 0:
        raise ValueError("index_base is a non-negative int (the frame's first position)")
    return index_base


#: the first position of a frame saved before frames declared one: those versions counted positions from 0
SAVED_WITHOUT_INDEX_BASE = 0


def stored_index_base(node) -> int:
    """The index base a frame, a frame field or a frame coefficient
    stores. An object restored from a pickle written before frames declared
    a base has none: it reads as the base its writer meant
    (:data:`SAVED_WITHOUT_INDEX_BASE`), so its integer indices keep their
    meaning — and it is another frame than today's default one of the same
    name, never silently re-read under the new default."""
    try:
        return node._index_base
    except AttributeError:
        return SAVED_WITHOUT_INDEX_BASE


def restored_on_frame(node) -> None:
    """THE restoration judgment of a node that carries indices of a frame
    (its ``_restored``): the construction check, asked of the saved fields."""
    fid = frame_identity_of(node)
    if fid is not None:
        check_frame_indices(fid[0], fid[1], fid[2], node.index_names, type(node).__name__)


def check_frame_indices(frame_name: str, bundle, index_base: int, labels, what: str) -> None:
    """THE construction check of a node that carries indices of a frame: a
    position the frame does not have is refused
    (:func:`jacopy.core.index.refuse_outside`: a frame of declared rank
    holds ``index_base … index_base+rank−1``; a frame of undeclared rank
    holds no position below its ``index_base``; a name passes, and so does a
    position from the base on of a frame of undeclared rank)."""
    if bundle is None:
        return
    fr = None
    for text in labels:
        label = label_of_text(text)
        if label.is_position:
            if fr is None:
                fr = Frame(frame_name, bundle=bundle, index_base=index_base)
            refuse_outside(label, fr, what)


#: Public name of :func:`_index_str` — the string name of a frame index
#: (used across packages and by the example notebooks). Same function
#: object; the private name stays.
frame_index_str = _index_str


def substituted_index_names(
    names: Tuple[str, ...], dummy: Expr, target: Expr
) -> Optional[Tuple[str, ...]]:
    """Rename occurrences of a :class:`FrameIndex` dummy in a tuple of
    index-name slots; ``None`` when nothing changes (or when the
    substitution is not an index renaming). The dummy is a NAME: a
    position is a constant, not an occurrence of a variable, and nothing is
    substituted for it (one reading with
    :func:`jacopy.core.binding.free_vars` and
    :func:`jacopy.core.binding.substitute`)."""
    from jacopy.core.index import name_texts

    if not isinstance(dummy, FrameIndex) or not isinstance(
        target, FrameIndex
    ):
        return None
    if dummy.name not in name_texts(names):
        return None
    return tuple(
        target.name if n == dummy.name else n for n in names
    )


class FrameField(VectorField):
    """``e_a`` — the section of index ``a`` of the frame ``e`` (degree 0).
    Its identity is its ORIGIN: the frame's identity fields (name, bundle,
    index base) and the index. The name ``e_a`` joins the two and only
    displays them (``e`` with index ``1_2`` and ``e_1`` with index ``2``
    both print ``e_1_2`` and are two sections)."""

    __slots__ = ("_frame_name", "_index", "_index_base")

    #: the joined display name is not the identity; (frame, index) is
    display_name_is_identity = False

    def __init__(
        self,
        frame_name: str,
        index: IndexLike,
        *,
        bundle: Optional[Bundle] = None,
        index_base: Optional[int] = None,
    ) -> None:
        idx = _index_str(index)
        super().__init__(f"{frame_name}_{idx}", bundle=bundle, degree=0)
        self._frame_name = frame_name
        self._index = idx
        self._index_base = _index_base(index_base)
        check_frame_indices(frame_name, self.bundle, self._index_base, (idx,), f"frame field {frame_name}_{idx}")

    @property
    def index(self) -> str:
        return self._index

    @property
    def base_name(self) -> str:
        """The owning frame's name (``"e"`` for ``e_a``)."""
        return self._frame_name

    @property
    def index_base(self) -> int:
        """The owning frame's declared first position."""
        return stored_index_base(self)

    def _key(self) -> Any:
        return (self._frame_name, self._index, self._degree, self._bundle, stored_index_base(self))

    def _restored(self) -> None:
        restored_on_frame(self)

    @property
    def index_names(self) -> Tuple[str, ...]:
        return (self._index,)

    def substitute_atom(self, dummy: Expr, target: Expr) -> Expr:
        if self == dummy:
            return target
        renamed = substituted_index_names(
            (self._index,), dummy, target
        )
        if renamed is None:
            return self
        return FrameField(self.base_name, renamed[0], bundle=self.bundle, index_base=self.index_base)


class CoframeField(Form):
    """``e^a`` — the 1-form of index ``a`` of the coframe ``e`` (degree 1).
    Its identity is its origin, (coframe, index), as for :class:`FrameField`."""

    __slots__ = ("_frame_name", "_index", "_index_base")

    #: the joined display name is not the identity; (coframe, index) is
    display_name_is_identity = False

    def __init__(
        self,
        coframe_name: str,
        index: IndexLike,
        *,
        bundle: Optional[Bundle] = None,
        index_base: Optional[int] = None,
    ) -> None:
        idx = _index_str(index)
        super().__init__(f"{coframe_name}^{idx}", degree=1, bundle=bundle)
        self._frame_name = coframe_name
        self._index = idx
        self._index_base = _index_base(index_base)
        check_frame_indices(coframe_name, self.bundle, self._index_base, (idx,), f"coframe field {coframe_name}^{idx}")

    @property
    def index(self) -> str:
        return self._index

    @property
    def base_name(self) -> str:
        """The owning coframe's name (``"e"`` for ``e^a``)."""
        return self._frame_name

    @property
    def index_base(self) -> int:
        """The owning coframe's declared first position."""
        return stored_index_base(self)

    def _key(self) -> Any:
        return (self._frame_name, self._index, self._degree, self._bundle, stored_index_base(self))

    def _restored(self) -> None:
        restored_on_frame(self)

    @property
    def index_names(self) -> Tuple[str, ...]:
        return (self._index,)

    def substitute_atom(self, dummy: Expr, target: Expr) -> Expr:
        if self == dummy:
            return target
        renamed = substituted_index_names(
            (self._index,), dummy, target
        )
        if renamed is None:
            return self
        return CoframeField(self.base_name, renamed[0], bundle=self.bundle, index_base=self.index_base)


def frame_identity_of(node) -> Optional[Tuple[str, Bundle, int]]:
    """``(frame name, bundle, index base)`` a node records about the frame
    it belongs to: a frame / coframe field, or a frame coefficient exposing
    ``frame_identity`` (Γ, ω, γ̃ …); ``None`` for anything else (no frame
    identity: default reject)."""
    if isinstance(node, (FrameField, CoframeField)):
        return (node.base_name, node.bundle, node.index_base)
    fid = getattr(node, "frame_identity", None) if isinstance(node, Expr) else None
    if (isinstance(fid, tuple) and len(fid) == 3 and isinstance(fid[0], str) and isinstance(fid[1], Bundle)
            and type(fid[2]) is int):
        return fid
    return None


def frame_of(node) -> Optional["Frame"]:
    """THE frame a node belongs to (its recorded
    :func:`frame_identity_of`: name, bundle and index base), or ``None``."""
    fid = frame_identity_of(node)
    return None if fid is None else Frame(fid[0], bundle=fid[1], index_base=fid[2])


def _same_frame(name: str, bundle: Bundle, index_base: int, node) -> bool:
    from jacopy.core.order import same_identity  # THE identity-fields core

    fid = frame_identity_of(node)
    return fid is not None and same_identity((name, bundle, index_base), fid)


class _FrameContext(FrameRange):
    """What :class:`Frame` and :class:`Coframe` share: the identity fields
    (name, bundle, index base) and their restoration."""

    __slots__ = ("_name", "_bundle", "_index_base")
    __reduce_ex__ = slots_reduce_ex  # every pickle protocol (review K-65)

    def __init__(self, name: str = "e", *, bundle: Optional[Bundle] = None, index_base: Optional[int] = None) -> None:
        if not isinstance(name, str) or not name:
            raise ValueError(f"{type(self).__name__} name must be a non-empty str")
        if bundle is not None and not isinstance(bundle, Bundle):
            raise TypeError("bundle must be a Bundle instance")
        self._name = name
        self._bundle = bundle if bundle is not None else TM
        self._index_base = _index_base(index_base)

    @property
    def name(self) -> str:
        return self._name

    @property
    def bundle(self) -> Bundle:
        return self._bundle

    @property
    def index_base(self) -> int:
        """The first position of the frame: its indices are the positions
        ``index_base … index_base+rank−1`` (declared with
        ``frame(..., index_base=…)``; default
        :data:`~jacopy.core.index.DEFAULT_INDEX_BASE`)."""
        return stored_index_base(self)

    def _key(self):
        """Value identity (the structural order encodes ranges by it)."""
        return (self._name, self._bundle, self.index_base)

    def _same(self, other: "_FrameContext") -> bool:
        from jacopy.core.order import same_identity  # THE identity-fields core

        return same_identity(self._key(), other._key())

    def __repr__(self) -> str:
        base = "" if self.index_base == DEFAULT_INDEX_BASE else f", index_base={self.index_base}"
        return f"{type(self).__name__}({self._name!r}, bundle={self._bundle!r}{base})"


class Coframe(_FrameContext):
    """``(e^a)`` — the dual 1-form basis of a frame."""

    __slots__ = ()
    #: a requirement or a refusal about a coframe's indices says "coframe" (jacopy.core.index.FrameRange.describe)
    noun = "coframe"

    def field(self, index: IndexLike) -> CoframeField:
        """``e^a`` — the coframe 1-form with the given upper index."""
        return CoframeField(self._name, index, bundle=self._bundle, index_base=self.index_base)

    def fields(self, indices: str) -> Tuple[CoframeField, ...]:
        """``e^a, e^b, …`` for whitespace-separated indices."""
        parts = tuple(indices.split())
        if not parts:
            raise ValueError("at least one index is required")
        return tuple(self.field(i) for i in parts)

    def dual(self) -> "Frame":
        """The dual frame ``(e_a)`` of this coframe (same name, bundle and index base)."""
        return Frame(self._name, bundle=self._bundle, index_base=self.index_base)

    def owns(self, node) -> bool:
        """THE coframe identity test: ``node`` is a field ``e^a`` OF THIS
        coframe — its name, bundle AND index base (a same-named coframe of
        another bundle is another coframe; the name alone never decides)."""
        return isinstance(node, CoframeField) and _same_frame(self._name, self._bundle, self.index_base, node)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Coframe) and self._same(other)

    def __hash__(self) -> int:
        return hash(("coframe", self._name, self._bundle, self.index_base))


class Frame(_FrameContext):
    """``(e_a)`` — a local basis of sections of a bundle.

    A context object (not an Expr). Produces the indexed frame fields
    (:meth:`field`) and the dual coframe (:meth:`dual`). Its indices are
    the positions ``index_base … index_base+rank−1`` (``index_base``
    defaults to 1; the rank is the bundle's ``dim``).
    """

    __slots__ = ()

    def field(self, index: IndexLike) -> FrameField:
        """``e_a`` — the frame section with the given lower index."""
        return FrameField(self._name, index, bundle=self._bundle, index_base=self.index_base)

    def fields(self, indices: str) -> Tuple[FrameField, ...]:
        """``e_a, e_b, …`` for whitespace-separated indices."""
        parts = tuple(indices.split())
        if not parts:
            raise ValueError("at least one index is required")
        return tuple(self.field(i) for i in parts)

    def dual(self) -> Coframe:
        """The dual coframe ``(e^a)`` (same name, bundle and index base)."""
        return Coframe(self._name, bundle=self._bundle, index_base=self.index_base)

    def owns(self, node) -> bool:
        """THE frame identity test: ``node`` is a field ``e_a`` OF THIS
        frame, or a frame coefficient (Γ, ω, γ̃ …) recorded on it — the
        frame's name, bundle AND index base (K-SAG phase 2.5 lane K: the
        name alone never identifies a frame)."""
        if isinstance(node, CoframeField):
            return False
        return _same_frame(self._name, self._bundle, self.index_base, node)

    def pairing(self, upper: IndexLike, lower: IndexLike) -> Pairing:
        """``⟨e^a, e_b⟩`` — the duality pairing node.

        Its evaluation to ``δ^a_b`` is an engine expansion
        rule; for the scalar use :func:`kronecker_delta`.
        """
        return Pairing(self.dual().field(upper), self.field(lower))

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Frame) and self._same(other)

    def __hash__(self) -> int:
        return hash(("frame", self._name, self._bundle, self.index_base))


def frame(name: str = "e", *, bundle: Optional[Bundle] = None, index_base: Optional[int] = None) -> Frame:
    """Create a local frame ``(e_a)``. ``index_base`` declares its first
    position (default 1): on a bundle of rank ``n`` its indices are
    ``index_base … index_base+n−1``, and a position outside them is
    refused where a field or a component of the frame is built."""
    return Frame(name, bundle=bundle, index_base=index_base)


def coframe(name: str = "e", *, bundle: Optional[Bundle] = None, index_base: Optional[int] = None) -> Coframe:
    """Create a local coframe ``(e^a)`` (``index_base`` as for :func:`frame`)."""
    return Coframe(name, bundle=bundle, index_base=index_base)


class KroneckerDelta(Atom):
    """``δ^a_b`` — the Kronecker delta atom (a *constant* scalar).

    Degree 0 and ``is_constant = True``: every derivation annihilates
    it (``X(δ^a_b) = 0``), which :mod:`jacopy.algorithms.product_rule`
    honours via the ``is_constant`` protocol. This is what makes frame
    identities like ``de^c(e_a, e_b) = −γ^c_ab`` close — the
    ``e_a(δ^c_b)`` terms of the Palais unroll must die.

    ``δ^a_b = [a = b]`` is the delta of the UNORDERED pair of its labels:
    ``δ^a_b`` and ``δ^b_a`` are ONE object (equal, one hash, one key). Each
    is shown as it was written; no rule turns one into the other and no
    proof step states their equality.
    """

    __slots__ = ("_upper", "_lower")

    #: Constant-function marker (see product_rule): D(δ^a_b) = 0.
    is_constant = True

    def __init__(self, upper: IndexLike, lower: IndexLike) -> None:
        self._upper = _index_str(upper)
        self._lower = _index_str(lower)

    @property
    def upper(self) -> str:
        return self._upper

    @property
    def lower(self) -> str:
        return self._lower

    @property
    def degree(self):
        from jacopy.core.symbolic_degree import Degree

        return Degree.const(0)

    def _key(self):
        # the unordered pair of the two labels (a label's stored text is canonical: one text per label)
        return tuple(sorted((self._upper, self._lower)))

    def _restored(self) -> None:
        # the constructor's judgment of the two saved labels (THE reader of a label's text)
        for text in (self._upper, self._lower):
            _index_str(text)

    def _repr_inner(self) -> str:
        return f"δ^{self._upper}_{self._lower}"

    @property
    def index_names(self) -> Tuple[str, ...]:
        return (self._upper, self._lower)

    def substitute_atom(self, dummy: Expr, target: Expr) -> Expr:
        if self == dummy:
            return target
        renamed = substituted_index_names(
            (self._upper, self._lower), dummy, target
        )
        if renamed is None:
            return self
        if self._upper == self._lower:
            # the atom built past the constructor (``KroneckerDelta(a, a)``) renamed: the same atom of the
            # new name, not its value (a renaming of a bound name must give the site it renames)
            return KroneckerDelta(renamed[0], renamed[1])
        return kronecker_delta(renamed[0], renamed[1])


def frame_sum(fr: "Frame", label: IndexLike, body: Expr) -> Expr:
    """``Σ_label body`` over the frame ``fr`` — the public way to build
    an index sum whose dummy binds the index LABEL ``label`` (every
    ``e_label``, ``e^label``, ``δ^label_b`` … in ``body``)."""
    from jacopy.core.indexed_sum import IndexedSum

    if not isinstance(fr, (Frame, Coframe)):
        raise TypeError("frame_sum expects a Frame or Coframe")
    if not isinstance(body, Expr):
        raise TypeError("frame_sum body must be an Expr")
    return IndexedSum(FrameIndex(_index_str(label)), fr, body)


def kronecker_delta(upper: IndexLike, lower: IndexLike) -> Expr:
    """``δ^a_b`` — the Kronecker delta (a degree-0 constant scalar).

    Equal index labels give ``1`` (:data:`~jacopy.core.expr.One`);
    distinct labels give the :class:`KroneckerDelta` atom. Distinct
    *abstract* labels stay symbolic because ``a`` and ``b`` might
    still name the same index.

    Note: labels here denote **fixed** indices — equal labels mean the
    same single index, so ``δ^a_a = 1``. This is *not* the
    Einstein-summed trace (``δ^a_a = n`` under summation); summed
    traces belong to the frame-component layer.
    """
    a = _index_str(upper)
    b = _index_str(lower)
    if a == b:
        return One
    return KroneckerDelta(a, b)
