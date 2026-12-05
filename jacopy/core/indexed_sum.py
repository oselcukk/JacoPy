r"""
Indexed sum :math:`\Sigma_d \, \mathrm{body}`.

A :class:`IndexedSum` is a bound-index summation over a discrete range
, the structural shape behind every "sum over frame indices" appearing
in the library. The dummy is an :class:`Atom` (typically a
:class:`~jacopy.calculus.local_frame.FrameIndex` with kind ``"bound"``);
the range is an opaque domain object (typically a
:class:`~jacopy.calculus.local_frame.LocalFrame`); the body is any
:class:`Expr` referring to the dummy via the standard
``substitute_atom`` protocol.

Binding is defined ONCE, in :mod:`jacopy.core.binding`; this class
only stores the binder and delegates to it:

1. **α-equivalence as ``==``**. Two :class:`IndexedSum`'s are equal
   when their ranges match and their bodies agree up to a renaming of
   the bound variable. The identity key is the nameless (de Bruijn)
   structural key :func:`jacopy.core.binding.canonical_binder_key`
   (= :func:`jacopy.core.order.structural_key`): no sentinel name a
   user atom could spell, slots and references of every node are
   keyed in scope.
2. **Capture-avoiding substitution.** :meth:`substitute_atom` is
   :func:`jacopy.core.binding.substitute` (a binder whose dummy occurs
   free in the value is α-renamed first); :meth:`with_dummy` refuses a
   capturing rename (:class:`~jacopy.errors.BinderCaptureError`).
3. **No engine semantics here.** Σ-distribute, Wedge/Pairing pull-out,
   Kronecker contraction, and frame decomposition live in the rule
   modules.

The range is an identity value: hashable, with its own ``==``; an
unhashable range is refused (two ranges are never identified by their
repr text). Its typed reading is :func:`jacopy.core.index.index_range`:
``None`` (the unrestricted range), a frame or coframe (its bundle's
rank and its declared index base), an explicit set of labels (a tuple
or frozenset, stored as the canonical values of its labels: an element
that is no label and a repeated label are refused here), or an opaque
object. A name an explicit range lists is an occurrence of that variable
(:func:`jacopy.core.index.listed_names`): the range stands OUTSIDE the
sum's own binder, so the name is bound by an enclosing sum or free, and
:mod:`jacopy.core.binding` counts, renames and substitutes it like any
other occurrence. The dummy of an index sum is a NAME: an integer label
is a constant (:func:`jacopy.core.index.dummy_label`).
"""

from __future__ import annotations

from typing import Any, Tuple

from jacopy.core.expr import Atom, Expr


# --------------------------------------------------------------------- #
# IndexedSum                                                            #
# --------------------------------------------------------------------- #


class IndexedSum(Expr):
    r"""Bound-index summation :math:`\Sigma_d \, \mathrm{body}`."""

    __slots__ = ("_dummy", "_range", "_body", "_canon")

    def __init__(self, dummy: Atom, range_: Any, body: Expr) -> None:
        from jacopy.core.binding import range_key
        from jacopy.core.index import dummy_label, explicit_range

        if not isinstance(dummy, Atom):
            raise TypeError(
                "IndexedSum dummy must be an Atom (typically a FrameIndex)"
            )
        if not isinstance(body, Expr):
            raise TypeError("IndexedSum body must be an Expr")
        range_key(range_)  # an unhashable range is refused (no repr identity)
        # THE typed reading of the two things a sum binds over (jacopy.core.index): the dummy of an index sum is a
        # NAME (a position is a constant); an explicit range is the set of labels its elements name, an element
        # that is no label and a repeated label refused (a Python range of positions is the tuple of them)
        dummy_label(dummy)
        range_ = explicit_range(range_)
        self._dummy = dummy
        self._range = range_
        self._body = body
        self._canon = None

    def __reduce__(self):
        # the cached key is process-local (caller classes key by serial):
        # never pickled, recomputed on demand
        return (type(self), (self._dummy, self._range, self._body))

    # ---- accessors -------------------------------------------------- #

    @property
    def dummy(self) -> Atom:
        return self._dummy

    @property
    def range_(self) -> Any:
        return self._range

    @property
    def body(self) -> Expr:
        return self._body

    # ---- Expr protocol --------------------------------------------- #

    @property
    def children(self) -> Tuple[Expr, ...]:
        # Body is the only Expr child. The dummy is structural metadata
        #, exposing it as a child would leak the binder into every
        # generic walk and break shadowing semantics.
        return (self._body,)

    def _rebuild(self, new_children: Tuple[Expr, ...]) -> "IndexedSum":
        from jacopy.core.fields import rebuilt_as  # noqa: WPS433 - THE class-keeping rebuild

        if len(new_children) != 1:
            raise ValueError(
                "IndexedSum._rebuild expects exactly one child (the body)"
            )
        return rebuilt_as(self, IndexedSum(self._dummy, self._range, new_children[0]))

    def _key(self) -> Any:
        # THE α-canonical key (jacopy.core.binding): nameless, scoped
        canon = self._canon
        if canon is None:
            from jacopy.core.binding import canonical_binder_key

            canon = canonical_binder_key(self)
            self._canon = canon
        return canon

    def _repr_inner(self) -> str:
        return (
            f"Σ_{self._dummy._repr_inner()}{self._range_repr_suffix()} "
            f"{self._body._repr_inner()}"
        )

    def _range_repr_suffix(self) -> str:
        if self._range is None:
            return ""
        name = getattr(self._range, "name", None)
        if name is not None:
            return f"∈{name}"
        shown = explicit_range_text(self._range)
        return f"∈{shown}" if shown is not None else ""

    # ---- substitution + α-renaming (jacopy.core.binding) ------------ #

    def substitute_atom(self, dummy: Expr, target: Expr) -> Expr:
        """Capture-avoiding ``self[dummy := target]``
        (:func:`jacopy.core.binding.substitute`): the bound variable
        shadows ``dummy``; a dummy that occurs free in ``target`` is
        α-renamed first."""
        if self == dummy:
            return target
        if not isinstance(dummy, Atom):
            from jacopy.core.binding import substitute_pattern

            return substitute_pattern(self, dummy, target)
        from jacopy.core.binding import substitute

        return substitute(self, dummy, target)

    def with_dummy(self, new_dummy: Atom) -> "IndexedSum":
        """The α-equivalent :class:`IndexedSum` using ``new_dummy``;
        :class:`~jacopy.errors.BinderCaptureError` when ``new_dummy``
        occurs free in the body (the rename would capture it) or is of
        another sort (:func:`jacopy.core.binding.rename_binder`)."""
        from jacopy.core.fields import rebuilt_as  # noqa: WPS433 - THE class-keeping rebuild

        if not isinstance(new_dummy, Atom):
            raise TypeError("new_dummy must be an Atom")
        from jacopy.core.binding import rename_binder

        return rebuilt_as(self, rename_binder(self, new_dummy))

    def substitute_dummy_with(self, target: Expr) -> Expr:
        """Return ``body[dummy ↦ target]`` (capture-avoiding;
        :func:`jacopy.core.binding.instantiate_binder`).

        Used by the Kronecker-contraction rewrite, once the engine
        decides ``Σ_b δ(a, b) · f(b) → f(a)``, it asks for the body
        with the dummy replaced by the contracting free index.
        """
        if not isinstance(target, Expr):
            raise TypeError("target must be an Expr")
        from jacopy.core.binding import instantiate_binder

        return instantiate_binder(self, target)


# --------------------------------------------------------------------- #
# Functional constructor                                                #
# --------------------------------------------------------------------- #


def indexed_sum(dummy: Atom, range_: Any, body: Expr) -> IndexedSum:
    """Functional constructor mirroring ``multi_eval`` / ``pairing``."""
    return IndexedSum(dummy, range_, body)


def explicit_range_text(range_: Any):
    """The display of an EXPLICIT range — a tuple ``(1,2)``, a frozenset
    ``{1,2}`` — or ``None`` for any other range
    (:func:`jacopy.core.index.explicit_range_text`, the typed reading)."""
    from jacopy.core.index import explicit_range_text as shown

    return shown(range_)


# --------------------------------------------------------------------- #
# dummy-in predicate                                                     #
# --------------------------------------------------------------------- #


def dummy_in(expr: Expr, dummy: Atom) -> bool:
    """True when ``dummy`` occurs FREE in ``expr``
    (:func:`jacopy.core.binding.occurs_free`): an inner binder of the
    same variable shadows it; an index-binding dummy (a frame index)
    stands for its label, wherever an indexed atom carries it; a
    Symbol dummy is never an index label."""
    if not isinstance(dummy, Atom):
        raise TypeError("dummy must be an Atom")
    from jacopy.core.binding import occurs_free

    return occurs_free(dummy, expr)
