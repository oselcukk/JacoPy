"""
Anholonomy coefficients ``γ^c_ab`` of the Lie bracket on a frame
and the frame writing of the bracket properties.

A frame ``(e_a)`` is generally *anholonomic*: its brackets do not
vanish but decompose back over the frame,

    [e_a, e_b] = γ^c_{ab} e_c        (sum over c).

**Canonical definition (coefficient extraction).** Rather than the
summed decomposition, the definitional content encoded here is the
coefficient itself:

    γ^c_{ab} := ⟨e^c, [e_a, e_b]⟩,

i.e. pairing the bracket against the dual coframe — which is how
components are always extracted, needs no sum over the bundle
dimension, and works for symbolic dimension. The rule
:class:`FrameBracketCoefficientDefinition` rewrites that pairing to
the :class:`AnholonomyCoefficient` scalar atom. The summed
decomposition (an :class:`~jacopy.core.indexed_sum.IndexedSum` over
``c``) is the component-layer view and lives with the metric-affine
frame components.

**Canonical index order.** ``γ^c_{aa} = 0``, and ``γ^c_{ab}`` with its
two lower labels out of order is normalized to ``−γ^c_{ba}``. This bakes
in bracket antisymmetry — a *theorem* — as a canonical form;
:func:`prove_gamma_antisymmetry` exhibits the mechanical proof that
sanctions it. The order the constructor writes is read from the STRUCTURE
only (:func:`jacopy.core.binding.out_of_order`, THE order judgment of
:mod:`jacopy.core.order` read where the coefficient is built): two
positions are constants and stand in order, and a label a sum of the site
binds is read by its binding position, never by its name, so
``Σ_a γ^t_{ab}`` and ``Σ_z γ^t_{zb}`` are one written form. A name no sum
binds is never compared by its text: ``γ^c_{ba}`` with two such names is the
atom the caller named, not ``−γ^c_{ab}`` (two writings of one statement
that differ only in their names are one object up to the renaming, and get
one verdict; K-SAG F26 round 10f). The value ``0`` is the coefficient's
own: no atom with two equal lower labels exists, whoever builds it (the
factory, the open class, a substitution). The order is a normal form: the
coefficient declares its slot symmetry
(:meth:`AnholonomyCoefficient.slot_symmetry`), and the simplifier's
slot-order pass puts an atom in order where it stands, free names included
(:func:`jacopy.algorithms.normalize_alternating.normalize_alternating`).

**Holonomic frames.** A coordinate frame has ``[∂_i, ∂_j] = 0``;
declaring a frame holonomic registers
:class:`HolonomicFrameDefinition`, which rewrites its frame brackets
to zero (so every ``γ`` collapses).
"""

from __future__ import annotations
from jacopy.core.trust import same_bundle as _same_bundle_id

from typing import Any, Optional, Tuple

from jacopy.algebra.lie_bracket_vf import LieBracketVF
from jacopy.core.expr import Atom, Expr, Integer, Neg, Sum
from jacopy.core.multi_eval import MultiEval
from jacopy.core.pairing import Pairing, pairing_roles
from jacopy.core.registry import PropertyRegistry
from jacopy.core.symbolic_degree import Degree
from jacopy.proof.chain import ProofChain
from jacopy.proof.expansion import Definition
from jacopy.proof.strategies import ExpandAndSimplify
from jacopy.central.objects.frame import (
    CoframeField,
    Frame,
    FrameField,
    FrameIndex,
    IndexLike,
    frame_index_str,
    frame_of,
)
from jacopy.central.tangent.exterior import d
from jacopy.central.tangent.lie_bracket import lie_bracket
from jacopy.proof.result import ProofResult, prove as _kernel_prove, prover


class AnholonomyCoefficient(Atom):
    """``γ^c_ab`` — an anholonomy (structure) coefficient.

    A genuine **function** on the base (degree 0, *not* constant):
    derivations act on it nontrivially — ``e_d(γ^c_ab)`` terms are what
    the frame Jacobi identity is made of.

    Two equal lower labels are the value ``0``: the class call gives it, as
    the factory :func:`anholonomy_coefficient` and a substitution do, so no
    atom ``γ^1_11`` exists (its inverse would close under "γ^1_11 is
    nonzero"). Any other pair of labels is the atom the caller names.
    """

    __slots__ = ("_frame_name", "_upper", "_first", "_second", "_bundle", "_index_base")

    def __new__(cls, frame_name=None, upper=None, first=None, second=None, *, bundle=None, index_base=None):
        # THE value of two equal lower labels (:func:`_canonical`), for the open class too. The restoration of
        # a saved node builds the instance with no argument (``_restored`` then asks the same question)
        if first is not None and second is not None and frame_index_str(first) == frame_index_str(second):
            return Integer(0)
        return super().__new__(cls)

    def __init__(
        self, frame_name: str, upper: str, first: str, second: str, *, bundle=None, index_base=None
    ) -> None:
        from jacopy.central.objects.bundle import TM, Bundle
        from jacopy.central.objects.frame import _index_base, check_frame_indices

        if bundle is not None and not isinstance(bundle, Bundle):
            raise TypeError("bundle must be a Bundle instance")
        self._frame_name = frame_name
        self._upper = frame_index_str(upper)
        self._first = frame_index_str(first)
        self._second = frame_index_str(second)
        # the FRAME is (name, bundle, index base) (K-SAG 2.5 lane K): γ of a
        # same-named frame on another bundle is another coefficient. The
        # default is TM (the default of Frame); library constructors always
        # pass it.
        self._bundle = bundle if bundle is not None else TM
        self._index_base = _index_base(index_base)
        check_frame_indices(frame_name, self._bundle, self._index_base, self.index_names, "anholonomy coefficient")

    @property
    def frame_name(self) -> str:
        return self._frame_name

    @property
    def bundle(self):
        """The frame's bundle (identity; default TM)."""
        return self._bundle

    @property
    def frame_identity(self):
        """``(frame name, bundle, index base)`` — read by :meth:`Frame.owns`."""
        from jacopy.central.objects.frame import stored_index_base

        return (self._frame_name, self._bundle, stored_index_base(self))

    @property
    def upper(self) -> str:
        return self._upper

    @property
    def lower(self) -> Tuple[str, str]:
        return (self._first, self._second)

    @property
    def degree(self) -> Degree:
        return Degree.const(0)

    def _key(self) -> Any:
        from jacopy.central.objects.frame import stored_index_base

        return (self._frame_name, self._upper, self._first, self._second, self._bundle, stored_index_base(self))

    def _repr_inner(self) -> str:
        # Include the frame name for non-default frames so two frames'
        # coefficients stay distinguishable on screen (identity was
        # always distinct; this is display-only).
        if self._frame_name == "e":
            return f"γ^{self._upper}_{self._first}{self._second}"
        return (
            f"γ({self._frame_name})^{self._upper}"
            f"_{self._first}{self._second}"
        )

    def _restored(self) -> None:
        from jacopy.central.objects.frame import restored_on_frame
        from jacopy.errors import JacoPyValueError

        restored_on_frame(self)
        if self._first == self._second:
            raise JacoPyValueError(
                f"an anholonomy coefficient with two equal lower labels ({self._first!r}) is the value 0: "
                "no atom is restored with them"
            )

    @property
    def index_names(self) -> Tuple[str, ...]:
        return (self._upper, self._first, self._second)

    def slot_symmetry(self, registry=None):
        """THE slot-symmetry declaration (:mod:`jacopy.core.symmetry`): ``γ^c_ab`` is alternating in its two
        lower labels (bracket antisymmetry, :func:`prove_gamma_antisymmetry`). The items are the two labels as
        index atoms, so the canonical slot order is THE order judgment's, read where the atom stands. (An atom
        of the key encoder's own, with a nameless marker for a label, is no object to reorder: no view.)"""
        from jacopy.core.binding import marker_level
        from jacopy.core.symmetry import SlotSymmetry, SymmetryView

        if marker_level(self._first) is not None or marker_level(self._second) is not None:
            return None
        return SymmetryView(
            SlotSymmetry("alternating", 2), (FrameIndex(self._first), FrameIndex(self._second)),
            lambda items: AnholonomyCoefficient(self._frame_name, self._upper, items[0].name, items[1].name,
                                                bundle=self._bundle, index_base=self._index_base))

    def substitute_atom(self, dummy: Expr, target: Expr) -> Expr:
        """``self[dummy := target]`` for an index dummy: the object :func:`_canonical` builds from the new
        labels, as the factory does. Two equal lower labels are the value 0: no atom ``γ^1_11`` exists. A
        POSITION put for a name is an instance, with the constructor's sign and order. A name (or the key
        encoder's marker) put for a name renames a variable, which stands where it stood: the labels keep
        their slots, and the slot-order pass orders them where the atom stands."""
        from jacopy.central.objects.frame import substituted_index_names
        from jacopy.core.index import is_position_text

        if self == dummy:
            return target
        renamed = substituted_index_names(
            self.index_names, dummy, target
        )
        if renamed is None:
            return self
        upper, first, second = renamed
        return _canonical(self._frame_name, upper, first, second, self._bundle, self._index_base,
                          as_written=not is_position_text(target.name))


def _canonical(frame_name: str, c: str, a: str, b: str, bundle, index_base, *, as_written: bool = False) -> Expr:
    """THE canonical form of ``γ^c_ab`` from its labels, the one place the factory, the open class and a
    substitution read it: ``0`` for two equal lower labels; ``−γ^c_ba`` when the two labels stand out of the
    order the STRUCTURE gives them where the coefficient is built (:func:`jacopy.core.binding.out_of_order`: two
    positions, a label a binder of the site binds — never the text of a name no binder binds); else the atom
    ``γ^c_ab``. ``as_written``: a variable is being renamed, and stands where it stood (only the value 0 is
    read)."""
    from jacopy.core.binding import out_of_order

    if a == b:
        return Integer(0)
    if not as_written and out_of_order(FrameIndex(a), FrameIndex(b)):
        return Neg(AnholonomyCoefficient(frame_name, c, b, a, bundle=bundle, index_base=index_base))
    return AnholonomyCoefficient(frame_name, c, a, b, bundle=bundle, index_base=index_base)


def anholonomy_coefficient(
    fr: Frame, upper: IndexLike, first: IndexLike, second: IndexLike
) -> Expr:
    """``γ^c_ab`` in canonical form.

    ``a == b`` gives ``0``; two labels the structure puts the other way
    round (module docstring: two positions, ``γ^c_{21}``; a label a sum of
    the site binds) give ``−γ^c_{ba}`` — the antisymmetry inherited from
    the bracket (theorem-backed canonical form; see
    :func:`prove_gamma_antisymmetry`). A pair that holds a name no sum
    binds is the atom as named: ``γ^c_{ba}`` is not rewritten to
    ``−γ^c_{ab}`` here (the simplifier does that, where the atom stands).
    """
    if not isinstance(fr, Frame):
        raise TypeError("anholonomy_coefficient expects a Frame")
    return _canonical(fr.name, frame_index_str(upper), frame_index_str(first), frame_index_str(second),
                      fr.bundle, fr.index_base)


# --------------------------------------------------------------------- #
# Definitional rules                                                     #
# --------------------------------------------------------------------- #


class FrameBracketCoefficientDefinition(Definition):
    """``⟨e^c, [e_a, e_b]⟩ → γ^c_ab`` — the definition of the
    anholonomy coefficient.

    Fires on a pairing of a coframe field against a Lie bracket of two
    frame fields of the *same* frame (matching base name and bundle on
    all three legs).
    """

    name = "anholonomy: ⟨e^c, [e_a, e_b]⟩ = γ^c_ab"
    anchor = Pairing

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr)

    def _matches_shape(self, expr: Expr) -> bool:
        if not isinstance(expr, Pairing):
            return False
        # the coframe slot by ROLE (pairing_roles)
        roles = pairing_roles(expr, lambda x: isinstance(x, CoframeField))
        if roles is None:
            return False
        alpha, X = roles
        if not isinstance(X, LieBracketVF):
            return False
        if not (
            isinstance(X.X, FrameField) and isinstance(X.Y, FrameField)
        ):
            return False
        # THE frame identity test (name, bundle, index base): the legs are
        # fields of the coframe's own frame
        fr = frame_of(alpha)
        return fr.owns(X.X) and fr.owns(X.Y)

    def rewrite(self, expr: Expr) -> Expr:
        alpha, br = pairing_roles(expr, lambda x: isinstance(x, CoframeField))
        return anholonomy_coefficient(frame_of(alpha), alpha.index, br.X.index, br.Y.index)


class HolonomicFrameDefinition(Definition):
    """``[e_a, e_b] → 0`` for a frame declared holonomic (coordinate
    frame): the opt-in ``γ = 0`` mode."""

    role = "assumption"  # a declared / opt-in hypothesis, not a definition

    anchor = LieBracketVF

    def __init__(self, fr: Frame) -> None:
        if not isinstance(fr, Frame):
            raise TypeError("HolonomicFrameDefinition expects a Frame")
        self._frame = fr
        self.name = f"holonomic frame {fr.name}: [e_a, e_b] = 0"

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr)

    def _matches_shape(self, expr: Expr) -> bool:
        if not isinstance(expr, LieBracketVF):
            return False
        # THE frame identity test (name + bundle)
        return self._frame.owns(expr.X) and self._frame.owns(expr.Y)

    def rewrite(self, expr: Expr) -> Expr:
        return Integer(0)


# --------------------------------------------------------------------- #
# Frame writing of the bracket properties                               #
# --------------------------------------------------------------------- #


def _engine(registry, holonomic_frames=()):
    from jacopy.central.tangent.tangent_expansion import tangent_engine

    return tangent_engine(
        registry=registry, holonomic_frames=holonomic_frames
    )


@prover()
def prove_gamma_antisymmetry(
    fr: Frame,
    upper: IndexLike,
    a: IndexLike,
    b: IndexLike,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> ProofResult:
    """Prove ``⟨e^c, [e_a, e_b]⟩ = −⟨e^c, [e_b, e_a]⟩`` — bracket
    antisymmetry written on the frame (``γ^c_ab = −γ^c_ba``)."""
    lhs = Pairing(fr.dual().field(upper), lie_bracket(fr.field(a), fr.field(b)))
    rhs = Neg(
        Pairing(fr.dual().field(upper), lie_bracket(fr.field(b), fr.field(a)))
    )
    return _kernel_prove(lhs, rhs, method=ExpandAndSimplify(), registry=registry, engine=_engine(registry))


@prover()
def prove_coframe_differential(
    fr: Frame,
    upper: IndexLike,
    a: IndexLike,
    b: IndexLike,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> ProofResult:
    """Prove ``de^c(e_a, e_b) = −γ^c_ab`` — the dual (Maurer-Cartan
    style) form of the anholonomy decomposition.

    Three pieces of machinery close it together: the Palais rule
    unrolls ``de^c``, frame duality turns ``⟨e^c, e_b⟩`` into
    Kronecker deltas whose derivatives die (``is_constant``), and the
    coefficient rule names the surviving bracket pairing.
    """
    e_up = fr.dual().field(upper)
    lhs = MultiEval(
        d(e_up), fr.field(a), fr.field(b),
        alternating=True, slot_kind="vector",
    )
    # The target stated via the coefficient itself: −γ^c_ab.
    rhs = Neg(anholonomy_coefficient(fr, upper, a, b))
    return _kernel_prove(lhs, rhs, method=ExpandAndSimplify(), registry=registry, engine=_engine(registry))


@prover()
def prove_frame_jacobi(
    fr: Frame,
    upper: IndexLike,
    a: IndexLike,
    b: IndexLike,
    c: IndexLike,
    f: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
):
    """Prove the Jacobi identity written on the frame:

    ``⟨e^e, [e_a,[e_b,e_c]] + [e_b,[e_c,e_a]] + [e_c,[e_a,e_b]]⟩ = 0``.

    The nested brackets are not frame-decomposed (that is the
    component layer); the identity closes through the repair
    loop, which proves the inner vector-level Jacobi sum on the
    generic function ``f`` and cites it. Returns
    ``(chain, used_identities)``.
    """
    from jacopy.central.tangent.cartan import prove_with_bracket_identities

    e_up = fr.dual().field(upper)
    ea, eb, ec = fr.field(a), fr.field(b), fr.field(c)
    lhs = Sum(
        Pairing(e_up, lie_bracket(ea, lie_bracket(eb, ec))),
        Pairing(e_up, lie_bracket(eb, lie_bracket(ec, ea))),
        Pairing(e_up, lie_bracket(ec, lie_bracket(ea, eb))),
    )
    return prove_with_bracket_identities(
        lhs, Integer(0), f, registry=registry
    )


@prover()
def prove_holonomic_gamma_vanishes(
    fr: Frame,
    upper: IndexLike,
    a: IndexLike,
    b: IndexLike,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> ProofResult:
    """For a frame declared holonomic: ``⟨e^c, [e_a, e_b]⟩ = 0``."""
    lhs = Pairing(fr.dual().field(upper), lie_bracket(fr.field(a), fr.field(b)))
    return _kernel_prove(lhs, Integer(0), method=ExpandAndSimplify(), registry=registry, engine=_engine(registry, holonomic_frames=(fr,)))
