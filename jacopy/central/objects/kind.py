"""
The common TYPE query — kind, exterior degree and owning bundle of an
expression. Three principles: a degree is not a type, a foreign
bundle is not unknown, and a known mixed sum is not unknown.

:func:`kind_of` returns a :class:`Kind` with

* ``kind`` — ``"function"``, ``"vector"``, ``"form"``,
  ``"multivector"``, ``"tensor"``, ``"operator"``, ``"zero"``,
  ``"unknown"`` or ``"mismatch"`` (a sum of DIFFERENT known kinds or
  degrees — known to be ill-typed, distinct from unknown);
* ``degree`` — the EXTERIOR degree (see
  :mod:`jacopy.algebra.grading`): a :class:`~jacopy.core.symbolic_degree.Degree`,
  possibly symbolic, or the one shared :data:`~jacopy.algebra.grading.Unknown`
  object. A function is 0, a vector 1, a ``p``-form / ``p``-vector
  ``p``; a tensor, an operator without a wedge lift, and every
  unknown or mismatched expression are ``Unknown``;
* ``signature`` — ``(q, r)`` for tensors;
* ``bundle`` — the owning :class:`~jacopy.central.objects.bundle.Bundle`
  when the expression carries one (``None`` when not determinable).

Every answer is derived from the node's own metadata (a
:class:`~jacopy.central.objects.form.Form` is a form because it is a
Form — a bivector of degree 2 is NOT a 2-form); bilinear combinations
are looked through (sums, negations, scalar products), the calculus
operators shift degrees (``d``, ``ι``, ``ℒ``, ``∇``, ``ι_P``, the
musical maps), brackets grade through their own hook or the operand
kinds, and anything else is ``unknown`` — never guessed. Consumers
(section slots, the projector provers, the wedge sorter) turn
``mismatch`` and a known wrong kind/degree/bundle into an error or an
inert rule, and ``unknown`` into an explicit "unverified" mark.
"""

from __future__ import annotations
from jacopy.core.trust import same_bundle as _same_bundle_id
from jacopy.core.trust import declared_attr as _declared_attr
from jacopy.core.trust import declared_value as _declared_value
from jacopy.core.trust import library_value as _library_value
from jacopy.core.trust import user_stated as _user_stated

import functools
from dataclasses import dataclass, field
from typing import Optional, Tuple

from jacopy.algebra.grading import DegreeOrUnknown, Unknown, as_concrete, is_unknown
from jacopy.core.expr import Expr, Integer, Neg, Product, Rational, Sum, Symbol
from jacopy.core.symbolic_degree import Degree


def _type_attr(n, name, default=None, *, statement):
    """A TYPE-giving protocol attribute (``is_constant``, ``degree``,
    ``wedge_degree``) of ``n``: the caller's OWN statement through
    :func:`jacopy.core.trust.declared_attr` (recorded as the caller's
    declaration), else the value a library class provides (a library fact,
    unrecorded — a caller's subclass that says nothing inherits the
    library's type, it does not "declare" it; K-SAG F25G K2 K-2, K3 S-2)."""
    if name == "wedge_degree":
        if _user_stated(n, "wedge_degree"):
            return _declared_attr(n, "wedge_degree", default, statement=statement)
        return _library_value(n, "wedge_degree", default)
    if name == "degree":
        if _user_stated(n, "degree"):
            return _declared_attr(n, "degree", default, statement=statement)
        return _library_value(n, "degree", default)
    raise ValueError(f"not a type-giving attribute: {name!r}")


def _as_degree(value) -> DegreeOrUnknown:
    """Coerce ``int | Degree | None | Unknown`` to ``Degree | Unknown``
    (``None`` is accepted at construction only, as a spelling of
    Unknown, so that ``Kind("form", 2)`` and ``Kind("vector")`` read
    naturally)."""
    if isinstance(value, Degree):
        return value
    if value is None or is_unknown(value):
        return Unknown
    if isinstance(value, bool):
        raise TypeError("a Kind degree cannot be a bool")
    if isinstance(value, int):
        return Degree.const(value)
    raise TypeError(f"a Kind degree must be an int, a Degree or Unknown; got {value!r}")


_DEFAULT_DEGREES = {"function": Degree.const(0), "zero": Degree.const(0), "vector": Degree.const(1)}


@dataclass(frozen=True)
class Kind:
    kind: str
    degree: DegreeOrUnknown = Unknown
    signature: Optional[Tuple[int, int]] = None
    bundle: object = None
    #: a ZERO of this kind written ``0·x`` (K-SAG F25, D6): it fits a slot of
    #: its kind at ANY degree (the numeral 0 is the zero of every degree; a
    #: graded zero folded into a product keeps the product's degree, not
    #: x's). Not part of the type's identity.
    zero: bool = field(default=False, compare=False)

    def __post_init__(self) -> None:
        deg = _as_degree(self.degree)
        if is_unknown(deg) and self.kind in _DEFAULT_DEGREES:
            deg = _DEFAULT_DEGREES[self.kind]
        object.__setattr__(self, "degree", deg)

    @property
    def known(self) -> bool:
        return self.kind not in ("unknown", "mismatch")

    @property
    def concrete_degree(self) -> Optional[int]:
        """The exterior degree as an ``int``; ``None`` when symbolic or
        unknown (:func:`jacopy.algebra.grading.as_concrete`)."""
        return as_concrete(self.degree)

    def same_type(self, other: "Kind") -> bool:
        """Same kind, signature and degree (equal as polynomials, or
        both unknown); bundles agree when both known."""
        if self.kind != other.kind or self.signature != other.signature:
            return False
        if self.degree != other.degree:
            return False
        if self.bundle is not None and other.bundle is not None and (not _same_bundle_id(self.bundle, other.bundle)):
            return False
        return True


UNKNOWN = Kind("unknown")
ZERO = Kind("zero")
FUNCTION = Kind("function")
MISMATCH = Kind("mismatch")


def _merge_degree(a: DegreeOrUnknown, b: DegreeOrUnknown):
    """The degree of a sum of two same-kind terms: equal polynomials
    → that degree; two CONCRETE different integers → ``"mismatch"``;
    otherwise (symbolic vs anything, or an unknown) → ``Unknown`` —
    not known to agree, not known to differ."""
    if a == b and not is_unknown(a):
        return a
    ca, cb = as_concrete(a), as_concrete(b)
    if ca is not None and cb is not None and ca != cb:
        return "mismatch"
    return Unknown


def _as_vector(k: Kind) -> Kind:
    """A 1-vector (the multivector grading's degree-1 part) IS a vector —
    THE identification (the prove gate's side comparison reads it too)."""
    if k.kind == "multivector" and k.concrete_degree == 1:
        return Kind("vector", bundle=k.bundle, zero=k.zero)
    return k


#: kinds whose zero is the zero of the other's at some degree, in ONE graded
#: algebra: the exterior algebra (a function is a 0-form) and the multivector
#: algebra (a function is a 0-vector, a vector a 1-vector). The zero OPERATOR
#: (``0·(X·Y)``) is the zero of the operators only — no term of a sum of
#: values (K-SAG F25G K3 K-2)
_ZERO_FAMILIES = ({"form", "function"}, {"vector", "multivector", "function"})


def _zero_fits(z: Kind, k: Kind) -> bool:
    """A zero ``0·x`` of kind ``z`` is a term of a sum of kind ``k``: the same
    kind (at any degree, Kind.zero), or one family of the graded algebra."""
    if z.kind == k.kind:
        return True
    return any(z.kind in fam and k.kind in fam for fam in _ZERO_FAMILIES)


def _merge(kinds) -> Kind:
    """Combine the kinds of the terms of a sum: the numeral zero drops out;
    a zero ``0·x`` of a kind drops out only beside terms of THAT kind (at any
    degree) — ``0·(X·Y) + Z`` adds the zero operator to a vector (K-SAG F25G
    K3 K-2); one unknown makes the sum unknown, two different known types
    make it a MISMATCH (a known error, not an unknown). A 1-vector and a
    vector are one type (F25G K2 M-1: ``P1 + X``, ``[X,Y]_SN + Z``)."""
    kinds = [_as_vector(k) for k in kinds]
    zeros = [k for k in kinds if k.zero and k.kind != "zero"]
    kinds = [k for k in kinds if k.kind != "zero" and not k.zero]
    if not kinds:
        if not zeros:
            return ZERO
        first = zeros[0]
        if any(not _zero_fits(z, first) for z in zeros[1:]):
            return MISMATCH  # zeros of different kinds
        return first
    if any(not k.known for k in kinds):
        if any(k.kind == "mismatch" for k in kinds):
            return MISMATCH
        return UNKNOWN
    if any(not _zero_fits(z, kinds[0]) for z in zeros):
        return MISMATCH  # the zero of another kind is no term of this sum
    first = kinds[0]
    degree = first.degree
    bundle = first.bundle
    for k in kinds[1:]:
        if first.kind != k.kind or first.signature != k.signature:
            return MISMATCH
        merged = _merge_degree(degree, k.degree)
        if merged == "mismatch":
            return MISMATCH
        degree = merged
        if bundle is None:
            bundle = k.bundle
        elif k.bundle is not None and (not _same_bundle_id(k.bundle, bundle)):
            return MISMATCH
    return Kind(first.kind, degree, first.signature, bundle)


_ACTIVE_MEMO = None  # (registry, {expr: Kind}) for the call in progress


def kind_of(expr: Expr, registry=None) -> Kind:
    """The :class:`Kind` of ``expr`` (see the module docstring).

    Memoized per top-level call (and per :func:`kind_cache` block):
    every node is typed once, so walking a tree and asking each node is
    linear, not quadratic. The memo never outlives the call/block, so a
    later registry declaration is always seen."""
    global _ACTIVE_MEMO
    active = _ACTIVE_MEMO
    if active is not None and active[0] is registry:
        memo = active[1]
        hit = memo.get(expr)
        if hit is None:
            hit = _kind_of_impl(expr, registry)
            if hit.kind != "mismatch" and _edge_mismatch(expr, registry):
                hit = MISMATCH  # a known type error inside is carried up (K-SAG F25)
            memo[expr] = hit
        return hit
    _ACTIVE_MEMO = (registry, {})
    try:
        return kind_of(expr, registry)
    finally:
        _ACTIVE_MEMO = active


def _edge_mismatch(expr, registry) -> bool:
    """Is some EDGE (child or slot) of ``expr`` known ill-typed?"""
    if not isinstance(expr, Expr):
        return False
    from jacopy.core.fields import edges

    try:
        es = edges(expr)
    except Exception:  # noqa: BLE001 - a failing slot accessor holds nothing we can see
        return False
    return any(isinstance(x, Expr) and kind_of(x, registry).kind == "mismatch" for x in es)


class kind_cache:  # noqa: N801 - used as a context manager
    """Share one :func:`kind_of` memo across several calls for the
    same ``registry`` (no declarations may change inside the block)."""

    def __init__(self, registry=None) -> None:
        self._registry = registry
        self._prev = None

    def __enter__(self):
        global _ACTIVE_MEMO
        self._prev = _ACTIVE_MEMO
        if not (self._prev is not None and self._prev[0] is self._registry):
            _ACTIVE_MEMO = (self._registry, {})
        return self

    def __exit__(self, *exc) -> None:
        global _ACTIVE_MEMO
        _ACTIVE_MEMO = self._prev


def is_section_valued(expr: Expr) -> bool:
    """Is ``expr`` (structurally, no registry needed) a VALUE in a
    bundle other than TM — an atom declaring ``section_value`` (an
    E-section, ``[u,v]_E``, ``J_E``, ``g⁻¹ω``, …), or a ``Neg``/``Sum``/
    ``Product``/``Commutator``/indexed sum built from one? Such an
    expression acts on functions only through the anchor, so it is
    never a derivation of C∞(M) and ``Act`` on it is untyped.
    Operator slots are NOT entered:
    ``ρ(u)`` is a TM vector field although ``u`` is an E-section."""
    from jacopy.algebra.commutator import Commutator
    from jacopy.core.indexed_sum import IndexedSum

    if getattr(expr, "section_value", False) is True:
        return True
    if isinstance(expr, (Neg, Sum, Product)):
        return any(is_section_valued(c) for c in expr.children)
    if isinstance(expr, Commutator):
        return is_section_valued(expr.a) or is_section_valued(expr.b)
    if isinstance(expr, IndexedSum):
        return is_section_valued(expr.body)
    return False


def _is_tangent_bundle(bundle) -> bool:
    from jacopy.core.trust import is_tangent_bundle

    return is_tangent_bundle(bundle)


def has_vector_content(expr: Expr, registry=None) -> bool:
    """Does ``expr`` contain a vector / multivector anywhere (children
    AND operator slots — ``ι_Λ`` keeps ``Λ`` in a slot)? Only then do
    the operator grading (:func:`~jacopy.algebra.derivation.degree_of`:
    a vector field counts 0) and the exterior grading (it counts 1)
    disagree. One memoized pass."""
    seen = set()
    stack = [expr]
    with kind_cache(registry):
        while stack:
            node = stack.pop()
            if node in seen:
                continue
            seen.add(node)
            if isinstance(_type_attr(node, "wedge_degree", statement="has this exterior degree"), Degree):
                return True
            if kind_of(node, registry).kind in ("vector", "multivector"):
                return True
            stack.extend(node.children)
            try:
                slots = getattr(node, "rewritable_slots", ())
            except Exception:  # noqa: BLE001 - a failing slot accessor holds nothing we can see
                slots = ()
            stack.extend(x for x in (slots or ()) if isinstance(x, Expr))
    return False


def wedge_factor_degree(fac: Expr, registry=None) -> Degree:
    """The EXTERIOR degree of ``fac`` as a wedge factor (Leibniz signs,
    ``degree_of`` of a Wedge). First determinable answer wins:

    1. the node's ``wedge_degree`` lift (vector fields, sections);
    2. :func:`kind_of`'s exterior degree (forms, multivectors, ``f·X``,
       ``[X,Y]``, ``♯α``, …);
    3. structure: ``Neg`` and a homogeneous ``Sum`` keep it, ``Wedge``
       adds, a scalar product ``f·a`` is ``|a|``, and ``D(a)`` adds
       ``|D|`` ONLY for operators whose action on the wedge algebra is
       certified — ``d``/``d̃`` (+1), ``ι̃_ω`` (−1), ``ι_X``/``ℒ_X``/
       ``∇_X`` along a certified vector ``X`` (−1/0/0), ``ι_P`` for a
       certified p-vector (−p);
    4. a factor WITHOUT vector/multivector content: its
       :func:`~jacopy.algebra.derivation.degree_of` (both gradings
       agree there — abstract graded algebras, forms, operators).

    Otherwise :class:`ValueError` — never the operator degree of a
    vector-carrying factor."""
    from jacopy.algebra.derivation import Act, degree_of
    from jacopy.core.wedge import Wedge

    lift = _type_attr(fac, "wedge_degree", statement="has this exterior degree")
    if isinstance(lift, Degree):
        return lift
    k = kind_of(fac, registry)
    if k.kind in ("function", "zero"):
        return Degree.const(0)
    if k.kind in ("form", "vector", "multivector") and isinstance(k.degree, Degree):
        return k.degree
    if isinstance(fac, Neg):
        return wedge_factor_degree(fac.arg, registry)
    if isinstance(fac, Act):
        shift = _certified_wedge_shift(fac.op, registry)
        if shift is not None:
            return shift + wedge_factor_degree(fac.arg, registry)
    if isinstance(fac, Wedge) and fac.children:
        total = Degree.const(0)
        for c in fac.children:
            total = total + wedge_factor_degree(c, registry)
        return total
    if isinstance(fac, Product) and fac.children:
        geometric = [
            c for c in fac.children
            if kind_of(c, registry).kind not in ("function", "zero")
        ]
        if not geometric:
            return Degree.const(0)
        if len(geometric) == 1:
            return wedge_factor_degree(geometric[0], registry)
    if isinstance(fac, Sum) and fac.children:
        degs = [wedge_factor_degree(c, registry) for c in fac.children]
        if all(d == degs[0] for d in degs[1:]):
            return degs[0]
        raise ValueError(f"{fac!r} is not homogeneous in the exterior grading")
    if not has_vector_content(fac, registry):
        return degree_of(fac, registry)
    raise ValueError(
        f"exterior degree of {fac!r} is not determinable (vector content "
        "without a certified exterior type)"
    )


def _certified_wedge_shift(op, registry):
    """Exterior-degree shift of an operator whose action on the wedge
    algebra is certified, else ``None``."""
    from jacopy.central.calculus.bracket_calculus import ExteriorDerivative, LieDerivative
    from jacopy.central.objects.connection import CovariantOp
    from jacopy.central.objects.interior import Interior
    from jacopy.central.objects.multivector_interior import MultivectorInterior
    from jacopy.central.objects.tilde_interior import TildeInterior

    if isinstance(op, ExteriorDerivative):
        return Degree.const(1)
    if isinstance(op, TildeInterior):
        return Degree.const(-1)
    if isinstance(op, Interior):
        return Degree.const(-1) if kind_of(op.vector, registry).kind == "vector" else None
    if isinstance(op, (LieDerivative, CovariantOp)):
        return Degree.const(0) if kind_of(op.vector, registry).kind == "vector" else None
    if isinstance(op, MultivectorInterior):
        p = kind_of(op.multivector, registry)
        # the shift is the node's own degree (J-008: one source); the
        # registry only certifies that P IS a p-vector of that degree
        if p.kind in ("vector", "multivector") and isinstance(p.degree, Degree) and p.degree == op.multivector_degree:
            return op.degree
    return None


def _kind_of_impl(expr: Expr, registry=None) -> Kind:  # noqa: C901 - one dispatch table
    """Uncached dispatch of :func:`kind_of`."""
    from jacopy.algebra.derivation import Act, Derivation
    from jacopy.core.expr import Power

    if not isinstance(expr, Expr):
        raise TypeError("kind_of expects an Expr")

    # --- literals and symbols ---------------------------------------
    if isinstance(expr, (Integer, Rational)):
        return ZERO if expr == Integer(0) else FUNCTION
    if isinstance(expr, Symbol):
        graded = _registry_graded(expr, registry)
        if graded.known:
            return graded
        # a caller's class stating its own type (lead decision (c)): typed by
        # that declaration, read through core.trust (recorded) — the SAME
        # source the prove gate reads (K-SAG F25-R)
        declared = user_declared_kind(expr)
        return declared if declared is not None else graded

    # --- bilinear combinations --------------------------------------
    if isinstance(expr, Neg):
        return kind_of(expr.arg, registry)
    if isinstance(expr, Sum):
        return _merge(kind_of(c, registry) for c in expr.children)
    if isinstance(expr, Product):
        # scalars times ONE geometric element keep that element's type
        # (f·X is a vector, f·ω_p a p-form); two or more geometric or
        # operator factors are a composition (X∘Y) or have no meaning
        # in the exterior algebra — unknown, not graded
        kinds = [kind_of(c, registry) for c in expr.children]
        if any(k.kind == "mismatch" for k in kinds):
            return MISMATCH
        if any(k.kind == "zero" for k in kinds):
            # ``0·x`` is a zero OF x's KIND (K-SAG F25: ``0·β`` is a zero form,
            # not a vector; ``0·h`` a zero function, not a section), marked
            # ``zero``: it fits a slot of that kind at ANY degree — the numeral
            # 0 is the zero of every degree, and a graded zero folded to it
            # (``ι_X(f)·η`` with ``ι_X f = 0``) has the degree of the whole
            # product, not of ``η``. Numerals and ℝ-constants only: the zero of
            # every slot.
            nonzero = [k for k in kinds if k.kind != "zero"]
            if not nonzero:
                return ZERO
            from jacopy.central.calculus.scalars import is_real_constant  # noqa: WPS433

            if all(is_real_constant(c, registry) for c in expr.children
                   if kind_of(c, registry).kind != "zero"):
                return ZERO  # 0·c, c an ℝ-constant: the ℝ-zero (zero of every slot)
            whole = _kind_of_ordered_product([c for c, k in zip(expr.children, kinds) if k.kind != "zero"],
                                             nonzero, registry)
            if whole.known:
                return Kind(whole.kind, whole.degree, whole.signature, whole.bundle, zero=True)
            if all(_typed_parts(c, registry) for c in expr.children):
                # 0·(a composition of typed factors, X·Y): the zero OPERATOR —
                # of operator kind, like every other ``0·x`` (it is not the
                # zero of a vector or form slot: ι_{0·(X·Y)}, [0·(X·Y), Z];
                # K-SAG F25-R, item 12)
                return Kind("operator", zero=True)
            return whole
        return _kind_of_ordered_product(expr.children, kinds, registry)
    if isinstance(expr, Power):
        # a natural power IS its n-fold product (Power.natural_expansion,
        # K1-8): f^n a function, ω^n the product of forms; f⁻¹, f^½ are
        # not smooth in general (0⁻¹ is undefined) — unknown
        expansion = expr.natural_expansion()
        if expansion is None:
            return UNKNOWN
        return kind_of(expansion, registry)

    # --- a caller's class: ITS OWN statement first (one source with the gate
    # and the zero judgment); stating nothing, it is typed by its library class
    from jacopy.core.trust import is_library_class as _is_library_class

    if not _is_library_class(type(expr)):
        declared = user_declared_kind(expr)
        if declared is not None:
            return declared

    # --- composite nodes typed from their operands (K-SAG F25) --------
    composite = _composite_kind(expr, registry)
    if composite is not None:
        return composite

    # --- the central objects ----------------------------------------
    from jacopy.central.objects.endomorphism import EndoForm
    from jacopy.central.objects.form import Form
    from jacopy.central.objects.metric import InverseMetric, Metric
    from jacopy.central.objects.multivector import PVector
    from jacopy.central.objects.tensor import Tensor
    from jacopy.central.objects.vector_field import VectorField

    if isinstance(expr, VectorField):
        return Kind("vector", bundle=expr.bundle)
    if isinstance(expr, EndoForm):
        # m̃ acts degree-preservingly on FORMS (0-forms included); typed
        # here WITH the registry — EndoForm.degree has none, so m̃(f²)
        # for a functions() symbol f would otherwise be degree-less
        inner = kind_of(expr.arg, registry)
        if inner.kind in ("function", "zero"):
            return FUNCTION
        if inner.kind == "form" and isinstance(inner.degree, Degree):
            return Kind("form", inner.degree, bundle=inner.bundle)
        if inner.known and inner.kind != "form":
            return MISMATCH  # m̃ acts on forms only: m̃(X) of a vector is a known error (K-SAG F25-3)
        return UNKNOWN
    if isinstance(expr, Form):
        if expr.degree == Degree.const(0):
            return FUNCTION  # a 0-form is a function
        return Kind("form", expr.degree, bundle=expr.bundle)
    if isinstance(expr, PVector):
        if expr.degree == Degree.const(0):
            return FUNCTION  # a 0-vector is a function
        return Kind("multivector", expr.degree, bundle=expr.bundle)
    if isinstance(expr, Tensor):
        return Kind("tensor", signature=expr.signature, bundle=expr.bundle)
    if isinstance(expr, (Metric, InverseMetric)):
        return Kind("tensor", signature=expr.signature, bundle=expr.bundle)

    # --- partial evaluation: the open map's type --------------------
    from jacopy.central.objects.partial_eval import PartialEval

    if isinstance(expr, PartialEval):
        head = kind_of(expr.head, registry)
        bundle = head.bundle
        # the fixed values fill slots of the head's slot kind (K-SAG F25,
        # T2a S7: a 1-form fixed in a vector slot is a known error)
        sk = expr.slot_kind
        if sk == "mixed" and head.kind == "tensor" and head.signature:
            # a (0, r) / (q, 0) tensor's slots are all vectors / all 1-forms
            sk = "vector" if head.signature[0] == 0 else ("covector" if head.signature[1] == 0 else sk)
        fixed = [kind_of(v, registry) for _, v in expr.fixed]
        if sk == "vector":
            v = _worst([_fits(k, "vector") for k in fixed])
        elif sk == "covector":
            v = _worst([_fits(k, "form", 1) for k in fixed])
        else:
            v = _worst([_BAD if k.kind == "mismatch" else _OK for k in fixed])  # mixed slots: kinds per slot unknown
        if head.kind in ("form", "multivector") and head.concrete_degree is not None:
            if head.concrete_degree != expr.arity:
                v = _BAD
        elif head.kind in ("function", "vector", "operator"):
            v = _BAD
        elif head.kind == "mismatch":
            v = _BAD
        if v == _OK:
            v = _one_bundle([head] + fixed)[0]
        if v != _OK:
            return MISMATCH if v == _BAD else UNKNOWN
        from jacopy.core.multi_eval import alternation as _alternation

        if _alternation(expr, registry) and expr.slot_kind == "vector":
            return Kind("form", expr.n_open, bundle=bundle)
        if _alternation(expr, registry) and expr.slot_kind == "covector":
            return Kind("multivector", expr.n_open, bundle=bundle)
        from jacopy.central.objects.tensor import signature_of

        sig = signature_of(expr)
        if sig == (0, 1):
            return Kind("form", 1, bundle=bundle)
        if sig == (1, 0):
            return Kind("vector", bundle=bundle)
        return Kind("tensor", signature=sig, bundle=bundle) if sig else UNKNOWN

    # --- structural nodes -------------------------------------------
    from jacopy.core.hodge import HodgeStar
    from jacopy.core.indexed_sum import IndexedSum
    from jacopy.core.multi_eval import MultiEval
    from jacopy.core.pairing import Pairing
    from jacopy.core.symmetrize import Antisymmetrization, Symmetrization
    from jacopy.core.tensor_product import TensorProduct
    from jacopy.core.wedge import Wedge

    if type(expr) is Pairing:
        return _kind_of_pairing(expr, registry)
    if type(expr) is MultiEval:
        return _kind_of_multi_eval(expr, registry)
    if isinstance(expr, (Pairing, MultiEval)):
        return UNKNOWN  # a subclass may evaluate otherwise
    if isinstance(expr, IndexedSum):
        return kind_of(expr.body, registry)  # Σ_i body grades like its body; the bound index does not grade
    if isinstance(expr, (Symmetrization, Antisymmetrization)):
        return kind_of(expr.arg, registry)
    if isinstance(expr, HodgeStar):
        inner = kind_of(expr.arg, registry)
        if inner.kind == "form" and not is_unknown(inner.degree):
            return Kind("form", expr.dim - inner.degree, bundle=inner.bundle)
        return UNKNOWN
    if isinstance(expr, Wedge):
        return _kind_of_wedge([kind_of(c, registry) for c in expr.children])
    if isinstance(expr, TensorProduct):
        parts = [kind_of(c, registry) for c in expr.children]
        sigs = [_as_signature(p) for p in parts]
        if all(s is not None for s in sigs):
            q = sum(s[0] for s in sigs)
            r = sum(s[1] for s in sigs)
            return _bundled(Kind("tensor", signature=(q, r)), parts)
        return UNKNOWN

    # --- operator applications --------------------------------------
    if isinstance(expr, Act):
        return _kind_of_act(expr, registry)

    # --- brackets ---------------------------------------------------
    from jacopy.algebra.commutator import Commutator
    from jacopy.algebra.lie_bracket_vf import LieBracketVF
    from jacopy.brackets.base import BracketApply

    if type(expr) is LieBracketVF:
        return _kind_of_lie_bracket_vf(expr, registry)
    if isinstance(expr, BracketApply):
        return _kind_of_bracket(expr, registry)
    if isinstance(expr, Commutator):
        # the commutator of two vector fields is their Lie bracket
        a, b = kind_of(expr.a, registry), kind_of(expr.b, registry)
        if a.kind == "vector" and b.kind == "vector":
            return _bundled(Kind("vector"), [a, b])
        return UNKNOWN

    # --- derivation atoms: vector-valued ones carry a wedge lift ----
    if isinstance(expr, Derivation):
        lift = _type_attr(expr, "wedge_degree", statement="has this exterior degree")
        if isinstance(lift, Degree):
            if lift == Degree.const(1):
                return Kind("vector", bundle=getattr(expr, "bundle", None))
            return Kind("operator", lift)  # an operator that also lives in the wedge algebra
        return Kind("operator")

    # --- other atoms: their own degree (0 = function, k = k-form) ---
    deg = _type_attr(expr, "degree", statement="has this degree")
    if isinstance(deg, Degree):
        if deg == Degree.const(0):
            return FUNCTION
        return Kind("form", deg, bundle=getattr(expr, "bundle", None))
    return UNKNOWN


def _composes_function_operators(op, registry) -> bool:
    """``op`` is a product of FUNCTIONS and TANGENT vector fields (or of such
    products): an operator C∞(M) → C∞(M)."""
    for c in op.children:
        k = kind_of(c, registry)
        if k.kind in ("function", "zero"):
            continue
        if k.kind == "vector" and is_operator_factor(k, c):
            continue
        if isinstance(c, Product) and _composes_function_operators(c, registry):
            continue
        return False
    return True


def _of_tm_calculus(op) -> bool:
    """Is ``op`` (a ``d`` / ``L_X``) of THE TM Cartan calculus? THE calculus
    owner test (:func:`~jacopy.central.calculus.bracket_calculus.belongs_to`:
    the canonical instance by object identity), never the calculus name
    (K-SAG F25-I)."""
    from jacopy.central.calculus.bracket_calculus import belongs_to  # noqa: WPS433
    from jacopy.central.tangent.exterior import CARTAN_TM  # noqa: WPS433

    return belongs_to(op, CARTAN_TM)


def _calculus_bundle(op):
    """The bundle of the bracket calculus an operator (``d``, ``L``) belongs
    to, when the calculus names one (:attr:`BracketCalculus.bundle`). The
    bundle is one of the calculus' identity fields, carried in the
    operator's key: two equal operators are typed alike, so a node memo
    keyed by the node (``kind_cache``) never merges two typings (K-SAG F25-I,
    S-3)."""
    calc = getattr(op, "_calculus", None)
    return getattr(calc, "bundle", None) if calc is not None else None


def _hooked_calculus(op):
    """The bracket calculus of ``op`` (a ``d`` / ``L``) when it is NOT the TM
    Cartan calculus and names no bundle — a calculus graded by its OWN hooks
    (:meth:`~jacopy.central.calculus.bracket_calculus.BracketCalculus.is_section`,
    :meth:`~jacopy.central.calculus.bracket_calculus.BracketCalculus.form_degree`:
    the tilde and Lichnerowicz calculi, whose sections are 1-forms and whose
    forms are multivectors); ``None`` otherwise."""
    from jacopy.central.calculus.bracket_calculus import ExteriorDerivative, LieDerivative  # noqa: WPS433

    if not isinstance(op, (ExteriorDerivative, LieDerivative)) or _of_tm_calculus(op):
        return None
    calc = getattr(op, "_calculus", None)
    if calc is None or getattr(calc, "bundle", None) is not None:
        return None
    return calc


def _in_registry(registry):
    """The proof context for a calculus hook that reads the registry from it
    (the tilde section test has no registry argument): ``registry`` when it is
    given and the context holds another one; otherwise the context as it is."""
    import contextlib

    from jacopy.proof.registry_facts import current_context, registry_context  # noqa: WPS433

    ctx = current_context()
    if registry is None or (ctx is not None and ctx[0] is registry):
        return contextlib.nullcontext()
    return registry_context(registry)


def _calc_form_degree(calc, x, registry) -> Optional[int]:
    """The form degree of ``x`` in the hooked calculus ``calc`` as an ``int``
    (negative: determinably NO form of it — the tilde hook's sentinel for an
    ordinary p-form), or ``None`` when its hook cannot tell (symbolic,
    undetermined)."""
    from jacopy.errors import JacoPyError  # noqa: WPS433

    try:
        with _in_registry(registry):
            deg = calc.form_degree(x, registry)
    except (ValueError, TypeError, JacoPyError):
        return None
    return deg.as_int() if isinstance(deg, Degree) else None


def _calc_section(calc, x, registry) -> bool:
    """Is ``x`` a section-valued expression of the hooked calculus ``calc``
    (a section, a function multiple, a sum of such) by its own hook?"""
    from jacopy.errors import JacoPyError  # noqa: WPS433

    try:
        with _in_registry(registry):
            return bool(calc.is_section_valued(x, registry))
    except (ValueError, TypeError, JacoPyError):
        return False


def _calc_slot(calc, x, want: str, registry) -> str:
    """The verdict of ``x`` in a slot of the hooked calculus ``calc``
    (K-SAG F25-3, lead decision on F25G2 K2 S-4: the tilde operators type
    their slots): ``want`` ``"section"`` (the direction of ``L``, an argument
    of a form's evaluation), ``"form"`` (the argument of ``d``) or
    ``"either"`` (the argument of ``L``: a form or a section). A value the
    calculus' hooks KNOW to be something else — a vector field in a section
    slot, a section or an ordinary 2-form under ``d̃`` — is a mismatch; one
    they cannot tell about is not shown (unknown)."""
    k = kind_of(x, registry)
    if k.kind == "zero":
        return _OK
    if k.kind == "mismatch":
        return _BAD
    section = _calc_section(calc, x, registry)
    n = _calc_form_degree(calc, x, registry)
    if want == "section":
        if section:
            return _OK
        return _BAD if (n is not None or k.known) else _UNK
    if want == "form":
        if section:
            return _BAD  # d acts on the calculus' forms, never on its sections
        if n is not None:
            return _OK if n >= 0 else _BAD
        return _UNK
    if section or (n is not None and n >= 0):
        return _OK
    return _BAD if n is not None else _UNK


def _hooked_value_calculus(x):
    """The hooked calculus whose FORM ``x`` is (``d̃ω``, ``L̃_α ω`` and their
    negations), or ``None``."""
    from jacopy.algebra.derivation import Act

    while isinstance(x, Neg):
        x = x.arg
    if isinstance(x, Act):
        return _hooked_calculus(x.op)
    return None


def _kind_of_hooked_act(op, arg, calc, registry) -> Kind:
    """``d_c(x)`` / ``L_c(V)(x)`` of a hooked calculus ``c``: the slots are
    typed by the calculus' own hooks (:func:`_calc_slot`); ``L_c(V) f`` of a
    function is a function (``ρ(V)(f)``), every other value of the calculus
    is one of ITS forms or sections, which THE kind table does not grade —
    unknown, never guessed (decision D5 now covers the value only)."""
    from jacopy.central.calculus.bracket_calculus import LieDerivative  # noqa: WPS433

    if isinstance(op, LieDerivative):
        v = _worst([_calc_slot(calc, op.vector, "section", registry), _calc_slot(calc, arg, "either", registry)])
        if v != _OK:
            return MISMATCH if v == _BAD else UNKNOWN
        inner = kind_of(arg, registry)
        if inner.kind == "zero" or kind_of(op.vector, registry).kind == "zero":
            return ZERO
        return FUNCTION if inner.kind == "function" else UNKNOWN
    v = _calc_slot(calc, arg, "form", registry)
    if v != _OK:
        return MISMATCH if v == _BAD else UNKNOWN
    return ZERO if kind_of(arg, registry).kind == "zero" else UNKNOWN


def _kind_of_hooked_eval(calc, head, args, registry) -> Kind:
    """A form ``h`` of the hooked calculus ``calc`` evaluated on ``args``
    (``⟨d̃f, α⟩``, ``(d̃X)(α, β)``): a function when ``h`` is a ``p``-form of
    the calculus and the ``p`` arguments are its SECTIONS (1-forms for the
    tilde calculus); a vector field, a function, too many arguments: a
    mismatch."""
    p = _calc_form_degree(calc, head, registry)
    verdicts = [_calc_slot(calc, a, "section", registry) for a in args]
    if p is not None:
        verdicts.append(_OK if p == len(args) else _BAD)
    else:
        verdicts.append(_UNK)
    return _verdict_kind(_worst(verdicts), FUNCTION)


def _kind_of_tilde_interior(op, arg, registry) -> Kind:
    """``ι̃_ω V``: ``ω`` a 1-form (:func:`is_one_form_leg`), ``V`` a
    multivector — a ``(p−1)``-vector for a ``p``-vector ``V`` (a function for
    a vector field, zero on a function). A form or an operator under ``ι̃``,
    a vector field as the contracting 1-form: a mismatch. A value of a hooked
    calculus (``d̃f``) is contracted as the multivector it is, but THE kind
    table does not grade it — unknown."""
    wk = kind_of(op.form, registry)
    if wk.kind == "mismatch":
        return MISMATCH
    if wk.kind == "zero":
        return ZERO
    if is_one_form_leg(op.form, registry):
        wv = _OK
    else:
        wv = _BAD if wk.known else _UNK
    inner = _as_vector(kind_of(arg, registry))
    if inner.kind in ("zero", "function"):
        iv, value = _OK, ZERO
    elif inner.kind in ("vector", "multivector"):
        p = inner.concrete_degree
        if inner.bundle is not None and not _is_tangent_bundle(inner.bundle):
            iv, value = _BAD, UNKNOWN
        elif p is None:
            iv, value = _OK, UNKNOWN
        elif p == 1:
            iv, value = _OK, FUNCTION
        else:
            iv, value = _OK, Kind("multivector", p - 1, bundle=inner.bundle)
    elif inner.known:
        iv, value = _BAD, UNKNOWN
    else:
        # a value of a hooked calculus (d̃f, L̃_α X): a multivector by THAT
        # calculus' grading — contracted, of a degree the table does not grade
        calc = _hooked_value_calculus(arg)
        p = _calc_form_degree(calc, arg, registry) if calc is not None else None
        iv, value = (_OK if p >= 0 else _BAD, UNKNOWN) if p is not None else (_UNK, UNKNOWN)
    v = _worst([wv, iv])
    if v != _OK:
        return MISMATCH if v == _BAD else UNKNOWN
    return value


def _typed_parts(c, registry) -> bool:
    """``c`` is typed, or a composition (product) of typed parts."""
    if kind_of(c, registry).known:
        return True
    return isinstance(c, Product) and bool(c.children) and all(_typed_parts(x, registry) for x in c.children)


def is_operator_factor(k: Kind, expr=None) -> bool:
    """Does a factor of THE kind ``k`` read as an OPERATOR in a product (a
    composition in the order of the children,
    :func:`jacopy.proof.kernel.extensionality.scaled_operator`): an operator,
    or a vector that may act on functions — a TANGENT vector field (a vector
    of TM, or one whose node carries no bundle and is no section value)? A
    function factor commutes past a VALUE (a form, a multivector, a tensor, a
    section of another bundle), never past an operator: ``X·f`` is X∘f
    (K-SAG F25G K3 S-1)."""
    if k.kind == "operator":
        return True
    if k.kind != "vector":
        return False
    if k.bundle is not None:
        return _is_tangent_bundle(k.bundle)
    return expr is None or not is_section_valued(expr)


def commutes_with_functions(c, registry=None) -> bool:
    """May a function factor stand on either side of ``c`` in a product
    (``c`` a VALUE of known kind, not an operator: :func:`is_operator_factor`)?
    THE order test of the scalar pull-out (:func:`~jacopy.central.calculus.scalars.scalar_split`)
    and of the product typing."""
    k = kind_of(c, registry)
    return k.known and not is_operator_factor(k, c)


def _kind_of_ordered_product(children, kinds, registry) -> Kind:
    """The product's kind in the ORDER of its children (K-SAG F25G K3 S-1):
    a non-constant function factor to the RIGHT of an operator factor makes
    the product a composition ``D∘f`` — an operator, not ``f·D``; two or
    more operator factors of known kind (``X·Y``) are a composition of
    typed operators — an operator (K2 S-3: no vector, no form); otherwise
    :func:`_kind_of_product`. ℝ-constants commute with everything."""
    from jacopy.central.calculus.scalars import is_real_constant  # noqa: WPS433

    ops = [i for i, (c, k) in enumerate(zip(children, kinds)) if is_operator_factor(k, c)]
    if ops:
        first = ops[0]
        behind = any(k.kind == "function" and not is_real_constant(c, registry)
                     for c, k in list(zip(children, kinds))[first + 1:])
        rest = [k for k in kinds if k.kind not in ("function", "zero")]
        if behind or (len(ops) >= 2 and len(rest) == len(ops)):
            return Kind("operator")
    return _kind_of_product(kinds)


def _kind_of_product(kinds) -> Kind:
    """Scalars times ONE geometric element keep that element's type (f·X a
    vector, f·ω_p a p-form); a product of forms is their wedge (degrees
    add); two or more other geometric or operator factors are a
    composition — unknown, not graded."""
    rest = [k for k in kinds if k.kind != "function"]
    if not rest:
        return FUNCTION
    if len(rest) == 1:
        return rest[0]
    if all(k.kind == "form" and not is_unknown(k.degree) for k in rest):
        # a Product of FORMS is the library's accepted transient spelling
        # of their wedge (HeadFormProductLiftDefinition): degrees add
        total = Degree.const(0)
        for k in rest:
            total = total + k.degree
        return _bundled(Kind("form", total), rest)
    return UNKNOWN


def user_declared_kind(n) -> Optional[Kind]:
    """THE type a caller's class (outside the library) states for its own
    values in ITS OWN code (its class body or instance — never an
    attribute inherited from a library class: :func:`jacopy.core.trust.user_stated`)
    through a type-giving protocol attribute, read ONLY through
    :func:`jacopy.core.trust.declared_attr`, which records the caller's
    ``user declaration`` (K-SAG F25 merge, lead decision (c)):

    * ``is_constant`` — a constant function;
    * on an OPERATOR class (a ``Derivation`` subclass) ``wedge_degree`` —
      ``1``: a vector (the derivation is a vector field), ``k``: an operator
      that also lives in the wedge algebra (``degree`` there is the
      operator degree, not a type);
    * on any other class ``wedge_degree`` / ``degree`` — ``0``: a function;
      ``k``: graded like a ``k``-form (as a registry ``Graded(k)``).

    ``None`` for a library class, or a caller's class that states nothing
    of its own — it is typed by its library class like any instance of it.
    One source for :func:`kind_of`, the typed zero judgment and the prove
    gate (K-SAG F25G K2 K-2, K3 S-2, T1 K-2)."""
    from jacopy.algebra.derivation import Derivation
    from jacopy.core.trust import is_library_class

    if is_library_class(type(n)):
        return None
    if _user_stated(n, "is_constant") and _declared_attr(n, "is_constant", False, statement="is constant") is True:
        return FUNCTION
    if isinstance(n, Derivation):
        if not _user_stated(n, "wedge_degree"):
            return None
        lift = _declared_attr(n, "wedge_degree", statement="has this exterior degree")
        if isinstance(lift, bool) or not isinstance(lift, (int, Degree)):
            return None
        lift = Degree.const(lift) if isinstance(lift, int) else lift
        if lift == Degree.const(1):
            return Kind("vector", bundle=getattr(n, "bundle", None))
        return Kind("operator", lift)
    stated = []
    if _user_stated(n, "wedge_degree"):
        stated.append(_declared_attr(n, "wedge_degree", statement="has this form degree"))
    if _user_stated(n, "degree"):
        stated.append(_declared_attr(n, "degree", statement="has this degree"))
    for deg in stated:
        if isinstance(deg, bool) or deg is None:
            continue
        if isinstance(deg, int):
            deg = Degree.const(deg)
        if not isinstance(deg, Degree):
            continue
        return FUNCTION if deg == Degree.const(0) else Kind("form", deg)
    return None


def _registry_graded(expr, registry) -> Kind:
    """A symbol the registry certifies as an ℝ-constant
    (:func:`~jacopy.central.calculus.scalars.declared_real_constant`,
    the registry half of THE constant predicate — ``kind_of`` is its
    structural half, so the structural predicate itself cannot be
    called here) is a (constant) function; one declared ``Graded(k)``
    is an abstract graded element: a function for ``k = 0``, otherwise
    graded like a ``k``-form — the convention the degree-carrying atoms
    follow (0 = function, k = k-form). Undeclared (or no registry):
    unknown, never guessed."""
    if registry is None:
        return UNKNOWN
    from jacopy.central.calculus.scalars import declared_real_constant  # noqa: WPS433 - calculus imports objects
    from jacopy.core.properties import Graded

    if declared_real_constant(expr, registry):
        return FUNCTION

    graded = registry.get(expr, Graded)
    if graded is None:
        return UNKNOWN
    deg = graded.degree
    if deg == Degree.const(0):
        return FUNCTION
    return Kind("form", deg)


def _kind_of_wedge(parts) -> Kind:
    """``∧`` adds exterior degrees: scalar factors are transparent
    (``f ∧ X = f·X``), all forms make a form, all vectors /
    multivectors make a multivector; anything else is unknown."""
    if any(p.kind == "zero" for p in parts):
        return ZERO
    parts = [_as_vector(p) for p in parts]
    geometric = [p for p in parts if p.kind != "function"]
    if not geometric:
        return FUNCTION
    if any(not p.known for p in geometric):
        return MISMATCH if any(p.kind == "mismatch" for p in geometric) else UNKNOWN
    if any(p.kind not in ("form", "vector", "multivector") for p in geometric):
        return MISMATCH  # an operator / tensor factor (see below)
    if any(is_unknown(p.degree) for p in geometric):
        return UNKNOWN
    total = Degree.const(0)
    for p in geometric:
        total = total + p.degree
    if all(p.kind == "form" for p in geometric):
        return _bundled(Kind("form", total), geometric)
    if all(p.kind in ("vector", "multivector") for p in geometric):
        return _bundled(Kind("multivector", total), geometric)
    # a KNOWN factor that is no element of one exterior algebra — an operator,
    # a tensor, a form beside a multivector — makes ∧ meaningless (K-SAG F25G
    # K3 S-4: (0·(X·Y))∧a; T2b K-4: a vector ∧ a form)
    return MISMATCH


def _declared_function_valued(bracket, a, b, registry) -> bool:
    """``bracket.function_valued`` — a bool, or a callable
    ``(a, b, registry) -> bool``; anything else, or a raising
    callable, is NOT a declaration (default-reject)."""
    if callable(_declared_value(bracket, "function_valued")):
        try:
            decl = _declared_attr(bracket, "function_valued", False, call=(a, b, registry),
                                  statement="is function-valued here")
        except Exception:  # noqa: BLE001 - a broken declaration certifies nothing
            return False
    else:
        decl = _declared_attr(bracket, "function_valued", False, statement="is function-valued")
    return decl is True


def _kind_of_bracket(expr, registry) -> Kind:
    """A bracket application: the bracket's own ``apply_degree`` hook
    when it has one (the Schouten–Nijenhuis bracket grades in the
    multivector grading), else the operand kinds — two forms under a
    bracket of degree ``k`` give a form of degree ``|a|+|b|+k`` (the
    Koszul bracket), two vectors under a degree-0 bracket a vector;
    anything else is unknown."""
    a, b = kind_of(expr.a, registry), kind_of(expr.b, registry)
    if (
        a.kind in ("function", "zero")
        and b.kind in ("function", "zero")
        and _declared_function_valued(expr.bracket, expr.a, expr.b, registry)
    ):
        # a bracket DECLARED function-valued (Poisson-type {f, g}) on
        # functions; its degree alone cannot tell a function from a
        # vector field
        return FUNCTION
    if _declared_value(expr.bracket, "apply_degree") is not None:
        # a multivector-graded bracket (Schouten–Nijenhuis): its operands are
        # functions and multivectors of TM; a KNOWN operand of another kind —
        # an operator (0·(X·Y), X·f), a form, a tensor — or a section of
        # another bundle is a known error (K-SAG F25G K3 S-4, T2a S2)
        for k in (_as_vector(a), _as_vector(b)):
            if not k.known:
                continue
            if k.kind in ("operator", "tensor", "form"):
                # an operator (0·(X·Y), X·f), a tensor or a FORM — the zero form
                # 0·a included: a typed zero keeps its kind in the slot (K-SAG
                # F25-R item 12) — is no element of the multivector algebra
                # (K-SAG F25-3, F25G2 K3 S-1: [0·a, Z]_SN). The library has no
                # big-bracket use of this node: a bracket on forms is another
                # node (the Koszul bracket, an algebroid's bracket)
                return MISMATCH
            if k.kind in ("vector", "multivector") and k.bundle is not None and not _is_tangent_bundle(k.bundle):
                return MISMATCH
        try:
            deg = _declared_attr(expr.bracket, "apply_degree", call=(expr.a, expr.b, registry),
                                 statement="grades its values")
        except ValueError:
            # a symbolic multivector degree: |a| + |b| − 1 as a polynomial
            ka, kb = _as_vector(a), _as_vector(b)
            if all(k.kind in ("function", "vector", "multivector") and isinstance(k.degree, Degree) for k in (ka, kb)):
                return _bundled(Kind("multivector", ka.degree + kb.degree - Degree.const(1)), [a, b])
            return UNKNOWN
        ok = ("function", "zero", "vector", "multivector")
        if a.kind in ok and b.kind in ok:
            # the multivector grading: |[a, b]| = |a| + |b| − 1 — a negative
            # degree is the zero ([f, g]_SN = 0), degree 0 a function
            # ([X, f]_SN = X(f)), degree 1 a vector (K-SAG F25G: typed, so the
            # SN rules fire on a typed site)
            n = deg.as_int() if isinstance(deg, Degree) else None
            if n is not None and n < 0:
                return ZERO
            if n == 0:
                return FUNCTION
            if n == 1:
                return _bundled(Kind("vector"), [a, b])
            return _bundled(Kind("multivector", deg), [a, b])
        return UNKNOWN
    shift = _type_attr(expr.bracket, "degree", statement="has this degree shift")
    if not isinstance(shift, Degree):
        return UNKNOWN
    if a.kind == "form" and b.kind == "form" and not (is_unknown(a.degree) or is_unknown(b.degree)):
        return _bundled(Kind("form", a.degree + b.degree + shift), [a, b])
    if a.kind == "vector" and b.kind == "vector" and shift == Degree.const(0):
        return _bundled(Kind("vector"), [a, b])
    return UNKNOWN


def _as_signature(k: Kind) -> Optional[Tuple[int, int]]:
    if k.kind == "tensor":
        return k.signature
    if k.kind == "vector":
        return (1, 0)
    if k.kind == "form" and k.concrete_degree is not None:
        return (0, k.concrete_degree)
    if k.kind == "multivector" and k.concrete_degree is not None:
        return (k.concrete_degree, 0)
    if k.kind == "function":
        return (0, 0)
    return None


#: :func:`_common_bundle` of parts living over two DIFFERENT known bundles
_CLASH = object()


def _common_bundle(parts):
    """The one bundle the KNOWN bundles of ``parts`` agree on (``None``: no
    part carries one), or :data:`_CLASH` when two known bundles differ —
    ``μ_E ∧ w`` of an E-form and a TM form lives in no one exterior algebra
    (K-SAG F25-3, F25G2 K3 K-1: it used to be melted into "no bundle")."""
    bundle = None
    for p in parts:
        if p.bundle is None:
            continue
        if bundle is None:
            bundle = p.bundle
        elif (not _same_bundle_id(bundle, p.bundle)):
            return _CLASH
    return bundle


def _bundled(k: Kind, parts) -> Kind:
    """``k`` over the common bundle of ``parts``; a MISMATCH when their known
    bundles differ (:func:`_common_bundle`)."""
    b = _common_bundle(parts)
    if b is _CLASH:
        return MISMATCH
    return Kind(k.kind, k.degree, k.signature, b, zero=k.zero)


def _form_or_lower(degree: Degree, bundle) -> Kind:
    """A form of the given degree after a lowering operator: concrete
    0 is a function, concrete negative is zero, otherwise a form (a
    symbolic degree stays symbolic)."""
    n = degree.as_int()
    if n is None:
        return Kind("form", degree, bundle=bundle)
    if n == 0:
        return FUNCTION
    if n < 0:
        return ZERO
    return Kind("form", degree, bundle=bundle)


def _kind_of_act(expr, registry) -> Kind:  # noqa: C901 - one dispatch
    """``degree(Act(D, a)) = action_shift(D, domain(a)) + degree(a)`` —
    only when ``D``'s homogeneous shift on that domain is known:
    ``X(f)`` a function, ``d: +1``, ``ι_X: −1``, ``ι_P: −p``,
    ``ℒ, ∇: 0``, ``♭/♯`` between vectors and 1-forms, an endomorphism
    on a vector. A vector field's ``Act`` on a form is NOT a Lie
    derivative — unknown."""
    from jacopy.algebra.derivation import Derivation
    from jacopy.central.calculus.bracket_calculus import ExteriorDerivative, LieDerivative
    from jacopy.central.objects.connection import CovariantOp
    from jacopy.central.objects.endomorphism import EndoVF
    from jacopy.central.objects.interior import Interior
    from jacopy.central.objects.multivector_interior import MultivectorInterior
    from jacopy.central.objects.musical import Flat, Sharp

    op, arg = expr.op, expr.arg
    hooked = _hooked_calculus(op)
    if hooked is not None:
        # an operator of a calculus graded by its own hooks (the tilde /
        # Lichnerowicz calculi): its slots are typed by THOSE hooks, never by
        # the TM table (K-SAG F25-3, lead decision on F25G2 K2 S-4)
        return _kind_of_hooked_act(op, arg, hooked, registry)
    from jacopy.central.objects.tilde_interior import TildeInterior

    if type(op) is TildeInterior:
        return _kind_of_tilde_interior(op, arg, registry)
    inner = kind_of(arg, registry)
    head = _as_vector(kind_of(op, registry))
    if head.kind in ("form", "multivector") and head.concrete_degree is not None and head.concrete_degree >= 1 \
            and not head.zero and not isinstance(op, (Symbol, Derivation)) \
            and type(op) not in _typed_operator_classes():
        # a VALUE of known non-operator kind in operator position — a p-form,
        # a p-vector (p ≥ 2) — acts on nothing: a known error (K-SAG F25G
        # positive typing; P lane: a(g) with a 1-form, so the operator-equation
        # gate refuses a = X on functions). A function acts by multiplication
        # (s(x) = s·x); a symbolic degree may be 0 — not decided here. An
        # abstract graded SYMBOL (a registry Graded(k)) and an operator class
        # (a Derivation, ♭, ♯, ι, …) are not values here: they may act.
        return MISMATCH
    if head.kind == "function" and not head.zero and not isinstance(op, Derivation):
        # a function in operator position acts by multiplication: s(x) = s·x
        # (ScalarActAsMultiplicationDefinition) — the kind of the product
        return kind_of(Product(op, arg), registry)
    if inner.kind == "zero":
        return ZERO
    if isinstance(op, (Interior, LieDerivative, CovariantOp)) and kind_of(op.vector, registry).kind == "zero":
        return ZERO if inner.kind != "unknown" else UNKNOWN  # ι_0, L_0, ∇_0: the zero operator
    if isinstance(op, MultivectorInterior) and kind_of(op.multivector, registry).kind == "zero":
        return ZERO if inner.kind != "unknown" else UNKNOWN
    if isinstance(op, ExteriorDerivative):
        from jacopy.central.tangent.exterior import CARTAN_TM

        if not _of_tm_calculus(op):
            # another bracket calculus' d acts on THAT calculus' forms: an
            # algebroid's E*-forms are typed when the calculus names its
            # bundle (K-SAG F25G: d_E f is an E 1-form, d_E of an E p-form an
            # E (p+1)-form, of a value of another bundle a mismatch); the tilde
            # / Lichnerowicz calculi name none — opaque (K-SAG F25, D5)
            B = _calculus_bundle(op)
            if B is None:
                return UNKNOWN
            if inner.kind == "function":
                return Kind("form", 1, bundle=B)
            if inner.kind == "form" and not is_unknown(inner.degree):
                if inner.bundle is not None and not _same_bundle_id(inner.bundle, B):
                    return MISMATCH
                return Kind("form", inner.degree + 1, bundle=B)
            if inner.known:
                return MISMATCH
            return UNKNOWN
        if inner.kind == "function":
            from jacopy.central.objects.bundle import TM

            return Kind("form", 1, bundle=TM)  # d of a function: a TM 1-form
        if inner.bundle is not None and not _is_tangent_bundle(inner.bundle):
            return MISMATCH  # the TM d of a form of another bundle (K-SAG F25, T2a-V)
        if inner.kind == "form" and not is_unknown(inner.degree):
            return Kind("form", inner.degree + 1, bundle=inner.bundle)
        if inner.known and inner.kind not in ("form",):
            # the TM d acts on functions and forms: d of a vector field, a
            # multivector, a tensor or an operator is a known error (K-SAG
            # F25-3: d(d(X)) → 0 fired on a typed-looking site)
            return MISMATCH
        return UNKNOWN
    if isinstance(op, Interior):
        # ι_X lowers a q-form to a (q−1)-form only for a CERTIFIED
        # vector X (p = 1); ι of a bivector / function / composition /
        # undeclared symbol is not typed here (ι_Λ dh would be the
        # VECTOR Λ♯dh in the other contraction convention) — unknown.
        vk = kind_of(op.vector, registry)
        if vk.kind != "vector":
            return UNKNOWN
        if inner.kind == "function":
            return ZERO
        if inner.kind == "form" and not is_unknown(inner.degree):
            # the vector must be a section of the form's bundle: an
            # E-section (or [u,v]_E) does not contract a TM form
            if vk.bundle is not None and inner.bundle is not None:
                if (not _same_bundle_id(vk.bundle, inner.bundle)):
                    return MISMATCH  # a section of one bundle does not contract a form of another
            elif is_section_valued(op.vector) and inner.bundle is not None and _is_tangent_bundle(inner.bundle):
                return MISMATCH
            return _form_or_lower(inner.degree - 1, inner.bundle)
        return UNKNOWN
    if isinstance(op, MultivectorInterior):
        p = kind_of(op.multivector, registry)
        if p.kind in ("vector", "multivector") and not is_unknown(p.degree) and p.degree != op.multivector_degree:
            return UNKNOWN  # the registry contradicts the node's stated degree
        p_ok = (
            p.kind in ("vector", "multivector")
            and as_concrete(p.degree) is not None
            and as_concrete(p.degree) >= 1
        )
        if inner.kind == "function":
            # ι_P f = 0 only for a certified p-vector P, p ≥ 1
            return ZERO if p_ok else UNKNOWN
        if (
            inner.kind == "form"
            and p.kind in ("vector", "multivector")
            and not (is_unknown(inner.degree) or is_unknown(p.degree))
        ):
            if p.bundle is not None and inner.bundle is not None and not _same_bundle_id(p.bundle, inner.bundle):
                # a multivector of one bundle does not contract a form of another
                # (K-SAG F25-3, F25G2 T2a K-1: ι_{u∧v}(α∧β), u, v E-sections)
                return MISMATCH
            return _form_or_lower(inner.degree - p.degree, inner.bundle)
        return UNKNOWN
    if isinstance(op, (LieDerivative, CovariantOp)):
        # type-preserving — along a CERTIFIED vector direction only
        # (ℒ_Λ h, ∇_{X∘Y} h, ℒ_W h with W undeclared: unknown)
        vk = kind_of(op.vector, registry)
        if vk.kind != "vector":
            return UNKNOWN
        if isinstance(op, LieDerivative):
            from jacopy.central.tangent.exterior import CARTAN_TM

            B = _calculus_bundle(op)
            if not _of_tm_calculus(op) and B is not None and vk.bundle is not None \
                    and not _same_bundle_id(vk.bundle, B):
                return MISMATCH  # L^E along a section of another bundle (K-SAG F25G)
            if _of_tm_calculus(op):
                if inner.bundle is not None and not _is_tangent_bundle(inner.bundle):
                    return MISMATCH  # the TM Lie derivative of another bundle's value (T2a-V: L_X u_E)
                # the DIRECTION is a section of the calculus' bundle, as ι_X's
                # vector is (K-SAG F25-R: L_u α with u an E-section was a form)
                if vk.bundle is not None and not _is_tangent_bundle(vk.bundle):
                    return MISMATCH
                if vk.bundle is None and is_section_valued(op.vector):
                    return MISMATCH
            elif vk.bundle is not None and inner.bundle is not None and not _same_bundle_id(vk.bundle, inner.bundle):
                return MISMATCH  # a section of one bundle does not differentiate a value of another
        if isinstance(op, CovariantOp) and vk.bundle is not None and op.bundle is not None \
                and not _same_bundle_id(vk.bundle, op.bundle):
            # ∇ of a connection on B differentiates along sections of B (TM for
            # an ordinary connection on TM, A for an A-connection): ∇_u f with u
            # an E-section and ∇ on TM is no derivative (K-SAG F25G T2a S2)
            return MISMATCH
        return inner
    if isinstance(op, Flat):
        # the musical maps act fibrewise: ♭X lives in the bundle of X, ♯a in
        # that of a (K-SAG F25G K3 K-3: a bundle-less ♯a was a direction of
        # every base)
        if inner.kind != "vector":
            return UNKNOWN
        return Kind("form", 1, bundle=inner.bundle if inner.bundle is not None else kind_of(op.metric, registry).bundle)
    if isinstance(op, Sharp):
        if not (inner.kind == "form" and inner.degree == Degree.const(1)):
            return UNKNOWN
        return Kind("vector", bundle=inner.bundle if inner.bundle is not None else kind_of(op.bivector, registry).bundle)
    if isinstance(op, EndoVF):
        # m(X) IS a vector field (the image is held in the node): on a
        # function it gives a function; m(X) applied to a vector Y is a
        # composition, not typed
        return FUNCTION if inner.kind == "function" else UNKNOWN
    ok_kind = _as_vector(kind_of(op, registry))  # a 1-vector acts as the vector field it is
    if ok_kind.kind == "vector" and ok_kind.bundle is not None and not _is_tangent_bundle(ok_kind.bundle):
        # a section of a bundle other than TM does not act on anything (only
        # its anchor ρ(u) does): a known error, not an opaque value (K-SAG F25G
        # K3 S-3: v(f) with v an A-section; T2a S2: u(f) with u ∈ Γ(G))
        return MISMATCH
    if is_section_valued(op):
        # a section VALUE whose node carries no bundle (a bare-name structure
        # value): it does not act on functions either, but its bundle is not
        # shown — untyped
        return UNKNOWN
    if is_operator_factor(ok_kind, op) and ok_kind.kind == "vector" and inner.known \
            and inner.kind not in ("function", "zero") \
            and not (inner.kind in ("form", "multivector") and inner.concrete_degree is None):
        # a vector field acts on FUNCTIONS: X(u) with u a section, X(α) with α
        # a form are no values (K-SAG F25G K2 K-3, K3 K-2)
        return MISMATCH
    if isinstance(op, Product) and ok_kind.kind == "operator" and _composes_function_operators(op, registry):
        # a composition of vector fields and function multiplications (X·Y,
        # X·f) maps functions to functions — and acts on nothing else
        if inner.kind == "function":
            return FUNCTION
        if inner.known and not (inner.kind in ("form", "multivector") and inner.concrete_degree is None):
            return MISMATCH
    if not isinstance(op, Derivation) and inner.kind == "function":
        # a vector-valued operator node ([X,Y] = XY − YX of two vector
        # fields, Λ♯(dh), …) acting on a function is a function — only
        # when the vector is (or may be) TANGENT
        ok = _as_vector(kind_of(op, registry))
        if ok.kind == "vector" and (
            ok.bundle is None or _is_tangent_bundle(ok.bundle)
        ):
            return FUNCTION
    if isinstance(op, Derivation):
        lift = _type_attr(op, "wedge_degree", statement="has this exterior degree")
        if isinstance(lift, Degree) and lift == Degree.const(1):
            # a vector field acting on a function is a function
            return FUNCTION if inner.kind == "function" else UNKNOWN
        if (
            not isinstance(lift, Degree)
            and _type_attr(op, "degree", statement="has this degree") == Degree.const(0)
            and inner.kind == "function"
        ):
            # a degree-0 derivation of C∞(M) maps functions to
            # functions (X(f), ∇_X f, [X,Y](f), L_X f)
            return FUNCTION
    return UNKNOWN



# --------------------------------------------------------------------- #
# Operand typing of composite library nodes (K-SAG F25, roots 1 and 4)  #
# --------------------------------------------------------------------- #
#
# A composite node's value type is read from its OPERANDS, never from its
# class alone: ``[u, v]_E`` is a section of E only for sections u, v of
# one non-tangent bundle, ``⟨α, X⟩`` a function only for a 1-form α and a
# vector X of the same bundle. Each operand is checked against its slot:
#
# * ``"ok"`` — known to fit (the numeral 0 / a zero fits every slot);
# * ``"unknown"`` — not known (an undeclared symbol, an unknown bundle):
#   the node's kind is UNKNOWN, never guessed;
# * ``"mismatch"`` — known NOT to fit (a 2-form in a 1-form slot, a TM
#   vector in an E-section slot, too many arguments): the node's kind is
#   MISMATCH, which every enclosing node carries (a known error).
#
# A node with such a typing CONTRACT (:func:`has_typing_contract`) whose
# kind is unknown is UNTYPED: the prove gate (:func:`jacopy.proof.result.check_goal`)
# does not let it close, and the typed zero judgment does not drop it.

_OK, _UNK, _BAD = "ok", "unknown", "mismatch"


def _worst(verdicts) -> str:
    verdicts = list(verdicts)
    if _BAD in verdicts:
        return _BAD
    if _UNK in verdicts:
        return _UNK
    return _OK


def _verdict_kind(verdict: str, value: Kind) -> Kind:
    if verdict == _BAD:
        return MISMATCH
    if verdict == _UNK:
        return UNKNOWN
    return value


def _same(b1, b2) -> str:
    """Two bundles: the same (ok), different (mismatch), or one unknown."""
    if b1 is None or b2 is None:
        return _UNK
    return _OK if _same_bundle_id(b1, b2) else _BAD


def _fits(k: Kind, want: str, degree=None) -> str:
    """Does a value of kind ``k`` fit a slot of kind ``want`` (``"vector"``,
    ``"form"``, ``"multivector"``, ``"function"``, ``"section"`` — a vector
    of a non-tangent bundle —, ``"tangent"`` — a vector of TM)?"""
    if k.kind == "zero":
        return _OK
    if k.kind == "mismatch":
        return _BAD
    if k.kind == "unknown":
        return _UNK
    if want == "any":
        return _OK  # a typed value of some kind (a slot the node does not type further)
    if isinstance(want, tuple):
        # ("section", bundle): a section of THAT bundle (identity by
        # core.trust.same_bundle; a node that does not carry its bundle is not
        # judged on it)
        name, bundle = want
        if k.kind == "multivector" and k.concrete_degree == 1:
            k = Kind("vector", bundle=k.bundle)
        if k.kind != "vector":
            return _BAD
        if k.bundle is None:
            # positive typing (K-SAG F25G K3 K-3): a slot of ONE named bundle
            # takes a value shown to be of that bundle; one whose node carries
            # no bundle is not shown to fit
            return _UNK
        return _OK if _same_bundle_id(k.bundle, bundle) else _BAD
    if want in ("vector", "section", "tangent") and k.kind == "multivector" and k.concrete_degree == 1:
        k = Kind("vector", bundle=k.bundle)  # a 1-vector is a vector
    if want in ("section", "tangent"):
        if k.kind != "vector":
            return _BAD
        if k.bundle is None:
            return _OK  # the node does not carry its bundle: not judged on it (see _one_bundle)
        tangent = _is_tangent_bundle(k.bundle)
        return _OK if tangent == (want == "tangent") else _BAD
    if want == "function":
        return _OK if k.kind == "function" else _BAD
    if k.kind != want:
        return _BAD
    if degree is not None and not k.zero:
        c = k.concrete_degree
        if c is None:
            return _UNK
        return _OK if c == degree else _BAD
    return _OK


def _bundles_of(kinds):
    return [k.bundle for k in kinds if k.kind not in ("zero",)]


def _one_bundle(kinds) -> Tuple[str, object]:
    """``(verdict, bundle)``: the operands' KNOWN bundles agree (a known
    pair that differs is a mismatch). A value whose node does not carry a
    bundle (an abstract ``Graded`` symbol, ``d`` of a calculus that does
    not name its bundle, a section value of a structure that records only
    its name) is not judged on the bundle — the J-004 boundary: such nodes
    hold no bundle identity to compare (K-SAG F25 decision D4)."""
    bundles = [b for b in _bundles_of(kinds) if b is not None]
    if not bundles:
        return _OK, None
    first = bundles[0]
    for b in bundles[1:]:
        if not _same_bundle_id(first, b):
            return _BAD, None
    return _OK, first


def _kind_of_pairing(expr, registry) -> Kind:
    """``⟨α, X⟩``: a FUNCTION for a 1-form ``α`` and a vector ``X`` of the
    same bundle (THE evaluation typing; the typed zero judgment reads it)."""
    for head, other in ((expr.alpha, expr.X), (expr.X, expr.alpha)):
        hooked = _hooked_value_calculus(head)
        if hooked is not None:
            # a form of a calculus graded by its own hooks (⟨d̃f, α⟩): its
            # argument is a SECTION of that calculus (K-SAG F25-3, F25G2 K2 S-4)
            return _kind_of_hooked_eval(hooked, head, (other,), registry)
    ka, kx = kind_of(expr.alpha, registry), kind_of(expr.X, registry)
    # the node stores the pair symmetrically (core.pairing): the 1-form may
    # stand in either slot
    v = _worst([_fits(ka, "form", 1), _fits(kx, "vector")])
    if v != _OK:
        swapped = _worst([_fits(kx, "form", 1), _fits(ka, "vector")])
        if swapped == _OK or (swapped == _UNK and v == _BAD):
            v = swapped
    if v == _OK:
        v = _one_bundle([ka, kx])[0]
    return _verdict_kind(v, FUNCTION)


def _kind_of_multi_eval(expr, registry) -> Kind:
    """``h(a₁, …, a_k)``: a ``p``-form on ``k ≤ p`` vectors (a ``p``-vector
    on ``k ≤ p`` 1-forms) of its bundle is a function for ``k = p`` and a
    ``(p−k)``-form (``(p−k)``-vector) otherwise; a ``(0, r)``-tensor on
    ``k ≤ r`` vectors (``(q, 0)`` on ``k ≤ q`` 1-forms) a function or a
    tensor. More arguments than the head takes, an argument of the wrong
    kind or bundle: a MISMATCH; an untyped head or argument: unknown."""
    hooked = _hooked_value_calculus(expr.head)
    if hooked is not None:
        # a form of a calculus graded by its own hooks ((d̃X)(α, β)): its
        # arguments are SECTIONS of that calculus (K-SAG F25-3, F25G2 K2 S-4)
        return _kind_of_hooked_eval(hooked, expr.head, expr.args, registry)
    head = kind_of(expr.head, registry)
    args = [kind_of(a, registry) for a in expr.args]
    k = len(args)
    if head.kind == "zero":
        return ZERO
    if head.kind == "mismatch" or any(a.kind == "mismatch" for a in args):
        return MISMATCH
    if head.kind == "unknown":
        return UNKNOWN
    if head.kind == "tensor":
        sig = head.signature
        if not sig or len(sig) != 2:
            return UNKNOWN
        q, r = sig
        if q == 0 and 1 <= k <= r:
            want, deg, rest = "vector", None, r - k
        elif r == 0 and 1 <= k <= q:
            want, deg, rest = "form", 1, q - k
        elif k == 0:
            return UNKNOWN
        elif k > q + r:
            return MISMATCH  # more arguments than slots
        else:
            # a MIXED (q, r) tensor: each argument a vector or a 1-form (the
            # slot order is the tensor's own convention, not judged here)
            v = _worst(_worst([_fits(a, "vector"), _fits(a, "form", 1)]) if a.kind not in ("vector", "form")
                       else (_OK if a.kind == "vector" else _fits(a, "form", 1)) for a in args)
            return _verdict_kind(v, FUNCTION) if (k == q + r or v != _OK) else UNKNOWN
        v = _worst(_fits(a, want, deg) for a in args)
        if v == _OK:
            v = _one_bundle([head] + args)[0] if head.bundle is not None else _worst(
                [_one_bundle(args)[0]])
        value = FUNCTION if rest == 0 else Kind("tensor", signature=(0, rest) if q == 0 else (rest, 0), bundle=head.bundle)
        return _verdict_kind(v, value)
    if head.kind not in ("form", "multivector"):
        return MISMATCH  # a function / vector / operator is not evaluated on slots
    p = head.concrete_degree
    if p is None:
        return UNKNOWN
    if not 1 <= k <= p:
        return MISMATCH
    want, deg = ("vector", None) if head.kind == "form" else ("form", 1)
    v = _worst(_fits(a, want, deg) for a in args)
    if v == _OK:
        v = _one_bundle([head] + args)[0]
    if k == p:
        return _verdict_kind(v, FUNCTION)
    return _verdict_kind(v, Kind(head.kind, p - k, bundle=head.bundle))


def _kind_of_lie_bracket_vf(expr, registry) -> Kind:
    """``[X, Y]_VF``: a vector field on M for two vector fields on M."""
    kx, ky = kind_of(expr.X, registry), kind_of(expr.Y, registry)
    v = _worst([_fits(kx, "tangent"), _fits(ky, "tangent")])
    tm = next((k.bundle for k in (kx, ky) if k.kind == "vector" and k.bundle is not None), None)
    return _verdict_kind(v, Kind("vector", bundle=tm))


def _node_section_bundle(expr, registry):
    """The bundle of an algebroid node's identity (lane K's
    :func:`jacopy.central.algebroid.context.section_bundle`); ``None`` for
    a bare-name node."""
    from jacopy.central.algebroid.context import section_bundle

    return section_bundle(expr, registry)


def _algebroid_kind(expr, registry) -> Optional[Kind]:
    """The algebroid layer's composite nodes, typed from their operands;
    ``None`` for any other node."""
    from jacopy.central.algebroid.context import (
        AlgebroidBracket,
        AnchoredVF,
        CoboundaryForm,
        EMetric,
        LocalityOperator,
        MetricSharp,
    )
    from jacopy.central.objects.bundle import TM

    t = type(expr)
    # THE node's bundle is its identity (lane K, section_bundle): a node
    # with a carrier types its operands against the carrier's bundle and
    # its value is a section of it; a bare-name node (no identity) is typed
    # from its operands only (decision D4) — K-SAG F25 merge, M-1
    node_bundle = _node_section_bundle(expr, registry)
    own = [] if node_bundle is None else [Kind("vector", bundle=node_bundle)]
    if t is AlgebroidBracket:
        ks = [kind_of(expr.u, registry), kind_of(expr.v, registry)]
        v = _worst(_fits(k, "section") for k in ks)
        bv, b = _one_bundle(own + ks)
        return _verdict_kind(_worst([v, bv]), Kind("vector", bundle=b))
    if t is EMetric:
        ks = [kind_of(expr.u, registry), kind_of(expr.v, registry)]
        v = _worst([_worst(_fits(k, "section") for k in ks), _one_bundle(own + ks)[0]])
        return _verdict_kind(v, FUNCTION)
    if t is AnchoredVF:
        k = kind_of(expr.section, registry)
        return _verdict_kind(_worst([_fits(k, "section"), _one_bundle(own + [k])[0]]), Kind("vector", bundle=TM))
    if t is LocalityOperator:
        # L(α, u, v): α a 1-form of E (an E*-section), u, v sections of E
        a, u, w = (kind_of(x, registry) for x in expr.rewritable_slots)
        v = _worst([_fits(a, "form", 1), _fits(u, "section"), _fits(w, "section")])
        bv, b = _one_bundle(own + [a, u, w])
        return _verdict_kind(_worst([v, bv]), Kind("vector", bundle=b))
    if t is MetricSharp:
        k = kind_of(expr.form, registry)
        v = _fits(k, "form", 1)
        b = k.bundle if k.kind == "form" else None
        if own:
            bv, b = _one_bundle(own + [k])
            v = _worst([v, bv])
        if v == _OK and k.kind == "form":
            if b is None:
                v = _UNK
            elif _is_tangent_bundle(b):
                v = _BAD
        return _verdict_kind(v, Kind("vector", bundle=b))
    if t is CoboundaryForm:
        k = kind_of(expr.function, registry)
        return _verdict_kind(_fits(k, "function"), Kind("form", 1, bundle=expr.bundle))
    from jacopy.central.algebroid.operators import Jacobiator

    if t is Jacobiator:
        # J(u, v, w) of three sections of the algebroid (TM vectors for the
        # tangent algebroid): a section of the same bundle (T2a-V: J_E(X,Y,Z)
        # of TM fields for a non-tangent E is ill-typed)
        want = "tangent" if expr.tangent else "section"
        ks = [kind_of(x, registry) for x in expr.sections]
        nb = _node_section_bundle(expr, registry)
        bv, b = _one_bundle(([] if nb is None else [Kind("vector", bundle=nb)]) + ks)
        return _verdict_kind(_worst([_worst(_fits(k, want) for k in ks), bv]),
                             Kind("vector", bundle=b if b is not None else (TM if expr.tangent else None)))
    return None


def _operator_kind(expr, registry) -> Optional[Kind]:
    """The parametric calculus operators, typed from their parameter:
    ``ι_X``, ``L_X``, ``∇_X`` along a vector, ``ι_P`` by a multivector of
    the node's degree. ``None`` for any other node."""
    from jacopy.central.calculus.bracket_calculus import LieDerivative
    from jacopy.central.objects.connection import CovariantOp
    from jacopy.central.objects.interior import Interior
    from jacopy.central.objects.multivector_interior import MultivectorInterior

    t = type(expr)
    from jacopy.central.objects.endomorphism import EndoVF

    if t is EndoVF:
        # m(X): the image of a vector under a bundle endomorphism — a vector of
        # X's bundle (K-SAG F25G positive typing: typed from its operand, so a
        # direction m(U) is a section of U's bundle)
        k = _as_vector(kind_of(expr.arg, registry))
        return _verdict_kind(_fits(k, "vector"), Kind("vector", bundle=k.bundle if k.kind == "vector" else None))
    if t is LieDerivative:
        from jacopy.central.tangent.exterior import CARTAN_TM

        if not _of_tm_calculus(expr):
            B = _calculus_bundle(expr)
            if B is None:
                hooked = _hooked_calculus(expr)
                if hooked is None:
                    return None
                # another calculus' L (L̃_α along a 1-form …): typed by THAT
                # calculus' section hook (K-SAG F25-3, F25G2 K2 S-4)
                return _verdict_kind(_calc_slot(hooked, expr.vector, "section", registry), Kind("operator"))
            # an algebroid's L^E along a section of E (K-SAG F25G)
            return _verdict_kind(_fits(kind_of(expr.vector, registry), ("section", B)), Kind("operator"))
    if t is LieDerivative:
        # the Cartan-TM L differentiates along a vector field of M (K-SAG F25G
        # K3 K-1: L_u with u an E-section is no operator of this calculus)
        return _verdict_kind(_fits(kind_of(expr.vector, registry), "tangent"), Kind("operator"))
    if t is CovariantOp:
        k = kind_of(expr.vector, registry)
        v = _fits(k, "vector")
        if v == _OK and k.kind == "vector" and k.bundle is not None and expr.bundle is not None:
            v = _OK if _same_bundle_id(k.bundle, expr.bundle) else _BAD
        return _verdict_kind(v, Kind("operator"))
    if t is Interior:
        return _verdict_kind(_fits(kind_of(expr.vector, registry), "vector"), Kind("operator"))
    if t is MultivectorInterior:
        k = kind_of(expr.multivector, registry)
        if k.kind == "zero":
            return Kind("operator")
        if k.kind == "vector":
            v = _OK if expr.multivector_degree == Degree.const(1) else _BAD
        elif k.kind == "multivector":
            v = _OK if k.degree == expr.multivector_degree else (_UNK if is_unknown(k.degree) else _BAD)
        else:
            v = _fits(k, "multivector")
        return _verdict_kind(v, Kind("operator"))
    return None


def typed_from_operands(value: Kind, slots, registry=None, *, one_bundle=False) -> Kind:
    """THE helper of the ``value_kind`` protocol: ``value`` when every
    operand fits its slot, else ``MISMATCH`` (an operand known not to
    fit) or ``UNKNOWN`` (an operand not shown to fit). ``slots``: pairs
    ``(operand, want)`` or triples ``(operand, want, degree)``; ``want``
    one of ``"function"``, ``"vector"``, ``"form"``, ``"multivector"``,
    ``"section"`` (a vector of a non-tangent bundle), ``"tangent"`` (a
    vector of TM), or a library verdict function ``(x, registry)``.
    ``one_bundle``: the operands moreover live in one
    bundle."""
    kinds, verdicts = [], []
    for slot in slots:
        x, want = slot[0], slot[1]
        degree = slot[2] if len(slot) > 2 else None
        k = kind_of(x, registry)
        kinds.append(k)
        if callable(want):
            # a slot the NODE's package types further (the ROLE of a Bourbaki
            # value, K-SAG F25-3): a library verdict function (x, registry) →
            # "ok" / "unknown" / "mismatch"; anything else is not shown
            v = want(x, registry)
            verdicts.append(v if v in (_OK, _UNK, _BAD) else _UNK)
            continue
        verdicts.append(_fits(k, want, degree))
    v = _worst(verdicts)
    if v == _OK and one_bundle:
        v = _one_bundle(kinds)[0]
    return _verdict_kind(v, value)


def is_one_form(x, registry=None) -> bool:
    """``x`` is a 1-form by THE typing (:func:`kind_of`: a form of concrete
    degree 1 — a 1-VECTOR has degree 1 too and is no 1-form)."""
    k = kind_of(x, registry)
    return k.kind == "form" and k.concrete_degree == 1


def is_one_form_leg(x, registry=None) -> bool:
    """A 1-form leg of a contraction: a 1-form by THE typing; a value the
    typing does not compute (an opaque value of another calculus, ``ι_v β``
    with a tilde contraction ``v``) by the degree law
    (:func:`~jacopy.algebra.derivation.degree_of` = 1). A value KNOWN to be
    anything else — a 1-VECTOR, a 2-form — is no leg (T2b L1-3)."""
    k = kind_of(x, registry)
    if k.known:
        return k.kind == "form" and k.concrete_degree == 1
    from jacopy.algebra.derivation import degree_of  # noqa: WPS433
    from jacopy.core.symbolic_degree import Degree as _Degree

    try:
        return degree_of(x, registry) == _Degree.const(1)
    except ValueError:
        return False


def not_a_form_factor(c, registry=None) -> bool:
    """Is ``c`` KNOWN by THE typing to be no form (nor function): a vector,
    a multivector, a tensor, an operator, a mismatch? A product of forms is
    the transient spelling of their wedge; a factor known to be anything
    else makes it a composition (``α·P`` with a bivector ``P``), never a
    wedge (K-SAG F25-R, T2a K2). An UNKNOWN kind (an opaque value of
    another calculus) is not decided here."""
    k = kind_of(c, registry)
    return k.kind not in ("form", "function", "zero", "unknown")


def is_ill_typed(expr, registry=None) -> bool:
    """Is ``expr`` KNOWN to be ill-typed: its :func:`kind_of` is ``mismatch``
    — the node itself or ANY node below it (:func:`kind_of` carries a known
    type error up through every edge, so ``g·π♯(w)``, ``π♯(w)∧a``,
    ``−π♯(w)`` are as ill-typed as ``π♯(w)``)? THE one mismatch predicate
    (F25G T1 K-1 / R-3: the prove gate's ``check_goal`` and the normalizers
    give one answer). Unknown is not ill-typed."""
    return kind_of(expr, registry).kind == "mismatch"


def has_typing_contract(expr, registry=None) -> bool:
    """Does ``expr``'s (library) class type its value from its operands
    (the composite typing above, or the ``value_kind`` protocol)? Such a
    node of UNKNOWN kind is untyped: an operand of it could not be typed
    for its slot (K-SAG F25). An APPLICATION ``D(x)`` has a contract when
    its operator's action is declared: a calculus operator (``d``, ``ι``,
    ``L``, ``ι_P``, ``∇``, ``♯``, ``♭``, an endomorphism, ``ι̃``) or a
    vector (field); an opaque operator (a symbol, an abstract
    ``Derivation``, a composition) has none — free algebra."""
    from jacopy.core.trust import class_grant, is_library_class

    t = type(expr)
    if not is_library_class(t):
        return False
    from jacopy.algebra.derivation import Act

    if t is Act:
        op = expr.op
        if type(op) in _typed_operator_classes():
            # d and L of ANOTHER bracket calculus (an algebroid's, the tilde
            # / Lichnerowicz calculi) act on that calculus' own forms, which
            # this table does not type: opaque there
            from jacopy.central.calculus.bracket_calculus import ExteriorDerivative, LieDerivative

            if isinstance(op, (ExteriorDerivative, LieDerivative)):
                # a calculus that names its bundle is typed too (K-SAG F25G); so
                # is one graded by its own hooks, slot by slot (K-SAG F25-3)
                return _of_tm_calculus(op) or _calculus_bundle(op) is not None or _hooked_calculus(op) is not None
            return True
        from jacopy.central.objects.tilde_interior import TildeInterior

        if type(op) is TildeInterior:
            return True  # ι̃_ω V types its 1-form and its multivector (K-SAG F25-3)
        try:
            return kind_of(op, registry).kind == "vector"
        except Exception:  # noqa: BLE001 - an untypeable operator declares nothing
            return False
    if t in _contract_classes():
        return True
    return callable(class_grant(expr, "value_kind"))


@functools.cache
def _typed_operator_classes():
    from jacopy.central.calculus.bracket_calculus import ExteriorDerivative, LieDerivative
    from jacopy.central.objects.connection import CovariantOp
    from jacopy.central.objects.endomorphism import EndoVF
    from jacopy.central.objects.interior import Interior
    from jacopy.central.objects.multivector_interior import MultivectorInterior
    from jacopy.central.objects.musical import Flat, Sharp
    return frozenset({ExteriorDerivative, LieDerivative, CovariantOp, EndoVF, Interior, MultivectorInterior,
                      Flat, Sharp})


@functools.cache
def _contract_classes():
    from jacopy.algebra.lie_bracket_vf import LieBracketVF
    from jacopy.central.algebroid.context import (
        AlgebroidBracket,
        AnchoredVF,
        CoboundaryForm,
        EMetric,
        LocalityOperator,
        MetricSharp,
    )
    from jacopy.central.calculus.bracket_calculus import LieDerivative
    from jacopy.central.objects.connection import CovariantOp
    from jacopy.central.objects.endomorphism import EndoVF
    from jacopy.central.objects.interior import Interior
    from jacopy.central.objects.multivector_interior import MultivectorInterior
    from jacopy.central.objects.partial_eval import PartialEval
    from jacopy.core.multi_eval import MultiEval
    from jacopy.core.pairing import Pairing

    return frozenset({
        LieBracketVF, AlgebroidBracket, AnchoredVF, CoboundaryForm, EMetric, LocalityOperator,
        MetricSharp, LieDerivative, CovariantOp, Interior, MultivectorInterior, MultiEval, Pairing, PartialEval,
        EndoVF,
    })


def _composite_kind(expr, registry) -> Optional[Kind]:
    """The kind of a composite library node typed from its operands
    (algebroid nodes, parametric operators, the ``value_kind`` protocol of
    a LIBRARY class), or ``None`` (not such a node)."""
    from jacopy.core.trust import class_grant, is_library_class

    if not is_library_class(type(expr)):
        return None
    k = _algebroid_kind(expr, registry)
    if k is None:
        k = _operator_kind(expr, registry)
    if k is None:
        proto = class_grant(expr, "value_kind")
        if callable(proto):
            try:
                k = proto(expr, registry)
            except Exception:  # noqa: BLE001 - a failing typing types nothing
                return UNKNOWN
            if not isinstance(k, Kind):
                return UNKNOWN
    return k

__all__ = [
    "Kind",
    "has_typing_contract",
    "typed_from_operands",
    "kind_of",
    "kind_cache",
    "has_vector_content",
    "is_ill_typed",
    "user_declared_kind",
    "is_one_form",
    "is_one_form_leg",
    "not_a_form_factor",
    "is_section_valued",
    "wedge_factor_degree",
    "UNKNOWN",
    "ZERO",
    "FUNCTION",
    "MISMATCH",
]
