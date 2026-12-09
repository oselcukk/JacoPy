"""
The common TYPE query — kind, exterior degree and owning bundle of an
expression. Three principles: a degree is not a type, a foreign
bundle is not unknown, and a known mixed sum is not unknown.

:func:`kind_of` returns a :class:`Kind` with

* ``kind`` — ``"function"``, ``"vector"``, ``"form"``,
  ``"multivector"``, ``"tensor"``, ``"operator"``, ``"valued_form"`` (a
  form with values in a vector bundle, :attr:`Kind.values`), ``"zero"``,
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
# THE typing bundle identity (K-SAG F25-4 T5, F25G3 K4X-C M-1): equal bundles, and the tangent bundle in
# every dimension flavour is one bundle (two declared dimensions must agree) — d f of the dimensionless TM
# pairs with a vector of tangent_bundle(dim=3). core.trust.same_bundle stays the trust identity.
from jacopy.central.objects.operand import same_bundle as _same_bundle_id
# THE unification of several operands' bundles (K-SAG F25-5 B, root class KS-9): the typing identity is a
# compatibility (TM ≈ TM(dim=3), TM ≈ TM(dim=2), not TM(dim=3) ≈ TM(dim=2)), so a multi-operand check unifies,
# carrying the most specific bundle, and never compares each operand with a fixed reference.
from jacopy.central.objects.operand import unify_bundles as _unify_bundles
from jacopy.core.trust import declared_attr as _declared_attr
from jacopy.core.trust import declared_value as _declared_value
from jacopy.core.trust import library_value as _library_value
from jacopy.core.trust import user_stated as _user_stated

import functools
import threading
from dataclasses import dataclass, field, replace
from dataclasses import replace as _with_fields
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


#: :func:`_common_bundle` of parts living over two DIFFERENT known bundles. A
#: verdict, never a bundle: :class:`Kind` refuses to carry it (K-SAG F25-4 T5,
#: F25G3 K4 S-1 — a caller that forgot to test for it stored it as a bundle)
_CLASH = object()


_DEFAULT_DEGREES = {"function": Degree.const(0), "zero": Degree.const(0), "vector": Degree.const(1)}


@dataclass(frozen=True)
class Kind:
    kind: str
    degree: DegreeOrUnknown = Unknown
    signature: Optional[Tuple[int, int]] = None
    bundle: object = None
    #: the value is a ZERO of this type (THE single zero rule, K-SAG F25-5 Z):
    #: zeroness is computed AFTER the typing, so a zero is the zero OF the
    #: computed type — ``0·x`` has exactly the type of ``x`` (kind, degree,
    #: bundle) and fits exactly the slots ``x`` fits; ``0·w`` of a 2-form is no
    #: 1-form. The bare numeral is :data:`ZERO` (the zero of whatever space its
    #: slot asks for). Not part of the type's identity.
    zero: bool = field(default=False, compare=False)
    #: on a ``zero``: its family and bundle are fixed but its DEGREE is not —
    #: the bare numeral 0 under an operator that fixes the family of its value
    #: but not the degree (``d(0)``, ``ι_X(0)``, ``ι_P(0)``, ``⋆0``). Such a zero
    #: fits its family at any degree; a typed ``0·x`` never has it (its degree
    #: is ``x``'s). Not part of the type's identity.
    any_degree: bool = field(default=False, compare=False)
    #: on a ``mismatch`` whose cause is a SYMBOLIC degree (K-SAG F25-T4): the
    #: equation ``(degree, wanted)`` under which the slot would fit — the
    #: expression is well typed only at that value, and no degree is ever read
    #: from an evaluation's arity. Not part of the type's identity.
    equation: Optional[Tuple[object, int]] = field(default=None, compare=False)
    #: the signature ``(q, r)`` of a tensor when an entry is a SYMBOLIC
    #: :class:`Degree` (``h ⊗ a`` with ``h`` a ``k``-form: ``(0, k + 1)``);
    #: ``signature`` stays the concrete-int signature (K-SAG F25-T4)
    sym_signature: Optional[Tuple[object, object]] = None
    #: a ``"valued_form"`` (a form with values in a vector bundle, Ω^p(M; E):
    #: ``e^b·e_a``, ``α·β·[u, v]_E``): the Kind of its VALUES (a vector of E, a
    #: multivector, a tensor); ``degree`` is the form degree, ``bundle`` the
    #: base the form lives on (K-SAG F25-T4). Part of the type's identity.
    values: Optional["Kind"] = None
    #: an INHOMOGENEOUS tensor (``T + S`` of different signatures, an element of
    #: T(M) = ⊕ T^{q,r}): the signatures ``(q, r)`` of its components (K-SAG
    #: F25-T4). Part of the type's identity.
    parts: Optional[frozenset] = None

    def __post_init__(self) -> None:
        if self.bundle is _CLASH:
            raise TypeError("a bundle clash is a mismatch, not a bundle: test _common_bundle's result")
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
        if self.kind != other.kind or self.signature != other.signature or self.sym_signature != other.sym_signature:
            return False
        if self.values != other.values:
            return False
        if self.degree != kind_degree(other):
            return False
        if self.bundle is not None and other.bundle is not None and (not _same_bundle_id(self.bundle, other.bundle)):
            return False
        return True


UNKNOWN = Kind("unknown")
ZERO = Kind("zero")
FUNCTION = Kind("function")
MISMATCH = Kind("mismatch")


def kind_degree(k: Kind) -> DegreeOrUnknown:
    """THE read of a TYPING's degree (``Kind.degree``) where the value is not
    shown a ``Kind`` by its binding (a parameter, an element of a list the
    typing built): ``k`` must BE a ``Kind`` (``TypeError`` otherwise) — a
    node's degree is read by THE degree judge only, and the single-reader
    ratchet trusts no annotation (K-SAG F26-T T0 gate r2, ruling 4)."""
    if type(k) is not Kind:
        raise TypeError(f"kind_degree: not a Kind: {type(k).__name__}")
    return k.degree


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
        return Kind("vector", bundle=k.bundle, zero=k.zero, any_degree=k.any_degree)
    return k


def _zeroed(k: Kind) -> Kind:
    """THE zero of the computed type ``k`` (the single zero rule: zeroness
    after typing): ``k`` marked ``zero``; an unknown / mismatch / the numeral
    :data:`ZERO` as it is."""
    if not k.known or k.kind == "zero" or k.zero:
        return k
    return replace(k, zero=True, any_degree=False)


def _free_zero(kind: str, bundle) -> Kind:
    """The bare numeral 0 under an operator that fixes the FAMILY ``kind`` and
    the ``bundle`` of its value but not its degree (``d(0)``, ``ι_X(0)``)."""
    return Kind(kind, bundle=bundle, zero=True, any_degree=True)


def _inherited_type(expr, typed: Kind, bare: Kind = None, *, force: bool = False) -> Kind:
    """The type a caller's subclass of a concrete library node class
    inherits from its library class's typing ``typed`` (K-SAG F26 C, KC M-1):
    the TYPE, never a VALUE claim — where the library node is the zero
    (``⟨a, 0⟩``, ``w(X, X)`` alternating), the caller's node is a value of
    that type, not the zero (THE predicate
    :func:`jacopy.core.trust.library_node`). A library node: ``typed``.
    Where the library typing answers the bare numeral (a type fixed by the
    slot it fills), the caller's node is ``bare`` (a pairing: a function;
    else unknown). ``force``: the caller asked already (a library node over
    a caller's operator, :func:`_act_value`)."""
    from jacopy.core.trust import library_node

    if not force and library_node(expr):
        return typed
    if typed.kind == "zero":
        return UNKNOWN if bare is None else bare
    if typed.zero:
        return replace(typed, zero=False, any_degree=False)
    return typed


def _zero_of(value: Kind, zeros) -> Kind:
    """THE zero of the computed type ``value`` of a node (multilinear in its
    operands) whose zero operands are ``zeros``: of an OPEN degree when one of
    them has an open degree and the value is graded (``d(0) ∧ a``)."""
    z = _zeroed(value)
    if z.zero and z.kind in ("form", "multivector") and any(k.any_degree for k in zeros):
        return replace(z, degree=Unknown, parts=None, any_degree=True)
    return z


#: the numeral read as a factor of a graded product (a wedge): a zero of an open degree
ZERO_OPEN = Kind("zero", zero=True, any_degree=True)


def _is_zero_kind(k: Kind) -> bool:
    """A zero by THE typing: the numeral :data:`ZERO` or a typed zero."""
    return k.kind == "zero" or k.zero


def _fixed_degree(k: Kind) -> bool:
    """Is the degree of ``k`` part of its type (everything but a zero whose
    degree the expression leaves open, :attr:`Kind.any_degree`)?"""
    return not (k.zero and k.any_degree)


def _as_term(z: Kind) -> Kind:
    """The zero ``0·x`` of kind ``z`` read as a term ``x`` of that kind (no zero
    mark): a zero is a term of a sum exactly when a NONZERO value of its kind
    would be (K-SAG F25-4 T5, F25G3 K3 S-1). A zero of an OPEN degree
    (:attr:`Kind.any_degree`, ``d(0)``) is a term wherever some degree of its
    family is: read at degree 0."""
    degree = Degree.const(0) if z.any_degree else kind_degree(z)
    return Kind(z.kind, degree, z.signature, z.bundle, sym_signature=z.sym_signature, values=z.values,
                parts=z.parts)


def _graded_terms(kinds: Tuple[Kind, ...]) -> "List[Kind]":
    """The terms of a sum read in ONE graded algebra (K-SAG F25-T4): beside a
    form, a function is a 0-form (Ω^•(M)); beside a p-vector, a function is a
    0-vector and a vector a 1-vector (Λ^•TM) — but a vector field beside a
    function stays as it is (``X + f`` reads both as a multivector and as a
    first-order operator: not decided here, a mismatch as before)."""
    names = {k.kind for k in kinds}
    if "valued_form" in names:
        # Ω^•(M; E): a value of E (a section, a vector, a multivector, a tensor)
        # is the degree-0 part of the E-valued forms beside it — ``a·X + X`` is an
        # inhomogeneous TM-valued form (K-SAG F25-4 T5, F25G3 K3 K-2); a value of
        # another fibre stays what it is (a mismatch below)
        # The fibres are UNIFIED, not compared by ``==`` (K-SAG F25-5 B, F25G4 K3b M-2,
        # KS-9): ``a·X3 + X`` with X3 on TM(dim=3) and X on the dimensionless TM is a
        # TM(dim=3)-valued form whichever term comes first; every term then carries
        # the one most specific fibre
        vals = _unify_value_kinds([k.values for k in kinds if k.kind == "valued_form"])
        if vals is None:
            return kinds
        out = []
        for k in kinds:
            if k.kind == "valued_form":
                out.append(Kind("valued_form", kind_degree(k), k.signature, k.bundle, sym_signature=k.sym_signature,
                                values=vals, parts=k.parts))
                continue
            joined = _unify_value_kinds([vals, k])
            out.append(Kind("valued_form", 0, bundle=None, values=joined) if joined is not None else k)
        return out
    if "form" in names and names <= {"form", "function"}:
        return [Kind("form", 0, bundle=None) if k.kind == "function" else k for k in kinds]
    if names <= {"multivector", "vector", "function"} and len(names) >= 2:
        # Λ^•: a function is a 0-vector, a vector field a 1-vector — ``X + f`` is an
        # inhomogeneous multivector (lead decision 2026-10-29); the operator
        # reading of ``(X + f)(g) = X(g) + f·g`` belongs to its APPLICATION only
        # (_kind_of_operator_combination), one judgment
        return [Kind("multivector", 0 if k.kind == "function" else 1, bundle=k.bundle)
                if k.kind in ("function", "vector") else k for k in kinds]
    return kinds


def _unify_value_kinds(kinds: Tuple[Kind, ...])-> Optional["Kind"]:
    """The values of several terms read as ONE value type: the same kind,
    degree, signature, components and (recursively) fibre, with their bundles
    UNIFIED (:func:`_unify_bundles`; the most specific is carried). ``None`` when
    they are not one type. A 1-vector is a vector (:func:`_as_vector`)."""
    kinds = [_as_vector(k) for k in kinds]
    if not kinds:
        return None
    first = kinds[0]
    for k in kinds[1:]:
        if (k.kind, kind_degree(k), k.signature, k.sym_signature, k.parts) != \
                (first.kind, kind_degree(first), first.signature, first.sym_signature, first.parts):
            return None
        if (k.values is None) != (first.values is None):
            return None
    values = None
    if first.values is not None:
        values = _unify_value_kinds([k.values for k in kinds])
        if values is None:
            return None
    ok, bundle = _unify_bundles(k.bundle for k in kinds)
    if not ok:
        return None
    return Kind(first.kind, kind_degree(first), first.signature, bundle, sym_signature=first.sym_signature,
                values=values, parts=first.parts)


def _merge(kinds: Tuple[Kind, ...])-> Kind:
    """Combine the kinds of the terms of a sum: the numeral zero drops out;
    a zero ``0·x`` of a kind drops out only where a nonzero ``x`` would be a
    term (at any degree) — ``0·(X·Y) + Z`` adds the zero operator to a vector
    (K-SAG F25G K3 K-2), ``0·u + X`` a section of E to a vector field (F25G3
    K3 S-1); one unknown makes the sum unknown, two different known types
    make it a MISMATCH (a known error, not an unknown). A 1-vector and a
    vector are one type (F25G K2 M-1: ``P1 + X``, ``[X,Y]_SN + Z``)."""
    kinds = [_as_vector(k) for k in kinds]
    zeros = [k for k in kinds if k.zero and k.kind != "zero"]
    kinds = [k for k in kinds if k.kind != "zero" and not k.zero]
    if zeros:
        # a zero 0·x is a term of the sum exactly when a NONZERO x would be: THE
        # sum typing decides with every zero read as a term of its kind (kind,
        # graded family AND bundle: ``0·u + X`` is as ill-typed as ``u + X``);
        # the value is the sum of the nonzero terms (a zero's degree is any)
        whole = _merge(kinds + [_as_term(z) for z in zeros])
        if not whole.known:
            return whole
        # the value is the sum of the nonzero terms; a sum of zeros only is THE
        # zero of the sum's type (0·a + 0·w: a zero of Ω^•, not of Ω^1)
        if kinds:
            return _merge(kinds)
        if all(z.any_degree for z in zeros) and whole.kind in ("form", "multivector"):
            return replace(whole, degree=Unknown, parts=None, zero=True, any_degree=True)
        return _zeroed(whole)
    if not kinds:
        return ZERO
    if any(not k.known for k in kinds):
        if any(k.kind == "mismatch" for k in kinds):
            return MISMATCH
        return UNKNOWN
    if any(k.kind == "tensor" for k in kinds) and any(k.kind == "valued_form" for k in kinds):
        # beside a tensor, a TM-valued p-form is the (1, p) tensor it is (THE identification,
        # _valued_as_tensor; lane T, F25G4 K3b K-1, merged at MERGE-F25-6): T + a·X is a (1, 1) tensor
        kinds = [(_valued_as_tensor(k) or k) if k.kind == "valued_form" else k for k in kinds]
    kinds = _graded_terms(kinds)
    first = kinds[0]
    degree = kind_degree(first)
    bundle = first.bundle
    tensorial = ("tensor", "vector", "form", "multivector", "function")
    if all(k.kind in tensorial for k in kinds) and (
            len({k.kind for k in kinds}) > 1
            or (first.kind == "tensor" and (len({(k.signature, k.sym_signature) for k in kinds}) > 1
                                            or any(k.parts is not None for k in kinds)))):
        # values of different signatures over ONE base: an INHOMOGENEOUS element of
        # the tensor algebra T(M) = ⊕ T^{q,r} (lead decision 2026-10-29; extended by
        # Oğuzhan's decision of 2026-10-29, "whatever is mathematically correct":
        # X + a, X + g, a + T are elements of T(M) exactly as T + S is) — a tensor of no
        # single signature carrying its components (``parts``). One graded algebra
        # (Ω^•, Λ^•) was read first (_graded_terms); a value of no single signature
        # (an inhomogeneous form or multivector, whose components are not tracked)
        # has no component to carry: a mismatch (K-SAG F25-4 T5)
        b = _common_bundle(kinds)
        parts = set()
        for k in kinds:
            if k.parts is not None:
                parts |= set(k.parts)
                continue
            sig = _as_signature(k)
            if sig is None:
                # a value of no single signature whose components are not stated
                return MISMATCH if k.kind != "tensor" else UNKNOWN
            parts.add(sig)
        if b is _CLASH:
            return MISMATCH
        if b is not None and any(k.kind == "vector" and k.bundle is None for k in kinds):
            # a section whose bundle is NOT KNOWN beside a value of a known bundle: not
            # shown to be of it — unknown, never glued onto the known bundle ("has no
            # bundle" is a function's; KS-9 / KS-1, K-SAG F25-5 B)
            return UNKNOWN
        return _parts_kind(parts, b)
    for k in kinds[1:]:
        if first.kind != k.kind or first.signature != k.signature or first.sym_signature != k.sym_signature \
                or first.values != k.values:
            return MISMATCH
        merged = _merge_degree(degree, kind_degree(k))
        if merged == "mismatch":
            if first.kind not in ("form", "multivector", "valued_form"):
                return MISMATCH
            # terms of different degrees in ONE graded algebra: an INHOMOGENEOUS
            # element of Ω^•(M) (Λ^•, Ω^•(M; E)) — defined, of no single degree
            # (K-SAG F25-T4, lead decision 2026-10-29 (A)); a degree slot holding
            # it is a mismatch with a named reason (_symbolic_misfit)
            merged = Unknown
        degree = merged
        ok, bundle = _unify_bundles([bundle, k.bundle])  # THE unification (KS-9, K-SAG F25-5 B)
        if not ok:
            return MISMATCH
    if first.kind == "vector" and bundle is not None and any(k.bundle is None for k in kinds):
        # a section whose bundle is NOT KNOWN (a bare-name ``D f``) beside a section of a
        # known bundle: not shown to be of it — the sum is unknown, never the known
        # bundle's (a function legitimately has no bundle; a section always has one;
        # KS-9 / KS-1, K-SAG F25-5 B)
        return UNKNOWN
    parts = None
    if first.kind in ("form", "multivector") and is_unknown(degree):
        # an inhomogeneous element of Ω^• / Λ^•: its components, as signatures, when
        # each term states them — so the sum is ONE element of T(M) however it is
        # bracketed (X + (a + b) as X + a + b; K-SAG F25-4 T5)
        sigs = []
        for k in kinds:
            if k.parts is not None:
                sigs.extend(k.parts)
            elif _as_signature(k) is not None:
                sigs.append(_as_signature(k))
            else:
                sigs = None
                break
        parts = frozenset(sigs) if sigs else None
    return Kind(first.kind, degree, first.signature, bundle, sym_signature=first.sym_signature, values=first.values,
                parts=parts)


#: the memo of the call (or :func:`kind_cache` block) in progress, PER THREAD: ``.active`` is
#: ``(registry, {expr: Kind})`` or absent. One module-wide memo let another thread's in-flight
#: call answer (stale, and without its registry reads on this thread's log: K-SAG F25-5 T5-C2)
_MEMO_STATE = threading.local()


def _active_memo():
    """This thread's active ``(registry, memo)``, or ``None``."""
    return getattr(_MEMO_STATE, "active", None)


def kind_of(expr: Expr, registry=None) -> Kind:
    """The :class:`Kind` of ``expr`` (see the module docstring).

    Memoized per top-level call (and per :func:`kind_cache` block):
    every node is typed once, so walking a tree and asking each node is
    linear, not quadratic. The memo never outlives the call/block, so a
    later registry declaration is always seen."""
    active = _active_memo()
    if active is not None and active[0] is registry:
        memo = active[1]
        from jacopy.core.trust import identity_key  # noqa: WPS433

        key = identity_key(expr)  # THE identity key: a caller's __eq__ / __hash__ never picks the entry (F26 C, KC S-1)
        hit = memo.answer(key, expr) if type(memo) is kind_cache._Memo else memo.get(key)
        if hit is None:
            done = False
            try:
                hit = _kind_of_impl(expr, registry)
                if hit.kind != "mismatch" and _edge_mismatch(expr, registry):
                    hit = MISMATCH  # a known type error inside is carried up (K-SAG F25)
                if registry is not None:
                    _graded_conflict(expr, registry, hit)
                done = True
            finally:
                if not done and type(memo) is kind_cache._Memo:
                    memo.abandon(key)  # an error is never kept (T0.2 D-K4): every call raises it again
            if type(memo) is kind_cache._Memo:
                memo.store(key, expr, hit)
            else:
                memo[key] = hit
        return hit
    _MEMO_STATE.active = (registry, kind_cache._Memo(registry))
    try:
        return kind_of(expr, registry)
    finally:
        _MEMO_STATE.active = active


def reset_active_memo() -> None:
    """Empty this thread's active typing memo (the typing mode changed: K-SAG F26-T T0.1)."""
    active = _active_memo()
    if active is not None:
        memo = active[1]
        if type(memo) is kind_cache._Memo:
            memo.reset()
        else:
            memo.clear()


# --------------------------------------------------------------------- #
# THE degree / order reading judge (K-SAG F26-T, stage T0.0)             #
# --------------------------------------------------------------------- #
#
# A node's degree is read HERE and nowhere else: its own ``degree``
# attribute (:func:`own_degree`), the registry's ``Graded`` declaration
# (:func:`declared_degree`) and the reading that puts them together with
# the node's type (:func:`degree_reading`). Every other module asks these
# functions; a second reader is how a declaration came to be accepted by
# one reader and ignored by another (lane E gates K1 r3/r4, KE r3/r4).


@dataclass(frozen=True)
class DegreeReading:
    """THE reading of one node's degree (:func:`degree_reading`).

    ``operator_degree``
        the node's own degree in the OPERATOR grading: the ``degree``
        attribute of an atom that carries one (a derivation: ``d`` 1,
        ``L_X`` 0, ``ι_X`` −1, a vector field 0; a ``k``-form ``k``), the
        caller's statement recorded; ``None`` for a node without one. The
        degree law (:func:`~jacopy.algebra.derivation.degree_of`) grades by it.
    ``exterior_degree``
        the node's intrinsic ORDER degree from its type, the grading the
        order judgment and the sign rules read: a function or a zero 0, a
        form / valued form / multivector its degree, a vector 1 (an element
        of Λ¹), a tensor 0 (a C∞(M)-multilinear map, function-valued: it
        commutes with forms; K-SAG F26-T Q-T00-1), an operator atom its
        operator degree; ``None`` where the type gives none (an unknown node,
        a compound operator).
    ``declared``
        the degree of the ``Graded`` declaration the registry gives the node
        (cascade: exact, class), or ``None``.
    ``equation``
        where both degrees are present and their difference is symbolic of
        an undecided parity: that difference, which must vanish (an equation
        on the degree variables, not a contradiction); else ``None``.

    Where both an exterior and a declared degree are present and differ
    provably (a nonzero constant, or an odd parity) the reading is a
    contradiction: :func:`degree_reading` raises, no reading is returned."""

    operator_degree: Optional[Degree] = None
    exterior_degree: Optional[Degree] = None
    declared: Optional[Degree] = None
    equation: Optional[Degree] = None

    @property
    def order_degree(self) -> Optional[Degree]:
        """The degree the order judgment reads: the exterior degree, else the
        declared one (a node whose type gives none is graded by its
        declaration), else ``None``."""
        return self.exterior_degree if self.exterior_degree is not None else self.declared


#: the ways of reading a node's own degree attribute (:func:`own_degree`)
_OWN_DEGREE_MODES = ("declared", "type", "raw", "stated", "carries", "value")
#: the degree attributes a node can carry (:func:`own_degree`): its degree (the operator / form /
#: p-vector grading), its exterior-algebra lift (``wedge_degree``: a vector field 1) and the
#: multivector degree an interior product ``ι_P`` stores (``multivector_degree``)
DEGREE_ATTRIBUTES = ("degree", "wedge_degree", "multivector_degree")


def own_degree(node, *, mode: str = "declared", attr: str = "degree", statement: Optional[str] = None,
               default=None):
    """THE one read of a node's own degree attribute ``attr`` (one of
    :data:`DEGREE_ATTRIBUTES`; K-SAG F26-T T0.0, gate r1 K1 K-2: every
    degree attribute, whatever its name, is read here).

    ``mode``:

    * ``"declared"`` — :func:`jacopy.core.trust.declared_attr` (a caller's
      class: recorded as the caller's declaration, its failure the caller's);
    * ``"type"`` — the TYPE-giving read (:func:`_type_attr`: the caller's
      own statement recorded, a library value unrecorded; ``degree`` and
      ``wedge_degree``);
    * ``"raw"`` — the plain attribute of a node known to carry one (a
      library form, p-vector, derivation, partial evaluation, an interior
      product's stored ``multivector_degree``), unrecorded; an
      ``AttributeError`` of a computed degree (``PartialEval`` of a non-form)
      reaches the caller;
    * ``"stated"`` — whether the CALLER's own class states the attribute
      (:func:`jacopy.core.trust.user_stated`; a bool, nothing read);
    * ``"carries"`` — whether the node carries the attribute at all (a bool:
      a computed degree that raises ``AttributeError`` is not carried);
    * ``"value"`` — :func:`jacopy.core.trust.declared_value` (unrecorded,
      ``default`` when absent): the re-check of a recorded statement.

    Returns whatever the attribute holds (an ``int``, a ``Degree``, or
    ``default``); the caller coerces."""
    if attr not in DEGREE_ATTRIBUTES:
        raise ValueError(f"own_degree: not a degree attribute: {attr!r} (one of {DEGREE_ATTRIBUTES})")
    if statement is None:
        statement = "has this degree" if attr == "degree" else "has this exterior degree"
    # every read spells its attribute (the trust layer's protocol scan reads literal names only)
    if attr == "degree":
        if mode == "declared":
            return _declared_attr(node, "degree", default, statement=statement)
        if mode == "type":
            return _type_attr(node, "degree", default, statement=statement)
        if mode == "raw":
            return node.degree
        if mode == "stated":
            return _user_stated(node, "degree")
        if mode == "value":
            return _declared_value(node, "degree", default=default)
    elif attr == "wedge_degree":
        if mode == "declared":
            return _declared_attr(node, "wedge_degree", default, statement=statement)
        if mode == "type":
            return _type_attr(node, "wedge_degree", default, statement=statement)
        if mode == "stated":
            return _user_stated(node, "wedge_degree")
        if mode == "carries":
            # restricting direction: a node carrying the lift is only SKIPPED by its reader
            return hasattr(node, "wedge_degree")
        if mode == "value":
            return _declared_value(node, "wedge_degree", default=default)
    elif mode == "raw":
        return node.multivector_degree  # an interior product's stored degree (its identity data)
    raise ValueError(f"own_degree: unknown mode {mode!r} (one of {_OWN_DEGREE_MODES})")


def declared_graded(expr, registry, *, read: str = "get", mro=None, level: bool = False):
    """THE one registry query of a ``Graded`` declaration: the ``Graded``
    property that answers for ``expr``, or ``None`` (no registry, nothing
    declared, or hidden). Every reader of a declared degree asks this
    function (directly or through :func:`declared_degree`); the Scalar
    contract's clash and shadowing checks too (a constancy decision feeds
    the commute / scalar decisions).

    ``read``: ``"get"`` (visible cascade, recorded: a hypothesis of the
    step), ``"peek"`` (the same answer unrecorded: a pre-filter),
    ``"raw"`` (the raw cascade, no visibility filter, unrecorded) or
    ``"raw_recorded"`` (raw, recorded as a raw fact). With ``mro`` (a
    generic instance of a class: ``expr`` ``None``) or ``level=True`` the
    read is the raw cascade head, unrecorded, and ``level=True`` returns
    ``(property, level)`` (the registry's specificity level, for the
    contract's shadowing)."""
    from jacopy.core.properties import Graded  # noqa: WPS433

    if registry is None:
        return (None, None) if level else None
    if mro is not None or level:
        if read != "raw":
            raise ValueError("declared_graded: a class-generic or level read is raw and unrecorded")
        hit = registry._raw(expr, Graded, mro)  # noqa: SLF001 - the registry's raw cascade head
        return hit if level else hit[0]
    if read == "get":
        return registry.get(expr, Graded)
    if read == "peek":
        return registry.peek(expr, Graded)
    if read in ("raw", "raw_recorded"):
        return registry.lookup(expr, Graded, record=read == "raw_recorded").prop
    raise ValueError(f"declared_graded: unknown read {read!r}")


def declared_properties(expr, registry) -> tuple:
    """Every property the registry makes visible for ``expr``
    (:meth:`~jacopy.core.registry.PropertyRegistry.all_for`, recorded as it
    records), a ``Graded`` declaration among them: THE judge's enumeration
    for a reader that asks WHICH declarations a node carries (a generic
    probe carries none). A ``Graded`` it hands out is the judge's answer; its
    degree is read through :func:`graded_degree` only (K-SAG F26-T T0 gate
    r3, ruling 3: ``all_for`` is a ``Graded`` query)."""
    if registry is None:
        return ()
    return tuple(registry.all_for(expr))


def declared_degree(expr, registry, *, read: str = "get") -> Optional[Degree]:
    """The degree of :func:`declared_graded`'s answer, or ``None``."""
    return graded_degree(declared_graded(expr, registry, read=read))


def hides_declarations(expr, registry, prop_classes) -> bool:
    """THE read of the registry's visibility filter for declarations of
    ``prop_classes`` on ``expr`` (:meth:`~jacopy.core.registry.PropertyRegistry.hides`):
    a question that names ``Graded`` is a degree read, asked here (K-SAG
    F26-T T0 gate r2, ruling 4)."""
    return registry.hides(expr, prop_classes)


def declaration_payload(prop) -> tuple:
    """THE read of a declaration's CONTENT: ``((field, value), ...)`` of its
    dataclass fields, provenance and proof aside — a ``Graded``'s degree
    included, so it is read here (the recorded fact's identity, K-SAG F26-T
    T0 gate r2, ruling 4); ``()`` for a property that is no dataclass."""
    import dataclasses

    if not dataclasses.is_dataclass(prop):
        return ()
    return tuple((f.name, getattr(prop, f.name)) for f in dataclasses.fields(prop)
                 if f.name not in ("provenance", "proof"))


def bracket_degree_shift(bracket, *, typing: bool = False):
    """THE read of a bracket STRUCTURE's degree shift (``|[a, b]| = |a| + |b|
    + shift``: the ``degree`` its structure object states; a caller's
    structure's statement recorded — as a type-giving read with ``typing``,
    :func:`_type_attr`). A structure object is no node, but its ``degree``
    is read here like every other degree attribute (K-SAG F26-T T0 gate r2,
    ruling 4: no reader is trusted by its receiver's name)."""
    if typing:
        return _type_attr(bracket, "degree", statement="has this degree shift")
    return _declared_attr(bracket, "degree", statement="has this degree shift")


def graded_degree(prop) -> Optional[Degree]:
    """THE read of the degree a ``Graded`` declaration states (``None`` for
    no declaration): the declaration guards and the Scalar contract compare
    it here, never on the property themselves (K-SAG F26-T T0.0 gate r1,
    K1 K-1: a declared degree is read in one place)."""
    return None if prop is None else prop.degree


def _as_degree_or_none(value) -> Optional[Degree]:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return Degree.const(value)
    return value if isinstance(value, Degree) else None


def _operator_degree(expr, typed: Optional[Kind] = None, registry=None) -> Optional[Degree]:
    """The operator-grading degree of ``expr``: an ATOM's ``degree``
    attribute (:func:`own_degree`, ``"declared"``); a COMPOUND operator
    (``typed`` an operator: a graded commutator ``[A, B]``, a composition
    ``A·B`` — ``f·d``, ``2·d`` included —, ``−A``, a sum of one degree) the
    degree THE graded law gives it from its parts (:func:`compound_degree`,
    each part read by THE degree law under ``registry``: ONE source with
    :func:`~jacopy.algebra.derivation.degree_of`, K-SAG F26-T T0 gate r2,
    ruling 7); else ``None`` (K-SAG F26-T T0.0 gate r1, K1 K-3: the reading
    is sound with the declaration guard switched off)."""
    from jacopy.core.expr import Atom  # noqa: WPS433

    if typed is not None and typed.kind != "operator" and not expr.is_atom:
        return None
    if isinstance(expr, Atom):
        return _as_degree_or_none(own_degree(expr))
    return _parts_degree(expr, registry)


def _parts_degree(expr, registry) -> Optional[Degree]:
    """:func:`compound_degree` of ``expr`` with each part read by THE degree
    law (``None`` where the law does not determine one)."""
    from jacopy.algebra.derivation import degree_or_none  # noqa: WPS433 - the algebra sits below; one law

    return compound_degree(expr, registry, lambda c: degree_or_none(c, registry))[1]


#: ``((Product, TensorProduct), Commutator)``, bound on first use (layering: late imports)
_COMPOUND_CLASSES: list = []


def compound_degree(expr, registry, part) -> Tuple[bool, Optional[Degree]]:
    """THE graded law of a compound node — ONE source for the degree law
    (:func:`~jacopy.algebra.derivation.degree_of`) and this judge (K-SAG
    F26-T T0 gate r2, ruling 7): ``|A·B| = |A| + |B|`` (a product, a tensor
    product: ``|f·d| = 0 + 1``, ``|a ⊗ X| = 1 + 0``), ``|[A, B]| = |A| +
    |B|``, ``|−A| = |A|``, a sum the one degree of its terms (a zero term —
    a literal 0, a term the typing types a zero — lies in every degree and
    does not decide it). ``part`` reads one child's degree (the law's
    raises where it is undetermined; the judge's answers ``None``).
    Returns ``(handled, degree)``: ``handled`` is ``False`` for a node of
    none of these shapes; ``degree`` is ``None`` when a part has none or a
    sum is not homogeneous."""
    if not _COMPOUND_CLASSES:
        from jacopy.algebra.commutator import Commutator  # noqa: WPS433
        from jacopy.core.tensor_product import TensorProduct  # noqa: WPS433

        _COMPOUND_CLASSES.extend(((Product, TensorProduct), Commutator))
    products, commutator = _COMPOUND_CLASSES
    if isinstance(expr, products):
        parts = list(expr.children)
    elif isinstance(expr, commutator):
        parts = [expr.a, expr.b]
    elif isinstance(expr, Neg):
        parts = [expr.arg]
    elif isinstance(expr, Sum) and expr.children:
        def typed_zero(c) -> bool:
            k = kind_of(c, registry)
            return k.kind == "zero" or k.zero

        terms = [c for c in expr.children if c != Integer(0) and not typed_zero(c)] or [Integer(0)]
        first = part(terms[0])
        if first is None:
            return True, None
        for c in terms[1:]:
            if part(c) != first:
                return True, None
        return True, first
    else:
        return False, None
    total = Degree.const(0)
    for c in parts:
        d = part(c)
        if d is None:
            return True, None
        total = total + d
    return True, total


def leaf_node(expr) -> bool:
    """Is ``expr`` a LEAF: an atom with no Expr edge? THE leaf reading of the
    registry's declaration guards (:meth:`~jacopy.core.registry.PropertyRegistry._leaf_node`),
    which the degree judge asks too."""
    from jacopy.core.registry import PropertyRegistry  # noqa: WPS433

    return PropertyRegistry._leaf_node(expr)  # noqa: SLF001 - the registry's own leaf reading


def _edged_library_node(expr) -> bool:
    """A LIBRARY node with Expr edges: its degree is the one its type gives
    it, never a declaration (a caller's node is a leaf for the library)."""
    from jacopy.core.trust import is_library_class  # noqa: WPS433

    return is_library_class(type(expr)) and not leaf_node(expr)


def _exterior_degree(expr, typed: Kind, operator: Optional[Degree], registry=None) -> Optional[Degree]:
    """The intrinsic order degree of ``expr`` from its type (see
    :class:`DegreeReading`). A tensor is degree 0 where its type really is
    a tensor field: a tensor LEAF (``Metric``, ``Tensor``; Q-T00-1). A
    compound the typing calls a tensor is graded by THE graded law from its
    parts, one source with the degree law (:func:`compound_degree`: ``a ⊗
    X`` 1, ``a ⊗ b`` 2; an inhomogeneous sum ``a + X``, a part the law does
    not grade — none; K-SAG F26-T T0.0 gate r1, KT K-3; gate r2, ruling 7).
    A type of ANY degree (``any_degree``) reads none."""
    if isinstance(expr, Symbol):
        stated = user_declared_kind(expr)
        if stated is not None:
            typed = stated  # a caller's symbol class states its own type: the registry is compared with it
    if typed.any_degree:
        return None
    if typed.kind in ("function", "zero"):
        return Degree.const(0)
    if typed.kind in ("form", "valued_form", "vector", "multivector"):
        degree = kind_degree(typed)
        return degree if isinstance(degree, Degree) else None
    if typed.kind == "tensor":
        if leaf_node(expr):
            return Degree.const(0) if typed.parts is None else None
        return _parts_degree(expr, registry)
    if typed.kind == "operator":
        return operator
    return None


def type_degree(expr, typed: Kind, registry=None) -> Optional[Degree]:
    """The exterior (order) degree the TYPE ``typed`` gives ``expr``, its
    operands read under ``registry`` (``f2·d``: ``f2`` a function there),
    no declaration of ``expr`` read: THE reading the declaration guards
    compare a ``Graded`` with (K-SAG F26-T T0 gate r2, ruling 7)."""
    operator = _operator_degree(expr, typed, registry) if typed.kind == "operator" else None
    return _exterior_degree(expr, typed, operator, registry)


def degree_reading(expr, registry=None, *, typed: Optional[Kind] = None, read: str = "get",
                   operator: bool = True) -> DegreeReading:
    """THE degree / order reading of ``expr`` (:class:`DegreeReading`): its
    operator degree, its exterior (order) degree from its type, the
    ``Graded`` degree the registry declares (``read`` as in
    :func:`declared_degree`), and the equation a symbolic declaration puts
    on the degree variables. A declaration that contradicts the node's own
    degree raises :class:`~jacopy.errors.ConflictingDeclarationError`: no
    reader may use one of the two (K-SAG F26-T T0.0). ``typed`` is the node's
    :func:`kind_of` under ``registry`` when the caller has it; ``operator=False``
    skips the operator degree where the type does not need it (an operator
    node's exterior degree IS its operator degree, so it is always read there)."""
    if typed is None:
        typed = kind_of(expr, registry)
    operator = _operator_degree(expr, typed, registry) if operator or typed.kind == "operator" else None
    exterior = _exterior_degree(expr, typed, operator, registry)
    declared = declared_degree(expr, registry, read=read)
    reading = _judged(expr, DegreeReading(operator, exterior, declared), typed.kind)
    if reading.equation is not None and registry is not None:
        # the equations the registry's declarations put on the degree variables must have a
        # common solution: two declarations of one variable read as n = 1 and n = 2 make no
        # reading at all (K-SAG F26-T T0.0 gate r1, KT K-2)
        why = inconsistent_degree_equations(registry, extra=(reading.equation,))
        if why is not None:
            from jacopy.errors import ConflictingDeclarationError  # noqa: WPS433

            raise ConflictingDeclarationError(
                f"{expr!r} is declared Graded({declared}), read as its own degree {exterior}: {why}"
            )
    if reading.equation is not None and read in ("get", "raw_recorded"):
        # a symbolic declaration is read as the node's own degree: the step relies on the
        # equation, stated as the caller's assumption (K-SAG F26-T Q-T00-2: visibly conditional)
        from jacopy.core.trust import note_user_assumption  # noqa: WPS433

        note_user_assumption(expr, f"its declared degree {declared} equals its own degree {exterior} "
                                   f"({reading.equation} = 0)")
    return reading


def _judged(expr, reading: DegreeReading, kind: str = "unknown") -> DegreeReading:
    """Compare the exterior and the declared degree of ``reading``: a
    provable difference raises, an undecided symbolic one is the reading's
    equation. A LIBRARY node with Expr edges (:func:`_edged_library_node`)
    has the degree its type gives it and nothing else: a declaration on it
    that its type does not give EXACTLY — a different degree, a symbolic
    one that is not identically its own, or any declaration where its type
    now gives none (its operands changed after it was made) — contradicts
    it (K-SAG F26-T T0.0 gate r1, KT K-4: a stale declaration is refused
    when read)."""
    own, declared = reading.exterior_degree, reading.declared
    if declared is None:
        return reading
    edged = _edged_library_node(expr)
    if own is None:
        if not edged:
            return reading
        from jacopy.errors import ConflictingDeclarationError  # noqa: WPS433

        raise ConflictingDeclarationError(
            f"{expr!r} is declared Graded({declared}) but its operands give it no one degree (typed "
            f"{kind.replace('_', ' ')}): a declaration on a node with Expr edges is read only as the degree "
            "its type gives it"
        )
    gap = declared - own
    fixed, parity = gap.as_int(), gap.parity()
    if fixed == 0:
        return reading
    if fixed is not None or parity == 1 or edged:
        from jacopy.errors import ConflictingDeclarationError  # noqa: WPS433

        if not expr.is_atom:  # a compound: typed by its operands (the K-SAG F25-4 D Z-7 wording)
            what = "a function" if kind == "function" else f"a {kind.replace('_', ' ')} of degree {own}"
            raise ConflictingDeclarationError(
                f"{expr!r} is declared Graded({declared}) but its operands type it {what}: "
                "the declaration contradicts the typing"
            )
        raise ConflictingDeclarationError(
            f"{expr!r} is declared Graded({declared}) but its own degree is {own}: "
            "the declaration contradicts the node, and no reading uses either"
        )
    return replace(reading, equation=gap)


def inconsistent_degree_equations(registry, *, extra=(), affected=None) -> Optional[str]:
    """Why the integer equations of the registry's degree declarations
    (:func:`_registry_degree_equations`: each symbolic ``Graded`` on a node
    or a class whose type gives it its own degree, ``declared − own = 0``),
    together with ``extra``, have no common integer solution in the part of
    the system ``extra`` touches — or ``None`` when they have one (K-SAG
    F26-T T0.0 gate r1, KT K-2; gate r2 ruling 2: a jointly inconsistent
    set of recorded equations never stands behind a CLOSED).

    The system is cut into its connected parts (equations sharing a degree
    variable); the parts reached from ``extra`` — and, with ``affected``
    (a predicate on a declaration's subject: a node or a class), from the
    equations of those subjects — are decided EXACTLY over the integers
    (:func:`_integer_status`, a Hermite-style column reduction). A part
    holding a product of degree variables is not decided: it is refused
    (never read as solvable; a completeness loss). A part no new equation
    touches is not this reading's business (a registry made inconsistent
    elsewhere refuses only its own readings)."""
    status, why = _equation_status(registry, tuple(extra), affected)
    return None if status == "feasible" else why


def _equation_status(registry, extra=(), affected=None):
    """``(status, why)`` of the part of the registry's system that ``extra``
    and the equations of the ``affected`` subjects touch:
    :func:`_integer_status`."""
    pairs = _registry_degree_equations(registry)
    seed = list(extra) + [e for s, e in pairs if affected is not None and affected(s)]
    if not seed:
        return "feasible", None
    pool = [e for _, e in pairs]
    return _integer_status(_connected_part(seed, pool))


def _connected_part(seed, pool):
    """``seed`` and every equation of ``pool`` that shares a degree variable
    with it, transitively (a part of a system with no variable in common
    with the rest is solved on its own)."""
    return _connected_pairs(seed, [(None, e) for e in pool])[0]


def _connected_pairs(seed, pairs):
    """``(equations, subjects)``: :func:`_connected_part` of the ``(subject,
    equation)`` pairs, with the subjects whose equations joined the part
    (in the registry's order, each once)."""
    part = list(seed)
    subjects = []
    reached = set().union(*(e.variables() for e in seed)) if seed else set()
    rest = list(pairs)
    grew = True
    while grew:
        grew = False
        keep = []
        for s, e in rest:
            if e.variables() & reached:
                part.append(e)
                if s is not None and not any(s is t for t in subjects):
                    subjects.append(s)
                reached |= e.variables()
                grew = True
            else:
                keep.append((s, e))
        rest = keep
    return part, subjects


def _registry_degree_equations(registry) -> "List[Tuple[object, Degree]]":
    """``(subject, equation)`` of every integer equation the registry's
    degree declarations state (K-SAG F26-T T0 gate r2, ruling 2; the
    subject is the declared node or class):

    * a ``Graded`` on a leaf node (library or caller) or on a class whose
      instances share one degree, where the declared and the own degree
      differ symbolically (``Graded(n)`` on a 1-form, ``Graded(3)`` on a
      form of degree ``n``): ``declared − own = 0``, the own degree read
      from the type without a registry (a caller's stated degree is
      recorded as it is read).

    (A parity is read from the degree alone: no declaration states one of
    its own; the removed per-object ``AntiCommuting`` added none.)

    Never cached: a declaration is judged right after it is stored, and a
    caller's node is read afresh."""
    out = []
    for expr, cls, declared in _degree_declarations(registry):
        subject = expr if cls is None else cls
        if cls is None and _edged_library_node(expr):
            # a LIBRARY node with edges: its declaration is its type's degree exactly (the declaration guard).
            # A caller's node — a leaf or a compound (a ``Wedge`` subclass): its symbolic declaration is an
            # equation of the system like any other (K-SAG F26-T T0 gate r3, K1 K-2)
            continue
        if cls is not None or type(expr) is not Symbol or declared.as_int() is None:
            # (a concrete declaration on a library bare symbol, a function's Graded(0), is its type: no equation)
            if cls is not None:
                varies, own = class_degree_reading(cls)
                own = None if varies else own
            else:
                own = degree_reading(expr, None, operator=True).exterior_degree
            if own is not None:
                gap = declared - own
                if gap.as_int() is None:
                    out.append((subject, gap))
    return out


def _degree_declarations(registry):
    """``(expr, cls, graded degree)`` of every ``Graded`` declaration the
    registry holds, exact (``cls`` ``None``) and by class (``expr`` ``None``):
    THE judge's enumeration of the registry's store."""
    from jacopy.core.properties import Graded  # noqa: WPS433

    for expr, bucket in registry._props.items():  # noqa: SLF001 - the registry's exact store
        graded = bucket.of(Graded)
        if graded is not None:
            yield expr, None, graded.degree
    for cls, bucket in registry._by_class.items():  # noqa: SLF001 - the registry's class store
        graded = bucket.of(Graded)
        if graded is not None:
            yield None, cls, graded.degree


def degree_declaration_conflict(registry, *, expr=None, cls=None) -> Optional[str]:
    """Why the registry's degree system, now holding a ``Graded``
    declaration on ``expr`` (or on the class ``cls``), has
    no integer solution in the part the declared subject's equations touch
    (the subject itself; for a class, the class, its subclasses and the
    exact-declared instances), or ``None`` — the declaration-time check of
    EVERY route, a caller's node or class included (K-SAG F26-T T0 gate r2,
    ruling 2: the declaration that makes the system inconsistent is the one
    refused, never a later unrelated one)."""
    from jacopy.core.trust import same_value  # noqa: WPS433

    if cls is not None:
        def affected(s):
            return issubclass(s, cls) if isinstance(s, type) else isinstance(s, cls)
    else:
        def affected(s):
            return not isinstance(s, type) and same_value(s, expr)
    return inconsistent_degree_equations(registry, affected=affected)


def _integer_status(equations):
    """``("feasible", None)``, ``("infeasible", why)`` or ``("undecided", why)``
    for the system ``e = 0`` (``e`` in ``equations``) over the INTEGERS
    (K-SAG F26-T T0 gate r2, ruling 2).

    A linear system ``A x = b`` is decided exactly: unimodular column
    operations (Euclid on the columns, a Hermite-style reduction) bring
    ``A`` to a lower echelon form ``H = A U``; ``A x = b`` has an integer
    solution iff ``H y = b`` has one (``y = U⁻¹ x``), which forward
    substitution decides — each pivot must divide, each row without a
    pivot must already hold. A product of degree variables is not decided
    (``undecided``: the caller refuses the reading, never reads it as
    solvable)."""
    names, rows = [], []
    for e in equations:
        coeffs, const = {}, 0
        for mono, c in e.terms:
            if mono == ():
                const += c
            elif len(mono) == 1 and mono[0][1] == 1:
                v = mono[0][0]
                coeffs[v] = coeffs.get(v, 0) + c
                if v not in names:
                    names.append(v)
            else:
                return "undecided", (
                    f"the declared degrees state an equation with a product of degree variables ({e} = 0), "
                    "which the library does not decide")
        rows.append((coeffs, -const))
    n = len(names)
    a = [[coeffs.get(v, 0) for v in names] for coeffs, _ in rows]
    b = [rhs for _, rhs in rows]
    pivot_of, col = {}, 0
    for i, row in enumerate(a):
        while col < n:
            live = [j for j in range(col, n) if row[j]]
            if not live:
                break
            j0 = min(live, key=lambda j: abs(row[j]))
            if j0 != col:
                for r in a:
                    r[col], r[j0] = r[j0], r[col]
            if len(live) == 1:
                break
            for j in range(col + 1, n):
                if row[j]:
                    q = row[j] // row[col]
                    for r in a:
                        r[j] -= q * r[col]
        if col < n and row[col]:
            pivot_of[i] = col
            col += 1
    y = {}
    for i, row in enumerate(a):
        s = sum(row[j] * y[j] for j in y)
        j = pivot_of.get(i)
        if j is None:
            if s != b[i]:
                return "infeasible", "the declared degrees state equations with no common integer solution"
            continue
        rest = b[i] - s
        if rest % row[j]:
            return "infeasible", "the declared degrees state equations with no common integer solution"
        y[j] = rest // row[j]
    return "feasible", None


def class_degree_reading(cls) -> Tuple[bool, Optional[Degree]]:
    """THE degree reading of a generic instance of the library class ``cls``
    (the class route of a declaration): ``(varies, degree)``. ``varies``
    when its instances carry a degree of their own that only an instance
    gives (the class states a ``degree`` attribute, as every derivation,
    form, p-vector and degree-carrying package atom does — ``Γ``, ``δ``,
    ``ω``, ``Q``, ``d`` —, or the class sits above a graded family:
    ``Atom``, ``Expr``); else the one exterior degree every instance has (a
    vector field 1, a numeral 0, a tensor 0) or ``None`` (no degree is read
    from the type: ``Symbol``, ``FrameIndex``; the declaration is the
    reading)."""
    from jacopy.algebra.derivation import Derivation  # noqa: WPS433
    from jacopy.central.objects.endomorphism import EndoForm  # noqa: WPS433
    from jacopy.central.objects.form import Form  # noqa: WPS433
    from jacopy.central.objects.metric import InverseMetric, Metric  # noqa: WPS433
    from jacopy.central.objects.multivector import PVector  # noqa: WPS433
    from jacopy.central.objects.tensor import Tensor  # noqa: WPS433
    from jacopy.central.objects.vector_field import VectorField  # noqa: WPS433

    if issubclass(cls, VectorField):
        return False, Degree.const(1)
    if issubclass(cls, (Integer, Rational)):
        return False, Degree.const(0)
    graded = (Form, PVector, EndoForm, Derivation)
    if issubclass(cls, graded) or any(issubclass(g, cls) for g in graded + (VectorField,)):
        return True, None
    if _declared_attr(cls, "degree") is not None:  # the (library) class states a degree of its instances
        return True, None
    if issubclass(cls, (Tensor, Metric, InverseMetric)):
        return False, Degree.const(0)
    return False, None


def _graded_conflict(expr, registry, typed: Kind) -> None:
    """:func:`kind_of`'s call of the judge for every node it types under a
    registry (atoms and compounds, every kind): a ``Graded`` declaration
    that contradicts the node's own degree raises
    :class:`~jacopy.errors.ConflictingDeclarationError` (K-SAG F25-4 D Z-7
    for compounds, F26-T T0.0 for every node: ``d`` declared even, a metric
    declared odd, a caller's 1-form declared ``Graded(0)``, ``k·X`` declared
    after its operands changed). The negative answer is pre-filtered
    unrecorded (``peek``); a declaration that is there is re-read with
    ``get`` (a recorded read). The registry's predicate-route guard is asked
    of the node here too (:meth:`~jacopy.core.registry.PropertyRegistry.predicate_declaration_conflict`:
    a predicate's subjects are judged where they are read)."""
    registry.predicate_declaration_conflict(expr)
    if declared_degree(expr, registry, read="peek") is None:
        return
    degree_reading(expr, registry, typed=typed, operator=False)


def _edge_mismatch(expr, registry) -> bool:
    """Is some EDGE (child or slot) of ``expr`` known ill-typed?"""
    if not isinstance(expr, Expr):
        return False
    from jacopy.core.fields import edges

    es = _caller_safe_edges(expr)
    return any(isinstance(x, Expr) and kind_of(x, registry).kind == "mismatch" for x in es)


def _caller_safe_edges(node):
    """The edges of ``node`` (:func:`jacopy.core.fields.edges`). A LIBRARY
    node's accessor that raises is a bug and is NOT hidden (K-SAG F25-T4
    hook ratchet); only a caller's class whose slot accessor fails holds
    nothing we can see (no edges)."""
    from jacopy.core.fields import edges
    from jacopy.core.trust import is_library_class

    if is_library_class(type(node)):
        return edges(node)
    try:
        return edges(node)
    except Exception as exc:  # noqa: BLE001 - a CALLER's failing slot accessor holds nothing we can see
        from jacopy.proof.expansion import caller_interrupt  # noqa: WPS433 - the caller's interrupt passes

        if caller_interrupt(exc):
            raise
        return ()


# --------------------------------------------------------------------- #
# THE typing cache of a node (K-SAG F26-T T0.2)                          #
# --------------------------------------------------------------------- #
#
# A node of a PURE library tree (every node a library class, honest, with
# readable edges: :func:`jacopy.core.trust.pure_library_tree`; the PERF-2 mark
# in its ``_meta`` slot) keeps its typings in ``NodeMeta.kinds``: ``{key:
# (registry ref, Kind, reads)}``. The key is the context the typing reads: the
# registry's identity and mutation counter (every declaration, retraction,
# strict mode, ``axioms()`` scope and rollback moves it: D-K2), the real-typing
# branches (T0.1) — nothing else outside the tree is read (a calculus hook reads
# the registry through the proof context, which :func:`_in_registry` sets to
# this registry). A hit REPLAYS the reads the computation made (D-K3: the
# ``requires`` of a verdict never depend on the cache). Kept only for a pure
# tree whose reads hold no caller object (D-K1, PERF D3: a caller's node is
# re-typed at every read; a caller's property is not kept alive by a node); an
# error is never kept (D-K4); the slot is never pickled or copied (D-K5,
# ``Expr.__getstate__``). Bounded per node.

#: the most typings one node keeps (one per registry / version / mode in use)
_NODE_CACHE_LIMIT = 4


class _RunToken:
    """The identity of one TYPING RUN (:func:`typing_run`: one proof entry's run)."""

    __slots__ = ("__weakref__", "tables")

    def __init__(self) -> None:
        self.tables = None  # the run's shared typing tables (:func:`_run_table`), made on first use


#: this thread's typing run in progress: ``.token`` is a :class:`_RunToken` or absent
_RUN_STATE = threading.local()


class typing_run:  # noqa: N801 - used as a context manager
    """The scope of the node typing cache: ONE proof entry's run (``prove``,
    ``certify``). A node keeps its typing for the run that computed it only —
    a later run (another proof, after any change to the library's code a test
    makes between two proofs) types afresh; outside a run nothing is kept. A
    run inside a run is the same run (a ``prove`` a strategy calls inside
    another ``prove`` shares its typings), except a ``fresh`` one:
    ``certify`` re-walks a chain independently, so it types in a run of its
    own, with no call's memo open, even inside a ``prove`` — it never reads
    a typing the producer's search left; the enclosing run and memo are
    resumed afterwards (K-SAG F26 speed phase 2, correction 1)."""

    def __init__(self, *, fresh: bool = False) -> None:
        self._fresh = fresh

    def __enter__(self):
        self._outer = getattr(_RUN_STATE, "token", None)
        self._memo = _active_memo()
        if self._fresh:
            _RUN_STATE.token = _RunToken()
            _MEMO_STATE.active = None
        elif self._outer is None:
            _RUN_STATE.token = _RunToken()
        return self

    def __exit__(self, *exc) -> None:
        if self._fresh:
            _RUN_STATE.token = self._outer
            _MEMO_STATE.active = self._memo
        elif self._outer is None:
            _RUN_STATE.token = None


def _run_token():
    return getattr(_RUN_STATE, "token", None)


def _cache_key(registry, version):
    return (None if registry is None else id(registry), version, _typing_mode())


#: :func:`jacopy.central.objects.signature.real_branches`, bound on first use (that module imports this one)
_REAL_BRANCHES = []


def _typing_mode() -> frozenset:
    """The typing mode of this context (the real-typed branches, T0.1): part of every memo / cache key."""
    if not _REAL_BRANCHES:
        from jacopy.central.objects.signature import real_branches  # noqa: WPS433

        _REAL_BRANCHES.append(real_branches)
    return _REAL_BRANCHES[0]()


#: :data:`jacopy.proof.result._IN_ZERO_JUDGMENT`, bound on first use (the judgment sits above the typing)
_ZERO_JUDGMENT = []


def _in_zero_judgment() -> bool:
    """Is THE library zero judgment's own normalization open (:data:`jacopy.proof.result._IN_ZERO_JUDGMENT`)?
    There a power's definedness does not read the library's normal form, so a power types differently
    (``((2^(1/2))^2 - 2)^(-1)``: a mismatch outside, unknown inside; K-SAG F26 speed phase 2, correction 1).
    While it is open no memory that outlives one call is read or written (the node cache, the context
    cache, the run's shared table), and a call's memo is that of the judgment only (:class:`kind_cache`)."""
    if not _ZERO_JUDGMENT:
        from jacopy.proof.result import _IN_ZERO_JUDGMENT  # noqa: WPS433

        _ZERO_JUDGMENT.append(_IN_ZERO_JUDGMENT)
    return _ZERO_JUDGMENT[0].get()


def _memo_mode():
    """The mode a call's memo is kept for: the typing mode and whether THE zero judgment is open."""
    return _typing_mode(), _in_zero_judgment()


def _pure_meta(node):
    """The PERF-2 mark of ``node`` (a pure library tree), or ``None``."""
    from jacopy.core.expr import NodeMeta  # noqa: WPS433
    from jacopy.core.trust import pure_library_tree  # noqa: WPS433

    if not pure_library_tree(node):
        return None
    meta = getattr(node, "_meta", None)  # a pure tree's node is of a library class: its slot, no caller code
    return meta if type(meta) is NodeMeta else None


def _node_cache_get(node, registry, version):
    token = _run_token()
    if registry is None or token is None or _in_zero_judgment():
        return None  # registry-free (a calculus hook reads the proof context), outside a run, in THE zero judgment
    meta = _pure_meta(node)
    if meta is None or not meta.kinds:
        return None
    entry = meta.kinds.get(_cache_key(registry, version))
    if entry is None:
        return None
    ref, run, value, reads = entry
    if ref() is not registry or run() is not token:
        return None  # another registry that reused the id, or another run: never its answer
    return value, reads


def _context_key():
    """The context a REGISTRY-FREE typing reads (K-SAG F26 speed phase 2, item A): ``(weak reference to
    the proof context's registry or None, its version, the typing mode)``, or ``None`` when no answer may
    be kept (a caller's registry class: its code would answer). A calculus hook reads the context's
    registry (:func:`_in_registry`), so an answer holds only in the same registry at the same version."""
    import weakref

    from jacopy.core.trust import is_library_class  # noqa: WPS433
    from jacopy.proof.registry_facts import current_context  # noqa: WPS433

    ctx = current_context()
    reg = ctx[0] if ctx is not None else None
    if reg is None:
        return (None, None, _typing_mode())
    if not is_library_class(type(reg)):
        return None
    try:
        return (weakref.ref(reg), reg.version, _typing_mode())
    except (TypeError, AttributeError):
        return None


def _context_slot(ck):
    """The node cache's key of the registry-free context ``ck`` (never equal to a registry's key,
    :func:`_cache_key`), or ``None`` when its registry is gone."""
    ref = ck[0]
    if ref is None:
        return ("context", None, ck[1], ck[2])
    reg = ref()
    return None if reg is None else ("context", id(reg), ck[1], ck[2])


def _same_context(kept, now) -> bool:
    """Are the registry-free contexts ``kept`` and ``now`` one (the same registry object, version, mode)?"""
    if kept is None or now is None or kept[1:] != now[1:]:
        return False
    if kept[0] is None or now[0] is None:
        return kept[0] is None and now[0] is None
    reg = kept[0]()
    return reg is not None and reg is now[0]()


def _plain_meta(node):
    """The PERF-2 mark of ``node`` when its whole payload is library-plain too
    (:func:`jacopy.core.trust.hash_keepable`, recorded by its hash: no caller's calculus, hook or
    callable anywhere in the tree, whose code a typing would run), else ``None``."""
    meta = _pure_meta(node)
    if meta is None:
        return None
    if meta.hash is None:
        hash(node)  # a pure tree's hash is the library's code; it records whether the key is plain
    return meta if type(meta.hash) is int else None


def _context_cache_get(node, ck):
    """:func:`_node_cache_get` for a REGISTRY-FREE typing in the context ``ck`` (:func:`_context_key`):
    only in a typing run, never while an abstraction is open (a placeholder tree), only for a pure tree
    whose payload is library-plain (:func:`_plain_meta`)."""
    from jacopy.core.opaque_operand import abstraction_open  # noqa: WPS433

    token = _run_token()
    if token is None or ck is None or abstraction_open() or _in_zero_judgment():
        return None
    meta = _plain_meta(node)
    if meta is None or not meta.kinds:
        return None
    slot = _context_slot(ck)
    entry = None if slot is None else meta.kinds.get(slot)
    if entry is None:
        return None
    kept, run, value, reads = entry
    if run() is not token or not _same_context(kept, ck):
        return None  # another registry that reused the id, or another run: never its answer
    return value, reads


def _context_cache_put(node, ck, value, reads) -> None:
    """:func:`_node_cache_put` for a REGISTRY-FREE typing in the context ``ck`` (the same conditions as
    :func:`_context_cache_get`; the reads library objects only)."""
    from jacopy.core.opaque_operand import abstraction_open  # noqa: WPS433

    token = _run_token()
    if token is None or ck is None or abstraction_open() or _in_zero_judgment():
        return
    slot = _context_slot(ck)
    meta = None if slot is None else _plain_meta(node)
    if meta is None or not _keepable_reads(reads):
        return
    import weakref

    kinds = meta.kinds
    if kinds is None:
        kinds = meta.kinds = {}
    elif len(kinds) >= _NODE_CACHE_LIMIT:
        kinds.pop(next(iter(kinds)))
    kinds[slot] = (ck, weakref.ref(token), value, reads)


# The run's shared typing table (K-SAG F26 speed phase 2, item B). A matching pass
# (``ExpansionEngine._firings``) opens its own memo; the passes of one proof ask the
# same atoms again and again. A ``kind_cache(registry, run=True)`` block reads and
# writes a table of the TYPING RUN (the outermost proof entry: nothing between two
# proofs run one after the other; a ``prove`` nested in another, a strategy's or the
# proving engine's zero query, shares the enclosing run's table; ``certify`` never
# does, it opens a run of its own: :class:`typing_run`), keyed by :func:`_run_key`
# (the registry, held weakly, its version, the typing mode: every declaration, mode
# change or other registry reads another table). Only a library node whose whole
# payload is library-plain is kept (:func:`_shared_node`), with library reads only
# (:func:`_keepable_reads`); never while an abstraction is open (a placeholder tree;
# the abstraction keeps its own memo) nor while THE library zero judgment is
# (:func:`_in_zero_judgment`); an error is never kept. A hit replays the recorded
# reads, as a memo hit does.

#: the most entries one shared table keeps (cleared when it grows large)
_RUN_TABLE_MAX = 200_000
#: the most tables one run keeps (one per registry / version / mode in use; the oldest dropped)
_RUN_TABLES = 4


def _run_key(registry, version):
    """The key of the run's shared typing table: ``(weak reference to the registry, its version, the
    typing mode)``."""
    import weakref

    return (weakref.ref(registry), version, _typing_mode())


def _run_table(registry, version):
    """``[table, plain atoms]`` of this run for ``registry`` at ``version`` in this mode, or ``None`` (outside
    a run, no registry, a caller's registry class, an abstraction open, THE zero judgment open)."""
    from jacopy.core.opaque_operand import abstraction_open  # noqa: WPS433
    from jacopy.core.trust import is_library_class  # noqa: WPS433

    token = _run_token()
    if token is None or registry is None or abstraction_open() or not is_library_class(type(registry)) \
            or _in_zero_judgment():
        return None
    key = _run_key(registry, version)
    tables = token.tables
    if tables is None:
        tables = token.tables = []
    for kept, entry in tables:
        if _same_context(kept, key):
            return entry
    if len(tables) >= _RUN_TABLES:
        tables.pop(0)
    entry = [{}, {}]
    tables.append((key, entry))
    return entry


def _shared_node(node, entry) -> bool:
    """May the run's shared table keep or answer ``node``? A plain library atom class's node (no slots)
    or a pure library tree (:func:`jacopy.core.trust.pure_library_tree`), whose whole payload is
    library-plain (:func:`jacopy.core.trust.hash_keepable`: no caller's calculus, hook or callable). The
    answer for an atom is remembered in the table (``entry[1]``, by object: the atom is immutable)."""
    from jacopy.core import trust  # noqa: WPS433

    t = type(node)
    if trust._HONEST_PLAIN_LEAF.get(id(t)) is t:
        hit = entry[1].get(id(node))
        if hit is not None and hit[0] is node:
            return hit[1]
        ok = trust.hash_keepable(node, node._key())
        entry[1][id(node)] = (node, ok)  # the node held: its id is not reused while the table lives
        return ok
    return _plain_meta(node) is not None


def _keepable_reads(reads) -> bool:
    """Do the reads hold library objects only (no caller node, property or statement: PERF D3)?"""
    from jacopy.core.registry import RAW_READ  # noqa: WPS433
    from jacopy.core.trust import is_library_class  # noqa: WPS433

    for entry in reads:
        if type(entry) is not tuple or not (len(entry) == 3 or (len(entry) == 4 and entry[3] == RAW_READ)):
            return False  # a caller's statement (USER_READ) or an entry of another shape
        subject, cls, prop = entry[:3]
        if not (is_library_class(type(subject)) and isinstance(cls, type) and is_library_class(cls)):
            return False
        if prop is not None and not is_library_class(type(prop)):
            return False
    return True


def _unique_slice(log: list, start: int) -> tuple:
    """THE reads one typing computation rests on: its own slice ``log[start:]``
    with each entry object once, first-seen order
    (:func:`~jacopy.core.registry.unique_reads`; K-SAG F26 speed phase 1,
    item 2). The live slice is rewritten to the same sequence, so a memo hit
    replays exactly what the computation left in the log. Never keyed
    against the entries before ``start``: an earlier slice (a sibling's
    computation, an earlier candidate rule) reading the same answer does not
    take it out of this one. Every slice still open on ``log`` starts at or
    before ``start`` (the computations inside this one are closed), so it
    keeps each entry it held."""
    from jacopy.core.registry import unique_reads  # noqa: WPS433

    part = log[start:]
    reads = unique_reads(part)
    if len(reads) != len(part):
        log[start:] = reads
    return tuple(reads)


def _node_cache_put(node, registry, version, value, reads) -> None:
    token = _run_token()
    if registry is None or token is None or _in_zero_judgment():
        return
    meta = _pure_meta(node)
    if meta is None or not _keepable_reads(reads):
        return
    import weakref

    kinds = meta.kinds
    if kinds is None:
        kinds = meta.kinds = {}
    elif len(kinds) >= _NODE_CACHE_LIMIT:
        kinds.pop(next(iter(kinds)))
    kinds[_cache_key(registry, version)] = (weakref.ref(registry), weakref.ref(token), value, reads)


class kind_cache:  # noqa: N801 - used as a context manager
    """Share one :func:`kind_of` memo across several calls for the
    same ``registry``.

    The memo is SOUND across a declaration change and across the
    callers' read logs (K-SAG F25-4 lane D):

    * it is keyed by the registry's identity (``kind_of`` uses it for that
      very registry only), the registry's mutation counter
      (:attr:`~jacopy.core.registry.PropertyRegistry.version`: every
      entry is dropped when the counter moves, and an entry whose
      computation straddled a move is not stored) and the expression's
      structural key (``==``);
    * an answer given from the memo REPLAYS the registry reads its
      computation made into the innermost open read log, so a decision
      that is answered from the memo records the same hypotheses as one
      that computed it (one rule's ``matches`` never borrows another's
      reads);
    * it is confined to the thread that opened it (another thread
      computes afresh and stores nothing).

    ``run=True`` (a matching pass, K-SAG F26 speed phase 2, item B): a new
    memo also reads and writes the typing run's shared table
    (:func:`_run_table`) for a plain library node (:func:`_shared_node`),
    so a later pass of the same proof does not type it again."""

    class _Memo(dict):
        import threading as _threading

        from jacopy.core.registry import _READS as _READS  # noqa: WPS433 - the registry's own read log

        _ident = staticmethod(_threading.get_ident)
        __slots__ = ("_registry", "_version", "_thread", "_reads", "_open", "_mode", "_shared")

        def __init__(self, registry) -> None:
            super().__init__()
            self._registry = registry
            self._version = registry.version if registry is not None else None
            self._thread = self._ident()
            self._reads = {}
            self._open = []
            self._mode = _memo_mode()
            self._shared = False  # reads and writes the run's shared table (``kind_cache(run=True)``, item B)

        def _current(self) -> bool:
            if self._ident() != self._thread:
                return False
            reg = self._registry
            # the typing mode is part of the key (K-SAG F26-T T0 gate r2, ruling 5), and so is THE zero judgment
            # being open (a power types differently there: speed phase 2, correction 1)
            mode = _memo_mode()
            if (reg is not None and reg.version != self._version) or mode != self._mode:
                dict.clear(self)
                self._reads.clear()
                self._version = reg.version if reg is not None else None
                self._mode = mode
            return True

        @classmethod
        def _log(cls):
            stack = getattr(cls._READS, "stack", None)
            return stack[-1] if stack else None

        def get(self, key, default=None):
            hit = self.answer(key, None)
            return default if hit is None else hit

        def answer(self, key, node):
            """The memo's answer for ``key`` (its recorded reads replayed into
            the innermost open log), else the node's own typing cache
            (:func:`_node_cache_get`, K-SAG F26-T T0.2: the same replay), else
            ``None`` — and the computation that follows is opened: its reads
            are captured, into a private log when none is open (KT r1 K-1: an
            answer stored without the reads it rests on would replay none)."""
            if not self._current():
                return None
            if dict.__contains__(self, key):
                self._replay(self._reads.get(key))
                return dict.__getitem__(self, key)
            ck = shared = None
            if node is not None and self._shared and self._registry is not None:
                shared = _run_table(self._registry, self._version)  # the run's shared table (speed phase 2, B)
                if shared is not None and _shared_node(node, shared):
                    hit = shared[0].get(key)
                    if hit is not None:
                        value, reads = hit
                        self._replay(reads)
                        dict.__setitem__(self, key, value)
                        if reads:
                            self._reads[key] = reads
                        return value
                else:
                    shared = None
            if node is not None:
                if self._registry is None:  # registry-free: keyed by the context it reads (speed phase 2, A)
                    ck = _context_key()
                    cached = _context_cache_get(node, ck)
                else:
                    cached = _node_cache_get(node, self._registry, self._version)
                if cached is not None:
                    value, reads = cached
                    self._replay(reads)
                    dict.__setitem__(self, key, value)
                    if reads:
                        self._reads[key] = reads
                    return value
            log = self._log()
            private = None
            if log is None:
                private = log = []
                stack = getattr(self._READS, "stack", None)
                if stack is None:
                    self._READS.stack = [private]
                else:
                    stack.append(private)
            self._open.append((key, log, len(log), self._version, private, ck, shared))
            return None

        def _replay(self, reads) -> None:
            if reads:
                log = self._log()
                if log is not None:
                    log.extend(reads)

        def _close_open(self, key):
            """Pop the open computation of ``key`` (and its private log)."""
            entry = None
            while self._open:
                top = self._open.pop()
                self._drop_private(top)
                if top[0] == key:
                    entry = top
                    break
            return entry

        def _drop_private(self, entry) -> None:
            private = entry[4]
            if private is None:
                return
            stack = getattr(self._READS, "stack", None)
            if stack:
                for i in range(len(stack) - 1, -1, -1):
                    if stack[i] is private:
                        del stack[i]
                        break
                if not stack:
                    self._READS.stack = None

        def abandon(self, key) -> None:
            """The computation of ``key`` raised: nothing is stored (D-K4)."""
            if self._ident() == self._thread:
                self._close_open(key)

        def store(self, key, node, value) -> None:
            if not self._current():
                return
            entry = self._close_open(key)
            if entry is None or entry[3] != self._version:
                return  # computed across a registry change (or not opened here): not stored
            _, log, start, _, _, ck, shared = entry
            reads = _unique_slice(log, start)  # each read once (a nested memo hit replays its reads every time)
            dict.__setitem__(self, key, value)
            if reads:
                self._reads[key] = reads
            if node is not None:
                if self._registry is None:
                    if _same_context(ck, _context_key()):  # a context that moved meanwhile: not kept
                        _context_cache_put(node, ck, value, reads)
                else:
                    _node_cache_put(node, self._registry, self._version, value, reads)
                    if shared is not None and shared is _run_table(self._registry, self._version) \
                            and _keepable_reads(reads):  # the same table as when it opened (mode, version)
                        if len(shared[0]) + len(shared[1]) >= _RUN_TABLE_MAX:
                            shared[0].clear()
                            shared[1].clear()
                        shared[0][key] = (value, reads)

        def reset(self) -> None:
            dict.clear(self)
            self._reads.clear()

        def __setitem__(self, key, value) -> None:
            self.store(key, None, value)

    def __init__(self, registry=None, *, run: bool = False) -> None:
        self._registry = registry
        self._run = run
        self._prev = None

    def __enter__(self):
        self._prev = _active_memo()
        if not (self._prev is not None and self._prev[0] is self._registry):
            memo = kind_cache._Memo(self._registry)
            memo._shared = self._run
            _MEMO_STATE.active = (self._registry, memo)
        return self

    def __exit__(self, *exc) -> None:
        _MEMO_STATE.active = self._prev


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
            if isinstance(own_degree(node, mode="type", attr="wedge_degree", statement="has this exterior degree"), Degree):
                return True
            if kind_of(node, registry).kind in ("vector", "multivector"):
                return True
            stack.extend(x for x in _caller_safe_edges(node) if isinstance(x, Expr))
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

    lift = own_degree(fac, mode="type", attr="wedge_degree", statement="has this exterior degree")
    if isinstance(lift, Degree):
        return lift
    k = kind_of(fac, registry)
    if k.kind == "mismatch":
        # an ill-typed factor has no exterior degree (one source with degree_of:
        # never a degree walked past the error, K-SAG F25-5 P, F25G4 K2 K-2)
        raise ValueError(f"{fac!r} is ill-typed: it has no exterior degree")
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
        # only along a shown 1-form, as ι_X along a shown vector (K-SAG F25-4 T5)
        return Degree.const(-1) if _tilde_form_fit(op.form, registry) == _OK else None
    if isinstance(op, Interior):
        return Degree.const(-1) if kind_of(op.vector, registry).kind == "vector" else None
    if isinstance(op, (LieDerivative, CovariantOp)):
        return Degree.const(0) if kind_of(op.vector, registry).kind == "vector" else None
    if isinstance(op, MultivectorInterior):
        p = kind_of(op.multivector, registry)
        # the shift is the node's own degree (J-008: one source); the
        # registry only certifies that P IS a p-vector of that degree
        if p.kind in ("vector", "multivector") and isinstance(p.degree, Degree) \
                and p.degree == own_degree(op, mode="raw", attr="multivector_degree"):
            return own_degree(op, mode="raw")
    return None


def _scalar_kind(k: Kind) -> bool:
    """``k`` is a scalar's kind — a function, an ℝ-constant (typed a function)
    or the numeral zero: an element of the unital algebra C^∞(M) where a
    non-natural power is an operation at all."""
    return k.kind in ("function", "zero")


def _kind_of_power(expr, registry) -> Kind:
    """THE typing contract of a power ``b^e`` (K-SAG F25-5 P; F25G4 K3a S-1,
    K3b S-6, T2a M-2, K2 K-1 / M-2). One reading of the exponent
    (:meth:`~jacopy.core.expr.Power.exponent_class`):

    * a natural ``n ≥ 1``: the ``n``-fold product (:meth:`~jacopy.core.expr.Power.natural_expansion`);
    * ``b^0 = 1``: the unit of the algebra ``b``'s products live in — typed
      only where ``b·b`` is (``(X + a)^0`` is no more defined than
      ``(X + a)·(X + a)``);
    * any other exponent (``b^(−1)``, ``b^(1/2)``, ``b^k``): a real power,
      an operation of the SCALARS only — a function's (a function, whatever
      condition on ``b`` its definedness needs: THE gate records it) or a
      MISMATCH for every other known kind (a form, a vector, a section, a
      tensor, an operator have no inverse and no root: no unit). Of a zero
      base it is a zero for a positive rational exponent (``0^(1/2) = 0``) and
      no object for a negative one (``0^(−1)``). The exponent is a scalar
      itself. Unknown only when an operand is."""
    cls = expr.exponent_class()
    if cls == "natural":
        from jacopy.core.expr import NATURAL_EXPANSION_LIMIT  # noqa: WPS433

        if expr.exponent_value() > NATURAL_EXPANSION_LIMIT:
            from jacopy.core.numeral import numeral_value  # noqa: WPS433

            closed = numeral_value(expr)
            if closed.kind == "exact" or (closed.kind == "unevaluated" and closed.why in ("irrational", "budget")):
                # a closed numeral of the library's nodes is a number whatever its size: its TYPE needs no
                # value (correction round 5, K-r23: (2^(1/2))^40000, 2^20000); the zero only when read as 0
                return ZERO if closed.kind == "exact" and closed.value == 0 else FUNCTION
            return UNKNOWN  # over THE expansion budget (KP K-r1): no product to type; the gate refuses (untyped)
        return kind_of(expr.natural_expansion(), registry)
    base = kind_of(expr.base, registry)
    if base.kind == "mismatch":
        return MISMATCH
    if cls == "zero":
        unit = expr.natural_expansion()
        square = kind_of(Product(expr.base, expr.base), registry)
        if square.kind == "mismatch":
            return MISMATCH
        if unit is None or not square.known:
            return UNKNOWN
        return kind_of(unit, registry)
    if base.kind == "unknown":
        return UNKNOWN
    if not _scalar_kind(base):
        return MISMATCH
    if expr.exponent_value() is None:
        ek = kind_of(expr.exp, registry)
        if ek.kind == "mismatch" or (ek.known and not _scalar_kind(ek)):
            return MISMATCH
        if not ek.known:
            return UNKNOWN
    from jacopy.core.numeral import numeral_value  # noqa: WPS433
    from jacopy.proof.judgment import FULL, STRUCTURAL, Status  # noqa: WPS433 - the judgment sits above the typing
    from jacopy.proof.kernel.extensionality import zero_reason  # noqa: WPS433
    from jacopy.proof.kernel.power_domain import power_domain  # noqa: WPS433

    # THE definedness judgment (structural mode: one source with the gate and is_defined). A caller's
    # Power subclass, a foreign numeral and an unsigned closed constant are UNRECOGNIZED there: the
    # typing says UNKNOWN (never a kind the gate could close on; pilot P1 correction round S-D / M-E)
    verdict = power_domain(expr, registry, mode=STRUCTURAL)
    if verdict.status is Status.UNRECOGNIZED and expr.exponent_class() in ("negative", "negative_root",
                                                                          "irrational"):
        # a negative power of a STRUCTURALLY possible zero (0^e, e symbolic): THE library's normal form
        # refines it, as is_defined does (correction round 3, M-r2; FULL only refines UNRECOGNIZED); so is
        # an unsigned closed exponent, which THE zero judgment may read as 0 ((2^(1/2))^2 - 2: b^0, round 5
        # M-r5). An unsigned closed constant under a positive root stays UNKNOWN (KP S-2: shown or refused)
        verdict = power_domain(expr, registry, mode=FULL)
    if verdict.status is Status.UNDEFINED:
        return MISMATCH  # 0^(−1), 0^(−1/2): no object (THE inverse-definedness rule)
    if verdict.status is Status.UNRECOGNIZED:
        return UNKNOWN
    # a positive power of a structural zero is a zero (0^(1/2) = 0): THE zero judgment and THE numeral
    # reading's sign, never the verdict's reason code
    if numeral_value(expr.exp).sign == 1 and zero_reason(expr.base, registry) is not None:
        return base if base.zero or base.kind == "zero" else Kind("function", bundle=base.bundle, zero=True)
    return Kind("function", bundle=base.bundle)


def _kind_of_impl(expr: Expr, registry=None) -> Kind:  # noqa: C901 - one dispatch table
    """Uncached dispatch of :func:`kind_of`."""
    from jacopy.algebra.derivation import Act, Derivation
    from jacopy.core.expr import Power
    from jacopy.core.registry import type_properties

    if not isinstance(expr, Expr):
        raise TypeError("kind_of expects an Expr")

    # --- literals and symbols ---------------------------------------
    if isinstance(expr, (Integer, Rational)):
        return ZERO if expr == Integer(0) else FUNCTION
    if expr.is_atom and registry is not None and hides_declarations(expr, registry, type_properties()):
        # a declaration of what the atom IS (its type properties) hidden by the
        # visibility filters (strict mode, axioms()): no reading of it — neither a
        # less specific declaration nor a default (K-SAG F25-4 T5); a hidden
        # declaration of another type hides nothing from the typing (F25G4 K4 M-1)
        return UNKNOWN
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
    if isinstance(expr, (Neg, Sum, Product)) and type(expr) is not Neg and type(expr) is not Sum \
            and type(expr) is not Product:  # identity tests: a metaclass __eq__ never answers (KC r2 S-2)
        from jacopy.core.trust import library_node

        if not library_node(expr):
            # a caller's subclass (``MySum()``, ``MyNeg(0)``): the library node's TYPE over the
            # same edges, never its value claim — an empty sum's zero, a zero term (K-SAG F26 C,
            # KC S-2; THE rule of :func:`_inherited_type`). A caller's Power is the power
            # typing's own business (unknown: :func:`_kind_of_power`). Deliberately NOT
            # trust.library_twin (lead decision, MERGE-F26-OC): two questions. The TYPING reads every
            # caller node's content for its type, an opaque identity included (an undefined child,
            # ``OpSum(0^(−1), f)``, keeps the node undefined: no CLOSED on undefined content);
            # library_twin answers VALUE / zero judgments and refuses an opaque identity
            twin = Neg(*expr.children) if isinstance(expr, Neg) else (
                Sum(*expr.children) if isinstance(expr, Sum) else Product(*expr.children))
            return _inherited_type(expr, kind_of(twin, registry))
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
            # ``0·x`` is THE zero of x's TYPE (K-SAG F25: ``0·β`` is a zero form,
            # not a vector; ``0·h`` a zero function, not a section; F25-5 Z: of
            # x's degree and bundle too — ``0·w`` of a 2-form is no 1-form). A
            # graded zero (``ι_X(f)·η``) is dropped as the zero of ITS degree
            # where it is made (product_rule._zero_leibniz_term), never folded to
            # ``0·η``. Numerals and ℝ-constants only: the numeral zero.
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
                return replace(whole, zero=True, any_degree=False)  # 0·x: exactly x's type
            if all(_typed_parts(c, registry) for c in expr.children):
                # 0·(a composition of typed factors, X·Y): the zero OPERATOR —
                # of operator kind, like every other ``0·x`` (it is not the
                # zero of a vector or form slot: ι_{0·(X·Y)}, [0·(X·Y), Z];
                # K-SAG F25-R, item 12)
                return Kind("operator", zero=True)
            return whole
        whole = _kind_of_ordered_product(expr.children, kinds, registry)
        # a TYPED zero factor (0·a, d(0)) makes the product THE zero of its
        # computed type (the single zero rule: zeroness after typing)
        return _zeroed(whole) if any(k.zero for k in kinds) else whole
    if isinstance(expr, Power):
        return _kind_of_power(expr, registry)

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

    from jacopy.core.opaque_operand import OpaqueOperand

    if type(expr) is OpaqueOperand:
        return expr.kind  # the engine's placeholder: its source's inherited type, no registry read (lane E)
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
        own = own_degree(expr, mode="raw")
        if own == Degree.const(0):
            return FUNCTION  # a 0-form is a function
        return Kind("form", own, bundle=expr.bundle)
    if isinstance(expr, PVector):
        own = own_degree(expr, mode="raw")
        if own == Degree.const(0):
            return FUNCTION  # a 0-vector is a function
        return Kind("multivector", own, bundle=expr.bundle)
    if isinstance(expr, Tensor):
        return Kind("tensor", signature=expr.signature, bundle=expr.bundle)
    if isinstance(expr, (Metric, InverseMetric)):
        return Kind("tensor", signature=expr.signature, bundle=expr.bundle)

    # --- partial evaluation: the open map's type --------------------
    from jacopy.central.objects.partial_eval import PartialEval

    if isinstance(expr, PartialEval):
        head = kind_of(expr.head, registry)
        bundle = head.bundle
        if head.kind == "valued_form":
            return _kind_of_valued_partial_eval(expr, head, registry)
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
        elif head.kind == "tensor" and head.signature:
            # a mixed (q, r) tensor: the covector slots first, then the vector slots
            # (THE slot order of the evaluation nodes; K-SAG F25-5, F25G4 K3c S-1)
            q = head.signature[0]
            v = _worst([_fits(kind_of(x, registry), "form", 1) if pos < q else _fits(kind_of(x, registry), "vector")
                        for pos, x in expr.fixed])
        else:
            v = _worst([_BAD if k.kind == "mismatch" else _OK for k in fixed])  # mixed slots: kinds per slot unknown
        # the slot kind is the HEAD's: a form's / (0, r) tensor's slots take
        # vectors, a multivector's / (q, 0) tensor's 1-forms (K-SAG F25-T4:
        # P(Y, ·) of a bivector was typed a 1-form)
        hv = _as_vector(head)
        if sk == "vector" and (hv.kind in ("multivector", "vector") or (
                head.kind == "tensor" and head.signature and head.signature[0] != 0)):
            v = _BAD
        if sk == "covector" and (head.kind == "form" or (
                head.kind == "tensor" and head.signature and head.signature[1] != 0)):
            v = _BAD
        if head.kind in ("form", "multivector") and head.concrete_degree is not None:
            if head.concrete_degree != expr.arity:
                v = _BAD
        elif head.kind in ("form", "multivector") and not (head.zero and head.any_degree):
            # the node states the head's arity; a head of a SYMBOLIC degree k
            # has it only when k = arity (K-SAG F25-T4) — not as written
            v = _worst([_symbolic_misfit(head.degree, expr.arity), v])
        elif head.kind in ("function", "vector", "operator"):
            v = _BAD
        elif head.kind == "mismatch":
            v = _BAD
        elif head.kind == "tensor" and head.signature is None and head.sym_signature is None:
            # an inhomogeneous element of T(M) (X + a, T + S) has no single arity: the
            # node's stated one fits no component of another signature (K-SAG F25-4 T5)
            v = _BAD
        if v == _OK:
            if head.kind == "zero":
                # the numeral 0 as the head is the zero of the space the fixed values give it
                # (the one zero rule: the other operands decide; KS-11, MERGE-F25-6)
                v, bundle = _one_bundle(fixed)
            else:
                ok_b, bundle = _carried_bundle(head.bundle, *_bundles_of(fixed))  # KS-9 (K-SAG F25-5 B)
                v = _OK if ok_b else _BAD
        if v != _OK:
            # the verdict with its symbolic degree equation, when it has one (K-SAG
            # F25-4 T5, F25G3 K4 K-3: the gate names "k = arity" as for MultiEval)
            return _verdict_kind(v, UNKNOWN)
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

    if isinstance(expr, Pairing):
        return _inherited_type(expr, _kind_of_pairing(expr, registry), FUNCTION)
    if isinstance(expr, MultiEval):
        return _inherited_type(expr, _kind_of_multi_eval(expr, registry))
    if isinstance(expr, IndexedSum):
        return kind_of(expr.body, registry)  # Σ_i body grades like its body; the bound index does not grade
    if isinstance(expr, (Symmetrization, Antisymmetrization)):
        return kind_of(expr.arg, registry)
    if isinstance(expr, HodgeStar):
        # ⋆ maps p-forms to (n − p)-forms of the metric's bundle — a function
        # (a 0-form) to an n-form, ⋆f = f·vol; a vector, a multivector, a
        # tensor, a form of another bundle is a known error (K-SAG F25-T4)
        inner = kind_of(expr.arg, registry)
        if inner.kind in ("unknown", "mismatch"):
            return inner
        mb = kind_of(expr.metric, registry).bundle if expr.metric is not None else None
        if inner.kind == "zero":
            # ⋆0: the numeral is a form of the metric's bundle of an open degree
            # (THE single zero rule, K-SAG F25-5 Z)
            return _free_zero("form", mb)
        if inner.zero:
            return _zero_of(_kind_of_hodge(_as_term(inner), mb, expr.dim), [inner])
        return _kind_of_hodge(inner, mb, expr.dim)
    if isinstance(expr, Wedge):
        return _kind_of_wedge([kind_of(c, registry) for c in expr.children])
    if isinstance(expr, TensorProduct):
        parts = [kind_of(c, registry) for c in expr.children]
        # THE single zero rule (K-SAG F25-5 Z): the numeral 0 is a scalar factor
        # (0 ⊗ x = 0·x), a product with a zero factor THE zero of its computed
        # type — 0 ⊗ u of an E-section is no TM value, 0 ⊗ (X·Y) no tensor
        zero = any(_is_zero_kind(p) for p in parts)
        if any(p.any_degree for p in parts):
            return UNKNOWN  # a factor of an open degree: no signature shown
        parts = [_as_term(p) if p.zero else p for p in parts if p.kind != "zero"]
        if not parts:
            return ZERO
        value = _kind_of_tensor_factors(parts)
        if len(parts) == 1 and value.known:
            value = parts[0]  # 0 ⊗ x = 0·x: x's own type (a vector, not a (1, 0) tensor)
        return _zeroed(value) if zero else value

    # --- operator applications --------------------------------------
    if isinstance(expr, Act):
        from jacopy.central.objects.signature import shadow_act; return shadow_act(expr, _kind_of_act(expr, registry), registry)  # noqa: E702,E501

    # --- brackets ---------------------------------------------------
    from jacopy.algebra.commutator import Commutator
    from jacopy.algebra.lie_bracket_vf import LieBracketVF
    from jacopy.brackets.base import BracketApply

    if type(expr) is LieBracketVF:
        return _kind_of_lie_bracket_vf(expr, registry)
    if isinstance(expr, BracketApply):
        return _kind_of_bracket(expr, registry)
    if isinstance(expr, Commutator):
        return _kind_of_commutator(expr, registry)

    # --- derivation atoms: vector-valued ones carry a wedge lift ----
    if isinstance(expr, Derivation):
        lift = own_degree(expr, mode="type", attr="wedge_degree", statement="has this exterior degree")
        if isinstance(lift, Degree):
            if lift == Degree.const(1):
                return Kind("vector", bundle=getattr(expr, "bundle", None))
            return Kind("operator", lift)  # an operator that also lives in the wedge algebra
        return Kind("operator")

    # --- library operator atoms (♭, ♯): their degree is the SHIFT of the
    # operator, never an exterior degree of a value — an operator (K-SAG
    # F25-4 T5, F25G3 K4X-G S-1: g♭ was a 1-form, π♯ a (−1)-form, so g♭∧g♭ = 0
    # and g♭ + a = a + g♭ closed) ---
    if _is_typed_operator(expr):
        # a caller's subclass that states nothing (a library instance was typed
        # above, by _composite_kind): THE library typing of its class (K-SAG
        # F25-5, F25G4 K3b S-7) — the parametric operators from their parameter
        from jacopy.central.objects.musical import Flat, Sharp

        own = _operator_kind(expr, registry)
        if own is not None:
            return own
        if isinstance(expr, (Flat, Sharp)):
            # the bare musical map exists only for its carrier (THE carrier judgment)
            return _verdict_kind(musical_carrier_fit(expr, registry), Kind("operator"))
        return Kind("operator")

    # --- other atoms: their own degree (0 = function, k = k-form) ---
    deg = own_degree(expr, mode="type")
    if isinstance(deg, Degree):
        if deg == Degree.const(0):
            return FUNCTION
        return Kind("form", deg, bundle=getattr(expr, "bundle", None))
    return UNKNOWN


def _kind_of_hodge(inner: Kind, mb, dim) -> Kind:
    """``⋆x`` for ``x`` of kind ``inner`` and a metric of bundle ``mb``."""
    if inner.kind == "function":
        inner = Kind("form", 0, bundle=None)
    if inner.kind != "form":
        return MISMATCH
    bv, bundle = _one_bundle([inner, Kind("form", bundle=mb)])  # KS-9: unified (K-SAG F25-5 B)
    if bv != _OK:
        return MISMATCH
    if is_unknown(inner.degree):
        return Kind("form", bundle=bundle)  # an inhomogeneous form stays a form
    return _form_or_lower(dim - inner.degree, bundle)


def _kind_of_tensor_factors(parts) -> Kind:
    """``x_1 ⊗ … ⊗ x_n`` of factors of kinds ``parts``: signatures add; an
    operator factor, an inhomogeneous form: no tensor; a form times a value of
    another bundle: the valued form (lane T, :func:`_valued_tensor_product`)."""
    if any(p.kind == "unknown" for p in parts):
        return UNKNOWN
    valued = _valued_tensor_product(parts)
    if valued is not None:
        return valued
    sigs = [_as_signature(p) for p in parts]
    if all(s is not None for s in sigs):
        q = sum((Degree.const(s[0]) if isinstance(s[0], int) else s[0] for s in sigs), Degree.const(0))
        r = sum((Degree.const(s[1]) if isinstance(s[1], int) else s[1] for s in sigs), Degree.const(0))
        # a factor of a SYMBOLIC degree gives a symbolic signature (K-SAG
        # F25-T4: h ⊗ a with h a k-form is a (0, k + 1) tensor)
        if q.as_int() is not None and r.as_int() is not None:
            return _bundled(Kind("tensor", signature=(q.as_int(), r.as_int())), parts)
        return _bundled(_tensor_sig_kind(q, r), parts)
    # an operator factor, an inhomogeneous form: no tensor (K-SAG F25-T4)
    return MISMATCH


def _valued_as_tensor(k: Kind) -> Optional[Kind]:
    """THE identification of a TM-valued ``p``-form with a ``(1, p)`` tensor
    (Ω^p(M; TM) ≅ Γ(Λ^p T*M ⊗ TM); lead decision on F25G4 K3b K-1): the
    ``(1, p)`` tensor Kind of a valued form whose base and values are the
    tangent bundle (a TM vector), ``p ≥ 1`` concrete; ``None`` otherwise. In
    THE slot convention (covector slots first) ``a·X`` reads as the (1, 1)
    tensor ``T(β, Y) = β(X)·a(Y)``. For ``p ≥ 2`` the image is antisymmetric in
    its lower slots: the identification gives the Kind of a SUM (``T + w·X`` is a
    (1, 2) tensor), never the equality of a general (1, p) tensor with a valued
    form. ONE rule: the sum typing and the prove gate's side comparison call it
    (merge item MERGE-F25-6), nothing re-implements it."""
    if k.kind != "valued_form" or k.values is None:
        return None
    vals = _as_vector(k.values)
    p = k.concrete_degree
    if vals.kind != "vector" or p is None or p < 1:
        return None
    for b in (k.bundle, vals.bundle):
        if b is None or not _is_tangent_bundle(b):
            return None
    ok, bundle = _unify_bundles([k.bundle, vals.bundle])  # THE unification (KS-9, K-SAG F25-5 B)
    if not ok:
        return None
    return Kind("tensor", signature=(1, p), bundle=bundle)


def _valued_tensor_product(parts: Tuple[Kind, ...])-> Optional[Kind]:
    """``α ⊗ v`` of ONE form ``α`` (over a base) and ONE value ``v`` of ANOTHER
    bundle (a section of E, a multivector or tensor of it): an element of
    Ω^p(M) ⊗ Γ(F) = Ω^p(M; F) — the very valued form ``α·v`` is (K-SAG F25-5,
    F25G4 K3b K-1: the bundle clash made it a mismatch). ``None`` for any
    other product (the tensor typing below; functions are coefficients)."""
    rows = [p for p in parts if p.kind != "function"]
    if len(rows) != 2:
        return None
    forms_ = [p for p in rows if p.kind == "form"]
    values = [p for p in rows if _as_vector(p).kind in ("vector", "multivector", "tensor")]
    if len(forms_) != 1 or len(values) != 1:
        return None
    form, value = forms_[0], _as_vector(values[0])
    if form.bundle is None or value.bundle is None or _same_bundle_id(form.bundle, value.bundle):
        return None  # one base: a tensor of that base (below)
    return _valued_form(form.degree, form.bundle, value)


def _kind_of_valued_partial_eval(expr, head: Kind, registry) -> Kind:
    """A partial evaluation of an E-valued ``p``-form (Ω^p(M; E), ``w·u``) with
    ``j`` vectors fixed: an E-valued ``(p − j)``-form — the VALUES are carried,
    as in the evaluation and pairing typings of the same head (K-SAG F25-5,
    F25G4 K3b S-1: the values were dropped and ``(w·u)(X, ·) + c`` was typed a
    sum of 1-forms). The node's arity is the form degree (``(a·u)(X, ·)`` of a
    1-form ``a`` in a 2-slot node is no object; of an inhomogeneous valued form
    no single arity fits); its slots take vectors of the form's base."""
    fixed = [kind_of(v, registry) for _, v in expr.fixed]
    verdicts = [_BAD if expr.slot_kind == "covector" else _OK]  # a form's slots take vectors
    verdicts += [_fits(k, "vector") for k in fixed]
    p = head.concrete_degree
    if p is not None:
        verdicts.append(_OK if p == expr.arity else _BAD)
    elif not isinstance(head.degree, Degree):
        verdicts.append(_BAD)  # an inhomogeneous valued form has no single arity
    elif not (head.zero and head.any_degree):
        # only a zero of an OPEN degree is exempt (the one zero rule, lane Z; merge item)
        verdicts.append(_symbolic_misfit(head.degree, expr.arity))
    v = _worst(verdicts)
    bundle = head.bundle
    if v == _OK:
        # THE unification of the base with the fixed vectors (KS-9, lane B; merge item):
        # the value carries the most specific bundle
        v, bundle = _one_bundle([Kind("form", bundle=head.bundle)] + fixed)
    value = _valued_form(_valued_degree(head.degree, Degree.const(-len(fixed))), bundle, head.values)
    return _verdict_kind(v, value)


def _kind_of_commutator(expr, registry) -> Kind:
    """``[A, B] = A·B − (−1)^{|A||B|} B·A`` (K-SAG F25-T4): the graded
    commutator in the algebra both operands live in —

    * two TANGENT vector fields: their Lie bracket, a vector field;
    * two elements of one graded algebra (functions, forms, abstract graded
      symbols): an element of degree ``|A| + |B|`` (a function for two
      functions);
    * two OPERATORS (an operator, a tangent vector field acting on
      functions, a function acting by multiplication, an abstract graded
      symbol in operator position): an operator.

    A value that is no operator (a form, a p-vector, a tensor, a section of
    another bundle) beside an operator is in no common algebra: a mismatch."""
    kinds = [_as_vector(kind_of(x, registry)) for x in (expr.a, expr.b)]
    xs = [expr.a, expr.b]
    zeros = [k for k in kinds if _is_zero_kind(k)]
    if zeros:
        # THE single zero rule (K-SAG F25-5 Z): [0, B] is THE zero of the
        # commutator's computed type — the numeral 0 is an element of the
        # algebra B lives in (a 0-form beside a form or a function), so [0, u]
        # of an E-section is as ill-typed as [u, u], [0, X·Y] an operator zero
        if all(k.kind == "zero" for k in kinds):
            return ZERO
        for i, k in enumerate(kinds):
            if k.kind == "zero":
                o = kinds[1 - i]
                kinds[i] = FUNCTION if o.kind in ("function", "form") else _as_term(o)
                xs[i] = xs[1 - i]
            elif k.zero:
                kinds[i] = _as_term(k)
        return _zero_of(_commutator_value(kinds, xs), [k for k in zeros if k.kind != "zero"])
    return _commutator_value(kinds, xs)


def _commutator_value(kinds: Tuple[Kind, ...], xs)-> Kind:
    """The commutator of operands ``xs`` of kinds ``kinds``
    (:func:`_kind_of_commutator`)."""
    if any(k.kind == "mismatch" for k in kinds):
        return MISMATCH
    if any(not k.known for k in kinds):
        return UNKNOWN
    a: Kind
    b: Kind
    a, b = kinds
    if a.kind == "vector" and b.kind == "vector":
        if all(is_operator_factor(k, x) for k, x in zip(kinds, xs)):
            return _bundled(Kind("vector"), kinds)
        return MISMATCH  # sections of another bundle do not act: no Lie bracket of operators
    if all(k.kind in ("function", "form") for k in kinds):
        if all(k.kind == "function" for k in kinds):
            return FUNCTION
        if all(isinstance(kind_degree(k), Degree) for k in kinds):
            return _bundled(Kind("form", kind_degree(a) + kind_degree(b)), kinds)
        return _bundled(Kind("form"), kinds)

    def operator_like(k, x) -> bool:
        return k.kind in ("operator", "function") or (k.kind == "vector" and is_operator_factor(k, x)) or (
            isinstance(x, Symbol) and k.kind == "form")

    if all(operator_like(k, x) for k, x in zip(kinds, xs)):
        return Kind("operator")
    return MISMATCH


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

    try:
        with _in_registry(registry):
            deg = calc.form_degree(x, registry)
    except ValueError:
        return None  # the hook's documented "undetermined" answer; anything else is a bug
    return deg.as_int() if isinstance(deg, Degree) else None


def _calc_section(calc, x, registry) -> bool:
    """Is ``x`` a section-valued expression of the hooked calculus ``calc``
    (a section, a function multiple, a sum of such) by its own hook?"""

    try:
        with _in_registry(registry):
            return bool(calc.is_section_valued(x, registry))
    except ValueError:
        return False  # the hook's documented "cannot tell"; anything else is a bug


def _calc_slot(calc, x, want: str, registry) -> str:
    """The verdict of ``x`` in a slot of the hooked calculus ``calc``
    (K-SAG F25-3, lead decision on F25G2 K2 S-4: the tilde operators type
    their slots): ``want`` ``"section"`` (the direction of ``L``, an argument
    of a form's evaluation), ``"form"`` (the argument of ``d``) or
    ``"either"`` (the argument of ``L``: a form or a section). A value the
    calculus' hooks KNOW to be something else — a vector field in a section
    slot, a section or an ordinary 2-form under ``d̃`` — is a mismatch; one
    they cannot tell about is not shown (unknown). A calculus of a COTANGENT
    algebroid (:attr:`BracketCalculus.cotangent_of`) types its slots by THE
    kind table (:func:`_cotangent_slot`)."""
    k = kind_of(x, registry)
    if k.kind == "zero":
        return _OK
    if k.kind == "mismatch":
        return _BAD
    B = getattr(calc, "cotangent_of", None)
    if B is not None:
        return _cotangent_slot(k, want, B)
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


def _cotangent_slot(k: Kind, want: str, B) -> str:
    """A slot of the calculus of the COTANGENT algebroid of ``B`` (the tilde
    and Lichnerowicz calculi; K-SAG F25-T4), by THE kind table: its SECTIONS
    are 1-forms of ``B``, its FORMS functions, vectors and multivectors of
    ``B`` (a ``p``-form of the calculus is a ``p``-vector). A form of a
    symbolic degree ``k`` is a section only when ``k = 1`` and a calculus form
    only when ``k = 0`` — not as written."""
    if k.kind == "zero":
        return _OK
    if k.kind == "mismatch":
        return _BAD
    if not k.known:
        return _UNK
    if not _unify_bundles([k.bundle, B])[0]:
        return _BAD
    kv = _as_vector(k)
    symbolic_form = kv.kind == "form" and kv.concrete_degree is None and _fixed_degree(kv)
    section = _fits(k, "form", 1)
    calc_form = _OK if kv.kind in ("function", "vector", "multivector") else (
        _symbolic_misfit(kind_degree(kv), 0) if symbolic_form else _BAD)
    if want == "section":
        return section
    if want == "form":
        return calc_form
    if section == _OK or calc_form == _OK:
        return _OK
    return _BAD


def _cotangent_value(n, B) -> Kind:
    """A ``n``-form of the cotangent algebroid calculus of ``B``: a function
    (n = 0), a vector field (n = 1), an ``n``-vector (``n`` a :class:`Degree`
    polynomial when symbolic); zero for a negative concrete ``n``."""
    n = Degree.const(n) if isinstance(n, int) else n
    if not isinstance(n, Degree):
        return Kind("multivector", bundle=B)  # an inhomogeneous calculus form (K-SAG F25-T4)
    c = n.as_int()
    if c is not None and c < 0:
        return ZERO
    if c == 0:
        return FUNCTION
    return Kind("multivector", n, bundle=B)  # a 1-vector is a vector (_as_vector) and evaluates on 1-forms


def _default_grading_value(calc, inner: Kind, which: str) -> Kind:
    """The value of ``d`` / ``L`` of a calculus that names no bundle and keeps
    the DEFAULT grading (no ``form_degree`` / ``section_test`` hook: ordinary
    forms, sections the vectors of the typing) — a section's ``L`` a section
    of the same (unnamed) bundle, a ``p``-form's ``L`` a ``p``-form, its ``d``
    a ``(p + 1)``-form, ``d f`` a 1-form (K-SAG F25-T4: such a calculus says
    what its values are). A calculus with its own hooks that does not declare
    its values (``cotangent_of``) is a caller's structure: unknown."""
    if getattr(calc, "_form_degree", None) is not None or getattr(calc, "_section_test", None) is not None:
        return UNKNOWN
    iv = _as_vector(inner)
    if which == "L":
        if iv.kind == "vector":
            return Kind("vector", bundle=iv.bundle)
        if iv.kind == "form" and isinstance(kind_degree(iv), Degree):
            return Kind("form", kind_degree(iv), bundle=iv.bundle)
        return UNKNOWN
    if iv.kind == "function":
        return Kind("form", 1)
    if iv.kind == "form" and isinstance(kind_degree(iv), Degree):
        return Kind("form", kind_degree(iv) + Degree.const(1), bundle=iv.bundle)
    return UNKNOWN


def _calc_form_kind_degree(k: Kind):
    """The calculus-form degree of a value of kind ``k`` in a cotangent
    algebroid calculus (a function 0, a vector 1, a ``p``-vector ``p``)."""
    kv = _as_vector(k)
    if kv.kind == "function":
        return Degree.const(0)
    if kv.kind == "vector":
        return Degree.const(1)
    return kind_degree(kv)


def _hooked_value_calculus(x):
    """The hooked calculus whose FORM ``x`` is (``d̃ω``, ``L̃_α ω`` and their
    negations), or ``None`` — never a cotangent algebroid calculus, whose
    values THE kind table types (K-SAG F25-T4)."""
    from jacopy.algebra.derivation import Act

    while isinstance(x, Neg):
        x = x.arg
    if isinstance(x, Act):
        calc = _hooked_calculus(x.op)
        if calc is not None and getattr(calc, "cotangent_of", None) is not None:
            return None
        return calc
    return None


def _kind_of_hooked_act(op, arg, calc, registry) -> Kind:
    """``d_c(x)`` / ``L_c(V)(x)`` of a hooked calculus ``c``: the slots are
    typed by the calculus' own hooks (:func:`_calc_slot`); ``L_c(V) f`` of a
    function is a function (``ρ(V)(f)``), every other value of the calculus
    is one of ITS forms or sections, which THE kind table does not grade —
    unknown, never guessed: the node has a typing contract, so an unknown value
    is UNTYPED and the prove gate refuses it (no exemption remains)."""
    from jacopy.central.calculus.bracket_calculus import LieDerivative  # noqa: WPS433

    if isinstance(op, LieDerivative):
        v = _worst([_calc_slot(calc, op.vector, "section", registry), _calc_slot(calc, arg, "either", registry)])
        if v != _OK:
            return _verdict_kind(v, UNKNOWN)
        inner = kind_of(arg, registry)
        if inner.kind == "zero" or kind_of(op.vector, registry).kind == "zero":
            return ZERO
        if inner.kind == "function":
            return FUNCTION
        B = getattr(calc, "cotangent_of", None)
        if B is None:
            return _default_grading_value(calc, inner, "L")
        # the direction, the argument and the calculus' bundle are ONE bundle, unified;
        # the value carries the most specific (KS-9, K-SAG F25-5 B)
        ok, B = _unify_bundles([B, kind_of(op.vector, registry).bundle, inner.bundle])
        if not ok:
            return MISMATCH
        if _fits(inner, "form", 1) == _OK:
            return Kind("form", 1, bundle=B)  # L̃_α β = [α, β]: a section, a 1-form
        if _as_vector(inner).kind not in ("vector", "multivector"):
            return UNKNOWN  # an operator read by the hooks (see _calc_slot)
        return _cotangent_value(_calc_form_kind_degree(inner), B)  # L̃ keeps the calculus degree
    v = _calc_slot(calc, arg, "form", registry)
    if v != _OK:
        return _verdict_kind(v, UNKNOWN)
    inner = kind_of(arg, registry)
    if inner.kind == "zero":
        return ZERO
    B = getattr(calc, "cotangent_of", None)
    if B is None:
        return _default_grading_value(calc, inner, "d")
    if _as_vector(inner).kind not in ("function", "vector", "multivector"):
        return UNKNOWN  # unreachable after the slot check: a calculus form is one of these
    deg = _calc_form_kind_degree(inner)
    return _cotangent_value(deg + Degree.const(1) if isinstance(deg, Degree) else deg, B)


def _kind_of_hooked_eval(calc, head, args, registry) -> Kind:
    """A form ``h`` of the hooked calculus ``calc`` evaluated on ``args``
    (``⟨d̃f, α⟩``, ``(d̃X)(α, β)``): a function when ``h`` is a ``p``-form of
    the calculus and the ``p`` arguments are its SECTIONS (1-forms for the
    tilde calculus); a vector field, a function, too many arguments: a
    mismatch."""
    p = _calc_form_degree(calc, head, registry)
    verdicts = [_calc_slot(calc, a, "section", registry) for a in args]
    # the head and its arguments are of ONE bundle, unified (KS-9, K-SAG F25-5 B)
    verdicts.append(_OK if _unify_bundles([kind_of(head, registry).bundle]
                                          + [kind_of(a, registry).bundle for a in args])[0] else _BAD)
    if p is not None:
        verdicts.append(_OK if p == len(args) else _BAD)
    else:
        verdicts.append(_UNK)
    return _verdict_kind(_worst(verdicts), FUNCTION)


def _tilde_form_fit(form, registry) -> str:
    """THE contraction-argument judgment of ``ι̃_ω`` (one source for the bare
    operator, its application and its wedge shift; K-SAG F25-4 T5): ``ω`` a
    1-form (:func:`is_one_form_leg`) or a zero; a known value of another kind
    (a vector field, a bivector, a function, a form of another bundle) a
    mismatch; anything else not shown."""
    wk = kind_of(form, registry)
    if wk.kind == "mismatch":
        return _BAD
    if wk.kind == "zero":
        return _OK
    if wk.bundle is not None and not _is_tangent_bundle(wk.bundle):
        return _BAD  # the tilde calculus contracts with 1-forms of M (T*M), not of another bundle
    if is_one_form_leg(form, registry):
        return _OK
    return _BAD if wk.known else _UNK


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
    wv = _tilde_form_fit(op.form, registry)
    inner = _as_vector(kind_of(arg, registry))
    if inner.kind in ("zero", "function"):
        iv, value = _OK, ZERO
    elif inner.kind in ("vector", "multivector"):
        p = inner.concrete_degree
        if inner.bundle is not None and not _is_tangent_bundle(inner.bundle):
            iv, value = _BAD, UNKNOWN
        elif p is None:
            # a k-vector of a SYMBOLIC k: a (k − 1)-vector by Degree arithmetic
            # (K-SAG F25-T4); of an undetermined degree: a multivector
            iv, value = _OK, (Kind("multivector", kind_degree(inner) - Degree.const(1), bundle=inner.bundle)
                              if isinstance(kind_degree(inner), Degree) else Kind("multivector", bundle=inner.bundle))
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
    if wk.kind == "zero":
        # ι̃_0 V: the zero — only where ι̃ along a 1-form is defined on V (K-SAG F25-4 T5,
        # the S3 root: the zero shortcut stood before the domain check)
        return ZERO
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
    k = _as_vector(k)  # a 1-vector IS a vector field (d̃f, L̃_α X)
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


def _has_operator_content(e) -> bool:
    """Does ``e`` hold an operator (a derivation, a commutator) outside the
    argument slot of an application (``D(x)`` is a value)?"""
    from jacopy.algebra.commutator import Commutator  # noqa: WPS433
    from jacopy.algebra.derivation import Act, Derivation  # noqa: WPS433

    if isinstance(e, (Derivation, Commutator)):
        return True
    if isinstance(e, Act):
        return _has_operator_content(e.arg)  # the op slot is an application
    return any(_has_operator_content(c) for c in e.children)


def product_factor_class(e, registry=None) -> str:
    """THE type judge's class of ``e`` as a FACTOR of a product (the order
    judgment's and the product sort's one reading; K-SAG F26-T T0 gate r3,
    ruling 1b): ``"scalar"`` (kind function / zero), ``"value"`` (a form, or
    an untyped vector-free value such as ``D(x)``), ``"elem"`` (a
    multivector-type element with a certified exterior degree, ``d̃X``), else
    ``"op"`` — vectors, operators, tensors, mismatches and commutators read
    as operators in a product (a composition): they never move by a degree."""
    k = kind_of(e, registry).kind
    if k in ("function", "zero"):
        return "scalar"
    if k == "form":
        return "value"
    if k == "multivector":
        return "elem"
    if k != "unknown":
        return "op"  # vector, operator, tensor, mismatch
    if _has_operator_content(e):
        if has_vector_content(e, registry):
            try:
                wedge_factor_degree(e, registry)
                return "elem"
            except ValueError:
                return "op"
        return "op"
    return "value"


def abstract_derivation_atom(e) -> bool:
    """Is ``e`` an ABSTRACT derivation atom — a ``Derivation`` whose action the
    library does not know (``Derivation("D1", 1)``, or a caller's direct
    subclass of it), as opposed to an operator whose action the library
    defines (``d``, ``ι_X``, ``L_X``, a vector field, the multivector
    interior product: a library subclass)? The nearest library class of its
    type is ``Derivation`` itself."""
    from jacopy.algebra.derivation import Derivation  # noqa: WPS433
    from jacopy.core.trust import is_library_class  # noqa: WPS433

    if not isinstance(e, Derivation) or not e.is_atom:
        return False
    nearest = next((k for k in type(e).__mro__ if is_library_class(k)), None)
    return nearest is Derivation


def signed_swap_reading(a, b, registry=None) -> str:
    """THE type judge's reading of the product ``a·b`` for a SIGNED swap
    (``a·b = ±b·a`` by the Koszul sign of the degrees; K-SAG F26-T T0 gate
    r3, ruling 1). Every code path that trades two factors of a product asks
    it through THE order judgment (:func:`~jacopy.central.calculus.scalars.order_judgment`)
    — never by a reading of its own:

    * ``"graded"`` — neither factor is an operator (:func:`product_factor_class`
      not ``"op"``): a product of elements, not a composition; which such
      pairs trade places, and with which sign, is the typing step's
      (:func:`~jacopy.central.calculus.scalars._order_by_typing`);
    * ``"composition"`` — otherwise: an operator factor composes, and no
      parity and no declaration on one factor gives a composition a sign:
      two operators trade places only by an order RELATION of the two
      (:func:`operator_relation`: the caller's axiom ``AntiCommute(D, E)`` /
      ``Commute(D, E)``), and an operator whose action the library knows
      passes a form or a function only by its Leibniz rule
      (``[d, a∧] = (da)∧``), never with a sign. A square the library proves
      zero is no order relation: ``d∘d = 0`` is the library's rule ``d² = 0``
      itself (:class:`~jacopy.central.tangent.cartan_rules.DSquaredZeroDefinition`,
      where the applied ``d(d(x)) = 0`` closes), never a swap."""
    ca, cb = product_factor_class(a, registry), product_factor_class(b, registry)
    if ca != "op" and cb != "op":
        return "graded"
    return "composition"


def relation_subject(e) -> str:
    """THE type judge's class of ``e`` as a SUBJECT of an order relation
    (K-SAG F26-T, design note §4), read from its own type (no registry):

    * ``"abstract"`` — an operator ATOM whose action the library does not
      know: a :func:`abstract_derivation_atom` (``Derivation("D", 1)``), or a
      caller's atom typed an operator whose nearest library class is no
      library operator class;
    * ``"library"`` — an operator atom whose action the library knows
      (``d``, ``ι_X``, ``L_X``, a vector field, a caller's subclass of one);
    * ``"compound"`` — an operator that is no atom (a composition, a sum, a
      commutator): a relation is read between adjacent ATOMS of a product;
    * ``"value"`` — no operator (a form, a function, a multivector, a bare
      symbol, a tensor value)."""
    from jacopy.algebra.derivation import Derivation  # noqa: WPS433
    from jacopy.core.expr import Atom  # noqa: WPS433
    from jacopy.core.trust import is_library_class  # noqa: WPS433

    typed = kind_of(e, None)  # a typing that fails is the typing's report (no broad handler: the typing ratchet)
    if not is_operator_factor(typed, e):
        return "value"
    if not isinstance(e, Atom):
        return "compound"
    if abstract_derivation_atom(e):
        return "abstract"
    nearest = next((k for k in type(e).__mro__ if is_library_class(k)), None)
    if nearest is None or any(nearest is k for k in (Derivation, Symbol, Atom, Expr)):
        return "abstract"  # no library class says what it does
    return "library"


def relation_refusal(left, right, sign: int) -> Optional[str]:
    """Why THE type judge refuses the order relation ``left∘right = sign ·
    right∘left`` as the caller's axiom, or ``None`` when it is accepted
    (design note §4, the table of K-SAG F26-T):

    * two abstract operator atoms, or an abstract one and a library
      operator (``D`` commutes with ``d``): accepted, the caller's axiom;
    * two library operators: refused — what their composition is follows
      from the library's own rules (Leibniz, Cartan, ``d² = 0``), never from
      the caller's axiom (``AntiCommute(d, ι_X)`` would make ``L_X = 0``);
      a library operator's square (``d∘d``, ``ι_X∘ι_X``, ``L_X∘L_X``,
      ``X∘X``) is refused alike;
    * an operator and a value: refused — ``[D, a∧] = (Da)∧``, so what is
      meant is ``D(a) = 0``;
    * two values: refused — the sign of a product of values (the wedge)
      comes from their degrees;
    * a compound operator: refused — the relation is read between adjacent
      atoms of a product;
    * ``Commute(D, D)``: refused — it states nothing."""
    from jacopy.core.trust import same_value  # noqa: WPS433

    ka, kb = relation_subject(left), relation_subject(right)
    if sign > 0 and same_value(left, right):
        return "an operator commutes with itself; the relation states nothing"
    if "compound" in (ka, kb):
        return ("an order relation is read between adjacent operator ATOMS of a product; a composite operator "
                "is no such atom (declare the relation of its atoms)")
    if ka == "value" and kb == "value":
        return ("neither is an operator: the sign of a product of values (the wedge) comes from their degrees; "
                "declare their Graded degrees")
    if "value" in (ka, kb):
        op, val = (left, right) if kb == "value" else (right, left)
        o, v = op._repr_inner(), val._repr_inner()
        return (f"{v} is no operator: the commutator of {o} with the multiplication by {v} is the multiplication by "
                f"{o}({v}), so what is meant is {o}({v}) = 0; state that (an ExplicitAssumption rule "
                f"{o}({v}) = 0), not an order relation")
    if ka == "library" and kb == "library":
        if same_value(left, right):
            return ("an operator whose action the library knows: what its square is follows from the library's "
                    "own rules, never from the caller's axiom (d∘d = 0 is the library's theorem d² = 0, "
                    "ι_X(ι_X(ω)) = 0 the alternation of ω; L_X∘L_X and X∘X are no zero)")
        if all(_as_vector(kind_of(x, None)).kind == "vector" for x in (left, right)):
            o, p = left._repr_inner(), right._repr_inner()
            return (f"{o}∘{p} − {p}∘{o} is the Lie bracket [{o}, {p}] of two vector fields; that it vanishes "
                    "(coordinate fields) is a consistent hypothesis, not a library theorem, but an order relation "
                    "of two operators whose action the library knows is not accepted (completeness loss 17: "
                    "the hypothesis has no spelling that reorders compositions yet)")
        return ("both are operators whose action the library knows: their commutator follows from the "
                "library's own rules (Leibniz, Cartan: [d, ι_X] = L_X, so AntiCommute(d, ι_X) would make "
                "L_X = 0), never from the caller's axiom")
    return None


def commutator_sign(a, b) -> Optional[int]:
    """The sign ``(−1)^{|a||b|}`` of the graded commutator ``[a, b] = a∘b −
    (−1)^{|a||b|} b∘a`` by THE degree judge's operator degrees (``−1``,
    ``+1``), or ``None`` when a degree is not read or the parity of the
    product is not decided (``Derivation("Dn", n)``: declare the relation
    itself)."""
    da = degree_reading(a, None, operator=True).operator_degree
    db = degree_reading(b, None, operator=True).operator_degree
    if da is None or db is None:
        return None
    parity = (da * db).parity()
    if parity is None:
        return None
    return -1 if parity == 1 else 1


def operator_relation(a, b, registry=None) -> Optional[Tuple[Degree, str]]:
    """THE order relation of two adjacent operator factors ``a·b`` — the ONE
    reader of the registry's order relations (K-SAG F26-T, design note §3),
    asked only by THE order judgment
    (:func:`~jacopy.central.calculus.scalars.order_judgment`):
    ``(delta, source)`` with ``a·b = (−1)^delta · b·a``, or ``None``.

    ``"caller_axiom"`` — the registry holds the caller's relation of the
    pair (``AntiCommute`` / ``Commute`` / a vanishing ``Commutator``),
    VISIBLE (strict mode, ``axioms()``); the read is recorded, so the
    verdict's ``requires`` carry ``caller axiom: <statement>``, and a citing
    registry without it, or this registry after a retract, answers
    differently. There is no second source: a square the library proves
    zero is the library's rule, not an order relation (``d∘d = 0`` is
    :class:`~jacopy.central.tangent.cartan_rules.DSquaredZeroDefinition`,
    the rule the applied ``d(d(x)) = 0`` closes by; K-SAG F26-T fix round
    4, no two verdicts for one statement)."""
    if registry is None:
        return None
    from jacopy.core.properties import OrderRelation  # noqa: WPS433

    key = registry._relation_key(a, b)  # noqa: SLF001 - THE key of the registry's relation store
    if registry.peek(key, OrderRelation) is None:
        return None  # nothing declared (or hidden): no permission, no absent read piles up
    rel = registry.get(key, OrderRelation)  # the caller's axiom, recorded as the verdict's hypothesis
    if rel is None:
        return None
    return Degree.const(0 if rel.sign > 0 else 1), "caller_axiom"


def _kind_of_ordered_product(children, kinds, registry, *, composition_only=False):
    """The product's kind in the ORDER of its children (K-SAG F25G K3 S-1):
    a non-constant function factor to the RIGHT of an operator factor makes
    the product a composition ``D∘f`` — an operator, not ``f·D``; two or
    more operator factors of known kind (``X·Y``) are a composition of
    typed operators — an operator (K2 S-3: no vector, no form); otherwise
    :func:`_kind_of_product`. ℝ-constants commute with everything.
    ``composition_only``: just whether a non-constant function stands to the
    right of an operator factor (THE ``X∘f`` reading, for
    :func:`is_function_composition`)."""
    from jacopy.central.calculus.scalars import is_real_constant  # noqa: WPS433

    ops = [i for i, (c, k) in enumerate(zip(children, kinds)) if is_operator_factor(k, c)]
    if composition_only and not ops:
        return False
    if ops:
        first = ops[0]
        behind = any(k.kind == "function" and not is_real_constant(c, registry)
                     for c, k in list(zip(children, kinds))[first + 1:])
        if composition_only:
            return behind
        rest = [k for k in kinds if k.kind not in ("function", "zero")]
        if behind or (len(ops) >= 2 and len(rest) == len(ops)):
            return Kind("operator")
    coefficient = _kind_of_coefficient_product(children, kinds)
    if coefficient is not None:
        return coefficient
    return _kind_of_product(kinds)


def _valued_degree(degree, shift):
    """THE degree arithmetic of valued forms (K-SAG F25-4 T5, F25G3 K4 M-1):
    ``degree + shift`` (``shift`` a :class:`Degree`, negative to lower), or
    ``Unknown`` for an INHOMOGENEOUS valued form (a sum of different degrees:
    no single degree, and the result has none either)."""
    if not isinstance(degree, Degree) or not isinstance(shift, Degree):
        return Unknown
    return degree + shift


def _valued_form(degree, base, values: Kind) -> Kind:
    """A form of ``degree`` on ``base`` with values in ``values``' fibre
    (Ω^p(M; E)); degree 0 is the value itself (a section)."""
    if isinstance(degree, Degree) and degree.as_int() == 0:
        return values
    return Kind("valued_form", degree, bundle=base, values=values)


def _kind_of_coefficient_product(children, kinds: Tuple[Kind, ...])-> Optional[Kind]:
    """A product of FORM coefficients (forms, abstract graded scalars) with ONE
    other factor (K-SAG F25-T4; Oğuzhan's rule of 2026-10-29: an object that
    mathematics defines gets its type):

    * one VALUE — a vector, a section of E, a multivector, a tensor, a valued
      form: a form with values in its bundle, Ω^p(M; E) (``e^b·e_a`` = e^b ⊗ e_a,
      ``α·β·[u, v]_E``; the degrees of the coefficients add). A TANGENT vector
      field to the LEFT of a form coefficient is the composition X∘(a·), and a
      vector field acts on functions only — no value: a mismatch;
    * one OPERATOR (an operator kind: d, ι_X, an abstract derivation): an
      operator with form coefficients (the Ω(M)-module of operators on Ω(M);
      form-valued derivations, Frölicher–Nijenhuis).

    ``None`` when the product is not of that shape (no form coefficient, an
    unknown factor, two or more non-coefficient factors)."""
    rows = [(c, k) for c, k in zip(children, kinds) if k.kind not in ("function", "zero")]
    if any(not k.known for _, k in rows):
        return None
    coeff = [(i, k) for i, (_, k) in enumerate(rows) if k.kind == "form"]
    other = [(i, c, k) for i, (c, k) in enumerate(rows) if k.kind != "form"]
    if not coeff or len(other) != 1:
        return None
    k: Kind
    fk: Kind
    i, c, k = other[0]
    degree = Degree.const(0)
    for _, fk in coeff:
        # an INHOMOGENEOUS coefficient ((a + b)·X, (f + a)·X: K-SAG F25-4 T5, F25G3
        # K2 M-1) gives an inhomogeneous valued form, as a·X + b·X is one
        degree = _valued_degree(degree, kind_degree(fk))
    base = _common_bundle([fk for _, fk in coeff])
    if base is _CLASH:
        return MISMATCH
    if k.kind == "operator":
        return Kind("operator")
    kv = _as_vector(k)
    if kv.kind == "vector" and is_operator_factor(kv, c) and any(j > i for j, _ in coeff):
        return MISMATCH  # X·a: X∘(a·) — a vector field acts on functions only
    if kv.kind == "multivector" and not isinstance(kind_degree(kv), Degree) and any(j > i for j, _ in coeff) \
            and (kv.bundle is None or _is_tangent_bundle(kv.bundle)) and not is_section_valued(c) \
            and not (kv.parts is not None and all(isinstance(q, int) and q >= 2 for q, _ in kv.parts)):
        # an INHOMOGENEOUS element of Λ^•TM to the left of a form coefficient may hold a
        # vector field X, and X·a is the composition X∘(a·): no value — one judgment
        # with its terms ((X + P)·w = X·w + P·w; K-SAG F25-4 T5, F25G3 T2b K-N4). Its
        # components are not tracked (no ``parts``) it is refused too (conservative); of
        # known components of degree ≥ 2 only ((P + Q)·w) it holds no vector field and
        # is a value — a valued form with those values (K-SAG F25-5, F25-4 T5 remainder)
        return MISMATCH
    if k.kind == "valued_form":
        b = _common_bundle([k, Kind("form", bundle=base)])
        if b is _CLASH:
            return MISMATCH  # a coefficient form over another base than the valued form's
        return Kind("valued_form", _valued_degree(kind_degree(k), degree), bundle=b, values=k.values)
    if kv.kind in ("vector", "multivector", "tensor"):
        if kv.kind == "vector" and kv.bundle is not None and base is not None and _is_tangent_bundle(kv.bundle):
            # a TM vector over a form of the same base: the base is the most specific of
            # the two (a·X3 with a dimensionless a lives on TM(dim=3); KS-9, K-SAG F25-5 B)
            ok, base = _unify_bundles([base, kv.bundle])
            if not ok:
                return MISMATCH  # a TM vector over a form of another base
        return _valued_form(degree, base, kv)
    return MISMATCH


def undeclared_structure_in(x, registry=None):
    """A node in ``x`` (its edges and the operators of its applications) that
    is a CALLER's structure declaring no output kind or degree — an instance of
    a class outside the library that states nothing of its own
    (:func:`user_declared_kind` ``None``) — or ``None``. THE one reading of the
    second allowed reason for ``unknown`` (K-SAG F25-T4): the prove gate and
    the rules' typed-site question refuse such a value in a typed slot."""
    from jacopy.core.fields import edges
    from jacopy.core.trust import is_library_class

    stack, seen = [x], set()
    while stack:
        n = stack.pop()
        if not isinstance(n, Expr) or id(n) in seen:
            continue
        seen.add(id(n))
        if not is_library_class(type(n)) and user_declared_kind(n) is None \
                and not declared_properties(n, registry):
            from jacopy.algebra.derivation import Derivation

            if isinstance(n, Derivation):
                return n  # an operator of the caller's that says nothing of its output
            if kind_of(n, registry).kind == "unknown":
                return n  # a value of the caller's that says nothing of its kind
        stack.extend(_caller_safe_edges(n))
        op = getattr(n, "op", None)
        if isinstance(op, Expr):
            stack.append(op)
    return None


def is_function_composition(prod, registry=None) -> bool:
    """Is the Product ``prod`` a COMPOSITION ``X∘f`` by THE ordered product
    typing — a tangent vector (operator) factor with a non-constant function
    factor to its RIGHT (K-SAG F25G K3 S-1)? Such a product is an operator,
    never the module product ``f·X``: no graded Leibniz rule of a value
    applies to it (K-SAG F25-T4)."""
    if not isinstance(prod, Product):
        return False
    kinds = [kind_of(c, registry) for c in prod.children]
    return bool(_kind_of_ordered_product(prod.children, kinds, registry, composition_only=True))


def _kind_of_product(kinds: Tuple[Kind, ...])-> Kind:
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
    if any(not k.known for k in rest):
        return UNKNOWN
    if all(k.kind == "form" for k in rest):
        return _bundled(Kind("form"), rest)  # a wedge of forms, one of them inhomogeneous
    vs = [_as_vector(k) for k in rest]
    if all(k.kind == "multivector" for k in vs) or all(k.kind == "tensor" for k in vs) or all(
            k.kind == "vector" and k.bundle is not None and not _is_tangent_bundle(k.bundle) for k in vs):
        # p-vectors (p ≥ 2), tensors or sections of another bundle multiplied: no
        # product of the kind table — a wedge of multivectors is a Wedge node, a
        # tensor product a TensorProduct node (a Product of two signatured
        # factors is ambiguous, tensor.signature_of), and a section acts on
        # nothing (K-SAG F25-T4)
        return MISMATCH
    # every other product of known factors: two values neither of which is a
    # scalar or form coefficient (X·u, P·u, T·S — their tensor product is a
    # TensorProduct node), an operator beside a value that is no form (ι_X·P),
    # valued forms multiplied (Ω(M; E) has no product): no object of
    # mathematics is spelled so — a mismatch (K-SAG F25-T4; the defined ones,
    # form coefficients with one value or operator, are typed by
    # _kind_of_coefficient_product)
    return MISMATCH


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
        if not own_degree(n, mode="stated", attr="wedge_degree"):
            return None
        lift = own_degree(n, attr="wedge_degree", statement="has this exterior degree")
        if isinstance(lift, bool) or not isinstance(lift, (int, Degree)):
            return None
        lift = Degree.const(lift) if isinstance(lift, int) else lift
        if lift == Degree.const(1):
            return Kind("vector", bundle=getattr(n, "bundle", None))
        return Kind("operator", lift)
    stated = []
    if own_degree(n, mode="stated", attr="wedge_degree"):
        stated.append(own_degree(n, attr="wedge_degree", statement="has this form degree"))
    if own_degree(n, mode="stated"):
        stated.append(own_degree(n))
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

    if declared_real_constant(expr, registry):
        return FUNCTION

    deg = declared_degree(expr, registry)
    if deg is None:
        return UNKNOWN
    if deg == Degree.const(0):
        return FUNCTION
    return Kind("form", deg)


def _kind_of_wedge(parts: Tuple[Kind, ...])-> Kind:
    """``∧`` adds exterior degrees: scalar factors are transparent
    (``f ∧ X = f·X``), all forms make a form, all vectors /
    multivectors make a multivector; anything else is unknown.

    THE single zero rule (K-SAG F25-5 Z): the numeral 0 is a scalar factor —
    ``a ∧ 0`` is ``0·a`` (as :meth:`Wedge.make` spells it) — and a wedge with a
    zero factor is THE zero of the wedge's computed type: ``0 ∧ u`` of an
    E-section is a zero of Λ^•E (``0 ∧ u + X`` is ill-typed as ``u + X``),
    ``0 ∧ (X·Y)`` of an operator no value at all."""
    rest = [p for p in parts if p.kind != "zero"]
    if len(rest) != len(parts):
        if not rest:
            return ZERO
        # the numeral factor is a zero of an OPEN degree (0 ∈ Ω^k for every k):
        # the wedge is THE zero of the family and bundle of the other factors,
        # its degree not fixed by the expression
        return _zero_of(_kind_of_wedge(rest), [ZERO_OPEN])
    if any(p.zero for p in parts):
        return _zero_of(_kind_of_wedge([_as_term(p) for p in parts]), [p for p in parts if p.zero])
    parts = [_as_vector(p) for p in parts]
    geometric = [p for p in parts if p.kind != "function"]
    if not geometric:
        return FUNCTION
    if any(not p.known for p in geometric):
        return MISMATCH if any(p.kind == "mismatch" for p in geometric) else UNKNOWN
    valued = [p for p in geometric if p.kind == "valued_form"]
    if len(valued) == 1 and all(p.kind in ("form", "valued_form") for p in geometric) \
            and all(isinstance(kind_degree(p), Degree) for p in geometric):
        # Ω(M; E) is a module over Ω(M): α ∧ K is E-valued of degree |α| + |K|
        total = Degree.const(0)
        for p in geometric:
            total = total + kind_degree(p)
        b = _common_bundle([Kind("form", bundle=p.bundle) for p in geometric])
        return MISMATCH if b is _CLASH else _valued_form(total, b, valued[0].values)
    if any(p.kind not in ("form", "vector", "multivector") for p in geometric):
        return MISMATCH  # an operator / tensor factor (see below)
    if any(is_unknown(kind_degree(p)) for p in geometric):
        # a factor of no single degree (an inhomogeneous element): the wedge is
        # inhomogeneous in the same algebra (K-SAG F25-T4)
        if all(p.kind == "form" for p in geometric):
            return _bundled(Kind("form"), geometric)
        if all(p.kind in ("vector", "multivector") for p in geometric):
            return _bundled(Kind("multivector"), geometric)
        return MISMATCH
    total = Degree.const(0)
    for p in geometric:
        total = total + kind_degree(p)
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
        except Exception as exc:  # noqa: BLE001 - a broken declaration certifies nothing
            from jacopy.proof.expansion import caller_interrupt  # noqa: WPS433 - the caller's interrupt passes

            if caller_interrupt(exc):
                raise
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
            if k.kind in ("operator", "tensor", "form", "valued_form"):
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
            if all(k.kind in ("function", "vector", "multivector") and isinstance(kind_degree(k), Degree)
                   for k in (ka, kb)):
                return _bundled(Kind("multivector", kind_degree(ka) + kind_degree(kb) - Degree.const(1)), [a, b])
            if all(k.kind in ("function", "vector", "multivector") for k in (ka, kb)):
                # an inhomogeneous operand: the bracket is bilinear — an
                # inhomogeneous multivector (K-SAG F25-T4)
                return _bundled(Kind("multivector"), [a, b])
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
    shift = bracket_degree_shift(expr.bracket, typing=True)
    if not isinstance(shift, Degree):
        return UNKNOWN
    if a.kind == "form" and b.kind == "form" and not (is_unknown(a.degree) or is_unknown(b.degree)):
        return _bundled(Kind("form", a.degree + b.degree + shift), [a, b])
    if a.kind == "vector" and b.kind == "vector" and shift == Degree.const(0):
        return _bundled(Kind("vector"), [a, b])
    return UNKNOWN


def _tensor_kind(sig, bundle) -> Kind:
    """THE kind of a value of tensor signature ``sig`` (as the partial
    evaluation reads it): ``(0, 0)`` a function, ``(1, 0)`` a vector,
    ``(0, 1)`` a 1-form, otherwise a tensor."""
    if sig == (0, 0):
        return FUNCTION
    if sig == (1, 0):
        return Kind("vector", bundle=bundle)
    if sig == (0, 1):
        return Kind("form", 1, bundle=bundle)
    return Kind("tensor", signature=sig, bundle=bundle)


def _as_signature(k: Kind):
    """The tensor signature ``(q, r)`` of a value of kind ``k`` — entries
    ints, or :class:`Degree` polynomials for a symbolic degree
    (:attr:`Kind.sym_signature`); ``None`` when it has none."""
    if k.kind == "tensor":
        return k.signature if k.signature is not None else k.sym_signature
    if k.kind == "vector":
        return (1, 0)
    if k.kind == "form" and k.concrete_degree is not None:
        return (0, k.concrete_degree)
    if k.kind == "multivector" and k.concrete_degree is not None:
        return (k.concrete_degree, 0)
    if k.kind in ("form", "multivector") and isinstance(kind_degree(k), Degree):
        return (Degree.const(0), kind_degree(k)) if k.kind == "form" else (kind_degree(k), Degree.const(0))
    if k.kind == "function":
        return (0, 0)
    return None


def _parts_kind(parts, bundle) -> Kind:
    """THE value of an inhomogeneous tensor's components ``parts`` (signatures
    ``(q, r)``, ints or :class:`Degree`): a mismatch when a component has a
    negative entry (a slot it does not have), the one component's kind when
    they agree, else an inhomogeneous tensor carrying them (K-SAG F25-4 T5)."""
    new = set()
    for q, r in parts:
        for x in (q, r):
            c = x.as_int() if isinstance(x, Degree) else x
            if c is not None and c < 0:
                return MISMATCH
        new.add((q.as_int() if isinstance(q, Degree) and q.as_int() is not None else q,
                 r.as_int() if isinstance(r, Degree) and r.as_int() is not None else r))
    if len(new) == 1:
        ((q, r),) = new
        return _tensor_sig_kind(q, r, bundle)
    return Kind("tensor", bundle=bundle, parts=frozenset(new))


def _tensor_sig_kind(q, r, bundle=None) -> Kind:
    """THE kind of a tensor of signature ``(q, r)`` (ints or :class:`Degree`):
    concrete entries as :func:`_tensor_kind`, a symbolic one in
    :attr:`Kind.sym_signature`."""
    q = Degree.const(q) if isinstance(q, int) else q
    r = Degree.const(r) if isinstance(r, int) else r
    cq, cr = q.as_int(), r.as_int()
    if cq is not None and cr is not None:
        if cq < 0 or cr < 0:
            return MISMATCH
        return _tensor_kind((cq, cr), bundle)
    return Kind("tensor", bundle=bundle, sym_signature=(q, r))


def _common_bundle(parts):
    """The one bundle the KNOWN bundles of ``parts`` agree on (``None``: no
    part carries one), or :data:`_CLASH` when two known bundles differ —
    ``μ_E ∧ w`` of an E-form and a TM form lives in no one exterior algebra
    (K-SAG F25-3, F25G2 K3 K-1: it used to be melted into "no bundle")."""
    ok, bundle = _unify_bundles(p.bundle for p in parts)
    return bundle if ok else _CLASH


def _bundled(k: Kind, parts) -> Kind:
    """``k`` over the common bundle of ``parts``; a MISMATCH when their known
    bundles differ (:func:`_common_bundle`)."""
    b = _common_bundle(parts)
    if b is _CLASH:
        return MISMATCH
    return Kind(k.kind, k.degree, k.signature, b, zero=k.zero, any_degree=k.any_degree, sym_signature=k.sym_signature,
                values=k.values, parts=k.parts)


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


def _kind_of_operator_combination(op, arg, registry) -> Optional[Kind]:
    """``(A + B)(x)``, ``(−A)(x)``, ``(g·A)(x)`` of OPERATORS A, B (K-SAG F25-T4:
    the operator side is ℝ-linear and C∞-linear in a function coefficient, so
    the value is ``A(x) + B(x)``, ``−A(x)``, ``g·A(x)`` — typed as that
    expression; a sum of values of different degrees is the mismatch THE sum
    typing says it is). ``None`` when ``op`` is no such combination (a sum or
    product of VALUES acting is typed elsewhere: a function multiplies, a
    vector field differentiates)."""
    from jacopy.algebra.derivation import Act as _Act

    if isinstance(op, Neg) and kind_of(op.arg, registry).kind == "operator":
        return kind_of(_Act(op.arg, arg), registry)
    from jacopy.algebra.commutator import Commutator, unfolded_commutator

    if type(op) is Commutator and kind_of(op, registry).kind == "operator":
        # [A, B](x) IS A(B(x)) − (−1)^{|A||B|} B(A(x)) (THE unfolding the product
        # rule applies; K-SAG F25G4 K3c M-5): typed as that combination; where it
        # is not licensed (a symbolic parity, a caller's operand) not typed here
        unfolded = unfolded_commutator(op, registry)
        return None if unfolded is None else kind_of(_Act(unfolded, arg), registry)
    if isinstance(op, Sum) and op.children and all(
            kind_of(c, registry).kind in ("operator", "zero", "function")
            or (_as_vector(kind_of(c, registry)).kind == "vector" and is_operator_factor(_as_vector(kind_of(c, registry)), c))
            for c in op.children) and any(kind_of(c, registry).kind != "zero" for c in op.children):
        return _merge(kind_of(_Act(c, arg), registry) for c in op.children
                      if kind_of(c, registry).kind != "zero")
    if isinstance(op, Product):
        ks = [kind_of(c, registry) for c in op.children]
        ops = [c for c, k in zip(op.children, ks) if k.kind == "operator"]
        if len(ops) >= 2 and all(k.kind in ("function", "operator") for k in ks):
            # a COMPOSITION D_1∘…∘D_n applied to x is D_1(…D_n(x)) (the product
            # rule unfolds it right to left): typed as that nesting
            applied = arg
            for c in reversed(ops):
                applied = _Act(c, applied)
            return kind_of(applied, registry)
        if len(ops) == 1 and all(k.kind in ("function", "zero", "operator") for k in ks):
            applied = kind_of(_Act(ops[0], arg), registry)
            if any(k.kind == "zero" for k in ks):
                # the zero multiple of an operator that ACTS on x: THE zero of the
                # value's type (0·(X·Y) does not act on a form)
                return _zeroed(applied)
            return applied
    return None


def _function_slot_misfit(inner: Kind) -> Kind:
    """A KNOWN value of ``inner`` that is no function, in a function slot (the
    argument of a vector field): a mismatch — carrying the equation ``k = 0``
    when it is a form / multivector of a non-concrete degree ``k``."""
    if inner.kind in ("form", "multivector") and inner.concrete_degree is None and _fixed_degree(inner):
        return _misfit_kind(inner.degree, 0)
    return MISMATCH


def _kind_of_zero_direction(op, arg, inner: Kind, registry) -> Kind:
    """``ι_0 x``, ``L_0 x``, ``∇_0 x``, ``ι_{P=0} x`` with the numeral 0 as the
    direction: the ZERO where the same operator along a nonzero direction is
    defined on ``x``, and the very same mismatch / unknown where it is not (K-SAG
    F25-4 T5, F25G3 T2a S-1: ``ι_0 X`` of a vector field, ``L_0 u`` of an
    E-section were zero while ``ι_{0·Y} X``, ``L_Y u`` were ill-typed — one
    operator, two judgments). The nonzero direction is a generic one of the
    bundle the operator contracts / differentiates along."""
    from jacopy.algebra.derivation import Act
    from jacopy.central.calculus.bracket_calculus import LieDerivative
    from jacopy.central.objects.bundle import TM
    from jacopy.central.objects.connection import CovariantOp
    from jacopy.central.objects.multivector import p_vectors
    from jacopy.central.objects.multivector_interior import MultivectorInterior
    from jacopy.central.objects.vector_field import vector_fields

    if inner.kind == "unknown":
        return UNKNOWN
    if isinstance(op, CovariantOp):
        bundle = op.bundle
    elif isinstance(op, LieDerivative) and _of_tm_calculus(op):
        bundle = TM
    elif isinstance(op, LieDerivative) and _calculus_bundle(op) is not None:
        bundle = _calculus_bundle(op)
    else:
        bundle = inner.bundle if inner.bundle is not None else TM
    if isinstance(op, MultivectorInterior):
        (direction,) = p_vectors("_0", degree=own_degree(op, mode="raw", attr="multivector_degree"), bundle=bundle)
    else:
        (direction,) = vector_fields("_0", bundle=bundle)
    along = kind_of(Act(op.with_slots(direction), arg), registry)
    return _zeroed(along)  # THE zero of the value's type along a nonzero direction


def _differentiates(inner: Kind, bundle) -> bool:
    """A derivative of ``bundle`` (a connection on it, its Lie derivative) acts on
    ``inner``: a value of ``bundle`` or of its tensor bundles — its node's
    bundle THE typing identity's ``bundle`` — or a value that carries no
    bundle (a function). One judgment for ∇ and ℒ (K-SAG F25-4 T5). A valued
    form (Ω^p(M; F)) is a value of its base AND of its fibre: the derivative
    differentiates both, so the fibre is asked too — ``L_X(a·u)``, ``∇_X(a·u)``
    with ``u`` an E-section are no values, exactly as ``L_X u``, ``∇_X u`` are
    not (K-SAG F25-5, F25G4 K3b S-2: only the base was asked)."""
    if inner.values is not None and not _differentiates(inner.values, bundle):
        return False
    return inner.bundle is None or _same_bundle_id(inner.bundle, bundle)


def _kind_of_act(expr, registry) -> Kind:
    """THE typing of ``D(a)`` (:func:`_act_value`) with THE single zero rule
    (K-SAG F25-5 Z): an application with a zero argument or a zero operator
    is THE zero of its computed type, after every check of the operator and
    its slot (``u(0)`` of an E-section, which acts on nothing, is no value)."""
    value = _act_value(expr, registry)
    if not value.known:
        return value  # an unknown / a mismatch is never zeroed (_zeroed): no operand is asked again
    zeros = [k for k in (kind_of(expr.op, registry), kind_of(expr.arg, registry)) if _is_zero_kind(k)]
    if zeros:
        return _zero_of(value, [k for k in zeros if k.kind != "zero"])
    return value


def _act_value(expr, registry) -> Kind:
    """The type of the value of ``expr = Act(D, a)`` (:func:`_act_value_of`).
    ONE rule for every zero source (K-SAG F26 C, KC M-4): when the node or
    its operator is a caller's subclass of a concrete library class
    (``class MyAct(Act)``, ``MyMVI(P)``, ``MyInterior``), no branch's zero is
    a value claim of the caller's node: the type is inherited, the zero is not
    (:func:`_inherited_type`)."""
    from jacopy.core.trust import library_node

    typed = _act_value_of(expr, registry)
    if library_node(expr) and library_node(expr.op):
        return typed
    return _inherited_type(expr, typed, force=True)


def _act_value_of(expr, registry) -> Kind:  # noqa: C901 - one dispatch
    """``degree(Act(D, a)) = action_shift(D, domain(a)) + degree(a)`` —
    only when ``D``'s homogeneous shift on that domain is known:
    ``X(f)`` a function, ``d: +1``, ``ι_X: −1``, ``ι_P: −p``,
    ``ℒ, ∇: 0``, ``♭/♯`` between vectors and 1-forms, an endomorphism
    on a vector. A vector field's ``Act`` on a form is NOT a Lie
    derivative — unknown.

    A caller's subclass of a concrete library operator class (``class
    MyInterior(Interior)``) inherits the TYPE of its value, never a VALUE
    claim: where the library operator's own value is the zero (``ι_X f``,
    ``ι_P f``, ``d(0)``, ``ι_X(0)``), the caller's is a function / a form of
    that family, not the zero (K-SAG F26 C, K3b M-4: ``MyInterior(X)(f) = 0``
    and ``(MyInterior(X)(f))^(−1)`` are judged alike; THE predicate
    :func:`jacopy.core.trust.library_node`)."""
    from jacopy.algebra.derivation import Derivation
    from jacopy.central.calculus.bracket_calculus import ExteriorDerivative, LieDerivative
    from jacopy.core.trust import library_node
    from jacopy.central.objects.connection import CovariantOp
    from jacopy.central.objects.endomorphism import EndoVF
    from jacopy.central.objects.interior import Interior
    from jacopy.central.objects.multivector_interior import MultivectorInterior
    from jacopy.central.objects.musical import Flat, Sharp

    op, arg = expr.op, expr.arg
    own = library_node(expr) and library_node(op)  # the node's class AND its operator's (KC M-4)

    def _lowered(degree, bundle):
        # a lowering below degree 0 is the library operator's zero; a caller's operator's value
        # is a scalar of that family (a function), not the zero (KC M-4: ι_P a, deg a < p)
        out = _form_or_lower(degree, bundle)
        return FUNCTION if (out is ZERO and not own) else out

    def _op_zero(kind, bundle):
        # the library operator's value on the numeral 0 is that zero; a caller's operator's is
        # a value of the same family and bundle, of an open degree, NOT the zero
        return _free_zero(kind, bundle) if own else Kind(kind, bundle=bundle, any_degree=True)

    if op == Integer(0):
        # the numeral 0 in the operator slot is the zero operator, of whatever degree its
        # argument's space asks: 0(x) is THE zero (the numeral) for a typed x; an ill-typed
        # or untyped argument stays what it is (the one zero rule: typing first; MERGE-F25-6,
        # the sub-goal 0(f) of [d, d] = 0 by agreement on generators)
        ka = kind_of(arg, registry)
        if not ka.known:
            return ka
        # an operator (a composition X·Y) is no argument an operator acts on
        return MISMATCH if ka.kind == "operator" else ZERO
    combined = _kind_of_operator_combination(op, arg, registry)
    if combined is not None:
        return combined
    hooked = _hooked_calculus(op)
    if hooked is not None:
        # an operator of a calculus graded by its own hooks (the tilde /
        # Lichnerowicz calculi): its slots are typed by THOSE hooks, never by
        # the TM table (K-SAG F25-3, lead decision on F25G2 K2 S-4)
        return _kind_of_hooked_act(op, arg, hooked, registry)
    from jacopy.central.objects.tilde_interior import TildeInterior
    from jacopy.core.trust import is_nominal

    if is_nominal(op, TildeInterior):
        return _kind_of_tilde_interior(op, arg, registry)
    inner = kind_of(arg, registry)
    head = _as_vector(kind_of(op, registry))
    if head.kind in ("form", "multivector") and head.concrete_degree is not None and head.concrete_degree >= 1 \
            and not isinstance(op, (Symbol, Derivation)) \
            and not _is_typed_operator(op):
        # a VALUE of known non-operator kind in operator position — a p-form,
        # a p-vector (p ≥ 2) — acts on nothing: a known error (K-SAG F25G
        # positive typing; P lane: a(g) with a 1-form, so the operator-equation
        # gate refuses a = X on functions). A function acts by multiplication
        # (s(x) = s·x); a symbolic degree may be 0 — not decided here. An
        # abstract graded SYMBOL (a registry Graded(k)) and an operator class
        # (a Derivation, ♭, ♯, ι, …) are not values here: they may act. A
        # typed zero 0·a is a value of a's type (the single zero rule, K-SAG
        # F25-5 Z): (0·a)(X) acts on nothing either.
        return MISMATCH
    if head.kind in ("tensor", "valued_form") and not isinstance(op, (Symbol, Derivation)) \
            and not _is_typed_operator(op):
        # a tensor value (an inhomogeneous element of T(M): X + a), a valued form in
        # operator position acts on nothing: a known error (K-SAG F25-4 T5)
        return MISMATCH
    if head.kind == "function" and not isinstance(op, Derivation):
        # a function in operator position acts by multiplication: s(x) = s·x
        # (ScalarActAsMultiplicationDefinition) — the kind of the product
        return kind_of(Product(op, arg), registry)
    # the numeral 0 as the argument is NOT decided here: it is the zero of the
    # space the operator's slot asks for, so every branch below checks the
    # operator first (THE single zero rule, K-SAG F25-5 Z: u(0) of an E-section,
    # which acts on nothing, was a zero)
    if (isinstance(op, (Interior, LieDerivative, CovariantOp)) and kind_of(op.vector, registry).kind == "zero") \
            or (isinstance(op, MultivectorInterior) and kind_of(op.multivector, registry).kind == "zero"):
        return _kind_of_zero_direction(op, arg, inner, registry)  # ι_0, L_0, ∇_0, ι_{P=0}
    if isinstance(op, ExteriorDerivative):
        from jacopy.central.tangent.exterior import CARTAN_TM

        if not _of_tm_calculus(op):
            # another bracket calculus' d acts on THAT calculus' forms: an
            # algebroid's E*-forms are typed when the calculus names its
            # bundle (K-SAG F25G: d_E f is an E 1-form, d_E of an E p-form an
            # E (p+1)-form, of a value of another bundle a mismatch); the tilde
            # / Lichnerowicz calculi name none and are typed by their hooks above
            # (_kind_of_hooked_act); a calculus naming no bundle and grading by no
            # hooks has no typing contract (has_typing_contract): unknown, an
            # opaque value of the free algebra (K-SAG F25)
            B = _calculus_bundle(op)
            if B is None:
                if getattr(op, "_calculus", None) is None:
                    if inner.kind == "zero":
                        return _op_zero("form", None)  # d(0): a form zero of an open degree
                    # a d built without a calculus (ExteriorDerivative(name, skew=…)):
                    # an exterior derivative of the DEFAULT grading — d f a 1-form,
                    # d of a p-form a (p + 1)-form of its bundle (K-SAG F25-T4: it
                    # was opaque, and only the retired D5 exemption let its
                    # evaluations through)
                    if inner.kind == "function":
                        return Kind("form", 1)
                    if inner.kind == "form":
                        return Kind("form", inner.degree + 1 if isinstance(inner.degree, Degree) else None,
                                    bundle=inner.bundle)
                    return MISMATCH if inner.known else UNKNOWN
                return UNKNOWN
            if inner.kind == "zero":
                return _op_zero("form", B)  # d_E(0): an E-form zero of an open degree
            if inner.kind == "function":
                return Kind("form", 1, bundle=B)
            if inner.kind == "form":
                if inner.bundle is not None and not _same_bundle_id(inner.bundle, B):
                    return MISMATCH
                if is_unknown(inner.degree):
                    return Kind("form", bundle=B)  # d_E of an inhomogeneous E-form
                return Kind("form", inner.degree + 1, bundle=B)
            if inner.known:
                return MISMATCH
            return UNKNOWN
        if inner.kind in ("function", "zero"):
            from jacopy.central.objects.bundle import TM

            if inner.kind == "zero":
                return _op_zero("form", TM)  # d(0): a TM form zero of an open degree
            return Kind("form", 1, bundle=TM)  # d of a function: a TM 1-form
        if inner.bundle is not None and not _is_tangent_bundle(inner.bundle):
            return MISMATCH  # the TM d of a form of another bundle (K-SAG F25, T2a-V)
        if inner.kind == "form" and not is_unknown(inner.degree):
            return Kind("form", inner.degree + 1, bundle=inner.bundle)
        if inner.kind == "form":
            return Kind("form", bundle=inner.bundle)  # d of an inhomogeneous form (K-SAG F25-T4)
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
        vk = _as_vector(kind_of(op.vector, registry))  # a 1-vector is a vector (K-SAG F25-T4)
        if vk.kind != "vector":
            return UNKNOWN
        if inner.kind == "zero":
            # ι_X(0): a form zero of X's bundle, of an open degree
            return _op_zero("form", vk.bundle)
        if inner.kind == "function":
            return ZERO if own else FUNCTION
        if inner.kind == "form" and not is_unknown(inner.degree):
            # the vector must be a section of the form's bundle: an
            # E-section (or [u,v]_E) does not contract a TM form
            ok, carried = _carried_bundle(inner.bundle, vk.bundle)  # KS-9: unified (K-SAG F25-5 B)
            if vk.bundle is not None and inner.bundle is not None:
                if not ok:
                    return MISMATCH  # a section of one bundle does not contract a form of another
            elif is_section_valued(op.vector) and inner.bundle is not None and _is_tangent_bundle(inner.bundle):
                return MISMATCH
            return _lowered(inner.degree - 1, carried)
        if inner.kind == "form":
            ok, carried = _carried_bundle(inner.bundle, vk.bundle)  # KS-9: unified (K-SAG F25-5 B)
            if not ok:
                return MISMATCH
            return Kind("form", bundle=carried)  # an inhomogeneous form: ι_X keeps it a form
        if inner.kind == "valued_form":
            # ι_X of an E-valued p-form: an E-valued (p − 1)-form (K-SAG F25-T4); of an
            # inhomogeneous one, an inhomogeneous one (K-SAG F25-4 T5)
            ok, carried = _carried_bundle(inner.bundle, vk.bundle)  # KS-9: unified (K-SAG F25-5 B)
            if not ok:
                return MISMATCH
            return _valued_form(_valued_degree(inner.degree, Degree.const(-1)), carried, inner.values)
        if inner.kind == "tensor":
            # ι_X T = T(X, ·): insertion into the FIRST covariant slot of a
            # (q, r) tensor, r ≥ 1 — a (q, r − 1) tensor (K-SAG F25-T4: ι_v g of a
            # metric is g(v, ·)); a (q, 0) tensor has no covariant slot
            if inner.parts is not None:
                # ι_X of an inhomogeneous tensor, component by component (each needs a
                # covariant slot); the vector is a section of the tensor's bundle, as for a
                # homogeneous one (KS-1/KS-9, K-SAG F25-5 B)
                ok, carried = _carried_bundle(inner.bundle, vk.bundle)
                if not ok:
                    return MISMATCH
                return _parts_kind([(pq, pr - 1 if isinstance(pr, int) else pr - Degree.const(1))
                                    for (pq, pr) in inner.parts], carried)
            q, r = inner.signature if inner.signature is not None else inner.sym_signature or (None, None)
            if r is None:
                return UNKNOWN
            rc = r.as_int() if isinstance(r, Degree) else r
            if rc is not None and rc < 1:
                return MISMATCH
            ok, carried = _carried_bundle(inner.bundle, vk.bundle)  # KS-9: unified (K-SAG F25-5 B)
            if not ok:
                return MISMATCH
            if inner.signature is not None:
                return _tensor_kind((q, r - 1), carried)
            return _tensor_sig_kind(q, r - Degree.const(1), carried)
        if inner.known:
            # ι_X is the interior product: it acts on functions, forms, valued
            # forms and covariant tensor slots — ι_X of a vector, a multivector,
            # a contravariant tensor, an operator is a known error (K-SAG F25-T4)
            return MISMATCH
        return UNKNOWN
    if isinstance(op, MultivectorInterior):
        p = kind_of(op.multivector, registry)
        stored = own_degree(op, mode="raw", attr="multivector_degree")
        if p.kind in ("vector", "multivector") and not is_unknown(p.degree) and p.degree != stored:
            return UNKNOWN  # the registry contradicts the node's stated degree
        if p.kind == "function" and stored == Degree.const(0):
            # ι_f x of a 0-vector f is the multiplication f·x (K-SAG F25G4 T2a M-1:
            # ι_f θ = f·θ, and ι_0 θ = 0 along the zero 0-vector)
            return kind_of(Product(op.multivector, arg), registry)
        p_ok = (
            p.kind in ("vector", "multivector")
            and as_concrete(p.degree) is not None
            and as_concrete(p.degree) >= 1
        )
        if inner.kind == "zero":
            # ι_P(0): a form zero of P's bundle, of an open degree
            if p.kind in ("vector", "multivector"):
                return _op_zero("form", p.bundle)
            return MISMATCH if p.known else UNKNOWN
        if inner.kind == "function":
            # ι_P f = 0 only for a certified p-vector P, p ≥ 1; for a k-vector of
            # a SYMBOLIC k it is a function either way (0, or P·f at k = 0)
            if p_ok:
                return ZERO if own else FUNCTION
            return FUNCTION if p.kind in ("vector", "multivector") and isinstance(p.degree, Degree) else UNKNOWN
        if (
            inner.kind == "form"
            and p.kind in ("vector", "multivector")
            and not (is_unknown(inner.degree) or is_unknown(p.degree))
        ):
            ok, carried = _carried_bundle(inner.bundle, p.bundle)  # KS-9: unified (K-SAG F25-5 B)
            if not ok:
                # a multivector of one bundle does not contract a form of another
                # (K-SAG F25-3, F25G2 T2a K-1: ι_{u∧v}(α∧β), u, v E-sections)
                return MISMATCH
            return _lowered(inner.degree - p.degree, carried)
        if inner.kind == "form" and p.kind in ("vector", "multivector"):
            ok, carried = _carried_bundle(inner.bundle, p.bundle)  # KS-9: unified (K-SAG F25-5 B)
            if not ok:
                return MISMATCH
            return Kind("form", bundle=carried)  # an inhomogeneous form stays a form
        if inner.known and p.known:
            # ι_P acts on functions and forms only (K-SAG F25-T4)
            return MISMATCH
        return UNKNOWN
    if isinstance(op, (LieDerivative, CovariantOp)):
        # type-preserving — along a CERTIFIED vector direction only
        # (ℒ_Λ h, ∇_{X∘Y} h, ℒ_W h with W undeclared: unknown)
        vk = _as_vector(kind_of(op.vector, registry))  # a 1-vector is a vector (K-SAG F25-T4)
        if vk.kind != "vector":
            return UNKNOWN
        if isinstance(op, LieDerivative):
            from jacopy.central.tangent.exterior import CARTAN_TM

            B = _calculus_bundle(op)
            if not _of_tm_calculus(op) and B is not None and vk.bundle is not None \
                    and not _same_bundle_id(vk.bundle, B):
                return MISMATCH  # L^E along a section of another bundle (K-SAG F25G)
            if _of_tm_calculus(op):
                from jacopy.central.objects.bundle import TM

                if not _differentiates(inner, TM):
                    return MISMATCH  # the TM Lie derivative of another bundle's value (T2a-V: L_X u_E)
                # the DIRECTION is a section of the calculus' bundle, as ι_X's
                # vector is (K-SAG F25-R: L_u α with u an E-section was a form)
                if vk.bundle is not None and not _is_tangent_bundle(vk.bundle):
                    return MISMATCH
                if vk.bundle is None and is_section_valued(op.vector):
                    return MISMATCH
            elif vk.bundle is not None and not _differentiates(inner, vk.bundle):
                return MISMATCH  # a section of one bundle does not differentiate a value of another
        if isinstance(op, CovariantOp) and vk.bundle is not None and op.bundle is not None \
                and not _same_bundle_id(vk.bundle, op.bundle):
            # ∇ of a connection on B differentiates along sections of B (TM for
            # an ordinary connection on TM, A for an A-connection): ∇_u f with u
            # an E-section and ∇ on TM is no derivative (K-SAG F25G T2a S2)
            return MISMATCH
        if isinstance(op, CovariantOp) and op.bundle is not None and not _differentiates(inner, op.bundle):
            # ... and it differentiates sections of B and its tensor bundles only: ∇_X q
            # (q ∈ Γ(F)), ∇_X u (u ∈ Γ(E)), ∇_X μ_E of a TM connection are no values
            # (K-SAG F25-4 T5, KS-NEW-5: only the direction was asked)
            return MISMATCH
        # the direction, the value and the bundle the operator acts on are ONE bundle:
        # unified, never each compared with the operator's bundle alone (``L_X3 a2``,
        # ``∇_X3 Y2`` of TM(dim=3) and TM(dim=2) objects are no values), and the value
        # carries the most specific one (K-SAG F25-5 B, F25G4 T1 S-2, KS-9)
        if isinstance(op, CovariantOp):
            acting = op.bundle
        elif _of_tm_calculus(op):
            from jacopy.central.objects.bundle import TM

            acting = TM
        else:
            acting = _calculus_bundle(op)
        ok, carried = _unify_bundles([acting, vk.bundle, inner.bundle])
        if not ok:
            return MISMATCH
        if inner.bundle is not None and carried is not None:
            return _with_fields(inner, bundle=carried)
        return inner
    if isinstance(op, Flat):
        # the musical maps act fibrewise: ♭X lives in the bundle of X, ♯a in
        # that of a (K-SAG F25G K3 K-3: a bundle-less ♯a was a direction of
        # every base). g♭ takes a VECTOR of the metric's bundle: a function, a
        # form, a p-vector (p ≥ 2), a tensor is a known error, a k-vector of a
        # symbolic k fits only when k = 1 (K-SAG F25-T4)
        v = _worst([musical_carrier_fit(op, registry), _fits(inner, "vector")])
        mb = kind_of(op.metric, registry).bundle
        bv, carried = _one_bundle([_as_vector(inner), Kind("vector", bundle=mb)])  # KS-9 (K-SAG F25-5 B)
        if v == _OK:
            v = bv
        return _verdict_kind(v, Kind("form", 1, bundle=carried))
    if isinstance(op, Sharp):
        # π♯ takes a 1-FORM of the bivector's bundle (a k-form of a symbolic k
        # fits only when k = 1; K-SAG F25-T4)
        v = _worst([musical_carrier_fit(op, registry), _fits(inner, "form", 1)])
        pb = kind_of(op.bivector, registry).bundle
        bv, carried = _one_bundle([inner, Kind("form", 1, bundle=pb)])  # KS-9 (K-SAG F25-5 B)
        if v == _OK:
            v = bv
        return _verdict_kind(v, Kind("vector", bundle=carried))
    if isinstance(op, EndoVF):
        # m(X) IS a vector field (the image is held in the node): on a
        # function it gives a function; m(X) applied to a vector Y is a
        # composition, not typed
        return FUNCTION if inner.kind in ("function", "zero") else UNKNOWN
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
            and inner.kind not in ("function", "zero"):
        # a vector field acts on FUNCTIONS: X(u) with u a section, X(α) with α
        # a form are no values (K-SAG F25G K2 K-3, K3 K-2); X(h) with h of a
        # SYMBOLIC degree k is well typed only when k = 0 — not as written
        # (K-SAG F25-T4: no degree is read from an evaluation's arity)
        return _function_slot_misfit(inner)
    if isinstance(op, Product) and ok_kind.kind == "operator" and _composes_function_operators(op, registry):
        # a composition of vector fields and function multiplications (X·Y,
        # X·f) maps functions to functions — and acts on nothing else
        if inner.kind in ("function", "zero"):
            return FUNCTION  # the numeral is the zero FUNCTION here
        if inner.known:
            return _function_slot_misfit(inner)
    if is_operator_factor(ok_kind, op) and ok_kind.kind == "vector" and inner.kind == "zero":
        return FUNCTION  # X(0): the numeral is the zero function, X's slot
    if not isinstance(op, Derivation) and inner.kind in ("function", "zero"):
        # a vector-valued operator node ([X,Y] = XY − YX of two vector
        # fields, Λ♯(dh), …) acting on a function is a function — only
        # when the vector is (or may be) TANGENT
        ok = _as_vector(kind_of(op, registry))
        if ok.kind == "vector" and (
            ok.bundle is None or _is_tangent_bundle(ok.bundle)
        ):
            return FUNCTION
    if isinstance(op, Derivation):
        lift = own_degree(op, mode="type", attr="wedge_degree", statement="has this exterior degree")
        if isinstance(lift, Degree) and lift == Degree.const(1):
            # a vector field acting on a function (the numeral: the zero function)
            return FUNCTION if inner.kind in ("function", "zero") else UNKNOWN
        if (
            not isinstance(lift, Degree)
            and own_degree(op, mode="type") == Degree.const(0)
            and inner.kind == "function"
        ):
            # a degree-0 derivation of C∞(M) maps functions to
            # functions (X(f), ∇_X f, [X,Y](f), L_X f)
            return FUNCTION
        if inner.kind == "zero":
            return ZERO  # D(0) of an operator of the caller's: the zero of its codomain
    if inner.kind == "zero" and ok_kind.kind == "operator":
        return ZERO  # an operator acting: the zero of its codomain, not decided further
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


class _Misfit(str):
    """A ``"mismatch"`` verdict that carries the symbolic degree equation
    ``(degree, wanted)`` under which the slot would fit (K-SAG F25-T4)."""

    equation = None

    def __new__(cls, equation):
        self = super().__new__(cls, _BAD)
        self.equation = equation
        return self


def _symbolic_misfit(degree, wanted: int) -> "_Misfit":
    """THE judgment of a slot that takes degree ``wanted`` and holds a value
    whose degree is NOT concrete (a symbolic :class:`Degree`, or the unknown
    degree of an inhomogeneous sum): the fit would depend on the equation
    ``degree = wanted`` — the expression is not well typed as written (lead
    decision 2026-10-29: no degree is read from an evaluation's arity, nor
    assumed for a slot). A mismatch carrying that equation, so the prove gate
    names it."""
    return _Misfit((degree, wanted))


def _misfit_kind(degree, wanted: int) -> Kind:
    return Kind("mismatch", equation=(degree, wanted))


def _worst(verdicts) -> str:
    verdicts = list(verdicts)
    for v in verdicts:
        if v == _BAD:
            return v  # the first mismatch, with its equation when it has one
    if _UNK in verdicts:
        return _UNK
    return _OK


def _verdict_kind(verdict: str, value: Kind) -> Kind:
    if verdict == _BAD:
        eq = getattr(verdict, "equation", None)
        return MISMATCH if eq is None else Kind("mismatch", equation=eq)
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
    if want in ("vector", "section", "tangent") and k.kind == "multivector" and k.concrete_degree is None \
            and not (k.zero and k.any_degree):
        return _symbolic_misfit(kind_degree(k), 1)  # a k-vector is a vector only when k = 1
    if want in ("section", "tangent"):
        if k.kind != "vector":
            return _BAD
        if k.bundle is None:
            # positive typing, ONE answer with the named-bundle slot above (K-SAG
            # F25-5, F25G4 K3e S-1): a value whose node carries no bundle is not
            # shown to be a vector field of M, nor a section of another bundle
            return _UNK
        tangent = _is_tangent_bundle(k.bundle)
        return _OK if tangent == (want == "tangent") else _BAD
    if want == "function":
        if k.kind in ("form", "multivector") and k.concrete_degree is None and not (k.zero and k.any_degree):
            return _symbolic_misfit(kind_degree(k), 0)  # a k-form is a function only when k = 0
        return _OK if k.kind == "function" else _BAD
    if k.kind != want:
        return _BAD
    if degree is not None and not (k.zero and k.any_degree):
        c = k.concrete_degree
        if c is None:
            return _symbolic_misfit(kind_degree(k), degree)
        return _OK if c == degree else _BAD
    return _OK


def musical_carrier_fit(op, registry=None) -> str:
    """THE carrier judgment of a musical map (K-SAG F25-4 T5, F25G3 K4X-G S-2;
    one source for the typing and the rules): ``♭`` lowers with a (0, 2) object
    — a metric / (0, 2)-tensor or a 2-form —, ``♯`` raises with a (2, 0)
    object — a bivector or a (2, 0)-tensor (a 2-form is no bivector). ``"ok"``,
    ``"unknown"`` or ``"mismatch"`` (a function, a 1-form, a 1-vector carrier:
    ``f♭``, ``a♭``, ``f♯``, ``P1♯`` are no musical maps)."""
    from jacopy.central.objects.musical import Flat

    lowering = isinstance(op, Flat)
    c = kind_of(op.metric if lowering else op.bivector, registry)
    if c.kind == "tensor":
        return _OK if c.signature == ((0, 2) if lowering else (2, 0)) else _BAD
    return _fits(c, "form" if lowering else "multivector", 2)


def typed_status(k: Kind) -> str:
    """THE shown-type reading of a typing (the ``Typed`` judge's): ``"ill_typed"``
    for a known type error, ``"untyped"`` for a type not shown (unknown,
    opaque), else ``"shown"`` (K-SAG F26-T T0 step 4)."""
    if k.kind == "mismatch":
        return "ill_typed"
    return "shown" if k.known else "untyped"


def _identically_zero(g: Degree) -> bool:
    """Is the degree difference ``g`` identically 0 (no equation at all)?"""
    return g.as_int() == 0


def typed_answer(expr, k: Kind, *, slot=None, degree=None, registry=None) -> Tuple[str, Optional[str]]:
    """THE answer of the ``Typed`` question (:func:`jacopy.proof.judgment._judge_typed`)
    on ``expr`` typed ``k``: ``(answer, condition)`` with ``answer`` one of
    ``"typed"``, ``"ill_typed"``, ``"untyped"``, ``"degree_equation"``.

    ONE answer per question, however it is spelled (K-SAG F26-T T0 gate r2,
    ruling 6): the slot is asked for its kind (:func:`_fits`) and every
    DEGREE the question puts — the slot's own (a vector slot takes a
    1-vector, a function slot a 0-form) and ``degree`` — is one equation
    ``have − want = 0`` decided the same way: identically 0 — typed; a
    nonzero constant or an odd difference — ill typed; else solved with the
    registry's degree equations (:func:`inconsistent_degree_equations`): no
    common integer solution — ill typed, otherwise the equations are the
    answer's condition (never a known type error: ``Typed(an, slot="form",
    degree=1)`` and ``Typed(an, degree=1)`` both answer ``n − 1 = 0``). The
    degree of an operator is its OPERATOR degree (THE degree judge's
    :func:`degree_reading`: ``Typed(d, degree=1)`` is typed)."""
    from jacopy.core.symbolic_degree import as_degree  # noqa: WPS433

    shown = typed_status(k)
    if shown != "shown":
        return shown, None
    gaps = []
    if slot is not None:
        fit = _fits(k, slot, None)
        equation = getattr(fit, "equation", None)
        if equation is not None:
            have, wanted = equation
            if not isinstance(have, Degree):
                return "untyped", None
            gaps.append(have - as_degree(wanted))
        elif fit == _UNK:
            return "untyped", None
        elif fit != _OK:
            return "ill_typed", None
    if degree is not None and not (k.zero and k.any_degree):
        if k.kind == "operator":
            have = degree_reading(expr, registry, typed=k).operator_degree
        else:
            have = k.degree if isinstance(k.degree, Degree) else None
        if have is None:
            return "untyped", None
        gaps.append(have - as_degree(degree))
    gaps = [g for g in gaps if not _identically_zero(g)]
    if not gaps:
        return "typed", None
    if any(g.as_int() is not None or g.parity() == 1 for g in gaps):
        return "ill_typed", None
    status, _ = _equation_status(registry, tuple(gaps)) if registry is not None else _integer_status(gaps)
    if status == "infeasible":
        return "ill_typed", None
    return "degree_equation", " and ".join(f"{g} = 0" for g in gaps)


def slot_fit(k: Kind, want: str, degree=None) -> str:
    """THE slot judgment (:func:`_fits`) for consumers outside this module:
    ``"ok"``, ``"unknown"`` or ``"mismatch"`` — a form of a symbolic or
    undetermined (inhomogeneous) degree in a slot of a concrete degree is a
    mismatch, never "not decidable" (K-SAG F25-T4: one judgment)."""
    return str(_fits(k, want, degree))


def _bundles_of(kinds):
    return [k.bundle for k in kinds if k.kind not in ("zero",)]


def _one_bundle(kinds) -> Tuple[str, object]:
    """``(verdict, bundle)``: the operands' KNOWN bundles agree (a known
    pair that differs is a mismatch). A value whose node does not carry a
    bundle (an abstract ``Graded`` symbol, ``d`` of a calculus that does
    not name its bundle, a section value of a structure that records only
    its name) is not judged on the bundle — the J-004 boundary: such nodes
    hold no bundle identity to compare (K-SAG F25 decision D4).

    The bundles are UNIFIED (:func:`jacopy.central.objects.operand.unify_bundles`),
    never compared with the first one only: the typing identity is a
    compatibility, not an equivalence (TM ≈ TM(dim=3) and TM ≈ TM(dim=2), but
    not TM(dim=3) ≈ TM(dim=2)), and the bundle returned is the MOST SPECIFIC one, which
    a value typed from these operands carries (K-SAG F25-5 B, F25G4 T1 S-1, KS-9)."""
    ok, bundle = _unify_bundles(_bundles_of(kinds))
    return (_OK, bundle) if ok else (_BAD, None)


def _carried_bundle(value_bundle, *others) -> Tuple[bool, object]:
    """``(ok, bundle)`` for a value typed from an operand of ``value_bundle`` and
    operands of ``others``: THE unification (:func:`_unify_bundles`) of all of
    them, the value carrying the most specific bundle — or no bundle when its own
    operand states none (a bundle-free form is not given one by its partner;
    K-SAG F25-5 B, KS-9)."""
    ok, b = _unify_bundles((value_bundle,) + others)
    return ok, (b if ok and value_bundle is not None else None)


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
    for f, x in ((ka, kx), (kx, ka)):
        if f.kind == "valued_form":
            v = _fits(x, "vector")
            bv, carried = _one_bundle([Kind("form", bundle=f.bundle), x])  # KS-9 (K-SAG F25-5 B)
            if v == _OK:
                v = bv
            if f.concrete_degree is not None and f.concrete_degree < 1:
                v = _BAD
            return _verdict_kind(v, _valued_form(_valued_degree(f.degree, Degree.const(-1)),
                                                 carried if f.bundle is not None else None, f.values))
    # a form (multivector) of a SYMBOLIC degree k paired with a vector (a
    # 1-form): the partial evaluation, a (k − 1)-form ((k − 1)-vector) by
    # Degree arithmetic (K-SAG F25-T4) — never a degree read from the arity
    for f, x in ((ka, kx), (kx, ka)):
        if f.kind in ("form", "multivector") and isinstance(f.degree, Degree) and f.concrete_degree is None \
                and not (f.zero and f.any_degree):
            vx = _fits(x, "vector") if f.kind == "form" else _fits(x, "form", 1)
            if vx == _OK:
                bv, carried = _carried_bundle(f.bundle, *_bundles_of([x]))  # KS-9 (K-SAG F25-5 B)
                return _verdict_kind(_OK if bv else _BAD,
                                     Kind(f.kind, f.degree - Degree.const(1), bundle=carried))
            if vx == _UNK:
                return UNKNOWN
    # the node stores the pair symmetrically (core.pairing): the 1-form may
    # stand in either slot
    v = _worst([_fits(ka, "form", 1), _fits(kx, "vector")])
    if v != _OK:
        swapped = _worst([_fits(kx, "form", 1), _fits(ka, "vector")])
        if swapped == _OK or (swapped == _UNK and v == _BAD):
            v = swapped
    if v == _OK:
        if any(_as_vector(x).kind == "vector" and x.bundle is None and not x.zero and f.bundle is not None
               for f, x in ((ka, kx), (kx, ka))):
            # a section whose bundle is NOT KNOWN (a bare-name ``D f``) is not shown to be a
            # vector of the form's bundle: unknown, never paired by skipping its bundle (the
            # rule of the sum typing, lane B's _merge; MERGE-F25-6 of lanes B and T)
            return UNKNOWN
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
    value = _multi_eval_value(head, args)
    # THE single zero rule (K-SAG F25-5 Z): an evaluation with a zero head or a
    # zero argument is THE zero of its computed type — after every slot check
    zeros = [x for x in [head] + args if x.zero]
    if zeros or any(x.kind == "zero" for x in args):
        return _zero_of(value, zeros)
    return value


def _zero_head_value(head: Kind, args) -> Kind:
    """``0(a_1, …, a_k)``: the numeral (or a form / multivector zero of an open
    degree) as the head — a zero where the head's family takes the arguments
    (each a vector or a 1-form, of one bundle; an operator, a 2-form, a
    function is no argument of any evaluation). The value's degree is not
    fixed by the expression: the numeral zero."""
    verdicts = []
    for a in args:
        if a.kind == "zero":
            verdicts.append(_OK)
        elif head.kind == "form":
            verdicts.append(_fits(a, "vector"))
        elif head.kind == "multivector":
            verdicts.append(_fits(a, "form", 1))
        elif _as_vector(a).kind == "vector":
            verdicts.append(_fits(a, "vector"))
        else:
            verdicts.append(_fits(a, "form", 1))
    v = _worst(verdicts + [_OK if args else _BAD])
    if v == _OK:
        v = _one_bundle([head] + list(args))[0]
    return _verdict_kind(v, ZERO)


def _multi_eval_value(head: Kind, args) -> Kind:
    """The type of ``h(a_1, …, a_k)`` (:func:`_kind_of_multi_eval`), zeros
    read as the typed values they are."""
    k = len(args)
    # the value carries the MOST SPECIFIC bundle of the head and its arguments (THE
    # unification, KS-9; K-SAG F25-5 B): t(X3) of a dimensionless t lives on TM(dim=3)
    _, carried = _carried_bundle(head.bundle, *_bundles_of(args))
    if head.kind == "zero" or (head.zero and head.any_degree):
        if any(a.kind == "mismatch" for a in args):
            return MISMATCH
        return _zero_head_value(head, args)
    if head.kind == "mismatch" or any(a.kind == "mismatch" for a in args):
        return MISMATCH
    if head.kind == "unknown":
        return UNKNOWN
    if head.kind == "tensor" and head.signature is None and head.sym_signature is not None:
        # a tensor of a SYMBOLIC signature (h ⊗ a): vectors fill lower slots,
        # 1-forms upper ones; the value's signature by Degree arithmetic
        # (K-SAG F25-T4) — never a degree read from the arity
        q, r = head.sym_signature
        verdicts, nv, nc = [], 0, 0
        n0 = sum(1 for a in args if a.kind == "zero")
        for a in args:
            if a.kind == "zero":
                continue  # a numeral fills some slot (counted below)
            if _as_vector(a).kind == "vector":
                nv += 1
                verdicts.append(_OK)
            else:
                fv = _fits(a, "form", 1)
                nc += fv == _OK
                verdicts.append(fv)
        for have, used in ((q, nc), (r, nv)):
            if have.as_int() is not None and used > have.as_int():
                verdicts.append(_BAD)
        v = _worst(verdicts)
        if v == _OK:
            v = _one_bundle([head] + args)[0]
        if n0:
            # a numeral in a slot of a symbolic signature: its slot is not
            # determined, nor the value's signature — the numeral zero
            return _verdict_kind(v, ZERO)
        return _verdict_kind(v, _tensor_sig_kind(q - Degree.const(nc), r - Degree.const(nv), carried))
    if head.kind == "tensor" and head.parts is not None:
        # an inhomogeneous tensor (T + S of different signatures) on vectors / 1-forms:
        # the sum of the components' values, an inhomogeneous tensor (K-SAG F25-T4)
        v = _worst([_OK if a.kind == "zero" or _as_vector(a).kind == "vector" else _fits(a, "form", 1)
                    for a in args])
        if v == _OK:
            v = _one_bundle([head] + args)[0]
        if v != _OK:
            return _verdict_kind(v, UNKNOWN)
        if any(a.kind == "zero" for a in args):
            # a numeral in a slot of an inhomogeneous tensor: the component slot
            # it fills is not determined — the numeral zero (after the checks)
            return ZERO
        # component by component (K-SAG F25-4 T5, F25G3 K4 K-1: the value carried no
        # signature and no parts): each (q, r) on n_v vectors and n_c 1-forms is a
        # (q − n_c, r − n_v) value; a component without the slots is a mismatch
        nv = sum(1 for a in args if _as_vector(a).kind == "vector")
        nc = len(args) - nv
        return _parts_kind([(q - nc if isinstance(q, int) else q - Degree.const(nc),
                             r - nv if isinstance(r, int) else r - Degree.const(nv)) for q, r in head.parts],
                           carried)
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
            # a MIXED (q, r) tensor: each argument a vector (it fills a lower
            # slot) or a 1-form (an upper one), and the KINDS fix the value: on
            # n_v vectors and n_c 1-forms a (q − n_c, r − n_v) tensor (K-SAG
            # F25-T4: T(Y) of a (1, 1) tensor is a vector). The slot ORDER is the
            # one convention of the evaluation node (core.multi_eval, Tensor.__call__):
            # the covector slots first, then the vector slots — a 1-form after a
            # vector stands in a vector slot, a known error (K-SAG F25-5, F25G4
            # K3c S-1: M(X, a) of a (1, 1) tensor was typed a function). With the
            # order judged, a numeral's slot is its POSITION: it is the zero of that
            # slot's space, and the value is typed before it is zeroed (the one zero
            # rule, lane Z; merge MERGE-F25-6 of lanes T and Z)
            verdicts, nv, nc = [], 0, 0
            for a in args:
                av = _as_vector(a)
                if a.kind == "zero":
                    # the numeral 0 is the zero of the slot it stands in: a
                    # covector slot while those last, a vector slot after
                    if nv == 0 and nc < q:
                        nc += 1
                    else:
                        nv += 1
                    verdicts.append(_OK)
                elif av.kind == "vector":
                    nv += 1
                    verdicts.append(_OK)
                else:
                    fv = _fits(a, "form", 1)
                    if fv == _OK and nv:
                        fv = _BAD  # a 1-form in a vector slot
                    nc += fv == _OK
                    verdicts.append(fv)
            if nv > r or nc > q:
                verdicts.append(_BAD)
            v = _worst(verdicts)
            if v == _OK:
                v = _one_bundle([head] + args)[0]
            return _verdict_kind(v, _tensor_kind((q - nc, r - nv), carried))
        v = _worst(_fits(a, want, deg) for a in args)
        if v == _OK:
            v = _one_bundle([head] + args)[0] if head.bundle is not None else _worst(
                [_one_bundle(args)[0]])
        # THE normalization of a partial evaluation's signature (_tensor_kind:
        # (0, 1) a 1-form, (1, 0) a vector), shared with PartialEval (K-SAG F25-T4)
        value = _tensor_kind((0, rest) if q == 0 else (rest, 0), carried)
        return _verdict_kind(v, value)
    if head.kind == "valued_form":
        as_tensor = _valued_as_tensor(head)
        if as_tensor is not None and args and _as_vector(args[0]).kind != "vector" and args[0].kind != "zero":
            # a TM-valued p-form evaluated with a covector in its first slot is the
            # (1, p) tensor it is, in THE slot convention (covector slots first):
            # (a·X)(β, Y) = β(X)·a(Y), as (a ⊗ X)(β, Y) (MERGE-F25-6, lead decision (A))
            return _multi_eval_value(as_tensor, args)
        # an E-valued p-form on n ≤ p vectors: an E-valued (p − n)-form, its
        # value (a section of E) at n = p (K-SAG F25-T4)
        v = _worst([_fits(a, "vector") for a in args])
        if v == _OK:
            v = _one_bundle([Kind("form", bundle=head.bundle)] + args)[0]
        p = head.concrete_degree
        if p is not None and k > p:
            v = _BAD
        return _verdict_kind(v, _valued_form(_valued_degree(head.degree, Degree.const(-k)), carried, head.values))
    if head.kind not in ("form", "multivector"):
        return MISMATCH  # a function / vector / operator is not evaluated on slots
    p = head.concrete_degree
    if p is None:
        # a SYMBOLIC degree k (K-SAG F25-T4): on n arguments of its slot kind
        # the value is a (k − n)-form / (k − n)-vector by Degree arithmetic —
        # whether the evaluation is full is never read from the arity
        want, deg = ("vector", None) if head.kind == "form" else ("form", 1)
        v = _worst([_fits(a, want, deg) for a in args] + [_OK if k >= 1 else _BAD])
        if v == _OK:
            v = _one_bundle([head] + args)[0]
        if not isinstance(head.degree, Degree) and head.parts and v == _OK:
            # an INHOMOGENEOUS head of known components (b + w): evaluated component
            # by component (decision A) — THE typing of each term's own evaluation,
            # unified; a component of fewer slots than arguments (b(X, Y) of a
            # 1-form) is a mismatch, and so is the whole (K-SAG F25-5, F25G4 T2a K-1:
            # it was typed a form and HeadSum produced the ill-typed term)
            return _merge(_component_evaluation(head.kind, q if head.kind == "multivector" else r, k, head.bundle)
                          for q, r in head.parts)
        if not isinstance(head.degree, Degree):
            return _verdict_kind(v, Kind(head.kind, bundle=carried))  # an inhomogeneous head
        return _verdict_kind(v, Kind(head.kind, head.degree - Degree.const(k), bundle=carried))
    if not 1 <= k <= p:
        return MISMATCH
    want, deg = ("vector", None) if head.kind == "form" else ("form", 1)
    v = _worst(_fits(a, want, deg) for a in args)
    if v == _OK:
        v = _one_bundle([head] + args)[0]
    if k == p:
        return _verdict_kind(v, FUNCTION)
    return _verdict_kind(v, Kind(head.kind, p - k, bundle=carried))


def _component_evaluation(kind: str, degree, k: int, bundle) -> Kind:
    """The evaluation on ``k`` arguments of the degree-``degree`` component of an
    inhomogeneous form / multivector (``kind``): a function at ``degree = k``, a
    ``(degree − k)``-form / -vector above, a MISMATCH below (the component has
    no ``k`` slots); a symbolic degree by Degree arithmetic."""
    d = degree.as_int() if isinstance(degree, Degree) else degree
    if d is None:
        return Kind(kind, degree - Degree.const(k), bundle=bundle)
    if d < k:
        return MISMATCH
    return FUNCTION if d == k else Kind(kind, d - k, bundle=bundle)


def _kind_of_lie_bracket_vf(expr, registry) -> Kind:
    """``[X, Y]_VF``: a vector field on M for two vector fields on M — of ONE
    tangent bundle: the two bundles are unified, never each compared with TM
    alone (``[X3, Y2]`` of TM(dim=3) and TM(dim=2) fields is no bracket), and the
    bracket lives on the most specific one (K-SAG F25-5 B, F25G4 T1 S-2, KS-9)."""
    kx, ky = _as_vector(kind_of(expr.X, registry)), _as_vector(kind_of(expr.Y, registry))
    v = _worst([_fits(kx, "tangent"), _fits(ky, "tangent")])
    bv, tm = _one_bundle([kx, ky])
    return _verdict_kind(_worst([v, bv]), Kind("vector", bundle=tm))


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
    ``ι_X``, ``L_X``, ``∇_X`` along a vector, ``ι̃_ω`` along a 1-form, ``ι_P``
    by a multivector of the node's degree. ``None`` for any other node."""
    from jacopy.central.calculus.bracket_calculus import LieDerivative
    from jacopy.central.objects.connection import CovariantOp
    from jacopy.central.objects.interior import Interior
    from jacopy.central.objects.endomorphism import EndoVF
    from jacopy.central.objects.multivector_interior import MultivectorInterior
    from jacopy.core.trust import is_nominal

    if is_nominal(expr, EndoVF):
        # m(X): the image of a vector under a bundle endomorphism — a vector of
        # X's bundle (K-SAG F25G positive typing: typed from its operand, so a
        # direction m(U) is a section of U's bundle)
        k = _as_vector(kind_of(expr.arg, registry))
        return _verdict_kind(_fits(k, "vector"), Kind("vector", bundle=k.bundle if k.kind == "vector" else None))
    if is_nominal(expr, LieDerivative):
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
    if is_nominal(expr, LieDerivative):
        # the Cartan-TM L differentiates along a vector field of M (K-SAG F25G
        # K3 K-1: L_u with u an E-section is no operator of this calculus)
        return _verdict_kind(_fits(kind_of(expr.vector, registry), "tangent"), Kind("operator"))
    if is_nominal(expr, CovariantOp):
        k = kind_of(expr.vector, registry)
        v = _fits(k, "vector")
        if v == _OK and k.kind == "vector" and k.bundle is not None and expr.bundle is not None:
            v = _OK if _unify_bundles([k.bundle, expr.bundle])[0] else _BAD
        return _verdict_kind(v, Kind("operator"))
    if is_nominal(expr, Interior):
        return _verdict_kind(_fits(kind_of(expr.vector, registry), "vector"), Kind("operator"))
    from jacopy.central.objects.tilde_interior import TildeInterior

    if is_nominal(expr, TildeInterior):
        # ι̃_ω along a 1-form: the same judgment as its application (K-SAG F25-4 T5: a bare
        # ι̃_X, ι̃_P, ι̃_f, ι̃_{μ_E} was an operator whatever its argument)
        return _verdict_kind(_tilde_form_fit(expr.form, registry), Kind("operator"))
    if is_nominal(expr, MultivectorInterior):
        k = kind_of(expr.multivector, registry)
        stored = own_degree(expr, mode="raw", attr="multivector_degree")
        if k.kind == "zero":
            return Kind("operator")
        if k.kind == "vector":
            v = _OK if stored == Degree.const(1) else _BAD
        elif k.kind == "function":
            # a 0-vector IS a function (K-SAG F25G4 T2a M-1): ι_f along a 0-vector
            # f is the multiplication by f
            v = _OK if stored == Degree.const(0) else _BAD
        elif k.kind == "multivector":
            v = _OK if kind_degree(k) == stored else (_UNK if is_unknown(kind_degree(k)) else _BAD)
        else:
            v = _fits(k, "multivector")
        return _verdict_kind(v, Kind("operator"))
    return None


def typed_from_operands(value: Kind, slots, registry=None, *, one_bundle=False, bundle=None) -> Kind:
    """THE helper of the ``value_kind`` protocol: ``value`` when every
    operand fits its slot, else ``MISMATCH`` (an operand known not to
    fit) or ``UNKNOWN`` (an operand not shown to fit). ``slots``: pairs
    ``(operand, want)`` or triples ``(operand, want, degree)``; ``want``
    one of ``"function"``, ``"vector"``, ``"form"``, ``"multivector"``,
    ``"section"`` (a vector of a non-tangent bundle), ``"tangent"`` (a
    vector of TM), or a library verdict function ``(x, registry)``.
    ``one_bundle``: the operands moreover live in one
    bundle. ``bundle``: the operands moreover live in THAT bundle — the
    bundle of the node's own structure (a metric's, a connection's: ``g_TM(u,
    v)`` of E-sections is no value; K-SAG F25-4 T5, F25G3 K4X-F S-1); an
    operand whose node carries no bundle is not judged on it."""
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
    if v == _OK and bundle is not None and any(
            k.bundle is not None and not _same_bundle_id(k.bundle, bundle) for k in kinds):
        v = _BAD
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


def _solve_linear(poly: Degree):
    """``(variable, value)`` when ``poly = 0`` is linear in ONE variable with
    an integer root, else ``None``."""
    names = sorted(poly.variables())
    if len(names) != 1:
        return None
    var = names[0]
    const = _evaluate_degree(poly, var, 0)
    slope = _evaluate_degree(poly, var, 1)
    if const is None or slope is None:
        return None
    coeff = slope - const
    if poly != Degree.const(const) + Degree.const(coeff) * Degree.var(var) or coeff == 0 or (-const) % coeff:
        return None
    return var, -const // coeff


def _evaluate_degree(poly: Degree, var: str, value: int) -> Optional[int]:
    """``poly`` at ``var = value`` when that makes it concrete, else ``None``."""
    total = Degree.const(0)
    for mono, c in poly.terms:
        term = Degree.const(c)
        for name, power in mono:
            factor = Degree.const(value ** power) if name == var else Degree({((name, power),): 1})
            term = term * factor
        total = total + term
    return total.as_int()


def degree_equation_reason(expr, registry=None) -> Optional[str]:
    """Why ``expr`` is ill-typed when the cause is a SYMBOLIC degree (its
    :func:`kind_of` carries the equation, K-SAG F25-T4), else ``None``: the
    degree is symbolic and the expression is well typed only at one value —
    naming the declared leaf whose degree would make it so ("declare h with
    degree 1 to prove it"). The lead decision of 2026-10-29: no degree is ever
    read from an evaluation's arity."""
    k = kind_of(expr, registry)
    if k.kind != "mismatch" or k.equation is None:
        return None
    degree, wanted = k.equation
    where = expr._repr_inner()
    if not isinstance(degree, Degree):
        return (f"{where} is not well typed as written: an operand of undetermined (inhomogeneous) degree "
                f"stands where degree {wanted} is needed")
    text = (f"{where} is not well typed as written: the degree {degree!r} is symbolic and the slot needs "
            f"degree {wanted}, so the expression is well typed only when {degree!r} = {wanted}")
    solved = _solve_linear(degree - Degree.const(wanted))
    if solved is None:
        return text
    var, value = solved
    if value < 0:
        return text + " (never, for a degree ≥ 0)"
    from jacopy.core.fields import edges

    stack, seen, names = [expr], set(), []
    while stack:
        n = stack.pop()
        if not isinstance(n, Expr) or id(n) in seen:
            continue
        seen.add(id(n))
        sub = [x for x in edges(n) if isinstance(x, Expr)]
        if sub:
            stack.extend(sub)
            continue
        nk = kind_of(n, registry)
        if isinstance(nk.degree, Degree) and var in nk.degree.variables():
            at = _evaluate_degree(nk.degree, var, value)
            if at is not None and at >= 0:
                names.append(f"{n._repr_inner()} with degree {at}")
    if names:
        return text + f" (declare {', '.join(sorted(set(names)))} to prove it)"
    return text + f" ({var} = {value})"


def is_ill_typed(expr, registry=None) -> bool:
    """Is ``expr`` KNOWN to be ill-typed: its :func:`kind_of` is ``mismatch``
    — the node itself or ANY node below it (:func:`kind_of` carries a known
    type error up through every edge, so ``g·π♯(w)``, ``π♯(w)∧a``,
    ``−π♯(w)`` are as ill-typed as ``π♯(w)``)? THE one mismatch predicate
    (F25G T1 K-1 / R-3: the prove gate's ``check_goal`` and the normalizers
    give one answer). Unknown is not ill-typed."""
    return kind_of(expr, registry).kind == "mismatch"


def unshown_sum_type(sides, registry=None) -> Optional[str]:
    """The reason a goal's sum has NOT shown its type, or ``None``: a library
    ``Sum`` of UNKNOWN kind whose every term is of a KNOWN kind — the terms are
    typed, but not shown to be of one type (a section whose bundle is not shown
    beside a section of a known bundle: ``D f + X`` of a bare-name ``D f``). Such
    a sum cannot close (it is not ill-typed either: the bundles may agree). A sum
    with an unknown term (a free-algebra sum) is judged at that term, not here
    (K-SAG F25-5 B, KS-9 / KS-1)."""
    from jacopy.core.expr import Sum
    from jacopy.core.fields import iter_edge_nodes

    with kind_cache(registry):
        for side, e in zip(("left", "right"), sides):
            for n in iter_edge_nodes(e):
                if type(n) is not Sum or kind_of(n, registry).kind != "unknown":
                    continue
                if all(kind_of(c, registry).known for c in n.children):
                    return (f"the {side}-hand side cannot be typed at {n._repr_inner()}: its terms are typed but "
                            "not shown to be of one type (a section whose bundle is not shown beside a section "
                            "of a known bundle)")
    return None


def has_typing_contract(expr, registry=None) -> bool:
    """Does ``expr``'s (library) class type its value from its operands
    (the composite typing above, or the ``value_kind`` protocol)? Such a
    node of UNKNOWN kind is untyped: an operand of it could not be typed
    for its slot (K-SAG F25). An APPLICATION ``D(x)`` has a contract when
    its operator's action is declared: a calculus operator (``d``, ``ι``,
    ``L``, ``ι_P``, ``∇``, ``♯``, ``♭``, an endomorphism, ``ι̃``) or a
    vector (field); an opaque operator (a symbol, an abstract
    ``Derivation``, a composition) has none — free algebra.

    ONE rule for a caller's class (K-SAG F26 C, K3b K-5): a caller's subclass
    of a library class that states no type of its own has exactly its library
    class's contract (``MyPairing`` as ``Pairing``, ``MyFlat`` as ``Flat``,
    ``MyInterior`` as ``Interior``: one judgment with ``kind_of``, which types
    it as the library class); one that states its own type has none here."""
    from jacopy.core.trust import class_grant, is_library_class, is_nominal

    t = type(expr)
    if not is_library_class(t) and user_declared_kind(expr) is not None:
        return False
    from jacopy.algebra.derivation import Act

    if is_nominal(expr, Act):
        op = expr.op
        if _is_typed_operator(op):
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

        if is_nominal(op, TildeInterior):
            return True  # ι̃_ω V types its 1-form and its multivector (K-SAG F25-3)
        return kind_of(op, registry).kind == "vector"  # a raise is a typing bug, never "no contract"
    if any(is_nominal(expr, c) for c in _contract_classes()):
        return True
    return callable(class_grant(expr, "value_kind"))


def _is_typed_operator(x) -> bool:
    """Is ``x`` an operator of a library class whose action this module types
    (``d``, ``L``, ``∇``, ``ι``, ``ι_P``, ``♭``, ``♯``, an endomorphism)? A
    caller's subclass that states no type of its own IS such an operator and
    inherits the library typing — one judgment for the atom, its action and the
    typing contract (K-SAG F25-5, F25G4 K3b S-7: the atom was read by exact
    type and fell to the "own degree" fallback — ``MyFlat(g)`` a 1-form —
    while its action was read by ``isinstance``)."""
    from jacopy.core.trust import is_nominal

    return any(is_nominal(x, c) for c in _typed_operator_classes())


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
    from jacopy.core.expr import Power
    from jacopy.core.multi_eval import MultiEval
    from jacopy.core.pairing import Pairing

    # Power: typed from its base and exponent (_kind_of_power, K-SAG F25-5 P)
    return frozenset({
        LieBracketVF, AlgebroidBracket, AnchoredVF, CoboundaryForm, EMetric, LocalityOperator,
        MetricSharp, LieDerivative, CovariantOp, Interior, MultivectorInterior, MultiEval, Pairing, PartialEval,
        EndoVF, Power,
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
            # a LIBRARY typing hook that raises is a bug and is not hidden as
            # "unknown" (K-SAG F25-T4: the anchor predator's typing raised on
            # every call and was silently untyped)
            k = proto(expr, registry)
            if not isinstance(k, Kind):
                raise TypeError(f"{type(expr).__name__}.value_kind returned {k!r}, not a Kind")
    return k

__all__ = [
    "Kind",
    "musical_carrier_fit",
    "has_typing_contract",
    "typed_from_operands",
    "kind_of",
    "kind_cache",
    "has_vector_content",
    "is_ill_typed",
    "user_declared_kind",
    "is_one_form",
    "is_one_form_leg",
    "is_function_composition",
    "slot_fit",
    "undeclared_structure_in",
    "not_a_form_factor",
    "is_section_valued",
    "wedge_factor_degree",
    "UNKNOWN",
    "ZERO",
    "FUNCTION",
    "MISMATCH",
]
