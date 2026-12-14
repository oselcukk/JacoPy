"""
Where a theorem may be USED: its validity context (J-002).

A theorem ``lhs = rhs`` is an equality of objects — Leibniz
substitution, ``lhs`` may be replaced by ``rhs`` in ANY context — only
when it was proved as one. Agreement on generators proves something
weaker: ``∀a ∈ A. lhs(a) = rhs(a)``, an APPLIED equality on the
subalgebra ``A`` the generators produce. Used as an object equality it
closes false goals (``D(z)`` for ``z ∉ A``, ``⟨c, D⟩``, mixing two
agreements on different algebras).

:class:`Validity` is a closed sum:

* :class:`Universal` — an object equality: every occurrence of ``lhs``
  may be rewritten;
* :class:`OnDomain` — an applied equality: only an occurrence
  ``Act(lhs, a)`` with ``a`` in the :class:`Domain` may be rewritten,
  to ``Act(rhs, a)``.

:func:`admits` is THE decision (citation, cited-theorem rules, replay
and the independent checker all call it); :func:`apply_at` is the
matching rewrite. Validity is DERIVED from a proof
(:func:`derive_validity`: the meet of every restricted step in the
chain), never supplied by the caller. :func:`generators_validity` is
what agreement on generators may conclude: ``Universal`` only for a
certified generic-function algebra (:class:`GenericFunctions`) and
two tangent vector fields, else the generated subalgebra.

Membership in a :class:`GeneratedSubalgebra` is a whitelist
(default-reject): generators, numerals, registry-certified
ℝ-constants, and sums / negations / products / natural powers of
members — a product (or power) holding two forms of positive degree is
NOT a member: it is a wedge in disguise. Anything else — an operator application, a pairing, a wedge
(an ungraded operator agreeing on α, β need not agree on α∧β), an
opaque atom, ``x**z`` — is not a member.

Agreement on generators is only sound for DERIVATIONS (P = ∂²ₓ agrees
with 0 on x and y but not on x·x): :func:`generators_validity`
requires both sides to pass
:func:`~jacopy.proof.kernel.extensionality.is_derivation_operator`,
and otherwise concludes NOTHING (:class:`EmptyDomain` — not even the
constants: a non-derivation linear operator need not vanish on 1).
"""

from __future__ import annotations
from jacopy.core.expr import slots_reduce_ex

from abc import ABC, abstractmethod
from typing import Any, FrozenSet, Iterable, Optional, Tuple

from jacopy.core.expr import Expr, Integer, Neg, Power, Product, Rational, Sum
from jacopy.errors import JacoPyError, JacoPyTypeError


# --------------------------------------------------------------------- #
# Domains                                                               #
# --------------------------------------------------------------------- #


class Domain(ABC):
    """A set of operator arguments an applied equality holds on."""

    @abstractmethod
    def contains(self, expr: Expr, registry=None) -> bool:
        """Is ``expr`` in the domain? Registry reads are recorded on the
        enclosing read log (they are the citing step's hypotheses)."""

    @abstractmethod
    def meet(self, other: "Domain") -> "Domain":
        """A domain contained in both (sound: possibly smaller than the
        true intersection, never larger)."""

    @property
    @abstractmethod
    def key(self) -> Any:
        """Structural, hashable identity."""

    @abstractmethod
    def describe(self) -> str:
        """Human-readable text (``ℝ[x, y]``)."""

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Domain) and type(self) is type(other) and self.key == other.key

    def __hash__(self) -> int:
        return hash((type(self).__name__, self.key))

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.describe()})"


def _is_positive_form(expr, registry=None) -> bool:
    """Is ``expr``, as a VALUE, a form of non-zero degree — or could it
    be one? Type-directed walk (gate 3 round 9, M-1):

    * a node whose kind is ``function`` / ``zero`` of degree 0 is NOT one,
      and the walk does not enter it (``α(X)``, ``ι_X α``, ``ι_X dh`` are
      functions, whatever forms they are built from);
    * a node whose kind is a form of non-zero degree IS one;
    * an untypable node (``mismatch``, a typing error) counts as one
      (default-reject);
    * any other node (``unknown`` kind — ``β**1``, an abstract symbol) is
      one exactly when one of its children is (``β**1`` and ``f + β``
      are; a symbol ``x`` is not)."""
    from jacopy.central.objects.kind import kind_of

    stack = [expr]
    while stack:
        e = stack.pop()
        if isinstance(e, (Integer, Rational)):
            continue
        try:
            k = kind_of(e, registry)
        except JacoPyError:
            return True
        if k.kind in ("function", "zero") and k.concrete_degree == 0:
            continue  # a function value: no exterior product hides in it
        if k.kind == "form" and k.concrete_degree != 0:
            return True
        if k.kind == "mismatch":
            return True
        stack.extend(e.children)
    return False


def wedge_in_disguise(expr, registry=None) -> bool:
    """A ``Product`` with two factors holding positive-degree forms, or a
    ``Power`` (exponent ≥ 2) of one: an exterior product written as an
    ordered product — typed inconsistently and not modelled by the oracle
    (gate 3 K-4). Refused as a member AND as a generator (K-3)."""
    if type(expr) is Product:
        return sum(1 for c in expr.children if _is_positive_form(c, registry)) > 1
    if type(expr) is Power:
        exp = expr.exp
        return not (isinstance(exp, Integer) and exp.value <= 1) and _is_positive_form(expr.base, registry)
    return False


class GeneratedSubalgebra(Domain):
    """The ℝ-subalgebra generated by ``generators`` (module docstring
    for the membership whitelist). The empty generator set is the
    constants."""

    __slots__ = ("_generators", "_index")
    __reduce_ex__ = slots_reduce_ex  # every pickle protocol (review K-65)

    def __init__(self, generators: Iterable[Expr]) -> None:
        from jacopy.core.trust import identity_key

        gens = list(generators)
        for g in gens:
            if not isinstance(g, Expr):
                raise JacoPyTypeError("generators must be Exprs")
        # THE identity key of each generator (K-SAG F26 C, KC S-1): membership, meet and the
        # domain's own identity never read a caller's __eq__ / __hash__
        index = {}
        for g in gens:
            index.setdefault(identity_key(g), g)
        self._index = frozenset(index)
        self._generators = frozenset(index.values())

    @property
    def generators(self) -> FrozenSet[Expr]:
        return self._generators

    def contains(self, expr: Expr, registry=None) -> bool:
        from jacopy.central.calculus.scalars import is_real_constant

        if not isinstance(expr, Expr):
            raise JacoPyTypeError("contains expects an Expr")
        from jacopy.core.trust import identity_key

        if identity_key(expr) in self._index:
            return True
        if isinstance(expr, (Integer, Rational)):
            return True
        if isinstance(expr, (Sum, Neg)):
            return all(self.contains(c, registry) for c in expr.children)
        if isinstance(expr, Product):
            # a product holding two positive-degree forms is a wedge in
            # disguise: outside the whitelist like Wedge (gate 3 K-4, round 8 K-2)
            if wedge_in_disguise(expr, registry):
                return False
            return all(self.contains(c, registry) for c in expr.children)
        if isinstance(expr, Power):
            exp = expr.exp
            return (isinstance(exp, Integer) and exp.value >= 0 and not wedge_in_disguise(expr, registry)
                    and self.contains(expr.base, registry))
        if expr.is_atom:
            return is_real_constant(expr, registry)
        return False

    def meet(self, other: Domain) -> Domain:
        if isinstance(other, EmptyDomain):
            return other
        if not isinstance(other, GeneratedSubalgebra):
            raise JacoPyTypeError(f"no meet of {type(self).__name__} with {type(other).__name__}")
        from jacopy.core.trust import identity_key

        return GeneratedSubalgebra(g for g in self._generators if identity_key(g) in other._index)

    @property
    def key(self) -> Any:
        return self._index

    def describe(self) -> str:
        from jacopy.core.order import sorted_structurally

        gens = sorted_structurally(self._generators)
        return "ℝ[" + ", ".join(g._repr_inner() for g in gens) + "]" if gens else "ℝ (constants)"


class EmptyDomain(Domain):
    """The domain of an equality that holds NOWHERE we can certify (the
    meet's absorbing element): no site is ever admitted."""

    __slots__ = ()

    def contains(self, expr: Expr, registry=None) -> bool:
        return False

    def meet(self, other: Domain) -> Domain:
        return self

    @property
    def key(self) -> Any:
        return ()

    def describe(self) -> str:
        return "∅ (no certified argument)"


# --------------------------------------------------------------------- #
# Validity                                                              #
# --------------------------------------------------------------------- #


class Validity(ABC):
    """Where an equality may be substituted (closed sum: :class:`Universal`
    | :class:`OnDomain`)."""

    __slots__ = ()

    @property
    @abstractmethod
    def key(self) -> Any:
        """Structural identity."""

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Validity) and type(self) is type(other) and self.key == other.key

    def __hash__(self) -> int:
        return hash((type(self).__name__, self.key))


class Universal(Validity):
    """An object equality: rewritable in every context."""

    __slots__ = ()

    @property
    def key(self) -> Any:
        return ()

    def describe(self) -> str:
        return "everywhere (object equality)"

    def __repr__(self) -> str:
        return "Universal()"


class OnDomain(Validity):
    """An applied equality ``lhs(a) = rhs(a)`` for ``a`` in ``domain``."""

    __slots__ = ("_domain",)
    __reduce_ex__ = slots_reduce_ex  # every pickle protocol (review K-65)

    def __init__(self, domain: Domain) -> None:
        if not isinstance(domain, Domain):
            raise JacoPyTypeError("OnDomain expects a Domain")
        self._domain = domain

    @property
    def domain(self) -> Domain:
        return self._domain

    @property
    def key(self) -> Any:
        return (type(self._domain).__name__, self._domain.key)

    def describe(self) -> str:
        return f"applied to arguments in {self._domain.describe()}"

    def __repr__(self) -> str:
        return f"OnDomain({self._domain.describe()})"


UNIVERSAL = Universal()


def meet(a: Validity, b: Validity) -> Validity:
    """The validity of an equality derived from two: ``Universal`` is
    the unit, two domains meet."""
    for v in (a, b):
        if not isinstance(v, Validity):
            raise JacoPyTypeError("meet expects Validity values")
    if isinstance(a, Universal):
        return b
    if isinstance(b, Universal):
        return a
    return OnDomain(a.domain.meet(b.domain))


def meet_all(validities: Iterable[Validity]) -> Validity:
    out: Validity = UNIVERSAL
    for v in validities:
        out = meet(out, v)
    return out


def anchor_of(validity: Validity, lhs: Expr) -> type:
    """The node type a citation of ``lhs`` must be rooted at."""
    from jacopy.algebra.derivation import Act

    return type(lhs) if isinstance(validity, Universal) else Act


def admits(validity: Validity, lhs: Expr, site: Expr, registry=None) -> Optional[Expr]:
    """THE substitution decision. For :class:`Universal`, ``site`` must
    be ``lhs`` itself (returned). For :class:`OnDomain`, ``site`` must
    be ``Act(lhs, a)`` with ``a`` in the domain (``a`` is returned).
    ``None`` when the site may not be rewritten."""
    from jacopy.algebra.derivation import Act
    from jacopy.core.trust import same_value

    if not isinstance(validity, Validity):
        raise JacoPyTypeError("admits expects a Validity")
    if isinstance(validity, Universal):
        return site if same_value(site, lhs) else None
    if not isinstance(site, Act) or not same_value(site.op, lhs):
        return None
    return site.arg if validity.domain.contains(site.arg, registry) else None


def apply_at(validity: Validity, lhs: Expr, rhs: Expr, site: Expr, registry=None) -> Optional[Expr]:
    """The rewritten site (``rhs``, or ``Act(rhs, a)``), or ``None``
    when :func:`admits` refuses."""
    from jacopy.algebra.derivation import Act

    hit = admits(validity, lhs, site, registry)
    if hit is None:
        return None
    if isinstance(validity, Universal):
        return rhs
    return Act(rhs, hit)


def step_validity(step) -> Validity:
    """The validity a single step records (``Universal`` when it records none)."""
    v = getattr(step, "validity", None)
    if v is None:
        return UNIVERSAL
    if not isinstance(v, Validity):
        raise JacoPyTypeError(f"a step's validity must be a Validity, got {type(v).__name__}")
    return v


def _theorem_type():
    from jacopy.proof.theorems import Theorem

    return Theorem


def derive_validity(steps: Iterable) -> Validity:
    """The validity of the equality a chain proves: the meet over every
    step of the tree (children included — a restricted step under a
    wrapper still restricts the claim), stopping at citation
    boundaries (a cited theorem's restriction was discharged at the
    citation site — trusted only for a minted step citing an exact
    ``Theorem`` record, review K-40)."""
    from jacopy.proof.step import is_minted

    out: Validity = UNIVERSAL
    stack = list(getattr(steps, "steps", steps))
    seen = set()
    while stack:
        s = stack.pop()
        if id(s) in seen:
            continue  # a step reachable twice (or a cycle) contributes once
        seen.add(id(s))
        out = meet(out, step_validity(s))
        # only a library-produced citation discharges its theorem's
        # restriction; a hand-built step's `cites` hides nothing
        if not (is_minted(s) and type(getattr(s, "cites", None)) is _theorem_type()):
            stack.extend(getattr(s, "children", ()))
    return out


# --------------------------------------------------------------------- #
# Generators: what agreement on generators may conclude                 #
# --------------------------------------------------------------------- #


class GenericFunctions:
    """The generator set "one generic function": a certified fresh
    probe (:func:`~jacopy.proof.kernel.extensionality.fresh_generic_function`).
    A derivation of C∞(M) is determined by its action on all functions,
    and a generic function stands for all of them — so agreement on it
    proves an OBJECT equality of vector fields."""

    __slots__ = ("_cert",)
    __reduce_ex__ = slots_reduce_ex  # every pickle protocol (review K-65)

    def __init__(self, *, avoid: Iterable[Expr], registry=None, hint: str = "f") -> None:
        from jacopy.proof.kernel.extensionality import fresh_generic_function

        self._cert = fresh_generic_function(avoid=tuple(avoid), hint=hint, registry=registry)

    @property
    def certificate(self):
        return self._cert

    @property
    def generators(self) -> Tuple[Expr, ...]:
        return (self._cert.atom,)

    def __repr__(self) -> str:
        return f"GenericFunctions({self._cert.atom!r})"


def _generators_fit(gens, sig, registry) -> bool:
    """Every generator is HOMOGENEOUS (a known kind of concrete degree —
    a graded derivation agreeing on f + α need not agree on (f + α)²,
    review S-9) and, for a derivation of functions only, a function."""
    from jacopy.central.objects.kind import kind_of

    for g in gens:
        k = kind_of(g, registry)
        if k.kind in ("unknown", "mismatch") or k.concrete_degree is None:
            return False
        if sig[1] == "functions" and k.kind not in ("function", "zero"):
            return False
        if wedge_in_disguise(g, registry):
            return False  # α·β as a generator: the same refusal as for a member (round 8 K-3)
        if sig[1] == "forms" and k.kind not in ("form", "function", "zero"):
            # a derivation of the exterior algebra agrees on FORMS: a vector
            # field or a section is not a generator there (gate 3 K-3)
            return False
    return True


def generators_validity(algebra, lhs: Expr, rhs: Expr, *, registry=None) -> Validity:
    """What ``lhs = rhs`` proved by agreement on ``algebra.generators``
    is valid for: :data:`UNIVERSAL` only when ``algebra`` is exactly a
    :class:`GenericFunctions` whose certificate still holds for this
    claim and registry and each side is a tangent vector field or the
    structural zero operator (a vector field killing the generic
    function kills every function: ``J = 0`` is an object equality —
    K-SAG lane A, J-002);
    otherwise the subalgebra the generators produce — and nothing at
    all (:class:`EmptyDomain`) unless both sides are derivations of the
    same degree (:func:`~jacopy.proof.kernel.extensionality.derivation_signature`)
    and every generator is homogeneous (a function, for a derivation of
    functions only)."""
    from jacopy.proof.kernel.extensionality import (
        compatible_signatures,
        declared_noncommuting,
        derivation_signature,
        function_coefficients,
        is_tangent_vector_field,
        is_zero_operator,
        recheck,
    )

    def vector_field_or_zero(side) -> bool:
        return is_tangent_vector_field(side, registry) or is_zero_operator(side, registry)

    sig = compatible_signatures(derivation_signature(lhs, registry), derivation_signature(rhs, registry))
    if sig is None:
        return OnDomain(EmptyDomain())  # agreement on generators says nothing about a non-derivation
    gens = tuple(getattr(algebra, "generators", ()))
    if not _generators_fit(gens, sig, registry):
        return OnDomain(EmptyDomain())
    if (function_coefficients(lhs, registry) or function_coefficients(rhs, registry)) and any(
        declared_noncommuting(g, registry) for g in gens
    ):
        # f·D is a derivation of the algebra only when f commutes with its
        # elements: no generator declared non-commuting (raw reads recorded)
        return OnDomain(EmptyDomain())
    if type(algebra) is GenericFunctions:
        cert = algebra.certificate
        if (
            getattr(cert, "sort", None) == "function"
            and not recheck(cert, avoid=(lhs, rhs), registry=registry)
            and vector_field_or_zero(lhs)
            and vector_field_or_zero(rhs)
        ):
            return UNIVERSAL
    return OnDomain(GeneratedSubalgebra(gens))


__all__ = [
    "Domain",
    "EmptyDomain",
    "GeneratedSubalgebra",
    "GenericFunctions",
    "OnDomain",
    "UNIVERSAL",
    "Universal",
    "Validity",
    "admits",
    "anchor_of",
    "apply_at",
    "derive_validity",
    "generators_validity",
    "meet",
    "meet_all",
    "step_validity",
]
