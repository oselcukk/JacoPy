"""
Extensionality PRECONDITIONS — the one source for every "generic"
argument.

Several proof patterns strip a generic object:

* function extensionality — ``V(f) = 0`` for a generic function ``f``
  ⇒ ``V = 0`` (``V`` a vector field, i.e. a derivation of C∞(M));
* agreement on generators — two derivations equal on generic
  functions are equal as operators;
* non-degeneracy — ``⟨X, w⟩ = 0`` for a generic section ``w`` of a
  non-degenerate pairing ⇒ ``X = 0``.

Each is sound only when the probe is genuinely generic. Here — and only
here — that is decided, and the decision is a CERTIFICATE
(:class:`GenericProbe`), never a naming convention:

* a FUNCTION probe is an atom, of function kind (degree 0) for the one
  type query, not an ℝ-constant, carrying no registry fact beyond its
  degree, not occurring in the claim (``avoid``), and not sharing a
  display name with anything in it;
* a SECTION probe is an atom that is a section of the right bundle
  (:func:`~jacopy.central.objects.operand.operand_verdict`), not zero,
  not occurring in the claim, not sharing a name with it.

Fresh probes (:func:`fresh_generic_function`,
:func:`fresh_generic_section`) are minted from the one fresh-name
service and typed INTRINSICALLY (a :class:`ProbeFunction` is a degree-0
form: no property registry is written, ever). The registry answers a
certificate consulted are kept on it (:attr:`GenericProbe.registry_facts`)
so a citing context can re-check them; :func:`recheck` re-runs every
condition in another registry.

Wrappers are refused, not unwrapped: ``Neg(Neg(g))`` is not an atom.
The certificate certifies the object that appears in the proof; an
unwrapping normalizer inside the trusted base would have to be trusted
too.
"""

from __future__ import annotations

from typing import Iterable, Optional, Tuple

from jacopy.central.objects.probe import ProbeFunction
from jacopy.core.expr import Atom, Expr, Integer, Neg, Product, Rational, Sum
from jacopy.core.fields import iter_edge_nodes
from jacopy.core.fresh import atom_name, fresh_name, names_in
from jacopy.core.registry import track_reads
from jacopy.errors import NonGenericProbeError

#: The sorts a probe certificate can have.
PROBE_SORTS = ("function", "section")


_CERT_TOKEN = object()


class GenericProbe:
    """A certificate: ``atom`` is a generic probe of ``sort`` for a
    claim avoiding ``avoided_names`` (bundle-typed for sections). Built
    only by this module."""

    __slots__ = ("_atom", "_sort", "_bundle", "_avoided", "_facts")

    def __init__(self, atom, sort, bundle, avoided, facts, *, _token=None) -> None:
        if _token is not _CERT_TOKEN:
            raise TypeError(
                "GenericProbe certificates are issued by jacopy.proof.kernel.extensionality "
                "(require_generic_function / require_generic_section / fresh_generic_*)"
            )
        object.__setattr__(self, "_atom", atom)
        object.__setattr__(self, "_sort", sort)
        object.__setattr__(self, "_bundle", bundle)
        object.__setattr__(self, "_avoided", avoided)
        object.__setattr__(self, "_facts", facts)

    def __setattr__(self, name, value):
        raise AttributeError("GenericProbe is immutable")

    def __reduce__(self):
        raise TypeError("a GenericProbe certificate does not pickle or copy; re-certify the atom")

    def __copy__(self):
        raise TypeError("a GenericProbe certificate does not copy")

    def __deepcopy__(self, memo):
        raise TypeError("a GenericProbe certificate does not copy")

    @property
    def atom(self) -> Expr:
        return self._atom

    @property
    def sort(self) -> str:
        return self._sort

    @property
    def bundle(self):
        return self._bundle

    @property
    def avoided_names(self) -> frozenset:
        return self._avoided

    @property
    def registry_facts(self) -> tuple:
        """The registry answers consulted when certifying (read-log entries)."""
        return self._facts

    def __repr__(self) -> str:
        where = f" of {self._bundle!r}" if self._bundle is not None else ""
        return f"GenericProbe({self._sort}{where}: {self._atom!r})"


def is_certificate(obj) -> bool:
    """Is ``obj`` a genuine certificate (exact type)?"""
    return type(obj) is GenericProbe


# --------------------------------------------------------------------- #
# Conditions                                                            #
# --------------------------------------------------------------------- #


def _occurs(atom: Expr, avoid: Tuple[Expr, ...]) -> bool:
    for e in avoid:
        for node in iter_edge_nodes(e):
            if node == atom:
                return True
    return False


def _common_conditions(probe: Expr, avoid: Tuple[Expr, ...]) -> list:
    reasons = []
    if not isinstance(probe, Atom):
        reasons.append(f"not an atom ({type(probe).__name__}); pass the probe symbol itself")
        return reasons
    if isinstance(probe, (Integer, Rational)):
        reasons.append("a numeral")
        return reasons
    if _occurs(probe, avoid):
        reasons.append("occurs in the claim it is supposed to probe")
    else:
        name = atom_name(probe)
        if name is not None and name in names_in(*avoid):
            reasons.append(f"its name {name!r} is also used in the claim")
    return reasons


def function_probe_conditions(f: Expr, *, avoid: Iterable[Expr] = (), registry=None) -> Tuple[str, ...]:
    """Every failed condition for ``f`` as a generic FUNCTION probe
    (``()`` when it qualifies). Registry reads are recorded on the
    enclosing read log (they are the certificate's hypotheses)."""
    from jacopy.central.calculus.scalars import is_real_constant
    from jacopy.central.objects.kind import kind_of
    from jacopy.core.properties import Graded

    avoid = tuple(avoid)
    reasons = _common_conditions(f, avoid)
    if not isinstance(f, Atom) or isinstance(f, (Integer, Rational)):
        return tuple(reasons)
    if is_real_constant(f, registry):
        reasons.append("an ℝ-constant (declared Scalar)")
    k = kind_of(f, registry)
    if k.kind != "function":
        reasons.append(f"not of function kind (kind {k.kind!r}); declare it Graded(0) or use a fresh probe")
    if registry is not None:
        for prop in registry.all_for(f):
            if isinstance(prop, Graded) and prop.degree == 0:
                continue
            reasons.append(f"the registry declares {prop!r} on it (a generic probe carries no property)")
    return tuple(reasons)


def section_probe_conditions(w: Expr, *, bundle, avoid: Iterable[Expr] = (), registry=None) -> Tuple[str, ...]:
    """Every failed condition for ``w`` as a generic SECTION probe of
    ``bundle`` (``()`` when it qualifies)."""
    from jacopy.central.objects.operand import VALID, operand_verdict

    if bundle is None:
        raise ValueError("a section probe needs its bundle")
    avoid = tuple(avoid)
    reasons = _common_conditions(w, avoid)
    if not isinstance(w, Atom) or isinstance(w, (Integer, Rational)):
        return tuple(reasons)
    v = operand_verdict(w, kind="section", bundle=bundle, registry=registry)
    if v != VALID:
        reasons.append(f"not a section of {bundle!r} ({v})")
    if registry is not None:
        for prop in registry.all_for(w):
            reasons.append(f"the registry declares {prop!r} on it (a generic section carries no property)")
    return tuple(reasons)


def _issue(atom, sort, bundle, avoid, facts) -> GenericProbe:
    return GenericProbe(atom, sort, bundle, frozenset(names_in(*avoid)), tuple(facts), _token=_CERT_TOKEN)


def _refuse(probe, reasons, what) -> NonGenericProbeError:
    return NonGenericProbeError(
        f"{probe!r} is not a generic {what}: " + "; ".join(reasons),
        probe=probe,
        reasons=reasons,
    )


def require_generic_function(f: Expr, *, avoid: Iterable[Expr] = (), registry=None) -> GenericProbe:
    """Certify ``f`` as a generic function probe for a claim built from
    ``avoid``, or raise :class:`~jacopy.errors.NonGenericProbeError`."""
    avoid = tuple(avoid)
    with track_reads() as log:
        reasons = function_probe_conditions(f, avoid=avoid, registry=registry)
    if reasons:
        raise _refuse(f, reasons, "function")
    return _issue(f, "function", None, avoid, log)


def require_generic_section(w: Expr, *, bundle, avoid: Iterable[Expr] = (), registry=None) -> GenericProbe:
    """Certify ``w`` as a generic section probe of ``bundle``, or raise
    :class:`~jacopy.errors.NonGenericProbeError`."""
    avoid = tuple(avoid)
    with track_reads() as log:
        reasons = section_probe_conditions(w, bundle=bundle, avoid=avoid, registry=registry)
    if reasons:
        raise _refuse(w, reasons, f"section of {bundle!r}")
    return _issue(w, "section", bundle, avoid, log)


def fresh_generic_function(*, avoid: Iterable[Expr] = (), hint: str = "f", registry=None) -> GenericProbe:
    """Mint and certify a fresh generic function (a :class:`ProbeFunction`
    named by the fresh-name service; nothing is declared anywhere)."""
    avoid = tuple(avoid)
    f = ProbeFunction(fresh_name(hint, avoid=avoid))
    return require_generic_function(f, avoid=avoid, registry=registry)


def fresh_generic_section(*, bundle, avoid: Iterable[Expr] = (), hint: str = "w", registry=None) -> GenericProbe:
    """Mint and certify a fresh generic section of ``bundle``."""
    from jacopy.central.objects.vector_field import VectorField

    avoid = tuple(avoid)
    w = VectorField(fresh_name(hint, avoid=avoid), bundle=bundle)
    return require_generic_section(w, bundle=bundle, avoid=avoid, registry=registry)


def recheck(cert: GenericProbe, *, avoid: Iterable[Expr] = (), registry=None) -> Tuple[str, ...]:
    """Re-run the certificate's conditions for another claim / registry
    (a citing context). ``()`` when it still holds; a forged or copied
    certificate fails outright."""
    if not is_certificate(cert):
        return ("not a GenericProbe certificate",)
    avoid = tuple(avoid)
    if cert.sort == "function":
        return function_probe_conditions(cert.atom, avoid=avoid, registry=registry)
    return section_probe_conditions(cert.atom, bundle=cert.bundle, avoid=avoid, registry=registry)


# --------------------------------------------------------------------- #
# What may be stripped                                                  #
# --------------------------------------------------------------------- #


def _tangent(bundle) -> bool:
    return getattr(bundle, "is_tangent", False) is True


def is_tangent_vector_field(V: Expr, registry=None) -> bool:
    """Is ``V`` structurally a vector field on ``TM`` — a derivation of
    C∞(M) determined by its action on functions? A closed allowlist
    (default-reject; no reliance on the type query, J-009):

    * a :class:`~jacopy.central.objects.vector_field.VectorField` on a
      tangent bundle;
    * an atom whose class declares ``acts_as_tangent_vector_field = True``;
    * the Lie bracket ``[X, Y]_VF`` of two such;
    * ``Neg`` / ``Sum`` of such, and a ``Product`` of exactly one such
      with ℝ-constant coefficients.

    Interior products, forms, sections of other bundles, compositions
    are not vector fields here."""
    from jacopy.algebra.lie_bracket_vf import LieBracketVF
    from jacopy.central.calculus.scalars import is_real_constant
    from jacopy.central.objects.vector_field import VectorField

    if isinstance(V, VectorField):
        return _tangent(V.bundle) and getattr(type(V), "acts_as_tangent_vector_field", True) is not False
    if isinstance(V, LieBracketVF):
        return is_tangent_vector_field(V.X, registry) and is_tangent_vector_field(V.Y, registry)
    if isinstance(V, Atom):
        return getattr(type(V), "acts_as_tangent_vector_field", False) is True
    if isinstance(V, Neg):
        return is_tangent_vector_field(V.arg, registry)
    if isinstance(V, Sum):
        return all(is_tangent_vector_field(c, registry) for c in V.children)
    if isinstance(V, Product):
        fields = [c for c in V.children if not is_real_constant(c, registry)]
        return len(fields) == 1 and is_tangent_vector_field(fields[0], registry)
    return False


def function_extensionality_conditions(V: Expr, cert, *, registry=None) -> Tuple[str, ...]:
    """``V(f) = 0 ⇒ V = 0``: every failed precondition (``()`` when the
    strip is sound): a genuine function certificate, ``V`` a tangent
    vector field, the probe not occurring in ``V``."""
    reasons = []
    if not is_certificate(cert):
        reasons.append("the probe carries no GenericProbe certificate")
        return tuple(reasons)
    if cert.sort != "function":
        reasons.append("the certificate is not a function probe")
    if not is_tangent_vector_field(V, registry):
        reasons.append(f"{V!r} is not (structurally) a vector field on TM")
    reasons.extend(recheck(cert, avoid=(V,), registry=registry))
    return tuple(reasons)


def nondegeneracy_source(pairing: Expr, registry=None) -> Optional[str]:
    """Why the pairing ``pairing`` (a pairing node, or its head) is
    non-degenerate, or ``None`` when nothing says so: a registry
    ``NonDegenerate`` declaration on it (recorded as a hypothesis), or a
    pairing class that is non-degenerate BY DEFINITION
    (``definitionally_nondegenerate = True``). No guess otherwise."""
    from jacopy.core.properties import NonDegenerate

    if getattr(type(pairing), "definitionally_nondegenerate", False) is True:
        return f"{type(pairing).__name__} is non-degenerate by definition"
    if registry is not None and registry.get(pairing, NonDegenerate) is not None:
        return f"{pairing!r} is declared NonDegenerate"
    return None


def nondegeneracy_conditions(pairing: Expr, cert, *, bundle, avoid: Iterable[Expr] = (), registry=None) -> Tuple[str, ...]:
    """``⟨X, w⟩ = 0`` for the generic section ``w`` ⇒ ``X = 0``: every
    failed precondition (``()`` when sound)."""
    reasons = []
    if not is_certificate(cert):
        return ("the probe carries no GenericProbe certificate",)
    if cert.sort != "section":
        reasons.append("the certificate is not a section probe")
    elif bundle is not None and cert.bundle != bundle:
        reasons.append(f"the probe is a section of {cert.bundle!r}, not of {bundle!r}")
    if nondegeneracy_source(pairing, registry) is None:
        reasons.append(f"nothing declares {pairing!r} non-degenerate")
    reasons.extend(recheck(cert, avoid=tuple(avoid), registry=registry))
    return tuple(reasons)


# --------------------------------------------------------------------- #
# Generic pairing-factor cancellation                                   #
# --------------------------------------------------------------------- #

#: The declaration of the owning structure the cancellation needs.
POSITIVE_RANK = "positive-rank"


def _real_linear_node(node: Expr) -> bool:
    """Is every edge of ``node`` an ℝ-(multi)linear slot? A closed
    allowlist (default-reject): sums, negations, products, operator
    application, the E-metric, the algebroid bracket and the anchor;
    plus any class declaring ``real_linear_edges = True``."""
    from jacopy.algebra.derivation import Act
    from jacopy.central.algebroid.context import AlgebroidBracket, AnchoredVF, EMetric

    if isinstance(node, (Sum, Neg, Product, Act, EMetric, AlgebroidBracket, AnchoredVF)):
        return True
    return getattr(type(node), "real_linear_edges", False) is True


def polynomial_in(expr: Expr, atoms: Iterable[Expr]) -> bool:
    """Syntactic check of (P3): every occurrence of ``atoms`` in ``expr``
    is reached through ℝ-(multi)linear slots only, so ε ↦
    expr(x + εx′, …)(p) is a real polynomial. A subtree free of the
    atoms is unconstrained."""
    targets = tuple(atoms)

    def mentions(e: Expr) -> bool:
        return any(n == t for n in iter_edge_nodes(e) for t in targets)

    def ok(e: Expr) -> bool:
        if any(e == t for t in targets) or not mentions(e):
            return True
        if not _real_linear_node(e):
            return False
        from jacopy.core.fields import edges

        return all(ok(c) for c in edges(e))

    return ok(expr)


def generic_pairing_factor_cancel_conditions(
    factor: Expr,
    remainder: Expr,
    *,
    owner,
    certificates,
    avoid: Iterable[Expr] = (),
    registry=None,
) -> Tuple[str, ...]:
    """``⟨u, v⟩ · Z = 0`` for generic sections ``u, v`` ⇒ ``Z = 0``: every
    failed precondition (``()`` when the cancellation is sound).

    The justification is the ε-perturbation argument (audit M3, T1):
    with u, v universally quantified, a fibre pairing ⟨v′, w′⟩ ≠ 0 at p
    (non-degeneracy, rank ≥ 1) makes P(ε) = ⟨u+εu′, v+εv′⟩(p) a non-zero
    real polynomial; Z ℝ-polynomial in u, v makes Q(ε) one too; P·Q = 0
    in ℝ[ε], which has no zero divisors, so Q(0) = Z(p) = 0. It is NOT a
    zero-divisor property of C^∞(M) (which has zero divisors).

    Preconditions checked:

    1. ``factor`` is the E-metric of ``owner`` on two section ATOMS
       ``u, v`` (``u = v`` allowed; either slot order) — no other factor
       (an anchor action, a bracket pairing, a generic function, a
       constant) cancels;
    2. ``certificates`` certify ``u`` and ``v`` as generic sections of
       the owner's bundle, re-checked here against ``avoid`` (the
       claim's other parameters) and ``registry``;
    3. ``remainder`` (Z) is ℝ-polynomial in ``u, v``
       (:func:`polynomial_in`);
    4. the pairing is non-degenerate (:func:`nondegeneracy_source`) and
       ``owner`` declares ``positive-rank`` (rank ≥ 1)."""
    from jacopy.central.algebroid.context import EMetric
    from jacopy.proof.declarations import declares

    reasons = []
    if not isinstance(factor, EMetric):
        return (f"the factor {factor!r} is not an E-metric pairing ⟨u, v⟩",)
    if factor.algebroid_name != getattr(owner, "name", None):
        reasons.append(f"the factor pairs in {factor.algebroid_name!r}, not in {getattr(owner, 'name', None)!r}")
    u, v = factor.u, factor.v
    certs = tuple(certificates)
    for c in certs:
        if not is_certificate(c):
            return ("a probe carries no GenericProbe certificate",)
    certified = {c.atom: c for c in certs}
    for slot in (u, v):
        c = certified.get(slot)
        if c is None:
            reasons.append(f"the pairing slot {slot!r} is not a certified generic section")
            continue
        if c.sort != "section" or c.bundle != getattr(owner, "bundle", None):
            reasons.append(f"{slot!r} is not certified as a section of {getattr(owner, 'bundle', None)!r}")
        reasons.extend(f"{slot!r}: {r}" for r in recheck(c, avoid=tuple(avoid), registry=registry))
    if not polynomial_in(remainder, (u, v)):
        reasons.append(f"{remainder!r} is not ℝ-polynomial in {u!r}, {v!r} (they occur under a non-linear slot)")
    if nondegeneracy_source(factor, registry) is None:
        reasons.append(f"nothing declares {factor!r} non-degenerate")
    try:
        ranked = declares(owner, POSITIVE_RANK)
    except Exception as exc:  # noqa: BLE001 - a structure without declarations licenses nothing
        reasons.append(f"{owner!r} cannot declare {POSITIVE_RANK!r}: {exc}")
    else:
        if not ranked:
            reasons.append(f"{owner!r} does not declare {POSITIVE_RANK!r} (rank ≥ 1)")
    return tuple(reasons)


__all__ = [
    "GenericProbe",
    "PROBE_SORTS",
    "ProbeFunction",
    "function_extensionality_conditions",
    "function_probe_conditions",
    "fresh_generic_function",
    "fresh_generic_section",
    "is_certificate",
    "is_tangent_vector_field",
    "nondegeneracy_conditions",
    "nondegeneracy_source",
    "recheck",
    "require_generic_function",
    "require_generic_section",
    "section_probe_conditions",
]
