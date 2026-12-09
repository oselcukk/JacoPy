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

from jacopy.core.symbolic_degree import Degree
from jacopy.core.trust import same_bundle as _same_bundle_id  # trust identity: certificates, owners

import functools as _functools
from typing import Iterable, Optional, Tuple

from jacopy.central.objects.probe import ProbeFunction
from jacopy.core.expr import Atom, Expr, Integer, Neg, Product, Rational, Sum
from jacopy.core.interrupt import caller_interrupt
from jacopy.core.fields import edges, identity_neighbours, iter_identity_nodes
from jacopy.core.fresh import atom_name, fresh_unclaimed_name, names_in
from jacopy.core.registry import track_reads
from jacopy.errors import JacoPyAttributeError, JacoPyError, JacoPyTypeError, JacoPyValueError, NonGenericProbeError


def _same_bundle_typing(a, b) -> bool:
    """THE typing bundle identity (:func:`jacopy.central.objects.operand.same_bundle`,
    the one kind_of reads): does a VALUE live in a bundle? A certificate's or a
    structure's bundle is compared by the trust identity (``_same_bundle_id``)."""
    from jacopy.central.objects.operand import same_bundle

    return same_bundle(a, b)


#: The sorts a probe certificate can have.
PROBE_SORTS = ("function", "section", "form")


_CERT_TOKEN = object()


class GenericProbe:
    """A certificate: ``atom`` is a generic probe of ``sort`` for a
    claim avoiding ``avoided_names`` (bundle-typed for sections). Built
    only by this module."""

    __slots__ = ("_atom", "_sort", "_bundle", "_avoided", "_facts", "_token")

    def __init__(self, atom, sort, bundle, avoided, facts, *, _token=None) -> None:
        if _token is not _CERT_TOKEN:
            raise JacoPyTypeError(
                "GenericProbe certificates are issued by jacopy.proof.kernel.extensionality "
                "(require_generic_function / require_generic_section / fresh_generic_*)"
            )
        object.__setattr__(self, "_token", _token)
        object.__setattr__(self, "_atom", atom)
        object.__setattr__(self, "_sort", sort)
        object.__setattr__(self, "_bundle", bundle)
        object.__setattr__(self, "_avoided", avoided)
        object.__setattr__(self, "_facts", facts)

    def __setattr__(self, name, value):
        raise JacoPyAttributeError("GenericProbe is immutable")

    def __reduce__(self):
        raise JacoPyTypeError("a GenericProbe certificate does not pickle or copy; re-certify the atom")

    def __copy__(self):
        raise JacoPyTypeError("a GenericProbe certificate does not copy")

    def __deepcopy__(self, memo):
        raise JacoPyTypeError("a GenericProbe certificate does not copy")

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
    """Is ``obj`` a genuine certificate (exact type, issued by this
    module — an ``object.__new__`` forgery carries no issuing token)?"""
    if type(obj) is not GenericProbe:
        return False
    try:
        return object.__getattribute__(obj, "_token") is _CERT_TOKEN
    except AttributeError:
        return False


from jacopy.core.trust import is_library_class  # noqa: E402 - the one trust helper


def _granted(node, attr: str, registry=None) -> bool:
    """Does ``node``'s LIBRARY class grant the kernel fact ``attr``? The
    class attribute is ``True`` (unconditional), or the NAME of a reviewed
    condition of :data:`GRANT_CONDITIONS` that the node must meet (a
    conditional grant: the class declares what makes it so, the kernel
    checks it — K-SAG lane A, J-002). Anything else grants nothing."""
    cls = type(node)
    if not is_library_class(cls):
        return False
    value = getattr(cls, attr, False)
    if value is True:
        return True
    if isinstance(value, str) and (attr, value) in GRANT_CONDITIONS:
        return bool(GRANT_CONDITIONS[(attr, value)](node, registry))
    return False


def _bivector_sharp_on_tm(node, registry=None) -> bool:
    """``π♯(α)`` is a vector field on M exactly when ``π`` is a BIVECTOR on
    TM and ``α`` a 1-form ON TM (a section of T*M): ``(π♯α)(g) = π(α, dg)``
    is then a derivation of C∞(M). A multivector of another degree or of
    another bundle (an algebroid's), or an argument that is not a T*M
    1-form (:func:`_tm_covector`), is refused."""
    from jacopy.central.objects.multivector import PVector

    pi, alpha = node.pi, node.alpha
    from jacopy.central.objects.kind import own_degree  # THE degree judge (F26-T T0.0)

    if type(pi) is not PVector or not _tangent(pi.bundle) or own_degree(pi, mode="raw").as_int() != 2:
        return False
    return _tm_covector(alpha, registry)


def _tm_covector(a, registry=None) -> bool:
    """Is ``a`` structurally a 1-form on TM? Read part by part (never the
    merged kind of a sum, which lets a known bundle overwrite an unknown
    one): a sum / negation of such, a function multiple ``h·a`` (function
    coefficient, :func:`scaled_operator` reading), ``d(h)`` of a function
    under the TM Cartan calculus, or an atom-level value whose ``kind_of``
    is a 1-form of a TANGENT bundle. A 1-form of another bundle, of no
    known bundle (a ``Graded(1)`` symbol — default reject: gate 2 / gate 3
    K-1) or anything else is not."""
    from jacopy.algebra.derivation import Act
    from jacopy.central.calculus.bracket_calculus import ExteriorDerivative
    from jacopy.central.objects.kind import kind_of

    t = type(a)
    if t is Sum:
        return bool(a.children) and all(_tm_covector(c, registry) for c in a.children)
    if t is Neg:
        return _tm_covector(a.arg, registry)
    if t is Product:
        field = scaled_operator(a, registry)
        return field is not None and _tm_covector(field, registry) and all(
            commuting_function(c, registry) for c in a.children if c is not field)
    if t is Act and type(a.op) is ExteriorDerivative and _cartan(a.op):
        try:
            k = kind_of(a.arg, registry)
        except JacoPyError:
            return False
        return k.kind == "function" and k.concrete_degree == 0
    try:
        k = kind_of(a, registry)
    except JacoPyError:
        return False
    return k.kind == "form" and k.concrete_degree == 1 and k.bundle is not None and _tangent(k.bundle)


#: The reviewed conditional grants: ``(attribute, condition name)`` → the
#: condition a node of a class declaring ``attribute = "<name>"`` must meet.
def _typed_tm_vector(node, registry=None) -> bool:
    """The node's own value TYPING (THE typing, :func:`~jacopy.central.objects.kind.kind_of`
    through its class's ``value_kind``, operands checked: ``X_f`` of a
    bivector and a FUNCTION, ``Πω`` of a (p+1)-vector and a p-FORM) shows a
    vector field on TM — then it is a derivation of C∞(M) (K-SAG F25: the
    Hamiltonian / Nambu / symplectic vector fields, one source with the
    product rule's Leibniz certificate)."""
    from jacopy.central.objects.kind import kind_of

    try:
        k = kind_of(node, registry)
    except JacoPyError:
        return False
    return k.kind == "vector" and k.bundle is not None and _tangent(k.bundle)


GRANT_CONDITIONS = {
    ("acts_as_tangent_vector_field", "bivector-sharp"): _bivector_sharp_on_tm,
    ("acts_as_tangent_vector_field", "typed-tm-vector"): _typed_tm_vector,
}


# --------------------------------------------------------------------- #
# Conditions                                                            #
# --------------------------------------------------------------------- #


def _occurs(atom: Expr, avoid: Tuple[Expr, ...]) -> bool:
    """Does ``atom`` occur anywhere in the IDENTITY of ``avoid`` (edges,
    references, identity payload — :func:`jacopy.core.fields.iter_identity_nodes`)?"""
    for e in avoid:
        for node in iter_identity_nodes(e):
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


def function_probe_conditions(f: Expr, *, avoid: Iterable[Expr], registry=None) -> Tuple[str, ...]:
    """Every failed condition for ``f`` as a generic FUNCTION probe
    (``()`` when it qualifies). Registry reads are recorded on the
    enclosing read log (they are the certificate's hypotheses)."""
    from jacopy.central.calculus.scalars import is_real_constant
    from jacopy.central.objects.kind import declared_graded, declared_properties, graded_degree, kind_of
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
        declared = False
        own_graded = declared_graded(f, registry, read="peek")  # THE degree judge: all_for's Graded answer (F26-T T0.0)
        for prop in declared_properties(f, registry):  # THE judge's enumeration (all_for: a Graded query)
            if isinstance(prop, Graded) and prop is own_graded and graded_degree(own_graded) == 0:
                continue
            declared = True
            reasons.append(f"the registry declares {prop!r} on it (a generic probe carries no property)")
        # whose the NAME is (lane O's ownership query): a probe is generic only
        # when the one exact declaration involving its name is its own VISIBLE
        # Graded(0) — a hidden declaration on it, or one on another expression
        # holding the name (f·h), makes it non-generic
        name = atom_name(f)
        if not declared and name is not None and name in registry.claimed_names():
            # only a claimed name needs the probe's own declaration (a fresh probe reads nothing);
            # recorded: the probe's function typing is then a certificate fact
            own = declared_graded(f, registry)
            besides = (f, own) if own is not None and graded_degree(own) == 0 else None
            if name in registry.claimed_names(besides=besides):
                reasons.append(
                    f"the registry holds a declaration involving the name {name!r} besides its own "
                    "Graded(0) (hidden, or on another expression; a generic probe carries no property)"
                )
    return tuple(reasons)


def section_probe_conditions(w: Expr, *, bundle, avoid: Iterable[Expr], registry=None) -> Tuple[str, ...]:
    """Every failed condition for ``w`` as a generic SECTION probe of
    ``bundle`` (``()`` when it qualifies)."""
    from jacopy.central.objects.operand import VALID, operand_verdict

    if bundle is None:
        raise JacoPyValueError("a section probe needs its bundle")
    avoid = tuple(avoid)
    reasons = _common_conditions(w, avoid)
    if not isinstance(w, Atom) or isinstance(w, (Integer, Rational)):
        return tuple(reasons)
    v = operand_verdict(w, kind="section", bundle=bundle, registry=registry)
    if v != VALID:
        reasons.append(f"not a section of {bundle!r} ({v})")
    if registry is not None:
        declared = False
        from jacopy.central.objects.kind import declared_properties  # noqa: WPS433 - THE judge's enumeration

        for prop in declared_properties(w, registry):
            declared = True
            reasons.append(f"the registry declares {prop!r} on it (a generic section carries no property)")
        # whose the NAME is: any exact declaration involving it, hidden or on
        # another expression, makes the section non-generic (as for functions)
        name = atom_name(w)
        if not declared and name is not None and name in registry.claimed_names():
            reasons.append(
                f"the registry holds a declaration involving the name {name!r} (hidden, or on "
                "another expression; a generic section carries no property)"
            )
    return tuple(reasons)


def form_probe_conditions(w: Expr, *, bundle, avoid: Iterable[Expr], registry=None) -> Tuple[str, ...]:
    """Every failed condition for ``w`` as a generic 1-FORM probe on
    ``bundle`` (a section of its dual; ``()`` when it qualifies): an atom THE
    typing types a 1-form of that bundle, declared nothing, its name nobody
    else's (the conditions of :func:`section_probe_conditions`)."""
    from jacopy.central.objects.kind import kind_of
    from jacopy.central.objects.operand import same_bundle

    if bundle is None:
        raise JacoPyValueError("a form probe needs its bundle")
    avoid = tuple(avoid)
    reasons = _common_conditions(w, avoid)
    if not isinstance(w, Atom) or isinstance(w, (Integer, Rational)):
        return tuple(reasons)
    k = kind_of(w, None)
    if k.kind != "form" or k.concrete_degree != 1 or k.bundle is None or not same_bundle(k.bundle, bundle):
        reasons.append(f"not a 1-form of {bundle!r} ({k.kind})")
    if registry is not None:
        declared = False
        from jacopy.central.objects.kind import declared_properties  # noqa: WPS433 - THE judge's enumeration

        for prop in declared_properties(w, registry):
            declared = True
            reasons.append(f"the registry declares {prop!r} on it (a generic form carries no property)")
        name = atom_name(w)
        if not declared and name is not None and name in registry.claimed_names():
            reasons.append(
                f"the registry holds a declaration involving the name {name!r} (hidden, or on "
                "another expression; a generic form carries no property)"
            )
    return tuple(reasons)


def _issue(atom, sort, bundle, avoid, facts) -> GenericProbe:
    return GenericProbe(atom, sort, bundle, frozenset(names_in(*avoid)), tuple(facts), _token=_CERT_TOKEN)


def _refuse(probe, reasons, what) -> NonGenericProbeError:
    return NonGenericProbeError(
        f"{probe!r} is not a generic {what}: " + "; ".join(reasons),
        probe=probe,
        reasons=reasons,
    )


def require_generic_function(f: Expr, *, avoid: Iterable[Expr], registry=None) -> GenericProbe:
    """Certify ``f`` as a generic function probe for a claim built from
    ``avoid``, or raise :class:`~jacopy.errors.NonGenericProbeError`."""
    avoid = tuple(avoid)
    with track_reads() as log:
        reasons = function_probe_conditions(f, avoid=avoid, registry=registry)
    if reasons:
        raise _refuse(f, reasons, "function")
    return _issue(f, "function", None, avoid, log)


def require_generic_section(w: Expr, *, bundle, avoid: Iterable[Expr], registry=None) -> GenericProbe:
    """Certify ``w`` as a generic section probe of ``bundle``, or raise
    :class:`~jacopy.errors.NonGenericProbeError`."""
    avoid = tuple(avoid)
    with track_reads() as log:
        reasons = section_probe_conditions(w, bundle=bundle, avoid=avoid, registry=registry)
    if reasons:
        raise _refuse(w, reasons, f"section of {bundle!r}")
    return _issue(w, "section", bundle, avoid, log)


def fresh_generic_function(*, avoid: Iterable[Expr], hint: str = "f", registry=None) -> GenericProbe:
    """Mint and certify a fresh generic function (a :class:`ProbeFunction`
    named by the fresh-name service; nothing is declared anywhere). The name
    also avoids every name ``registry`` has a declaration about
    (:func:`~jacopy.core.fresh.fresh_unclaimed_name`): a generic probe's name
    is nobody else's (:func:`function_probe_conditions`)."""
    avoid = tuple(avoid)
    f = ProbeFunction(fresh_unclaimed_name(hint, avoid=avoid, registry=registry, make=ProbeFunction))
    return require_generic_function(f, avoid=avoid, registry=registry)


def fresh_generic_section(*, bundle, avoid: Iterable[Expr], hint: str = "w", registry=None) -> GenericProbe:
    """Mint and certify a fresh generic section of ``bundle`` (its name avoids
    the registry's claimed names too, as :func:`fresh_generic_function`)."""
    from jacopy.central.objects.vector_field import VectorField

    avoid = tuple(avoid)
    w = VectorField(fresh_unclaimed_name(hint, avoid=avoid, registry=registry,
                                         make=lambda n: VectorField(n, bundle=bundle)), bundle=bundle)
    return require_generic_section(w, bundle=bundle, avoid=avoid, registry=registry)


def require_generic_form(w: Expr, *, bundle, avoid: Iterable[Expr], registry=None) -> GenericProbe:
    """Certify ``w`` as a generic 1-form probe on ``bundle``, or raise
    :class:`~jacopy.errors.NonGenericProbeError`."""
    avoid = tuple(avoid)
    with track_reads() as log:
        reasons = form_probe_conditions(w, bundle=bundle, avoid=avoid, registry=registry)
    if reasons:
        raise _refuse(w, reasons, f"1-form of {bundle!r}")
    return _issue(w, "form", bundle, avoid, log)


def fresh_generic_form(*, bundle, avoid: Iterable[Expr], hint: str = "α", registry=None) -> GenericProbe:
    """Mint and certify a fresh generic 1-form on ``bundle`` (a section of its
    dual; its name avoids the registry's claimed names too, as
    :func:`fresh_generic_section`): the probe of agreement on a generic
    covector (two vector fields are equal iff every pairing with a 1-form
    agrees, by the C∞-linearity of the pairing)."""
    from jacopy.central.objects.form import Form

    avoid = tuple(avoid)
    w = Form(fresh_unclaimed_name(hint, avoid=avoid, registry=registry,
                                  make=lambda n: Form(n, degree=1, bundle=bundle)), degree=1, bundle=bundle)
    return require_generic_form(w, bundle=bundle, avoid=avoid, registry=registry)


def recheck(cert: GenericProbe, *, avoid: Iterable[Expr], registry=None) -> Tuple[str, ...]:
    """Re-run the certificate's conditions for another claim / registry
    (a citing context). ``()`` when it still holds; a forged or copied
    certificate fails outright."""
    if not is_certificate(cert):
        return ("not a GenericProbe certificate",)
    avoid = tuple(avoid)
    if cert.sort == "function":
        return function_probe_conditions(cert.atom, avoid=avoid, registry=registry)
    if cert.sort == "form":
        return form_probe_conditions(cert.atom, bundle=cert.bundle, avoid=avoid, registry=registry)
    return section_probe_conditions(cert.atom, bundle=cert.bundle, avoid=avoid, registry=registry)


# --------------------------------------------------------------------- #
# What may be stripped                                                  #
# --------------------------------------------------------------------- #


def _tangent(bundle) -> bool:
    from jacopy.central.objects.operand import is_tangent_bundle

    return is_tangent_bundle(bundle)


def is_tangent_vector_field(V: Expr, registry=None) -> bool:
    """Is ``V`` structurally a vector field on ``TM`` — a derivation of
    C∞(M) determined by its action on functions? A closed allowlist
    (default-reject; no reliance on the type query, J-009):

    * a :class:`~jacopy.central.objects.vector_field.VectorField` on a
      tangent bundle;
    * an atom whose LIBRARY class declares ``acts_as_tangent_vector_field = True``,
      or names a reviewed condition the atom meets (:data:`GRANT_CONDITIONS`:
      ``"bivector-sharp"`` — ``π♯(α)`` of a bivector on TM and a 1-form);
    * the Lie bracket ``[X, Y]_VF`` of two such;
    * ``Neg`` / ``Sum`` of such, and a ``Product`` of exactly one such
      with ℝ-constant coefficients.

    Interior products, forms, sections of other bundles, compositions
    are not vector fields here."""
    from jacopy.algebra.lie_bracket_vf import LieBracketVF
    from jacopy.central.calculus.scalars import is_real_constant
    from jacopy.central.objects.vector_field import VectorField

    t = type(V)
    if not is_library_class(t):
        return False  # a caller's subclass (of any branch below) may act otherwise (review K-51)
    if isinstance(V, VectorField):
        return _tangent(V.bundle) and getattr(t, "acts_as_tangent_vector_field", True) is not False
    if t is LieBracketVF:
        return is_tangent_vector_field(V.X, registry) and is_tangent_vector_field(V.Y, registry)
    from jacopy.central.algebroid.context import AnchoredVF

    if t is AnchoredVF:
        # ρ(u) of a SECTION u: a vector field on M (the derivation table's
        # own condition — one source; K-SAG F25, K3 M-1)
        return bool(_anchored_section_ok(V, registry))
    if isinstance(V, Atom):
        return _granted(V, "acts_as_tangent_vector_field", registry)
    if t is Neg:
        return is_tangent_vector_field(V.arg, registry)
    if t is Sum:
        return all(is_tangent_vector_field(c, registry) for c in V.children)
    if t is Product:
        field = scaled_operator(V, registry)
        if field is None or not is_tangent_vector_field(field, registry):
            return False
        # every function coefficient COMMUTES (raw declarations; the same
        # certificate as derivation_signature — one source)
        from jacopy.central.calculus.scalars import is_real_constant

        return all(commuting_function(c, registry) for c in V.children
                   if c is not field and not is_real_constant(c, registry))
    return False


def scaled_operator(op, registry=None):
    """THE reading of an operator ``Product`` as ``(coefficients)·D``: the
    one non-coefficient factor ``D``, or ``None``.

    In operator position a ``Product`` is a COMPOSITION in the order of
    its children (``algebra.derivation.compose``): ``Product(h, X)`` is
    ``(h·)∘X = h·X``, but ``Product(X, h)`` is ``X∘(h·)``, whose value on
    ``f`` is ``X(h)f + hX(f)`` — not a derivation (gate 3 round 8, S-1).
    So an ℝ-constant (it commutes with every operator) may stand anywhere,
    while a FUNCTION coefficient is accepted only to the LEFT of ``D``.
    Shared by :func:`is_tangent_vector_field` (hence ι, L, ι_P, [·,·]_VF)
    and :func:`derivation_signature`."""
    from jacopy.central.calculus.scalars import is_real_constant

    if type(op) is not Product:
        return None
    field_at = None
    for i, c in enumerate(op.children):
        if is_real_constant(c, registry):
            continue
        if field_at is None and _is_function(c, registry):
            continue  # a function coefficient, still LEFT of the operator
        if field_at is not None:
            return None  # a second operator, or a function to the RIGHT of it
        field_at = i
    return op.children[field_at] if field_at is not None else None


def _is_function(c, registry=None) -> bool:
    # THE typing for every class (a caller's class by its own recorded
    # statement — kind.user_declared_kind; K-SAG F25G T1 R-4)
    from jacopy.central.objects.kind import kind_of

    try:
        return kind_of(c, registry).kind == "function"
    except JacoPyError:
        return False


def symbol_atom(e) -> bool:
    """An EXPLICIT type allow-list of leaf symbols: any ``Symbol`` and EXACT
    ``Form`` / ``PVector`` — an opaque atom (a musical map, an endomorphism
    image, a bracket value) keeps operands outside its children, where a
    non-commuting leaf can hide."""
    from jacopy.central.objects.form import Form
    from jacopy.central.objects.multivector import PVector
    from jacopy.core.expr import Symbol

    return isinstance(e, Symbol) or type(e) in (Form, PVector)


def plain_symbol(e, registry, kinds) -> bool:
    """A single symbol (:func:`symbol_atom`) of one of ``kinds`` that is
    PLAIN by its RAW declarations (no ``NonCommuting``;
    ``Graded`` absent or the constant 0 — for a form its degree is its
    kind): it commutes with every graded-commutative value. The order half
    is THE order judgment's reading (:func:`~jacopy.central.calculus.scalars.order_profile`;
    K-SAG F25-6 lane O, KS-2); raw reads, recorded as hypotheses."""
    from jacopy.central.calculus.scalars import order_profile, record_order_declarations
    from jacopy.central.objects.kind import declared_graded, kind_of
    from jacopy.core.properties import plain_degree_zero

    if not symbol_atom(e):
        return False
    k = kind_of(e, registry)
    if k.kind not in kinds:
        return False
    if registry is None:
        return True  # nothing declared: plain
    graded = declared_graded(e, registry, read="raw_recorded")  # THE degree judge (F26-T T0.0)
    if k.kind == "form":
        graded = None
    record_order_declarations(e, registry)
    return plain_degree_zero(graded, None) and not order_profile(e, registry).declared


def declared_noncommuting(e, registry=None) -> bool:
    """Does any atom of ``e``'s identity graph (children, slots, references,
    payload — a leaf hidden in an opaque atom included) carry a RAW
    ``NonCommuting`` (or a hidden order) declaration?
    The answer is THE order judgment's reading of ``e``
    (:func:`~jacopy.central.calculus.scalars.order_profile`, K-SAG F25-6
    lane O: one reading, KS-2); the raw reads of the atoms are recorded
    (an absent declaration is a hypothesis of the certificate too)."""
    from jacopy.central.calculus.scalars import order_profile, record_order_declarations
    from jacopy.core.fields import iter_identity_nodes

    if registry is None:
        return False
    declared = order_profile(e, registry).declared
    for node in iter_identity_nodes(e):
        # the reads up to the first declaration, as the certificate always recorded them
        if node.is_atom and record_order_declarations(node, registry):
            break
    return declared


def commuting_function(c, registry=None) -> bool:
    """A function coefficient that commutes with every graded-commutative
    value: an ℝ-constant, or a library value of FUNCTION kind (a symbol, a
    function value such as ``X(f)`` or ``α(X)``, sums / products of such)
    none of whose leaves is declared non-commuting
    (:func:`declared_noncommuting`)."""
    from jacopy.central.calculus.scalars import is_real_constant
    from jacopy.central.objects.kind import kind_of

    if is_real_constant(c, registry):
        return True
    if not is_library_class(type(c)):
        return False
    try:
        k = kind_of(c, registry)
    except JacoPyError:
        return False
    return k.kind == "function" and not declared_noncommuting(c, registry)


def function_coefficients(op, registry=None) -> list:
    """The non-constant function coefficients of the scaled operators inside
    ``op`` (through Sum / Neg / Product / Commutator)."""
    from jacopy.algebra.commutator import Commutator
    from jacopy.central.calculus.scalars import is_real_constant

    out, stack = [], [op]
    while stack:
        e = stack.pop()
        t = type(e)
        if t in (Sum, Neg):
            stack.extend(e.children)
        elif t is Commutator:
            stack.extend((e.a, e.b))
        elif t is Product:
            field = scaled_operator(e, registry)
            if field is not None:
                out.extend(c for c in e.children if c is not field and not is_real_constant(c, registry))
                stack.append(field)
    return out


def _cartan(op) -> bool:
    """Is the operator ``op`` (a ``d`` / ``L_X``) of THE TM Cartan calculus?
    THE calculus owner test (``belongs_to``: the canonical instance by object
    identity), never the calculus name (K-SAG F25-I)."""
    from jacopy.central.calculus.bracket_calculus import belongs_to
    from jacopy.central.tangent.exterior import CARTAN_TM

    return belongs_to(op, CARTAN_TM)


def derivation_table():
    """THE derivation table: library operator class (exact type) →
    ``(condition, degree, domain, reason)``. An operator atom is a
    DERIVATION only when its class is listed and the condition holds;
    ``degree`` is its (graded) degree and ``domain`` what it acts on as a
    derivation — ``"forms"`` (graded Leibniz on the exterior algebra,
    sign ``(-1)^degree``) or ``"functions"`` (Leibniz on C∞(M) only).
    Every other library ``Derivation`` subclass is in
    :func:`non_derivation_table` with the reason it is not certified (an
    inventory test keeps the two complete), and every listed class — and
    every composite :func:`derivation_signature` accepts — is checked
    against the model oracle.

    * ``VectorField`` (exact class) on a tangent bundle, ``LieBracketVF``
      of two tangent vector fields, ``AnchoredVF`` (ρ(u)) — degree 0 on
      functions;
    * Cartan ``d`` — degree +1 on forms;
    * Cartan ``L_X`` along a tangent vector field — degree 0 on forms;
    * ``ι_X`` along a tangent vector field — degree −1 on forms;
    * ``MultivectorInterior`` ONLY by a multivector of degree 1 (then
      ι_P = ι_X) — degree −1 on forms; ι_{X∧Y} = ι_Y ι_X is second order
      and NOT a derivation (review S-7);
    * the abstract ``Derivation`` (EXACT class: a named graded derivation
      by its class contract, ``D(ab) = D(a)b + (−1)^{|D||a|} a D(b)``, the
      Koszul convention the product rule implements) of a CONCRETE degree
      — its own degree on the graded-commutative algebra its generators
      produce (domain ``"forms"``: graded Leibniz). Its subclasses are
      decided one by one (they subclass it for slot plumbing). K-SAG
      lane A, J-002: agreement on generators of user-defined derivations;
      checked against an independent Leibniz evaluator (sympy) in
      ``tests/test_theorem_validity.py``.

    ``degree`` is an int, or a callable ``op -> int`` for a class whose
    instances carry their degree."""
    from jacopy.algebra.derivation import Derivation
    from jacopy.algebra.lie_bracket_vf import LieBracketVF
    from jacopy.central.objects.kind import own_degree  # THE degree judge (F26-T T0.0)
    from jacopy.central.algebroid.context import AnchoredVF
    from jacopy.central.calculus.bracket_calculus import ExteriorDerivative, LieDerivative
    from jacopy.central.objects.interior import Interior
    from jacopy.central.objects.multivector_interior import MultivectorInterior
    from jacopy.central.objects.vector_field import VectorField

    return {
        VectorField: (lambda op, reg: _tangent(op.bundle), 0, "functions", "a vector field on M"),
        LieBracketVF: (lambda op, reg: is_tangent_vector_field(op.X, reg) and is_tangent_vector_field(op.Y, reg), 0, "functions", "a vector field"),
        AnchoredVF: (_anchored_section_ok, 0, "functions", "ρ(u) of a SECTION u, a vector field on M"),
        ExteriorDerivative: (lambda op, reg: _cartan(op), 1, "forms", "d: graded derivation of degree +1"),
        LieDerivative: (lambda op, reg: _cartan(op) and is_tangent_vector_field(op.vector, reg), 0, "forms", "L_X: derivation of degree 0"),
        Interior: (lambda op, reg: is_tangent_vector_field(op.vector, reg), -1, "forms", "ι_X: graded derivation of degree −1"),
        MultivectorInterior: (
            lambda op, reg: own_degree(op, mode="raw") == -1 and is_tangent_vector_field(op.multivector, reg),
            -1,
            "forms",
            "ι_P for a 1-vector P only",
        ),
        Derivation: (
            lambda op, reg: own_degree(op, mode="raw").as_int() is not None and op.leibniz is not False,
            lambda op: own_degree(op, mode="raw").as_int(),
            "forms",
            "an abstract graded derivation of concrete degree (the Derivation class contract)",
        ),
    }


def _anchored_section_ok(op, registry=None) -> bool:
    """ρ(u) is a derivation of C∞(M) only for a SECTION u of THE ANCHOR'S
    BUNDLE (or the algebroid's own bracket of sections): default-reject a
    function, a TM vector field, a pairing value, an untyped operand (gate 3
    K-1), a section of another bundle, and a node without identity (its
    bundle unknown). The bundle is the node's identity
    (:func:`jacopy.central.algebroid.context.section_bundle`; K-SAG phase 2.5
    lane K, J-004)."""
    from jacopy.central.algebroid.context import AlgebroidBracket, node_carrier, section_bundle
    from jacopy.central.objects.kind import kind_of
    from jacopy.core.trust import is_tangent_bundle

    bundle = section_bundle(op, registry)
    if bundle is None or is_tangent_bundle(bundle):
        return False  # no identity: the anchor's bundle is unknown (default reject)

    from jacopy.central.calculus.scalars import is_real_constant

    def function_like(c) -> bool:
        if is_real_constant(c, registry):
            return True
        try:
            k = kind_of(c, registry)
        except JacoPyError:
            return False
        return k.kind in ("function", "zero") and k.concrete_degree == 0

    def section_ok(s) -> bool:
        # STRUCTURAL (gate 3 round 9 K-1): sums, negations and function
        # multiples are entered, so a non-section hidden in a Sum is seen —
        # never the merged kind of a Sum (kind._merge lets a known bundle
        # overwrite an unknown one; pinned in the migration register)
        t = type(s)
        if t is AlgebroidBracket:
            # the algebroid's own bracket OF SECTIONS (gate 3 round 8 K-1),
            # checked BEFORE any zero reading: [0, w]_F is not ρ_E's (round 13 K-1)
            return node_carrier(s) == node_carrier(op) and section_ok(s.u) and section_ok(s.v)
        if _zero_kind(s, "section", registry) == "numeral":
            # the ℝ-zero is the zero section of every bundle (rounds 10-11); a
            # zero PRODUCT goes through the Product branch below, so its
            # section factor gets the same check as a non-zero one (round 13 K-1)
            return True
        if t is Sum:
            return all(section_ok(c) for c in s.children)
        if t is Neg:
            return section_ok(s.arg)
        if t is Product:
            # a nested TYPED zero section (0·u, kind "zero") is a section
            # factor, not a coefficient (round 14, gate 3 M-1)
            parts = [c for c in s.children if not function_like(c) or _zero_kind(c, "section", registry) == "typed"]
            return len(parts) == 1 and section_ok(parts[0])
        k = kind_of(s, registry)
        return k.kind == "vector" and k.bundle is not None and _same_bundle_typing(k.bundle, bundle)

    return section_ok(op.section)


def _sections_of_node(n, reg=None) -> bool:
    """Lane K (phase 2.5, J-004): the operands of an algebroid node of the zero
    table live in THE NODE'S bundle (its identity,
    :func:`jacopy.central.algebroid.context.section_bundle`): ``[v_F, 0]_E``,
    ``g_E(v_F, 0)`` are not zeros of E, and a node without identity (bundle
    unknown) is not either (default reject). The locality operator's form
    slot takes an E-1-form."""
    from jacopy.central.algebroid.context import LocalityOperator, section_bundle
    from jacopy.central.objects.kind import kind_of

    bundle = section_bundle(n, reg)
    if bundle is None:
        return False
    ops = tuple(n.rewritable_slots)
    if type(n) is LocalityOperator:
        form, ops = ops[0], ops[1:]
        if not (type(form) is Integer and form.value == 0):
            if not _of_bundle(form, bundle, reg):
                return False
            try:
                k = kind_of(form, reg)
            except JacoPyError:
                return False
            if k.kind != "zero" and k.concrete_degree != 1:
                return False
    return all(_in_node_bundle(x, bundle, reg) for x in ops)


def _in_node_bundle(x, bundle, reg) -> bool:
    """``x`` lives in ``bundle``: a section-valued algebroid node by its
    identity (its carrier's bundle — ``[0, [0, u]_E]_E``), else by
    :func:`_of_bundle`; sums, negations and function multiples entered."""
    from jacopy.central.algebroid.context import AlgebroidBracket, LocalityOperator, MetricSharp, node_carrier

    t = type(x)
    if t is Neg:
        return _in_node_bundle(x.arg, bundle, reg)
    if t is Sum:
        return all(_in_node_bundle(c, bundle, reg) for c in x.children)
    if t is Product:
        # function coefficients are no section factors; a numeral 0 lives in every bundle (_of_bundle)
        return all(_in_node_bundle(c, bundle, reg) for c in x.children if not _function_value(c, reg))
    c = node_carrier(x)
    if c is not None and t in (AlgebroidBracket, LocalityOperator, MetricSharp):  # section-valued by definition
        return _same_bundle_typing(c.bundle, bundle)
    return _of_bundle(x, bundle, reg)


def non_derivation_table():
    """The library ``Derivation`` subclasses that are NOT certified as
    derivations, with the reason (module docstring of
    :func:`derivation_table`). Qualified names, so the table needs no
    import of the packages layer."""
    sec = "a section value (no action on functions as a derivation)"
    return {
        "jacopy.central.algebroid.context.AlgebroidBracket": sec,
        "jacopy.central.algebroid.context.LocalityOperator": sec,
        "jacopy.central.algebroid.context.MetricSharp": sec,
        "jacopy.central.algebroid.operators.Derivator": sec,
        "jacopy.central.algebroid.operators.Jacobiator": sec,
        "jacopy.central.algebroid.operators.MappedSection": sec,
        "jacopy.central.algebroid.operators.Predator": sec,
        "jacopy.central.objects.connection.CovariantOp": "∇_X: certified only through the connection's own rules, not here",
        "jacopy.central.objects.endomorphism.EndoVF": "an endomorphism image, not certified",
        "jacopy.central.objects.frame.FrameField": "a frame field: the model oracle cannot sample it, so it is not certified here",
        "jacopy.central.objects.tilde_interior.TildeInterior": "contraction in the multivector algebra: not certified here",
        "jacopy.packages.generalized.bourbaki_exact.ChiSec": sec,
        "jacopy.packages.generalized.bourbaki_exact.PhiSec": sec,
        "jacopy.packages.generalized.bourbaki_precalculus.BD": "Bourbaki symbol: not certified",
        "jacopy.packages.generalized.bourbaki_precalculus.BIota": "Bourbaki symbol: not certified",
        "jacopy.packages.generalized.bourbaki_precalculus.BLieR": "Bourbaki symbol: not certified",
        "jacopy.packages.generalized.bourbaki_precalculus.BLieZ": "Bourbaki symbol: not certified",
        "jacopy.packages.generalized.bourbaki_precalculus.BSymbol": "Bourbaki symbol: not certified",
        "jacopy.packages.generalized.bourbaki_precalculus._SlotAtom": "internal slot atom",
        "jacopy.packages.generalized.bourbaki_precalculus._DirectedAtom": "internal slot atom (with a base algebroid)",
        "jacopy.packages.generalized.bourbaki_structure.BDop": "Bourbaki symbol: not certified",
        "jacopy.packages.generalized.bourbaki_structure.BLieRE": "Bourbaki symbol: not certified",
        "jacopy.packages.generalized.bourbaki_structure.BMetric": "Bourbaki symbol: not certified",
        "jacopy.packages.generalized.bourbaki_structure.BSymbolL": "Bourbaki symbol: not certified",
        "jacopy.packages.generalized.courant_axioms.CourantD": "D: C∞(M) → ΓE, a module-valued map",
        "jacopy.packages.generalized.general_twist.PsiInvSec": sec,
        "jacopy.packages.generalized.general_twist.PsiSec": sec,
        "jacopy.packages.metric_affine.torsion_curvature.Curvature": "a tensor, not a derivation",
        "jacopy.packages.metric_affine.torsion_curvature.Torsion": "a tensor, not a derivation",
        "jacopy.packages.poisson.core.HamiltonianVF": "not a table atom: a vector field by its class's conditional grant (GRANT_CONDITIONS 'typed-tm-vector')",
        "jacopy.packages.poisson.core.SharpVF": "not a table atom: a vector field by its class's conditional grant (GRANT_CONDITIONS 'bivector-sharp')",
        "jacopy.packages.poisson.nambu.NambuSharpVF": "not a table atom: a vector field by its class's conditional grant (GRANT_CONDITIONS 'typed-tm-vector')",
        "jacopy.packages.poisson.symplectic.SymplecticHamiltonianVF": "not a table atom: a vector field by its class's conditional grant (GRANT_CONDITIONS 'typed-tm-vector')",
    }


#: The zero operator: a derivation of every degree on every domain.
ZERO_SIGNATURE = ("zero", "any")


#: the slots a structural zero is typed for (round 12); ``0·x = 0`` holds in every module, so a tensor and a
#: valued form have their zeros too (K-SAG F26-T fix round 7, gate r7 KT K-1)
ZERO_SLOTS = ("operator", "section", "tangent", "multivector", "form", "function", "vector_field", "tensor",
              "valued_form")
#: the slots a FACTOR of a valued form is a zero of (its forms, its coefficients, its value)
_VALUE_ZERO_SLOTS = ("function", "form", "section", "tangent", "multivector", "tensor")


def structurally_zero(e, registry=None, slot: str = "operator") -> bool:
    """``e`` is the zero of ``slot`` by its STRUCTURE alone — THE zero test
    of the derivation table (rounds 11-12). ``slot``: ``"operator"`` (an
    operator acting on functions / forms), ``"section"`` (a section of a
    bundle other than TM), ``"tangent"`` (a vector field on M) or
    ``"multivector"``; the VALUE slots ``"form"`` (a differential form of
    positive degree) and ``"function"`` (a function: ``0·f`` as a value is
    the zero function; an evaluation counts as a function only when its
    arguments are typed for its head, an application ``D(x)`` only when
    ``D`` is a degree-0 derivation and ``x`` a function) and ``"vector_field"`` (a vector
    field on M by its TYPE, certified as a derivation or not — ``0·Π♯α``)
    — the simplifier's zero absorption asks every slot for a value and
    ``"operator"`` / ``"vector_field"`` for the operator of an ``Act``.

    * the numeral 0 is the zero of every slot; ``-z`` and a sum of zeros
      (the empty sum included) are zero;
    * a product (in operator position: a composition) with a zero factor is
      zero only when every other factor is DEFINED and the product is TYPED
      for the slot (gate 3 round 12, K-1): in operator position the others
      are ℝ-constants, function coefficients or certified operators; in a
      value slot the others are ℝ-constants and function coefficients
      around at most ONE factor of the slot's type, and with function
      coefficients that factor must be there (``0·h`` is the zero FUNCTION,
      not a section: ``ι_(0·h)``, ``ρ(0·X)`` with X on TM, ``0·⟨α,β⟩``,
      ``0·0^(−1)`` are not zero);
    * a library operator linear in an operand that is the zero of the
      operand's slot (the other operands typed): ρ(0), ι_0, Cartan L_0,
      ι_P for P = 0, [0, Y]_VF, and [0, u]_E among sections (K-3).

    Cancellation (``u − u``) is NOT seen: the test is structural (K-2)."""
    return _zero_kind(e, slot, registry) is not None


_IN_ZERO_TYPING = __import__("contextvars").ContextVar("jacopy_in_zero_typing", default=False)


def _zero_kind(e, slot, reg):
    """``None`` (not a structural zero of ``slot``), ``"numeral"`` (an
    ℝ-zero: the zero of any slot) or ``"typed"``.

    A TYPED zero is THE single zero rule's (K-SAG F25-5 P, from lane Z's
    report): ``0·x`` carries ``x``'s type — kind, degree, bundle — so a node
    the structure reads as a typed zero but THE typing
    (:func:`~jacopy.central.objects.kind.kind_of`) finds ill-typed (a zero of
    the wrong degree or bundle inside it) is no zero: one zero judgment, never
    a second one that ignores the degree."""
    k = _zero_kind_structural(e, slot, reg)
    if k != "typed" or _IN_ZERO_TYPING.get():
        return k
    from jacopy.central.objects.kind import kind_of

    token = _IN_ZERO_TYPING.set(True)
    try:
        typed = kind_of(e, None if reg is _UNKNOWN_REGISTRY else reg)
    except JacoPyError:
        return None
    finally:
        _IN_ZERO_TYPING.reset(token)
    return None if typed.kind == "mismatch" else k


def _zero_kind_structural(e, slot, reg):
    """The structural reading of :func:`_zero_kind` (its recursion)."""
    from jacopy.central.calculus.scalars import is_real_constant

    t = type(e)
    if t is Integer:
        return "numeral" if e.value == 0 else None
    if t is Neg:
        return _zero_kind(e.arg, slot, reg)
    if t is Sum:
        kinds = [_zero_kind(c, slot, reg) for c in e.children]
        if any(k is None for k in kinds):
            return None
        return "typed" if "typed" in kinds else "numeral"
    if _finite_frame_sum(e):
        # Σ_a z over a frame's (finite) index range: a finite sum of zeros
        # when the body is zero as a term with a FREE index a — the
        # structural judgment of the body holds for every value of a, never
        # for a captured one (K-SAG F25G3 K4X-G M-1)
        return _zero_kind(e.body, slot, reg)
    if t is Product and slot == "valued_form":
        # forms · value with a zero factor: the zero valued form when the product is DEFINED and THE typing reads
        # it as a valued form (0·x = 0 in the module; a factor is a zero of its own value slot)
        if not any(_zero_kind(c, s, reg) is not None for c in e.children for s in _VALUE_ZERO_SLOTS):
            return None
        return "typed" if _defined(e, reg) and _typed(e, slot, reg) else None
    if t is Product:
        zeros, typed, coeffs, constants = 0, 0, 0, 0
        for c in e.children:
            k = _zero_kind(c, slot, reg)
            if k is not None:
                zeros += 1
                typed += k == "typed"
            elif is_real_constant(c, reg) and _defined(c, reg):
                constants += 1
            elif _coefficient(c, reg) or (slot not in ("operator", "function") and _function_value(c, reg)):
                coeffs += 1
            elif slot == "operator" and derivation_signature(c, reg) is not None and _typed_operator(c, reg):
                typed += 1
            elif slot != "operator" and _typed(c, slot, reg):
                typed += 1
            else:
                return None  # an undefined / untyped factor (0·0^(−1), 0·⟨α,β⟩, 0·X in a section slot)
        if not zeros:
            return None
        if slot == "operator":
            return "typed" if (typed or coeffs) else "numeral"
        if slot == "function":
            return "typed" if (typed or coeffs) else "numeral"
        if slot == "form" and typed:
            return "typed"  # function coefficients times forms: a form (their graded product)
        if typed > 1:
            return None  # a product of two slot elements is not one
        if typed == 0:
            return "numeral" if coeffs == 0 else None  # 0·h is the zero FUNCTION
        return "typed"
    entry = _zero_operands().get(t)
    if entry is None or not is_library_class(t):
        return None
    operands, slots, valid_in, cond = entry
    valid = valid_in(e, slot, reg) if callable(valid_in) else slot in valid_in
    if not valid or (cond is not None and not cond(e, reg)):
        return None
    ops = operands(e)
    if callable(slots):
        slots = slots(e)
    kinds = [_zero_kind(x, sl, reg) for x, sl in zip(ops, slots)]
    if all(k is None for k in kinds):
        return None
    # the other operands must be elements of their slots ([0, X]_E with X on TM is not a bracket of sections)
    if not all(k is not None or _typed(x, sl, reg) for x, sl, k in zip(ops, slots, kinds)):
        return None
    return "typed"


def _finite_frame_sum(e) -> bool:
    """``e`` is the library :class:`~jacopy.core.indexed_sum.IndexedSum`
    over a frame / coframe index range, or over an explicit range (a tuple
    or a frozenset LISTS its labels, the empty one included): a finite sum.
    A sum over the unrestricted range ``None`` (every label is in it, it is
    not known to be finite: :data:`jacopy.core.index.UNIVERSE`) or an
    opaque object may be a series and is not judged."""
    from jacopy.central.objects.frame import Coframe, Frame, FrameIndex
    from jacopy.core.indexed_sum import IndexedSum

    if type(e) is not IndexedSum or type(e.dummy) is not FrameIndex:
        return False
    return type(e.range_) in (Frame, Coframe, tuple, frozenset)


def _typed_operator(c, reg) -> bool:
    """``c`` is built from table operators, ℝ-constants and function
    coefficients only — no evaluation node such as ⟨α,β⟩ standing as a
    coefficient anywhere in the sums / products / negations / commutators
    around the operators (round 13 K-1: ``0·(⟨α,β⟩·X)`` like ``0·⟨α,β⟩``).
    A table operator's own operands are NOT re-checked here: they are its
    table condition's business (``0·ι_(⟨α,β⟩·X)`` reads like ``ι_(⟨α,β⟩·X)``)."""
    from jacopy.algebra.commutator import Commutator
    from jacopy.central.calculus.scalars import is_real_constant

    t = type(c)
    if t is Neg:
        return _typed_operator(c.arg, reg)
    if t in (Sum, Product):
        return all(is_real_constant(x, reg) or _coefficient(x, reg) or _typed_operator(x, reg) for x in c.children)
    if t is Commutator:
        return _typed_operator(c.a, reg) and _typed_operator(c.b, reg)
    return t in derivation_table() or _zero_kind(c, "operator", reg) is not None


#: "the registry is not known here" (distinct from ``None``, "nothing declared")
_UNKNOWN_REGISTRY = object()


def is_defined(c, registry=_UNKNOWN_REGISTRY) -> bool:
    """THE definedness judgment (K-SAG F25, root 2): ``c`` holds no power
    with a NEGATIVE exponent (an integer or a rational,
    :meth:`~jacopy.core.expr.Power.exponent_class`; ``0^(1/2) = 0`` and
    ``0^0 = 1`` are defined, a symbolic exponent's condition is the gate's)
    of a base that MAY be a zero, anywhere among its EDGES
    (:func:`jacopy.core.fields.edges`: children AND rewritable slots —
    ``ι_(0^(−1)·X)`` hides the undefined value in a slot). ``0^(−1)``,
    ``(0·g)^(−1)``, ``X(1)^(−1)`` are undefined; ``b^0`` is defined for a
    defined ``b`` (``0^0 = 1`` by convention, as the canonical form folds it).

    "May be a zero" (:func:`_maybe_zero`) is an OVER-approximation read
    with the registry: the numeral 0, a product with such a factor, a sum
    of such, a library node with such an edge, an operator on an
    ℝ-constant (``D(c) = 0``), a repeated item under a declared
    alternating symmetry, ``d∘d``. Without a known registry (``registry``
    not given and no proof context, :func:`jacopy.proof.registry_facts.registry_context`)
    the reading is CONSERVATIVE: an operator on any atom may be a zero
    (the atom may be a declared constant). Zeros that only an identity
    reveals (a cancellation not yet carried out, a theorem) are not
    structural and not seen: the canonical form cancels before it folds
    powers (bottom-up), so ``(g − g)^(−1)`` is ``0^(−1)``.

    Every layer that folds an operand on definedness asks this:
    cancellation ``x − x``, ``x^0 = 1``, ``1^e = 1``, the natural
    expansion ``b^0``, the repeated-item zero of a slot symmetry.

    This is the LENIENT test, "not shown UNDEFINED": a power whose
    definedness the judgment does not recognize (``power_domain``
    UNRECOGNIZED: a caller's numeral ``MyInt(0)^(−1)``, a caller's compound
    base) passes it, so a verdict built on it never calls such a value
    undefined. The zero judgment's DROP of an operand by a zero coefficient
    asks the STRICT test :func:`_defined` ("shown DEFINED") instead; both read
    ONE walk, :func:`_definedness` (K-SAG F26 C, KC r4 M-1: the drop test is
    strict, the verdict test is lenient)."""
    if registry is _UNKNOWN_REGISTRY:
        from jacopy.proof.registry_facts import current_context

        ctx = current_context()
        registry = ctx[0] if ctx is not None else _UNKNOWN_REGISTRY
    return _definedness(c, registry, strict=False) != _UNDEFINED


def _defined(c, reg=None) -> bool:
    """The STRICT definedness test, "shown DEFINED": no power anywhere among
    the edges of ``c`` is undefined or of UNRECOGNIZED definedness (the
    judgment's own reading; :func:`_definedness`). ``reg`` a registry,
    ``None`` (nothing declared) or :data:`_UNKNOWN_REGISTRY`. THE zero
    judgment asks it before it lets a zero coefficient absorb a factor
    (:func:`_zero_kind`, :func:`_coefficient`): a factor whose definedness is
    not recognized is never dropped (``0·MyInt(0)^(−1)`` stays; simplify is
    never stronger than prove, whose gate calls it RESIDUAL — K-SAG F26 C,
    KC r4 M-1: UNRECOGNIZED is no definedness)."""
    return _definedness(c, reg, strict=True) == _DEFINED


#: the three answers of :func:`_definedness`, ordered by how bad they are
_DEFINED, _UNRECOGNIZED, _UNDEFINED = 0, 1, 2


def _definedness(c, reg, *, strict: bool, foreign_only: bool = False) -> int:
    """THE definedness walk behind :func:`is_defined` (lenient) and
    :func:`_defined` (strict): :data:`_UNDEFINED` when a power among the
    edges of ``c`` is undefined (or, with no registry known, a negative
    power of a possible zero), else :data:`_UNRECOGNIZED` when one is of
    unrecognized definedness (``power_domain`` UNRECOGNIZED), else
    :data:`_DEFINED`. ``strict`` stops at the first answer that is not
    DEFINED (the strict test needs no more). A caller's subclass of
    :class:`~jacopy.core.expr.Power` is of UNRECOGNIZED definedness, whatever
    its exponent: the judgment's own ``foreign_node`` row (``power_domain``
    reads the library's class only; K-SAG F26 C, KC r5 K-1).

    ``foreign_only`` counts as UNRECOGNIZED only what is so because of
    FOREIGN content (the ``foreign_node`` row: a caller's numeral, compound
    or power); a generic library condition the judgment does not settle (no
    registry, an undeclared symbol, the budget) reads DEFINED there — the
    pilot's bare-API leniency on generic conditions (design section 8). The
    ``1^e`` fold asks it (KC r5 M-1)."""
    from jacopy.core.expr import Power

    worst = _DEFINED
    if isinstance(c, Power) and type(c) is not Power:
        if strict:
            return _UNRECOGNIZED
        worst = _UNRECOGNIZED
    elif type(c) is Power and c.exponent_class() not in ("natural", "zero"):
        # THE definedness judgment of a power (structural mode; one source with the gate and the
        # typing, jacopy.proof.kernel.power_domain): undefined (a negative power of a zero, the even
        # root of a negative numeral, a non-scalar base) or, with no registry known, a negative power
        # of a possible zero — not defined here (K-SAG F25-5 P, F25G4 K2 M-2; F25-6 pilot P1)
        from jacopy.proof.judgment import FULL, STRUCTURAL, Status
        from jacopy.proof.kernel.power_domain import power_domain

        v = power_domain(c, None if reg is _UNKNOWN_REGISTRY else reg, mode=STRUCTURAL)
        if v.code == "maybe_zero_no_registry" and reg is not _UNKNOWN_REGISTRY:
            # a negative power of a STRUCTURALLY possible zero (0^e, e symbolic): THE library's normal form
            # refines it (FULL only refines an UNRECOGNIZED verdict; correction round 3, M-r2: (0^e)^(−1)
            # with e a library zero is 1^(−1), defined). Inside THE zero judgment's own normalization FULL
            # reads structurally, so the base stays a possible zero there (conservative)
            v = power_domain(c, reg, mode=FULL)
        if v.status is Status.UNDEFINED or v.code in ("maybe_zero_no_registry", "mismatched_base"):
            return _UNDEFINED  # (an ill-typed base: no object, as the typing's MISMATCH said before)
        if reg is _UNKNOWN_REGISTRY and c.exponent_class() in ("negative", "negative_root") \
                and _maybe_zero(c.base, reg):
            return _UNDEFINED  # the conservative reading without a registry (the judgment asked with None)
        if v.status is Status.UNRECOGNIZED and (not foreign_only or _foreign_content(c)):
            # not recognized (a caller's numeral or compound base, an untyped base): no definedness
            if strict:
                return _UNRECOGNIZED
            worst = _UNRECOGNIZED
    for x in edges(c):
        if isinstance(x, Expr):
            d = _definedness(x, reg, strict=strict, foreign_only=foreign_only)
            if d == _UNDEFINED or (strict and d == _UNRECOGNIZED):
                return d
            worst = max(worst, d)
    return worst


def _foreign_content(p) -> bool:
    """The library power ``p`` holds FOREIGN content: a node below it that is no library object (THE
    predicate, :func:`jacopy.core.trust.library_rewrite_allowed`, every edge down — a caller's numeral,
    compound or power). Asked of an UNRECOGNIZED verdict only, never derived from its code:
    ``MyNeg(0)^(−1)`` reads ``unknown_base_kind`` as an undeclared symbol's power does, but its base is a
    caller's node."""
    from jacopy.core.trust import library_rewrite_allowed

    return not library_rewrite_allowed(p, deep=True)


def _maybe_zero(e, reg) -> bool:
    """``e`` MAY be a zero (the over-approximation :func:`is_defined`
    reads; module docstring there). ``reg`` a registry, ``None`` or
    :data:`_UNKNOWN_REGISTRY` (conservative)."""
    return _zero_why(e, reg) is not None


def may_be_zero(e, registry=_UNKNOWN_REGISTRY) -> bool:
    """``e`` MAY be a zero by the reading of :func:`is_defined` (the registry:
    the caller's, else the proof context's, else the conservative reading)."""
    if registry is _UNKNOWN_REGISTRY:
        from jacopy.proof.registry_facts import current_context

        ctx = current_context()
        registry = ctx[0] if ctx is not None else _UNKNOWN_REGISTRY
    return _maybe_zero(e, registry)


def zero_reason(e, registry=_UNKNOWN_REGISTRY) -> Optional[str]:
    """WHY ``e`` IS a zero by the structural reading of :func:`is_defined`
    (the numeral 0, a zero factor, a library node linear in a zero edge, an
    operator on an ℝ-constant, ``d∘d``, a repeated item under an
    antisymmetry, a repeated vector of nested interiors ``ι_X ι_X ω``, a
    value THE typing decides is zero), or ``None`` — also ``None`` when it
    only MAY be one (the conservative reading without a known registry: an
    operator on an atom that may be a constant). THE reason a goal holding
    the inverse of ``e`` is INVALID (K-SAG F25-4 T5, the inverse-definedness
    rule of 2026-10-29)."""
    if registry is _UNKNOWN_REGISTRY:
        from jacopy.proof.registry_facts import current_context

        ctx = current_context()
        registry = ctx[0] if ctx is not None else _UNKNOWN_REGISTRY
    why = _zero_why(e, registry)
    if why is None or why[1] is False:
        return None
    return why[0]


def _zero_why(e, reg):
    """``(reason, certain)`` when ``e`` may be a zero (:func:`_maybe_zero`),
    else ``None``; ``certain`` is False only for the conservative reading
    without a known registry."""
    from jacopy.algebra.derivation import Act
    from jacopy.core.expr import Power

    t = type(e)
    if t is Integer:
        return ("the numeral 0", True) if e.value == 0 else None
    if t is Rational:
        return ("the numeral 0", True) if e == Integer(0) else None
    if t is Neg:
        return _zero_why(e.arg, reg)
    if t is Sum:
        whys = [_zero_why(x, reg) for x in e.children]  # the empty sum is 0
        if any(w is None for w in whys):
            return None
        return ("a sum of zeros", all(w[1] for w in whys))
    if t is Product:
        whys = [w for w in (_zero_why(x, reg) for x in e.children) if w is not None]
        if not whys:
            return None
        certain = [w for w in whys if w[1]]
        return (f"a zero factor ({(certain or whys)[0][0]})", bool(certain))
    if t is Power:
        cls = e.exponent_class()
        if cls == "natural":
            return _zero_why(e.base, reg)
        if cls == "root":
            # 0^(p/q) = 0 (a real root of a zero, K-SAG F25-5 P, F25G4 K2 M-2)
            why = _zero_why(e.base, reg)
            return None if why is None else (f"a real root of a zero ({why[0]})", why[1])
        if cls in ("symbolic", "irrational"):
            # 0^e = 0 only for e > 0 (the gate's recorded condition): MAY be a zero
            why = _zero_why(e.base, reg)
            return None if why is None else (f"a symbolic power of a zero ({why[0]})", False)
        return None  # b^0 = 1, or not a zero (undefined at worst: is_defined's business)
    from jacopy.core.trust import library_twin

    # a caller's compound of an arithmetic family whose LIBRARY content is a zero — its library twin
    # is one by this structural reading or, with a registry known, by THE library's normal form —
    # MAY be a zero, never CERTAINLY (its value is not inherited): no "nonzero" condition is recorded
    # for its inverse, the goal stays RESIDUAL; one rule for every family (MySum(f, −f),
    # MyProduct(0, f), MyNeg(0), MyPower(f − f, 2); K-SAG F26 C, KC r3 K-2, lead decision: a record
    # never contradicts the library's own zero)
    twin = library_twin(e)
    if twin is not None:
        why = _zero_why(twin, reg)
        if why is not None:
            return (f"its library content is a zero ({why[0]})", False)
        if reg is not _UNKNOWN_REGISTRY:
            from jacopy.proof.result import library_reading  # noqa: WPS433 - THE normal form sits above

            r = library_reading(twin, reg)
            if r.kind == "exact" and r.value == 0:
                return ("its library content's normal form is 0", False)
    every = tuple(edges(e))
    own = [(i, x) for i, x in enumerate(every) if isinstance(x, Expr)]
    whys = [(i, w) for i, w in ((i, _zero_why(x, reg)) for i, x in own) if w is not None]
    if whys:
        # a zero FOR CERTAIN only where the node is the library's own (THE predicate
        # jacopy.core.trust.library_node: a caller's subclass may mean anything) and LINEAR in
        # that operand: THE table _zero_operands (its hand rows and the classes' linear-edge
        # declarations: an evaluation, a pairing, a partial evaluation, the Hodge star in its
        # FORM only, …; K-SAG F26 K5-c), or the two multilinear library nodes outside the table
        # (the wedge, an operator of the library acting). A zero in an edge the node is NOT
        # linear in (the Hodge star's metric: ⋆_0 is undefined) leaves only MAY. Anything else
        # over a zero operand only MAY be a zero (the cautious side of definedness; K-SAG F26 C,
        # K3a K-2: "every library operation is linear" was said of caller nodes and of nodes not
        # linear in that operand)
        from jacopy.algebra.derivation import Act
        from jacopy.core.trust import library_node
        from jacopy.core.wedge import Wedge

        linear = (False,) * len(every)  # per edge: is the node linear in it?
        if library_node(e):
            flags = _zero_operands().linear_flags(e, every)
            if flags is not None:
                linear = flags
            elif t is Wedge or (t is Act and library_node(e.op)):
                linear = (True,) * len(every)
        sure = [w for i, w in whys if w[1] and linear[i]]
        if sure and all(linear[i] for i, _ in whys):
            return (f"linear in a zero operand ({sure[0][0]})", True)
        return (f"a node over a zero operand ({whys[0][1][0]})", False)
    from jacopy.core.trust import library_node as _library_node

    # a caller's operator (``MyLie_X``, ``MyInterior``) states no value of the library's: the
    # ℝ-constant and repeated-interior zeros are the library operator's (KC M-4)
    if t is Act and _library_node(e.op):
        arg = e.arg
        if reg is _UNKNOWN_REGISTRY:
            if arg.is_atom:
                return ("an operator on an atom that may be a constant", False)  # D(c) = 0
        else:
            from jacopy.central.calculus.scalars import is_real_constant

            if is_real_constant(arg, reg):
                return ("an operator on an ℝ-constant", True)  # D(c) = 0
        from jacopy.central.calculus.bracket_calculus import ExteriorDerivative

        if type(e.op) is ExteriorDerivative and type(arg) is Act and type(arg.op) is ExteriorDerivative:
            # a zero for certain only for the de Rham d of TM (d² = 0); another
            # calculus' d∘d MAY be one (the cautious side of definedness) — d² = 0
            # needs its Jacobi identity, not read here
            from jacopy.central.objects.kind import _of_tm_calculus

            return ("d∘d of the de Rham differential", _of_tm_calculus(e.op) and _of_tm_calculus(arg.op))
        if _repeated_interior(e, reg):
            return ("a repeated vector of nested interior products (ι_X ι_X ω = 0)", True)
    if own:
        from jacopy.core.symmetry import symmetry_of
        from jacopy.core.order import structural_key

        try:
            view = symmetry_of(e, None if reg is _UNKNOWN_REGISTRY else reg)
        except JacoPyError:
            view = None
        from jacopy.core.wedge import Wedge

        if view is not None and type(e) is Wedge:
            # the alternation zero of a wedge is THE order judgment's (K-SAG F26-O r3, K1 r3
            # M-1): only an odd exponent of two copies brought together (``α_n ∧ α_n`` and
            # ``w ∧ w`` of an even w are no zero)
            from jacopy.algorithms.symmetry_canon import ZERO
            from jacopy.central.calculus.scalars import order_sorted_factors

            r = order_sorted_factors(view.items, view.symmetry, view.parities,
                                     None if reg is _UNKNOWN_REGISTRY else reg, admit_zero=False)
            if r == ZERO:
                return ("a repeated item under an antisymmetry", True)
        elif view is not None and view.symmetry.kind != "symmetric":
            keys = [structural_key(x) for x in view.items]
            if len(set(keys)) != len(keys):
                return ("a repeated item under an antisymmetry", True)
    if reg is not _UNKNOWN_REGISTRY:
        from jacopy.central.objects.kind import kind_of

        try:
            if kind_of(e, reg).kind == "zero":
                return ("THE typing decides it is zero", True)  # ι_X f, ι_0 α, a form above the top degree
        except JacoPyError:
            return None
    return None


def _repeated_interior(e, reg) -> bool:
    """``ι_{X_1} … ι_{X_k} ω`` (nested :class:`~jacopy.central.objects.interior.Interior`
    applications) of a FORM ω (an alternating one: a form or a valued form —
    ``ι_X ι_X g = g(X, X)`` of a metric is no zero) with a vector repeated:
    zero by the alternation of ω."""
    from jacopy.algebra.derivation import Act
    from jacopy.central.objects.interior import Interior
    from jacopy.central.objects.kind import kind_of
    from jacopy.core.order import structural_key

    keys = []
    while type(e) is Act and type(e.op) is Interior:
        keys.append(structural_key(e.op.vector))
        e = e.arg
    if len(keys) < 2 or len(set(keys)) == len(keys):
        return False
    try:
        return kind_of(e, None if reg is _UNKNOWN_REGISTRY else reg).kind in ("form", "valued_form")
    except JacoPyError:
        return False


def _coefficient(c, reg) -> bool:
    """A function coefficient: a library function ATOM (not an evaluation
    like ⟨α,β⟩, whose kind is not checked: migration register, lane D),
    ℝ-constants, and their sums / negatives / products / numeral powers — a
    non-natural numeral power of a coefficient is a function where it is
    DEFINED (THE Power typing, K-SAG F25-5 P: ``h^(−1)`` of a function; not
    ``0^(−1)``, not ``X(1)^(−1)`` without a registry)."""
    from jacopy.central.calculus.scalars import is_real_constant
    from jacopy.core.expr import Power

    t = type(c)
    if is_real_constant(c, reg):
        return _defined(c, reg)
    if t in (Sum, Product):
        return all(_coefficient(x, reg) for x in c.children)
    if t is Neg:
        return _coefficient(c.arg, reg)
    if t is Power:
        v = c.exponent_value()
        if v is None or v == 0 or not _coefficient(c.base, reg):
            return False
        if v >= 1 and v.denominator == 1:
            return True
        # a non-natural power: of a MONOMIAL base only (no sum, which may cancel to
        # 0 — (1 − 1)^(−1), (g − g)^(−1) are the inverse of zero: a structural
        # reading never decides a cancellation), and where defined
        return _monomial(c.base) and _defined(c, reg)
    return isinstance(c, Atom) and _is_function(c, reg)


def _monomial(c) -> bool:
    """``c`` has no sum anywhere (atoms, numerals, products, negations,
    powers): it cannot cancel to zero."""
    from jacopy.core.expr import Power

    t = type(c)
    if t is Sum:
        return False
    if t in (Product, Neg, Power):
        return all(_monomial(x) for x in c.children)
    return True


def _typed(c, slot, reg) -> bool:
    """``c`` is (structurally) an element of ``slot``. A slot is a name of
    :data:`TYPED_SLOTS` or ``(name, bundle)``: the element is moreover
    of that bundle (``("section", E.bundle)``: a section of E, not of
    another bundle — ``[X, 0]_E`` needs ``X ∈ Γ(E)``)."""
    from jacopy.central.objects.kind import kind_of
    from jacopy.core.multi_eval import MultiEval
    from jacopy.core.pairing import Pairing
    from jacopy.core.trust import is_tangent_bundle

    if isinstance(slot, tuple):
        name, bundle = slot
        return _typed(c, name, reg) and _of_bundle(c, bundle, reg)
    if slot == "any":
        # an operand whose slot the rule does not declare: a typed value of SOME slot
        return any(_typed(c, s, reg) for s in TYPED_SLOTS)
    if slot == "operator":
        # an operator by THE derivation judgment, built from typed parts; or a
        # library LINEAR operator (kind "operator": ι_P, a sharp, …) whose
        # parameter slots are typed; or a vector field acting by its type
        try:
            if derivation_signature(c, reg) is not None and _typed_operator(c, reg):
                return True
        except JacoPyError:
            return False
        if is_library_class(type(c)):
            from jacopy.central.objects.kind import kind_of
            from jacopy.core.fields import slots_of

            try:
                k = kind_of(c, reg)
            except JacoPyError:
                return False
            if k.kind == "operator" and type(c) is not Product:
                # a parametric LINEAR operator (ι_P, a sharp, …); a composition
                # X·Y (kind operator by the ordered product typing) is no
                # element of the operator slot here — its zero 0·(X·Y) is the
                # zero OPERATOR only where an Act applies it (K-SAG F25-R item
                # 12, kept under the F25G product typing)
                return all(_typed(x, "any", reg) for x in slots_of(c))
        return _typed(c, "vector_field", reg)
    if slot == "valued_form":
        # a valued form is a PRODUCT (forms · value): THE typing reads it as a whole
        try:
            return kind_of(c, reg).kind == "valued_form"
        except JacoPyError:
            return False
    t = type(c)
    if t is Neg:
        return _typed(c.arg, slot, reg)
    if t is Sum:
        return bool(c.children) and all(_typed(x, slot, reg) for x in c.children)
    if t is Product:
        # function values (C∞(M)) multiply every slot's elements
        rest = [x for x in c.children if not _function_value(x, reg)]
        if slot == "function":
            return bool(c.children) and not rest
        if slot == "form" and len(rest) > 1:
            return all(_typed(x, "form", reg) for x in rest)  # the graded product of forms
        return len(rest) == 1 and _typed(rest[0], slot, reg)
    if _zero_kind(c, slot, reg) is not None:
        return True
    if slot in ("tangent", "vector_field"):
        # ONE vector-field judgment (K-SAG F25, K2 S-6): the closed
        # allowlist with the reviewed grant conditions — never a class's
        # kind alone (π♯α of a 3-vector is not a vector field)
        return is_tangent_vector_field(c, reg)
    if t in (Pairing, MultiEval):
        # an evaluation by the kinds of its head and arguments
        # (kind_of alone calls every evaluation a function)
        value = _evaluation_value(c, reg)
        if value is None:
            return False
        if slot == "function":
            return value == ("function", 0)
        if slot in ("form", "multivector", "tensor"):
            return value[0] == slot and value[1] > 0
        return False
    if slot == "function":
        # function atoms and their algebra, or an application D(x)
        return _coefficient(c, reg) or _typed_application(c, reg)
    # THE typing (kind_of) for every class: a caller's class by its OWN
    # statement (kind.user_declared_kind, recorded), else by the library class
    # it subclasses — one answer with kind_of and the prove gate, never a
    # library attribute it inherits read as the caller's "declaration"
    # (K-SAG F25G K2 K-2, K3 S-2)
    try:
        k = kind_of(c, reg)
    except JacoPyError:
        return False
    if slot == "vector":
        return k.kind == "vector"
    if slot == "tensor":
        return k.kind == "tensor"
    if slot == "section":
        return k.kind == "vector" and k.bundle is not None and not is_tangent_bundle(k.bundle)
    if slot == "multivector":
        return k.kind == "multivector"
    if slot == "form":
        return k.kind == "form" and k.degree != 0
    return False


def _typed_application(c, reg) -> bool:
    """``D(x)`` is a FUNCTION by its typing: ``D`` is an operator whose
    action is declared — a derivation of degree 0 by the one derivation
    judgment (:func:`derivation_signature`: a tangent vector field, ``h·X``,
    ``ρ(u)``, ``L_X``, their sums and ℝ-multiples, a class-granted vector
    field …), on functions or on forms — built from table operators,
    ℝ-constants and function coefficients only (:func:`_typed_operator`: no
    evaluation such as ⟨α,β⟩ standing as a coefficient, whose kind is not
    checked), applied to a value typed for the ``"function"`` slot. A
    degree-0 derivation maps C∞(M) to C∞(M) (on forms: a 0-form to a
    0-form). Any other operator — undeclared, of another degree, a section
    of a bundle other than TM, a composition — leaves the application
    untyped (conservative)."""
    from jacopy.algebra.derivation import Act

    if type(c) is not Act:
        return False
    if _typed(c.op, "vector_field", reg) and _typed(c.arg, "function", reg):
        return True  # a vector field on M by its TYPE (Π♯α, a sharp image) maps C∞(M) to C∞(M)
    try:
        sig = derivation_signature(c.op, reg)
    except JacoPyError:
        return False
    if sig is None or sig == ZERO_SIGNATURE:
        return False
    degree, domain = sig
    if not (type(degree) is int and degree == 0 and domain in ("functions", "forms")):
        return False
    return _typed_operator(c.op, reg) and _typed(c.arg, "function", reg)


def _typed_evaluation(c, reg) -> bool:
    """A full evaluation: a FUNCTION by its typing (:func:`_evaluation_value`)."""
    return _evaluation_value(c, reg) == ("function", 0)


def _evaluation_value(c, reg):
    """The value of an evaluation by THE typing (:func:`~jacopy.central.objects.kind.kind_of`,
    which types ``⟨α, X⟩`` and ``h(a₁, …, a_k)`` from their head and
    arguments — kind, degree, arity and bundle; K-SAG F25: one source):
    ``(kind, degree)`` with kind ``"function"`` / ``"form"`` /
    ``"multivector"`` / ``"tensor"``, or ``None`` (ill-typed or unknown:
    not a value)."""
    from jacopy.central.objects.kind import kind_of

    try:
        k = kind_of(c, reg)
    except JacoPyError:
        return None
    if k.kind == "function":
        return ("function", 0)
    if k.kind in ("form", "multivector") and k.concrete_degree is not None:
        return (k.kind, k.concrete_degree)
    if k.kind == "tensor" and k.signature:
        return ("tensor", sum(k.signature))
    return None


def _function_value(x, reg) -> bool:
    """``x`` is a function value (an element of C∞(M) by its typing): THE
    ``"function"`` slot of the judgment."""
    return _typed(x, "function", reg)


def _of_bundle(c, bundle, reg) -> bool:
    """Every typed element of ``c`` lives in ``bundle`` (a numeral zero
    lives in every bundle)."""
    from jacopy.central.objects.kind import kind_of

    t = type(c)
    if t is Integer:
        return c.value == 0
    if t is Neg:
        return _of_bundle(c.arg, bundle, reg)
    if t is Sum:
        return all(_of_bundle(x, bundle, reg) for x in c.children)
    if t is Product:
        rest = [x for x in c.children if not _function_value(x, reg) and not (type(x) is Integer and x.value == 0)]
        return all(_of_bundle(x, bundle, reg) for x in rest)
    try:
        k = kind_of(c, reg)
    except JacoPyError:
        return False
    return k.bundle is not None and _same_bundle_typing(k.bundle, bundle)


#: the slot names the typed judgment answers (a slot may also be
#: ``(name, bundle)``); ``"vector"``: a vector of any bundle
TYPED_SLOTS = ZERO_SLOTS + ("vector",)


def zero_by_linearity(zero, slot, others=(), registry=None) -> bool:
    """THE multilinear zero (K-SAG MERGE2): a map LINEAR in the operand
    ``zero`` vanishes when ``zero`` is a structural zero of its ``slot``
    (:func:`structurally_zero`; the numeral 0 is the zero of every slot)
    and every other operand ``(x, its slot)`` in ``others`` — which the
    rewrite drops — is TYPED for its slot by the same judgment
    (:func:`_typed`: ``[X, 0]_E`` needs ``X`` a section of E, ``⟨0, X⟩`` a
    vector ``X``). A slot is a :data:`TYPED_SLOTS` name or ``(name,
    bundle)``, or ``"any"`` for an operand whose slot the rule does not
    declare (a typed value of some slot). Unknown typing: not zero
    (conservative). Every rule that
    rewrites a node with a zero operand to 0 asks this (the ratchet
    ``tests/test_contract_zero_drop.py``)."""
    reg = registry
    if reg is None:
        from jacopy.proof.registry_facts import current_context

        ctx = current_context()
        reg = ctx[0] if ctx is not None else None
    if not _is_zero_of(zero, slot, reg):
        return False
    return all(_is_zero_of(x, s, reg) or _typed(x, s, reg) for x, s in others)


def typed_value(x, slot, registry=None) -> bool:
    """``x`` is TYPED for ``slot`` by THE slot typing of the zero judgment
    (:func:`_typed`; a slot name of :data:`TYPED_SLOTS`, ``"any"`` or
    ``(name, bundle)``): what a rule that DROPS ``x`` must know (``ι_X f
    = 0`` drops ``f``: ``f`` a function — not ``0^(−1)``, not ``0·⟨α,β⟩``)."""
    reg = registry
    if reg is None:
        from jacopy.proof.registry_facts import current_context

        ctx = current_context()
        reg = ctx[0] if ctx is not None else None
    return _typed(x, slot, reg)


def typed_node(expr, registry=None) -> bool:
    """Is ``expr`` TYPED by THE typing (:func:`~jacopy.central.objects.kind.kind_of`:
    a known kind — not unknown, not a mismatch)? What a rule that rewrites a
    whole evaluation node to 0 must know besides the zero slot (``ω(0, f)``
    is not an evaluation). ``registry`` ``None``: the proof context's."""
    from jacopy.central.objects.kind import kind_of

    reg = registry
    if reg is None:
        from jacopy.proof.registry_facts import current_context

        ctx = current_context()
        reg = ctx[0] if ctx is not None else None
    try:
        return kind_of(expr, reg).known
    except JacoPyError:
        return False


def typed_site(expr, registry=None) -> bool:
    """THE positive-typing question of a rule (K-SAG F25G, lane T item 1): is
    the site ``expr`` SHOWN to be of a type — its :func:`~jacopy.central.objects.kind.kind_of`
    known (not unknown, not a mismatch) and so is every edge (child and slot,
    :func:`jacopy.core.fields.edges`) the rule reads? A rule fires only on a
    typed site: an operand of unknown kind (an undeclared symbol, a
    composition in a vector slot, a value of an opaque calculus) neither
    "fits" nor fires the rule. ``registry`` ``None``: the proof context's."""
    from jacopy.central.objects.kind import kind_of

    reg = registry
    if reg is None:
        from jacopy.proof.registry_facts import current_context

        ctx = current_context()
        reg = ctx[0] if ctx is not None else None
    try:
        return _shown(expr, reg) and all(_shown(x, reg) for x in edges(expr) if isinstance(x, Expr))
    except JacoPyError:
        return False


def _shown(x, reg) -> bool:
    """``x`` has a SHOWN type: its :func:`~jacopy.central.objects.kind.kind_of`
    is known — THE prove gate's reading (:func:`jacopy.proof.result.untyped_goal`).
    An undeclared symbol, a symbol declaring only a slot symmetry, a caller's
    structure that declares no output kind, an undefined value or a known
    mismatch is no shown type (K-SAG F25-T4: decision D5 retired, no value
    is "opaque")."""
    from jacopy.central.objects.kind import kind_of

    return kind_of(x, reg).known


def multilinear_zero(operands, registry=None, slots=None) -> bool:
    """A map multilinear in ``operands`` with a NUMERAL 0 among them is 0
    by :func:`zero_by_linearity`: the other operands typed for their
    ``slots`` (default ``"any"`` each — a typed value of some slot)."""
    operands = tuple(operands)
    slots = tuple(slots) if slots is not None else ("any",) * len(operands)
    for i, x in enumerate(operands):
        if type(x) is Integer and x.value == 0:
            others = tuple((y, slots[j]) for j, y in enumerate(operands) if j != i)
            return zero_by_linearity(x, slots[i], others, registry)
    return False


def zero_node(expr, registry=None) -> bool:
    """A library node of the zero table (:func:`_zero_operands`) with a zero
    operand and every other operand typed for its slot is THE zero of the
    node's slot (``[0, u]_E`` with ``u`` a section, ``g(u, 0)``, ``L(0, u,
    v)``): the multilinear zero of a rule that rewrites the NODE, read from
    the same table as :func:`structurally_zero`."""
    reg = registry
    if reg is None:
        from jacopy.proof.registry_facts import current_context

        ctx = current_context()
        reg = ctx[0] if ctx is not None else None
    entry = _zero_operands().get(type(expr))
    if entry is None:
        return False
    # a row typed by THE typing (_typed_as: a declared row) is asked in every zero slot
    slots = ZERO_SLOTS if callable(entry[2]) else entry[2]
    return any(_zero_kind(expr, s, reg) is not None for s in slots)


def _is_zero_of(x, slot, reg) -> bool:
    if isinstance(slot, tuple):
        return _zero_kind(x, slot[0], reg) is not None and _of_bundle(x, slot[1], reg)
    if slot == "vector":
        return any(_zero_kind(x, s, reg) is not None for s in ("section", "vector_field", "tangent"))
    if slot == "any":
        return any(_zero_kind(x, s, reg) is not None for s in ZERO_SLOTS)
    return _zero_kind(x, slot, reg) is not None


class _ZeroTable:
    """THE zero table (:func:`_zero_operands`): library class -> (its linear
    operands, their slots, the slots the node is an element of, an extra
    condition). Its rows are the HAND rows (:attr:`hand`: the bundle and
    tangent conditions of ρ, ι_X, [X, Y]_VF, [u, v]_E, …) and, for a library
    class without one, the row its ``linear_edges`` declaration gives
    (:func:`_declared_row`; K-SAG F26 K5-c; a LIBRARY class's only, as every
    class grant of the kernel: a caller's subclass declares nothing). One
    reader for every caller: the structural zero (the simplifier's zero
    absorption, every engine and the engineless ``prove``), :func:`zero_node`
    and the definedness judgment's certain zero (:func:`_zero_why`)."""

    __slots__ = ("hand", "_declared")

    def __init__(self, hand):
        self.hand = hand
        self._declared = {}

    def get(self, cls, default=None):
        row = self.hand.get(cls)
        if row is not None:
            return row
        if getattr(cls, "linear_edges", None) is None:
            return default
        if cls not in self._declared:
            if not is_library_class(cls):
                return default  # a caller's class (a subclass of a declared one) declares nothing; not cached
            self._declared[cls] = _declared_row(cls)
        row = self._declared[cls]
        return default if row is None else row

    def __getitem__(self, cls):
        row = self.get(cls)
        if row is None:
            raise JacoPyValueError(f"{getattr(cls, '__name__', cls)!s} has no row in the zero table")
        return row

    def __contains__(self, cls):
        return self.get(cls) is not None

    def linear_flags(self, node, every):
        """Per edge of ``node`` (``every``: :func:`~jacopy.core.fields.edges`):
        is the node linear in it? ``None`` without a row. A declared row
        answers by edge POSITION (two equal zeros in a linear and a
        non-linear edge stay apart); a hand row by its operands."""
        cls = type(node)
        row = self.get(cls)
        if row is None:
            return None
        if cls not in self.hand:
            named, rest = _declared_pairs(getattr(cls, "linear_edges"))
            return tuple(i in named or rest is not None for i in range(len(every)))
        try:
            ops = tuple(row[0](node))
        except Exception as exc:  # noqa: BLE001 - an operand accessor that fails grants nothing
            if caller_interrupt(exc):
                raise  # the caller's interrupt passes (K-SAG F26 package follow-up round 2, item 2)
            return (False,) * len(every)
        return tuple(any(x is y for y in ops) for x in every)


#: the slot names a ``linear_edges`` declaration may give an edge, beside ``(name, "TM")``
_DECLARED_SLOTS = ("any",) + ZERO_SLOTS + ("vector",)


def _declared_pairs(decl):
    """``linear_edges`` read as ``({edge index: slot}, slot of every other edge or None)``; ``None`` when the
    declaration is malformed (it grants nothing)."""
    from jacopy.central.objects.bundle import TM

    if type(decl) is not tuple or not decl:
        return None
    named, rest = {}, None
    for pair in decl:
        if type(pair) is not tuple or len(pair) != 2:
            return None
        edge, slot = pair
        if type(slot) is tuple:
            if len(slot) != 2 or slot[0] not in ZERO_SLOTS or slot[1] != "TM":
                return None
            slot = (slot[0], TM)
        elif slot not in _DECLARED_SLOTS:
            return None
        if edge == "*" and rest is None:
            rest = slot
        elif type(edge) is int and edge >= 0 and edge not in named:
            named[edge] = slot
        else:
            return None
    return named, rest


def _declared_row(cls):
    """The zero-table row of a library class's ``linear_edges``, or ``None``.

    ``linear_edges`` is a tuple of ``(edge, slot)``: ``edge`` an index into
    :func:`jacopy.core.fields.edges` (children, then slots) or ``"*"`` (every
    edge no index names: the arguments of an n-ary node), ``slot`` the slot
    the operand is typed for where THE typing alone is not enough — ``"any"``
    (the typing decides), a slot name, or ``(name, "TM")`` (of the tangent
    bundle: ``[0, μ_E]_π`` with an E-form is no Koszul bracket of TM forms).
    Only the LINEAR edges are declared. The row: the declared edges are the
    operands, each zero in some slot; the node's own slot is THE typing's
    (:func:`_typed_as`: a mismatch is no zero); every non-zero operand is typed
    for its declared slot; and every edge the node is NOT linear in (the Hodge
    star's metric: ``⋆_0`` is undefined) is a DEFINED value that is not even
    possibly a zero."""
    if not is_library_class(cls):
        return None
    pairs = _declared_pairs(getattr(cls, "linear_edges", None))
    if pairs is None:
        return None
    named, rest = pairs

    def split(n):
        """``(linear (edge, slot) pairs, the other edges)``, by edge position."""
        lin, other = [], []
        for i, x in enumerate(edges(n)):
            if i in named or rest is not None:
                lin.append((x, named[i] if i in named else rest))
            else:
                other.append(x)
        return lin, other

    def operands(n):
        return tuple(x for x, _ in split(n)[0])

    def slots(n):
        return ("any",) * len(split(n)[0])

    def cond(n, reg=None):
        lin, other = split(n)
        for x, slot in lin:
            if slot != "any" and not (type(x) is Integer and x.value == 0) and not _typed(x, slot, reg):
                return False
        known = _UNKNOWN_REGISTRY if reg is None else reg
        return all(_defined(x, reg) and _zero_why(x, known) is None for x in other)

    if rest == "any" and all(slot == "any" for slot in named.values()):
        return (operands, slots, _typed_as, None)  # every edge linear, the typing decides each slot
    return (operands, slots, _typed_as, cond)


def _zero_operands():
    """THE zero table (:class:`_ZeroTable`): the hand rows and the rows of
    the classes' linear-edge declarations."""
    return _zero_table()


@_functools.cache
def _zero_table():
    return _ZeroTable(_hand_zero_operands())


def _hand_zero_operands():
    """Library class -> (its linear operands, their slots, the slots the
    node is an element of, an extra condition). With one operand the zero
    of its slot (and the others typed) the node IS zero: ρ(0), ι_0, L_0
    (Cartan), ι_P for P = 0, [0, Y]_VF, [0, u]_E."""
    from jacopy.algebra.lie_bracket_vf import LieBracketVF
    from jacopy.central.algebroid.context import AlgebroidBracket, AnchoredVF, EMetric, LocalityOperator
    from jacopy.central.calculus.bracket_calculus import LieDerivative
    from jacopy.central.objects.interior import Interior
    from jacopy.central.objects.multivector_interior import MultivectorInterior

    from jacopy.algebra.commutator import Commutator
    from jacopy.brackets.base import BracketApply
    from jacopy.central.objects.musical import Flat, Sharp
    from jacopy.central.objects.tilde_interior import TildeInterior
    from jacopy.core.tensor_product import TensorProduct
    from jacopy.packages.poisson.core import SharpVF

    op = ("operator",)
    # THE single zero rule (K-SAG F25-5 Z): a node LINEAR in an operand (a
    # theorem of the node, never of an inverse or a power) whose TYPE THE
    # typing computes (kind_of: known, of the slot asked) is the zero of that
    # slot when the operand is a zero; the typing comes first, so a zero of a
    # foreign bundle or of a wrong degree (π♯(0·μ_E), π♯(0·w)) is no zero
    any_ = lambda n: ("any",) * len(n.children)  # noqa: E731 - one slot per factor
    return {
        SharpVF: (lambda n: (n.alpha,), ("any",), _typed_as, None),  # π♯ is linear in its form
        TildeInterior: (lambda n: (n.form,), ("any",), _typed_as, None),  # ι̃_ω is linear in ω
        Flat: (lambda n: (n.metric,), ("any",), _typed_as, None),  # g♭ is linear in its carrier g
        Sharp: (lambda n: (n.bivector,), ("any",), _typed_as, None),  # π♯ is linear in its carrier π
        TensorProduct: (lambda n: tuple(n.children), any_, _typed_as, None),  # multilinear in each factor
        Commutator: (lambda n: (n.a, n.b), ("any", "any"), _typed_as, None),  # [A, B] = AB ∓ BA: bilinear
        # a LIBRARY bracket is bilinear (a caller's bracket object states nothing here)
        BracketApply: (lambda n: (n.a, n.b), ("any", "any"), _typed_as,
                       lambda n, reg=None: is_library_class(type(n.bracket))),
        AnchoredVF: (lambda n: (n.section,), ("section",), ("operator", "tangent"), _anchored_section_ok),
        Interior: (lambda n: (n.vector,), ("tangent",), op, None),
        LieDerivative: (lambda n: (n.vector,), ("tangent",), op, lambda n, reg=None: _cartan(n)),
        MultivectorInterior: (lambda n: (n.multivector,), ("multivector",), op, None),
        LieBracketVF: (lambda n: (n.X, n.Y), ("tangent", "tangent"), ("operator", "tangent"), None),
        AlgebroidBracket: (lambda n: (n.u, n.v), ("section", "section"), ("section",), _sections_of_node),
        # K-SAG MERGE2: the multilinear zero of the rule families reads THIS table
        EMetric: (lambda n: (n.u, n.v), ("section", "section"), ("function",), _sections_of_node),
        LocalityOperator: (lambda n: tuple(n.rewritable_slots), ("form", "section", "section"), ("section",), _sections_of_node),
    }


def _typed_as(e, slot, reg) -> bool:
    """The zero table's typing condition of a node typed by THE typing
    (:func:`~jacopy.central.objects.kind.kind_of`): its kind is known — no
    mismatch, nothing unknown — and is an element of ``slot``."""
    from jacopy.central.objects.kind import _as_vector, kind_of
    from jacopy.core.trust import is_tangent_bundle

    try:
        k = _as_vector(kind_of(e, reg))
    except JacoPyError:
        return False
    if not k.known:
        return False
    if k.kind == "zero" or slot == "any":
        return True
    tangent = k.kind == "vector" and (k.bundle is None or is_tangent_bundle(k.bundle))
    if slot == "operator":
        return k.kind == "operator" or tangent
    if slot in ("tangent", "vector_field"):
        return tangent
    if slot == "section":
        return k.kind == "vector" and k.bundle is not None and not is_tangent_bundle(k.bundle)
    if slot == "multivector":
        return k.kind in ("multivector", "vector")
    return k.kind == slot  # "form", "function"


def is_zero_operator(op, registry=None) -> bool:
    """``op`` is the zero operator by structure (:func:`structurally_zero`)."""
    return structurally_zero(op, registry, "operator")


def derivation_signature(op: Expr, registry=None):
    """``(degree, domain)`` when ``op`` is structurally a DERIVATION, else
    ``None``. Closed rules (default-reject):

    * a table atom (:func:`derivation_table`) meeting its condition;
    * a library atom whose class declares ``acts_as_tangent_vector_field``
      (degree 0 on functions, as :func:`is_tangent_vector_field` reads it);
    * the zero operator (:data:`ZERO_SIGNATURE`, compatible with all);
    * ``-D`` and ``c·D`` (ℝ-constant ``c``): the signature of ``D``;
    * ``D₁ + … + Dₙ``: only when every non-zero summand has the SAME
      degree — a sum of different degrees (d + L_X) is not a derivation
      on inhomogeneous elements (review S-9); the domain is "forms" only
      when every summand acts on forms;
    * the graded commutator ``[A, B]`` of two table atoms (or their
      negatives / numeric multiples) acting on the SAME domain: degree
      ``a + b`` on that domain; operands on different domains (K-55) and
      a commutator of composites (its sign is not checkable in the model,
      K-45) are refused.

    Anything else — a bare symbol, a composition, a power (∂²), a second
    order contraction — is ``None``."""
    from jacopy.algebra.commutator import Commutator
    from jacopy.central.calculus.scalars import is_real_constant

    if is_zero_operator(op, registry):
        return ZERO_SIGNATURE
    entry = derivation_table().get(type(op))
    if entry is not None:
        cond, degree, domain, _ = entry
        if not (is_library_class(type(op)) and bool(cond(op, registry))):
            return None
        return (degree(op) if callable(degree) else degree, domain)
    if isinstance(op, Atom) and _granted(op, "acts_as_tangent_vector_field", registry):
        # a library atom DECLARED a tangent vector field by its class (the
        # same grant :func:`is_tangent_vector_field` reads): a derivation of
        # C∞(M) — one source for both readings (K-SAG lane A, J-002)
        return (0, "functions")
    if type(op) is Neg:
        return derivation_signature(op.arg, registry)
    if type(op) is Product:
        ops = [c for c in op.children if not is_real_constant(c, registry)]
        if len(ops) == 1:
            return derivation_signature(ops[0], registry)  # ℝ-constants commute: c·D = D∘c
        # h·X (function coefficient LEFT of a vector field): a vector field, a
        # derivation of C∞(M) on the FUNCTIONS domain (gate 3 K-2; order: S-1)
        if is_tangent_vector_field(op, registry):
            return (0, "functions")
        # f·D for any derivation D: f a COMMUTING degree-0 function symbol to
        # the LEFT (f·D(ab) = f·D(a)·b ± a·f·D(b) needs f central); the
        # commutation with the ALGEBRA's elements is checked where the
        # algebra is known (generators_validity). K-SAG A, gate 3 K-2: the
        # one source of "is a derivation" for agreement on generators.
        field = scaled_operator(op, registry)
        if field is not None:
            coeffs = [c for c in op.children if c is not field and not is_real_constant(c, registry)]
            if all(commuting_function(c, registry) for c in coeffs):
                return derivation_signature(field, registry)
        return None
    if type(op) is Sum:
        sigs = [derivation_signature(c, registry) for c in op.children]
        if any(sg is None for sg in sigs):
            return None
        from jacopy.central.objects.kind import kind_of  # noqa: WPS433

        if kind_of(op, registry).kind == "mismatch":
            # ONE judgment with the prove gate (F25G4 K3a K-2): a sum THE typing
            # refuses (L_X + Y, an operator beside a vector field) is no
            # derivation. A TYPED zero summand has its value's type (the one
            # zero rule, F25-5 Z/P): 0·X + 0·d is a vector beside an operator,
            # refused like X + d; only the numeral 0 is the zero of any slot
            # (MERGE-F25-6, one answer with structurally_zero)
            return None
        real = [sg for sg in sigs if sg != ZERO_SIGNATURE]
        if not real:
            return ZERO_SIGNATURE
        if len({sg[0] for sg in real}) != 1:
            return None
        return (real[0][0], "forms" if all(sg[1] == "forms" for sg in real) else "functions")
    if type(op) is Commutator:
        # operands: table atoms (or their negatives / ℝ-multiples) only — a
        # commutator of sums is not certified (the model cannot sample it,
        # so its sign is not checked: default-reject, review K-45)
        a0, b0 = derivation_signature(op.a, registry), derivation_signature(op.b, registry)
        if ZERO_SIGNATURE in (a0, b0) and None not in (a0, b0):
            return ZERO_SIGNATURE  # [D, 0] = 0, as in a Sum (gate 3 K-2)
        if not (_plain_operand(op.a, registry) and _plain_operand(op.b, registry)):
            return None
        a, b = a0, b0
        if a is None or b is None:
            return None
        if a == ZERO_SIGNATURE or b == ZERO_SIGNATURE:
            return ZERO_SIGNATURE
        if a[1] != b[1]:
            # a forms-domain and a functions-domain operand ([d, X] with X a
            # vector field): the domains do not agree and the model cannot
            # sample the composite — refused (review K-55)
            return None
        return (a[0] + b[0], a[1])
    return None


def _plain_operand(op, registry=None) -> bool:
    from jacopy.central.calculus.scalars import is_real_constant

    while type(op) in (Neg, Product):
        if type(op) is Neg:
            op = op.arg
        else:
            # ℝ-constant coefficients: numerals and registry-certified
            # constants (gate 3 K-2: [c·d, ι_X] with c Scalar)
            rest = [c for c in op.children if not is_real_constant(c, registry)]
            if len(rest) != 1:
                return False
            op = rest[0]
    return type(op) in derivation_table()


def compatible_signatures(a, b):
    """The common signature of two derivations an equality relates, or
    ``None`` when they differ in degree (their difference is no
    derivation)."""
    if a is None or b is None:
        return None
    if a == ZERO_SIGNATURE:
        return b
    if b == ZERO_SIGNATURE:
        return a
    if a[0] != b[0]:
        return None
    return (a[0], "forms" if a[1] == b[1] == "forms" else "functions")


def is_derivation_operator(op: Expr, registry=None) -> bool:
    """``derivation_signature(op) is not None``."""
    return derivation_signature(op, registry) is not None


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
    LIBRARY pairing class that is non-degenerate BY DEFINITION
    (``definitionally_nondegenerate = True``). No guess otherwise."""
    from jacopy.core.properties import NonDegenerate

    if _granted(pairing, "definitionally_nondegenerate", registry):
        return f"{type(pairing).__name__} is non-degenerate by definition"
    if registry is not None and registry.get(pairing, NonDegenerate) is not None:
        return f"{pairing!r} is declared NonDegenerate"
    return None


def nondegeneracy_conditions(pairing: Expr, cert, *, bundle, avoid: Iterable[Expr], registry=None) -> Tuple[str, ...]:
    """``⟨X, w⟩ = 0`` for the generic section ``w`` ⇒ ``X = 0``: every
    failed precondition (``()`` when sound)."""
    reasons = []
    if not is_certificate(cert):
        return ("the probe carries no GenericProbe certificate",)
    if cert.sort != "section":
        reasons.append("the certificate is not a section probe")
    elif bundle is not None and (not _same_bundle_id(cert.bundle, bundle)):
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


def _multilinear_classes():
    """THE table of nodes whose every edge is an ℝ-(multi)linear slot —
    replacing an edge by ``a + εb`` gives a polynomial in ε:

    * ``Sum``, ``Neg`` (linear), ``Product`` (multilinear), ``Wedge``,
      ``TensorProduct`` (multilinear over ℝ);
    * ``Act`` (operator application: linear in the operator, and in the
      argument — every JacoPy operator is ℝ-linear, the convention
      ``product_rule`` / the engine distribute by; ASSUMED, and therefore
      granted only when the operator head is a library class);
    * ``Pairing``, ``MultiEval`` (evaluation is multilinear);
    * ``EMetric`` (bilinear), ``AlgebroidBracket`` (ℝ-bilinear),
      ``AnchoredVF`` (ρ linear), ``Interior`` (ι_X ω bilinear).

    ``Power`` is handled apart (polynomial only with a natural-number
    exponent the probes do not occur in). Library classes may join with
    ``real_linear_edges = True``; a caller's class may not (it would
    grant a kernel fact unrecorded)."""
    from jacopy.algebra.derivation import Act
    from jacopy.central.algebroid.context import AlgebroidBracket, AnchoredVF, EMetric
    from jacopy.central.objects.interior import Interior
    from jacopy.core.multi_eval import MultiEval
    from jacopy.core.pairing import Pairing
    from jacopy.core.tensor_product import TensorProduct
    from jacopy.core.wedge import Wedge

    return (Sum, Neg, Product, Wedge, TensorProduct, Act, Pairing, MultiEval, EMetric, AlgebroidBracket, AnchoredVF, Interior)


def _real_linear_node(node: Expr) -> bool:
    if type(node) in _multilinear_classes():  # exact type: a subclass may redefine the operation
        from jacopy.algebra.derivation import Act

        if type(node) is Act:
            # ℝ-linearity of Act in its argument is the JacoPy operator
            # contract (the engine distributes Act over sums): it is assumed
            # for LIBRARY operator heads only — a caller's operator class
            # could be non-linear (gate 3 K-6)
            return is_library_class(type(node.op))
        return True
    return _granted(node, "real_linear_edges")


def polynomial_in(expr: Expr, atoms: Iterable[Expr]) -> bool:
    """Syntactic check of (P3): every occurrence of ``atoms`` in ``expr``
    is reached through ℝ-(multi)linear slots only (the table
    :func:`_multilinear_classes`) or through the base of a natural-number
    power, so ε ↦ expr(x + εx′, …)(p) is a real polynomial. A subtree
    free of the atoms is unconstrained. Occurrence is decided on the
    identity graph (a probe hidden in a reference or payload counts)."""
    from jacopy.core.expr import Power

    targets = tuple(atoms)

    def mentions(e: Expr) -> bool:
        return any(n == t for n in iter_identity_nodes(e) for t in targets)

    def ok(e: Expr) -> bool:
        if any(e == t for t in targets) or not mentions(e):
            return True
        if isinstance(e, Power) and type(e) is Power:
            exp = e.exp
            return isinstance(exp, Integer) and exp.value >= 0 and not mentions(exp) and ok(e.base)
        if not _real_linear_node(e):
            return False
        # an occurrence hidden outside the edges (reference / payload) is not a linear slot
        own = edges(e)
        for x in identity_neighbours(e):
            if mentions(x) and not any(x is y for y in own):
                return False
        return all(ok(c) for c in own)

    return ok(expr)


def generic_pairing_factor_cancel_licences(owner) -> tuple:
    """The declarations the cancellation USES, for the producer to record
    as the step's requirements (``declared`` entries): today the owner's
    ``positive-rank``. (The E-metric's non-degeneracy is definitional,
    [MC Def 3.1], and assumes nothing.)"""
    from jacopy.proof.declarations import Licence

    return (Licence(owner, POSITIVE_RANK),)


def generic_pairing_factor_cancel_conditions(
    factor: Expr,
    remainder: Expr,
    *,
    owner,
    certificates,
    avoid: Iterable[Expr],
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
    u, v = factor.u, factor.v
    try:
        own = owner.metric(u, v)  # the owner's OWN pairing (algebroid and metric name)
    except Exception as exc:  # noqa: BLE001 - not an algebroid with a fibre metric
        if caller_interrupt(exc):
            raise  # the caller's interrupt passes (K-SAG F26 package follow-up round 2, item 2)
        own = None
    if own is None or factor != own:
        reasons.append(f"the factor {factor!r} is not the E-metric of {owner!r}")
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
        if c.sort != "section" or (not _same_bundle_id(c.bundle, getattr(owner, "bundle", None))):
            reasons.append(f"{slot!r} is not certified as a section of {getattr(owner, 'bundle', None)!r}")
        reasons.extend(f"{slot!r}: {r}" for r in recheck(c, avoid=tuple(avoid), registry=registry))
        # a DIFFERENT atom spelled like the probe inside Z (or the factor) is a
        # name clash too, not only one in ``avoid`` (gate 3 K-8; K1-10)
        name = atom_name(slot)
        if name is not None:
            clash = [n for e in (remainder, factor) for n in iter_identity_nodes(e)
                     if n.is_atom and n != slot and atom_name(n) == name]
            if clash:
                reasons.append(f"{slot!r}: its name {name!r} is also used by {clash[0]!r} in the claim")
    if not polynomial_in(remainder, (u, v)):
        reasons.append(f"{remainder!r} is not ℝ-polynomial in {u!r}, {v!r} (they occur under a non-linear slot)")
    if nondegeneracy_source(factor, registry) is None:
        reasons.append(f"nothing declares {factor!r} non-degenerate")
    try:
        ranked = declares(owner, POSITIVE_RANK)
    except Exception as exc:  # noqa: BLE001 - a structure without declarations licenses nothing
        if caller_interrupt(exc):
            raise  # the caller's interrupt passes (K-SAG F26 package follow-up round 2, item 2)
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
    "ZERO_SIGNATURE",
    "is_zero_operator",
    "is_defined",
    "structurally_zero",
    "zero_by_linearity",
    "zero_node",
    "multilinear_zero",
    "typed_value",
    "typed_node",
    "typed_site",
    "TYPED_SLOTS",
    "compatible_signatures",
    "derivation_signature",
    "derivation_table",
    "is_derivation_operator",
    "non_derivation_table",
    "is_library_class",
    "is_tangent_vector_field",
    "scaled_operator",
    "nondegeneracy_conditions",
    "nondegeneracy_source",
    "recheck",
    "require_generic_function",
    "require_generic_section",
    "section_probe_conditions",
]
