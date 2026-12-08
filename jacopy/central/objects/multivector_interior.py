"""
Interior product by a MULTIVECTOR — the primitive the
exceptional twist needs [unpublished manuscript (in preparation),
manuscript Eqs. (4.13)-(4.14): labels unverified. Not
arXiv:2409.11973, whose (4.13)/(4.14) are the calculus linearity and
Jacobi-compatibility conditions]:

    ι_P : Λ^q T*M → Λ^{q−p} T*M,   P ∈ Λ^p TM,

defined on decomposable multivectors by

    ι_{X₁∧…∧X_p} := ι_{X_p} ∘ ⋯ ∘ ι_{X₁}

and extended C∞-linearly. PARTIAL contraction — the result is a
form, not a vector — which is what distinguishes it from the Nambu
sharp (full contraction). On an ATOMIC multivector the operator is
inert (honest-fail policy: nothing to expand into); its semantics
come from two definitional rules:

* :class:`MultivectorInteriorLinearityDefinition` — tensoriality in
  the multivector slot (sums, negations, zeros, scalar factors);
* :class:`MultivectorInteriorDecomposableDefinition` — the
  decomposable case unfolds into the iterated ordinary interior.

With this node the
``Π₃ ⊛ Π₃`` bundle map of the exceptional Ψ_Π twist is buildable
(``(Π₃⊛Π₃)(ω₅) = ½ Π₃(ι_{Π₃} ω₅)``, see
:mod:`jacopy.packages.drinfeld.examples`)."""

from __future__ import annotations

from typing import Any, Optional

from jacopy.algebra.derivation import Act, Derivation, degree_of
from jacopy.bibliography import cite
from jacopy.core.expr import Expr, Integer, Neg, Product, Sum
from jacopy.core.registry import PropertyRegistry
from jacopy.core.symbolic_degree import Degree
from jacopy.core.wedge import Wedge
from jacopy.errors import JacoPyValueError
from jacopy.proof.expansion import Definition


def _multivector_degree(P: Expr, registry: Optional[PropertyRegistry] = None) -> Degree:
    """The multivector degree of ``P`` — the single exterior-degree
    contract :func:`jacopy.algebra.grading.exterior_degree`, raised to
    a :class:`ValueError` when it is unknown.
    ``f·Π₃`` grades like ``Π₃`` when ``f`` is a declared function of
    ``registry``; an undeclared symbol is NOT assumed to be a scalar
    coefficient."""
    from jacopy.algebra.grading import is_unknown

    deg = _known_multivector_degree(P, registry)
    if is_unknown(deg):
        raise JacoPyValueError(
            f"multivector degree of {P!r} is unknown; declare its scalar "
            "factors in a registry and pass registry=..."
        )
    return deg


def _known_multivector_degree(P: Expr, registry: Optional[PropertyRegistry] = None):
    """THE exterior degree of ``P`` (:func:`jacopy.algebra.grading.exterior_degree`).

    A zero OPERATOR (``0·(X·Y)``, ``0·P·Q``: kind ``operator``, a zero) is
    no multivector and has no multivector degree to read — the merged
    tree built ``ι_{0·(X·Y)}`` with the made-up ``p = 0`` (K-SAG F25-R
    item 12). It gets a SYMBOLIC degree of its own, ``|P|``: the node
    exists (no exception), its typing is unknown (``kind_of`` types ι only
    by a multivector), no sign is ever decided by it, and nothing closes
    on it. The NUMERAL zero keeps the library's convention ``ι_0`` (degree
    0; the zero operator, ``ι_0 x = 0`` by THE multilinear zero)."""
    from jacopy.algebra.grading import exterior_degree
    from jacopy.central.objects.kind import kind_of

    k = kind_of(P, registry)
    if k.zero and k.kind not in ("vector", "multivector", "function"):
        return Degree.var(f"|{P._repr_inner()}|")
    return exterior_degree(P, registry)


class MultivectorInterior(Derivation):
    """``ι_P`` — interior product by the multivector ``P``; a graded
    derivation-slot operator of degree ``−p``.

    The node is a VALUE: it carries no evaluation context (J-008). The
    multivector degree ``p`` is part of its identity data, stored
    explicitly (as a Hodge star stores its dimension):

    * ``MultivectorInterior(P)`` derives ``p`` from ``P`` without a
      registry (a wedge of vectors, a p-vector atom, ``3·Π``) and
      raises :class:`ValueError` when it cannot;
    * ``MultivectorInterior(P, multivector_degree=p)`` states it; it is
      checked against ``P`` whenever ``P``'s degree is known without a
      registry;
    * :meth:`of` computes it ONCE in a registry (``f·Π₃`` grades like
      ``Π₃`` when ``f`` is a declared function there).

    Every rebuild (:meth:`with_slots`, substitution) keeps ``p``; the
    display name is presentation only (K1-16).
    """

    __slots__ = ("_multivector",)

    #: Parametric operator: (p, P) is the identity, the name only displays it (K1-16).
    display_name_is_identity = False

    #: ``ι_P ω`` fills ω's leading slots: alternating iff ω is
    #: (:func:`~jacopy.core.multi_eval.admits_alternation`).
    alternating_values = "inherit"

    def __init__(
        self,
        P: Expr,
        *,
        name: Optional[str] = None,
        multivector_degree=None,
    ) -> None:
        from jacopy.algebra.grading import is_unknown
        from jacopy.core.symbolic_degree import as_degree

        if not isinstance(P, Expr):
            raise TypeError(
                "MultivectorInterior requires an Expr multivector"
            )
        known = _known_multivector_degree(P, None)
        if multivector_degree is None:
            if is_unknown(known):
                raise JacoPyValueError(
                    f"multivector degree of {P!r} is unknown without a registry; pass "
                    "multivector_degree=... or build it with MultivectorInterior.of(P, registry)"
                )
            k = known
        else:
            from jacopy.algebra.grading import exterior_degree

            k = as_degree(multivector_degree)
            known = exterior_degree(P, None)  # only a READ degree can contradict a stated one
            # the NUMERAL 0 is the zero of EVERY degree: a stated degree is never
            # contradicted by it (a rebuild ι_{0·P2} → ι_0 keeps p = 2; K-SAG F25G K3 M-1)
            numeral_zero = type(P) is Integer and P.value == 0
            if not is_unknown(known) and known != k and not numeral_zero:
                raise JacoPyValueError(
                    f"multivector_degree={k!r} contradicts the degree {known!r} of {P!r}"
                )
        super().__init__("ι", degree=Degree.const(0) - k)
        self._init_display(name, f"ι_{P._repr_inner()}")
        self._multivector = P

    @classmethod
    def of(
        cls,
        P: Expr,
        registry: Optional[PropertyRegistry] = None,
        *,
        name: Optional[str] = None,
    ) -> "MultivectorInterior":
        """``ι_P`` with the multivector degree of ``P`` read ONCE in
        ``registry`` (the registry is not stored)."""
        return cls(P, name=name, multivector_degree=_multivector_degree(P, registry))

    #: NOT a derivation: ι_P for a p-vector is a COMPOSITION of p
    #: odd derivations — Leibniz-splitting it over products is
    #: unsound (the engine's graded Leibniz must skip it; scalar
    #: factors still pull out via C∞-linearity).
    leibniz = False

    @property
    def multivector(self) -> Expr:
        return self._multivector

    @property
    def multivector_degree(self) -> Degree:
        """``p`` (the node's degree is ``−p``)."""
        return Degree.const(0) - self._degree

    #: ``ι_P α`` IS ``⟨α, P⟩``: the multivector is written AFTER the form operand
    written_before_operand = ()

    @property
    def rewritable_slots(self):
        return (self._multivector,)

    def with_slots(self, P: Expr) -> "MultivectorInterior":
        from jacopy.core.fields import rebuilt_as  # noqa: WPS433 - THE class-keeping rebuild

        from jacopy.core.fields import rebuilt_display_name

        return rebuilt_as(self, MultivectorInterior(
            P, name=rebuilt_display_name(self, (P,)), multivector_degree=self.multivector_degree
        ))

    def _key(self) -> Any:
        return (self._degree, self._multivector)


class MultivectorInteriorLinearityDefinition(Definition):
    """Tensoriality of ``ι_P`` in the MULTIVECTOR slot:
    ``ι_{f·P + Q} = f·ι_P + ι_Q`` (Act level). Along a 0-VECTOR ``f`` (a
    function, ``multivector_degree`` 0) the contraction is the multiplication:
    ``ι_f x = f·x``."""

    name = "multivector interior linearity: ι_{fP+Q} = f·ι_P + ι_Q"
    anchor = Act

    def __init__(
        self, registry: Optional[PropertyRegistry] = None
    ) -> None:
        self._registry = registry

    def _pieces(self, P: Expr, x: Expr):
        """The multivector pieces a split produces (each must keep the
        operator's degree), or ``None`` when ``P`` does not split."""
        if isinstance(P, Sum):
            return tuple(P.children)
        if isinstance(P, Neg):
            return (P.arg,)
        if isinstance(P, Product) and len(P.children) >= 2:
            split = self._split(P, x)
            return None if split is None else (split[1],)
        return None

    def _split(self, P: Expr, x: Expr):
        # THE pull-out (a zero stays): the factor pulled out of the multivector slot passes the
        # contracted argument (``ι_{f·P} x``: x is evaluated on f·P, argument first)
        from jacopy.central.calculus.scalars import scalar_split

        return scalar_split(P, self._registry, passes=(x,), anywhere=True)

    def _homogeneous(self, op: "MultivectorInterior", pieces) -> bool:
        # every piece has the operator's multivector degree (read in the
        # rule's registry); an inhomogeneous or ungradable piece leaves
        # the node inert
        from jacopy.central.objects.kind import own_degree  # noqa: WPS433 - THE degree judge (F26-T T0.0 r1 K-2)

        p = own_degree(op, mode="raw", attr="multivector_degree")
        for c in pieces:
            try:
                if _multivector_degree(c, self._registry) != p:
                    return False
            except ValueError:
                return False
        return True

    def _zero_vector(self, op: "MultivectorInterior") -> bool:
        """``op`` contracts along a 0-vector: a FUNCTION by THE typing at the
        node's stated degree 0 (K-SAG F25G4 T2a M-1)."""
        from jacopy.central.objects.kind import kind_of, own_degree  # noqa: WPS433
        from jacopy.core.symbolic_degree import Degree  # noqa: WPS433

        return own_degree(op, mode="raw", attr="multivector_degree") == Degree.const(0) \
            and kind_of(op.multivector, self._registry).kind == "function"

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr, getattr(self, "_registry", getattr(self, "_r", None)))

    def _matches_shape(self, expr: Expr) -> bool:
        if not (isinstance(expr, Act) and isinstance(expr.op, MultivectorInterior)):
            return False
        if expr.op.multivector == Integer(0):
            # ι_0 x = 0 drops x: THE multilinear zero (x typed; K-SAG MERGE2)
            from jacopy.proof.kernel.extensionality import zero_by_linearity

            return zero_by_linearity(expr.op.multivector, "multivector", ((expr.arg, "any"),), self._registry)
        if self._zero_vector(expr.op):
            return True
        pieces = self._pieces(expr.op.multivector, expr.arg)
        return pieces is not None and self._homogeneous(expr.op, pieces)

    def requirements(self, expr: Expr):
        """A factor pulled out of the multivector slot may move, commutes
        with the factors of the slot written before it, and passes the
        contracted argument (``ι_{f·P} x`` is the evaluation of ``x`` on
        ``f·P``, argument first: THE written order of an evaluation; K-SAG
        F26-KO r4 M-2, r5 item 1). A sum, a negation, the zero and the
        0-vector case (``ι_f x = f·x``: ``f`` stays in front) move nothing."""
        from jacopy.central.calculus.scalars import pull_requirements

        if not (isinstance(expr, Act) and isinstance(expr.op, MultivectorInterior)):
            return ()
        P = expr.op.multivector
        if P == Integer(0) or self._zero_vector(expr.op) or not (isinstance(P, Product) and len(P.children) >= 2):
            return ()
        split = self._split(P, expr.arg)
        if split is None:
            return ()
        scalar = split[0]
        pulled = list(scalar.children) if isinstance(scalar, Product) and scalar not in P.children else [scalar]
        return pull_requirements(P, pulled, registry=self._registry, passes=(expr.arg,), module=True)

    def rewrite(self, expr: Expr) -> Expr:
        op = expr.op
        P = op.multivector
        x = expr.arg
        if P == Integer(0):
            return Integer(0)
        if self._zero_vector(op):
            return Product(P, x)  # ι_f x = f·x along a 0-vector
        if isinstance(P, Sum):
            return Sum(*(Act(op.with_slots(c), x) for c in P.children))
        if isinstance(P, Neg):
            return Neg(Act(op.with_slots(P.arg), x))
        scalar, core = self._split(P, x)
        return Product(scalar, Act(op.with_slots(core), x))


class MultivectorInteriorDecomposableDefinition(Definition):
    """The DECOMPOSABLE case [unpublished manuscript (in preparation),
    manuscript Eq. (4.13); unverified]:
    ``ι_{X₁∧…∧X_p}(ω) → ι_{X_p}(⋯ ι_{X₁}(ω) ⋯)`` — nested ordinary
    interiors (rightmost factor contracts first). Fires when every
    wedge factor is a wedge-degree-1 vector.

    Source: Marle (2008), Sect. 4.2.3(iv)–(vi), with an order/sign
    note: Marle uses i(P₁∧…∧P_p) = i(P₁)∘…∘i(P_p); JacoPy uses the
    reverse order, differing by (−1)^{p(p−1)/2}."""

    source = cite(
        "Marle2008",
        "Sect. 4.2.3(iv)–(vi)",
        note=(
            "Marle uses i(P₁∧…∧P_p) = i(P₁)∘…∘i(P_p); JacoPy uses the reverse order, "
            "differing by (−1)^{p(p−1)/2}"
        ),
    )

    name = (
        "multivector interior on decomposables: "
        "ι_{X₁∧…∧X_p} = ι_{X_p} ∘ ⋯ ∘ ι_{X₁}"
    )
    anchor = Act

    def _vectors(self, P: Expr):
        if not (
            isinstance(P, Wedge) and len(P.children) >= 2
        ):
            return None
        from jacopy.central.objects.kind import kind_of  # noqa: WPS433
        from jacopy.proof.registry_facts import current_context  # noqa: WPS433

        ctx = current_context()
        reg = ctx[0] if ctx is not None else None
        for c in P.children:
            # a vector by THE typing (kind_of reads a caller's own statement
            # through core.trust; one source, K-SAG F25G T1 R-4)
            if kind_of(c, reg).kind != "vector":
                return None
        return P.children

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr)

    def _matches_shape(self, expr: Expr) -> bool:
        return (
            isinstance(expr, Act)
            and isinstance(expr.op, MultivectorInterior)
            and self._vectors(expr.op.multivector) is not None
        )

    def rewrite(self, expr: Expr) -> Expr:
        from jacopy.central.objects.interior import Interior

        vectors = self._vectors(expr.op.multivector)
        out = expr.arg
        for X in vectors:  # X₁ first (innermost)
            out = Act(Interior(X), out)
        return out


def _permutation_sign(perm) -> int:
    sign = 1
    seq = list(perm)
    for i in range(len(seq)):
        for j in range(i + 1, len(seq)):
            if seq[i] > seq[j]:
                sign = -sign
    return sign


def _one_form_factors(w: Expr, registry) -> Optional[list]:
    """The 1-form factors of a decomposable wedge (``None`` unless
    every factor is determinably of degree 1)."""
    if not isinstance(w, Wedge):
        return None
    for c in w.children:
        try:
            if degree_of(c, registry) != Degree.const(1):
                return None
        except ValueError:
            return None
    return list(w.children)


class MultivectorInteriorDecomposableFormDefinition(Definition):
    """The interior product of ANY p-vector (atomic included) with a
    DECOMPOSABLE q-form of 1-forms, ``q ≥ p ≥ 2`` — the component
    face of the partial contraction:

        ι_P(α₁∧…∧α_q) → Σ_{|I|=p} sgn(I, Iᶜ) · P(α_I) · α_{Iᶜ}

    summing over the p-element index sets ``I`` (in increasing
    order), with the shuffle sign of ``(I, Iᶜ)``, ``P(α_I)`` the
    alternating covector evaluation of ``P`` and ``α_{Iᶜ}`` the
    wedge of the remaining factors (a scalar for ``q = p``). The
    sign convention is the one forced by
    :class:`MultivectorInteriorDecomposableDefinition` (``ι_{X₁∧…∧X_p}
    = ι_{X_p}∘⋯∘ι_{X₁}``): the two routes agree mechanically on every
    ``(p, q)`` tested (``tests/test_multivector_interior_forms.py``).
    This is the rule that evaluates ``ι_{Π₃}`` on a basis 5-form — the
    manuscript Eq. (4.13) ↔ ⊛ component bridge (unpublished
    manuscript (in preparation); unverified label)."""

    name = (
        "multivector interior on a decomposable form: "
        "ι_P(α₁∧…∧α_q) = Σ_I sgn(I,Iᶜ) P(α_I) α_{Iᶜ}"
    )
    anchor = Act

    def __init__(
        self, registry: Optional[PropertyRegistry] = None
    ) -> None:
        self._registry = registry

    def _data(self, expr: Expr):
        if not (
            isinstance(expr, Act)
            and isinstance(expr.op, MultivectorInterior)
        ):
            return None
        P = expr.op.multivector
        from jacopy.central.objects.kind import own_degree  # noqa: WPS433 - THE degree judge (F26-T T0.0 r1 K-2)

        p = own_degree(expr.op, mode="raw", attr="multivector_degree").as_int()  # the node's own identity data (J-008)
        if p is None or p < 2:
            return None  # p = 1 is the ordinary interior's territory
        from jacopy.central.objects.kind import kind_of

        if kind_of(P, self._registry).kind != "multivector":
            return None  # P = α∧β is a FORM, not a p-vector (T2a K8)
        factors = _one_form_factors(expr.arg, self._registry)
        if factors is None or len(factors) < p:
            return None
        return P, p, factors

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr, getattr(self, "_registry", getattr(self, "_r", None)))

    def _matches_shape(self, expr: Expr) -> bool:
        return self._data(expr) is not None

    def rewrite(self, expr: Expr) -> Expr:
        from itertools import combinations

        from jacopy.core.multi_eval import MultiEval

        P, p, factors = self._data(expr)
        q = len(factors)
        terms = []
        for I in combinations(range(q), p):
            rest = [k for k in range(q) if k not in I]
            sign = _permutation_sign(list(I) + rest)
            coeff = MultiEval(
                P,
                *(factors[i] for i in I),
                alternating=True,
                slot_kind="covector",
            )
            if not rest:
                term = coeff
            elif len(rest) == 1:
                term = Product(coeff, factors[rest[0]])
            else:
                term = Product(
                    coeff, Wedge(*(factors[k] for k in rest))
                )
            terms.append(term if sign > 0 else Neg(term))
        return Sum(*terms) if len(terms) > 1 else terms[0]


class MultivectorWedgeEvalDefinition(Definition):
    """A DECOMPOSABLE multivector evaluated on covectors — the
    determinant convention mirroring the wedge-of-forms evaluation:

        (X₁∧…∧X_p)(α₁,…,α_p) → Σ_σ sgn(σ) Π_i ⟨α_i, X_{σ(i)}⟩

    (fires when every wedge factor is a wedge-degree-1 vector and the
    arity matches)."""

    name = (
        "multivector evaluation: (X₁∧…∧X_p)(α₁,…,α_p) = det⟨α_i, X_j⟩"
    )
    anchor = None  # MultiEval (set in __init__)

    def __init__(self) -> None:
        from jacopy.core.multi_eval import MultiEval

        self.anchor = MultiEval

    def _vectors(self, expr: Expr):
        from jacopy.core.multi_eval import MultiEval

        if not (
            isinstance(expr, MultiEval)
            and isinstance(expr.head, Wedge)
            and expr.slot_kind == "covector"
        ):
            return None
        vectors = list(expr.head.children)
        from jacopy.central.objects.kind import kind_of as _kind_of  # noqa: WPS433
        from jacopy.proof.registry_facts import current_context as _ctx  # noqa: WPS433

        _c = _ctx()
        for c in vectors:
            # a vector by THE typing (one source, K-SAG F25G T1 R-4)
            if _kind_of(c, _c[0] if _c is not None else None).kind != "vector":
                return None
        if expr.arity != len(vectors):
            return None
        from jacopy.central.objects.kind import kind_of
        from jacopy.proof.registry_facts import current_context

        ctx = current_context()
        reg = ctx[0] if ctx is not None else None
        for a in expr.args:
            k = kind_of(a, reg)
            if not (k.kind == "form" and k.concrete_degree == 1):
                return None  # each covector slot holds a 1-form (T2a K8: (X∧Y)(f, g))
        return vectors

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr)

    def _matches_shape(self, expr: Expr) -> bool:
        return self._vectors(expr) is not None

    def rewrite(self, expr: Expr) -> Expr:
        from itertools import permutations

        from jacopy.core.pairing import Pairing

        vectors = self._vectors(expr)
        alphas = list(expr.args)
        n = len(vectors)
        terms = []
        for perm in permutations(range(n)):
            t = Product(
                *(Pairing(alphas[i], vectors[perm[i]]) for i in range(n))
            )
            terms.append(
                t if _permutation_sign(perm) > 0 else Neg(t)
            )
        return Sum(*terms)
