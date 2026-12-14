"""
The Schouten-Nijenhuis bracket ``[·,·]_SN`` of multivector fields.

**Canonical definition (decomposable formula, JacoPy sign convention).**
In the shifted grading ``s(A) = m(A) − 1`` (``m`` = multivector
degree: functions 0, vector fields 1, ``X ∧ Y`` 2, …) the bracket is
fixed by four base cases and wedge-Leibniz recursion:

    [X, Y]_SN   = [X, Y]_Lie,          [f, g]_SN = 0,
    [X, f]_SN   = X(f),                [f, X]_SN = −X(f),
    [X∧Y, Z]_SN = X ∧ [Y,Z] + (−1)^{s(Z)·m(Y)} [X,Z] ∧ Y,
    [Z, X∧Y]_SN = [Z,X] ∧ Y + (−1)^{s(Z)·m(X)} X ∧ [Z,Y],

with the Gerstenhaber-Leibniz exponent mixing the SHIFTED degree of
the outer operand and the UNSHIFTED degree of the passed-over factor
(the s·s variant agrees on all-vector operands but breaks the
alternation of ``[X∧Y, f]``).

Unfolding the recursion reproduces the closed double-sum decomposable
formula ``Σ_{i,j} (−1)^{i+j} [X_i, Y_j] ∧ …``. The graded
antisymmetry ``[A,B] = −(−1)^{s(A)s(B)}[B,A]``, the graded Jacobi
identity and the ``∧``-Leibniz property are **theorems**.

Multivector wedges are :class:`~jacopy.core.wedge.Wedge` nodes of
vector fields (the Wedge lift: ``|X∧Y| = 2``); the Wedge representation keeps
multivectors in the same node family as forms.

``m`` is computed structurally (:func:`multivector_degree`); the
bracket node itself is a foundation
:class:`~jacopy.brackets.base.BracketApply` under the singleton
:data:`SN`. The engine rule :class:`SNExpansionDefinition` performs
the definitional expansion; unsupported shapes (symbolic degree,
opaque higher atoms like a bare Poisson bivector) stay inert — the
Poisson layer reasons about those symbolically.
"""

from __future__ import annotations

from typing import Optional

from jacopy.algebra.derivation import Act, degree_of
from jacopy.brackets.base import BracketApply, GradedBracket
from jacopy.core.expr import Expr, Integer, Neg, Product, Sum
from jacopy.core.registry import PropertyRegistry
from jacopy.core.symbolic_degree import Degree
from jacopy.core.wedge import Wedge
from jacopy.proof.chain import ProofChain
from jacopy.proof.expansion import Definition
from jacopy.proof.strategies import ExpandAndSimplify
from jacopy.central.calculus.scalars import is_scalar_function, scalar_split
from jacopy.central.objects.multivector import PVector
from jacopy.central.tangent.lie_bracket import lie_bracket
from jacopy.proof.result import ProofResult, prove as _kernel_prove, prover


class SchoutenBracket(GradedBracket):
    """``[·,·]_SN`` — degree 0 in the shifted grading, graded
    antisymmetric, graded Leibniz, graded Jacobi (the latter three as
    theorem obligations, not axioms)."""

    def __init__(self) -> None:
        super().__init__(
            "[·,·]_SN",
            degree=0,
            is_graded_antisymmetric=True,
            satisfies_leibniz=True,
            satisfies_graded_jacobi=True,
        )

    def expand(
        self,
        a: Expr,
        b: Expr,
        registry: Optional[PropertyRegistry] = None,
    ) -> Expr:
        """Definitional expansion; unsupported shapes stay opaque."""
        out = _sn_expand(a, b, registry)
        return out if out is not None else BracketApply(self, a, b)

    def apply_degree(
        self,
        a: Expr,
        b: Expr,
        registry: Optional[PropertyRegistry] = None,
    ) -> Degree:
        """``m([a, b]_SN) = m(a) + m(b) − 1`` in the MULTIVECTOR
        grading (the operator-grading default
        |a|+|b|+deg would report m([π,π]) = 4 instead of 3, because a
        vector field's operator degree is 0 while its multivector
        degree is 1)."""
        m_a = multivector_degree(a, registry)
        m_b = multivector_degree(b, registry)
        if m_a is None or m_b is None:
            raise ValueError(
                "SN bracket degree needs determinable multivector "
                f"degrees; got {a!r}, {b!r}"
            )
        return Degree.const(m_a + m_b - 1)

    # ---- grading hooks ---------------------------------------------- #
    #
    # The inherited obstruction helpers take every sign from these
    # hooks. With the operator-grading default a vector field counts
    # 0 and a bivector 2, so ``graded_antisymmetry_obstruction(π, π)``
    # was ``[π,π] + [π,π]`` — a claim that EVERY bivector is Poisson.
    # Sign convention, derived from the definition above (base cases
    # + wedge-Leibniz) and agreeing with the literature
    # ``[P, Q] = −(−1)^{(p−1)(q−1)} [Q, P]`` (and with
    # :class:`SNOrientationDefinition`):
    #   (1,0)  [X,f] = X(f) = −[f,X]               s(X)s(f) = 0·(−1) even
    #   (2,1)  [X∧Y,Z] = X∧[Y,Z] + [X,Z]∧Y = −[Z,X∧Y]       1·0 even
    #   (2,0)  [X∧Y,f] = X·Y(f) − X(f)·Y = +[f,X∧Y]        1·(−1) odd
    #   (2,2)  [π,π] = +[π,π] — no constraint                1·1 odd

    def grading_degree(
        self, x: Expr, registry: Optional[PropertyRegistry] = None
    ) -> Degree:
        """The multivector degree ``m(x)``, symbolic for a p-vector of
        symbolic degree (raises when undeterminable)."""
        m = multivector_degree(x, registry)
        if m is not None:
            return Degree.const(m)
        sym = _symbolic_multivector_degree(x, registry)
        if sym is None:
            raise ValueError(
                f"SN bracket: multivector degree of {x!r} is not "
                "determinable"
            )
        return sym

    @property
    def operand_shift(self) -> Degree:
        """``−1``: SN is a degree −1 bracket in the multivector grading
        (its ``degree`` attribute 0 is already the shifted one), so the
        shifted degree is ``s(x) = m(x) − 1``."""
        return Degree.const(-1)

    def module_product(self, b: Expr, c: Expr) -> Expr:
        """SN is a derivation of the WEDGE product:
        ``[a, b∧c] = [a,b]∧c + (−1)^{s(a)m(b)} b∧[a,c]``."""
        return Wedge(b, c)


#: The singleton SN bracket.
SN = SchoutenBracket()


def is_library_schouten(bracket) -> bool:
    """THE test that ``bracket`` is the library's Schouten-Nijenhuis
    bracket: its exact library class. A caller's subclass is the caller's
    bracket, defined by the caller's own ``expand`` (unfolded as a caller
    requirement by the verifier), never by the library's SN formula
    (K-SAG F25G4 S-2): THE library-object question
    (:func:`jacopy.core.trust.library_node`) asked of an SN bracket. The
    oracle restates it independently (exact type)."""
    from jacopy.core.trust import library_node

    return isinstance(bracket, SchoutenBracket) and library_node(bracket)


def sn_bracket(a: Expr, b: Expr) -> BracketApply:
    """``[a, b]_SN`` — an inert node; expansion is definitional."""
    if not isinstance(a, Expr) or not isinstance(b, Expr):
        raise TypeError("sn_bracket expects Expr arguments")
    return BracketApply(SN, a, b)


def _symbolic_multivector_degree(expr: Expr, registry: Optional[PropertyRegistry] = None) -> Optional[Degree]:
    """:func:`multivector_degree` allowing a :class:`PVector`'s SYMBOLIC
    degree (``Neg`` passes through, a :class:`Wedge` adds); ``None``
    when undeterminable. Only signs are read from it (the graded
    antisymmetry); the expansion keeps the concrete degree."""
    m = multivector_degree(expr, registry)
    if m is not None:
        return Degree.const(m)
    if isinstance(expr, Neg):
        return _symbolic_multivector_degree(expr.arg, registry)
    if isinstance(expr, PVector):
        from jacopy.central.objects.kind import own_degree  # noqa: WPS433 - THE degree judge (F26-T T0.0)

        return own_degree(expr, mode="raw")
    if isinstance(expr, Wedge):
        total = Degree.const(0)
        for c in expr.children:
            d = _symbolic_multivector_degree(c, registry)
            if d is None:
                return None
            total = total + d
        return total
    return None


def multivector_degree(
    expr: Expr, registry: Optional[PropertyRegistry] = None
) -> Optional[int]:
    """The multivector degree ``m`` (functions 0, vectors 1, wedges
    additive), or ``None`` when undeterminable.

    A :class:`Wedge` sums its children and an SN bracket reports
    ``|a| + |b| − 1``; every other value is read from THE typing
    (:func:`~jacopy.central.objects.kind.kind_of`): a vector field of M is a
    1-vector, a multivector of TM of a concrete degree has it, a function
    is 0. A section of another bundle (``VectorField(bundle=E)``) is no
    multivector of M (K-SAG F25-5, F25G4 K3d: this was a second, bundle-blind
    degree source). Anything else — symbolic degrees included — is
    ``None`` (the SN expansion then stays inert).
    """
    if isinstance(expr, Neg):
        return multivector_degree(expr.arg, registry)
    if isinstance(expr, Wedge):
        total = 0
        for c in expr.children:
            m = multivector_degree(c, registry)
            if m is None:
                return None
            total += m
        return total
    if isinstance(expr, BracketApply) and expr.bracket is SN:
        # |[a, b]_SN| = |a| + |b| − 1 (the bracket node must report its own degree so
        # downstream bookkeeping sees p + q − 1).
        ma = multivector_degree(expr.a, registry)
        mb = multivector_degree(expr.b, registry)
        if ma is None or mb is None:
            return None
        return ma + mb - 1
    if is_scalar_function(expr, registry):
        return 0
    split = scalar_split(expr, registry, passes=(), anywhere=True, single_core=True)  # a degree reading
    if split is not None:
        # f·P (f a function — a 0-vector — and P one multivector): |f·P| = |P|
        return multivector_degree(split[1], registry)
    from jacopy.central.objects.kind import kind_of, slot_fit  # noqa: WPS433
    from jacopy.core.trust import is_tangent_bundle  # noqa: WPS433

    k = kind_of(expr, registry)
    if k.kind == "vector":
        return 1 if slot_fit(k, "tangent") == "ok" else None
    if k.kind == "multivector" and k.concrete_degree is not None and k.bundle is not None \
            and is_tangent_bundle(k.bundle):
        return k.concrete_degree
    return None


class SNExpansionDefinition(Definition):
    """The canonical definitional expansion of ``[a, b]_SN``."""

    anchor = BracketApply

    def __init__(self, registry: Optional[PropertyRegistry] = None) -> None:
        self._registry = registry
        self.name = (
            "Schouten-Nijenhuis definition: base cases + wedge-Leibniz "
            "recursion (shifted grading, v2 sign convention)"
        )

    # ---- Definition API ----------------------------------------------- #

    def matches(self, expr: Expr) -> bool:
        # positive typing (K-SAG F25G, lane T): the rule fires only on a TYPED
        # site — asked after the (cheap) shape test, where the rule would fire
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr, getattr(self, "_registry", None))

    def _matches_shape(self, expr: Expr) -> bool:
        return (
            isinstance(expr, BracketApply)
            and is_library_schouten(expr.bracket)
            and _sn_expand(expr.a, expr.b, self._registry) is not None
        )

    def rewrite(self, expr: Expr) -> Expr:
        out = _sn_expand(expr.a, expr.b, self._registry)
        assert out is not None  # guaranteed by matches()
        return out


def _sn_expand(
    a: Expr, b: Expr, registry: Optional[PropertyRegistry]
) -> Optional[Expr]:
    """The shared recursive expansion (ℝ-bilinearity, base cases,
    wedge Leibniz). The bracket is ℝ-bilinear: a negation or a sum in
    either slot is expanded through (T2a M2: ``[X, −(Y∧Z)]`` was inert);
    a function coefficient ``f·Q`` is the wedge ``f ∧ Q`` with the
    0-vector ``f``, so the wedge-Leibniz cases apply with ``m(f) = 0``:
    ``[Z, f·Q] = [Z,f]·Q + f·[Z,Q]`` and
    ``[f·P, Z] = f·[P,Z] + (−1)^{s(Z)·m(P)} [f,Z]·P``."""
    for slot, x in ((0, a), (1, b)):
        if isinstance(x, Neg):
            inner = _sn_expand(x.arg, b, registry) if slot == 0 else _sn_expand(a, x.arg, registry)
            return None if inner is None else Neg(inner)
    for slot, x in ((0, a), (1, b)):
        if isinstance(x, Sum):
            parts = [_sn_expand(c, b, registry) if slot == 0 else _sn_expand(a, c, registry) for c in x.children]
            return None if any(t is None for t in parts) else Sum(*parts)
    if True:
        m_a = multivector_degree(a, registry)
        m_b = multivector_degree(b, registry)
        if m_a is None or m_b is None:
            return None

        # A function coefficient (a 0-vector wedge factor), either slot. The Leibniz term ``f·[Z, Q]``
        # passes ``f`` past the other operand: THE order judgment's question for a passed factor
        # (order_passable; K-SAG F26-KO r5 item 1) — a factor it refuses leaves the bracket inert
        from jacopy.central.calculus.scalars import order_passable  # noqa: WPS433 - THE order judgment

        split_b = scalar_split(b, registry, passes=(), anywhere=True, single_core=True)  # the pass: order_passable
        if split_b is not None and m_b >= 1 and not order_passable(split_b[0], registry).admits:
            return None
        if split_b is not None and m_b >= 1:
            f, Q = split_b
            zf = _sn_expand(a, f, registry)  # [Z, f]: a function or an (m_a − 1)-vector
            zq = _sn_expand(a, Q, registry)
            if zf is None or zq is None:
                return None
            return Sum(_times(zf, Q, registry), Product(f, zq))
        split_a = scalar_split(a, registry, passes=(), anywhere=True, single_core=True)  # the pass: order_passable
        if split_a is not None and m_a >= 1 and not order_passable(split_a[0], registry).admits:
            return None
        if split_a is not None and m_a >= 1:
            f, P = split_a
            pz = _sn_expand(P, b, registry)
            fz = _sn_expand(f, b, registry)  # [f, Z]
            m_P = multivector_degree(P, registry)
            if pz is None or fz is None or m_P is None:
                return None
            term2 = _times(fz, P, registry)
            if ((m_b - 1) * m_P) % 2:
                term2 = Neg(term2)
            return Sum(Product(f, pz), term2)

        # Base cases.
        if not isinstance(a, Wedge) and not isinstance(b, Wedge):
            if m_a == 1 and m_b == 1:
                return lie_bracket(a, b)
            if m_a == 0 and m_b == 0:
                return Integer(0)
            if m_a == 1 and m_b == 0:
                return Act(a, b)
            if m_a == 0 and m_b == 1:
                return Neg(Act(b, a))

        # Wedge-Leibniz, first slot (Gerstenhaber sign — note the
        # exponent mixes the SHIFTED degree of the outer operand with
        # the UNSHIFTED degree of the tail):
        # [X∧Y, Z] = X ∧ [Y,Z] + (−1)^{s(Z)·m(Y)} [X,Z] ∧ Y.
        # For all-vector operands s(Z) = 0 and every sign is +; the
        # s·s variant agrees there but breaks the
        # alternation of [X∧Y, f].
        if isinstance(a, Wedge) and len(a.children) >= 2:
            X = a.children[0]
            tail = a.children[1:]
            Y = tail[0] if len(tail) == 1 else Wedge(*tail)
            m_Y = multivector_degree(Y, registry)
            if m_Y is None:
                return None
            # the bracket with Z passes Y (``[X, Z] ∧ Y``): THE order judgment's question for the passed
            # factor, the sign is the degree law's only where it admits (MERGE-F26-OC fix round 2, item 4)
            if not order_passable(Y, registry).admits:
                return None
            s_Z = m_b - 1
            inner1 = _sn_expand(Y, b, registry)
            inner2 = _sn_expand(X, b, registry)
            if inner1 is None or inner2 is None:
                return None
            term1: Expr = Wedge.make(X, inner1)
            term2: Expr = Wedge.make(inner2, Y)
            if (s_Z * m_Y) % 2:
                term2 = Neg(term2)
            return Sum(term1, term2)

        # Wedge-Leibniz, second slot:
        # [Z, X∧Y] = [Z,X] ∧ Y + (−1)^{s(Z)·m(X)} X ∧ [Z,Y].
        if isinstance(b, Wedge) and len(b.children) >= 2:
            X = b.children[0]
            tail = b.children[1:]
            Y = tail[0] if len(tail) == 1 else Wedge(*tail)
            m_X = multivector_degree(X, registry)
            if m_X is None:
                return None
            # the bracket with Z passes X (``X ∧ [Z, Y]``): THE order judgment's question for the passed
            # factor (MERGE-F26-OC fix round 2, item 4)
            if not order_passable(X, registry).admits:
                return None
            s_Z = m_a - 1
            inner1 = _sn_expand(a, X, registry)
            inner2 = _sn_expand(a, Y, registry)
            if inner1 is None or inner2 is None:
                return None
            term1 = Wedge.make(inner1, Y)
            term2 = Wedge.make(X, inner2)
            if (s_Z * m_X) % 2:
                term2 = Neg(term2)
            return Sum(term1, term2)

        return None


def _times(x: Expr, Q: Expr, registry) -> Expr:
    """``x ∧ Q`` for the bracket value ``x``: a product when ``x`` is a
    function (a 0-vector), a wedge otherwise."""
    if multivector_degree(x, registry) == 0:
        return Product(x, Q)
    return Wedge.make(x, Q)


# --------------------------------------------------------------------- #
# Theorems                                                               #
# --------------------------------------------------------------------- #


def _engine(registry):
    from jacopy.central.tangent.tangent_expansion import tangent_engine

    return tangent_engine(registry=registry)


@prover()
def prove_reduces_to_lie(
    X: Expr, Y: Expr, f: Expr, *, registry=None
) -> ProofResult:
    """``[X, Y]_SN (f) = [X, Y]_Lie (f)`` — on 1-vectors SN is the Lie
    bracket (the TM reduction, on a generic function)."""
    lhs = Act(sn_bracket(X, Y), f)
    rhs = Act(lie_bracket(X, Y), f)
    return _kernel_prove(lhs, rhs, method=ExpandAndSimplify(), registry=registry, engine=_engine(registry))


@prover()
def prove_sn_vector_function(
    X: Expr, f: Expr, *, registry=None
) -> ProofResult:
    """``[X, f]_SN = X(f)`` and (by the same expansion) the shifted
    antisymmetry ``[f, X]_SN = −X(f)``: proved as
    ``[X, f]_SN + [f, X]_SN = 0``."""
    lhs = Sum(sn_bracket(X, f), sn_bracket(f, X))
    return _kernel_prove(lhs, Integer(0), method=ExpandAndSimplify(), registry=registry, engine=_engine(registry))


@prover()
def prove_sn_wedge_leibniz(
    X: Expr, Y: Expr, Z: Expr, *, registry=None
) -> ProofResult:
    """``[X, Y ∧ Z]_SN = [X, Y] ∧ Z + Y ∧ [X, Z]`` — the Leibniz
    property of a vector field over the wedge (no signs: ``s(X)=0``)."""
    lhs = sn_bracket(X, Wedge(Y, Z))
    rhs = Sum(
        Wedge(lie_bracket(X, Y), Z),
        Wedge(Y, lie_bracket(X, Z)),
    )
    return _kernel_prove(lhs, rhs, method=ExpandAndSimplify(), registry=registry, engine=_engine(registry))


@prover()
def prove_sn_graded_antisymmetry(
    X: Expr, Y: Expr, Z: Expr, *, registry=None
) -> ProofResult:
    """``[X∧Y, Z]_SN = −(−1)^{s(X∧Y)s(Z)} [Z, X∧Y]_SN = −[Z, X∧Y]_SN``
    (here ``s(X∧Y) = 1``, ``s(Z) = 0``).

    Closes through the canonical bracket orientation (theorem-backed):
    the two expansions produce opposite-orientation Lie brackets inside
    the wedges, which normalize against each other.
    """
    lhs = sn_bracket(Wedge(X, Y), Z)
    rhs = Neg(sn_bracket(Z, Wedge(X, Y)))
    return _kernel_prove(lhs, rhs, method=ExpandAndSimplify(), registry=registry, engine=_engine(registry))


class SNOrientationDefinition(Definition):
    """Canonical slot order for the SN bracket, with the GRADED sign:

        [a, b]_SN → −(−1)^{(p−1)(q−1)} [b, a]_SN
                                    when b precedes a structurally,

    for determinable multivector degrees ``p, q``. The sign is the
    graded antisymmetry of the Schouten-Nijenhuis bracket — VERIFIED
    mechanically on decomposables at (1,1), (2,1), (2,2), (3,2),
    (3,3) before this rule was admitted (the rule is the
    normal-form orientation of that theorem, the BracketOrientation
    pattern of the Lie bracket). The rule is the bracket's declared slot
    symmetry applied (:meth:`BracketApply.slot_symmetry` through
    :func:`~jacopy.algorithms.symmetry_canon.canonicalize_by_symmetry`,
    one source): on EQUAL slots it gives ``0`` when the graded sign is
    ``−1`` (``[P, P]_SN = 0`` for odd ``p``), and a symbolic degree of
    known parity decides the sign. Fires at most once per node (the
    rewrite is order-canonical); inert when the degrees do not decide
    the sign."""

    #: a theorem written as a rule, accepted without a derivation (K-SAG F26 labelling round)
    accepted_theorem = True

    anchor = BracketApply

    def __init__(self, registry: Optional[PropertyRegistry] = None) -> None:
        self._registry = registry
        self.name = (
            "SN orientation: [a,b]_SN = −(−1)^{(p−1)(q−1)}[b,a]_SN "
            "(canonical order)"
        )

    def _canonical(self, expr: Expr) -> Expr:
        from jacopy.algorithms.symmetry_canon import canonicalize_by_symmetry

        return canonicalize_by_symmetry(expr, self._registry)

    def matches(self, expr: Expr) -> bool:
        # positive typing (K-SAG F25G, lane T): the rule fires only on a TYPED
        # site — asked after the (cheap) shape test, where the rule would fire
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr, getattr(self, "_registry", None))

    def _matches_shape(self, expr: Expr) -> bool:
        if not (isinstance(expr, BracketApply) and expr.bracket is SN):
            return False
        return self._canonical(expr) is not expr

    def rewrite(self, expr: Expr) -> Expr:
        return self._canonical(expr)


class LieOnMultivectorDefinition(Definition):
    """``L_X P → [X, P]_SN`` for a multivector ``P`` of degree ≥ 2 —
    the canonical extension of the Lie derivative to multivectors
    (without it ``L_X P`` would stay inert). Degree ≤ 1 is untouched:
    functions and vector fields keep their intrinsic-L branches."""

    def __init__(self, registry: Optional[PropertyRegistry] = None) -> None:
        from jacopy.algebra.derivation import Act as _Act

        self.anchor = _Act
        self._registry = registry
        self.name = (
            "Lie derivative on multivectors: L_X P = [X, P]_SN "
            "(degree ≥ 2)"
        )

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr, getattr(self, "_registry", getattr(self, "_r", None)))

    def _matches_shape(self, expr: Expr) -> bool:
        from jacopy.algebra.derivation import Act as _Act
        from jacopy.central.calculus.bracket_calculus import (
            LieDerivative,
            belongs_to,
        )
        from jacopy.central.tangent.exterior import CARTAN_TM

        if not isinstance(expr, _Act):
            return False
        op = expr.op
        if not (
            isinstance(op, LieDerivative)
            and belongs_to(op, CARTAN_TM)
        ):
            return False
        m = multivector_degree(expr.arg, self._registry)
        return m is not None and m >= 2

    def rewrite(self, expr: Expr) -> Expr:
        return sn_bracket(expr.op.vector, expr.arg)
