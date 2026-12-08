"""
The R-TWISTED tilde-Dorfman bracket (Watamura et al., arXiv
1408.2649): the
R-flux deformation of the Poisson generalized
double ``(TM)₀ ⊕ (T*M)_θ`` — the exact DUAL of the H-twist
(:mod:`twisted_courant`), with the roles of forms and vectors
swapped: a trivector ``R`` contracts the two FORM parts and lands in
the VECTOR component,

    [x, y]_{D,θ,R} = [x, y]_{D,θ} + ( ι̃_η ι̃_ω R , 0 ).

The R-term is C∞-TENSORIAL and ANTISYMMETRIC in ``ω, η`` (tilde
interiors are odd, degree −1), so exactly as for ``H``:

* [C'3] right-Leibniz — no new defect (tensorial R-term),
* [C'4] symmetric part — the R-term drops out; ``D_θ`` is UNCHANGED,
* the twist commutes with skew-symmetrization (Courant relation).

The structural picture:
the R-term is VECTOR-valued, and the (2.6) anchor
``ρ(U+ω) = θ♯ω`` reads ONLY the form slot — so the R-term lands in
``ker ρ`` and the anchor morphism is UNTOUCHED by the R-flux
(:func:`prove_r_twisted_anchor_morphism`; Watamura §3 constructs
the R-twist to preserve the Courant structure under ``d_θR = 0``).
The DERIVED twist ``R′ = [θ♯·,θ♯·] − θ♯[·,·]_θ`` vanishes under
the declared Poisson condition
(:func:`prove_derived_r_vanishes_under_poisson`) — the R-flux of a
genuine Poisson structure is an independent datum, not the derived
one.

THE R-side Ševera theorem: the
Leibniz–Jacobi defect of the R-twisted bracket is EXACTLY the
Lichnerowicz–Poisson differential ``d_θR = [θ,R]_SN`` contracted
with the three forms — ``J_R − J_θ = (ι̃_ζ ι̃_η ι̃_ω d_θR, 0)`` for any
bivector and trivector, declaration-free
(:func:`prove_r_twisted_jacobi_defect_is_dtheta_r`, with
:func:`lichnerowicz_d` the intrinsic-Palais ``d_θ`` in the Nambu
dialect); with [C'1] of the untwisted structure this is *R-twisted
Courant ⟺ d_θR = 0*, the R-flux dual of ``dH = 0``
(:func:`prove_r_twisted_jacobi`).

The tilde-interior structure rules
(:class:`TildeInteriorFormLinearityDefinition`,
:class:`TildeInteriorAnticommuteDefinition`) are the exact mirrors
of the untwisted interior's C∞-linearity and anticommutation.
"""

from __future__ import annotations
from jacopy.core.trust import key_of as _t_key_of
from jacopy.core.trust import same_value as _same_value

from typing import Optional, Tuple

from jacopy.algebra.derivation import Act
from jacopy.core.expr import (
    Expr,
    Integer,
    Neg,
    Product,
    Sum,
)
from jacopy.bibliography import cite
from jacopy.core.registry import PropertyRegistry
from jacopy.packages.generalized._recorded import component_results
from jacopy.proof.chain import ProofChain
from jacopy.proof.expansion import Definition, ExplicitAssumption
from jacopy.proof.step import ProofStep
from jacopy.proof.theorems import Theorem
from jacopy.central.calculus.scalars import is_pullable_scalar, is_scalar_function
from jacopy.central.objects.tilde_interior import TildeInterior
from jacopy.central.tangent.lie_bracket import lie_bracket
from jacopy.packages.drinfeld.double import canonical_pairing
from jacopy.packages.drinfeld.tilde_calculus import nambu_tilde_engine
from jacopy.packages.generalized.poisson_generalized import (
    THETA_JACOBI_SOURCE,
    _require_poisson,
    d_operator_theta,
    theta_anchor,
    theta_dorfman,
)
from jacopy.packages.poisson.nambu import NambuPoissonStructure
from jacopy.proof.result import ProofResult, prove as _kernel_prove, prover


class TildeInteriorFormLinearityDefinition(Definition):
    """C∞-tensoriality of ``ι̃`` in its FORM slot:
    ``ι̃_{fω + η} = f·ι̃_ω + ι̃_η`` (the mirror of the untwisted
    interior's vector-slot linearity)."""

    anchor = Act

    def __init__(
        self, registry: Optional[PropertyRegistry] = None
    ) -> None:
        self._registry = registry
        self.name = (
            "tilde interior form-linearity: "
            "ι̃_{fω+η} = f·ι̃_ω + ι̃_η"
        )

    def _split(self, form: Expr, arg: Expr):
        if isinstance(form, (Sum, Neg)):
            return True
        if (
            isinstance(form, Product)
            and len(form.children) >= 2
            and is_pullable_scalar(  # the leading factor passes the contracted argument
                form.children[0], self._registry, passes=(arg,)
            )
        ):
            return True
        return False

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr, getattr(self, "_registry", getattr(self, "_r", None)))

    def _matches_shape(self, expr: Expr) -> bool:
        if not (isinstance(expr, Act) and isinstance(expr.op, TildeInterior)):
            return False
        if expr.op.form == Integer(0):
            # ι̃_0 x = 0 drops x: THE multilinear zero (x typed; K-SAG MERGE2)
            from jacopy.proof.kernel.extensionality import zero_by_linearity

            return zero_by_linearity(expr.op.form, "form", ((expr.arg, "any"),), self._registry)
        return self._split(expr.op.form, expr.arg)

    def requirements(self, expr: Expr):
        """The LEADING factor pulled out of the form slot may move and passes
        the argument the form is contracted with (``ι̃_{f·ω} x``: the
        evaluation of ``f·ω`` on ``x``, read as ``ι_{f·X} α`` is; THE order
        judgment, K-SAG F26-KO r5 item 1). A sum, a negation, the zero move
        nothing."""
        from jacopy.central.calculus.scalars import pull_requirements

        form = expr.op.form
        if not (isinstance(form, Product) and len(form.children) >= 2):
            return ()
        return pull_requirements(form, [form.children[0]], registry=self._registry, passes=(expr.arg,),
                                 module=True)

    def rewrite(self, expr: Expr) -> Expr:
        form = expr.op.form
        arg = expr.arg
        if form == Integer(0):
            return Integer(0)
        if isinstance(form, Sum):
            return Sum(
                *(
                    Act(TildeInterior(c), arg)
                    for c in form.children
                )
            )
        if isinstance(form, Neg):
            return Neg(Act(TildeInterior(form.arg), arg))
        scalar = form.children[0]
        rest = form.children[1:]
        core = rest[0] if len(rest) == 1 else Product(*rest)
        return Product(scalar, Act(TildeInterior(core), arg))


def _one_form(a: Expr) -> bool:
    """``a`` is a 1-form by THE typing
    (:func:`~jacopy.central.objects.kind.is_one_form`, in the proof
    context's registry)."""
    from jacopy.central.objects.kind import is_one_form
    from jacopy.proof.registry_facts import current_context

    ctx = current_context()
    return is_one_form(a, ctx[0] if ctx is not None else None)


class TildeInteriorAnticommuteDefinition(Definition):
    """``ι̃_ω ι̃_η x → −ι̃_η ι̃_ω x`` when ``(ω, η)`` violates the
    canonical (repr) order — alternation of multivector slots; the
    mirror of the untwisted interior anticommutation, strictly
    order-reducing hence terminating."""

    #: a theorem written as a rule, accepted without a derivation (K-SAG F26 labelling round)
    accepted_theorem = True

    anchor = Act

    name = (
        "tilde interior anticommutation: "
        "ι̃_ω ι̃_η = −ι̃_η ι̃_ω (canonical order)"
    )

    def _parts(self, expr: Expr):
        if not (
            isinstance(expr, Act)
            and isinstance(expr.op, TildeInterior)
        ):
            return None
        inner = expr.arg
        sign = False
        if isinstance(inner, Neg):
            sign = True
            inner = inner.arg
        if not (
            isinstance(inner, Act)
            and isinstance(inner.op, TildeInterior)
        ):
            return None
        a = expr.op.form
        b = inner.op.form
        from jacopy.core.order import precedes

        if not precedes(b, a):  # THE structural order (jacopy.core.order)
            return None
        # the anticommutation of two contractions by ODD forms: both are
        # 1-forms by THE typing (two 2-forms commute, a symbolic degree has no
        # known parity, a vector is no form — T2b L3-5); otherwise inert
        if not (_one_form(a) and _one_form(b)):
            return None
        return a, b, inner.arg, sign

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr)

    def _matches_shape(self, expr: Expr) -> bool:
        return self._parts(expr) is not None

    def rewrite(self, expr: Expr) -> Expr:
        a, b, x, sign = self._parts(expr)
        out = Act(TildeInterior(b), Act(TildeInterior(a), x))
        return out if sign else Neg(out)


class SharpSlotAlternatingNormalizeDefinition(Definition):
    """Alternating canonicalization INSIDE a Nambu sharp's form
    slot: ``θ♯(…θ(η,ω)…) → θ♯(…−θ(ω,η)…)``.

    ``simplify``'s :func:`normalize_alternating` now descends into
    slots too, but it leaves the sign it produces INSIDE the slot
    (``Π₃♯(−(a∧b))``); this rule also pulls it out, which matters for
    the sharp of a structure whose own linearity rules are not in the
    engine (``Π₃♯(b∧a) + Π₃♯(a∧b) = 0`` in an engine hosted by another
    ``Π``)."""

    def __init__(
        self, registry: Optional[PropertyRegistry] = None
    ) -> None:
        from jacopy.packages.poisson.nambu import NambuSharpVF

        self._registry = registry
        self.anchor = NambuSharpVF
        self.name = (
            "sharp-slot alternating normalization: θ♯(slot) with "
            "the slot's MultiEvals in canonical order"
        )

    def _normalized(self, form: Expr) -> Expr:
        from jacopy.algorithms.normalize_alternating import (
            normalize_alternating,
        )

        return normalize_alternating(form, self._registry)

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr, getattr(self, "_registry", getattr(self, "_r", None)))

    def _matches_shape(self, expr: Expr) -> bool:
        from jacopy.packages.poisson.nambu import NambuSharpVF

        return (
            isinstance(expr, NambuSharpVF)
            and self._normalized(expr.omega) != expr.omega
        )

    def rewrite(self, expr: Expr) -> Expr:
        from jacopy.packages.poisson.nambu import NambuSharpVF

        norm = self._normalized(expr.omega)
        sign = False
        if isinstance(norm, Neg):
            sign = True
            norm = norm.arg
        out = NambuSharpVF(expr.pi, norm)
        return Neg(out) if sign else out


def r_term(R: Expr, omega: Expr, eta: Expr) -> Expr:
    """``R(ω, η) := ι̃_η ι̃_ω R`` — the vector-valued R-flux term of
    a trivector ``R`` (the dual of ``H(U,V) = ι_V ι_U H``)."""
    return Act(
        TildeInterior(eta), Act(TildeInterior(omega), R)
    )


def r_twisted_theta_dorfman(
    N: NambuPoissonStructure,
    R: Expr,
    U: Expr,
    omega: Expr,
    V: Expr,
    eta: Expr,
) -> Tuple[Expr, Expr]:
    """The R-twisted tilde-Dorfman bracket on ``(TM)₀ ⊕ (T*M)_θ``:
    the vector component gains ``ι̃_η ι̃_ω R``."""
    vec, form = theta_dorfman(N, U, omega, V, eta)
    return Sum(vec, r_term(R, omega, eta)), form


def _engine(N, registry, *, declare_fi: bool):
    eng = nambu_tilde_engine(N, registry, declare_fi=declare_fi)
    eng.register(
        TildeInteriorFormLinearityDefinition(registry)
    )
    eng.register(TildeInteriorAnticommuteDefinition())
    eng.register(
        SharpSlotAlternatingNormalizeDefinition(registry)
    )
    return eng


def _zero_theorem(
    name: str,
    statement: str,
    diffs,
    engine,
    registry,
    *,
    from_axioms,
    notes: str,
    labels,
    source=None,
) -> Tuple[ProofResult, ...]:
    """One kernel result per component difference ``diff_i = 0`` (the
    RECORDED engine normalization; CLOSED where it reaches literal 0, else
    RESIDUAL / BUDGET), each with its own theorem (J-019: a single
    component keeps ``name``)."""
    return component_results(
        name, statement, list(diffs), list(labels), engine, registry, generality="generic-function",
        from_axioms=from_axioms, notes=notes, source=source,
    )


@prover()
def prove_r_twisted_right_leibniz(
    N: NambuPoissonStructure,
    R: Expr,
    U: Expr,
    omega: Expr,
    V: Expr,
    eta: Expr,
    f: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> ProofResult:
    """[C'3] for the R-twisted bracket: the R-term is C∞-tensorial
    (``ι̃_{fη} ι̃_ω R = f·ι̃_η ι̃_ω R``), so the twist adds no
    Leibniz defect — checked on the twist DIFFERENCE (the untwisted
    [C'3] is the tilde-double theorem)."""
    _require_poisson(N)
    engine = _engine(N, registry, declare_fi=False)
    diff = Sum(
        r_term(R, omega, Product(f, eta)),
        Neg(Product(f, r_term(R, omega, eta))),
    )
    return _zero_theorem(
        "r_twisted_right_leibniz",
        "[x, f·y]_{D,θ,R} − f·[x,y]_{D,θ,R} − (ρ(x)f)·y has NO "
        "R-contribution: ι̃_{fη}ι̃_ω R = f·ι̃_ηι̃_ω R ([C'3]; "
        "the untwisted part is the 6.D theorem)",
        [diff],
        engine,
        registry,
        from_axioms=(
            "tilde-interior C∞-tensoriality (definitional)",
        ),
        notes="directive 14f.iii / Watamura R-flux",
        labels=("R-term Leibniz defect normalizes to 0",),
    )[0]


@prover()
def prove_r_twisted_symmetric_part(
    N: NambuPoissonStructure,
    R: Expr,
    U: Expr,
    omega: Expr,
    V: Expr,
    eta: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> ProofResult:
    """[C'4] for the R-twisted bracket: the R-term is ANTISYMMETRIC
    (``ι̃_ηι̃_ω R + ι̃_ωι̃_η R = 0``), so the symmetric part — and
    with it ``D_θ`` — is untouched by the R-flux."""
    _require_poisson(N)
    engine = _engine(N, registry, declare_fi=False)
    diff = Sum(
        r_term(R, omega, eta), r_term(R, eta, omega)
    )
    return _zero_theorem(
        "r_twisted_symmetric_part",
        "[x,y]_{D,θ,R} + [y,x]_{D,θ,R} = 2·D_θ⟨x,y⟩₊ — the "
        "antisymmetric R-term drops out ([C'4]; the R-flux does "
        "not change D_θ)",
        [diff],
        engine,
        registry,
        from_axioms=(
            "tilde-interior anticommutation (alternation)",
        ),
        notes="directive 14f.iii / Watamura R-flux",
        labels=("R-term symmetric part normalizes to 0",),
    )[0]


@prover()
def prove_r_twisted_anchor_morphism(
    N: NambuPoissonStructure,
    R: Expr,
    U: Expr,
    omega: Expr,
    V: Expr,
    eta: Expr,
    h: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
    declare_poisson: bool = True,
    max_steps: int = 60000,
) -> ProofResult:
    """THE structural theorem of the R-flux: the R-term lands in ``ker ρ``, so the anchor
    morphism SURVIVES the R-twist,

        ρ([x,y]_{D,θ,R}) = [ρ(x), ρ(y)]_Lie

    (probed on ``h``). The (2.6) anchor ``ρ(U+ω) = θ♯ω`` reads only
    the form slot, the vector-valued R-term never enters it, and
    what remains is the untwisted [C'2] — ``θ♯`` as a Koszul-to-Lie
    morphism under the declared Poisson condition (honest-fail
    without). This matches Watamura §3: the R-twist is built to
    PRESERVE the Courant structure (with ``d_θR = 0`` for the
    Jacobi family — an earlier revision wrongly reported the defect
    as the R-term, an artifact of the triangular total anchor)."""
    from jacopy.proof.strategies import ExpandAndSimplify

    _require_poisson(N)
    vec, form = r_twisted_theta_dorfman(
        N, R, U, omega, V, eta
    )
    # the anchor of the R-twisted result: the FORM slot only —
    # the R-term (in `vec`) is annihilated structurally.
    lhs = theta_anchor(N, vec, form)
    rhs = lie_bracket(
        theta_anchor(N, U, omega),
        theta_anchor(N, V, eta),
    )
    node = Act(Sum(lhs, Neg(rhs)), h)
    engine = _engine(
        N, registry, declare_fi=declare_poisson
    )
    return _kernel_prove(node, Integer(0), method=ExpandAndSimplify(), registry=registry, engine=engine, max_steps=max_steps)


# ------------------------------------------------------------------ #
# The R-side Ševera theorem: Jacobi defect = d_θR                      #
# ------------------------------------------------------------------ #


def _tilde_multivector_degree(e: Expr, registry) -> Optional[int]:
    """Multivector degree in the Nambu dialect: tilde contractions
    lower it by one; scalar factors are transparent."""
    from jacopy.central.tangent.schouten import multivector_degree

    if isinstance(e, Act) and isinstance(e.op, TildeInterior):
        m = _tilde_multivector_degree(e.arg, registry)
        return None if m is None else m - 1
    if isinstance(e, Neg):
        return _tilde_multivector_degree(e.arg, registry)
    if isinstance(e, Sum):
        ms = {_tilde_multivector_degree(c, registry) for c in e.children}
        return ms.pop() if len(ms) == 1 else None
    if isinstance(e, Product):
        total = 0
        for c in e.children:
            if is_scalar_function(c, registry):
                continue
            m = _tilde_multivector_degree(c, registry)
            if m is None:
                return None
            total += m
        return total
    return multivector_degree(e, registry)


def _lichnerowicz_form_degree(N, e, reg):
    """The Lichnerowicz calculus' form degree (Nambu-dialect multivector
    degree), typed with the question's registry ``reg``."""
    from jacopy.core.symbolic_degree import Degree

    m = _lichnerowicz_degree(N, e, reg)
    if m is None:
        raise ValueError("multivector degree undetermined")
    return Degree.const(m)


def _lichnerowicz_degree(N, e, reg) -> Optional[int]:
    """The Lichnerowicz calculus' multivector degree, OPERATOR-AWARE: ``d_θ``
    of N's calculus raises it by one, its ``L̃`` keeps it. Only the ``d_θ`` /
    ``L̃`` OF THAT calculus grade (THE calculus owner test,
    :func:`~jacopy.central.calculus.bracket_calculus.belongs_to`: every
    identity field, never a name; a calculus of other maps naming ``N`` is
    another calculus, K-SAG F25G2 S-2)."""
    from jacopy.central.calculus.bracket_calculus import ExteriorDerivative, LieDerivative, belongs_to

    if isinstance(e, Act) and isinstance(e.op, (ExteriorDerivative, LieDerivative)):
        if not belongs_to(e.op, lichnerowicz_calculus(N)):
            return None
        inner = _lichnerowicz_degree(N, e.arg, reg)
        if inner is None:
            return None
        return inner + 1 if isinstance(e.op, ExteriorDerivative) else inner
    if isinstance(e, Neg):
        return _lichnerowicz_degree(N, e.arg, reg)
    return _tilde_multivector_degree(e, reg)


def _lichnerowicz_section_test(N, e, registry) -> bool:
    """Is ``e`` a section (a 1-form) of the Lichnerowicz calculus? ``registry``
    is the question's (BracketCalculus.is_section passes it; THE typing types a
    function only with its declaration, so a registry-free reading would miss
    d(h) for a declared h)."""
    from jacopy.core.symbolic_degree import Degree
    from jacopy.algebra.derivation import degree_of

    if _lichnerowicz_degree(N, e, registry) is not None:
        return False
    try:
        return degree_of(e, registry) == Degree.const(1)
    except ValueError:
        return False


def lichnerowicz_calculus(N: NambuPoissonStructure):
    """The tilde calculus of ``θ`` in the NAMBU dialect as a
    :class:`~jacopy.central.calculus.BracketCalculus`: anchor ``θ♯``
    (``N.sharp_vf``), bracket the Koszul bracket, forms = multivectors.
    Its ``d`` is the Lichnerowicz–Poisson differential ``d_θ = [θ,·]_SN``
    — evaluated on 1-forms by the intrinsic Palais rule. Its maps are N's
    (``N.sharp_vf`` and library hooks of N): the calculus is identified by
    N's multivector (K-SAG F25-I). No registry is part of it: its grading
    hooks type with the registry of each question (one calculus per ``N``,
    built with or without a registry, pickled or not; K-SAG F25G3 K4X-E M-1)."""
    from jacopy.central.calculus import BracketCalculus
    from jacopy.central.calculus.bracket_calculus import CalculusHook
    from jacopy.packages.poisson.nambu import nambu_koszul_bracket

    form_degree = CalculusHook(_lichnerowicz_form_degree, N)
    section_test = CalculusHook(_lichnerowicz_section_test, N)

    from jacopy.central.calculus.bracket_calculus import RIGHT_LEIBNIZ_CLAIM, SKEW_CLAIM
    from jacopy.core.trust import _by_construction

    bracket = CalculusHook(nambu_koszul_bracket, N)
    anchor = N.sharp_vf

    return BracketCalculus(
        f"lichnerowicz-{N.pi._repr_inner()}",
        anchor=anchor,
        bracket=bracket,
        d_name="d_θ",
        lie_name="L̃",
        form_degree=form_degree,
        section_test=section_test,
        # [ω,η]_Π = L_{Πω}η − ι_{Πη}dω is right-Leibniz for every order
        # (a Leibniz-algebroid bracket) but skew only for p = 1 (a
        # bivector: the Koszul bracket), see nambu_koszul_bracket.
        skew=N.p == 1,
        # (each fact bound to every map it rests on: skewness to the bracket,
        # right Leibniz to the anchor and the bracket; K-SAG F25G2 S-3)
        skew_source=_by_construction("the Koszul bracket of a bivector (p = 1) is skew by construction", bracket,
                                     claim=SKEW_CLAIM),
        right_leibniz=True,
        right_leibniz_source=_by_construction(
            "the Nambu-Koszul bracket is right-Leibniz with anchor the sharp map by construction",
            anchor, bracket, claim=RIGHT_LEIBNIZ_CLAIM),
        # WHOSE calculus: N's multivector (its order included) enters the identity
        # of d_θ / L̃ and N owns the intrinsic rule (K-SAG F25-I)
        structure=N,
        # the calculus of the cotangent algebroid of N's base: its sections are
        # 1-forms, its p-forms p-vectors (THE kind table types its values)
        cotangent_of=_base_bundle(N.pi),
    )


def _base_bundle(pi):
    """The bundle of the base whose cotangent algebroid a tilde-type calculus
    of the multivector ``pi`` is (``pi``'s own bundle; TM when it names none)."""
    from jacopy.central.objects.bundle import TM

    return pi.bundle if pi.bundle is not None else TM


class RFluxClosureDeclaration(Definition):
    """``(d_θR)(…) → 0`` — the DECLARED closure of the R-flux
    (Watamura §3, ``d_θR = 0``): every evaluation of ``d_θ R`` on
    covector slots vanishes. An opt-in assumption owned by ``N``; its
    key ``(class, N, R)`` is what a citing engine must register again."""

    role = "assumption"
    # Watamura et al.: the section is unverified
    source = cite("AsakawaMurakiSasaWatamura2015", "Section 3")

    def __init__(self, N: NambuPoissonStructure, R: Expr, registry=None) -> None:
        from jacopy.core.multi_eval import MultiEval

        self._N, self._R = N, R
        self._registry = registry  # THE typed-site question's registry (K-SAG F25-3, R-7)
        self._head = lichnerowicz_d(N, R)
        self.owner = N
        self.anchor = MultiEval
        self.name = f"declared closure d_θR = 0 ({N.pi._repr_inner()}, R = {R._repr_inner()})"

    @property
    def identity(self):
        # the bivector ITSELF (structural identity), not its display name
        return ("RFluxClosureDeclaration", self._N.pi, self._R)

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr, getattr(self, "_registry", getattr(self, "_r", None)))

    def _matches_shape(self, expr: Expr) -> bool:
        from jacopy.core.multi_eval import MultiEval

        return isinstance(expr, MultiEval) and expr.head == self._head

    def rewrite(self, expr: Expr) -> Expr:
        return Integer(0)


def lichnerowicz_d(N: NambuPoissonStructure, R: Expr) -> Expr:
    """``d_θ R`` — the Lichnerowicz–Poisson differential of a
    multivector (the intrinsic ``d`` of :func:`lichnerowicz_calculus`)."""
    return Act(lichnerowicz_calculus(N).d, R)


def _peel_tilde_contractions(e: Expr):
    args = []
    while isinstance(e, Act) and isinstance(e.op, TildeInterior):
        args.append(e.op.form)
        e = e.arg
    return (e, list(reversed(args))) if args else None


class TildeContractionAsEvalDefinition(Definition):
    """Tilde contractions of a multivector ARE its evaluations
    (definitional, the tilde face of interior-product evaluation):

        ⟨γ, ι̃_b ι̃_a V⟩ → V(a, b, γ),    (ι̃_b ι̃_a V)(h) → V(a, b, dh),
        β(Y…, ι̃_b ι̃_a V) → V(a, b, ι_{Y…} β)

    for a contraction that is a VECTOR (multivector degree 1)."""

    name = (
        "tilde contraction = evaluation: ⟨γ, ι̃…V⟩ = V(…, γ), "
        "(ι̃…V)(h) = V(…, dh), β(Y…, ι̃…V) = V(…, ι_{Y…}β)"
    )
    anchor = None

    def __init__(self, registry=None) -> None:
        self._r = registry

    def _is_contraction_vector(self, e: Expr) -> bool:
        return (
            _peel_tilde_contractions(e) is not None
            and _tilde_multivector_degree(e, self._r) == 1
        )

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr, getattr(self, "_registry", getattr(self, "_r", None)))

    def _matches_shape(self, e: Expr) -> bool:
        from jacopy.core.multi_eval import MultiEval
        from jacopy.core.pairing import Pairing
        from jacopy.central.objects import PVector

        if isinstance(e, Pairing):
            return self._is_contraction_vector(e.X)
        if isinstance(e, Act) and is_scalar_function(e.arg, self._r):
            return self._is_contraction_vector(e.op)
        if isinstance(e, MultiEval) and e.args:
            # β(Y…, v) → V(…, ι_{Y…} β) reads β as a FORM (an alternating map
            # whose interior products are forms): a symmetric tensor head g(U, v)
            # or a multivector head is no such site (K-SAG F25-T4)
            from jacopy.central.objects.kind import kind_of  # noqa: WPS433

            head = kind_of(e.head, self._r)
            return self._is_contraction_vector(e.args[-1]) and not isinstance(
                e.head, PVector
            ) and head.kind == "form" and head.concrete_degree == len(e.args)
        return False

    def rewrite(self, e: Expr) -> Expr:
        from jacopy.core.multi_eval import MultiEval
        from jacopy.core.pairing import Pairing
        from jacopy.central.objects.interior import Interior
        from jacopy.central.tangent.exterior import d

        if isinstance(e, Pairing):
            V, args = _peel_tilde_contractions(e.X)
            return MultiEval(V, *args, e.alpha, alternating=True, slot_kind="covector")
        if isinstance(e, Act):
            V, args = _peel_tilde_contractions(e.op)
            return MultiEval(V, *args, d(e.arg), alternating=True, slot_kind="covector")
        V, args = _peel_tilde_contractions(e.args[-1])
        beta = e.head
        for Y in e.args[:-1]:
            beta = Act(Interior(Y), beta)
        return MultiEval(V, *args, beta, alternating=True, slot_kind="covector")


class ThetaEvalOfContractionInteriorDefinition(Definition):
    """``θ(a, ι_v β) → −V(…, ι_{θ♯a} β)`` for a tilde-contraction
    vector ``v = ι̃…V`` — derived from ``θ(a,b) = ⟨b, θ♯a⟩``, interior
    evaluation ``(ι_v β)(Y) = β(v, Y)`` and alternation (``θ(ι_v β,
    a)`` carries the opposite sign)."""

    #: a theorem written as a rule, accepted without a derivation (K-SAG F26 labelling round)
    accepted_theorem = True

    def __init__(self, N: NambuPoissonStructure, registry=None) -> None:
        from jacopy.core.multi_eval import MultiEval

        self._N = N
        self._r = registry
        self.anchor = MultiEval
        self.name = (
            "θ(a, ι_v β) = −V(…, ι_{θ♯a} β) for a tilde-contraction v"
        )

    def _site(self, e: Expr):
        from jacopy.core.multi_eval import MultiEval
        from jacopy.central.objects.interior import Interior

        if not (isinstance(e, MultiEval) and _same_value(e.head, self._N.pi) and e.arity == 2):
            return None
        for i in (0, 1):
            b = e.args[i]
            if (
                isinstance(b, Act)
                and isinstance(b.op, Interior)
                and _peel_tilde_contractions(b.op.vector) is not None
                and _tilde_multivector_degree(b.op.vector, self._r) == 1
                and self._alternating_two_form(b.arg)
            ):
                return i
        return None

    def _alternating_two_form(self, beta: Expr) -> bool:
        """The step ``β(v, θ♯a) = −β(θ♯a, v)`` swaps β's two slots: β must
        be an ALTERNATING map (THE alternation judgment,
        :func:`~jacopy.core.multi_eval.admits_alternation`, on two slots)
        and a 2-form by THE typing (``ι_v β`` a 1-form in θ's slot). A
        general (0,2)-tensor is not (T2b L3-1: ``θ(ζ, ι_v g) = −g(θ♯ζ, v)``
        closed for a non-alternating g), nor a form of symbolic degree."""
        from jacopy.central.objects.kind import kind_of
        from jacopy.core.multi_eval import admits_alternation
        from jacopy.packages._registry import rule_registry

        reg = self._r if self._r is not None else rule_registry(self)
        k = kind_of(beta, reg)
        return k.kind == "form" and k.concrete_degree == 2 and admits_alternation(beta, reg, arity=2)

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr, getattr(self, "_registry", getattr(self, "_r", None)))

    def _matches_shape(self, e: Expr) -> bool:
        return self._site(e) is not None

    def rewrite(self, e: Expr) -> Expr:
        from jacopy.core.multi_eval import MultiEval
        from jacopy.central.objects.interior import Interior

        i = self._site(e)
        a, b = e.args[1 - i], e.args[i]
        V, args = _peel_tilde_contractions(b.op.vector)
        out = MultiEval(
            V, *args, Act(Interior(self._N.sharp_vf(a)), b.arg),
            alternating=True, slot_kind="covector",
        )
        return Neg(out) if i == 1 else out


def _lichnerowicz_engine(N, registry):
    from jacopy.central.calculus import IntrinsicDDefinition

    eng = _engine(N, registry, declare_fi=False)
    eng.register(IntrinsicDDefinition(lichnerowicz_calculus(N), registry))
    eng.register(TildeContractionAsEvalDefinition(registry))
    eng.register(ThetaEvalOfContractionInteriorDefinition(N, registry))
    return eng


@prover()
def prove_r_twisted_jacobi_defect_is_dtheta_r(
    N: NambuPoissonStructure,
    R: Expr,
    U: Expr,
    omega: Expr,
    V: Expr,
    eta: Expr,
    W: Expr,
    zeta: Expr,
    h: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
    max_steps: int = 40000,
) -> Tuple[ProofResult, ProofResult]:
    """THE R-side Ševera theorem [Watamura §3], declaration-free: the
    Leibniz–Jacobi defect of the R-twisted bracket relative to the
    untwisted one is EXACTLY the Lichnerowicz–Poisson differential of
    ``R`` contracted with the three forms,

        vec(J_R − J_θ)(h) = (d_θR)(ω, η, ζ, dh),   form(J_R − J_θ) = 0,

    for ANY bivector ``θ`` and trivector ``R`` (the vector component
    probed on ``h``; the form components coincide because the R-term
    is vector-valued and the form slot reads only forms). Corollary
    (with [C'1] of the untwisted structure under the Poisson
    condition, :func:`~jacopy.packages.generalized.poisson_generalized.
    prove_theta_jacobi`): the R-twisted structure is a Courant
    algebroid ⟺ ``d_θR = 0`` — the R-flux dual of ``dH = 0``.
    Returns ``(vector_result, form_result)`` (one goal per component;
    the vector record keeps the name ``r_twisted_jacobi_defect_is_dtheta_r``)."""
    from jacopy.core.multi_eval import MultiEval
    from jacopy.central.tangent.exterior import d
    from jacopy.packages.generalized.poisson_generalized import theta_dorfman

    _require_poisson(N)
    x, y, z = (U, omega), (V, eta), (W, zeta)

    def BR(p, q):
        return r_twisted_theta_dorfman(N, R, *p, *q)

    def B0(p, q):
        return theta_dorfman(N, *p, *q)

    def jac(B, k):
        return Sum(B(x, B(y, z))[k], Neg(B(B(x, y), z)[k]), Neg(B(y, B(x, z))[k]))

    vec_defect = Act(Sum(jac(BR, 0), Neg(jac(B0, 0))), h)
    form_defect = Sum(jac(BR, 1), Neg(jac(B0, 1)))
    dtheta = MultiEval(
        lichnerowicz_d(N, R), omega, eta, zeta, d(h),
        alternating=True, slot_kind="covector",
    )
    engine = _lichnerowicz_engine(N, registry)

    from jacopy.packages.generalized._recorded import certify_recorded, recorded_normal_form

    statement = (
        "J_R − J_θ = (ι̃_ζ ι̃_η ι̃_ω d_θR, 0): the Leibniz-Jacobi defect of "
        "the R-twisted tilde-Dorfman bracket is the Lichnerowicz-Poisson "
        "differential d_θR = [θ,R]_SN contracted with the three forms "
        "(any bivector, any trivector) — hence, with [C'1] under the "
        "Poisson condition, R-twisted Courant ⟺ d_θR = 0 (Watamura §3)"
    )
    fields = dict(
        from_axioms=(
            "R-twisted / tilde-Dorfman + Lichnerowicz d_θ (intrinsic Palais) definitions",
            "tilde-contraction = evaluation (definitional)",
        ),
        notes="directive 14f.iii / Watamura §3 — the R-flux dual of dH = 0",
    )
    results = []
    # one goal per component (J-019): vec(J_R − J_θ)(h) = (d_θR)(ω,η,ζ,dh)
    # and form(J_R − J_θ) = 0, each the RECORDED normalization of its
    # difference (the chain runs lhs − rhs → 0)
    for suffix, label, lhs, rhs in (
        ("", "vector Jacobi defect minus (d_θR)(ω,η,ζ,dh) normalizes to 0", vec_defect, dtheta),
        ("_form", "form Jacobi defect normalizes to 0 (the R-term has no form part)", form_defect, Integer(0)),
    ):
        node = Sum(lhs, Neg(rhs)) if rhs != Integer(0) else lhs
        run = recorded_normal_form(engine, node, registry, rounds=14, max_steps=max_steps, partial=True)
        results.append(certify_recorded(
            lhs, rhs, ProofChain(list(run.chain)), registry, exhausted=not run.converged, max_steps=max_steps,
            theorem=dict(name="r_twisted_jacobi_defect_is_dtheta_r" + suffix,
                         statement=statement + ("" if not suffix else f" [component 2: {label}]"), **fields),
        ))
    return tuple(results)


@prover(unverified=(
    "the route is narrative: the defect theorem, the declared closure instance and the [C'1] "
    "components are combined by hand-built steps at subterm sites (the chain does not replay)"
))
def prove_r_twisted_jacobi(
    N: NambuPoissonStructure,
    R: Expr,
    U: Expr,
    omega: Expr,
    V: Expr,
    eta: Expr,
    W: Expr,
    zeta: Expr,
    h: Expr,
    X: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
    cite_theta_jacobi: bool = True,
) -> Tuple[ProofResult, ProofResult]:
    """[C'1] for the R-twisted bracket under the DECLARED Poisson
    condition AND the DECLARED closure ``d_θR = 0``. The recorded
    target IS the Jacobiator (``lhs = J_R(h)``, ``rhs = 0``) and the chain shows the route:

        J_R(h) → J_θ(h) + (d_θR)(ω,η,ζ,dh)     (defect theorem, sub-proof attached)
        (d_θR)(ω,η,ζ,dh) → 0                   (declared closure instance)
        J_θ(h) → 0                             ([C'1] vector component: cited, or proven)
        form(J_R) → form(J_θ) → 0              (defect theorem; [C'1] form component)

    ``cite_theta_jacobi=False`` runs [C'1] in full (about two minutes)
    and attaches its steps. Both declarations are recorded; nothing is
    inferred. Returns ``(vector_result, form_result)`` — one goal per
    component (J-019): ``J_R(h) = 0`` and ``form(J_R) = 0``."""
    from jacopy.core.multi_eval import MultiEval
    from jacopy.central.tangent.exterior import d
    from jacopy.packages.generalized.poisson_generalized import (
        prove_theta_jacobi,
        theta_dorfman,
    )

    from jacopy.proof.legs import leg_failed
    from jacopy.proof.result import Goal

    x, y, z = (U, omega), (V, eta), (W, zeta)

    def BR(p, q):
        return r_twisted_theta_dorfman(N, R, *p, *q)

    def B0(p, q):
        return theta_dorfman(N, *p, *q)

    def jac(B, k):
        return Sum(B(x, B(y, z))[k], Neg(B(B(x, y), z)[k]), Neg(B(y, B(x, z))[k]))

    jr_vec, j0_vec = Act(jac(BR, 0), h), Act(jac(B0, 0), h)
    jr_form, j0_form = jac(BR, 1), jac(B0, 1)
    goals = (Goal(jr_vec, Integer(0)), Goal(jr_form, Integer(0)))

    def _not_reached(leg, results):
        # a sub-theorem the argument rests on did not reach its goal: the
        # builder's verdict on BOTH of its goals (each component rests on it)
        failed = next(r for r in results if r.status not in ("CLOSED", "UNVERIFIED"))
        return tuple(leg_failed(g, leg, failed, owner=N) for g in goals)

    defect_vec, defect_form = prove_r_twisted_jacobi_defect_is_dtheta_r(
        N, R, U, omega, V, eta, W, zeta, h, registry=registry
    )
    if any(r.status not in ("CLOSED", "UNVERIFIED") for r in (defect_vec, defect_form)):
        return _not_reached("Jacobi defect theorem (J_R − J_θ = d_θR)", (defect_vec, defect_form))
    thm_d = defect_vec.theorem
    dtheta = MultiEval(
        lichnerowicz_d(N, R), omega, eta, zeta, d(h),
        alternating=True, slot_kind="covector",
    )
    if cite_theta_jacobi:
        # [C'1] of the θ-double is NOT re-run here (about two minutes);
        # it enters as an EXPLICIT ASSUMPTION of N: the
        # record is verified-with-assumptions, and every result citing it
        # shows "[C'1] … taken as an assumption" in its requirements
        c1_vec = c1_form = None
        thm_t_vec = thm_t_form = None
        assumptions = ("declared Poisson condition ([C'1] CITED)", "declared closure d_θR = 0")
        cite = " (cited library theorem: prove_theta_jacobi — taken as an assumption here)"
        c1_tag, c1_role = "axiom", "assumption"
        # the licensing rules of the two [C'1] instance assumptions: explicit
        # instance hypotheses owned by N (a citing engine registers the same)
        c1_key_vec = _t_key_of(ExplicitAssumption(j0_vec, owner=N, name=assumptions[0] + " — vector component"))
        c1_key_form = _t_key_of(ExplicitAssumption(j0_form, owner=N, name=assumptions[0] + " — form component"))
    else:
        t_vec, t_form = prove_theta_jacobi(
            N, U, omega, V, eta, W, zeta, h, X, registry=registry
        )
        if any(r.status not in ("CLOSED", "UNVERIFIED") for r in (t_vec, t_form)):
            # an unreached [C'1] is no "proven" step (K4X-E A-1)
            return _not_reached("[C'1] of the θ-double (prove_theta_jacobi)", (t_vec, t_form))
        thm_t_vec, thm_t_form = t_vec.theorem, t_form.theorem
        c1_vec, c1_form = list(t_vec.chain.steps), list(t_form.chain.steps)
        assumptions = ("declared Poisson condition ([C'1] proven)", "declared closure d_θR = 0")
        cite = " (proven: prove_theta_jacobi, steps attached)"
        c1_tag, c1_role = "theorem", "theorem"
        c1_key_vec = c1_key_form = None
    # the [C'1] steps carry the source of the [C'1] law they instantiate:
    # the proven theorem's own, or (cited) that of prove_theta_jacobi
    c1_source = thm_t_vec.source if thm_t_vec is not None else THETA_JACOBI_SOURCE
    closure = RFluxClosureDeclaration(N, R, registry)  # the licensing rule of the closure step
    assert closure.matches(dtheta)
    steps = [
        ProofStep(
            jr_vec, Sum(j0_vec, dtheta),
            rule="J_R(h) = J_θ(h) + (d_θR)(ω,η,ζ,dh) — the R-side Ševera defect theorem",
            justification="engine normal form of the difference (sub-proof attached)",
            children=list(defect_vec.chain.steps), provenance_tag="theorem",
        ),
        ProofStep(
            dtheta, closure.rewrite(dtheta),
            rule="declared closure d_θR = 0 (instance at (ω,η,ζ,dh))",
            justification="axiom instance of the opt-in R-flux closure",
            provenance_tag="axiom", owner=N, role="assumption", key=_t_key_of(closure),
            source=closure.source,
        ),
        ProofStep(
            j0_vec, Integer(0),
            rule=assumptions[0] + ": [C'1] of (TM)₀ ⊕ (T*M)_θ, "
            "vector component on the probe" + cite,
            justification="cited" if c1_vec is None else "proven",
            children=c1_vec, provenance_tag=c1_tag, owner=N, role=c1_role, cites=thm_t_vec, key=c1_key_vec,
            source=c1_source,
        ),
        ProofStep(
            jr_form, j0_form,
            rule="form(J_R) = form(J_θ) — the R-term has no form part (defect theorem)",
            justification="engine normal form of the difference (sub-proof attached)",
            children=list(defect_form.chain.steps), provenance_tag="theorem",
        ),
        ProofStep(
            j0_form, Integer(0),
            rule=assumptions[0] + ": [C'1] of (TM)₀ ⊕ (T*M)_θ, "
            "form component (paired with every X)" + cite,
            justification="cited" if c1_form is None else "proven",
            children=c1_form, provenance_tag=c1_tag, owner=N, role=c1_role, cites=thm_t_form, key=c1_key_form,
            source=c1_source,
        ),
    ]
    from jacopy.proof.result import Goal, certify

    fields = dict(
        generality="generic-function",
        from_axioms=assumptions + (thm_d.name,),
        notes="directive 14f.iii / Watamura §3",
    )
    statement = (
        "[x,[y,z]]_R = [[x,y]_R,z]_R + [y,[x,z]_R]_R for the R-twisted "
        "tilde-Dorfman bracket — [C'1] under the declared Poisson condition "
        "and the declared R-flux closure d_θR = 0 (Watamura §3)"
    )
    out = []
    for name, part, lhs in (
        ("r_twisted_leibniz_jacobi", steps[:3], jr_vec),
        ("r_twisted_leibniz_jacobi_form", steps[3:], jr_form),
    ):
        from jacopy.proof.replay import replay

        final, _why = replay(lhs, part)
        if final is not None and final != Integer(0):
            # the subterm-site steps leave a sum of zeros: its RECORDED
            # simplification closes the transcript
            from jacopy.proof.expansion import ExpansionEngine
            from jacopy.packages.generalized._recorded import recorded_normal_form

            part = list(part) + list(recorded_normal_form(ExpansionEngine([], registry=registry), final, registry).chain)
        chain = ProofChain(part)
        theorem = Theorem(
            name=name,
            statement=statement + ("" if lhs is jr_vec else " [component 2: form(J_R) = 0]"),
            lhs=lhs,
            rhs=Integer(0),
            proof=chain,
            **fields,
        ).with_structural_requires(registry)
        out.append(certify(Goal(lhs, Integer(0)), chain, registry=registry, theorem=theorem))
    return tuple(out)

@prover()
def prove_derived_r_vanishes_under_poisson(
    N: NambuPoissonStructure,
    omega: Expr,
    eta: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> ProofResult:
    """The DERIVED twist ``R′(ω,η) = [θ♯ω, θ♯η] − θ♯[ω,η]_θ``
    [TW (7.25), arXiv 2409.11973] vanishes under the declared Poisson
    condition (TW, remark after Eq. (7.25): "the R′-twist vanishes
    due to the Nambu-Poisson condition") — the
    R-flux of a genuine Poisson structure is zero, so the R-twisted
    family deforms AWAY from generalized geometry exactly when
    ``[θ,θ] ≠ 0`` [Watamura §3]."""
    from jacopy.packages.drinfeld.twist import r_twist

    _require_poisson(N)
    engine = _engine(N, registry, declare_fi=True)
    diff = r_twist(N, omega, eta)
    return _zero_theorem(
        "derived_r_vanishes_under_poisson",
        "R′(ω,η) = [θ♯ω, θ♯η] − θ♯[ω,η]_θ = 0 under the declared "
        "Poisson condition (the derived R-flux of a Poisson "
        "structure vanishes)",
        [diff],
        engine,
        registry,
        from_axioms=(
            "declared Poisson condition (FI bracket-morphism "
            "face)",
        ),
        notes="directive 14f.iii; TW Eq. (7.25) at p = 1",
        labels=("derived R-twist normalizes to 0",),
        source=cite(
            "CatalOzerDoganYetismisoglu2025",
            "Eq. (7.25) and the remark after it",
        ),
    )[0]


@prover()
def prove_r_twisted_courant_relation(
    N: NambuPoissonStructure,
    R: Expr,
    U: Expr,
    omega: Expr,
    V: Expr,
    eta: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> Tuple[ProofResult, ProofResult]:
    """The R-twist commutes with skew-symmetrization: the R-twisted
    Courant bracket (skew form) is the R-twisted Dorfman minus
    ``D_θ⟨x,y⟩₊`` — component-wise, because the R-term is already
    skew."""
    from jacopy.packages.generalized.poisson_generalized import (
        theta_courant,
    )

    _require_poisson(N)
    engine = _engine(N, registry, declare_fi=False)
    c_vec, c_form = theta_courant(N, U, omega, V, eta)
    c_vec = Sum(c_vec, r_term(R, omega, eta))
    d_vec, d_form = r_twisted_theta_dorfman(
        N, R, U, omega, V, eta
    )
    D_vec, D_form = d_operator_theta(
        N, canonical_pairing(U, omega, V, eta)
    )
    return _zero_theorem(
        "r_twisted_courant_relation",
        "[x,y]_{C,θ,R} = [x,y]_{D,θ,R} − D_θ⟨x,y⟩₊ — the R-twist "
        "commutes with the skew-symmetrization",
        [
            Sum(c_vec, Neg(d_vec), D_vec),
            Sum(c_form, Neg(d_form), D_form),
        ],
        engine,
        registry,
        from_axioms=(
            "R-twisted bracket + pairing + D_θ definitions",
        ),
        notes="directive 14f.iii",
        labels=(
            "vector component normalizes to 0",
            "form component normalizes to 0",
        ),
    )
