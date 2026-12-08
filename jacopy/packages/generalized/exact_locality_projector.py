"""
Locality projectors on the EXACT Courant algebroid ``TM ⊕ T*M``
[MC Prop 4.2].

The paper's statement: on an exact almost-Courant algebroid there is
a UNIQUE locality projector, the projection ``pr₂`` onto
``ker ρ ≃ T*M``. Its proof (taking ``E = TM ⊕ T*M``): a locality
projector is ``C^∞``-linear with image in ``ker ρ``, so it has the
form ``(U, ω) ↦ (0, ω̃)``; it fixes coboundary values ``Df``
(``L̂ ∈ [L̃]``), hence fixes ``(0, dg)``; every 1-form is locally a
sum of exact ones, hence it fixes every ``(0, ω)``.

What is mechanized here, and a FINDING (three separate results,
each certified on its own):

* :func:`prove_projector_fixes_locally_exact_forms` — the paper's
  actual argument, on an OPAQUE ``C^∞``-linear form-slot map ``C``
  whose only hypothesis is absorption on exact forms ``C(dg) = dg``:
  ``C(Σ_i f_i dg_i) = Σ_i f_i dg_i``. So a locality projector is the
  identity on ``ker ρ = T*M``.
* :func:`prove_linear_projector_is_a_locality_projector` — the
  argument says NOTHING about ``P(U, 0)``. For ANY bundle map
  ``C: TM → T*M`` (a ``(0,2)``-tensor, ``C(U) := C(U, ·)``) the map

      P_C(U, ω) := (0, ω + C(U, ·))

  is ``C^∞``-linear (both slots, sums and scalars), has image in
  ``ker ρ``, absorbs coboundary values, is idempotent and is the
  identity on ``ker ρ``: the six checks this module reads from
  [MC Def 3.10] and [ADM Def 3.8] (DereliDogan2023, the extra
  condition ``P|ker ρ = id``). The list of six is written by hand
  (``_projector_checks``); it is not derived from the definitions, and
  its completeness against them has not been checked. The ``B``-field family
  ``C(U, ·) = ι_U B`` (:func:`b_field_projector`) is the ANTISYMMETRIC
  subfamily; in dimension one every 2-form vanishes while
  ``C(u∂ₓ) = u dx`` still works, so the freedom is NOT only a
  ``B``-transform. Each call certifies the ``C`` it is given: an opaque
  ``(0,2)``-tensor stands for any ``C``, a concrete one (``C = 0``, for
  example) only for itself — it certifies "is a locality projector",
  nothing more.
* :func:`prove_projector_differs_from_pr2_on_a_frame` — the
  NON-uniqueness, certified by a concrete WITNESS instead of a
  residual the engine failed to reduce (a non-zero normal form is
  not a non-zero certificate — the same expression may vanish under
  a rule family the engine lacks). On a
  frame of declared dimension with ``B = e⁰ ∧ e¹`` and ``U = e₀``,
  the form component of ``P_B(U, 0) − pr₂(U, 0)`` paired with ``e₁``
  normalizes to the LITERAL ``1`` (wedge evaluation + concrete
  Kronecker deltas), so the gap is a 1-form taking the value 1 on a
  basis vector: non-zero by definition of a frame.

Conclusion on MC Prop 4.2: the uniqueness holds on ``ker ρ`` only;
on a complement of ``T*M`` the projector is free up to an arbitrary
bundle map ``TM → T*M`` (the paper's proof never constrains
``P(U, 0)``). The DFT choice ``pr₂`` is the ``C = 0`` representative
and depends on the splitting ``τ``. Under an extra isotropy
condition on the complement one would expect ``C`` to be forced
antisymmetric (a ``B``-field); the definitions examined carry no such
condition.

"Exact" names the setting, not an object the engine builds: no
Courant structure ``(ρ, D)`` is constructed (the two membership
provers run :func:`~jacopy.packages.drinfeld.double.double_engine`
with two linearity rules). ``ρ`` and ``D`` enter only through the checks:
"image in ``ker ρ``" is "the vector component is ``0``", and
"absorbs coboundary values" is ``P(0, dg) = (0, dg)``.

Every input is TYPE-CHECKED (a 2-form ``B``, a ``(0,2)``-tensor
``C``, a 1-form ``ω``, a vector ``U``, scalar functions ``h, g``):
an unknown or wrong type is refused, never certified.
"""

from __future__ import annotations
from jacopy.core.trust import is_tangent_bundle

from typing import Optional, Sequence, Tuple

from jacopy.algebra.derivation import Act, degree_of
from jacopy.core.expr import Expr, Integer, Neg, Product, Sum
from jacopy.core.registry import PropertyRegistry
from jacopy.core.symbolic_degree import Degree
from jacopy.proof.chain import ProofChain
from jacopy.proof.expansion import Definition
from jacopy.proof.result import ProofResult, prover
from jacopy.packages.generalized._recorded import certify_recorded, recorded_normal_form, zero_result
from jacopy.bibliography import cite
from jacopy.central.objects.endomorphism import EndoForm
from jacopy.central.objects.interior import Interior
from jacopy.central.objects.partial_eval import musical_view
from jacopy.central.objects.tensor import Tensor, signature_of
from jacopy.central.tangent.exterior import d


# --------------------------------------------------------------------- #
# Input typing                                                          #
# --------------------------------------------------------------------- #


def _kind(expr: Expr, registry) -> "Kind":
    from jacopy.central.objects.kind import kind_of

    return kind_of(expr, registry)


def _on_tm(k, what: str) -> None:
    if k.bundle is not None and not is_tangent_bundle(k.bundle):
        raise TypeError(f"{what} lives on the bundle {k.bundle.name!r}, not on TM ⊕ T*M")


def _require_form(expr: Expr, degree: int, what: str, registry) -> None:
    k = _kind(expr, registry)
    if k.kind == "zero":
        return  # the zero form inhabits every degree
    if k.kind != "form" or k.degree != degree:
        raise TypeError(
            f"{what} must be a {degree}-form on TM; got "
            + ("an object of unknown type" if not k.known else f"a {k.kind}"
               + (f" of degree {k.degree}" if k.concrete_degree is not None else ""))
        )
    _on_tm(k, what)


def _require_vector(expr: Expr, what: str, registry) -> None:
    k = _kind(expr, registry)
    if k.kind == "zero":
        return
    if k.kind != "vector":
        raise TypeError(f"{what} must be a vector field on TM; got " + ("an object of unknown type" if not k.known else f"a {k.kind}"))
    _on_tm(k, what)


def _require_function(expr: Expr, what: str, registry) -> None:
    k = _kind(expr, registry)
    if k.kind not in ("function", "zero"):
        raise TypeError(f"{what} must be a declared scalar function")


def _require_bundle_map(C: Expr, what: str, registry=None) -> None:
    """``C`` must be a bundle map ``TM → T*M``: a ``(0,2)``-tensor or a
    2-form on TM (the antisymmetric case), or zero. A bivector (a
    (2,0)-tensor) is refused even though its degree is 2. The carrier
    judgment is THE musical one (:func:`jacopy.central.objects.kind.musical_carrier_fit`
    of ``C♭``; K-SAG F25-4, lanes T5 and R): an undecided carrier is refused."""
    from jacopy.central.objects.kind import musical_carrier_fit
    from jacopy.central.objects.musical import Flat

    k = _kind(C, registry)
    if k.kind == "zero":
        return
    if musical_carrier_fit(Flat(C), registry) != "ok":
        raise TypeError(f"{what} must be a (0,2)-tensor or a 2-form on TM (a bundle map TM → T*M)")
    _on_tm(k, what)


# --------------------------------------------------------------------- #
# Engine                                                                #
# --------------------------------------------------------------------- #


class ProjectorAbsorbsExactFormsDefinition(Definition):
    """The [MC Def 3.10] hypothesis ``L̂ ∈ [L̃]`` on the exact Courant
    algebroid, where ``L(Df, u, v) = g(u, v)·g⁻¹(Df)`` [MC Prop 4.1,
    Eq. (4.3)]: the
    form-slot map ``C`` of a locality projector FIXES exact 1-forms,
    ``C(dg) → dg`` for a function ``g``. DECLARED (it is the defining
    property of a locality projector, not derivable)."""

    role = "assumption"  # a declared / opt-in hypothesis, not a definition
    source = (
        cite("DereliDogan2020", "Definition 3.10"),
        cite("DereliDogan2020", "Proposition 4.1, Eq. (4.3)"),
    )

    anchor = EndoForm

    def __init__(self, map_name: str, registry: Optional[PropertyRegistry] = None) -> None:
        self._name = map_name
        self._registry = registry
        self.name = f"declared locality projector ({map_name}): {map_name}(dg) = dg on exact forms"

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr, self._registry)

    def _matches_shape(self, expr: Expr) -> bool:
        from jacopy.central.calculus.bracket_calculus import ExteriorDerivative, belongs_to
        from jacopy.central.calculus.scalars import is_scalar_function
        from jacopy.central.tangent.exterior import CARTAN_TM

        # the hypothesis is about the TM exterior derivative of the exact Courant
        # algebroid: the d of another calculus (d~ of a Poisson structure, an
        # algebroid's d_E, a bare caller d) is not an exact TM form (K-SAG F25G2
        # T1 K-3)
        return (
            isinstance(expr, EndoForm)
            and expr.endo_name == self._name
            and not expr.inverted
            and isinstance(expr.arg, Act)
            and isinstance(expr.arg.op, ExteriorDerivative)
            and belongs_to(expr.arg.op, CARTAN_TM)
            and is_scalar_function(expr.arg.arg, self._registry)
        )

    def rewrite(self, expr: Expr) -> Expr:
        return expr.arg


def _engine(
    registry: Optional[PropertyRegistry],
    *,
    projector_name: Optional[str] = None,
    concrete_frame=None,
):
    from jacopy.central.calculus import InteriorVectorLinearityDefinition
    from jacopy.central.calculus.indexed_rules import WedgeEvalDefinition
    from jacopy.central.objects.endomorphism import EndoLinearityDefinition
    from jacopy.packages.drinfeld.double import double_engine

    eng = double_engine(registry)
    eng.register(InteriorVectorLinearityDefinition(registry))
    eng.register(EndoLinearityDefinition(registry))
    if projector_name is not None:
        eng.register(ProjectorAbsorbsExactFormsDefinition(projector_name, registry))
    if concrete_frame is not None:
        from jacopy.packages.metric_affine.component_workflow import (
            ComponentInput,
            ConcreteDeltaDefinition,
        )

        fr, dim = concrete_frame
        eng.register(WedgeEvalDefinition(registry))
        eng.register(ConcreteDeltaDefinition(ComponentInput(fr, dim=dim)))
    return eng


def _norm(engine, expr: Expr, registry) -> Expr:
    from jacopy.packages.poisson.tilde import normalized_by

    return normalized_by(engine, expr, registry)


# --------------------------------------------------------------------- #
# The paper's argument: identity on ker ρ                               #
# --------------------------------------------------------------------- #


def locally_exact_form(fs: Sequence[Expr], gs: Sequence[Expr]) -> Expr:
    """``Σ_i f_i dg_i`` — the local shape of an arbitrary 1-form."""
    if len(fs) != len(gs) or not fs:
        raise ValueError("locally_exact_form needs equally many f_i and g_i (≥ 1)")
    return Sum(*(Product(f, d(g)) for f, g in zip(fs, gs)))


@prover()
def prove_projector_fixes_locally_exact_forms(
    fs: Sequence[Expr],
    gs: Sequence[Expr],
    *,
    projector_name: str = "𝒫",
    registry: Optional[PropertyRegistry] = None,
) -> ProofResult:
    """[MC Prop 4.2, the argument] — a ``C^∞``-linear form-slot map
    ``C`` that fixes exact forms fixes every locally exact 1-form:

        C(Σ_i f_i dg_i) = Σ_i f_i dg_i.

    Declared: the absorption hypothesis ``C(dg) = dg``. Everything
    else is linearity. Conclusion: a locality projector is the
    identity on ``ker ρ = T*M``."""
    for x in list(fs) + list(gs):
        _require_function(x, "every f_i and g_i", registry)
    omega = locally_exact_form(fs, gs)
    diff = Sum(EndoForm(projector_name, omega), Neg(omega))
    engine = _engine(registry, projector_name=projector_name)
    # C∞-linearity + declared absorption on exact forms: the RECORDED
    # normalization of P(Σ f_i dg_i) − Σ f_i dg_i to 0
    run = recorded_normal_form(engine, diff, registry, partial=True)
    return certify_recorded(
        EndoForm(projector_name, omega), omega, ProofChain(list(run.chain)), registry,
        exhausted=not run.converged, theorem=dict(
        name="locality_projector_is_identity_on_ker_rho",
        statement="a C∞-linear locality projector fixing coboundary values fixes "
        "every locally exact 1-form: 𝒫|_{ker ρ = T*M} = id (MC Prop 4.2, the part "
        "the proof establishes)",
        from_axioms=(
            f"declared: {projector_name}(dg) = dg (L̂ ∈ [L̃] on the exact Courant algebroid)",
            "C∞-linearity of the projector (endomorphism linearity)",
        ),
        notes="MC Prop 4.2; the TM part of the projector is NOT fixed by this "
        "argument — see prove_linear_projector_is_a_locality_projector and "
        "prove_projector_differs_from_pr2_on_a_frame",
        source=cite("DereliDogan2020", "Proposition 4.2, proof"),
        ),
    )


# --------------------------------------------------------------------- #
# The family P_C and its B-field subfamily                              #
# --------------------------------------------------------------------- #


def linear_projector(C: Expr, U: Expr, omega: Expr, *, registry=None) -> Tuple[Expr, Expr]:
    """``P_C(U, ω) := (0, ω + C(U, ·))`` for a ``(0,2)``-tensor (or 2-form)
    ``C`` read as the bundle map ``TM → T*M``, ``U ↦ C(U, ·)``; ``C = 0``
    is ``pr₂`` itself."""
    _require_bundle_map(C, "C", registry)
    if C == Integer(0):
        return (Integer(0), omega)
    return (Integer(0), Sum(omega, musical_view(C, U)))


def b_field_projector(B: Expr, U: Expr, omega: Expr, *, registry=None) -> Tuple[Expr, Expr]:
    """``P_B(U, ω) := (0, ω + ι_U B)`` — the antisymmetric subfamily
    (``C(U, ·) = ι_U B`` for a 2-form ``B``)."""
    _require_form(B, 2, "B", registry)
    return (Integer(0), Sum(omega, Act(Interior(U), B)))


def _pair_diff(a, b) -> Tuple[Expr, Expr]:
    return (Sum(a[0], Neg(b[0])), Sum(a[1], Neg(b[1])))


def _scale(h, x):
    """``h·x`` in the C∞-module of x's slot: the zero section stays the zero
    (``h·0 = 0``; a function times the numeral is the zero FUNCTION to the
    typing, no vector — K-SAG F25G positive typing)."""
    return Integer(0) if x == Integer(0) else Product(h, x)


def _projector_checks(P, U, V, omega, eta, h, g):
    """The six requirements on a candidate ``P(U, ω) -> (vec, form)``."""
    e, e2 = (U, omega), (V, eta)
    return [
        (
            "C∞-linearity: P(h·(U,ω)) − h·P(U,ω)",
            _pair_diff(P(_scale(h, U), _scale(h, omega)), tuple(_scale(h, c) for c in P(*e))),
        ),
        (
            "additivity on two DIFFERENT sections: P((U,ω)+(V,η)) − P(U,ω) − P(V,η)",
            _pair_diff(P(Sum(U, V), Sum(omega, eta)), tuple(Sum(x, y) for x, y in zip(P(*e), P(*e2)))),
        ),
        ("image in ker ρ: vector component of P(U,ω)", (P(*e)[0], Integer(0))),
        ("absorption: P(0, dg) − (0, dg)", _pair_diff(P(Integer(0), d(g)), (Integer(0), d(g)))),
        ("idempotence: P(P(U,ω)) − P(U,ω)", _pair_diff(P(*P(*e)), P(*e))),
        ("identity on ker ρ: P(0, ω) − (0, ω)", _pair_diff(P(Integer(0), omega), (Integer(0), omega))),
    ]


def _run_checks(name: str, statement: str, checks, engine, registry, **fields) -> Tuple[ProofResult, ...]:
    """One kernel result per requirement and component (J-019: each claim
    its own goal ``diff = 0``, the RECORDED engine normalization; a record
    ``<name>_c<i>`` per result that reaches its goal)."""
    out = []
    for label, (dv, df) in checks:
        for comp, diff in (("vector", dv), ("form", df)):
            out.append(zero_result(diff, engine, registry, theorem=dict(
                name=f"{name}_c{len(out) + 1}",
                statement=f"{statement} [{label} — {comp} component normalizes to 0]",
                **fields,
            )))
    return tuple(out)


def _check_section_inputs(U, V, omega, eta, h, g, registry) -> None:
    _require_vector(U, "U", registry)
    _require_vector(V, "V", registry)
    _require_form(omega, 1, "ω", registry)
    _require_form(eta, 1, "η", registry)
    _require_function(h, "h", registry)
    _require_function(g, "g", registry)


_STATEMENT_LINEAR_LOCALITY_PROJECTOR_FAMILY = (
    "P_C(U,ω) = (0, ω + C(U,·)), for the bundle map C: TM → T*M ((0,2)-tensor) given "
    "(an opaque C stands for every bundle map, a concrete C only for itself), passes the six "
    "locality-projector checks on TM ⊕ T*M with ρ(U,ω) = U: C∞-linear, image in "
    "ker ρ, absorbs coboundary values, idempotent, identity on ker ρ"
)


@prover()
def prove_linear_projector_is_a_locality_projector(
    C: Expr,
    U: Expr,
    omega: Expr,
    V: Expr,
    eta: Expr,
    h: Expr,
    g: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> Tuple[ProofResult, ...]:
    """``P_C(U, ω) = (0, ω + C(U, ·))``, for the ``(0,2)``-tensor ``C``
    given (an opaque ``C`` stands for any ``C``; a concrete one, such as
    ``C = 0``, only for itself), passes the six hand-written checks of a
    locality projector on ``TM ⊕ T*M`` (linearity in scalars,
    additivity on two different sections, image in ``ker ρ``,
    absorption of coboundary values, idempotence, identity on
    ``ker ρ``; see the module docstring for what they stand for and
    what they leave out). This certifies "is a locality projector" and nothing
    about ``P_C ≠ pr₂`` (true for ``C = 0`` as well); the
    non-uniqueness is a separate, witnessed theorem. Returns one result
    per requirement and component (twelve goals)."""
    _require_bundle_map(C, "C", registry)
    _check_section_inputs(U, V, omega, eta, h, g, registry)
    engine = _engine(registry)
    return _run_checks(
        "linear_locality_projector_family",
        _STATEMENT_LINEAR_LOCALITY_PROJECTOR_FAMILY,
        _projector_checks(lambda u, w: linear_projector(C, u, w, registry=registry), U, V, omega, eta, h, g),
        engine,
        registry,
        from_axioms=(
            "exact Courant algebroid TM ⊕ T*M with ρ(U,ω) = U, D f = (0, df) up to normalization",
            "partial evaluation of a (0,2)-tensor (C∞-linear in the fixed slot)",
        ),
        notes="MC Prop 4.2: the proof fixes P on ker ρ only; the B-field family "
        "ι_U B is the antisymmetric subfamily C(U,·) = ι_U B",
    )


_STATEMENT_B_FIELD_LOCALITY_PROJECTOR = (
    "P_B(U,ω) = (0, ω + ι_U B), for the 2-form B given (an opaque B stands for every 2-form, "
    "a concrete B only for itself), passes the six locality-projector checks on "
    "TM ⊕ T*M with ρ(U,ω) = U (C∞-linear, im ⊂ ker ρ, absorbs coboundary values, "
    "idempotent, identity on ker ρ) — the antisymmetric subfamily of the P_C family"
)


@prover()
def prove_b_field_projector_is_a_locality_projector(
    B: Expr,
    U: Expr,
    omega: Expr,
    h: Expr,
    g: Expr,
    *,
    V: Optional[Expr] = None,
    eta: Optional[Expr] = None,
    registry: Optional[PropertyRegistry] = None,
) -> Tuple[ProofResult, ...]:
    """The antisymmetric subfamily: ``P_B(U, ω) = (0, ω + ι_U B)`` for a
    2-form ``B`` (opaque: any ``B``; concrete: only that one) passes
    the six hand-written checks of a locality projector (additivity is tested on two DIFFERENT sections,
    fresh ones when ``V``/``η`` are not given). Certifies membership
    only — see :func:`prove_projector_differs_from_pr2_on_a_frame` for
    the non-uniqueness. Returns one result per requirement and component
    (twelve goals)."""
    from jacopy.central.objects import forms, vector_fields

    _require_form(B, 2, "B", registry)
    if V is None:
        (V,) = vector_fields("V′")
    if eta is None:
        (eta,) = forms("η′", degree=1)
    _check_section_inputs(U, V, omega, eta, h, g, registry)
    engine = _engine(registry)
    return _run_checks(
        "b_field_locality_projector",
        _STATEMENT_B_FIELD_LOCALITY_PROJECTOR,
        _projector_checks(lambda u, w: b_field_projector(B, u, w, registry=registry), U, V, omega, eta, h, g),
        engine,
        registry,
        from_axioms=(
            "exact Courant algebroid TM ⊕ T*M with ρ(U,ω) = U, D f = (0, df) up to normalization",
            "interior product and Cartan calculus definitions (engine rules)",
        ),
        notes="membership only; P_B = pr₂ when B = 0 — non-uniqueness needs a witness",
    )


# --------------------------------------------------------------------- #
# Non-uniqueness, witnessed                                             #
# --------------------------------------------------------------------- #


@prover()
def prove_projector_differs_from_pr2_on_a_frame(
    fr,
    *,
    dim: int = 2,
    registry: Optional[PropertyRegistry] = None,
) -> Tuple[ProofResult, ProofResult, ProofResult]:
    """THE FINDING on [MC Prop 4.2], certified by a WITNESS: on a frame
    ``(e_a)`` of declared dimension ``dim ≥ 2`` take ``B = e⁰ ∧ e¹``
    and ``U = e₀``, writing ``e₀``, ``e₁`` for the frame's first two fields
    (the positions ``index_base`` and ``index_base + 1``: ``e_1``, ``e_2``
    on a frame with the default base). Then the form component of
    ``P_B(U, 0) − pr₂(U, 0) = (0, ι_{e₀}(e⁰ ∧ e¹))`` paired with ``e₁``
    normalizes to the literal ``1`` (and with ``e₀`` to ``0``): the gap
    is a 1-form with value 1 on a basis vector, hence non-zero by
    definition of a frame. Together with
    :func:`prove_b_field_projector_is_a_locality_projector` this shows
    a second locality projector besides ``pr₂``: uniqueness holds on
    ``ker ρ`` only.

    Why a witness: a normal form the engine merely fails to reduce is
    not a non-zero certificate (for
    ``B = df ∧ dg``, ``U = Π(B)`` the gap ``U(f)dg − U(g)df`` is zero by
    alternation, which the Cartan engine does not know).

    Returns ``(witness, at_e0, vector)``: ``⟨gap, e₁⟩ = 1`` (carrying
    the theorem), ``⟨gap, e₀⟩ = 0`` and ``vec(gap) = 0``."""
    if dim < 2:
        raise ValueError("the witness needs a frame of dimension ≥ 2 (a 2-form on a line is 0)")
    known = getattr(getattr(fr, "bundle", None), "dim", None)
    if known is not None and known != dim:
        raise ValueError(
            f"the frame's bundle has dimension {known}, not {dim} — a witness on "
            "inconsistent data certifies nothing"
        )
    from jacopy.core.pairing import Pairing
    from jacopy.core.wedge import Wedge

    co = fr.dual()
    # the frame's first two positions (its declared index base on; ``e₀``, ``e₁`` below are these two fields)
    first, second = fr.index_base, fr.index_base + 1
    e0, e1 = fr.field(first), fr.field(second)
    B = Wedge(co.field(first), co.field(second))
    gap_vec, gap_form = _pair_diff(b_field_projector(B, e0, Integer(0), registry=registry), (Integer(0), Integer(0)))
    engine = _engine(registry, concrete_frame=(fr, dim))
    # three claims, each its own goal (J-019) and the RECORDED engine
    # normalization: the witness ⟨gap, e₁⟩ = 1 (the theorem), then
    # ⟨gap, e₀⟩ = 0 and the vector component = 0
    def recorded(lhs, rhs, theorem=None):
        run = recorded_normal_form(engine, lhs, registry, partial=True)
        return certify_recorded(lhs, rhs, ProofChain(list(run.chain)), registry, exhausted=not run.converged,
                                generality="instance", theorem=theorem)

    witness = recorded(Pairing(gap_form, e1), Integer(1), theorem=dict(
        name="locality_projector_not_unique_off_ker_rho",
        statement="on a frame of dimension ≥ 2, P_B with B = e⁰∧e¹ is a locality projector "
        "(prove_b_field_projector_is_a_locality_projector) whose gap to pr₂ at e₀ is the "
        "1-form e¹ (value 1 on e₁): MC Prop 4.2's uniqueness holds on ker ρ only",
        from_axioms=(
            "frame of declared dimension (concrete basis positions: δ^a_b = [a = b])",
            "wedge evaluation and interior product definitions",
        ),
        notes="witnessed non-identity (a literal 1), not a failed reduction",
    ))
    return witness, recorded(Pairing(gap_form, e0), Integer(0)), recorded(gap_vec, Integer(0))
