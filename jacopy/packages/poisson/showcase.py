"""
The cotangent-algebroid showcase.

``(T*M, π♯, [·,·]_π)`` is a Lie algebroid — and in JacoPy this is a
PROVED statement, not a declared one: the axioms the abstract
declaration system treats as opt-in assumptions close mechanically
for the concrete Koszul structure:

* **right-Leibniz** ``[α, f·β]_π = f·[α,β]_π + (π♯α)(f)·β``
  (evaluation-level, generic vector field) — no assumption at all;
* **Poisson Jacobi** ``{f,{g,h}} + {g,{h,f}} + {h,{f,g}} = 0`` —
  under the DECLARED ``[π,π]_SN = 0``, via the two-leg tactic on the
  SN evaluation (honest failure without the declaration);
* **the Hamiltonian anchor-morphism** ``X_{{f,g}} = [X_f, X_g]`` —
  the anchor property on exact generators, again under the
  declaration (agreement on generators).

The one new definitional ingredient is the EVALUATION VIEW of the
Schouten bracket of an atomic bivector against exact 1-forms
(:class:`SNBivectorExactEvalDefinition`):

    [π, π](df, dg, dh) = 2·[ π(df, d π(dg, dh))
                           + π(dg, d π(dh, df))
                           + π(dh, d π(df, dg)) ],

the arity-level counterpart of the Palais formula for ``d`` — for an
ATOMIC bivector there is nothing more primitive to expand into. It is
guarded to exact arguments; the general-1-form version carries extra
``dα`` terms and arrives with the graded layer.
"""

from __future__ import annotations
from jacopy.core.trust import same_value as _same_value

from typing import List, Optional, Tuple

from jacopy.algebra.derivation import Act
from jacopy.bibliography import cite as bib_cite
from jacopy.algebra.lie_bracket_vf import LieBracketVF
from jacopy.brackets.base import BracketApply
from jacopy.core.expr import Expr, Integer, Neg, Product, Rational, Sum
from jacopy.core.multi_eval import MultiEval
from jacopy.core.pairing import Pairing
from jacopy.core.registry import PropertyRegistry
from jacopy.proof.chain import ProofChain
from jacopy.proof.expansion import Definition
from jacopy.proof.strategies import ExpandAndSimplify, ProofFailure
from jacopy.central.tangent.exterior import CARTAN_TM, d
from jacopy.central.tangent.schouten import SN
from jacopy.packages.poisson.core import (
    PoissonStructure,
    poisson_engine,
)
from jacopy.packages.poisson.koszul_forms import (
    KoszulBracketDefinition,
    SharpVFLinearityDefinition,
    koszul_bracket,
)
from jacopy.proof.result import Goal, ProofResult, prove as _kernel_prove, prover
from jacopy.proof.legs import leg_failed, reached


def _is_exact(expr: Expr) -> bool:
    from jacopy.central.calculus.bracket_calculus import (
        ExteriorDerivative,
        belongs_to,
    )

    return (
        isinstance(expr, Act)
        and isinstance(expr.op, ExteriorDerivative)
        and belongs_to(expr.op, CARTAN_TM)
    )


#: Public name of :func:`_is_exact` — ``expr`` is ``d(·)`` of the TM calculus
#: (used across packages and by the
#: example notebooks). Same function object; the private name stays.
is_exact_form = _is_exact


class SNBivectorExactEvalDefinition(Definition):
    """``[π,π](df, dg, dh) → 2·Σ_cyc π(df, d π(dg, dh))`` — the
    evaluation view of the Schouten square of an atomic bivector on
    EXACT 1-forms (guarded; the general version has extra ``dα``
    terms).

    Source: McMillan (2011), a doctoral dissertation (not a refereed
    journal), Sect. 3.1.1, p. 15."""

    #: a theorem written as a rule, accepted without a derivation (K-SAG F26 labelling round)
    accepted_theorem = True

    anchor = MultiEval
    source = bib_cite("McMillan2011", "Sect. 3.1.1, p. 15")

    def __init__(self, structure: PoissonStructure) -> None:
        self._structure = structure
        self.name = (
            f"SN evaluation ({structure.pi._repr_inner()}): "
            "[π,π](df,dg,dh) = 2Σ_cyc π(df, dπ(dg,dh))"
        )

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr)

    def _matches_shape(self, expr: Expr) -> bool:
        if not isinstance(expr, MultiEval):
            return False
        head = expr.head
        if not (
            isinstance(head, BracketApply)
            and head.bracket is SN
            and _same_value(head.a, self._structure.pi)
            and _same_value(head.b, self._structure.pi)
        ):
            return False
        return expr.arity == 3 and all(
            _is_exact(a) for a in expr.args
        )

    def rewrite(self, expr: Expr) -> Expr:
        pi = self._structure.pi
        a, b, c = expr.args

        def ev(x: Expr, y: Expr) -> Expr:
            return MultiEval(
                pi, x, y, alternating=True, slot_kind="covector"
            )

        return Product(
            Integer(2),
            Sum(
                ev(a, d(ev(b, c))),
                ev(b, d(ev(c, a))),
                ev(c, d(ev(a, b))),
            ),
        )


class SNBivectorGeneralEvalDefinition(Definition):
    """``[π,π](α, β, γ) → 2(⟨γ, [π♯α, π♯β]_VF⟩ − ⟨γ, π♯([α,β]_π)⟩)``
    — the evaluation view of the Schouten square on GENERAL 1-forms:
    the anchor-morphism-defect form. The defect
    ``D(α,β) = [π♯α, π♯β] − π♯[α,β]_π`` is tensorial and
    ``⟨γ, D(α,β)⟩ = ½[π,π](α,β,γ)``.

    Complementary to :class:`SNBivectorExactEvalDefinition`: the
    all-exact triple keeps the ``Σ_cyc`` shape (existing normal forms
    and cited-theorem lhs unchanged); this rule fires only when at
    least one argument is NOT exact. Consistency of the two views on
    exact arguments is a mechanical theorem
    (:func:`prove_sn_eval_views_agree_on_exacts`)."""

    #: a theorem written as a rule, accepted without a derivation (K-SAG F26 labelling round)
    accepted_theorem = True

    anchor = MultiEval

    def __init__(self, structure: PoissonStructure, registry=None) -> None:
        self._registry = registry  # THE typing's registry (positive site typing, K-SAG F25G)
        self._structure = structure
        self.name = (
            f"SN evaluation, general ({structure.pi._repr_inner()}): "
            "[π,π](α,β,γ) = 2⟨γ, [π♯α,π♯β] − π♯[α,β]_π⟩"
        )

    def matches(self, expr: Expr) -> bool:
        # positive typing (K-SAG F25G, lane T): the rule fires only on a TYPED
        # site — asked after the (cheap) shape test, where the rule would fire
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr, getattr(self, "_registry", None))

    def _matches_shape(self, expr: Expr) -> bool:
        if not isinstance(expr, MultiEval):
            return False
        head = expr.head
        if not (
            isinstance(head, BracketApply)
            and head.bracket is SN
            and _same_value(head.a, self._structure.pi)
            and _same_value(head.b, self._structure.pi)
        ):
            return False
        return expr.arity == 3 and not all(
            _is_exact(a) for a in expr.args
        )

    def rewrite(self, expr: Expr) -> Expr:
        # The Leibniz-expanded equivalent of the defect pairing —
        # ⟨γ,[V,W]⟩ = V⟨γ,W⟩ − ⟨L_V γ, W⟩ with V = π♯α, W = π♯β —
        # so every piece lives in the π-evaluation vocabulary the
        # Koszul expansions produce (a stuck ⟨γ,[π♯α,π♯β]⟩ pairing
        # would never meet its counterpart):
        #
        #   ½[π,π](α,β,γ) = (π♯α)(π(β,γ)) − π(β, L_{π♯α}γ)
        #                   − π([α,β]_π, γ).
        #
        # Deliberately NOT cyclically symmetrized: the symmetrized
        # form was tried and rejected — the three cyclic
        # legs are not mechanically inter-derivable (a collection
        # obstruction), which breaks the general id2/id3 instance
        # normal forms while not closing the general Jacobi either.
        from jacopy.central.tangent.exterior import CARTAN_TM as _C
        from jacopy.packages.poisson.core import SharpVF
        from jacopy.packages.poisson.koszul_forms import KoszulBracket

        pi = self._structure.pi
        a, b, c = expr.args

        def ev(x: Expr, y: Expr) -> Expr:
            return MultiEval(
                pi, x, y, alternating=True, slot_kind="covector"
            )

        return Product(
            Integer(2),
            Sum(
                Act(SharpVF(pi, a), ev(b, c)),
                Neg(ev(b, Act(_C.lie(SharpVF(pi, a)), c))),
                Neg(ev(KoszulBracket(pi, a, b), c)),
            ),
        )


def _contains_sharp(expr: Expr, P: PoissonStructure) -> bool:
    from jacopy.packages.poisson.core import SharpVF

    if isinstance(expr, SharpVF) and _same_value(expr.pi, P.pi):
        return True
    for c in expr.children:
        if _contains_sharp(c, P):
            return True
    slots = getattr(expr, "rewritable_slots", None)
    if slots:
        for s in slots:
            if _contains_sharp(s, P):
                return True
    op = getattr(expr, "op", None)
    if isinstance(op, Expr) and _contains_sharp(op, P):
        return True
    return False


class SharpPairingLinearityDefinition(Definition):
    """Pairing linearity in the VECTOR slot, guarded to slots whose
    tree contains a sharp vector field of this structure:
    ``⟨α, Σᵢ sᵢ·Vᵢ⟩ → Σᵢ sᵢ·⟨α, Vᵢ⟩``.

    The guard is what prevents ping-pong with the pairing-collection
    phase of ``simplify``: once the sharp evaluations consume the
    ``π♯``-cored pairings, regrouped leftovers no longer contain a
    sharp and the split stays quiet."""

    name = "sharp pairing linearity: ⟨α, Σ sᵢVᵢ⟩ = Σ sᵢ⟨α, Vᵢ⟩ (π♯ in the slot)"
    anchor = Pairing

    def __init__(
        self,
        structure: PoissonStructure,
        registry: Optional[PropertyRegistry] = None,
    ) -> None:
        self._structure = structure
        self._registry = registry

    def _scalar_split(self, term: Expr, alpha: Expr):
        # THE scalar pull-out (scalars.scalar_split, K-SAG F25-6 lane O, F25G5 K3e K-1: this rule had
        # its own copy, which moved a function declared NonCommuting and one behind an
        # operator): every pullable factor, one core left; the factor leaving the vector slot passes
        # the form written before it (``⟨α, f·V⟩``)
        from jacopy.central.calculus.scalars import scalar_split

        sign = False
        core = term
        if isinstance(core, Neg):
            sign = True
            core = core.arg
        split = scalar_split(core, self._registry, passes=(alpha,), anywhere=True, single_core=True)
        if split is not None:
            scalar, rest = split
            return sign, (list(scalar.children) if isinstance(scalar, Product) else [scalar]), rest
        return sign, [], core

    def matches(self, expr) -> bool:
        # positive typing (K-SAG F25-3, F25G2 T1 K-2, ratchet R-7): the rule
        # fires only on a TYPED site, asked after the shape test
        from jacopy.proof.kernel.extensionality import typed_site  # noqa: WPS433

        return self._matches_shape(expr) and typed_site(expr, getattr(self, "_registry", getattr(self, "_r", None)))

    def _roles(self, expr):
        # the slot carrying the sharp, read by ROLE (pairing_roles)
        from jacopy.packages.poisson.core import pairing_roles

        return pairing_roles(expr, lambda x: _contains_sharp(x, self._structure))

    def _matches_shape(self, expr: Expr) -> bool:
        roles = self._roles(expr)
        if roles is None:
            return False
        X = roles[0]
        if isinstance(X, (Sum, Neg)):
            return True
        _, scalars, _ = self._scalar_split(X, roles[1])
        return bool(scalars)

    def requirements(self, expr: Expr):
        """A pulled factor may move and commutes with the factors written
        before it (THE order judgment; K-SAG F25-6 lane O); a sum / negation
        split moves nothing."""
        from jacopy.central.calculus.scalars import pull_requirements

        roles = self._roles(expr)
        if roles is None or isinstance(roles[0], (Sum, Neg)):
            return ()
        X, alpha = roles[0], roles[1]
        _, scalars, _ = self._scalar_split(X, alpha)
        # the factor leaving the vector slot passes the form written before it (``⟨α, f·V⟩``; THE
        # written order of an evaluation, K-SAG F26-KO r4 M-2, r5 item 1)
        return pull_requirements(X, scalars, registry=self._registry, passes=(alpha,), module=True)

    def rewrite(self, expr: Expr) -> Expr:
        X, alpha, pair = self._roles(expr)
        if isinstance(X, Sum):
            return Sum(
                *(pair(t, alpha) for t in X.children)
            )
        if isinstance(X, Neg):
            return Neg(pair(X.arg, alpha))
        sign, scalars, core = self._scalar_split(X, alpha)
        out: Expr = Product(*scalars, pair(core, alpha))
        return Neg(out) if sign else out


def showcase_engine(
    P: PoissonStructure,
    *,
    registry: Optional[PropertyRegistry] = None,
    declare_poisson: bool = True,
):
    """The showcase engine: the Poisson/Koszul layer plus the bracket
    module structure and head-scalar pairing linearity (both needed by
    the evaluation-level algebroid-axiom proofs). ``declare_poisson``
    controls the ``[π,π]_SN = 0`` declaration."""
    from jacopy.central.calculus import HeadScalarDefinition
    from jacopy.central.tangent.lie_bracket import (
        LieBracketLeibnizDefinition,
    )

    engine = poisson_engine(
        registry=registry, structures=(P,) if declare_poisson else ()
    )
    if not declare_poisson:
        # definitional Poisson layer without the [π,π] declaration
        from jacopy.packages.poisson.core import (
            HamiltonianActionDefinition,
            PoissonBracketDefinition,
            SharpActionDefinition,
            SharpEvaluationDefinition,
        )

        engine.register(PoissonBracketDefinition(P, registry))
        engine.register(HamiltonianActionDefinition(P, registry))
        engine.register(SharpEvaluationDefinition(P))
        engine.register(SharpActionDefinition(P, registry))
    engine.register(KoszulBracketDefinition(P))
    engine.register(SharpVFLinearityDefinition(P, registry))
    engine.register(SNBivectorExactEvalDefinition(P))
    engine.register(SNBivectorGeneralEvalDefinition(P, registry))
    engine.register(SharpPairingLinearityDefinition(P, registry))
    engine.register(HeadScalarDefinition(registry))
    engine.register(LieBracketLeibnizDefinition(registry))
    return engine


# --------------------------------------------------------------------- #
# The algebroid axioms, proved                                           #
# --------------------------------------------------------------------- #


@prover()
def prove_koszul_right_leibniz(
    P: PoissonStructure,
    alpha: Expr,
    beta: Expr,
    f: Expr,
    Y: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> ProofResult:
    """``⟨[α, f·β]_π, Y⟩ = ⟨f·[α,β]_π + (π♯α)(f)·β, Y⟩`` — the
    algebroid RIGHT-LEIBNIZ axiom holds for the Koszul bracket,
    mechanically and with NO assumption (evaluated against the generic
    vector field ``Y``)."""
    lhs = Pairing(koszul_bracket(P, alpha, Product(f, beta)), Y)
    rhs = Pairing(
        Sum(
            Product(f, koszul_bracket(P, alpha, beta)),
            Product(Act(P.sharp_vf(alpha), f), beta),
        ),
        Y,
    )
    return _kernel_prove(lhs, rhs, method=ExpandAndSimplify(), registry=registry, engine=showcase_engine(P, registry=registry))


def _cyclic_jacobi_sum(P: PoissonStructure, f, g, h) -> Expr:
    return Sum(
        P.bracket(f, P.bracket(g, h)),
        P.bracket(g, P.bracket(h, f)),
        P.bracket(h, P.bracket(f, g)),
    )


@prover()
def prove_poisson_jacobi(
    P: PoissonStructure,
    f: Expr,
    g: Expr,
    h: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> ProofResult:
    """``{f,{g,h}} + {g,{h,f}} + {h,{f,g}} = 0`` — under the DECLARED
    ``[π,π]_SN = 0`` (the two-leg tactic on the SN evaluation):

    1. ``[π,π](df,dg,dh) = 2·Σ_cyc {f,{g,h}}`` (the evaluation view,
       declaration withheld),
    2. ``[π,π](df,dg,dh) = 0`` (the declaration),
    3. hence the cyclic sum vanishes.

    Returns THE kernel's :class:`~jacopy.proof.result.ProofResult` for
    ``Σ_cyc {f,{g,h}} = 0``: ``CLOSED`` — step 3 cites the two legs as
    records (``Σ → ½·[π,π](df,dg,dh) → 0``,
    :mod:`jacopy.proof.instances`; no hand-built step) and the
    requirements name the declaration — with the citable instance Theorem
    (its side the citing engine's normal form) as ``result.theorem``. A leg
    that does not close makes the result that leg's RESIDUAL / BUDGET.
    """
    from jacopy.proof.result import Goal, certify
    from jacopy.proof.theorems import Theorem
    from jacopy.central.tangent.schouten import sn_bracket

    sn_eval = MultiEval(
        sn_bracket(P.pi, P.pi),
        d(f),
        d(g),
        d(h),
        alternating=True,
        slot_kind="covector",
    )

    # Leg 1: the evaluation view (declaration withheld) — the sum of
    # nested brackets appears.
    eng_no_decl = showcase_engine(
        P, registry=registry, declare_poisson=False
    )
    jac = _cyclic_jacobi_sum(P, f, g, h)
    goal = Goal(jac, Integer(0))
    leg1 = _kernel_prove(
        jac,
        Product(Rational(1, 2), sn_eval),
        method=ExpandAndSimplify(),
        registry=registry,
        engine=eng_no_decl,
    )
    if not reached(leg1):
        return _leg_failed(goal, "SN evaluation", leg1)

    # Leg 2: the declaration kills the head.
    eng_decl = showcase_engine(P, registry=registry)
    leg2 = _kernel_prove(
        sn_eval,
        Integer(0),
        method=ExpandAndSimplify(),
        registry=registry,
        engine=eng_decl,
    )
    if not reached(leg2):
        return _leg_failed(goal, "declared [π,π] = 0", leg2)
    # Step 3 is DERIVED (jacopy.proof.instances): the two legs are cited as
    # records — Σ_cyc → ½·[π,π](df,dg,dh) → ½·0 — the declaration is the
    # one the second leg fired, named in the requirements.
    from jacopy.central.calculus.bracket_calculus import SlotZeroDefinition
    from jacopy.proof.instances import citing_rules, proved, zero_in_face
    from jacopy.proof.theorems import TheoremDefinition

    half = Theorem(name="[π,π] evaluation view of the cyclic sum", statement="Σ_cyc {f,{g,h}} = ½·[π,π](df,dg,dh)",
                   lhs=jac, rhs=Product(Rational(1, 2), sn_eval), proof=leg1.chain,
                   generality="instance").with_structural_requires(registry)
    kill = Theorem(name="declared [π,π]_SN = 0 at (df,dg,dh)", statement="[π,π](df,dg,dh) = 0", lhs=sn_eval,
                   rhs=Integer(0), proof=leg2.chain, generality="instance").with_structural_requires(registry)
    declared = citing_rules(eng_decl)
    try:
        zero = proved("Poisson-Jacobi instance (cited legs)", jac, Integer(0),
                      [TheoremDefinition(half), TheoremDefinition(kill)] + declared + [SlotZeroDefinition()],
                      registry=registry)
        # The citable lhs must match the CITING engine's normal form
        # (the π-evaluation shape), not the pretty bracket-value nodes.
        record = zero_in_face("Poisson-Jacobi instance", jac, [zero], engine=eng_no_decl, registry=registry,
                              extra=declared)
    except ProofFailure as exc:
        return ProofResult(goal=goal, status="RESIDUAL", residual=jac, chain=ProofChain([]),
                           reason="the two legs do not combine by citation: " + " ".join(str(exc).split())[:300])
    chain = zero.proof
    # (a degenerate instance whose normal form is 0 already keeps the goal as its side)
    normalized, record_proof = (jac, chain) if record is None else (record.lhs, record.proof)
    names = tuple(x._repr_inner() for x in (f, g, h))
    theorem = Theorem(
        name="poisson_jacobi_"
        + P.pi._repr_inner()
        + "_"
        + "_".join(names),
        statement=(
            "{%s,{%s,%s}} + {%s,{%s,%s}} + {%s,{%s,%s}} = 0"
            % (
                names[0], names[1], names[2],
                names[1], names[2], names[0],
                names[2], names[0], names[1],
            )
        ),
        lhs=normalized,
        rhs=Integer(0),
        proof=record_proof,
        generality="instance",
        from_axioms=(
            f"Poisson ({P.pi._repr_inner()}): [π, π]_SN = 0",
        ),
        notes="Jacobi ⟺ [π,π]_SN = 0, mechanized on the generators",
        source=(
            bib_cite("KosmannSchwarzbach2008", "Proposition 1"),
            bib_cite("Marle2008", "Prop. 6.1.2"),
        ),
    ).with_structural_requires(registry)
    return certify(goal, chain, registry=registry, theorem=theorem,
                   oracle_kw={"source": "prove_poisson_jacobi"})


def _leg_failed(goal, leg: str, sub) -> ProofResult:
    """THE builder verdict of a leg that did not reach its goal
    (:func:`jacopy.proof.legs.leg_failed`)."""
    return leg_failed(goal, leg, sub)


@prover()
def prove_sn_eval_views_agree_on_exacts(
    P: PoissonStructure,
    f: Expr,
    g: Expr,
    h: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> ProofResult:
    """The two evaluation views of the Schouten square agree on exact
    forms (consistency backing for the general rule):

        2⟨dh, [π♯df, π♯dg] − π♯[df,dg]_π⟩
            = 2·Σ_cyc π(df, d π(dg, dh)).

    Proved mechanically with the declaration WITHHELD (neither view
    is assumed; the ``L_X(df) → d(X(f))`` derived rule is opted in,
    a proved tangent-calculus theorem)."""
    from jacopy.algebra.lie_bracket_vf import LieBracketVF
    from jacopy.central.tangent.exterior import d as d_
    from jacopy.packages.poisson.core import SharpVF
    from jacopy.packages.poisson.koszul_forms import KoszulBracket
    from jacopy.packages.poisson.tilde import (
        LieDCommutationDefinition,
    )

    pi = P.pi

    def ev(x: Expr, y: Expr) -> Expr:
        return MultiEval(
            pi, x, y, alternating=True, slot_kind="covector"
        )

    lhs = Product(
        Integer(2),
        Pairing(
            d_(h),
            Sum(
                LieBracketVF(
                    SharpVF(pi, d_(f)), SharpVF(pi, d_(g))
                ),
                Neg(SharpVF(pi, KoszulBracket(pi, d_(f), d_(g)))),
            ),
        ),
    )
    rhs = Product(
        Integer(2),
        Sum(
            ev(d_(f), d_(ev(d_(g), d_(h)))),
            ev(d_(g), d_(ev(d_(h), d_(f)))),
            ev(d_(h), d_(ev(d_(f), d_(g)))),
        ),
    )
    engine = showcase_engine(P, registry=registry, declare_poisson=False)
    engine.register(LieDCommutationDefinition(registry))
    return _kernel_prove(lhs, rhs, method=ExpandAndSimplify(), registry=registry, engine=engine)


@prover()
def prove_hamiltonian_morphism(
    P: PoissonStructure,
    f: Expr,
    g: Expr,
    h: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> ProofResult:
    """``X_{{f,g}}(h) = [X_f, X_g](h)`` — the anchor property on the
    exact generators (equivalent to the Jacobi instance), under the
    declared Poisson structure. Mechanical: both sides reduce to
    nested brackets and the difference is the Jacobi combination,
    killed by the cited instance theorem."""
    from jacopy.proof.theorems import TheoremBook, cite

    lhs = Act(P.hamiltonian(P.bracket(f, g)), h)
    rhs = Act(LieBracketVF(P.hamiltonian(f), P.hamiltonian(g)), h)
    cited = prove_poisson_jacobi(P, f, g, h, registry=registry)
    if cited.status != "CLOSED" or cited.theorem is None:
        # the cited instance is not proved: the verdict on THIS goal
        return _leg_failed(Goal(lhs, rhs), "cited Poisson-Jacobi instance", cited)
    thm = cited.theorem
    book = TheoremBook()
    book.add(thm)
    engine = showcase_engine(P, registry=registry)
    # the residual may surface with the opposite overall sign: the
    # derived negation of the instance (no hand-written step)
    names = [thm.name]
    thm_neg = negated_instance(thm, engine, registry)
    if thm_neg is not None:
        book.add(thm_neg)
        names.append(thm_neg.name)
    cite(engine, book, *names)
    return _kernel_prove(lhs, rhs, method=ExpandAndSimplify(), registry=registry, engine=engine)


def negated_instance(thm, engine, registry):
    """``−lhs = 0`` from the instance record ``thm`` (``lhs = 0``), DERIVED
    (:func:`jacopy.proof.instances.negated`: the simplification of ``−lhs``
    read backwards, ``thm`` cited inside the negation) for citation on
    ``engine`` (whose declarations the citation needs); ``None`` when not
    derivable (then only ``thm`` is cited)."""
    from jacopy.proof.instances import citing_rules, negated
    from jacopy.proof.theorems import Theorem

    try:
        rec = negated(thm, name=thm.name + "_neg", registry=registry, declared=citing_rules(engine))
    except ProofFailure:
        return None
    if rec is None:
        return None
    return Theorem(name=thm.name + "_neg", statement=f"−({thm.statement})", lhs=rec.lhs, rhs=Integer(0),
                   proof=rec.proof, generality="instance",
                   from_axioms=thm.from_axioms).with_structural_requires(registry)
