"""
The algebroid Cartan calculus — ``d_E``, ``L^E``, ``ι``
from the pair ``(ρ_E, [·,·]_E)``.

This module *instantiates* the generic
:class:`~jacopy.central.calculus.bracket_calculus.BracketCalculus`
with an algebroid's anchor and bracket — exactly how the TM case
instantiates it with ``(id, [·,·]_Lie)``; no parallel
operator code. The canonical definitions are inherited verbatim:

* ``d_E`` — Palais intrinsic formula driven by ``ρ`` and ``[·,·]_E``:
  ``⟨d_E f, u⟩ = ρ(u)(f)`` (so ``d_E`` on functions COINCIDES with the
  coboundary ``D`` — provable, see
  :func:`prove_d_coincides_with_coboundary`), and
  ``(d_E α)(u,v) = ρ(u)(α(v)) − ρ(v)(α(u)) − α([u,v])`` on E-1-forms.
* ``L^E_u`` — core cases ``L^E_u f = ρ(u)(f)``, ``L^E_u v = [u,v]_E``
  plus the covariant-slot evaluation formula.
* ``ι_u`` — the generic slot-insertion interior product (bundle-blind
  by construction).

**Axiom-carrying operators.** For a
general ℝ-bilinear bracket the Palais/Koszul expression is an ORDERED
ℝ-multilinear map, not an exterior form:
``(d_E α)(u,u) = −α([u,u])``, which is nonzero on the Dorfman-type
``leibniz`` / ``almost-courant`` / ``courant`` levels. Hence:

* ``d_E`` is ALTERNATING only when ``antisymmetric`` is declared
  (the calculus is built with ``skew=alg.declares("antisymmetric")``).
  Otherwise every evaluation of ``d_E ω`` (p ≥ 1), of ``ι_u d_E ω`` and
  of ``L_u d_E ω`` is a plain multilinear ``MultiEval(…,
  alternating=False)`` in the Palais slot order (``ι_u`` inserts into
  the FIRST slot); a requested alternating evaluation is normalized to
  the plain one (``MultiEval`` flag protocol). Without
  right Leibniz it is not even ``C^∞``-multilinear (first slot), so it
  is a tensor only on almost-Lie algebroids (skew + right Leibniz).
* ``L^E_u`` acts on sections by the bracket, including on
  ``C^∞``-multiples: ``L^E_u(f v) = [u, f v]_E`` definitionally; the
  split ``ρ(u)(f) v + f [u,v]_E`` is the DECLARED ``right-leibniz``
  rule firing on that bracket (``right_leibniz=False`` on the calculus:
  the property is a declaration of the bracket, never structural).

**Conditional Cartan structure** — the theorems hold exactly under
their hierarchy declarations, and fail honestly otherwise:

* the Cartan magic formula ``L^E_u = d_E ι_u + ι_u d_E`` needs NO
  hierarchy axiom as an identity of the ordered evaluation formulas
  (any anchored bundle with an ℝ-bilinear bracket);
* ``d_E² = 0`` on functions ⟺ the anchor is a bracket morphism
  (closes under ``anchor-morphism``; under ``leibniz`` it closes by
  citing the anchor-morphism theorem instead);
* ``d_E² = 0`` on E-1-forms additionally needs the Leibniz-Jacobi
  identity, entering through Jacobiator-backed instance theorems
  (:func:`jacobi_combination_theorem`).
"""

from __future__ import annotations
from jacopy.core.trust import is_tangent_bundle

from typing import List, Optional, Tuple

from jacopy.algebra.derivation import Act
from jacopy.core.expr import Expr, Integer, Neg, Sum
from jacopy.core.multi_eval import MultiEval
from jacopy.core.pairing import Pairing
from jacopy.core.registry import PropertyRegistry
from jacopy.proof.chain import ProofChain
from jacopy.proof.step import ProofStep
from jacopy.proof.strategies import ExpandAndSimplify, ProofFailure
from jacopy.proof.theorems import Theorem, TheoremBook, cite
from jacopy.central.calculus import BracketCalculus, LieDerivative
from jacopy.central.objects.interior import Interior
from jacopy.central.algebroid.context import Algebroid
from jacopy.proof.declarations import Licence
from jacopy.proof.result import ProofResult, prove as _kernel_prove, prover


def algebroid_calculus(alg: Algebroid) -> BracketCalculus:
    """The bracket calculus of ``alg`` — ``(ρ_E, [·,·]_E)``.

    On the tangent algebroid this IS the TM Cartan calculus (the
    reduction is literal). Otherwise the calculus is ``alg``'s: its identity
    carries ``alg``'s carrier (name, bundle, anchor), so the ``d_E`` / ``L^E``
    of two same-named algebroids with another anchor or bundle are different
    operators, and ``alg`` owns the calculus' intrinsic rules.
    """
    if not isinstance(alg, Algebroid):
        raise TypeError("algebroid_calculus expects an Algebroid")
    if is_tangent_bundle(alg.bundle):
        from jacopy.central.tangent.exterior import CARTAN_TM

        return CARTAN_TM
    return BracketCalculus(
        f"Cartan-{alg.name}",
        anchor=alg.anchor,
        bracket=alg.bracket,
        d_name=f"d_{alg.name}",
        lie_name=f"L^{alg.name}",
        # d_E is an alternating form operator only for a skew bracket;
        # right Leibniz is a DECLARATION of an algebroid, whose
        # rule acts on [u, f v]_E — L^E never assumes it.
        skew=alg.declares("antisymmetric"),
        right_leibniz=False,
        bundle=alg.bundle,
        # WHY d_E is alternating: the algebroid's DECLARATION, recorded where used
        # (jacopy.core.trust.rely_on: the requirement its antisymmetry rule records)
        skew_source=Licence(alg, "antisymmetric") if alg.declares("antisymmetric") else None,
        # WHOSE calculus: alg's identity (carrier: name, bundle, anchor) enters
        # the identity of d_E and L^E, and alg owns the intrinsic rules (K-SAG
        # F25-I) — two same-named algebroids with another anchor or bundle have
        # different d's
        structure=alg,
    )


def evaluate(head: Expr, *args: Expr) -> Expr:
    """``head(args…)`` on sections. The alternation flag is decided by
    the :class:`MultiEval` constructor (``admits_alternation``): ``d_E``
    of a non-antisymmetric algebroid is evaluated plain-multilinearly."""
    if len(args) == 1:
        return Pairing(head, args[0])
    return MultiEval(head, *args, slot_kind="vector")


def d_E(alg: Algebroid, omega: Expr) -> Act:
    """``d_E ω`` — an inert node; evaluation expands via Palais."""
    if not isinstance(omega, Expr):
        raise TypeError("d_E expects an Expr form")
    return Act(algebroid_calculus(alg).d, omega)


def lie_E(alg: Algebroid, u: Expr) -> LieDerivative:
    """``L^E_u`` — the algebroid Lie derivative operator."""
    return algebroid_calculus(alg).lie(u)


def _engine(alg: Algebroid, registry: Optional[PropertyRegistry]):
    from jacopy.central.algebroid.algebroid_expansion import algebroid_engine

    return algebroid_engine(alg, registry=registry)


# --------------------------------------------------------------------- #
# Definitional checks (no hierarchy axioms needed)                       #
# --------------------------------------------------------------------- #


@prover()
def prove_d_on_functions(
    alg: Algebroid,
    u: Expr,
    f: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> ProofResult:
    """``⟨d_E f, u⟩ = ρ(u)(f)`` — the 0-form case of the definition."""
    return _kernel_prove(Pairing(d_E(alg, f), u), Act(alg.anchor(u), f), method=ExpandAndSimplify(), registry=registry, engine=_engine(alg, registry))


@prover()
def prove_d_coincides_with_coboundary(
    alg: Algebroid,
    u: Expr,
    f: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> ProofResult:
    """``⟨d_E f, u⟩ = ⟨Df, u⟩`` — the calculus' exterior derivative
    agrees on functions with the coboundary ``D`` (both are
    defined by ``ρ(u)(f)``; the design-coherence check)."""
    return _kernel_prove(Pairing(d_E(alg, f), u), Pairing(alg.D(f), u), method=ExpandAndSimplify(), registry=registry, engine=_engine(alg, registry))


@prover()
def prove_palais_on_one_forms(
    alg: Algebroid,
    alpha: Expr,
    u: Expr,
    v: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> ProofResult:
    """``(d_E α)(u, v) = ρ(u)(α(v)) − ρ(v)(α(u)) − α([u,v]_E)`` — the
    ordered formula, valid on every algebroid; the evaluation is
    alternating only under ``antisymmetric``."""
    lhs = evaluate(d_E(alg, alpha), u, v)
    rhs = Sum(
        Act(alg.anchor(u), Pairing(alpha, v)),
        Neg(Act(alg.anchor(v), Pairing(alpha, u))),
        Neg(Pairing(alpha, alg.bracket(u, v))),
    )
    return _kernel_prove(lhs, rhs, method=ExpandAndSimplify(), registry=registry, engine=_engine(alg, registry))


@prover()
def prove_lie_core_cases(
    alg: Algebroid,
    u: Expr,
    v: Expr,
    f: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> Tuple[ProofResult, ProofResult]:
    """``L^E_u f = ρ(u)(f)`` and ``L^E_u v = [u, v]_E``: two claims, one
    :class:`~jacopy.proof.result.ProofResult` each."""
    L = lie_E(alg, u)
    res_f = _kernel_prove(Act(L, f), Act(alg.anchor(u), f), method=ExpandAndSimplify(), registry=registry,
                          engine=_engine(alg, registry))
    res_v = _kernel_prove(Act(L, v), alg.bracket(u, v), method=ExpandAndSimplify(), registry=registry,
                          engine=_engine(alg, registry))
    return res_f, res_v


@prover()
def prove_cartan_magic_on_functions(
    alg: Algebroid,
    u: Expr,
    f: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> ProofResult:
    """``L^E_u f = (d_E ι_u + ι_u d_E) f`` — a THEOREM of the
    definitions; needs no hierarchy declaration."""
    iota = Interior(u)
    rhs = Sum(
        Act(algebroid_calculus(alg).d, Act(iota, f)),
        Act(iota, d_E(alg, f)),
    )
    return _kernel_prove(Act(lie_E(alg, u), f), rhs, method=ExpandAndSimplify(), registry=registry, engine=_engine(alg, registry))


@prover()
def prove_cartan_magic_on_one_forms(
    alg: Algebroid,
    u: Expr,
    alpha: Expr,
    v: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> ProofResult:
    """``⟨L^E_u α, v⟩ = ⟨(d_E ι_u + ι_u d_E) α, v⟩`` — again pure
    definitions: the magic formula predates the hierarchy."""
    iota = Interior(u)
    lhs = Pairing(Act(lie_E(alg, u), alpha), v)
    rhs = Sum(
        Pairing(Act(algebroid_calculus(alg).d, Act(iota, alpha)), v),
        Pairing(Act(iota, d_E(alg, alpha)), v),
    )
    return _kernel_prove(lhs, rhs, method=ExpandAndSimplify(), registry=registry, engine=_engine(alg, registry))


# --------------------------------------------------------------------- #
# Conditional Cartan: d² = 0 under the hierarchy                         #
# --------------------------------------------------------------------- #


@prover()
def prove_d_squared_zero_on_functions(
    alg: Algebroid,
    u: Expr,
    v: Expr,
    f: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
    engine=None,
) -> ProofResult:
    """``(d_E d_E f)(u, v) = 0`` — holds exactly when the anchor is a
    bracket morphism: the obstruction reduces to
    ``[ρ(u),ρ(v)](f) − ρ([u,v])(f)``.

    Closes under a declared ``anchor-morphism``; on a Leibniz
    algebroid pass an ``engine`` with the anchor-morphism theorem cited.
    Fails honestly otherwise.
    """
    lhs = evaluate(d_E(alg, d_E(alg, f)), u, v)
    return _kernel_prove(lhs, Integer(0), method=ExpandAndSimplify(), registry=registry, engine=engine if engine is not None else _engine(alg, registry))


def jacobi_combination_theorem(
    alg: Algebroid,
    u: Expr,
    v: Expr,
    w: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> Theorem:
    """The instance theorem
    ``[u,[v,w]] − [[u,v],w] − [v,[u,w]] = 0`` on a Jacobi-declared
    algebroid, derived through the Jacobiator node:
    ``J(u,v,w) = 0`` (declared) and ``J(u,v,w) = the combination``
    (definitional expansion with the declaration withheld).

    The citable bracket-level Jacobi fact — the algebroid analogue of
    the TM repair loop's vector-level bracket identities;
    ``d_E² = 0`` beyond functions consumes it.
    """
    from jacopy.central.algebroid.algebroid_expansion import algebroid_engine
    from jacopy.central.algebroid.operators import jacobiator
    from jacopy.central.algebroid.theorems import _without_jacobi

    if not alg.declares("jacobi"):
        raise ProofFailure(
            "the bracket-level Jacobi combination needs the 'jacobi' "
            f"declaration which {alg!r} does not make"
        )
    full = algebroid_engine(alg, registry=registry)
    noJ = algebroid_engine(_without_jacobi(alg), registry=registry)
    j = jacobiator(alg, u, v, w)

    out, jac_steps = full.expand(j)
    if out != Integer(0) or not jac_steps or jac_steps[0].before != j:
        raise ProofFailure(  # pragma: no cover - guarded above
            "Jacobi-combination derivation: J(u,v,w) did not vanish"
        )
    from jacopy.proof.normalize import normalize
    from jacopy.proof.result import _reversed_step

    # the definitional expansion J(u,v,w) -> combination (declaration
    # withheld), recorded as WHOLE-expression engine steps, read backwards,
    # then the declared Leibniz-Jacobi step J(u,v,w) -> 0: the record's chain
    # runs combination -> J(u,v,w) -> 0 and replays (K-SAG F25 round 2; it
    # was a three-step narrative before)
    nf = normalize(noJ, j, registry, rounds=8, inner_rounds=64, max_steps=1024, record=True, whole_steps=True)
    nf.require("Jacobi-combination derivation")
    combination = nf.expr
    back = [_reversed_step(s) for s in reversed(list(nf.chain))]
    chain = ProofChain(back + [jac_steps[0]])
    names = tuple(
        s._repr_inner() for s in (u, v, w)
    )
    return Theorem(
        name=f"jacobi_combination_{alg.name}_" + "_".join(names),
        statement=(
            f"[{names[0]},[{names[1]},{names[2]}]] − "
            f"[[{names[0]},{names[1]}],{names[2]}] − "
            f"[{names[1]},[{names[0]},{names[2]}]] = 0 on {alg.name}"
        ),
        lhs=combination,
        rhs=Integer(0),
        proof=chain,
        generality="instance",
        from_axioms=(f"Leibniz-Jacobi ({alg.name})",),
        notes="bracket-level Jacobi via the Jacobiator carrier node",
    ).with_structural_requires(registry)


@prover()
def prove_d_squared_zero_on_one_forms(
    alg: Algebroid,
    alpha: Expr,
    u: Expr,
    v: Expr,
    w: Expr,
    *,
    registry: Optional[PropertyRegistry] = None,
) -> ProofResult:
    """``(d_E d_E α)(u, v, w) = 0`` — needs the anchor morphism AND
    the Leibniz-Jacobi identity: the residual splits into anchor
    commutators (killed by the morphism) and a bracket-level Jacobi
    combination inside the ``α``-slot (killed by cited
    :func:`jacobi_combination_theorem` instances).

    Requires ``anchor-morphism``, ``jacobi`` AND ``antisymmetric``
    declared — ``d_E² = 0`` beyond functions is genuinely a LIE
    algebroid theorem: for a non-antisymmetric Leibniz bracket the
    residual double-bracket combination is NOT a Jacobi instance (the
    engine surfaced exactly this when the axiom was missing). Raises
    an honest :class:`ProofFailure` otherwise. Returns THE kernel's
    :class:`~jacopy.proof.result.ProofResult`; the cited instance
    theorems (replayed records, cited without ``allow_legacy``) are
    ``result.lemmas``.
    """
    from jacopy.algorithms.simplify import simplify

    missing = [
        d
        for d in ("anchor-morphism", "jacobi", "antisymmetric")
        if not alg.declares(d)
    ]
    if missing:
        raise ProofFailure(
            "d_E² = 0 on E-1-forms is not derivable here: the proof "
            f"needs the declarations {missing} which {alg!r} does not "
            "make"
        )
    used: List[Theorem] = []
    book = TheoremBook()
    engine = _engine(alg, registry)
    for triple in ((u, v, w), (v, u, w), (u, w, v)):
        thm = jacobi_combination_theorem(alg, *triple, registry=registry)
        if thm.name in book:
            continue
        book.add(thm)
        used.append(thm)
        cite(engine, book, thm.name)
        # The combination may surface with the opposite overall sign;
        # register the negated instance alongside: the same derivation run
        # inside the negation, between two recorded simplifications
        # (−C → −(C) → … → −0 → 0), a replayed chain
        neg_lhs, neg_chain = _negated_instance(thm, registry)
        thm_neg = Theorem(
            name=thm.name + "_neg",
            statement=f"−({thm.statement})",
            lhs=neg_lhs,
            rhs=Integer(0),
            proof=neg_chain,
            generality="instance",
            from_axioms=thm.from_axioms,
        ).with_structural_requires(registry)
        book.add(thm_neg)
        used.append(thm_neg)
        cite(engine, book, thm_neg.name)
    lhs = evaluate(d_E(alg, d_E(alg, alpha)), u, v, w)
    res = _kernel_prove(lhs, Integer(0), method=ExpandAndSimplify(), registry=registry, engine=engine)
    if res.status in ("CLOSED", "UNVERIFIED"):
        from jacopy.proof.result import Goal, certify

        return certify(Goal(lhs, Integer(0)), res.chain, registry=registry, lemmas=tuple(used))
    return res


def _negated_instance(thm: Theorem, registry):
    """``(−C simplified, chain)`` for a replayed record ``C = 0``
    (:func:`jacopy.proof.result.negated_chain`)."""
    from jacopy.proof.result import negated_chain

    return negated_chain(thm.lhs, thm.proof, registry)


# Unambiguous names of the algebroid Cartan theorems: the TM theorems
# of :mod:`jacopy.central.tangent` carry the
# bare names ``prove_cartan_magic_on_*`` / ``prove_d_squared_zero_on_*``
# with a different signature (no algebroid argument). The bare names
# stay importable here and on :mod:`jacopy.central.algebroid` (same
# function objects); the package ``__all__`` lists only these.
prove_algebroid_cartan_magic_on_functions = prove_cartan_magic_on_functions
prove_algebroid_cartan_magic_on_one_forms = prove_cartan_magic_on_one_forms
prove_algebroid_d_squared_zero_on_functions = prove_d_squared_zero_on_functions
prove_algebroid_d_squared_zero_on_one_forms = prove_d_squared_zero_on_one_forms
