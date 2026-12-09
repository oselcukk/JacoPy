"""
Agreement on generic vector fields: equality of k-forms from their values.

Two k-forms on one bundle are equal exactly when they take the same value
on every k-tuple of sections: a k-form is :math:`C^\\infty(M)`-multilinear
and alternating, so it is determined pointwise by its values, and k
GENERIC sections (fresh, declared nowhere, avoiding every name of the claim
and every name the registry speaks of) stand for arbitrary ones — whatever
the evaluated identity uses of them holds of every k-tuple. This is how the
library's Cartan theorems are stated (``prove_cartan_magic_on_one_forms``:
``⟨L_X ω, Y⟩ = ⟨ι_X dω, Y⟩ + ⟨d ι_X ω, Y⟩``); the strategy lets the
operator-level spelling (``L_X ω = ι_X dω + d ι_X ω``) close by the same
derivation.

Scope (default reject): both sides are typed by THE typing as forms of ONE
concrete degree ``k ≥ 1`` on one bundle (a numeral ``0`` side is that
space's zero). Never for an inhomogeneous side, a valued form, a symbolic
degree, a mixed tensor or an operator.

The expansion pipeline's fallback (:func:`with_form_agreement`) also proposes,
for two TANGENT vector fields, agreement on a generic function (a vector
field is the derivation of C∞(M) it is): the vector-field Jacobi identity
``[X, [Y, Z]] = [[X, Y], Z] + [Y, [X, Z]]`` closes by it.

Kernel discipline (KS-5): the evaluated sub-goal is proposed by
:class:`~jacopy.proof.strategies.ExpandAndSimplify` and judged by THE
kernel (:func:`~jacopy.proof.result.certified_premise`) before the
conclusion is minted over it; the probes are certified by THE generic
section judge (:func:`~jacopy.proof.kernel.extensionality.fresh_generic_section`)
and their registry reads are the step's hypotheses.
"""

from __future__ import annotations

from typing import Optional, Tuple

from jacopy.core.expr import Expr, Integer
from jacopy.core.interrupt import caller_interrupt
from jacopy.core.registry import PropertyRegistry
from jacopy.proof.chain import ProofChain
from jacopy.proof.step import ProofStep, _mint
from jacopy.proof.strategies import ExpandAndSimplify, ProofFailure, Strategy

#: the justification every agreement step records
JUSTIFICATION = "agreement on {k} generic vector field(s) (C∞-multilinearity and alternation of {k}-forms)"


def form_signature(lhs: Expr, rhs: Expr, registry=None) -> Optional[Tuple[int, object]]:
    """``(k, bundle)`` when both sides are forms of ONE concrete degree
    ``k ≥ 1`` on one bundle by THE typing (``bundle`` ``None`` = the
    tangent bundle's cotangent forms); a numeral ``0`` side takes the other
    side's space, and so does a side typed as the untyped zero. ``None`` for
    anything else — the strategy does not apply."""
    from jacopy.central.objects.kind import kind_of
    from jacopy.central.objects.operand import same_bundle

    kinds = [None if side == Integer(0) else kind_of(side, registry) for side in (lhs, rhs)]
    # a numeral 0, or a side THE typing reads as the untyped zero (``0(f)``), is the
    # zero of the other side's space (the zero rule: an untyped zero takes its slot's)
    typed = [k for k in kinds if k is not None and k.kind != "zero"]
    if not typed:
        return None
    degrees = set()
    for k in typed:
        if k.kind != "form" or k.concrete_degree is None or k.concrete_degree < 1:
            return None
        degrees.add(k.concrete_degree)
    if len(degrees) != 1:
        return None
    bundles = [k.bundle for k in typed]
    if len(bundles) == 2 and bundles[0] is not None and bundles[1] is not None \
            and not same_bundle(bundles[0], bundles[1]):
        return None
    if len(bundles) == 2 and (bundles[0] is None) != (bundles[1] is None):
        from jacopy.central.objects.operand import is_tangent_bundle

        other = bundles[0] if bundles[0] is not None else bundles[1]
        if not is_tangent_bundle(other):
            return None
    bundle = next((b for b in bundles if b is not None), None)
    return degrees.pop(), bundle


class AgreementOnVectorFields(Strategy):
    """``α = β`` for two k-forms from ``α(V₁, …, V_k) = β(V₁, …, V_k)`` on
    k certified generic sections (see the module docstring). The sub-proof
    runs with ``sub_strategy`` (default :class:`ExpandAndSimplify`) and is
    certified by THE kernel before the conclusion step is minted."""

    name = "AgreementOnVectorFields"

    def __init__(self, *, sub_strategy: Optional[Strategy] = None) -> None:
        from jacopy.proof.strategies import check_strategy

        self._sub = check_strategy(sub_strategy, "sub_strategy") if sub_strategy is not None else ExpandAndSimplify()

    def prove(
        self,
        lhs: Expr,
        rhs: Expr,
        *,
        registry: Optional[PropertyRegistry] = None,
        engine=None,
    ) -> ProofChain:
        from jacopy.central.objects.bundle import TM
        from jacopy.core.multi_eval import MultiEval
        from jacopy.core.registry import track_reads
        from jacopy.proof.kernel.extensionality import fresh_generic_section
        from jacopy.proof.registry_facts import facts_from_log
        from jacopy.proof.result import Goal, certified_premise  # noqa: WPS433 - result imports strategies

        sig = form_signature(lhs, rhs, registry)
        if sig is None:
            raise ProofFailure(
                "AgreementOnVectorFields applies to two forms of one concrete degree k >= 1 on one bundle only"
            )
        k, bundle = sig
        section_bundle = TM if bundle is None else bundle
        probes, avoid = [], [lhs, rhs]
        from jacopy.central.calculus.scalars import order_agreement_refusal  # noqa: WPS433 - THE order judgment
        with track_reads() as log:
            why = order_agreement_refusal(lhs, rhs, registry)  # recorded: the step relies on its answer
            if why:
                raise ProofFailure(f"AgreementOnVectorFields: {why}")
            for _ in range(k):
                cert = fresh_generic_section(bundle=section_bundle, avoid=tuple(avoid), hint="V", registry=registry)
                probes.append(cert)
                avoid.append(cert.atom)
        facts = tuple(dict.fromkeys(facts_from_log(log) + tuple(f for c in probes for f in c.registry_facts)))
        vs = tuple(c.atom for c in probes)

        # the zero map evaluates to zero by THE typed zero judgment, like any head
        sub_lhs, sub_rhs = (MultiEval(side, *vs, slot_kind="vector") for side in (lhs, rhs))
        names = ", ".join(v._repr_inner() for v in vs)
        try:
            sub_chain = self._sub.prove(sub_lhs, sub_rhs, registry=registry, engine=engine)
            sub_chain = certified_premise(Goal(sub_lhs, sub_rhs), sub_chain, registry=registry, engine=engine,
                                          what=f"the sub-proof on the generic vector fields {names}")
        except ProofFailure as exc:
            raise ProofFailure(f"AgreementOnVectorFields failed on {names}: {exc}",
                               residual=getattr(exc, "residual", None))
        parent = ProofStep(
            lhs,
            rhs,
            rule=self.name,
            key=("strategy", "agreement-on-vector-fields"),
            registry_facts=facts,
            justification=JUSTIFICATION.format(k=k) + f": {names}",
        )
        check = ProofStep(sub_lhs, sub_rhs, rule="check-on-vector-fields",
                          key=("strategy", "check-on-vector-fields"), justification=f"generic {names}")
        for s in sub_chain:
            check.add_child(s)
        parent.add_child(_mint(check))
        _mint(parent)
        return ProofChain([parent])


def vector_signature(lhs: Expr, rhs: Expr, registry=None):
    """``(bundle,)`` when both sides are VECTORS (a vector, or a multivector of
    degree 1) of one bundle by THE typing (a side typed as the untyped zero is
    that space's zero, at least one side not); ``None`` otherwise."""
    from jacopy.central.objects.bundle import TM
    from jacopy.central.objects.kind import kind_of
    from jacopy.central.objects.operand import same_bundle

    kinds = [kind_of(side, registry) for side in (lhs, rhs)]
    typed = [k for k in kinds if k.kind != "zero"]
    if not typed:
        return None
    for k in typed:
        if not (k.kind == "vector" or (k.kind == "multivector" and k.concrete_degree == 1)):
            return None
    bundles = [TM if k.bundle is None else k.bundle for k in typed]
    if len(bundles) == 2 and not same_bundle(bundles[0], bundles[1]):
        return None
    return (bundles[0],)


class AgreementOnCovectors(Strategy):
    """``V = W`` for two vectors of one bundle from ``⟨α, V⟩ = ⟨α, W⟩`` on a
    certified generic 1-form ``α`` of that bundle: the pairing is
    C∞-linear and non-degenerate fibrewise, so a vector is determined by its
    pairings with all covectors, and a generic one stands for every one (the
    dual of :class:`AgreementOnVectorFields`). The sub-goal is certified by
    THE kernel before the conclusion is minted over it."""

    name = "AgreementOnCovectors"

    def __init__(self, *, sub_strategy: Optional[Strategy] = None) -> None:
        from jacopy.proof.strategies import check_strategy

        self._sub = check_strategy(sub_strategy, "sub_strategy") if sub_strategy is not None else ExpandAndSimplify()

    def prove(
        self,
        lhs: Expr,
        rhs: Expr,
        *,
        registry: Optional[PropertyRegistry] = None,
        engine=None,
    ) -> ProofChain:
        from jacopy.core.pairing import Pairing
        from jacopy.core.registry import track_reads
        from jacopy.proof.kernel.extensionality import fresh_generic_form
        from jacopy.proof.registry_facts import facts_from_log
        from jacopy.proof.result import Goal, certified_premise  # noqa: WPS433 - result imports strategies

        sig = vector_signature(lhs, rhs, registry)
        if sig is None:
            raise ProofFailure("AgreementOnCovectors applies to two vectors of one bundle only")
        (bundle,) = sig
        from jacopy.central.calculus.scalars import order_agreement_refusal  # noqa: WPS433 - THE order judgment
        with track_reads() as log:
            why = order_agreement_refusal(lhs, rhs, registry)  # recorded: the step relies on its answer
            if why:
                raise ProofFailure(f"AgreementOnCovectors: {why}")
            cert = fresh_generic_form(bundle=bundle, avoid=(lhs, rhs), hint="α", registry=registry)
        facts = tuple(dict.fromkeys(facts_from_log(log) + tuple(cert.registry_facts)))
        alpha = cert.atom
        sub_lhs, sub_rhs = Pairing(alpha, lhs), Pairing(alpha, rhs)
        name = alpha._repr_inner()
        try:
            sub_chain = self._sub.prove(sub_lhs, sub_rhs, registry=registry, engine=engine)
            sub_chain = certified_premise(Goal(sub_lhs, sub_rhs), sub_chain, registry=registry, engine=engine,
                                          what=f"the sub-proof on the generic 1-form {name}")
        except ProofFailure as exc:
            raise ProofFailure(f"AgreementOnCovectors failed on {name}: {exc}",
                               residual=getattr(exc, "residual", None))
        parent = ProofStep(
            lhs,
            rhs,
            rule=self.name,
            key=("strategy", "agreement-on-covectors"),
            registry_facts=facts,
            justification=f"agreement on a generic 1-form (C∞-linearity of the pairing): {name}",
        )
        check = ProofStep(sub_lhs, sub_rhs, rule="check-on-covector",
                          key=("strategy", "check-on-covector"), justification=f"generic {name}")
        for s in sub_chain:
            check.add_child(s)
        parent.add_child(_mint(check))
        _mint(parent)
        return ProofChain([parent])


def _tangent_vector_sides(lhs: Expr, rhs: Expr, registry=None) -> bool:
    """Both sides TANGENT vector fields by THE judge
    (:func:`~jacopy.proof.kernel.extensionality.is_tangent_vector_field`;
    a side typed as the untyped zero is the zero vector field), at least one
    not zero."""
    from jacopy.central.objects.kind import kind_of
    from jacopy.proof.kernel.extensionality import is_tangent_vector_field

    judged = [is_tangent_vector_field(s, registry) for s in (lhs, rhs)]
    # a side THE typing reads as the untyped zero is the zero vector field
    return any(judged) and all(j or kind_of(s, registry).kind == "zero" for j, s in zip(judged, (lhs, rhs)))


def _agreement_proposal(goal, registry):
    """The agreement strategy for ``goal``'s sides, or ``None``."""
    lhs, rhs = goal.lhs, goal.rhs
    if form_signature(lhs, rhs, registry) is not None:
        return AgreementOnVectorFields()
    if _tangent_vector_sides(lhs, rhs, registry):
        from jacopy.proof.strategies import AgreementOnGenerators
        from jacopy.proof.validity import GenericFunctions

        return AgreementOnGenerators(GenericFunctions(avoid=(lhs, rhs), registry=registry))
    if vector_signature(lhs, rhs, registry) is not None:
        return AgreementOnCovectors()
    return None


def with_form_agreement(result, goal, engine, registry, max_steps, generality, owner, oracle):
    """THE default agreement proposals of the expansion pipeline (its
    fallback for a goal its normal forms left open): two k-forms of one
    degree on one bundle are tried by :class:`AgreementOnVectorFields`; two
    TANGENT vector fields by agreement on a generic function
    (:class:`~jacopy.proof.strategies.AgreementOnGenerators` over
    :class:`~jacopy.proof.validity.GenericFunctions`: a vector field is the
    derivation of C∞(M) it is). THE kernel judges the proposal. Any other
    verdict, and a proposal that does not close, leaves ``result`` as it is."""
    strategy = _agreement_proposal(goal, registry) if result.status == "RESIDUAL" else None
    if strategy is None:
        return result
    from jacopy.proof.result import _prove_by  # noqa: WPS433 - result calls this module

    from jacopy.errors import JacoPyError  # noqa: WPS433

    try:
        tried = _prove_by(strategy, goal, registry, engine, max_steps, generality, owner, oracle)
    except (RecursionError, JacoPyError):
        return result  # a documented refusal / budget, a goal too deep: the proposal changes nothing
    except Exception as exc:  # noqa: BLE001 - narrowed below: only an exception a caller's code raised
        if caller_interrupt(exc):
            raise  # the caller's interrupt passes (K-SAG F26 package follow-up round 2, item 2)
        from jacopy.proof.result import raised_in_callers_code  # noqa: WPS433

        if not raised_in_callers_code(exc):
            raise  # a library bug is never "the proposal did not close" (K-SAG F26 C, K4 A-3 / T1 K-5, R-25)
        return result
    return tried if tried.status == "CLOSED" else result


__all__ = ["AgreementOnCovectors", "AgreementOnVectorFields", "JUSTIFICATION", "form_signature", "vector_signature", "with_form_agreement"]
