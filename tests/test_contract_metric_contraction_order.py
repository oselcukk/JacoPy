"""The inverse-metric contraction does not drop a derivative written between its factors (K-SAG F26-T fix
round 8, item 2; gate r8 adversary S2).

``Σ_s g^{as}·X·g_{sb}`` is the operator ``f ↦ Σ_s g^{as} X(g_{sb} f)``: the vector field X written between the
two factors differentiates ``g_{sb}``. The contraction ``Σ_s g^{as} g_{sb} = δ^a_b`` pulled the two factors out of
the product wherever they stood and put δ in front, dropping ``Σ_s g^{as} X(g_{sb})``. On the real line with
``e = ∂_x``, ``g_11 = exp(x)``, X = e and a = b = 1, the left side on 1 is ``exp(−x)·∂_x(exp(x)) = 1`` and the
claimed right side 0. Two factors contract only when what stands between them acts by multiplication (a
``C^∞(M)`` function that may be passed, THE pull judgment ``is_pullable_scalar``); adjacent factors and factors
around a function still contract on every path.
"""

from __future__ import annotations

import jacopy
from jacopy.algebra.derivation import Act
from jacopy.central.objects import functions, vector_fields
from jacopy.central.objects.frame import FrameIndex, frame, kronecker_delta
from jacopy.core.expr import Integer, Product
from jacopy.core.indexed_sum import IndexedSum
from jacopy.core.registry import PropertyRegistry
from jacopy.proof import certify
from jacopy.proof.result import Goal, prove
from jacopy.proof.strategies import ExpandAndSimplify
from jacopy.proof.verifier import show_equal

PATHS = ("prove", "search", "eas", "certify", "show_equal")


def _closed(lhs, rhs, eng, reg):
    out = []
    for p in PATHS:
        try:
            if p == "prove":
                res = prove(lhs, rhs, engine=eng, registry=reg)
            elif p == "search":
                res = prove(lhs, rhs, engine=eng, registry=reg, method="search", prefer="shortest")
            elif p == "eas":
                res = prove(lhs, rhs, engine=eng, registry=reg, method=ExpandAndSimplify())
            elif p == "certify":
                chain = ExpandAndSimplify().prove(lhs, rhs, registry=reg, engine=eng)
                res = certify(Goal(lhs, rhs), chain, registry=reg, engine=eng)
            else:
                res = show_equal(lhs, rhs, engine=eng, registry=reg)
        except jacopy.errors.JacoPyError:
            continue
        if getattr(res, "status", "CLOSED") == "CLOSED":
            out.append(p)
    return out


def _setting():
    from jacopy.packages.metric_affine.metric import inverse_metric_component, metric
    from jacopy.packages.metric_affine.metric_affine_expansion import metric_affine_engine

    reg = PropertyRegistry()
    eng = metric_affine_engine(registry=reg)
    e, g = frame("e"), metric("g")
    (x,) = vector_fields("X")
    f, h = functions("f h", registry=reg)
    gi = inverse_metric_component(g, e, "a", "s")
    gv = g(e.field("s"), e.field("b"))
    return reg, eng, e, x, f, h, gi, gv


def _sigma(e, *factors):
    return IndexedSum(FrameIndex("s"), e, Product(*factors))


def test_a_derivative_between_the_factors_is_not_dropped():
    reg, eng, e, x, f, _, gi, gv = _setting()
    op = _sigma(e, gi, x, gv)
    assert _closed(Act(op, Integer(1)), Integer(0), eng, reg) == []
    assert _closed(Act(op, f), Act(Product(kronecker_delta("a", "b"), x), f), eng, reg) == []
    # the other order of the two factors, the same derivative between them
    assert _closed(Act(_sigma(e, gv, x, gi), Integer(1)), Integer(0), eng, reg) == []


def test_adjacent_factors_and_a_function_between_them_still_contract():
    reg, eng, e, x, f, h, gi, gv = _setting()
    delta = kronecker_delta("a", "b")
    assert _closed(Act(_sigma(e, gi, gv, x), Integer(1)), Integer(0), eng, reg) == list(PATHS)
    assert _closed(_sigma(e, gi, gv), delta, eng, reg) == list(PATHS)
    assert _closed(_sigma(e, gi, h, gv), Product(delta, h), eng, reg) == list(PATHS)
    # a derivative before both factors acts on the product, whose sum is the constant δ
    assert _closed(Act(_sigma(e, x, gi, gv), f), Act(Product(delta, x), f), eng, reg) == list(PATHS)
