"""Soundness of the rules whose order requirements lane O declared (K-SAG F25-6
lane O; the pilot's soundness-test pattern).

For every slot-linearity rule that now declares ``Movable`` / ``Commutes``
(:func:`jacopy.central.calculus.scalars.pull_requirements`):

* with a plain function the requirements are admitted, the rule rewrites,
  and the model oracle never DISAGREEs on ``expr = rewrite(expr)`` — AGREE
  where it models the structure, UNSUPPORTED where it does not
  (:data:`UNSUPPORTED_WHEN_PLAIN`);
* with a function the caller also declared ``NonCommuting`` (the condition
  broken) the rule does not fire, and the oracle has no model of the
  declaration: ``expr = s·(pulled form)`` is UNSUPPORTED, never AGREE.

The oracle cannot model a non-commuting scalar, so the broken side is never a
DISAGREE; :data:`UNSUPPORTED_WHEN_BROKEN` lists that rather than claiming it.
"""
from __future__ import annotations

import pytest

pytest.importorskip("sympy")

from jacopy.central.objects import forms, functions, p_vectors, vector_fields  # noqa: E402
from jacopy.central.objects.multivector import PVector  # noqa: E402
from jacopy.core.expr import Product  # noqa: E402
from jacopy.core.multi_eval import MultiEval  # noqa: E402
from jacopy.core.pairing import Pairing  # noqa: E402
from jacopy.core.properties import AntiCommuting, NonCommuting  # noqa: E402
from jacopy.core.registry import PropertyRegistry  # noqa: E402
from jacopy.proof.judgment import admit  # noqa: E402

#: Every rule: the oracle has no model of a non-commuting scalar (the broken side).
UNSUPPORTED_WHEN_BROKEN = (
    "HeadScalarDefinition", "PairingVectorScalarDefinition", "PVectorEvalLinearityDefinition",
    "SharpVFLinearityDefinition", "NambuSharpLinearityDefinition", "SharpPairingLinearityDefinition",
    "MultiEvalArgLinearityDefinition", "InteriorVectorLinearityDefinition",
    "PartialEvalLinearityDefinition", "MultivectorInteriorLinearityDefinition",
    "TildeInteriorFormLinearityDefinition", "MetricValueBilinearityDefinition", "FramePairingScalarDefinition",
)
#: The oracle does not model an unregistered Poisson / Nambu structure ("owners-unknown"), a metric
#: evaluation (``MetricValue``) or a frame / coframe field without its proof record ("frame[proof record
#: unknown]"): the plain side is UNSUPPORTED there, never counted as AGREE.
UNSUPPORTED_WHEN_PLAIN = (
    "SharpVFLinearityDefinition", "NambuSharpLinearityDefinition", "SharpPairingLinearityDefinition",
    "MetricValueBilinearityDefinition", "FramePairingScalarDefinition",
)


def _cases():
    from jacopy.central.calculus.bracket_calculus import HeadScalarDefinition, PairingVectorScalarDefinition
    from jacopy.packages.poisson.core import PoissonStructure, PVectorEvalLinearityDefinition
    from jacopy.packages.poisson.koszul_forms import SharpVFLinearityDefinition
    from jacopy.packages.poisson.nambu import NambuPoissonStructure, NambuSharpLinearityDefinition
    from jacopy.packages.poisson.showcase import SharpPairingLinearityDefinition

    reg = PropertyRegistry()
    f, nc, ac = functions("f nc ac", registry=reg)
    reg.declare(nc, NonCommuting())
    reg.declare(ac, AntiCommuting())
    (X,) = vector_fields("X")
    a, b = forms("a b", degree=1)
    (pi,) = p_vectors("pi", degree=2)
    P = PoissonStructure(pi)
    N = NambuPoissonStructure(PVector("theta", degree=2))
    rows = []
    for s, label in ((f, "plain"), (nc, "broken")):
        rows += [
            # the head slot LEADS the evaluation: a NonCommuting function is pulled in place (THE
            # order-preserving pull, lead decision A of correction round 2) — "leading", not "broken"
            ("HeadScalarDefinition", "leading" if label == "broken" else label, HeadScalarDefinition(reg),
             Pairing(Product(s, a), X), Product(s, Pairing(a, X))),
            ("PairingVectorScalarDefinition", label, PairingVectorScalarDefinition(reg), Pairing(a, Product(s, X)),
             Product(s, Pairing(a, X))),
            ("PVectorEvalLinearityDefinition", label, PVectorEvalLinearityDefinition(reg),
             MultiEval(pi, Product(s, a), b, slot_kind="covector"), Product(s, MultiEval(pi, a, b, slot_kind="covector"))),
            ("SharpVFLinearityDefinition", label, SharpVFLinearityDefinition(P, reg), P.sharp_vf(Product(s, a)),
             Product(s, P.sharp_vf(a))),
            ("NambuSharpLinearityDefinition", label, NambuSharpLinearityDefinition(N, reg),
             N.sharp_vf(Product(s, a)), Product(s, N.sharp_vf(a))),
            ("SharpPairingLinearityDefinition", label, SharpPairingLinearityDefinition(P, reg),
             Pairing(b, Product(s, P.sharp_vf(a))), Product(s, Pairing(b, P.sharp_vf(a)))),
        ]
    # the head slot's broken condition: a function also declared AntiCommuting (no one degree) never leads
    rows.append(("HeadScalarDefinition", "broken", HeadScalarDefinition(reg), Pairing(Product(ac, a), X),
                 Product(ac, Pairing(a, X))))
    rows += _passing_rows(reg, f, nc, X, a)
    rows += _passing_rows_r6(reg, f, nc, X, a)
    return reg, rows


def _passing_rows(reg, f, nc, X, a):
    """The slot rules that declare what the pulled factor PASSES (K-SAG F26-KO r4 M-1, r5 item 1; K1 r5 M-b):
    the condition is broken by the pulled factor (``nc``) and, separately, by the passed head (a plain ``f``
    passing a ``NonCommuting`` head)."""
    from jacopy.algebra.derivation import Act
    from jacopy.central.calculus import MultiEvalArgLinearityDefinition
    from jacopy.central.calculus.interior_rules import InteriorVectorLinearityDefinition
    from jacopy.central.objects.interior import Interior

    (Y,) = vector_fields("Ysnd")
    (w,) = forms("wsnd", degree=2)
    (wn,) = forms("wnsnd", degree=2)
    (an,) = forms("ansnd", degree=1)
    reg.declare(wn, NonCommuting())
    reg.declare(an, NonCommuting())
    rows = []
    for s, label in ((f, "plain"), (nc, "broken")):
        rows += [
            ("MultiEvalArgLinearityDefinition", label, MultiEvalArgLinearityDefinition(reg),
             MultiEval(w, X, Product(s, Y), slot_kind="vector"), Product(s, MultiEval(w, X, Y, slot_kind="vector"))),
            ("InteriorVectorLinearityDefinition", label, InteriorVectorLinearityDefinition(reg),
             Act(Interior(Product(s, X)), a), Product(s, Act(Interior(X), a))),
        ]
    rows += [  # the passed head broken
        ("MultiEvalArgLinearityDefinition", "broken", MultiEvalArgLinearityDefinition(reg),
         MultiEval(wn, X, Product(f, Y), slot_kind="vector"), Product(f, MultiEval(wn, X, Y, slot_kind="vector"))),
        ("InteriorVectorLinearityDefinition", "broken", InteriorVectorLinearityDefinition(reg),
         Act(Interior(Product(f, X)), an), Product(f, Act(Interior(X), an))),
    ]
    return rows


def _passing_rows_r6(reg, f, nc, X, a):
    """The other slot rules that declare what the pulled factor passes (K-SAG F26-O K1 r6 M-1, merge
    MERGE-F26-OC): partial evaluation, the multivector interior, the twisted interior on forms, the metric
    value (its head passes nothing, the pulled factor only moves) and the frame pairing. Broken: by the pulled
    factor (``nc``) and, where the rule passes an operand, by a NonCommuting passed operand."""
    from jacopy.algebra.derivation import Act
    from jacopy.central.calculus.partial_eval_rules import PartialEvalLinearityDefinition
    from jacopy.central.objects import Tensor, partial_eval
    from jacopy.central.objects.frame import Coframe, Frame
    from jacopy.central.objects.multivector_interior import (
        MultivectorInterior, MultivectorInteriorLinearityDefinition)
    from jacopy.packages.generalized.r_twisted import TildeInterior, TildeInteriorFormLinearityDefinition
    from jacopy.packages.metric_affine.frame_components import FramePairingScalarDefinition
    from jacopy.packages.metric_affine.metric import MetricValue, MetricValueBilinearityDefinition

    (Y,) = vector_fields("Yr6")
    (Xn,) = vector_fields("Xnr6")
    s3, s3n = forms("s3r6 s3nr6", degree=3)
    w, wn = forms("wr6 wnr6", degree=2)
    P2, P2n = p_vectors("P2r6 P2nr6", degree=2)
    T = Tensor("Tr6", upper=0, lower=3)
    for s in (Xn, s3n, wn, P2n):
        reg.declare(s, NonCommuting())
    ea, ean = Coframe("er6").field("a"), Coframe("enr6").field("a")
    eb, ebn = Frame("er6").field("b"), Frame("enr6").field("b")
    reg.declare(ean, NonCommuting())
    pe, mvi = PartialEvalLinearityDefinition(reg), MultivectorInteriorLinearityDefinition(reg)
    tif, mv = TildeInteriorFormLinearityDefinition(reg), MetricValueBilinearityDefinition(reg)
    fp = FramePairingScalarDefinition(reg)

    def mvint(P, x):
        return Act(MultivectorInterior(P, multivector_degree=2), x)

    rows = []
    for s, label in ((f, "plain"), (nc, "broken")):
        rows += [
            ("PartialEvalLinearityDefinition", label, pe, partial_eval(s3, Product(s, X), None, None),
             Product(s, partial_eval(s3, X, None, None))),
            ("MultivectorInteriorLinearityDefinition", label, mvi, mvint(Product(s, P2), w), Product(s, mvint(P2, w))),
            ("TildeInteriorFormLinearityDefinition", label, tif, Act(TildeInterior(Product(s, a)), P2),
             Product(s, Act(TildeInterior(a), P2))),
            # the first slot leads (MERGE-F26-OC fix round 2, lead decision b): the NonCommuting factor is
            # pulled in place there; the broken row is the second slot (a moved factor)
            ("MetricValueBilinearityDefinition", "leading" if label == "broken" else label, mv,
             MetricValue("g", Product(s, X), Y), Product(s, MetricValue("g", X, Y))),
            ("MetricValueBilinearityDefinition", label, mv, MetricValue("g", X, Product(s, Y)),
             Product(s, MetricValue("g", X, Y))),
            ("FramePairingScalarDefinition", label, fp, Pairing(ea, Product(s, eb)), Product(s, Pairing(ea, eb))),
        ]
    rows += [  # the passed operand broken
        ("PartialEvalLinearityDefinition", "broken", pe, partial_eval(s3n, Product(f, X), None, None),
         Product(f, partial_eval(s3n, X, None, None))),
        # a non-alternating head: the earlier slot is passed too (r5 decision a)
        ("PartialEvalLinearityDefinition", "broken", pe, partial_eval(T, Xn, Product(f, Y), None),
         Product(f, partial_eval(T, Xn, Y, None))),
        ("MultivectorInteriorLinearityDefinition", "broken", mvi, mvint(Product(f, P2), wn), Product(f, mvint(P2, wn))),
        ("TildeInteriorFormLinearityDefinition", "broken", tif, Act(TildeInterior(Product(f, a)), P2n),
         Product(f, Act(TildeInterior(a), P2n))),
        ("FramePairingScalarDefinition", "broken", fp, Pairing(ean, Product(f, ebn)), Product(f, Pairing(ean, ebn))),
    ]
    return rows


REG, ROWS = _cases()


@pytest.mark.parametrize("name,label,rule,expr,pulled", ROWS, ids=[f"{r[0]}-{r[1]}" for r in ROWS])
def test_declared_order_requirements_are_sound(name, label, rule, expr, pulled):
    from jacopy.oracle import check_equal

    reqs = rule.requirements(expr)
    assert reqs is not None and type(rule).REQUIRES_DECLARED
    admitted = admit(reqs, REG, site=name)
    if label == "plain":
        assert rule._matches_shape(expr) and admitted, name
        verdict = check_equal(expr, rule.rewrite(expr), registry=REG, samples=2, timeout=120).verdict
        assert verdict == ("UNSUPPORTED" if name in UNSUPPORTED_WHEN_PLAIN else "AGREE"), (name, verdict)
    elif label == "leading":
        # pulled in place (requirement Leads): the rule fires; the oracle has no model of the declaration
        from jacopy.proof.judgment import Leads

        assert rule._matches_shape(expr) and admitted and any(isinstance(r, Leads) for r in reqs), name
        assert rule.rewrite(expr) == pulled, name
        verdict = check_equal(expr, pulled, registry=REG, samples=2, timeout=120).verdict
        assert name in UNSUPPORTED_WHEN_BROKEN and verdict == "UNSUPPORTED", (name, verdict)
    else:
        # the condition broken: the rule never fires, and the oracle never AGREEs
        assert not (rule._matches_shape(expr) and admitted), name
        verdict = check_equal(expr, pulled, registry=REG, samples=2, timeout=120).verdict
        assert name in UNSUPPORTED_WHEN_BROKEN and verdict == "UNSUPPORTED", (name, verdict)


def test_pull_requirements_refuse_the_broken_condition_directly():
    from jacopy.central.calculus.scalars import pull_requirements

    f, nc = (REG_F, REG_NC)
    (X,) = vector_fields("X")
    (a,) = forms("a", degree=1)
    assert admit(pull_requirements(Product(f, X), [f]), REG)
    assert not admit(pull_requirements(Product(nc, X), [nc]), REG)
    assert not admit(pull_requirements(Product(a, nc), [nc]), REG)


REG_F, REG_NC = ROWS[0][3].alpha.children[0], ROWS[6][3].alpha.children[0]
