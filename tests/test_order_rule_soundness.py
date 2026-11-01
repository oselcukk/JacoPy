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
)
#: The oracle does not model an unregistered Poisson / Nambu structure ("owners-unknown").
UNSUPPORTED_WHEN_PLAIN = (
    "SharpVFLinearityDefinition", "NambuSharpLinearityDefinition", "SharpPairingLinearityDefinition",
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
    return reg, rows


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
