"""Phase 2.5 round 2, lane T: rules that raised on an ill-typed operand.

* F25G K2 K-1: ``HeadSumDefinition`` distributed a head sum ``(P3 + f)(X, Y)``
  into an evaluation node that refuses to exist (a 3-vector evaluated on
  vector slots) and raised ``MultiEvalSlotError`` out of the normalizer.
* F25G K3 M-1: ``ι_{0·P2} w`` — the rebuild ``ι_{0·P2} → ι_0`` (zero
  absorption) contradicted the stated degree 2 with the numeral's degree 0
  and raised out of ``prove``; the true identity ``ι_{0·P2} w = 0`` did not
  close.

A rewrite never raises on an operand: the node stays as it is (the goal
stays open), and the true member of each family still closes.
"""

from jacopy.algebra.derivation import Act
from jacopy.central.calculus.bracket_calculus import HeadSumDefinition
from jacopy.central.objects import forms, functions, vector_fields
from jacopy.central.objects.multivector import p_vectors
from jacopy.central.objects.multivector_interior import (
    MultivectorInterior,
    MultivectorInteriorLinearityDefinition,
)
from jacopy.central.tangent.tangent_expansion import tangent_engine
from jacopy.core.expr import Integer, Product, Sum
from jacopy.core.multi_eval import MultiEval
from jacopy.core.registry import PropertyRegistry
from jacopy.proof.normalize import normalize
from jacopy.proof.result import prove


def _setup():
    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    X, Y = vector_fields("X Y")
    (P3,) = p_vectors("P3", degree=3)
    (P2,) = p_vectors("P2", degree=2)
    (w,) = forms("w", degree=2)
    (a, b) = forms("a b", degree=2)
    return reg, f, X, Y, P3, P2, w, a, b


def test_head_sum_with_an_ill_typed_term_stays_inert():
    reg, f, X, Y, P3, _, _, _, _ = _setup()
    node = MultiEval(Sum(P3, f), X, Y)
    assert not HeadSumDefinition().matches(node)
    out = normalize(tangent_engine(registry=reg), node, reg).expr  # no exception
    assert out == node


def test_head_sum_of_well_typed_terms_still_distributes():
    reg, _, X, Y, _, _, _, a, b = _setup()
    node = MultiEval(Sum(a, b), X, Y)
    rule = HeadSumDefinition()
    assert rule.matches(node)
    assert rule.rewrite(node) == Sum(MultiEval(a, X, Y), MultiEval(b, X, Y))
    assert prove(node, Sum(MultiEval(a, X, Y), MultiEval(b, X, Y)), engine=tangent_engine(registry=reg),
                 registry=reg).status == "CLOSED"


def test_interior_of_a_zero_bivector_keeps_its_degree():
    _, _, _, _, _, P2, _, _, _ = _setup()
    op = MultivectorInterior(Product(Integer(0), P2))
    rebuilt = op.with_slots(Integer(0))  # the zero absorption's rebuild
    assert rebuilt.multivector_degree == op.multivector_degree
    # a READ degree still contradicts a stated one
    import pytest
    from jacopy.errors import JacoPyValueError

    with pytest.raises(JacoPyValueError):
        MultivectorInterior(P2, multivector_degree=3)


def test_interior_of_a_zero_bivector_closes_and_never_raises():
    reg, _, _, _, _, P2, w, _, _ = _setup()
    op = MultivectorInterior(Product(Integer(0), P2))
    # the tangent engine has no ι_P rules, but ι_0 of the zero bivector is THE typed structural
    # zero (K-SAG F25-3, F25G2 K3 M-1: simplify absorbs a linear node of a zero operand) — closed,
    # without an exception; ι_{0·P2} w = w stays open on both engines
    assert prove(Act(op, w), Integer(0), engine=tangent_engine(registry=reg), registry=reg).status == "CLOSED"
    assert prove(Act(op, w), w, engine=tangent_engine(registry=reg), registry=reg).status != "CLOSED"
    eng = tangent_engine(registry=reg)
    eng.register(MultivectorInteriorLinearityDefinition(reg))
    assert prove(Act(op, w), Integer(0), engine=eng, registry=reg).status == "CLOSED"
    assert prove(Act(op, w), w, engine=eng, registry=reg).status != "CLOSED"
