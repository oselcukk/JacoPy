"""THE order judgment, correction round 1 (K-SAG F26-KO S-1, M-1, K-1, K-2, K-3, K-5; K1 M-1, K-1).

* ONE degree source: in a product of graded VALUES (forms, multivectors, ``Graded`` elements: the
  graded-commutative product) an ``AntiCommuting`` declaration is read against THE degree law. On an odd
  degree it says what the law says (the sign is the law's, against any partner); on an even degree it
  contradicts the degree, like ``Graded(0)`` + ``AntiCommuting``: never moved, never a sign or a zero. On an
  operator / an ungraded symbol (vector fields, ``ι_X``) it is the caller's own statement: two of them
  anticommute.
* A second reader of the sides' order (agreement on generic sections) asks THE order judgment first and
  refuses when it refuses.
* The wedge normal form reorders by THE order judgment (consistently odd ``AntiCommuting`` forms sort with
  the degree law's sign); the leading factor of the leading child leads the wedge, as in the product spelling.
* An accepted move records the raw order facts of every node of the moved factor's tree: a later
  declaration leaves the certificate unmet.
* The oracle has no model of a form / multivector / vector field declared ``NonCommuting`` /
  ``AntiCommuting``."""
from __future__ import annotations

import pytest

from jacopy.algorithms.normalize_alternating import normalize_alternating
from jacopy.algorithms.product_rule import product_rule
from jacopy.central.calculus.scalars import order_agreement_refusal, order_judgment
from jacopy.central.objects import forms, functions, vector_fields
from jacopy.central.objects.interior import Interior
from jacopy.central.tangent.exterior import d
from jacopy.central.tangent.tangent_expansion import tangent_engine
from jacopy.core.expr import Integer, Neg, Product, Sum, Symbol
from jacopy.core.pairing import Pairing
from jacopy.core.properties import AntiCommuting, Graded, NonCommuting
from jacopy.core.registry import PropertyRegistry
from jacopy.core.wedge import Wedge
from jacopy.proof.judgment import Status
from jacopy.proof.kernel.form_agreement import AgreementOnVectorFields
from jacopy.proof.registry_facts import facts_of, unmet
from jacopy.proof.result import prove
from jacopy.proof.strategies import ExpandAndSimplify, ProofFailure


def _world():
    reg = PropertyRegistry()
    f, g, h1, h2, f2 = functions("f g h1 h2 f2", registry=reg)
    reg.declare(f2, NonCommuting())
    (X,) = vector_fields("X")
    X1, X2 = vector_fields("X1 X2")
    a, b = forms("a b", degree=1)
    a1, a2 = forms("a1 a2", degree=1)
    w1, w2 = forms("w1 w2", degree=2)
    for s in (a1, a2):
        reg.declare(s, AntiCommuting())
    # AntiCommuting on an even form is refused when declared since K-SAG F26-T T0.0 gate r1 (K1 S-1: an
    # anticommuting element is odd), and on a vector field since gate r2 (ruling 1c: X·Y is the composition
    # X∘Y, operator degree 0; X is odd only in a wedge); these rows test THE order judgment's READ of such a
    # declaration, which stays sound without the declaration guards
    guard, joint = PropertyRegistry._order_declaration_conflict, PropertyRegistry._degree_system_conflict
    PropertyRegistry._order_declaration_conflict = lambda self, prop, expr=None, cls=None: None
    PropertyRegistry._degree_system_conflict = lambda self, prop, expr=None, cls=None: None
    try:
        for s in (w1, w2, X1, X2):
            reg.declare(s, AntiCommuting())
    finally:
        PropertyRegistry._order_declaration_conflict, PropertyRegistry._degree_system_conflict = guard, joint
    # h1, h2: functions declared AntiCommuting — ACCEPTED when made with both guards on (gate r2 lead decision:
    # a function symbol's Graded(0) and AntiCommuting are the caller's; THE order judgment reads them as a
    # conflict, never a sign or a zero)
    for s in (h1, h2):
        reg.declare(s, AntiCommuting())
    o1 = Symbol("o1")
    reg.declare(o1, AntiCommuting())
    reg.declare(o1, Graded(1))
    u = Symbol("u")
    reg.declare(u, AntiCommuting())
    return dict(reg=reg, f=f, g=g, h1=h1, h2=h2, f2=f2, X=X, X1=X1, X2=X2, a=a, b=b, a1=a1, a2=a2, w1=w1, w2=w2,
                o1=o1, u=u)


W = _world()
REG = W["reg"]
ENG = tangent_engine(registry=REG)
f, g, h1, h2, f2, X, X1, X2 = (W[k] for k in ("f", "g", "h1", "h2", "f2", "X", "X1", "X2"))
a, b, a1, a2, w1, w2, o1, u = (W[k] for k in ("a", "b", "a1", "a2", "w1", "w2", "o1", "u"))


def _status(lhs, rhs, engine=None):
    return prove(lhs, rhs, registry=REG, engine=engine).status


JUDGMENT = [
    ("even AntiCommuting forms: conflicting", w1, w2, Status.UNRECOGNIZED, None),
    ("even AntiCommuting form beside a function", w1, f, Status.UNRECOGNIZED, None),
    ("even AntiCommuting form with itself: no sign", w1, w1, Status.DEFINED, 0),
    ("odd AntiCommuting forms", a1, a2, Status.DEFINED, 1),
    ("odd AntiCommuting form beside a plain 1-form (the degree law)", a1, b, Status.DEFINED, 1),
    ("odd AntiCommuting form beside a function", a1, f, Status.DEFINED, 0),
    # gate r2 ruling 1c: a vector field is odd in no product it stands in both (operator 0, exterior 1)
    ("AntiCommuting vector fields: no parity", X1, X2, Status.UNRECOGNIZED, None),
    ("ungraded AntiCommuting beside a 1-form", u, a, Status.UNRECOGNIZED, None),
]


@pytest.mark.parametrize("label,left,right,status,parity", JUDGMENT, ids=[r[0] for r in JUDGMENT])
def test_one_degree_source_for_anticommuting(label, left, right, status, parity):
    verdict, delta = order_judgment(left, right, REG)
    assert verdict.status is status, (label, verdict)
    if status is Status.DEFINED:
        assert delta.parity() == parity, label
    else:
        assert delta is None


ENGINES = {"default": None, "tangent": ENG}

OPEN = [
    ("S-1 sort: even AntiCommuting forms past an operator", Product(w2, w1, Interior(X)),
     Neg(Product(w1, w2, Interior(X)))),
    ("S-1 agreement: even AntiCommuting forms commute", Product(w1, w2), Product(w2, w1)),
    ("S-1 agreement: even AntiCommuting wedge", Wedge(w1, w2), Wedge(w2, w1)),
    ("S-1: difference of the two orders", Sum(Product(w1, w2), Neg(Product(w2, w1))), Integer(0)),
    ("S-1: even AntiCommuting forms anticommute", Product(w1, w2), Neg(Product(w2, w1))),
    ("M-1 wrong twin: odd AntiCommuting forms commute", Wedge(a1, a2), Wedge(a2, a1)),
    ("K-5: ungraded AntiCommuting beside a 1-form", Product(u, a), Neg(Product(a, u))),
    ("K1 K-1: graded Leibniz past a conflicting wedge child", d(Wedge(Product(h1, a), b)),
     Sum(Wedge(d(Product(h1, a)), b), Neg(Wedge(Product(h1, a), d(b))))),
    ("K-2: a conflicting factor moved out of the second child", Wedge(a, Product(f2, b)),
     Product(f2, Wedge(a, b))),
    ("K-2: the product spelling of the same move", Product(a, Product(f2, b)), Product(f2, Wedge(a, b))),
    # gate r2 ruling 1c (KT r2 S-2): X1·X2 is the composition X1∘X2; (X·X)(f) = X(X(f)) ≠ 0 for X = ∂x, f = x²
    ("r2 1c: AntiCommuting vector fields do not anticommute", Product(X1, X2), Neg(Product(X2, X1))),
    ("r2 1c: an AntiCommuting vector field does not square to 0", Product(X1, X1), Integer(0)),
]

CLOSED = [
    ("M-1: odd AntiCommuting wedge", Wedge(a1, a2), Neg(Wedge(a2, a1))),
    ("M-1: odd AntiCommuting form and a plain 1-form", Wedge(a1, b), Neg(Wedge(b, a1))),
    ("M-1: odd AntiCommuting product", Product(a1, a2), Neg(Product(a2, a1))),
    ("M-1: odd AntiCommuting product with a plain 1-form", Product(a1, b), Neg(Product(b, a1))),
    ("M-1: odd AntiCommuting square", Product(a1, a1), Integer(0)),
    ("K-5: odd-degree AntiCommuting value beside a 1-form", Product(o1, a), Neg(Product(a, o1))),
    ("K-2: the leading factor of the leading child (wedge)", Wedge(Product(f2, a), b), Product(f2, Wedge(a, b))),
    ("K-2: the leading factor of the leading child (product)", Product(Product(f2, a), b),
     Product(f2, Wedge(a, b))),
    ("twin: plain 1-forms", Wedge(a, b), Neg(Wedge(b, a))),
    ("twin: graded Leibniz over a wedge", d(Wedge(a, b)), Sum(Wedge(d(a), b), Neg(Wedge(a, d(b))))),
]


@pytest.mark.parametrize("engine", sorted(ENGINES))
@pytest.mark.parametrize("label,lhs,rhs", OPEN, ids=[r[0] for r in OPEN])
def test_refused_on_every_engine(label, lhs, rhs, engine):
    assert _status(lhs, rhs, ENGINES[engine]) == "RESIDUAL", label


@pytest.mark.parametrize("engine", sorted(ENGINES))
@pytest.mark.parametrize("label,lhs,rhs", CLOSED, ids=[r[0] for r in CLOSED])
def test_correct_twins_close_on_every_engine(label, lhs, rhs, engine):
    assert _status(lhs, rhs, ENGINES[engine]) == "CLOSED", label


def test_wedge_normal_form_reads_the_order_judgment():
    assert normalize_alternating(Wedge(a2, a1), REG) == Neg(Wedge(a1, a2))  # the degree law's sign
    assert normalize_alternating(Wedge(w2, w1), REG) == Wedge(w2, w1)  # conflicting: left as it is
    assert normalize_alternating(Wedge(Product(f2, a), b), REG) == Product(f2, Wedge(a, b))  # nothing moves
    # f2 may not pass a: it stays in place, the wedge spelled as the product around it (F26-KO r3 K-2)
    assert normalize_alternating(Wedge(a, Product(f2, b)), REG) == Product(a, f2, b)
    assert normalize_alternating(Wedge(a, Product(f2, b)), REG) != Product(f2, Wedge(a, b))


def test_agreement_asks_the_order_judgment():
    assert order_agreement_refusal(Product(w1, w2), Product(w2, w1), REG)
    assert order_agreement_refusal(Product(u, a), Neg(Product(a, u)), REG)
    assert order_agreement_refusal(Product(a1, a2), Neg(Product(a2, a1)), REG) is None
    with pytest.raises(ProofFailure):
        AgreementOnVectorFields(sub_strategy=ExpandAndSimplify()).prove(Product(w1, w2), Product(w2, w1),
                                                                        registry=REG, engine=ENG)
    chain = AgreementOnVectorFields().prove(Wedge(a1, b), Neg(Wedge(b, a1)), registry=REG, engine=ENG)
    assert chain


def test_wedge_leibniz_never_passes_a_conflicting_child():
    """K1 M-1: the graded Leibniz rule over a WEDGE (product_rule._expand_act) asks THE order judgment of
    every child the operator passes; a conflicting child has no one degree, so no sign: the node stays."""
    node = d(Wedge(Product(h1, a), b))
    assert product_rule(node, REG) == node
    plain = product_rule(d(Wedge(Product(f, a), b)), REG)
    assert plain != d(Wedge(Product(f, a), b))  # the twin expands


def test_accepted_move_records_the_tree_and_a_later_declaration_unmeets_it():
    reg = PropertyRegistry()
    (k,) = functions("k", registry=reg)
    (Y,) = vector_fields("Y")
    (c,) = forms("c", degree=1)
    res = prove(Product(k, Pairing(c, Y)), Product(Pairing(c, Y), k), registry=reg)
    assert res.status == "CLOSED"
    facts = facts_of(res.requires)
    assert any(fa.expr == Y and fa.prop_cls is NonCommuting and fa.raw and not fa.declared for fa in facts)
    assert not unmet(facts, reg)
    later = PropertyRegistry()
    later.declare(k, Graded(0))
    later.declare(Y, NonCommuting())
    assert any(fa.expr == Y for fa in unmet(facts, later))


def test_oracle_has_no_model_of_a_declared_form_or_vector():
    pytest.importorskip("sympy")
    from jacopy.oracle import check_equal

    for lhs, rhs in ((Product(a1, a2), Neg(Product(a2, a1))), (Product(w1, w2), Product(w2, w1)),
                     (Product(X1, X2), Neg(Product(X2, X1)))):
        assert check_equal(lhs, rhs, registry=REG, samples=2, timeout=60).verdict == "UNSUPPORTED"
    assert check_equal(Product(a, b), Neg(Product(b, a)), registry=REG, samples=2, timeout=60).verdict == "AGREE"
