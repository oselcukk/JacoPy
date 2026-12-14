"""THE order judgment, correction round 1 (K-SAG F26-KO S-1, M-1, K-1, K-2, K-3, K-5; K1 M-1, K-1).

* ONE degree source: in a product of graded VALUES (forms, multivectors, ``Graded`` elements: the
  graded-commutative product) the sign is THE degree law's. A parity is read from the degree alone: the
  per-object ``AntiCommuting`` declaration these rows once read is refused where it is made (K-SAG F26-T AC
  step; the refusal and the order relations of operators: ``test_contract_order_relations``). Two vector
  fields, ``X·Y`` the composition ``X∘Y``, never trade places by a degree.
* A second reader of the sides' order (agreement on generic sections) asks THE order judgment first and
  refuses when it refuses.
* The wedge normal form reorders by THE order judgment (odd forms sort with the degree law's sign); the
  leading factor of the leading child leads the wedge, as in the product spelling.
* An accepted move records the raw order facts of every node of the moved factor's tree: a later
  declaration leaves the certificate unmet.
* The oracle has no model of a form / vector field declared ``NonCommuting``."""
from __future__ import annotations

import pytest

from jacopy.algorithms.normalize_alternating import normalize_alternating
from jacopy.central.calculus.scalars import order_agreement_refusal, order_judgment
from jacopy.central.objects import forms, functions, vector_fields
from jacopy.central.objects.interior import Interior
from jacopy.central.tangent.exterior import d
from jacopy.central.tangent.tangent_expansion import tangent_engine
from jacopy.core.expr import Integer, Neg, Product, Sum, Symbol
from jacopy.core.pairing import Pairing
from jacopy.core.properties import Graded, NonCommuting
from jacopy.core.registry import PropertyRegistry
from jacopy.core.wedge import Wedge
from jacopy.errors import ProofFailure
from jacopy.proof.judgment import Status
from jacopy.proof.kernel.form_agreement import AgreementOnVectorFields
from jacopy.proof.registry_facts import facts_of, unmet
from jacopy.proof.result import prove


def _world():
    reg = PropertyRegistry()
    f, g, f2 = functions("f g f2", registry=reg)
    reg.declare(f2, NonCommuting())
    (X,) = vector_fields("X")
    X1, X2 = vector_fields("X1 X2")
    a, b = forms("a b", degree=1)
    a1, a2 = forms("a1 a2", degree=1)
    w1, w2 = forms("w1 w2", degree=2)
    (an,) = forms("an", degree=1)
    reg.declare(an, NonCommuting())
    (Xn,) = vector_fields("Xn")
    reg.declare(Xn, NonCommuting())
    o1 = Symbol("o1")
    reg.declare(o1, Graded(1))
    u = Symbol("u")
    return dict(reg=reg, f=f, g=g, f2=f2, X=X, X1=X1, X2=X2, a=a, b=b, a1=a1, a2=a2, w1=w1, w2=w2,
                an=an, Xn=Xn, o1=o1, u=u)


W = _world()
REG = W["reg"]
ENG = tangent_engine(registry=REG)
f, g, f2, X, X1, X2 = (W[k] for k in ("f", "g", "f2", "X", "X1", "X2"))
a, b, a1, a2, w1, w2, o1, u = (W[k] for k in ("a", "b", "a1", "a2", "w1", "w2", "o1", "u"))
an, Xn = W["an"], W["Xn"]


def _status(lhs, rhs, engine=None):
    return prove(lhs, rhs, registry=REG, engine=engine).status


JUDGMENT = [
    ("odd forms", a1, a2, Status.DEFINED, 1),
    ("odd form beside a plain 1-form (the degree law)", a1, b, Status.DEFINED, 1),
    ("odd form beside a function", a1, f, Status.DEFINED, 0),
    # a vector field composes: X1·X2 is X1∘X2, no degree trades them
    ("vector fields: no parity", X1, X2, Status.UNRECOGNIZED, None),
    ("ungraded symbol beside a 1-form", u, a, Status.UNRECOGNIZED, None),
]


@pytest.mark.parametrize("label,left,right,status,parity", JUDGMENT, ids=[r[0] for r in JUDGMENT])
def test_one_degree_source(label, left, right, status, parity):
    verdict, delta = order_judgment(left, right, REG)
    assert verdict.status is status, (label, verdict)
    if status is Status.DEFINED:
        assert delta.parity() == parity, label
    else:
        assert delta is None


ENGINES = {"default": None, "tangent": ENG}

OPEN = [
    ("S-1 sort: even forms past an operator", Product(w2, w1, Interior(X)),
     Neg(Product(w1, w2, Interior(X)))),
    ("S-1: even forms anticommute", Product(w1, w2), Neg(Product(w2, w1))),
    ("M-1 wrong twin: odd forms commute", Wedge(a1, a2), Wedge(a2, a1)),
    ("K-5: ungraded symbol beside a 1-form", Product(u, a), Neg(Product(a, u))),
    ("K-2: a conflicting factor moved out of the second child", Wedge(a, Product(f2, b)),
     Product(f2, Wedge(a, b))),
    ("K-2: the product spelling of the same move", Product(a, Product(f2, b)), Product(f2, Wedge(a, b))),
    # X1·X2 is the composition X1∘X2; (X·X)(f) = X(X(f)) ≠ 0 for X = ∂x, f = x²
    ("r2 1c: vector fields do not anticommute", Product(X1, X2), Neg(Product(X2, X1))),
    ("r2 1c: a vector field does not square to 0", Product(X1, X1), Integer(0)),
]

CLOSED = [
    ("M-1: odd wedge", Wedge(a1, a2), Neg(Wedge(a2, a1))),
    ("M-1: odd form and a plain 1-form", Wedge(a1, b), Neg(Wedge(b, a1))),
    ("M-1: odd product", Product(a1, a2), Neg(Product(a2, a1))),
    ("M-1: odd product with a plain 1-form", Product(a1, b), Neg(Product(b, a1))),
    ("M-1: odd square", Product(a1, a1), Integer(0)),
    ("K-5: odd-degree Graded value beside a 1-form", Product(o1, a), Neg(Product(a, o1))),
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
    assert normalize_alternating(Wedge(Product(f2, a), b), REG) == Product(f2, Wedge(a, b))  # nothing moves
    # f2 may not pass a: it stays in place, the wedge spelled as the product around it (F26-KO r3 K-2)
    assert normalize_alternating(Wedge(a, Product(f2, b)), REG) == Product(a, f2, b)
    assert normalize_alternating(Wedge(a, Product(f2, b)), REG) != Product(f2, Wedge(a, b))


def test_agreement_asks_the_order_judgment():
    assert order_agreement_refusal(Product(an, b), Neg(Product(b, an)), REG)
    assert order_agreement_refusal(Product(a1, a2), Neg(Product(a2, a1)), REG) is None
    chain = AgreementOnVectorFields().prove(Wedge(a1, b), Neg(Wedge(b, a1)), registry=REG, engine=ENG)
    assert chain


def test_a_symbol_of_no_degree_has_no_sign_on_any_route():
    """Fix round 4 (test audit r4 B-2): the AC step dropped ``order_agreement_refusal(u·a, −a·u)`` — ``u`` was a
    degree-less ``AntiCommuting`` symbol, a subject that is gone; the second reader refuses only a DECLARED
    conflict and answers ``None`` for the undeclared ``u`` (whose order judgment is UNRECOGNIZED). What the line
    protected — no sign for a factor of no degree — is locked here at the verdict: neither twin closes, by the
    order judgment or by the agreement strategy."""
    assert order_judgment(u, a, REG)[0].status is Status.UNRECOGNIZED
    for rhs in (Neg(Product(a, u)), Product(a, u)):
        for eng in (None, ENG):
            assert prove(Product(u, a), rhs, registry=REG, engine=eng).status != "CLOSED", (rhs, eng)
            assert prove(Product(u, a), rhs, registry=REG, engine=eng, method="search").status != "CLOSED"
        with pytest.raises(ProofFailure):
            AgreementOnVectorFields().prove(Product(u, a), rhs, registry=REG, engine=ENG)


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

    for lhs, rhs in ((Product(an, b), Neg(Product(b, an))), (Product(Xn, X), Neg(Product(X, Xn)))):
        assert check_equal(lhs, rhs, registry=REG, samples=2, timeout=60).verdict == "UNSUPPORTED"
    assert check_equal(Product(a, b), Neg(Product(b, a)), registry=REG, samples=2, timeout=60).verdict == "AGREE"
    assert check_equal(Product(a1, a2), Neg(Product(a2, a1)), registry=REG, samples=2,
                       timeout=60).verdict == "AGREE"
