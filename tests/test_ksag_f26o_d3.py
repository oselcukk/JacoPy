"""THE order judgment, correction round 3 (K-SAG F26-KO r3 M-1, M-2, M-3; K1 r3 M-1, K2; items 6, 7).

* M-1: the wedge normal form's MOVE-FREE rewrites (Neg pull-out, associativity, a product of forms read as
  their wedge, an R-constant, a leading function) run whatever the factors declare; the factors are sorted
  by adjacent swaps, each one THE order judgment's: a refused pair is never swapped, the factors on either
  side of it sort on their own, two equal adjacent factors are a zero only by an odd exponent. A function
  that may not pass a factor stays in place (``b ∧ f2·α = b·f2·α``).
* M-2: passing a head is a move: a factor pulled out of a pairing's vector slot, or folded into it by the
  pairing collection, commutes with the evaluated form first (``⟨α_n, f·X⟩ = f·⟨α_n, X⟩`` is refused).
* M-3: ``d(d(f)) = 0`` for ``f`` typed a function, a definitional rule that reads no order; its prover
  is proven without it (forms stay open).
* K1 r3 M-1 / K2: the alternation zero of a wedge in THE zero judgment and the bare slot canonicalization
  of a wedge ask THE order judgment.
* Item 7: a degree-0 operator passes a factor only when THE order judgment admits it (a function also
  declared ``AntiCommuting`` is passed by no rule)."""
from __future__ import annotations

import pytest

from jacopy.algebra.derivation import Act
from jacopy.algorithms.normalize_alternating import normalize_alternating
from jacopy.algorithms.symmetry_canon import canonicalize_by_symmetry
from jacopy.central.objects import forms, functions, vector_fields
from jacopy.central.objects.connection import connection
from jacopy.central.objects.interior import Interior
from jacopy.central.tangent.cartan import lie_derivative
from jacopy.central.tangent.cartan_rules import DSquaredZeroTypedDefinition
from jacopy.central.tangent.exterior import d
from jacopy.central.tangent.tangent_expansion import tangent_engine
from jacopy.core.expr import Integer, Neg, Power, Product, Sum
from jacopy.core.multi_eval import MultiEval
from jacopy.core.pairing import Pairing
from jacopy.core.properties import AntiCommuting, NonCommuting
from jacopy.core.registry import PropertyRegistry
from jacopy.core.wedge import Wedge
from jacopy.proof.kernel.extensionality import zero_reason
from jacopy.proof.registry_facts import facts_of, unmet
from jacopy.proof.result import prove


def _world():
    reg = PropertyRegistry()
    f, g, h1, f2, f3 = functions("f g h1 f2 f3", registry=reg)
    reg.declare(h1, AntiCommuting())
    reg.declare(f2, NonCommuting())
    reg.declare(f3, NonCommuting())
    X, Y = vector_fields("X Y")
    a, b, c = forms("a b c", degree=1)
    (w,) = forms("w", degree=2)
    an, a1, a2 = forms("an a1 a2", degree=1)
    reg.declare(an, NonCommuting())
    for s in (a1, a2):
        reg.declare(s, AntiCommuting())
    return dict(reg=reg, f=f, g=g, h1=h1, f2=f2, f3=f3, X=X, Y=Y, a=a, b=b, c=c, w=w, an=an, a1=a1, a2=a2)


W = _world()
REG = W["reg"]
ENG = tangent_engine(registry=REG)
f, g, h1, f2, f3, X, Y = (W[k] for k in ("f", "g", "h1", "f2", "f3", "X", "Y"))
a, b, c, w, an, a1, a2 = (W[k] for k in ("a", "b", "c", "w", "an", "a1", "a2"))
METHODS = {"expand": None, "search": "search"}
NABLA = connection("∇")
I2 = Integer(2)


def _status(lhs, rhs, method=None, registry=REG, engine=ENG):
    kw = {} if method is None else {"method": method}
    return prove(lhs, rhs, registry=registry, engine=engine, **kw).status


CLOSED = [
    # M-1: move-free rewrites of a wedge holding a NonCommuting factor
    ("M-1 (an^a)^b = an^a^b", Wedge(Wedge(an, a), b), Wedge(an, a, b)),
    ("M-1 an^(a^b) = an^a^b", Wedge(an, Wedge(a, b)), Wedge(an, a, b)),
    ("M-1 (-an)^a = -(an^a)", Wedge(Neg(an), a), Neg(Wedge(an, a))),
    ("M-1 an^(-a) = -(an^a)", Wedge(an, Neg(a)), Neg(Wedge(an, a))),
    ("M-1 (2 an)^a = 2 (an^a)", Wedge(Product(I2, an), a), Product(I2, Wedge(an, a))),
    ("M-1 an^(2 a) = 2 (an^a)", Wedge(an, Product(I2, a)), Product(I2, Wedge(an, a))),
    ("M-1 an^a^b = -an^b^a", Wedge(an, a, b), Neg(Wedge(an, b, a))),
    ("M-1 an^a1^a2 = -an^a2^a1", Wedge(an, a1, a2), Neg(Wedge(an, a2, a1))),
    ("M-1 an^a^a = 0", Wedge(an, a, a), Integer(0)),
    ("M-1 a^a^an = 0", Wedge(a, a, an), Integer(0)),
    ("M-1 an(X)^a = an(X)*a", Wedge(Pairing(an, X), a), Product(Pairing(an, X), a)),
    ("M-1 i_X(an^a) = an(X)*a - an^a(X)", Act(Interior(X), Wedge(an, a)),
     Sum(Product(Pairing(an, X), a), Neg(Wedge(an, Pairing(a, X))))),
    ("M-1 (df2^a)^b = df2^a^b", Wedge(Wedge(d(f2), a), b), Wedge(d(f2), a, b)),
    ("M-1 an*a1*a2 = -an*a2*a1", Product(an, a1, a2), Neg(Product(an, a2, a1))),
    ("M-1 an*a*a = 0", Product(an, a, a), Integer(0)),
    ("M-1 (an*a)^b = an^a^b", Wedge(Product(an, a), b), Wedge(an, a, b)),
    ("M-1 (an*a)^b = -(an*b)^a", Wedge(Product(an, a), b), Neg(Wedge(Product(an, b), a))),
    ("M-1 d((f2 a)^b) = df2^a^b + f2 da^b - f2 a^db", d(Wedge(Product(f2, a), b)),
     Sum(Wedge(d(f2), a, b), Product(f2, Wedge(d(a), b)), Neg(Product(f2, Wedge(a, d(b)))))),
    ("M-1 i_X(an^an) = an(X) an - an an(X) (order kept)", Act(Interior(X), Wedge(an, an)),
     Sum(Product(Pairing(an, X), an), Neg(Product(an, Pairing(an, X))))),
    # K-1 / K-2: a bare leading function, a function left in place
    ("K-1 f2^a = f2*a", Wedge(f2, a), Product(f2, a)),
    ("K-1 f2^a^b = f2 (a^b)", Wedge(f2, a, b), Product(f2, Wedge(a, b))),
    ("K-1 (f2^a)^b = f2 (a^b)", Wedge(Wedge(f2, a), b), Product(f2, Wedge(a, b))),
    ("K-2 b*((f2 a)^c) = b*f2*(a^c)", Product(b, Wedge(Product(f2, a), c)), Product(b, f2, Wedge(a, c))),
    # M-2 twins
    ("M-2 twin <a, f X> = f a(X)", Pairing(a, Product(f, X)), Product(f, Pairing(a, X))),
    ("M-2 twin i_{fX} a = f a(X)", Act(Interior(Product(f, X)), a), Product(f, Pairing(a, X))),
    ("M-2 twin i_{fX}(f2 a) = f2 f a(X)", Act(Interior(Product(f, X)), Product(f2, a)),
     Product(f2, f, Pairing(a, X))),
    ("M-2 twin <f2 a, f X> = f2 f a(X)", Pairing(Product(f2, a), Product(f, X)), Product(f2, f, Pairing(a, X))),
    # M-3: d∘d = 0
    ("M-3 d(d(f2)) = 0", d(d(f2)), Integer(0)),
    ("M-3 d(d(f2))^a = 0", Wedge(d(d(f2)), a), Integer(0)),
    ("M-3 d(d(h1)) = 0", d(d(h1)), Integer(0)),
    ("M-3 d(df2^a) = -df2^da", d(Wedge(d(f2), a)), Neg(Wedge(d(f2), d(a)))),
    ("M-3 d(d(f)) = 0", d(d(f)), Integer(0)),
    # items 6 / 7: Leibniz of a degree-0 operator
    ("item 6 L_X(f2 a) = X(f2) a + f2 L_X a", Act(lie_derivative(X), Product(f2, a)),
     Sum(Product(Act(X, f2), a), Product(f2, Act(lie_derivative(X), a)))),
    ("item 7 twin nabla_X(f2 Y) = f2 nabla_X Y + X(f2) Y", NABLA(X, Product(f2, Y)),
     Sum(Product(f2, NABLA(X, Y)), Product(Act(X, f2), Y))),
    ("item 7 twin nabla_X(f Y) = f nabla_X Y + X(f) Y", NABLA(X, Product(f, Y)),
     Sum(Product(f, NABLA(X, Y)), Product(Act(X, f), Y))),
]

OPEN = [
    # M-1: a real move past a NonCommuting factor, and the S-1 rows
    ("M-1 an^(f a) = f (an^a)", Wedge(an, Product(f, a)), Product(f, Wedge(an, a))),
    ("M-1 a^an^b = -b^an^a", Wedge(a, an, b), Neg(Wedge(b, an, a))),
    ("M-1 a^an^a = 0", Wedge(a, an, a), Integer(0)),
    ("M-1 a1*an*a1 = 0", Product(a1, an, a1), Integer(0)),
    ("M-1 an^a = -a^an", Wedge(an, a), Neg(Wedge(a, an))),
    ("M-1 a^(f2 b) = f2 (a^b)", Wedge(a, Product(f2, b)), Product(f2, Wedge(a, b))),
    ("M-1 (h1 a)^b = h1 (a^b)", Wedge(Product(h1, a), b), Product(h1, Wedge(a, b))),
    ("S-1 an^an = 0", Wedge(an, an), Integer(0)),
    ("S-1 an*an = 0", Product(an, an), Integer(0)),
    ("S-1 (an^an)^b = 0", Wedge(Wedge(an, an), b), Integer(0)),
    ("S-1 an^an^an = 0", Wedge(an, an, an), Integer(0)),
    ("S-1 (an+b)^(an+b) = 0", Wedge(Sum(an, b), Sum(an, b)), Integer(0)),
    ("S-1 i_X(an^an) = 0", Act(Interior(X), Wedge(an, an)), Integer(0)),
    # M-2: a plain function passing a NonCommuting head
    ("M-2 <f2 a, f X> = f f2 a(X)", Pairing(Product(f2, a), Product(f, X)), Product(f, f2, Pairing(a, X))),
    ("M-2 <f2 a, f X> = f <f2 a, X>", Pairing(Product(f2, a), Product(f, X)),
     Product(f, Pairing(Product(f2, a), X))),
    ("M-2 <an, f X> = f <an, X>", Pairing(an, Product(f, X)), Product(f, Pairing(an, X))),
    ("M-2 i_{fX}(f2 a) = f f2 a(X)", Act(Interior(Product(f, X)), Product(f2, a)), Product(f, f2, Pairing(a, X))),
    ("M-2 i_{fX}(an) = f an(X)", Act(Interior(Product(f, X)), an), Product(f, Pairing(an, X))),
    ("M-2 f2 f = f f2", Product(f2, f), Product(f, f2)),
    # item 7: a degree-0 operator never passes an ambiguous function
    ("item 7 nabla_X(h1 Y) = h1 nabla_X Y + X(h1) Y", NABLA(X, Product(h1, Y)),
     Sum(Product(h1, NABLA(X, Y)), Product(Act(X, h1), Y))),
    ("item 7 L_X(h1 a) = X(h1) a + h1 L_X a", Act(lie_derivative(X), Product(h1, a)),
     Sum(Product(Act(X, h1), a), Product(h1, Act(lie_derivative(X), a)))),
]


@pytest.mark.parametrize("method", sorted(METHODS))
@pytest.mark.parametrize("label,lhs,rhs", CLOSED, ids=[r[0] for r in CLOSED])
def test_closed_on_every_path(label, lhs, rhs, method):
    assert _status(lhs, rhs, METHODS[method]) == "CLOSED", label


@pytest.mark.parametrize("method", sorted(METHODS))
@pytest.mark.parametrize("label,lhs,rhs", OPEN, ids=[r[0] for r in OPEN])
def test_refused_on_every_path(label, lhs, rhs, method):
    assert _status(lhs, rhs, METHODS[method]) == "RESIDUAL", label


def test_the_wedge_normal_form_sorts_around_a_refused_factor():
    assert normalize_alternating(Wedge(an, b, a), REG) == Neg(Wedge(an, a, b))
    assert normalize_alternating(Wedge(b, a, an), REG) == Neg(Wedge(a, b, an))
    assert normalize_alternating(Wedge(a, an, b), REG) == Wedge(a, an, b)  # nothing passes an
    assert normalize_alternating(Wedge(an, an), REG) == Wedge(an, an)
    assert normalize_alternating(Wedge(an, a, a), REG) == Integer(0)
    assert normalize_alternating(Wedge(a, an, a), REG) == Wedge(a, an, a)
    # an in-place function: the wedge is the product around it, no factor moves
    assert normalize_alternating(Wedge(b, Product(f2, Wedge(a, c))), REG) == Product(b, f2, Wedge(a, c))
    assert normalize_alternating(Wedge(an, Product(f, a)), REG) == Product(an, f, a)
    # an ambiguous function is not even spelled in place
    assert normalize_alternating(Wedge(b, h1, a), REG) == Wedge(b, h1, a)


def test_a_pass_past_a_factor_records_and_a_later_declaration_unmeets_it():
    res = prove(Wedge(b, Product(f, a)), Neg(Product(f, Wedge(a, b))), registry=REG, engine=ENG)
    assert res.status == "CLOSED"
    facts = facts_of(res.requires)
    assert facts and not unmet(facts, REG)
    later = PropertyRegistry()
    later.declare(f, NonCommuting())
    assert any(fa.expr == f for fa in unmet(facts, later))


def test_a_degree_zero_leibniz_records():
    res = prove(NABLA(X, Product(f, Y)), Sum(Product(f, NABLA(X, Y)), Product(Act(X, f), Y)),
                registry=REG, engine=ENG)
    assert res.status == "CLOSED"
    later = PropertyRegistry()
    later.declare(f, AntiCommuting())
    assert any(fa.expr == f for fa in unmet(facts_of(res.requires), later))


def test_a_degree_zero_operator_over_a_wedge_never_passes_an_ambiguous_child():
    from jacopy.algorithms.product_rule import product_rule

    node = Act(lie_derivative(X), Wedge(Product(h1, a), b))
    assert product_rule(node, REG) == node
    plain = Act(lie_derivative(X), Wedge(Product(f, a), b))
    assert product_rule(plain, REG) != plain  # the twin expands


def test_the_bare_wedge_canonicalization_asks_the_order_judgment():
    assert canonicalize_by_symmetry(Wedge(an, an), REG) == Wedge(an, an)
    assert canonicalize_by_symmetry(Wedge(b, an), REG) == Wedge(b, an)
    assert canonicalize_by_symmetry(Wedge(an, b, a), REG) == Neg(Wedge(an, a, b))
    assert canonicalize_by_symmetry(Wedge(a, a), REG) == Integer(0)
    assert canonicalize_by_symmetry(Wedge(b, a), REG) == Neg(Wedge(a, b))


def test_the_alternation_zero_of_a_wedge_asks_the_order_judgment():
    assert zero_reason(Wedge(an, an), REG) is None
    assert zero_reason(MultiEval(Wedge(an, an), X, Y, slot_kind="vector"), REG) is None
    assert zero_reason(Wedge(w, w), REG) is None  # an even form: w ∧ w is no zero
    assert zero_reason(Wedge(a, a), REG) is not None
    assert zero_reason(Wedge(an, a, a), REG) is not None
    assert zero_reason(Wedge(a, an, a), REG) is None
    inv = Power(MultiEval(Wedge(an, an), X, Y, slot_kind="vector"), Integer(-1))
    assert _status(inv, inv) != "INVALID"


def test_the_d_squared_provers_are_proven_without_the_rule_they_back():
    from jacopy.central.tangent.cartan import prove_d_squared_zero_on_one_forms
    from jacopy.central.tangent.exterior import prove_d_squared_zero_on_functions

    assert any(isinstance(r, DSquaredZeroTypedDefinition) for r in tangent_engine(registry=REG).definitions)
    assert not any(isinstance(r, DSquaredZeroTypedDefinition)
                   for r in tangent_engine(registry=REG, d_squared=False).definitions)
    reg = PropertyRegistry()
    (h,) = functions("h", registry=reg)
    U, V, Z = vector_fields("U V Z")
    (om,) = forms("om", degree=1)
    for res in (prove_d_squared_zero_on_functions(h, U, V, registry=reg),
                prove_d_squared_zero_on_one_forms(om, U, V, Z, h, registry=reg)):
        chain = res.require()
        names = [str(getattr(s, "rule", "")) for s in chain.steps]
        assert not any("d² = 0 on functions" in n for n in names), names
    rule = DSquaredZeroTypedDefinition(REG)
    assert rule.matches(d(d(f2))) and not rule.matches(d(d(a)))  # functions only: forms stay the cited rule
    assert not rule.is_theorem  # a definitional unfolding (its derivation is the prover above)
    assert len(prove_d_squared_zero_on_one_forms(om, U, V, Z, h, registry=reg).lemmas) == 1
