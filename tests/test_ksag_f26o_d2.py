"""THE order judgment, correction round 2 (K-SAG F26-KO r2 S-1, M-1, M-2, M-3; lead decision A).

* The wedge normal form signs and zeroes by THE degree law only where THE order judgment admits every pair
  of its factors WITH THE degree law's exponent: a ``NonCommuting`` 1-form with itself is admitted with
  exponent 0 (``same_base``: ``an·an = an·an``), never the law's 1, so ``an ∧ an`` is no zero (a
  matrix-valued connection form has ``A ∧ A ≠ 0``; ``F = dA + A ∧ A``). Consistently odd forms keep their
  zero and their sign (``a1 ∧ a1 = 0``, ``a ∧ b = −b ∧ a``).
* Every accepted reordering / zero of the wedge normal form records the order reading of its factors: a
  later ``NonCommuting`` / ``AntiCommuting`` declaration leaves the certificate unmet. A slot symmetry
  (``w(X, Y) = −w(Y, X)``) is the map's declaration, not a move of factors: no record.
* THE order-preserving pull (one helper, :func:`~jacopy.central.calculus.scalars.order_leading_pull`): the
  LEADING functions of an expression are pulled out in their written order, a function declared
  ``NonCommuting`` included (nothing is passed): through a sign and a nested product of the wedge's leading
  child, the head slot of an evaluation, ``ι_X``, ``d`` and the graded Leibniz rule. A function also
  declared ``AntiCommuting`` (no one degree) is never pulled. A factor written behind another one (a
  wedge's second child, a slot behind the form) is moved by a pull: THE order judgment refuses it."""
from __future__ import annotations

import pytest

from jacopy.algebra.derivation import Act
from jacopy.algorithms.normalize_alternating import normalize_alternating
from jacopy.central.calculus.scalars import (
    order_judgment,
    order_leading_pull,
    order_permits_permutation,
    pull_requirements,
)
from jacopy.central.objects import forms, functions, vector_fields
from jacopy.central.objects.interior import Interior
from jacopy.central.tangent.exterior import d
from jacopy.central.tangent.tangent_expansion import tangent_engine
from jacopy.core.expr import Integer, Neg, Product, Sum
from jacopy.core.multi_eval import MultiEval
from jacopy.core.pairing import Pairing
from jacopy.core.properties import AntiCommuting, NonCommuting
from jacopy.core.registry import PropertyRegistry
from jacopy.core.wedge import Wedge
from jacopy.proof.judgment import Leads, Movable, Status, admit, judge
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
ENGINES = {"default": None, "tangent": ENG}
METHODS = {"expand": None, "search": "search"}


def _status(lhs, rhs, engine=None, method=None):
    kw = {} if method is None else {"method": method}
    return prove(lhs, rhs, registry=REG, engine=engine, **kw).status


OPEN = [
    # S-1: a NonCommuting 1-form wedged with itself
    ("S-1 an^an = 0", Wedge(an, an), Integer(0)),
    ("S-1 an*an = 0", Product(an, an), Integer(0)),
    ("S-1 (an+b)^(an+b) = 0", Wedge(Sum(an, b), Sum(an, b)), Integer(0)),
    ("S-1 an^an^an = 0", Wedge(an, an, an), Integer(0)),
    ("S-1 (an^an)^b = 0", Wedge(Wedge(an, an), b), Integer(0)),
    ("S-1 an^an^b = 0", Wedge(an, an, b), Integer(0)),
    ("S-1 an^an = -an^an", Wedge(an, an), Neg(Wedge(an, an))),
    ("S-1 2 an^an = 0", Product(Integer(2), Wedge(an, an)), Integer(0)),
    ("S-1 d(an^an) = 0", d(Wedge(an, an)), Integer(0)),
    ("S-1 i_X(an^an) = 0", Act(Interior(X), Wedge(an, an)), Integer(0)),
    ("S-1 (an^an)(X,Y) = 0", MultiEval(Wedge(an, an), X, Y, slot_kind="vector"), Integer(0)),
    # M-2 / M-3: what the order-preserving pull refuses
    ("M-2 order change of two NonCommuting functions", Wedge(Product(f3, f2, a), b), Product(f2, f3, Wedge(a, b))),
    ("M-2 a function out of the second child", Wedge(a, Product(f2, b)), Product(f2, Wedge(a, b))),
    ("M-2 a function behind a form", Wedge(Product(a, f2), b), Product(f2, Wedge(a, b))),
    ("M-2 an ambiguous function leading", Wedge(Product(h1, a), b), Product(h1, Wedge(a, b))),
    ("M-2 an ambiguous function behind a sign", Wedge(Neg(Product(h1, a)), b), Neg(Product(h1, Wedge(a, b)))),
    ("M-2 an ambiguous function behind a plain one", Wedge(Product(g, h1, a), b), Product(g, h1, Wedge(a, b))),
    ("M-3 d of an ambiguous multiple", d(Product(h1, a)), Sum(Wedge(d(h1), a), Product(h1, d(a)))),
    ("M-3 head slot, ambiguous", Pairing(Product(h1, a), X), Product(h1, Pairing(a, X))),
    ("M-3 interior, ambiguous", Act(Interior(X), Product(h1, a)), Product(h1, Act(Interior(X), a))),
    ("M-3 interior vector slot (read behind the form)", Act(Interior(Product(f2, X)), a),
     Product(f2, Pairing(a, X))),
    ("M-3 pairing vector slot (behind the form)", Pairing(a, Product(f2, X)), Product(f2, Pairing(a, X))),
    ("M-3 evaluation slot behind another", MultiEval(w, X, Product(f2, Y), slot_kind="vector"),
     Product(f2, MultiEval(w, X, Y, slot_kind="vector"))),
    ("M-3 swap of a NonCommuting function", Product(f2, f), Product(f, f2)),
    # item 5 (cross, KC r2): an application carries the order declarations of its argument
    ("item 5 X(f2) g = g X(f2)", Product(Act(X, f2), g), Product(g, Act(X, f2))),
    ("item 5 X(h1) g = g X(h1)", Product(Act(X, h1), g), Product(g, Act(X, h1))),
]

CLOSED = [
    ("S-1 twin a1^a1 = 0", Wedge(a1, a1), Integer(0)),
    ("S-1 twin a1*a1 = 0", Product(a1, a1), Integer(0)),
    ("S-1 twin a^a = 0", Wedge(a, a), Integer(0)),
    ("S-1 twin a^b = -b^a", Wedge(a, b), Neg(Wedge(b, a))),
    ("S-1 twin a1^a2 = -a2^a1", Wedge(a1, a2), Neg(Wedge(a2, a1))),
    ("S-1 twin an^an = an^an", Wedge(an, an), Wedge(an, an)),
    ("M-2 (f2 a)^b = f2 (a^b)", Wedge(Product(f2, a), b), Product(f2, Wedge(a, b))),
    ("M-2 (-(f2 a))^b = -f2 (a^b)", Wedge(Neg(Product(f2, a)), b), Neg(Product(f2, Wedge(a, b)))),
    ("M-2 (g f2 a)^b = g f2 (a^b)", Wedge(Product(g, f2, a), b), Product(g, f2, Wedge(a, b))),
    ("M-2 (f2 f3 a)^b = f2 f3 (a^b)", Wedge(Product(f2, f3, a), b), Product(f2, f3, Wedge(a, b))),
    ("M-3 d(f2 a) = df2^a + f2 da", d(Product(f2, a)), Sum(Wedge(d(f2), a), Product(f2, d(a)))),
    ("M-3 i_X(f2 a) = f2 i_X a", Act(Interior(X), Product(f2, a)), Product(f2, Act(Interior(X), a))),
    ("M-3 <f2 a, X> = f2 <a, X>", Pairing(Product(f2, a), X), Product(f2, Pairing(a, X))),
    ("M-3 d((f2 a)^b) Leibniz", d(Wedge(Product(f2, a), b)),
     Sum(Wedge(d(Product(f2, a)), b), Neg(Wedge(Product(f2, a), d(b))))),
    ("twin <f a, X> = f <a, X>", Pairing(Product(f, a), X), Product(f, Pairing(a, X))),
    ("twin <a, f X> = f <a, X>", Pairing(a, Product(f, X)), Product(f, Pairing(a, X))),
    ("item 5 twin X(f) g = g X(f)", Product(Act(X, f), g), Product(g, Act(X, f))),
]


@pytest.mark.parametrize("method", sorted(METHODS))
@pytest.mark.parametrize("label,lhs,rhs", OPEN, ids=[r[0] for r in OPEN])
def test_refused_on_every_path(label, lhs, rhs, method):
    assert _status(lhs, rhs, ENG, METHODS[method]) == "RESIDUAL", label


@pytest.mark.parametrize("method", sorted(METHODS))
@pytest.mark.parametrize("label,lhs,rhs", CLOSED, ids=[r[0] for r in CLOSED])
def test_correct_twins_close_on_every_path(label, lhs, rhs, method):
    assert _status(lhs, rhs, ENG, METHODS[method]) == "CLOSED", label


@pytest.mark.parametrize("engine", sorted(ENGINES))
def test_s1_default_engine_too(engine):
    assert _status(Wedge(an, an), Integer(0), ENGINES[engine]) == "RESIDUAL"
    assert _status(Wedge(a1, a1), Integer(0), ENGINES[engine]) == "CLOSED"


def test_the_permutation_uses_the_judgments_exponent():
    verdict, delta = order_judgment(an, an, REG)
    assert verdict.status is Status.DEFINED and delta.parity() == 0  # same_base: an·an = an·an
    assert not order_permits_permutation([an, an], REG)  # the degree law's exponent is 1: no reordering
    assert order_permits_permutation([a1, a1], REG)  # odd AntiCommuting: the judgment's 1 is the law's
    assert normalize_alternating(Wedge(an, an), REG) == Wedge(an, an)
    assert normalize_alternating(Wedge(a1, a1), REG) == Integer(0)
    # a nested wedge / a product child brings its factors to the flattened check
    assert normalize_alternating(Wedge(Wedge(an, an), b), REG) != Integer(0)
    from jacopy.algorithms.normalize_alternating import _normalize_wedge

    assert _normalize_wedge(Wedge(Product(an, an), b), REG) != Integer(0)
    assert _normalize_wedge(Wedge(Wedge(an, an), b), REG) != Integer(0)
    assert _normalize_wedge(Wedge(Wedge(a1, a1), b), REG) == Integer(0)


def test_an_application_carries_its_arguments_declarations():
    """Item 5 (cross, KC r2): THE order profile of ``X(f2)`` reads ``f2``'s ``NonCommuting``; the twin
    ``X(f)·g = g·X(f)`` closes and records the reading (a later ``NonCommuting`` on ``f`` unmeets it)."""
    assert order_judgment(Act(X, f2), g, REG)[0].status is Status.UNRECOGNIZED
    res = prove(Product(Act(X, f), g), Product(g, Act(X, f)), registry=REG, engine=ENG)
    assert res.status == "CLOSED"
    later = PropertyRegistry()
    later.declare(f, NonCommuting())
    assert any(fa.expr == f for fa in unmet(facts_of(res.requires), later))


LATER = [
    ("a^b = -b^a", Wedge(a, b), Neg(Wedge(b, a)), "a", NonCommuting),
    ("a*b = -b*a", Product(a, b), Neg(Product(b, a)), "a", NonCommuting),
    ("a^a = 0", Wedge(a, a), Integer(0), "a", NonCommuting),
    ("a*a = 0", Product(a, a), Integer(0), "a", NonCommuting),
    ("a^b^c = -b^a^c", Wedge(a, b, c), Neg(Wedge(b, a, c)), "b", NonCommuting),
    ("a^b = -b^a, then b AntiCommuting", Wedge(a, b), Neg(Wedge(b, a)), "b", AntiCommuting),
]


@pytest.mark.parametrize("label,lhs,rhs,name,prop", LATER, ids=[r[0] for r in LATER])
def test_accepted_wedge_move_records_and_a_later_declaration_unmeets_it(label, lhs, rhs, name, prop):
    res = prove(lhs, rhs, registry=REG)
    assert res.status == "CLOSED", label
    facts = facts_of(res.requires)
    assert facts and not unmet(facts, REG), label
    later = PropertyRegistry()
    later.declare(W[name], prop())
    assert any(fa.expr == W[name] for fa in unmet(facts, later)), label


def test_slot_symmetry_is_the_maps_declaration_not_a_move():
    lhs = MultiEval(w, X, Y, slot_kind="vector")
    res = prove(lhs, Neg(MultiEval(w, Y, X, slot_kind="vector")), registry=REG)
    assert res.status == "CLOSED"
    later = PropertyRegistry()
    later.declare(X, NonCommuting())
    assert not any(fa.expr == X for fa in unmet(facts_of(res.requires), later))


def test_one_helper_for_the_order_preserving_pull():
    assert order_leading_pull((g, f2, a), REG) == 2  # g and f2 lead; a is no function
    assert order_leading_pull((f2, f3, a), REG) == 2  # two NonCommuting functions, their order kept
    assert order_leading_pull((h1, a), REG) == 0  # an ambiguous function never leads
    assert order_leading_pull((g, h1, a), REG) == 1
    assert judge(Leads(f2), REG).status is Status.DEFINED
    assert judge(Leads(h1), REG).code == "order_conflict"
    assert judge(Movable(f2), REG).code == "order_conflict"  # a MOVE of f2 is still refused
    head = Product(f2, a)
    reqs = pull_requirements(head, [f2], leads=True, registry=REG)
    assert reqs == [Leads(f2)] and admit(reqs, REG)
    assert not admit(pull_requirements(head, [f2], registry=REG), REG)  # not leading: a move
    assert not admit(pull_requirements(Product(h1, a), [h1], leads=True, registry=REG), REG)
