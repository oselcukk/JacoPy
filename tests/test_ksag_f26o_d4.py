"""THE order judgment, correction round 4 (K-SAG F26-KO r4 M-1, M-2; K1 r4 M).

* M-1: a factor pulled out of a :class:`MultiEval` argument slot passes the head AND every earlier argument
  slot, and passing one is a move: ``ω_n(f·X, Y) = f·ω_n(X, Y)`` and ``ω(X_n, f·Y) = f·ω(X_n, Y)`` are refused
  for a ``NonCommuting`` head / earlier argument, in both directions (the slot linearity rule declares its
  requirements; the pairing collection asks the same helper); plain twins close, and the accepted pass is
  recorded (a later declaration leaves the certificate unmet).
* M-2: THE written order of an evaluation is the pairing's, form first: ``ι_{f·X} α`` and ``⟨α, f·X⟩`` are
  one object with one verdict.

Correction round 5 (K-SAG F26-KO r5 M-1, lead decision a): a head whose slots are declared symmetric /
alternating (a form) is passed ALONE (the earlier slots trade places by the declaration, which moves no
factor): ``ω(X_n, f·Y) = f·ω(X_n, Y)`` closes; the earlier-slot refusal is a tensor's (no slot symmetry):
``t(X_n, f·Y) = f·t(X_n, Y)`` stays open. The rows of the earlier-slot refusal moved to the tensor head."""
from __future__ import annotations

import pytest

from jacopy.algebra.derivation import Act
from jacopy.algorithms.factor_terms import _enters_slot
from jacopy.central.calculus import MultiEvalArgLinearityDefinition
from jacopy.central.objects import forms, functions, tensors, vector_fields
from jacopy.central.objects.interior import Interior
from jacopy.central.tangent.tangent_expansion import tangent_engine
from jacopy.core.expr import Integer, Product, Sum
from jacopy.core.multi_eval import MultiEval
from jacopy.core.pairing import Pairing
from jacopy.core.properties import NonCommuting
from jacopy.core.registry import PropertyRegistry
from jacopy.proof.judgment import admit
from jacopy.proof.registry_facts import facts_of, unmet
from jacopy.proof.result import prove

REG = PropertyRegistry()
f, g, f2 = functions("f g f2", registry=REG)
REG.declare(f2, NonCommuting())
X, Y, V = vector_fields("X Y V")
(Xn,) = vector_fields("Xn")
REG.declare(Xn, NonCommuting())
a, b = forms("a b", degree=1)
(an,) = forms("an", degree=1)
REG.declare(an, NonCommuting())
(w,) = forms("w", degree=2)
(wn,) = forms("wn", degree=2)
REG.declare(wn, NonCommuting())
(t,) = tensors("t", upper=0, lower=2)  # no slot symmetry: its earlier slots are passed (r5 M-1)
I2 = Integer(2)
ENG = tangent_engine(registry=REG)
EM = tangent_engine(registry=REG)
EM.register(MultiEvalArgLinearityDefinition(REG))
METHODS = {"expand": None, "search": "search"}


def ME(head, *args):  # noqa: N802 - the probe's spelling
    return MultiEval(head, *args, slot_kind="vector")


def iota(v, form):
    return Act(Interior(v), form)


def _status(lhs, rhs, method=None, registry=REG, engine=EM):
    kw = {} if method is None else {"method": method}
    return prove(lhs, rhs, registry=registry, engine=engine, **kw).status


OPEN = [
    ("M-1 wn(fX,Y) = f wn(X,Y) [f passes the NC head]", ME(wn, Product(f, X), Y), Product(f, ME(wn, X, Y))),
    ("M-1 wn(X,fY) = f wn(X,Y)", ME(wn, X, Product(f, Y)), Product(f, ME(wn, X, Y))),
    ("M-1 t(Xn,fY) = f t(Xn,Y) [f passes the NC earlier slot of a tensor]", ME(t, Xn, Product(f, Y)),
     Product(f, ME(t, Xn, Y))),
    ("M-1 f t(Xn,Y) = t(Xn,fY) [collecting]", Product(f, ME(t, Xn, Y)), ME(t, Xn, Product(f, Y))),
    ("M-1 t(Xn,fY) = t(fXn,Y)", ME(t, Xn, Product(f, Y)), ME(t, Product(f, Xn), Y)),
    ("M-1 (f2 w)(fX,Y) = f f2 w(X,Y)", ME(Product(f2, w), Product(f, X), Y), Product(f, f2, ME(w, X, Y))),
    ("M-1 f wn(X,Y) = wn(fX,Y) [collecting]", Product(f, ME(wn, X, Y)), ME(wn, Product(f, X), Y)),
    # (the former row w(X, h1·Y) = h1·w(X, Y) — h1 a function also declared AntiCommuting — has no subject
    # since the per-object AntiCommuting was removed, K-SAG F26-T AC step)
]

CLOSED = [
    ("M-1 twin w(fX,Y) = f w(X,Y)", ME(w, Product(f, X), Y), Product(f, ME(w, X, Y))),
    ("M-1 twin w(X,fY) = f w(X,Y)", ME(w, X, Product(f, Y)), Product(f, ME(w, X, Y))),
    ("M-1 twin f w(X,Y) = w(X,fY)", Product(f, ME(w, X, Y)), ME(w, X, Product(f, Y))),
    ("M-1 twin w(fXn,Y) = f w(Xn,Y) [nothing NC passed]", ME(w, Product(f, Xn), Y), Product(f, ME(w, Xn, Y))),
    ("M-1 twin w(Xn,2Y) = 2 w(Xn,Y) [a constant passes]", ME(w, Xn, Product(I2, Y)), Product(I2, ME(w, Xn, Y))),
    ("M-1 twin wn(2X,Y) = 2 wn(X,Y)", ME(wn, Product(I2, X), Y), Product(I2, ME(wn, X, Y))),
    ("M-1 twin wn(X,Y+V) = wn(X,Y) + wn(X,V) [move-free]", ME(wn, X, Sum(Y, V)), Sum(ME(wn, X, Y), ME(wn, X, V))),
    ("M-1 twin w(X,fY+V) = f w(X,Y) + w(X,V)", ME(w, X, Sum(Product(f, Y), V)),
     Sum(Product(f, ME(w, X, Y)), ME(w, X, V))),
    # the leading f2 of the head is pulled in place first; f then passes the plain w only (the M-2 reading:
    # as i_{fX}(f2 a) = f2 f a(X))
    ("M-1 (f2 w)(fX,Y) = f2 f w(X,Y) [order kept]", ME(Product(f2, w), Product(f, X), Y),
     Product(f2, f, ME(w, X, Y))),
    # r5 M-1 (lead decision a): an alternating head is passed alone, the earlier slot trades places by the
    # declaration: w(Xn, fY) = -w(fY, Xn) = -f w(Y, Xn) = f w(Xn, Y)
    ("r5 w(Xn,fY) = f w(Xn,Y) [alternating head passed alone]", ME(w, Xn, Product(f, Y)),
     Product(f, ME(w, Xn, Y))),
    ("r5 f w(Xn,Y) = w(Xn,fY) [collecting]", Product(f, ME(w, Xn, Y)), ME(w, Xn, Product(f, Y))),
    ("r5 w(Xn,fY) = w(fXn,Y)", ME(w, Xn, Product(f, Y)), ME(w, Product(f, Xn), Y)),
]


@pytest.mark.parametrize("method", sorted(METHODS))
@pytest.mark.parametrize("label,lhs,rhs", OPEN, ids=[r[0] for r in OPEN])
def test_a_pass_of_a_noncommuting_head_or_earlier_slot_is_refused(label, lhs, rhs, method):
    assert _status(lhs, rhs, METHODS[method]) == "RESIDUAL", label
    assert _status(lhs, rhs, METHODS[method], engine=ENG) == "RESIDUAL", label


@pytest.mark.parametrize("method", sorted(METHODS))
@pytest.mark.parametrize("label,lhs,rhs", CLOSED, ids=[r[0] for r in CLOSED])
def test_the_plain_twins_close(label, lhs, rhs, method):
    assert _status(lhs, rhs, METHODS[method]) == "CLOSED", label


def test_the_slot_rule_declares_what_it_passes(monkeypatch):
    from jacopy.central.calculus import scalars as S

    rule = MultiEvalArgLinearityDefinition(REG)
    assert type(rule).REQUIRES_DECLARED
    refusals = (ME(t, Xn, Product(f, Y)), ME(wn, Product(f, X), Y), ME(Product(f2, w), Product(f, X), Y))
    for refused in refusals:  # the pull judges its pass (MERGE-F26-OC fix round 2: passes= in the API)
        assert not rule.matches(refused), refused
    with monkeypatch.context() as m:  # and the declaration of the same pull refuses it
        m.setattr(S, "slot_pass_admits", lambda passed, pulled, registry: True)
        for refused in refusals:
            assert rule.matches(refused)
            assert not admit(rule.requirements(refused), REG), refused
    for admitted in (ME(w, X, Product(f, Y)), ME(w, Product(f, Xn), Y), ME(w, Xn, Product(I2, Y)),
                     ME(w, Xn, Product(f, Y))):  # r5 M-1: the alternating head is passed alone
        assert rule.matches(admitted)
        assert admit(rule.requirements(admitted), REG), admitted
    assert tuple(rule.requirements(ME(wn, X, Sum(Y, V)))) == ()


def test_a_tensor_head_is_passed_in_the_slot_module():
    rule = MultiEvalArgLinearityDefinition(REG)
    assert admit(rule.requirements(ME(t, X, Product(f, Y))), REG)  # a function commutes with a tensor value
    assert _status(ME(t, X, Product(f, Y)), Product(f, ME(t, X, Y))) == "CLOSED"
    assert _status(ME(t, Xn, Product(f, Y)), Product(f, ME(t, Xn, Y))) == "RESIDUAL"


def test_the_pairing_collection_asks_the_same_helper():
    assert not _enters_slot([f], ME(t, Xn, Y), REG)
    assert _enters_slot([f], ME(w, Xn, Y), REG)  # r5 M-1: the alternating head is passed alone
    assert not _enters_slot([f], ME(wn, X, Y), REG)
    assert _enters_slot([f], ME(w, X, Y), REG)
    assert _enters_slot([I2], ME(w, Xn, Y), REG)
    assert not _enters_slot([f], Pairing(an, X), REG)
    assert _enters_slot([f], Pairing(a, X), REG)


def test_an_accepted_pass_records_and_a_later_declaration_unmeets_it():
    res = prove(ME(w, X, Product(f, Y)), Product(f, ME(w, X, Y)), registry=REG, engine=EM)
    assert res.status == "CLOSED"
    facts = facts_of(res.requires)
    assert facts and not unmet(facts, REG)
    for later_nc in (w, f):
        later = PropertyRegistry()
        later.declare(later_nc, NonCommuting())
        assert any(fa.expr == later_nc for fa in unmet(facts, later)), later_nc
    # a tensor's earlier slot IS passed (no slot symmetry), so it is recorded (r5 M-1)
    res = prove(ME(t, X, Product(f, Y)), Product(f, ME(t, X, Y)), registry=REG, engine=EM)
    assert res.status == "CLOSED"
    facts = facts_of(res.requires)
    later = PropertyRegistry()
    later.declare(X, NonCommuting())
    assert any(fa.expr == X for fa in unmet(facts, later))


def test_a_package_engine_carries_the_rule_with_its_requirements():
    from jacopy.packages.drinfeld.examples import _bn_engine

    eng = _bn_engine(REG)
    assert any(isinstance(r, MultiEvalArgLinearityDefinition) for r in eng.definitions)
    assert _status(ME(wn, Product(f, X), Y), Product(f, ME(wn, X, Y)), engine=eng) == "RESIDUAL"
    assert _status(ME(w, Product(f, X), Y), Product(f, ME(w, X, Y)), engine=eng) == "CLOSED"


# M-2: one object, one verdict (the pairing's written order is THE reading of the interior product)
SPELLINGS = [
    ("i_{fX} an = f an(X)", an, Product(f, Pairing(an, X)), "RESIDUAL"),
    ("i_{fX} an = an(X) f", an, Product(Pairing(an, X), f), "RESIDUAL"),
    ("i_{fX} a = f a(X)", a, Product(f, Pairing(a, X)), "CLOSED"),
    ("i_{fX}(f2 a) = f2 f a(X)", Product(f2, a), Product(f2, f, Pairing(a, X)), "CLOSED"),
    ("i_{fX}(f2 a) = f f2 a(X)", Product(f2, a), Product(f, f2, Pairing(a, X)), "RESIDUAL"),
]


@pytest.mark.parametrize("method", sorted(METHODS))
@pytest.mark.parametrize("label,form,rhs,expected", SPELLINGS, ids=[r[0] for r in SPELLINGS])
def test_the_interior_and_the_pairing_spelling_have_one_verdict(label, form, rhs, expected, method):
    by_interior = _status(iota(Product(f, X), form), rhs, METHODS[method], engine=ENG)
    by_pairing = _status(Pairing(form, Product(f, X)), rhs, METHODS[method], engine=ENG)
    assert by_interior == by_pairing == expected, (label, by_interior, by_pairing)
