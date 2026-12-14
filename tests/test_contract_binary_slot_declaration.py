"""The scope of a binary slot declaration (K-SAG F25G3 K4X-B S-1).

``Symmetric`` and ``Antisymmetric`` say ``B(a, b) = ±B(b, a)`` of a BINARY map and nothing
about three slots. One predicate (:func:`jacopy.core.multi_eval._binary_declared`) reads
both: on two slots the declaration holds (an assumption the step requires), on any other
arity it is a :class:`~jacopy.errors.MultiEvalSlotError` asking for ``SlotSymmetries``.
Before, ``MultiEval.slot_symmetry`` read a binary ``Symmetric`` as full symmetry on n
slots: ``T(X, Y, Z) = T(X, Z, Y)`` closed for a (0,3)-tensor declared ``Symmetric``.

Contradicting declarations are diagnosed, never one of them silently used: a head
declared ``Symmetric`` that is also alternating (declared ``Antisymmetric``, a form or a
multivector by its class or by THE typing) is a ``MultiEvalSlotError`` -- a map both
symmetric and alternating is zero."""

from __future__ import annotations

import sys

import pytest

from jacopy import prove
from jacopy.algorithms.simplify import simplify
from jacopy.central.objects import forms, tensors, vector_fields
from jacopy.core.expr import Neg, Sum, Symbol
from jacopy.core.multi_eval import MultiEval
from jacopy.core.properties import Antisymmetric, Graded, SlotSymmetries, Symmetric
from jacopy.core.registry import PropertyRegistry
from jacopy.errors import MultiEvalSlotError

X, Y, Z = vector_fields("X Y Z")


def _tensor(lower):
    reg = PropertyRegistry()
    (T,) = tensors("T", upper=0, lower=lower)
    reg.declare(T, Symmetric())
    return reg, T


def test_a_binary_symmetric_declaration_does_not_prove_a_three_slot_symmetry():
    reg, T = _tensor(3)
    for rhs in (MultiEval(T, X, Z, Y), MultiEval(T, Z, X, Y)):
        res = prove(MultiEval(T, X, Y, Z), rhs, registry=reg)
        assert res.status == "RESIDUAL", res.status
        assert "declared Symmetric (a binary map" in res.reason and "SlotSymmetries" in res.reason, res.reason


def test_the_binary_symmetric_declaration_holds_on_two_slots():
    reg, T = _tensor(2)
    res = prove(MultiEval(T, X, Y), MultiEval(T, Y, X), registry=reg)
    assert res.status == "CLOSED"
    assert any("Symmetric" in str(r) for r in res.requires), res.requires


def test_an_explicit_three_slot_symmetry_closes():
    reg = PropertyRegistry()
    (T,) = tensors("T", upper=0, lower=3)
    reg.declare(T, SlotSymmetries(3, (((1, 0, 2), 1), ((0, 2, 1), 1))))
    assert prove(MultiEval(T, X, Y, Z), MultiEval(T, Z, X, Y), registry=reg).status == "CLOSED"


def test_an_opaque_head_without_a_value_type_raises_on_three_slots():
    # no Graded: the simplifier asks the slot symmetry directly
    reg = PropertyRegistry()
    g = Symbol("g")
    reg.declare(g, Symmetric())
    with pytest.raises(MultiEvalSlotError, match="declared Symmetric"):
        simplify(Sum(MultiEval(g, X, Y, Z), Neg(MultiEval(g, Z, X, Y))), registry=reg)


def test_symmetric_and_antisymmetric_share_one_scope_predicate():
    reg = PropertyRegistry()
    g = Symbol("g")
    reg.declare(g, Antisymmetric())
    with pytest.raises(MultiEvalSlotError, match=r"declared Antisymmetric \(a binary map"):
        MultiEval(g, X, Y, Z).slot_symmetry(reg)


@pytest.mark.parametrize("extra", ["graded2", "graded3", "antisymmetric", "form_class"])
def test_contradicting_declarations_are_diagnosed(extra):
    reg = PropertyRegistry()
    if extra == "form_class":
        (g,) = forms("w", degree=2)
    else:
        g = Symbol("g")
        reg.declare(g, {"graded2": Graded(2), "graded3": Graded(3), "antisymmetric": Antisymmetric()}[extra])
    reg.declare(g, Symmetric())
    with pytest.raises(MultiEvalSlotError, match="declared Symmetric but is"):
        MultiEval(g, X, Y).slot_symmetry(reg)
    for rhs in (MultiEval(g, Y, X), Neg(MultiEval(g, Y, X))):
        assert prove(MultiEval(g, X, Y), rhs, registry=reg).status != "CLOSED", (extra, rhs)


def test_wrong_fix_the_unscoped_symmetric_read_closes(monkeypatch):
    """Without the scope predicate (any arity accepted) the three-slot claim closes again."""
    me = sys.modules["jacopy.core.multi_eval"]  # the package re-exports a function of that name

    monkeypatch.setattr(me, "_binary_declared",
                        lambda head, registry, prop, arity: registry.get(head, prop) is not None)
    reg, T = _tensor(3)
    assert prove(MultiEval(T, X, Y, Z), MultiEval(T, X, Z, Y), registry=reg).status == "CLOSED"


def test_wrong_fix_without_the_conflict_check_a_symmetric_form_closes(monkeypatch):
    me = sys.modules["jacopy.core.multi_eval"]  # the package re-exports a function of that name

    monkeypatch.setattr(me, "_symmetric_conflict", lambda head, registry, args=None: None)
    reg = PropertyRegistry()
    g = Symbol("g")
    reg.declare(g, Graded(2))
    reg.declare(g, Symmetric())
    assert prove(MultiEval(g, X, Y), MultiEval(g, Y, X), registry=reg).status == "CLOSED"
