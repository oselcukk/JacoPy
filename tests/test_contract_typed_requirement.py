"""The ``Typed`` requirement and its judge (K-SAG F26-T T0, step 4; exit condition (d)).

``Typed(expr, slot=, degree=)`` is judged by ``_judge_typed`` (``JUDGES`` keyed by the exact class): a shown
type DEFINED, a known type error UNDEFINED ``ill_typed``, anything not shown UNRECOGNIZED (``untyped``,
``budget``, ``foreign_node``, ``degree_equation``); never CONDITIONAL; the same verdict in STRUCTURAL and FULL
(the Q8 lock); a library error from the typing propagates (Q-I1 (a)). The S3 ratchet over the rule classes is
lane T-C's (step 8).
"""
from __future__ import annotations

import pytest

from jacopy.algebra.derivation import Act
from jacopy.central.objects import forms, functions, vector_fields
from jacopy.central.objects.form import Form
from jacopy.core.expr import Integer, Product, Sum, Symbol
from jacopy.core.properties import Graded
from jacopy.core.registry import PropertyRegistry
from jacopy.core.symbolic_degree import Degree
from jacopy.proof.judgment import FULL, JUDGES, STRUCTURAL, Status, Typed, admit, judge


class _CallerForm(Form):
    """A caller's 1-form subclass (a leaf of the caller's class)."""


class _CallerInt(Integer):
    """A caller's numeral: foreign content the engine abstracts."""


def _world():
    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    (a,) = forms("a", degree=1)
    (X,) = vector_fields("X")
    return reg, f, a, X


def _rows():
    reg, f, a, X = _world()
    n = Degree.var("n")
    deep = a
    for _ in range(4000):
        deep = Sum(deep, a)
    return {
        "shown 1-form": (Typed(a), reg, Status.DEFINED, "typed"),
        "unknown symbol": (Typed(Symbol("u")), reg, Status.UNRECOGNIZED, "untyped"),
        "mismatch X(a)": (Typed(Act(X, a)), reg, Status.UNDEFINED, "ill_typed"),
        # a caller's leaf subclass is foreign content (the pilot table, brief rule 7): not shown, never fires
        "caller leaf form": (Typed(_CallerForm("c", degree=1)), reg, Status.UNRECOGNIZED, "foreign_node"),
        "foreign node": (Typed(Product(_CallerInt(0), f)), reg, Status.UNRECOGNIZED, "foreign_node"),
        "budget": (Typed(deep), reg, Status.UNRECOGNIZED, "budget"),
        "slot fits": (Typed(a, slot="form", degree=1), reg, Status.DEFINED, "typed"),
        "slot misfit": (Typed(X, slot="form", degree=1), reg, Status.UNDEFINED, "ill_typed"),
        "degree fits": (Typed(a, degree=1), reg, Status.DEFINED, "typed"),
        "degree misfit": (Typed(a, degree=2), reg, Status.UNDEFINED, "ill_typed"),
        "symbolic degree": (Typed(Form("h", degree=n), degree=1), reg, Status.UNRECOGNIZED, "degree_equation"),
    }


ROWS = _rows()


@pytest.mark.parametrize("label", sorted(ROWS))
def test_the_typed_verdict_is_the_same_in_both_modes(label):
    req, reg, status, code = ROWS[label]
    for mode in (STRUCTURAL, FULL):
        v = judge(req, reg, mode=mode)
        assert (v.status, v.code) == (status, code), (label, mode, v)
        assert v.status is not Status.CONDITIONAL
    assert admit([req], reg, mode=STRUCTURAL) == admit([req], reg, mode=FULL) == (status is Status.DEFINED)


def test_the_judge_is_keyed_by_the_exact_class():
    class MyTyped(Typed):
        pass

    reg, f, a, X = _world()
    assert JUDGES.get(Typed) is not None and JUDGES.get(MyTyped) is None
    assert judge(MyTyped(a), reg).code == "unknown_requirement"


def test_a_library_error_of_the_typing_propagates():
    from jacopy.errors import ConflictingDeclarationError

    reg, f, a, X = _world()
    g = Symbol("g")
    reg.declare(g, Graded(0))
    e = Product(f, g)
    guard = PropertyRegistry._order_declaration_conflict
    PropertyRegistry._order_declaration_conflict = lambda self, prop, expr=None, cls=None: None
    try:
        reg.declare(e, Graded(1))
    finally:
        PropertyRegistry._order_declaration_conflict = guard
    with pytest.raises(ConflictingDeclarationError):
        judge(Typed(e), reg)


@pytest.mark.parametrize("mutant, label", [
    ("slot ignored", "slot misfit"),  # WRONG-FIX (xiii)
    ("degree ignored", "degree misfit"),  # WRONG-FIX (xiv)
])
def test_wrong_fix_a_parameter_ignored_admits_a_misfit(mutant, label, monkeypatch):
    import jacopy.proof.judgment as J

    real = J._judge_typed

    def ignoring(req, registry, mode):
        return real(Typed(req.expr, slot=None if mutant == "slot ignored" else req.slot,
                          degree=None if mutant == "degree ignored" else req.degree), registry, mode)

    monkeypatch.setitem(J.JUDGES, Typed, ignoring)
    req, reg, _, _ = ROWS[label]
    assert admit([req], reg)


def test_wrong_fix_full_mode_refines_the_typing(monkeypatch):
    """WRONG-FIX (xv): a FULL judgment that asks THE normal form and refines an untyped verdict breaks the mode
    lock (the mode test is red)."""
    import jacopy.proof.judgment as J

    real = J._judge_typed

    def refining(req, registry, mode):
        v = real(req, registry, mode)
        return J.Verdict(Status.DEFINED, "typed") if mode is FULL and v.status is Status.UNRECOGNIZED else v

    monkeypatch.setitem(J.JUDGES, Typed, refining)
    req, reg, status, code = ROWS["unknown symbol"]
    assert judge(req, reg, mode=FULL).status != judge(req, reg, mode=STRUCTURAL).status
