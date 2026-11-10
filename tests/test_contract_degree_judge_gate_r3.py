"""The degree / order reading judge, gate round 3 (K-SAG F26-T T0; K1 r3 and KT r3 findings), on the
relation surface of the AC step (the per-object ``AntiCommuting`` removed).

* An operator whose action the library knows (``d``, ``ι``, ``L``, a vector field, a typed derivation next to a
  form) passes nothing with a sign: ``d·a = −a·d`` is no consequence of any declaration (``[d, a∧] = (da)∧``).
  Two operators trade places only by the caller's order relation (``AntiCommute`` / ``Commute``); a square the
  library proves zero closes where its applied spelling does (fix round 4). A ``GradedCommutative`` that slips
  past the declaration guard onto an operator is never read as a composition sign (THE type judge's reading).
* Relations of several operators are read whatever the order of their declarations.
* A caller's compound node with a symbolic ``Graded`` is an equation of the joint system (ruling 4).
* A caller predicate that failed on a node of the goal is named in the reason (ruling 6).
* The wedge and the product read one parity: the degree's (``Graded(2*j + 1)`` for a symbolic odd one).
"""
from __future__ import annotations

import os
import sys

import pytest

from jacopy.algebra.derivation import Act, Derivation
from jacopy.central.objects import forms, p_vectors
from jacopy.central.objects.form import Form
from jacopy.central.objects.interior import Interior
from jacopy.central.tangent.exterior import CARTAN_TM
from jacopy.core.expr import Integer, Neg, Product, Sum, Symbol
from jacopy.core.properties import AntiCommute, Graded, GradedCommutative, Scalar
from jacopy.core.registry import PropertyRegistry
from jacopy.core.symbolic_degree import Degree
from jacopy.core.wedge import Wedge
from jacopy.errors import ConflictingDeclarationError
from jacopy.proof.result import prove

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_contract_degree_judge as T  # noqa: E402

N, M, K = (Degree.var(v) for v in "nmk")
Z = Integer(0)
d = CARTAN_TM.d


@pytest.fixture
def no_guards(monkeypatch):
    """Every declaration-time guard switched off (the joint degree check too): the reading alone must hold."""
    for name in ("_order_declaration_conflict", "_unread_declaration_conflict", "_degree_system_conflict"):
        monkeypatch.setattr(PropertyRegistry, name, lambda self, prop, expr=None, cls=None: None)


def _tan(w):
    from jacopy.central.tangent.tangent_expansion import tangent_engine

    return tangent_engine(registry=w["reg"])


def _requires_text(res) -> str:
    return " | ".join(str(q) for q in res.requires)


# --------------------------------------------------------------------- #
# ruling 1: no signed swap of an operator the library knows             #
# --------------------------------------------------------------------- #


def _operator_world(gc_on=()):
    """``a`` a 1-form, ``D1`` an abstract derivation; ``GradedCommutative`` declared on the names in ``gc_on``
    (the value ``a`` with the guards on; operators only with the guards off)."""
    w = T._world()
    (a,) = forms("a", degree=1)
    D1 = Derivation("D1", 1)
    subjects = {"a": a, "d": d, "D1": D1}
    for name in gc_on:
        w["reg"].declare(subjects[name], GradedCommutative())
    w.update(a=a, D1=D1)
    return w


def _false_rows(w):
    a, b, f2, D1 = w["a"], w["a2"], w["f2"], w["D1"]
    return {
        "d·a = -a·d": (Product(d, a), Neg(Product(a, d))),
        "D1·a = -a·D1": (Product(D1, a), Neg(Product(a, D1))),
        "(d·a)(f2) + (a·d)(f2) = 0": (Sum(Act(Product(d, a), f2), Act(Product(a, d), f2)), Z),
        "(d·a)(f2) = -(a·d)(f2)": (Act(Product(d, a), f2), Neg(Act(Product(a, d), f2))),
        "(d·a)(b) = -(a·d)(b)": (Act(Product(d, a), b), Neg(Act(Product(a, d), b))),
        "d·D1 = -D1·d": (Product(d, D1), Neg(Product(D1, d))),
    }


_FALSE = ["d·a = -a·d", "D1·a = -a·D1", "(d·a)(f2) + (a·d)(f2) = 0", "(d·a)(f2) = -(a·d)(f2)",
          "(d·a)(b) = -(a·d)(b)", "d·D1 = -D1·d"]


@pytest.mark.parametrize("label", _FALSE)
@pytest.mark.parametrize("gc_on", [(), ("a",)], ids=["undeclared", "GC on a"])
def test_a_known_operator_passes_no_form_with_a_sign(label, gc_on):
    """KT r3 S-1 and the lead's GradedCommutative twin: ``(d·a)(f2) + (a·d)(f2) = f2·da`` (ℝ², ``a = x dy``,
    ``f2 = 1``: ``dx∧dy ≠ 0``) — no path closes these rows, no declaration licenses them."""
    w = _operator_world(gc_on)
    lhs, rhs = _false_rows(w)[label]
    assert T._closed_paths(lhs, rhs, _tan(w), w["reg"]) == [], label


@pytest.mark.parametrize("label", ["d·a = -a·d", "(d·a)(f2) + (a·d)(f2) = 0", "d·D1 = -D1·d"])
def test_a_known_operator_passes_no_form_with_a_sign_without_the_guards(label, no_guards):
    """``GradedCommutative`` stored on ``d``, ``D1`` and ``a`` past the declaration guard: the read refuses the
    composition sign all the same."""
    w = _operator_world(("a", "d", "D1"))
    lhs, rhs = _false_rows(w)[label]
    assert T._closed_paths(lhs, rhs, _tan(w), w["reg"]) == [], label


def test_the_true_twins_keep_their_verdicts():
    """The rows the gate report names correct: two abstract derivation atoms swap by the caller's axiom, two odd
    forms by their degrees; the composition rows that were open stay open."""
    w = _operator_world()
    E1 = Derivation("E1", 1)
    (b1,) = forms("b1", degree=1)
    eng, reg, D1, a = _tan(w), w["reg"], w["D1"], w["a"]
    reg.declare(AntiCommute(D1, E1))
    reg.declare(AntiCommute(D1, D1))
    assert T._closed_paths(Product(D1, E1), Neg(Product(E1, D1)), eng, reg) == list(T.PATHS)
    assert T._closed_paths(Product(D1, D1), Z, eng, reg) == list(T.PATHS)
    assert T._closed_paths(Product(a, b1), Neg(Product(b1, a)), eng, reg) == list(T.PATHS)
    assert T._closed_paths(Wedge(a, b1), Neg(Wedge(b1, a)), eng, reg) == list(T.PATHS)
    (w2,) = forms("w2", degree=2)
    assert T._closed_paths(Product(d, w2), Product(w2, d), eng, reg) == []
    assert T._closed_paths(Act(Product(d, d), w["f2"]), Z, eng, reg) == list(T.PATHS)


def test_a_known_operator_square_has_the_verdict_of_its_applied_spelling():
    """Fix round 4 (one statement, one verdict; narrows AC step ruling 2 / completeness loss 16): with no
    declaration ``(d·d)(f2) = 0`` and ``(ι_X·ι_X)(w2) = 0`` close as ``d(d(f2)) = 0`` and ``ι_X(ι_X(w2)) = 0`` do;
    the bare ``d·d = 0`` (every degree) closes only with the cited ``d² = 0``, as ``d(d(a2)) = 0``; the bare
    ``ι_X·ι_X = 0`` has no always-on rule for every degree and stays open."""
    from jacopy.central.tangent.cartan_rules import DSquaredZeroDefinition

    w = T._world()
    iX = Interior(w["X"])
    (w2,) = forms("w2", degree=2)
    eng, reg = _tan(w), w["reg"]
    assert T._closed_paths(Act(Product(d, d), w["f2"]), Z, eng, reg) == list(T.PATHS)
    assert T._closed_paths(Act(Product(iX, iX), w2), Z, eng, reg) == list(T.PATHS)
    assert T._closed_paths(Product(d, d), Z, eng, reg) == []
    assert T._closed_paths(Act(d, Act(d, w["a2"])), Z, eng, reg) == []
    assert T._closed_paths(Product(iX, iX), Z, eng, reg) == []
    cited = _tan(w)
    cited.register(DSquaredZeroDefinition())
    assert T._closed_paths(Product(d, d), Z, cited, reg) == list(T.PATHS)
    assert T._closed_paths(Act(d, Act(d, w["a2"])), Z, cited, reg) == list(T.PATHS)


def test_wrong_fix_the_order_judgment_without_the_type_judges_reading(monkeypatch, no_guards):
    """WRONG-FIX: the signed swap admitted without THE type judge's reading of the product (the r2 code): a
    ``GradedCommutative`` stored on ``d`` and ``a`` past the guard signs ``d·a``."""
    import jacopy.central.objects.kind as K_

    monkeypatch.setattr(K_, "signed_swap_reading", lambda a, b, registry=None: "graded")
    w = _operator_world(("a", "d", "D1"))
    lhs, rhs = _false_rows(w)["d·a = -a·d"]
    assert T._closed_paths(lhs, rhs, _tan(w), w["reg"]) != []


# --------------------------------------------------------------------- #
# relations of several operators, in either order                       #
# --------------------------------------------------------------------- #


def _two_fixed(w, order):
    Dm, Dn = Derivation("Dm", M), Derivation("Dn", N)
    steps = [(Dm, Graded(1)), (AntiCommute(Dm, Dm), None), (Dn, Graded(3)), (AntiCommute(Dn, Dn), None),
             (AntiCommute(Dn, Dm), None)]
    if order == "Dn first":
        steps = steps[2:4] + steps[:2] + steps[4:]
    for s, p in steps:
        if p is None:
            w["reg"].declare(s)
        else:
            w["reg"].declare(s, p)
    return Dm, Dn


@pytest.mark.parametrize("order", ["Dm first", "Dn first"])
def test_two_unrelated_derivations_close_in_either_order(order):
    """K1 r3 M-1 / KT r3 M-1 on the relation surface: ``Dm`` (m = 1) and ``Dn`` (n = 3) with their relations:
    every row closes on every path, whatever the order of the declarations."""
    w = T._world()
    Dm, Dn = _two_fixed(w, order)
    eng, reg = _tan(w), w["reg"]
    assert T._closed_paths(Product(Dn, Dn), Z, eng, reg) == list(T.PATHS)
    assert T._closed_paths(Product(Dm, Dm), Z, eng, reg) == list(T.PATHS)
    assert T._closed_paths(Product(Dn, Dm), Neg(Product(Dm, Dn)), eng, reg) == list(T.PATHS)


def test_two_symbolic_derivations_close_in_either_order():
    """KT r3 M-1 A1 on the relation surface: ``Dn`` (n) and ``Dm`` (n + 2), each squaring to zero by the
    caller's axiom, in either order of declaration."""
    for first in (0, 1):
        w = T._world()
        Dn, Dm = Derivation("Dn", N), Derivation("Dm", N + 2)
        for s in ((Dn, Dm) if first == 0 else (Dm, Dn)):
            w["reg"].declare(AntiCommute(s, s))
        eng, reg = _tan(w), w["reg"]
        assert T._closed_paths(Product(Dn, Dn), Z, eng, reg) == list(T.PATHS), first
        assert T._closed_paths(Product(Dm, Dm), Z, eng, reg) == list(T.PATHS), first


# --------------------------------------------------------------------- #
# ruling 4: a caller's compound node is an equation of the system        #
# --------------------------------------------------------------------- #


class MyW(Wedge):
    pass


def _caller_compounds(w):
    a2, b2 = w["a2"], w["b2"]
    c2, e2 = forms("c2 e2", degree=1)
    return MyW(a2, b2), MyW(c2, e2)


def test_a_caller_compound_joins_the_joint_degree_check():
    """K1 r3 K-2: ``MyW(a2, b2)`` (a 2-form) ``Graded(n)`` fixes n = 2; ``MyW(c2, e2)`` ``Graded(n + 1)`` then
    has no common integer solution with it — refused when made, the right one blamed."""
    w = T._world()
    x1, x2 = _caller_compounds(w)
    w["reg"].declare(x1, Graded(N))
    with pytest.raises(ConflictingDeclarationError, match="no common integer solution"):
        w["reg"].declare(x2, Graded(N + 1))
    w["reg"].declare(x2, Graded(N))  # consistent: n = 2 for both
    assert T._closed_paths(Wedge(x1, x2), Wedge(x2, x1), _tan(w), w["reg"]) == list(T.PATHS)


def test_wrong_fix_a_caller_compound_skipped_by_the_system(monkeypatch):
    """WRONG-FIX: every node with edges skipped (the r2 code): the inconsistent pair is accepted."""
    import jacopy.central.objects.kind as K_

    monkeypatch.setattr(K_, "_edged_library_node", lambda expr: not K_.leaf_node(expr))
    w = T._world()
    x1, x2 = _caller_compounds(w)
    w["reg"].declare(x1, Graded(N))
    w["reg"].declare(x2, Graded(N + 1))  # accepted by the mutant


# --------------------------------------------------------------------- #
# ruling 6: the reason names the failed predicate                        #
# --------------------------------------------------------------------- #


def _boom_on_c(e):
    if getattr(e, "name", None) == "c":
        raise ZeroDivisionError("partial predicate")
    return getattr(e, "name", "").startswith("k")


@pytest.mark.parametrize("method", ["expand", "search"])
def test_a_failed_caller_predicate_is_named_in_the_reason(method):
    """K1 r3 K-4: a ``Scalar`` predicate raising exactly on ``c``: ``c·X(f2) = X(c·f2)`` stays open (the
    declaration is not used for ``c``), and the reason names the predicate's failure on ``c``."""
    w = T._world()
    w["reg"].declare_for_predicate(_boom_on_c, Scalar())
    c, k = Symbol("c"), Symbol("k")
    X, f2 = w["X"], w["f2"]
    res = prove(Product(c, Act(X, f2)), Act(X, Product(c, f2)), engine=_tan(w), registry=w["reg"], method=method)
    assert res.status != "CLOSED"
    assert "the predicate declaring Scalar raised ZeroDivisionError" in (res.reason or ""), res.reason
    ok = prove(Product(k, Act(X, f2)), Act(X, Product(k, f2)), engine=_tan(w), registry=w["reg"], method=method)
    assert ok.status == "CLOSED"


def test_wrong_fix_the_predicate_failure_not_reported(monkeypatch):
    monkeypatch.setattr(PropertyRegistry, "predicate_failures", lambda self, expr: ())
    w = T._world()
    w["reg"].declare_for_predicate(_boom_on_c, Scalar())
    c, X, f2 = Symbol("c"), w["X"], w["f2"]
    res = prove(Product(c, Act(X, f2)), Act(X, Product(c, f2)), engine=_tan(w), registry=w["reg"])
    assert "predicate" not in (res.reason or "")


# --------------------------------------------------------------------- #
# ruling 9: the wedge and the product read one parity, the degree's     #
# --------------------------------------------------------------------- #


def _symbolic_odd(w):
    """Forms / a p-vector of a symbolic ODD degree (``2k + 1``): the parity is the degree's, no declaration."""
    bk, cm = Form("bk", degree=K * 2 + 1), Form("cm", degree=M * 2 + 1)
    (Pp,) = p_vectors("Pp", degree=Degree.var("p") * 2 + 1)
    return bk, cm, Pp


def test_the_wedge_and_the_product_read_the_same_parity():
    """KT r3 K-3 on the degree surface: ``bk``, ``cm``, ``Pp`` of odd symbolic degrees: ``bk∧cm = −cm∧bk``,
    ``bk·cm = −cm·bk`` and ``Pp∧Pp = 0`` close; the wrong sign stays open."""
    w = T._world()
    bk, cm, Pp = _symbolic_odd(w)
    eng, reg = _tan(w), w["reg"]
    for lhs, rhs in ((Wedge(bk, cm), Neg(Wedge(cm, bk))), (Product(bk, cm), Neg(Product(cm, bk))),
                     (Wedge(Pp, Pp), Z)):
        res = prove(lhs, rhs, engine=eng, registry=reg)
        assert res.status == "CLOSED", (lhs, rhs)
    assert prove(Wedge(bk, cm), Wedge(cm, bk), engine=eng, registry=reg).status != "CLOSED"
    assert prove(Product(bk, cm), Product(cm, bk), engine=eng, registry=reg).status != "CLOSED"
