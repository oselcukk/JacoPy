"""The degree / order reading judge, gate round 3 (K-SAG F26-T T0; K1 r3 and KT r3 findings).

* A SIGNED swap of two factors (``AntiCommuting``, ``GradedCommutative``) is admitted only where THE type judge
  reads the product as one a signed swap may reorder (ruling 1): two non-operators (the wedge reading) or two
  abstract derivation atoms (the caller's axiom). An operator whose action the library knows (``d``, ``ι``,
  ``L``, a vector field, a typed derivation next to a form) passes nothing with a sign: ``d·a = −a·d`` is no
  consequence of any declaration (``[d, a∧] = (da)∧``).
* The witnesses one reading adds live in a name space of their own (ruling 2): two unrelated subjects are never
  joined, and the verdict does not depend on the order of the declarations.
* A caller's compound node with a symbolic ``Graded`` is an equation of the joint system (ruling 4).
* A read-time parity contradiction is NAMED in the reason (ruling 5); so is a caller predicate that failed on a
  node of the goal (ruling 6).
* A function symbol declared ``AntiCommuting`` is accepted with both guards on, and read as a conflict (ruling 7).
* A class-route oddness the registry's equations force cites the forcing declarations (ruling 8).
* The wedge's sign reads the ``AntiCommuting`` parity condition, as the product's order does (ruling 9).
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
from jacopy.core.properties import AntiCommuting, Graded, GradedCommutative, Scalar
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


def _operator_world(prop):
    w = T._world()
    (a,) = forms("a", degree=1)
    D1 = Derivation("D1", 1)
    for s in (a, d, D1):
        w["reg"].declare(s, prop())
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
@pytest.mark.parametrize("prop", [AntiCommuting, GradedCommutative], ids=["AC", "GC"])
def test_a_known_operator_passes_no_form_with_a_sign(label, prop):
    """KT r3 S-1 (AC) and the lead's GradedCommutative twin: ``(d·a)(f2) + (a·d)(f2) = f2·da`` (ℝ², ``a = x dy``,
    ``f2 = 1``: ``dx∧dy ≠ 0``) — no path closes these rows."""
    w = _operator_world(prop)
    lhs, rhs = _false_rows(w)[label]
    assert T._closed_paths(lhs, rhs, _tan(w), w["reg"]) == [], label


@pytest.mark.parametrize("label", ["d·a = -a·d", "(d·a)(f2) + (a·d)(f2) = 0"])
def test_a_known_operator_passes_no_form_with_a_sign_without_the_guards(label, no_guards):
    w = _operator_world(AntiCommuting)
    lhs, rhs = _false_rows(w)[label]
    assert T._closed_paths(lhs, rhs, _tan(w), w["reg"]) == [], label


@pytest.mark.parametrize("prop", [AntiCommuting, GradedCommutative], ids=["AC", "GC"])
def test_the_true_twins_keep_their_verdicts(prop):
    """The rows the gate report names correct: two abstract derivation atoms (the caller's axiom) and two odd
    forms still swap with the sign; the composition rows that were open stay open."""
    w = _operator_world(prop)
    E1 = Derivation("E1", 1)
    (b1,) = forms("b1", degree=1)
    for s in (E1, b1):
        w["reg"].declare(s, prop())
    eng, reg, D1, a = _tan(w), w["reg"], w["D1"], w["a"]
    assert T._closed_paths(Product(D1, E1), Neg(Product(E1, D1)), eng, reg) == list(T.PATHS)
    assert T._closed_paths(Product(D1, D1), Z, eng, reg) == list(T.PATHS)
    assert T._closed_paths(Product(a, b1), Neg(Product(b1, a)), eng, reg) == list(T.PATHS)
    assert T._closed_paths(Wedge(a, b1), Neg(Wedge(b1, a)), eng, reg) == list(T.PATHS)
    (w2,) = forms("w2", degree=2)
    assert T._closed_paths(Product(d, w2), Product(w2, d), eng, reg) == []
    assert T._closed_paths(Act(Product(d, d), w["f2"]), Z, eng, reg) == list(T.PATHS)


def test_completeness_loss_16_a_known_operator_with_itself():
    """Completeness loss 16 (ledger): ``d`` declared ``AntiCommuting`` (or ``GradedCommutative``) no longer gives
    ``d·d = 0`` (no signed swap of a known operator, itself included). The applied identity closes undeclared."""
    for prop in (AntiCommuting, GradedCommutative):
        w = _operator_world(prop)
        assert T._closed_paths(Product(d, d), Z, _tan(w), w["reg"]) == [], prop
    w = T._world()
    assert T._closed_paths(Act(Product(d, d), w["f2"]), Z, _tan(w), w["reg"]) == list(T.PATHS)
    with pytest.raises(ConflictingDeclarationError):  # ι_X has edges: no AntiCommuting on it at all
        w["reg"].declare(Interior(w["X"]), AntiCommuting())


def test_wrong_fix_the_order_judgment_without_the_type_judges_reading(monkeypatch):
    """WRONG-FIX: the signed swap admitted without THE type judge's reading of the product (the r2 code)."""
    import jacopy.central.objects.kind as K_

    monkeypatch.setattr(K_, "signed_swap_reading", lambda a, b, registry=None: "graded")
    for prop in (AntiCommuting, GradedCommutative):
        w = _operator_world(prop)
        lhs, rhs = _false_rows(w)["d·a = -a·d"]
        assert T._closed_paths(lhs, rhs, _tan(w), w["reg"]) != [], prop


# --------------------------------------------------------------------- #
# ruling 2: the reading's witnesses never name the registry's            #
# --------------------------------------------------------------------- #


def _two_fixed(w, order):
    Dm, Dn = Derivation("Dm", M), Derivation("Dn", N)
    steps = [(Dm, AntiCommuting()), (Dm, Graded(1)), (Dn, AntiCommuting()), (Dn, Graded(3))]
    if order == "Dn first":
        steps = steps[2:] + steps[:2]
    for s, p in steps:
        w["reg"].declare(s, p)
    return Dm, Dn


@pytest.mark.parametrize("order", ["Dm first", "Dn first"])
def test_two_unrelated_odd_derivations_close_in_either_order(order):
    """K1 r3 M-1 / KT r3 M-1: ``Dm`` (m = 1) and ``Dn`` (n = 3), both AntiCommuting: a consistent system; every
    row closes on every path, whatever the order of the declarations."""
    w = T._world()
    Dm, Dn = _two_fixed(w, order)
    eng, reg = _tan(w), w["reg"]
    assert T._closed_paths(Product(Dn, Dn), Z, eng, reg) == list(T.PATHS)
    assert T._closed_paths(Product(Dm, Dm), Z, eng, reg) == list(T.PATHS)
    assert T._closed_paths(Product(Dn, Dm), Neg(Product(Dm, Dn)), eng, reg) == list(T.PATHS)


def test_two_symbolic_odd_derivations_close_in_either_order():
    """KT r3 M-1 A1: ``Dn`` (n) and ``Dm`` (n + 2), both AntiCommuting: n odd ⇒ n + 2 odd."""
    for first in (0, 1):
        w = T._world()
        Dn, Dm = Derivation("Dn", N), Derivation("Dm", N + 2)
        for s in ((Dn, Dm) if first == 0 else (Dm, Dn)):
            w["reg"].declare(s, AntiCommuting())
        eng, reg = _tan(w), w["reg"]
        assert T._closed_paths(Product(Dn, Dn), Z, eng, reg) == list(T.PATHS), first
        assert T._closed_paths(Product(Dm, Dm), Z, eng, reg) == list(T.PATHS), first


def test_wrong_fix_one_witness_name_space(monkeypatch):
    """WRONG-FIX: the reading's witnesses named like the registry's (the r2 code): the second subject is refused."""
    import jacopy.central.objects.kind as K_

    monkeypatch.setattr(K_, "_READ_WITNESS", K_._WITNESS)
    w = T._world()
    Dm, Dn = _two_fixed(w, "Dm first")
    assert T._closed_paths(Product(Dn, Dn), Z, _tan(w), w["reg"]) == []


def test_the_witness_name_spaces_are_disjoint():
    import jacopy.central.objects.kind as K_

    spaces = K_._WITNESS_SPACES
    assert len(set(spaces)) == len(spaces)
    assert not any(a != b and (a.startswith(b) or b.startswith(a)) for a in spaces for b in spaces)
    with pytest.raises(ValueError):
        K_._odd_condition(N, 0, "·other·")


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
# rulings 5, 6: the reason names the contradiction and the predicate     #
# --------------------------------------------------------------------- #


def _class_contradiction(w, first):
    Dn, hn = Derivation("Dn", N), Form("hn", degree=N)
    steps = [("cls", Derivation, AntiCommuting()), ("node", hn, Graded(2))]
    for kind, s, p in (steps if first == "class" else steps[::-1]):
        if kind == "cls":
            w["reg"].declare_for_class(s, p)
        else:
            w["reg"].declare(s, p)
    return Dn


@pytest.mark.parametrize("first", ["class", "graded"])
@pytest.mark.parametrize("method", ["expand", "search"])
def test_a_read_time_parity_contradiction_is_named(first, method):
    """K1 r3 K-3 / KT r3 K-2: class ``Derivation`` AntiCommuting with ``hn`` (degree n) ``Graded(2)``: ``Dn`` read
    odd has no common integer solution with n = 2 — RESIDUAL, and the reason says so."""
    w = T._world()
    Dn = _class_contradiction(w, first)
    res = prove(Product(Dn, Dn), Z, engine=_tan(w), registry=w["reg"], method=method)
    assert res.status != "CLOSED"
    assert "no common integer solution" in (res.reason or ""), res.reason
    assert "Dn" in (res.reason or "")


def test_wrong_fix_the_contradiction_swallowed_as_the_budget(monkeypatch):
    """WRONG-FIX: the contradiction read as any failure of the scan (the r2 code's budget)."""
    from jacopy.central.calculus import scalars as S

    real = S._consistently_odd

    def swallowed(n, registry):
        try:
            return real(n, registry)
        except ConflictingDeclarationError as exc:
            raise RuntimeError(str(exc)) from None

    monkeypatch.setattr(S, "_consistently_odd", swallowed)
    S._PROFILE_CACHE.clear()
    w = T._world()
    Dn = _class_contradiction(w, "class")
    res = prove(Product(Dn, Dn), Z, engine=_tan(w), registry=w["reg"])
    assert res.status != "CLOSED"
    assert "no common integer solution" not in (res.reason or "")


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
# ruling 7: a function symbol declared AntiCommuting                     #
# --------------------------------------------------------------------- #


def test_a_function_declared_anticommuting_is_accepted_and_read_as_a_conflict():
    """K1 r3 K-5 (the lead's decision after gate r2, locked): both guards on, the declaration is accepted; THE
    order judgment never moves the function, and the reason names the conflict."""
    from jacopy.central.objects import functions

    reg = PropertyRegistry()
    (h1,) = functions("h1", registry=reg)
    s = Symbol("s")
    reg.declare(s, Graded(1))
    reg.declare(h1, AntiCommuting())  # no ConflictingDeclarationError: accepted
    res = prove(Product(h1, h1), Z, registry=reg)
    assert res.status == "RESIDUAL"
    assert "h1 (a function (Graded(0)) also declared AntiCommuting)" in res.reason
    assert prove(Product(h1, s), Neg(Product(s, h1)), registry=reg).status == "RESIDUAL"


# --------------------------------------------------------------------- #
# ruling 8: the forcing declarations are cited                           #
# --------------------------------------------------------------------- #


def _forced(w):
    Dn = Derivation("Dn", N)
    an = Form("an", degree=N)
    w["reg"].declare_for_class(Derivation, AntiCommuting())
    w["reg"].declare(an, Graded(3))
    return Dn, an


def test_a_forced_class_oddness_cites_what_forces_it():
    """KT r3 K-1: class ``Derivation`` AntiCommuting, ``an`` (degree n) ``Graded(3)``: ``Dn·Dn = 0`` closes, and
    its ``requires`` cite ``an``'s ``Graded(3)`` (retracted, the certificate is unmet)."""
    w = T._world()
    Dn, _ = _forced(w)
    for path in ("prove", "search", "eas", "certify"):
        res = T._run(path, Product(Dn, Dn), Z, _tan(w), w["reg"])
        assert res.status == "CLOSED", path
        text = _requires_text(res)
        assert "Graded(degree=3) on an" in text, (path, text)
        assert "forced by the declarations on" in text, (path, text)


def test_wrong_fix_the_forcing_not_cited(monkeypatch):
    import jacopy.central.objects.kind as K_

    monkeypatch.setattr(K_, "_record_forcing", lambda expr, open_, subjects, registry: None)
    w = T._world()
    Dn, _ = _forced(w)
    res = T._run("prove", Product(Dn, Dn), Z, _tan(w), w["reg"])
    assert res.status == "CLOSED"
    assert "Graded(degree=3) on an" not in _requires_text(res)


# --------------------------------------------------------------------- #
# ruling 9: the wedge's sign reads the AntiCommuting parity condition    #
# --------------------------------------------------------------------- #


def _symbolic_odd(w):
    bk, cm = Form("bk", degree=K), Form("cm", degree=M)
    (Pp,) = p_vectors("Pp", degree=Degree.var("p"))
    for s in (bk, cm, Pp):
        w["reg"].declare(s, AntiCommuting())
    return bk, cm, Pp


def test_the_wedge_and_the_product_read_the_same_parity_condition():
    """KT r3 K-3: ``bk`` (k), ``cm`` (m), ``Pp`` (p) AntiCommuting: ``bk∧cm = −cm∧bk``, ``bk·cm = −cm·bk`` and
    ``Pp∧Pp = 0`` close under the conditions "k / m / p is odd" (cited)."""
    w = T._world()
    bk, cm, Pp = _symbolic_odd(w)
    eng, reg = _tan(w), w["reg"]
    for lhs, rhs, deg in ((Wedge(bk, cm), Neg(Wedge(cm, bk)), "k"), (Product(bk, cm), Neg(Product(cm, bk)), "k"),
                          (Wedge(Pp, Pp), Z, "p")):
        res = prove(lhs, rhs, engine=eng, registry=reg)
        assert res.status == "CLOSED", (lhs, rhs)
        assert f"its own degree {deg} is odd" in _requires_text(res), _requires_text(res)
    # the wrong sign stays open
    assert prove(Wedge(bk, cm), Wedge(cm, bk), engine=eng, registry=reg).status != "CLOSED"


def test_wrong_fix_the_wedge_signed_by_its_raw_degrees(monkeypatch):
    """WRONG-FIX: the wedge's slot canonicalization signs by its raw (symbolic) degrees (the r2 code)."""
    from jacopy.central.calculus import scalars as S

    monkeypatch.setattr(S, "order_parities", lambda items, parities, registry: parities)
    w = T._world()
    bk, cm, _ = _symbolic_odd(w)
    assert prove(Wedge(bk, cm), Neg(Wedge(cm, bk)), engine=_tan(w), registry=w["reg"]).status != "CLOSED"
