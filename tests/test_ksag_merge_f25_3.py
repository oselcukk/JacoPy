"""K-SAG Faz 2.5 round 3 merge (lanes P3, S3, T3): the lines the lanes left
to each other, each with its regression test and a wrong-fix control.

* Lichnerowicz grading: only the d / L of THE calculus grade (S3 ratchet R-9
  meets T3's operator-aware degree).
* a. the oracle's Schouten-Nijenhuis realization refuses a form operand, its
  zero multiple ``0·a`` included (T3 6.1, F25G2 K3 K-3).
* b. ``ProjectorAbsorbsExactFormsDefinition`` asks the typed-site question.
* c. the intrinsic d / L of a calculus naming no bundle ask it too.
* d. ``SlotZeroDefinition`` asks it.
* e. a goal left open by conflicting declarations says so (F25G2 T2a M-1).
* g. ``simplify`` on a too-deep expression raises a library error.
* h. ``rely_on_regularity`` names its object and claim.
"""

from __future__ import annotations

import pytest

from jacopy import prove
from jacopy.algebra.derivation import Act
from jacopy.core.expr import Integer, Neg, Product, Sum, Symbol
from jacopy.core.multi_eval import MultiEval
from jacopy.core.registry import PropertyRegistry
from jacopy.core.symbolic_degree import Degree
from jacopy.central.objects import forms, functions, vector_fields


# --------------------------------------------------------------------- #
# Lichnerowicz grading: the owner test of THE calculus                   #
# --------------------------------------------------------------------- #


def _lichnerowicz():
    from jacopy.central.calculus.bracket_calculus import BracketCalculus
    from jacopy.central.objects.multivector import PVector
    from jacopy.packages.generalized.r_twisted import lichnerowicz_calculus
    from jacopy.packages.poisson.nambu import NambuPoissonStructure

    N = NambuPoissonStructure(PVector("θ", degree=2))
    reg = PropertyRegistry()
    L = lichnerowicz_calculus(N)

    def other_bracket(a, b):
        return a

    foreign = BracketCalculus("foreign", anchor=N.sharp_vf, bracket=other_bracket, form_degree=L._form_degree,
                              section_test=L._section_test, structure=N)
    return N, reg, L, foreign, PVector("Q", degree=2)


def test_only_the_lichnerowicz_calculus_own_d_raises_its_degree():
    from jacopy.packages.generalized.r_twisted import lichnerowicz_calculus

    N, reg, L, foreign, Q = _lichnerowicz()
    assert L.form_degree(Act(L.d, Q), reg) == Degree.const(3)
    assert L.form_degree(Act(lichnerowicz_calculus(N).d, Q), reg) == Degree.const(3)  # rebuilt: same calculus
    # a calculus naming N with another bracket is ANOTHER calculus: its d is not graded here
    with pytest.raises(ValueError):
        L.form_degree(Act(foreign.d, Q), reg)
    assert not L.is_section(Act(foreign.d, Q))


def test_wrong_fix_grading_by_the_structure_alone_is_seen(monkeypatch):
    # the lane's first reading (same_structure(op.structure, N)) grades the foreign d
    import jacopy.central.calculus.bracket_calculus as bc
    from jacopy.core.trust import same_structure

    N, reg, L, foreign, Q = _lichnerowicz()
    monkeypatch.setattr(bc, "belongs_to", lambda op, calc: same_structure(getattr(op, "structure", None), N))
    assert L.form_degree(Act(foreign.d, Q), reg) == Degree.const(3)


# --------------------------------------------------------------------- #
# a. the oracle's SN realization refuses a form operand                  #
# --------------------------------------------------------------------- #


def _sn_setup():
    from jacopy.central.tangent.schouten import sn_bracket

    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    X, Y, Z = vector_fields("X Y Z")
    (a,) = forms("a", degree=1)
    (w,) = forms("w", degree=2)
    return reg, f, X, Y, Z, a, w, sn_bracket


def _verdict(lhs, rhs, reg):
    from jacopy.oracle import check_equal

    return check_equal(lhs, rhs, registry=reg, samples=2, timeout=60)


def test_a_the_oracle_refuses_a_form_in_an_sn_slot():
    pytest.importorskip("sympy")  # the model oracle needs the optional ``oracle`` extra
    reg, f, X, Y, Z, a, w, sn = _sn_setup()
    zero = Integer(0)
    for bad in (Product(zero, a), Product(zero, w), a, Sum(a, Neg(a)), Neg(Product(zero, a))):
        for lhs in (sn(bad, Z), sn(Z, bad)):
            r = _verdict(lhs, zero, reg)
            assert r.verdict == "UNSUPPORTED" and r.unsupported_type == "SN[on form]", (lhs, r)
            r = _verdict(Sum(lhs, f), f, reg)
            assert r.verdict != "AGREE", (lhs, r)


def test_a_the_oracle_still_realizes_the_sn_bracket_of_multivectors():
    pytest.importorskip("sympy")  # the model oracle needs the optional ``oracle`` extra
    reg, f, X, Y, Z, a, w, sn = _sn_setup()
    zero = Integer(0)
    assert _verdict(sn(Product(zero, X), Z), zero, reg).verdict == "AGREE"
    assert _verdict(sn(Product(zero, f), Z), zero, reg).verdict == "AGREE"
    assert _verdict(Sum(sn(X, f), Neg(Act(X, f))), zero, reg).verdict == "AGREE"  # [X, f]_SN = X(f)
    assert _verdict(sn(X, f), zero, reg).verdict == "DISAGREE"


def test_a_wrong_fix_the_zero_form_read_as_the_function_zero_is_seen(monkeypatch):
    pytest.importorskip("sympy")  # the model oracle needs the optional ``oracle`` extra
    import jacopy.oracle.realize as R

    reg, f, X, Y, Z, a, w, sn = _sn_setup()
    monkeypatch.setattr(R, "_carries_form", lambda e, env, path: False)
    assert _verdict(sn(Product(Integer(0), a), Z), Integer(0), reg).verdict == "AGREE"


def test_a_the_oracle_form_reading_asks_no_library_predicate():
    pytest.importorskip("sympy")  # the model oracle needs the optional ``oracle`` extra
    import ast
    import inspect

    import jacopy.oracle.realize as R

    names = {n.id if isinstance(n, ast.Name) else n.attr
             for n in ast.walk(ast.parse(inspect.getsource(R._carries_form)))
             if isinstance(n, (ast.Name, ast.Attribute))}
    assert not names & {"kind_of", "typed_site", "is_scalar_function", "structurally_zero"}, names


# --------------------------------------------------------------------- #
# b, c, d. the rules the lanes left listed ask THE typed-site question  #
# --------------------------------------------------------------------- #


def test_bcd_the_left_rules_ask_typed_site():
    from tests.test_contract_rule_typing import ALLOWED, asks_typed_site
    from jacopy.central.calculus.bracket_calculus import (
        IntrinsicDDefinition,
        IntrinsicLDefinition,
        SlotZeroDefinition,
    )
    from jacopy.packages.generalized.exact_locality_projector import ProjectorAbsorbsExactFormsDefinition

    for cls in (ProjectorAbsorbsExactFormsDefinition, SlotZeroDefinition, IntrinsicDDefinition, IntrinsicLDefinition):
        assert asks_typed_site(cls), cls
        assert f"{cls.__module__}.{cls.__qualname__}" not in ALLOWED, cls


def test_b_the_projector_fires_on_a_typed_tm_site_only():
    from jacopy.central.objects.endomorphism import EndoForm
    from jacopy.central.tangent.exterior import CARTAN_TM
    from jacopy.packages.generalized.exact_locality_projector import ProjectorAbsorbsExactFormsDefinition

    reg = PropertyRegistry()
    (g,) = functions("g", registry=reg)
    rule = ProjectorAbsorbsExactFormsDefinition("P", reg)
    assert rule.matches(EndoForm("P", Act(CARTAN_TM.d, g)))


def test_b_wrong_fix_the_projector_without_typed_site_is_seen(monkeypatch):
    # the typed-site question is the one that answers on an ill-typed site
    import jacopy.proof.kernel.extensionality as ext
    from jacopy.central.objects.endomorphism import EndoForm
    from jacopy.central.tangent.exterior import CARTAN_TM
    from jacopy.packages.generalized.exact_locality_projector import ProjectorAbsorbsExactFormsDefinition

    reg = PropertyRegistry()
    (g,) = functions("g", registry=reg)
    rule = ProjectorAbsorbsExactFormsDefinition("P", reg)
    site = EndoForm("P", Act(CARTAN_TM.d, g))
    monkeypatch.setattr(ext, "typed_site", lambda *a, **k: False)
    assert not rule.matches(site)


def _tilde():
    from jacopy.central.calculus.bracket_calculus import IntrinsicDDefinition
    from jacopy.packages.poisson import poisson_structure
    from jacopy.packages.poisson.tilde import d_tilde, tilde_calculus

    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    al, be = forms("al be", degree=1)
    P = poisson_structure()
    return reg, f, al, be, P, d_tilde, IntrinsicDDefinition(tilde_calculus(P), reg)


def test_c_the_intrinsic_d_of_a_bundleless_calculus_needs_a_typed_site():
    reg, f, al, be, P, d_tilde, rule = _tilde()
    assert rule.matches(MultiEval(d_tilde(P, f), al))
    assert rule.matches(MultiEval(d_tilde(P, d_tilde(P, f)), al, be))
    # an undeclared operand: no shown type, the rule does not fire (it used to, recording the arity)
    assert not rule.matches(MultiEval(d_tilde(P, Symbol("h")), al, be))


def test_c_wrong_fix_a_bundleless_calculus_answering_true_is_seen(monkeypatch):
    import jacopy.proof.kernel.extensionality as ext

    reg, f, al, be, P, d_tilde, rule = _tilde()
    monkeypatch.setattr(ext, "typed_site", lambda *a, **k: True)
    # no degree is read from the arity (K-SAG F25-T4): the wrong fix also hands the rule a degree
    monkeypatch.setattr(type(rule), "_degree_of_arg", lambda self, omega: 1)
    assert rule.matches(MultiEval(d_tilde(P, Symbol("h")), al, be))


# --------------------------------------------------------------------- #
# e. conflicting declarations are named                                  #
# --------------------------------------------------------------------- #


def _nc():
    from jacopy.central.algebroid import algebroid, algebroid_engine
    from jacopy.core.properties import NonCommuting

    reg = PropertyRegistry()
    f2, g2 = functions("f2 g2", registry=reg)
    reg.declare(f2, NonCommuting())
    E = algebroid("E", declare=("lie",))
    a, b = E.sections("a b")
    return reg, f2, g2, a, b, algebroid_engine(E, registry=reg)


def test_e_a_goal_left_open_by_conflicting_declarations_says_so():
    reg, f2, g2, a, b, eng = _nc()
    for method in ("expand", "search"):
        res = prove(Product(a, f2), Product(f2, a), engine=eng, registry=reg, method=method)
        assert res.status == "RESIDUAL", method
        assert "conflicting declarations: f2" in res.reason and "NonCommuting" in res.reason, res.reason
    assert prove(Product(a, g2), Product(g2, a), engine=eng, registry=reg).status == "CLOSED"
    other = prove(a, b, engine=eng, registry=reg)
    assert other.status == "RESIDUAL" and "conflicting" not in (other.reason or "")


def test_e_wrong_fix_an_unnamed_conflict_is_seen(monkeypatch):
    import jacopy.central.calculus.scalars as S

    reg, f2, g2, a, b, eng = _nc()
    monkeypatch.setattr(S, "order_conflicts", lambda expr, registry: ())
    res = prove(Product(a, f2), Product(f2, a), engine=eng, registry=reg)
    assert res.status == "RESIDUAL" and "conflicting" not in (res.reason or "")


# --------------------------------------------------------------------- #
# g. simplify on a too-deep expression                                   #
# --------------------------------------------------------------------- #


def _deep(depth):
    reg = PropertyRegistry()
    g, h = functions("g h", registry=reg)
    e = g
    for i in range(depth):
        e = Sum(e, Neg(h)) if i % 2 else Product(e, h)
    return reg, e


def test_g_simplify_reports_a_too_deep_expression_as_a_library_error():
    from jacopy.algorithms.simplify import simplify
    from jacopy.errors import ExpressionDepthError, JacoPyError

    reg, e = _deep(1500)
    with pytest.raises(ExpressionDepthError) as info:
        simplify(e, reg)
    assert isinstance(info.value, JacoPyError) and isinstance(info.value, RecursionError)
    assert prove(e, e, registry=reg).status == "RESIDUAL"


def test_g_wrong_fix_a_bare_recursion_error_is_seen():
    # without the entry's boundary (the passes called directly) the error is a
    # bare RecursionError: the test above tells the two apart
    import importlib

    from jacopy.proof.registry_facts import registry_context

    S = importlib.import_module("jacopy.algorithms.simplify")

    reg, e = _deep(1500)
    with registry_context(reg), pytest.raises(RecursionError) as info:
        S._simplify(e, reg, 64)
    assert type(info.value) is RecursionError


# --------------------------------------------------------------------- #
# h. rely_on_regularity names its object and its claim                   #
# --------------------------------------------------------------------- #


def test_h_regularity_is_relied_on_for_the_algebroid_and_the_regular_claim(monkeypatch):
    import jacopy.core.trust as T
    from jacopy.central.algebroid import algebroid, locality_projector
    from jacopy.central.objects import Bundle

    E = algebroid("E", Bundle("E"), declare=("regular",))
    P = locality_projector(E)
    seen = []
    real = T.rely_on

    def spy(source, of, subject, statement, *, claim=None):
        seen.append((source, of, claim))
        return real(source, of, subject, statement, claim=claim)

    monkeypatch.setattr(T, "rely_on", spy)
    P.rely_on_regularity()
    ((source, of, claim),) = seen
    assert of is E and claim == "regular" and source.flag == "regular"
    assert T.source_kind(source, of, claim) == T.SOURCE_DECLARATION
