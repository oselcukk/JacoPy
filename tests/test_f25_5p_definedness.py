"""Definedness is a property of the goal, not of the method (K-SAG F25-5 lane P).

* F25G4 S-1 (K4 S-1, K2 S-1): the inverse of a base the library shows to be zero
  is INVALID on every entry -- ``prove`` with any method and any engine,
  ``certify`` with any chain, ``show_equal``, a gated strategy's ``prove``, a
  theorem record. THE zero judgment (``result.inverse_base_zero``) sits inside
  the gate every entry asks (``goal_gate``); no entry hands it a zero test.
* F25G4 S-6 (K3a S-1, K3b S-6): a non-natural power is an operation of the
  scalars only. ``a^(-1)`` (a 1-form), ``X^(-1)``, ``u^(-1)`` (a section),
  ``P^(-1)``, ``(a^c)^(-1)``, ``a^(1/2)``, ``a^k`` are no objects: INVALID, typed
  as a mismatch, undefined, with no degree. Only a scalar base gets a recorded
  condition (``b != 0``, ``b >= 0``, ``b > 0``).
* T2a M-2: ``f^(-1)`` is a function. K2 M-2: ``0^(1/2) = 0`` is defined and
  ``f^(1/2)`` records ``f >= 0``. K2 K-1: ``(X + a)^0`` is no more defined than
  ``(X + a)(X + a)``. K2 K-2 / K3b: ``degree_of`` gives no degree to an
  ill-typed value. K2 M-1 / K3b M-1: a T(M) side is compared in T(M).
  T2a K-3: one engine, one goal, one verdict, with or without ``registry=``.
  The prove gate's engine boundary is narrowed to a caller's exception.
"""

from __future__ import annotations

import ast
import pathlib

import pytest

import jacopy
from jacopy.algebra.derivation import Act, degree_of
from jacopy.central.algebroid import algebroid
from jacopy.central.objects import Bundle, forms, functions, metric, p_vectors, tangent_bundle, vector_fields
from jacopy.central.objects.kind import kind_of
from jacopy.central.tangent.exterior import CARTAN_TM
from jacopy.central.tangent.tangent_expansion import tangent_engine
from jacopy.core.expr import Integer, Neg, Power, Product, Rational, Sum, Symbol
from jacopy.core.registry import PropertyRegistry
from jacopy.core.wedge import Wedge
from jacopy.proof import Theorem, certify, prove
from jacopy.proof.chain import ProofChain
from jacopy.proof.expansion import ExpansionEngine
from jacopy.proof.kernel.extensionality import is_defined
from jacopy.proof.result import Goal, goal_gate
from jacopy.proof.search import SearchStrategy
from jacopy.proof.strategies import ExpandAndSimplify, ProofFailure
from jacopy.proof.verifier import show_equal

Z = Integer(0)
ROOT = pathlib.Path(jacopy.__file__).parent


@pytest.fixture()
def env():
    reg = PropertyRegistry()
    f, g = functions("f g", registry=reg)
    X, Y = vector_fields("X Y")
    a, c = forms("a c", degree=1)
    (w,) = forms("w", degree=2)
    (P2,) = p_vectors("P2", degree=2)
    E = algebroid("E", Bundle("E"), declare=("antisymmetric",))
    (u,) = E.sections("u")
    return dict(reg=reg, f=f, g=g, X=X, Y=Y, a=a, c=c, w=w, P2=P2, u=u, eng=tangent_engine(registry=reg))


def _engine_zeros(env):
    """Bases the library shows zero only by its normal form (no structural zero)."""
    f, X = env["f"], env["X"]
    return {
        "L_X f - X(f)": Sum(Act(CARTAN_TM.lie(X), f), Neg(Act(X, f))),
        "X(f) - X(f)": Sum(Act(X, f), Neg(Act(X, f))),
    }


def _engines(env):
    return {"tangent": env["eng"], "none": None, "empty": ExpansionEngine([], registry=env["reg"])}


# ------------------------------------------------------------------ #
# S-1: one zero judgment inside the gate                              #
# ------------------------------------------------------------------ #


@pytest.mark.parametrize("which", ["L_X f - X(f)", "X(f) - X(f)"])
def test_the_inverse_of_a_library_zero_is_invalid_on_every_entry(env, which):
    reg = env["reg"]
    P = Power(_engine_zeros(env)[which], Integer(-1))
    for lhs, rhs in ((P, P), (Sum(P, Neg(P)), Z), (Power(Integer(1), P), Integer(1))):
        for name, eng in _engines(env).items():
            for method in ("expand", "search", ExpandAndSimplify()):
                res = prove(lhs, rhs, engine=eng, registry=reg, method=method)
                assert res.status == "INVALID" and "zero" in res.reason, (which, name, method, res.status)
            with pytest.raises(ProofFailure, match="INVALID"):
                show_equal(lhs, rhs, engine=eng, registry=reg)
            with pytest.raises(ProofFailure, match="INVALID"):
                SearchStrategy().prove(lhs, rhs, registry=reg, engine=eng)
        # the kernel, whatever chain is proposed (the empty reflexive one included)
        res = certify(Goal(lhs, rhs), ProofChain([]), registry=reg)
        assert res.status == "INVALID", (which, lhs, res.status)
        res = certify(Goal(lhs, rhs), ProofChain([]), registry=reg, engine=ExpansionEngine([], registry=reg))
        assert res.status == "INVALID"
    # a theorem record of the claim is no replayed record
    t = Theorem(name="t", statement="P = P", lhs=P, rhs=P, proof=ProofChain([])).with_structural_requires(reg)
    assert any("gate refuses" in r for r in t.unreplayed_reasons()), t.unreplayed_reasons()


def test_wrong_fix_a_zero_test_outside_the_gate_reopens_show_equal(env, monkeypatch):
    """The control: with THE judgment reduced to the structural zero (the zero
    test left to one entry), ``show_equal`` and ``certify`` close the inverse of
    a library zero again -- the test above sees it."""
    import jacopy.proof.result as result
    from jacopy.proof.kernel.extensionality import zero_reason

    reg = env["reg"]
    P = Power(_engine_zeros(env)["L_X f - X(f)"], Integer(-1))
    # THE library normal form is read by result.library_reading (the motor of inverse_base_zero and of the
    # FULL mode of the power judgment, K-SAG F25-6 pilot P1): the wrong fix lifts it (no number is read)
    from jacopy.core.numeral import Reading

    monkeypatch.setattr(result, "library_reading", lambda b, registry=None: Reading("symbolic"))
    assert result.inverse_base_zero(P.base, reg) == zero_reason(P.base, reg)
    # the wrong fix writes "L_X f − X(f) is nonzero" over a zero: no longer INVALID but a goal that closes under that
    # false condition. Since K-SAG F26-MEK item 5d a compound base's condition closes nothing (RESIDUAL naming it),
    # so the wrong fix shows as the false condition, not as a CLOSED verdict
    res = certify(Goal(P, P), ProofChain([]), registry=reg)
    assert res.status == "RESIDUAL" and any("is nonzero" in a.name for a in res.closes_if), (res.status, res.reason)
    # an engine that cannot show the zero itself (K-SAG F26-MEK item 5, K5-m: the gate also asks the proving
    # engine, and the tangent engine proves L_X f - X(f) = 0 on its own): the wrong fix turns show_equal's INVALID
    # into that conditional RESIDUAL
    with pytest.raises(ProofFailure) as info:
        show_equal(P, P, engine=ExpansionEngine([], registry=reg), registry=reg)
    assert "INVALID" not in str(info.value)
    with pytest.raises(ProofFailure, match="INVALID"):
        show_equal(P, P, engine=env["eng"], registry=reg)  # the proving engine's own zero still refuses it


def test_the_inverse_of_an_undecided_scalar_closes_with_its_condition(env):
    reg, f, g = env["reg"], env["f"], env["g"]
    P = Power(Sum(f, g), Integer(-1))
    # f + g is a compound base nobody shows zero or nonzero: every entry reaches the goal and closes it only under
    # the recorded condition — a RESIDUAL naming it (K-SAG F26-MEK item 5d); the plain f closes under it
    for name, eng in _engines(env).items():
        res = prove(P, P, engine=eng, registry=reg)
        assert res.status == "RESIDUAL" and res.closes_if, (name, res.status, res.reason)
        assert any("is nonzero (invertible)" in a.name for a in res.closes_if), res.closes_if
        assert all(a in res.requires for a in res.closes_if)
    res = certify(Goal(P, P), ProofChain([]), registry=reg)
    assert res.status == "RESIDUAL" and any("is nonzero" in a.name for a in res.closes_if)
    with pytest.raises(ProofFailure):
        show_equal(P, P, engine=env["eng"], registry=reg)
    Pf = Power(f, Integer(-1))
    res = certify(Goal(Pf, Pf), ProofChain([]), registry=reg)
    assert res.closed and any("is nonzero" in a.name for a in res.requires)
    show_equal(Pf, Pf, engine=env["eng"], registry=reg)


def test_one_gate_ratchet_no_entry_hands_the_gate_a_zero_test():
    """The definedness judgment has ONE seat: ``undefined_goal`` (asked only by
    ``goal_gate``) asks ``inverse_base_zero``; no gate takes a zero test, and no
    other library function asks the judgments the gate is made of."""
    import inspect

    import jacopy.proof.result as result

    for fn in (result.goal_gate, result.entry_gate, result.undefined_goal):
        assert "zero_test" not in inspect.signature(fn).parameters, fn
    callers: dict = {}
    for path in sorted(ROOT.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for fn in ast.walk(tree):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for node in ast.walk(fn):
                if isinstance(node, ast.Call):
                    f = node.func
                    name = f.id if isinstance(f, ast.Name) else (f.attr if isinstance(f, ast.Attribute) else None)
                    if name in ("inverse_base_zero", "undefined_goal", "check_goal", "untyped_goal"):
                        callers.setdefault(name, set()).add((str(path.relative_to(ROOT)), fn.name))
    # THE library zero judgment has ONE seat for powers: the definedness judgment of a power
    # (jacopy.proof.kernel.power_domain, asked by undefined_goal, the step definedness and the
    # normalizers' declared requirements) and the Nonzero judge (K-SAG F25-6 pilot P1)
    assert callers["inverse_base_zero"] == {("proof/kernel/power_domain.py", "is_zero")}, callers
    assert callers["undefined_goal"] == {("proof/result.py", "goal_gate")}, callers
    assert callers["check_goal"] == {("proof/result.py", "goal_gate")}, callers
    assert callers["untyped_goal"] == {("proof/result.py", "goal_gate")}, callers


# ------------------------------------------------------------------ #
# S-6: a non-natural power is an operation of the scalars             #
# ------------------------------------------------------------------ #


def _non_scalar_powers(env):
    a, c, w, X, u, P2 = env["a"], env["c"], env["w"], env["X"], env["u"], env["P2"]
    return [
        Power(a, Integer(-1)), Power(w, Integer(-1)), Power(X, Integer(-1)), Power(u, Integer(-1)),
        Power(P2, Integer(-1)), Power(Wedge(a, c), Integer(-1)), Power(Product(env["f"], a), Integer(-1)),
        Power(a, Rational(1, 2)), Power(X, Rational(1, 2)), Power(a, Symbol("k")), Power(Product(X, env["Y"]), Integer(-1)),
    ]


def test_a_non_natural_power_of_a_non_scalar_is_no_object(env):
    reg, eng = env["reg"], env["eng"]
    for p in _non_scalar_powers(env):
        assert kind_of(p, reg).kind == "mismatch", p
        assert not is_defined(p, reg), p
        with pytest.raises(ValueError):
            degree_of(p, reg)
        for lhs, rhs in ((p, p), (Sum(p, Neg(p)), Z)):
            for method in ("expand", "search"):
                res = prove(lhs, rhs, engine=eng, registry=reg, method=method)
                assert res.status == "INVALID", (p, method, res.status)
                assert not any("invertible" in a.name for a in res.requires)
            with pytest.raises(ProofFailure, match="INVALID"):
                show_equal(lhs, rhs, engine=eng, registry=reg)
            assert certify(Goal(lhs, rhs), ProofChain([]), registry=reg).status == "INVALID"


def test_wrong_fix_a_power_typing_that_ignores_the_base_reopens_a_inverse(env, monkeypatch):
    """The control: a Power typing that reads every known base as a scalar
    closes ``a^(-1) = a^(-1)`` again (with a meaningless "invertible" record)."""
    import jacopy.central.objects.kind as kind

    reg, a = env["reg"], env["a"]
    p = Power(a, Integer(-1))
    monkeypatch.setattr(kind, "_scalar_kind", lambda k: k.known)
    res = prove(p, p, engine=env["eng"], registry=reg)
    assert res.closed and any("invertible" in a.name for a in res.requires), res.status


def test_a_non_natural_power_of_a_function_is_a_function(env):
    """T2a M-2: one reading of ``f^(-1)`` -- a function, its condition in
    ``requires`` (and the twins of S-6 close)."""
    reg, f, g, X, eng = env["reg"], env["f"], env["g"], env["X"], env["eng"]
    inv = Power(f, Integer(-1))
    for p in (inv, Power(f, Rational(1, 2)), Power(f, Rational(-1, 2)), Power(Sum(f, g), Integer(-3))):
        assert kind_of(p, reg).kind == "function", p
        assert degree_of(p, reg) == 0
        assert is_defined(p, reg)
    for lhs, rhs in (
        (Sum(inv, Neg(inv)), Z),
        (Sum(Product(inv, g), Product(inv, g)), Product(Integer(2), inv, g)),
        (Sum(Product(inv, X), Neg(Product(inv, X))), Z),
        (Product(g, inv), Product(inv, g)),
    ):
        res = prove(lhs, rhs, engine=eng, registry=reg)
        assert res.closed, (lhs, res.status, res.reason)
        assert any("f is nonzero (invertible)" in a.name for a in res.requires)
    assert not prove(Product(g, inv), g, engine=eng, registry=reg).closed


# ------------------------------------------------------------------ #
# K2 M-2: the condition follows the exponent                          #
# ------------------------------------------------------------------ #


def test_a_real_root_records_a_sign_condition_and_of_zero_is_zero(env):
    reg, f, eng = env["reg"], env["f"], env["eng"]
    zf = Product(Z, f)
    for e in (Rational(1, 2), Rational(3, 2)):
        root = Power(zf, e)
        assert is_defined(root, reg)
        res = prove(Sum(root, Neg(root)), Z, engine=eng, registry=reg)
        assert res.closed and not any("nonzero" in a.name for a in res.requires), (e, res.status, res.requires)
    res = prove(Sum(Power(f, Rational(1, 2)), Neg(Power(f, Rational(1, 2)))), Z, engine=eng, registry=reg)
    assert res.closed
    names = [a.name for a in res.requires]
    assert any("f ≥ 0 (a real root)" in n for n in names) and not any("invertible" in n for n in names), names
    res = prove(Power(f, Rational(-1, 2)), Power(f, Rational(-1, 2)), engine=eng, registry=reg)
    assert res.closed and any("f > 0" in a.name for a in res.requires)


def test_a_negative_root_of_zero_and_an_even_root_of_a_negative_numeral_are_invalid(env):
    reg, f, eng = env["reg"], env["f"], env["eng"]
    for p in (Power(Product(Z, f), Rational(-1, 2)), Power(Z, Rational(-1, 2)), Power(Integer(-1), Rational(1, 2))):
        assert prove(p, p, engine=eng, registry=reg).status == "INVALID", p
    # an odd root of a negative numeral is a real number
    p = Power(Integer(-8), Rational(1, 3))
    assert prove(p, p, engine=eng, registry=reg).closed


def test_a_symbolic_power_records_its_condition(env):
    reg, f, eng = env["reg"], env["f"], env["eng"]
    (n,) = functions("n", registry=reg)
    p = Power(f, n)
    assert kind_of(p, reg).kind == "function"
    res = prove(Sum(p, Neg(p)), Z, engine=eng, registry=reg)
    assert res.closed and any("f > 0 (a real power)" in a.name for a in res.requires), res.requires
    q = Power(Product(Z, f), n)
    res = prove(Sum(q, Neg(q)), Z, engine=eng, registry=reg)
    assert res.closed and any("n > 0" in a.name for a in res.requires), res.requires


# ------------------------------------------------------------------ #
# K2 K-1, K-2, K3b: no degree and no unit for an ill-typed value      #
# ------------------------------------------------------------------ #


def test_the_zeroth_power_needs_the_product(env):
    reg, X, a, f, eng = env["reg"], env["X"], env["a"], env["f"], env["eng"]
    bad = Power(Sum(X, a), Z)
    assert kind_of(bad, reg).kind == "mismatch"
    assert prove(bad, Integer(1), engine=eng, registry=reg).status == "INVALID"
    for b in (f, a, X):
        assert prove(Power(b, Z), Integer(1), engine=eng, registry=reg).closed, b


def test_degree_of_refuses_an_ill_typed_value(env):
    reg, X, Y, a, c, u = env["reg"], env["X"], env["Y"], env["a"], env["c"], env["u"]
    from jacopy.algebra.lie_bracket_vf import LieBracketVF
    from jacopy.central.objects.interior import Interior

    for bad in (
        Wedge(Sum(X, a), c), LieBracketVF(Sum(X, a), Y), Sum(Product(Z, u), a), Act(Interior(Sum(X, env["f"])), c),
        Power(X, Integer(-1)), Power(u, Integer(-1)),
    ):
        assert kind_of(bad, reg).kind == "mismatch", bad
        with pytest.raises(ValueError, match="ill-typed"):
            degree_of(bad, reg)
    # the well-typed twins keep their degree
    assert degree_of(Wedge(a, c), reg) == 2
    assert degree_of(LieBracketVF(X, Y), reg) == 0
    assert degree_of(Power(env["f"], Integer(-1)), reg) == 0


# ------------------------------------------------------------------ #
# K2 M-1 / K3b M-1: a T(M) side is compared in T(M)                   #
# ------------------------------------------------------------------ #


def test_a_tensor_algebra_side_is_compared_in_the_tensor_algebra(env):
    from jacopy.core.multi_eval import MultiEval

    reg, X, a, eng = env["reg"], env["X"], env["a"], env["eng"]
    g = metric("g")
    true = [
        (Sum(Sum(X, a), Neg(a)), X),
        (Sum(Sum(X, a), Neg(X)), a),
        (Sum(Sum(a, g), Neg(g)), a),
        (Act(CARTAN_TM.lie(X), Sum(X, a)), Act(CARTAN_TM.lie(X), a)),
        (MultiEval(Sum(a, g), X), Sum(MultiEval(a, X), MultiEval(g, X))),
    ]
    for lhs, rhs in true:
        res = prove(lhs, rhs, engine=eng, registry=reg)
        assert res.closed, (lhs, rhs, res.status, res.reason)
    # the false twins stay open (well typed in T(M), not proved)
    for lhs, rhs in ((Sum(Sum(X, a), Neg(a)), a), (Sum(Sum(a, g), Neg(g)), g)):
        res = prove(lhs, rhs, engine=eng, registry=reg)
        assert not res.closed and res.status != "CLOSED", (lhs, rhs)
    # a homogeneous side against another kind is still ill typed
    assert prove(X, a, engine=eng, registry=reg).status == "INVALID"


# ------------------------------------------------------------------ #
# T2a K-3: one engine, one goal, one verdict                          #
# ------------------------------------------------------------------ #


def test_the_engines_registry_is_the_proofs_context_when_none_is_given():
    from jacopy.central.objects import functions as fns

    R1 = PropertyRegistry()
    (h,) = fns("h", registry=R1)
    eng = tangent_engine(registry=R1)
    goal = (Act(Z, h), Z)
    with_reg = prove(*goal, engine=eng, registry=R1)
    without = prove(*goal, engine=eng)
    assert with_reg.status == without.status == "CLOSED", (with_reg.status, without.status)
    assert [a.name for a in with_reg.requires] == [a.name for a in without.requires]


# ------------------------------------------------------------------ #
# the prove gate's engine boundary: a caller's exception only          #
# ------------------------------------------------------------------ #


def test_a_library_typing_bug_in_the_gate_is_seen(env, monkeypatch):
    """An exception raised by library code alone is a typing bug: it
    propagates from the gate (never a RESIDUAL that no test turns red)."""
    import jacopy.proof.result as result

    reg, f = env["reg"], env["f"]
    # a library callable called with the wrong arity: the traceback holds library frames only
    monkeypatch.setattr(result, "check_goal", Power)
    with pytest.raises(TypeError):
        goal_gate(f, f, reg)


def test_a_callers_exception_in_the_gate_is_a_residual(env):
    reg, f = env["reg"], env["f"]

    class Raising(Symbol):
        @property
        def wedge_degree(self):
            raise KeyError("a caller's broken hook")

    r = Raising("r")
    verdict = goal_gate(r, r, reg)
    assert verdict[0] == "RESIDUAL" and "KeyError" in verdict[1], verdict
    res = prove(r, r, registry=reg)
    assert res.status == "RESIDUAL" and "KeyError" in res.reason


# ------------------------------------------------------------------ #
# merge item (lane B): w(X3, Y2) on every path                         #
# ------------------------------------------------------------------ #


def test_mixed_tangent_dimensions_are_invalid_on_every_path():
    from jacopy.core.multi_eval import MultiEval

    reg = PropertyRegistry()
    (w,) = forms("w", degree=2)
    (X3,) = vector_fields("X3", bundle=tangent_bundle(dim=3))
    (Y2,) = vector_fields("Y2", bundle=tangent_bundle(dim=2))
    eng = tangent_engine(registry=reg)
    lhs, rhs = MultiEval(w, X3, Y2), Neg(MultiEval(w, Y2, X3))
    assert prove(lhs, rhs, engine=eng, registry=reg).status == "INVALID"
    assert certify(Goal(lhs, rhs), ProofChain([]), registry=reg).status == "INVALID"
    with pytest.raises(ProofFailure, match="INVALID"):
        show_equal(lhs, rhs, engine=eng, registry=reg)


def test_an_ill_typed_factor_has_no_parity_and_is_never_moved(env):
    """With no degree, an ill-typed factor stops commutation: the product
    sorter refuses to sort it, the wedge does not swap it, and simplify keeps
    the order (never read as an even factor)."""
    from jacopy.algebra.derivation import degree_of as _deg
    from jacopy.algorithms.simplify import simplify
    from jacopy.algorithms.sort_product import sort_product
    from jacopy.errors import UngradedFactorError

    reg, a, c, X = env["reg"], env["a"], env["c"], env["X"]
    for bad in (Power(a, Integer(-1)), Power(X, Integer(-1)), Wedge(Sum(X, a), c)):
        with pytest.raises(ValueError):
            _deg(bad, reg)
        with pytest.raises(UngradedFactorError):
            sort_product(Product(c, bad), reg)
        assert Wedge(c, bad).slot_symmetry(reg).parities[1] is None
        left, right = simplify(Product(bad, c), reg), simplify(Product(c, bad), reg)
        assert left != right and left != Neg(right), (bad, left, right)


def test_the_identities_of_an_inverse_function_close_and_their_twins_do_not(env):
    """T2a M-2 / K2 K-5: f·f^(-1) = 1, f^2·f^(-1) = f, (f^(-1))^(-1) = f,
    X(f^(-1)) = -f^(-2)·X(f), (f^(1/2))^2 = f and 0^(1/2) = 0 close, each with
    the power's recorded condition; the false twins and the non-scalar ones
    do not."""
    reg, f, g, X, a, eng = env["reg"], env["f"], env["g"], env["X"], env["a"], env["eng"]
    inv = Power(f, Integer(-1))
    root = Power(f, Rational(1, 2))
    true = [
        (Product(f, inv), Integer(1), "nonzero"),
        (Product(inv, f), Integer(1), "nonzero"),
        (Product(g, f, inv), g, "nonzero"),
        (Product(Power(f, Integer(2)), inv), f, "nonzero"),
        (Act(X, inv), Neg(Product(Power(f, Integer(-2)), Act(X, f))), "nonzero"),
        (Power(root, Integer(2)), f, "≥ 0"),
        (Power(Product(Z, f), Rational(1, 2)), Z, None),
    ]
    for lhs, rhs, cond in true:
        res = prove(lhs, rhs, engine=eng, registry=reg)
        assert res.closed, (lhs, rhs, res.status, res.reason)
        if cond is not None:
            assert any(cond in r.name for r in res.requires), (lhs, [r.name for r in res.requires])
    # (f^(-1))^(-1) = f inverts the compound base f^(-1): its chain reaches f and closes only under the recorded
    # conditions — a RESIDUAL naming them (K-SAG F26-MEK item 5d)
    res = prove(Power(inv, Integer(-1)), f, engine=eng, registry=reg)
    assert res.status == "RESIDUAL" and any("nonzero" in r.name for r in res.closes_if), (res.status, res.reason)
    false = [
        (Product(f, inv), Z),
        (Act(X, inv), Product(Power(f, Integer(-2)), Act(X, f))),
        (Power(Power(f, Integer(2)), Rational(1, 2)), f),  # |f|, not f
        (Product(Power(f, Integer(2)), inv), g),
    ]
    for lhs, rhs in false:
        assert not prove(lhs, rhs, engine=eng, registry=reg).closed, (lhs, rhs)
    for lhs in (Product(a, Power(a, Integer(-1))), Product(X, Power(X, Integer(-1)))):
        assert prove(lhs, Integer(1), engine=eng, registry=reg).status == "INVALID", lhs


def test_the_inverse_of_a_metric_antisymmetrization_is_invalid(env):
    from jacopy.core.multi_eval import MultiEval

    reg, X, Y, eng = env["reg"], env["X"], env["Y"], env["eng"]
    g = metric("g")
    P = Power(Sum(MultiEval(g, X, Y), Neg(MultiEval(g, Y, X))), Integer(-1))
    assert prove(P, P, engine=eng, registry=reg).status == "INVALID"
    assert certify(Goal(P, P), ProofChain([]), registry=reg).status == "INVALID"


def test_a_numeral_exponent_is_read_by_its_value_however_it_is_spelled(env):
    """One numeral reading of the exponent (Power.exponent_value): Neg(1) is -1,
    never a symbolic exponent -- 0^(Neg(1)) is the inverse of zero (found by the
    lane's own differential: M-F1-r7/s1_typed_zero.py builds 0^(-1) so)."""
    from jacopy.core.expr import One

    reg, f, a, eng = env["reg"], env["f"], env["a"], env["eng"]
    for p in (Power(Z, Neg(One)), Power(Z, Neg(Rational(1, 2))), Power(a, Neg(One))):
        assert p.exponent_class() in ("negative", "negative_root")
        assert kind_of(p, reg).kind == "mismatch" and not is_defined(p, reg), p
        assert prove(p, p, engine=eng, registry=reg).status == "INVALID", p
    assert Power(f, Neg(Neg(Integer(2)))).natural_expansion() == Product(f, f)
    res = prove(Power(f, Neg(One)), Power(f, Neg(One)), engine=eng, registry=reg)
    assert res.closed and any("nonzero" in r.name for r in res.requires)


# ------------------------------------------------------------------ #
# K3d M-2: the difference of the sides is normalized as one value      #
# ------------------------------------------------------------------ #


def test_a_goal_whose_difference_normalizes_to_zero_closes():
    """``[u,u]_E = ½ g⁻¹Dg(u,u)`` in a metric algebroid: neither side's normal
    form shows it, ``lhs − rhs`` does (a term rule on the sum). The chain runs
    ``lhs − rhs → 0`` through the gate and the kernel; the wrong twin stays open."""
    from jacopy.central.algebroid import algebroid_engine

    reg = PropertyRegistry()
    functions("f", registry=reg)
    E = algebroid("E", Bundle("E"), declare=("metric",))
    u, w = E.sections("u w")
    eng = algebroid_engine(E, registry=reg)
    S2 = E.sharp(E.D(E.metric(u, u)))
    for lhs, rhs in ((E.bracket(u, u), Product(Rational(1, 2), S2)), (Product(Integer(2), E.bracket(u, u)), S2),
                     (Act(E.anchor(u), E.metric(u, w)),
                      Sum(E.metric(E.bracket(u, u), w), E.metric(u, E.bracket(u, w))))):
        res = prove(lhs, rhs, engine=eng, registry=reg)
        assert res.closed, (lhs, rhs, res.status, res.reason)
    res = prove(E.bracket(u, u), Product(Rational(1, 2), S2), engine=eng, registry=reg)
    assert res.chain.steps[-1].after == Z  # closed by the difference's own normal form
    wrong = prove(E.bracket(u, u), S2, engine=eng, registry=reg)
    assert not wrong.closed and wrong.status == "RESIDUAL", wrong.status
    # the gate still comes first: an ill-typed difference never runs
    X, = vector_fields("X")
    assert prove(E.bracket(u, u), X, engine=eng, registry=reg).status == "INVALID"


def test_a_defined_power_of_a_function_is_a_function_coefficient(env):
    """One reading of f^(-1) in the structural zero judgment too (KS-2 copy of the
    old "not a function" reading in extensionality._coefficient): 0·h^(-1) is the
    zero exactly as 0·h is; 0·0^(-1) is not."""
    from jacopy.proof.kernel.extensionality import structurally_zero

    reg, f = env["reg"], env["f"]
    for slot in ("operator", "function"):
        assert structurally_zero(Product(Z, f), reg, slot)
        assert structurally_zero(Product(Z, Power(f, Integer(-1))), reg, slot)
        assert structurally_zero(Product(Z, Power(f, Rational(1, 2))), reg, slot)
        assert not structurally_zero(Product(Z, Power(Z, Integer(-1))), reg, slot)
        assert not structurally_zero(Product(Z, Power(f, Symbol("k"))), reg, slot)


def test_a_typed_zero_is_a_zero_only_where_the_typing_types_it(env, monkeypatch):
    """THE single zero rule in the structural zero judgment (lane Z's report):
    ``_zero_kind`` answers "typed" only for a node THE typing does not find
    ill-typed. Control: a typing that calls the node ill-typed withdraws the
    structural zero; the unchanged typing keeps it."""
    import jacopy.central.objects.kind as kind
    from jacopy.proof.kernel.extensionality import structurally_zero

    reg, X, Y = env["reg"], env["X"], env["Y"]
    from jacopy.algebra.lie_bracket_vf import LieBracketVF

    node = LieBracketVF(Product(Z, X), Y)
    assert structurally_zero(node, reg, "tangent")
    real = kind.kind_of
    monkeypatch.setattr(kind, "kind_of", lambda e, r=None: kind.MISMATCH if e == node else real(e, r))
    assert not structurally_zero(node, reg, "tangent")


def test_a_power_of_a_sum_that_may_cancel_is_no_coefficient(env):
    """(1 - 1)^(-1) and (f - f)^(-1) are inverses of zero: the structural zero
    judgment never reads them as function coefficients (a cancellation is not
    structural); the gate refuses the goal (found by the lane differential,
    M-F1-r8 d1_diff)."""
    from jacopy.proof.kernel.extensionality import structurally_zero

    reg, f, eng = env["reg"], env["f"], env["eng"]
    for base in (Sum(Integer(1), Neg(Integer(1))), Sum(f, Neg(f))):
        node = Product(Z, Power(base, Integer(-1)))
        for slot in ("operator", "function"):
            assert not structurally_zero(node, reg, slot), (base, slot)
        assert prove(Sum(node, f), f, engine=eng, registry=reg).status == "INVALID"
