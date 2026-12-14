"""K-SAG F25-5 lane B: bundle compatibility is UNIFICATION (root class KS-9).

The typing bundle identity (:func:`jacopy.central.objects.operand.same_bundle`)
is a compatibility, not an equivalence: the dimensionless TM is compatible
with ``tangent_bundle(dim=3)`` and with ``tangent_bundle(dim=2)``, which are
not compatible with each other. A multi-operand check unifies the operands'
bundles, carrying the most specific one (so the next node sees it), and a
goal holding two declared dimensions of the one manifold M is INVALID.

Findings closed here (F25G4): G4-2 (T1 S-1, ``w(X3, Y2)``), G4-5 (T1 S-2,
``[X3, Y2]``, ``L_X3``, ``∇_X3``), the chained carriers (``ι_Y2 ι_X3 w``),
the bundle-free paths (``X3(Y2 f)``), K3b M-2 (``a·X3 + X``), T1 M-1 (one
frame predicate in ``modified.py``), T2b K-N7 (``metric.py`` contraction).
Every S has a wrong-fix test: the chained (first-operand) comparison
restored makes it red.
"""

from __future__ import annotations

import itertools

import pytest

from jacopy import prove
from jacopy.algebra.derivation import Act
from jacopy.central.objects import connection, forms, functions, vector_fields
from jacopy.central.objects.bundle import Bundle, TangentBundle
from jacopy.central.objects.interior import interior
from jacopy.central.objects.kind import kind_of
from jacopy.central.objects.operand import finer_bundle, operand_roles, same_bundle, unify_bundles
from jacopy.central.tangent import L, lie_bracket, tangent_engine
from jacopy.core.expr import Integer, Neg, Product, Sum
from jacopy.core.multi_eval import MultiEval
from jacopy.core.pairing import Pairing
from jacopy.core.registry import PropertyRegistry
from jacopy.core.wedge import Wedge
from jacopy.errors import ForeignOperandError

TM, TM2, TM3 = TangentBundle(), TangentBundle(dim=2), TangentBundle(dim=3)


@pytest.fixture
def env():
    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    X3, Z3 = vector_fields("X3 Z3", bundle=TM3)
    (Y2,) = vector_fields("Y2", bundle=TM2)
    X, Z = vector_fields("X Z")
    (w,) = forms("w", degree=2)
    (t,) = forms("t", degree=3)
    (a,) = forms("a", degree=1)
    (a2,) = forms("a2", degree=1, bundle=TM2)
    (a3,) = forms("a3", degree=1, bundle=TM3)
    return dict(reg=reg, f=f, X3=X3, Z3=Z3, Y2=Y2, X=X, Z=Z, w=w, t=t, a=a, a2=a2, a3=a3)


def _zero_goal(e):
    return Sum(e, Neg(e)), Integer(0)


def _first_only(bundles):
    """The retired chained comparison: every bundle against the FIRST one."""
    bs = [b for b in bundles if b is not None]
    if not bs:
        return True, None
    first = bs[0]
    return (all(same_bundle(first, b) for b in bs[1:]), first if all(same_bundle(first, b) for b in bs[1:])
            else None)


@pytest.fixture
def chained(monkeypatch):
    """Wrong fix: restore the chained comparison in the typing (node level) and
    turn the goal-level check off, so only the node judgment is seen."""
    import jacopy.central.objects.kind as kind_mod
    import jacopy.central.objects.operand as operand_mod

    monkeypatch.setattr(kind_mod, "_unify_bundles", _first_only)
    monkeypatch.setattr(operand_mod, "tangent_dimension_clash", lambda exprs: None)


# --------------------------------------------------------------------------- #
# the predicate                                                               #
# --------------------------------------------------------------------------- #


def test_unification_is_order_independent_and_carries_the_most_specific_bundle():
    E = Bundle("E")
    for perm in itertools.permutations([TM, TM3, None, TM]):
        assert unify_bundles(perm) == (True, TM3)
    for perm in itertools.permutations([TM, TM3, TM2]):
        assert unify_bundles(perm) == (False, None)
    for perm in itertools.permutations([TM, E]):
        assert unify_bundles(perm)[0] is False
    assert unify_bundles([]) == (True, None)
    assert finer_bundle(TM, TM3) == TM3 and finer_bundle(TM3, TM) == TM3


def test_the_typing_identity_is_not_transitive():
    # the reason a fixed reference is never enough
    assert same_bundle(TM, TM3) and same_bundle(TM, TM2) and not same_bundle(TM3, TM2)


# --------------------------------------------------------------------------- #
# G4-2 (T1 S-1): w(X3, Y2)                                                    #
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("method", ["expand", "search"])
def test_G4_2_a_dimensionless_form_on_two_dimensions_is_invalid(env, method):
    w, X3, Y2, reg = env["w"], env["X3"], env["Y2"], env["reg"]
    assert kind_of(MultiEval(w, X3, Y2), reg).kind == "mismatch"
    assert prove(MultiEval(w, X3, Y2), Neg(MultiEval(w, Y2, X3)), registry=reg, method=method).status == "INVALID"
    assert prove(*_zero_goal(MultiEval(w, X3, Y2)), registry=reg, method=method).status == "INVALID"


@pytest.mark.parametrize("method", ["expand", "search"])
def test_G4_2_twin_one_dimension_closes(env, method):
    w, X3, Z3, X, Z, reg = env["w"], env["X3"], env["Z3"], env["X"], env["Z"], env["reg"]
    assert prove(MultiEval(w, X3, Z3), Neg(MultiEval(w, Z3, X3)), registry=reg, method=method).status == "CLOSED"
    assert prove(MultiEval(w, X3, Z), Neg(MultiEval(w, Z, X3)), registry=reg, method=method).status == "CLOSED"


def test_G4_2_wrong_fix_first_operand_comparison_types_it(env, chained):
    w, X3, Y2, reg = env["w"], env["X3"], env["Y2"], env["reg"]
    assert kind_of(MultiEval(w, X3, Y2), reg).kind != "mismatch"


# --------------------------------------------------------------------------- #
# G4-5 (T1 S-2): [X3, Y2], L_X3, ∇_X3                                         #
# --------------------------------------------------------------------------- #


def _g45_nodes(env):
    X3, Y2, a2, f = env["X3"], env["Y2"], env["a2"], env["f"]
    nab = connection()
    return {
        "[X3,Y2]": lie_bracket(X3, Y2),
        "L_X3 a2": L(X3, a2),
        "L_X3 Y2": L(X3, Y2),
        "nabla_X3 Y2": Act(nab.op(X3), Y2),
        "nabla_X3 a2": Act(nab.op(X3), a2),
        "nabla_X3 (f Y2)": Act(nab.op(X3), Product(f, Y2)),
    }


def test_G4_5_operators_of_two_dimensions_are_ill_typed(env):
    reg = env["reg"]
    for label, e in _g45_nodes(env).items():
        assert kind_of(e, reg).kind == "mismatch", label
        assert prove(*_zero_goal(e), registry=reg).status == "INVALID", label


def test_G4_5_the_bracket_definition_does_not_fire(env):
    X3, Y2, f, reg = env["X3"], env["Y2"], env["f"], env["reg"]
    lhs = Act(lie_bracket(X3, Y2), f)
    rhs = Sum(Act(X3, Act(Y2, f)), Neg(Act(Y2, Act(X3, f))))
    for method in ("expand", "search"):
        assert prove(lhs, rhs, registry=reg, method=method, engine=tangent_engine(registry=reg)).status == "INVALID"


def test_G4_5_twin_one_dimension_closes(env):
    X3, Z3, Z, a3, f, reg = env["X3"], env["Z3"], env["Z"], env["a3"], env["f"], env["reg"]
    lhs = Act(lie_bracket(X3, Z3), f)
    rhs = Sum(Act(X3, Act(Z3, f)), Neg(Act(Z3, Act(X3, f))))
    assert prove(lhs, rhs, registry=reg, engine=tangent_engine(registry=reg)).status == "CLOSED"
    nab = connection()
    for e in (lie_bracket(X3, Z), L(X3, a3), L(X3, Z3), Act(nab.op(X3), Z3)):
        assert kind_of(e, reg).known
        assert prove(*_zero_goal(e), registry=reg).status == "CLOSED"
    # the value carries the most specific bundle, whichever operand states it
    assert kind_of(lie_bracket(Z, X3), reg).bundle == TM3
    assert kind_of(L(Z, env["a"]), reg).bundle == TM
    assert kind_of(L(X3, env["a"]), reg).bundle == TM3


def test_G4_5_wrong_fix_first_operand_comparison_types_them(env, chained):
    reg = env["reg"]
    typed = [label for label, e in _g45_nodes(env).items() if kind_of(e, reg).kind != "mismatch"]
    assert typed  # the chained comparison lets the clash through


# --------------------------------------------------------------------------- #
# the chained carriers: a value keeping the LESS specific bundle              #
# --------------------------------------------------------------------------- #


def _chain_nodes(env):
    w, t, X3, Y2, Z, a2 = env["w"], env["t"], env["X3"], env["Y2"], env["Z"], env["a2"]
    return {
        "i_Y2 i_X3 w": Act(interior(Y2), Act(interior(X3), w)),
        "(i_X3 w) ^ a2": Wedge(Act(interior(X3), w), a2),
        "<w(X3), Y2>": Pairing(MultiEval(w, X3), Y2),
        "t(X3, Y2)": MultiEval(t, X3, Y2),
        "t(X3)(Y2, Z)": MultiEval(MultiEval(t, X3), Y2, Z),
        "<a X3, Y2>": Pairing(Product(env["a"], X3), Y2),
    }


def test_chained_carriers_are_ill_typed(env):
    reg = env["reg"]
    for label, e in _chain_nodes(env).items():
        assert kind_of(e, reg).kind == "mismatch", label
        assert prove(*_zero_goal(e), registry=reg).status == "INVALID", label


def test_chained_carriers_twin_one_dimension_closes(env):
    w, t, X3, Z3, Z, a3, reg = env["w"], env["t"], env["X3"], env["Z3"], env["Z"], env["a3"], env["reg"]
    for e in (Act(interior(Z3), Act(interior(X3), w)), Wedge(Act(interior(X3), w), a3),
              Pairing(MultiEval(w, X3), Z3), MultiEval(t, X3, Z), MultiEval(MultiEval(t, X3), Z3, Z)):
        assert kind_of(e, reg).known
        assert prove(*_zero_goal(e), registry=reg).status == "CLOSED"
    assert kind_of(Act(interior(X3), w), reg).bundle == TM3
    assert kind_of(MultiEval(t, X3), reg).bundle == TM3


def test_chained_carriers_wrong_fix(env, chained):
    reg = env["reg"]
    typed = [label for label, e in _chain_nodes(env).items() if kind_of(e, reg).kind != "mismatch"]
    assert typed


# --------------------------------------------------------------------------- #
# the goal level: one manifold M (bundle-free values)                         #
# --------------------------------------------------------------------------- #


def test_bundle_free_values_of_two_dimensions_are_invalid_with_a_named_reason(env):
    X3, Y2, f, a, a2, reg = env["X3"], env["Y2"], env["f"], env["a"], env["a2"], env["reg"]
    goals = [
        _zero_goal(Act(X3, Act(Y2, f))),
        (Product(Pairing(a, X3), Pairing(a2, Y2)), Product(Pairing(a2, Y2), Pairing(a, X3))),
    ]
    for lhs, rhs in goals:
        r = prove(lhs, rhs, registry=reg)
        assert r.status == "INVALID"
        assert "contradictory dimension declarations for M" in r.reason


def test_bundle_free_values_twin_one_dimension_closes(env):
    X3, Z3, Z, f, a, reg = env["X3"], env["Z3"], env["Z"], env["f"], env["a"], env["reg"]
    assert prove(*_zero_goal(Act(X3, Act(Z3, f))), registry=reg).status == "CLOSED"
    assert prove(Product(Pairing(a, X3), Pairing(a, Z)), Product(Pairing(a, Z), Pairing(a, X3)),
                 registry=reg).status == "CLOSED"


def test_bundle_free_values_wrong_fix_goal_check_off(env, chained):
    X3, Y2, f, reg = env["X3"], env["Y2"], env["f"], env["reg"]
    assert prove(*_zero_goal(Act(X3, Act(Y2, f))), registry=reg).status == "CLOSED"


def test_the_dimensions_on_two_sides_clash_too(env):
    X3, Y2, reg = env["X3"], env["Y2"], env["reg"]
    r = prove(Sum(X3, Neg(X3)), Sum(Y2, Neg(Y2)), registry=reg)
    assert r.status == "INVALID" and "contradictory dimension declarations" in r.reason


# --------------------------------------------------------------------------- #
# K3b M-2: a·X3 + X                                                           #
# --------------------------------------------------------------------------- #


def test_K3b_M2_valued_form_sum_unifies_the_fibre(env):
    a, X3, X, Z3, reg = env["a"], env["X3"], env["X"], env["Z3"], env["reg"]
    for lhs, rhs in ((Sum(Product(a, X3), X), Sum(X, Product(a, X3))),
                     (Sum(Product(a, X), Product(a, Z3)), Sum(Product(a, Z3), Product(a, X)))):
        assert kind_of(lhs, reg).known
        assert prove(lhs, rhs, registry=reg).status == "CLOSED"


def test_K3b_M2_wrong_twin_two_fibres_does_not_close(env):
    a, X3, Y2, reg = env["a"], env["X3"], env["Y2"], env["reg"]
    assert prove(Sum(Product(a, X3), Y2), Sum(Y2, Product(a, X3)), registry=reg).status == "INVALID"
    (u,) = vector_fields("u", bundle=Bundle("E"))
    assert kind_of(Sum(Product(a, X3), u), reg).kind == "mismatch"


# --------------------------------------------------------------------------- #
# the operand roles of a prover                                               #
# --------------------------------------------------------------------------- #


@operand_roles(vectors=("X", "Y"))
def _two_vector_prover(X, Y, registry=None):
    return (X, Y)


def test_operand_roles_unify_the_tangent_operands(env):
    with pytest.raises(ForeignOperandError):
        _two_vector_prover(env["X3"], env["Y2"])
    assert _two_vector_prover(env["X3"], env["X"]) == (env["X3"], env["X"])
    assert _two_vector_prover(env["X3"], env["Z3"])


def test_operand_roles_wrong_fix(env, monkeypatch):
    import jacopy.central.objects.operand as operand_mod

    monkeypatch.setattr(operand_mod, "unify_bundles", _first_only)
    _two_vector_prover(env["X"], env["X3"])
    _two_vector_prover(env["X"], env["Y2"])  # each fits TM alone: no clash seen


# --------------------------------------------------------------------------- #
# T1 M-1 / T2b K-N7: the packages ask the one predicate                       #
# --------------------------------------------------------------------------- #


def test_T1_M1_the_frame_precondition_is_one_predicate():
    from jacopy.central.algebroid import algebroid
    from jacopy.central.objects import frame
    from jacopy.packages.metric_affine import modified as M
    from jacopy.packages.metric_affine.admissible import modified_bracket

    TMa = algebroid("TM", TangentBundle(), declare=("metric",))
    u, v = TMa.sections("u v")
    for fb in (TangentBundle(), TangentBundle(dim=3)):
        fr = frame(bundle=fb)
        modified_bracket(TMa, connection(), fr, u, v)
        M.modified_torsion(TMa, connection(), fr, u, v)
    fr = frame(bundle=Bundle("F"))
    for call in (lambda: modified_bracket(TMa, connection(), fr, u, v),
                 lambda: M.modified_torsion(TMa, connection(), fr, u, v)):
        with pytest.raises(ValueError):
            call()


def test_K_N7_inverse_metric_contraction_unifies_metric_and_frame():
    from jacopy.central.objects.frame import Frame, FrameIndex
    from jacopy.core.indexed_sum import IndexedSum
    from jacopy.packages.metric_affine.metric import (
        MetricInverseContractionDefinition,
        inverse_metric_component,
        inverse_metric_component_named,
        metric,
    )

    rule = MetricInverseContractionDefinition()

    def fires(gb, fb):
        g = metric("g") if gb is None else metric("g", bundle=gb)
        e = Frame("e", bundle=fb)
        # the node built by name (its constructor checks the bundles itself since fix round 7): the rule unifies too
        comp = inverse_metric_component_named("g", "e", "a", "s", bundle=g.bundle, frame_bundle=fb)
        body = Product(comp, g(e.field("s"), e.field("c")))
        return rule.matches(IndexedSum(FrameIndex("s"), e, body))

    assert fires(None, TM3)  # a dimensionless metric on a TM(dim=3) frame: one TM
    assert fires(TM3, TM3)
    with pytest.raises(ValueError):  # two declared dimensions: no such component (the node refuses it)
        fires(TM2, TM3)
    assert inverse_metric_component(metric("g"), Frame("e", bundle=TM3), "a", "s").frame_identity == ("e", TM3, 1)
    with pytest.raises(ValueError):
        inverse_metric_component(metric("g", bundle=TM2), Frame("e", bundle=TM3), "a", "s")


# --------------------------------------------------------------------------- #
# R-17 (KS-9 sweep): every multi-operand node over {TM, TM3, TM2}             #
# --------------------------------------------------------------------------- #


def _sweep_builders():
    nab = connection()
    return {
        "w(V1, V2)": lambda V1, V2, A, w: MultiEval(w, V1, V2),
        "<A, V1>": lambda V1, V2, A, w: Pairing(A, V1),
        "[V1, V2]": lambda V1, V2, A, w: lie_bracket(V1, V2),
        "L_V1 V2": lambda V1, V2, A, w: L(V1, V2),
        "L_V1 A": lambda V1, V2, A, w: L(V1, A),
        "nabla_V1 V2": lambda V1, V2, A, w: Act(nab.op(V1), V2),
        "i_V1 A": lambda V1, V2, A, w: Act(interior(V1), A),
        "i_V2 i_V1 w": lambda V1, V2, A, w: Act(interior(V2), Act(interior(V1), w)),
        "A ^ w": lambda V1, V2, A, w: Wedge(A, w),
        "V1 + V2": lambda V1, V2, A, w: Sum(V1, V2),
        "A V1 + V2": lambda V1, V2, A, w: Sum(Product(A, V1), V2),
        "<w(V1), V2>": lambda V1, V2, A, w: Pairing(MultiEval(w, V1), V2),
    }


def test_R17_sweep_mixed_dimensions_never_type_and_values_carry_the_finest_bundle():
    reg = PropertyRegistry()
    flavours = {"TM": TM, "TM3": TM3, "TM2": TM2}
    bad = []
    for (n1, b1), (n2, b2), (n3, b3), (n4, b4) in itertools.product(flavours.items(), repeat=4):
        (V1,) = vector_fields("V1", bundle=b1)
        (V2,) = vector_fields("V2", bundle=b2)
        (A,) = forms("A", degree=1, bundle=b3)
        (w,) = forms("w", degree=2, bundle=b4)
        for label, build in _sweep_builders().items():
            e = build(V1, V2, A, w)
            used = {"V1": b1, "V2": b2, "A": b3, "w": b4}
            stated = [b for name, b in used.items() if name in label]
            ok, finest = unify_bundles(stated)
            k = kind_of(e, reg)
            if not ok and k.kind != "mismatch":
                bad.append((label, n1, n2, n3, n4, "typed"))
            if ok and k.known and k.bundle is not None and k.bundle != finest:
                bad.append((label, n1, n2, n3, n4, f"carries {k.bundle!r}, finest {finest!r}"))
    assert bad == []


def test_algebroid_bracket_of_two_dimensions_is_ill_typed(env):
    from jacopy.central.algebroid import algebroid

    X3, Z3, Y2, reg = env["X3"], env["Z3"], env["Y2"], env["reg"]
    for B in (TangentBundle(), TangentBundle(dim=3)):
        A = algebroid("A", B, declare=("metric", "antisymmetric"))
        e = A.bracket(X3, Y2)
        assert kind_of(e, reg).kind == "mismatch"
        assert prove(*_zero_goal(e), registry=reg).status == "INVALID"
        twin = A.bracket(X3, Z3)
        assert kind_of(twin, reg).bundle == TM3
        assert prove(*_zero_goal(twin), registry=reg).status == "CLOSED"


# --------------------------------------------------------------------------- #
# a section of unknown bundle is never glued onto a known bundle (_merge)     #
# --------------------------------------------------------------------------- #


def _courant(reg):
    from jacopy.packages.generalized.courant_axioms import CourantD, courant_context

    (f, g) = functions("f g", registry=reg)
    C = courant_context("C")
    x, y = C.sections("x y")
    return CourantD, C, f, g, x, y


def test_a_bare_name_section_beside_a_known_bundle_does_not_close(env):
    reg, X = env["reg"], env["X"]
    CourantD, C, f, g, x, y = _courant(reg)
    Df = CourantD("C", f)
    assert kind_of(Sum(Df, X), reg).kind == "unknown"
    r = prove(Sum(Df, X), Sum(X, Df), registry=reg)
    assert r.status == "RESIDUAL" and "not shown to be of one type" in r.reason


def test_a_bare_name_section_twins_close(env):
    reg = env["reg"]
    CourantD, C, f, g, x, y = _courant(reg)
    # two sections of one known bundle; two of no stated bundle (nothing glued)
    assert prove(Sum(x, y), Sum(y, x), registry=reg).status == "CLOSED"
    assert prove(Sum(CourantD("C", f), CourantD("C", g)), Sum(CourantD("C", g), CourantD("C", f)),
                 registry=reg).status == "CLOSED"


def test_a_bare_name_section_wrong_fix(env, monkeypatch):
    import jacopy.central.objects.kind as kind_mod

    reg, X = env["reg"], env["X"]
    CourantD, C, f, g, x, y = _courant(reg)
    Df = CourantD("C", f)
    monkeypatch.setattr(kind_mod, "unshown_sum_type", lambda sides, registry=None: None)
    assert prove(Sum(Df, X), Sum(X, Df), registry=reg).status == "CLOSED"


def test_a_carrier_bound_section_closes_beside_its_bundle(env):
    reg, X = env["reg"], env["X"]
    CourantD, C, f, g, x, y = _courant(reg)
    Df = CourantD(C, f)
    assert prove(Sum(Df, x), Sum(x, Df), registry=reg).status == "CLOSED"
    assert prove(Sum(Df, X), Sum(X, Df), registry=reg).status == "INVALID"  # a C-section beside a TM vector
