"""THE typing judgment and the prove gate (K-SAG F25, roots 1 and 4).

``kind_of`` types a composite library node from its OPERANDS (kind,
degree, arity, bundle); a known wrong operand is a ``mismatch`` carried up
to the goal, an operand with no type of its own leaves the node untyped.
The prove gate (``jacopy.proof.result.goal_gate``, shared by ``prove`` and
every strategy) answers INVALID for a known type error and RESIDUAL (not
run) for a goal that cannot be typed. The typed zero judgment reads the
same typing, so a composite node trusted by its class alone no longer
hides an undefined or untyped operand.

Each family: the wrong (ill-typed / untyped) cases never close, the typed
twin closes, and a wrong-fix control reverts the typing.
"""

from __future__ import annotations

import pytest

from jacopy.algebra.derivation import Act
from jacopy.algebra.lie_bracket_vf import LieBracketVF
from jacopy.algorithms.simplify import simplify
from jacopy.central.algebroid import algebroid
from jacopy.central.algebroid.algebroid_expansion import algebroid_engine
from jacopy.central.algebroid.context import LocalityOperator
from jacopy.central.algebroid.rules import BracketBilinearityDefinition, MetricBilinearityDefinition
from jacopy.central.calculus.bracket_calculus import SlotZeroDefinition
from jacopy.central.objects import Bundle, forms, functions, p_vectors, tensors, vector_fields
from jacopy.central.objects.interior import Interior
from jacopy.central.objects.kind import kind_of
from jacopy.central.objects.partial_eval import partial_eval
from jacopy.central.tangent.engine import tangent_engine
from jacopy.central.tangent.exterior import CARTAN_TM, d
from jacopy.core.expr import Integer, Neg, Power, Product, Sum, Symbol
from jacopy.core.multi_eval import MultiEval
from jacopy.core.pairing import Pairing
from jacopy.core.properties import Scalar
from jacopy.core.registry import PropertyRegistry
from jacopy.errors import ProofFailure
from jacopy.packages.poisson.core import SharpVF
from jacopy.proof.expansion import ExpansionEngine
from jacopy.proof.result import goal_gate, prove
from jacopy.proof.strategies import ExpandAndSimplify

Z = Integer(0)
U = Power(Z, Integer(-1))
T = Symbol("T")


@pytest.fixture(scope="module")
def env():
    reg = PropertyRegistry()
    g, h, k = functions("g h k", registry=reg)
    X, Y = vector_fields("X Y")
    a, b = forms("a b", degree=1)
    (w,) = forms("w", degree=2)
    (th,) = forms("th", degree=3)
    (P,) = p_vectors("P", degree=2)
    (P3,) = p_vectors("P3", degree=3)
    E = algebroid("E", Bundle("E"))
    u, u2 = E.sections("u u2")
    (aE,) = forms("aE", degree=1, bundle=E.bundle)
    (wE,) = forms("wE", degree=2, bundle=E.bundle)
    (PE,) = p_vectors("PE", degree=2, bundle=E.bundle)
    c = Symbol("c")
    reg.declare(c, Scalar())
    return dict(reg=reg, g=g, h=h, k=k, X=X, Y=Y, a=a, b=b, w=w, th=th, P=P, P3=P3, E=E, u=u, u2=u2,
                aE=aE, wE=wE, PE=PE, c=c)


def _st(env, lhs, rhs, engine=None):
    eng = engine if engine is not None else tangent_engine(registry=env["reg"])
    return prove(lhs, rhs, engine=eng, registry=env["reg"]).status


def _eas(env, lhs, rhs, engine=None):
    eng = engine if engine is not None else tangent_engine(registry=env["reg"])
    try:
        ExpandAndSimplify().prove(lhs, rhs, engine=eng, registry=env["reg"])
        return "CLOSED"
    except ProofFailure:
        return "NOT"


# ------------------------------------------------------------------ #
# root 1: the goal gate                                              #
# ------------------------------------------------------------------ #


def test_known_type_errors_are_invalid(env):
    e = env
    E = e["E"]
    cases = [
        (MultiEval(e["w"], Z, e["g"]), Z),               # T2a S6: a function in a vector slot
        (MultiEval(e["w"], Z, e["b"]), Z),               # a 1-form in a vector slot
        (MultiEval(e["w"], Z, e["X"], e["Y"]), Z),       # arity 3 for a 2-form
        (MultiEval(e["th"], Z, e["P"]), Z),              # a bivector in a vector slot
        (Pairing(Z, e["w"]), Z),                         # K3 K-1: a 2-form in the 1-form slot
        (MultiEval(e["g"], Z), Z),                       # a function evaluated
        (MultiEval(e["w"], e["X"], Product(Z, e["b"])), Z),  # T2a S6 ω(X, 0·β)
        (Act(Interior(e["g"]), e["a"]), Pairing(e["a"], e["g"])),  # T2a-V ι_f α
        (Pairing(d(e["g"]), e["h"]), Product(e["h"], e["g"])),     # T2a-V ⟨dg, f⟩
        (E.bracket(e["X"], Z), Z),                       # a TM vector in an E-section slot
        (Sum(Product(Z, MultiEval(e["w"], e["X"], e["u"])), e["k"]), e["k"]),   # K2 S-7
        (Sum(Product(Z, MultiEval(e["wE"], e["X"], e["Y"])), e["k"]), e["k"]),
        (Sum(Product(Z, MultiEval(e["P"], e["a"], e["aE"])), e["k"]), e["k"]),
        (LieBracketVF(Product(Z, e["h"]), e["X"]), Z),   # a function in a vector-field slot
        (E.metric(Product(Z, e["h"]), e["u"]), Z),       # K3 K-3: 0·h in a section slot
        (E.bracket(Product(Z, e["h"]), e["u2"]), Z),
    ]
    # T2a-V: the rule families' slots (a TM field in an E-Jacobiator, an E-coboundary on a TM vector, the TM
    # Lie derivative of an E-section, a 1-form in a section slot)
    from jacopy.central.algebroid.operators import jacobiator
    from jacopy.central.tangent.lie_bracket import lie_bracket

    cases += [
        (jacobiator(E, e["X"], e["Y"], e["X"]), Z),
        (Pairing(E.D(e["g"]), e["X"]), Act(E.anchor(e["X"]), e["g"])),
        (Act(CARTAN_TM.lie(e["X"]), e["u"]), lie_bracket(e["X"], e["u"])),
        (E.bracket(e["a"], e["a"]), Z),
    ]
    for lhs, rhs in cases:
        assert _st(env, lhs, rhs) == "INVALID", lhs
        assert _eas(env, lhs, rhs) == "NOT", lhs
        assert goal_gate(lhs, rhs, env["reg"])[0] == "INVALID", lhs


def test_untyped_goals_do_not_close(env):
    e = env
    E = e["E"]
    cases = [
        (Product(Z, E.bracket(U, e["u2"])), Z),          # K3 S-1
        (Product(Z, E.metric(U, e["u2"])), Z),
        (Product(Z, LocalityOperator("E", e["a"], U, e["u2"])), Z),
        (Product(Z, E.anchor(U)), Z),
        (Product(Z, LieBracketVF(U, e["X"])), Z),
        (Act(Product(Z, E.anchor(U)), e["g"]), Z),
        (E.bracket(Product(Z, U), e["u2"]), Z),           # K3 S-2
        (E.bracket(Product(Z, T), e["u2"]), Z),
        (Act(E.anchor(Product(Z, U)), e["g"]), Z),
        (Sum(LieBracketVF(Product(U, e["X"]), e["Y"]), Neg(LieBracketVF(Product(U, e["X"]), e["Y"]))), Z),
        (Act(Product(Z, e["X"]), U), Z),                 # K2 S-1
        (Act(Product(e["X"], Z), Act(T, e["g"])), Z),
        (Pairing(T, e["X"]), Pairing(T, e["X"])),        # untyped even when both sides agree
    ]
    for lhs, rhs in cases:
        assert _st(env, lhs, rhs) != "CLOSED", lhs
        assert _eas(env, lhs, rhs) == "NOT", lhs


def test_the_typed_twins_close(env):
    e = env
    E = e["E"]
    alg = algebroid_engine(E, registry=e["reg"])
    br = E.bracket(e["u"], e["u2"])
    assert _st(env, E.bracket(br, Z), Z, ExpansionEngine([BracketBilinearityDefinition()])) == "CLOSED"  # K3 M-1
    assert _st(env, E.metric(br, Z), Z, ExpansionEngine([MetricBilinearityDefinition(e["reg"])])) == "CLOSED"
    assert _st(env, E.bracket(Product(Z, e["u"]), e["u2"]), Z, alg) == "CLOSED"
    assert _st(env, MultiEval(e["w"], Z, e["X"]), Z) == "CLOSED"
    assert _st(env, Pairing(Z, e["X"]), Z) == "CLOSED"
    assert kind_of(Pairing(e["X"], e["a"]), e["reg"]).kind == "function"  # either slot order (core.pairing)
    assert _st(env, Act(Product(Z, e["X"]), e["g"]), Z) == "CLOSED"
    assert _st(env, Sum(Product(Z, MultiEval(e["w"], e["X"], e["Y"])), e["k"]), e["k"]) == "CLOSED"
    assert _st(env, Sum(Product(Z, MultiEval(e["wE"], e["u"], e["u2"])), e["k"]), e["k"]) == "CLOSED"
    assert _st(env, Sum(Product(Z, Act(E.anchor(e["u"]), e["g"])), e["k"]), e["k"]) == "CLOSED"


def test_the_gate_reports_the_place(env):
    e = env
    r = prove(MultiEval(e["w"], Z, e["g"]), Z, engine=tangent_engine(registry=e["reg"]), registry=e["reg"])
    assert r.status == "INVALID" and "ill-typed" in r.reason
    r = prove(Product(Z, e["E"].anchor(T)), Z, engine=tangent_engine(registry=e["reg"]), registry=e["reg"])
    assert r.status == "RESIDUAL" and "cannot be typed" in r.reason and r.residual is not None


# ------------------------------------------------------------------ #
# root 4: one vector-field judgment, one evaluation typing           #
# ------------------------------------------------------------------ #


def test_vector_field_slot_reads_the_one_judgment(env):
    """K2 S-6: the vector_field slot and kind_of read is_tangent_vector_field
    (the grant condition 'bivector-sharp'), never the class alone."""
    e = env
    good = SharpVF(e["P"], e["a"])
    assert kind_of(good, e["reg"]).kind == "vector"
    assert _st(env, Sum(Product(Z, Act(good, e["g"])), e["k"]), e["k"]) == "CLOSED"
    for V in (SharpVF(e["P3"], e["a"]), SharpVF(e["PE"], e["a"]), SharpVF(e["P"], e["w"]),
              SharpVF(e["P"], U), SharpVF(e["P"], e["g"])):
        assert kind_of(V, e["reg"]).kind in ("mismatch", "unknown"), V
        assert _st(env, Sum(Product(Z, Act(V, e["g"])), e["k"]), e["k"]) != "CLOSED", V
        assert _st(env, Sum(V, Neg(V)), Z) != "CLOSED", V


def test_wrong_fix_kind_of_by_class_reopens_the_composite_zero(env, monkeypatch):
    """Reverting the composite typing (a node typed by its class alone) makes
    0·[0^(−1), u2]_E a typed zero again."""
    from jacopy.central.objects import kind as KD
    from jacopy.proof.kernel.extensionality import structurally_zero

    e = env
    node = Product(Z, e["E"].bracket(U, e["u2"]))
    assert not structurally_zero(node, e["reg"], "section")
    monkeypatch.setattr(KD, "_algebroid_kind", lambda expr, registry: (
        KD.Kind("vector", bundle=e["E"].bundle) if type(expr).__name__ == "AlgebroidBracket" else None))
    # THE typing also reads 0^(−1) itself as no object (K-SAG F25-4 T5, inverse definedness), an independent
    # layer: lifted too, so the control isolates the composite typing
    import jacopy.proof.kernel.extensionality as ext

    monkeypatch.setattr(ext, "zero_reason", lambda *a, **k: None)
    # and THE power definedness judgment (K-SAG F25-6 pilot P1) reads the numeral 0 of 0^(-1) itself: lifted too
    import jacopy.proof.judgment as J
    import jacopy.proof.kernel.power_domain as PD

    monkeypatch.setattr(PD, "power_domain", lambda p, registry, *, mode: J.Verdict(J.Status.DEFINED, "lifted"))
    assert structurally_zero(node, e["reg"], "section")


def test_wrong_fix_without_the_gate_an_untyped_goal_closes(env, monkeypatch):
    import jacopy.proof.result as R

    lhs = Pairing(T, env["X"])
    assert _st(env, lhs, lhs) != "CLOSED"
    monkeypatch.setattr(R, "goal_gate", lambda *a, **k: None)
    assert _st(env, lhs, lhs) == "CLOSED"


def test_wrong_fix_without_mismatch_propagation_a_buried_error_runs(env, monkeypatch):
    from jacopy.central.objects import kind as KD

    e = env
    lhs = Sum(Product(Z, MultiEval(e["w"], e["X"], e["u"])), e["k"])
    assert _st(env, lhs, e["k"]) == "INVALID"
    monkeypatch.setattr(KD, "_kind_of_multi_eval", lambda expr, registry: KD.FUNCTION)
    monkeypatch.setattr(KD, "_edge_mismatch", lambda expr, registry: False)
    assert _st(env, lhs, e["k"]) == "CLOSED"


# ------------------------------------------------------------------ #
# rule sites                                                         #
# ------------------------------------------------------------------ #


def test_scalar_contract_types_the_operator(env):
    """T2a S1: D(c) = 0 only for a typed derivation D."""
    e = env
    for D in (CARTAN_TM.lie(U), Interior(U), CARTAN_TM.lie(T)):
        for arg in (Z, Integer(1), e["c"]):
            assert _st(env, Act(D, arg), Z) != "CLOSED", (D, arg)
    assert _st(env, Act(CARTAN_TM.lie(e["X"]), Integer(1)), Z) == "CLOSED"
    assert _st(env, Act(CARTAN_TM.lie(e["X"]), e["c"]), Z) == "CLOSED"


def test_partial_evaluation_zero_is_typed(env):
    """T2a S7: T(0·ω, ·) is not 0 (a 1-form in a vector slot)."""
    e = env
    (T2,) = tensors("T2", upper=0, lower=2)
    assert _st(env, partial_eval(T2, Product(Z, e["w"]), None), Z) != "CLOSED"
    assert _st(env, partial_eval(T2, Product(Z, e["X"]), None), Z) == "CLOSED"


def test_slot_zero_needs_a_typed_node(env):
    """T2a S6 / K3 K-1 at the rule level: SlotZero fires only on a typed node."""
    e = env
    rule = SlotZeroDefinition()
    from jacopy.proof.registry_facts import registry_context

    with registry_context(e["reg"]):
        assert not rule.matches(MultiEval(e["w"], Z, e["g"]))
        assert not rule.matches(MultiEval(e["w"], Z, e["X"], e["Y"]))
        assert not rule.matches(Pairing(Z, e["w"]))
        assert rule.matches(MultiEval(e["w"], Z, e["X"]))
        assert rule.matches(Pairing(Z, e["X"]))


def test_absorption_keeps_an_ill_typed_node(env):
    """T2a S6: 0·β in a vector slot is not absorbed into the vector zero."""
    e = env
    node = MultiEval(e["w"], e["X"], Product(Z, e["b"]))
    assert simplify(node, e["reg"]) != Z
