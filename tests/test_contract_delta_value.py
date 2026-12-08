"""A Kronecker delta whose labels fix its value is that value (K-SAG F26-T fix round 10d; finding 5d-B1).

``δ^p_q = [p = q]``. A POSITION is an integer constant (its stored text is the canonical decimal), so

* one label written twice gives ``1`` (``δ^a_a``, ``δ^1_1``; the constructor already does this, the rule also
  reads an atom built past it: ``KroneckerDelta(1, 1)``);
* two DIFFERENT positions give ``0`` (``δ^1_2``), whatever frame they are read in: the atom carries no frame and
  the statement needs none, so the step records no requirement.

A NAME beside another label decides nothing: two names, or a name and a position, may denote one index. A pairing
of the fields of two frames is no delta at all (frame duality holds between a frame and its own coframe).

One exception, decided at the site (fix round 10d, second part): a name a sum binds over an EXPLICIT range that
does not hold the position. Under ``Σ_{c∈(2,3)}`` every value of ``c`` differs from ``1``, so ``δ^1_c = 0`` there;
the firing gate records the step for the values of that range ("c is in the range (2,3)"), so the step is used
nowhere a sum gives ``c`` other values. A range that holds the position, the unrestricted range, a range that
lists a name, and a free name decide nothing. (The delta object round widened the reading to a frame the position
is outside of, and to two names bound over disjoint ranges of positions: ``test_contract_delta_object``.)

Before this round the library could not prove ``δ^1_2 = 0``; the typing gate then read ``δ^1_2`` as a bare symbol
that may be nonzero, and ``0·(δ^1_2)⁻¹ = 0`` closed under the hypothesis "δ^1_2 is nonzero".
"""

from __future__ import annotations

import pytest

import jacopy
import jacopy.packages.metric_affine as MA
from jacopy import interior
from jacopy.algebra.derivation import Act
from jacopy.central.algebroid import algebroid
from jacopy.central.algebroid.algebroid_expansion import algebroid_engine
import jacopy.central.calculus.indexed_rules as _rules
from jacopy.central.objects import Bundle
from jacopy.central.objects.bundle import TangentBundle
from jacopy.central.objects.frame import Frame, FrameIndex, KroneckerDelta, frame, kronecker_delta
from jacopy.central.tangent.tangent_expansion import tangent_engine
from jacopy.core.expr import Integer, Power, Product, Sum
from jacopy.core.indexed_sum import IndexedSum
from jacopy.core.pairing import Pairing
from jacopy.core.registry import PropertyRegistry
from jacopy.proof.chain import ProofChain
from jacopy.packages.metric_affine.component_workflow import ComponentInput
from jacopy.proof import certify
from jacopy.proof.expansion import default_engine
from jacopy.proof.result import Goal, prove
from jacopy.proof.strategies import ExpandAndSimplify
from jacopy.proof.verifier import show_equal

PATHS = ("prove", "search", "eas", "certify", "show_equal")
_REG = PropertyRegistry()
_ALG = algebroid("E", Bundle("E"))  # an algebroid that is not TM: its own engine
ENGINES = {
    "tangent": lambda: tangent_engine(registry=_REG),
    "metric_affine": lambda: MA.metric_affine_engine(registry=_REG),
    "default": lambda: default_engine(registry=_REG),
    "algebroid": lambda: algebroid_engine(_ALG, registry=_REG),
}
_ZERO, _ONE = Integer(0), Integer(1)
_TM3 = TangentBundle(dim=3)
#: three frame names (one frame, its own coframe)
_FRAMES = tuple(frame(name, bundle=_TM3) for name in ("e", "h", "w"))
#: three sets of names
_NAMES = (("a", "b"), ("i", "j"), ("mu", "nu"))
#: the name a step of the rule carries (written out: the test reads the chain, not the class)
_RULE = ("Kronecker delta of fixed labels: δ^p_q = [p = q] (one label twice, two positions, a position "
         "outside the range of a bound name, or two bound names over disjoint ranges of positions)")


def _rule_class():
    return getattr(_rules, "KroneckerDeltaValueDefinition", None)


def _closed(lhs, rhs, engines=tuple(ENGINES)):
    """``engine:path`` for every engine and path that close ``lhs = rhs``."""
    out = []
    for en in engines:
        for p in PATHS:
            eng = ENGINES[en]()
            try:
                if p == "prove":
                    res = prove(lhs, rhs, engine=eng, registry=_REG)
                elif p == "search":
                    res = prove(lhs, rhs, engine=eng, registry=_REG, method="search", prefer="shortest")
                elif p == "eas":
                    res = prove(lhs, rhs, engine=eng, registry=_REG, method=ExpandAndSimplify())
                elif p == "certify":
                    chain = ExpandAndSimplify().prove(lhs, rhs, registry=_REG, engine=eng)
                    res = certify(Goal(lhs, rhs), chain, registry=_REG, engine=eng)
                else:
                    res = show_equal(lhs, rhs, engine=eng, registry=_REG)
            except jacopy.errors.JacoPyError:
                continue
            if getattr(res, "status", "CLOSED") == "CLOSED":
                out.append(f"{en}:{p}")
    return out


def _every(engines=tuple(ENGINES)):
    return [f"{en}:{p}" for en in engines for p in PATHS]


def _pairing(fr_up, up, fr_low, low):
    return Pairing(fr_up.dual().field(up), fr_low.field(low))


TRUE = {
    "δ^1_2 = 0": (kronecker_delta(1, 2), _ZERO),
    "δ^2_1 = 0": (kronecker_delta(2, 1), _ZERO),
    "δ^3_5 = 0": (kronecker_delta(3, 5), _ZERO),
    "δ^0_1 = 0": (kronecker_delta(0, 1), _ZERO),
    "δ^-4_0 = 0": (kronecker_delta(-4, 0), _ZERO),
    "δ^1_1 = 1": (kronecker_delta(1, 1), _ONE),
    "δ^1_1 = 1, the atom built past the constructor": (KroneckerDelta(1, 1), _ONE),
    "δ^a_a = 1, the atom built past the constructor": (KroneckerDelta("a", "a"), _ONE),
    "δ^1_2 + δ^3_3 = 1": (Sum(kronecker_delta(1, 2), KroneckerDelta(3, 3)), _ONE),
}
for _fr in _FRAMES:
    TRUE[f"⟨{_fr.name}^1, {_fr.name}_2⟩ = 0"] = (_fr.pairing(1, 2), _ZERO)
    TRUE[f"⟨{_fr.name}^3, {_fr.name}_1⟩ = 0"] = (_fr.pairing(3, 1), _ZERO)
    _z = frame(_fr.name, bundle=_TM3, index_base=0)
    TRUE[f"⟨{_fr.name}^0, {_fr.name}_1⟩ = 0 (index base 0)"] = (_z.pairing(0, 1), _ZERO)

FALSE = {
    "δ^1_2 = 1": (kronecker_delta(1, 2), _ONE),
    "δ^2_1 = 1": (kronecker_delta(2, 1), _ONE),
    "δ^0_1 = 1": (kronecker_delta(0, 1), _ONE),
    "δ^1_1 = 0": (kronecker_delta(1, 1), _ZERO),
    "δ^1_1 = 0, the atom built past the constructor": (KroneckerDelta(1, 1), _ZERO),
    "δ^1_2 = 2": (kronecker_delta(1, 2), Integer(2)),
    "0·(δ^1_2)⁻¹ = 0": (Product(_ZERO, Power(kronecker_delta(1, 2), Integer(-1))), _ZERO),
    "δ^1_2·(δ^1_2)⁻¹ = 1": (Product(kronecker_delta(1, 2), Power(kronecker_delta(1, 2), Integer(-1))), _ONE),
}
for _a, _b in _NAMES:
    FALSE[f"δ^{_a}_{_b} = 0 (two names)"] = (kronecker_delta(_a, _b), _ZERO)
    FALSE[f"δ^{_a}_{_b} = 1 (two names)"] = (kronecker_delta(_a, _b), _ONE)
    FALSE[f"δ^{_a}_1 = 0 (a name and a position)"] = (kronecker_delta(_a, 1), _ZERO)
    FALSE[f"δ^2_{_b} = 0 (a position and a name)"] = (kronecker_delta(2, _b), _ZERO)
for _x, _y in ((0, 1), (1, 2), (2, 0)):
    _u, _v = _FRAMES[_x], _FRAMES[_y]
    FALSE[f"⟨{_u.name}^1, {_v.name}_2⟩ = 0 (two frames)"] = (_pairing(_u, 1, _v, 2), _ZERO)
    FALSE[f"⟨{_u.name}^1, {_v.name}_1⟩ = 1 (two frames)"] = (_pairing(_u, 1, _v, 1), _ONE)
for _fr in _FRAMES:
    FALSE[f"⟨{_fr.name}^1, {_fr.name}_2⟩ = 1"] = (_fr.pairing(1, 2), _ONE)
    _z = frame(_fr.name, bundle=_TM3, index_base=0)
    FALSE[f"⟨{_fr.name}^1, {_fr.name}_2⟩ = 0, coframe of base 1, field of base 0"] = (_pairing(_fr, 1, _z, 2), _ZERO)
    FALSE[f"⟨{_fr.name}^1, {_fr.name}_1⟩ = 1, coframe of base 1, field of base 0"] = (_pairing(_fr, 1, _z, 1), _ONE)


@pytest.mark.parametrize("name", list(TRUE))
def test_a_delta_of_fixed_labels_is_its_value(name):
    lhs, rhs = TRUE[name]
    # a pairing needs frame duality (the tangent layer); a delta, every engine
    engines = ("tangent", "metric_affine") if isinstance(lhs, Pairing) else tuple(ENGINES)
    assert _closed(lhs, rhs, engines) == _every(engines)


@pytest.mark.parametrize("name", list(FALSE))
def test_a_false_twin_does_not_close(name):
    lhs, rhs = FALSE[name]
    assert _closed(lhs, rhs) == []


def test_the_value_is_a_step_of_its_own_with_no_requirement():
    for en in ENGINES:
        res = prove(kronecker_delta(1, 2), _ZERO, engine=ENGINES[en](), registry=_REG)
        assert res.status == "CLOSED"
        assert [s.rule for s in res.chain.steps] == [_RULE], en
        assert res.requires == (), en


def test_a_pairing_shows_both_steps():
    res = prove(_FRAMES[0].pairing(1, 2), _ZERO, engine=tangent_engine(registry=_REG), registry=_REG)
    assert res.status == "CLOSED"
    rules = [s.rule for s in res.chain.steps]
    assert rules[-1] == _RULE and any(r.startswith("frame duality") for r in rules)


def test_an_interior_of_a_coframe_field_on_another_field_is_zero():
    fr = _FRAMES[1]
    lhs = Act(interior(fr.field(2)), fr.dual().field(1))
    assert _closed(lhs, _ZERO, ("tangent", "metric_affine")) == _every(("tangent", "metric_affine"))
    assert _closed(lhs, _ONE, ("tangent", "metric_affine")) == []


def test_the_contractions_that_leave_a_delta_of_two_positions_close():
    s = FrameIndex("s")
    e = _FRAMES[0]
    g = MA.metric("g", bundle=_TM3)
    inv = IndexedSum(s, e, Product(MA.inverse_metric_component(g, e, 1, "s"), g(e.field("s"), e.field(2))))
    assert _closed(inv, _ZERO, ("metric_affine",)) == _every(("metric_affine",))
    assert _closed(inv, _ONE, ("metric_affine",)) == []
    c = FrameIndex("c")
    two = IndexedSum(c, (1, 2), Product(kronecker_delta("c", 2), kronecker_delta(1, "c")))
    assert _closed(two, _ZERO, ("metric_affine",)) == _every(("metric_affine",))
    assert _closed(two, _ONE, ("metric_affine",)) == []


def test_every_engine_a_delta_reaches_has_the_rule():
    from jacopy.packages.drinfeld.double import double_engine
    from jacopy.packages.metric_affine.e_cartan import e_cartan_engine, e_cartan_first_sides
    from jacopy.packages.metric_affine.e_connection import e_connection

    nabla = e_connection(_ALG)
    fr = Frame("c", bundle=_ALG.bundle)
    _, _, derived = e_cartan_first_sides(_ALG, nabla, fr, "a", "b", "d")
    engines = {
        **{name: build() for name, build in ENGINES.items()},
        "double": double_engine(_REG),
        "e_cartan": e_cartan_engine(_ALG, derived, nabla, fr, registry=_REG),
    }
    rule = _rule_class()
    assert rule is not None and rule.name == _RULE
    for name, eng in engines.items():
        assert any(isinstance(d, rule) for d in eng.definitions), name


def test_the_component_workflow_reads_a_position_it_does_not_declare():
    data = ComponentInput(_FRAMES[0])  # rank 3: positions 1, 2, 3
    assert data.evaluate(kronecker_delta(1, 5), registry=_REG) == _ZERO
    assert data.evaluate(kronecker_delta(2, 3), registry=_REG) == _ZERO
    assert data.evaluate(kronecker_delta("a", 2), registry=_REG) == kronecker_delta("a", 2)


def test_the_rule_reads_labels_not_their_spelling():
    cls = _rule_class()
    assert cls is not None
    rule = cls()
    assert rule.rewrite(KroneckerDelta(1, 2)) == _ZERO
    assert rule.rewrite(KroneckerDelta("1", 1)) == _ONE  # "1" and 1 are one position
    assert rule.rewrite(KroneckerDelta(FrameIndex("a"), "a")) == _ONE
    for up, low in (("a", "b"), ("a", 1), (1, "a"), ("x1", 1)):
        assert not rule.matches(KroneckerDelta(up, low))


# ---- a position and a bound name whose explicit range does not hold it (second part) ---------------------------


def _sum(label, rng, body):
    return IndexedSum(FrameIndex(label), rng, body)


_E2 = frame("e", bundle=TangentBundle(dim=2))
BOUND_TRUE = {
    "Σ_{c∈(2)} δ^1_c = 0": (_sum("c", (2,), kronecker_delta(1, "c")), _ZERO),
    "Σ_{c∈(2,3)} δ^1_c = 0": (_sum("c", (2, 3), kronecker_delta(1, "c")), _ZERO),
    "Σ_{c∈(2,3)} δ^c_1 = 0": (_sum("c", (2, 3), kronecker_delta("c", 1)), _ZERO),
    "Σ_{c∈{0,2}} δ^1_c = 0": (_sum("c", frozenset({0, 2}), kronecker_delta(1, "c")), _ZERO),
    "Σ_{c∈(1)} Σ_{c∈(2)} δ^1_c = 0 (the inner binder binds c)": (
        _sum("c", (1,), _sum("c", (2,), kronecker_delta(1, "c"))), _ZERO),
    "Σ_{c∈(1,2)} δ^1_c = 1 (the contraction, as before)": (_sum("c", (1, 2), kronecker_delta(1, "c")), _ONE),
    # two names two sums bind over disjoint ranges of positions (the delta object round; the row stood among
    # the false twins: the statement is true, a = 1 and c = 2)
    "Σ_{a∈(1)} Σ_{c∈(2)} δ^a_c = 0 (two names)": (_sum("a", (1,), _sum("c", (2,), kronecker_delta("a", "c"))), _ZERO),
}
BOUND_FALSE = {
    "Σ_{c∈(2)} δ^1_c = 1": (_sum("c", (2,), kronecker_delta(1, "c")), _ONE),
    "Σ_{c∈(1,2)} δ^1_c = 0 (the range holds the position)": (_sum("c", (1, 2), kronecker_delta(1, "c")), _ZERO),
    "Σ_{c∈(1)} δ^1_c = 0 (the range holds the position)": (_sum("c", (1,), kronecker_delta(1, "c")), _ZERO),
    "Σ_{c∈e} δ^1_c = 0 (a frame)": (_sum("c", _E2, kronecker_delta(1, "c")), _ZERO),
    "Σ_c δ^1_c = 0 (the unrestricted range)": (_sum("c", None, kronecker_delta(1, "c")), _ZERO),
    "δ^1_c = 0 (a free name)": (kronecker_delta(1, "c"), _ZERO),
    "Σ_{c∈(2,b)} δ^1_c = 0 (the range lists a name)": (_sum("c", (2, "b"), kronecker_delta(1, "c")), _ZERO),
    "Σ_{b∈(1)} Σ_{c∈(2,b)} δ^1_c = 0 (the listed name is 1)": (
        _sum("b", (1,), _sum("c", (2, "b"), kronecker_delta(1, "c"))), _ZERO),
    "Σ_{c∈(2)} Σ_{c∈(1)} δ^1_c = 0 (the inner binder binds c)": (
        _sum("c", (2,), _sum("c", (1,), kronecker_delta(1, "c"))), _ZERO),
    "Σ_{c∈(2)} δ^1_c + δ^1_c = 0 (one bound, one free)": (
        Sum(_sum("c", (2,), kronecker_delta(1, "c")), kronecker_delta(1, "c")), _ZERO),
    "Σ_{a∈(1,2)} Σ_{c∈(2)} δ^a_c = 0 (two names, the ranges share 2)": (
        _sum("a", (1, 2), _sum("c", (2,), kronecker_delta("a", "c"))), _ZERO),
    "Σ_{a∈(1)} Σ_{c∈(2)} δ^a_c = 1 (two names)": (_sum("a", (1,), _sum("c", (2,), kronecker_delta("a", "c"))), _ONE),
}


@pytest.mark.parametrize("name", list(BOUND_TRUE))
def test_a_position_outside_the_range_of_a_bound_name(name):
    lhs, rhs = BOUND_TRUE[name]
    assert _closed(lhs, rhs, ("metric_affine",)) == _every(("metric_affine",))


@pytest.mark.parametrize("name", list(BOUND_FALSE))
def test_a_false_twin_of_a_bound_name_does_not_close(name):
    lhs, rhs = BOUND_FALSE[name]
    assert _closed(lhs, rhs) == []


def test_the_bound_step_is_recorded_for_the_values_of_its_range():
    from jacopy.core.index import IndexRequirement, requirements_among
    from jacopy.core.binding import BoundVar
    from jacopy.proof.normalize import normalize
    from jacopy.proof.registry_facts import registry_context

    eng = MA.metric_affine_engine(registry=_REG)
    with registry_context(_REG):
        nf = normalize(eng, _sum("c", (2, 3), kronecker_delta(1, "c")), _REG, rounds=4, inner_rounds=32,
                       max_steps=200, passes=("product_rule", "simplify"), record=True, whole_steps=False)
    (step,) = [s for s in nf.chain if s.rule == _RULE]
    assert (step.before, step.after) == (kronecker_delta(1, "c"), _ZERO)
    assert requirements_among(step.registry_facts) == (IndexRequirement(BoundVar("index", "c"), (2, 3)),)
    goals = {
        (2, 3): True, (2,): True, (1, 2): False, (1,): False, _E2: False, None: False,
    }
    for rng, used in goals.items():
        goal = Goal(_sum("c", rng, kronecker_delta(1, "c")), _sum("c", rng, _ZERO))
        res = certify(goal, ProofChain([step]), registry=_REG)
        assert (res.status == "CLOSED") is used, rng
    assert certify(Goal(kronecker_delta(1, "c"), _ZERO), ProofChain([step]), registry=_REG).status != "CLOSED"


def test_the_tangent_engine_zeroes_the_delta_under_the_sum():
    lhs = _sum("c", (2,), kronecker_delta(1, "c"))
    res = prove(lhs, _sum("c", (2,), _ZERO), engine=tangent_engine(registry=_REG), registry=_REG)
    assert res.status == "CLOSED"
    assert _RULE in [s.rule for s in res.chain.steps]


_SIBLING = (_sum("c", (2,), Product(kronecker_delta(1, "c"), Power(kronecker_delta(1, "c"), Integer(-1)))),
            _sum("c", (2,), _ONE))


_THREE = ("tangent", "metric_affine", "default")


def test_the_5d_b1_sibling_does_not_close_on_the_expanding_paths():
    # Σ_{c∈(2)} δ^1_c·(δ^1_c)⁻¹ = Σ_{c∈(2)} 1 is false (the summand is 0·0⁻¹): the delta is 0 under the sum. The
    # goal gate reads the member c = 2 and refuses the goal before an engine runs (K-SAG F26 round 10e), so the
    # three engines are asked (before, the metric-affine engine's sum linearity fired on the untyped Σ 0·0⁻¹)
    closed = _closed(*_SIBLING, _THREE)
    assert [p for p in closed if not p.endswith(":search")] == []


def test_the_5d_b1_sibling_does_not_close_by_search():
    # the search cancelled δ^1_c·(δ^1_c)⁻¹ before the delta was read and closed the goal under "δ^1_c is nonzero";
    # the inverse stands under the sum over c and is judged at its member c = 2: INVALID on every engine
    assert [p for p in _closed(*_SIBLING, _THREE) if p.endswith(":search")] == []
    for name, build in ENGINES.items():
        if name in _THREE:
            res = prove(*_SIBLING, engine=build(), registry=_REG, method="search", prefer="shortest")
            assert res.status == "INVALID" and "c = 2" in res.reason, (name, res.status, res.reason)
