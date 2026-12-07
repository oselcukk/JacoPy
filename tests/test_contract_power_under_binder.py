"""A power is judged where it stands (K-SAG F26 round 10e; Oğuzhan's decisions K1 and K2 of 2026-12-07).

``Σ_{c∈R} F(c)`` is an object only if ``F(v)`` is one for every ``v`` in ``R``. A power ``b(c)^e`` in the body
whose base carries the bound name is therefore not one object but a FAMILY, one member for every value of ``c``:
``Σ_{c∈(1,2)} δ^1_c·(δ^1_c)⁻¹`` holds ``0·0⁻¹`` at ``c = 2`` and is no object, whatever cancels in the summand.
Before this round the definedness judgment read ``δ^1_c`` as a bare symbol that may be nonzero and recorded
"δ^1_c is nonzero" — a condition on every member, plainly false — and the false twins closed on the ordinary
``prove`` path (``Σ_{c∈(1,2)} δ^1_c·(δ^1_c)⁻¹ = 1``, metric-affine engine).

* A power under binders of a variable it carries never closes a goal on a condition about a symbol: its condition
  is one on the whole family, and the goal is RESIDUAL and says what it closes under.
* A name the goal leaves free is a parameter: ``δ^1_c·(δ^1_c)⁻¹ = 1`` closes under "δ^1_c is nonzero" as before.
  Where that result is used under a sum over ``c`` — cited, or as the cancellation rule's own record — the
  condition is judged again where the power stands.
* The three entries read one judgment: the goal gate, the step definedness, the proving engine's zero query.
* Nothing depends on the dummies' names (three name sets).
"""

from __future__ import annotations

import pytest

import jacopy
import jacopy.packages.metric_affine as MA
from jacopy.central.objects import functions
from jacopy.central.objects.bundle import TangentBundle
from jacopy.central.objects.frame import FrameIndex, frame, kronecker_delta
from jacopy.central.objects.vector_field import vector_fields
from jacopy.central.tangent.anholonomy import anholonomy_coefficient
from jacopy.central.tangent.tangent_expansion import tangent_engine
from jacopy.core.expr import Integer, Power, Product, Sum
from jacopy.core.indexed_sum import IndexedSum
from jacopy.core.pairing import Pairing
from jacopy.core.registry import PropertyRegistry
from jacopy.proof import certify
from jacopy.proof.chain import ProofChain
from jacopy.proof.expansion import ExpansionEngine, default_engine
from jacopy.proof.result import Goal, prove
from jacopy.proof.strategies import ExpandAndSimplify
from jacopy.proof.theorems import Theorem, TheoremDefinition
from jacopy.proof.verifier import show_equal

_REG = PropertyRegistry()
_F, _H = functions("f h", registry=_REG)
(_X,) = vector_fields("X")
_ZERO, _ONE = Integer(0), Integer(1)
_TB2 = TangentBundle(dim=2)
_E2, _EN = frame("e", bundle=_TB2), frame("e")
_G2, _GN = MA.metric("g", bundle=_TB2), MA.metric("g")
ENGINES = {
    "tangent": lambda: tangent_engine(registry=_REG),
    "metric_affine": lambda: MA.metric_affine_engine(registry=_REG),
    "default": lambda: default_engine(registry=_REG),
}
#: the paths that return a result (``certify`` of the expanding strategy's chain and ``show_equal`` raise instead)
METHODS = {"prove": {}, "search": {"method": "search", "prefer": "shortest"}, "eas": {"method": ExpandAndSimplify()}}
#: three sets of dummy names: (the summed name, the outer name of a nested sum)
NAMES = (("c", "a"), ("z", "k"), ("a", "c"))


def _sum(label, rng, body):
    return IndexedSum(FrameIndex(label), rng, body)


def _inv(b, n=-1):
    return Power(b, Integer(n))


def _bb(b):
    return Product(b, _inv(b))


def _results(lhs, rhs, engines=tuple(ENGINES)):
    """``{engine:path: result}`` for the three engines and the three paths that return one."""
    return {f"{en}:{p}": prove(lhs, rhs, engine=ENGINES[en](), registry=_REG, **kw)
            for en in engines for p, kw in METHODS.items()}


def _closed(lhs, rhs, engines=tuple(ENGINES)):
    """``engine:path`` for every engine and every one of the five paths that closes ``lhs = rhs``."""
    out = [key for key, res in _results(lhs, rhs, engines).items() if res.status == "CLOSED"]
    for en in engines:
        for p in ("certify", "show_equal"):
            eng = ENGINES[en]()
            try:
                if p == "certify":
                    chain = ExpandAndSimplify().prove(lhs, rhs, registry=_REG, engine=eng)
                    res = certify(Goal(lhs, rhs), chain, registry=_REG, engine=eng)
                else:
                    res = show_equal(lhs, rhs, engine=eng, registry=_REG)
            except jacopy.errors.JacoPyError:
                continue
            if getattr(res, "status", "CLOSED") == "CLOSED":
                out.append(f"{en}:{p}")
    return out


def _nonzero(res):
    return [a.name for a in res.requires if "nonzero" in a.name]


def _false(c, a):
    """The false twins: ``tag -> (lhs, rhs, the member that is undefined)``. Each holds ``0^(−1)`` at a member of
    its range."""
    d = kronecker_delta(1, c)
    over = lambda rng, body: _sum(c, rng, body)  # noqa: E731
    return {
        "Σ_{c∈(1,2)} δ^1_c·(δ^1_c)⁻¹ = Σ 1": (over((1, 2), _bb(d)), over((1, 2), _ONE), f"{c} = 2"),
        "the same with δ^c_1": (over((1, 2), _bb(kronecker_delta(c, 1))), over((1, 2), _ONE), f"{c} = 2"),
        "over the frame of rank 2": (over(_E2, _bb(d)), over(_E2, _ONE), f"{c} = 2"),
        "over (2)": (over((2,), _bb(d)), over((2,), _ONE), f"{c} = 2"),
        "over (2,3)": (over((2, 3), _bb(d)), over((2, 3), _ONE), f"{c} = 2"),
        "Σ 0·(δ^1_c)⁻¹ = Σ 0": (over((1, 2), Product(_ZERO, _inv(d))), over((1, 2), _ZERO), f"{c} = 2"),
        "Σ (δ^1_c)⁻¹ = itself": (over((1, 2), _inv(d)), over((1, 2), _inv(d)), f"{c} = 2"),
        "h·Σ … = h·Σ 1": (Product(_H, over((1, 2), _bb(d))), Product(_H, over((1, 2), _ONE)), f"{c} = 2"),
        "two bound names: Σ_{a∈(1)} Σ_{c∈(2)} δ^a_c·(δ^a_c)⁻¹": (
            _sum(a, (1,), over((2,), _bb(kronecker_delta(a, c)))), _sum(a, (1,), over((2,), _ONE)),
            f"{a} = 1, {c} = 2"),
        "a range that lists the outer name: Σ_{a∈(1,2)} Σ_{c∈(a)}": (
            _sum(a, (1, 2), over((a,), _bb(d))), _sum(a, (1, 2), over((a,), _ONE)), f"{a} = 2, {c} = 2"),
        "exponent −2": (over((1, 2), Product(_inv(d, -2), Power(d, Integer(2)))), over((1, 2), _ONE), f"{c} = 2"),
        "a compound base: (δ^1_c − 1)": (over((1, 2), _bb(Sum(d, Integer(-1)))), over((1, 2), _ONE), f"{c} = 1"),
        "a pairing ⟨e^1, e_c⟩": (over((1, 2), _bb(_E2.pairing(1, c))), over((1, 2), _ONE), f"{c} = 2"),
        "Σ_{c∈(2)} f·δ^1_c·(δ^1_c)⁻¹ = Σ f": (over((2,), Product(_F, d, _inv(d))), over((2,), _F), f"{c} = 2"),
        "inside an operand: Σ e_1(f·(δ^1_c)⁻¹·δ^1_c)": (
            over((1, 2), _E2.field(1)(Product(_F, _inv(d), d))), over((1, 2), _E2.field(1)(_F)), f"{c} = 2"),
        "Σ_{c∈(1,2)} δ^1_c·(δ^1_c)⁻¹ = 1": (over((1, 2), _bb(d)), _ONE, f"{c} = 2"),
        "Σ_{c∈e2} δ^1_c·h·(δ^1_c)⁻¹ = h": (over(_E2, Product(d, _H, _inv(d))), _H, f"{c} = 2"),
        "Σ_{c∈e2} δ^1_c·(δ^2_c)⁻¹ = itself": (
            over(_E2, Product(d, _inv(kronecker_delta(2, c)))), over(_E2, Product(d, _inv(kronecker_delta(2, c)))),
            f"{c} = 1"),
    }


def _family(c):
    """A range that is not enumerated: ``tag -> (lhs, rhs)``. The power's condition is one on the whole family."""
    d = kronecker_delta(1, c)
    gcc = MA.inverse_metric_component(_GN, _EN, c, c)
    gam = anholonomy_coefficient(_EN, 1, 2, c)
    return {
        "the unrestricted range, δ": (_sum(c, None, _bb(d)), _sum(c, None, _ONE)),
        "a frame of undeclared rank, δ": (_sum(c, _EN, _bb(d)), _sum(c, _EN, _ONE)),
        "a frame of undeclared rank, g^{cc}": (_sum(c, _EN, _bb(gcc)), _sum(c, _EN, _ONE)),
        "the unrestricted range, g^{cc}": (_sum(c, None, _bb(gcc)), _sum(c, None, _ONE)),
        "a frame of undeclared rank, γ^1_{2c}": (_sum(c, _EN, _bb(gam)), _sum(c, _EN, _ONE)),
    }


_FALSE_TAGS = tuple(_false("c", "a"))
_FAMILY_TAGS = tuple(_family("c"))
#: the twins whose sum does not hold the position 1: there the delta is read as 0 under the sum, and on the
#: metric-affine engine the sum-linearity rule then fires on the untyped ``Σ_{c∈(2)} 0·0⁻¹`` (the suite's
#: positive-typing ratchet; the kernel refuses the chain). Asked of the two other engines
_UNTYPED_ON_THE_WAY = ("over (2)", "over (2,3)", "Σ_{c∈(2)} f·δ^1_c·(δ^1_c)⁻¹ = Σ f")


@pytest.mark.parametrize("names", NAMES, ids=lambda n: "".join(n))
@pytest.mark.parametrize("tag", _FALSE_TAGS)
def test_a_false_twin_under_a_binder_closes_on_no_path(tag, names):
    lhs, rhs, _ = _false(*names)[tag]
    engines = ("tangent", "default") if tag in _UNTYPED_ON_THE_WAY else tuple(ENGINES)
    assert _closed(lhs, rhs, engines) == []


@pytest.mark.parametrize("names", NAMES, ids=lambda n: "".join(n))
@pytest.mark.parametrize("tag", _FAMILY_TAGS)
def test_a_family_over_a_range_that_is_not_enumerated_closes_only_under_its_condition(tag, names):
    lhs, rhs = _family(names[0])[tag]
    assert _closed(lhs, rhs) == []
    results = _results(lhs, rhs)
    for key, res in results.items():
        assert res.status == "RESIDUAL", (key, res.status, res.reason)
        if res.closes_if:
            # ONE condition, on the family: every record about a nonzero base is the one the goal closes under
            assert len(res.closes_if) == 1 and _nonzero(res) == [res.closes_if[0].name], (key, _nonzero(res))
            assert f"for every {names[0]} in " in res.closes_if[0].name
    assert results["tangent:prove"].closes_if, results["tangent:prove"].reason


@pytest.mark.parametrize("name", [n[0] for n in NAMES])
def test_a_free_name_is_a_parameter(name):
    # K2: nothing binds the name, so "δ^1_c is nonzero" is a condition on the parameter c, the caller's
    d = kronecker_delta(1, name)
    gcc = MA.inverse_metric_component(_GN, _EN, name, name)
    for lhs, rhs in ((_bb(d), _ONE), (_bb(gcc), _ONE)):
        results = _results(lhs, rhs)
        assert {r.status for r in results.values()} == {"CLOSED"}
        assert all(len(_nonzero(r)) == 1 for r in results.values())


@pytest.mark.parametrize("name", [n[0] for n in NAMES])
def test_a_base_that_does_not_carry_the_bound_name_is_judged_as_before(name):
    lhs, rhs = _sum(name, (1, 2), _bb(_F)), _sum(name, (1, 2), _ONE)
    results = _results(lhs, rhs)
    assert {r.status for r in results.values()} == {"CLOSED"}
    assert all(len(_nonzero(r)) == 1 and "for every" not in _nonzero(r)[0] for r in results.values())
    # and a zero base under a sum it does not depend on is refused as before
    zero = Sum(_F, Product(Integer(-1), _F))
    assert {r.status for r in _results(_sum(name, (1, 2), _bb(zero)), _sum(name, (1, 2), _ONE)).values()} == {"INVALID"}


# ------------------------------------------------------------------ #
# K2: the condition is judged again where the result is used          #
# ------------------------------------------------------------------ #


def _inverse_theorem(name):
    d = kronecker_delta(1, name)
    lhs, rhs = _bb(d), _ONE
    own = prove(lhs, rhs, engine=tangent_engine(registry=_REG), registry=_REG)
    assert own.status == "CLOSED" and len(_nonzero(own)) == 1
    theorem = Theorem("inverse_of_a_delta_" + name, "δ·δ⁻¹ = 1", lhs, rhs, own.chain).with_structural_requires(
        registry=_REG)
    return lhs, rhs, own, theorem


def _citing_engines(theorem):
    bare = ExpansionEngine()
    bare.register(TheoremDefinition(theorem))
    full = tangent_engine(registry=_REG)
    full.register(TheoremDefinition(theorem))
    return {"citation only": bare, "tangent + citation": full}


@pytest.mark.parametrize("name", [n[0] for n in NAMES])
def test_a_theorem_about_a_free_name_cited_under_a_sum_over_it_closes_no_false_twin(name):
    lhs, rhs, _, theorem = _inverse_theorem(name)
    for rng in ((1, 2), (2,), _E2, _EN, None):
        for en, eng in _citing_engines(theorem).items():
            for p, kw in METHODS.items():
                res = prove(_sum(name, rng, lhs), _sum(name, rng, rhs), engine=eng, registry=_REG, **kw)
                assert res.status != "CLOSED", (rng, en, p)
    # its own statement still closes, under the condition on the parameter
    for en, eng in _citing_engines(theorem).items():
        res = prove(lhs, rhs, engine=eng, registry=_REG)
        assert res.status == "CLOSED" and len(_nonzero(res)) == 1, en


def test_a_condition_about_a_name_the_goal_binds_with_no_standing_does_not_close():
    # the record of δ^1_c·(δ^1_c)⁻¹ = 1 handed to a goal that binds c and shows the power nowhere: there is no place
    # the condition was judged at, so the goal does not close on it; a goal that leaves c free takes it as before
    _, _, own, _ = _inverse_theorem("c")
    record = tuple(a for a in own.requires if "nonzero" in a.name)
    bound = _sum("c", (1, 2), _H)
    res = certify(Goal(bound, bound), ProofChain([]), registry=_REG, derived=(record, ()))
    assert res.status == "RESIDUAL" and res.closes_if == record, (res.status, res.reason)
    free = Product(_H, kronecker_delta(1, "c"))
    res = certify(Goal(free, free), ProofChain([]), registry=_REG, derived=(record, ()))
    assert res.status == "CLOSED" and _nonzero(res) == [record[0].name]


# ------------------------------------------------------------------ #
# three entries, one judgment                                         #
# ------------------------------------------------------------------ #


@pytest.mark.parametrize("names", NAMES, ids=lambda n: "".join(n))
def test_the_goal_gate_reads_the_family(names):
    from jacopy.core.registry import track_reads
    from jacopy.core.trust import UserDeclaration
    from jacopy.proof.kernel.power_domain import family_power
    from jacopy.proof.registry_facts import facts_from_log
    from jacopy.proof.result import undefined_goal

    c = names[0]
    lhs = _sum(c, _EN, _bb(kronecker_delta(1, c)))
    with track_reads() as log:
        assert undefined_goal(lhs, _ONE, _REG) is None
    records = [x for x in facts_from_log(log) if isinstance(x, UserDeclaration)]
    assert len(records) == 1 and family_power(records[0].subject) is not None, records
    assert records[0].subject == _sum(c, _EN, _inv(kronecker_delta(1, c)))


@pytest.mark.parametrize("names", NAMES, ids=lambda n: "".join(n))
def test_the_step_definedness_reads_a_chain_stated_on_sites_in_the_running_expressions(names):
    # the metric-affine engine contracts Σ_c on a SITE: the step Σ_{c∈(1)} δ^a_c·(δ^a_c)⁻¹ → 1⁻¹ does not show the
    # sum over a. Replayed into the goal, the power stands under both binders
    from jacopy.core.registry import track_reads
    from jacopy.core.trust import UserDeclaration
    from jacopy.proof.normalize import normalize
    from jacopy.proof.registry_facts import facts_from_log, registry_context
    from jacopy.proof.result import step_definedness

    c, a = names
    power = _inv(kronecker_delta(a, c))
    inner = _sum(c, (1,), Product(kronecker_delta(a, c), power))
    lhs = _sum(a, (1,), inner)
    with registry_context(_REG):
        nf = normalize(MA.metric_affine_engine(registry=_REG), lhs, _REG, rounds=4, inner_rounds=32, max_steps=200,
                       passes=("product_rule", "simplify"), record=True, whole_steps=False)
        steps = tuple(nf.chain)
        assert steps[0].before == inner, "the first step is stated on the site of the inner sum"
        subjects = {}
        for how, goal in (("as stated", None), ("in the goal", (lhs, nf.expr, len(steps)))):
            with track_reads() as log:
                assert step_definedness(steps, _REG, goal=goal) is None
            subjects[how] = [x.subject for x in facts_from_log(log) if isinstance(x, UserDeclaration)]
    # as stated the family is the power under the sum over c alone (a looks free); in the goal it stands under both
    assert subjects["as stated"] == [_sum(c, (1,), power)]
    assert subjects["in the goal"] == [_sum(a, (1,), _sum(c, (1,), power))]


def test_the_cancellation_rules_own_record_is_judged_where_the_power_stands():
    # the simplifier cancels δ^1_c·(δ^1_c)⁻¹ under the sum and records "δ^1_c is nonzero" about the power as
    # written; in the result that record is the family's condition, not a second one about a bound name
    lhs, rhs = _sum("c", None, _bb(kronecker_delta(1, "c"))), _sum("c", None, _ONE)
    res = prove(lhs, rhs, engine=tangent_engine(registry=_REG), registry=_REG)
    assert res.status == "RESIDUAL" and len(res.closes_if) == 1
    assert _nonzero(res) == [res.closes_if[0].name]
    assert any("nonzero" in str(f) and "for every" not in str(f)
               for s in res.chain.steps for f in (s.registry_facts or ())), "the rule's own record is on its step"
