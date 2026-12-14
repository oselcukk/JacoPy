"""A power is judged where it stands (K-SAG F26 round 10e; Oğuzhan's decisions K1 and K2 of 2026-12-07).

``Σ_{c∈R} F(c)`` is an object only if ``F(v)`` is one for every ``v`` in ``R``. A power ``b(c)^e`` in the body
whose base carries the bound name is therefore not one object but a FAMILY, one member for every value of ``c``:
``Σ_{c∈(1,2)} δ^1_c·(δ^1_c)⁻¹`` holds ``0·0⁻¹`` at ``c = 2`` and is no object, whatever cancels in the summand.
Before this round the definedness judgment read ``δ^1_c`` as a bare symbol that may be nonzero and recorded
"δ^1_c is nonzero" — a condition on every member, plainly false — and the false twins closed on the ordinary
``prove`` path (``Σ_{c∈(1,2)} δ^1_c·(δ^1_c)⁻¹ = 1``, metric-affine engine).

* A power under binders of a variable it carries never closes a goal on a condition about a symbol. Over a range
  that can be enumerated (an explicit range, a frame of declared rank) it is judged at every member: a member
  that is zero makes the goal INVALID and the reason names it; members that are all defined need no condition;
  a member that is a plain symbol is a condition on that member; a compound member is a condition the goal
  closes under. Over any other range its condition is one on the whole family, and the goal is RESIDUAL and says
  what it closes under (a member the range holds for certain is still judged).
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


def _true(c, a):
    """True statements over ranges that are enumerated: every member is defined, nothing is assumed."""
    d = kronecker_delta(1, c)
    return {
        "Σ_{c∈(1)} δ^1_c·(δ^1_c)⁻¹ = Σ 1": (_sum(c, (1,), _bb(d)), _sum(c, (1,), _ONE)),
        "Σ_{a∈(1)} Σ_{c∈(1)} δ^a_c·(δ^a_c)⁻¹": (
            _sum(a, (1,), _sum(c, (1,), _bb(kronecker_delta(a, c)))), _sum(a, (1,), _sum(c, (1,), _ONE))),
        "Σ_{a∈(1)} Σ_{c∈(a)} δ^1_c·(δ^1_c)⁻¹": (
            _sum(a, (1,), _sum(c, (a,), _bb(d))), _sum(a, (1,), _sum(c, (a,), _ONE))),
        "Σ_{c∈(1,2)} (δ^1_c + 1)·(δ^1_c + 1)⁻¹ = Σ 1": (
            _sum(c, (1, 2), _bb(Sum(d, _ONE))), _sum(c, (1, 2), _ONE)),
        "the innermost binder of a name binds it: Σ_{c∈(2,3)} Σ_{c∈(1)}": (
            _sum(c, (2, 3), _sum(c, (1,), _bb(d))), _sum(c, (2, 3), _sum(c, (1,), _ONE))),
    }


_FALSE_TAGS = tuple(_false("c", "a"))
_FAMILY_TAGS = tuple(_family("c"))
_TRUE_TAGS = tuple(_true("c", "a"))


@pytest.mark.parametrize("names", NAMES, ids=lambda n: "".join(n))
@pytest.mark.parametrize("tag", _FALSE_TAGS)
def test_a_false_twin_under_a_binder_closes_on_no_path(tag, names):
    lhs, rhs, _ = _false(*names)[tag]
    assert _closed(lhs, rhs) == []


@pytest.mark.parametrize("names", NAMES, ids=lambda n: "".join(n))
@pytest.mark.parametrize("tag", _FALSE_TAGS)
def test_a_false_twin_is_invalid_and_names_the_member(tag, names):
    lhs, rhs, member = _false(*names)[tag]
    for key, res in _results(lhs, rhs).items():
        assert res.status == "INVALID", (key, res.status, res.reason)
        assert f"the member {member} of " in res.reason, (key, res.reason)


@pytest.mark.parametrize("names", NAMES, ids=lambda n: "".join(n))
@pytest.mark.parametrize("tag", _TRUE_TAGS)
def test_a_true_statement_over_an_enumerated_range_closes_with_no_condition(tag, names):
    lhs, rhs = _true(*names)[tag]
    for key, res in _results(lhs, rhs).items():
        assert res.status == "CLOSED" and _nonzero(res) == [], (key, res.status, res.reason, _nonzero(res))
    assert len(_closed(lhs, rhs)) == 15


@pytest.mark.parametrize("name", [n[0] for n in NAMES])
def test_a_plain_member_is_a_condition_on_that_member(name):
    # every member defined or a plain symbol: the goal closes, and each record is about one member
    gcc = MA.inverse_metric_component(_G2, _E2, name, name)
    gam = anholonomy_coefficient(_E2, 1, 1, name)
    for lhs, rhs, members in (
            (_sum(name, _E2, _bb(gcc)), _sum(name, _E2, _ONE), ("g^11", "g^22")),
            (_sum(name, (2,), _bb(gam)), _sum(name, (2,), _ONE), ("γ^1_12",)),
            # a range that lists a name: the member c = 1 is defined, the member c = n is the parameter's
            (_sum(name, (1, "n"), _bb(kronecker_delta(1, name))), _sum(name, (1, "n"), _ONE), ("δ^1_n",))):
        for key, res in _results(lhs, rhs, ("tangent", "default")).items():
            assert res.status == "CLOSED", (key, res.status, res.reason)
            assert [any(f"{m} is nonzero" in text for text in _nonzero(res)) for m in members] == [True] * len(members)
            assert len(_nonzero(res)) == len(members), (key, _nonzero(res))


@pytest.mark.parametrize("name", [n[0] for n in NAMES])
def test_a_compound_member_is_a_condition_the_goal_closes_under(name):
    # e_c(f), g(e_c, e_c), ⟨e^c, X⟩ may be zeros no judge shows: one condition per member, RESIDUAL
    from jacopy.central.objects.metric import metric

    e = _E2.field(name)
    for base in (e(_F), metric("g", bundle=_TB2)(e, e), Pairing(_E2.dual().field(name), _X)):
        lhs, rhs = _sum(name, _E2, _bb(base)), _sum(name, _E2, _ONE)
        assert _closed(lhs, rhs) == []
        for key, res in _results(lhs, rhs).items():
            assert res.status == "RESIDUAL" and len(res.closes_if) == 2, (key, res.status, len(res.closes_if))


@pytest.mark.parametrize("name", [n[0] for n in NAMES])
def test_ranges_and_their_members(name):
    d = kronecker_delta(1, name)
    six = frame("e", bundle=TangentBundle(dim=6))
    zero_based = frame("w", bundle=_TB2, index_base=0)

    def status(lhs, rhs):
        return prove(lhs, rhs, engine=tangent_engine(registry=_REG), registry=_REG)

    # a frame of undeclared rank holds its first position for certain: a zero there is refused
    res = status(_sum(name, _EN, _bb(Sum(d, Integer(-1)))), _sum(name, _EN, _ONE))
    assert res.status == "INVALID" and f"the member {name} = 1 of " in res.reason
    # the declared index base is read: the members of a frame of rank 2 and base 0 are 0 and 1
    res = status(_sum(name, zero_based, _bb(kronecker_delta(0, name))), _sum(name, zero_based, _ONE))
    assert res.status == "INVALID" and f"the member {name} = 1 of " in res.reason
    # the empty range has no member: nothing is refused, whatever the base
    zero = Sum(d, Product(Integer(-1), d))
    assert status(_sum(name, (), _inv(zero)), _sum(name, (), _inv(zero))).status != "INVALID"
    # more members than the budget: not enumerated, judged as a family (36 members are, 216 are not)
    a, b = ("p", "q") if name not in ("p", "q") else ("r", "s")
    nest = lambda body: _sum(a, six, _sum(b, six, _sum(name, six, body)))  # noqa: E731
    res = status(nest(_bb(kronecker_delta(a, name))), nest(_ONE))
    assert res.status == "INVALID" and f"the member {a} = 1, {name} = 2 of " in res.reason
    res = status(nest(_bb(Sum(kronecker_delta(a, name), kronecker_delta(b, name)))), nest(_ONE))
    assert res.status == "RESIDUAL" and len(res.closes_if) == 1 and "for every " in res.closes_if[0].name


def test_the_enumeration_judgment():
    from jacopy.core.index import IndexLabel, members

    pos, nm = (lambda k: IndexLabel(position=k)), (lambda s: IndexLabel(name=s))
    assert members((1, 2)) == ((pos(1), pos(2)), True)
    assert members(()) == ((), True)
    assert members((1, "n")) == ((pos(1), nm("n")), True)  # a listed name is a label of the range
    assert members(_E2) == ((pos(1), pos(2)), True)
    assert members(frame("w", bundle=_TB2, index_base=0)) == ((pos(0), pos(1)), True)
    assert members(_EN) == ((pos(1),), False)  # the first position is certain, the rank is not declared
    assert members(None) == ((), False) and members(object()) == ((), False)
    assert members((1, 2, 3), limit=2) == ((pos(1), pos(2)), False)
    assert members(frame("e", bundle=TangentBundle(dim=6)), limit=2) == ((pos(1), pos(2)), False)


def test_instances_are_taken_from_the_outermost_binder_in():
    from jacopy.core.binding import instances

    body = Product(kronecker_delta("a", "c"), kronecker_delta(1, "c"))
    node = _sum("a", (1, 2), _sum("c", ("a",), body))
    got, complete = instances(node, 2, 64)
    assert complete and [tuple((d.name, lab.text) for d, lab in at) for at, _ in got] == [
        (("a", "1"), ("c", "1")), (("a", "2"), ("c", "2"))]
    assert [x for _, x in got] == [Product(_ONE, _ONE), Product(_ONE, kronecker_delta(1, 2))]
    assert instances(node, 1, 64)[0][0][1] == _sum("c", (1,), Product(kronecker_delta(1, "c"), kronecker_delta(1, "c")))
    assert instances(node, 2, 1) == ((), False)  # over the limit: not enumerated
    assert instances(_sum("c", _EN, body), 1, 64)[1] is False
    assert instances(_sum("c", (), body), 1, 64) == ((), True)
    # a listed name no binder binds stays the free name it is
    (at, inst), = instances(_sum("c", ("n",), kronecker_delta(1, "c")), 1, 64)[0]
    assert inst == kronecker_delta(1, "n")


@pytest.mark.parametrize("name", [n[0] for n in NAMES])
def test_a_member_is_the_object_the_constructor_builds(name):
    # γ^1_{1c} at c = 1 is γ^1_11 = 0 (the constructor's value): the member is 0⁻¹, not the inverse of a symbol.
    # Its substitution built the raw atom γ^1_11 past the constructor, and the twin closed under "γ^1_11 is nonzero"
    gam = anholonomy_coefficient(_E2, 1, 1, name)
    lhs, rhs = _sum(name, (1, 2), _bb(gam)), _sum(name, (1, 2), _ONE)
    assert _closed(lhs, rhs) == []
    for key, res in _results(lhs, rhs).items():
        assert res.status == "INVALID" and f"the member {name} = 1 of " in res.reason, (key, res.status, res.reason)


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
    for rng, verdict in (((1, 2), "INVALID"), ((2,), "INVALID"), (_E2, "INVALID"), (_EN, "RESIDUAL"), (None, "RESIDUAL")):
        for en, eng in _citing_engines(theorem).items():
            for p, kw in METHODS.items():
                res = prove(_sum(name, rng, lhs), _sum(name, rng, rhs), engine=eng, registry=_REG, **kw)
                assert res.status == verdict, (rng, en, p, res.status)
                if verdict == "RESIDUAL":  # the family's condition, not the theorem's about a bound name
                    assert len(res.closes_if) == 1 and _nonzero(res) == [res.closes_if[0].name]
    # over a range whose every member is defined the citation closes the goal, and the theorem's condition on
    # its parameter is not carried under the binder
    for en, eng in _citing_engines(theorem).items():
        for p, kw in METHODS.items():
            res = prove(_sum(name, (1,), lhs), _sum(name, (1,), rhs), engine=eng, registry=_REG, **kw)
            assert res.status == "CLOSED" and _nonzero(res) == [], (en, p, res.status, _nonzero(res))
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
    # a rule that contracts Σ_c on a SITE: the step Σ_{c∈(1)} δ^a_c·(δ^a_c)⁻¹ → 1⁻¹ does not show the sum over a.
    # Replayed into the goal, the power stands under both binders. (The library's own contraction made this
    # step until it left a conditional family alone, the delta object round; the step is a caller's rule's now.)
    from jacopy.core.registry import track_reads
    from jacopy.core.trust import UserDeclaration
    from jacopy.proof.expansion import Definition
    from jacopy.proof.normalize import normalize
    from jacopy.proof.registry_facts import facts_from_log, registry_context
    from jacopy.proof.result import step_definedness

    c, a = names
    power = _inv(kronecker_delta(a, c))
    inner = _sum(c, (1,), Product(kronecker_delta(a, c), power))
    lhs = _sum(a, (1,), inner)

    class ContractsTheFamily(Definition):
        name = "a caller's contraction of the family: Σ_c δ^a_c·(δ^a_c)⁻¹ = 1⁻¹"
        anchor = IndexedSum

        def matches(self, expr):
            # by shape (the gate tries a rule on the site with its bound names renamed): Σ_·∈(1) δ·δ⁻¹
            body = expr.body
            return (type(expr) is IndexedSum and expr.range_ == (1,) and type(body) is Product
                    and len(body.children) == 2 and body.children[1] == _inv(body.children[0]))

        def rewrite(self, expr):
            return _inv(_ONE)

    engine = MA.metric_affine_engine(registry=_REG)
    engine.register(ContractsTheFamily())
    with registry_context(_REG):
        nf = normalize(engine, lhs, _REG, rounds=4, inner_rounds=32, max_steps=200,
                       passes=("product_rule", "simplify"), record=True, whole_steps=False)
        steps = tuple(nf.chain)
        assert steps[0].before == inner, "the first step is stated on the site of the inner sum"
        subjects = {}
        for how, goal in (("as stated", None), ("in the goal", (lhs, nf.expr, len(steps)))):
            with track_reads() as log:
                assert step_definedness(steps, _REG, goal=goal) is None
            subjects[how] = [x.subject for x in facts_from_log(log) if isinstance(x, UserDeclaration)]
    # as stated the power stands under the sum over c alone (a looks free): its member c = 1 is (δ^a_1)⁻¹, a
    # condition on a "parameter" a. In the goal it stands under both sums: the one member is 1⁻¹, nothing to record
    assert subjects["as stated"] == [_inv(kronecker_delta(a, 1))]
    assert subjects["in the goal"] == []
    # a member that is undefined is returned with its name: a step that passes through the same sum with a over
    # (1,2) holds (δ^2_1)⁻¹ at a = 2, c = 1
    from jacopy.proof.step import ProofStep

    wide = _sum(a, (1, 2), inner)
    with registry_context(_REG):
        _, member, verdict = step_definedness(
            (ProofStep(wide, wide, rule="restated", justification="the same object"),), _REG, goal=(wide, wide, 1))
    assert member == _inv(kronecker_delta(2, 1)) and verdict.at == ((a, "2"), (c, "1"))


@pytest.mark.parametrize("name", [n[0] for n in NAMES])
def test_the_proving_engines_zero_query_reads_a_member(name):
    # a caller's rule makes g^22 zero: only the engine that holds it knows. The query is asked of the member, a
    # closed object, and the goal is refused naming it; without the rule each member is a condition of its own
    from jacopy.packages.metric_affine.metric import InverseMetricComponent
    from jacopy.proof.expansion import Definition

    class G22Vanishes(Definition):
        name = "caller: g^22 = 0"
        role = "assumption"
        anchor = InverseMetricComponent

        def matches(self, expr):
            return isinstance(expr, InverseMetricComponent) and expr.index_names == ("2", "2")

        def rewrite(self, expr):
            return _ZERO

    lhs = _sum(name, _E2, _bb(MA.inverse_metric_component(_G2, _E2, name, name)))
    rhs = _sum(name, _E2, _ONE)
    for kw in METHODS.values():
        plain = MA.metric_affine_engine(registry=_REG)
        res = prove(lhs, rhs, engine=plain, registry=_REG, **kw)
        assert res.status == "CLOSED" and len(_nonzero(res)) == 2
        knowing = MA.metric_affine_engine(registry=_REG)
        knowing.register(G22Vanishes())
        res = prove(lhs, rhs, engine=knowing, registry=_REG, **kw)
        assert res.status == "INVALID" and f"the member {name} = 2 of " in res.reason, (res.status, res.reason)
        assert "the engine proving the goal proves it zero" in res.reason


def test_the_cancellation_rules_own_record_is_judged_where_the_power_stands():
    # the simplifier cancels δ^1_c·(δ^1_c)⁻¹ under the sum and records "δ^1_c is nonzero" about the power as
    # written; in the result that record is the family's condition, not a second one about a bound name
    lhs, rhs = _sum("c", None, _bb(kronecker_delta(1, "c"))), _sum("c", None, _ONE)
    res = prove(lhs, rhs, engine=tangent_engine(registry=_REG), registry=_REG)
    assert res.status == "RESIDUAL" and len(res.closes_if) == 1
    assert _nonzero(res) == [res.closes_if[0].name]
    assert any("nonzero" in str(f) and "for every" not in str(f)
               for s in res.chain.steps for f in (s.registry_facts or ())), "the rule's own record is on its step"
