"""Conditions that share a free index name are read together (K-SAG F26 round 10g; Oğuzhan's decision of
2026-12-08).

A name a goal leaves free is a parameter, and the condition of a power that carries it is the caller's:
``γ^1_n1·(γ^1_n1)⁻¹ = 1`` closes under "γ^1_n1 is nonzero" (true at ``n = 2``). Two such conditions are conditions
on ONE value of the name. On a frame of rank 2, "γ^1_n1 is nonzero" fails at ``n = 1`` and "γ^1_n2 is nonzero" at
``n = 2`` (two equal alternating labels are the value 0): a goal that holds both inverses is about no object,
whatever ``n``. Before this round it closed with the two records side by side, each of them satisfiable alone.

* The conditional powers of a goal that share free index names are read together at every member of the names'
  range — the positions of the frame of declared rank whose objects the name labels — as a power under a sum is
  read at the members of the sum's range. When at every member one of them is undefined the goal is INVALID, and
  the reason names, member by member, the power that falls there.
* When some member lets every power stand, nothing changes: each condition stays the caller's record.
* A range that is not known (a frame of undeclared rank, a name only a δ carries) or holds more members than the
  budget of the member judgment keeps the verdict it had, and a record says the conditions were not read together.
* The zero at a member is THE zero judgment's, the proving engine's included: a caller's rule counts where the
  engine that holds it proves the goal.
* The reading is of the structure — frames, ranks, labels — for the library's ``γ`` and ``γ̃`` and for a caller's
  own indexed atom alike, and never of the text of a name (five name sets).
"""

from __future__ import annotations

from typing import Any, Tuple

import pytest

import jacopy
import jacopy.packages.metric_affine as MA
from jacopy.central.objects import functions
from jacopy.central.objects.bundle import TangentBundle
from jacopy.central.objects.frame import (Frame, FrameIndex, frame, frame_index_str, kronecker_delta,
                                          substituted_index_names)
from jacopy.central.tangent.anholonomy import AnholonomyCoefficient, anholonomy_coefficient
from jacopy.central.tangent.tangent_expansion import tangent_engine
from jacopy.core.expr import Atom, Expr, Integer, Power, Product, Sum
from jacopy.core.indexed_sum import IndexedSum
from jacopy.core.registry import PropertyRegistry
from jacopy.core.symbolic_degree import Degree
from jacopy.packages.poisson.core import poisson_structure
from jacopy.packages.poisson.tilde import tilde_anholonomy_coefficient
from jacopy.proof import certify
from jacopy.proof.expansion import Definition, default_engine
from jacopy.proof.judgment import FULL, Status
from jacopy.proof.kernel import power_domain as pd
from jacopy.proof.result import Goal, prove
from jacopy.proof.strategies import ExpandAndSimplify
from jacopy.proof.verifier import show_equal

_REG = PropertyRegistry()
_F, _H = functions("f h", registry=_REG)
_ZERO, _ONE = Integer(0), Integer(1)
_P = poisson_structure()
_E1, _E2, _E3, _E9 = (frame("e", bundle=TangentBundle(dim=k)) for k in (1, 2, 3, 9))
_EN = frame("e")  # the rank is not declared
ENGINES = {
    "tangent": lambda: tangent_engine(registry=_REG),
    "metric_affine": lambda: MA.metric_affine_engine(registry=_REG),
    "default": lambda: default_engine(registry=_REG),
}
#: the paths that return a result (``certify`` of the expanding strategy's chain and ``show_equal`` may raise)
METHODS = {"prove": {}, "search": {"method": "search", "prefer": "shortest"}, "eas": {"method": ExpandAndSimplify()}}
#: five name sets (the free name, a second free name, a summed name): the second swaps the text order of the two
#: free names against the first, the third is ``kedi``
NAMES = (("n", "m", "b"), ("m", "n", "z"), ("kedi", "kopek", "serce"), ("ω", "λ", "ξ"), ("pi2", "omikron", "xi"))
_IDS = ("nmb", "mnz", "kedi", "greek", "long")


# ----------------------------------------------------------------------------------------- a caller's atom


class _Component(Atom):
    """A caller's two-index component on a frame: no class of the library, no rule of an engine knows it. It
    states the frame it is built on and renames its labels, as an indexed atom does."""

    __slots__ = ("_frame_name", "_first", "_second", "_bundle", "_index_base")

    def __init__(self, fr, first, second) -> None:
        self._frame_name = fr.name
        self._first = frame_index_str(first)
        self._second = frame_index_str(second)
        self._bundle = fr.bundle
        self._index_base = fr.index_base

    @property
    def frame_identity(self):
        return (self._frame_name, self._bundle, self._index_base)

    @property
    def degree(self) -> Degree:
        return Degree.const(0)

    def _key(self) -> Any:
        return (self._frame_name, self._first, self._second, self._bundle, self._index_base)

    def _repr_inner(self) -> str:
        return f"kedi_{self._first},{self._second}"

    @property
    def index_names(self) -> Tuple[str, ...]:
        return (self._first, self._second)

    def substitute_atom(self, dummy: Expr, target: Expr) -> Expr:
        if self == dummy:
            return target
        renamed = substituted_index_names(self.index_names, dummy, target)
        if renamed is None:
            return self
        fr = Frame(self._frame_name, bundle=self._bundle, index_base=self._index_base)
        return type(self)(fr, renamed[0], renamed[1])


class Kedi(_Component):
    """``kedi_ab`` with the diagonal declared zero by the class: ``kedi_aa`` is the value 0, whoever builds it."""

    __slots__ = ()

    def __new__(cls, fr=None, first=None, second=None):
        if first is not None and second is not None and frame_index_str(first) == frame_index_str(second):
            return Integer(0)
        return super().__new__(cls)


class KediAtom(_Component):
    """``kedi_ab`` with every pair an atom: the diagonal is zero only by the caller's rule below."""

    __slots__ = ()


class KediDiagonalVanishes(Definition):
    name = "caller: kedi_aa = 0"
    role = "assumption"
    anchor = KediAtom

    def matches(self, expr):
        return type(expr) is KediAtom and expr.index_names[0] == expr.index_names[1]

    def rewrite(self, expr):
        return _ZERO


class Gamma112Vanishes(Definition):
    name = "caller: gamma^1_12 = 0"
    role = "assumption"
    anchor = AnholonomyCoefficient

    def matches(self, expr):
        return isinstance(expr, AnholonomyCoefficient) and expr.index_names == ("1", "1", "2")

    def rewrite(self, expr):
        return _ZERO


#: the atoms: ``x(frame)(a, b)`` is zero exactly when ``a`` and ``b`` are one label. ``γ^1_ab`` and ``γ̃_1^{ab}``
#: alternate in the two labels; ``kedi_ab`` is the caller's, its diagonal the value 0 by its class
ATOMS = {
    "γ": lambda fr: (lambda a, b: anholonomy_coefficient(fr, 1, a, b)),
    "γ̃": lambda fr: (lambda a, b: tilde_anholonomy_coefficient(_P, fr, a, b, 1)),
    "kedi": lambda fr: (lambda a, b: Kedi(fr, a, b)),
}


# ------------------------------------------------------------------------------------------------ helpers


def _sum(label, rng, body):
    return IndexedSum(FrameIndex(label), rng, body)


def _inv(b, n=-1):
    return Power(b, Integer(n))


def _bb(b):
    """``b·b⁻¹``."""
    return Product(b, _inv(b))


def _engines(rule=None):
    def build(make):
        def engine():
            eng = make()
            if rule is not None:
                eng.register(rule())
            return eng
        return engine
    return {name: build(make) for name, make in ENGINES.items()}


def _results(lhs, rhs, engines=None):
    """``{engine:path: result}`` for the three engines and the three paths that return one."""
    engines = ENGINES if engines is None else engines
    return {f"{en}:{p}": prove(lhs, rhs, engine=make(), registry=_REG, **kw)
            for en, make in engines.items() for p, kw in METHODS.items()}


def _raising_paths_closed(lhs, rhs, engines=None):
    """``engine:path`` for ``certify`` (of the expanding strategy's chain) and ``show_equal`` where they close."""
    out = []
    for en, make in (ENGINES if engines is None else engines).items():
        for p in ("certify", "show_equal"):
            eng = make()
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


def _untested(res):
    return [a.name for a in res.requires if "are defined together for some value of" in a.name]


def _assert_invalid(lhs, rhs, members, engines=None):
    """Every path refuses ``lhs = rhs``; the reason names every member of ``members`` (``"n = 1"`` …)."""
    for key, res in _results(lhs, rhs, engines).items():
        assert res.status == "INVALID", (key, res.status, res.reason)
        assert "for no value of" in res.reason, (key, res.reason)
        for member in members:
            assert f"at {member}, " in res.reason, (key, member, res.reason)
        assert not _nonzero(res), (key, res.requires)
    assert _raising_paths_closed(lhs, rhs, engines) == []


def _assert_conditional(lhs, rhs, records, engines=None, untested=0):
    """Every path closes ``lhs = rhs`` under exactly ``records`` "nonzero" records (the caller's conditions), with
    ``untested`` records saying a set was not read together; nothing is refused."""
    for key, res in _results(lhs, rhs, engines).items():
        assert res.status == "CLOSED", (key, res.status, res.reason)
        assert len(_nonzero(res)) == records, (key, _nonzero(res))
        assert len(_untested(res)) == untested, (key, [a.name for a in res.requires])
        assert not res.closes_if, key
    assert len(_raising_paths_closed(lhs, rhs, engines)) == 2 * len(ENGINES if engines is None else engines)


# ------------------------------------------------------------------------- the smallest forms (five namings)


@pytest.mark.parametrize("names", NAMES, ids=_IDS)
@pytest.mark.parametrize("atom", tuple(ATOMS))
def test_two_conditions_no_value_of_the_name_satisfies_refuse_the_goal(atom, names):
    # rank 2, n free. x_n1 is the value 0 at n = 1 and x_n2 at n = 2: the two inverses exist together for no n
    n = names[0]
    x = ATOMS[atom](_E2)
    lhs = Product(_bb(x(n, 1)), _bb(x(n, 2)))
    _assert_invalid(lhs, _ONE, (f"{n} = 1", f"{n} = 2"))
    reason = prove(lhs, _ONE, engine=tangent_engine(registry=_REG), registry=_REG).reason
    # at each member the reason shows the power that falls there, and what it is there
    first, second = _inv(x(n, 1)), _inv(x(n, 2))
    assert f"at {n} = 1, {first._repr_inner()} is (0**-1)" in reason, reason
    assert f"at {n} = 2, {second._repr_inner()} is (0**-1)" in reason, reason


@pytest.mark.parametrize("names", NAMES, ids=_IDS)
@pytest.mark.parametrize("atom", tuple(ATOMS))
def test_one_condition_stays_the_callers(atom, names):
    # rank 2, n free. x_n1 is zero at n = 1 only: at n = 2 the inverse exists, the goal holds there, and the
    # condition is the caller's record, as before
    n = names[0]
    x = ATOMS[atom](_E2)
    _assert_conditional(_bb(x(n, 1)), _ONE, records=1)
    _assert_conditional(_bb(x(2, n)), _ONE, records=1)


# ----------------------------------------------------------------------------------------------- the targets


def _refused(x, x3, n, m, b):
    """Goals whose conditions hold together for NO value of the free names: ``tag -> (lhs, rhs, members)``.
    ``x`` builds the atom on the frame of rank 2, ``x3`` on the frame of rank 3; each line says why no member
    is left."""
    d = kronecker_delta
    return {
        # n = 1: x_1n is x_11 = 0; n = 2: x_2n is x_22 = 0 (the name in the other slot)
        "x_1n·x_1n⁻¹·x_2n·x_2n⁻¹ = 1": (Product(_bb(x(1, n)), _bb(x(2, n))), _ONE, (f"{n} = 1", f"{n} = 2")),
        # the members of the sum are the same two powers x_n1⁻¹, x_n2⁻¹, each with its own condition
        "Σ_{b∈e2} x_nb·x_nb⁻¹ = Σ 1": (_sum(b, _E2, _bb(x(n, b))), _sum(b, _E2, _ONE), (f"{n} = 1", f"{n} = 2")),
        "Σ_{b∈(1,2)} x_nb·x_nb⁻¹ = Σ 1": (
            _sum(b, (1, 2), _bb(x(n, b))), _sum(b, (1, 2), _ONE), (f"{n} = 1", f"{n} = 2")),
        "Σ_{b∈e2} x_bn·x_bn⁻¹ = Σ 1": (_sum(b, _E2, _bb(x(b, n))), _sum(b, _E2, _ONE), (f"{n} = 1", f"{n} = 2")),
        # δ^b_n picks the member b = n, which is 0·0⁻¹ for every n: the same two conditions
        "Σ_{b∈e2} δ^b_n·x_nb·x_nb⁻¹ = 1": (
            _sum(b, _E2, Product(d(b, n), _bb(x(n, b)))), _ONE, (f"{n} = 1", f"{n} = 2")),
        # a self-equality of no object is no equality
        "h·x_n1⁻¹·x_n2⁻¹ = itself": (
            Product(_H, _inv(x(n, 1)), _inv(x(n, 2))), Product(_H, _inv(x(n, 1)), _inv(x(n, 2))),
            (f"{n} = 1", f"{n} = 2")),
        # the two powers stand on the two sides
        "x_n1⁻¹·x_n1 = x_n2·x_n2⁻¹": (Product(_inv(x(n, 1)), x(n, 1)), _bb(x(n, 2)), (f"{n} = 1", f"{n} = 2")),
        # other negative exponents have the same condition
        "x_n1²·x_n1⁻²·x_n2³·x_n2⁻³ = 1": (
            Product(Power(x(n, 1), Integer(2)), _inv(x(n, 1), -2), Power(x(n, 2), Integer(3)), _inv(x(n, 2), -3)),
            _ONE, (f"{n} = 1", f"{n} = 2")),
        # ONE power whose base is zero at both members: x_n1·x_n2 is 0·x_12 at n = 1 and x_21·0 at n = 2
        "(x_n1·x_n2)·(x_n1·x_n2)⁻¹ = 1": (_bb(Product(x(n, 1), x(n, 2))), _ONE, (f"{n} = 1", f"{n} = 2")),
        # rank 3: three conditions, one fails at each of n = 1, 2, 3
        "rank 3: x_n1, x_n2, x_n3": (
            Product(_bb(x3(n, 1)), _bb(x3(n, 2)), _bb(x3(n, 3))), _ONE, (f"{n} = 1", f"{n} = 2", f"{n} = 3")),
        "rank 3: Σ_{b∈e3} x_nb·x_nb⁻¹ = Σ 1": (
            _sum(b, _E3, _bb(x3(n, b))), _sum(b, _E3, _ONE), (f"{n} = 1", f"{n} = 2", f"{n} = 3")),
        # two free names: whatever m, x_n1 fails at n = 1 and x_n2 at n = 2
        "two names: x_nm, x_n1, x_n2": (
            Product(_bb(x(n, m)), _bb(x(n, 1)), _bb(x(n, 2))), _ONE,
            (f"{n} = 1, {m} = 1", f"{n} = 1, {m} = 2", f"{n} = 2, {m} = 1", f"{n} = 2, {m} = 2")),
        # two free names, read as a PAIR: x_n1 needs n = 2, x_m1 needs m = 2, and then x_nm is x_22 = 0. No
        # name alone decides it
        "two names: x_n1, x_m1, x_nm": (
            Product(_bb(x(n, 1)), _bb(x(m, 1)), _bb(x(n, m))), _ONE,
            (f"{n} = 1, {m} = 1", f"{n} = 1, {m} = 2", f"{n} = 2, {m} = 1", f"{n} = 2, {m} = 2")),
        # a δ carries the name too: its range is the γ's frame. n = 1: x_11 = 0; n = 2: δ^1_2 = 0
        "δ^1_n·(δ^1_n)⁻¹·x_n1·x_n1⁻¹ = 1": (
            Product(_bb(d(1, n)), _bb(x(n, 1))), _ONE, (f"{n} = 1", f"{n} = 2")),
    }


def _kept(x, x3, n, m, b):
    """Goals with a value of the free names at which every power stands: ``tag -> (lhs, rhs, the "nonzero"
    records of the closed result)``. Their verdict is the one they had."""
    d = kronecker_delta
    return {
        # the only member of the sum is b = 2: one power x_n2⁻¹, defined at n = 1
        "Σ_{b∈(2)} x_nb·x_nb⁻¹ = Σ 1": (_sum(b, (2,), _bb(x(n, b))), _sum(b, (2,), _ONE), 1),
        # rank 3: n = 3 lets both stand (x_31, x_32)
        "rank 3: x_n1, x_n2": (Product(_bb(x3(n, 1)), _bb(x3(n, 2))), _ONE, 2),
        "rank 3: Σ_{b∈(1,2)} x_nb·x_nb⁻¹ = Σ 1": (_sum(b, (1, 2), _bb(x3(n, b))), _sum(b, (1, 2), _ONE), 2),
        # two names, one power: n = 1, m = 2 lets it stand
        "two names: x_nm": (_bb(x(n, m)), _ONE, 1),
        # two names that share no power: n = 2 for the first, m = 1 for the second
        "two names: x_n1, x_m2": (Product(_bb(x(n, 1)), _bb(x(m, 2))), _ONE, 2),
        # rank 3: n = 2, m = 3 lets x_21, x_31, x_23 stand (on rank 2 the same goal is refused)
        "rank 3, two names: x_n1, x_m1, x_nm": (
            Product(_bb(x3(n, 1)), _bb(x3(m, 1)), _bb(x3(n, m))), _ONE, 3),
        # n = 2: δ^2_2 is 1 and x_21 stands
        "δ^2_n·(δ^2_n)⁻¹·x_n1·x_n1⁻¹ = 1": (Product(_bb(d(2, n)), _bb(x(n, 1))), _ONE, 2),
        # no free name at all: a closed power is one object, with its own condition
        "x_12·x_12⁻¹ = 1": (_bb(x(1, 2)), _ONE, 1),
    }


_REFUSED_TAGS = tuple(_refused(ATOMS["γ"](_E2), ATOMS["γ"](_E3), "n", "m", "b"))
_KEPT_TAGS = tuple(_kept(ATOMS["γ"](_E2), ATOMS["γ"](_E3), "n", "m", "b"))
#: the targets run under two name sets: the plain one and ``kedi`` (the smallest forms above run under all five)
_TWO = (NAMES[0], NAMES[2])


@pytest.mark.parametrize("names", _TWO, ids=("nmb", "kedi"))
@pytest.mark.parametrize("atom", tuple(ATOMS))
@pytest.mark.parametrize("tag", _REFUSED_TAGS)
def test_conditions_that_hold_together_for_no_value_refuse_the_goal(tag, atom, names):
    lhs, rhs, members = _refused(ATOMS[atom](_E2), ATOMS[atom](_E3), *names)[tag]
    _assert_invalid(lhs, rhs, members[:4])  # the reason names the first four members and counts the rest


@pytest.mark.parametrize("names", _TWO, ids=("nmb", "kedi"))
@pytest.mark.parametrize("atom", tuple(ATOMS))
@pytest.mark.parametrize("tag", _KEPT_TAGS)
def test_conditions_some_value_satisfies_keep_the_verdict(tag, atom, names):
    lhs, rhs, records = _kept(ATOMS[atom](_E2), ATOMS[atom](_E3), *names)[tag]
    for key, res in _results(lhs, rhs).items():
        assert res.status != "INVALID", (key, res.reason)
        assert not _untested(res), (key, res.requires)
    res = prove(lhs, rhs, engine=tangent_engine(registry=_REG), registry=_REG)
    assert res.status == "CLOSED" and len(_nonzero(res)) == records, (res.status, res.reason, _nonzero(res))


def test_the_same_condition_written_twice_is_one_condition():
    # x_nm and x_mn are zero at the same members (n = m): n = 1, m = 2 lets both stand
    for atom in ATOMS:
        x = ATOMS[atom](_E2)
        for n, m, _b in NAMES:
            for key, res in _results(Product(_bb(x(n, m)), _bb(x(m, n))), _ONE).items():
                assert res.status == "CLOSED" and _nonzero(res) and not _untested(res), (atom, n, key, res.reason)


@pytest.mark.parametrize("tag", _REFUSED_TAGS + _KEPT_TAGS)
def test_the_verdict_reads_no_name(tag):
    # one verdict per path under the five name sets, the two free names in either text order
    table = _refused if tag in _REFUSED_TAGS else _kept
    seen = set()
    for names in NAMES:
        lhs, rhs, _ = table(ATOMS["γ"](_E2), ATOMS["γ"](_E3), *names)[tag]
        seen.add(tuple(sorted((key, res.status) for key, res in _results(lhs, rhs).items())))
    assert len(seen) == 1, seen


# ---------------------------------------------------------------------------- a range that is not read


def test_a_frame_of_undeclared_rank_keeps_the_verdict_and_says_so():
    # on a frame whose rank is not declared n may be 3: γ^1_31 and γ^1_32 both stand. Nothing is refused; the
    # two records stay, and a third says they were not read together, and why
    for n, _m, _b in NAMES:
        x = ATOMS["γ"](_EN)
        lhs = Product(_bb(x(n, 1)), _bb(x(n, 2)))
        _assert_conditional(lhs, _ONE, records=2, untested=1)
        res = prove(lhs, _ONE, engine=tangent_engine(registry=_REG), registry=_REG)
        (note,) = _untested(res)
        assert f"for some value of {n}: not tested (the range of {n} is not known: " in note, note
        assert "declares no rank" in note and "nonzero" not in note, note
        # one condition alone needs no such record
        _assert_conditional(_bb(x(n, 1)), _ONE, records=1)


def test_a_name_only_a_delta_carries_has_no_range_here():
    # δ^1_n ≠ 0 needs n = 1 and δ^2_n ≠ 0 needs n = 2: no n. A δ states no frame, so the range of n is not known
    # here and the verdict stays (the δ object is another round's); the record says the set was not read
    for n, _m, _b in NAMES:
        lhs = Product(_bb(kronecker_delta(1, n)), _bb(kronecker_delta(2, n)))
        _assert_conditional(lhs, _ONE, records=2, untested=1)
        (note,) = _untested(prove(lhs, _ONE, engine=tangent_engine(registry=_REG), registry=_REG))
        assert "no object of a frame carries it" in note, note


def test_more_members_than_the_budget_keeps_the_verdict_and_says_so():
    # rank 9, two names: 81 members, more than the 64 the member judgment reads (the budget of a power under
    # binders). The goal is the pair form refused on rank 2; here n = 2, m = 3 satisfies it anyway
    assert pd.INSTANCE_BUDGET == 64
    x = ATOMS["γ"](_E9)
    for n, m, _b in NAMES[:2]:
        lhs = Product(_bb(x(n, 1)), _bb(x(m, 1)), _bb(x(n, m)))
        res = prove(lhs, _ONE, engine=tangent_engine(registry=_REG), registry=_REG)
        assert res.status == "CLOSED" and len(_nonzero(res)) == 3, (res.status, res.reason)
        (note,) = _untested(res)
        assert "take 81 values together, more than the 64 that are read" in note, note


def test_the_budget_is_the_member_judgments(monkeypatch):
    # the same budget constant: with a budget of 3 the rank-2 pair form (4 members) is not read, with 4 it is
    x = ATOMS["γ"](_E2)
    powers = (_inv(x("n", 1)), _inv(x("m", 1)), _inv(x("n", "m")))
    monkeypatch.setattr(pd, "INSTANCE_BUDGET", 3)
    (found,) = pd.conditions_together(powers, _REG, mode=FULL)
    assert not found.refuted and "take 4 values together, more than the 3 that are read" in found.untested
    monkeypatch.setattr(pd, "INSTANCE_BUDGET", 4)
    (found,) = pd.conditions_together(powers, _REG, mode=FULL)
    assert found.refuted and len(found.witnesses) == 4


# ------------------------------------------------------------------------------ the proving engine's zero


@pytest.mark.parametrize("names", NAMES, ids=_IDS)
def test_a_callers_rule_counts_where_its_engine_proves_the_goal(names):
    # the caller's atom kedi_ab exists on the diagonal, and a rule of the engine states kedi_aa = 0. With the
    # rule the two conditions hold together for no n (kedi_11 at n = 1, kedi_22 at n = 2) and the refusal states
    # the rule it rests on; without it nothing shows a zero and the two records stand
    n = names[0]
    lhs = Product(_bb(KediAtom(_E2, n, 1)), _bb(KediAtom(_E2, n, 2)))
    knowing = _engines(KediDiagonalVanishes)
    _assert_invalid(lhs, _ONE, (f"{n} = 1", f"{n} = 2"), knowing)
    for key, res in _results(lhs, _ONE, knowing).items():
        assert "the engine proving the goal proves it zero" in res.reason, (key, res.reason)
        assert any("caller: kedi_aa = 0" in a.name for a in res.requires), (key, res.requires)
    _assert_conditional(lhs, _ONE, records=2)
    # one condition: n = 2 lets kedi_21 stand, with or without the rule
    _assert_conditional(_bb(KediAtom(_E2, n, 1)), _ONE, records=1, engines=knowing)


@pytest.mark.parametrize("names", NAMES, ids=_IDS)
def test_one_condition_is_refused_when_no_member_is_left(names):
    # rank 2 and the caller's rule γ^1_12 = 0: γ^1_n1 is 0 at n = 1 by its labels and −γ^1_12 = 0 at n = 2 by the
    # rule. ONE condition, and no value of n satisfies it
    n = names[0]
    lhs = _bb(anholonomy_coefficient(_E2, 1, n, 1))
    _assert_invalid(lhs, _ONE, (f"{n} = 1", f"{n} = 2"), _engines(Gamma112Vanishes))
    _assert_conditional(lhs, _ONE, records=1)
    # rank 1: n = 1 is the only member, and γ^1_11 is the value 0 there
    _assert_invalid(_bb(anholonomy_coefficient(_E1, 1, n, 1)), _ONE, (f"{n} = 1",))


# ------------------------------------------------------------------------------------ the kernel judgment


def test_the_judgment_names_the_power_that_falls_at_each_member():
    x = ATOMS["γ"](_E2)
    first, second = _inv(x("n", 1)), _inv(x("n", 2))
    (found,) = pd.conditions_together((first, second), _REG, mode=FULL)
    assert found.refuted and found.names == ("n",) and found.powers == (first, second)
    assert [(at, power) for at, power, _member, _verdict, _why in found.witnesses] == [
        ((("n", "1"),), first), ((("n", "2"),), second)]
    for _at, _power, member, verdict, why in found.witnesses:
        assert member == _inv(_ZERO) and verdict.status is Status.UNDEFINED and why is None
    # a power met twice is one condition; a power with no free name is not read; one condition alone stands
    assert pd.conditions_together((first, first, _inv(_F), _inv(x(1, 2))), _REG, mode=FULL) == ()
    # groups share names: the two powers in n are refuted, the power in m is another group (and stands)
    (found,) = pd.conditions_together((first, _inv(x("m", 1)), second), _REG, mode=FULL)
    assert found.refuted and found.powers == (first, second)


def test_the_judgment_reads_the_frames_that_carry_the_name():
    # n labels objects of two frames, of rank 2 and rank 3: its values are the positions of both, 1 and 2
    two, three = ATOMS["γ"](_E2), ATOMS["γ"](_E3)
    (found,) = pd.conditions_together((_inv(two("n", 1)), _inv(three("n", 2))), _REG, mode=FULL)
    assert found.refuted and [at for at, *_ in found.witnesses] == [(("n", "1"),), (("n", "2"),)]
    # on the frame of rank 3 alone n = 3 is left
    assert pd.conditions_together((_inv(three("n", 1)), _inv(three("n", 2))), _REG, mode=FULL) == ()
    # a frame of undeclared rank bounds nothing: with the frame of rank 2 beside it the positions are 1 and 2
    free = ATOMS["γ"](_EN)
    (found,) = pd.conditions_together((_inv(free("n", 1)), _inv(two("n", 2))), _REG, mode=FULL)
    assert found.refuted
    (found,) = pd.conditions_together((_inv(free("n", 1)), _inv(free("n", 2))), _REG, mode=FULL)
    assert not found.refuted and "declares no rank" in found.untested


def test_a_name_bound_inside_a_power_is_not_the_free_name():
    # the base Σ_{n∈e2} γ^1_n1 binds n: the power carries no free name, and is in no set
    x = ATOMS["γ"](_E2)
    bound = _inv(_sum("n", _E2, x("n", 1)))
    assert pd.conditions_together((bound, _inv(x("n", 2))), _REG, mode=FULL) == ()
    # the free n of the second power alone is read: on rank 1 it has one member, where γ^1_11 is 0
    (found,) = pd.conditions_together((bound, _inv(ATOMS["γ"](_E1)("n", 1))), _REG, mode=FULL)
    assert found.refuted and len(found.powers) == 1


def test_only_a_shown_zero_refutes():
    # the engine's zero query is asked of a member the library leaves conditional; with no query, and with one
    # that shows nothing, kedi_11 and kedi_22 are symbols that may be nonzero
    powers = (_inv(KediAtom(_E2, "n", 1)), _inv(KediAtom(_E2, "n", 2)))
    assert pd.conditions_together(powers, _REG, mode=FULL) == ()
    assert pd.conditions_together(powers, _REG, mode=FULL, zero_by_engine=lambda member: None) == ()
    asked = []

    def diagonal(member):
        asked.append(member)
        first, second = member.base.index_names
        return "shown zero" if first == second else None

    (found,) = pd.conditions_together(powers, _REG, mode=FULL, zero_by_engine=diagonal)
    assert found.refuted and [why for *_, why in found.witnesses] == ["shown zero", "shown zero"]
    # every member the library leaves conditional is asked, in the order of the powers, until one falls
    assert asked == [_inv(KediAtom(_E2, 1, 1)), _inv(KediAtom(_E2, 2, 1)), _inv(KediAtom(_E2, 2, 2))]
