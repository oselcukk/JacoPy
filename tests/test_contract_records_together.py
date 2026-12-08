"""The conditions a RESULT carries are read together (K-SAG F26 round 10h; Oğuzhan's decision of 2026-12-08).

Round 10g reads the goal's own powers together at the gate. A condition can also be BORN in the chain: with a
caller's rule ``ia_ab := (x_ab)⁻¹`` the goal ``ia_n1·x_n1·ia_n2·x_n2 = 1`` holds no inverse, and the chain that
opens the rule rests on "x_n1 is nonzero" and "x_n2 is nonzero" — on a frame of rank 2 no ``n`` satisfies both
(``x_aa`` is the value 0). Or it is INHERITED: a theorem ``u_n1 = 1`` proved under "x_n1 is nonzero" is cited,
and the condition reaches the result as the cited record. Before this round both closed, the records side by
side.

* The kernel reads the records of the result together, as the gate reads the goal's: a set no value of the
  names it shares satisfies makes the result INVALID.
* A record is read only when it is a condition on a PARAMETER of the result — by structure: its names are free
  in the goal, no binder of the goal or of an object of the chain binds one of them, and a record only a cited
  theorem carries has its names free in the cited statement. Never by the text of a name.
* The condition of a theorem cited UNDER a sum is about the bound variable, also when the goal has a free index
  of the same name: the result does not close on it, whatever the free index is called.
* A set that was not read is recorded, once, and its record is the same under every naming.
* Reading a member leaves no record about the member in the result.
"""

from __future__ import annotations

import re
from typing import Any, Tuple

import pytest

import jacopy
import jacopy.packages.metric_affine as MA
from jacopy.central.objects import functions
from jacopy.central.objects.bundle import TangentBundle
from jacopy.central.objects.frame import Frame, FrameIndex, frame, frame_index_str, substituted_index_names
from jacopy.central.tangent.anholonomy import anholonomy_coefficient
from jacopy.central.tangent.tangent_expansion import tangent_engine
from jacopy.core.expr import Atom, Expr, Integer, Power, Product, Sum
from jacopy.core.indexed_sum import IndexedSum
from jacopy.core.registry import PropertyRegistry
from jacopy.core.symbolic_degree import Degree
from jacopy.packages.poisson.core import poisson_structure
from jacopy.packages.poisson.tilde import tilde_anholonomy_coefficient
from jacopy.proof import certify
from jacopy.proof import result as result_mod
from jacopy.proof.expansion import Definition, default_engine
from jacopy.proof.result import Goal, prove
from jacopy.proof.strategies import ExpandAndSimplify
from jacopy.proof.theorems import Theorem, TheoremDefinition
from jacopy.proof.verifier import show_equal

_REG = PropertyRegistry()
_F, _H = functions("f h", registry=_REG)
_ONE = Integer(1)
_P = poisson_structure()
_E1, _E2, _E3 = (frame("e", bundle=TangentBundle(dim=k)) for k in (1, 2, 3))
_EN = frame("e")  # the rank is not declared
ENGINES = {
    "tangent": lambda: tangent_engine(registry=_REG),
    "metric_affine": lambda: MA.metric_affine_engine(registry=_REG),
    "default": lambda: default_engine(registry=_REG),
}
#: the paths that return a result (``certify`` of the expanding strategy's chain and ``show_equal`` may raise)
METHODS = {"prove": {}, "search": {"method": "search", "prefer": "shortest"}, "eas": {"method": ExpandAndSimplify()}}
#: five name sets (the free name, a second name): the second swaps the text order of the first, the third is
#: ``kedi``
NAMES = (("n", "m"), ("m", "n"), ("kedi", "kopek"), ("ω", "λ"), ("pi2", "omikron"))
_IDS = ("nm", "mn", "kedi", "greek", "long")
_TWO = (NAMES[0], NAMES[2])


# ----------------------------------------------------------------------------------------- a caller's atoms


class _Component(Atom):
    """A caller's two-index component on a frame: no class of the library, no rule of an engine knows it."""

    __slots__ = ("_frame_name", "_first", "_second", "_bundle", "_index_base")
    word = "?"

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
        return f"{self.word}_{self._first},{self._second}"

    @property
    def index_names(self) -> Tuple[str, ...]:
        return (self._first, self._second)

    def own_frame(self):
        return Frame(self._frame_name, bundle=self._bundle, index_base=self._index_base)

    def substitute_atom(self, dummy: Expr, target: Expr) -> Expr:
        if self == dummy:
            return target
        renamed = substituted_index_names(self.index_names, dummy, target)
        if renamed is None:
            return self
        return type(self)(self.own_frame(), renamed[0], renamed[1])


class Kedi(_Component):
    """``kedi_ab`` with the diagonal declared zero by the class: ``kedi_aa`` is the value 0."""

    __slots__ = ()
    word = "kedi"

    def __new__(cls, fr=None, first=None, second=None):
        if first is not None and second is not None and frame_index_str(first) == frame_index_str(second):
            return Integer(0)
        return super().__new__(cls)


#: the atoms: ``x(frame, a, b)`` is zero exactly when ``a`` and ``b`` are one label
ATOMS = {
    "γ": lambda fr, a, b: anholonomy_coefficient(fr, 1, a, b),
    "γ̃": lambda fr, a, b: tilde_anholonomy_coefficient(_P, fr, a, b, 1),
    "kedi": lambda fr, a, b: Kedi(fr, a, b),
}
#: per atom: the caller's inverse ``ix_ab := (x_ab)⁻¹`` and unit ``u_ab := (x_ab)⁻¹·x_ab``, each an atom with a
#: rule of the engine that states it
INVERSE, UNIT, RULES = {}, {}, {}


def _declare(atom):
    inverse = type(f"Inverse_{len(INVERSE)}", (_Component,), {"__slots__": (), "word": "ix"})
    unit = type(f"Unit_{len(UNIT)}", (_Component,), {"__slots__": (), "word": "u"})

    class InverseRule(Definition):
        name = f"caller: ix_ab = ({atom}_ab)^-1"
        role = "definition"
        anchor = inverse

        def matches(self, expr):
            return type(expr) is inverse

        def rewrite(self, expr):
            return _inv(ATOMS[atom](expr.own_frame(), *expr.index_names))

    class UnitRule(Definition):
        name = f"caller: u_ab = ({atom}_ab)^-1 {atom}_ab"
        role = "definition"
        anchor = unit

        def matches(self, expr):
            return type(expr) is unit

        def rewrite(self, expr):
            base = ATOMS[atom](expr.own_frame(), *expr.index_names)
            return Product(_inv(base), base)

    INVERSE[atom], UNIT[atom], RULES[atom] = inverse, unit, (InverseRule, UnitRule)


# ------------------------------------------------------------------------------------------------ helpers


def _sum(label, rng, body):
    return IndexedSum(FrameIndex(label), rng, body)


def _inv(b):
    return Power(b, Integer(-1))


def _bb(b):
    """``b·b⁻¹``."""
    return Product(b, _inv(b))


for _atom in ATOMS:
    _declare(_atom)
_THEOREMS: dict = {}


def _unit_theorem(atom, fr, a, b):
    """The theorem ``u_ab = 1`` (the caller's unit on ``fr``), proved with the caller's rule: its record states
    "x_ab is nonzero", and its statement does not show the power."""
    key = (atom, fr.describe(), str(a), str(b))
    if key not in _THEOREMS:
        eng = tangent_engine(registry=_REG)
        eng.register(RULES[atom][1]())
        own = prove(UNIT[atom](fr, a, b), _ONE, engine=eng, registry=_REG)
        assert own.status == "CLOSED", (own.status, own.reason)
        _THEOREMS[key] = Theorem(f"unit_{len(_THEOREMS)}", "u_ab = 1", UNIT[atom](fr, a, b), _ONE,
                                 own.chain).with_structural_requires(registry=_REG)
    return _THEOREMS[key]


def _engines(atom, cites=(), rule_first=False):
    """The three engines with the caller's rules of ``atom``; the theorems of ``cites`` (``(frame, a, b)``) are
    registered BEFORE the rules, so the engine cites them, or after them with ``rule_first`` (it opens the rule)."""
    def build(make):
        def engine():
            eng = make()
            theorems = [TheoremDefinition(_unit_theorem(atom, *c)) for c in cites]
            rules = [rule() for rule in RULES[atom]]
            for item in (rules + theorems) if rule_first else (theorems + rules):
                eng.register(item)
            return eng
        return engine
    return {name: build(make) for name, make in ENGINES.items()}


def _results(lhs, rhs, engines):
    return {f"{en}:{p}": prove(lhs, rhs, engine=make(), registry=_REG, **kw)
            for en, make in engines.items() for p, kw in METHODS.items()}


def _raising_paths_closed(lhs, rhs, engines):
    """``engine:path`` for ``certify`` (of the expanding strategy's chain) and ``show_equal`` where they close."""
    out = []
    for en, make in engines.items():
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


def _assert_refused(lhs, rhs, engines, members):
    """Every path refuses ``lhs = rhs``: the proof rests on conditions no value satisfies, and the reason names
    every member of ``members`` (``"n = 1"`` …)."""
    for key, res in _results(lhs, rhs, engines).items():
        assert res.status == "INVALID", (key, res.status, res.reason)
        assert "for no value of" in res.reason, (key, res.reason)
        for member in members:
            assert f"at {member}, " in res.reason, (key, member, res.reason)
    assert _raising_paths_closed(lhs, rhs, engines) == []


def _assert_closed(lhs, rhs, engines, records):
    """Every path closes ``lhs = rhs`` under exactly ``records`` "nonzero" records; no set is left unread."""
    for key, res in _results(lhs, rhs, engines).items():
        assert res.status == "CLOSED", (key, res.status, res.reason)
        assert len(_nonzero(res)) == records, (key, _nonzero(res))
        assert not _untested(res) and not res.closes_if, (key, [a.name for a in res.requires])
    assert len(_raising_paths_closed(lhs, rhs, engines)) == 2 * len(engines)


def _statuses(lhs, rhs, engines):
    return tuple(sorted((key, res.status, bool(res.closes_if)) for key, res in _results(lhs, rhs, engines).items()))


# ------------------------------------------------------------------------------- conditions born in the chain


def _chain_refused(atom, n, m):
    """Goals with NO power of their own whose chain rests on conditions no value satisfies: ``tag -> (lhs, rhs,
    members)``. ``U(a, b)`` is the chain-born unit ``ix_ab·x_ab``."""
    x = lambda a, b, fr=_E2: ATOMS[atom](fr, a, b)  # noqa: E731
    ix = lambda a, b, fr=_E2: INVERSE[atom](fr, a, b)  # noqa: E731
    U = lambda a, b, fr=_E2: Product(ix(a, b, fr), x(a, b, fr))  # noqa: E731,N806
    return {
        # x_n1 is 0 at n = 1 and x_n2 at n = 2 (rank 2)
        "ix_n1·x_n1·ix_n2·x_n2 = 1": (Product(U(n, 1), U(n, 2)), _ONE, (f"{n} = 1", f"{n} = 2")),
        # rank 3: one of the three falls at each of n = 1, 2, 3
        "rank 3: ix_n1, ix_n2, ix_n3": (
            Product(U(n, 1, _E3), U(n, 2, _E3), U(n, 3, _E3)), _ONE, (f"{n} = 1", f"{n} = 2", f"{n} = 3")),
        # one condition is born in the chain, the other is the goal's own power
        "ix_n1·x_n1·x_n2·x_n2⁻¹ = 1": (Product(U(n, 1), _bb(x(n, 2))), _ONE, (f"{n} = 1", f"{n} = 2")),
        # the two conditions are born on the two sides
        "ix_n1·x_n1 = ix_n2·x_n2": (U(n, 1), U(n, 2), (f"{n} = 1", f"{n} = 2")),
        # as summands
        "ix_n1·x_n1 + ix_n2·x_n2 = 2": (Sum(U(n, 1), U(n, 2)), Integer(2), (f"{n} = 1", f"{n} = 2")),
        # two names, read as a pair: x_n1 needs n = 2, x_m1 needs m = 2, and then x_nm is x_22 = 0
        "two names: ix_nm, ix_n1, ix_m1": (
            Product(U(n, m), U(n, 1), U(m, 1)), _ONE,
            (f"{n} = 1, {m} = 1", f"{n} = 1, {m} = 2", f"{n} = 2, {m} = 1", f"{n} = 2, {m} = 2")),
    }


def _chain_kept(atom, n, m):
    """Goals whose chain-born conditions hold together for some value: ``tag -> (lhs, rhs, "nonzero" records)``."""
    x = lambda a, b, fr=_E2: ATOMS[atom](fr, a, b)  # noqa: E731
    ix = lambda a, b, fr=_E2: INVERSE[atom](fr, a, b)  # noqa: E731
    U = lambda a, b, fr=_E2: Product(ix(a, b, fr), x(a, b, fr))  # noqa: E731,N806
    return {
        "ix_n1·x_n1 = 1": (U(n, 1), _ONE, 1),  # n = 2
        "rank 3: ix_n1, ix_n2": (Product(U(n, 1, _E3), U(n, 2, _E3)), _ONE, 2),  # n = 3
        "ix_n1, ix_m2": (Product(U(n, 1), U(m, 2)), _ONE, 2),  # n = 2, m = 1
        "ix_n1·x_n1·x_1n·x_1n⁻¹ = 1": (Product(U(n, 1), _bb(x(1, n))), _ONE, 2),  # n = 2: x_21 and x_12
        "ix_n1·x_n1 = ix_1n·x_1n": (U(n, 1), U(1, n), 2),  # n = 2
    }


_CHAIN_REFUSED = tuple(_chain_refused("γ", "n", "m"))
_CHAIN_KEPT = tuple(_chain_kept("γ", "n", "m"))


@pytest.mark.parametrize("names", NAMES, ids=_IDS)
@pytest.mark.parametrize("atom", tuple(ATOMS))
def test_two_conditions_born_in_the_chain_that_no_value_satisfies_refuse_the_goal(atom, names):
    lhs, rhs, members = _chain_refused(atom, *names)["ix_n1·x_n1·ix_n2·x_n2 = 1"]
    engines = _engines(atom)
    _assert_refused(lhs, rhs, engines, members)
    res = prove(lhs, rhs, engine=engines["tangent"](), registry=_REG)
    # the conditions are the chain's, not the goal's: the goal holds no power
    assert res.reason.startswith("the proof rests on "), res.reason
    assert not _nonzero(res), res.requires


@pytest.mark.parametrize("names", _TWO, ids=("nm", "kedi"))
@pytest.mark.parametrize("atom", tuple(ATOMS))
@pytest.mark.parametrize("tag", _CHAIN_REFUSED)
def test_conditions_born_in_the_chain_that_hold_for_no_value_refuse_the_goal(tag, atom, names):
    lhs, rhs, members = _chain_refused(atom, *names)[tag]
    _assert_refused(lhs, rhs, _engines(atom), members)


@pytest.mark.parametrize("names", _TWO, ids=("nm", "kedi"))
@pytest.mark.parametrize("atom", tuple(ATOMS))
@pytest.mark.parametrize("tag", _CHAIN_KEPT)
def test_conditions_born_in_the_chain_some_value_satisfies_stay_the_callers(tag, atom, names):
    lhs, rhs, records = _chain_kept(atom, *names)[tag]
    _assert_closed(lhs, rhs, _engines(atom), records)


@pytest.mark.parametrize("names", _TWO, ids=("nm", "kedi"))
@pytest.mark.parametrize("atom", tuple(ATOMS))
def test_one_condition_born_in_the_chain_that_no_member_satisfies(atom, names):
    # rank 1: n = 1 is the only member, and x_11 is the value 0. ONE condition, born where the rule is opened:
    # the chain that opens it rests on no object, and no path closes the goal
    n = names[0]
    lhs = Product(INVERSE[atom](_E1, n, 1), ATOMS[atom](_E1, n, 1))
    engines = _engines(atom)
    for key, res in _results(lhs, _ONE, engines).items():
        assert res.status in ("INVALID", "RESIDUAL") and not res.closes_if, (key, res.status, res.reason)
    assert _raising_paths_closed(lhs, _ONE, engines) == []
    res = prove(lhs, _ONE, engine=engines["tangent"](), registry=_REG)
    assert res.status == "INVALID" and f"for no value of {n}: at {n} = 1, " in res.reason, (res.status, res.reason)


@pytest.mark.parametrize("tag", _CHAIN_REFUSED + _CHAIN_KEPT)
def test_the_verdict_on_chain_conditions_reads_no_name(tag):
    table = _chain_refused if tag in _CHAIN_REFUSED else _chain_kept
    seen = set()
    for names in NAMES:
        lhs, rhs, _ = table("γ", *names)[tag]
        seen.add(tuple((key, status) for key, status, _c in _statuses(lhs, rhs, _engines("γ"))))
    assert len(seen) == 1, seen


# -------------------------------------------------------------------- conditions inherited from a cited theorem


def _cited_goals(atom, n, m):
    """``tag -> (lhs, rhs, the cited theorems, members or None)``: ``members`` names the members of a refused
    goal; ``None`` marks a goal some value satisfies."""
    x = lambda a, b, fr=_E2: ATOMS[atom](fr, a, b)  # noqa: E731
    u = lambda a, b, fr=_E2: UNIT[atom](fr, a, b)  # noqa: E731
    both = (f"{n} = 1", f"{n} = 2")
    return {
        # the cited condition "x_n1 is nonzero" and the goal's own "x_n2 is nonzero": no n
        "u_n1·x_n2·x_n2⁻¹ = 1": (Product(u(n, 1), _bb(x(n, 2))), _ONE, ((_E2, n, 1),), both),
        # both conditions are inherited
        "u_n1·u_n2 = 1": (Product(u(n, 1), u(n, 2)), _ONE, ((_E2, n, 1), (_E2, n, 2)), both),
        "u_n1 + u_n2 = 2": (Sum(u(n, 1), u(n, 2)), Integer(2), ((_E2, n, 1), (_E2, n, 2)), both),
        "rank 3: u_n1·u_n2·u_n3 = 1": (
            Product(u(n, 1, _E3), u(n, 2, _E3), u(n, 3, _E3)), _ONE, ((_E3, n, 1), (_E3, n, 2), (_E3, n, 3)),
            (f"{n} = 1", f"{n} = 2", f"{n} = 3")),
        # some value satisfies them: n = 2 (x_21, x_12); n = 2, m = 1; rank 3, n = 3
        "u_n1·x_1n·x_1n⁻¹ = 1": (Product(u(n, 1), _bb(x(1, n))), _ONE, ((_E2, n, 1),), None),
        "u_n1·u_m2 = 1": (Product(u(n, 1), u(m, 2)), _ONE, ((_E2, n, 1), (_E2, m, 2)), None),
        "rank 3: u_n1·u_n2 = 1": (Product(u(n, 1, _E3), u(n, 2, _E3)), _ONE, ((_E3, n, 1), (_E3, n, 2)), None),
    }


_CITED = tuple(_cited_goals("γ", "n", "m"))


@pytest.mark.parametrize("names", _TWO, ids=("nm", "kedi"))
@pytest.mark.parametrize("atom", tuple(ATOMS))
@pytest.mark.parametrize("tag", _CITED)
def test_conditions_inherited_from_cited_theorems_are_read_with_the_others(tag, atom, names):
    lhs, rhs, cites, members = _cited_goals(atom, *names)[tag]
    engines = _engines(atom, cites)
    if members is None:
        for key, res in _results(lhs, rhs, engines).items():
            assert res.status == "CLOSED" and _nonzero(res) and not _untested(res), (key, res.status, res.reason)
    else:
        _assert_refused(lhs, rhs, engines, members)


@pytest.mark.parametrize("atom", tuple(ATOMS))
def test_the_verdict_does_not_depend_on_which_of_rule_and_theorem_is_registered_first(atom):
    # registered first, the theorem is cited and the condition is inherited; registered after the rule, the rule
    # is opened and the same condition is born in the chain. One verdict
    lhs, rhs, cites, _members = _cited_goals(atom, "n", "m")["u_n1·x_n2·x_n2⁻¹ = 1"]
    cited = _results(lhs, rhs, _engines(atom, cites))
    assert any(res.theorems_cited or res.status == "INVALID" for res in cited.values())
    opened = _results(lhs, rhs, _engines(atom, cites, rule_first=True))
    assert {res.status for res in cited.values()} == {res.status for res in opened.values()} == {"INVALID"}
    # and the citation is what the first engine does where the goal closes
    kept = _cited_goals(atom, "n", "m")["u_n1·x_1n·x_1n⁻¹ = 1"]
    assert prove(kept[0], kept[1], engine=_engines(atom, kept[2])["tangent"](), registry=_REG).theorems_cited


def test_a_condition_inherited_through_two_citations_is_read():
    # T2: h·u_n1 = h cites T1: u_n1 = 1; the goal cites T2. The condition of T1 reaches it through T2
    x = lambda a, b: ATOMS["γ"](_E2, a, b)  # noqa: E731
    u = UNIT["γ"]
    first = _unit_theorem("γ", _E2, "n", 1)

    def engine(*theorems):
        eng = tangent_engine(registry=_REG)
        for item in [TheoremDefinition(t) for t in theorems] + [rule() for rule in RULES["γ"]]:
            eng.register(item)
        return eng

    own = prove(Product(_H, u(_E2, "n", 1)), _H, engine=engine(first), registry=_REG)
    assert own.status == "CLOSED" and own.theorems_cited
    second = Theorem("h_unit", "h u_n1 = h", Product(_H, u(_E2, "n", 1)), _H,
                     own.chain).with_structural_requires(registry=_REG)
    res = prove(Product(_H, u(_E2, "n", 1), _bb(x("n", 2))), _H, engine=engine(second, first), registry=_REG)
    assert res.status == "INVALID" and "for no value of n" in res.reason, (res.status, res.reason)
    res = prove(Product(_H, u(_E2, "n", 1), _bb(x(1, "n"))), _H, engine=engine(second, first), registry=_REG)
    assert res.status == "CLOSED" and res.theorems_cited and len(_nonzero(res)) == 2, (res.status, res.reason)


# ------------------------------------------------------------------ a citation under a sum: the bound variable


def _under_a_sum(atom, bound, free):
    """A theorem cited under ``Σ_bound``, in a goal with the free index ``free`` — the same text as ``bound`` or
    another: ``tag -> (lhs, rhs, the cited theorems, closes)``."""
    x = lambda a, b: ATOMS[atom](_E2, a, b)  # noqa: E731
    u = lambda a, b: UNIT[atom](_E2, a, b)  # noqa: E731
    one = lambda rng: _sum(bound, rng, _ONE)  # noqa: E731
    cited = lambda rng: _sum(bound, rng, u(bound, 1))  # noqa: E731
    own = _bb(x(free, 2))
    return {
        # free: x_free,2 stands at free = 1; the only member is bound = 2, where x_21 is no zero. The cited
        # condition is about the bound variable, judged at no standing: the result closes only under it
        "own power, member 2": (Product(own, cited((2,))), Product(own, one((2,))), ((_E2, bound, 1),), False),
        # the member bound = 1 is u_11 = (x_11)⁻¹·x_11, no object
        "own power, whole frame": (Product(own, cited(_E2)), Product(own, one(_E2)), ((_E2, bound, 1),), False),
        # the goal's own power is the power of the cited record when the two names are one text
        "the record's own power": (
            Product(_bb(x(free, 1)), cited(_E2)), Product(_bb(x(free, 1)), one(_E2)), ((_E2, bound, 1),), False),
        # the free index on a plain factor
        "plain factor": (Product(x(free, 2), cited((2,))), Product(x(free, 2), one((2,))), ((_E2, bound, 1),), False),
        # control: the citation stands FREE (free = 2: x_21) and the sum binds its variable around another power
        # (member 2: x_12). The cited condition is the goal's parameter's, and the goal closes
        "control: the citation stands free": (
            Product(u(free, 1), _sum(bound, (2,), _bb(x(1, bound)))), one((2,)), ((_E2, free, 1),), True),
    }


_UNDER = tuple(_under_a_sum("γ", "n", "n"))


@pytest.mark.parametrize("names", (NAMES[0], NAMES[2], NAMES[3]), ids=("nm", "kedi", "greek"))
@pytest.mark.parametrize("atom", tuple(ATOMS))
@pytest.mark.parametrize("tag", _UNDER)
def test_a_condition_cited_under_a_sum_is_about_the_bound_variable_whatever_the_free_name(tag, atom, names):
    bound, other = names
    seen = {}
    for free in (bound, other):
        lhs, rhs, cites, closes = _under_a_sum(atom, bound, free)[tag]
        results = _results(lhs, rhs, _engines(atom, cites))
        for key, res in results.items():
            assert res.status != "INVALID", (free, key, res.reason)
            if closes:
                assert res.status == "CLOSED", (free, key, res.status, res.reason)
            elif res.theorems_cited:
                assert res.status == "RESIDUAL" and res.closes_if, (free, key, res.status, res.reason)
        seen[free] = tuple((key, res.status, bool(res.closes_if)) for key, res in sorted(results.items()))
        res = results["tangent:prove"]
        assert res.theorems_cited, (free, res.status, res.reason)
    # the text of the free name decides nothing
    assert seen[bound] == seen[other], seen


def test_a_record_of_a_name_the_cited_statement_does_not_hold_is_no_parameter():
    # the caller's rule writes a name of its own: uc := (γ^1_k1)⁻¹·γ^1_k1. The theorem uc = 1 carries "γ^1_k1 is
    # nonzero", and its statement holds no k: the k of a goal that cites it is another variable
    class Scalar(Atom):
        __slots__ = ()

        def _key(self):
            return ("uc",)

        def _repr_inner(self):
            return "uc"

        @property
        def degree(self):
            return Degree.const(0)

    class ScalarRule(Definition):
        name = "caller: uc = (gamma^1_k1)^-1 gamma^1_k1"
        role = "definition"
        anchor = Scalar

        def matches(self, expr):
            return type(expr) is Scalar

        def rewrite(self, expr):
            base = anholonomy_coefficient(_E2, 1, "k", 1)
            return Product(_inv(base), base)

    def engine(*first):
        eng = tangent_engine(registry=_REG)
        for item in first + (ScalarRule(),):
            eng.register(item)
        return eng

    own = prove(Scalar(), _ONE, engine=engine(), registry=_REG)
    theorem = Theorem("uc_unit", "uc = 1", Scalar(), _ONE, own.chain).with_structural_requires(registry=_REG)
    seen = set()
    for free in ("k", "m"):
        lhs = Product(Scalar(), _bb(anholonomy_coefficient(_E2, 1, free, 2)))
        res = prove(lhs, _ONE, engine=engine(TheoremDefinition(theorem)), registry=_REG)
        assert res.theorems_cited and res.status == "RESIDUAL" and res.closes_if, (free, res.status, res.reason)
        seen.add((res.status, len(res.closes_if)))
    assert len(seen) == 1, seen


# --------------------------------------------------------------------------------- a set that was not read


def _roles(text, names):
    """The record ``text`` with each name of ``names`` replaced by its place in ``names``: inside the index
    clusters, in the list of names the record is about, and in the list its reason starts with."""
    alt = re.compile("|".join(re.escape(n) for n in sorted(names, key=len, reverse=True)))

    def by_role(match):
        return alt.sub(lambda k: f"<{names.index(k.group(0))}>", match.group(0))

    text = re.sub(r"(?<=[\^_])[^\s*()]+", by_role, text)
    text = re.sub(r"(?<=for some value of )[^:]+", by_role, text)
    return re.sub(r"(?<=not tested \()[^)]*?(?= take )", by_role, text)


def test_a_set_that_cannot_be_read_is_recorded_once():
    # on a frame of undeclared rank n may be 3: nothing is refused, the two records stay, and ONE record says
    # the set was not read together, and why
    for n, _m in NAMES:
        x = lambda a, b: ATOMS["γ"](_EN, a, b)  # noqa: E731
        lhs = Product(INVERSE["γ"](_EN, n, 1), x(n, 1), INVERSE["γ"](_EN, n, 2), x(n, 2))
        for key, res in _results(lhs, _ONE, _engines("γ")).items():
            assert res.status == "CLOSED" and len(_nonzero(res)) == 2, (key, res.status, res.reason)
            (note,) = _untested(res)
            assert f"for some value of {n}: not tested (the range of {n} is not known: " in note, note
        # the gate's record of the same set is the same record: the goal's own powers, read at the gate, and the
        # same powers born in the chain
        own = prove(Product(_bb(x(n, 1)), _bb(x(n, 2))), _ONE, engine=tangent_engine(registry=_REG), registry=_REG)
        born = prove(lhs, _ONE, engine=_engines("γ")["tangent"](), registry=_REG)
        assert _untested(own) == _untested(born), (_untested(own), _untested(born))


def test_the_record_of_an_unread_set_is_the_same_under_every_naming():
    # rank 9, two names: 81 members, more than the 64 that are read. The record names the powers and the names in
    # an order that follows neither the text of the names nor the order the factors are written in
    e9 = frame("e", bundle=TangentBundle(dim=9))
    x = lambda a, b: ATOMS["γ"](e9, a, b)  # noqa: E731
    seen = set()
    for n, m in NAMES:
        first, second, pair = _bb(x(n, 1)), _bb(x(m, 2)), _bb(x(n, m))
        for lhs in (Product(first, second, pair), Product(pair, second, first)):
            res = prove(lhs, _ONE, engine=tangent_engine(registry=_REG), registry=_REG)
            assert res.status == "CLOSED", (n, m, res.status, res.reason)
            (note,) = _untested(res)
            assert "take 81 values together" in note, note
            seen.add(_roles(note, (n, m)))
    assert len(seen) == 1, seen


def test_a_record_the_name_rule_leaves_out_is_named():
    # the two conditions hold together for no n, but a binder of the chain binds a variable of that name too
    # (Σ_n over another factor): the records are not read as conditions on one variable, and the result says so
    x = lambda a, b: ATOMS["γ"](_E2, a, b)  # noqa: E731
    ix = INVERSE["γ"]
    lhs = Product(ix(_E2, "n", 1), x("n", 1), ix(_E2, "n", 2), x("n", 2), _sum("n", (2,), x("n", 1)))
    rhs = _sum("n", (2,), x("n", 1))
    res = prove(lhs, rhs, engine=_engines("γ")["tangent"](), registry=_REG)
    assert res.status == "CLOSED" and len(_nonzero(res)) == 2, (res.status, res.reason)
    (note,) = _untested(res)
    assert "not tested (a binder of the chain binds a name of " in note, note
    # with another bound name the set is read
    lhs = Product(ix(_E2, "n", 1), x("n", 1), ix(_E2, "n", 2), x("n", 2), _sum("b", (2,), x("b", 1)))
    res = prove(lhs, _sum("b", (2,), x("b", 1)), engine=_engines("γ")["tangent"](), registry=_REG)
    assert res.status == "INVALID" and "for no value of n" in res.reason, (res.status, res.reason)


# ------------------------------------------------------------------------- reading a member leaves no record


def _mentions(res):
    """The texts of the caller-class declarations in ``res.requires``."""
    return [a.name for a in res.requires if a.name.startswith("user declaration: ")]


@pytest.mark.parametrize("names", _TWO, ids=("nm", "kedi"))
def test_reading_a_member_leaves_no_record_about_the_member(names):
    # the set judgment reads kedi_n1 at n = 1, 2: kedi_2,1 is a member the goal does not hold, and what the
    # reading asked of it (the declarations of its class) is no requirement of the goal
    n, m = names
    k2 = lambda a, b: Kedi(_E2, a, b)  # noqa: E731
    k3 = lambda a, b: Kedi(_E3, a, b)  # noqa: E731
    goals = {
        "kedi_n1, kedi_1n": (Product(_bb(k2(n, 1)), _bb(k2(1, n))), (f"kedi_{n},1", f"kedi_1,{n}")),
        "kedi_n1": (_bb(k2(n, 1)), (f"kedi_{n},1",)),
        "rank 3: kedi_n1, kedi_3n": (Product(_bb(k3(n, 1)), _bb(k3(3, n))), (f"kedi_{n},1", f"kedi_3,{n}")),
        "kedi_nm, kedi_n1, kedi_m2": (
            Product(_bb(k2(n, m)), _bb(k2(n, 1)), _bb(k2(m, 2))), (f"kedi_{n},{m}", f"kedi_{n},1", f"kedi_{m},2")),
    }
    for tag, (lhs, atoms) in goals.items():
        for en, make in ENGINES.items():
            res = prove(lhs, _ONE, engine=make(), registry=_REG)
            assert res.status == "CLOSED", (tag, en, res.status, res.reason)
            for text in _mentions(res):
                assert any(text.startswith(f"user declaration: {atom} ") for atom in atoms), (tag, en, text)


# -------------------------------------------------------------------------------------------- wrong fixes


def test_wrong_fix_without_the_reading_of_the_records_the_chain_conditions_close(monkeypatch):
    lhs, rhs, _members = _chain_refused("γ", "n", "m")["ix_n1·x_n1·ix_n2·x_n2 = 1"]
    monkeypatch.setattr(result_mod, "records_refuted", lambda *a, **k: (None, ()))
    res = prove(lhs, rhs, engine=_engines("γ")["tangent"](), registry=_REG)
    assert res.status == "CLOSED" and len(_nonzero(res)) == 2


def test_wrong_fix_reading_every_record_by_the_text_of_its_name_refuses_a_goal_that_holds(monkeypatch):
    # the trap of the design: Σ_{n∈(2)} cites u_n1 = 1 (bound n = 2: x_21), the goal's own x_n2 has the free n
    # (n = 1: x_12). Reading "x_n1 is nonzero" and "x_n2 is nonzero" as conditions on ONE n refuses it
    lhs, rhs, cites, _closes = _under_a_sum("γ", "n", "n")["own power, member 2"]
    monkeypatch.setattr(result_mod, "standing_requirements", lambda req, *a, **k: (tuple(req), ()))
    monkeypatch.setattr(result_mod, "_bound_index_names", lambda expressions: set())
    naive = prove(lhs, rhs, engine=_engines("γ", cites)["tangent"](), registry=_REG)
    assert naive.status == "INVALID", (naive.status, naive.reason)
    monkeypatch.undo()
    res = prove(lhs, rhs, engine=_engines("γ", cites)["tangent"](), registry=_REG)
    assert res.status == "RESIDUAL" and res.closes_if, (res.status, res.reason)
