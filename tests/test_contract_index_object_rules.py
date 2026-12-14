"""The rules of the index objects are registered in ONE place (K-SAG F26-T, the delta object round, part 3).

What the Kronecker delta and the indexed sum ARE does not depend on the calculus an engine is about: the delta's
value and idempotence, the sum's linearity, the contraction of a sum against a delta, the evaluation of a sum
(:func:`jacopy.central.calculus.indexed_rules.index_object_rules`), and the duality of a frame with its own
coframe. Before this round the value rule sat in the three root engines, the sum rules only in the metric-affine
family (registered by hand in four places), and frame duality was missing from the default and the algebroid
engines: ``Σ_{s∈e} δ^s_a·T(s) = T(a)`` closed or not according to the engine that was asked.

The contract:

* the list is ONE list in ONE order, and the three root engines register it (with frame duality);
* every engine built from a root holds the whole list, in that order: an engine that holds the delta's value
  rule holds all of it;
* no module of the library constructs one of these rules except the list itself, and no module but the three
  roots registers frame duality (a two-way static ratchet);
* an engine built from nothing holds nothing (there is no automatic registration).
"""

from __future__ import annotations

import ast
import pathlib

import pytest

import _delta_tables as D
import jacopy
from jacopy.central.calculus import indexed_rules as IR
from jacopy.central.objects.frame import kronecker_delta as kd
from jacopy.central.tangent.definitions import FrameDualityDefinition
from jacopy.core.pairing import Pairing
from jacopy.proof.expansion import ExpansionEngine, default_engine
from jacopy.proof.result import prove

ROOT = pathlib.Path(jacopy.__file__).parent
_LIST = ("KroneckerDeltaValueDefinition", "KroneckerDeltaIdempotenceDefinition", "IndexedSumLinearityDefinition",
         "KroneckerContractionDefinition", "IndexedSumEvalPushInDefinition")
_DUALITY = "FrameDualityDefinition"


def _classes():
    return [getattr(IR, name) for name in _LIST]


def test_the_list_is_one_list_in_one_order():
    rules = IR.index_object_rules(D.REG)
    assert [type(r).__name__ for r in rules] == list(_LIST)
    again = IR.index_object_rules(D.REG)
    assert all(a is not b for a, b in zip(rules, again)), "fresh instances on every call (a rule keeps state)"
    assert [type(r) for r in IR.index_object_rules()] == _classes()


# --------------------------------------------------------------------- #
# Every engine built from a root holds the list                         #
# --------------------------------------------------------------------- #


def _poisson():
    from jacopy.packages.poisson.core import poisson_structure

    return poisson_structure("pi")


def _derived():
    from jacopy.packages.metric_affine.derived import derived_engine
    from jacopy.packages.metric_affine.e_cartan import e_cartan_first_sides
    from jacopy.packages.metric_affine.e_connection import e_connection

    nabla = e_connection(D.ALG)
    _, _, derived = e_cartan_first_sides(D.ALG, nabla, D.E_FRAME, "a", "b", "d")
    return derived_engine(D.ALG, derived, nabla, D.E_FRAME, registry=D.REG)


def _from(module, name, *args, **kwargs):
    import importlib

    return getattr(importlib.import_module(module), name)(*args, **kwargs)


#: more named builders of the library (beside the sixteen of the tables), each built from a root
MORE_ENGINES = {
    "anholonomy": lambda: _from("jacopy.central.tangent.anholonomy", "_engine", D.REG),
    "frame_components": lambda: _from("jacopy.packages.metric_affine.frame_components", "_engine", D.REG),
    "torsion_curvature": lambda: _from("jacopy.packages.metric_affine.torsion_curvature", "_engine", D.REG),
    "derived": _derived,
    "symplectic": lambda: _from("jacopy.packages.poisson.symplectic", "symplectic_engine",
                                _from("jacopy.packages.poisson.symplectic", "symplectic_structure"),
                                registry=D.REG),
    "nambu": lambda: _from("jacopy.packages.poisson.nambu", "nambu_engine",
                           _from("jacopy.packages.poisson.nambu", "nambu_structure"), registry=D.REG),
    "tilde": lambda: _from("jacopy.packages.poisson.tilde", "tilde_engine", _poisson(), registry=D.REG),
    "showcase": lambda: _from("jacopy.packages.poisson.showcase", "showcase_engine", _poisson(), registry=D.REG),
    "koszul_forms": lambda: _from("jacopy.packages.poisson.koszul_forms", "_engine", [_poisson()], D.REG),
    "bourbaki": lambda: _from("jacopy.packages.generalized.bourbaki_precalculus", "bourbaki_engine", D.REG),
    "bourbaki_structure": lambda: _from("jacopy.packages.generalized.bourbaki_structure",
                                        "bourbaki_structure_engine", D.ALG, D.REG),
    "general_twist": lambda: _from("jacopy.packages.generalized.general_twist", "general_twist_engine",
                                   D.ALG, D.REG),
    "m_twist": lambda: _from("jacopy.packages.drinfeld.twist", "_m_twist_engine", D.REG),
    "bn": lambda: _from("jacopy.packages.drinfeld.examples", "_bn_engine", D.REG),
}
_ALL_ENGINES = {**{k: v for k, v in D.ENGINES.items() if k != "none"}, **MORE_ENGINES}


def _holds_the_list(engine, *, together: bool = True) -> bool:
    """Does ``engine`` hold the whole list and frame duality — and, with ``together``, do the first copies of
    the list's rules stand together in the list's order (as a root registers them)?"""
    kinds = [type(d) for d in engine.definitions]
    if FrameDualityDefinition not in kinds:
        return False
    first = []
    for cls in _classes():
        if cls not in kinds:
            return False
        first.append(kinds.index(cls))
    return not together or first == list(range(first[0], first[0] + len(first)))


@pytest.mark.parametrize("name", list(_ALL_ENGINES))
def test_every_engine_holds_the_whole_list(name):
    engine = _ALL_ENGINES[name]()
    kinds = [type(d).__name__ for d in engine.definitions]
    if name == "component":
        # the layered engine of ComponentInput.evaluate moves two rules of the list (the delta's value, the
        # contraction) before the data set's own rules (test_contract_component_rule_order): the whole list
        # is held, the rest of it in the list's order
        assert _holds_the_list(engine, together=False), kinds
        assert kinds[:2] == ["KroneckerDeltaValueDefinition", "KroneckerContractionDefinition"], kinds
        rest = [k for k in kinds if k in _LIST and k not in kinds[:2]]
        assert rest == [k for k in _LIST if k not in kinds[:2]], kinds
        return
    assert _holds_the_list(engine), kinds


def test_the_engine_of_a_proof_without_an_engine_holds_the_list():
    assert _holds_the_list(default_engine(registry=D.REG))
    fr = D.context("default")[0]
    assert prove(fr.pairing(1, 2), D.ZERO, registry=D.REG).status == "CLOSED"
    assert prove(fr.pairing("a", "b"), kd("a", "b"), registry=D.REG).status == "CLOSED"
    assert prove(fr.pairing(1, 2), D.ONE, registry=D.REG).status != "CLOSED"


def test_an_engine_that_holds_the_value_rule_holds_the_list():
    """Every engine the library's own provers build on the way (recorded at the engine's constructor) either
    holds no rule of the list — a bare engine, built for one citation or one normal form — or all of it."""
    from jacopy.central.objects import connection, frame, functions
    from jacopy.central.objects.frame import Frame
    from jacopy.central.tangent import anholonomy as AN
    from jacopy.packages.generalized import frame_evaluation as FE
    from jacopy.packages.metric_affine import frame_components as FC
    from jacopy.packages.poisson import tilde as TI

    built = []
    original = ExpansionEngine.__init__

    def recording(self, *args, **kwargs):
        original(self, *args, **kwargs)
        built.append(self)

    (f,) = functions("f", registry=D.REG)
    e, fr, nabla, P = frame(), Frame("e"), connection(), _poisson()
    ExpansionEngine.__init__ = recording
    try:
        results = [
            AN.prove_gamma_antisymmetry(e, "u", "a", "b", registry=D.REG),
            AN.prove_coframe_differential(e, "u", "a", "b", registry=D.REG),
            FE.prove_dorfman_vector_components(fr, "u", "a", "c", registry=D.REG),
            TI.prove_tilde_gamma_antisymmetry(P, fr, "a", "b", "c", registry=D.REG),
            FC.prove_torsion_components(nabla, fr, "u", "a", "b", registry=D.REG),
        ]
    finally:
        ExpansionEngine.__init__ = original
    assert all(r.status == "CLOSED" for r in results), [r.status for r in results]
    assert built
    whole = 0
    for engine in built:
        kinds = {type(d) for d in engine.definitions}
        held = [cls for cls in (*_classes(), FrameDualityDefinition) if cls in kinds]
        if held:
            assert _holds_the_list(engine), [type(d).__name__ for d in engine.definitions]
            whole += 1
    assert whole, "the provers built no engine from a root"


def test_an_engine_built_from_nothing_holds_nothing():
    assert list(ExpansionEngine([], registry=D.REG).definitions) == []
    fr = D.context("default")[0]
    bare = ExpansionEngine([], registry=D.REG)
    assert prove(fr.pairing("a", "b"), kd("a", "b"), engine=bare, registry=D.REG).status != "CLOSED"


# --------------------------------------------------------------------- #
# The static ratchet                                                    #
# --------------------------------------------------------------------- #

#: module (relative to the package) -> the rule classes it may construct, with the reason
CONSTRUCTS = {
    "central/calculus/indexed_rules.py": (frozenset(_LIST), "THE list (index_object_rules)"),
    "proof/expansion.py": (frozenset({_DUALITY}), "the default engine: a root"),
    "central/tangent/tangent_expansion.py": (frozenset({_DUALITY}), "the tangent engine: a root"),
    "central/algebroid/algebroid_expansion.py": (frozenset({_DUALITY}), "the algebroid engine: a root"),
}
#: the modules that register the list: the three roots
REGISTERS = frozenset({"proof/expansion.py", "central/tangent/tangent_expansion.py",
                       "central/algebroid/algebroid_expansion.py"})


def _calls(tree):
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            f = node.func
            name = f.id if isinstance(f, ast.Name) else (f.attr if isinstance(f, ast.Attribute) else None)
            if name is not None:
                out.add(name)
    return out


def _scan():
    constructs, registers = {}, set()
    watched = frozenset(_LIST) | {_DUALITY}
    for path in sorted(ROOT.rglob("*.py")):
        rel = path.relative_to(ROOT).as_posix()
        calls = _calls(ast.parse(path.read_text(encoding="utf-8")))
        if calls & watched:
            constructs[rel] = frozenset(calls & watched)
        if "index_object_rules" in calls:
            registers.add(rel)
    return constructs, registers


def test_no_module_registers_an_index_rule_on_its_own():
    constructs, registers = _scan()
    allowed = {rel: names for rel, (names, _reason) in CONSTRUCTS.items()}
    extra = {rel: sorted(names - allowed.get(rel, frozenset())) for rel, names in constructs.items()
             if names - allowed.get(rel, frozenset())}
    assert not extra, f"a rule of the index objects is constructed outside the list / the roots: {extra}"
    # two-way: a listed module that no longer constructs what it is listed for leaves the list
    for rel, names in allowed.items():
        assert constructs.get(rel, frozenset()) == names, (rel, sorted(constructs.get(rel, ())))
    assert registers == REGISTERS, sorted(registers ^ REGISTERS)


def test_wrong_fix_the_scan_sees_a_registration_by_hand():
    by_hand = ast.parse("def build(engine):\n    engine.register(IR.KroneckerContractionDefinition())\n")
    assert "KroneckerContractionDefinition" in _calls(by_hand)
    listed = ast.parse("rules = [*index_object_rules(registry)]\n")
    assert "index_object_rules" in _calls(listed)
    mention = ast.parse("hoisted = [d for d in rules if type(d) is KroneckerContractionDefinition]\n")
    assert "KroneckerContractionDefinition" not in _calls(mention)


# --------------------------------------------------------------------- #
# What the registration closes                                          #
# --------------------------------------------------------------------- #

_ROOTS_AND_BUILT = ("default", "none", "tangent", "algebroid", "courant", "poisson", "drinfeld_double", "assembled")


@pytest.mark.parametrize("engine", _ROOTS_AND_BUILT)
def test_the_contraction_and_the_count_close_on_an_engine_that_did_not_hold_them(engine):
    wanted = {"E1", "E2", "E7", "E10", "E11", "E12", "I1", "I2", "I3", "I10", "H1", "H3", "D1", "D2", "G4", "C1"}
    for names in D.NAME_SETS.values():
        rows = [row for row in D.identities(engine, names) if row[0] in wanted]
        assert len(rows) == len(wanted)
        for _cid, truth, label, build in rows:
            lhs, rhs = build()
            for path in ("prove", "search"):
                status = D.verdict(lhs, rhs, engine, path, names)[0]
                assert (status == "CLOSED") is truth, (label, engine, path, names, status)


_NO_RANGE_ENGINES = ("tangent", "metric_affine", "default", "none", "algebroid", "modified", "courant", "poisson")


@pytest.mark.parametrize("engine", _NO_RANGE_ENGINES)
def test_a_sum_over_the_unrestricted_range_is_linear_and_nothing_that_needs_a_range_is_read(engine):
    """The owner's decision K3. The linearity of a sum does not read its range: over the unrestricted range
    (no range given) a sum is split, a ``Neg`` and a factor free of the bound index leave it, and a sum of zeros
    is 0, on every engine (the metric-affine family did all of this before the rules were registered
    centrally). What NEEDS a range is not done there: the sum is not counted (its number of labels is not
    known), so no trace and no ``Σ_s g = n·g`` closes; a delta opposite a position is not 0 under it."""
    from jacopy.central.objects.frame import KroneckerDelta
    from jacopy.core.expr import Integer, Neg, Product, Sum

    fr, _frx, vec = D.context(engine)

    def T(i):
        return Pairing(fr.dual().field(i), vec)

    g = T(1)
    for _a, b, c, s, _t in D.NAME_SETS.values():
        def sm(body, s=s):
            return D.index_sum(s, None, body)

        true = {
            "Σ_s 0 = 0": (sm(D.ZERO), D.ZERO),
            "Σ_s (T(s) + g) = Σ_s T(s) + Σ_s g": (sm(Sum(T(s), g)), Sum(sm(T(s)), sm(g))),
            "Σ_s (−T(s)) = −Σ_s T(s)": (sm(Neg(T(s))), Neg(sm(T(s)))),
            "Σ_s g·T(s) = g·Σ_s T(s)": (sm(Product(g, T(s))), Product(g, sm(T(s)))),
        }
        false = {
            "Σ_s 0 = 1": (sm(D.ZERO), D.ONE),
            "the count: Σ_s g = g": (sm(g), g),
            "the count: Σ_s g = 2·g": (sm(g), Product(Integer(2), g)),
            "the count: Σ_s g = 3·g": (sm(g), Product(Integer(3), g)),
            "the count: Σ_s 1 = 3": (sm(D.ONE), Integer(3)),
            "the trace: Σ_s δ^s_s = 3": (sm(KroneckerDelta(s, s)), Integer(3)),
            "a position: Σ_s δ^s_7 = 0": (sm(D.kd(s, 7)), D.ZERO),
            "the contraction: Σ_s δ^s_c·T(s) = T(b)": (sm(Product(D.kd(s, c), T(s))), T(b)),
            "the contraction: Σ_s δ^s_c·T(s) = 2·T(c)": (sm(Product(D.kd(s, c), T(s))), Product(Integer(2), T(c))),
            "the contraction counted: Σ_s δ^s_c·T(c) = 3·T(c)": (
                sm(Product(D.kd(s, c), T(c))), Product(Integer(3), T(c))),
        }
        for label, (lhs, rhs) in true.items():
            for path in ("prove", "search"):
                assert D.verdict(lhs, rhs, engine, path)[0] == "CLOSED", (label, engine, path, s)
        for label, (lhs, rhs) in false.items():
            for path in ("prove", "search"):
                assert D.verdict(lhs, rhs, engine, path)[0] != "CLOSED", (label, engine, path, s)


def test_a_zero_factor_is_not_pulled_out_of_a_sum():
    """``Σ_s 0·t(s)`` is a finite sum of typed zeros (the kernel's zero judgment reads it where the zero stands
    beside its term); pulled out, ``0·Σ_s t(s)`` is a product no path but ``prove``'s closes. With the rule in
    every engine the sum must stay as it is: every path closes it, as before."""
    from jacopy.core.expr import Product

    rule = IR.IndexedSumLinearityDefinition(D.REG)
    for engine in ("tangent", "default", "algebroid", "metric_affine", "modified"):
        fr, _frx, vec = D.context(engine)
        for names in D.NAME_SETS.values():
            s = names[3]
            T = Pairing(fr.dual().field(s), vec)
            for body in (Product(D.ZERO, T), Product(T, D.ZERO)):
                assert rule._split(D.index_sum(s, fr, body)) is None
            rows = [row for row in D.identities(engine, names) if row[0] in ("G6", "F4")]
            assert len(rows) == 2
            for _cid, _truth, label, build in rows:
                lhs, rhs = build()
                for path in D.PATHS:
                    assert D.verdict(lhs, rhs, engine, path, names)[0] == "CLOSED", (label, engine, path, names)


def test_frame_duality_holds_between_a_frame_and_its_own_coframe_only():
    for engine in ("default", "algebroid", "courant"):
        fr, _frx, _vec = D.context(engine)
        other = type(fr)(fr.name, bundle=fr.bundle, index_base=0)
        for path in ("prove", "search"):
            assert D.verdict(fr.pairing(1, 1), D.ONE, engine, path)[0] == "CLOSED"
            mixed = Pairing(fr.dual().field(1), other.field(1))
            assert D.verdict(mixed, D.ONE, engine, path)[0] != "CLOSED"
            assert D.verdict(mixed, D.ZERO, engine, path)[0] != "CLOSED"
