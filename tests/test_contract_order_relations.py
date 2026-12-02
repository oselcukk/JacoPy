"""Order relations of operators; the per-object ``AntiCommuting`` removed (K-SAG F26-T, the AC step).

To anticommute is a relation between two objects in a given product, not a property of one; a parity is read
from the degree alone.

* ``AntiCommuting`` is refused on every declaration route (exact, class, predicate), naming what to declare
  instead: an operator its relation (``AntiCommute(D, E)``), a form / multivector its degree, a plain symbol
  an odd ``Graded`` degree. The class stays importable.
* An operator composition trades places only by an order RELATION of the two: the caller's axiom
  (``AntiCommute``, ``Commute``, ``Commutator(D, E)`` + ``Vanishes``, ``declare_anticommuting``) between two
  abstract operator atoms or an abstract one and a library operator; refused between two library operators, an
  operator and a value, two values, a compound and anything. A verdict that uses one carries
  ``caller axiom: <statement>`` in its ``requires`` on every path (prove, search, EAS, certify, show_equal),
  inside a longer product too; a retract withdraws it. No general ``x·x = 0``, and no square is an order
  relation: one statement, one verdict in every spelling (fix round 4) — ``d·d = 0``, ``(d·d)(ω) = 0`` and
  ``d(d(ω)) = 0`` close by the same rule (the cited ``d² = 0``, opt-in, named in ``theorems_cited``; on functions
  the always-on ``d² = 0`` reached through ``d(d(f))``); ``ι_X·ι_X`` closes applied where ``ι_X(ι_X(ω))`` does.
* ``GradedCommutative`` is removed too (fix round 5, the owner's ruling of 2026-12-02: the Koszul rule is a law
  of a graded algebra's product, not of an element): refused on every subject and every route, naming what to
  declare instead. Two values swap by the Koszul sign of their degrees; the mixed product of a multivector and a
  form has no sign law (experiment K: with the marker on a 1-form and a 3-vector, ``a·V = −(V·a)`` closed in the
  registry where the library's own evaluations ``(a·V)(X) = a(X)·V = (V·a)(X)`` close, so ``V = −V``).
* The wedge verdicts are the degree law's: ``a∧b = −b∧a``, ``a∧a = 0``, ``o1·o2 = −o2·o1`` (``Graded(1)``).
* Static ratchet: no library code reads ``AntiCommuting`` or ``GradedCommutative`` except to refuse it.
"""
from __future__ import annotations

import ast
import os
import pathlib
import sys

import pytest

import jacopy
from jacopy.algebra.commutator import Commutator
from jacopy.algebra.derivation import Act, Derivation
from jacopy.central.objects import forms, functions, p_vectors, vector_fields
from jacopy.central.objects.interior import Interior
from jacopy.central.objects.form import Form
from jacopy.central.objects.vector_field import VectorField
from jacopy.central.tangent.exterior import CARTAN_TM
from jacopy.central.tangent.tangent_expansion import tangent_engine
from jacopy.core.expr import Integer, Neg, Product, Sum, Symbol
from jacopy.core.properties import (
    AntiCommute, AntiCommuting, Commute, Graded, GradedCommutative, NonCommuting, OrderRelation, Vanishes,
)
from jacopy.core.registry import PropertyRegistry
from jacopy.core.symbolic_degree import Degree
from jacopy.core.wedge import Wedge
from jacopy.errors import ConflictingDeclarationError
from jacopy.proof.registry_facts import facts_of, unmet

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_contract_degree_judge as T  # noqa: E402

Z = Integer(0)
N = Degree.var("n")
J = Degree.var("j")
ROOT = pathlib.Path(jacopy.__file__).parent


def _world():
    reg = PropertyRegistry()
    (f2,) = functions("f2", registry=reg)
    a, b = forms("a b", degree=1)
    (w,) = forms("w", degree=2)
    X, Y = vector_fields("X Y")
    d = CARTAN_TM.d
    return dict(reg=reg, f2=f2, a=a, b=b, w=w, X=X, Y=Y, d=d, iX=Interior(X), lie=CARTAN_TM.lie(X),
                D=Derivation("D", 1), E=Derivation("E", 1), F=Derivation("F", 1), Dz=Derivation("Dz", 0),
                Dn=Derivation("Dn", N), s=Symbol("s"), t=Symbol("t"))


def _eng(w):
    return tangent_engine(registry=w["reg"])


def _requires(res) -> str:
    return " | ".join(str(q) for q in getattr(res, "requires", ()))


def _closed_with(lhs, rhs, w, text):
    """The row closes on every path, and every path's ``requires`` carries ``text``."""
    eng = _eng(w)
    assert T._closed_paths(lhs, rhs, eng, w["reg"]) == list(T.PATHS), (lhs, rhs)
    for path in T.PATHS:
        assert text in _requires(T._run(path, lhs, rhs, eng, w["reg"])), (path, text)


# --------------------------------------------------------------------- #
# design §8.1: without a relation, no composition trades places          #
# --------------------------------------------------------------------- #

_OPEN = {
    "d·a = −a·d": lambda w: (Product(w["d"], w["a"]), Neg(Product(w["a"], w["d"]))),
    "D·a = −a·D": lambda w: (Product(w["D"], w["a"]), Neg(Product(w["a"], w["D"]))),
    "Dn·Dn = 0": lambda w: (Product(w["Dn"], w["Dn"]), Z),
    "D·D = 0": lambda w: (Product(w["D"], w["D"]), Z),
    "Dz·Dz = 0": lambda w: (Product(w["Dz"], w["Dz"]), Z),
    "D·E = −E·D": lambda w: (Product(w["D"], w["E"]), Neg(Product(w["E"], w["D"]))),
    "D·E = E·D": lambda w: (Product(w["D"], w["E"]), Product(w["E"], w["D"])),
    "d·D = −D·d": lambda w: (Product(w["d"], w["D"]), Neg(Product(w["D"], w["d"]))),
    "X·Y = −Y·X": lambda w: (Product(w["X"], w["Y"]), Neg(Product(w["Y"], w["X"]))),
    "X·X = 0": lambda w: (Product(w["X"], w["X"]), Z),
    "(d·a)(f2) + (a·d)(f2) = 0": lambda w: (Sum(Act(Product(w["d"], w["a"]), w["f2"]),
                                                 Act(Product(w["a"], w["d"]), w["f2"])), Z),
}


@pytest.mark.parametrize("label", sorted(_OPEN))
def test_without_a_relation_no_composition_trades_places(label):
    w = _world()
    lhs, rhs = _OPEN[label](w)
    assert T._closed_paths(lhs, rhs, _eng(w), w["reg"]) == []


# --------------------------------------------------------------------- #
# design §8.2: the relation closes, names itself, works inside a product #
# --------------------------------------------------------------------- #


def test_anticommute_closes_on_every_path_as_the_callers_axiom():
    w = _world()
    D, E = w["D"], w["E"]
    w["reg"].declare(AntiCommute(D, E))
    _closed_with(Product(D, E), Neg(Product(E, D)), w, "caller axiom: D∘E = −E∘D")


def test_a_missing_axiom_closes_nothing():
    """``AntiCommute(D, E)`` says nothing of ``D∘D`` (an odd derivation's square is ½[D, D], a derivation)."""
    w = _world()
    D, E = w["D"], w["E"]
    w["reg"].declare(AntiCommute(D, E))
    assert T._closed_paths(Product(D, D), Z, _eng(w), w["reg"]) == []
    assert T._closed_paths(Product(E, E), Z, _eng(w), w["reg"]) == []


@pytest.mark.parametrize("op", ["D", "Dn", "Dz"])
def test_a_square_closes_by_its_own_axiom(op):
    w = _world()
    x = w[op]
    w["reg"].declare(AntiCommute(x, x))
    _closed_with(Product(x, x), Z, w, f"caller axiom: {x._repr_inner()}∘{x._repr_inner()} = 0")


def test_the_relation_works_inside_a_longer_product():
    w = _world()
    D, E, F = w["D"], w["E"], w["F"]
    w["reg"].declare(AntiCommute(D, D))
    _closed_with(Product(E, D, D), Z, w, "caller axiom: D∘D = 0")
    w["reg"].declare(AntiCommute(D, E))
    _closed_with(Product(D, E, D), Z, w, "caller axiom: D∘E = −E∘D")
    w["reg"].declare(AntiCommute(D, F))
    w["reg"].declare(Commute(E, F))
    lhs, rhs = Product(F, D, E), Neg(Product(D, E, F))
    _closed_with(lhs, rhs, w, "caller axiom: D∘F = −F∘D")
    _closed_with(lhs, rhs, w, "caller axiom: E∘F = F∘E")


def test_commute_with_a_library_operator_is_the_callers_axiom():
    w = _world()
    D, d, iX = w["D"], w["d"], w["iX"]
    w["reg"].declare(Commute(D, d))
    _closed_with(Product(D, d), Product(d, D), w, "caller axiom: D∘d = d∘D")
    w["reg"].declare(AntiCommute(D, iX))
    _closed_with(Product(iX, D), Neg(Product(D, iX)), w, "caller axiom:")


def test_a_vanishing_commutator_reads_its_sign_from_the_degrees():
    w = _world()
    D, E, Dz = w["D"], w["E"], w["Dz"]
    w["reg"].declare(Commutator(D, E), Vanishes())  # |D||E| = 1: D∘E = −E∘D
    _closed_with(Product(D, E), Neg(Product(E, D)), w, "caller axiom: [D, E] = 0, so D∘E = −E∘D")
    w["reg"].declare(Commutator(Dz, D), Vanishes())  # |Dz||D| = 0: Dz∘D = D∘Dz
    _closed_with(Product(Dz, D), Product(D, Dz), w, "= 0, so")
    with pytest.raises(ConflictingDeclarationError, match="AntiCommute"):
        w["reg"].declare(Commutator(w["Dn"], D), Vanishes())  # |Dn||D| = n: undecided


_COMMUTATOR_DECLARED = {
    # declaration, the commutator it makes zero, the axiom's text
    "Commutator(D, E) + Vanishes": (lambda w: (Commutator(w["D"], w["E"]), Vanishes()), ("D", "E"),
                                    "caller axiom: [D, E] = 0, so D∘E = −E∘D"),
    "AntiCommute(D, E)": (lambda w: (AntiCommute(w["D"], w["E"]),), ("D", "E"), "caller axiom: D∘E = −E∘D"),
    "AntiCommute(D, D)": (lambda w: (AntiCommute(w["D"], w["D"]),), ("D", "D"), "caller axiom: D∘D = 0"),
    "Commute(Dz, D)": (lambda w: (Commute(w["Dz"], w["D"]),), ("Dz", "D"), "caller axiom:"),
    "Commutator(Dz, D) + Vanishes": (lambda w: (Commutator(w["Dz"], w["D"]), Vanishes()), ("D", "Dz"),
                                     "= 0, so"),
}


@pytest.mark.parametrize("label", sorted(_COMMUTATOR_DECLARED))
def test_a_declared_relation_closes_in_its_commutator_spelling(label):
    """K1 r4 K-2 / KT r4 K-3: the relation a caller declares closes as the graded commutator it states,
    ``[D, E] = D∘E − (−1)^{|D||E|} E∘D = 0``, in either order and inside a sum, a product, a negation, on every
    path, the axiom in ``requires``."""
    w = _world()
    make, (x, y), text = _COMMUTATOR_DECLARED[label]
    w["reg"].declare(*make(w))
    X, Y, F = w[x], w[y], w["F"]
    c = Commutator(X, Y)
    for lhs, rhs in ((c, Z), (Commutator(Y, X), Z), (Product(Integer(2), c), Z), (Neg(c), Z), (Product(c, F), Z),
                     (Product(w["f2"], c), Z), (Sum(c, Product(X, Y)), Product(X, Y))):
        _closed_with(lhs, rhs, w, text)


_COMMUTATOR_OPEN = {
    # a relation of the other sign, an undecided sign, no relation, a hidden one
    "Commute(D, E): [D, E] = 2·D∘E": (lambda w: w["reg"].declare(Commute(w["D"], w["E"])), ("D", "E")),
    "AntiCommute(Dz, D): [Dz, D] = 2·Dz∘D": (lambda w: w["reg"].declare(AntiCommute(w["Dz"], w["D"])), ("Dz", "D")),
    "AntiCommute(Dn, D): the sign of [Dn, D] undecided": (lambda w: w["reg"].declare(AntiCommute(w["Dn"], w["D"])),
                                                          ("Dn", "D")),
    "nothing declared": (lambda w: None, ("D", "E")),
    "AntiCommute(D, E), D∘D asked": (lambda w: w["reg"].declare(AntiCommute(w["D"], w["E"])), ("D", "D")),
}


@pytest.mark.parametrize("label", sorted(_COMMUTATOR_OPEN))
def test_a_commutator_vanishes_by_a_relation_of_its_own_sign_only(label):
    w = _world()
    make, (x, y) = _COMMUTATOR_OPEN[label]
    make(w)
    assert T._closed_paths(Commutator(w[x], w[y]), Z, _eng(w), w["reg"]) == []


def test_an_applied_commutator_has_one_verdict_on_every_path():
    """The commutator in the operator of an application (``[D, E](a)``, ``(2·[D, E])(a)``) is left to the product
    rule's unfolding (``D(E(a)) + E(D(a))``, which no relation reaches yet: recorded); the simplifier does not
    zero it there, so no path closes it while another leaves it open."""
    w = _world()
    D, E = w["D"], w["E"]
    w["reg"].declare(Commutator(D, E), Vanishes())
    for lhs in (Act(Commutator(D, E), w["a"]), Act(Product(Integer(2), Commutator(D, E)), w["a"])):
        assert T._closed_paths(lhs, Z, _eng(w), w["reg"]) in ([], list(T.PATHS)), lhs


def test_a_hidden_or_retracted_relation_makes_no_commutator_vanish():
    w = _world()
    D, E = w["D"], w["E"]
    w["reg"].declare(Commutator(D, E), Vanishes())
    with w["reg"].axioms([Graded]):
        assert T._closed_paths(Commutator(D, E), Z, _eng(w), w["reg"]) == []
    w["reg"].retract(Commutator(D, E), Vanishes)
    assert T._closed_paths(Commutator(D, E), Z, _eng(w), w["reg"]) == []


def test_wrong_fix_a_commutator_vanishing_by_any_relation(monkeypatch):
    """WRONG-FIX: the commutator read as zero whatever the sign of the relation — ``Commute(D, E)`` of two odd
    derivations makes ``[D, E] = 0`` close (false: ``[D, E] = D∘E + E∘D = 2·D∘E``)."""
    import jacopy.central.calculus.scalars as S

    real_judgment = S.order_judgment

    def any_relation(a, b, registry):
        verdict, _ = real_judgment(a, b, registry)
        return verdict.code in ("anticommute", "commute")

    monkeypatch.setattr(S, "commutator_vanishes", any_relation)
    w = _world()
    w["reg"].declare(Commute(w["D"], w["E"]))
    assert T._closed_paths(Commutator(w["D"], w["E"]), Z, _eng(w), w["reg"]) != []


def test_wrong_fix_a_commutator_vanishing_by_the_degrees_alone(monkeypatch):
    """WRONG-FIX: the commutator read as zero by its sign alone (no relation asked) — ``[D, E] = 0`` closes with
    nothing declared."""
    import jacopy.central.calculus.scalars as S
    import jacopy.central.objects.kind as K

    monkeypatch.setattr(S, "commutator_vanishes", lambda a, b, registry: K.commutator_sign(a, b) is not None)
    w = _world()
    assert T._closed_paths(Commutator(w["D"], w["E"]), Z, _eng(w), w["reg"]) != []


def test_declare_anticommuting_states_every_pair_and_square_as_its_own_axiom():
    w = _world()
    D, E, F = w["D"], w["E"], w["F"]
    w["reg"].declare_anticommuting(D, E, F)
    _closed_with(Product(F, F), Z, w, "caller axiom: F∘F = 0")
    _closed_with(Product(E, D), Neg(Product(D, E)), w, "caller axiom: D∘E = −E∘D")
    facts = [f for f in facts_of(T._run("prove", Product(F, E, D), Neg(Product(D, E, F)), _eng(w),
                                         w["reg"]).requires) if f.prop_cls is OrderRelation]
    assert len(facts) == 3  # D–E, D–F, E–F: three records


def test_declare_anticommuting_is_all_or_nothing():
    w = _world()
    before = len(w["reg"])
    with pytest.raises(ConflictingDeclarationError):
        w["reg"].declare_anticommuting(w["D"], w["E"], w["d"], w["iX"])  # d, ι_X: two library operators
    assert len(w["reg"]) == before


def test_a_retract_withdraws_the_verdict_and_a_citing_registry_without_it_is_unmet():
    w = _world()
    D, E = w["D"], w["E"]
    w["reg"].declare(AntiCommute(D, E))
    res = T._run("prove", Product(D, E), Neg(Product(E, D)), _eng(w), w["reg"])
    facts = facts_of(res.requires)
    assert not unmet(facts, w["reg"])
    other = PropertyRegistry()
    assert any(f.prop_cls is OrderRelation for f in unmet(facts, other))
    version = w["reg"].version
    w["reg"].retract(AntiCommute(E, D))  # either order
    assert w["reg"].version != version
    assert any(f.prop_cls is OrderRelation for f in unmet(facts, w["reg"]))
    assert T._closed_paths(Product(D, E), Neg(Product(E, D)), _eng(w), w["reg"]) == []
    w["reg"].declare(Commutator(D, E), Vanishes())
    w["reg"].retract(Commutator(D, E), Vanishes)
    assert T._closed_paths(Product(D, E), Neg(Product(E, D)), _eng(w), w["reg"]) == []


def test_a_retract_withdraws_only_the_relation_it_names():
    """K1 r4 K-5: ``retract(Commute(D, E))`` on a registry holding ``AntiCommute(D, E)`` (the two are never declared
    together) withdraws nothing; so does a vanishing commutator of the other sign (``[Dz, D] = 0`` is
    ``Dz∘D = D∘Dz``) or of an undecided sign. The same relation in another spelling (``[D, E] = 0`` for two odd
    ``D``, ``E``) is the relation named, and goes."""
    w = _world()
    reg, D, E, Dz, Dn = w["reg"], w["D"], w["E"], w["Dz"], w["Dn"]
    reg.declare(AntiCommute(D, E))
    reg.declare(AntiCommute(Dz, D))
    reg.declare(AntiCommute(Dn, D))
    assert reg.retract(Commute(D, E)) is None
    assert reg.retract(Commute(E, D)) is None
    assert reg.retract(Commutator(Dz, D), Vanishes) is None  # |Dz||D| = 0: [Dz, D] = 0 is Dz∘D = D∘Dz
    assert reg.retract(Commutator(Dn, D), Vanishes) is None  # |Dn||D| = n: no sign, no relation named
    _closed_with(Product(D, E), Neg(Product(E, D)), w, "caller axiom: D∘E = −E∘D")
    _closed_with(Product(D, Dz), Neg(Product(Dz, D)), w, "caller axiom:")
    _closed_with(Product(D, Dn), Neg(Product(Dn, D)), w, "caller axiom:")
    got = reg.retract(Commutator(E, D), Vanishes)  # |D||E| = 1: [E, D] = 0 IS E∘D = −D∘E
    assert isinstance(got, OrderRelation) and got.sign == -1
    assert T._closed_paths(Product(D, E), Neg(Product(E, D)), _eng(w), reg) == []
    assert reg.retract(AntiCommute(D, Dz)).sign == -1
    assert T._closed_paths(Product(D, Dz), Neg(Product(Dz, D)), _eng(w), reg) == []


def test_wrong_fix_a_retract_that_ignores_the_sign(monkeypatch):
    """WRONG-FIX (the K-5 code): the retract drops the pair's relation whatever sign it names —
    ``retract(Commute(D, E))`` withdraws ``AntiCommute(D, E)`` and ``D·E = −E·D`` stops closing."""
    def drop_any(self, left, right, sign):
        bucket = self._props.get(self._relation_key(left, right))
        return None if bucket is None else bucket.drop(OrderRelation)

    monkeypatch.setattr(PropertyRegistry, "retract_relation", drop_any)
    w = _world()
    w["reg"].declare(AntiCommute(w["D"], w["E"]))
    assert w["reg"].retract(Commute(w["D"], w["E"])) is not None
    assert T._closed_paths(Product(w["D"], w["E"]), Neg(Product(w["E"], w["D"])), _eng(w), w["reg"]) == []


def test_one_relation_per_pair_and_the_same_relation_again_is_a_no_op():
    w = _world()
    D, E = w["D"], w["E"]
    w["reg"].declare(AntiCommute(D, E))
    w["reg"].declare(AntiCommute(E, D))
    w["reg"].declare(Commutator(D, E), Vanishes())
    with pytest.raises(ValueError, match="retract first"):
        w["reg"].declare(Commute(D, E))


def test_a_hidden_relation_licenses_nothing():
    w = _world()
    D, E = w["D"], w["E"]
    w["reg"].declare(AntiCommute(D, E))
    with w["reg"].axioms([Graded]):
        assert T._closed_paths(Product(D, E), Neg(Product(E, D)), _eng(w), w["reg"]) == []


# --------------------------------------------------------------------- #
# fix round 4: one statement, one verdict — d² = 0 in every spelling      #
# --------------------------------------------------------------------- #


def _d_spellings(w):
    """``{label: (lhs, on functions)}``: the applied and the operator spellings of ``d² = 0``, with neighbours
    (a flattened / nested product, a sum, a power, a constant multiple, a product inside an application)."""
    d, a, f2, iX = w["d"], w["a"], w["f2"], w["iX"]
    from jacopy.core.expr import Power

    (ak,) = forms("ak", degree=Degree.var("k"))
    dd = Product(d, d)
    return {
        "d(d(f2))": (Act(d, Act(d, f2)), True),
        "(d·d)(f2)": (Act(dd, f2), True),
        "d(d(a))": (Act(d, Act(d, a)), False),
        "d(d(w))": (Act(d, Act(d, w["w"])), False),
        "(d·d)(a)": (Act(dd, a), False),
        "(d·d)(w)": (Act(dd, w["w"]), False),
        "(d·d)(ak)": (Act(dd, ak), False),
        "d·d": (dd, False),
        "d·d·ι_X": (Product(d, d, iX), False),
        "ι_X·d·d": (Product(iX, d, d), False),
        "d·(d·ι_X)": (Product(d, Product(d, iX)), False),
        "2·d·d": (Product(Integer(2), d, d), False),
        "d·d + d·d": (Sum(dd, dd), False),
        "d**2": (Power(d, Integer(2)), False),
        "(d·d·ι_X)(w)": (Act(Product(d, d, iX), w["w"]), False),
    }


def _cited(w):
    from jacopy.central.tangent.cartan_rules import DSquaredZeroDefinition

    eng = _eng(w)
    eng.register(DSquaredZeroDefinition())
    return eng


@pytest.mark.parametrize("label", sorted(_d_spellings(_world())))
def test_d_squared_has_one_verdict_in_every_spelling(label):
    """The always-on engines prove ``d² = 0`` on functions (``(d·d)(f)`` unfolds to ``d(d(f))``); on forms and as
    an operator identity (a statement for every degree) it is the CITED theorem: open without it, closed with it
    on every path, the citation in ``theorems_cited`` — the applied and the operator spelling alike."""
    w = _world()
    lhs, on_functions = _d_spellings(w)[label]
    assert T._closed_paths(lhs, Z, _eng(w), w["reg"]) == (list(T.PATHS) if on_functions else []), label
    eng = _cited(w)
    assert T._closed_paths(lhs, Z, eng, w["reg"]) == list(T.PATHS), label
    if not on_functions:
        for path in ("prove", "search", "eas", "certify"):
            cited = T._run(path, lhs, Z, eng, w["reg"]).theorems_cited
            assert any("d² = 0" in p.name for p in cited), (label, path)


def _not_d_squared(w):
    """Products and powers of ``d`` that are NOT ``d² = 0``: ``d`` not adjacent to ``d`` (``d∘ι_X∘d = d∘L_X``,
    ``d(f·dω) = df∧dω``) and the first power (``d**1 = d``)."""
    from jacopy.core.expr import Power

    d, iX, f2 = w["d"], w["iX"], w["f2"]
    return {
        "nonadjacent": {"d·ι_X·d": Product(d, iX, d), "(d·ι_X)·d": Product(Product(d, iX), d),
                        "d·f2·d": Product(d, f2, d), "(d·ι_X·d)(w)": Act(Product(d, iX, d), w["w"])},
        "first power": {"d**1": Power(d, Integer(1)), "(d**1)(w)": Act(Power(d, Integer(1)), w["w"]),
                        "(d**1)(a)": Act(Power(d, Integer(1)), w["a"])},
    }


def test_the_cited_d_squared_needs_two_adjacent_d():
    """K1 r5 K-7 (mutant MG: "two d anywhere in the product"): the cited ``d² = 0`` closes a product only where two
    ``d`` stand next to each other; ``d·ι_X·d = 0`` and ``d·f2·d = 0`` are false and close on no path, with the
    citation or without it."""
    w = _world()
    for label, lhs in _not_d_squared(w)["nonadjacent"].items():
        assert T._closed_paths(lhs, Z, _cited(w), w["reg"]) == [], label
        assert T._closed_paths(lhs, Z, _eng(w), w["reg"]) == [], label


def test_the_cited_d_squared_needs_a_power_of_at_least_two():
    """K1 r5 K-7 (mutant MH: the power threshold lowered to 1): ``d**1`` is ``d``, and ``d**1 = 0``,
    ``(d**1)(w) = 0`` are false and close on no path, with the citation or without it."""
    w = _world()
    for label, lhs in _not_d_squared(w)["first power"].items():
        assert T._closed_paths(lhs, Z, _cited(w), w["reg"]) == [], label
        assert T._closed_paths(lhs, Z, _eng(w), w["reg"]) == [], label


@pytest.mark.parametrize("mutant", ["nonadjacent", "first power"])
def test_wrong_fix_the_cited_d_squared_shape_widened(mutant, monkeypatch):
    """WRONG-FIX (K1 r5 mutants MG and MH): the cited rule's shape widened — two ``d`` anywhere in a product, or a
    power from 1 — closes a false row of the guard above."""
    from jacopy.central.tangent.cartan_rules import DSquaredZeroDefinition
    from jacopy.core.expr import Power

    real = DSquaredZeroDefinition._matches_shape

    def widened(self, expr):
        if mutant == "nonadjacent" and isinstance(expr, Product):
            return sum(1 for x in expr.children if self._tm_d(x)) >= 2
        if mutant == "first power" and isinstance(expr, Power):
            k = expr.exponent_value()
            return self._tm_d(expr.base) and k is not None and k.denominator == 1 and k >= 1
        return real(self, expr)

    monkeypatch.setattr(DSquaredZeroDefinition, "_matches_shape", widened)
    w = _world()
    rows = _not_d_squared(w)[mutant]
    assert any(T._closed_paths(lhs, Z, _cited(w), w["reg"]) for lhs in rows.values()), mutant


def test_the_interior_square_closes_where_its_applied_spelling_closes():
    """``ι_X(ι_X(ω)) = 0`` closes on forms of a concrete degree (the evaluation's alternation), not on a form of
    symbolic degree; ``(ι_X·ι_X)(ω)`` has the same verdict on every path, and the bare ``ι_X·ι_X = 0`` — a
    statement for every degree, which no always-on rule makes — closes nowhere."""
    w = _world()
    iX, eng = w["iX"], _eng(w)
    (ak,) = forms("ak", degree=Degree.var("k"))
    ii = Product(iX, iX)
    for x in (w["a"], w["w"]):
        assert T._closed_paths(Act(iX, Act(iX, x)), Z, eng, w["reg"]) == list(T.PATHS)
        assert T._closed_paths(Act(ii, x), Z, eng, w["reg"]) == list(T.PATHS)
    assert T._closed_paths(Act(iX, Act(iX, ak)), Z, eng, w["reg"]) == []
    assert T._closed_paths(Act(ii, ak), Z, eng, w["reg"]) == []
    for lhs in (ii, Product(w["d"], iX, iX, w["d"])):
        assert T._closed_paths(lhs, Z, eng, w["reg"]) == []
        assert T._closed_paths(lhs, Z, _cited(w), w["reg"]) == []


@pytest.mark.parametrize("op", ["lie", "X", "D", "Dz"])
def test_no_other_square_closes_undeclared(op):
    w = _world()
    x = w[op]
    assert T._closed_paths(Product(x, x), Z, _eng(w), w["reg"]) == []
    assert T._closed_paths(Product(x, x), Z, _cited(w), w["reg"]) == []


def test_wrong_fix_a_square_closed_as_an_order_relation(monkeypatch):
    """WRONG-FIX (the AC step's operator square): the order judgment trades ``d`` past itself as a library
    square — ``d·d = 0`` closes in the always-on engine with no theorem cited, so the two spellings of ``d² = 0``
    on a form get two verdicts again."""
    import jacopy.central.objects.kind as K
    from jacopy.core.trust import same_value

    real = K.operator_relation

    def library_square(a, b, registry=None):
        if same_value(a, b) and same_value(a, CARTAN_TM.d):
            return Degree.const(1), "library_square"
        return real(a, b, registry)

    monkeypatch.setattr(K, "operator_relation", library_square)
    w = _world()
    assert T._closed_paths(Product(w["d"], w["d"]), Z, _eng(w), w["reg"]) != []
    assert T._closed_paths(Act(w["d"], Act(w["d"], w["a"])), Z, _eng(w), w["reg"]) == []
    assert not T._run("prove", Product(w["d"], w["d"]), Z, _eng(w), w["reg"]).theorems_cited


def test_wrong_fix_the_operator_spelling_left_out_of_the_cited_rule(monkeypatch):
    """WRONG-FIX: the cited ``d² = 0`` matching only the applied spelling — ``d·d = 0`` stays open with the theorem
    cited while ``d(d(a)) = 0`` closes: two verdicts for one statement."""
    from jacopy.central.tangent.cartan_rules import DSquaredZeroDefinition

    real = DSquaredZeroDefinition._matches_shape
    monkeypatch.setattr(DSquaredZeroDefinition, "_matches_shape",
                        lambda self, expr: isinstance(expr, Act) and real(self, expr))
    w = _world()
    assert T._closed_paths(Act(w["d"], Act(w["d"], w["a"])), Z, _cited(w), w["reg"]) == list(T.PATHS)
    assert T._closed_paths(Product(w["d"], w["d"]), Z, _cited(w), w["reg"]) != list(T.PATHS)


def test_wrong_fix_every_square_read_as_zero(monkeypatch):
    """WRONG-FIX: a general ``x·x = 0`` (every operator's square an order relation): ``Dz·Dz = 0`` closes —
    false."""
    import jacopy.central.objects.kind as K
    from jacopy.core.trust import same_value

    real = K.operator_relation
    monkeypatch.setattr(K, "operator_relation",
                        lambda a, b, registry=None: (Degree.const(1), "square") if same_value(a, b)
                        else real(a, b, registry))
    w = _world()
    assert T._closed_paths(Product(w["Dz"], w["Dz"]), Z, _eng(w), w["reg"]) != []


# --------------------------------------------------------------------- #
# design §4: the table of accepted and refused declarations              #
# --------------------------------------------------------------------- #

_ACCEPTED = {
    "two abstract atoms": lambda w: AntiCommute(w["D"], w["E"]),
    "an abstract atom and d": lambda w: Commute(w["D"], w["d"]),
    "an abstract atom and ι_X": lambda w: AntiCommute(w["D"], w["iX"]),
    "an abstract atom and L_X": lambda w: Commute(w["lie"], w["D"]),
    "an abstract atom and a vector field": lambda w: Commute(w["D"], w["X"]),
    "an abstract square": lambda w: AntiCommute(w["Dz"], w["Dz"]),
}

_REFUSED = {
    "two library operators": (lambda w: AntiCommute(w["d"], w["iX"]), "would make L_X = 0"),
    "two vector fields": (lambda w: Commute(w["X"], w["Y"]),
                          "is the Lie bracket .X, Y. of two vector fields; that it vanishes (coordinate fields) is "
                          "a consistent hypothesis, not a library theorem"),
    "a library square": (lambda w: AntiCommute(w["d"], w["d"]), "d∘d = 0 is the library's theorem d² = 0"),
    "the square of L_X": (lambda w: AntiCommute(w["lie"], w["lie"]), "L_X∘L_X and X∘X are no zero"),
    "the square of a vector field": (lambda w: AntiCommute(w["X"], w["X"]), "L_X∘L_X and X∘X are no zero"),
    "an operator and a form": (lambda w: AntiCommute(w["D"], w["a"]), "what is meant is D(a) = 0"),
    "a library operator and a function": (lambda w: Commute(w["d"], w["f2"]), "what is meant is d(f2) = 0"),
    "an operator and a plain symbol": (lambda w: AntiCommute(w["s"], w["E"]), "what is meant is E(s) = 0"),
    "two forms": (lambda w: AntiCommute(w["a"], w["b"]), "comes from their degrees"),
    "two plain symbols": (lambda w: AntiCommute(w["s"], w["t"]), "comes from their degrees"),
    "a composite operator": (lambda w: AntiCommute(Product(w["D"], w["E"]), w["F"]), "ATOMS"),
    "Commute(D, D)": (lambda w: Commute(w["D"], w["D"]), "states nothing"),
}


@pytest.mark.parametrize("label", sorted(_ACCEPTED))
def test_an_accepted_relation_is_stored(label):
    w = _world()
    before = len(w["reg"])
    w["reg"].declare(_ACCEPTED[label](w))
    assert len(w["reg"]) == before + 1


@pytest.mark.parametrize("label", sorted(_REFUSED))
def test_a_refused_relation_says_why_and_changes_nothing(label):
    w = _world()
    before = len(w["reg"])
    make, why = _REFUSED[label]
    with pytest.raises(ConflictingDeclarationError, match=why.replace("(", r"\(").replace(")", r"\)")):
        w["reg"].declare(make(w))
    assert len(w["reg"]) == before


def test_vanishes_and_the_stored_relation_are_read_on_their_one_subject_only():
    w = _world()
    before = len(w["reg"])
    for subject in (w["a"], w["D"], Product(w["D"], w["E"])):
        with pytest.raises(ConflictingDeclarationError, match="order relation of two operator atoms"):
            w["reg"].declare(subject, Vanishes())
    with pytest.raises(ConflictingDeclarationError):
        w["reg"].declare(Commutator(w["D"], w["E"]), OrderRelation(-1, "D∘E = −E∘D"))  # only through a statement
    with pytest.raises(ConflictingDeclarationError):
        w["reg"].declare_for_class(Derivation, Vanishes())
    with pytest.raises(ConflictingDeclarationError):
        w["reg"].declare_for_predicate(lambda e: True, OrderRelation(-1, "x"))
    with pytest.raises(ConflictingDeclarationError):
        w["reg"].declare(Commutator(w["d"], w["iX"]), Vanishes())  # [d, ι_X] = L_X: two library operators
    assert len(w["reg"]) == before


_AC_SUBJECTS = {
    # (subject, the guidance the refusal names)
    "an abstract derivation": (lambda w: w["D"], "AntiCommute(D, E)"),
    "d": (lambda w: w["d"], "AntiCommute(D, E)"),
    "ι_X": (lambda w: w["iX"], "AntiCommute(D, E)"),
    "a vector field": (lambda w: w["X"], "AntiCommute(D, E)"),
    "a 1-form": (lambda w: w["a"], "Graded(2*j + 1)"),
    "a 2-form": (lambda w: w["w"], "Graded(2*j + 1)"),
    "a form of degree n": (lambda w: Form("an", degree=N), "Graded(2*j + 1)"),
    "a bivector": (lambda w: p_vectors("P", degree=2)[0], "Graded(2*j + 1)"),
    "a 1-vector (a vector field)": (lambda w: p_vectors("V", degree=1)[0], "AntiCommute(D, E)"),
    "a function": (lambda w: w["f2"], "Graded(2*j + 1)"),
    "a plain symbol": (lambda w: w["s"], "declare an odd Graded degree (Graded(1), or Graded(2*j + 1) for a "
                                         "symbolic one), an element of that degree of a graded-commutative algebra"),
}


@pytest.mark.parametrize("label", sorted(_AC_SUBJECTS))
def test_anticommuting_is_refused_on_every_subject_naming_what_to_declare(label):
    w = _world()
    before = len(w["reg"])
    make, guide = _AC_SUBJECTS[label]
    with pytest.raises(ConflictingDeclarationError, match="AntiCommuting declaration was removed") as err:
        w["reg"].declare(make(w), AntiCommuting())
    assert guide in str(err.value)
    assert len(w["reg"]) == before


@pytest.mark.parametrize("route", ["Derivation", "VectorField", "Form", "Symbol", "predicate", "subclass"])
def test_anticommuting_is_refused_on_every_route(route):
    reg = PropertyRegistry()
    with pytest.raises(ConflictingDeclarationError, match="AntiCommuting declaration was removed"):
        if route == "predicate":
            reg.declare_for_predicate(lambda e: True, AntiCommuting())
        elif route == "subclass":
            class MyAC(AntiCommuting):
                pass

            reg.declare(Symbol("s"), MyAC())
        else:
            reg.declare_for_class({"Derivation": Derivation, "VectorField": VectorField, "Form": Form,
                                   "Symbol": Symbol}[route], AntiCommuting())
    assert len(reg) == 0


def test_wrong_fix_without_the_refusal_the_unread_guard_still_refuses_and_nothing_reads_it(monkeypatch):
    """WRONG-FIX (a second channel): the refusal switched off — the unread-declaration guard refuses it too (its
    row is "removed"); with both off the declaration is stored and NOTHING reads it: ``D·D = 0`` stays open."""
    w = _world()
    monkeypatch.setattr(PropertyRegistry, "_removed_declaration_refusal", staticmethod(lambda *a, **k: None))
    with pytest.raises(ConflictingDeclarationError, match="AntiCommute\\(D, E\\).*would be lost"):
        w["reg"].declare(w["D"], AntiCommuting())
    monkeypatch.setattr(PropertyRegistry, "_unread_declaration_conflict", lambda self, *a, **k: None)
    w["reg"].declare(w["D"], AntiCommuting())
    assert T._closed_paths(Product(w["D"], w["D"]), Z, _eng(w), w["reg"]) == []


_GC_SUBJECTS = {
    # every kind of subject: values of each kind, operators, compounds
    "a 1-form": lambda w: w["a"],
    "a 2-form": lambda w: w["w"],
    "a function": lambda w: w["f2"],
    "a plain symbol": lambda w: w["s"],
    "a bivector": lambda w: p_vectors("P", degree=2)[0],
    "a 3-vector": lambda w: p_vectors("V", degree=3)[0],
    "an abstract derivation": lambda w: w["D"],
    "d": lambda w: w["d"],
    "ι_X": lambda w: w["iX"],
    "a vector field": lambda w: w["X"],
    "a product of two forms": lambda w: Product(w["a"], w["b"]),
    "a wedge": lambda w: Wedge(w["a"], w["b"]),
    "a composition": lambda w: Product(w["D"], w["E"]),
}
#: what the refusal names instead: the degrees of two values, the relation of two operators, no law of the mixed
#: multivector-form product
_GC_GUIDANCE = ("Graded(k)", "forms(..., degree=k)", "AntiCommute(D, E)",
                "for a multivector and a form no swap of their product is certified")


@pytest.mark.parametrize("label", sorted(_GC_SUBJECTS))
def test_graded_commutative_is_refused_on_every_subject_naming_what_to_declare(label):
    w = _world()
    before = len(w["reg"])
    with pytest.raises(ConflictingDeclarationError, match="GradedCommutative declaration was removed") as err:
        w["reg"].declare(_GC_SUBJECTS[label](w), GradedCommutative())
    for guide in _GC_GUIDANCE:
        assert guide in str(err.value), guide
    assert len(w["reg"]) == before


@pytest.mark.parametrize("route", ["Symbol", "Form", "PVector", "Derivation", "VectorField", "Expr", "Atom",
                                   "predicate", "subclass"])
def test_graded_commutative_is_refused_on_every_route(route):
    from jacopy.central.objects.multivector import PVector
    from jacopy.core.expr import Atom, Expr

    reg = PropertyRegistry()
    with pytest.raises(ConflictingDeclarationError, match="GradedCommutative declaration was removed"):
        if route == "predicate":
            reg.declare_for_predicate(lambda e: True, GradedCommutative())
        elif route == "subclass":
            class MyGC(GradedCommutative):
                pass

            reg.declare(Symbol("s"), MyGC())
        else:
            reg.declare_for_class({"Symbol": Symbol, "Form": Form, "PVector": PVector, "Derivation": Derivation,
                                   "VectorField": VectorField, "Expr": Expr, "Atom": Atom}[route],
                                  GradedCommutative())
    assert len(reg) == 0


def _experiment_k():
    """Experiment K (CIKTI-DANISMA-2026-12-02 SENTEZ §9.1): ``a`` a 1-form, ``V`` a 3-vector, ``X`` a vector
    field, one registry."""
    w = _world()
    (V,) = p_vectors("V", degree=3)
    a, X = w["a"], w["X"]
    return w, a, V, X


def _experiment_k_evaluations(a, V, X):
    """The library's own evaluations of the mixed product: ``a·V`` is the Λ³TM-valued 1-form ``a ⊗ V``, and
    both orders evaluate on ``X`` to ``a(X)·V``."""
    from jacopy.core.multi_eval import MultiEval

    return ((MultiEval(Product(a, V), X), Product(MultiEval(a, X), V)),
            (MultiEval(Product(V, a), X), Product(MultiEval(a, X), V)))


def test_experiment_k_the_mixed_product_of_a_form_and_a_multivector_has_no_sign():
    """Experiment K regression (fix round 5, item 1): the marker is refused on the 1-form and on the 3-vector, the
    swap ``a·V = −(V·a)`` closes on no path, and in the same registry the library's own evaluations
    ``(a·V)(X) = a(X)·V`` and ``(V·a)(X) = a(X)·V`` close on every path (with the swap they forced ``V = −V``);
    ``(V·a)(X) = −a(X)·V`` stays open."""
    w, a, V, X = _experiment_k()
    for x in (a, V):
        with pytest.raises(ConflictingDeclarationError, match="GradedCommutative declaration was removed"):
            w["reg"].declare(x, GradedCommutative())
    eng = _eng(w)
    assert T._closed_paths(Product(a, V), Neg(Product(V, a)), eng, w["reg"]) == []
    for lhs, rhs in _experiment_k_evaluations(a, V, X):
        assert T._closed_paths(lhs, rhs, eng, w["reg"]) == list(T.PATHS), (lhs, rhs)
    (lhs, rhs), = _experiment_k_evaluations(a, V, X)[1:]
    assert T._closed_paths(lhs, Neg(rhs), eng, w["reg"]) == []


def test_wrong_fix_a_koszul_sign_for_the_mixed_product(monkeypatch):
    """WRONG-FIX (the removed reading, now without a declaration): THE order judgment's typing step gives every
    pair that is no composition the Koszul sign of the degrees — ``a·V = −(V·a)`` closes where the library's own
    evaluations of both orders close too (the contradiction of experiment K)."""
    import jacopy.central.calculus.scalars as S
    from jacopy.algorithms.sort_product import _degree_of
    from jacopy.central.objects.kind import signed_swap_reading
    from jacopy.proof.judgment import Status, Verdict

    real = S._order_by_typing

    def koszul_for_every_value(a, b, registry, *, module=False):
        if not module and signed_swap_reading(a, b, registry) == "graded":
            return Verdict(Status.DEFINED, "koszul"), _degree_of(a, registry) * _degree_of(b, registry)
        return real(a, b, registry, module=module)

    monkeypatch.setattr(S, "_order_by_typing", koszul_for_every_value)
    w, a, V, X = _experiment_k()
    eng = _eng(w)
    assert T._closed_paths(Product(a, V), Neg(Product(V, a)), eng, w["reg"]) != []
    for lhs, rhs in _experiment_k_evaluations(a, V, X):
        assert T._closed_paths(lhs, rhs, eng, w["reg"]) != []


def test_wrong_fix_without_the_graded_commutative_refusal_nothing_reads_it(monkeypatch):
    """WRONG-FIX (a second channel): the refusal switched off — the unread-declaration guard refuses it too (its
    row is "removed"); with both off the marker is stored on the 1-form and the 3-vector and NOTHING reads it: the
    swap of experiment K stays open."""
    w, a, V, X = _experiment_k()
    monkeypatch.setattr(PropertyRegistry, "_removed_declaration_refusal", staticmethod(lambda *a, **k: None))
    with pytest.raises(ConflictingDeclarationError, match="no swap of their product is certified.*would be lost"):
        w["reg"].declare(a, GradedCommutative())
    monkeypatch.setattr(PropertyRegistry, "_unread_declaration_conflict", lambda self, *a, **k: None)
    for x in (a, V):
        w["reg"].declare(x, GradedCommutative())
    assert T._closed_paths(Product(a, V), Neg(Product(V, a)), _eng(w), w["reg"]) == []


# --------------------------------------------------------------------- #
# §4 mutants: a refused row accepted, a parity read as a licence         #
# --------------------------------------------------------------------- #


def test_wrong_fix_two_library_operators_accepted(monkeypatch):
    """WRONG-FIX: the table's "two library operators" row relaxed — ``AntiCommute(d, ι_X)`` (false: L_X ≠ 0)
    is stored and ``d·ι_X = −ι_X·d`` closes."""
    import jacopy.central.objects.kind as K

    monkeypatch.setattr(K, "relation_refusal", lambda left, right, sign: None)
    w = _world()
    d, iX = w["d"], w["iX"]
    w["reg"].declare(AntiCommute(d, iX))
    assert T._closed_paths(Product(d, iX), Neg(Product(iX, d)), _eng(w), w["reg"]) != []


def test_wrong_fix_an_operator_and_a_form_accepted(monkeypatch):
    """WRONG-FIX: the "operator and value" row relaxed — ``D·a = −a·D`` closes."""
    import jacopy.central.objects.kind as K

    real = K.relation_refusal
    monkeypatch.setattr(K, "relation_refusal",
                        lambda left, right, sign: None if "value" in (K.relation_subject(left),
                                                                      K.relation_subject(right))
                        else real(left, right, sign))
    w = _world()
    w["reg"].declare(AntiCommute(w["D"], w["a"]))
    assert T._closed_paths(Product(w["D"], w["a"]), Neg(Product(w["a"], w["D"])), _eng(w), w["reg"]) != []


def test_wrong_fix_a_parity_read_as_a_licence_in_a_composition(monkeypatch):
    """WRONG-FIX (the removed reading): two operators of odd degree anticommute by their parity — ``D·E = −E·D``
    and ``D·D = 0`` close with no relation behind them (both false: ``D∘D = ½[D, D]``)."""
    import jacopy.central.objects.kind as K

    real = K.operator_relation

    def by_parity(a, b, registry=None):
        found = real(a, b, registry)
        if found is not None:
            return found
        da, db = getattr(a, "degree", None), getattr(b, "degree", None)
        if isinstance(da, Degree) and isinstance(db, Degree) and (da * db).parity() == 1:
            return Degree.const(1), "parity"
        return None

    monkeypatch.setattr(K, "operator_relation", by_parity)
    w = _world()
    assert T._closed_paths(Product(w["D"], w["D"]), Z, _eng(w), w["reg"]) != []
    assert T._closed_paths(Product(w["D"], w["E"]), Neg(Product(w["E"], w["D"])), _eng(w), w["reg"]) != []


# --------------------------------------------------------------------- #
# graded symbols: the sign is the degree law's (fix round 5: no marker)   #
# --------------------------------------------------------------------- #


def _symbols(reg, **degrees):
    out = {}
    for name, deg in degrees.items():
        s = Symbol(name)
        reg.declare(s, Graded(deg))
        out[name] = s
    return out


def test_a_pair_of_graded_symbols_swaps_by_the_degree_law():
    """A plain symbol declared ``Graded(k)`` is typed like a k-form (the library's convention), so the Koszul sign
    of the pair is THE degree law's and the verdict rests on the two ``Graded`` declarations; mixed degrees give
    ``+``, the wrong sign stays open, and next to an operator the product is a composition (no sign)."""
    w = _world()
    s = _symbols(w["reg"], p=1, q=1, r=2)
    p, q, r = s["p"], s["q"], s["r"]
    _closed_with(Product(p, q), Neg(Product(q, p)), w, "Graded(degree=1) on p")
    _closed_with(Product(p, q), Neg(Product(q, p)), w, "Graded(degree=1) on q")
    _closed_with(Product(p, p), Z, w, "Graded(degree=1) on p")
    _closed_with(Product(p, r), Product(r, p), w, "Graded(degree=2) on r")
    assert T._closed_paths(Product(p, r), Neg(Product(r, p)), _eng(w), w["reg"]) == []
    assert T._closed_paths(Product(p, q), Product(q, p), _eng(w), w["reg"]) == []
    assert T._closed_paths(Product(p, w["D"]), Neg(Product(w["D"], p)), _eng(w), w["reg"]) == []


def test_a_symbolic_odd_degree_is_declared_by_its_degree():
    w = _world()
    s = _symbols(w["reg"], p=2 * J + 1, q=1, m=N)
    p, q, m = s["p"], s["q"], s["m"]
    _closed_with(Product(p, q), Neg(Product(q, p)), w, "on p")
    for rhs in (Product(q, m), Neg(Product(q, m))):  # |m| = n: the sign is undecided
        assert T._closed_paths(Product(m, q), rhs, _eng(w), w["reg"]) == []


def test_a_form_of_symbolic_degree_is_odd_by_its_own_degree_only():
    """Completeness loss 18 (AC step): a form built with an odd degree expression signs (``b∧c = −c∧b``); a form of
    degree ``k`` declared ``Graded(2*j + 1)`` does not — the declaration is the equation ``k = 2j + 1`` the verdict
    would require, never the form's parity (Q-T00-2)."""
    w = _world()
    K, M = Degree.var("k"), Degree.var("m")
    b, c = Form("b", degree=2 * J + 1), Form("c", degree=2 * M + 1)
    assert T._closed_paths(Wedge(b, c), Neg(Wedge(c, b)), _eng(w), w["reg"]) == list(T.PATHS)
    assert T._closed_paths(Wedge(b, b), Z, _eng(w), w["reg"]) == list(T.PATHS)
    bk, cm = Form("bk", degree=K), Form("cm", degree=M)
    w["reg"].declare(bk, Graded(2 * J + 1))
    w["reg"].declare(cm, Graded(2 * Degree.var("i") + 1))
    assert T._closed_paths(Wedge(bk, cm), Neg(Wedge(cm, bk)), _eng(w), w["reg"]) == []


def test_two_symbols_of_no_degree_have_no_sign():
    """A degree is what signs a swap: two plain symbols of no degree trade places on no path."""
    w = _world()
    s, t = w["s"], w["t"]
    for rhs in (Product(t, s), Neg(Product(t, s))):
        assert T._closed_paths(Product(s, t), rhs, _eng(w), w["reg"]) == []


class _MySymbol(Symbol):
    pass


@pytest.mark.parametrize("cls", [Symbol, _MySymbol], ids=["Symbol", "a caller's Symbol class"])
@pytest.mark.parametrize("degree", [1, -1])
def test_a_graded_symbol_swap_names_its_degree_and_the_absent_noncommuting(cls, degree):
    """KT r4 K-4 / K1 r5 K-6 (fix round 5): the Koszul swap of two graded symbols rests on their ``Graded``
    declarations and on the absence of ``NonCommuting`` (the algebra is graded commutative), both in ``requires``
    on every path — for a caller's symbol class and a negative degree alike; no record glosses the declaration as
    "graded commutative" (no such declaration exists). ``NonCommuting`` is the way out for an algebra that is not
    graded commutative (Clifford generators): the swap stays open."""
    w = _world()
    reg = w["reg"]
    p, q = cls("p"), cls("q")
    for x in (p, q):
        reg.declare(x, Graded(degree))
    _closed_with(Product(p, q), Neg(Product(q, p)), w, f"Graded(degree={degree}) on p")
    _closed_with(Product(p, q), Neg(Product(q, p)), w, "p has no NonCommuting declared")
    for path in T.PATHS:
        assert "graded commutative" not in _requires(T._run(path, Product(p, q), Neg(Product(q, p)), _eng(w), reg))
    assert T._closed_paths(Product(p, q), Product(q, p), _eng(w), reg) == []
    w = _world()
    reg = w["reg"]
    e1, e2 = cls("e1"), cls("e2")
    for x in (e1, e2):
        reg.declare(x, Graded(degree))
    reg.declare(e1, NonCommuting())
    for lhs, rhs in ((Product(e1, e2), Neg(Product(e2, e1))), (Product(e1, e1), Z), (Wedge(e1, e1), Z)):
        assert T._closed_paths(lhs, rhs, _eng(w), reg) == [], (lhs, rhs)
    res = T._run("prove", Product(e1, e2), Neg(Product(e2, e1)), _eng(w), reg)
    assert "graded commutative" not in _requires(res)


# --------------------------------------------------------------------- #
# design §8.5: the wedge verdicts are the degree law's                   #
# --------------------------------------------------------------------- #


def test_the_wedge_verdicts_are_unchanged():
    w = _world()
    a, b = w["a"], w["b"]
    o1, o2 = Symbol("o1"), Symbol("o2")
    for o in (o1, o2):
        w["reg"].declare(o, Graded(1))
    for lhs, rhs in ((Wedge(a, b), Neg(Wedge(b, a))), (Wedge(a, a), Z), (Product(a, b), Neg(Product(b, a))),
                     (Product(o1, o2), Neg(Product(o2, o1))), (Product(o1, o1), Z), (Product(o1, a), Neg(Product(a, o1)))):
        assert T._closed_paths(lhs, rhs, _eng(w), w["reg"]) == list(T.PATHS), (lhs, rhs)


# --------------------------------------------------------------------- #
# design §8.7: no library code reads a removed declaration except to refuse it (AntiCommuting; fix round 5:
# GradedCommutative)
# --------------------------------------------------------------------- #

_REMOVED = ("AntiCommuting", "GradedCommutative")


def _removed_users(sources, name):
    """``(file, function or "<module>")`` of every reference to the name ``name`` in library code (an import, a
    load, an attribute), the class definition itself aside."""
    out = set()
    for rel, tree in sources:
        owner = {}
        for fn in ast.walk(tree):  # breadth first: an inner function's name overrides its enclosing one's
            if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                for n in ast.walk(fn):
                    owner[id(n)] = fn.name
        for n in ast.walk(tree):
            hit = ((isinstance(n, ast.Name) and n.id == name)
                   or (isinstance(n, ast.Attribute) and n.attr == name)
                   or (isinstance(n, ast.alias) and n.name == name)
                   or (isinstance(n, ast.Constant) and n.value == name))
            if hit:
                out.add((rel, owner.get(id(n), "<module>")))
    return out


def _library_sources():
    for path in sorted(ROOT.rglob("*.py")):
        yield path.relative_to(ROOT).as_posix(), ast.parse(path.read_text(encoding="utf-8"))


#: the readers table that names it "removed" (THE refusal reads its rows) and the export of the class (THE design:
#: the class stays importable so that the refusal can say what to declare) — and nothing else
_REFUSERS = {
    ("core/registry.py", "declaration_readers"),
    ("core/__init__.py", "<module>"),
}


@pytest.mark.parametrize("name", _REMOVED)
def test_no_library_code_reads_a_removed_declaration_except_to_refuse_it(name):
    assert _removed_users(_library_sources(), name) == _REFUSERS


@pytest.mark.parametrize("name", _REMOVED)
@pytest.mark.parametrize("src", [
    "def order_profile(n, registry):\n    return registry.lookup(n, {name}).prop is not None\n",
    "from jacopy.core.properties import {name}\n",
    "def reader(n, registry):\n    return registry.has(n, getattr(properties, '{name}'))\n",
], ids=["lookup", "import", "getattr by name"])
def test_wrong_fix_a_second_reader_of_a_removed_declaration_is_red(src, name):
    sources = list(_library_sources()) + [("central/calculus/scalars.py", ast.parse(src.format(name=name)))]
    assert _removed_users(sources, name) != _REFUSERS
