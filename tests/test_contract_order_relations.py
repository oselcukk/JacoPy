"""Order relations of operators; the per-object ``AntiCommuting`` removed (K-SAG F26-T, the AC step).

To anticommute is a relation between two objects in a given product, not a property of one; a parity is read
from the degree alone.

* ``AntiCommuting`` is refused on every declaration route (exact, class, predicate), naming what to declare
  instead: an operator its relation (``AntiCommute(D, E)``), a form / multivector its degree, a plain symbol
  ``GradedCommutative`` and an odd degree. The class stays importable.
* An operator composition trades places only by an order RELATION of the two: the caller's axiom
  (``AntiCommute``, ``Commute``, ``Commutator(D, E)`` + ``Vanishes``, ``declare_anticommuting``) between two
  abstract operator atoms or an abstract one and a library operator; refused between two library operators, an
  operator and a value, two values, a compound and anything. A verdict that uses one carries
  ``caller axiom: <statement>`` in its ``requires`` on every path (prove, search, EAS, certify, show_equal),
  inside a longer product too; a retract withdraws it. A square the library proves zero (``d∘d``, ``ι_X∘ι_X``)
  closes without a declaration (AC step ruling 2) — no general ``x·x = 0``.
* ``GradedCommutative``: refused on an operator; read for a pair of values that both carry it (both
  declarations in ``requires``); a one-sided declaration gives no sign and is named in the reason.
* The wedge verdicts are the degree law's: ``a∧b = −b∧a``, ``a∧a = 0``, ``o1·o2 = −o2·o1`` (``Graded(1)``).
* Static ratchet: no library code reads ``AntiCommuting`` except to refuse it.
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
    AntiCommute, AntiCommuting, Commute, Graded, GradedCommutative, OrderRelation, Vanishes,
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
# AC step ruling 2: the library's own squares, no general x·x = 0        #
# --------------------------------------------------------------------- #


@pytest.mark.parametrize("op", ["d", "iX"])
def test_a_square_the_library_proves_applied_closes_undeclared(op):
    w = _world()
    x = w[op]
    assert T._closed_paths(Product(x, x), Z, _eng(w), w["reg"]) == list(T.PATHS)
    applied = Act(x, Act(x, w["f2"] if op == "d" else w["w"]))
    assert T._closed_paths(applied, Z, _eng(w), w["reg"]) == list(T.PATHS)  # the theorem it spells


@pytest.mark.parametrize("op", ["lie", "X", "D", "Dz"])
def test_no_other_square_closes_undeclared(op):
    w = _world()
    x = w[op]
    assert T._closed_paths(Product(x, x), Z, _eng(w), w["reg"]) == []


def test_wrong_fix_every_square_read_as_zero(monkeypatch):
    """WRONG-FIX: a general ``x·x = 0`` (the library-square source for every operator): ``Dz·Dz = 0`` and
    ``X·X = 0`` close — both false."""
    import jacopy.central.objects.kind as K

    monkeypatch.setattr(K, "_library_square_zero", lambda x: True)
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
    "two library operators": (lambda w: AntiCommute(w["d"], w["iX"]), "library theorem"),
    "two vector fields": (lambda w: Commute(w["X"], w["Y"]), "library theorem"),
    "a library square": (lambda w: AntiCommute(w["d"], w["d"]), "square is the library's"),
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
    "a plain symbol": (lambda w: w["s"], "GradedCommutative and an odd Graded"),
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


@pytest.mark.parametrize("subject", ["D", "d", "X", "iX"])
def test_graded_commutative_is_refused_on_an_operator(subject):
    w = _world()
    with pytest.raises(ConflictingDeclarationError, match="composition is not graded commutative"):
        w["reg"].declare(w[subject], GradedCommutative())
    for cls in (Derivation, VectorField):
        with pytest.raises(ConflictingDeclarationError, match="composition is not graded commutative"):
            w["reg"].declare_for_class(cls, GradedCommutative())


def test_graded_commutative_by_a_predicate_on_an_operator_is_refused_where_read():
    w = _world()
    D, E = w["D"], w["E"]
    w["reg"].declare_for_predicate(lambda e: e is D or e is E, GradedCommutative())
    assert T._closed_paths(Product(D, E), Neg(Product(E, D)), _eng(w), w["reg"]) == []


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
# GradedCommutative: both sides, records, one-sided named (ruling 3)     #
# --------------------------------------------------------------------- #


def _symbols(reg, **degrees):
    out = {}
    for name, deg in degrees.items():
        s = Symbol(name)
        reg.declare(s, Graded(deg))
        reg.declare(s, GradedCommutative())
        out[name] = s
    return out


def test_a_pair_of_graded_commutative_symbols_swaps_by_the_degree_law():
    """A plain symbol declared ``Graded(k)`` is typed like a k-form (the library's convention), so the Koszul sign
    of the pair is THE degree law's and the verdict rests on the two ``Graded`` declarations; mixed degrees give
    ``+``, the wrong sign stays open."""
    w = _world()
    s = _symbols(w["reg"], p=1, q=1, r=2)
    p, q, r = s["p"], s["q"], s["r"]
    _closed_with(Product(p, q), Neg(Product(q, p)), w, "Graded(degree=1) on p")
    _closed_with(Product(p, q), Neg(Product(q, p)), w, "Graded(degree=1) on q")
    _closed_with(Product(p, p), Z, w, "Graded(degree=1) on p")
    _closed_with(Product(p, r), Product(r, p), w, "Graded(degree=2) on r")
    assert T._closed_paths(Product(p, r), Neg(Product(r, p)), _eng(w), w["reg"]) == []
    assert T._closed_paths(Product(p, q), Product(q, p), _eng(w), w["reg"]) == []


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


def test_two_ungraded_graded_commutative_symbols_have_no_sign():
    """``GradedCommutative`` gives no degree: two declared symbols of no degree trade places on no path."""
    w = _world()
    s, t = w["s"], w["t"]
    for x in (s, t):
        w["reg"].declare(x, GradedCommutative())
    for rhs in (Product(t, s), Neg(Product(t, s))):
        assert T._closed_paths(Product(s, t), rhs, _eng(w), w["reg"]) == []


def test_a_one_sided_graded_commutative_gives_no_sign_and_is_named():
    w = _world()
    reg = w["reg"]
    s, t = w["s"], w["t"]
    reg.declare(s, GradedCommutative())
    for path in ("prove", "search"):
        res = T._run(path, Product(s, t), Product(t, s), _eng(w), reg)
        assert res.status == "RESIDUAL"
        assert "s declared GradedCommutative but t not" in res.reason, res.reason


def test_wrong_fix_a_one_sided_report_dropped(monkeypatch):
    import jacopy.central.calculus.scalars as S

    monkeypatch.setattr(S, "one_sided_graded_commutative", lambda expr, registry: ())
    w = _world()
    w["reg"].declare(w["s"], GradedCommutative())
    res = T._run("prove", Product(w["s"], w["t"]), Product(w["t"], w["s"]), _eng(w), w["reg"])
    assert "GradedCommutative" not in res.reason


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
# design §8.7: no library code reads AntiCommuting except to refuse it   #
# --------------------------------------------------------------------- #


def _anticommuting_users(sources):
    """``(file, function or "<module>")`` of every reference to the name ``AntiCommuting`` in library code (an
    import, a load, an attribute), the class definition itself aside."""
    out = set()
    for rel, tree in sources:
        owner = {}
        for fn in ast.walk(tree):  # breadth first: an inner function's name overrides its enclosing one's
            if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                for n in ast.walk(fn):
                    owner[id(n)] = fn.name
        for n in ast.walk(tree):
            hit = ((isinstance(n, ast.Name) and n.id == "AntiCommuting")
                   or (isinstance(n, ast.Attribute) and n.attr == "AntiCommuting")
                   or (isinstance(n, ast.alias) and n.name == "AntiCommuting")
                   or (isinstance(n, ast.Constant) and n.value == "AntiCommuting"))
            if hit:
                out.add((rel, owner.get(id(n), "<module>")))
    return out


def _library_sources():
    for path in sorted(ROOT.rglob("*.py")):
        yield path.relative_to(ROOT).as_posix(), ast.parse(path.read_text(encoding="utf-8"))


#: the refusal, the readers table that names it "removed", and the export of the class (THE design: the class
#: stays importable so that the refusal can say what to declare) — and nothing else
_REFUSERS = {
    ("core/registry.py", "_removed_declaration_refusal"),
    ("core/registry.py", "declaration_readers"),
    ("core/__init__.py", "<module>"),
}


def test_no_library_code_reads_anticommuting_except_to_refuse_it():
    assert _anticommuting_users(_library_sources()) == _REFUSERS


@pytest.mark.parametrize("src", [
    "def order_profile(n, registry):\n    return registry.lookup(n, AntiCommuting).prop is not None\n",
    "from jacopy.core.properties import AntiCommuting\n",
    "def reader(n, registry):\n    return registry.has(n, getattr(properties, 'AntiCommuting'))\n",
], ids=["lookup", "import", "getattr by name"])
def test_wrong_fix_a_second_anticommuting_reader_is_red(src):
    sources = list(_library_sources()) + [("central/calculus/scalars.py", ast.parse(src))]
    assert _anticommuting_users(sources) != _REFUSERS
