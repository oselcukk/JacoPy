"""The degree / order reading judge, gate round 2 (K-SAG F26-T T0; K1 r2 and KT r2 findings).

* ``AntiCommuting`` is a parity reading WITH the registry (ruling 1): the degrees it must read odd are the
  node's operator and exterior degree and the ``Graded`` declared for it; "odd" conditions are integer
  equations solved together with every ``Graded`` equation of the registry. A vector field is degree 0 in a
  composition product and 1 in a wedge: no product reads it odd in both, so ``AntiCommuting`` is refused on it.
* The joint system is decided EXACTLY over the integers, a product of degree variables is never read as
  solvable, the check runs on every declaration route (a caller's node or class too) and blames the
  declaration that makes the system inconsistent; a reading judges only the part of the system it touches
  (ruling 2).
* A caller's predicate that raises on a node does not match it (ruling 3).
* ``Typed`` gives one answer per question however it is spelled; its degree equations are solved with the
  registry's (ruling 6).
* The judge reads a compound operator / tensor by the degree law's own graded law (ruling 7).
"""
from __future__ import annotations

import os
import sys

import pytest

from jacopy.algebra.derivation import Act, Derivation, degree_of
from jacopy.central.objects import forms, p_vectors
from jacopy.central.objects.form import Form
from jacopy.central.objects.kind import degree_reading, kind_of
from jacopy.central.objects.vector_field import VectorField
from jacopy.core.expr import Integer, Neg, Product, Sum, Symbol
from jacopy.core.properties import AntiCommuting, Graded, Scalar, Symmetric
from jacopy.core.registry import PropertyRegistry
from jacopy.core.symbolic_degree import Degree
from jacopy.core.tensor_product import TensorProduct
from jacopy.core.wedge import Wedge
from jacopy.errors import ConflictingDeclarationError
from jacopy.proof.judgment import Status, Typed, judge

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_contract_degree_judge as T  # noqa: E402

N, M, K, J = (Degree.var(v) for v in "nmkj")
Z = Integer(0)


@pytest.fixture
def no_guards(monkeypatch):
    """Every declaration-time guard switched off (the joint degree check too): the reading alone must hold."""
    for name in ("_order_declaration_conflict", "_unread_declaration_conflict", "_degree_system_conflict"):
        monkeypatch.setattr(PropertyRegistry, name, lambda self, prop, expr=None, cls=None: None)


def _tan(w):
    from jacopy.central.tangent.tangent_expansion import tangent_engine

    return tangent_engine(registry=w["reg"])


def _requires_text(res) -> str:
    return " | ".join(str(q) for q in res.requires)


# --------------------------------------------------------------------- #
# ruling 1a / 1b: AntiCommuting read with the registry                   #
# --------------------------------------------------------------------- #


def _dn_even(w, graded, order):
    Dn = Derivation("Dn", N)
    steps = [(Dn, AntiCommuting()), (Dn, Graded(graded))]
    for subject, prop in (steps if order == "AC first" else steps[::-1]):
        w["reg"].declare(subject, prop)
    return Product(Dn, Dn), Z


def _dn_fixed_elsewhere(w, _graded=None, _order=None):
    """``n`` fixed even by ANOTHER node (``w2`` a 2-form declared ``Graded(n)``: n = 2)."""
    Dn = Derivation("Dn", N)
    (w2,) = forms("w2", degree=2)
    w["reg"].declare(Dn, AntiCommuting())
    w["reg"].declare(w2, Graded(N))
    return Product(Dn, Dn), Z


def _two_odd_conditions(w, _graded=None, _order=None):
    """``Dn`` and ``Dm = Derivation(n + 1)`` both AntiCommuting: n odd and n + 1 odd."""
    Dn, Dm = Derivation("Dn", N), Derivation("Dm", N + 1)
    w["reg"].declare(Dn, AntiCommuting())
    w["reg"].declare(Dm, AntiCommuting())
    return Sum(Product(Dn, Dm), Product(Dm, Dn)), Z


def _class_route(w, graded, order):
    Dn = Derivation("Dn", N)
    steps = [("class", None), ("exact", graded)]
    for how, g in (steps if order == "AC first" else steps[::-1]):
        if how == "class":
            w["reg"].declare_for_class(Derivation, AntiCommuting())
        else:
            w["reg"].declare(Dn, Graded(g))
    return Product(Dn, Dn), Z


_PARITY_ROWS = {
    **{f"Dn AC + Graded({g}) [{o}]": (_dn_even, g, o) for g in (0, 2, K * 2) for o in ("AC first", "G first")},
    "Dn AC, w2 Graded(n) (n = 2)": (_dn_fixed_elsewhere, None, None),
    "Dn AC, Dm(n+1) AC": (_two_odd_conditions, None, None),
    **{f"class Derivation AC + Dn Graded(2) [{o}]": (_class_route, 2, o) for o in ("AC first", "G first")},
}


@pytest.mark.parametrize("label", sorted(_PARITY_ROWS))
def test_an_odd_reading_against_the_registrys_equations_is_refused_when_declared(label):
    make, graded, order = _PARITY_ROWS[label]
    with pytest.raises(ConflictingDeclarationError, match="no common integer solution"):
        make(T._world(), graded, order)


@pytest.mark.parametrize("label", sorted(_PARITY_ROWS))
def test_an_odd_reading_against_the_registrys_equations_closes_nothing_without_the_guards(label, no_guards):
    """K1 r2 S-1 / S-2, KT r2 S-1 (a)-(d): every row is FALSE (n even; n(n+1) even: Dn·Dm = +Dm·Dn)."""
    make, graded, order = _PARITY_ROWS[label]
    w = T._world()
    lhs, rhs = make(w, graded, order)
    assert T._closed_paths(lhs, rhs, _tan(w), w["reg"]) == [], label


def test_a_symbolic_odd_reading_closes_under_its_condition():
    w = T._world()
    Dn = Derivation("Dn", N)
    w["reg"].declare(Dn, AntiCommuting())
    for path in T.PATHS:
        res = T._run(path, Product(Dn, Dn), Z, _tan(w), w["reg"])
        assert T._closed(res) and "its own degree n is odd" in _requires_text(res), path
    Do = Derivation("Do", K * 2 + 1)  # decided parity: no condition
    w["reg"].declare(Do, AntiCommuting())
    assert T._closed_paths(Product(Do, Do), Z, _tan(w), w["reg"]) == list(T.PATHS)


def test_a_class_route_reads_an_instance_odd_only_where_the_registry_forces_it(no_guards):
    """A class's AntiCommuting does not list its instances' conditions: an instance of an undecided parity
    shows none (no move); one the registry's equations fix odd is read odd."""
    w = T._world()
    w["reg"].declare_for_class(Derivation, AntiCommuting())
    Dn, Dm = Derivation("Dn", N), Derivation("Dm", M)
    w["reg"].declare(Dm, Graded(1))  # m = 1: forced odd
    assert T._closed_paths(Product(Dn, Dn), Z, _tan(w), w["reg"]) == []
    assert T._closed_paths(Product(Dm, Dm), Z, _tan(w), w["reg"]) != []


def _without_parity_conditions(monkeypatch):
    import jacopy.central.objects.kind as K_

    real = K_._registry_degree_equations
    monkeypatch.setattr(K_, "_registry_degree_equations",
                        lambda registry: [(s, e) for s, e in real(registry) if not any(
                            v.startswith(K_._WITNESS) for v in e.variables())])


def test_wrong_fix_the_parity_reading_without_the_registry(monkeypatch, no_guards):
    """WRONG-FIX (the K1 r2 S-1 regression, the gate r1 code): the parity read from the type alone and the
    registry's equations holding no parity condition — ``Dn`` with ``Graded(2)`` read odd, ``Dn·Dn = 0``
    closes. (Either layer alone holds the row: the Graded reading of ``Dn`` meets the condition "n odd" in the
    system, and the parity reading meets "n = 2".)"""
    import jacopy.central.objects.kind as K_

    real = K_.anticommuting_parity
    monkeypatch.setattr(K_, "anticommuting_parity", lambda expr, registry=None, note=False: real(expr, None, note=note))
    _without_parity_conditions(monkeypatch)
    w = T._world()
    lhs, rhs = _dn_even(w, 2, "AC first")
    assert T._closed_paths(lhs, rhs, _tan(w), w["reg"]) != []


def test_wrong_fix_no_parity_condition_in_the_system(monkeypatch):
    """WRONG-FIX (K1 r2 S-2): the AntiCommuting conditions left out of the registry's equations — n odd and
    n + 1 odd are both accepted."""
    _without_parity_conditions(monkeypatch)
    _two_odd_conditions(T._world())


# --------------------------------------------------------------------- #
# ruling 1c: a vector field is no odd element                            #
# --------------------------------------------------------------------- #


def test_anticommuting_on_a_vector_field_is_refused():
    w = T._world()
    with pytest.raises(ConflictingDeclarationError, match="operator, exterior"):
        w["reg"].declare(w["X"], AntiCommuting())
    with pytest.raises(ConflictingDeclarationError, match="anticommuting element is odd"):
        PropertyRegistry().declare_for_class(VectorField, AntiCommuting())


def _vf_rows(w):
    X, Y, f2 = w["X"], w["Y"], w["f2"]
    return {"X·X = 0": (Product(X, X), Z), "X·Y = -Y·X": (Product(X, Y), Neg(Product(Y, X))),
            "(X·X)(f2) = 0": (Act(Product(X, X), f2), Z),
            "(X·Y)(f2) = -(Y·X)(f2)": (Act(Product(X, Y), f2), Neg(Act(Product(Y, X), f2)))}


@pytest.mark.parametrize("label", ["X·X = 0", "X·Y = -Y·X", "(X·X)(f2) = 0", "(X·Y)(f2) = -(Y·X)(f2)"])
def test_anticommuting_vector_fields_close_no_composition_row(label, no_guards):
    """KT r2 S-2: X·X is X∘X ((X·X)(f) = X(X(f)) = 2 for X = ∂x, f = x²): no path closes these rows."""
    w = T._world()
    for v in (w["X"], w["Y"]):
        w["reg"].declare(v, AntiCommuting())
    lhs, rhs = _vf_rows(w)[label]
    assert T._closed_paths(lhs, rhs, _tan(w), w["reg"]) == [], label


def test_the_wedge_twins_and_the_odd_operators_still_close():
    w = T._world()
    X, Y = w["X"], w["Y"]
    assert T._closed_paths(Wedge(X, X), Z, _tan(w), w["reg"]) == list(T.PATHS)
    assert T._closed_paths(Wedge(X, Y), Neg(Wedge(Y, X)), _tan(w), w["reg"]) == list(T.PATHS)
    # an ABSTRACT odd derivation atom (the caller's axiom; gate r3 ruling 1 (ii)) and a 1-form still close
    D1 = Derivation("D1", 1)
    w["reg"].declare(D1, AntiCommuting())
    assert T._closed_paths(Product(D1, D1), Z, _tan(w), w["reg"]) == list(T.PATHS)
    o1 = Form("o1", degree=1)
    w["reg"].declare(o1, AntiCommuting())
    assert T._closed_paths(Product(o1, o1), Z, _tan(w), w["reg"]) == list(T.PATHS)
    # ``d`` (an operator whose action the library knows) passes nothing with a sign, itself included (gate r3
    # ruling 1; completeness loss 16): d·d = 0 is not closed from its AntiCommuting declaration
    w["reg"].declare(T.D_EXT, AntiCommuting())
    assert T._closed_paths(Product(T.D_EXT, T.D_EXT), Z, _tan(w), w["reg"]) == []


def test_wrong_fix_a_vector_field_read_in_its_exterior_degree_only(monkeypatch):
    """WRONG-FIX: the parity read in the exterior grading alone (the gate r1 rule): ``AntiCommuting`` on a vector
    field is accepted when made. (Its composition rows stay open even then: since gate r3 ruling 1 a vector
    field passes nothing with a sign in a composition, whatever its declarations.)"""
    import jacopy.central.objects.kind as K_

    monkeypatch.setattr(K_, "parity_gradings",
                        lambda expr: [g for g in [K_.degree_reading(expr, None).exterior_degree] if g is not None])
    w = T._world()
    w["reg"].declare(w["X"], AntiCommuting())  # accepted: the mutant reads X odd (the real judge refuses it)
    lhs, rhs = _vf_rows(w)["X·X = 0"]
    assert T._closed_paths(lhs, rhs, _tan(w), w["reg"]) == []


# --------------------------------------------------------------------- #
# ruling 2: exact integer feasibility, every route, the right blame       #
# --------------------------------------------------------------------- #

_INTEGER_ROWS = {
    # K1 r2 K-2 C4: k + m = 1 and k − m = 2j: 2k = 1 + 2j
    "a2 G(k+m), w2 G(k-m-2j+2)": [("a2", K + M), ("w2", K - M - J * 2 + 2)],
    # KT r2 K-1 (i): 3n + 3m = 1
    "a3n G(1-3m)": [("a3n", 1 - M * 3)],
    # KT r2 K-1 (ii): m = 2n and m = 2k + 1
    "a2n G(m), b2k1 G(m)": [("a2n", M), ("b2k1", M)],
    # KT r2 K-1 (iii): n·m = 1 and n = 2 (a product of degree variables: not decided, refused)
    "pnm G(1), D2n G(2)": [("pnm", 1), ("D2n", 2)],
}


def _subject(name):
    return {"a2": forms("a2", degree=1)[0], "w2": forms("w2", degree=2)[0], "a3n": Form("a3n", degree=N * 3),
            "a2n": Form("a2n", degree=N * 2), "b2k1": Form("b2k1", degree=K * 2 + 1),
            "pnm": Form("pnm", degree=N * M), "D2n": Derivation("D2n", N)}[name]


@pytest.mark.parametrize("label", sorted(_INTEGER_ROWS))
def test_an_integer_infeasible_or_undecided_system_is_refused(label):
    reg = PropertyRegistry()
    with pytest.raises(ConflictingDeclarationError, match="no common integer solution|does not decide"):
        for name, g in _INTEGER_ROWS[label]:
            reg.declare(_subject(name), Graded(g))


def test_the_joint_check_runs_on_a_callers_node_and_class_and_blames_the_declaration_that_breaks_it():
    """K1 r2 K-3 (C3): w2 Graded(n) (n = 2); a caller's vector-field class Graded(n) (n = 1) is refused; a
    caller's 1-form Graded(n) (n = 1) is refused; an unrelated d Graded(m) is accepted."""

    class MyVF(VectorField):
        pass

    class MyForm(Form):
        pass

    w = T._world()
    (w2,) = forms("w2", degree=2)
    w["reg"].declare(w2, Graded(N))
    with pytest.raises(ConflictingDeclarationError, match="the class MyVF"):
        w["reg"].declare_for_class(MyVF, Graded(N))
    ma = MyForm("ma", degree=1)
    with pytest.raises(ConflictingDeclarationError, match="ma"):
        w["reg"].declare(ma, Graded(N))
    w["reg"].declare(T.D_EXT, Graded(M))  # unrelated: accepted (it states m = 1)
    assert T._closed_paths(Wedge(w2, w["a2"]), Wedge(w["a2"], w2), _tan(w), w["reg"]) == list(T.PATHS)


def test_wrong_fix_the_joint_check_on_library_subjects_only(monkeypatch):
    real = PropertyRegistry._degree_system_conflict

    def library_only(self, prop, *, expr=None, cls=None):
        from jacopy.core.trust import is_library_class

        if not is_library_class(cls if cls is not None else type(expr)):
            return None  # WRONG-FIX: a caller's class / node is not judged
        return real(self, prop, expr=expr, cls=cls)

    monkeypatch.setattr(PropertyRegistry, "_degree_system_conflict", library_only)

    class MyVF(VectorField):
        pass

    reg = PropertyRegistry()
    reg.declare(forms("w2", degree=2)[0], Graded(N))
    reg.declare_for_class(MyVF, Graded(N))  # accepted: the inconsistency lands silently


def _inconsistent_elsewhere(w):
    """A registry made inconsistent past the guards (a2 Graded(n): n = 1, w2 Graded(n): n = 2) and an
    unrelated symbolic declaration b2 Graded(m) (m = 1)."""
    (w2,) = forms("w2", degree=2)
    w["reg"].declare(w["a2"], Graded(N))
    w["reg"].declare(w2, Graded(N))
    w["reg"].declare(w["b2"], Graded(M))
    return w2


def test_a_reading_judges_only_the_part_of_the_system_it_touches(no_guards):
    w = T._world()
    w2 = _inconsistent_elsewhere(w)
    assert T._closed_paths(Wedge(w["a2"], w2), Wedge(w2, w["a2"]), _tan(w), w["reg"]) == []
    assert T._closed_paths(Wedge(w["b2"], w["b2"]), Z, _tan(w), w["reg"]) == list(T.PATHS)
    assert T._closed_paths(Act(T.D_EXT, Act(T.D_EXT, w["f2"])), Z, _tan(w), w["reg"]) == list(T.PATHS)


def test_wrong_fix_the_whole_registry_for_every_reading(monkeypatch, no_guards):
    """WRONG-FIX (the gate r1 loss 11): every reading judged against the whole registry — b2's unrelated
    equation is refused for a2 and w2's inconsistency."""
    import jacopy.central.objects.kind as K_

    monkeypatch.setattr(K_, "_connected_part", lambda seed, pool: list(seed) + list(pool))
    w = T._world()
    _inconsistent_elsewhere(w)
    assert T._closed_paths(Wedge(w["b2"], w["b2"]), Z, _tan(w), w["reg"]) == []


# --------------------------------------------------------------------- #
# ruling 3: a caller's predicate that raises does not match              #
# --------------------------------------------------------------------- #

_PREDICATES = {
    "Scalar, e.name.startswith('k')": (lambda e: e.name.startswith("k"), Scalar()),
    "Symmetric, e.name == 'g'": (lambda e: e.name == "g", Symmetric()),
}


@pytest.mark.parametrize("label", sorted(_PREDICATES))
def test_a_partial_predicate_leaves_unrelated_goals_closed(label):
    """K1 r2 M-1: ``d d f2 = 0`` and ``a2∧b2 = −b2∧a2`` close again (requires as without the predicate)."""
    pred, prop = _PREDICATES[label]
    w = T._world()
    w["reg"].declare_for_predicate(pred, prop)
    for lhs, rhs in ((Act(T.D_EXT, Act(T.D_EXT, w["f2"])), Z), T._wedge_swap(w["a2"], w["b2"])):
        assert T._closed_paths(lhs, rhs, _tan(w), w["reg"]) == list(T.PATHS), label
        res = T._run("prove", lhs, rhs, _tan(w), w["reg"])
        assert "the predicate declaring" not in _requires_text(res)


def test_a_predicate_that_raises_on_a_read_node_is_noted():
    """Where a recorded read evaluates the predicate on a node it raises on, the loss is in the log (a verdict
    that read the node shows it)."""
    from jacopy.core.registry import track_reads

    reg = PropertyRegistry()
    reg.declare_for_predicate(lambda e: {"c": True}[e.name], Scalar())
    c, q = Symbol("c"), Symbol("q")
    with track_reads() as log:
        assert reg.get(c, Scalar) is not None
        assert reg.get(q, Scalar) is None
    assert any("raised KeyError" in str(entry) for entry in log)


def test_wrong_fix_the_raising_predicate_propagates(monkeypatch):
    import jacopy.core.registry as R

    def raising(pred, prop, expr, *, note=False):
        return bool(pred(expr))  # WRONG-FIX: the gate r2 M-1 shape

    monkeypatch.setattr(R, "_predicate_matches", raising)
    pred, prop = _PREDICATES["Scalar, e.name.startswith('k')"]
    w = T._world()
    w["reg"].declare_for_predicate(pred, prop)
    assert T._closed_paths(Act(T.D_EXT, Act(T.D_EXT, w["f2"])), Z, _tan(w), w["reg"]) == []


def test_a_library_predicate_that_raises_is_a_bug():
    from jacopy.core.registry import _predicate_matches

    def broken(e):
        raise RuntimeError("library bug")

    broken.__module__ = "jacopy.example"
    with pytest.raises(RuntimeError):
        _predicate_matches(broken, Scalar(), Symbol("c"))


# --------------------------------------------------------------------- #
# ruling 6: one Typed answer per question                                #
# --------------------------------------------------------------------- #


def _typed(expr, reg=None, **kw):
    v = judge(Typed(expr, **kw), reg)
    return v.status, v.code, getattr(v, "condition", None)


def test_typed_answers_one_question_one_way():
    an = Form("an", degree=N)
    plain = _typed(an, degree=1)
    assert plain[:2] == (Status.UNRECOGNIZED, "degree_equation") and "n" in plain[2]
    assert _typed(an, slot="form", degree=1) == plain  # K1 r2 K-5: was UNDEFINED ill_typed
    (Pp,) = p_vectors("Pp", degree=N)
    assert _typed(Pp, slot="vector")[:2] == _typed(Pp, slot="multivector", degree=1)[:2] \
        == (Status.UNRECOGNIZED, "degree_equation")
    assert _typed(T.D_EXT, degree=1)[:2] == (Status.DEFINED, "typed")  # an operator's own degree
    assert _typed(Derivation("Dn", N), degree=1)[:2] == (Status.UNRECOGNIZED, "degree_equation")
    assert _typed(Form("a", degree=1), slot="form", degree=2)[:2] == (Status.UNDEFINED, "ill_typed")


def test_typed_degree_equations_are_solved_with_the_registrys():
    """KT r2 K-2: hn of degree n declared Graded(3): degree 2 is a known mismatch, degree 3 an equation."""
    reg = PropertyRegistry()
    hn = Form("hn", degree=N)
    reg.declare(hn, Graded(3))
    assert _typed(hn, reg, degree=2)[:2] == (Status.UNDEFINED, "ill_typed")
    assert _typed(hn, reg, degree=3)[:2] == (Status.UNRECOGNIZED, "degree_equation")
    for mode in ("STRUCTURAL", "FULL"):
        from jacopy.proof import judgment as JG

        assert judge(Typed(hn, degree=2), reg, mode=getattr(JG, mode)).status is Status.UNDEFINED


def test_wrong_fix_typed_without_the_registrys_equations(monkeypatch):
    import jacopy.central.objects.kind as K_

    monkeypatch.setattr(K_, "_equation_status", lambda registry, extra=(), affected=None: ("feasible", None))
    reg = PropertyRegistry()
    hn = Form("hn", degree=N)
    reg.declare(hn, Graded(3))
    assert _typed(hn, reg, degree=2)[:2] == (Status.UNRECOGNIZED, "degree_equation")


# --------------------------------------------------------------------- #
# ruling 7: the judge reads a compound by the degree law's graded law    #
# --------------------------------------------------------------------- #


def _compounds(w):
    a2, X, f2 = w["a2"], w["X"], w["f2"]
    return {"f2·d": Product(f2, T.D_EXT), "2·d": Product(Integer(2), T.D_EXT), "s·d": Product(w["s"], T.D_EXT),
            "a2⊗X": TensorProduct(a2, X), "a2⊗b2": TensorProduct(a2, w["b2"]), "(f2·d)·d": Product(f2, T.D_EXT, T.D_EXT)}


def test_the_judge_and_the_degree_law_read_a_compound_alike():
    """KT r2 K-5: f2·d, 2·d (was None ↔ 1), a⊗X (was "no one degree" ↔ 1)."""
    w = T._world()
    for label, e in _compounds(w).items():
        reading = degree_reading(e, w["reg"])
        judge_says = reading.operator_degree if kind_of(e, w["reg"]).kind == "operator" else reading.exterior_degree
        assert judge_says == degree_of(e, w["reg"]), label
        assert judge_says is not None, label


def test_a_declaration_on_a_compound_is_judged_against_that_degree_with_an_accurate_message():
    w = T._world()
    c = _compounds(w)
    w["reg"].declare(c["f2·d"], Graded(1))
    w["reg"].declare(c["a2⊗X"], Graded(1))
    for label in ("2·d", "a2⊗b2"):
        with pytest.raises(ConflictingDeclarationError, match="its type gives it degree"):
            w["reg"].declare(c[label], Graded(5))


def test_wrong_fix_the_judge_reads_a_compound_without_the_law(monkeypatch):
    import jacopy.central.objects.kind as K_

    monkeypatch.setattr(K_, "_parts_degree", lambda expr, registry: None)  # WRONG-FIX: the gate r2 K-5 shape
    w = T._world()
    with pytest.raises(ConflictingDeclarationError, match="no degree is read from its type"):
        w["reg"].declare(_compounds(w)["f2·d"], Graded(1))
