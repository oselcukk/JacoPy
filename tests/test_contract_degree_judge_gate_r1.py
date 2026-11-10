"""The degree / order reading judge, gate round 1 (K-SAG F26-T T0.0; K1 r1 and KT r1 findings).

* An ``AntiCommuting`` declaration states an ODD element: it is a degree reading and goes through THE judge
  (``kind.anticommuting_parity``). Refused when made where the node's type gives an even degree; read as odd
  only as far as the judge certifies (a symbolic degree: under the stated equation "its degree is odd").
* A compound operator has the degree its operands give it (``|[A, B]| = |A| + |B|``): the reading refuses a
  contradicting ``Graded`` with the declaration guard switched off.
* The unread-declaration guard covers the predicate route (judged where a matched node is read) and the
  ``Scalar`` row (an atom whose type is no function is no constant).
* ``show_equal`` returns its chain with the verdict's ``requires``.
* The equations of symbolic declarations must have a common integer solution.
* The judge's exterior degree is the degree law's where both answer; a compound "tensor" is graded by the same
  law (gate r2 ruling 7).
* A declaration on a library node with Expr edges is read only as its type's degree (a stale one refuses).
* A caller's ``degree`` that raises is the caller's code failing (the named boundary).
* ``Graded(n)`` on ``an + bn`` (a form of degree n) is accepted: it is exactly its type's degree.
"""
from __future__ import annotations

import os
import sys

import pytest

from jacopy.algebra.commutator import Commutator
from jacopy.algebra.derivation import Act, Derivation, degree_of
from jacopy.central.objects import forms
from jacopy.central.objects.form import Form
from jacopy.central.objects.interior import Interior
from jacopy.central.objects.kind import degree_reading, kind_of
from jacopy.central.objects.metric import metric
from jacopy.central.objects.multivector import PVector
from jacopy.central.objects.tensor import Tensor
from jacopy.central.objects.vector_field import VectorField
from jacopy.core.expr import Integer, Neg, Product, Sum, Symbol
from jacopy.core.properties import AntiCommuting, Closed, Graded, NonDegenerate, Poisson, Scalar, Symmetric
from jacopy.core.registry import PropertyRegistry
from jacopy.core.symbolic_degree import Degree
from jacopy.core.tensor_product import TensorProduct
from jacopy.core.wedge import Wedge
from jacopy.errors import ConflictingDeclarationError

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_contract_degree_judge as T  # noqa: E402

N = Degree.var("n")
Z = Integer(0)


@pytest.fixture
def no_guards(monkeypatch):
    """Every declaration-time guard switched off (the joint degree check of gate r2 too): the reading alone must
    hold."""
    monkeypatch.setattr(PropertyRegistry, "_order_declaration_conflict", lambda self, prop, expr=None, cls=None: None)
    monkeypatch.setattr(PropertyRegistry, "_unread_declaration_conflict", lambda self, prop, expr=None, cls=None: None)
    monkeypatch.setattr(PropertyRegistry, "_degree_system_conflict", lambda self, prop, expr=None, cls=None: None)


def _tan(w):
    from jacopy.central.tangent.tangent_expansion import tangent_engine

    return tangent_engine(registry=w["reg"])


def _requires_text(res) -> str:
    return " | ".join(str(q) for q in res.requires)


# --------------------------------------------------------------------- #
# K1 S-1: AntiCommuting is a parity reading                              #
# --------------------------------------------------------------------- #

_EVEN_AC = {
    "Derivation Dz (degree 0)": lambda w: Derivation("Dz", 0),
    "Derivation D2 (degree 2)": lambda w: Derivation("D2", 2),
    "metric g (a tensor leaf: 0)": lambda w: metric("g"),
    "0-form h": lambda w: Form("h", degree=0),
    # gate r2 ruling 1c: operator degree 0 (X·X is X∘X), exterior 1: odd in no product it stands in both
    "vector field X": lambda w: w["X"],
}
_ODD_AC = {
    "d": lambda w: T.D_EXT,
    "Derivation Dn (degree n)": lambda w: Derivation("Dn", N),
    "bare symbol t": lambda w: Symbol("t"),
}


@pytest.mark.parametrize("label", sorted(_EVEN_AC))
def test_an_anticommuting_leaf_of_an_even_type_degree_is_refused(label):
    w = T._world()
    with pytest.raises(ConflictingDeclarationError, match="anticommuting element is odd"):
        w["reg"].declare(_EVEN_AC[label](w), AntiCommuting())


@pytest.mark.parametrize("label", sorted(_ODD_AC))
def test_an_anticommuting_leaf_of_an_odd_or_unread_degree_is_accepted(label):
    w = T._world()
    w["reg"].declare(_ODD_AC[label](w), AntiCommuting())


def test_the_class_route_reads_the_same_parity():
    with pytest.raises(ConflictingDeclarationError, match="anticommuting element is odd"):
        PropertyRegistry().declare_for_class(Tensor, AntiCommuting())
    with pytest.raises(ConflictingDeclarationError, match="anticommuting element is odd"):
        PropertyRegistry().declare_for_class(VectorField, AntiCommuting())  # operator 0, exterior 1 (ruling 1c)
    PropertyRegistry().declare_for_class(Derivation, AntiCommuting())  # instances vary: read per instance


@pytest.mark.parametrize("op", [Derivation("Dz", 0), Derivation("D2", 2)], ids=["Dz", "D2"])
def test_an_even_operator_declared_anticommuting_closes_nothing_without_the_guard(op, no_guards):
    """The K1 r1 S-1 rows: ``Dz·Dz = 0`` and ``D2·D2 = 0`` (false: an even operator does not square to 0)."""
    w = T._world()
    w["reg"].declare(op, AntiCommuting())
    assert T._closed_paths(Product(op, op), Z, _tan(w), w["reg"]) == []


def test_a_symbolic_parity_closes_only_under_its_stated_condition():
    w = T._world()
    Dn = Derivation("Dn", N)
    w["reg"].declare(Dn, AntiCommuting())
    eng = _tan(w)
    assert T._closed_paths(Product(Dn, Dn), Z, eng, w["reg"]) == list(T.PATHS)
    for path in T.PATHS:
        res = T._run(path, Product(Dn, Dn), Z, eng, w["reg"])
        assert "its own degree n is odd" in _requires_text(res), path


def test_the_odd_twins_still_close():
    """An odd ABSTRACT derivation atom declared ``AntiCommuting`` squares to zero (the caller's axiom). ``d``'s
    own square no longer closes from the declaration (gate r3 ruling 1, completeness loss 16: an operator whose
    action the library knows passes nothing with a sign) — its applied twin closes undeclared."""
    w = T._world()
    D1 = Derivation("D1", 1)
    w["reg"].declare(D1, AntiCommuting())
    assert T._closed_paths(Product(D1, D1), Z, _tan(w), w["reg"]) == list(T.PATHS)
    assert T._closed_paths(Act(Product(T.D_EXT, T.D_EXT), w["f2"]), Z, _tan(w), w["reg"]) == list(T.PATHS)
    w["reg"].declare(T.D_EXT, AntiCommuting())
    assert T._closed_paths(Product(T.D_EXT, T.D_EXT), Z, _tan(w), w["reg"]) == []


def test_wrong_fix_anticommuting_read_as_odd_whatever_the_type(monkeypatch, no_guards):
    import jacopy.central.objects.kind as K

    monkeypatch.setattr(K, "anticommuting_parity", lambda expr, registry=None, note=False: True)  # WRONG-FIX
    w = T._world()
    Dz = Derivation("Dz", 0)
    w["reg"].declare(Dz, AntiCommuting())
    assert T._closed_paths(Product(Dz, Dz), Z, _tan(w), w["reg"]) != []


# --------------------------------------------------------------------- #
# K1 K-3: a compound operator's own degree                               #
# --------------------------------------------------------------------- #


def _commutator_row(w):
    C = Commutator(T.D_EXT, Interior(w["X"]))
    a2, b2 = w["a2"], w["b2"]
    return C, Act(C, Wedge(a2, b2)), Sum(Wedge(Act(C, a2), b2), Wedge(a2, Act(C, b2)))


def test_a_compound_operator_reads_the_degree_its_operands_give_it():
    w = T._world()
    C, _, _ = _commutator_row(w)
    assert degree_reading(C, w["reg"]).exterior_degree == Degree.const(0)
    assert degree_reading(Product(T.D_EXT, T.D_EXT), w["reg"]).exterior_degree == Degree.const(2)
    with pytest.raises(ConflictingDeclarationError):
        w["reg"].declare(C, Graded(1))
    w["reg"].declare(C, Graded(0))


def test_a_compound_operator_declared_against_its_degree_is_refused_when_read(no_guards):
    w = T._world()
    C, lhs, rhs = _commutator_row(w)
    w["reg"].declare(C, Graded(1))
    with pytest.raises(ConflictingDeclarationError):
        kind_of(C, w["reg"])
    assert T._closed_paths(lhs, rhs, _tan(w), w["reg"]) == []


def test_wrong_fix_a_compound_operator_without_a_degree(monkeypatch, no_guards):
    import jacopy.central.objects.kind as K

    real = K._operator_degree
    monkeypatch.setattr(K, "_operator_degree",  # WRONG-FIX: atoms only (the T0.0 scope)
                        lambda expr, typed=None, registry=None: real(expr) if expr.is_atom else None)
    # (with the edged-node rule of KT K-4 also off: that second layer refuses a declaration a compound's type
    # gives no degree for)
    monkeypatch.setattr(K, "_edged_library_node", lambda expr: False)  # WRONG-FIX
    w = T._world()
    C, lhs, rhs = _commutator_row(w)
    w["reg"].declare(C, Graded(1))
    kind_of(C, w["reg"])  # the declaration is lost: nothing reads it
    assert T._closed_paths(lhs, rhs, _tan(w), w["reg"]) != []


# --------------------------------------------------------------------- #
# K1 K-4: the predicate route                                           #
# --------------------------------------------------------------------- #

_PREDICATE_ROWS = {
    "Symmetric on a wedge": (lambda e: isinstance(e, Wedge), Symmetric(),
                             lambda w: (Wedge(w["a2"], w["b2"]), Neg(Wedge(w["b2"], w["a2"])))),
    "Scalar on a product": (lambda e: isinstance(e, Product), Scalar(),
                            lambda w: (Product(Product(w["f2"], w["g2"]), w["s"]),
                                       Product(w["s"], Product(w["f2"], w["g2"])))),
    "Closed on a vector field": (lambda e: isinstance(e, VectorField), Closed(),
                                 lambda w: (Sum(Act(w["X"], w["f2"]), Z), Act(w["X"], w["f2"]))),
    "Poisson on a 1-form": (lambda e: getattr(e, "name", None) == "a2", Poisson(),
                            lambda w: (Wedge(w["a2"], w["b2"]), Neg(Wedge(w["b2"], w["a2"])))),
}


@pytest.mark.parametrize("label", sorted(_PREDICATE_ROWS))
def test_a_predicate_declaration_no_judge_reads_is_refused_where_it_matches(label):
    pred, prop, goal = _PREDICATE_ROWS[label]
    w = T._world()
    w["reg"].declare_for_predicate(pred, prop)
    lhs, rhs = goal(w)
    assert T._closed_paths(lhs, rhs, _tan(w), w["reg"]) == [], label


def test_a_predicate_declaration_a_judge_reads_stands():
    from jacopy.central.calculus.scalars import is_real_constant

    w = T._world()
    w["reg"].declare_for_predicate(lambda e: isinstance(e, Symbol) and e.name.startswith("k"), Scalar())
    k = Symbol("k")
    assert is_real_constant(k, w["reg"])
    lhs, rhs = Product(k, Act(w["X"], w["f2"])), Act(w["X"], Product(k, w["f2"]))
    assert T._closed_paths(lhs, rhs, _tan(w), w["reg"]) == list(T.PATHS)


def test_wrong_fix_the_predicate_route_without_the_guard(monkeypatch):
    monkeypatch.setattr(PropertyRegistry, "predicate_declaration_conflict", lambda self, expr: None)  # WRONG-FIX
    pred, prop, goal = _PREDICATE_ROWS["Symmetric on a wedge"]
    w = T._world()
    w["reg"].declare_for_predicate(pred, prop)
    lhs, rhs = goal(w)
    assert T._closed_paths(lhs, rhs, _tan(w), w["reg"]) != []


# --------------------------------------------------------------------- #
# K1 K-5 / KT K-5: Scalar on a typed atom                                #
# --------------------------------------------------------------------- #

_SCALAR_REFUSED = {
    "1-form a2": lambda w: w["a2"], "vector field X": lambda w: w["X"], "d": lambda w: T.D_EXT,
    "metric g": lambda w: metric("g"), "Derivation Dz": lambda w: Derivation("Dz", 0),
    "bivector q2": lambda w: PVector("q2", degree=2), "form of degree n": lambda w: Form("hn", degree=N),
}
_SCALAR_ACCEPTED = {"bare symbol c": lambda w: Symbol("c"), "0-form h": lambda w: Form("h", degree=0)}


@pytest.mark.parametrize("label", sorted(_SCALAR_REFUSED))
def test_scalar_on_an_atom_whose_type_is_no_function_is_refused(label):
    w = T._world()
    with pytest.raises(ConflictingDeclarationError, match="a constant is a function"):
        w["reg"].declare(_SCALAR_REFUSED[label](w), Scalar())


@pytest.mark.parametrize("label", sorted(_SCALAR_ACCEPTED))
def test_scalar_on_an_atom_of_no_known_or_a_function_type_is_accepted(label):
    w = T._world()
    w["reg"].declare(_SCALAR_ACCEPTED[label](w), Scalar())


def test_scalar_by_class():
    with pytest.raises(ConflictingDeclarationError, match="a constant is a function"):
        PropertyRegistry().declare_for_class(VectorField, Scalar())
    PropertyRegistry().declare_for_class(Form, Scalar())  # a 0-form class member is a function: varies
    PropertyRegistry().declare_for_class(Symbol, Scalar())


def test_wrong_fix_scalar_by_atom_shape_only(monkeypatch):
    import jacopy.core.registry as R

    monkeypatch.setattr(R, "_scalar_shape", lambda expr=None, cls=None, registry=None:  # WRONG-FIX
                        None if R._atom_subject(expr, cls) else "compound")
    w = T._world()
    w["reg"].declare(w["a2"], Scalar())
    assert w["reg"].has(w["a2"], Scalar)


# --------------------------------------------------------------------- #
# K1 K-6: show_equal carries the verdict's requires                     #
# --------------------------------------------------------------------- #


def test_show_equal_carries_the_recorded_conditions():
    from jacopy.proof.chain import ProofChain
    from jacopy.proof.result import prove
    from jacopy.proof.verifier import show_equal

    w = T._world()
    w["reg"].declare(T.D_EXT, Graded(N))
    eng = _tan(w)
    lhs = Act(T.D_EXT, Act(T.D_EXT, w["f2"]))
    chain = show_equal(lhs, Z, engine=eng, registry=w["reg"])
    assert isinstance(chain, ProofChain)
    assert "its declared degree n equals its own degree 1" in " | ".join(str(q) for q in chain.requires)
    res = T._run("certify", lhs, Z, eng, w["reg"])  # the kernel's verdict on the same proposed chain
    assert {str(q) for q in chain.requires} == {str(q) for q in res.requires}
    assert prove(lhs, Z, engine=eng, registry=w["reg"]).status == "CLOSED"


def test_wrong_fix_show_equal_returns_the_bare_chain(monkeypatch):
    import jacopy.proof.verifier as V
    from jacopy.proof.chain import ProofChain

    monkeypatch.setattr(V, "CertifiedChain", lambda steps, requires: ProofChain(steps))  # WRONG-FIX
    w = T._world()
    w["reg"].declare(T.D_EXT, Graded(N))
    chain = V.show_equal(Act(T.D_EXT, Act(T.D_EXT, w["f2"])), Z, engine=_tan(w), registry=w["reg"])
    assert getattr(chain, "requires", None) is None


# --------------------------------------------------------------------- #
# KT K-2: the symbolic equations must have a common solution            #
# --------------------------------------------------------------------- #


def _inconsistent(w, how):
    (w2,) = forms("w2", degree=2)
    if how == "two exact":
        w["reg"].declare(w["a2"], Graded(N))
        w["reg"].declare(w2, Graded(N))
        return Wedge(w["a2"], w2), Wedge(w2, w["a2"])
    w["reg"].declare_for_class(VectorField, Graded(N))
    w["reg"].declare(w2, Graded(N))
    return Wedge(w["X"], w2), Wedge(w2, w["X"])


@pytest.mark.parametrize("how", ["two exact", "class and exact"])
def test_jointly_inconsistent_declarations_are_refused(how):
    w = T._world()
    with pytest.raises(ConflictingDeclarationError, match="no common integer solution"):
        _inconsistent(w, how)


@pytest.mark.parametrize("how", ["two exact", "class and exact"])
def test_jointly_inconsistent_declarations_close_nothing_without_the_guard(how, no_guards):
    w = T._world()
    lhs, rhs = _inconsistent(w, how)
    assert T._closed_paths(lhs, rhs, _tan(w), w["reg"]) == []


def test_a_consistent_system_closes_under_its_equations():
    w = T._world()
    w["reg"].declare(w["a2"], Graded(N * 2 + Degree.var("m")))
    w["reg"].declare(w["b2"], Graded(Degree.var("m")))
    lhs, rhs = T._wedge_swap(w["a2"], w["b2"])
    assert T._closed_paths(lhs, rhs, _tan(w), w["reg"]) == list(T.PATHS)


def test_the_solver():
    """EXACT integer feasibility (gate r2 ruling 2): rational solvability is not enough, a product of degree
    variables is never read as solvable."""
    import jacopy.central.objects.kind as K

    n, m, k = Degree.var("n"), Degree.var("m"), Degree.var("k")
    status = lambda *eqs: K._integer_status(eqs)[0]  # noqa: E731
    assert status(n - 1, n - 2) == "infeasible"
    assert status(n * 2 - 1) == "infeasible"  # n = 1/2: no integer
    assert status(n + m - 1, n - m - 1) == "feasible"  # n = 1, m = 0
    assert status(n + m - 1, n + m - 2) == "infeasible"
    assert status(n * 3 + m * 3 - 1) == "infeasible"  # KT r2 K-1 (i): rationally solvable, not over Z
    assert status(m - n * 2, m - k * 2 - 1) == "infeasible"  # KT r2 K-1 (ii): m even and odd
    assert status(m * 3 - n * 2) == "feasible"
    assert status(n * 6 + m * 10 + k * 15 - 1) == "feasible"  # gcd 1: 6·1 + 10·1 + 15·(-1) = 1
    assert status(n * 6 + m * 10 - 1) == "infeasible"  # gcd 2 does not divide 1
    assert status(n * m - 1, n - 1) == "undecided"  # KT r2 K-1 (iii): never an unknown of its own


def test_wrong_fix_no_joint_solvability(monkeypatch, no_guards):
    import jacopy.central.objects.kind as K

    monkeypatch.setattr(K, "_integer_status", lambda equations: ("feasible", None))  # WRONG-FIX
    w = T._world()
    lhs, rhs = _inconsistent(w, "two exact")
    assert T._closed_paths(lhs, rhs, _tan(w), w["reg"]) != []


# --------------------------------------------------------------------- #
# KT K-3: the judge and the degree law agree                            #
# --------------------------------------------------------------------- #


def _nodes(w):
    a2, b2, X, Y, f2 = w["a2"], w["b2"], w["X"], w["Y"], w["f2"]
    return {
        "f2": f2, "a2": a2, "X": X, "X+Y": Sum(X, Y), "f2 X": Product(f2, X), "a2 X": Product(a2, X),
        "a2 (x) X": TensorProduct(a2, X), "a2 (x) b2": TensorProduct(a2, b2), "X^Y": Wedge(X, Y), "a2^b2": Wedge(a2, b2),
        "g": metric("g"), "T": Tensor("T", upper=0, lower=2), "f2 g": Product(f2, metric("g")),
        "a2+X": Sum(a2, X), "d": T.D_EXT, "L_X": T.LIE(X), "i_X": Interior(X), "D2": Derivation("D2", 2),
        "d d": Product(T.D_EXT, T.D_EXT), "[d, i_X]": Commutator(T.D_EXT, Interior(X)), "d f2": Act(T.D_EXT, f2),
        "0 X": Product(Z, X), "0": Z,
    }


def _disagreements(w):
    out = []
    for label, e in _nodes(w).items():
        ext = degree_reading(e, w["reg"]).exterior_degree
        try:
            law = degree_of(e, w["reg"])
        except (ValueError, TypeError):
            law = None
        if ext is None or law is None:
            continue
        expected = Degree.const(0) if kind_of(e, w["reg"]).kind == "vector" else ext  # the vector grading note
        if law != expected:
            out.append((label, ext, law))
    return out


def test_the_judge_and_the_degree_law_agree_wherever_both_answer():
    w = T._world()
    assert _disagreements(w) == []
    # a compound the typing calls a tensor is graded by THE graded law (gate r2 ruling 7: one source): a ⊗ X is
    # 1 (X a tensor field's vector factor, 0), a ⊗ b 2; an inhomogeneous sum and a part the law does not grade
    # (the metric of f2·g) none
    for label, want in (("a2 (x) X", 1), ("a2 (x) b2", 2), ("a2+X", None), ("f2 g", None)):
        got = degree_reading(_nodes(w)[label], w["reg"]).exterior_degree
        assert got == (None if want is None else Degree.const(want)), label
    for label in ("g", "T"):  # a tensor leaf: 0 (Q-T00-1)
        assert degree_reading(_nodes(w)[label], w["reg"]).exterior_degree == Degree.const(0), label


def test_wrong_fix_every_tensor_reads_degree_zero(monkeypatch):
    import jacopy.central.objects.kind as K

    real = K._exterior_degree
    monkeypatch.setattr(K, "_exterior_degree", lambda expr, typed, operator, registry=None:  # WRONG-FIX: T0.0 row
                        Degree.const(0) if typed.kind == "tensor" else real(expr, typed, operator, registry))
    assert _disagreements(T._world()) != []


# --------------------------------------------------------------------- #
# KT K-4: a stale declaration on a node with Expr edges                 #
# --------------------------------------------------------------------- #


def _stale(w):
    q = Symbol("q")
    w["reg"].declare(q, Graded(0))
    S = Sum(w["f2"], q)
    w["reg"].declare(S, Graded(0))
    w["reg"].retract(q, Graded)
    w["reg"].declare(q, Graded(1))
    return S


def test_a_stale_declaration_on_an_edged_node_is_refused_when_read():
    w = T._world()
    S = _stale(w)
    with pytest.raises(ConflictingDeclarationError, match="no one degree"):
        degree_reading(S, w["reg"])
    assert T._closed_paths(Product(S, w["s"]), Product(w["s"], S), _tan(w), w["reg"]) == []


def test_wrong_fix_an_edged_node_read_like_a_leaf(monkeypatch):
    import jacopy.central.objects.kind as K

    monkeypatch.setattr(K, "_edged_library_node", lambda expr: False)  # WRONG-FIX
    w = T._world()
    S = _stale(w)
    assert degree_reading(S, w["reg"]).order_degree == Degree.const(0)  # the stale declaration is read


# --------------------------------------------------------------------- #
# KT K-6 / K1 r4 K-1: a caller's degree that raises                      #
# --------------------------------------------------------------------- #


class _BadDegree(Derivation):
    def __init__(self):
        super().__init__("B", degree=1)

    @property
    def degree(self):
        raise ValueError("no degree today")


def test_a_callers_degree_that_raises_is_the_named_caller_failure():
    from jacopy.errors import ProofFailure
    from jacopy.proof.result import prove
    from jacopy.proof.verifier import show_equal

    w = T._world()
    bd = _BadDegree()
    w["reg"].declare(bd, Graded(1))
    lhs, rhs = Product(bd(w["f2"]), w["s"]), Product(w["s"], bd(w["f2"]))
    res = prove(lhs, rhs, engine=_tan(w), registry=w["reg"])
    assert res.status == "RESIDUAL" and "the engine raised ValueError: no degree today" in res.reason, res.reason
    with pytest.raises(ProofFailure, match="the engine raised ValueError"):
        show_equal(lhs, rhs, engine=_tan(w), registry=w["reg"])


def test_wrong_fix_the_gate_without_the_caller_boundary(monkeypatch):
    import jacopy.proof.result as RES

    monkeypatch.setattr(RES, "raised_in_callers_code", lambda exc: False)  # WRONG-FIX: a library bug, re-raised
    w = T._world()
    bd = _BadDegree()
    with pytest.raises(ValueError, match="no degree today"):
        # (since gate r2 the joint degree check reads the caller's degree when the declaration is made: without
        # the boundary its failure is re-raised there already)
        w["reg"].declare(bd, Graded(1))
        RES.prove(Product(bd(w["f2"]), w["s"]), Product(w["s"], bd(w["f2"])), engine=_tan(w), registry=w["reg"])


# --------------------------------------------------------------------- #
# KT note: Graded(n) on an + bn                                          #
# --------------------------------------------------------------------- #


def test_a_symbolic_declaration_identical_to_an_edged_nodes_type_is_accepted():
    w = T._world()
    an, bn = forms("an bn", degree=N)
    w["reg"].declare(Sum(an, bn), Graded(N))
    reading = degree_reading(Sum(an, bn), w["reg"])
    assert reading.equation is None and reading.order_degree == N
    with pytest.raises(ConflictingDeclarationError, match="symbolic degree on a node with Expr edges"):
        PropertyRegistry().declare(Sum(an, bn), Graded(N + 1))


def test_wrong_fix_every_symbolic_degree_on_an_edged_node_refused(monkeypatch):
    real = PropertyRegistry._graded_disagreement

    def symbolic_first(prop, own, *, leaf):  # WRONG-FIX: the T0.0 order of the checks
        if not leaf and own is not None and prop.degree.as_int() is None:
            return "a symbolic degree on a node with Expr edges"
        return real(prop, own, leaf=leaf)

    monkeypatch.setattr(PropertyRegistry, "_graded_disagreement", staticmethod(symbolic_first))
    an, bn = forms("an bn", degree=N)
    with pytest.raises(ConflictingDeclarationError):
        PropertyRegistry().declare(Sum(an, bn), Graded(N))


def test_a_neutral_property_is_accepted_everywhere():
    """``NonDegenerate`` (read on every node) is the neutral declaration of the migrated probe scripts."""
    w = T._world()
    for subject in (w["a2"], w["X"], Sum(w["f2"], w["g2"]), metric("g")):
        w["reg"].declare(subject, NonDegenerate())


# --------------------------------------------------------------------- #
# lane E note: a registry rebuilt from a record does not depend on order #
# --------------------------------------------------------------------- #


class _Record:
    def __init__(self, requires):
        self.requires = tuple(requires)


def _compound_record():
    """A record whose registry facts are a compound's ``Graded(0)`` and its operands' (read in that order)."""
    from jacopy.core.registry import track_reads
    from jacopy.proof.registry_facts import facts_from_log, facts_of, requirement_records

    w = T._world()
    fg = Product(w["f2"], w["g2"])
    w["reg"].declare(fg, Graded(0))
    with track_reads() as log:
        for e in (fg, w["f2"], w["g2"]):
            w["reg"].get(e, Graded)
    res = _Record(requirement_records(facts_from_log(log)))
    exprs = [f.expr for f in facts_of(res.requires) if f.declared and not f.raw]
    assert len(exprs) == 3, exprs  # the compound and its operands
    return res, fg


def test_a_rebuilt_registry_declares_operands_before_their_compound():
    from jacopy.proof.result import _registry_of_requirements

    res, fg = _compound_record()
    for order in (list(res.requires), list(reversed(res.requires))):
        reg = _registry_of_requirements(order)
        assert reg is not None and reg.get(fg, Graded) == Graded(0)


def test_wrong_fix_a_rebuilt_registry_in_the_records_order(monkeypatch):
    import jacopy.proof.result as RES

    import jacopy.core.fields as F

    res, fg = _compound_record()
    compound_first = sorted(res.requires, key=lambda q: 0 if fg._repr_inner() in str(q) else 1)
    monkeypatch.setattr(F, "iter_identity_nodes", lambda e: iter(()))  # WRONG-FIX: the record's own order
    assert RES._registry_of_requirements(compound_first) is None
