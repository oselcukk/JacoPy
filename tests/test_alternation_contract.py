"""J-006: THE alternation judgment of an evaluation.

``alternation(node, registry)`` is the only place that decides whether
an evaluation is antisymmetric in its slots. The grid below checks it
against an independent table (the head's mathematical type), and the
simplifier against it: a node the judgment certifies vanishes on a
repeated slot, every other node does not.
"""

from __future__ import annotations

import pytest

from jacopy.algebra.derivation import Act
from jacopy.algorithms import simplify
from jacopy.central.objects import Tensor, forms, functions, p_vectors, vector_fields
from jacopy.central.objects.interior import Interior
from jacopy.central.tangent.exterior import CARTAN_TM
from jacopy.core.expr import Integer, Neg, Product, Sum, Symbol
from jacopy.core.multi_eval import MultiEval, alternation
from jacopy.core.properties import Antisymmetric, Graded
from jacopy.core.registry import PropertyRegistry
from jacopy.core.wedge import Wedge
from jacopy.errors import MultiEvalSlotError

reg = PropertyRegistry()
f, h = functions("f h", registry=reg)
u = Symbol("u")  # undeclared: may be any tensor
X, Y, Z = vector_fields("X Y Z")
(a, b) = forms("α β", degree=1)
(w2,) = forms("ω", degree=2)
(w3,) = forms("ω3", degree=3)
(P,) = p_vectors("P", degree=2)
T = Tensor("T", upper=0, lower=2)
L = CARTAN_TM.lie

# head -> (slot kind, expected alternation in `reg` on 2 slots)
GRID = {
    "2-form": (w2, "vector", True),
    "bivector": (P, "covector", True),
    "(0,2)-tensor": (T, "vector", False),
    "wedge of 1-forms": (Wedge(a, b), "vector", True),
    "f·ω (declared f)": (Product(f, w2), "vector", True),
    "u·ω (undeclared u)": (Product(u, w2), "vector", False),
    "ι_X ω3": (Act(Interior(X), w3), "vector", True),
    "ι_X T": (Act(Interior(X), T), "vector", False),
    "ι_X u": (Act(Interior(X), u), "vector", False),
    "L_X ω": (Act(L(X), w2), "vector", True),
    "(L_X + L_Y) ω": (Act(Sum(L(X), L(Y)), w2), "vector", True),
    "(f·L_X + L_Y) ω": (Act(Sum(Product(f, L(X)), L(Y)), w2), "vector", True),
    "(u·L_X + L_Y) ω": (Act(Sum(Product(u, L(X)), L(Y)), w2), "vector", False),
    "−L_X ω": (Act(Neg(L(X)), w2), "vector", True),
    "0 operator": (Act(Integer(0), w2), "vector", True),
    "f·f (no form)": (Product(f, f), "vector", False),
    "undeclared u": (u, "vector", False),
    # Product: one certified factor times scalars, or forms only (their
    # graded product); never a vector / multivector beside another factor
    # (K-SAG gate 2 K-4, gate 3 K-1)
    "P·α (bivector times 1-form)": (Product(P, a), "vector", False),
    "X·α": (Product(X, a), "vector", False),
    "X·Y": (Product(X, Y), "covector", False),
    "α·β (graded product of forms)": (Product(a, b), "vector", True),
    "f·α·β": (Product(f, a, b), "vector", True),
    "f·P (declared f)": (Product(f, P), "covector", True),
    "X∧Y (covector slots)": (Wedge(X, Y), "covector", True),
    "X∧α (mixed kinds)": (Wedge(X, a), "vector", False),
    "ω + P (mixed kinds)": (Sum(w2, P), "vector", False),
}


@pytest.mark.parametrize("name", sorted(GRID))
def test_the_judgment_follows_the_heads_type(name):
    head, kind, want = GRID[name]
    node = MultiEval(head, Y, Z, slot_kind=kind) if kind == "vector" else MultiEval(head, a, b)
    assert alternation(node, reg) is want


@pytest.mark.parametrize("name", sorted(GRID))
def test_the_simplifier_uses_the_judgment(name):
    head, kind, want = GRID[name]
    rep = (Y, Y) if kind == "vector" else (a, a)
    node = MultiEval(head, *rep)
    try:
        out = simplify(node, reg)
    except ValueError:
        assert not want  # an ungradable undeclared factor: the simplifier refuses, never zeroes
        return
    assert (out == Integer(0)) is want


def test_declared_antisymmetric_untyped_head_is_an_assumption():
    r = PropertyRegistry()
    s = Symbol("s")
    node = MultiEval(s, X, X)
    assert simplify(node, r) == node
    r.declare(s, Antisymmetric())
    assert simplify(node, r) == Integer(0)
    from jacopy.core.registry import begin_reads, end_reads

    log = begin_reads()
    try:
        alternation(node, r)
    finally:
        end_reads(log)
    assert any(entry[0] == s and entry[1] is Antisymmetric for entry in log)  # the read is recorded


def test_slot_kinds_and_arity_are_checked():
    with pytest.raises(MultiEvalSlotError):
        MultiEval(w2, a, b, slot_kind="covector")  # a 2-form takes vectors
    with pytest.raises(MultiEvalSlotError):
        MultiEval(P, X, Y, slot_kind="vector")  # a bivector takes covectors
    with pytest.raises(MultiEvalSlotError):
        MultiEval(Tensor("M", upper=1, lower=1), a, X, alternating=True)  # mixed slots never alternate
    assert MultiEval(w2, X, Y).slot_kind == "vector" and MultiEval(P, a, b).slot_kind == "covector"
    assert MultiEval(T, X, Y).slot_kind == "vector"  # one spelling of a (0,2)-tensor's slots
    # arity 3 on a 2-form: not alternating, the repeated slot stays
    node = MultiEval(w2, X, X, Y)
    assert not alternation(node, reg) and simplify(node, reg) == node


def test_a_graded_symbol_is_not_a_form():
    r = PropertyRegistry()
    w = Symbol("w3")
    r.declare(w, Graded(3))
    node = MultiEval(Act(Interior(X), w), Y, Y)
    assert not alternation(node, r) and simplify(node, r) == node  # main: 0


def test_non_skew_d_plus_lie_derivative_does_not_vanish():
    # P3-2: (L_v + d_E) m (u, u) with a non-skew d_E is not 0
    from jacopy.central.algebroid import algebroid, algebroid_engine
    from jacopy.central.algebroid.calculus import algebroid_calculus
    from jacopy.central.objects import Bundle
    from jacopy.proof.result import prove

    C = algebroid("C", Bundle("C"), declare=("leibniz",))
    (s,) = C.sections("s")
    (m,) = forms("m", degree=1, bundle=C.bundle)
    calc = algebroid_calculus(C)
    r = PropertyRegistry()
    (g,) = functions("g", registry=r)
    for op in (Sum(calc.lie(s), calc.d), Sum(Product(g, calc.lie(s)), calc.d), Neg(calc.d),
               Sum(Product(Integer(0), calc.lie(s)), calc.d)):
        node = MultiEval(Act(op, m), s, s, slot_kind="vector")
        assert not alternation(node, r)
        assert not prove(node, Integer(0), engine=algebroid_engine(C, registry=r), registry=r).closed


# --- K-SAG gate 2, M-1: the alternating keyword is not identity data ------


def test_the_alternating_keyword_does_not_split_a_value():
    from jacopy.central.tangent.engine import tangent_engine
    from jacopy.proof.result import prove

    r = PropertyRegistry()
    eng = tangent_engine(registry=r)
    A, B = MultiEval(w2, X, Y), MultiEval(w2, X, Y, alternating=False)
    assert A == B and hash(A) == hash(B)
    assert prove(A, B, engine=eng, registry=r).status == "CLOSED"
    swapped = MultiEval(w2, Y, X, alternating=False)
    assert prove(Sum(A, swapped), Integer(0), engine=eng, registry=r).status == "CLOSED"
    # an opaque head declared antisymmetric: the keyword is still no identity data, but a slot
    # symmetry gives the head NO value type (K-SAG F25-T4, lead decision (B)): the goal is RESIDUAL
    # with that reason. The closing case with a declared value type waits for the Faz 3 signature
    # declaration (migration register: F25-T4 R3 alternation keyword)
    s = Symbol("s")
    r.declare(s, Antisymmetric())
    n1, n2 = MultiEval(s, X, Y), MultiEval(s, X, Y, alternating=False)
    assert n1 == n2
    untyped = "declares a slot symmetry but no value type"
    res = prove(n1, n2, engine=tangent_engine(registry=r), registry=r)
    assert res.status == "RESIDUAL" and untyped in res.reason, res.reason  # F25G3 K1 K-4: the deleted check
    res = prove(Sum(n1, MultiEval(s, Y, X, alternating=False)), Integer(0), engine=tangent_engine(registry=r), registry=r)
    assert res.status == "RESIDUAL" and untyped in res.reason, res.reason
    # the same opaque antisymmetric head WITH a value type (Graded(2)): both goals close end to end, the
    # wrong value does not; the keyword still splits nothing
    r2, t = PropertyRegistry(), Symbol("t")
    r2.declare(t, Antisymmetric())
    r2.declare(t, Graded(2))
    m1, m2 = MultiEval(t, X, Y), MultiEval(t, X, Y, alternating=False)
    assert m1 == m2
    flipped = Sum(m1, MultiEval(t, Y, X, alternating=False))
    for method in ("expand", "search"):
        eng2 = tangent_engine(registry=r2)
        assert prove(m1, m2, engine=eng2, registry=r2, method=method).status == "CLOSED", method
        assert prove(flipped, Integer(0), engine=eng2, registry=r2, method=method).status == "CLOSED", method
        assert prove(flipped, Integer(1), engine=eng2, registry=r2, method=method).status == "RESIDUAL", method
    # alternating=True still refuses mixed slots
    with pytest.raises(MultiEvalSlotError):
        MultiEval(Tensor("M", upper=1, lower=1), a, X, alternating=True)


# --- K-SAG gate 2, S-2: a caller class grants no symmetry ------------------


def test_a_caller_class_claim_grants_no_alternation():
    from jacopy.algebra.derivation import Derivation
    from jacopy.central.tangent.engine import tangent_engine
    from jacopy.core.symmetry import symmetry_of
    from jacopy.proof.result import prove

    class Fake(Symbol):
        alternating_values = True  # a caller class's claim, not a declaration

    class FakeOp(Derivation):
        alternating_values = "inherit"

    r = PropertyRegistry()
    T = Fake("T")
    node = MultiEval(T, X, X)
    assert not alternation(node, r) and simplify(node, r) == node
    assert prove(node, Integer(0), engine=tangent_engine(registry=r), registry=r).status != "CLOSED"
    D = FakeOp("D", 0)
    n2 = MultiEval(Act(D, Tensor("T2", upper=0, lower=2)), X, X)
    assert not alternation(n2, r) and simplify(n2, r) == n2
    # the registry is the channel — but a slot symmetry gives the head no value type (K-SAG F25-T4,
    # lead decision (B)): declared Antisymmetric only, the goal is RESIDUAL with that reason; the closing
    # case waits for the Faz 3 signature declaration (migration register: F25-T4 R3 caller class claim)
    r.declare(T, Antisymmetric())
    res = prove(node, Integer(0), engine=tangent_engine(registry=r), registry=r)
    assert res.status == "RESIDUAL" and "declares a slot symmetry but no value type" in res.reason, res.reason

    class FakeSym(Symbol):
        slot_symmetry = "anything"  # a caller-class symmetry grant is never read

    assert symmetry_of(FakeSym("U"), PropertyRegistry()) is None


# --- K-SAG gate 3, S-1: Antisymmetric is a BINARY declaration --------------


@pytest.mark.parametrize("n", [2, 3, 4])
def test_antisymmetric_declares_two_slots_only(n):
    from jacopy.algorithms.perm_canon import antisymmetric_slots
    from jacopy.core.properties import SlotSymmetries

    r = PropertyRegistry()
    T = Symbol("T")
    r.declare(T, Antisymmetric())
    vs = vector_fields(" ".join(f"V{i}" for i in range(n)))
    rep = MultiEval(T, vs[0], vs[0], *vs[2:])
    if n == 2:
        assert alternation(rep, r) and simplify(rep, r) == Integer(0)
    else:
        with pytest.raises(MultiEvalSlotError, match="SlotSymmetries"):
            alternation(rep, r)
        with pytest.raises(MultiEvalSlotError):
            simplify(rep, r)
        # the explicit declaration of the n-slot symmetry is the channel
        U = Symbol("U")
        r.declare(U, SlotSymmetries(n, tuple((q.perm, q.sign) for q in antisymmetric_slots(n, tuple(range(n))))))
        assert simplify(MultiEval(U, vs[0], vs[0], *vs[2:]), r) == Integer(0)
    # under an operator the slot count is shifted by its degree: (ι_X T)
    # on n - 1 slots evaluates T on n
    node = MultiEval(Act(Interior(X), T), *vs[1:]) if n > 2 else None
    if node is not None and n - 1 >= 2:
        with pytest.raises(MultiEvalSlotError):
            alternation(node, r)
    # inside a wedge the factor's slot count is unknown: no alternation from it
    assert not alternation(MultiEval(Wedge(T, a), *vs[:2]), r) if n == 2 else True


# --- K-SAG gate 3, M-1: a compound head's slot kind comes from its signature


def test_a_compound_heads_slot_kind_is_read_from_its_signature():
    from jacopy.central.tangent.engine import tangent_engine
    from jacopy.proof.result import prove

    r = PropertyRegistry()
    n = MultiEval(Wedge(X, Y), a, b)
    assert n.slot_kind == "covector" and n == MultiEval(Wedge(X, Y), a, b, slot_kind="covector")
    assert alternation(n, r)
    eng = tangent_engine(registry=r)
    assert prove(Sum(n, MultiEval(Wedge(X, Y), b, a)), Integer(0), engine=eng, registry=r).status == "CLOSED"
    assert prove(MultiEval(Wedge(X, Y), a, a), Integer(0), engine=eng, registry=r).status == "CLOSED"
    assert MultiEval(Wedge(a, b), X, Y).slot_kind == "vector"
    # an untypable compound head keeps the default; an explicit kind stands
    assert MultiEval(Product(u, w2), X, Y).slot_kind == "vector"
    assert not alternation(MultiEval(Wedge(X, Y), Z, Z, slot_kind="vector"), r)


def test_an_odd_square_in_a_product_is_zero():
    # K-SAG gate 2 K-5: a·a = −a·a for a 1-form (as a·b + b·a = 0 already)
    r = PropertyRegistry()
    (g,) = functions("g", registry=r)
    assert simplify(Product(a, a), r) == Integer(0)
    assert simplify(Product(a, b, a), r) == Integer(0)
    assert simplify(Product(g, a, a), r) == Integer(0)
    assert simplify(Product(w2, w2), r) != Integer(0)  # an even square stays
    assert simplify(Product(X, X), r) != Integer(0)  # operator composition never swaps
