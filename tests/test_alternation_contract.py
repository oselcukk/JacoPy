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
        assert not prove(algebroid_engine(C, registry=r), node, Integer(0), registry=r).closed
