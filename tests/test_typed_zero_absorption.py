"""K-SAG phase 2 (lane B): ``0·x`` is absorbed only when it is a typed zero.

The simplifier's zero absorption (``algorithms.simplify.absorb_zero_products``,
the ``Act(0-product, x)`` step of ``algorithms.product_rule``) asks THE
structural zero judgment of the kernel
(``proof.kernel.extensionality.structurally_zero``): ``0·x`` collapses
only when ``x`` is defined and typed for the slot. The value slots
``form``, ``function`` and ``vector_field`` belong to that one table.
"""

from __future__ import annotations

import pytest

from jacopy.algebra.derivation import Act
from jacopy.algorithms import simplify
from jacopy.central.objects import Bundle, PVector, forms, functions, tensors, vector_fields
from jacopy.central.objects.interior import Interior
from jacopy.central.tangent.engine import tangent_engine
from jacopy.core.expr import Integer, Power, Product, Symbol
from jacopy.core.multi_eval import MultiEval
from jacopy.core.pairing import Pairing
from jacopy.core.registry import PropertyRegistry
from jacopy.proof.kernel.extensionality import ZERO_SLOTS, structurally_zero
from jacopy.proof.result import prove

reg = PropertyRegistry()
(f,) = functions("f", registry=reg)
X, Y = vector_fields("X Y")
a, b = forms("α β", degree=1)
(w,) = forms("ω", degree=2)
P = PVector("P", degree=2)
Z = Integer(0)
(u,) = vector_fields("u", bundle=Bundle("E"))
(T,) = tensors("T", upper=1, lower=1)


def _slots(e):
    return {s for s in ZERO_SLOTS if structurally_zero(e, reg, s)}


# value -> the slots it is the zero of ("" = none: undefined / untyped)
TABLE = {
    "0·X": (Product(Z, X), {"operator", "tangent", "vector_field"}),
    "0·α": (Product(Z, a), {"form"}),
    "0·f·α": (Product(Z, f, a), {"form"}),
    "0·α·β": (Product(Z, a, b), {"form"}),
    "0·f": (Product(Z, f), {"operator", "function"}),
    "0·P": (Product(Z, P), {"multivector"}),
    "0·⟨α,X⟩": (Product(Z, Pairing(a, X)), {"function"}),
    "0·ω(X,Y)": (Product(Z, MultiEval(w, X, Y)), {"function"}),
    "0·0^(−1)": (Product(Z, Power(Z, Integer(-1))), set()),
    "0·⟨α,β⟩": (Product(Z, Pairing(a, b)), set()),
    # a partial evaluation is typed by its head (K-SAG MERGE2): ω(X) = ι_X ω, a 1-form
    "0·ω(X)": (Product(Z, MultiEval(w, X)), {"form"}),
    "0·ω(X,Y,X)": (Product(Z, MultiEval(w, X, Y, X)), set()),  # more arguments than slots: ill-typed
    "hsym·0": (Product(Symbol("hsym"), Z), set()),
    # 0·x = 0 is a module axiom for every element x of a module, a tensor and a valued form included
    # (K-SAG F26-T fix round 7, gate r7 KT K-1)
    "0·T": (Product(Z, T), {"tensor"}),
    "0·f·T": (Product(Z, f, T), {"tensor"}),
    "0·α·u": (Product(Z, a, u), {"valued_form"}),
    "0·(α·u)": (Product(Z, Product(a, u)), {"valued_form"}),
    "α·0·u": (Product(a, Z, u), {"valued_form"}),
    "0·f·α·u": (Product(Z, f, a, u), {"valued_form"}),
    "0·ω·u": (Product(Z, w, u), {"valued_form"}),
    "0·α·P": (Product(Z, a, P), {"valued_form"}),
    "0·α·T": (Product(Z, a, T), {"valued_form"}),
    "0·α·X": (Product(Z, a, X), {"valued_form"}),
    "0·⟨α,β⟩·u": (Product(Z, Pairing(a, b), u), set()),
}


@pytest.mark.parametrize("name", sorted(TABLE))
def test_the_value_slots_of_the_zero_judgment(name):
    e, want = TABLE[name]
    got = _slots(e)
    assert got >= want and (not want) == (not got), (name, got)


@pytest.mark.parametrize("name", sorted(TABLE))
def test_the_simplifier_absorbs_exactly_the_typed_zeros(name):
    e, want = TABLE[name]
    assert (simplify(e, reg) == Integer(0)) is bool(want), name


@pytest.mark.parametrize(
    "lhs, closes",
    [
        (Act(Product(Z, Power(Z, Integer(-1))), f), False),
        (Act(Product(Z, Pairing(a, b)), f), False),
        (Act(Product(Symbol("hsym"), Z), f), False),
        (Act(Product(Interior(X), Z), a), True),  # ι_X∘0 is the zero operator: ι_X(0) = 0
        (Act(Product(Z, X), f), True),
        (Product(Z, X), True),
        (Product(Z, a), True),
        (Product(Z, f), True),
    ],
    ids=["0·0^-1", "0·<α,β>", "hsym·0", "ι_X·0", "(0·X)(f)", "0·X", "0·α", "0·f"],
)
def test_zero_absorption_on_the_proof_path(lhs, closes):
    r = prove(lhs, Integer(0), engine=tangent_engine(registry=reg), registry=reg)
    assert (r.status == "CLOSED") is closes, (lhs, r.status)


# --------------------------------------------------------------------- #
# An application D(x) in value position (K-SAG MERGE2): a function by    #
# its typing when D is a degree-0 derivation and x a function            #
# --------------------------------------------------------------------- #


def _application_cast():
    from jacopy.central.algebroid import algebroid
    from jacopy.central.objects import Bundle
    from jacopy.central.objects.vector_field import VectorField
    from jacopy.central.tangent.cartan import lie_derivative
    from jacopy.core.expr import Neg, Sum
    from jacopy.core.properties import Graded

    r = PropertyRegistry()
    g, h, k = functions("g h k", registry=r)
    A, B = vector_fields("A B")
    al, be = forms("al be", degree=1)
    S = Symbol("S")
    r.declare(S, Graded(1))
    E = algebroid("E")
    (u,) = E.sections("u")
    W = VectorField("W", bundle=Bundle("F"))
    closes = {
        "0·A(g)": Product(Z, Act(A, g)),
        "A(g)·0": Product(Act(A, g), Z),
        "0·A(B(g))": Product(Z, Act(A, Act(B, g))),
        "0·(A(g)+B(h))": Product(Z, Sum(Act(A, g), Act(B, h))),
        "0·k·A(g)": Product(Z, k, Act(A, g)),
        "0·(k·A)(g)": Product(Z, Act(Product(k, A), g)),
        "0·(A+B)(g)": Product(Z, Act(Sum(A, B), g)),
        "0·L_A(g)": Product(Z, Act(lie_derivative(A), g)),
        "0·rho(u)(g)": Product(Z, Act(E.anchor(u), g)),
        "0·A(<al,B>)": Product(Z, Act(A, Pairing(al, B))),
        "0·-A(g)": Product(Z, Neg(Act(A, g))),
    }
    stays_open = {
        "0·T(g) undeclared operator": Product(Z, Act(Symbol("T"), g)),
        "0·S(g) Graded(1) symbol": Product(Z, Act(S, g)),
        "0·W(g) vector of a bundle F": Product(Z, Act(W, g)),
        "0·u(g) section of E": Product(Z, Act(u, g)),
        "0·(<al,be>·A)(g) untyped coefficient": Product(Z, Act(Product(Pairing(al, be), A), g)),
        "0·A(<al,be>) untyped argument": Product(Z, Act(A, Pairing(al, be))),
        "0·A(al) a form argument": Product(Z, Act(A, al)),
        "0·A(T) undeclared argument": Product(Z, Act(A, Symbol("T"))),
        "0·A(0^-1) undefined argument": Product(Z, Act(A, Power(Z, Integer(-1)))),
    }
    return r, closes, stays_open


_R, _CLOSES, _OPEN = _application_cast()


def _closed(e):
    return prove(e, Z, engine=tangent_engine(registry=_R), registry=_R).status == "CLOSED"


@pytest.mark.parametrize("name", sorted(_CLOSES))
def test_a_typed_application_in_value_position_is_a_function(name):
    e = _CLOSES[name]
    assert simplify(e, _R) == Z, name
    assert _closed(e), name


@pytest.mark.parametrize("name", sorted(_OPEN))
def test_an_untyped_application_stays_as_written(name):
    e = _OPEN[name]
    assert simplify(e, _R) != Z, name
    assert not _closed(e), name


def test_wrong_fix_without_the_application_typing_reopens_the_value_zeros(monkeypatch):
    # the closing half is due to the application rule: switch it off and
    # every case is RESIDUAL again (a zero term of a sum is no longer
    # dropped without the judgment either: MERGE2 §9)
    import jacopy.proof.result as R
    from jacopy.proof.kernel import extensionality as K

    monkeypatch.setattr(K, "_typed_application", lambda c, reg: False)
    # prove's final comparison reads 0·A(g) (A(g) a typed value) as the zero polynomial too (THE scalar polynomial
    # judge, K-SAG F26-MEK item 5, K5-b): the wrong fix switches that second path off as well
    monkeypatch.setattr(R, "_zero_polynomial_facts", lambda *a, **k: None)
    reopened = {n for n, e in _CLOSES.items() if not _closed(e) and simplify(e, _R) != Z}
    assert reopened == set(_CLOSES), sorted(set(_CLOSES) - reopened)


def test_wrong_fix_typing_by_the_signature_alone_types_an_ill_typed_application(monkeypatch):
    # the _typed_operator guard keeps an evaluation coefficient out of the
    # operator. Since K-SAG F25 the evaluation itself is typed by THE typing
    # (kind_of: ⟨α,β⟩ of two 1-forms is a MISMATCH), so the coefficient is
    # refused at the source too: with the guard off the application stays
    # untyped; with the evaluation typing ALSO reverted to the old reading
    # (every evaluation a function, J-004) the guard is what refuses it.
    from jacopy.central.objects import kind as KD
    from jacopy.proof.kernel import extensionality as K

    e = _OPEN["0·(<al,be>·A)(g) untyped coefficient"]
    assert not structurally_zero(e, _R, "function")
    monkeypatch.setattr(K, "_typed_operator", lambda c, reg: True)
    assert not structurally_zero(e, _R, "function")
    monkeypatch.setattr(KD, "_kind_of_pairing", lambda expr, registry: KD.FUNCTION)
    assert structurally_zero(e, _R, "function")
