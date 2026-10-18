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
from jacopy.central.objects import PVector, forms, functions, vector_fields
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
    "0·ω(X)": (Product(Z, MultiEval(w, X)), set()),
    "hsym·0": (Product(Symbol("hsym"), Z), set()),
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
    r = prove(tangent_engine(registry=reg), lhs, Integer(0), registry=reg)
    assert (r.status == "CLOSED") is closes, (lhs, r.status)
