"""Forms times a valued form: Ω(M; E) = Ω(M) ⊗ Γ(E), the tensor product over C∞(M), is a graded Ω(M)-module
(K-SAG F26-T fix round 6, item 2; gate r6 M-1, MK K-2, KY K-2).

``α∧(β⊗u) = (α∧β)⊗u`` and ``(β⊗u)∧α = (−1)^{pq} α∧(β⊗u)`` (p = |α|, q = |β|): the second gives
``ι_X(α·(β·u)) = (−1)^{pq} ι_X((β·u)·α)`` (apply ι_X to both sides of the swap), measured here for
p, q ∈ {1, 2, 3}, and the wrong sign never closes. ``ι_X`` being a derivation of degree −1 is the Leibniz rule
of the next test, not the reason of this one.
One element written as two trees, ``α·(β·u)``, ``α·β·u`` and ``(α∧β)·u``, has one normal form: the form
part of a valued form written forms·value is their wedge (the value is not moved).

Not given a law here (each pair is its own structure; the typing of those products is a later stage): a
form beside a multivector, a tensor or a section of E (``a·P``, ``a·T``, ``a·u``), two valued forms.
"""

from __future__ import annotations

import pytest

import jacopy
from jacopy.algebra.derivation import Act
from jacopy.central.algebroid import algebroid
from jacopy.central.objects import forms, p_vectors, tensors, vector_fields
from jacopy.central.objects.bundle import Bundle
from jacopy.central.objects.interior import Interior
from jacopy.central.tangent.tangent_expansion import tangent_engine
from jacopy.core.expr import Neg, Product
from jacopy.core.registry import PropertyRegistry
from jacopy.core.wedge import Wedge
from jacopy.proof import certify
from jacopy.proof.result import Goal, prove
from jacopy.proof.strategies import ExpandAndSimplify
from jacopy.proof.verifier import show_equal

PATHS = ("prove", "search", "eas", "certify", "show_equal")


def _run(path, lhs, rhs, eng, reg):
    try:
        if path == "prove":
            return prove(lhs, rhs, engine=eng, registry=reg)
        if path == "search":
            return prove(lhs, rhs, engine=eng, registry=reg, method="search", prefer="shortest")
        if path == "eas":
            return prove(lhs, rhs, engine=eng, registry=reg, method=ExpandAndSimplify())
        if path == "certify":
            chain = ExpandAndSimplify().prove(lhs, rhs, registry=reg, engine=eng)
            return certify(Goal(lhs, rhs), chain, registry=reg, engine=eng)
        if path == "show_equal":
            return show_equal(lhs, rhs, engine=eng, registry=reg)
    except jacopy.errors.JacoPyError:
        return None
    raise AssertionError(path)


def _closed_paths(lhs, rhs):
    reg = PropertyRegistry()
    eng = tangent_engine(registry=reg)
    out = []
    for p in PATHS:
        res = _run(p, lhs, rhs, eng, reg)
        if res is not None and getattr(res, "status", "CLOSED") == "CLOSED":
            out.append(p)
    return out


(_X,) = vector_fields("X")
_iX = Interior(_X)
_E = algebroid("E", Bundle("E"), declare=("antisymmetric",))
(_u, _v) = _E.sections("u v")
(_P3,) = p_vectors("P3", degree=3)
(_T,) = tensors("T", upper=1, lower=1)
_A = {p: forms(f"a{p}", degree=p)[0] for p in (1, 2, 3)}
_B = {q: forms(f"b{q}", degree=q)[0] for q in (1, 2, 3)}
_VALUES = {"section": _u, "trivector": _P3}
_DEGREES = [(p, q) for p in (1, 2, 3) for q in (1, 2, 3)]


def _sign(n, e):
    return e if n % 2 == 0 else Neg(e)


@pytest.mark.parametrize("value", sorted(_VALUES))
@pytest.mark.parametrize("p,q", _DEGREES)
def test_the_interior_of_a_form_and_a_valued_form_swaps_by_the_module_sign(value, p, q):
    a, bu = _A[p], Product(_B[q], _VALUES[value])
    lhs, rhs = Act(_iX, Product(a, bu)), Act(_iX, Product(bu, a))
    assert _closed_paths(lhs, _sign(p * q, rhs)) == list(PATHS)
    assert _closed_paths(lhs, _sign(p * q + 1, rhs)) == []


@pytest.mark.parametrize("value", sorted(_VALUES))
@pytest.mark.parametrize("p,q", _DEGREES)
def test_a_valued_form_written_as_two_trees_is_one_element(value, p, q):
    a, b, val = _A[p], _B[q], _VALUES[value]
    assert _closed_paths(Product(a, Product(b, val)), Product(Wedge(a, b), val)) == list(PATHS)
    assert _closed_paths(Act(_iX, Product(a, Product(b, val))), Act(_iX, Product(a, b, val))) == list(PATHS)


@pytest.mark.parametrize("pair", ["form-multivector", "form-tensor", "form-section", "valued-valued"])
def test_no_swap_law_beyond_the_module(pair):
    a, b = _A[1], _B[1]
    x, y = {"form-multivector": (a, _P3), "form-tensor": (a, _T), "form-section": (a, _u),
            "valued-valued": (Product(a, _u), Product(b, _v))}[pair]
    assert _closed_paths(Product(x, y), Product(y, x)) == []
    assert _closed_paths(Product(x, y), Neg(Product(y, x))) == []


@pytest.mark.parametrize("value", sorted(_VALUES))
@pytest.mark.parametrize("p,q", _DEGREES)
def test_the_interior_contracts_both_form_parts_with_the_sign_of_the_first(value, p, q):
    """``ι_X(α·(β·u)) = ι_Xα·(β·u) + (−1)^p α·ι_X(β·u)`` in every degree (gate r6 KT K-4: the round-5 test held
    p = q = 1 only, so a constant ``−`` passed it); the other sign never closes."""
    a, bu = _A[p], Product(_B[q], _VALUES[value])
    lhs = Act(_iX, Product(a, bu))

    def split(sign):
        from jacopy.core.expr import Sum

        return Sum(Product(Act(_iX, a), bu), _sign(sign, Product(a, Act(_iX, bu))))

    assert _closed_paths(lhs, split(p)) == list(PATHS)
    assert _closed_paths(lhs, split(p + 1)) == []


# --- the plain swap (fix round 6b, item 3) -----------------------------------------------------------------------
# a·(b·u) = (−1)^{pq} (b·u)·a holds in Ω(M; E) (the right action (β⊗u)∧α := (β∧α)⊗u). It does not close: simplify
# flattens (b·u)·a to b·u·a first (algorithms/simplify.py, step 1); the valued-form normal form of
# normalize_alternating gathers the forms of a product only when the value is its LAST factor, so a·b·u becomes
# (a∧b)·u while b·u·a stays; and the value never passes the form a, because the type judge reads a section (and a
# valued form) beside a form as an operator (product_factor_class "op", signed_swap_reading "composition", order
# judgment "order_operator") while kind_of types the same u·a as an E-valued form. The Product node does not record
# which product it is (the module product of a value and a form, or a composition): the mixed-product type of the
# later redesign (T-A/B). Moving the value inside the flat product is the form × section law, which this stage does
# not give (test_no_swap_law_beyond_the_module, "form-section"). It did not close on 9e3b7ca either.

_PLAIN_SWAP_REASON = (
    "plain swap a·(b·u) = (−1)^{pq}(b·u)·a: simplify flattens (b·u)·a to b·u·a, the valued-form normal form needs "
    "the value last, and the order judgment reads a section / valued form beside a form as a composition "
    "(product_factor_class 'op', order_operator) while kind_of types u·a as a valued form: the Product node does not "
    "record which product it is (mixed-product type, T-A/B); closing it is the form × section law")


@pytest.mark.xfail(strict=True, reason=_PLAIN_SWAP_REASON)
@pytest.mark.parametrize("value", sorted(_VALUES))
@pytest.mark.parametrize("p,q", _DEGREES)
def test_the_plain_swap_of_a_form_and_a_valued_form_closes(value, p, q):
    a, bu = _A[p], Product(_B[q], _VALUES[value])
    assert _closed_paths(Product(a, bu), _sign(p * q, Product(bu, a))) == list(PATHS)


@pytest.mark.parametrize("value", sorted(_VALUES))
@pytest.mark.parametrize("p,q", _DEGREES)
def test_the_plain_swap_with_the_wrong_sign_never_closes(value, p, q):
    a, bu = _A[p], Product(_B[q], _VALUES[value])
    assert _closed_paths(Product(a, bu), _sign(p * q + 1, Product(bu, a))) == []
