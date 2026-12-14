"""Zero and function coefficients of a valued form (K-SAG F26-T fix round 7, gate r7 KT K-1, M-1, M-2, K-3).

``Ω(M; E) = Γ(ΛT*M ⊗ E) ≅ Ω(M) ⊗_{C∞(M)} Γ(E)`` is a module over ``C∞(M)``: ``0·x = 0`` for every element ``x``
(a valued form, a tensor), and a function coefficient may stand anywhere in a product the typing reads as an
element of that module (``C∞(M)`` is central there). Neither law moves the value past a form: the swap of a
form and a section stays open (see ``test_contract_valued_form_module``).

Regressions measured by the gate: ``ι_X((β·v)·f) = ι_X(f·(β·v))`` closed on the base and only on the search
path after round 6 (its Leibniz term ``ι_X(f)·(β·v)`` left ``0·β·v`` unabsorbed), and the depth-3 right action
``ι_X((β·(γ·P))·α) = (−1)^{pq+pr} ι_X(α·(β·(γ·P)))`` with a multivector value left a function behind the value.
"""

from __future__ import annotations

import pytest

import jacopy
from jacopy.algebra.derivation import Act
from jacopy.central.algebroid import algebroid
from jacopy.central.objects import forms, functions, p_vectors, tensors, vector_fields
from jacopy.central.objects.bundle import Bundle
from jacopy.central.objects.interior import Interior
from jacopy.central.tangent.tangent_expansion import tangent_engine
from jacopy.core.expr import Integer, Neg, Product, Sum
from jacopy.core.registry import PropertyRegistry
from jacopy.proof import certify
from jacopy.proof.result import Goal, prove
from jacopy.proof.strategies import ExpandAndSimplify
from jacopy.proof.verifier import show_equal

PATHS = ("prove", "search", "eas", "certify", "show_equal")
_REG = PropertyRegistry()
(_f,) = functions("f", registry=_REG)
_X, _Y = vector_fields("X Y")
_E = algebroid("E", Bundle("E"), declare=("antisymmetric",))
(_u,) = _E.sections("u")
(_P2,) = p_vectors("P2", degree=2)
(_P3,) = p_vectors("P3", degree=3)
(_T,) = tensors("T", upper=1, lower=1)
_F = {p: forms(f"a{p}", degree=p)[0] for p in (1, 2, 3)}
_G = {p: forms(f"b{p}", degree=p)[0] for p in (1, 2, 3)}
_H = {p: forms(f"c{p}", degree=p)[0] for p in (1, 2)}
_Z = Integer(0)
_P = Product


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
        return show_equal(lhs, rhs, engine=eng, registry=reg)
    except jacopy.errors.JacoPyError:
        return None


def _closed(lhs, rhs):
    eng = tangent_engine(registry=_REG)
    return [p for p in PATHS
            if (lambda r: r is not None and getattr(r, "status", "CLOSED") == "CLOSED")(_run(p, lhs, rhs, eng, _REG))]


def _i(x, v=None):
    return Act(Interior(v if v is not None else _X), x)


def _sign(n, e):
    return e if n % 2 == 0 else Neg(e)


# --- K-1: zero annihilates every element of the module ---------------------------------------------------

_ZERO_ROWS = {
    "0·b·u": _P(_Z, _G[1], _u), "0·(b·u)": _P(_Z, _P(_G[1], _u)), "0·w·u": _P(_Z, _G[2], _u),
    "b·0·u": _P(_G[1], _Z, _u), "f·0·b·u": _P(_f, _Z, _G[1], _u), "0·b·X": _P(_Z, _G[1], _X),
    "0·b·P3": _P(_Z, _G[1], _P3), "0·b·T": _P(_Z, _G[1], _T), "0·T": _P(_Z, _T),
}


@pytest.mark.parametrize("name", sorted(_ZERO_ROWS))
def test_zero_annihilates_a_valued_form_and_a_tensor(name):
    assert _closed(_ZERO_ROWS[name], _Z) == list(PATHS)


def test_a_zero_term_beside_a_valued_form_drops():
    bu = _P(_G[1], _u)
    assert _closed(Sum(bu, _P(_Z, _G[2], _u)), bu) == list(PATHS)
    assert _closed(_P(_Z, _G[1], _u), bu) == []  # the zero is not the element


# --- M-1: a function coefficient on either side of a valued form -----------------------------------------


@pytest.mark.parametrize("value", ["u", "P3"])
@pytest.mark.parametrize("q", [1, 2, 3])
def test_the_interior_of_a_function_times_a_valued_form_does_not_depend_on_the_side(value, q):
    v = {"u": _u, "P3": _P3}[value]
    bv = _P(_G[q], v)
    assert _closed(_i(_P(bv, _f)), _i(_P(_f, bv))) == list(PATHS)
    assert _closed(_i(_P(_f, bv)), _P(_f, _i(_G[q]), v)) == list(PATHS)


def test_two_interiors_of_a_function_times_a_valued_form_anticommute():
    x = _P(_f, _P(_G[2], _u))
    assert _closed(_i(_i(x, _Y)), Neg(_i(_i(x), _Y))) == list(PATHS)


# --- K-2: ι_X vanishes on Ω⁰(M; E) -----------------------------------------------------------------------

_K2_REASON = (
    "gate r7 KT K-2: ι_X is zero on Ω⁰(M; E) as on functions, but THE typing reads an E-valued 0-form "
    "(ι_Y(β·u), f·u) as a section of E (kind vector) and types ι_X of a vector a known error (K-SAG F25-T4), so "
    "ι_X ι_Y(β·u) = 0 and ι_X(f·u) = 0 are INVALID. Closing it decides that ι_X of every section of E is zero "
    "(the section / 0-form-with-values reading, a typing decision: kind.py plus a rewrite rule), not one root")


@pytest.mark.xfail(strict=True, reason=_K2_REASON)
@pytest.mark.parametrize("row", ["iX iY(b.u)", "iX(f.u)"])
def test_the_interior_vanishes_on_a_valued_zero_form(row):
    x = {"iX iY(b.u)": _i(_i(_P(_G[1], _u), _Y)), "iX(f.u)": _i(_P(_f, _u))}[row]
    assert _closed(x, _Z) == list(PATHS)


# --- K-3 / M-2: a function after the value is a coefficient of the module --------------------------------


def test_a_function_after_the_value_is_a_coefficient():
    a, b = _F[1], _G[1]
    assert _closed(_P(a, _u, _f), _P(_f, a, _u)) == list(PATHS)
    assert _closed(_P(a, b, _P3, _f), _P(_f, a, b, _P3)) == list(PATHS)
    assert _closed(_P(a, _P(b, _P(_u, _f))), _P(_f, a, b, _u)) == list(PATHS)
    assert _closed(_P(a, _u, _f), _P(a, _u)) == []


@pytest.mark.parametrize("value", ["P2", "P3"])
@pytest.mark.parametrize("p,q,r", [(1, 1, 1), (2, 1, 1), (2, 1, 2), (2, 2, 1)])
def test_the_depth_three_right_action_with_a_multivector_value(value, p, q, r):
    v = {"P2": _P2, "P3": _P3}[value]
    a, b, c = _F[p], _G[q], _H[r]
    lhs, n3 = _i(_P(_P(b, _P(c, v)), a)), _i(_P(a, _P(b, _P(c, v))))
    assert _closed(lhs, _sign(p * q + p * r, n3)) == list(PATHS)
    assert _closed(lhs, _sign(p * q + p * r + 1, n3)) == []
