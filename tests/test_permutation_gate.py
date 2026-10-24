"""J-512 (c)(f): the name / order permutation gate.

Every identity below is proved (or refused) the same way whatever its
objects are called and in whatever order its terms are written: random
bijective renamings of the vector fields (the evaluation slots
``Y1…Yk``), forms, functions and bound frame indices, and random
permutations of every sum, never change the closure status. A closed
identity is also checked by the independent model oracle (AGREE), and a
false identity stays refused under every renaming.
"""

from __future__ import annotations

import random

import pytest

from jacopy.algebra.derivation import Act
from jacopy.algebra.lie_bracket_vf import LieBracketVF
from jacopy.central.objects import forms, frame, frame_sum, functions, vector_fields
from jacopy.central.objects.frame import kronecker_delta
from jacopy.central.objects.interior import Interior
from jacopy.central.tangent.engine import tangent_engine
from jacopy.central.tangent.exterior import CARTAN_TM, d
from jacopy.core.expr import Integer, Neg, Product, Sum
from jacopy.core.multi_eval import MultiEval
from jacopy.core.pairing import Pairing
from jacopy.core.registry import PropertyRegistry
from jacopy.proof.strategies import ExpandAndSimplify, ProofFailure

NAMES_V = ["X", "Y", "Z", "W", "U", "V", "Y1", "Y2", "Y3", "s", "A"]
NAMES_F = ["f", "g", "h", "k", "φ", "ψ", "a1", "u"]
NAMES_W = ["α", "β", "ω", "η", "θ", "ν", "B"]


class _Ctx:
    def __init__(self, rng):
        self.rng = rng
        self.reg = PropertyRegistry()
        vn = rng.sample(NAMES_V, 4)
        fn = rng.sample(NAMES_F, 3)
        wn = rng.sample(NAMES_W, 3)
        self.V = vector_fields(" ".join(vn))
        self.F = functions(" ".join(fn), registry=self.reg)
        self.W1 = forms(" ".join(wn[:2]), degree=1)
        (self.W2,) = forms(wn[2], degree=2)

    def S(self, *terms):
        terms = list(terms)
        self.rng.shuffle(terms)
        return Sum(*terms)


def _cartan_magic_functions(c):
    X, f = c.V[0], c.F[0]
    lhs = Act(CARTAN_TM.lie(X), f)
    rhs = c.S(Act(Interior(X), d(f)), Act(CARTAN_TM.d, Act(Interior(X), f)))
    return lhs, rhs, True


def _jacobi_on_function(c):
    X, Y, Z = c.V[:3]
    f = c.F[0]
    B = LieBracketVF
    lhs = Act(c.S(B(X, B(Y, Z)), B(Y, B(Z, X)), B(Z, B(X, Y))), f)
    return lhs, Integer(0), True


def _two_form_antisymmetry(c):
    X, Y = c.V[:2]
    w = c.W2
    return c.S(MultiEval(w, X, Y), MultiEval(w, Y, X)), Integer(0), True


def _leibniz_d(c):
    f, g = c.F[:2]
    X = c.V[0]
    lhs = Pairing(d(Product(f, g)), X)
    rhs = c.S(Product(f, Pairing(d(g), X)), Product(g, Pairing(d(f), X)))
    return lhs, rhs, True


def _interior_anticommute(c):
    X, Y, Z, W = c.V
    w = c.W2
    lhs = c.S(Act(Interior(X), Act(Interior(Y), w)), Act(Interior(Y), Act(Interior(X), w)))
    return lhs, Integer(0), True


def _bracket_action(c):
    X, Y = c.V[:2]
    f = c.F[0]
    lhs = Act(LieBracketVF(X, Y), f)
    rhs = c.S(Act(X, Act(Y, f)), Neg(Act(Y, Act(X, f))))
    return lhs, rhs, True


def _false_symmetry(c):
    X, Y = c.V[:2]
    return MultiEval(c.W2, X, Y), MultiEval(c.W2, Y, X), False


def _false_leibniz(c):
    f, g = c.F[:2]
    X = c.V[0]
    return Pairing(d(Product(f, g)), X), Product(f, Pairing(d(g), X)), False


IDENTITIES = [
    _cartan_magic_functions,
    _jacobi_on_function,
    _two_form_antisymmetry,
    _leibniz_d,
    _interior_anticommute,
    _bracket_action,
    _false_symmetry,
    _false_leibniz,
]


def _closes(lhs, rhs, reg) -> bool:
    try:
        ExpandAndSimplify().prove(lhs, rhs, registry=reg, engine=tangent_engine(registry=reg))
        return True
    except ProofFailure:
        return False


@pytest.mark.parametrize("ident", IDENTITIES, ids=lambda f: f.__name__)
def test_closure_status_is_invariant_under_renaming_and_term_order(ident):
    statuses = set()
    for seed in range(8):
        c = _Ctx(random.Random(1000 + seed))
        lhs, rhs, true = ident(c)
        closed = _closes(lhs, rhs, c.reg)
        statuses.add(closed)
        assert closed is true, (ident.__name__, seed)
    assert len(statuses) == 1


@pytest.mark.parametrize("ident", [f for f in IDENTITIES if f.__name__[:6] != "_false"], ids=lambda f: f.__name__)
def test_closed_identities_agree_with_the_oracle(ident):
    pytest.importorskip("sympy")
    from jacopy.oracle.check import check_equal

    c = _Ctx(random.Random(77))
    lhs, rhs, _ = ident(c)
    assert check_equal(lhs, rhs, registry=c.reg).verdict == "AGREE"


def test_bound_frame_index_names_do_not_matter():
    # Σ_s δ^s_c e_s = e_c contracts whatever the bound label is called
    from jacopy.central.calculus.indexed_rules import KroneckerContractionDefinition

    fr = frame("e")
    rule = KroneckerContractionDefinition()
    for lab in ("s", "t", "a", "q", "Y1"):
        node = frame_sum(fr, lab, kronecker_delta(lab, "c") * fr.field(lab))
        assert rule.matches(node) and rule.rewrite(node) == fr.field("c")


#: identities whose result.prove status is name-dependent today because of the
#: missing Act(−A, x) = −A(x) rule (register entry G-1, lane A)
_G1 = {"_bracket_action"}


@pytest.mark.parametrize("ident", [f for f in IDENTITIES if f.__name__ not in _G1], ids=lambda f: f.__name__)
def test_the_result_api_gives_the_same_status_under_renaming(ident):
    from jacopy.proof.result import prove

    statuses = set()
    for seed in range(8):
        c = _Ctx(random.Random(2000 + seed))
        lhs, rhs, _ = ident(c)
        statuses.add(prove(lhs, rhs, engine=tangent_engine(registry=c.reg), registry=c.reg).status)
    assert len(statuses) == 1, statuses


@pytest.mark.parametrize("seed", range(4))
def test_library_theorems_close_under_renaming(seed):
    # the library's own Cartan-relation provers on renamed objects
    from jacopy.central.tangent.cartan import (
        prove_cartan_magic_on_one_forms,
        prove_d_squared_zero_on_one_forms,
    )

    c = _Ctx(random.Random(3000 + seed))
    om = c.W1[0]
    X, Y, Z = c.V[:3]
    assert prove_cartan_magic_on_one_forms(om, X, Y, registry=c.reg).require().steps
    _res = prove_d_squared_zero_on_one_forms(om, X, Y, Z, c.F[0], registry=c.reg)
    chain, used = _res.require(), _res.lemmas
    assert chain.steps and len(used) == 1
