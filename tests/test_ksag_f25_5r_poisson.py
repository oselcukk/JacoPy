"""K-SAG Faz 2.5 round 5, lane R: Poisson / tilde items from lane C's probe sweep.

(a) ``LieDCommutationDefinition.theorem_proof_builder`` called
``prove_L_commutes_with_d_on_functions(X, f, registry=)`` without the
direction ``Y`` the prover requires, so the foundational-mode derivation of
``L_X(df) = d(X(f))`` raised TypeError. The builder now proves the 1-form
identity on a fresh certified generic direction.
"""

from jacopy.algebra.derivation import Act
from jacopy.central.objects import functions, vector_fields
from jacopy.central.tangent.exterior import CARTAN_TM, d
from jacopy.core.registry import PropertyRegistry
from jacopy.packages.poisson.core import poisson_structure
from jacopy.packages.poisson.tilde import LieDCommutationDefinition, tilde_engine


def test_the_l_d_commutation_builder_runs_and_derives_the_rule():
    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    (X,) = vector_fields("X")
    node = Act(CARTAN_TM.lie(X), d(f))
    rule = LieDCommutationDefinition(reg)
    assert rule.matches(node)
    chain = rule.theorem_proof_builder()(node)
    assert list(chain)
    # the probe direction is fresh: a caller's Y is not captured
    (Y,) = vector_fields("Y")
    chain2 = rule.theorem_proof_builder()(Act(CARTAN_TM.lie(Y), d(f)))
    assert list(chain2)
    # foundational mode attaches the derivation under the step
    eng = tilde_engine(poisson_structure(), registry=reg).with_mode("foundational")
    out, steps = eng.expand(node)
    assert out == d(Act(X, f))
    assert steps[0].provenance_tag == "theorem" and steps[0].children


# --------------------------------------------------------------------- #
# Pairing slots are read by ROLE in the tilde / Nambu rules (T K3e K-1)  #
# --------------------------------------------------------------------- #


def _ev(head, x, y):
    from jacopy.core.multi_eval import MultiEval

    return MultiEval(head, x, y, alternating=True, slot_kind="covector")


def test_both_spellings_of_a_pairing_give_one_verdict():
    from jacopy.central.objects import forms
    from jacopy.core.pairing import Pairing
    from jacopy.packages.drinfeld.tilde_calculus import _tilde_engine
    from jacopy.packages.poisson.nambu import nambu_structure
    from jacopy.packages.poisson.tilde import TildeInterior
    from jacopy.proof.result import prove

    reg = PropertyRegistry()
    a, b = forms("a b", degree=1)
    P = poisson_structure("π")
    eng = tilde_engine(P, registry=reg)
    head = Act(TildeInterior(a), P.pi)
    N = nambu_structure("Π", p=1, declare=("fundamental-identity",))
    ne = _tilde_engine(N, reg)
    for e, pair, rhs, wrong in (
        (eng, (head, b), _ev(P.pi, a, b), _ev(P.pi, b, a)),
        (ne, (N.sharp_vf(a), b), _ev(N.pi, a, b), _ev(N.pi, b, a)),
        (eng, (P.sharp_vf(a), b), _ev(P.pi, a, b), _ev(P.pi, b, a)),
    ):
        for x, y in (pair, pair[::-1]):
            assert prove(Pairing(x, y), rhs, engine=e, registry=reg).status == "CLOSED", (x, y)
            assert prove(Pairing(x, y), wrong, engine=e, registry=reg).status != "CLOSED", (x, y)


# --------------------------------------------------------------------- #
# K3d M-1: the left Leibniz of a Lie algebroid closes                    #
# --------------------------------------------------------------------- #


def _left_leibniz(decl):
    from jacopy.central.algebroid import algebroid, algebroid_engine
    from jacopy.central.objects import Bundle
    from jacopy.core.expr import Neg, Product, Sum
    from jacopy.proof.result import prove

    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    E = algebroid("E", Bundle("E"), declare=decl)
    u, v = E.sections("u v")
    eng = algebroid_engine(E, registry=reg)
    lhs = E.bracket(Product(f, u), v)
    right = Sum(Product(f, E.bracket(u, v)), Neg(Product(Act(E.anchor(v), f), u)))
    wrong = Sum(Product(f, E.bracket(u, v)), Product(Act(E.anchor(v), f), u))
    return prove(lhs, right, engine=eng, registry=reg).status, prove(lhs, wrong, engine=eng, registry=reg).status


def test_k3d_m1_left_leibniz_of_a_lie_algebroid():
    assert _left_leibniz(("lie",)) == ("CLOSED", "RESIDUAL")
    # antisymmetry alone or right-Leibniz alone do not give it
    assert _left_leibniz(("antisymmetric",))[0] != "CLOSED"
    assert _left_leibniz(("right-leibniz",))[0] != "CLOSED"
