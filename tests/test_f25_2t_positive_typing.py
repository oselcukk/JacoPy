"""Phase 2.5 round 2, lane T: positive typing (F25-2 brief, Lane T items 1, 3, 6).

A rule fires only when its operand is SHOWN to be of the right type; a
value of unknown or known-wrong type neither passes as "fits" nor fires a
rule. Each wrong closure of the F25G gates is a regression test here
(RESIDUAL / INVALID), next to the true member of its family (CLOSED).

* K3 S-1: ``X·f`` (a vector field with a function BEHIND it) is the
  composition X∘f — an operator, not f·X; the scalar pull-out passes a
  function only behind VALUES;
* K2 S-3: a composition ``X·Y`` is an operator, no direction of ι or L;
* K2 M-1: a 1-vector and a vector are one type in a sum;
* T2a S2 / K3 S-3: a section of a bundle other than TM does not act
  (``u(f)``, ``[u,f]_SN``, ``∇_u f``);
* K3 K-1: the Cartan-TM ``L_u`` along an E-section is no operator;
* K3 K-2 / K2 K-3: a vector field acts on functions only; the zero of one
  kind is no term of a sum of another;
* K3 S-4: the zero operator ``0·(X·Y)`` is no multivector (SN, ∧);
* K3 K-3: a slot of ONE named bundle takes a value shown to be of it.
"""

import pytest

from jacopy.algebra.derivation import Act
from jacopy.algebra.lie_bracket_vf import LieBracketVF
from jacopy.central.algebroid import algebroid, algebroid_engine
from jacopy.central.calculus.scalars import scalar_split
from jacopy.central.objects import forms, functions, vector_fields
from jacopy.central.objects.connection import CovariantOp
from jacopy.central.objects.interior import Interior
from jacopy.central.objects.kind import kind_of
from jacopy.central.objects.multivector import p_vectors
from jacopy.central.tangent.exterior import CARTAN_TM
from jacopy.central.tangent.schouten import sn_bracket
from jacopy.central.tangent.tangent_expansion import tangent_engine
from jacopy.core.expr import Integer, Neg, Product, Sum
from jacopy.core.registry import PropertyRegistry
from jacopy.core.wedge import Wedge
from jacopy.proof.result import prove


@pytest.fixture
def cast():
    reg = PropertyRegistry()
    f, g = functions("f g", registry=reg)
    X, Y, Z = vector_fields("X Y Z")
    (a,) = forms("a", degree=1)
    return reg, f, g, X, Y, Z, a


def _st(lhs, rhs, reg, eng=None):
    return prove(lhs, rhs, engine=eng if eng is not None else tangent_engine(registry=reg), registry=reg).status


# --------------------------------------------------------------------- #
# K3 S-1: the ordered product                                            #
# --------------------------------------------------------------------- #


def test_a_function_behind_a_vector_field_makes_a_composition(cast):
    reg, f, g, X, Y, Z, a = cast
    assert kind_of(Product(X, f), reg).kind == "operator"
    assert kind_of(Product(f, X), reg).kind == "vector"
    assert kind_of(Product(Integer(2), X), reg).kind == "vector"
    assert kind_of(Product(X, Integer(2)), reg).kind == "vector"  # an ℝ-constant commutes
    assert scalar_split(Product(X, f), reg, passes=(), anywhere=True) is None
    # behind a VALUE a function commutes: f·α = α·f, f·u = u·f
    assert scalar_split(Product(a, f), reg, passes=(), anywhere=True) == (f, a)


def test_the_x_f_witnesses_no_longer_close(cast):
    reg, f, g, X, Y, Z, a = cast
    V = Product(X, f)
    # [X·f, Y]_SN(g) − [X·f, Y]_Lie(g) = Y(X(f))·g was CLOSED (SN = Lie on 1-vectors is a theorem)
    wrong = Sum(Act(sn_bracket(V, Y), g), Neg(Act(LieBracketVF(V, Y), g)))
    assert _st(wrong, Product(Act(Y, Act(X, f)), g), reg) != "CLOSED"
    assert _st(sn_bracket(V, Y), Sum(Product(f, LieBracketVF(X, Y)), Neg(Product(Act(Y, f), X))), reg) != "CLOSED"
    assert _st(sn_bracket(V, Y), sn_bracket(Product(f, X), Y), reg) != "CLOSED"
    # the true member: f·X
    assert _st(sn_bracket(Product(f, X), Y), Sum(Product(f, LieBracketVF(X, Y)), Neg(Product(Act(Y, f), X))),
               reg) == "CLOSED"


def test_interior_of_x_f_is_not_f_times_interior(cast):
    reg, f, g, X, Y, Z, a = cast
    assert _st(Act(Interior(Product(X, f)), a), Product(f, Act(Interior(X), a)), reg) != "CLOSED"
    assert _st(Act(Interior(Product(f, X)), a), Product(f, Act(Interior(X), a)), reg) == "CLOSED"


# --------------------------------------------------------------------- #
# K2 S-3: a composition X·Y is no direction                              #
# --------------------------------------------------------------------- #


def test_a_composition_is_an_operator_not_a_direction(cast):
    reg, f, g, X, Y, Z, a = cast
    XY = Product(X, Y)
    assert kind_of(XY, reg).kind == "operator"
    assert kind_of(Act(XY, f), reg).kind == "function"  # (X∘Y)(f) is a function
    assert _st(Act(Interior(XY), f), Integer(0), reg) != "CLOSED"
    assert _st(Act(CARTAN_TM.lie(XY), f), Act(X, Act(Y, f)), reg) != "CLOSED"
    lhs = Act(CARTAN_TM.lie(XY), Product(f, a))
    rhs = Sum(Product(Act(XY, f), a), Product(f, Act(CARTAN_TM.lie(XY), a)))
    assert _st(lhs, rhs, reg) != "CLOSED"
    # the true members along a vector field
    assert _st(Act(Interior(X), f), Integer(0), reg) == "CLOSED"
    assert _st(Act(CARTAN_TM.lie(X), f), Act(X, f), reg) == "CLOSED"
    assert _st(Act(XY, f), Act(X, Act(Y, f)), reg) == "CLOSED"


# --------------------------------------------------------------------- #
# K2 M-1: a 1-vector is a vector                                         #
# --------------------------------------------------------------------- #


def test_a_one_vector_and_a_vector_are_one_type(cast):
    reg, f, g, X, Y, Z, a = cast
    (P1,) = p_vectors("P1", degree=1)
    assert kind_of(Sum(P1, X), reg).kind == "vector"
    assert _st(Sum(P1, X), Sum(X, P1), reg) == "CLOSED"
    SN = sn_bracket(X, Y)
    assert _st(Sum(SN, Z), Sum(Z, SN), reg) == "CLOSED"
    (P2,) = p_vectors("P2", degree=2)
    # a bivector is not a vector: X + P2 is an inhomogeneous multivector of Λ^•TM (K-SAG F25-T4, lead
    # decision (A)), of no single degree, never a vector
    k = kind_of(Sum(P2, X), reg)
    assert k.kind == "multivector" and k.concrete_degree is None


def test_the_sn_leibniz_expansion_of_f_x_g_y_closes(cast):
    reg, f, g, X, Y, Z, a = cast
    lhs = sn_bracket(Product(f, X), Product(g, Y))
    rhs = Sum(Product(f, g, sn_bracket(X, Y)), Product(f, Act(X, g), Y), Neg(Product(g, Act(Y, f), X)))
    assert _st(lhs, rhs, reg) == "CLOSED"


# --------------------------------------------------------------------- #
# T2a S2, K3 S-3, K3 K-1: sections of another bundle do not act          #
# --------------------------------------------------------------------- #


def test_a_section_of_another_bundle_does_not_act(cast):
    reg, f, g, X, Y, Z, a = cast
    G = algebroid("G")
    (u,) = G.sections("u")
    assert kind_of(Act(u, f), reg).kind == "mismatch"
    assert kind_of(sn_bracket(u, f), reg).kind == "mismatch"
    eng = tangent_engine(registry=reg)
    assert _st(sn_bracket(u, f), Act(u, f), reg, eng) != "CLOSED"
    nabla = CovariantOp("nabla", u)
    assert kind_of(Act(nabla, f), reg).kind == "mismatch"
    assert _st(Act(nabla, f), Act(u, f), reg, eng) != "CLOSED"
    # the anchor acts: ρ(u)(f) is a function
    assert kind_of(Act(G.anchor(u), f), reg).kind == "function"
    # the true members on TM
    assert _st(sn_bracket(X, f), Act(X, f), reg, eng) == "CLOSED"
    assert _st(Act(CovariantOp("nabla", X), f), Act(X, f), reg, eng) == "CLOSED"


def test_the_cartan_lie_derivative_along_an_e_section_is_no_operator(cast):
    reg, f, g, X, Y, Z, a = cast
    E = algebroid("E")
    (u,) = E.sections("u")
    assert kind_of(CARTAN_TM.lie(u), reg).kind == "mismatch"
    assert _st(Act(CARTAN_TM.lie(u), Integer(0)), Integer(0), reg) != "CLOSED"
    assert _st(Act(Interior(u), Integer(0)), Integer(0), reg) == "CLOSED"  # ι_u is the generic contraction


# --------------------------------------------------------------------- #
# K3 K-2, K2 K-3: a vector field acts on functions; zeros keep their kind #
# --------------------------------------------------------------------- #


def test_a_vector_field_acts_on_functions_only(cast):
    reg, f, g, X, Y, Z, a = cast
    E = algebroid("E")
    (u,) = E.sections("u")
    assert kind_of(Act(X, a), reg).kind == "mismatch"
    assert kind_of(Act(X, u), reg).kind == "mismatch"
    assert _st(Act(Product(Integer(0), X), a), Integer(0), reg) != "CLOSED"
    assert _st(Act(Product(Integer(0), X), u), Integer(0), reg) != "CLOSED"
    assert _st(Act(Product(Integer(0), Product(X, Y)), a), Integer(0), reg) != "CLOSED"
    assert _st(Act(Product(Integer(0), X), f), Integer(0), reg) == "CLOSED"
    assert _st(Act(Product(Integer(0), Product(X, Y)), f), Integer(0), reg) == "CLOSED"


def test_a_zero_of_another_kind_is_no_term(cast):
    reg, f, g, X, Y, Z, a = cast
    zero_op = Product(Integer(0), Product(X, Y))
    assert kind_of(Sum(zero_op, Z), reg).kind == "mismatch"
    assert _st(Sum(zero_op, Z), Z, reg) != "CLOSED"
    assert _st(Sum(zero_op, a), a, reg) != "CLOSED"
    assert _st(Sum(Product(Integer(0), X), Z), Z, reg) == "CLOSED"  # the zero vector


# --------------------------------------------------------------------- #
# K3 S-4: the zero operator in a multivector slot                        #
# --------------------------------------------------------------------- #


def test_the_zero_operator_is_no_multivector(cast):
    reg, f, g, X, Y, Z, a = cast
    zero_op = Product(Integer(0), Product(X, Y))
    for lhs in (sn_bracket(zero_op, Z), sn_bracket(Z, zero_op), sn_bracket(zero_op, Wedge(Y, Z)),
                Wedge(zero_op, a), sn_bracket(Product(f, zero_op), Z)):
        assert kind_of(lhs, reg).kind == "mismatch", lhs
        assert _st(lhs, Integer(0), reg) != "CLOSED", lhs
    # the zero vector field in a multivector slot is the zero
    assert _st(sn_bracket(Product(Integer(0), X), Z), Integer(0), reg) == "CLOSED"


# --------------------------------------------------------------------- #
# K3 K-3: a slot of one named bundle                                     #
# --------------------------------------------------------------------- #


def test_a_musical_image_carries_its_bundle(cast):
    from jacopy.central.objects.bundle import TM
    from jacopy.central.objects.musical import Sharp

    reg, f, g, X, Y, Z, a = cast
    (P,) = p_vectors("P", degree=2)
    k = kind_of(Act(Sharp(P), a), reg)
    assert k.kind == "vector" and k.bundle == TM


def test_a_value_in_operator_position_acts_on_nothing(cast):
    reg, f, g, X, Y, Z, a = cast
    (P,) = p_vectors("P", degree=2)
    assert kind_of(Act(a, g), reg).kind == "mismatch"  # a 1-form does not act on a function
    assert kind_of(Act(P, g), reg).kind == "mismatch"  # nor a bivector (L_P g = P(g) is no identity)
    assert kind_of(Act(g, f), reg).kind == "function"  # a function acts by multiplication
    assert kind_of(Act(X, g), reg).kind == "function"
    (P1,) = p_vectors("P1", degree=1)
    assert kind_of(Act(P1, g), reg).kind != "mismatch"  # a 1-vector is a vector


def test_a_one_vector_acts_on_functions_as_a_vector_field(cast):
    # the 1-vector of the multivector algebra is typed as the vector field it is
    reg, f, g, X, Y, Z, a = cast
    (P1,) = p_vectors("P1", degree=1)
    assert kind_of(Act(P1, f), reg).kind == "function"
    assert kind_of(Act(P1, a), reg).kind == "mismatch"
