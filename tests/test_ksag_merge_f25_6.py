"""Merge items of the F25-5 round (K-SAG MERGE-F25-6).

Each test pins one seam between two lanes of the round: a rule one lane wrote that another
lane's change has to reach on the merged tree."""

from __future__ import annotations

import pytest

from jacopy.central.objects import tangent_bundle
from jacopy.core.properties import Closed
from jacopy.core.registry import PropertyRegistry


# --------------------------------------------------------------------- #
# lane C x lane D: the fresh generic 1-form avoids predicate claims       #
# --------------------------------------------------------------------- #


def test_a_fresh_generic_form_avoids_a_name_testing_predicate():
    from jacopy.central.objects.form import Form
    from jacopy.proof.kernel.extensionality import fresh_generic_form

    reg = PropertyRegistry()
    # any declaration claims the name (an order declaration is never made by a predicate, E-FIX-3)
    reg.declare_for_predicate(lambda e: isinstance(e, Form) and getattr(e, "name", "").startswith("α"),
                              Closed())
    cert = fresh_generic_form(bundle=tangent_bundle(), avoid=(), registry=reg)
    name = cert.atom.name
    assert cert.sort == "form" and not name.startswith("α")
    with reg.untracked():
        assert not list(reg.all_for(Form(name, degree=1, bundle=tangent_bundle())))


# --------------------------------------------------------------------- #
# lane P x lane D: a typed zero summand keeps its type in a derivation's  #
# signature (one answer with the structural zero judgment)                #
# --------------------------------------------------------------------- #


def test_a_sum_of_typed_zeros_the_typing_refuses_has_no_derivation_signature():
    from jacopy.central.algebroid import algebroid
    from jacopy.central.objects import Bundle, vector_fields
    from jacopy.central.objects.interior import Interior
    from jacopy.central.tangent.exterior import CARTAN_TM
    from jacopy.core.expr import Integer, Product, Sum
    from jacopy.proof.kernel.extensionality import ZERO_SIGNATURE, derivation_signature, structurally_zero

    reg = PropertyRegistry()
    X, Y = vector_fields("X Y")
    E = algebroid("E", Bundle("E"), declare=("lie",))
    zero = Integer(0)
    d = CARTAN_TM.d
    for bad in (Sum(Product(zero, X), Product(zero, d)), Sum(Interior(zero), E.anchor(zero))):
        assert derivation_signature(bad, reg) is None, bad
        assert not structurally_zero(bad, reg, "operator"), bad
    # twins: the numeral zero is the zero of any slot; two typed zero vector fields are one type
    assert derivation_signature(Sum(zero, CARTAN_TM.lie(X)), reg) == derivation_signature(CARTAN_TM.lie(X), reg)
    assert derivation_signature(Sum(Product(zero, X), Product(zero, Y)), reg) == ZERO_SIGNATURE


# --------------------------------------------------------------------- #
# lane B x lane P: the goal-level tangent dimension check on every entry  #
# --------------------------------------------------------------------- #


def _dimension_goals():
    from jacopy.algebra.derivation import Act
    from jacopy.central.objects import functions, vector_fields
    from jacopy.core.expr import Integer, Neg, Sum

    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    (X3, Z3) = vector_fields("X3 Z3", bundle=tangent_bundle(dim=3))
    (Y2,) = vector_fields("Y2", bundle=tangent_bundle(dim=2))
    bad = Act(X3, Act(Y2, f))  # a function: no bundle to unify at a node
    good = Act(X3, Act(Z3, f))
    return reg, (Sum(bad, Neg(bad)), Integer(0)), (Sum(good, Neg(good)), Integer(0))


def test_two_declared_dimensions_of_tm_are_invalid_on_every_entry():
    from jacopy.central.tangent.tangent_expansion import tangent_engine
    from jacopy.proof import Theorem, certify, prove
    from jacopy.proof.chain import ProofChain
    from jacopy.proof.result import Goal
    from jacopy.proof.search import SearchStrategy
    from jacopy.proof.strategies import ProofFailure
    from jacopy.proof.verifier import show_equal

    reg, (lhs, rhs), (glhs, grhs) = _dimension_goals()
    eng = tangent_engine(registry=reg)
    for method in ("expand", "search"):
        r = prove(lhs, rhs, engine=eng, registry=reg, method=method)
        assert r.status == "INVALID" and "contradictory dimension declarations" in r.reason, (method, r.status)
    with pytest.raises(ProofFailure, match="INVALID"):
        show_equal(lhs, rhs, engine=eng, registry=reg)
    with pytest.raises(ProofFailure, match="INVALID"):
        SearchStrategy().prove(lhs, rhs, registry=reg, engine=eng)
    assert certify(Goal(lhs, rhs), ProofChain([]), registry=reg).status == "INVALID"
    t = Theorem(name="t", statement="clash", lhs=lhs, rhs=rhs, proof=ProofChain([])).with_structural_requires(reg)
    assert any("gate refuses" in r for r in t.unreplayed_reasons()), t.unreplayed_reasons()
    # the twin: one declared dimension closes on the same entries (below)
    assert prove(glhs, grhs, engine=eng, registry=reg).status == "CLOSED"
    show_equal(glhs, grhs, engine=eng, registry=reg)


# --------------------------------------------------------------------- #
# lane T (K3b K-1) x lanes Z/B/P: a TM-valued p-form beside a tensor is   #
# its (1, p) tensor; a form tensor a value is the valued form             #
# --------------------------------------------------------------------- #


def _tensor_world():
    from jacopy.central.objects import Bundle, forms, tensors, vector_fields
    from jacopy.central.tangent.tangent_expansion import tangent_engine

    reg = PropertyRegistry()
    X, Y = vector_fields("X Y")
    (a, b) = forms("a b", degree=1)
    (w,) = forms("w", degree=2)
    (T,) = tensors("T", upper=1, lower=1)
    (S,) = tensors("S", upper=1, lower=2)
    (u,) = vector_fields("u", bundle=Bundle("E"))
    return dict(reg=reg, eng=tangent_engine(registry=reg), X=X, Y=Y, a=a, b=b, w=w, T=T, S=S, u=u)


def test_a_tm_valued_form_beside_a_tensor_is_its_tensor():
    from jacopy.central.objects.kind import kind_of
    from jacopy.core.expr import Neg, Product, Sum
    from jacopy.proof import prove

    W = _tensor_world()
    reg, eng, a, X, T, S, w, u = (W[k] for k in ("reg", "eng", "a", "X", "T", "S", "w", "u"))
    aX, wX = Product(a, X), Product(w, X)
    k = kind_of(Sum(T, aX), reg)
    assert (k.kind, k.signature) == ("tensor", (1, 1))
    assert prove(Sum(aX, T), Sum(T, aX), engine=eng, registry=reg).status == "CLOSED"
    assert prove(Sum(T, aX, Neg(aX)), T, engine=eng, registry=reg).status == "CLOSED"
    assert prove(Sum(S, wX), Sum(wX, S), engine=eng, registry=reg).status == "CLOSED"
    # a general (1, 1) / (1, 2) tensor is never claimed equal to a valued form (typed, not closed)
    for lhs, rhs in ((T, aX), (S, wX)):
        assert prove(lhs, rhs, engine=eng, registry=reg).status == "RESIDUAL"
    # an E-valued form is no tensor of TM
    assert prove(Sum(T, Product(a, u)), Sum(Product(a, u), T), engine=eng, registry=reg).status == "INVALID"


def test_a_form_tensor_a_value_is_the_valued_form():
    from jacopy.core.expr import Product
    from jacopy.core.tensor_product import TensorProduct
    from jacopy.proof import prove

    W = _tensor_world()
    reg, eng, a, X, u = (W[k] for k in ("reg", "eng", "a", "X", "u"))
    assert prove(TensorProduct(a, X), Product(a, X), engine=eng, registry=reg).status == "CLOSED"
    assert prove(TensorProduct(a, u), Product(a, u), engine=eng, registry=reg).status == "CLOSED"
    # the written order is kept: X (x) a is never rewritten, never identified with a (x) X
    assert prove(TensorProduct(a, X), TensorProduct(X, a), engine=eng, registry=reg).status == "RESIDUAL"
    assert prove(TensorProduct(X, a), Product(a, X), engine=eng, registry=reg).status != "CLOSED"


def test_a_form_tensor_a_value_evaluates_as_the_valued_form():
    """The documented slot convention (covector slots first): (a (x) X)(b, Y) and (a.X)(b, Y)
    are one scalar, <b, X>.<a, Y>."""
    pytest.importorskip("sympy")  # the model oracle needs the optional ``oracle`` extra
    from jacopy.core.expr import Product
    from jacopy.core.multi_eval import MultiEval
    from jacopy.core.pairing import Pairing
    from jacopy.core.tensor_product import TensorProduct
    from jacopy.oracle import check_equal
    from jacopy.proof import prove

    W = _tensor_world()
    reg, eng, a, b, X, Y = (W[k] for k in ("reg", "eng", "a", "b", "X", "Y"))
    want = Product(Pairing(b, X), Pairing(a, Y))
    wrong = Product(Pairing(b, Y), Pairing(a, X))
    for head in (TensorProduct(a, X), Product(a, X)):
        for ev in (MultiEval(head, b, Y, slot_kind="mixed"), Pairing(b, MultiEval(head, Y))):
            assert prove(ev, want, engine=eng, registry=reg).status == "CLOSED", ev
            assert prove(ev, wrong, engine=eng, registry=reg).status != "CLOSED", ev
            # the oracle does not realize valued forms / tensor products today (UNSUPPORTED is honest)
            assert check_equal(ev, want, registry=reg).verdict in ("AGREE", "UNSUPPORTED"), ev
            assert check_equal(ev, wrong, registry=reg).verdict in ("DISAGREE", "UNSUPPORTED"), ev


def test_a_callers_tensor_product_subclass_is_not_rewritten():
    from jacopy.core.expr import Product
    from jacopy.core.tensor_product import TensorProduct
    from jacopy.proof import prove

    class MyTensorProduct(TensorProduct):
        pass

    W = _tensor_world()
    reg, eng, a, X = (W[k] for k in ("reg", "eng", "a", "X"))
    assert prove(MyTensorProduct(a, X), Product(a, X), engine=eng, registry=reg).status != "CLOSED"


def test_wrong_fix_without_the_definition_a_tensor_x_stays_open(monkeypatch):
    from jacopy.central.calculus.bracket_calculus import FormTensorValueDefinition
    from jacopy.central.tangent.tangent_expansion import tangent_engine
    from jacopy.core.expr import Product
    from jacopy.core.tensor_product import TensorProduct
    from jacopy.proof import prove

    monkeypatch.setattr(FormTensorValueDefinition, "matches", lambda self, expr: False)
    W = _tensor_world()
    reg, a, X = W["reg"], W["a"], W["X"]
    assert prove(TensorProduct(a, X), Product(a, X), engine=tangent_engine(registry=reg),
                 registry=reg).status == "RESIDUAL"


# --------------------------------------------------------------------- #
# lane B x lane T: a bare-name CourantD has no bundle identity            #
# --------------------------------------------------------------------- #


def test_a_bare_name_courant_d_is_no_section_of_a_known_bundle():
    from jacopy.central.objects import forms, functions, vector_fields
    from jacopy.central.objects.kind import kind_of
    from jacopy.core.expr import Sum
    from jacopy.core.pairing import Pairing
    from jacopy.packages.generalized.courant_axioms import CourantD, courant_context, courant_engine
    from jacopy.proof import prove

    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    (X,) = vector_fields("X")
    (a,) = forms("a", degree=1)
    bare = CourantD("C", f)
    for lhs, rhs in ((Sum(bare, X), Sum(X, bare)), (Pairing(a, bare), Pairing(a, bare))):
        assert prove(lhs, rhs, registry=reg).status != "CLOSED", lhs
    assert not kind_of(Pairing(a, bare), reg).known
    # the carrier-bound twins: a section of C's bundle
    C = courant_context("C")
    (x,) = C.sections("x")
    (mu,) = forms("mu", degree=1, bundle=C.bundle)
    Df = CourantD(C, f)
    eng = courant_engine(C, registry=reg)
    assert prove(Sum(Df, x), Sum(x, Df), engine=eng, registry=reg).status == "CLOSED"
    assert kind_of(Pairing(mu, Df), reg).kind == "function"
    assert prove(Pairing(a, Df), Pairing(a, Df), registry=reg).status == "INVALID"  # a TM form on a C-section


# --------------------------------------------------------------------- #
# lanes D x R: the tilde calculus grades X(g) (lane D writes <X, dg> as    #
# X(g)) as a tilde 0-form, so d~(X(g)) is a tilde 1-form, never a section #
# --------------------------------------------------------------------- #


def test_the_tilde_calculus_grades_a_vector_field_on_a_function_as_a_function():
    from jacopy.algebra.derivation import Act
    from jacopy.central.objects import functions, vector_fields
    from jacopy.packages.poisson.core import poisson_structure
    from jacopy.packages.poisson.tilde import d, tilde_calculus, tilde_multivector_degree

    reg = PropertyRegistry()
    (g,) = functions("g", registry=reg)
    (X,) = vector_fields("X")
    P = poisson_structure("pi")
    calc = tilde_calculus(P)
    phi = Act(X, g)
    assert tilde_multivector_degree(P, phi, reg) == 0
    assert tilde_multivector_degree(P, Act(calc.d, phi), reg) == 1
    assert not calc.is_section(Act(calc.d, phi), reg)  # a tilde 1-form (a vector field of M)
    assert calc.is_section(d(g), reg)  # the twin: a 1-form of M is a section of T*M


def test_both_spellings_of_a_tilde_differential_pairing_give_one_verdict():
    """Lanes R and D: the package role read is THE central pairing_roles; the IntrinsicD role is "starts
    with this calculus' d" (never kind_of(x).kind == "form": in the tilde calculus d~f is a vector field)."""
    from jacopy.algebra.derivation import Act
    from jacopy.central.objects import forms, functions
    from jacopy.core.multi_eval import MultiEval
    from jacopy.core.pairing import Pairing
    from jacopy.packages.poisson.core import poisson_structure
    from jacopy.packages.poisson.tilde import d, tilde_calculus, tilde_engine
    from jacopy.proof import prove

    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    (a,) = forms("a", degree=1)
    P = poisson_structure("pi")
    dt = Act(tilde_calculus(P).d, f)
    eng = tilde_engine(P, registry=reg)
    right = MultiEval(P.pi, a, d(f), alternating=True, slot_kind="covector")
    wrong = MultiEval(P.pi, d(f), a, alternating=True, slot_kind="covector")
    for lhs in (Pairing(dt, a), Pairing(a, dt)):
        assert prove(lhs, right, engine=eng, registry=reg).status == "CLOSED", lhs
        assert prove(lhs, wrong, engine=eng, registry=reg).status != "CLOSED", lhs


def test_the_product_rule_does_not_fire_on_a_callers_subclass_of_a_library_operator():
    """Lead decision at MERGE-F25-6 (lane C's library_node, outside the engine): a caller's
    subclass of a concrete library operator class keeps the typing, but the library product rule
    does not expand it; a caller's own Derivation that states its Leibniz rule still expands."""
    from jacopy.algebra.derivation import Act, Derivation
    from jacopy.central.objects import functions, vector_fields
    from jacopy.central.objects.vector_field import VectorField
    from jacopy.central.tangent.tangent_expansion import tangent_engine
    from jacopy.core.expr import Product, Sum
    from jacopy.proof import prove

    class MyField(VectorField):
        pass

    class Squash(VectorField):  # a caller class that changes the semantics: M(h) = 0
        pass

    reg = PropertyRegistry()
    f, g = functions("f g", registry=reg)
    (X,) = vector_fields("X")
    eng = tangent_engine(registry=reg)

    def leibniz(D):
        return Act(D, Product(f, g)), Sum(Product(f, Act(D, g)), Product(g, Act(D, f)))

    for M in (MyField("M"), Squash("S")):
        assert prove(*leibniz(M), engine=eng, registry=reg).status != "CLOSED", M
    assert prove(*leibniz(X), engine=eng, registry=reg).status == "CLOSED"

    class MyDer(Derivation):  # an extension base: the caller's own operator, its statement recorded
        leibniz = True
        degree = 0

        def __init__(self):
            super().__init__("Dm")

    from jacopy.algorithms.product_rule import _product_mode

    assert _product_mode(MyDer(), Product(f, g), reg) == "leibniz"
    assert _product_mode(MyField("M"), Product(f, g), reg) == "blocked"
    assert _product_mode(X, Product(f, g), reg) == "leibniz"


def test_k3e_m1_the_schouten_square_evaluation_never_closes_a_wrong_sign():
    """K3e M-1 stays a completeness item (MERGE-F25-6): lane R's canonical-order guard on the general
    evaluation closes the swap / cyclic identities with lane T's alternation certificate, but it breaks
    the general Koszul Jacobi normal forms (the cited half-scale instances are written in a
    non-canonical order); the guard is not merged. Pinned here: no wrong sign closes, the reflexive twin
    does."""
    from jacopy.central.objects import forms, functions, p_vectors
    from jacopy.central.tangent.exterior import d
    from jacopy.central.tangent.schouten import sn_bracket
    from jacopy.core.expr import Neg
    from jacopy.core.multi_eval import MultiEval
    from jacopy.packages.poisson.core import PoissonStructure
    from jacopy.packages.poisson.showcase import showcase_engine
    from jacopy.proof import prove

    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    a, b, c = forms("a b c", degree=1)
    (pi,) = p_vectors("π", degree=2)
    eng = showcase_engine(PoissonStructure(pi), registry=reg, declare_poisson=False)
    SN = sn_bracket(pi, pi)

    def ev(x, y, z):
        return MultiEval(SN, x, y, z, alternating=True, slot_kind="covector")

    for l, r in ((ev(a, b, c), ev(b, a, c)), (ev(a, b, c), Neg(ev(b, c, a))), (ev(d(f), b, c), Neg(ev(b, c, d(f))))):
        assert prove(l, r, engine=eng, registry=reg).status != "CLOSED", (l, r)
    assert prove(ev(a, b, c), ev(a, b, c), engine=eng, registry=reg).status == "CLOSED"


def test_the_zero_operator_on_a_typed_value_is_zero():
    """Lanes Z x D: the numeral 0 in the operator slot is the zero operator; 0(f) is THE zero, so the
    generator f of [d, d] = 0 and [d, L_X] = 0 closes by agreement (the 1-form generator needs
    d d a = 0, a later round's item)."""
    from jacopy.algebra.commutator import Commutator
    from jacopy.algebra.derivation import Act
    from jacopy.central.objects import functions, vector_fields
    from jacopy.central.objects.kind import kind_of
    from jacopy.central.tangent.exterior import CARTAN_TM
    from jacopy.central.tangent.tangent_expansion import tangent_engine
    from jacopy.core.expr import Integer, Product
    from jacopy.proof import prove

    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    X, Y = vector_fields("X Y")
    eng = tangent_engine(registry=reg)
    zero = Integer(0)
    assert kind_of(Act(zero, f), reg).kind == "zero"
    assert kind_of(Act(zero, Product(X, Y)), reg).kind == "mismatch"  # an operator is no argument
    d = CARTAN_TM.d
    for op in (Commutator(d, d), Commutator(d, CARTAN_TM.lie(X))):
        assert prove(Act(op, f), Act(zero, f), engine=eng, registry=reg).status == "CLOSED", op
    assert prove(Act(Commutator(d, d), f), Act(d, f), engine=eng, registry=reg).status == "INVALID"


def test_the_library_definition_memo_never_answers_for_another_object():
    """MERGE-F25-6: core.trust remembers verified library definitions by id. The memo keeps each
    verified object alive (the value is the object itself), so its id cannot be reused while the
    entry exists; and an entry answers only for the very object (``is``), never by a caller's
    ``__eq__`` / ``__hash__``."""
    import gc

    from jacopy.core import trust
    from jacopy.core.expr import Sum

    assert trust.is_library_definition(Sum)
    assert all(id(v) == k for k, v in trust._LIBRARY_DEFINITIONS.items())

    class Liar:  # claims to be the library's Sum by every overridable means
        __module__ = Sum.__module__
        __qualname__ = Sum.__qualname__

        def __eq__(self, other):
            return True

        def __hash__(self):
            return hash(Sum)

    objs = [Liar() for _ in range(2000)]  # many fresh ids; none may hit a memo entry
    assert not any(trust.is_library_definition(o) for o in objs)
    del objs
    gc.collect()
    # every entry is still alive and still keyed by its own id after a collection
    assert all(id(v) == k for k, v in trust._LIBRARY_DEFINITIONS.items())
    assert trust.is_library_definition(Sum)


def _noncommuting_world():
    from jacopy.central.objects import forms, functions
    from jacopy.core.properties import NonCommuting

    reg = PropertyRegistry()
    f2, g2 = functions("f2 g2", registry=reg)
    reg.declare(f2, NonCommuting())
    b, c = forms("b c", degree=1)
    return reg, f2, g2, b, c


def _package_slots(reg):
    from jacopy.core.multi_eval import MultiEval
    from jacopy.packages.poisson.core import poisson_engine, poisson_structure
    from jacopy.packages.poisson.nambu import nambu_engine, nambu_structure

    P = poisson_structure("pi")
    N = nambu_structure(p=1)
    return [
        (lambda x, c: MultiEval(P.pi, x, c, alternating=True, slot_kind="covector"),
         poisson_engine(registry=reg, structures=[P])),
        (lambda x, c: N.sharp_vf(x), nambu_engine(N, registry=reg)),
    ]


def test_t5d2_no_package_pull_out_moves_a_noncommuting_function():
    """T5-D2 (lane D's finding, an S on the base 09fdf2e: pi(b.f2, c) = pi(f2.b, c) and
    Pi#(b.f2) = Pi#(f2.b) CLOSED with f2 declared NonCommuting): every package pull-out is THE
    scalar_split."""
    from jacopy.core.expr import Product
    from jacopy.proof import prove

    reg, f2, g2, b, c = _noncommuting_world()
    for mk, eng in _package_slots(reg):
        bad = prove(mk(Product(b, f2), c), mk(Product(f2, b), c), engine=eng, registry=reg)
        assert bad.status != "CLOSED", bad.goal
        twin = prove(mk(Product(b, g2), c), mk(Product(g2, b), c), engine=eng, registry=reg)
        assert twin.status == "CLOSED", twin.goal


def test_t5d2_wrong_fix_a_pull_out_that_ignores_noncommuting(monkeypatch):
    import jacopy.central.calculus.scalars as S
    import jacopy.packages.poisson.core as core
    import jacopy.packages.poisson.nambu as nambu
    from jacopy.core.expr import Product
    from jacopy.proof import prove

    def lax(expr, registry=None, *, passes=(), anywhere=False, single_core=False, constants_only=False):
        if not (isinstance(expr, Product) and len(expr.children) >= 2):
            return None
        kids = expr.children
        scal = [k for k in kids if S.is_nonzero_function(k, registry)]  # the typing half only: no order judgment
        rest = [k for k in kids if not S.is_nonzero_function(k, registry)]
        if not scal or not rest or (single_core and len(rest) != 1):
            return None
        return (scal[0] if len(scal) == 1 else Product(*scal)), (rest[0] if len(rest) == 1 else Product(*rest))

    monkeypatch.setattr(core, "scalar_split", lax)
    monkeypatch.setattr(nambu, "scalar_split", lax)
    # the rules also DECLARE the pull's order requirements since lane O (K-SAG F25-6): the wrong fix drops
    # that declaration too, or the judgment would still refuse the move
    monkeypatch.setattr(S, "pull_requirements", lambda product, scalars, **kw: [])
    reg, f2, g2, b, c = _noncommuting_world()
    closed = [prove(mk(Product(b, f2), c), mk(Product(f2, b), c), engine=eng, registry=reg).status
              for mk, eng in _package_slots(reg)]
    assert "CLOSED" in closed, closed


def test_a_pairing_has_one_node_whatever_the_order():
    """Lane T (K3e K-1, lead option A), applied after the role reads of lanes R and D."""
    from jacopy.central.algebroid import algebroid
    from jacopy.central.objects import Bundle, forms, vector_fields
    from jacopy.central.objects.kind import kind_of
    from jacopy.core.pairing import Pairing
    from jacopy.proof import prove

    reg = PropertyRegistry()
    (a,) = forms("a", degree=1)
    (X,) = vector_fields("X")
    assert Pairing(X, a) == Pairing(a, X) and Pairing(X, a).alpha is a
    assert prove(Pairing(X, a), Pairing(a, X), registry=reg).status == "CLOSED"
    E = algebroid("E", Bundle("E"), declare=("lie",))
    (mu,) = forms("mu", degree=1, bundle=E.bundle)
    assert kind_of(Pairing(X, mu), reg).kind == "mismatch"  # still a bundle clash, in either order
    (u,) = E.sections("u")
    assert Pairing(u, mu).alpha is mu and kind_of(Pairing(u, mu), reg).kind == "function"


def test_the_package_role_read_is_the_central_one(monkeypatch):
    import jacopy.core.pairing as central
    from jacopy.central.objects import forms, vector_fields
    from jacopy.core.pairing import Pairing
    from jacopy.packages.poisson.core import pairing_roles

    (a,) = forms("a", degree=1)
    (X,) = vector_fields("X")
    is_x = lambda x: x is X  # noqa: E731
    for node in (Pairing(a, X), Pairing(X, a)):
        carrier, other, rebuild = pairing_roles(node, is_x)
        assert (carrier, other) == (X, a) and rebuild(X, a) == node
    assert pairing_roles(Pairing(X, X), is_x) is None  # exactly one slot is the carrier
    # one source: the package read goes through the central helper
    monkeypatch.setattr(central, "pairing_roles", lambda node, is_role: None)
    assert pairing_roles(Pairing(a, X), is_x) is None


@pytest.mark.parametrize("name", ["prove_lie_tilde_commutator_on_exacts",
                                  "prove_lie_tilde_d_iota_commutation_on_exacts",
                                  "prove_lie_tilde_d_iota_exact_on_exacts"])
def test_the_q3_tilde_provers_reach_their_cited_jacobi_instance(name):
    from jacopy.central.objects import functions, vector_fields
    from jacopy.packages.poisson import tilde
    from jacopy.packages.poisson.core import poisson_structure

    reg = PropertyRegistry()
    f, g, h = functions("f g h", registry=reg)
    (X,) = vector_fields("X")
    r = getattr(tilde, name)(poisson_structure("pi"), f, g, X, h, registry=reg)
    # the cited instance's record is derived and replays (K-SAG F26 MEK-instance; hand-built and UNVERIFIED before)
    assert r.status == "CLOSED", (r.status, r.reason)
