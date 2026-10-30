"""K-SAG F25-5 lane T: typing regressions of the gate round F25G4.

Each ill-typed goal of a finding is refused (INVALID); the well-typed twin of
the same family closes.

* G4-9 (K3b S-1): a partial evaluation of an E-valued form keeps its values
  (an E-valued form), its arity is the form degree.
* G4-10 (K3b S-2): the TM Lie derivative and a TM connection differentiate a
  valued form only when they differentiate its fibre (``L_X(a·u)``,
  ``∇_X(a·u)`` with ``u`` an E-section are no values, as ``L_X u`` is not).
* G4-14 (K3b S-7): a caller's subclass of a typed library operator that
  states nothing is typed as its library class (atom, action and typing
  contract: one judgment), never by the "own degree" fallback.
* G4-15 (K3c S-1): a mixed (q, r) tensor takes its covector slots first, then
  its vector slots (one slot order for MultiEval and PartialEval); a slot
  symmetry that trades a covector slot for a vector slot contradicts the
  head's type and is never read.
* T2a M-3 / K3c M-1: ``Antisymmetric`` is read on a typed (0, 2) tensor as
  ``Symmetric`` is. K3c M-2: a nested evaluation ``t(X)(Y, Z)`` of a form
  alternates in its remaining slots. ``GradedAntisymmetric`` on such a tensor
  reads by the parity of its arguments' degrees.
* K2 K-5: a library metric (and its inverse) is a symmetric bilinear form by
  definition -- an intrinsic slot symmetry.
* G4-16 (K3e S-1): ``D f`` of a Courant algebroid is a section of the
  algebroid's bundle; a value whose node carries no bundle is not shown to fit
  a tangent or section slot (one answer with the named-bundle slot).
"""

from __future__ import annotations

import pytest

from jacopy import prove
from jacopy.algebra.derivation import Act
from jacopy.central.algebroid import algebroid, algebroid_engine
from jacopy.central.objects import Bundle, forms, functions, p_vectors, tensors, vector_fields
from jacopy.central.objects.connection import connection
from jacopy.central.objects.interior import Interior
from jacopy.central.objects.kind import has_typing_contract, kind_of
from jacopy.central.objects.metric import metric
from jacopy.central.objects.musical import Flat, Sharp
from jacopy.central.objects.partial_eval import PartialEval
from jacopy.central.tangent.exterior import CARTAN_TM
from jacopy.central.tangent.tangent_expansion import tangent_engine
from jacopy.core.expr import Integer, Neg, Product, Sum
from jacopy.core.multi_eval import MultiEval
from jacopy.core.pairing import Pairing
from jacopy.core.properties import Antisymmetric, GradedAntisymmetric, SlotSymmetries, Symmetric
from jacopy.core.registry import PropertyRegistry
from jacopy.core.wedge import Wedge
from jacopy.errors import MultiEvalSlotError

CLOSED = "CLOSED"
INVALID = "INVALID"


@pytest.fixture
def ctx():
    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    X, Y = vector_fields("X Y")
    a, c = forms("a c", degree=1)
    (w,) = forms("w", degree=2)
    (P,) = p_vectors("P", degree=2)
    E = algebroid("E", Bundle("E"), declare=("lie",))
    (u,) = E.sections("u")
    return {
        "reg": reg, "f": f, "X": X, "Y": Y, "a": a, "c": c, "w": w, "P": P, "u": u, "g": metric("g"),
        "eng": tangent_engine(registry=reg), "engE": algebroid_engine(E, registry=reg),
    }


def _status(lhs, rhs, engine, reg):
    return prove(lhs, rhs, engine=engine, registry=reg).status


# --- G4-9: PartialEval of an E-valued form ---------------------------------


def test_partial_eval_of_a_valued_form_keeps_its_values(ctx):
    pe = PartialEval(Product(ctx["w"], ctx["u"]), 2, {0: ctx["X"]})
    k = kind_of(pe, ctx["reg"])
    assert (k.kind, k.concrete_degree) == ("valued_form", 1)
    assert k.values is not None and k.values.kind == "vector"
    # ⟨(w·u)(X, ·), Y⟩ is a section of E, as w(X, Y)·u is
    assert kind_of(Pairing(pe, ctx["Y"]), ctx["reg"]).kind == "vector"


def test_partial_eval_of_a_valued_form_is_no_one_form_beside_a_one_form(ctx):
    pe = PartialEval(Product(ctx["w"], ctx["u"]), 2, {0: ctx["X"]})
    c = ctx["c"]
    assert _status(Sum(pe, c), Sum(c, pe), ctx["engE"], ctx["reg"]) == INVALID


@pytest.mark.parametrize("head, arity", [("au", 2), ("wu", 5)])
def test_partial_eval_of_a_valued_form_takes_the_form_degree_as_arity(ctx, head, arity):
    h = Product(ctx["a"], ctx["u"]) if head == "au" else Product(ctx["w"], ctx["u"])
    pe = PartialEval(h, arity, {0: ctx["X"]})
    assert kind_of(pe, ctx["reg"]).kind == "mismatch"
    assert _status(Sum(pe, ctx["c"]), Sum(ctx["c"], pe), ctx["engE"], ctx["reg"]) == INVALID


def test_partial_eval_of_a_valued_form_closes_in_its_own_algebra(ctx):
    pe = PartialEval(Product(ctx["w"], ctx["u"]), 2, {0: ctx["X"]})
    assert _status(Sum(pe, pe), Product(Integer(2), pe), ctx["engE"], ctx["reg"]) == CLOSED
    tm = PartialEval(Product(ctx["w"], ctx["Y"]), 2, {0: ctx["X"]})
    assert _status(Sum(tm, tm), Product(Integer(2), tm), ctx["eng"], ctx["reg"]) == CLOSED


# --- G4-10: L_X / ∇_X of a valued form ask the fibre -----------------------


def test_tm_derivatives_of_an_e_valued_form_are_no_values(ctx):
    au = Product(ctx["a"], ctx["u"])
    lie = Act(CARTAN_TM.lie(ctx["X"]), au)
    nab = connection("∇")(ctx["X"], au)
    for e in (lie, nab):
        assert kind_of(e, ctx["reg"]).kind == "mismatch"
        assert _status(e, e, ctx["engE"], ctx["reg"]) == INVALID


def test_tm_derivatives_of_a_tm_valued_form_close(ctx):
    a, X, Y = ctx["a"], ctx["X"], ctx["Y"]
    L = CARTAN_TM.lie
    lhs = Act(L(X), Product(a, Y))
    rhs = Sum(Product(Act(L(X), a), Y), Product(a, Act(L(X), Y)))
    assert _status(lhs, rhs, ctx["eng"], ctx["reg"]) == CLOSED
    nab = connection("∇")(X, Product(a, Y))
    assert _status(Sum(nab, Neg(nab)), Integer(0), ctx["eng"], ctx["reg"]) == CLOSED


# --- G4-14: a caller's subclass of Flat / Sharp ----------------------------


class _MyFlat(Flat):
    pass


class _MySharp(Sharp):
    pass


class _MyInterior(Interior):
    pass


def test_a_callers_musical_subclass_is_an_operator_not_a_form(ctx):
    mf, ms = _MyFlat(ctx["g"]), _MySharp(ctx["P"])
    assert kind_of(mf, ctx["reg"]).kind == "operator"
    assert kind_of(ms, ctx["reg"]).kind == "operator"
    eng, reg, a, X = ctx["eng"], ctx["reg"], ctx["a"], ctx["X"]
    assert _status(Wedge(mf, mf), Integer(0), eng, reg) == INVALID
    assert _status(Sum(mf, a), Sum(a, mf), eng, reg) == INVALID
    assert _status(Sum(ms, X), Sum(X, ms), eng, reg) == INVALID


def test_a_callers_operator_subclass_has_one_judgment_with_its_library_class(ctx):
    reg, u, a, X = ctx["reg"], ctx["u"], ctx["a"], ctx["X"]
    mf = _MyFlat(ctx["g"])
    assert kind_of(Act(mf, X), reg) == kind_of(Act(Flat(ctx["g"]), X), reg)
    assert has_typing_contract(Act(mf, X), reg) == has_typing_contract(Act(Flat(ctx["g"]), X), reg)
    assert kind_of(_MyInterior(u), reg) == kind_of(Interior(u), reg)
    assert has_typing_contract(_MyInterior(X), reg) == has_typing_contract(Interior(X), reg)
    assert kind_of(Act(_MyInterior(u), a), reg).kind == "mismatch"


def test_a_callers_flat_subclass_value_closes_as_the_library_one(ctx):
    mf, a, X = _MyFlat(ctx["g"]), ctx["a"], ctx["X"]
    assert _status(Sum(Act(mf, X), a), Sum(a, Act(mf, X)), ctx["eng"], ctx["reg"]) == CLOSED


# --- G4-15: slot order and slot symmetries of a mixed tensor ---------------


def test_a_mixed_tensor_takes_its_covector_slots_first(ctx):
    reg, a, X = ctx["reg"], ctx["a"], ctx["X"]
    (M,) = tensors("M", upper=1, lower=1)
    assert kind_of(M(a, X), reg).kind == "function"
    assert kind_of(MultiEval(M, X, a, slot_kind="mixed"), reg).kind == "mismatch"
    assert kind_of(MultiEval(M, X, slot_kind="mixed"), reg).kind == "vector"  # T(Y) of a (1, 1) tensor
    (T,) = tensors("T", upper=1, lower=2)
    assert kind_of(PartialEval(T, 3, {0: a}, slot_kind="mixed"), reg).kind == "tensor"
    assert kind_of(PartialEval(T, 3, {0: X}, slot_kind="mixed"), reg).kind == "mismatch"
    assert kind_of(PartialEval(T, 3, {1: a}, slot_kind="mixed"), reg).kind == "mismatch"


@pytest.mark.parametrize("decl", [
    Symmetric(), Antisymmetric(), SlotSymmetries(2, (((1, 0), 1),)), SlotSymmetries(2, (((1, 0), -1),)),
])
def test_a_slot_symmetry_across_slot_kinds_is_never_read(decl):
    reg = PropertyRegistry()
    (a,) = forms("a", degree=1)
    (X,) = vector_fields("X")
    (M,) = tensors("M", upper=1, lower=1)
    reg.declare(M, decl)
    swapped = MultiEval(M, X, a, slot_kind="mixed")
    assert prove(M(a, X), swapped, registry=reg).status == INVALID
    assert prove(M(a, X), Neg(swapped), registry=reg).status == INVALID
    assert prove(M(a, X), Integer(0), registry=reg).status != CLOSED
    with pytest.raises(MultiEvalSlotError, match="do not trade places"):
        M(a, X).slot_symmetry(reg)


def test_a_slot_symmetry_within_one_slot_kind_closes():
    reg = PropertyRegistry()
    (a,) = forms("a", degree=1)
    X, Y = vector_fields("X Y")
    (T,) = tensors("T", upper=1, lower=2)
    reg.declare(T, SlotSymmetries(3, (((0, 2, 1), 1),)))
    assert prove(T(a, X, Y), T(a, Y, X), registry=reg).status == CLOSED
    (M,) = tensors("M", upper=1, lower=1)
    assert prove(Sum(M(a, X), Neg(M(a, X))), Integer(0), registry=reg).status == CLOSED


# --- T2a M-3 / K3c M-1, K3c M-2: alternation of typed and nested heads ------


def test_antisymmetric_is_read_on_a_typed_covariant_tensor():
    reg = PropertyRegistry()
    X, Y = vector_fields("X Y")
    (A,) = tensors("A", upper=0, lower=2)
    (B,) = tensors("B", upper=0, lower=2)
    reg.declare(A, Antisymmetric())
    assert prove(A(X, Y), Neg(A(Y, X)), registry=reg).status == CLOSED
    assert prove(A(X, X), Integer(0), registry=reg).status == CLOSED
    assert prove(A(X, Y), A(Y, X), registry=reg).status != CLOSED
    assert prove(B(X, Y), Neg(B(Y, X)), registry=reg).status != CLOSED


def test_a_nested_evaluation_of_a_form_alternates_in_its_remaining_slots():
    reg = PropertyRegistry()
    X, Y, Z = vector_fields("X Y Z")
    (t,) = forms("t", degree=3)
    tX = MultiEval(t, X)
    assert prove(MultiEval(tX, Y, Z), Neg(MultiEval(tX, Z, Y)), registry=reg).status == CLOSED
    assert prove(MultiEval(tX, Y, Y), Integer(0), registry=reg).status == CLOSED
    assert prove(MultiEval(tX, Y, Z), MultiEval(tX, Z, Y), registry=reg).status != CLOSED


def test_graded_antisymmetric_on_a_covariant_tensor_reads_by_parity():
    reg = PropertyRegistry()
    X, Y = vector_fields("X Y")
    (A,) = tensors("A", upper=0, lower=2)
    reg.declare(A, GradedAntisymmetric())
    assert prove(A(X, Y), Neg(A(Y, X)), registry=reg).status == CLOSED  # vectors: degree 0, even
    assert prove(A(X, X), Integer(0), registry=reg).status == CLOSED
    assert prove(A(X, Y), A(Y, X), registry=reg).status != CLOSED


# --- K2 K-5: the intrinsic symmetry of a metric ----------------------------


def test_a_metric_is_symmetric_by_definition(ctx):
    reg, X, Y, g = ctx["reg"], ctx["X"], ctx["Y"], ctx["g"]
    gxy, gyx = MultiEval(g, X, Y), MultiEval(g, Y, X)
    assert prove(Sum(gxy, Neg(gyx)), Integer(0), registry=reg).status == CLOSED
    assert prove(Sum(gxy, gyx), Integer(0), registry=reg).status != CLOSED
    assert prove(MultiEval(g, ctx["u"], Y), MultiEval(g, Y, ctx["u"]), registry=reg).status == INVALID
    from jacopy.central.objects.metric import InverseMetric

    gi = InverseMetric("h")
    a, c = ctx["a"], ctx["c"]
    assert prove(MultiEval(gi, a, c), MultiEval(gi, c, a), registry=reg).status == CLOSED


# --- G4-16: CourantD carries its bundle ------------------------------------


def test_courant_d_is_a_section_of_its_algebroid():
    from jacopy.packages.generalized.courant_axioms import CourantD, courant_context, courant_engine

    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    (X,) = vector_fields("X")
    C = courant_context("C")
    (x,) = C.sections("x")
    C2 = courant_context("C2")
    (x2,) = C2.sections("x2")
    Df = CourantD(C, f)
    engC, engC2 = courant_engine(C, registry=reg), courant_engine(C2, registry=reg)
    assert prove(Sum(Df, X), Sum(X, Df), engine=engC, registry=reg).status == INVALID
    assert prove(Sum(Df, x2), Sum(x2, Df), engine=engC2, registry=reg).status == INVALID
    assert prove(Sum(Df, x), Sum(x, Df), engine=engC, registry=reg).status == CLOSED


def test_a_bundleless_value_is_not_shown_to_fit_a_tangent_slot():
    from jacopy.central.objects.kind import slot_fit
    from jacopy.central.objects.kind import Kind

    bare = Kind("vector")
    assert slot_fit(bare, "tangent") == "unknown"
    assert slot_fit(bare, "section") == "unknown"
    assert slot_fit(bare, ("section", Bundle("E"))) == "unknown"


def test_a_bare_name_courant_d_is_no_vector_field_of_m():
    from jacopy.central.tangent.lie_bracket import lie_bracket
    from jacopy.packages.generalized.courant_axioms import CourantD

    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    (X,) = vector_fields("X")
    D = CourantD("C", f)  # a bare name: no bundle identity
    assert kind_of(lie_bracket(D, X), reg).kind == "unknown"
    assert prove(lie_bracket(D, X), Neg(lie_bracket(X, D)), registry=reg).status != CLOSED


# --- T2a K-1: an inhomogeneous head is evaluated component by component ----


def test_an_inhomogeneous_form_is_evaluated_component_by_component():
    from jacopy.central.tangent.tangent_expansion import tangent_engine

    reg = PropertyRegistry()
    X, Y = vector_fields("X Y")
    (b,) = forms("b", degree=1)
    (w,) = forms("w", degree=2)
    (t,) = forms("t", degree=3)
    eng = tangent_engine(registry=reg)
    bw = MultiEval(Sum(b, w), X, Y)
    assert kind_of(bw, reg).kind == "mismatch"  # b(X, Y) of a 1-form is no value
    assert prove(bw, MultiEval(w, X, Y), engine=eng, registry=reg).status == INVALID
    wt = MultiEval(Sum(w, t), X, Y)
    assert prove(wt, Sum(MultiEval(w, X, Y), MultiEval(t, X, Y)), engine=eng, registry=reg).status == CLOSED
    (T,) = tensors("T", upper=1, lower=1)
    (S,) = tensors("S", upper=0, lower=2)
    ts = MultiEval(Sum(T, S), X, slot_kind="mixed")
    rhs = Sum(MultiEval(T, X, slot_kind="mixed"), MultiEval(S, X, slot_kind="vector"))
    assert prove(ts, rhs, engine=eng, registry=reg).status == CLOSED


# --- K3b K-4 / F25G3 T2a K-2: evaluating a valued form ---------------------


def test_a_valued_form_evaluates_on_its_coefficients_and_carries_the_value(ctx):
    from jacopy.central.tangent.tangent_expansion import tangent_engine

    reg, a, X, Y, w, u = ctx["reg"], ctx["a"], ctx["X"], ctx["Y"], ctx["w"], ctx["u"]
    eng, engE = tangent_engine(registry=reg), ctx["engE"]
    au, aY, wu = Product(a, u), Product(a, Y), Product(w, u)
    closed = [
        (Act(Interior(X), au), Product(Pairing(a, X), u), engE),
        (Act(Interior(X), aY), Product(Pairing(a, X), Y), eng),
        (Pairing(aY, X), Product(Pairing(a, X), Y), eng),
        (MultiEval(aY, X), Product(MultiEval(a, X), Y), eng),
        (MultiEval(wu, X, Y), Product(MultiEval(w, X, Y), u), engE),
        (MultiEval(wu, X, Y), Neg(MultiEval(wu, Y, X)), engE),
        (Pairing(wu, X), Product(Act(Interior(X), w), u), engE),
    ]
    for lhs, rhs, e in closed:
        assert prove(lhs, rhs, engine=e, registry=reg).status == CLOSED, (lhs, rhs)
    false_twins = [
        (Pairing(aY, X), Product(Pairing(a, Y), X), eng),
        (MultiEval(wu, X, Y), MultiEval(wu, Y, X), engE),
        (Act(Interior(X), au), Pairing(a, X), engE),
    ]
    for lhs, rhs, e in false_twins:
        assert prove(lhs, rhs, engine=e, registry=reg).status != CLOSED, (lhs, rhs)


# --- K3e M-1: a library node typed a multivector alternates ---------------


def test_a_schouten_bracket_alternates_by_its_type():
    from jacopy.central.tangent.schouten import sn_bracket
    from jacopy.central.tangent.tangent_expansion import tangent_engine

    reg = PropertyRegistry()
    (pi,) = p_vectors("pi", degree=2)
    a, b, c = forms("a b c", degree=1)
    eng = tangent_engine(registry=reg)
    S = sn_bracket(pi, pi)

    def ev(*xs):
        return MultiEval(S, *xs, slot_kind="covector")

    assert prove(ev(a, b, c), Neg(ev(b, a, c)), engine=eng, registry=reg).status == CLOSED
    assert prove(ev(a, b, c), ev(b, c, a), engine=eng, registry=reg).status == CLOSED
    assert prove(ev(a, b, c), ev(b, a, c), engine=eng, registry=reg).status != CLOSED


# --- K3d: the multivector degree and the evaluation slot read THE typing ---


def test_the_sn_degree_and_the_evaluation_slot_are_not_bundle_blind(ctx):
    from jacopy.central.calculus.bracket_calculus import _slot_ok
    from jacopy.central.tangent.exterior import CARTAN_TM
    from jacopy.central.tangent.schouten import multivector_degree

    reg, X, P, u, f = ctx["reg"], ctx["X"], ctx["P"], ctx["u"], ctx["f"]
    assert [multivector_degree(x, reg) for x in (X, P, f)] == [1, 2, 0]
    assert multivector_degree(u, reg) is None  # an E-section is no multivector of M
    assert _slot_ok(CARTAN_TM, X, reg)
    assert not _slot_ok(CARTAN_TM, u, reg)
    assert not _slot_ok(CARTAN_TM, ctx["a"], reg)


# --- K3b K-1: a form tensor a value of another bundle is a valued form ----


def test_a_form_tensor_a_section_is_the_valued_form(ctx):
    from jacopy.central.objects.kind import _valued_as_tensor
    from jacopy.core.tensor_product import TensorProduct

    reg, a, c, u, X, w = ctx["reg"], ctx["a"], ctx["c"], ctx["u"], ctx["X"], ctx["w"]
    au = TensorProduct(a, u)
    assert kind_of(au, reg) == kind_of(Product(a, u), reg)
    assert prove(Sum(au, X), Sum(X, au), engine=ctx["engE"], registry=reg).status == INVALID
    assert prove(Sum(au, Neg(au)), Integer(0), engine=ctx["engE"], registry=reg).status == CLOSED
    assert kind_of(TensorProduct(a, X), reg).signature == (1, 1)  # one base: a tensor
    assert kind_of(TensorProduct(a, c, u), reg).kind == "mismatch"  # no valued FORM
    # THE identification Ω^p(M; TM) ≅ (1, p) tensors (sites call it at the merge)
    assert _valued_as_tensor(kind_of(Product(a, X), reg)) == kind_of(TensorProduct(a, X), reg)
    assert _valued_as_tensor(kind_of(Product(w, X), reg)).signature == (1, 2)
    assert _valued_as_tensor(kind_of(Product(a, u), reg)) is None


def test_an_inhomogeneous_multivector_without_a_vector_part_is_a_value_beside_a_form():
    from jacopy.central.tangent.tangent_expansion import tangent_engine

    reg = PropertyRegistry()
    (X,) = vector_fields("X")
    (w,) = forms("w", degree=2)
    (P,) = p_vectors("P", degree=2)
    (Q,) = p_vectors("Q", degree=3)
    eng = tangent_engine(registry=reg)
    pq = Product(Sum(P, Q), w)
    assert kind_of(pq, reg).kind == "valued_form"
    assert prove(Sum(pq, Neg(pq)), Integer(0), engine=eng, registry=reg).status == CLOSED
    assert prove(Sum(pq, X), Sum(X, pq), engine=eng, registry=reg).status == INVALID
    assert kind_of(Product(Sum(X, P), w), reg).kind == "mismatch"  # X·w is a composition
