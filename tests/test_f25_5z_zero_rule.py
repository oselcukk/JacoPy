"""K-SAG F25-5 lane Z: THE single zero rule.

Zeroness is computed AFTER the typing: a zero is the zero OF the computed
type. A typed zero ``0·x`` has exactly the type of ``x`` (kind, degree,
bundle) and fits exactly the slots ``x`` fits; the bare numeral 0 is the zero
of the space its slot asks for, the slot's space being fixed first by the
node's own structure and otherwise by the other operands.

Each defect is a public-API regression (the ill-typed goal is not CLOSED)
next to its correct twin (CLOSED). The zero table rows
(:func:`jacopy.proof.kernel.extensionality._zero_operands`) apply only after
the typing: a zero of a foreign bundle or of a wrong degree is a mismatch
first.
"""
from __future__ import annotations

import pytest

from jacopy import prove
from jacopy.algebra.commutator import Commutator
from jacopy.algebra.derivation import Act
from jacopy.central.objects.kind import kind_of
from jacopy.core.expr import Integer, Neg, Power, Product, Sum
from jacopy.core.multi_eval import MultiEval
from jacopy.core.pairing import Pairing
from jacopy.core.registry import PropertyRegistry
from jacopy.core.tensor_product import TensorProduct
from jacopy.core.wedge import Wedge

CLOSED, INVALID = "CLOSED", "INVALID"
I0 = Integer(0)


def _z(x):
    return Product(I0, x)


def _minus(e):
    return Sum(e, Neg(e))


@pytest.fixture(scope="module")
def ctx():
    from jacopy.central.algebroid import algebroid, algebroid_engine
    from jacopy.central.objects import Bundle, forms, functions, metric, p_vectors, tensors, vector_fields
    from jacopy.central.tangent.tangent_expansion import tangent_engine
    from jacopy.packages.poisson.core import PoissonStructure, poisson_engine
    from jacopy.packages.poisson.nambu import nambu_engine, nambu_structure

    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    X, Y, Z = vector_fields("X Y Z")
    a, b = forms("a b", degree=1)
    (w,) = forms("w", degree=2)
    (th,) = forms("th", degree=3)
    E = algebroid("E", Bundle("E"), declare=("lie",))
    (u,) = E.sections("u")
    (mu,) = forms("mu", degree=1, bundle=E.bundle)
    (pi,) = p_vectors("pi", degree=2)
    (P2,) = p_vectors("P2", degree=2)
    P = PoissonStructure(pi, declare=("poisson",))
    (T,) = tensors("T", upper=1, lower=1)
    (S,) = tensors("S", upper=0, lower=2)
    N = nambu_structure(p=2, declare=("fundamental-identity",))
    return dict(
        reg=reg, f=f, X=X, Y=Y, Z=Z, a=a, b=b, w=w, th=th, E=E, u=u, mu=mu, pi=pi, P2=P2, P=P, T=T, S=S,
        N=N, g=metric("g"),
        eng=tangent_engine(registry=reg), engE=algebroid_engine(E, registry=reg),
        engP=poisson_engine(structures=(P,), registry=reg), engN=nambu_engine(N, registry=reg),
    )


def _status(c, lhs, rhs, engine):
    return prove(lhs, rhs, engine=c[engine], registry=c["reg"]).status


# --------------------------------------------------------------------- #
# The defects (S) and their correct twins                               #
# --------------------------------------------------------------------- #


def _defects(c):
    """(label, lhs, rhs, engine): each a goal on an object mathematics does not define."""
    P, N, T, S, u, X, Y, Z, w, mu, a = (c[k] for k in ("P", "N", "T", "S", "u", "X", "Y", "Z", "w", "mu", "a"))
    from jacopy.central.objects.musical import Sharp
    from jacopy.central.tangent.exterior import CARTAN_TM

    return [
        # G4-3 (F25G4 K1 S-1 / K3e S-2): the sharp of an E-form zero
        ("pi#(0*mu_E) - same", _minus(P.sharp_vf(_z(mu))), I0, "engP"),
        # G4-8: zeros of a wrong degree
        ("pi#(0*w) - same", _minus(P.sharp_vf(_z(w))), I0, "engP"),
        ("<0*w, X> - same", _minus(Pairing(_z(w), X)), I0, "engP"),
        ("pi#act(0*w) - same", _minus(Act(Sharp(c["pi"]), _z(w))), I0, "engP"),
        ("Pi(0*a) = 0", N.sharp_vf(_z(a)), I0, "engN"),
        # G4-11 (F25G4 K3b S-3): the evaluation's zero shortcut before its slots
        ("T(0, u) = 0", T(I0, u), I0, "engE"),
        ("T(0, w) = 0", T(I0, w), I0, "eng"),
        ("T(0, X*Y) = 0", T(I0, Product(X, Y)), I0, "eng"),
        ("(T+S)(0, u) = 0", MultiEval(Sum(T, S), I0, u, slot_kind="mixed"), I0, "engE"),
        ("0(X*Y) = 0", MultiEval(I0, Product(X, Y), slot_kind="vector"), I0, "eng"),
        # G4-12 (F25G4 K3b S-4): wedge / tensor product / commutator with a zero factor
        ("0^u + X = X", Sum(Wedge(I0, u), X), X, "engE"),
        ("0^(X*Y) = 0", Wedge(I0, Product(X, Y)), I0, "eng"),
        ("0(x)u + X = X", Sum(TensorProduct(I0, u), X), X, "engE"),
        ("0(x)(X*Y) + Z = Z", Sum(TensorProduct(I0, Product(X, Y)), Z), Z, "eng"),
        ("[0, u] = 0", Commutator(I0, u), I0, "engE"),
        # G4-13 (F25G4 K3b S-5): an operator that acts on nothing, on the numeral
        ("u(0) = u(0)", Act(u, I0), Act(u, I0), "engE"),
        ("u(0) + X = X", Sum(Act(u, I0), X), X, "engE"),
        ("d(0) + u = u", Sum(Act(CARTAN_TM.d, I0), u), u, "engE"),
        # K3b K-3: a typed zero form acts on nothing either
        ("(0*a)(X) = 0", Act(_z(a), X), I0, "eng"),
        ("(0*a)(0) = 0", Act(_z(a), I0), I0, "eng"),
    ]


def _twins(c):
    """(label, lhs, rhs, engine): the correct identity of each family."""
    P, N, T, u, X, Y, w, a, b, f, th = (c[k] for k in ("P", "N", "T", "u", "X", "Y", "w", "a", "b", "f", "th"))
    from jacopy.central.objects.interior import Interior
    from jacopy.central.objects.multivector_interior import MultivectorInterior
    from jacopy.central.objects.musical import Flat, Sharp
    from jacopy.central.objects.tilde_interior import TildeInterior
    from jacopy.central.tangent.exterior import CARTAN_TM

    return [
        ("pi#(0*a) - same", _minus(P.sharp_vf(_z(a))), I0, "engP"),
        ("pi#(0*a) + X = X", Sum(P.sharp_vf(_z(a)), X), X, "engP"),
        ("pi#(0) = 0", P.sharp_vf(I0), I0, "engP"),
        ("<0*a, X> - same", _minus(Pairing(_z(a), X)), I0, "engP"),
        ("i_X(0*w) - same", _minus(Act(Interior(X), _z(w))), I0, "engP"),
        ("Pi(0*w) - same", _minus(N.sharp_vf(_z(w))), I0, "engN"),
        ("T(0, Y) = 0", T(I0, Y), I0, "eng"),
        ("T(a, 0) = 0", T(a, I0), I0, "eng"),
        ("0^a + b = b", Sum(Wedge(I0, a), b), b, "eng"),
        ("0(x)X + Y = Y", Sum(TensorProduct(I0, X), Y), Y, "eng"),
        ("[0, X] + Y = Y", Sum(Commutator(I0, X), Y), Y, "eng"),
        ("X(0) = 0", Act(X, I0), I0, "eng"),
        ("d(0) = 0", Act(CARTAN_TM.d, I0), I0, "eng"),
        # MERGE-F25-5 section 10 (a): a carrier bound to no bundle is the zero carrier of the value's bundle
        ("0b(u_E) = 0", Act(Flat(I0), u), I0, "engE"),
        ("0#(mu_E) = 0", Act(Sharp(I0), c["mu"]), I0, "engE"),
        # F25G4 T2a M-1: the 0-vector contraction
        ("i_0^MV th = 0", Act(MultivectorInterior(I0, multivector_degree=0), th), I0, "eng"),
        ("i_f th = f*th", Act(MultivectorInterior(f, multivector_degree=0), th), Product(f, th), "eng"),
        # F25-4 leftovers: the tilde interior along the zero 1-form
        ("i~_0 P2 = 0", Act(TildeInterior(I0), c["P2"]), I0, "engP"),
        # the zero of Omega^2 and of Omega^1 are one element of Omega^* (chef, decision A; K3a K-3)
        ("0*w = 0*a", _z(w), _z(a), "eng"),
    ]


@pytest.mark.parametrize("i", range(20))
def test_a_zero_on_an_undefined_object_never_closes(ctx, i):
    label, lhs, rhs, engine = _defects(ctx)[i]
    assert _status(ctx, lhs, rhs, engine) != CLOSED, label
    assert _status(ctx, lhs, rhs, engine) == INVALID, label


def test_the_defect_list_is_complete(ctx):
    assert len(_defects(ctx)) == 20


@pytest.mark.parametrize("i", range(19))
def test_the_correct_twin_closes(ctx, i):
    label, lhs, rhs, engine = _twins(ctx)[i]
    assert _status(ctx, lhs, rhs, engine) == CLOSED, label


def test_the_twin_list_is_complete(ctx):
    assert len(_twins(ctx)) == 19


# --------------------------------------------------------------------- #
# The typing itself                                                     #
# --------------------------------------------------------------------- #


def test_a_typed_zero_has_exactly_the_type_of_its_value(ctx):
    reg, w, a, X, u = (ctx[k] for k in ("reg", "w", "a", "X", "u"))
    for x in (w, a, X, u):
        k, kx = kind_of(_z(x), reg), kind_of(x, reg)
        assert k.zero and k.same_type(kx), x
        assert not k.any_degree, x  # a typed zero never has an open degree


def test_a_typed_zero_of_a_wrong_degree_does_not_fit_the_slot(ctx):
    reg, w, X = ctx["reg"], ctx["w"], ctx["X"]
    assert kind_of(Pairing(_z(w), X), reg).kind == "mismatch"
    assert kind_of(Pairing(w, X), reg).kind == "mismatch"


def test_only_the_bare_numeral_under_a_graded_operator_has_an_open_degree(ctx):
    from jacopy.central.objects.interior import Interior
    from jacopy.central.tangent.exterior import CARTAN_TM

    reg, X, w = ctx["reg"], ctx["X"], ctx["w"]
    for e in (Act(CARTAN_TM.d, I0), Act(Interior(X), I0)):
        k = kind_of(e, reg)
        assert k.kind == "form" and k.zero and k.any_degree, e
    for e in (Act(CARTAN_TM.d, _z(w)), Act(Interior(X), _z(w))):
        k = kind_of(e, reg)
        assert k.kind == "form" and k.zero and not k.any_degree and k.concrete_degree in (1, 3), e


def test_a_zero_carries_its_computed_type_through_the_nodes(ctx):
    reg, a, u, X, T, Y = (ctx[k] for k in ("reg", "a", "u", "X", "T", "Y"))
    assert kind_of(Wedge(I0, a), reg).kind == "form" and kind_of(Wedge(I0, a), reg).zero
    ku = kind_of(Wedge(I0, u), reg)
    assert ku.zero and getattr(ku.bundle, "name", None) == "E"  # a zero of the exterior algebra of E
    assert kind_of(TensorProduct(I0, X), reg).kind == "vector" and kind_of(TensorProduct(I0, X), reg).zero
    assert kind_of(Commutator(I0, X), reg).kind == "vector" and kind_of(Commutator(I0, X), reg).zero
    assert kind_of(T(I0, Y), reg).kind == "function" and kind_of(T(I0, Y), reg).zero


# --------------------------------------------------------------------- #
# The zero table rows                                                   #
# --------------------------------------------------------------------- #


def test_the_zero_table_rows_are_the_linear_slots_only():
    from jacopy.central.objects.metric import InverseMetric
    from jacopy.proof.kernel.extensionality import _zero_operands

    table = _zero_operands()
    assert Power not in table and InverseMetric not in table


def test_a_non_linear_node_with_a_zero_operand_does_not_drop(ctx):
    reg, f, X = ctx["reg"], ctx["f"], ctx["X"]
    from jacopy.proof.kernel.extensionality import structurally_zero

    inv = Power(_z(f), Integer(-1))
    for slot in ("function", "operator", "form"):
        assert not structurally_zero(inv, reg, slot)
    assert prove(Sum(inv, X), X, engine=ctx["eng"], registry=reg).status != CLOSED


def test_a_table_row_applies_only_after_the_typing(ctx):
    from jacopy.central.objects.musical import Flat
    from jacopy.proof.kernel.extensionality import structurally_zero

    reg, P, mu, w, a, u, g = (ctx[k] for k in ("reg", "P", "mu", "w", "a", "u", "g"))
    for e in (P.sharp_vf(_z(mu)), P.sharp_vf(_z(w))):  # foreign bundle, wrong degree
        assert not any(structurally_zero(e, reg, s) for s in ("tangent", "vector_field", "operator", "section")), e
    assert structurally_zero(P.sharp_vf(_z(a)), reg, "tangent")
    # a carrier of TM on an E-section: a mismatch, never the zero form
    assert prove(Act(Flat(_z(g)), u), I0, engine=ctx["engE"], registry=reg).status == INVALID


def test_a_caller_bracket_object_is_not_read_as_bilinear(ctx):
    from jacopy.brackets.base import BracketApply
    from jacopy.proof.kernel.extensionality import _zero_operands

    _, _, valid, cond = _zero_operands()[BracketApply]
    assert cond is not None


# --------------------------------------------------------------------- #
# KS-3 sweep: a zero never makes an ill-typed node typed                #
# --------------------------------------------------------------------- #


def test_a_zero_operand_never_types_a_node_its_other_operand_breaks(ctx):
    """For every two-operand node: when the node is ill-typed for EVERY
    nonzero first operand of the samples (the second operand is to blame), it
    stays ill-typed with the numeral 0 or a typed zero in the first slot —
    the zero shortcut never stands before the slot checks (F25G4 K3b S-3,
    S-4, S-5; K1 S-1)."""
    from jacopy.central.objects.interior import Interior
    from jacopy.central.objects.musical import Flat, Sharp
    from jacopy.central.tangent.exterior import CARTAN_TM

    c = ctx
    reg = c["reg"]
    T = c["T"]
    samples = [c[k] for k in ("f", "X", "a", "w", "u", "mu", "P2")] + [Product(c["X"], c["Y"])]
    builders = {
        "wedge": lambda x, y: Wedge(x, y),
        "tensor": lambda x, y: TensorProduct(x, y),
        "commutator": lambda x, y: Commutator(x, y),
        "pairing": lambda x, y: Pairing(x, y),
        "T(x, y)": lambda x, y: T(x, y),
        "act": lambda x, y: Act(x, y),
        "act-rev": lambda x, y: Act(y, x),
        "interior": lambda x, y: Act(Interior(y), x),
        "d-sum": lambda x, y: Sum(Act(CARTAN_TM.d, x), y),
        "flat": lambda x, y: Act(Flat(x), y),
        "sharp": lambda x, y: Act(Sharp(x), y),
        "pi#": lambda x, y: Sum(c["P"].sharp_vf(x), y),
    }
    failures = []
    for name, b in builders.items():
        for y in samples:
            try:
                nonzero = [kind_of(b(x, y), reg).kind for x in samples]
            except Exception:  # noqa: BLE001 - a builder refusing the pair at construction
                continue
            if any(k != "mismatch" for k in nonzero):
                continue
            # the bare numeral as a musical CARRIER is the zero carrier of the
            # value's bundle (MERGE-F25-5 section 10 (a): the node's slot space
            # comes from the other operand), so only typed zero carriers there
            numeral = [] if name in ("flat", "sharp") else [I0]
            for z in numeral + [_z(x) for x in samples]:
                try:
                    k = kind_of(b(z, y), reg)
                except Exception:  # noqa: BLE001
                    continue
                if k.kind != "mismatch":
                    failures.append((name, y, z, k.kind))
    assert not failures, failures[:10]


def test_a_graded_zero_leibniz_term_is_the_zero_of_its_degree(ctx):
    """``ι_V(f·w) = ι_V(f)·w + f·ι_V w``: ``ι_V(f)`` is the zero of Ω^{-1}, so the
    term is a zero 1-form — never ``0·w``, a zero 2-form, in the 1-form slot of
    ⟨·, Y⟩ (the single zero rule makes that spelling a mismatch)."""
    from jacopy.central.objects.interior import Interior

    reg, f, w, X, Y = (ctx[k] for k in ("reg", "f", "w", "X", "Y"))
    lhs = Pairing(Act(Interior(X), Product(f, w)), Y)
    rhs = Product(f, Pairing(Act(Interior(X), w), Y))
    assert prove(lhs, rhs, engine=ctx["eng"], registry=reg).status == CLOSED
    assert prove(lhs, Pairing(Act(Interior(X), w), Y), engine=ctx["eng"], registry=reg).status != CLOSED


def test_a_numeral_wedge_factor_has_an_open_degree(ctx):
    reg, a, b, X, Y = (ctx[k] for k in ("reg", "a", "b", "X", "Y"))
    k = kind_of(Wedge(a, I0), reg)
    assert k.kind == "form" and k.zero and k.any_degree
    # an open-degree zero form fits a 2-form evaluation; the typed 0·a does not
    assert kind_of(MultiEval(Wedge(a, I0), X, Y, alternating=True, slot_kind="vector"), reg).known
    assert kind_of(MultiEval(_z(a), X, Y, alternating=True, slot_kind="vector"), reg).kind == "mismatch"


def test_a_leibniz_term_drops_only_on_the_typing_zero_with_typed_neighbours(ctx):
    """``_zero_leibniz_term``: D(a_i) dropped only when THE typing says it is a zero
    (kind "zero") and every other factor is typed; a nonzero D(a_i), an ill-typed
    neighbour or a foreign-bundle zero never drops the term; the expansion of a
    foreign-bundle value stays a mismatch."""
    from jacopy.algorithms.product_rule import _zero_leibniz_term
    from jacopy.central.objects.interior import Interior

    reg, f, a, w, X, mu = (ctx[k] for k in ("reg", "f", "a", "w", "X", "mu"))
    iX = Interior(X)
    assert _zero_leibniz_term([Act(iX, f), w], 0, reg)  # ι_X f: the zero of Ω^{-1}
    assert not _zero_leibniz_term([Act(iX, a), w], 0, reg)  # ι_X a = a(X): a function, no zero
    assert not _zero_leibniz_term([Act(iX, f), Act(iX, mu)], 0, reg)  # an ill-typed neighbour
    assert kind_of(Act(iX, Product(f, mu)), reg).kind == "mismatch"
    assert prove(Act(iX, Product(f, mu)), Product(f, Act(iX, mu)), engine=ctx["eng"], registry=reg).status == INVALID
