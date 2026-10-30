"""One degree source (K-SAG F25G3 T1 S-1, ratchet R-12).

The degree of a VALUE is THE typing's (:func:`jacopy.central.objects.kind.kind_of`):
:func:`jacopy.algebra.derivation.degree_of` -- the degree law every Koszul sign reads
(``sort_product``, the Leibniz rules, the interior rules) -- grades a function, a zero
and a form of a determined degree by ``kind_of`` and walks the operator grading only
for what the typing does not grade. Before, ``degree_of`` called every evaluation
"a scalar" (``b(Y)`` of a 2-form ``b`` had degree 0 while ``kind_of`` said 1-form), so
``b(Y)·a = a·b(Y)`` closed.

Hand witnesses (R^2 / R^3, standard frame):

* ``b = dx∧dy``, ``Y = ∂x``, ``a = dx``: ``b(Y) = dy`` and ``dy∧dx = −dx∧dy``;
* ``S = dx⊗dy`` (a (0,2)-tensor): ``S(Y) = dy``, the same;
* ``b = x3 dx1∧dx2``, ``Y = ∂1``: ``d(b(Y)) = dx3∧dx2``, an EVEN form, so
  ``d(b(Y))·a = a·d(b(Y))``; the opposite sign gives ``2·dx1∧dx2∧dx3 = 0``.
"""

from __future__ import annotations

import pytest

import _typing_totality as tt
from jacopy import prove
from jacopy.algebra.derivation import Act, degree_of
from jacopy.algebra.grading import is_unknown
from jacopy.algorithms.sort_product import sort_product
from jacopy.central.objects import forms, functions, metric, tensors, vector_fields
from jacopy.central.objects.kind import kind_of
from jacopy.central.objects.musical import Flat
from jacopy.central.tangent.exterior import d
from jacopy.core.expr import Neg, Product
from jacopy.core.multi_eval import MultiEval
from jacopy.core.pairing import Pairing
from jacopy.core.registry import PropertyRegistry
from jacopy.core.symbolic_degree import Degree


def _world():
    from jacopy.packages.poisson.core import poisson_structure
    from jacopy.packages.poisson.tilde import tilde_calculus

    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    (Y,) = vector_fields("Y")
    (a,) = forms("a", degree=1)
    (b,) = forms("b", degree=2)
    (c,) = forms("c", degree=1)
    (h,) = forms("h", degree=Degree.var("k"))
    (S,) = tensors("S", upper=0, lower=2)
    tilde = tilde_calculus(poisson_structure("pi"))
    flat_dtf = Act(Flat(metric("g")), Act(tilde.d, f))  # ♭(d̃f): a 1-form; the walk said 2
    return reg, a, dict(c=(c, 1), bY=(MultiEval(b, Y), 1), SY=(MultiEval(S, Y), 1),
                        dbY=(d(MultiEval(b, Y)), 0), flat=(flat_dtf, 1), hY=(Pairing(h, Y), None))


@pytest.mark.parametrize("name", ["c", "bY", "SY", "dbY", "flat"])
def test_a_value_swaps_past_a_one_form_with_its_true_sign(name):
    reg, a, cases = _world()
    A, parity = cases[name]
    true_rhs = Neg(Product(a, A)) if parity else Product(a, A)
    false_rhs = Product(a, A) if parity else Neg(Product(a, A))
    for method in ("expand", "search"):
        assert prove(Product(A, a), false_rhs, registry=reg, method=method).status == "RESIDUAL", (name, method)
        assert prove(Product(A, a), true_rhs, registry=reg, method=method).status == "CLOSED", (name, method)


def test_a_symbolic_parity_proves_neither_sign():
    reg, a, cases = _world()
    A, _ = cases["hY"]  # <h, Y> of a k-form: a (k - 1)-form, parity open
    assert kind_of(A, reg).degree == Degree.var("k") - Degree.const(1)
    for rhs in (Product(a, A), Neg(Product(a, A))):
        assert prove(Product(A, a), rhs, registry=reg).status == "RESIDUAL"


def test_the_degree_law_reads_the_typing_of_an_evaluation():
    reg, a, cases = _world()
    assert degree_of(cases["bY"][0], reg) == Degree.const(1)
    assert degree_of(cases["SY"][0], reg) == Degree.const(1)
    assert degree_of(cases["dbY"][0], reg) == Degree.const(2)
    assert degree_of(cases["hY"][0], reg) == Degree.var("k") - Degree.const(1)
    assert degree_of(cases["flat"][0], reg) == Degree.const(1)


def test_an_evaluation_the_typing_reads_as_no_graded_value_has_no_degree():
    from jacopy.central.objects import p_vectors

    reg = PropertyRegistry()
    (Y, Z) = vector_fields("Y Z")
    (T,) = tensors("T", upper=0, lower=3)
    with pytest.raises(ValueError):
        degree_of(MultiEval(T, Y), reg)  # a (0,2)-tensor value: no exterior degree, never "0"
    (P,) = p_vectors("P", degree=3)
    (al,) = forms("al", degree=1)
    with pytest.raises(ValueError):
        degree_of(MultiEval(P, al), reg)  # a bivector value


@pytest.fixture(scope="module")
def swept():
    nodes = {}
    _, W = tt.sweep(2, nodes)
    return nodes, W


def _second_degree_answers(nodes, reg):
    """``(second answers, values seen)``: the nodes the typing reads as a function or a form whose
    degree_of is not the typing's degree (a raise is no answer)."""
    second, seen = [], 0
    for tag, x in nodes.items():
        k = kind_of(x, reg)
        if k.kind not in ("function", "form") or (k.zero and k.any_degree):
            # a zero of an OPEN degree (d(0), d(ι_X f): the numeral under a graded operator; K-SAG F25-5 Z)
            # is the zero of every degree of its family -- no single degree to compare, as the numeral
            continue
        want = Degree.const(0) if k.kind == "function" else k.degree
        try:
            got = degree_of(x, reg)
        except ValueError:
            continue
        seen += 1
        if is_unknown(want) or got != want:
            second.append((tag, str(want), str(got)))
    return second, seen


def test_ratchet_degree_of_agrees_with_the_typing_on_every_typed_value(swept):
    """R-12: on every typing-totality node (depth <= 2) the typing reads as a function or a form,
    degree_of is the typing's degree or raises -- never a second answer."""
    nodes, W = swept
    second, seen = _second_degree_answers(nodes, W["reg"])
    assert seen > 1500, seen
    assert not second, second[:20]


def test_ratchet_degree_of_agrees_with_the_typing_on_every_dispatched_class():
    """T1 K-2 "the right kind" (MERGE-F25-5, lanes D and T5): the same question on lane T5's coverage
    sweep -- a typed value of EVERY class kind_of dispatches on or that types itself through a library
    value_kind hook (two-way against kind.py's dispatch) -- so no class answers its degree twice."""
    nodes = {}
    _, W = tt.sweep(1, nodes, leaves=tt.coverage_leaves)
    second, seen = _second_degree_answers(nodes, W["reg"])
    assert seen > 100, seen
    assert not second, second[:20]


def test_ratchet_every_koszul_swap_of_a_value_past_a_one_form_has_the_typing_sign(swept):
    """R-12: sort_product's sign for swapping a typed value A past the 1-form a is (-1)^{|A|}, |A| THE
    typing's degree; a value of no determined degree does not move."""
    nodes, W = swept
    reg, a = W["reg"], W["a"]
    wrong, swaps = [], 0
    for tag, A in nodes.items():
        k = kind_of(A, reg)
        if k.kind not in ("function", "form") or (k.zero and k.any_degree):
            continue  # an open-degree zero: every sign is its sign (its value is 0), as for the numeral
        p = Degree.const(0) if k.kind == "function" else k.degree
        for prod in (Product(A, a), Product(a, A)):
            try:
                res, sign = sort_product(prod, reg)
            except ValueError:
                continue
            if not isinstance(res, Product) or res.children != prod.children[::-1]:
                continue
            swaps += 1
            if is_unknown(p) or (sign - p).parity() != 0:
                wrong.append((tag, str(p), str(sign)))
    assert swaps > 1000, swaps
    assert not wrong, wrong[:20]


def test_wrong_fix_an_evaluation_read_as_a_scalar_again_is_red(monkeypatch):
    """The pre-fix degree law (every evaluation "a scalar", the typing not asked): the false
    identity closes and both ratchet properties see it."""
    import jacopy.algebra.derivation as der

    real = der._typed_value_degree

    def old(expr, registry):
        if isinstance(expr, (MultiEval, Pairing)):
            return Degree.const(0)
        return real(expr, registry)

    monkeypatch.setattr(der, "_typed_value_degree", old)
    reg, a, cases = _world()
    A, _ = cases["bY"]
    assert degree_of(A, reg) == Degree.const(0)
    # the product sort (THE reader of degree_of's sign) swaps the two 1-forms without a sign; a
    # product of forms now normalizes to their wedge, whose sign the typing gives (F25-5 lane D), so
    # the sensor reads the sort itself
    assert _swap_sign_parity(Product(A, a), reg) == 0


def _swap_sign_parity(product, reg):
    from jacopy.algorithms.sort_product import sort_product

    out, sign = sort_product(product, reg)
    assert out != product  # the factors were swapped
    return sign.parity()


def test_wrong_fix_the_operator_walk_for_a_typed_value_is_red(monkeypatch):
    """Without the typing first, ♭(d̃f) grades 2 by the walk and swaps with the wrong sign."""
    import jacopy.algebra.derivation as der

    monkeypatch.setattr(der, "_typed_value_degree", lambda expr, registry: None)
    reg, a, cases = _world()
    A, _ = cases["flat"]
    assert degree_of(A, reg) == Degree.const(2)
    assert _swap_sign_parity(Product(A, a), reg) == 0
