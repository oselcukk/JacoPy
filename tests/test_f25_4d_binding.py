"""Binders, substitution and the zero of a smart constructor (K-SAG F25-4 lane D).

* K4X-B K-3: a COMPOUND pattern substituted under a binder never matches the bound
  variable (``Σ_i f·i [f·i := Y]`` is unchanged) and never captures (α-rename first).
* K4X-B K-4: ONE policy for a substitution target that sits outside the edges (a
  structure reference): :class:`~jacopy.errors.PayloadSubstitutionError` at top level
  and under a binder alike -- before, top level was a silent no-op.
* K4X-B K-5: ``Wedge.make(0, 2)`` is ``0``, as ``Product.make(0, 2)``.
* K4X-G M-1: ``Σ_a (x − x) = 0`` closes -- a finite sum (over a frame) of a body that is
  zero for a FREE index; a body nonzero for some index, or a sum over an undeclared range,
  does not.
* K4X-F M-1 / M-2: the library builders of index sums take a fresh bound label (THE
  binding service ``binder_label``) instead of a fixed ``"s"`` / ``"t"`` that captured a
  caller's free index.
"""

from __future__ import annotations

import pytest

from jacopy import prove
from jacopy.central.objects import Bundle, frame, functions, vector_fields
from jacopy.central.objects.frame import Frame, FrameIndex
from jacopy.central.tangent.tangent_expansion import tangent_engine
from jacopy.core.binding import free_vars
from jacopy.core.expr import Integer, Product, Rational, Sum, Symbol
from jacopy.core.indexed_sum import IndexedSum
from jacopy.core.registry import PropertyRegistry
from jacopy.core.wedge import Wedge
from jacopy.errors import PayloadSubstitutionError


# ---- K-3 ----------------------------------------------------------------


def test_a_compound_pattern_does_not_match_the_bound_variable():
    i, f = Symbol("i"), Symbol("f")
    (Y,) = vector_fields("Y")
    s = IndexedSum(i, None, Product(f, i))
    assert s.substitute_atom(Product(f, i), Y) == s


def test_a_compound_pattern_substitution_does_not_capture():
    i, j, f, g = Symbol("i"), Symbol("j"), Symbol("f"), Symbol("g")
    s = IndexedSum(j, None, Sum(Product(f, g), j))
    out = s.substitute_atom(Product(f, g), j)  # the value's free j must stay free
    assert isinstance(out, IndexedSum) and out.dummy != j
    assert j in out.body.children and out.dummy in out.body.children


def test_a_compound_pattern_free_of_the_dummy_is_substituted_under_the_binder():
    i, f, g = Symbol("i"), Symbol("f"), Symbol("g")
    (Y,) = vector_fields("Y")
    s = IndexedSum(i, None, Sum(Product(f, g), i))
    assert s.substitute_atom(Product(f, g), Y) == IndexedSum(i, None, Sum(Y, i))


# ---- K-4 ----------------------------------------------------------------


def _bracket():
    from jacopy.central.objects.multivector import PVector
    from jacopy.packages.poisson.core import PoissonBracketValue

    pi, rho = PVector("π", degree=2), PVector("ρ", degree=2)
    f, g, s = Symbol("f"), Symbol("g"), Symbol("s")
    return pi, rho, PoissonBracketValue(pi, f, g), IndexedSum(s, None, PoissonBracketValue(pi, f, s))


@pytest.mark.parametrize("where", ["top", "binder", "sum"])
def test_a_target_hidden_in_a_reference_is_refused_everywhere(where):
    pi, rho, top, under = _bracket()
    expr = {"top": top, "binder": under, "sum": Sum(top, under)}[where]
    with pytest.raises(PayloadSubstitutionError, match="non-edge identity"):
        expr.substitute_atom(pi, rho)


def test_a_substitution_through_the_edges_still_works():
    pi, rho, top, _ = _bracket()
    f, h = Symbol("f"), Symbol("h")
    out = top.substitute_atom(f, h)
    assert out != top and f not in out.children


def test_wrong_fix_the_silent_no_op_at_top_level(monkeypatch):
    import jacopy.core.binding as binding

    monkeypatch.setattr(binding, "refuse_unreachable", lambda node, var, occurs=None: None)
    pi, rho, top, _ = _bracket()
    assert top.substitute_atom(pi, rho) == top  # the no-op the policy refuses


# ---- K-5 ----------------------------------------------------------------


def test_a_wedge_with_a_zero_and_numerals_only_is_zero():
    assert Wedge.make(Integer(0), Integer(2)) == Integer(0)
    assert Wedge.make(Integer(0), Rational(1, 2)) == Integer(0)
    assert Product.make(Integer(0), Integer(2)) == Integer(0)
    f = Symbol("f")
    # a symbol's definedness is the judgment's: the zero stays a factor (F25-5 lane D: never 0·rest)
    assert Wedge.make(Integer(0), f) == Wedge(Integer(0), f)


# ---- M-1 ----------------------------------------------------------------


def _frame_world():
    FR = frame("e")
    reg = PropertyRegistry()
    return FR, FR.dual(), reg, tangent_engine(registry=reg)


@pytest.mark.parametrize("label", ["a", "c"])
def test_a_sum_over_a_frame_of_a_cancelling_body_is_zero(label):
    FR, CO, reg, eng = _frame_world()
    x = Product(CO.field(label), FR.field(label))
    body = Sum(x, Product(Integer(-1), CO.field(label), FR.field(label)))
    for method in ("expand", "search"):
        res = prove(IndexedSum(FrameIndex(label), FR, body), Integer(0), engine=eng, registry=reg, method=method)
        assert res.status == "CLOSED", (label, method, res.status)


def test_a_body_nonzero_for_some_index_does_not_close():
    FR, CO, reg, eng = _frame_world()
    x = Product(CO.field("a"), FR.field("a"))
    for body in (x, Sum(x, Product(Integer(-1), CO.field("a"), FR.field("b")))):
        assert prove(IndexedSum(FrameIndex("a"), FR, body), Integer(0), engine=eng, registry=reg).status != "CLOSED"


def test_over_an_undeclared_range_a_sum_of_zeros_is_zero_and_what_needs_a_range_is_not_read():
    # the delta object round, the owner's decision K3: a sum of zeros is 0 over any range, the unrestricted one
    # too (the sum's rule, held by every engine since that round). The linearity of a sum does not read its
    # range; what needs a range (the count of a term free of the index) is not done over the unrestricted
    # one, and the kernel's zero judgment still does not read such a sum
    import jacopy.proof.kernel.extensionality as ext

    FR, CO, reg, eng = _frame_world()
    a = FrameIndex("a")
    x = Product(CO.field("a"), FR.field("a"))
    y = Product(CO.field("a"), FR.field("b"))
    body = Sum(x, Product(Integer(-1), CO.field("a"), FR.field("a")))
    # the body cancels to 0 where it stands; Σ_a 0 = 0
    assert prove(IndexedSum(a, None, body), Integer(0), engine=eng, registry=reg).status == "CLOSED"
    assert prove(IndexedSum(a, None, Integer(0)), Integer(0), engine=eng, registry=reg).status == "CLOSED"
    assert prove(IndexedSum(a, None, Integer(0)), Integer(1), engine=eng, registry=reg).status != "CLOSED"
    assert not ext.structurally_zero(IndexedSum(a, None, Integer(0)), reg, "function")
    # split over the unrestricted range as over a frame (linearity); never counted over the unrestricted range
    for rng in (None, FR):
        res = prove(IndexedSum(a, rng, Sum(x, y)), Sum(IndexedSum(a, rng, x), IndexedSum(a, rng, y)),
                    engine=tangent_engine(registry=reg), registry=reg)
        assert res.status == "CLOSED", (rng, res.status)
    free = Product(CO.field("b"), FR.field("b"))  # does not hold the bound name a
    for n in (1, 2, 3):
        counted = free if n == 1 else Product(Integer(n), free)
        res = prove(IndexedSum(a, None, free), counted, engine=tangent_engine(registry=reg), registry=reg)
        assert res.status != "CLOSED", (n, res.status)


def test_wrong_fix_without_the_finite_frame_sum_case_the_cancellation_stays_open(monkeypatch):
    # asked of an engine that holds no rule: the kernel's zero judgment alone. (The tangent engine holds the sum's
    # linearity rule since the delta object round and closes the goal by it, whatever the kernel reads.)
    import jacopy.proof.kernel.extensionality as ext
    from jacopy.proof.expansion import ExpansionEngine

    FR, CO, reg, _eng = _frame_world()
    x = Product(CO.field("a"), FR.field("a"))
    body = Sum(x, Product(Integer(-1), CO.field("a"), FR.field("a")))
    goal = IndexedSum(FrameIndex("a"), FR, body)
    assert prove(goal, Integer(0), engine=ExpansionEngine([], registry=reg), registry=reg).status == "CLOSED"
    monkeypatch.setattr(ext, "_finite_frame_sum", lambda e: False)
    assert prove(goal, Integer(0), engine=ExpansionEngine([], registry=reg), registry=reg).status == "RESIDUAL"


# ---- F M-1 / M-2 ----------------------------------------------------------


def _index_labels(e):
    return {v.key for v in free_vars(e) if v.sort == "index"}


def _algebroid():
    from jacopy.central.algebroid import algebroid, locality_projector
    from jacopy.packages.metric_affine.e_connection import e_connection

    E = algebroid("E", Bundle("E"), declare=("local", "regular"))
    return E, e_connection(E), Frame("e", bundle=E.bundle), locality_projector(E)


def test_the_modified_builders_never_capture_a_free_frame_index():
    from jacopy.packages.metric_affine import modified as M

    E, nabla, fr, P = _algebroid()
    v, w = E.sections("v w")
    es = fr.field("s")
    for e in (M.modified_torsion(E, nabla, fr, es, v), M.projected_curvature(E, nabla, fr, P, es, v, w),
              M.generalized_ricci_anomaly(E, nabla, fr, P, es, v, w)):
        assert "s" in _index_labels(e), e  # the caller's free s survives


def test_the_e_cartan_first_equation_closes_with_a_free_s():
    from jacopy.packages.metric_affine.e_cartan import prove_e_cartan_first

    E, nabla, fr, _ = _algebroid()
    reg = PropertyRegistry()
    assert prove_e_cartan_first(E, nabla, fr, "a", "s", "c", bound="t", registry=reg).status == "CLOSED"


def test_the_curvature_and_ricci_component_formulas_close_with_any_free_label():
    from jacopy.central.objects.connection import connection
    from jacopy.packages.metric_affine.frame_components import (
        curvature_component_formula,
        prove_curvature_components,
        prove_ricci_components,
    )

    nabla, fr, reg = connection(), Frame("e"), PropertyRegistry()
    assert "s" in _index_labels(curvature_component_formula(nabla, fr, "a", "s", "c", "d"))
    assert prove_curvature_components(nabla, fr, "a", "s", "c", "d", registry=reg).status == "CLOSED"
    assert prove_ricci_components(nabla, fr, "t", "d", registry=reg).status == "CLOSED"
    assert prove_ricci_components(nabla, fr, "s", "d", registry=reg).status == "CLOSED"


def test_the_tensoriality_of_the_modified_torsion_closes_on_e_s():
    from jacopy.packages.metric_affine import modified as M

    E, nabla, fr, _ = _algebroid()
    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    (v,) = E.sections("v")
    res = M.prove_modified_torsion_tensorial(E, nabla, fr, fr.field("s"), v, f, registry=reg)
    assert all(r.status == "CLOSED" for r in res), [r.status for r in res]


# --------------------------------------------------------------------------- #
# merge item (lanes D and T5): the product sort's repeated-factor zero asks   #
# THE definedness predicate of every factor it drops (K4X-D K-1)              #
# --------------------------------------------------------------------------- #


def test_a_repeated_odd_factor_does_not_drop_an_undefined_neighbour():
    from jacopy.algorithms.simplify import simplify
    from jacopy.central.objects import forms
    from jacopy.core.expr import Power

    reg = PropertyRegistry()
    (a,) = forms("a", degree=1)
    undefined = Power(Integer(0), Integer(-1))
    assert simplify(Product(undefined, a, a), registry=reg) != Integer(0)


def test_a_repeated_odd_factor_beside_a_defined_factor_is_zero():
    from jacopy.algorithms.simplify import simplify
    from jacopy.central.objects import forms

    reg = PropertyRegistry()
    (a,) = forms("a", degree=1)
    (b,) = forms("b", degree=2)
    assert simplify(Product(b, a, a), registry=reg) == Integer(0)
