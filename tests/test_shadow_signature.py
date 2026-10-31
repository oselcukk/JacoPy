"""Shadow typing of the interior products by declared signatures (pilot P2).

The signatures of :mod:`jacopy.central.objects.signature` are checked beside
the legacy ``kind_of`` branches on a fixed corpus (Interior and
MultivectorInterior x arguments of every family). The set of divergences is a
two-way ratchet: a new divergence and a vanished one are both red.
``EXPECTED_DIVERGENCES`` maps a corpus label to ``(legacy kind, shadow kind,
class)``; the class is ``legacy_gap`` (the legacy branch types an object the
lead decision leaves undefined), ``signature_error`` or ``inexpressible``
(the declaration language cannot state the legacy rule) or
``representation`` (the same value spelled by two kinds).
"""

from __future__ import annotations

import pytest

from jacopy.algebra.derivation import Act
from jacopy.central.algebroid import algebroid
from jacopy.central.objects import Bundle, forms, functions, p_vectors, tensors, vector_fields
from jacopy.central.objects.bundle import tangent_bundle
from jacopy.central.objects.interior import Interior
from jacopy.central.objects.kind import kind_of
from jacopy.central.objects.multivector_interior import MultivectorInterior
from jacopy.central.objects.signature import reset_shadow, shadow_log, shadow_stats, shadow_typing
from jacopy.central.tangent.lie_bracket import lie_bracket
from jacopy.core.expr import Integer, Neg, Product, Sum
from jacopy.core.registry import PropertyRegistry
from jacopy.core.symbolic_degree import Degree
from jacopy.packages.generalized.courant_axioms import CourantD


def corpus():
    """``[(label, expr, registry)]``: every operator of the corpus on every argument."""
    reg = PropertyRegistry()
    f, g = functions("f g", registry=reg)
    X, Y = vector_fields("X Y")
    (a,) = forms("a", degree=1)
    (w,) = forms("w", degree=2)
    (om,) = forms("om", degree=3)
    (h,) = forms("h", degree=Degree.var("k"))
    (P2,) = p_vectors("P2", degree=2)
    (Q,) = p_vectors("Q", degree=Degree.var("m"))
    (S02,) = tensors("S02", upper=0, lower=2)
    (T11,) = tensors("T11", upper=1, lower=1)
    (T20,) = tensors("T20", upper=2, lower=0)
    E = Bundle("E")
    EL = algebroid("E", E, declare=("lie",))
    (u,) = EL.sections("u")
    (mu,) = forms("mu", degree=1, bundle=E)
    TM3, TM2 = tangent_bundle(dim=3), tangent_bundle(dim=2)
    (X3,) = vector_fields("X3", bundle=TM3)
    (a2,) = forms("a2", degree=1, bundle=TM2)
    (w3,) = forms("w3", degree=2, bundle=TM3)
    zero = Integer(0)
    args = [
        ("0", zero), ("g", g), ("f-f", Sum(f, Neg(f))), ("a", a), ("w", w), ("om", om), ("h_k", h),
        ("0*w", Product(zero, w)), ("mu_E", mu), ("a2_TM2", a2), ("w3_TM3", w3),
        ("a*X", Product(a, X)), ("w*X", Product(w, X)), ("a*u_E", Product(a, u)),
        ("S02", S02), ("T11", T11), ("T20", T20), ("S02+T11", Sum(S02, T11)), ("T20+T11", Sum(T20, T11)),
        ("X", X), ("0*X", Product(zero, X)), ("[X,Y]", lie_bracket(X, Y)), ("u_E", u), ("P2", P2), ("Q_m", Q),
        ("i_Y", Interior(Y)), ("X*Y", Product(X, Y)),
    ]
    ops = [
        ("i_X", Interior(X)), ("i_0", Interior(zero)), ("i_0*X", Interior(Product(zero, X))),
        ("i_u", Interior(u)), ("i_X3", Interior(X3)), ("i_P2", Interior(P2)), ("i_f", Interior(f)),
        ("mv_f", MultivectorInterior.of(f, reg)), ("mv_0", MultivectorInterior.of(zero, reg)),
        ("mv_X", MultivectorInterior.of(X, reg)), ("mv_P2", MultivectorInterior.of(P2, reg)),
        ("mv_Q", MultivectorInterior.of(Q, reg)), ("mv_f-f", MultivectorInterior.of(Sum(f, Neg(f)), reg)),
        ("mv_0*P2", MultivectorInterior.of(Product(zero, P2), reg)), ("mv_X3", MultivectorInterior.of(X3, reg)),
        # found by the F25G5 probes: a bare-name section value (no bundle stated) and a 1-form as the operand
        ("i_Df", Interior(CourantD("C", f))), ("mv_a", MultivectorInterior.of(a, reg)),
    ]
    return [(f"{ol} {al}", Act(op, arg), reg) for ol, op in ops for al, arg in args]


def _kind(k):
    return k.kind + ("0" if k.zero else "")


#: the arguments outside Omega^*(M): the legacy 0-vector branch types iota_f x as f*x on them (G5-15)
_NON_FORMS = {
    "a*X": "valued_form", "w*X": "valued_form", "a*u_E": "valued_form", "S02": "tensor", "T11": "tensor",
    "T20": "tensor", "S02+T11": "tensor", "T20+T11": "tensor", "X": "vector", "0*X": "vector0",
    "[X,Y]": "vector", "u_E": "vector", "P2": "multivector", "Q_m": "multivector", "i_Y": "operator",
    "X*Y": "operator",
}


def _zeroed(kind):
    return kind if kind.endswith("0") else kind + "0"


#: label -> (legacy kind, shadow kind, class); the kind is ``kind`` + ``0`` for a zero
EXPECTED_DIVERGENCES = {
    # G5-15 (K3d S-1): iota^MV along a 0-vector f, along the numeral 0 and along f - f on a non-form; the lead
    # decision defines iota_P on Omega^* only, p = 0 included
    **{f"mv_f {arg}": (kind, "mismatch", "legacy_gap") for arg, kind in _NON_FORMS.items()},
    **{f"mv_f-f {arg}": (kind, "mismatch", "legacy_gap") for arg, kind in _NON_FORMS.items()},
    **{f"mv_0 {arg}": (_zeroed(kind), "mismatch", "legacy_gap") for arg, kind in _NON_FORMS.items()},
    # iota_f(0) for a 0-vector: the legacy product branch gives the function zero (degree 0), the p >= 1 branch
    # and the signature a form zero of an open degree; no verdict seen to depend on it
    "mv_f 0": ("function0", "form0", "representation"),
    "mv_0 0": ("function0", "form0", "representation"),
    "mv_f-f 0": ("function0", "form0", "representation"),
    # iota_0(0): the legacy zero direction is a TM vector by default, so the zero carries TM (the kinds agree, the
    # bundle differs); iota_0 of an E-form is typed by the form's bundle, and iota_0(0) + mu_E = mu_E is INVALID
    "i_0 0": ("form0", "form0", "legacy_gap"),
    # a bare-name section value (CourantD("C", f), no bundle stated) does not contract a TM form in the legacy
    # branch (is_section_valued, K3b S-4); the declaration language has no slot for "an unstated bundle of a
    # section value" and types the contraction
    "i_Df a": ("mismatch", "function", "inexpressible"),
    "i_Df w": ("mismatch", "form", "inexpressible"),
    "i_Df om": ("mismatch", "form", "inexpressible"),
    "i_Df h_k": ("mismatch", "form", "inexpressible"),
    "i_Df 0*w": ("mismatch", "form0", "inexpressible"),
    "i_Df a2_TM2": ("mismatch", "function", "inexpressible"),
    "i_Df w3_TM3": ("mismatch", "form", "inexpressible"),
    # iota^MV of a 1-form operand: the legacy dispatch is unknown on a function (a mismatch on every other known
    # argument), the signature a mismatch; kind_of returns a mismatch for both (the operator node is ill-typed)
    "mv_a g": ("unknown", "mismatch", "edge_masked:mismatch"),
    "mv_a f-f": ("unknown", "mismatch", "edge_masked:mismatch"),
}


def _divergences():
    found = {}
    for label, expr, reg in corpus():
        reset_shadow()
        with shadow_typing():
            legacy = kind_of(expr, reg)
        top = [e for e in shadow_log() if e["node"] == repr(expr)]
        assert shadow_stats()["raised"] == 0, (label, shadow_log())
        if top:
            # the logged legacy value is the dispatch value; kind_of may carry an edge's known error over it
            e = top[0]
            found[label] = (e["legacy"][0] + ("0" if e["legacy"][3] else ""),
                            e["shadow"][0] + ("0" if e["shadow"][3] else ""))
            if legacy.kind != e["legacy"][0]:
                found[label] += ("edge_masked:" + _kind(legacy),)
    return found


def test_shadow_divergences_are_the_expected_ones():
    found = _divergences()
    unexpected = {k: v for k, v in found.items() if k not in EXPECTED_DIVERGENCES}
    vanished = sorted(k for k in EXPECTED_DIVERGENCES if k not in found)
    def expected(k):
        legacy, shadow, cls = EXPECTED_DIVERGENCES[k]
        return (legacy, shadow) + ((cls,) if cls.startswith("edge_masked") else ())

    changed = {k: (found[k], expected(k)) for k in found if k in EXPECTED_DIVERGENCES and found[k] != expected(k)}
    assert not unexpected and not vanished and not changed, (unexpected, vanished, changed)


def test_g5_15_rows_diverge_and_their_true_twins_do_not():
    found = _divergences()
    for label in ("mv_f X", "mv_0 X"):
        assert label in found and found[label][1] == "mismatch", label
    for label in ("mv_f a", "mv_0 w", "i_X a", "i_X 0", "mv_P2 w", "mv_f g"):
        assert label not in found, label


@pytest.mark.parametrize("enabled", [False, True])
def test_shadow_never_changes_the_legacy_typing(enabled):
    items = corpus()
    with shadow_typing(False):
        off = [kind_of(expr, reg) for _label, expr, reg in items]
    reset_shadow()
    with shadow_typing(enabled):
        on = [kind_of(expr, reg) for _label, expr, reg in items]
    assert [(k, k.zero, k.any_degree) for k in on] == [(k, k.zero, k.any_degree) for k in off]
    if not enabled:
        assert shadow_stats() == {"agree": 0, "diverge": 0, "raised": 0} and shadow_log() == []
