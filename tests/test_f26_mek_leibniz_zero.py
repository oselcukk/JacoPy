"""K-SAG F26-MEK item 1 (MEK-1): "is the zero Leibniz term dropped?" has ONE judge.

The heterotic Bianchi check of the ECB review supplement (B09, ``[T*]``) stopped at
``⟨0·(t + ds∧dt), Y1⟩``. The chain: ``d(d(s)) → 0`` leaves ``ω = dt∧ds + t·0`` (THE typing,
``kind_of``: a 2-form); the Leibniz expansion of ``ι_W(2·ω)`` asked a SECOND judgment (the slot
typing of the zero judgment) whether ``ι_W(2)·ω`` is a zero, got "no" (``t·0`` and ``dt∧ds`` share no
slot) and kept ``0·ω``, a zero 2-form among 1-forms; the head-sum split then made it the stand-alone,
ill-typed ``⟨0·ω, Y1⟩`` that no later rule may absorb (K-SAG F25, T2a S6).

The fix: the Leibniz term is dropped exactly when THE typing calls the TERM a typed zero (the zero's type
is read where it stands), and a head sum is split only into evaluations THE typing calls typed. The
wrong twins (a zero of a wrong degree written in a slot) stay refused, and a node THE typing calls a
mismatch is never dropped by the Leibniz expansion.
"""
from __future__ import annotations

import pytest

from jacopy import interior, prove
from jacopy.algebra.derivation import Act
from jacopy.algorithms.product_rule import _expand_act, _zero_leibniz_term
from jacopy.central.calculus.bracket_calculus import HeadSumDefinition
from jacopy.central.objects.kind import kind_of
from jacopy.core.expr import Integer, Neg, Power, Product, Sum
from jacopy.core.multi_eval import MultiEval
from jacopy.core.pairing import Pairing
from jacopy.core.registry import PropertyRegistry
from jacopy.core.wedge import Wedge

I0 = Integer(0)
TWO = Integer(2)


@pytest.fixture(scope="module")
def ctx():
    from jacopy.central.algebroid import algebroid
    from jacopy.central.objects import Bundle, forms, functions, p_vectors, vector_fields
    from jacopy.central.tangent.exterior import d
    from jacopy.central.tangent.tangent_expansion import tangent_engine
    from jacopy.packages.poisson.nambu import nambu_engine, nambu_structure

    reg = PropertyRegistry()
    s, t, f = functions("s t f", registry=reg)
    W, X, Y = vector_fields("W X Y")
    a, b = forms("a b", degree=1)
    B, C = forms("B C", degree=2)
    (eta,) = forms("eta", degree=2)
    (P,) = p_vectors("P", degree=2)
    E = algebroid("E", Bundle("E"))
    (u,) = E.sections("u")
    (mu,) = forms("mu", degree=1, bundle=E.bundle)
    N = nambu_structure(p=2, declare=("fundamental-identity",))
    omega = Sum(Wedge(d(t), d(s)), Product(t, I0))  # what d(d(s)) -> 0 leaves of d(t·ds) + ...
    return dict(
        reg=reg, s=s, t=t, f=f, W=W, X=X, Y=Y, a=a, b=b, B=B, C=C, eta=eta, P=P, E=E, u=u, mu=mu, N=N,
        d=d, omega=omega, eng=tangent_engine(registry=reg), engN=nambu_engine(N, registry=reg),
    )


def _two_form_zeros(e, reg):
    """Every product or wedge below ``e`` that THE typing reads as a typed zero 2-form (``0·ω``,
    ``ι_W(f)·ω``): in the expansion of ``ι_W`` of a 2-form, a zero of the wrong degree."""
    out = []
    for n in e.walk():
        if type(n) in (Product, Wedge):
            k = kind_of(n, reg)
            if k.zero and k.kind == "form" and k.degree == 2:
                out.append(n)
    return out


# --------------------------------------------------------------------- #
# (ii) the Leibniz term: one question, THE typing of the term            #
# --------------------------------------------------------------------- #


def _drop_rows(c):
    """(label, operand x, dropped?) for the Leibniz term ``0·x``: dropped exactly when THE typing calls
    ``0·x`` a typed zero (x of a known type), kept when x is ill-typed, unknown or undefined."""
    t, s, a, b, B, X, Y, P, u, mu, f = (c[k] for k in ("t", "s", "a", "b", "B", "X", "Y", "P", "u", "mu", "f"))
    return [
        # the MEK-1 witness and its family: THE typing knows them, the second judgment did not
        ("dt^ds + t*0", c["omega"], True),
        ("2*(dt^ds + t*0)", Product(TWO, c["omega"]), True),
        ("a + t*0", Sum(a, Product(t, I0)), True),
        ("u + t*0", Sum(u, Product(t, I0)), True),
        ("B + t (inhomogeneous form)", Sum(B, t), True),
        ("X + P (inhomogeneous multivector)", Sum(X, P), True),
        ("X*Y (composition)", Product(X, Y), True),
        ("(f+s)^(-1) (a defined power)", Power(Sum(f, s), Integer(-1)), True),
        ("dt^ds", Wedge(c["d"](t), c["d"](s)), True),
        # the reverse direction: the second judgment called these typed, THE typing a mismatch
        ("X + u (TM beside E)", Sum(X, u), False),
        ("X + 0*u", Sum(X, Product(I0, u)), False),
        ("a + 0*mu_E", Sum(a, Product(I0, mu)), False),
        # ill-typed, undefined or unknown: kept by both
        ("<a, b>", Pairing(a, b), False),
        ("<0*B, X>", Pairing(Product(I0, B), X), False),
        ("0^(-1)", Power(I0, Integer(-1)), False),
        ("X(1)^(-1)", Power(Act(X, Integer(1)), Integer(-1)), False),
    ]


def test_the_drop_rows_are_complete(ctx):
    assert len(_drop_rows(ctx)) == 16


@pytest.mark.parametrize("i", range(16))
def test_the_leibniz_zero_term_is_dropped_exactly_when_the_typing_calls_it_a_zero(ctx, i):
    label, x, dropped = _drop_rows(ctx)[i]
    reg = ctx["reg"]
    assert _zero_leibniz_term([I0, x], 0, reg) is dropped, label
    # one judge: the answer IS THE typing's answer about the term
    k = kind_of(Product(I0, x), reg)
    assert (k.known and (k.zero or k.kind == "zero")) is dropped, label


def test_a_graded_zero_factor_is_judged_by_the_term_too(ctx):
    """``ι_X(f)`` (the zero of Ω^{-1}) beside ω: dropped; beside an E-form: an ill-typed term, kept."""
    reg, f, X, mu = (ctx[k] for k in ("reg", "f", "X", "mu"))
    iX = interior(X)
    assert _zero_leibniz_term([Act(iX, f), ctx["omega"]], 0, reg)
    assert not _zero_leibniz_term([Act(iX, f), Act(iX, mu)], 0, reg)


@pytest.mark.parametrize("coeff", ["2", "f"])
def test_the_leibniz_expansion_leaves_no_zero_of_a_wrong_degree(ctx, coeff):
    """``ι_W(c·ω) = c·ι_W ω`` for c = 2 and c = f: the term ``ι_W(c)·ω`` is the zero 1-form, dropped —
    never ``0·ω``, a zero 2-form among 1-forms (MEK-1, step 117 of the B09 chain)."""
    reg, W = ctx["reg"], ctx["W"]
    c = TWO if coeff == "2" else ctx["f"]
    out = _expand_act(interior(W), Product(c, ctx["omega"]), reg)
    assert not _two_form_zeros(out, reg), out


def test_the_wedge_leibniz_asks_the_same_question(ctx):
    """The wedge expansion (``_expand_wedge_leibniz``) reads the same judge: ``ι_W(t ∧ ω)`` drops
    ``ι_W(t) ∧ ω`` (``ι_W(t)`` the zero of Ω^{-1}) — never a zero 2-form beside the 1-form ``t·ι_W ω``."""
    reg, W, t = ctx["reg"], ctx["W"], ctx["t"]
    out = _expand_act(interior(W), Wedge(t, ctx["omega"]), reg)
    assert not _two_form_zeros(out, reg), out
    # the term ι_W(t) ∧ ω (an open-degree zero) is gone, not only re-spelled
    assert Wedge(Act(interior(W), t), ctx["omega"]) not in list(out.walk()), out


def test_a_mismatched_node_never_becomes_zero_by_the_leibniz_expansion(ctx):
    """THE typing's mismatch is never dropped by the expansion: the Leibniz term beside an ill-typed
    neighbour stays, so the node stays visible (and the prove gate reads it)."""
    reg, W, f, mu, X, u, a = (ctx[k] for k in ("reg", "W", "f", "mu", "X", "u", "a"))
    iW = interior(W)
    for e in (Act(iW, Product(f, mu)), Act(iW, Product(TWO, mu)), Act(iW, Product(f, Sum(X, u))),
              Act(iW, Product(TWO, Sum(a, Product(I0, mu)))), Act(iW, Product(f, Pairing(a, ctx["b"])))):
        assert not kind_of(e, reg).known, e
        out = _expand_act(e.op, e.arg, reg)
        assert out != I0, e
        assert not kind_of(out, reg).known, (e, out)


# --------------------------------------------------------------------- #
# the B09 reproducer (supplement B09 #15, its minimal form)              #
# --------------------------------------------------------------------- #


def test_the_b09_reproducer_normalizes_to_zero(ctx):
    """``⟨ι_W d(2·t·ds) − 2(W(t)·ds − W(s)·dt), Y1⟩ = 0`` (mathematically 0): the development tree left
    ``⟨0·(t + ds∧dt), Y1⟩`` (``ATLAS/makale-ek-kod/b09/min_repro.py``)."""
    from jacopy.packages.drinfeld.examples import _exc_engine
    from jacopy.packages.poisson.nambu import nambu_structure
    from jacopy.proof.normalize import normalize

    reg = PropertyRegistry()
    from jacopy.central.objects import functions, vector_fields
    from jacopy.central.tangent.exterior import d

    s, t = functions("s t", registry=reg)
    W, Y1 = vector_fields("W Y1")
    head = Sum(interior(W)(d(Product(TWO, Product(t, d(s))))),
               Neg(Product(TWO, Sum(Product(Act(W, t), d(s)), Neg(Product(Act(W, s), d(t)))))))
    nf = normalize(_exc_engine(nambu_structure(p=1), reg), Pairing(head, Y1), reg, rounds=8, inner_rounds=64,
                   max_steps=100000)
    assert nf.expr == I0, nf.expr


# --------------------------------------------------------------------- #
# (iii) the head-sum split: only into typed evaluations                  #
# --------------------------------------------------------------------- #


def test_a_typed_head_sum_is_not_split_into_ill_typed_evaluations(ctx):
    reg, a, B, Y = (ctx[k] for k in ("reg", "a", "B", "Y"))
    rule = HeadSumDefinition(reg)
    tolerated = Pairing(Sum(a, Product(I0, B)), Y)  # a zero 2-form beside a 1-form: THE typing, a 1-form head
    assert kind_of(tolerated, reg).known
    assert not rule.matches(tolerated)
    on_zero_slot = MultiEval(ctx["omega"], I0, Y)  # ω(0, Y): (t·0)(0, Y) would be a function on two vectors
    assert kind_of(on_zero_slot, reg).known
    assert not rule.matches(on_zero_slot)
    # the correct twins split as before
    assert rule.matches(Pairing(Sum(a, ctx["b"]), Y))
    assert rule.matches(MultiEval(Sum(B, ctx["C"]), ctx["X"], Y))


def test_a_tolerated_zero_summand_is_absorbed_before_the_split(ctx):
    from jacopy.proof.normalize import normalize

    reg, a, B, Y, eng = (ctx[k] for k in ("reg", "a", "B", "Y", "eng"))
    nf = normalize(eng, Pairing(Sum(a, Product(I0, B)), Y), reg, rounds=4, inner_rounds=16, max_steps=2000)
    assert nf.expr == Pairing(a, Y), nf.expr
    nf = normalize(eng, MultiEval(ctx["omega"], I0, Y), reg, rounds=4, inner_rounds=16, max_steps=2000)
    assert nf.expr == I0, nf.expr


# --------------------------------------------------------------------- #
# the wrong twins stay refused (K-SAG F25 T2a S6, F25-5 Z)               #
# --------------------------------------------------------------------- #


def test_the_wrong_degree_zero_twins_stay_refused(ctx):
    reg, eng, X, B, b, eta, N = (ctx[k] for k in ("reg", "eng", "X", "B", "b", "eta", "N"))
    d = ctx["d"]
    # ω(X, 0·β): the zero 1-form in a vector slot
    assert prove(MultiEval(B, X, Product(I0, b)), I0, engine=eng, registry=reg).status != "CLOSED"
    # Π(0·dη): a zero 3-form in the 2-form slot of a Nambu 3-vector's sharp
    assert prove(N.sharp_vf(Product(I0, d(eta))), I0, engine=ctx["engN"], registry=reg).status != "CLOSED"
    # ⟨0·B, X⟩: a zero 2-form paired with one vector
    assert prove(Pairing(Product(I0, B), X), I0, engine=eng, registry=reg).status != "CLOSED"


def test_an_undefined_coefficient_is_still_refused_by_the_gate(ctx):
    reg, eng, W, f = (ctx[k] for k in ("reg", "eng", "W", "f"))
    goal = Act(interior(W), Product(TWO, Power(Sum(f, Neg(f)), Integer(-1))))
    assert prove(goal, I0, engine=eng, registry=reg).status == "INVALID"
