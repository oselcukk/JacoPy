"""Typing totality (K-SAG F25-T4): THE principle of 2026-10-29 -- when the inputs of a building block
have a type, its value has one. Every building block :func:`jacopy.central.objects.kind.kind_of`
recognises, applied to typed leaves (tests/_typing_totality.py), at depth 1 and 2, has a definite kind,
or ``mismatch`` when it is not well typed. ``unknown`` is allowed for two reasons only, each listed
here: a bare (undeclared) ``Symbol`` leaf, or a caller's structure that declares no output degree.
The list is two-way: an unlisted unknown and a stale entry are both red.

Every new typing has a correct twin that closes (``x - x = 0`` of a typed node) and a broken input
that does not (INVALID); a false identity with the new types never closes."""

from __future__ import annotations

import pytest

import _typing_totality as tt
from jacopy import prove
from jacopy.central.tangent.tangent_expansion import tangent_engine
from jacopy.core.expr import Integer, Neg, Sum

REASONS = ("bare-symbol", "undeclared-structure", "no-identity")

ALLOWED_UNKNOWN = {
    '(x)a(s)': 'bare-symbol',
    '*a(s)': 'bare-symbol',
    '*f(s)': 'bare-symbol',
    '*iX(s)': 'bare-symbol',
    '*u(s)': 'bare-symbol',
    '+(s)': 'bare-symbol',
    '+S(s)': 'bare-symbol',
    '+X(s)': 'bare-symbol',
    '+b(s)': 'bare-symbol',
    '+f(s)': 'bare-symbol',
    'D()(pe(s))': 'bare-symbol',
    'D()(s)': 'bare-symbol',
    'LE(s)': 'bare-symbol',
    'LX(s)': 'bare-symbol',
    'Lt(s)': 'bare-symbol',
    'Sum_i(s)': 'bare-symbol',
    'X()(s)': 'bare-symbol',
    '[,P]SN(s)': 'bare-symbol',
    '[X,](s)': 'bare-symbol',
    '[X,]c(s)': 'bare-symbol',
    '^a(s)': 'bare-symbol',
    'a*(s)': 'bare-symbol',
    'alt(s)': 'bare-symbol',
    'd(s)': 'bare-symbol',
    'dE(s)': 'bare-symbol',
    'dt(s)': 'bare-symbol',
    'ev1(s)': 'bare-symbol',
    'ev2(s)': 'bare-symbol',
    'f*(s)': 'bare-symbol',
    'flat(s)': 'bare-symbol',
    'iP(s)': 'bare-symbol',
    'iX(s)': 'bare-symbol',
    'iX*(s)': 'bare-symbol',
    'it(s)': 'bare-symbol',
    'nX(s)': 'bare-symbol',
    'neg(s)': 'bare-symbol',
    'pair(s)': 'bare-symbol',
    'pow2(s)': 'bare-symbol',
    'sharp(s)': 'bare-symbol',
    'star(s)': 'bare-symbol',
    'sym(s)': 'bare-symbol',
    'D()((x)a(P))': 'undeclared-structure',
    'D()((x)a(Q))': 'undeclared-structure',
    'D()((x)a(S))': 'undeclared-structure',
    'D()((x)a(T))': 'undeclared-structure',
    'D()((x)a(X))': 'undeclared-structure',
    'D()((x)a(a))': 'undeclared-structure',
    'D()((x)a(b))': 'undeclared-structure',
    'D()((x)a(f))': 'undeclared-structure',
    'D()((x)a(h))': 'undeclared-structure',
    'D()((x)a(u))': 'undeclared-structure',  # u ⊗ a is a valued form since K-SAG F25-5
    'D()(*a(P))': 'undeclared-structure',
    'D()(*a(Q))': 'undeclared-structure',
    'D()(*a(S))': 'undeclared-structure',
    'D()(*a(T))': 'undeclared-structure',
    'D()(*a(a))': 'undeclared-structure',
    'D()(*a(b))': 'undeclared-structure',
    'D()(*a(f))': 'undeclared-structure',
    'D()(*a(h))': 'undeclared-structure',
    'D()(*a(u))': 'undeclared-structure',
    'D()(*f(P))': 'undeclared-structure',
    'D()(*f(Q))': 'undeclared-structure',
    'D()(*f(S))': 'undeclared-structure',
    'D()(*f(T))': 'undeclared-structure',
    'D()(*f(X))': 'undeclared-structure',
    'D()(*f(a))': 'undeclared-structure',
    'D()(*f(b))': 'undeclared-structure',
    'D()(*f(h))': 'undeclared-structure',
    'D()(*f(mu))': 'undeclared-structure',
    'D()(*f(u))': 'undeclared-structure',
    'D()(*iX(X))': 'undeclared-structure',
    'D()(*iX(a))': 'undeclared-structure',
    'D()(*iX(b))': 'undeclared-structure',
    'D()(*iX(f))': 'undeclared-structure',
    'D()(*iX(h))': 'undeclared-structure',
    'D()(*iX(mu))': 'undeclared-structure',
    'D()(*u(a))': 'undeclared-structure',
    'D()(*u(b))': 'undeclared-structure',
    'D()(*u(f))': 'undeclared-structure',
    'D()(*u(h))': 'undeclared-structure',
    'D()(*u(mu))': 'undeclared-structure',
    'D()(+(P))': 'undeclared-structure',
    'D()(+(Q))': 'undeclared-structure',
    'D()(+(S))': 'undeclared-structure',
    'D()(+(T))': 'undeclared-structure',
    'D()(+(X))': 'undeclared-structure',
    'D()(+(a))': 'undeclared-structure',
    'D()(+(b))': 'undeclared-structure',
    'D()(+(h))': 'undeclared-structure',
    'D()(+(mu))': 'undeclared-structure',
    'D()(+(u))': 'undeclared-structure',
    'D()(+S(S))': 'undeclared-structure',
    'D()(+S(T))': 'undeclared-structure',
    'D()(+X(P))': 'undeclared-structure',
    'D()(+X(Q))': 'undeclared-structure',
    'D()(+X(X))': 'undeclared-structure',
    'D()(+X(f))': 'undeclared-structure',
    'D()(+b(a))': 'undeclared-structure',
    'D()(+b(b))': 'undeclared-structure',
    'D()(+b(f))': 'undeclared-structure',
    'D()(+b(h))': 'undeclared-structure',
    'D()(+f(P))': 'undeclared-structure',
    'D()(+f(Q))': 'undeclared-structure',
    'D()(+f(X))': 'undeclared-structure',
    'D()(+f(a))': 'undeclared-structure',
    'D()(+f(b))': 'undeclared-structure',
    'D()(+f(h))': 'undeclared-structure',
    'D()(+f(mu))': 'undeclared-structure',
    'D()(+f(u))': 'undeclared-structure',
    'D()(LE(mu))': 'undeclared-structure',
    'D()(LE(u))': 'undeclared-structure',
    'D()(LX(P))': 'undeclared-structure',
    'D()(LX(Q))': 'undeclared-structure',
    'D()(LX(S))': 'undeclared-structure',
    'D()(LX(T))': 'undeclared-structure',
    'D()(LX(X))': 'undeclared-structure',
    'D()(LX(a))': 'undeclared-structure',
    'D()(LX(b))': 'undeclared-structure',
    'D()(LX(h))': 'undeclared-structure',
    'D()(Lt(P))': 'undeclared-structure',
    'D()(Lt(Q))': 'undeclared-structure',
    'D()(Lt(X))': 'undeclared-structure',
    'D()(Lt(a))': 'undeclared-structure',
    'D()(P)': 'undeclared-structure',
    'D()(Q)': 'undeclared-structure',
    'D()(S)': 'undeclared-structure',
    'D()(Sum_i(P))': 'undeclared-structure',
    'D()(Sum_i(Q))': 'undeclared-structure',
    'D()(Sum_i(S))': 'undeclared-structure',
    'D()(Sum_i(T))': 'undeclared-structure',
    'D()(Sum_i(X))': 'undeclared-structure',
    'D()(Sum_i(a))': 'undeclared-structure',
    'D()(Sum_i(b))': 'undeclared-structure',
    'D()(Sum_i(h))': 'undeclared-structure',
    'D()(Sum_i(mu))': 'undeclared-structure',
    'D()(Sum_i(u))': 'undeclared-structure',
    'D()(T)': 'undeclared-structure',
    'D()(X)': 'undeclared-structure',
    'D()([,P]SN(P))': 'undeclared-structure',
    'D()([,P]SN(Q))': 'undeclared-structure',
    'D()([,P]SN(X))': 'undeclared-structure',
    'D()([,P]SN(f))': 'undeclared-structure',
    'D()([X,](X))': 'undeclared-structure',
    'D()([X,]c(X))': 'undeclared-structure',
    'D()([X,]c(f))': 'undeclared-structure',
    'D()(^a(a))': 'undeclared-structure',
    'D()(^a(b))': 'undeclared-structure',
    'D()(^a(f))': 'undeclared-structure',
    'D()(^a(h))': 'undeclared-structure',
    'D()(a)': 'undeclared-structure',
    'D()(a*(P))': 'undeclared-structure',
    'D()(a*(Q))': 'undeclared-structure',
    'D()(a*(S))': 'undeclared-structure',
    'D()(a*(T))': 'undeclared-structure',
    'D()(a*(X))': 'undeclared-structure',
    'D()(a*(a))': 'undeclared-structure',
    'D()(a*(b))': 'undeclared-structure',
    'D()(a*(f))': 'undeclared-structure',
    'D()(a*(h))': 'undeclared-structure',
    'D()(a*(u))': 'undeclared-structure',
    'D()(alt(P))': 'undeclared-structure',
    'D()(alt(Q))': 'undeclared-structure',
    'D()(alt(S))': 'undeclared-structure',
    'D()(alt(T))': 'undeclared-structure',
    'D()(alt(X))': 'undeclared-structure',
    'D()(alt(a))': 'undeclared-structure',
    'D()(alt(b))': 'undeclared-structure',
    'D()(alt(h))': 'undeclared-structure',
    'D()(alt(mu))': 'undeclared-structure',
    'D()(alt(u))': 'undeclared-structure',
    'D()(b)': 'undeclared-structure',
    'D()(d(a))': 'undeclared-structure',
    'D()(d(b))': 'undeclared-structure',
    'D()(d(f))': 'undeclared-structure',
    'D()(d(h))': 'undeclared-structure',
    'D()(dE(f))': 'undeclared-structure',
    'D()(dE(mu))': 'undeclared-structure',
    'D()(dt(P))': 'undeclared-structure',
    'D()(dt(Q))': 'undeclared-structure',
    'D()(dt(X))': 'undeclared-structure',
    'D()(dt(f))': 'undeclared-structure',
    'D()(ev1(S))': 'undeclared-structure',
    'D()(ev1(T))': 'undeclared-structure',
    'D()(ev1(b))': 'undeclared-structure',
    'D()(ev1(h))': 'undeclared-structure',
    'D()(ev2(h))': 'undeclared-structure',
    'D()(f*(P))': 'undeclared-structure',
    'D()(f*(Q))': 'undeclared-structure',
    'D()(f*(S))': 'undeclared-structure',
    'D()(f*(T))': 'undeclared-structure',
    'D()(f*(X))': 'undeclared-structure',
    'D()(f*(a))': 'undeclared-structure',
    'D()(f*(b))': 'undeclared-structure',
    'D()(f*(h))': 'undeclared-structure',
    'D()(f*(mu))': 'undeclared-structure',
    'D()(f*(u))': 'undeclared-structure',
    'D()(flat(X))': 'undeclared-structure',
    'D()(h)': 'undeclared-structure',
    'D()(iP(h))': 'undeclared-structure',
    'D()(iX(S))': 'undeclared-structure',
    'D()(iX(T))': 'undeclared-structure',
    'D()(iX(b))': 'undeclared-structure',
    'D()(iX(h))': 'undeclared-structure',
    'D()(iX*(X))': 'undeclared-structure',
    'D()(iX*(a))': 'undeclared-structure',
    'D()(iX*(b))': 'undeclared-structure',
    'D()(iX*(f))': 'undeclared-structure',
    'D()(iX*(h))': 'undeclared-structure',
    'D()(iX*(mu))': 'undeclared-structure',
    'D()(it(P))': 'undeclared-structure',
    'D()(it(Q))': 'undeclared-structure',
    'D()(mu)': 'undeclared-structure',
    'D()(nX(P))': 'undeclared-structure',
    'D()(nX(Q))': 'undeclared-structure',
    'D()(nX(S))': 'undeclared-structure',
    'D()(nX(T))': 'undeclared-structure',
    'D()(nX(X))': 'undeclared-structure',
    'D()(nX(a))': 'undeclared-structure',
    'D()(nX(b))': 'undeclared-structure',
    'D()(nX(h))': 'undeclared-structure',
    'D()(neg(P))': 'undeclared-structure',
    'D()(neg(Q))': 'undeclared-structure',
    'D()(neg(S))': 'undeclared-structure',
    'D()(neg(T))': 'undeclared-structure',
    'D()(neg(X))': 'undeclared-structure',
    'D()(neg(a))': 'undeclared-structure',
    'D()(neg(b))': 'undeclared-structure',
    'D()(neg(h))': 'undeclared-structure',
    'D()(neg(mu))': 'undeclared-structure',
    'D()(neg(u))': 'undeclared-structure',
    'D()(pair(h))': 'undeclared-structure',
    'D()(pe(S))': 'undeclared-structure',
    'D()(pe(b))': 'undeclared-structure',
    'D()(pow2(X))': 'undeclared-structure',
    'D()(pow2(a))': 'undeclared-structure',
    'D()(pow2(b))': 'undeclared-structure',
    'D()(pow2(h))': 'undeclared-structure',
    'D()(pow2(mu))': 'undeclared-structure',
    'D()(sharp(a))': 'undeclared-structure',
    'D()(star(a))': 'undeclared-structure',
    'D()(star(b))': 'undeclared-structure',
    'D()(star(f))': 'undeclared-structure',
    'D()(star(h))': 'undeclared-structure',
    'D()(sym(P))': 'undeclared-structure',
    'D()(sym(Q))': 'undeclared-structure',
    'D()(sym(S))': 'undeclared-structure',
    'D()(sym(T))': 'undeclared-structure',
    'D()(sym(X))': 'undeclared-structure',
    'D()(sym(a))': 'undeclared-structure',
    'D()(sym(b))': 'undeclared-structure',
    'D()(sym(h))': 'undeclared-structure',
    'D()(sym(mu))': 'undeclared-structure',
    'D()(sym(u))': 'undeclared-structure',
    'D()(u)': 'undeclared-structure',
    # a caller's undeclared operator on an element of T(M) of different signatures (X + a, S + f, ...):
    # typed since Oguzhan's decision of 2026-10-29 (K-SAG F25-4 T5)
    'D()(+S(P))': 'undeclared-structure',
    'D()(+S(Q))': 'undeclared-structure',
    'D()(+S(X))': 'undeclared-structure',
    'D()(+S(a))': 'undeclared-structure',
    'D()(+S(b))': 'undeclared-structure',
    'D()(+S(f))': 'undeclared-structure',
    'D()(+S(h))': 'undeclared-structure',
    'D()(+X(S))': 'undeclared-structure',
    'D()(+X(T))': 'undeclared-structure',
    'D()(+X(a))': 'undeclared-structure',
    'D()(+X(b))': 'undeclared-structure',
    'D()(+X(h))': 'undeclared-structure',
    'D()(+b(P))': 'undeclared-structure',
    'D()(+b(Q))': 'undeclared-structure',
    'D()(+b(S))': 'undeclared-structure',
    'D()(+b(T))': 'undeclared-structure',
    'D()(+b(X))': 'undeclared-structure',
    'D()(+f(S))': 'undeclared-structure',
    'D()(+f(T))': 'undeclared-structure',
}

def check(out, nodes, W, allowed=None):
    """``(unlisted, stale, wrong_reason, raised)`` of a sweep against the list."""
    allowed = ALLOWED_UNKNOWN if allowed is None else allowed
    unknown = {t for t, k in out.items() if k == "unknown"}
    unlisted = sorted(unknown - set(allowed))
    stale = sorted(set(allowed) - unknown)
    wrong = sorted(t for t in unknown & set(allowed) if tt.reason_of(nodes[t], W) != allowed[t])
    raised = sorted(t for t, k in out.items() if k.startswith("RAISE"))
    return unlisted, stale, wrong, raised


@pytest.fixture(scope="module")
def swept():
    nodes = {}
    out, W = tt.sweep(2, nodes)
    return out, nodes, W


def test_every_unknown_is_listed_with_its_reason_and_no_entry_is_stale(swept):
    out, nodes, W = swept
    unlisted, stale, wrong, raised = check(out, nodes, W)
    assert not unlisted, f"unknown without an allowed reason: {unlisted[:40]}"
    assert not stale, f"stale entries (now typed): {stale[:40]}"
    assert not wrong, f"listed under the wrong reason: {wrong[:40]}"
    assert not raised, f"kind_of raised: {raised[:40]}"
    assert all(r in REASONS for r in ALLOWED_UNKNOWN.values())


def test_the_sweep_reaches_every_building_block_at_depth_two(swept):
    out, nodes, W = swept
    names = [c for c, _ in tt.constructors(W)]
    depth1 = {f"{c}({nm})" for c in names for nm in W["leaves"]}
    seen = {c for c in names for t, k in out.items()
            if k != "refused" and t.startswith(c + "(") and t[len(c) + 1:-1] in depth1}
    assert set(names) <= seen, set(names) - seen
    assert len(out) > 10 * len(depth1)


def test_wrong_fix_an_unlisted_unknown_and_a_stale_entry_are_seen(swept):
    out, nodes, W = swept
    typed = next(t for t, k in out.items() if k == "form")
    out2 = dict(out)
    out2[typed] = "unknown"
    entry = next(iter(ALLOWED_UNKNOWN))
    out2[entry] = "function"
    unlisted, stale, _, _ = check(out2, nodes, W)
    assert unlisted == [typed] and stale == [entry]
    wrong = dict(ALLOWED_UNKNOWN)
    wrong[entry] = "undeclared-structure" if ALLOWED_UNKNOWN[entry] == "bare-symbol" else "bare-symbol"
    assert check(out, nodes, W, wrong)[2] == [entry]


# --------------------------------------------------------------------- #
# correct twins and broken inputs of the new typings                     #
# --------------------------------------------------------------------- #


def _nodes():
    from jacopy.algebra.commutator import Commutator
    from jacopy.algebra.derivation import Act
    from jacopy.central.objects.interior import Interior
    from jacopy.central.objects.multivector_interior import MultivectorInterior
    from jacopy.central.objects.musical import Flat, Sharp
    from jacopy.central.objects.partial_eval import PartialEval
    from jacopy.central.objects.tilde_interior import TildeInterior
    from jacopy.central.tangent.exterior import CARTAN_TM
    from jacopy.core.expr import Power, Product
    from jacopy.core.hodge import HodgeStar
    from jacopy.core.multi_eval import MultiEval
    from jacopy.core.pairing import Pairing
    from jacopy.core.symbolic_degree import Degree
    from jacopy.central.objects.tensor import Tensor
    from jacopy.core.tensor_product import TensorProduct

    W = tt._world()
    f, X, Y, a, b, h, P, Q, T, S, g, u, mu = (W[k] for k in "f X Y a b h P Q T S g u mu".split())
    tilde = W["tilde"]
    n = Degree.var("n")
    # (family, typed node, broken node)
    return W, [
        ("musical flat", Act(Flat(g), X), Act(Flat(g), f)),
        ("musical flat bundle", Act(Flat(g), X), Act(Flat(g), u)),
        ("musical sharp", Act(Sharp(P), a), Act(Sharp(P), X)),
        ("musical sharp symbolic", Act(Sharp(P), a), Act(Sharp(P), h)),
        ("hodge", HodgeStar(f, n, metric=g), HodgeStar(X, n, metric=g)),
        ("hodge bundle", HodgeStar(a, n, metric=g), HodgeStar(mu, n, metric=g)),
        ("interior on a vector", Act(Interior(X), b), Act(Interior(X), Y)),
        ("interior on a tensor", Act(Interior(X), S), Act(Interior(X), Tensor("V2", upper=2, lower=0))),
        ("multivector interior", Act(MultivectorInterior(P), b), Act(MultivectorInterior(P), Q)),
        ("mixed tensor evaluation", MultiEval(T, Y), MultiEval(T, f)),
        ("symbolic signature", TensorProduct(h, a), MultiEval(TensorProduct(h, a), f)),
        ("symbolic evaluation", MultiEval(h, Y), Act(X, MultiEval(h, Y))),
        ("symbolic pairing", Pairing(h, Y), Act(X, Pairing(h, Y))),
        ("partial evaluation", PartialEval(b, 2, {0: Y}), PartialEval(P, 2, {0: Y})),
        ("partial evaluation symbolic", PartialEval(b, 2, {0: Y}), PartialEval(h, 2, {0: Y})),
        ("commutator", Commutator(X, Y), Commutator(X, a)),
        ("product of values", Power(a, Integer(2)), Power(P, Integer(2))),
        ("tilde d", Act(tilde.d, f), Act(tilde.d, a)),
        ("tilde L", Act(tilde.lie(a), X), Act(tilde.lie(a), b)),
        ("tilde L symbolic", Act(tilde.lie(a), Q), Act(tilde.lie(a), h)),
        ("tilde interior symbolic", Act(TildeInterior(a), Q), Act(TildeInterior(a), h)),
        # Ω^p(M; E) and operators with form coefficients (Oğuzhan's rule of 2026-10-29)
        ("vector-valued form", Product(a, X), Product(X, a)),
        ("E-valued form", Product(a, b, u), Product(u, u)),
        ("valued form evaluation", MultiEval(Product(b, X), X, Y), MultiEval(Product(a, X), f)),
        ("valued form interior", Act(Interior(Y), Product(b, u)), Act(Flat(g), Product(a, X))),
        ("form-coefficient operator", Product(a, Interior(X)), Product(Interior(X), P)),
        ("undefined value product", Product(a, P), Product(X, u)),
        ("operator combination", Act(Sum(CARTAN_TM.lie(X), CARTAN_TM.lie(Y)), b),
         Act(Sum(CARTAN_TM.lie(X), Interior(X)), Y)),
        # inhomogeneous elements of Ω^•(M) / Λ^•TM (lead decision (A)): typed, of no single degree
        ("inhomogeneous form", Sum(a, b), Act(X, Sum(a, b))),
        ("inhomogeneous form d", Act(CARTAN_TM.d, Sum(f, a)), Pairing(Sum(a, b), Y)),
        ("inhomogeneous multivector", Sum(X, P), Act(Sharp(P), Sum(a, b))),
        # X + f in Λ^•TM; its APPLICATION is the operator (X + f)(g) = X(g) + f·g (one judgment)
        ("vector plus function", Sum(X, f), Act(Interior(X), Sum(X, f))),
        ("applied vector plus function", Act(Sum(X, f), f), Act(Sum(X, a), f)),
        # T + S in the tensor algebra T(M) = ⊕ T^{q,r}
        ("inhomogeneous tensor", Sum(T, S), Sum(T, u)),  # another bundle (T + a is in T(M): K-SAG F25-4 T5)
        ("inhomogeneous tensor evaluation", MultiEval(Sum(T, S), X), MultiEval(Sum(T, S), f)),
    ]


_FAMILIES = [fam for fam, _, _ in _nodes()[1]]


@pytest.mark.parametrize("i", range(len(_FAMILIES)), ids=_FAMILIES)
def test_correct_twin_closes_and_broken_input_is_invalid(i):
    from jacopy.central.objects.kind import kind_of

    W, rows = _nodes()
    fam, ok, bad = rows[i]
    reg = W["reg"]
    assert kind_of(ok, reg).known, (fam, kind_of(ok, reg))
    assert kind_of(bad, reg).kind == "mismatch", (fam, kind_of(bad, reg))
    eng = tangent_engine(registry=reg)
    res = prove(Sum(ok, Neg(ok)), Integer(0), engine=eng, registry=reg)
    assert res.status == "CLOSED", (fam, res.status, res.reason)
    res = prove(Sum(bad, Neg(bad)), Integer(0), engine=eng, registry=reg)
    assert res.status == "INVALID", (fam, res.status, res.reason)


def test_a_symbolic_slot_fit_names_its_equation():
    from jacopy.algebra.derivation import Act
    from jacopy.core.multi_eval import MultiEval

    W, _ = _nodes()
    X, Y, h, reg = W["X"], W["Y"], W["h"], W["reg"]
    res = prove(Act(X, MultiEval(h, Y)), Integer(0), engine=tangent_engine(registry=reg), registry=reg)
    assert res.status == "INVALID"
    assert "symbolic" in res.reason and "declare h with degree 1" in res.reason, res.reason


def test_false_identities_of_the_new_types_never_close():
    from jacopy.algebra.commutator import Commutator
    from jacopy.algebra.derivation import Act
    from jacopy.central.objects.musical import Flat
    from jacopy.core.multi_eval import MultiEval

    W, _ = _nodes()
    f, X, Y, h, T, g, reg, tilde = (W[k] for k in "f X Y h T g reg tilde".split())
    eng = tangent_engine(registry=reg)
    for lhs, rhs in (
        (Act(Flat(g), X), Act(Flat(g), Y)),
        (Act(tilde.d, f), Integer(0)),
        (Commutator(X, Y), Integer(0)),
        (MultiEval(T, Y), Y),
        (MultiEval(h, Y), Integer(0)),
    ):
        res = prove(lhs, rhs, engine=eng, registry=reg)
        assert res.status != "CLOSED", (lhs, rhs, res.status)


def test_a_caller_structure_without_an_output_degree_in_a_typed_slot_does_not_close():
    # a caller's operator that declares no output kind, applied to a 1-form, in the vector slot of a
    # pairing: the pairing cannot be typed -- RESIDUAL with a reason, never CLOSED (the D5 exemption is
    # gone, K-SAG F25-T4); the same structure outside any typed slot is free algebra and closes
    from jacopy.algebra.derivation import Act
    from jacopy.core.pairing import Pairing

    W, _ = _nodes()
    a, X, reg, D = W["a"], W["X"], W["reg"], W["UserOp"]()
    eng = tangent_engine(registry=reg)
    x = Pairing(Act(D, a), X)
    res = prove(Sum(x, Neg(x)), Integer(0), engine=eng, registry=reg)
    assert res.status == "RESIDUAL" and "declares no output kind" in res.reason, (res.status, res.reason)
    free = Act(D, a)
    assert prove(Sum(free, Neg(free)), Integer(0), engine=eng, registry=reg).status == "CLOSED"


def test_wrong_fix_an_undeclared_structure_counted_as_opaque_closes(monkeypatch):
    # decision D5 restored (an undeclared structure read as an opaque value): the goal above closes
    import jacopy.proof.result as result
    from jacopy.algebra.derivation import Act
    from jacopy.core.pairing import Pairing

    monkeypatch.setattr(result, "_undeclared_structure", lambda side, node: None)
    W, _ = _nodes()
    a, X, reg, D = W["a"], W["X"], W["reg"], W["UserOp"]()
    x = Pairing(Act(D, a), X)
    assert prove(Sum(x, Neg(x)), Integer(0), engine=tangent_engine(registry=reg), registry=reg).status == "CLOSED"


def test_the_interior_of_a_valued_form_contracts_its_form_part_only():
    # ι_Y(β ⊗ u) = ι_Y β ⊗ u in Ω(M; E): the value u is never contracted (the generic Leibniz split
    # produced the ill-typed ι_Y u, K-SAG F25-T4); the false spelling with ι_Y u is INVALID
    from jacopy.algebra.derivation import Act
    from jacopy.central.objects.interior import Interior
    from jacopy.core.expr import Product

    W, _ = _nodes()
    Y, b, u, reg = W["Y"], W["b"], W["u"], W["reg"]
    eng = tangent_engine(registry=reg)
    lhs = Act(Interior(Y), Product(b, u))
    assert prove(lhs, Product(Act(Interior(Y), b), u), engine=eng, registry=reg).status == "CLOSED"
    res = prove(lhs, Product(b, Act(Interior(Y), u)), engine=eng, registry=reg)
    assert res.status == "INVALID", res.status


def test_wrong_fix_the_generic_leibniz_split_contracts_the_value(monkeypatch):
    import importlib

    pr = importlib.import_module("jacopy.algorithms.product_rule")
    from jacopy.algebra.derivation import Act
    from jacopy.central.objects.interior import Interior
    from jacopy.core.expr import Product

    from jacopy.core.fields import edges

    W, _ = _nodes()
    Y, b, u, reg = W["Y"], W["b"], W["u"], W["reg"]
    lhs = Act(Interior(Y), Product(b, u))
    bad = Act(Interior(Y), u)

    def holds_bad(e):
        return e == bad or any(holds_bad(x) for x in edges(e))

    assert not holds_bad(pr.product_rule(lhs, reg))
    # the split switched off: the generic Leibniz split builds the ill-typed ι_Y u again
    monkeypatch.setattr(pr, "_valued_form_split", lambda op, prod, registry: None)
    assert holds_bad(pr.product_rule(lhs, reg))


_PATHS = ("prove", "search", "eas")


def _closed_on(lhs, rhs, eng, reg):
    from jacopy.proof.strategies import ExpandAndSimplify

    kwargs = {"prove": {}, "search": {"method": "search", "prefer": "shortest"}, "eas": {"method": ExpandAndSimplify()}}
    return [p for p in _PATHS if prove(lhs, rhs, engine=eng, registry=reg, **kwargs[p]).status == "CLOSED"]


@pytest.mark.parametrize("value", ["u", "P"])
def test_the_interior_of_a_form_times_a_valued_form_contracts_both_form_parts(value):
    """K-SAG F26-T fix round 5 (the swap / evaluation matrix): ``ι_Y(a·(c·u))`` for a 1-form ``a`` and an
    E-valued (or multivector-valued) 1-form ``c·u`` is ``ι_Y a·(c·u) − a·(ι_Y c·u)``: the nested valued form is
    no value, its form part is contracted too. The split that took ``c·u`` for the value dropped the second
    term, so ``ι_Y(a·(c·u)) = ι_Y((c·u)·a)`` closed while ``(c·u)·a = −a·(c·u)`` in Ω(M; E)."""
    from jacopy.algebra.derivation import Act
    from jacopy.central.objects import forms
    from jacopy.central.objects.interior import Interior
    from jacopy.core.expr import Product

    W, _ = _nodes()
    Y, a, reg = W["Y"], W["a"], W["reg"]
    (c,) = forms("c", degree=1)
    cu = Product(c, W[value])
    eng = tangent_engine(registry=reg)
    iY = Interior(Y)
    full = Sum(Product(Act(iY, a), cu), Neg(Product(a, Product(Act(iY, c), W[value]))))
    assert _closed_on(Act(iY, Product(a, cu)), full, eng, reg) == list(_PATHS)
    assert _closed_on(Act(iY, Product(a, cu)), Product(Act(iY, a), cu), eng, reg) == []
    assert _closed_on(Act(iY, Product(a, cu)), Neg(Act(iY, Product(cu, a))), eng, reg) == list(_PATHS)
    assert _closed_on(Act(iY, Product(a, cu)), Act(iY, Product(cu, a)), eng, reg) == []


def _tce():
    from jacopy.central.objects import PVector, forms, vector_fields
    from jacopy.central.objects.tensor import Tensor
    from jacopy.core.multi_eval import MultiEval
    from jacopy.core.registry import PropertyRegistry
    from jacopy.packages.generalized.r_twisted import TildeContractionAsEvalDefinition, r_term

    reg = PropertyRegistry()
    om, et = forms("ω η", degree=1)
    (B2,) = forms("β", degree=2)
    (U,) = vector_fields("U")
    v = r_term(PVector("R", degree=3), om, et)
    rule = TildeContractionAsEvalDefinition(reg)
    good = MultiEval(B2, U, v, alternating=True)
    bad = MultiEval(Tensor("g", upper=0, lower=2), U, v)
    return rule, good, bad


def test_the_tilde_contraction_rule_reads_a_form_head_only():
    # T2b L3 "TCE symmetric tensor head g(U, v)": β(Y…, v) → V(…, ι_{Y…} β) reads β as a form; a
    # symmetric tensor head is no such site (it fired and built ι_U(g), K-SAG F25-T4 open item 4)
    rule, good, bad = _tce()
    assert rule.matches(good)
    assert not rule.matches(bad)


def test_wrong_fix_the_tilde_contraction_rule_on_any_head(monkeypatch):
    from jacopy.central.objects import kind as K

    rule, good, bad = _tce()
    real = K.kind_of
    monkeypatch.setattr(K, "kind_of", lambda e, r=None: K.Kind("form", 2) if e is bad.head else real(e, r))
    assert rule.matches(bad)


def test_an_inhomogeneous_form_in_a_degree_slot_names_the_reason():
    from jacopy.algebra.derivation import Act
    from jacopy.core.expr import Sum as _Sum

    W, _ = _nodes()
    X, a, b, reg = W["X"], W["a"], W["b"], W["reg"]
    res = prove(Act(X, _Sum(a, b)), Integer(0), engine=tangent_engine(registry=reg), registry=reg)
    assert res.status == "INVALID" and "inhomogeneous" in res.reason, res.reason


def test_the_sharp_of_zero_is_the_zero_vector_field():
    # π♯(0) = 0: typed as the zero vector field (it was untyped and only the retired D5 exemption let
    # (d̃f)(0·w) = 0 close; K-SAG F25-T4 round 3, probe F25G2 K3 p1d)
    from jacopy.central.objects.kind import kind_of
    from jacopy.core.expr import Product
    from jacopy.core.multi_eval import MultiEval
    from jacopy.packages.poisson.tilde import d_tilde, tilde_engine

    W, _ = _nodes()
    f, b, reg, PS = W["f"], W["b"], W["reg"], W["PS"]
    k = kind_of(PS.sharp_vf(Integer(0)), reg)
    assert k.kind == "vector" and k.zero
    e = MultiEval(d_tilde(PS, f), Product(Integer(0), W["a"]), alternating=True, slot_kind="covector")
    assert prove(e, Integer(0), engine=tilde_engine(PS, registry=reg), registry=reg).status == "CLOSED"
    # THE single zero rule (K-SAG F25-5 Z, F25G4 G4-8): the typed zero 0·b of the 2-form b has b's type, so
    # it is no section (1-form) of the tilde calculus -- this test used to close it (the defect)
    e2 = MultiEval(d_tilde(PS, f), Product(Integer(0), b), alternating=True, slot_kind="covector")
    assert prove(e2, Integer(0), engine=tilde_engine(PS, registry=reg), registry=reg).status == "INVALID"
    # the broken input: a vector field in the tilde section slot
    bad = MultiEval(d_tilde(PS, f), W["X"], alternating=True, slot_kind="covector")
    assert prove(bad, Integer(0), engine=tilde_engine(PS, registry=reg), registry=reg).status == "INVALID"


def test_a_d_without_a_calculus_has_the_default_grading():
    # ExteriorDerivative(name, skew=True) built without a calculus: d of a p-form is a (p + 1)-form of its
    # bundle (it was opaque and only the retired D5 exemption let its evaluation through; probe F-review-5
    # skew_flag F1, which closes again with the caller assumption recorded); d of a vector is INVALID
    from jacopy.algebra.derivation import Act
    from jacopy.central.calculus.bracket_calculus import ExteriorDerivative
    from jacopy.central.objects.kind import kind_of

    W, _ = _nodes()
    reg, mu, X = W["reg"], W["mu"], W["X"]
    d = ExteriorDerivative("Cartan-free", name="d_free", skew=True)
    k = kind_of(Act(d, mu), reg)
    assert k.kind == "form" and k.concrete_degree == 2 and k.bundle == mu.bundle
    eng = tangent_engine(registry=reg)
    x = Act(d, mu)
    assert prove(Sum(x, Neg(x)), Integer(0), engine=eng, registry=reg).status == "CLOSED"
    bad = Act(d, X)
    assert prove(Sum(bad, Neg(bad)), Integer(0), engine=eng, registry=reg).status == "INVALID"


def test_the_application_of_a_vector_plus_a_function_is_the_operator():
    # (X + f)(g) = X(g) + f·g: the only operator reading of X + f, at its application (lead decision
    # 2026-10-29); the false (X + f)(g) = X(g) never closes
    from jacopy.algebra.derivation import Act
    from jacopy.central.objects import functions
    from jacopy.core.expr import Product
    from jacopy.core.expr import Sum as _Sum

    W, _ = _nodes()
    X, f, reg = W["X"], W["f"], W["reg"]
    (gg,) = functions("gg", registry=reg)
    eng = tangent_engine(registry=reg)
    lhs = Act(_Sum(X, f), gg)
    assert prove(lhs, _Sum(Act(X, gg), Product(f, gg)), engine=eng, registry=reg).status == "CLOSED"
    assert prove(lhs, Act(X, gg), engine=eng, registry=reg).status != "CLOSED"
    assert prove(_Sum(X, f), _Sum(f, X), engine=eng, registry=reg).status == "CLOSED"


def test_sums_across_different_spaces_stay_ill_typed():
    # different BUNDLES are different spaces (K-SAG F25-4 T5: X + a, T + a, T + X of one base are elements of
    # T(M) = ⊕ T^{q,r}, Oguzhan's decision of 2026-10-29 — test_sums_of_different_signatures_are_elements_of_tm)
    from jacopy.core.expr import Sum as _Sum

    W, _ = _nodes()
    X, a, T, u, mu, reg = W["X"], W["a"], W["T"], W["u"], W["mu"], W["reg"]
    from jacopy.central.objects.kind import kind_of

    for e in (_Sum(X, u), _Sum(T, u), _Sum(a, mu), _Sum(a, u)):
        assert kind_of(e, reg).kind == "mismatch", e


def test_sums_of_different_signatures_are_elements_of_tm():
    from jacopy.algebra.derivation import Act
    from jacopy.central.objects.interior import Interior
    from jacopy.central.objects.kind import kind_of
    from jacopy.core.expr import Sum as _Sum
    from jacopy.core.pairing import Pairing

    W, _ = _nodes()
    X, Y, a, b, T, S, f, reg = (W[n] for n in ("X", "Y", "a", "b", "T", "S", "f", "reg"))
    for e, parts in ((_Sum(X, a), {(1, 0), (0, 1)}), (_Sum(T, a), {(1, 1), (0, 1)}), (_Sum(T, X), {(1, 1), (1, 0)}),
                     (_Sum(X, _Sum(a, b)), {(1, 0), (0, 1), (0, 2)}), (_Sum(S, f), {(0, 2), (0, 0)})):
        k = kind_of(e, reg)
        assert k.kind == "tensor" and k.parts == frozenset(parts), (e, k)
    # a slot of ONE signature does not take it
    for e in (Act(Interior(_Sum(X, a)), b), Pairing(_Sum(X, a), Y), Act(_Sum(X, a), f)):
        assert kind_of(e, reg).kind == "mismatch", e


# --------------------------------------------------------------------- #
# Coverage, two-way (K-SAG F25-4 T5, F25G3 T1 K-2 / R-15)               #
# --------------------------------------------------------------------- #

#: dispatch names that are no node class of their own (abstract bases, a degree, an int)
NOT_A_NODE = {"Degree": "a degree, not an expression", "Derivation": "the abstract base of the operator atoms",
              "Expr": "the abstract base"}
#: library value_kind hooks the coverage leaves do not build, with the place that sweeps them
HOOKS_SWEPT_ELSEWHERE = {
    name: "a Bourbaki / twist quintet value: built from a package context (lane R), its typing is swept in "
          "tests/test_f25_3t_typing.py"
    for name in ("BD", "BDop", "BIota", "BLieR", "BLieRE", "BLieZ", "BMetric", "BSymbol", "BSymbolL", "ChiSec",
                 "PhiSec", "PsiInvSec", "PsiSec")
}


@pytest.fixture(scope="module")
def covered():
    nodes = {}
    out, W = tt.sweep(1, nodes, leaves=tt.coverage_leaves)
    return out, nodes, W


def _types(e, acc):
    from jacopy.core.fields import edges

    acc.add(type(e))
    for x in edges(e):
        if hasattr(x, "children"):
            _types(x, acc)


def test_every_dispatched_and_hooked_class_is_swept(covered):
    out, nodes, W = covered
    types = set()
    for n in nodes.values():
        _types(n, types)
    names, hooks = tt.dispatch_classes()
    seen = {t.__name__ for t in types}
    assert set(names) - seen == set(NOT_A_NODE), sorted(set(names) - seen)
    unswept = {h.__name__ for h in hooks if h not in types}
    assert unswept == set(HOOKS_SWEPT_ELSEWHERE), sorted(unswept ^ set(HOOKS_SWEPT_ELSEWHERE))


def test_the_coverage_leaves_are_typed_or_unknown_for_an_allowed_reason(covered):
    out, nodes, W = covered
    raised = sorted(t for t, k in out.items() if k.startswith("RAISE"))
    assert not raised, raised
    bad = sorted(t for t, k in out.items() if k == "unknown" and tt.reason_of(nodes[t], W) not in REASONS)
    assert not bad, bad
