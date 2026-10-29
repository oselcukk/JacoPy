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

REASONS = ("bare-symbol", "undeclared-structure")

ALLOWED_UNKNOWN = {
    '(x)a(s)': 'bare-symbol',
    '+(s)': 'bare-symbol',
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
    'D()(iX(b))': 'undeclared-structure',
    'D()(iX(h))': 'undeclared-structure',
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
    'D()(nX(mu))': 'undeclared-structure',
    'D()(nX(u))': 'undeclared-structure',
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
    from jacopy.core.expr import Power
    from jacopy.core.hodge import HodgeStar
    from jacopy.core.multi_eval import MultiEval
    from jacopy.core.pairing import Pairing
    from jacopy.core.symbolic_degree import Degree
    from jacopy.core.tensor_product import TensorProduct

    W = tt._world()
    f, X, Y, a, b, h, P, Q, T, g, u, mu = (W[k] for k in "f X Y a b h P Q T g u mu".split())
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
        ("interior on a tensor", Act(Interior(X), b), Act(Interior(X), T)),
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
