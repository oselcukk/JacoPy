"""THE order judgment (K-SAG F25-6 lane O; lead decision 3 of F25G5).

One function answers "may two factors trade places, with which sign; may a
factor leave its slot": :func:`jacopy.central.calculus.scalars.order_judgment`
(and its one-factor half :func:`~jacopy.central.calculus.scalars.order_movable`).

* a factor whose declarations CONFLICT (a function, ``Graded(0)``, also
  declared ``NonCommuting`` / ``AntiCommuting``), anywhere in its tree, is
  never moved, never pulled, never gives a sign or a zero;
* ``NonCommuting`` on ONE side suffices to forbid the move;
* ``AntiCommuting`` gives ``-1`` only when both sides are consistently odd; a
  lone ``AntiCommuting`` factor commutes only past a partner shown even;
* an ℝ-constant commutes with everything; a hidden order declaration is never
  replaced by a default; powers of one base commute.

The table below runs each declaration class through every rewrite family
(sort, power merge, derivative, slot linearity, wedge) on the public prove
path; the AST ratchet lists every module that reads an order declaration
(two-way)."""
from __future__ import annotations

import ast
import pathlib

import pytest

import jacopy
from jacopy.central.calculus.scalars import order_judgment, order_movable, scalar_split
from jacopy.algebra.derivation import Act
from jacopy.central.objects import forms, functions, p_vectors, vector_fields
from jacopy.central.objects.interior import Interior
from jacopy.central.objects.multivector_interior import MultivectorInterior
from jacopy.central.tangent.exterior import d
from jacopy.central.tangent.tangent_expansion import tangent_engine
from jacopy.core.expr import Integer, Neg, Power, Product, Rational, Sum, Symbol
from jacopy.core.multi_eval import MultiEval
from jacopy.core.pairing import Pairing
from jacopy.core.properties import AntiCommuting, Graded, NonCommuting, Scalar
from jacopy.core.registry import PropertyRegistry
from jacopy.core.wedge import Wedge
from jacopy.proof.judgment import Commutes, Movable, Status, judge
from jacopy.proof.result import prove


def _inv(e):
    return Power(e, Integer(-1))


def _world():
    reg = PropertyRegistry()
    f, g, nc, h1, h2, q = functions("f g nc h1 h2 q", registry=reg)
    reg.declare(nc, NonCommuting())
    for s in (h1, h2, q):
        reg.declare(s, AntiCommuting())
    o1, o2 = Symbol("o1"), Symbol("o2")
    for o in (o1, o2):
        reg.declare(o, AntiCommuting())
        reg.declare(o, Graded(1))
    n = Symbol("n")
    reg.declare(n, NonCommuting())
    u = Symbol("u")  # AntiCommuting, no degree: the caller's own statement
    reg.declare(u, AntiCommuting())
    c = Symbol("c")
    reg.declare(c, Scalar())
    X, Y = vector_fields("X Y")
    a, b = forms("a b", degree=1)
    (w,) = forms("w", degree=2)
    return dict(reg=reg, f=f, g=g, nc=nc, h1=h1, h2=h2, q=q, o1=o1, o2=o2, u=u, n=n, c=c, X=X, Y=Y, a=a, b=b, w=w)


W = _world()
REG = W["reg"]
ENG = tangent_engine(registry=REG)


def _ev(*args):
    return MultiEval(W["w"], *args, slot_kind="vector")


# ---- the judgment itself ------------------------------------------------------------------------------------------

JUDGMENT_ROWS = [
    # (label, left, right, status, sign exponent parity or None)
    ("plain functions", W["f"], W["g"], Status.DEFINED, 0),
    ("function and 1-form", W["f"], W["a"], Status.DEFINED, 0),
    ("1-forms (Koszul)", W["a"], W["b"], Status.DEFINED, 1),
    ("odd AntiCommuting pair", W["o1"], W["o2"], Status.DEFINED, 1),
    ("odd AntiCommuting beside a function (shown even)", W["o1"], W["f"], Status.DEFINED, 0),
    # o1 is a graded value of odd degree (Graded(1)): its AntiCommuting says what THE degree law says, so the
    # typing signs it against a 1-form (K-SAG F26-KO S-1 (a), M-1: one degree source)
    ("odd-degree AntiCommuting value beside a 1-form (the degree law)", W["o1"], W["a"], Status.DEFINED, 1),
    # u has no degree: its AntiCommuting is the caller's statement, free only past a partner shown even
    ("ungraded AntiCommuting beside a 1-form (not shown even)", W["u"], W["a"], Status.UNRECOGNIZED, None),
    ("ungraded AntiCommuting beside a function (shown even)", W["u"], W["f"], Status.DEFINED, 0),
    ("conflicting AntiCommuting function beside a function", W["h1"], W["f"], Status.UNRECOGNIZED, None),
    ("conflicting AntiCommuting pair", W["h1"], W["h2"], Status.UNRECOGNIZED, None),
    ("conflicting AntiCommuting with itself: no sign", W["q"], W["q"], Status.DEFINED, 0),
    ("conflicting NonCommuting function", W["nc"], W["f"], Status.UNRECOGNIZED, None),
    ("NonCommuting on one side", W["f"], W["n"], Status.UNDEFINED, None),
    ("NonCommuting inside a power's base", W["f"], Power(W["n"], Integer(2)), Status.UNDEFINED, None),
    ("conflict inside a slot", W["f"], _ev(W["X"], Product(W["nc"], W["Y"])), Status.UNRECOGNIZED, None),
    ("conflict inside an application", W["f"], W["X"](W["nc"]), Status.UNRECOGNIZED, None),
    ("powers of one NonCommuting base", W["n"], _inv(W["n"]), Status.DEFINED, 0),
    ("powers of one conflicting base", W["nc"], _inv(W["nc"]), Status.DEFINED, 0),
    ("R-constant beside NonCommuting", W["c"], W["n"], Status.DEFINED, 0),
    ("vector field beside a function (composition)", W["X"], W["f"], Status.UNRECOGNIZED, None),
]


@pytest.mark.parametrize("label,left,right,status,parity", JUDGMENT_ROWS, ids=[r[0] for r in JUDGMENT_ROWS])
def test_order_judgment_table(label, left, right, status, parity):
    verdict, delta = order_judgment(left, right, REG)
    assert verdict.status is status, (label, verdict)
    assert verdict.status is not Status.CONDITIONAL
    if status is Status.DEFINED:
        assert delta.parity() == parity, (label, delta)
    else:
        assert delta is None


def test_hidden_order_declaration_is_never_replaced_by_a_default():
    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    k = Symbol("k")
    reg.declare(k, Graded(0))
    with reg.axioms([Scalar]):
        verdict, delta = order_judgment(f, k, reg)
        assert verdict.status is Status.UNRECOGNIZED and verdict.code == "order_hidden" and delta is None


def test_commutes_and_movable_requirements_read_the_judgment():
    assert judge(Commutes(W["f"], W["g"]), REG).status is Status.DEFINED
    assert judge(Commutes(W["a"], W["b"]), REG).status is Status.UNDEFINED  # they anticommute
    assert judge(Commutes(W["h1"], W["f"]), REG).code == "order_conflict"
    assert judge(Movable(W["f"]), REG).status is Status.DEFINED
    assert judge(Movable(W["c"]), REG).status is Status.DEFINED
    assert judge(Movable(W["nc"]), REG).code == "order_conflict"
    assert judge(Movable(W["n"]), REG).code == "order_forbidden"
    assert judge(Movable(Power(W["nc"], Integer(2))), REG).code == "order_conflict"
    assert order_movable(W["f"], None).status is Status.DEFINED


def test_scalar_split_never_pulls_a_conflicting_factor_leading_or_not():
    nc, X, Y, f = W["nc"], W["X"], W["Y"], W["f"]
    assert scalar_split(Product(nc, X), REG, passes=()) is None
    assert scalar_split(Product(nc, X), REG, passes=(), anywhere=True) is None
    assert scalar_split(Product(X, nc), REG, passes=(), anywhere=True) is None
    assert scalar_split(Product(f, X), REG, passes=()) == (f, X)
    assert scalar_split(Product(W["a"], f), REG, passes=(), anywhere=True) == (f, W["a"])


# ---- every rewrite family on the prove path -------------------------------------------------------------------------

def _p(lhs, rhs):
    return prove(lhs, rhs, engine=ENG, registry=REG).status


f, g, nc, h1, h2, q, o1, o2, n, c = (W[k] for k in ("f", "g", "nc", "h1", "h2", "q", "o1", "o2", "n", "c"))
X, Y, a, b, w = (W[k] for k in ("X", "Y", "a", "b", "w"))

(_P2,) = p_vectors("P2", degree=2)
_IP = MultivectorInterior.of(_P2, REG)

OPEN = [
    # sort
    ("sort: conflicting AntiCommuting square", Product(h1, h1), Integer(0)),
    ("sort: conflicting beside a function", Product(h1, f), Product(f, h1)),
    ("sort: conflicting beside its derivative", Product(h1, d(h1)), Product(d(h1), h1)),
    ("sort: conflicting beside a 1-form", Product(a, h1), Product(h1, a)),
    ("sort: conflicting NonCommuting beside a function", Product(nc, f), Product(f, nc)),
    ("sort: conflicting beside an evaluation", Product(nc, _ev(X, Y)), Product(_ev(X, Y), nc)),
    ("sort: a second conflicting square", Product(q, q), Integer(0)),
    # power merge
    ("merge across a conflicting factor", Product(f, nc, _inv(f)), nc),
    ("merge across a conflicting factor (left)", Product(_inv(f), nc, f), nc),
    ("merge across a conflicting pair", Product(h1, h2, _inv(h1)), h2),
    ("merge across a conflicting power", Product(f, Power(nc, Integer(2)), _inv(f)), Power(nc, Integer(2))),
    ("merge across a conflicting root", Product(f, Power(nc, Rational(1, 2)), _inv(f)), Power(nc, Rational(1, 2))),
    ("merge across a conflicting slot", Product(f, _ev(X, Product(nc, Y)), _inv(f)), _ev(X, Product(nc, Y))),
    ("merge across a conflicting head slot", Product(f, _ev(Product(nc, X), Y), _inv(f)), _ev(Product(nc, X), Y)),
    # derivative
    ("derivative of a conflicting square", d(Product(h1, h1)), Product(Integer(2), h1, d(h1))),
    ("derivative of a conflicting inverse", d(_inv(nc)), Neg(Product(Power(nc, Integer(-2)), d(nc)))),
    ("Leibniz past a conflicting factor", d(Product(h1, h2)), Sum(Product(d(h1), h2), Product(h1, d(h2)))),
    # a WRONG twin, not a lock of the guard: unguarded, Leibniz signs h1 by its Graded(0) degree (+), so it never
    # produces this odd sign (K1 M-1); the guards are locked by the row above and by test_ksag_f26o_d1
    ("Leibniz past a conflicting factor, odd sign", d(Product(h1, h2)),
     Sum(Product(d(h1), h2), Neg(Product(h1, d(h2))))),
    ("Leibniz of a conflicting square", d(Product(h1, h1)), Sum(Product(d(h1), h1), Product(h1, d(h1)))),
    # slot linearity
    ("slot: pull a conflicting factor", _ev(X, Product(nc, Y)), Product(nc, _ev(X, Y))),
    ("slot: pull a conflicting factor to the right", _ev(X, Product(nc, Y)), Product(_ev(X, Y), nc)),
    ("slot: pairing pull", Pairing(a, Product(nc, X)), Product(nc, Pairing(a, X))),
    # a function also declared AntiCommuting has no one degree: never pulled, not even when it leads (lead
    # decision A, correction round 2); the NonCommuting one leads in place (CLOSED below)
    ("interior: pull an ambiguous factor", Act(Interior(X), Product(h1, a)), Product(h1, Act(Interior(X), a))),
    ("head slot: pull an ambiguous factor", Pairing(Product(h1, a), X), Product(h1, Pairing(a, X))),
    ("C-linear operator: pull an ambiguous factor", Act(_IP, Product(h1, w)), Product(h1, Act(_IP, w))),
    # the vector slot is read behind the form (a(nc·X)): pulling nc out passes the form, a move
    ("interior vector slot: pull a NonCommuting factor past the form", Act(Interior(Product(nc, X)), a),
     Product(nc, Pairing(a, X))),
]

CLOSED = [
    ("sort: plain functions", Product(f, g), Product(g, f)),
    ("sort: function and 1-form", Product(f, a), Product(a, f)),
    ("sort: R-constant beside conflicting", Product(c, nc), Product(nc, c)),
    ("sort: odd AntiCommuting pair", Product(o1, o2), Neg(Product(o2, o1))),
    ("sort: odd AntiCommuting square", Product(o1, o1), Integer(0)),
    ("sort: 1-form square", Product(a, a), Integer(0)),
    ("merge: f*f^-1", Product(f, _inv(f)), Integer(1)),
    ("merge: one conflicting base", Product(nc, _inv(nc)), Integer(1)),
    ("slot: plain function", _ev(X, Product(f, Y)), Product(f, _ev(X, Y))),
    ("slot: plain function into the slot", Product(f, _ev(X, Y)), _ev(X, Product(f, Y))),
    ("slot: pairing pull of a plain function", Pairing(a, Product(f, X)), Product(f, Pairing(a, X))),
    ("wedge: 1-forms", Wedge(a, b), Neg(Wedge(b, a))),
    ("Leibniz: plain functions", d(Product(f, g)), Sum(Product(d(f), g), Product(f, d(g)))),
    ("Leibniz: graded sign over a wedge", d(Wedge(a, b)), Sum(Wedge(d(a), b), Neg(Wedge(a, d(b))))),
    ("C-linear operator: pull a plain function", Act(_IP, Product(f, w)), Product(f, Act(_IP, w))),
    ("interior: pull a plain function", Act(Interior(X), Product(f, a)), Product(f, Act(Interior(X), a))),
    # THE order-preserving pull (lead decision A, correction round 2): a LEADING function declared
    # NonCommuting is pulled out in place, nothing is passed (before the decision this was the OPEN row
    # "interior: pull a conflicting factor")
    ("interior: a leading NonCommuting function is pulled in place", Act(Interior(X), Product(nc, a)),
     Product(nc, Act(Interior(X), a))),
    ("head slot: a leading NonCommuting function is pulled in place", Pairing(Product(nc, a), X),
     Product(nc, Pairing(a, X))),
    # THE slot pull (MERGE-F26-OC fix round 2, item 3, KO r2 M-3): the multivector interior reads
    # ``ι_P w = ⟨w, P⟩``, the operand first: its leading NonCommuting function is pulled in place (before
    # the decision this was the OPEN row "C-linear operator: pull a conflicting factor")
    ("C-linear operator: a leading NonCommuting function is pulled in place", Act(_IP, Product(nc, w)),
     Product(nc, Act(_IP, w))),
]


@pytest.mark.parametrize("label,lhs,rhs", OPEN, ids=[r[0] for r in OPEN])
def test_conflicting_or_noncommuting_factor_is_never_moved(label, lhs, rhs):
    assert _p(lhs, rhs) == "RESIDUAL", label


@pytest.mark.parametrize("label,lhs,rhs", CLOSED, ids=[r[0] for r in CLOSED])
def test_correct_twins_stay_closed(label, lhs, rhs):
    assert _p(lhs, rhs) == "CLOSED", label


def test_conflicting_residual_names_the_conflict():
    r = prove(Product(h1, f), Product(f, h1), engine=ENG, registry=REG)
    assert r.status == "RESIDUAL" and "conflicting declarations" in r.reason


def test_two_spellings_of_one_inverse_read_alike():
    one = prove(_inv(Product(q, q)), Product(_inv(Product(q, q)), Integer(1)), engine=ENG, registry=REG).status
    two = prove(_inv(Power(q, Integer(2))), Product(_inv(Power(q, Integer(2))), Integer(1)), engine=ENG,
                registry=REG).status
    assert one == two


def test_oracle_has_no_model_of_an_order_declaration():
    pytest.importorskip("sympy")
    from jacopy.oracle import check_equal

    for lhs, rhs in ((Product(h1, f), Product(f, h1)), (Product(h1, d(h1)), Product(d(h1), h1)),
                     (d(Product(h1, h1)), Product(Integer(2), h1, d(h1)))):
        assert check_equal(lhs, rhs, registry=REG, samples=2, timeout=60).verdict == "UNSUPPORTED"
    assert check_equal(Product(f, g), Product(g, f), registry=REG, samples=2, timeout=60).verdict == "AGREE"


# ---- AST ratchet: who reads an order declaration -------------------------------------------------------------------

#: Every function of the library that reads a NonCommuting / AntiCommuting / GradedCommutative declaration
#: (a registry has / get / lookup / peek / lookup_all naming the class). Two-way: a new reader is an error
#: (route it through THE order judgment, or list it with a reason); a stale entry is an error.
ORDER_READERS = {
    ("central/calculus/scalars.py", "order_profile"): "THE order judgment's scan",
    ("central/calculus/scalars.py", "order_judgment"): "THE order judgment (the factor's own declarations, recorded)",
    ("central/calculus/scalars.py", "_record_order_reads"): "THE order judgment's record of what it relied on",
    ("central/calculus/scalars.py", "_order_by_typing"): "THE order judgment's typing step (GradedCommutative)",
    ("central/calculus/scalars.py", "declared_real_constant"):
        "the Scalar contract (an R-constant is no order question: NonCommuting / AntiCommuting deny constancy)",
    ("central/calculus/scalars.py", "is_real_constant"): "the Scalar contract's structural closure",
    ("central/calculus/scalars.py", "record_order_declarations"):
        "the raw reads a certificate records (extensionality.declared_noncommuting, plain_symbol); "
        "the answer is order_profile's",
    ("oracle/realize.py", "_declared_constant"): "the oracle's independent restatement of the Scalar contract",
    ("oracle/realize.py", "_compound_declared"): "the oracle: a declared compound has no model (UNSUPPORTED)",
    ("oracle/realize.py", "_symbol"): "the oracle: a declared symbol has no model (UNSUPPORTED)",
    ("central/calculus/scalars.py", "record_order_scan"):
        "the record of an ACCEPTED move: the raw reads of every node of the factor's tree (KS-8, F26-KO K-3); "
        "the answer is order_profile's",
    ("oracle/realize.py", "_order_unsupported"):
        "the oracle: a declared form / multivector / vector field has no model (UNSUPPORTED; F26-KO K-1)",
}

_ORDER_CLASSES = {"NonCommuting", "AntiCommuting", "GradedCommutative"}
_READS = {"has", "get", "lookup", "peek", "lookup_all"}


def _own_nodes(fn):
    """The nodes of ``fn``'s own body (nested functions and classes excluded)."""
    stack = list(fn.body)
    while stack:
        node = stack.pop()
        yield node
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue
        stack.extend(ast.iter_child_nodes(node))


def _order_readers():
    """``(module, function)`` pairs whose own body names an order class in an expression (not an import)
    and calls a registry read: a direct read (``has(x, NonCommuting)``) and a read in a loop over a
    tuple of classes are both found."""
    root = pathlib.Path(jacopy.__file__).parent
    found = set()
    for path in sorted(root.rglob("*.py")):
        rel = path.relative_to(root).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for fn in ast.walk(tree):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            names = reads = False
            for node in _own_nodes(fn):
                if isinstance(node, ast.Name) and node.id in _ORDER_CLASSES and isinstance(node.ctx, ast.Load):
                    names = True
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in _READS:
                    reads = True
            if names and reads:
                found.add((rel, fn.name))
    return found


def test_ratchet_every_order_reader_is_listed():
    found = _order_readers()
    unlisted = sorted(found - set(ORDER_READERS))
    stale = sorted(set(ORDER_READERS) - found)
    assert not unlisted, f"a new order-declaration reader (route it through order_judgment or list it): {unlisted}"
    assert not stale, f"stale ORDER_READERS entries: {stale}"
