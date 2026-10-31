"""The Power rewrite sites and their declared requirements (K-SAG F25-6
pilot P1, design sections 4.2 and 8.4; F25G5 G5-1, K3a K-4, K3c K-2, K2 K-1).

Three library functions build or dissolve a non-natural power — the canonical
form's power law ``(b^m)^n = b^(mn)``, its same-base merge ``b^m·b^n =
b^(m+n)`` and the product rule's ``D(b^e) = e·b^(e−1)·D(b)`` — and every one
of them DECLARES what it needs to THE central judgment
(:func:`jacopy.proof.judgment.admit`). Ratchet: a function of the algorithm,
calculus or proof layers that constructs a ``Power`` and is not listed in
:data:`POWER_REWRITE_SITES` is red; a listed one that no longer asks the
judgment is red too.
"""
from __future__ import annotations

import ast
import pathlib

import pytest

from jacopy.algebra.derivation import Act
from jacopy.core.expr import Integer, Neg, Power, Product, Rational, Sum, Symbol
from jacopy.core.properties import AntiCommuting, Graded, NonCommuting
from jacopy.core.registry import PropertyRegistry

ROOT = pathlib.Path(__import__("jacopy").__file__).parent

#: (file, qualified function): the Power-building library sites; each asks THE judgment (admit)
POWER_REWRITE_SITES = {
    ("algorithms/canonicalize.py", "_canon_power"),
    ("algorithms/canonicalize.py", "_zero_power_admitted"),
    ("algorithms/canonicalize.py", "_merge_scalar_powers.flush"),
    ("algorithms/product_rule.py", "_power_rule"),
}
#: sites that build a Power only as a PROBE for THE judgment (no rewrite): the typing judges a caller's
#: Power subclass as the library's power (decision (c): the typing is inherited)
POWER_PROBE_SITES = {("central/objects/kind.py", "_kind_of_power")}
#: layers the ratchet scans (the kernel's own judgment and the reader build probe powers: exempt)
SCANNED = ("algorithms/", "central/calculus/", "proof/", "central/objects/kind.py")
EXEMPT = ("proof/kernel/power_domain.py", "proof/judgment.py")


def _power_builders():
    found, asking = set(), set()
    for path in sorted(ROOT.rglob("*.py")):
        rel = str(path.relative_to(ROOT))
        if not rel.startswith(SCANNED) or rel in EXEMPT:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))

        def visit(node, q):
            if isinstance(node, ast.ClassDef):
                for c in node.body:
                    visit(c, q + node.name + ".")
                return
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                name = q + node.name
                own = list(_own_nodes(node))
                calls = {_call_name(n) for n in own if isinstance(n, ast.Call)}
                if calls & {"Power", "_Power"}:
                    found.add((rel, name))
                    if calls & {"admit", "_admit"}:
                        asking.add((rel, name))
                for c in node.body:
                    visit(c, name + ".")
                return
            for c in ast.iter_child_nodes(node):
                visit(c, q)

        for n in tree.body:
            visit(n, "")
    return found, asking


def _own_nodes(fn):
    stack = list(fn.body)
    while stack:
        n = stack.pop()
        yield n
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        stack.extend(ast.iter_child_nodes(n))


def _call_name(call):
    f = call.func
    return f.id if isinstance(f, ast.Name) else (f.attr if isinstance(f, ast.Attribute) else None)


def test_ratchet_every_power_building_site_is_listed_and_asks_the_judgment():
    found, asking = _power_builders()
    listed = POWER_REWRITE_SITES | POWER_PROBE_SITES
    assert found == listed, (sorted(found - listed), sorted(listed - found))
    assert asking == POWER_REWRITE_SITES, sorted(POWER_REWRITE_SITES ^ asking)


# ------------------------------------------------------------------ #
# behaviour                                                          #
# ------------------------------------------------------------------ #


def _env():
    from jacopy.central.objects import functions, vector_fields
    from jacopy.central.tangent.tangent_expansion import tangent_engine

    reg = PropertyRegistry()
    f, g, k = functions("f g k", registry=reg)
    (X,) = vector_fields("X")
    nc, ac = Symbol("nc"), Symbol("ac")
    for s in (nc, ac):
        reg.declare(s, Graded(0))
    reg.declare(nc, NonCommuting())
    reg.declare(ac, AntiCommuting())
    return dict(reg=reg, f=f, g=g, k=k, X=X, nc=nc, ac=ac, eng=tangent_engine(registry=reg))


def _prove(env, lhs, rhs):
    from jacopy.proof import prove

    res = prove(lhs, rhs, engine=env["eng"], registry=env["reg"])
    conds = sorted({a.name for a in res.requires if "is defined only" in a.name})
    return res.status, conds


def _has(conds, text) -> bool:
    return any(text in c for c in conds)


H = Rational(1, 2)


def test_power_law_folds_integer_and_odd_denominator_exponents_only():
    env = _env()
    f = env["f"]
    assert _prove(env, Power(Power(f, Integer(3)), Rational(1, 3)), f) == ("CLOSED", [])  # K3c K-2
    assert _prove(env, Power(Power(f, H), Integer(2)), f)[0] == "CLOSED"
    assert _prove(env, Power(Power(f, Integer(-1)), Integer(-1)), f)[0] == "CLOSED"
    status, conds = _prove(env, Power(Power(f, H), Integer(-2)), Power(f, Integer(-1)))
    assert status == "CLOSED" and any("≥ 0" in c for c in conds) and any("nonzero" in c for c in conds), conds
    # the even root of a power is |f|: never folded
    assert _prove(env, Power(Power(f, Integer(2)), H), f)[0] == "RESIDUAL"
    assert _prove(env, Power(Power(f, Integer(2)), Neg(H)), Power(f, Integer(-1)))[0] == "RESIDUAL"
    assert _prove(env, Power(Power(f, Rational(2, 3)), Rational(3, 2)), f)[0] == "RESIDUAL"
    assert _prove(env, Power(Power(f, Integer(-2)), H), Power(f, Integer(-1)))[0] == "RESIDUAL"


def test_numeral_powers_fold_by_the_reading():
    env = _env()
    assert _prove(env, Power(Integer(-8), Rational(1, 3)), Integer(-2)) == ("CLOSED", [])  # K3a K-4
    assert _prove(env, Power(Integer(2), Integer(-1)), Rational(1, 2)) == ("CLOSED", [])
    assert _prove(env, Power(Integer(-1), Rational(1, 3)), Integer(-1)) == ("CLOSED", [])
    assert _prove(env, Power(Rational(4, 9), Rational(3, 2)), Rational(8, 27)) == ("CLOSED", [])
    assert _prove(env, Power(Integer(0), Integer(-1)), Power(Integer(0), Integer(-1)))[0] == "INVALID"
    assert _prove(env, Power(Integer(-1), H), Power(Integer(-1), H))[0] == "INVALID"
    from jacopy.algorithms.canonicalize import canonicalize

    assert canonicalize(Power(Integer(2), H)) == Power(Integer(2), H)  # irrational: stays written
    assert canonicalize(Power(Integer(0), Integer(-1))) == Power(Integer(0), Integer(-1))


def test_same_base_merge_records_the_inputs_conditions():
    env = _env()
    f = env["f"]
    status, conds = _prove(env, Product(Power(f, H), Power(f, H)), f)
    assert status == "CLOSED" and len(conds) == 1 and _has(conds, "f ≥ 0 (a real root): (f**1/2)"), conds
    status, conds = _prove(env, Product(Power(f, Integer(-1)), f), Integer(1))
    assert status == "CLOSED" and len(conds) == 1 and _has(conds, "f is nonzero (invertible): (f**-1)"), conds
    status, conds = _prove(env, Product(Power(f, H), Power(f, Neg(H))), Integer(1))
    assert status == "CLOSED" and any("> 0" in c for c in conds), conds


@pytest.mark.parametrize("which", ["nc", "ac"])
def test_g5_1_the_merge_itself_refuses_to_pass_a_noncommuting_factor(which):
    """The merge (THE site of G5-1) keeps the run as written around a NonCommuting or AntiCommuting
    factor — for the natural base's regrouping too. (The sorter's own reading of a lone AntiCommuting
    factor is lane O's, G5-7: not asked here.)"""
    from jacopy.algorithms.canonicalize import _merge_scalar_powers
    from jacopy.proof.registry_facts import registry_context

    env = _env()
    f, g, s = env["f"], env["g"], env[which]
    inv = Power(f, Integer(-1))
    with registry_context(env["reg"]):
        for run in ([f, s, inv], [inv, s, f], [Power(f, Integer(2)), s, inv], [f, s, f, Power(g, Integer(-1))]):
            assert _merge_scalar_powers(run) == run, run
        assert _merge_scalar_powers([f, inv, s]) == [s]
        assert _merge_scalar_powers([f, g, inv]) == [g]  # a function in between: passed (recorded nothing new)


def test_g5_1_the_merge_does_not_pass_a_noncommuting_factor():
    """F25G5 K4 S-1 / K3c S-1: f·g·f^(−1) = g for a NonCommuting g closed; it must not."""
    env = _env()
    f, s = env["f"], env["nc"]
    inv = Power(f, Integer(-1))
    assert _prove(env, Product(f, s, inv), s)[0] == "RESIDUAL"
    assert _prove(env, Product(inv, s, f), s)[0] == "RESIDUAL"
    assert _prove(env, Product(Power(f, Integer(2)), s, inv), Product(f, s))[0] == "RESIDUAL"
    # the twin without the factor in between closes
    assert _prove(env, Product(f, inv, s), s)[0] == "CLOSED"
    # the same hole in the "untouched" regrouping of a natural base: f·s·f is not f·f·s
    assert _prove(env, Product(f, s, f, Power(env["g"], Integer(-1))), Product(f, f, s, Power(env["g"], Integer(-1))))[0] \
        == "RESIDUAL"


def test_g5_1_the_power_rule_needs_the_base_to_commute_with_its_derivative():
    env = _env()
    X, f, nc = env["X"], env["f"], env["nc"]
    assert _prove(env, Act(X, Power(f, Integer(-1))), Neg(Product(Power(f, Integer(-2)), Act(X, f))))[0] == "CLOSED"
    assert _prove(env, Act(X, Power(nc, Integer(-1))), Neg(Product(Power(nc, Integer(-2)), Act(X, nc))))[0] == "RESIDUAL"


def test_the_power_rule_records_the_lowered_powers_condition():
    """G5-3 (K2 S-2 / T1 K-4): X(√f) produces f^(−1/2); its condition f > 0 is the pass's hypothesis."""
    env = _env()
    X, f = env["X"], env["f"]
    r = Power(f, H)
    for lhs, rhs in ((Product(Act(X, r), r), Product(H, Act(X, f))),
                     (Product(Integer(2), r, Act(X, r)), Act(X, f)),
                     (Sum(Act(X, r), Neg(Act(X, r))), Integer(0)),
                     (Act(X, r), Product(H, Power(f, Neg(H)), Act(X, f)))):
        status, conds = _prove(env, lhs, rhs)
        assert status == "CLOSED" and any("f > 0" in c for c in conds), (lhs, status, conds)
    # the derivative of f^(3/2) needs f ≥ 0 only (lead decision Q2: f^(1/2) is defined there)
    status, conds = _prove(env, Act(X, Power(f, Rational(3, 2))), Product(Rational(3, 2), r, Act(X, f)))
    assert status == "CLOSED" and not any("> 0" in c for c in conds), conds
    # the derivative of f^(1/3) needs f ≠ 0 (f^(−2/3)); no sign condition (the odd root)
    status, conds = _prove(env, Act(X, Power(f, Rational(1, 3))),
                           Product(Rational(1, 3), Power(f, Rational(-2, 3)), Act(X, f)))
    assert status == "CLOSED" and len(conds) == 1 and _has(conds, "f is nonzero (invertible): (f**-2/3)"), conds


def test_k2_k1_the_root_of_a_library_zero():
    env = _env()
    X, f, k = env["X"], env["f"], env["k"]
    zero = Sum(f, Neg(f))
    assert _prove(env, Act(X, Power(zero, H)), Integer(0)) == ("CLOSED", [])
    assert _prove(env, Power(zero, H), Integer(0)) == ("CLOSED", [])
    status, conds = _prove(env, Power(zero, k), Integer(0))
    assert status == "CLOSED" and _has(conds, "k > 0: ((f + (-f))**k), a power of a zero"), conds
    assert all("k > 0" in c for c in conds), conds  # (the pass records 0^k's condition too: the same k > 0)
    # and the inverse of it stays INVALID, whatever the method produces
    assert _prove(env, Act(X, Power(zero, Neg(H))), Integer(0))[0] == "INVALID"


def test_x_to_the_zero_is_the_unit_of_a_typed_square():
    env = _env()
    X, f = env["X"], env["f"]
    assert _prove(env, Power(X, Integer(0)), Integer(1)) == ("CLOSED", [])
    assert _prove(env, Power(Sum(X, f), Integer(0)), Integer(1))[0] == "INVALID"  # (X + f)^0: no algebra
    assert _prove(env, Power(Power(Integer(0), Integer(-1)), Integer(0)), Integer(1))[0] == "INVALID"
