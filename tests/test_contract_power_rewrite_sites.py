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
from fractions import Fraction

import pytest

from jacopy.algebra.derivation import Act
from jacopy.core.expr import Integer, Neg, Power, Product, Rational, Sum, Symbol
from jacopy.core.properties import Graded, NonCommuting
from jacopy.core.registry import PropertyRegistry

ROOT = pathlib.Path(__import__("jacopy").__file__).parent

#: (file, qualified function): the Power-building library sites; each asks THE judgment (admit)
POWER_REWRITE_SITES = {
    ("algorithms/canonicalize.py", "_canon_power"),
    ("algorithms/canonicalize.py", "_zero_power_admitted"),
    ("algorithms/canonicalize.py", "_merge_scalar_powers.flush"),
    ("algorithms/product_rule.py", "_power_rule"),
    # the sign of a slot exchange leaves an integer power, (−x)^n = (−1)^n·x^n (K-SAG F26 round 10f)
    ("algorithms/normalize_alternating.py", "_exchange_sign_out"),
}
#: sites that build a Power only as a PROBE for THE judgment (no rewrite). Empty since the correction round:
#: the typing hands a caller's Power subclass to the judgment as it is (UNRECOGNIZED -> UNKNOWN, S-D)
POWER_PROBE_SITES: set = set()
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
    nc = Symbol("nc")
    reg.declare(nc, Graded(0))
    reg.declare(nc, NonCommuting())
    # (a function declared AntiCommuting — the former ``ac`` — is refused where it is declared since the
    # per-object AntiCommuting was removed, K-SAG F26-T AC step: test_contract_order_relations)
    return dict(reg=reg, f=f, g=g, k=k, X=X, nc=nc, eng=tangent_engine(registry=reg))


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
    # the law folds an inverse of a power too; the power is a compound base, so the goal closes only under the
    # recorded conditions: a RESIDUAL whose chain reaches the goal and names them (K-SAG F26-MEK item 5d)
    from jacopy.proof import prove

    for lhs, rhs in ((Power(Power(f, Integer(-1)), Integer(-1)), f),
                     (Power(Power(f, H), Integer(-2)), Power(f, Integer(-1)))):
        res = prove(lhs, rhs, engine=env["eng"], registry=env["reg"])
        assert res.status == "RESIDUAL" and res.closes_if, (lhs, res.status, res.reason)
    status, conds = _prove(env, Power(Power(f, H), Integer(-2)), Power(f, Integer(-1)))
    assert any("≥ 0" in c for c in conds) and any("nonzero" in c for c in conds), conds
    # the even root of a power is |f|: never folded
    assert _prove(env, Power(Power(f, Integer(2)), H), f)[0] == "RESIDUAL"
    assert _prove(env, Power(Power(f, Integer(2)), Neg(H)), Power(f, Integer(-1)))[0] == "RESIDUAL"
    assert _prove(env, Power(Power(f, Rational(2, 3)), Rational(3, 2)), f)[0] == "RESIDUAL"
    assert _prove(env, Power(Power(f, Integer(-2)), H), Power(f, Integer(-1)))[0] == "RESIDUAL"
    # ... and RESIDUAL because the chain does not reach the goal, not because it closes under a condition (item 5d)
    for lhs, rhs in ((Power(Power(f, Integer(2)), H), f), (Power(Power(f, Integer(2)), Neg(H)), Power(f, Integer(-1))),
                     (Power(Power(f, Rational(2, 3)), Rational(3, 2)), f),
                     (Power(Power(f, Integer(-2)), H), Power(f, Integer(-1)))):
        assert prove(lhs, rhs, engine=env["eng"], registry=env["reg"]).closes_if == (), lhs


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


@pytest.mark.parametrize("which", ["nc"])
def test_g5_1_the_merge_itself_refuses_to_pass_a_noncommuting_factor(which):
    """The merge (THE site of G5-1) keeps the run as written around a NonCommuting
    factor — for the natural base's regrouping too."""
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


def test_s_a_zero_to_a_zero_exponent_is_one_not_zero():
    """K1 S-1 = KP S-1 / M-1: ``0^(0·g) = 0`` closed (the normalizer read "defined" as "0"); it is ``0^0 = 1``."""
    from jacopy.algebra.derivation import Act
    from jacopy.algorithms.canonicalize import canonicalize
    from jacopy.central.objects import forms
    from jacopy.central.objects.interior import Interior
    from jacopy.proof.registry_facts import registry_context

    env = _env()
    f, g, k, X = env["f"], env["g"], env["k"], env["X"]
    (w,) = forms("w", degree=2)
    zero_exps = [Product(Integer(0), g), Sum(g, Neg(g)), Act(Interior(X), Act(Interior(X), w))]
    for e in zero_exps:
        for base in (Integer(0), Sum(f, Neg(f)), Product(Integer(0), f)):
            assert _prove(env, Power(base, e), Integer(1)) == ("CLOSED", []), (base, e)
            assert _prove(env, Power(base, e), Integer(0))[0] == "RESIDUAL", (base, e)
    assert _prove(env, Sum(Power(Integer(0), Product(Integer(0), k)), Integer(1)), Integer(2)) == ("CLOSED", [])
    assert _prove(env, Sum(Power(Integer(0), Product(Integer(0), k)), Integer(1)), Integer(1))[0] == "RESIDUAL"
    with registry_context(env["reg"]):
        assert canonicalize(Power(Integer(0), Product(Integer(0), g))) == Integer(1)
        assert canonicalize(Power(Integer(0), k)) == Integer(0)  # the value rule: k > 0 recorded


def test_k5_a_non_scalar_exponent_is_no_object_anywhere():
    """KP K-5: ``0^X`` folded to 0 and ``f^X`` was conditional: the exponent's type is asked."""
    from jacopy.algorithms.canonicalize import canonicalize
    from jacopy.central.objects import forms
    from jacopy.proof.judgment import FULL, Status
    from jacopy.proof.kernel.power_domain import power_domain
    from jacopy.proof.registry_facts import registry_context

    env = _env()
    f, X = env["f"], env["X"]
    (a,) = forms("a", degree=1)
    for p in (Power(Integer(0), X), Power(f, X), Power(f, a), Power(f, Product(Integer(0), X)), Power(X, Product(Integer(0), X))):
        v = power_domain(p, env["reg"], mode=FULL)
        assert v.status is Status.UNDEFINED and v.code == "nonscalar_exponent", (p, v)
        assert _prove(env, p, p)[0] == "INVALID", p
    with registry_context(env["reg"]):
        assert canonicalize(Power(Integer(0), X)) == Power(Integer(0), X)
    assert _prove(env, Power(Integer(0), X), Integer(0))[0] == "INVALID"


def test_s_c_a_hidden_noncommuting_symbol_is_never_passed():
    """KP S-3 (G5-1's remainder): the symbol hidden in a sum or an application; `_declared_noncommuting`
    reads the whole tree."""
    from jacopy.algebra.derivation import Act
    from jacopy.central.calculus.scalars import _declared_noncommuting

    env = _env()
    f, g, h, X, nc = env["f"], env["g"], env["f"], env["X"], env["nc"]
    (h,) = __import__("jacopy.central.objects", fromlist=["functions"]).functions("h", registry=env["reg"])
    for s in (nc,):
        assert _declared_noncommuting(Sum(f, s), env["reg"]) and _declared_noncommuting(Act(X, s), env["reg"])
        assert _declared_noncommuting(Power(Sum(f, s), Integer(-1)), env["reg"])
    assert not _declared_noncommuting(Sum(f, g), env["reg"]) and not _declared_noncommuting(Act(X, f), env["reg"])
    from jacopy.proof import prove

    inv = Power(Sum(f, nc), Integer(-1))
    for lhs, rhs in ((Product(inv, h, Sum(f, nc)), h), (Product(Sum(f, nc), h, inv), h),
                     (Product(f, Sum(nc, g), Power(f, Integer(-1))), Sum(nc, g)),
                     (Product(f, Act(X, nc), Power(f, Integer(-1))), Act(X, nc)),
                     (Act(X, inv), Neg(Product(Power(Sum(f, nc), Integer(-2)), Act(X, Sum(f, nc)))))):
        assert _prove(env, lhs, rhs)[0] == "RESIDUAL", lhs
        # never passed: the chain does not reach the goal (not a goal reached under a condition, item 5d)
        assert prove(lhs, rhs, engine=env["eng"], registry=env["reg"]).closes_if == (), lhs
    # the twins with a plain function in the way reach the goal; the compound base f + g closes only under its
    # recorded condition (K-SAG F26-MEK item 5d): a RESIDUAL naming it
    res = prove(Product(Power(Sum(f, g), Integer(-1)), h, Sum(f, g)), h, engine=env["eng"], registry=env["reg"])
    assert res.status == "RESIDUAL" and res.closes_if, (res.status, res.reason)


def test_k1_k1_the_power_rule_declares_the_lowered_power_itself():
    """K1 K-1: `_power_rule`'s own PowerDefined(b^(e−1)) requirement, locked at the pass level (independent of
    the kernel's step definedness): the product-rule step carries f > 0 for X(√f)."""
    from jacopy.algebra.derivation import Act
    from jacopy.proof import prove

    env = _env()
    X, f = env["X"], env["f"]
    res = prove(Act(X, Power(f, H)), Product(H, Power(f, Neg(H)), Act(X, f)), engine=env["eng"], registry=env["reg"])
    assert res.status == "CLOSED"
    pr = [s for s in res.chain.steps if s.rule == "product-rule"]
    assert pr and any("f > 0" in str(x) for x in pr[0].registry_facts), [str(x) for x in pr[0].registry_facts]
    # and the rule itself refuses when the lowered power is undefined: X((f−f)^(1/2)) does not produce (f−f)^(−1/2)
    res = prove(Act(X, Power(Sum(f, Neg(f)), H)), Integer(0), engine=env["eng"], registry=env["reg"])
    assert res.status == "CLOSED" and not any("(-1/2)" in s.after._repr_inner() for s in res.chain.steps)


def _full_zero_exponents(env):
    """Exponents that are no structural zero but THE library's normal form reduces to 0 (K1 R1-S1, KP S-r1)."""
    from jacopy.algebra.derivation import Act
    from jacopy.central.objects import forms
    from jacopy.central.objects.interior import Interior

    f, g, X = env["f"], env["g"], env["X"]
    (w,) = forms("w", degree=2)
    return [Act(Interior(X), Act(Interior(X), w)),
            Sum(Act(X, Product(f, g)), Neg(Product(f, Act(X, g))), Neg(Product(g, Act(X, f)))),
            Sum(Act(X, Power(f, Integer(2))), Neg(Product(Integer(2), f, Act(X, f))))]


@pytest.mark.parametrize("method", ["expand", "search"])
def test_s_alpha_no_conditional_fold_on_a_library_zero_exponent(method):
    """Correction round 2, S-α: ``0^e → 0`` closed with the record "e > 0" while THE library knows e = 0
    (``e = ι_Xι_X w``, ``X(f·g) − f·X(g) − g·X(f)``): the value rule asks Positive(e) in FULL mode and is
    refused; ``0^e = 1`` (0^0) closes without a record."""
    from jacopy.proof import prove

    env = _env()
    for e in _full_zero_exponents(env):
        res = prove(Power(Integer(0), e), Integer(0), engine=env["eng"], registry=env["reg"], method=method)
        assert res.status in ("RESIDUAL", "INVALID"), (e, method, res.status, res.reason)
        assert not any("> 0" in a.name for a in res.requires), [a.name for a in res.requires]
        res = prove(Power(Integer(0), e), Integer(1), engine=env["eng"], registry=env["reg"], method=method)
        assert res.status == "CLOSED" and not any("defined only" in a.name for a in res.requires), (e, method, res.status)
    # the structural-zero exponents of round 1 behave the same (0^(0·g) = 1)
    assert _prove(env, Power(Integer(0), Product(Integer(0), env["g"])), Integer(1)) == ("CLOSED", [])
    # a true symbol still folds with its record (K2 K-1: (f − f)^k = 0, k > 0), judged in FULL mode
    assert _prove(env, Power(Sum(env["f"], Neg(env["f"])), env["k"]), Integer(0))[0] == "CLOSED"


def test_rule_ii_a_refuted_record_never_closes():
    """Correction round 2, rule (ii): the kernel reads every recorded condition's subject in FULL mode; a
    refuted one (``e > 0`` of a zero exponent, ``b ≠ 0`` of a zero base) makes the result INVALID."""
    from jacopy.core.registry import track_reads
    from jacopy.core.trust import note_user_assumption
    from jacopy.proof import certify
    from jacopy.proof.chain import ProofChain
    from jacopy.proof.result import Goal, gate_declarations_step
    from jacopy.proof.step import ProofStep

    env = _env()
    f = env["f"]
    e = _full_zero_exponents(env)[1]
    p = Power(Integer(0), e)
    # a chain whose carried record a structural judge would have made: refuted in FULL
    with track_reads() as log:
        note_user_assumption(p, f"{e._repr_inner()} > 0: {p._repr_inner()}, a power of a zero, is defined only then")
    carrier = gate_declarations_step(p, log)
    res = certify(Goal(p, Integer(0)), ProofChain([carrier, ProofStep(p, Integer(0), rule="hand")]), registry=env["reg"])
    assert res.status == "INVALID" and "refuted" in res.reason, (res.status, res.reason)
    # the same with a zero base recorded nonzero
    zero = Sum(f, Neg(f))
    q = Power(zero, Integer(-1))
    with track_reads() as log:
        note_user_assumption(q, f"{zero._repr_inner()} is nonzero (invertible): {q._repr_inner()} is defined only then")
    carrier = gate_declarations_step(Product(q, zero), log)
    res = certify(Goal(Product(q, zero), Integer(1)),
                  ProofChain([carrier, ProofStep(Product(q, zero), Integer(1), rule="hand")]), registry=env["reg"])
    assert res.status == "INVALID", (res.status, res.reason)
    # a record THE library cannot refute stands (f is a free function): the kernel keeps the honest assumption
    with track_reads() as log:
        note_user_assumption(Power(f, Integer(-1)), "f is nonzero (invertible): (f**-1) is defined only then")
    carrier = gate_declarations_step(f, log)
    res = certify(Goal(f, f), ProofChain([carrier, ProofStep(f, f, rule="hand")]), registry=env["reg"])
    assert res.status != "INVALID"


def test_the_size_budget_refuses_without_hanging():
    """KP K-r1: huge powers / roots are UNRECOGNIZED (budget) in the reader, the judgment and the gate; a huge
    natural exponent is a named library error the gate reports as RESIDUAL; nothing hangs or overflows."""
    import time

    from jacopy.core.numeral import numeral_value
    from jacopy.errors import JacoPyValueError
    from jacopy.proof.judgment import FULL, Status
    from jacopy.proof.kernel.power_domain import power_domain

    env = _env()
    f = env["f"]
    big = [Power(Integer(2), Power(Integer(2), Integer(40))),
           Power(Sum(Integer(1), Rational(1, 10 ** 30)), Power(Integer(10), Integer(40))),
           Power(Integer(2), Rational(1, 1000001)), Power(Integer(2), Rational(10 ** 6, 3)),
           Power(Integer(2), Power(Integer(2), Integer(20)))]
    t0 = time.monotonic()
    for e in big:
        r = numeral_value(e)
        assert r.kind == "unevaluated" and r.why == "budget" and r.sign is None, (e, r)
        v = power_domain(Power(f, e), env["reg"], mode=FULL)
        assert v.status is Status.UNRECOGNIZED and v.code == "budget", (e, v)
        assert _prove(env, Power(f, e), Power(f, e))[0] == "RESIDUAL"
    assert numeral_value(Power(Power(Integer(2), H), Power(Integer(10), Integer(6)))).sign is None
    huge = Power(Sum(Power(Integer(2), Power(Integer(2), Integer(20))), f), Integer(-1))
    assert _prove(env, huge, huge)[0] == "RESIDUAL"
    assert time.monotonic() - t0 < 10
    # a huge natural exponent: a named error at the expansion, RESIDUAL at the gate
    with pytest.raises(JacoPyValueError):
        Power(f, Integer(5000)).natural_expansion()
    assert Power(f, Integer(4096)).natural_expansion() is not None
    assert _prove(env, Power(f, Power(Integer(2), Integer(20))), Power(f, Power(Integer(2), Integer(20))))[0] == "RESIDUAL"
    # within budget everything still reads
    assert numeral_value(Power(Integer(2), Integer(64))).value == 2 ** 64
    assert numeral_value(Power(Integer(-8), Rational(1, 3))).value == -2
    assert numeral_value(Power(Integer(2), Rational(1, 1000))).sign == 1
    assert numeral_value(Power(Integer(2), Rational(1, 1025))).why == "budget"


def test_k_r10_a_value_too_large_to_write_stays_a_power():
    """Correction round 3, KP K-r10: a value within the reading budget but beyond THE literal budget (checked on
    the bit length, before any conversion) is not materialized as a literal: canonicalize and its display never
    raise; within the literal budget the fold stays."""
    from jacopy.algorithms.canonicalize import canonicalize
    from jacopy.core.numeral import LITERAL_BITS, literal_fits

    big = Sum(Power(Integer(2), Integer(40000)), Neg(Power(Integer(16), Integer(10000))))
    for x in (big, Power(Integer(16), Integer(10000)), Power(Integer(2), Integer(LITERAL_BITS + 1))):
        assert len(repr(canonicalize(x))) < 200, x
    assert canonicalize(Power(Integer(2), Integer(64))) == Integer(2 ** 64)
    assert literal_fits(Fraction(2 ** (LITERAL_BITS - 1))) and not literal_fits(Fraction(2 ** (LITERAL_BITS + 1)))
    env = _env()
    assert _prove(env, Power(big, Integer(-1)), Power(big, Integer(-1)))[0] in ("RESIDUAL", "INVALID")


def _s_r3_env():
    env = _env()
    e = _full_zero_exponents(env)[1]  # X(f·g) − f·X(g) − g·X(f): THE library's normal form is 0
    return env, Power(Integer(0), e)


@pytest.mark.parametrize("method", ["expand", "search"])
def test_s_r3_no_condition_is_admitted_inside_the_zero_judgment(method):
    """Correction round 3, S-r3 / M-r2: inside THE zero judgment's own normal form there is no record target, so
    ``0^e → 0`` (Positive(e), CONDITIONAL there) is refused: ``0^e`` reads as ``1`` (e is a library zero). Then
    ``(0^e − 1)^(−1)`` is the inverse of a zero (never CLOSED, and never with an empty record), and
    ``(0^e)^(−1)`` is ``1^(−1)``: defined, ``= itself`` and ``= 1`` close."""
    from jacopy.proof import prove

    env, ze = _s_r3_env()
    bad = Power(Sum(ze, Integer(-1)), Integer(-1))
    res = prove(bad, bad, engine=env["eng"], registry=env["reg"], method=method)
    assert res.status in ("INVALID", "RESIDUAL"), (method, res.status, [a.name for a in res.requires])
    inv = Power(ze, Integer(-1))
    for rhs in (inv, Integer(1)):
        res = prove(inv, rhs, engine=env["eng"], registry=env["reg"], method=method)
        assert res.status == "CLOSED", (method, rhs, res.status, res.reason)
        assert not any("> 0" in a.name or "nonzero" in a.name for a in res.requires), [a.name for a in res.requires]


def _own_definedness_bases(env):
    """Bases THE zero judgment reads as 0 only through a written power's own definedness condition."""
    f = env["f"]
    return [Sum(Product(f, Power(f, Integer(-1))), Integer(-1)),
            Sum(Product(Power(f, H), Power(f, H)), Neg(f)),
            Sum(Power(Power(f, H), Integer(2)), Neg(f))]


@pytest.mark.parametrize("method", ["expand", "search"])
def test_s_r3_a_written_powers_own_definedness_is_still_read(method):
    """Correction round 3 (lead decision A): without a record target the judgment still admits the definedness
    of a power WRITTEN in the rewritten expression — the object's own condition — so the zero judgment reads
    ``f·f^(−1) − 1``, ``f^(1/2)·f^(1/2) − f`` and ``(f^(1/2))^2 − f`` as 0 on their domain: their inverses are
    INVALID (no false "nonzero" record)."""
    from jacopy.proof import prove

    env = _env()
    for b in _own_definedness_bases(env):
        inv = Power(b, Integer(-1))
        res = prove(inv, inv, engine=env["eng"], registry=env["reg"], method=method)
        assert res.status == "INVALID", (b, method, res.status, [a.name for a in res.requires])


@pytest.mark.parametrize("path", ["prove", "certify"])
def test_s_r3_every_condition_admitted_without_a_record_target_is_in_the_requires(path, monkeypatch):
    """Lead decision A, the lock: every PowerDefined admitted without a record target (the object's own
    definedness) shows up as a recorded condition in the CLOSED result's ``requires`` — on the gate path
    (``prove``) and on the kernel's step path (``certify`` of the same chain)."""
    from jacopy.proof import certify, prove
    from jacopy.proof import judgment as J
    from jacopy.proof.judgment import FULL, Status
    from jacopy.proof.kernel.power_domain import power_domain
    from jacopy.proof.result import Goal

    env = _env()
    admitted = []
    real = J._own_definedness

    def spy(req, within):
        ok = real(req, within)
        if ok:
            admitted.append(req.power)
        return ok

    monkeypatch.setattr(J, "_own_definedness", spy)
    f = env["f"]
    goals = [(Power(Integer(0), b), Integer(1)) for b in _own_definedness_bases(env)]
    goals.append((Power(Sum(Product(f, Power(f, Integer(-1))), Integer(1)), Integer(-1)), Rational(1, 2)))
    seen = 0
    for lhs, rhs in goals:
        admitted.clear()
        res = prove(lhs, rhs, engine=env["eng"], registry=env["reg"], method="search")
        assert res.status == "CLOSED", (lhs, res.status, res.reason)
        if path == "certify":
            res = certify(Goal(lhs, rhs), res.chain, registry=env["reg"])
            assert res.status == "CLOSED", (lhs, res.status, res.reason)
        names = [a.name for a in res.requires]
        for p in set(admitted):
            v = power_domain(p, env["reg"], mode=FULL)
            if v.status is Status.CONDITIONAL:
                seen += 1
                assert any(v.condition in n for n in names), (lhs, p, v.condition, names)
    assert seen, "no condition was admitted without a record target: the lock tests nothing"


def test_s_r3_the_proof_path_records_every_admitted_condition(monkeypatch):
    """Correction round 3 (lead decision on the bare API): inside prove / show_equal / certify every condition a
    rewrite admits is noted into an open reads log (it becomes a step's hypothesis), or is the object's own
    definedness inside THE zero judgment's normalization (``_IN_ZERO_JUDGMENT``). No other door: a condition
    noted with no log open would be a dropped requirement."""
    from jacopy.algebra.derivation import Act
    from jacopy.core import registry as _registry
    from jacopy.core import trust
    from jacopy.proof import certify, prove, show_equal
    from jacopy.proof import result as R
    from jacopy.proof.result import Goal
    from jacopy.proof.verifier import ProofFailure

    env = _env()
    f, k, X = env["f"], env["k"], env["X"]
    real = trust.note_user_assumption
    noted, dropped = [], []

    def spy(subject, statement):
        import sys

        caller = sys._getframe(1).f_code
        if caller.co_name == "admit" and caller.co_filename.endswith("judgment.py"):  # a rewrite's admission
            noted.append(statement)
            if not R._IN_ZERO_JUDGMENT.get() and not getattr(_registry._READS, "stack", None):
                dropped.append(statement)
        return real(subject, statement)

    monkeypatch.setattr(trust, "note_user_assumption", spy)
    goals = [(Product(Act(X, Power(f, H)), Power(f, H)), Product(H, Act(X, f))),
             (Act(X, Power(f, H)), Product(H, Power(f, Neg(H)), Act(X, f))),
             (Power(Sum(f, Neg(f)), k), Integer(0)),
             (Product(Power(f, Integer(-1)), f), Integer(1)),
             (Power(Integer(0), Sum(Product(f, Power(f, Integer(-1))), Integer(-1))), Integer(1))]
    for lhs, rhs in goals:
        res = prove(lhs, rhs, engine=env["eng"], registry=env["reg"])
        assert res.status == "CLOSED", (lhs, res.status, res.reason)
        certify(Goal(lhs, rhs), res.chain, registry=env["reg"])
        try:
            show_equal(lhs, rhs, registry=env["reg"], engine=env["eng"])
        except ProofFailure:
            pass
    assert noted, "no condition was admitted: the lock tests nothing"
    assert not dropped, dropped


def _domain_preserving_bases(env):
    """Bases that are 0 wherever defined, read as 0 only through the domain-preserving power law
    ``(b^m)^n = b^(mn)``: the created power's definedness follows from the written one's (S-r4)."""
    f = env["f"]
    third = Rational(1, 3)
    return [Sum(Power(Power(f, H), Integer(-2)), Neg(Power(f, Integer(-1)))),
            Sum(Power(Power(f, H), Integer(-1)), Neg(Power(f, Neg(H)))),
            Sum(Power(Power(f, Neg(H)), Integer(2)), Neg(Power(f, Integer(-1)))),
            Sum(Power(Power(f, third), Integer(-3)), Neg(Power(f, Integer(-1))))]


@pytest.mark.parametrize("method", ["expand", "search", "show_equal"])
def test_s_r4_a_domain_preserving_power_law_is_read_inside_the_zero_judgment(method):
    """Correction round 4 (S-r4): inside THE zero judgment ``(b^m)^n = b^(mn)`` folds although the power it
    creates is not written — the law declares the result's definedness ``implied_by`` the written power — so
    ``((f^(1/2))^(−2) − f^(−1))^(−1)`` and its family are INVALID on every path (no "base nonzero" record)."""
    from jacopy.proof import prove
    from jacopy.proof.verifier import ProofFailure, show_equal

    env = _env()
    for b in _domain_preserving_bases(env):
        inv = Power(b, Integer(-1))
        if method == "show_equal":
            with pytest.raises(ProofFailure) as err:
                show_equal(inv, inv, engine=env["eng"], registry=env["reg"])
            assert str(err.value).startswith("INVALID"), (b, str(err.value)[:120])
            continue
        res = prove(inv, inv, engine=env["eng"], registry=env["reg"], method=method)
        assert res.status == "INVALID", (b, method, res.status, [a.name for a in res.requires])


def test_k_r20_the_public_canonical_form_and_the_zero_judgment_read_one_value():
    """KP K-r20: the bare ``canonicalize`` (lead decision B) and THE zero judgment fold the same power law, so both
    read the S-r4 bases as 0."""
    from jacopy.algorithms.canonicalize import canonicalize
    from jacopy.proof.registry_facts import registry_context
    from jacopy.proof.result import library_reading

    env = _env()
    for b in _domain_preserving_bases(env):
        with registry_context(env["reg"]):
            bare = canonicalize(b)
        assert bare == Integer(0), (b, bare)
        r = library_reading(b, env["reg"])
        assert r.kind == "exact" and r.value == 0, (b, r)


@pytest.mark.parametrize("path", ["prove", "certify"])
def test_s_r4_every_implied_definedness_rests_on_a_recorded_input_condition(path, monkeypatch):
    """Lead decision (round 4), the lock: a created power admitted because its definedness is implied by a written
    power rests on that input's condition, and the input's condition shows up in the CLOSED result's ``requires``
    (the gate and the step definedness record it) — on the gate path and on the kernel's step path."""
    from jacopy.proof import certify, prove
    from jacopy.proof import judgment as J
    from jacopy.proof.judgment import FULL, Status
    from jacopy.proof.kernel.power_domain import power_domain
    from jacopy.proof.result import Goal

    env = _env()
    inputs = []
    real = J._implied_definedness

    def spy(req, within, registry, site):
        ok = real(req, within, registry, site)
        if ok:
            inputs.append(req.implied_by)
        return ok

    monkeypatch.setattr(J, "_implied_definedness", spy)
    seen = 0
    for b in _domain_preserving_bases(env):
        lhs, rhs = Power(Integer(0), b), Integer(1)
        inputs.clear()
        # the chain reaches the goal: CLOSED, or — when an input inverts a compound base such as f^(1/2) — a
        # RESIDUAL that closes under its recorded conditions (K-SAG F26-MEK item 5d); requires holds them either way
        res = prove(lhs, rhs, engine=env["eng"], registry=env["reg"], method="search")
        assert res.status == "CLOSED" or (res.status == "RESIDUAL" and res.closes_if), (lhs, res.status, res.reason)
        if path == "certify":
            res = certify(Goal(lhs, rhs), res.chain, registry=env["reg"])
            assert res.status == "CLOSED" or (res.status == "RESIDUAL" and res.closes_if), \
                (lhs, res.status, res.reason)
        names = [a.name for a in res.requires]
        assert inputs, (lhs, "the domain-preserving law was not used")
        for p in set(inputs):
            v = power_domain(p, env["reg"], mode=FULL)
            assert v.admits, (lhs, p, v.status)
            if v.status is Status.CONDITIONAL:
                seen += 1
                assert any(v.condition in n for n in names), (lhs, p, v.condition, names)
    assert seen, "no implied definedness rested on a condition: the lock tests nothing"


def _nested_power_law_cases():
    """``(b^m)^n`` against ``b^(mn)`` for the exponents ``_canon_power`` folds (n an integer or with an odd
    denominator, never a natural power of a natural power)."""
    ms = [Fraction(1, 2), Fraction(-1, 2), Fraction(1, 3), Fraction(-1, 3), Fraction(3, 2), Fraction(2, 3),
          Fraction(-1), Fraction(-2), Fraction(2), Fraction(1, 4), Fraction(-3, 4)]
    ns = [Fraction(-1), Fraction(-2), Fraction(2), Fraction(3), Fraction(-3), Fraction(1, 3), Fraction(-1, 3),
          Fraction(2, 3), Fraction(-5, 3)]
    for m in ms:
        for n in ns:
            if m.denominator == 1 and m >= 0 and n.denominator == 1 and n > 0:
                continue
            yield m, n


#: the soundness check of every law that may declare ``implied_by`` (judgment.IMPLIED_DEFINEDNESS_LAWS)
def _check_nested_power_law():
    import sympy

    from jacopy.oracle.pointwise import real_power

    checked = 0
    for m, n in _nested_power_law_cases():
        for b in (sympy.Integer(-8), sympy.Integer(-1), sympy.Rational(-1, 4), sympy.Integer(0),
                  sympy.Rational(1, 4), sympy.Integer(1), sympy.Integer(8)):
            inner = real_power(b, m)
            written = None if inner is None else real_power(inner, n) if inner.is_real else None
            if written is None:
                continue
            assert real_power(b, m * n) is not None, (b, m, n)  # input defined => result defined
            checked += 1
    return checked


def _check_exchange_sign_law():
    """``(−b)^n`` against ``(−1)^n·b^n`` for an INTEGER ``n``, negative ones and ``b = 0`` included: the two
    sides are defined at the same points (both undefined at ``b = 0`` for a negative ``n``) and are one value
    there."""
    import sympy

    from jacopy.oracle.pointwise import real_power

    checked = undefined = 0
    for n in (Fraction(k) for k in range(-5, 6)):
        for b in (sympy.Integer(-8), sympy.Integer(-1), sympy.Rational(-1, 4), sympy.Integer(0),
                  sympy.Rational(1, 4), sympy.Integer(1), sympy.Integer(8)):
            written, created = real_power(-b, n), real_power(b, n)
            assert (written is None) == (created is None), (b, n)  # defined together, in both directions
            if written is None:
                assert b == 0 and n < 0, (b, n)
                undefined += 1
                continue
            assert sympy.simplify(written - sympy.Integer(-1) ** int(n) * created) == 0, (b, n)
            checked += 1
    assert undefined == 5  # the five negative exponents at b = 0
    return checked


_LAW_CHECKS = {"canonicalize._canon_power": _check_nested_power_law,
               "normalize_alternating._exchange_sign_out": _check_exchange_sign_law}


def test_the_exchange_sign_law_is_not_stated_for_a_fractional_exponent():
    """The law the slot-order pass uses is the integer one. For a fractional exponent the two sides are not
    defined together (``(−b)^(1/2)`` at ``b = −1`` against ``b^(1/2)``), so the pass leaves such a power — and
    one with a symbolic exponent — as it is (``tests/test_contract_index_atom_names.py``)."""
    pytest.importorskip("sympy")  # the model oracle needs the optional ``oracle`` extra
    import sympy

    from jacopy.oracle.pointwise import real_power

    b, half = sympy.Integer(-1), Fraction(1, 2)
    assert real_power(-b, half) is not None and real_power(b, half) is None


def test_every_implied_definedness_law_is_sound_on_the_pointwise_oracle():
    """Lead decision (round 4), rule soundness: every law that may declare a created power's definedness implied by
    its written input is checked pointwise ("input defined => result defined" on negative, zero and positive
    bases); a law without a check is red, and so is a check for a law no longer declared."""
    from jacopy.proof.judgment import IMPLIED_DEFINEDNESS_LAWS

    assert set(IMPLIED_DEFINEDNESS_LAWS) == set(_LAW_CHECKS)
    pytest.importorskip("sympy")  # the pointwise checks run on the model oracle (the optional ``oracle`` extra)
    for site, check in _LAW_CHECKS.items():
        assert check() > 0, site


def test_ratchet_implied_by_is_declared_only_at_a_listed_law():
    """Every library construction of a requirement with ``implied_by`` sits in a site of
    ``IMPLIED_DEFINEDNESS_LAWS`` (a value rule, ``0^e -> 0``, never declares it)."""
    from jacopy.proof.judgment import IMPLIED_DEFINEDNESS_LAWS

    found = set()
    for path in sorted(ROOT.rglob("*.py")):
        rel = str(path.relative_to(ROOT))
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for fn in ast.walk(tree):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for node in ast.walk(fn):
                if isinstance(node, ast.keyword) and node.arg == "implied_by" and rel != "proof/judgment.py":
                    found.add(f"{path.stem}.{fn.name}")
    assert found == set(IMPLIED_DEFINEDNESS_LAWS), found
