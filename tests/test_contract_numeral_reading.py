"""Spelling invariance of THE numeral reading (K-SAG F25-6 pilot P1, design
section 6 test (i); F25G5 K2 S-1 / K3a S-1: the spelling of a numeral decided
the verdict).

A numeral spelled as ``Integer`` / ``Rational``, ``Neg``, ``Sum``, ``Product``,
``Power`` or Python's ``-ONE`` is the same number everywhere: in
:func:`jacopy.core.numeral.numeral_value`, in the exponent reading of
:class:`~jacopy.core.expr.Power`, in THE definedness judgment
(:func:`jacopy.proof.kernel.power_domain.power_domain`) and in the prove
gate's verdict and recorded condition CODE (the text names the power as
spelled, so the code is compared).

Ratchets: the only library site that reads a value off ``Power.exp`` by its
node class is the reader itself (two-way allow-list of the structural sites
that ask "is this the literal natural n", not "what number is this").
"""
from __future__ import annotations

import ast
import itertools
import pathlib
from fractions import Fraction

import pytest

from jacopy.core.expr import Integer, Neg, One, Power, Product, Rational, Sum
from jacopy.core.numeral import Reading, numeral_value

ROOT = pathlib.Path(__import__("jacopy").__file__).parent

VALUES = (Fraction(-1), Fraction(0), Fraction(1, 2), Fraction(-1, 4), Fraction(2))


def _literal(v: Fraction):
    return Integer(v.numerator) if v.denominator == 1 else Rational(v.numerator, v.denominator)


def spellings(v: Fraction):
    """Every spelling of the numeral ``v`` the test covers (name, Expr)."""
    out = [("literal", _literal(v)), ("neg", Neg(_literal(-v))), ("sum", Sum(_literal(v + 1), Integer(-1))),
           ("product", Product(Integer(-1), _literal(-v)))]
    if v.denominator == 1:
        out.append(("power", Power(_literal(v), Integer(1))))
    else:
        out.append(("power", Power(_literal(v ** -1), Integer(-1))))  # (1/v)^(-1)
    if v == -1:
        out.append(("python -ONE", -One))
    out.append(("nested", Neg(Sum(Neg(_literal(v)), Integer(0)))))
    return out


@pytest.mark.parametrize("v", VALUES, ids=str)
def test_every_spelling_reads_the_same_exact_value(v):
    for name, e in spellings(v):
        r = numeral_value(e)
        assert r == Reading("exact", v), (name, e, r)


@pytest.mark.parametrize("v", VALUES, ids=str)
def test_every_spelling_gives_the_same_exponent_class_and_value(v):
    classes = {name: Power(Integer(2), e).exponent_class() for name, e in spellings(v)}
    values = {name: Power(Integer(2), e).exponent_value() for name, e in spellings(v)}
    assert len(set(classes.values())) == 1, classes
    assert set(values.values()) == {v}, values


def test_exponent_classes_by_value():
    table = {Fraction(2): "natural", Fraction(1): "natural", Fraction(0): "zero", Fraction(-1): "negative",
             Fraction(1, 2): "root", Fraction(3, 2): "root", Fraction(-1, 2): "negative_root"}
    for v, cls in table.items():
        for name, e in spellings(v):
            assert Power(Integer(2), e).exponent_class() == cls, (v, name)


def test_symbolic_is_the_readers_word_for_a_symbol_only():
    from jacopy.core.expr import Symbol

    k = Symbol("k")
    assert numeral_value(k).kind == "symbolic"
    assert numeral_value(Sum(Integer(1), k)).kind == "symbolic"
    assert Power(Integer(2), k).exponent_class() == "symbolic"
    # a closed numeral is never "symbolic": irrational, undefined or exact
    assert Power(Integer(2), Power(Integer(2), Rational(1, 2))).exponent_class() == "irrational"
    assert Power(Integer(2), Power(Integer(0), Integer(-1))).exponent_class() == "undefined"


def test_closed_numeral_arithmetic():
    I, R = Integer, Rational
    assert numeral_value(Power(I(-8), R(1, 3))) == Reading("exact", Fraction(-2))
    assert numeral_value(Power(I(2), I(-1))) == Reading("exact", Fraction(1, 2))
    assert numeral_value(Power(R(4, 9), R(3, 2))) == Reading("exact", Fraction(8, 27))
    assert numeral_value(Power(I(0), R(1, 2))) == Reading("exact", Fraction(0))
    assert numeral_value(Power(I(0), I(0))) == Reading("exact", Fraction(1))
    assert numeral_value(Power(I(2), R(1, 2))) == Reading("unevaluated", why="irrational", sign=1)
    assert numeral_value(Power(I(-1), R(1, 2))).kind == "undefined"
    assert numeral_value(Power(I(0), I(-1))).kind == "undefined"
    assert numeral_value(Power(I(0), Sum(I(1), I(-2)))).kind == "undefined"
    assert numeral_value(Power(I(0), R(-1, 2))).kind == "undefined"
    assert numeral_value(Power(I(-8), R(-1, 3))) == Reading("exact", Fraction(-1, 2))
    # an undefined sub-numeral propagates
    assert numeral_value(Sum(I(1), Power(I(0), I(-1)))).kind == "undefined"
    assert numeral_value(Product(I(0), Power(I(0), I(-1)))).kind == "undefined"


def test_undefined_wins_over_symbolic_and_foreign_over_irrational():
    from jacopy.core.expr import Symbol

    class MyInteger(Integer):
        pass

    k = Symbol("k")
    assert numeral_value(Sum(k, Power(Integer(0), Integer(-1)))).kind == "undefined"
    # (Integer caches −1, 0, 1 as singletons: MyInteger(1) IS Integer(1); 5 is the caller's node)
    assert type(MyInteger(5)) is MyInteger
    foreign = numeral_value(Sum(MyInteger(5), Integer(1)))
    assert foreign == Reading("unevaluated", why="foreign node")
    assert numeral_value(Sum(MyInteger(5), Power(Integer(2), Rational(1, 2)))) == foreign
    assert numeral_value(Sum(k, Power(Integer(2), Rational(1, 2)))).kind == "symbolic"


def test_the_reader_never_recurses():
    import sys

    deep = Integer(1)
    for _ in range(sys.getrecursionlimit() + 100):
        deep = Sum(deep, Integer(1))
    assert numeral_value(deep).value == sys.getrecursionlimit() + 101


def test_the_reader_raises_on_a_non_expr():
    with pytest.raises(TypeError):
        numeral_value(3)  # type: ignore[arg-type]


# ------------------------------------------------------------------ #
# THE judgment and the gate: spelling x position x zero spellings     #
# ------------------------------------------------------------------ #


def _env():
    from jacopy.central.objects import functions, vector_fields, forms
    from jacopy.central.tangent.tangent_expansion import tangent_engine
    from jacopy.core.registry import PropertyRegistry

    reg = PropertyRegistry()
    f, g = functions("f g", registry=reg)
    (X,) = vector_fields("X")
    (w,) = forms("w", degree=2)
    return dict(reg=reg, f=f, g=g, X=X, w=w, eng=tangent_engine(registry=reg))


def _gate(p, env):
    """``(status, codes)`` of the gate on ``p = p``: the verdict and the recorded condition CODES."""
    from jacopy.proof.judgment import FULL
    from jacopy.proof.kernel.power_domain import expression_conditions
    from jacopy.proof.result import goal_gate

    gate = goal_gate(p, p, env["reg"])
    # the code of ``p`` itself (a spelled numeral may hold a power of its own, e.g. (2)^(−1) for 1/2)
    codes = tuple(sorted(v.code for q, v in expression_conditions(p, env["reg"], mode=FULL) if q == p))
    return (gate[0] if gate is not None else "OPEN"), codes


EXPONENT_CASES = {  # value -> (base value, expected gate status, expected code) with the base spelled every way
    Fraction(-1): ("f", "OPEN", "nonzero"),
    Fraction(1, 2): ("f", "OPEN", "nonnegative"),
    Fraction(-1, 4): ("f", "OPEN", "positive"),
    Fraction(2): ("f", "OPEN", "natural"),
    Fraction(0): ("f", "OPEN", "zero_exponent"),
}


@pytest.mark.parametrize("v", VALUES, ids=str)
def test_the_gate_reads_every_exponent_spelling_the_same(v):
    from jacopy.proof.judgment import FULL
    from jacopy.proof.kernel.power_domain import power_domain

    env = _env()
    seen = set()
    for name, e in spellings(v):
        p = Power(env["f"], e)
        verdict = power_domain(p, env["reg"], mode=FULL)
        seen.add((verdict.status, verdict.code, _gate(p, env)))
    assert len(seen) == 1, seen
    (status, code, gate), = seen
    assert code == EXPONENT_CASES[v][2], (v, code)


@pytest.mark.parametrize("v", VALUES, ids=str)
def test_the_gate_reads_every_base_spelling_the_same(v):
    from jacopy.proof.judgment import FULL
    from jacopy.proof.kernel.power_domain import power_domain

    env = _env()
    for e in (Rational(1, 2), Integer(-1), Rational(-1, 2), Rational(1, 3), env["g"]):
        seen = set()
        for name, b in spellings(v):
            p = Power(b, e)
            verdict = power_domain(p, env["reg"], mode=FULL)
            seen.add((verdict.status, verdict.code, _gate(p, env)))
        assert len(seen) == 1, (v, e, seen)


def test_negative_numeral_bases_every_spelling():
    """F25G5 K2 S-1 / K3a p2b: the even root / negative fractional power of a base that reads as a
    negative number is INVALID whatever the spelling (a library-normal-form base included)."""
    env = _env()
    f = env["f"]
    for b in (Integer(-1), -One, Neg(Rational(1, 4)), Product(Integer(-1), Integer(1)), Sum(Integer(1), Integer(-2)),
              Sum(f, Neg(f), Integer(-1))):
        for e in (Rational(1, 2), Neg(Rational(1, 2)), Rational(3, 2)):
            status, codes = _gate(Power(b, e), env)
            assert status == "INVALID" and codes == ("even_root_of_negative",), (b, e, status, codes)
        # the odd root of a negative number is a real number: defined, no record (T1 K-4)
        status, codes = _gate(Power(b, Rational(1, 3)), env)
        assert status == "OPEN" and codes == ("numeral_base",), (b, status, codes)


ZERO_SPELLINGS = ("0", "f-f", "0*g", "iota iota w")


def _zero_bases(env):
    from jacopy.algebra.derivation import Act
    from jacopy.central.objects.interior import Interior

    f, g, X, w = env["f"], env["g"], env["X"], env["w"]
    return {"0": Integer(0), "f-f": Sum(f, Neg(f)), "0*g": Product(Integer(0), g),
            "iota iota w": Act(Interior(X), Act(Interior(X), w))}


@pytest.mark.parametrize("e_name,e", [("-1", Integer(-1)), ("1+-2", Sum(Integer(1), Integer(-2))),
                                      ("-1*1", Product(Integer(-1), Integer(1))), ("-(2^-1)", Neg(Power(Integer(2), Integer(-1)))),
                                      ("1/2", Rational(1, 2)), ("-1/2", Rational(-1, 2)), ("0*g", None), ("k", "symbol")])
def test_zero_spellings_full_mode_agrees(e_name, e):
    """FULL: every zero spelling gets the same verdict and code; the gate agrees (F25G5 K3a S-1 table)."""
    from jacopy.proof.judgment import FULL
    from jacopy.proof.kernel.power_domain import power_domain

    env = _env()
    if e is None:
        e = Product(Integer(0), env["g"])
    elif e == "symbol":
        e = env["g"]
    seen = {}
    for name, b in _zero_bases(env).items():
        p = Power(b, e)
        v = power_domain(p, env["reg"], mode=FULL)
        seen[name] = (v.status.name, v.code, _gate(p, env)[0])
    assert len(set(seen.values())) == 1, seen
    status, code, gate = next(iter(seen.values()))
    if e_name in ("-1", "1+-2", "-1*1", "-(2^-1)", "-1/2"):
        assert (status, code, gate) == ("UNDEFINED", "inverse_of_zero", "INVALID"), seen
    elif e_name == "1/2":
        assert (status, code, gate) == ("DEFINED", "root_of_zero", "OPEN"), seen
    elif e_name == "0*g":
        assert (status, code, gate) == ("DEFINED", "zero_exponent", "OPEN"), seen  # 0^0 = 1, no record (K4 K-1)
    else:
        assert (status, code, gate) == ("CONDITIONAL", "power_of_zero", "OPEN"), seen


def test_full_only_refines_structural():
    """The mode invariant (design section 1): STRUCTURAL's CONDITIONAL / UNRECOGNIZED may become
    DEFINED / UNDEFINED in FULL; DEFINED and UNDEFINED never swap. ``f − f`` is no structural zero."""
    from jacopy.proof.judgment import FULL, STRUCTURAL, Status
    from jacopy.proof.kernel.power_domain import power_domain

    env = _env()
    f = env["f"]
    bases = list(_zero_bases(env).values()) + [f, Sum(f, Neg(f), Integer(-1)), Integer(-1), Integer(2), env["g"]]
    exps = [Integer(-1), Rational(1, 2), Rational(-1, 2), Rational(1, 3), Rational(2, 3), env["g"], Integer(0),
            Integer(2), Product(Integer(0), env["g"]), Sum(Integer(1), Integer(-2))]
    refined = 0
    for b in bases:
        for e in exps:
            p = Power(b, e)
            s, fl = power_domain(p, env["reg"], mode=STRUCTURAL), power_domain(p, env["reg"], mode=FULL)
            if s.status in (Status.DEFINED, Status.UNDEFINED):
                assert fl.status is s.status, (p, s, fl)  # (the code may refine: odd_root -> root_of_zero)
            elif fl != s:
                refined += 1
    # f − f and (f − f − 1) are refined in FULL (the structural reading sees no number there)
    assert refined >= 2
    s = power_domain(Power(Sum(f, Neg(f)), Integer(-1)), env["reg"], mode=STRUCTURAL)
    fl = power_domain(Power(Sum(f, Neg(f)), Integer(-1)), env["reg"], mode=FULL)
    assert s.status is Status.CONDITIONAL and fl.status is Status.UNDEFINED and fl.code == "inverse_of_zero"


def test_a_callers_power_subclass_is_not_recognized():
    from jacopy.proof.judgment import FULL, Status
    from jacopy.proof.kernel.power_domain import power_domain

    class MyPower(Power):
        pass

    env = _env()
    v = power_domain(MyPower(env["f"], Integer(-1)), env["reg"], mode=FULL)
    assert v.status is Status.UNRECOGNIZED and v.code == "foreign_node"
    # S-D (KP S-4 / K-8): the gate and the kernel see the caller's node too: never CLOSED, RESIDUAL on every path
    from jacopy.proof import certify, prove
    from jacopy.proof.chain import ProofChain
    from jacopy.proof.result import Goal
    from jacopy.proof.verifier import show_equal

    f = env["f"]
    for p in (MyPower(Sum(f, Neg(f)), Integer(-1)), MyPower(f, Rational(1, 2)), Power(MyPower(f, Integer(-1)), Integer(0))):
        goal = (p, p) if type(p) is MyPower else (p, Integer(1))
        res = prove(*goal, engine=env["eng"], registry=env["reg"])
        assert res.status == "RESIDUAL" and "not recognized" in res.reason, (p, res.status, res.reason)
        assert certify(Goal(*goal), ProofChain([]), registry=env["reg"]).status == "RESIDUAL"
        with pytest.raises(Exception, match="RESIDUAL|not recognized"):
            show_equal(*goal, engine=env["eng"], registry=env["reg"])
        assert not res.requires or not any("≥ 0" in a.name for a in res.requires)
    # the typing says UNKNOWN for it (never a kind the gate could close on)
    from jacopy.central.objects.kind import kind_of

    assert kind_of(MyPower(f, Integer(-1)), env["reg"]).kind == "unknown"


def test_a_callers_numeral_node_is_not_recognized():
    """M-E (KP M-2): a foreign numeral in the exponent (or the base) is UNRECOGNIZED, never UNDEFINED: the two
    codes never merge; the gate says RESIDUAL, the typing UNKNOWN."""
    from jacopy.central.objects.kind import kind_of
    from jacopy.proof import prove
    from jacopy.proof.judgment import FULL, Status
    from jacopy.proof.kernel.power_domain import power_domain

    class MyInteger(Integer):
        pass

    env = _env()
    for p in (Power(Integer(-1), MyInteger(2)), Power(env["f"], MyInteger(5)), Power(MyInteger(7), Rational(1, 2))):
        v = power_domain(p, env["reg"], mode=FULL)
        assert v.status is Status.UNRECOGNIZED and v.code == "foreign_node", (p, v)
        assert kind_of(p, env["reg"]).kind == "unknown", p
    res = prove(Power(Integer(-1), MyInteger(2)), Integer(1), engine=env["eng"], registry=env["reg"])
    assert res.status == "RESIDUAL", (res.status, res.reason)


# ------------------------------------------------------------------ #
# S-B: closed irrational constants carry a proved sign, never a record  #
# ------------------------------------------------------------------ #

R2 = Power(Integer(2), Rational(1, 2))


def test_closed_irrationals_are_signed_or_unrecognized():
    assert numeral_value(R2).sign == 1
    assert numeral_value(Neg(R2)).sign == -1
    assert numeral_value(Sum(Integer(1), Neg(R2))).sign == -1
    assert numeral_value(Sum(R2, Integer(-2))).sign == -1
    assert numeral_value(Sum(R2, Rational(-7, 5))).sign == 1  # √2 − 1.4 > 0 (second digit)
    assert numeral_value(Sum(R2, Rational(-14142135623730951, 10 ** 16))).sign is not None  # decided at 30 digits
    unsigned = numeral_value(Sum(R2, Neg(R2)))  # 0 exactly: the bounds never leave 0 -> unsigned
    assert unsigned.kind == "unevaluated" and unsigned.sign is None
    # a closed irrational shown undefined by its bounds
    assert numeral_value(Power(Neg(R2), Rational(1, 2))).kind == "undefined"
    assert numeral_value(Power(Integer(0), Neg(R2))).kind == "undefined"
    assert numeral_value(Power(Sum(R2, Integer(-2)), Rational(1, 2))).kind == "undefined"


def test_no_condition_is_recorded_about_a_closed_constant():
    """KP S-2 / K1 S-2: ``(−√2)^(1/2) = itself`` closed with the record "−√2 ≥ 0"; a closed constant is shown or
    refused, never assumed."""
    env = _env()
    f = env["f"]
    zero = Sum(f, Neg(f))
    invalid = [Power(Neg(R2), Rational(1, 2)), Power(Neg(R2), Rational(-1, 2)), Power(Sum(Integer(1), Neg(R2)), Rational(1, 2)),
               Power(Sum(R2, Integer(-2)), Rational(1, 2)), Power(Integer(0), Neg(R2)), Power(zero, Neg(R2)),
               Power(Neg(R2), R2), Power(Integer(0), Sum(R2, Integer(-2)))]
    for p in invalid:
        status, codes = _gate(p, env)
        assert status == "INVALID", (p, status, codes)
    # 0^(√2 − 2) = 0 is false (undefined): INVALID, not CLOSED with a record
    from jacopy.proof import prove

    res = prove(Power(Integer(0), Sum(R2, Integer(-2))), Integer(0), engine=env["eng"], registry=env["reg"])
    assert res.status == "INVALID", (res.status, res.reason)
    # defined ones close WITHOUT a record (KP K-1): 0^√2 = 0, (√2)^(1/2), (−√2)^(1/3) = itself
    for lhs, rhs in ((Power(Integer(0), R2), Integer(0)), (Power(R2, Rational(1, 2)),) * 2,
                     (Power(Neg(R2), Rational(1, 3)),) * 2):
        res = prove(lhs, rhs, engine=env["eng"], registry=env["reg"])
        assert res.status == "CLOSED" and not any("defined only" in a.name for a in res.requires), (lhs, res.status)
    # an unsigned closed constant: not recognized (RESIDUAL), no record
    res = prove(Power(Sum(R2, Neg(R2)), Rational(1, 2)), Power(Sum(R2, Neg(R2)), Rational(1, 2)),
                engine=env["eng"], registry=env["reg"])
    assert res.status == "RESIDUAL" and not any("defined only" in a.name for a in res.requires), (res.status, res.reason)
    # a positive irrational exponent needs f >= 0 only (KP K-2), a negative one f > 0
    res = prove(Power(f, R2), Power(f, R2), engine=env["eng"], registry=env["reg"])
    assert res.status == "CLOSED" and any("f ≥ 0" in a.name for a in res.requires), [a.name for a in res.requires]
    res = prove(Power(f, Neg(R2)), Power(f, Neg(R2)), engine=env["eng"], registry=env["reg"])
    assert res.status == "CLOSED" and any("f > 0" in a.name for a in res.requires), [a.name for a in res.requires]


@pytest.mark.parametrize("v", VALUES, ids=str)
def test_irrational_spellings_of_a_numeral_base_agree_with_the_literal(v):
    """The spelling generator of the attack list (a): a base spelled through a closed irrational (``√2 − √2 + v``
    is unsigned; ``v + (√2 − 1)·0``-free spellings are proved): the gate's verdict agrees with the literal's."""
    env = _env()
    spelled = Sum(R2, Rational(-7, 5), _literal(v - Fraction(1, 100)))  # (√2 − 1.4) + (v − 0.01): same sign as v
    for e in (Rational(1, 2), Rational(-1, 2), Rational(1, 3)):
        want = _gate(Power(_literal(v), e), env)[0]
        got = _gate(Power(spelled, e), env)[0]
        if v == 0:
            continue  # the spelled base is a nonzero irrational: the literal 0 is another number
        assert got == want, (v, e, want, got)


# ------------------------------------------------------------------ #
# ratchet: one reader of Power.exp                                   #
# ------------------------------------------------------------------ #

#: library functions that read ``Power.exp`` by its node class (``isinstance(exp, Integer)``,
#: ``type(exp) is``, ``exp.value``): structural "is this the literal natural n" tests, with the
#: reason each is not a numeral VALUE reading. Two-way: a new site is red; a retired one is red.
ALLOWED_EXP_CLASS_READS = {
    ("proof/validity.py", "wedge_in_disguise"):
        "the generated-subalgebra membership asks for a LITERAL natural exponent (a structural whitelist, "
        "not a value): a spelled numeral is outside the whitelist, never misjudged",
    ("proof/validity.py", "GeneratedSubalgebra.contains"):
        "the membership whitelist admits a literal natural power only (structural; a non-member is "
        "refused, never accepted on a reading)",
    ("proof/kernel/extensionality.py", "polynomial_in.ok"):
        "the (P3) polynomiality walk admits a literal natural power of a linear slot only (structural whitelist; "
        "a spelled numeral is refused, never accepted on a reading)",
}


def _exp_class_reads():
    found = set()
    for path in sorted(ROOT.rglob("*.py")):
        rel = str(path.relative_to(ROOT))
        tree = ast.parse(path.read_text(encoding="utf-8"))
        stack = []

        def visit(node, q):
            if isinstance(node, ast.ClassDef):
                for c in node.body:
                    visit(c, q + node.name + ".")
                return
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                own = list(_own_nodes(node))
                # a parameter named ``exp`` is an exponent handed in (canonicalize's _canon_power(base, exp))
                exp_names = {a.arg for a in node.args.args + node.args.kwonlyargs if a.arg == "exp"}
                for n in own:
                    if isinstance(n, ast.Assign) and isinstance(n.value, ast.Attribute) and n.value.attr == "exp":
                        exp_names.update(t.id for t in n.targets if isinstance(t, ast.Name))
                for n in own:
                    if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in ("isinstance", "type") \
                            and n.args and _is_exp(n.args[0], exp_names) and _numeral_class_test(n):
                        found.add((rel, q + node.name))
                    if isinstance(n, ast.Attribute) and n.attr in ("value", "p", "q") and _is_exp(n.value, exp_names):
                        found.add((rel, q + node.name))
                for c in node.body:
                    visit(c, q + node.name + ".")
                return
            for c in ast.iter_child_nodes(node):
                visit(c, q)

        for n in tree.body:
            visit(n, "")
        del stack
    return found


def _own_nodes(fn):
    """The nodes of ``fn``'s body outside its nested functions / classes (those are visited on their own)."""
    stack = list(fn.body)
    while stack:
        n = stack.pop()
        yield n
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue
        stack.extend(ast.iter_child_nodes(n))


def _numeral_class_test(call) -> bool:
    """``isinstance(exp, Integer / Rational / (…))`` names a numeral class; ``type(exp)`` always counts
    (it is compared with ``is Integer``). ``isinstance(exp, Expr)`` (a constructor's type check) does not."""
    if call.func.id == "type":
        return True
    if len(call.args) < 2:
        return False
    names = {n.id for n in ast.walk(call.args[1]) if isinstance(n, ast.Name)}
    return bool(names & {"Integer", "Rational"})


def _is_exp(n, names) -> bool:
    return (isinstance(n, ast.Attribute) and n.attr == "exp") or (isinstance(n, ast.Name) and n.id in names)


def test_k_r2_positive_asks_the_subjects_definedness_first():
    """KP K-r2: ``Positive((f − f)^(−1))`` was CONDITIONAL; an undefined subject is not positive."""
    from jacopy.proof.judgment import FULL, STRUCTURAL, Positive, Status, judge

    env = _env()
    f = env["f"]
    v = judge(Positive(Power(Sum(f, Neg(f)), Integer(-1))), env["reg"], mode=FULL)
    assert v.status is Status.UNDEFINED and v.code == "undefined_value", v
    v = judge(Positive(Power(Integer(0), Integer(-1))), env["reg"], mode=STRUCTURAL)
    assert v.status is Status.UNDEFINED, v
    assert judge(Positive(Power(f, Integer(-1))), env["reg"], mode=FULL).status is Status.CONDITIONAL
    assert _gate(Power(Integer(0), Power(Sum(f, Neg(f)), Integer(-1))), env)[0] == "INVALID"


def _closed_zero_exponents():
    """Closed irrational spellings of 0 (correction round 5, KP M-r5 / K-r26): the numeral reading leaves them
    unevaluated and unsigned, THE zero judgment reads them as 0."""
    two, three = Integer(2), Integer(3)
    r2, r2m = Power(two, Rational(1, 2)), Power(two, Rational(-1, 2))
    return {
        "(2^(1/2))^2 - 2": Sum(Power(r2, two), Integer(-2)),
        "2^(1/2)*2^(1/2) - 2": Sum(Product(r2, r2), Integer(-2)),
        "2^(1/2)*2^(-1/2) - 1": Sum(Product(r2, r2m), Integer(-1)),
        "2^(1/2) - 2^(1/2)": Sum(r2, Neg(r2)),
        "3^(1/3)*3^(2/3) - 3": Sum(Product(Power(three, Rational(1, 3)), Power(three, Rational(2, 3))), Integer(-3)),
        "(2^(1/2))^(-2) - 1/2": Sum(Power(r2, Integer(-2)), Rational(-1, 2)),
    }


@pytest.mark.parametrize("name", sorted(_closed_zero_exponents()))
def test_m_r5_a_closed_irrational_spelling_of_zero_is_the_exponent_zero(name):
    """KP M-r5 / K-r26: the zero question is asked of the exponent before its sign and for every reading class,
    so ``0^e``, ``f^e`` and ``(0^e)^(-1)`` with ``e`` a closed irrational spelling of 0 are ``b^0 = 1``: CLOSED with
    no recorded condition about ``e`` (the base checkout closed them with a refuted ``e > 0`` record); ``0^e = 0``
    and ``e^(-1)`` stay refused."""
    from jacopy.proof import prove
    from jacopy.proof.judgment import FULL, Status
    from jacopy.proof.kernel.power_domain import power_domain

    env = _env()
    e = _closed_zero_exponents()[name]
    assert numeral_value(e).kind == "unevaluated" and numeral_value(e).sign is None, numeral_value(e)
    v = power_domain(Power(Integer(0), e), env["reg"], mode=FULL)
    assert (v.status, v.code) == (Status.DEFINED, "zero_exponent"), v
    es = e._repr_inner()
    for lhs in (Power(Integer(0), e), Power(env["f"], e), Power(Power(Integer(0), e), Integer(-1))):
        res = prove(lhs, Integer(1), engine=env["eng"], registry=env["reg"])
        assert res.status == "CLOSED", (lhs, res.status, res.reason)
        assert not [a.name for a in res.requires if es in a.name], (lhs, [a.name for a in res.requires])
    res = prove(Power(Integer(0), e), Integer(0), engine=env["eng"], registry=env["reg"])
    assert res.status != "CLOSED", (name, res.status)
    inv = Power(e, Integer(-1))
    assert prove(inv, inv, engine=env["eng"], registry=env["reg"]).status == "INVALID"


def test_m_r5_the_structural_zero_judgment_of_an_exponent_is_asked_for_every_reading_class():
    """KP M-r5, the structural side of the one zero judgment: ``0·2^(1/2)`` reads as an unsigned irrational, and
    THE structural zero test (a zero factor) makes it the exponent 0 in ``STRUCTURAL`` mode too — the reading
    class of the exponent no longer decides whether its zero is asked."""
    from jacopy.proof.judgment import FULL, STRUCTURAL, Status
    from jacopy.proof.kernel.power_domain import power_domain

    env = _env()
    e = Product(Integer(0), Power(Integer(2), Rational(1, 2)))
    assert numeral_value(e).kind == "unevaluated" and numeral_value(e).sign is None, numeral_value(e)
    for b in (Integer(0), env["f"]):
        for mode in (STRUCTURAL, FULL):
            v = power_domain(Power(b, e), env["reg"], mode=mode)
            assert (v.status, v.code) == (Status.DEFINED, "zero_exponent"), (b, mode, v)


def test_k_r24_an_unwritable_literal_never_raises_on_the_proof_path():
    """KP K-r24: an exponent literal over the interpreter's integer-to-string limit (``2^20000`` written as a
    number) is checked before every conversion: the verdict is UNRECOGNIZED (``budget``), the goal RESIDUAL, and
    no path raises."""
    from jacopy.core.numeral import writable, written
    from jacopy.proof import prove
    from jacopy.proof.judgment import FULL, STRUCTURAL, Status
    from jacopy.proof.kernel.power_domain import power_domain
    from jacopy.proof.verifier import ProofFailure, show_equal

    env = _env()
    f, huge = env["f"], Integer(2 ** 20000)
    big = Power(Power(f, huge), Integer(-1))
    scaled = Power(Product(huge, f), Integer(-1))  # a typed base: the verdict reaches its recorded text
    assert not writable(big) and not writable(scaled) and writable(Power(f, Integer(-1)))
    assert "limit" in written(big)
    for mode in (STRUCTURAL, FULL):
        assert power_domain(big, env["reg"], mode=mode).status is Status.UNRECOGNIZED
        for p in (scaled, Power(Product(huge, f), Rational(1, 2))):
            v = power_domain(p, env["reg"], mode=mode)
            assert (v.status, v.code) == (Status.UNRECOGNIZED, "budget"), v
    goals = ((big, Power(f, Integer(-(2 ** 20000)))),
             (Power(Power(f, huge), Rational(1, 3)), Power(f, Rational(2 ** 20000, 3))),
             (scaled, scaled))
    for lhs, rhs in goals:
        for method in ("expand", "search"):
            res = prove(lhs, rhs, engine=env["eng"], registry=env["reg"], method=method)
            assert res.status in ("RESIDUAL", "INVALID"), (method, res.status)
        with pytest.raises(ProofFailure):
            show_equal(lhs, rhs, engine=env["eng"], registry=env["reg"])


def test_k_r23_a_closed_numeral_over_the_expansion_budget_is_typed_a_number():
    """KP K-r23: ``(2^(1/2))^40000`` folds to ``2^20000``, which stays written (THE literal budget); its TYPE needs
    no value — a closed numeral of the library's nodes is a number — so the identity closes and the inverse of
    the zero difference stays INVALID."""
    from jacopy.central.objects.kind import FUNCTION, kind_of
    from jacopy.proof import prove

    env = _env()
    lhs = Power(Power(Integer(2), Rational(1, 2)), Integer(40000))
    rhs = Power(Integer(2), Integer(20000))
    assert kind_of(lhs, env["reg"]) == FUNCTION and kind_of(rhs, env["reg"]) == FUNCTION
    res = prove(lhs, rhs, engine=env["eng"], registry=env["reg"])
    assert res.status == "CLOSED" and not res.requires, (res.status, res.reason)
    inv = Power(Sum(lhs, Neg(rhs)), Integer(-1))
    assert prove(inv, inv, engine=env["eng"], registry=env["reg"]).status == "INVALID"
    assert kind_of(Power(env["f"], Integer(20000)), env["reg"]).known is False  # a symbol's power: still untyped


def test_ratchet_only_the_reader_reads_the_exponent_by_its_class():
    found = _exp_class_reads()
    allowed = set(ALLOWED_EXP_CLASS_READS)
    assert found == allowed, (sorted(found - allowed), sorted(allowed - found))
    assert all(len(r) > 20 for r in ALLOWED_EXP_CLASS_READS.values())
