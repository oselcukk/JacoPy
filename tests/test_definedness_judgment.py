"""THE definedness judgment (K-SAG F25, root 2).

``jacopy.proof.kernel.extensionality.is_defined`` walks every EDGE of a
node (children and rewritable slots), reads a negative / symbolic power of
a base that MAY be a zero as undefined (``0^(-1)``, ``(0*g)^(-1)``,
``X(1)^(-1)``), and every layer that drops or folds an operand on
definedness asks it: cancellation ``x - x``, ``x^0 = 1``, ``1^e = 1``, the
natural expansion ``b^0`` (Leibniz, degrees, kinds), the repeated-item zero
of a slot symmetry. Undefined cases are INVALID (the inverse of a zero, K-SAG F25-4 T5); the defined twin of each
family closes.
"""

from __future__ import annotations

import pytest

from jacopy.algebra.derivation import Act
from jacopy.algebra.lie_bracket_vf import LieBracketVF
from jacopy.algorithms.simplify import simplify
from jacopy.central.algebroid import algebroid
from jacopy.central.algebroid.algebroid_expansion import algebroid_engine
from jacopy.central.objects import Bundle, forms, functions, p_vectors, vector_fields
from jacopy.central.objects.interior import Interior
from jacopy.central.tangent.engine import tangent_engine
from jacopy.central.tangent.exterior import d
from jacopy.core.expr import Integer, Neg, Power, Product, Rational, Sum, Symbol
from jacopy.core.fields import edges, rebuild
from jacopy.core.multi_eval import MultiEval
from jacopy.core.properties import Scalar
from jacopy.core.registry import PropertyRegistry
from jacopy.core.wedge import Wedge
from jacopy.packages.poisson.core import SharpVF
from jacopy.proof.kernel.extensionality import is_defined
from jacopy.proof.result import prove

Z = Integer(0)
U = Power(Z, Integer(-1))


@pytest.fixture()
def env():
    reg = PropertyRegistry()
    g, k = functions("g k", registry=reg)
    X, Y = vector_fields("X Y")
    (a,) = forms("a", degree=1)
    (w,) = forms("w", degree=2)
    (th,) = forms("th", degree=3)
    (P,) = p_vectors("P", degree=2)
    c = Symbol("c")
    reg.declare(c, Scalar())
    return dict(reg=reg, g=g, k=k, X=X, Y=Y, a=a, w=w, th=th, P=P, c=c, eng=tangent_engine(registry=reg))


def _status(env, lhs, rhs):
    return prove(lhs, rhs, engine=env["eng"], registry=env["reg"]).status


# ------------------------------------------------------------------ #
# the judgment itself                                                #
# ------------------------------------------------------------------ #


def test_undefined_values(env):
    g, X, c, reg = env["g"], env["X"], env["c"], env["reg"]
    for e in (
        U,
        Power(Product(Z, g), Integer(-1)),            # (0*g)^(-1): a zero base (K2 S-3)
        Power(Product(Z, Symbol("T")), Integer(-1)),  # (0*T)^(-1): may be a zero
        Power(Act(X, Integer(1)), Integer(-1)),       # X(1)^(-1): D(c) = 0
        Power(Sum(), Integer(-1)),                    # the empty sum is 0
        Power(Z, Rational(-1, 2)),                    # 0^(-1/2): a negative power of a zero
        Power(g, U),                                  # an undefined exponent
        Interior(Product(U, X)),                      # hidden in a SLOT (K2 S-2)
        LieBracketVF(Product(U, X), X),
        Act(Interior(Product(U, X)), env["a"]),
    ):
        assert is_defined(e, reg) is False, e
    assert is_defined(Power(Act(X, c), Integer(-1)), reg) is False  # c a declared ℝ-constant


def test_defined_values(env):
    g, X, a, reg = env["g"], env["X"], env["a"], env["reg"]
    for e in (g, Power(g, Integer(-1)), Power(Act(X, g), Integer(-1)), Power(Z, Integer(2)),
              Interior(X), Act(Interior(X), a), Power(Sum(g, env["k"]), Integer(-1)),
              # a real root of a zero is a zero (0^(1/2) = 0); a symbolic power of one is
              # defined under the condition the gate records (e > 0) -- lead decision on
              # F25G4 K2 M-2 (K-SAG F25-5 P)
              Power(Z, Rational(1, 2)), Power(Z, Symbol("n"))):
        assert is_defined(e, reg) is True, e


def test_registry_free_layer_is_conservative(env):
    # without a known registry an operator on an atom may be D(c) = 0
    X, g = env["X"], env["g"]
    assert is_defined(Power(Act(X, g), Integer(-1))) is False
    assert is_defined(Power(Act(X, g), Integer(-1)), env["reg"]) is True
    assert is_defined(Power(Act(X, g), Integer(-1)), None) is True  # None: nothing declared


def _recipe_nodes():
    import sys
    import pathlib

    sys.path.insert(0, str(pathlib.Path(__file__).parent))
    from test_display_coverage import _recipes

    return sorted(_recipes().items())


@pytest.mark.parametrize("name,node", _recipe_nodes())
def test_an_undefined_value_on_any_edge_is_seen(name, node):
    """Property (T1 ratchet draft 2): every library node class, every edge
    (children AND slots) — an undefined value there makes the node
    undefined."""
    es = edges(node)
    tried = 0
    for i in range(len(es)):
        new = list(es)
        new[i] = U
        try:
            bad = rebuild(node, tuple(new))
        except Exception:  # noqa: BLE001 - a constructor refusing 0^(-1) is fine
            continue
        tried += 1
        assert is_defined(bad) is False, (name, i, bad)
        assert is_defined(bad, None) is False, (name, i, bad)


# ------------------------------------------------------------------ #
# the layers that drop / fold on definedness                         #
# ------------------------------------------------------------------ #


def test_cancellation_and_powers(env):
    g, X, a, k = env["g"], env["X"], env["a"], env["k"]
    iU = Interior(Product(U, X))
    Zg = Power(Product(Z, g), Integer(-1))
    wrong = [
        (Sum(iU, Neg(iU)), Z),                                      # K2 S-2
        (Sum(Act(iU, a), k, Neg(Act(iU, a))), k),
        (Power(Act(iU, a), Z), Integer(1)),
        (Sum(Zg, Neg(Zg)), Z),                                       # K2 S-3
        (Power(Zg, Z), Integer(1)),
        (Act(X, Power(U, Z)), Z),                                    # K2 S-4 natural_expansion
        (d(Power(U, Z)), Z),
        (Power(Integer(1), U), Integer(1)),                          # K2 S-4 1^e
        (Sum(Power(g, U), Neg(Power(g, U))), Z),
    ]
    for lhs, rhs in wrong:
        # the inverse of a zero is undefined: the goal is INVALID with that reason (K-SAG F25-4 T5,
        # inverse-definedness rule of 2026-10-29; it was RESIDUAL, "cannot be shown")
        assert _status(env, lhs, rhs) == "INVALID", lhs
    right = [
        (Sum(Interior(X), Neg(Interior(X))), Z),
        (Sum(Act(Interior(X), a), k, Neg(Act(Interior(X), a))), k),
        (Power(g, Z), Integer(1)),
        (Act(X, Power(g, Z)), Z),
        (Power(Integer(1), g), Integer(1)),
        (Sum(Power(g, Integer(-1)), Neg(Power(g, Integer(-1)))), Z),
        (Power(Z, Z), Integer(1)),
    ]
    for lhs, rhs in right:
        assert _status(env, lhs, rhs) == "CLOSED", lhs


def test_natural_expansion_of_an_undefined_base():
    assert Power(U, Z).natural_expansion() is None
    assert Power(Symbol("x"), Z).natural_expansion() == Integer(1)


def test_repeated_item_zero_asks_the_judgment(env):
    X, Y, a, w, th, P, k = (env[n] for n in ("X", "Y", "a", "w", "th", "P", "k"))
    UX, Ua = Product(U, X), Product(U, a)
    T = Symbol("T")
    wrong = [
        (MultiEval(w, UX, UX), Z),                     # K2 S-5
        (Sum(MultiEval(P, Ua, Ua), k), k),
        (Sum(MultiEval(th, X, UX, UX), k), k),
        (LieBracketVF(UX, UX), Z),
        (LieBracketVF(U, U), Z),                        # T1-S2
        (LieBracketVF(T, T), Z),                        # untyped operand
        (Wedge(Ua, Ua), Z),
    ]
    for lhs, rhs in wrong:
        # an inverse of a zero: INVALID (K-SAG F25-4 T5); an untyped operand: RESIDUAL
        assert _status(env, lhs, rhs) == ("RESIDUAL" if lhs == LieBracketVF(T, T) else "INVALID"), lhs
    right = [
        (MultiEval(w, X, X), Z),
        (Sum(MultiEval(P, a, a), k), k),
        (LieBracketVF(X, X), Z),
        (Wedge(a, a), Z),
        (Sum(LieBracketVF(X, Y), LieBracketVF(Y, X)), Z),
    ]
    for lhs, rhs in right:
        assert _status(env, lhs, rhs) == "CLOSED", lhs


def test_declared_antisymmetry_zero_asks_the_judgment(env):
    E = algebroid("E", Bundle("E"), declare=("antisymmetric",))
    u, v = E.sections("u v")
    eng = algebroid_engine(E, registry=env["reg"])
    assert prove(E.bracket(U, U), Z, engine=eng, registry=env["reg"]).status == "INVALID"  # 0^(−1): undefined
    X = env["X"]
    assert prove(E.bracket(X, X), Z, engine=eng, registry=env["reg"]).status == "INVALID"  # a TM vector is not a section of E
    assert prove(E.bracket(u, u), Z, engine=eng, registry=env["reg"]).status == "CLOSED"
    assert prove(Sum(E.bracket(u, v), E.bracket(v, u)), Z, engine=eng, registry=env["reg"]).status == "CLOSED"


def test_sharp_with_an_undefined_argument_is_undefined(env):
    s = SharpVF(env["P"], Product(U, env["a"]))
    assert is_defined(s, env["reg"]) is False
    assert simplify(Sum(s, Neg(s)), env["reg"]) != Z


# ------------------------------------------------------------------ #
# wrong-fix checks                                                   #
# ------------------------------------------------------------------ #


def test_wrong_fix_children_only_walk_reopens_the_slot_case(env, monkeypatch):
    """The old judgment walked ``children`` only: with it the slot case
    ``i_(U X) - i_(U X) = 0`` closes again."""
    import jacopy.core.fields as fields
    import jacopy.proof.kernel.extensionality as ext

    monkeypatch.setattr(ext, "edges", lambda node: tuple(node.children))
    # the cancellation asks THE prove gate (canonicalize.is_value), which walks the edges too: the
    # wrong fix is the children-only walk in both readings
    monkeypatch.setattr(fields, "edges", lambda node: tuple(node.children))
    # K-SAG F25-T4 retired decision D5: a contract node of unknown kind with typed-looking leaves is
    # refused by the gate as well; the wrong fix restores that exemption too (the old judgment had it)
    import jacopy.proof.result as result

    monkeypatch.setattr(result, "_undeclared_structure", lambda side, node: None)
    # K-SAG F25-4 T5: THE typing reads the inverse of a structural zero as no object (a mismatch), the
    # gate as INVALID; the wrong fix is the old judgment, which had neither reading
    monkeypatch.setattr(ext, "zero_reason", lambda c, *a, **k: None)
    # K-SAG F25-6 pilot P1: the typing and is_defined ask THE power judgment, which reads the numeral 0 of
    # 0^(-1) itself (jacopy.core.numeral): the wrong fix lifts that judgment too
    import jacopy.proof.judgment as J
    import jacopy.proof.kernel.power_domain as PD

    monkeypatch.setattr(PD, "power_domain", lambda p, registry, *, mode: J.Verdict(J.Status.DEFINED, "lifted"))
    iU = Interior(Product(U, env["X"]))
    assert ext.is_defined(iU, env["reg"]) is True
    assert simplify(Sum(iU, Neg(iU)), env["reg"]) == Z


def test_wrong_fix_symmetry_zero_without_the_judgment_reopens(env, monkeypatch):
    import jacopy.algorithms.symmetry_canon as sc

    monkeypatch.setattr(sc, "zero_admitted", lambda *a, **k: True)
    UX = Product(U, env["X"])
    assert simplify(MultiEval(env["w"], UX, UX), env["reg"]) == Z
