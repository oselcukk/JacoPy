"""A caller's subclass of a concrete library class: the opaque-operand rule,
THE rebuild, the inherited type and the zero (K-SAG F26 C, correction round 1;
KC S-2, S-3, M-1, M-2, M-3, M-4, K-1, K-5).

* the class decides what a caller's node is, never its number of children
  (``MySum()``, ``MyProduct()`` are no empty sum / product);
* the library never runs the caller's rebuild code (``_rebuild`` returning a
  value, a constructor of its own): :func:`jacopy.core.fields.library_rebuild`;
* a caller's node is an opaque, typed operand of the library node around it
  (it is ordered, collected, distributed over, split by Leibniz) and its library
  edges are rewritten in its own class — every normalizer reads operands by
  :func:`jacopy.core.trust.library_instance` (two-way ratchet below);
* the type is inherited, a value claim (the zero) never: ``kind_of`` of a
  caller's pairing / evaluation / operator application.
"""

import ast
import pathlib

import pytest

import jacopy
from jacopy.algebra.commutator import Commutator
from jacopy.algebra.derivation import Act
from jacopy.algorithms.canonicalize import canonicalize
from jacopy.algorithms.simplify import simplify
from jacopy.central.calculus.bracket_calculus import LieDerivative
from jacopy.central.objects import forms, functions, p_vectors, vector_fields
from jacopy.central.objects.interior import Interior
from jacopy.central.objects.kind import kind_of
from jacopy.central.objects.multivector_interior import MultivectorInterior
from jacopy.central.tangent.exterior import CARTAN_TM
from jacopy.central.tangent.tangent_expansion import tangent_engine
from jacopy.core.expr import Integer, Neg, Power, Product, Sum
from jacopy.core.multi_eval import MultiEval
from jacopy.core.pairing import Pairing
from jacopy.core.registry import PropertyRegistry
from jacopy.core.wedge import Wedge
from jacopy.proof.result import prove, undefined_goal
from jacopy.proof.strategies import ExpandAndSimplify

ROOT = pathlib.Path(jacopy.__file__).resolve().parent
Z, ONE = Integer(0), Integer(1)


class MySum(Sum): pass  # noqa: E701
class MyProduct(Product): pass  # noqa: E701
class MyPower(Power): pass  # noqa: E701
class MyWedge(Wedge): pass  # noqa: E701
class MyPairing(Pairing): pass  # noqa: E701
class MyMultiEval(MultiEval): pass  # noqa: E701
class MyAct(Act): pass  # noqa: E701
class MyInterior(Interior): pass  # noqa: E701
class MyMVI(MultivectorInterior): pass  # noqa: E701
class MyLie(LieDerivative): pass  # noqa: E701


class TypedPairing(Pairing):
    wedge_degree = 0


class TypedSum(Sum):
    wedge_degree = 1


class ZeroRebuildSum(Sum):
    def _rebuild(self, kids):
        return Integer(0)


class ZeroRebuildWedge(Wedge):
    def _rebuild(self, kids):
        return Integer(0)


class OneRebuildProduct(Product):
    def _rebuild(self, kids):
        return Integer(1)


class SigPairing(Pairing):
    def __init__(self, left, right, tag):
        super().__init__(left, right)
        self.tag = tag


def _world():
    reg = PropertyRegistry()
    f, g = functions("f g", registry=reg)
    X, Y = vector_fields("X Y")
    a, b = forms("a b", degree=1)
    (w,) = forms("w", degree=2)
    (P,) = p_vectors("P", degree=2)
    return reg, dict(f=f, g=g, X=X, Y=Y, a=a, b=b, w=w, P=P)


PATHS = ("expand", "search", "EAS")


def _status(lhs, rhs, reg, path):
    kw = {"search": {"method": "search", "prefer": "shortest"}, "EAS": {"method": ExpandAndSimplify()}}.get(path, {})
    return prove(lhs, rhs, engine=tangent_engine(registry=reg), registry=reg, **kw).status


# ---------------------------------------------------------------- the red table (S-2, S-3)

def _red(s):
    f, g, X, a, b = s["f"], s["g"], s["X"], s["a"], s["b"]
    return {
        "MySum() + f = f": (Sum(MySum(), f), f),
        "f MySum() = 0": (Product(f, MySum()), Z),
        "MySum() = 0": (MySum(), Z),
        "MyProduct() = 1": (MyProduct(), ONE),
        "MyProduct() f = f": (Product(MyProduct(), f), f),
        "ZRS(f-f, X) = 0": (ZeroRebuildSum(Sum(f, Neg(f)), X), Z),
        "ZRS(f-f, X) + X = X": (Sum(ZeroRebuildSum(Sum(f, Neg(f)), X), X), X),
        "ZRW(a, b-b) = 0": (ZeroRebuildWedge(a, Sum(b, Neg(b))), Z),
        "ORP(f, g-g) = 1": (OneRebuildProduct(f, Sum(g, Neg(g))), ONE),
        "MyPower(f, -1) f = 1": (Product(MyPower(f, Integer(-1)), f), ONE),
        "MyPairing(a, X) = <a, X>": (MyPairing(a, X), Pairing(a, X)),
        "MySum(X, f) = X + f": (MySum(X, f), Sum(X, f)),
    }


RED = sorted(_red(_world()[1]))


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("goal", RED)
def test_a_callers_node_is_never_read_as_the_library_node(goal, path):
    reg, s = _world()
    lhs, rhs = _red(s)[goal]
    assert _status(lhs, rhs, reg, path) != "CLOSED", goal


def test_the_library_never_runs_a_callers_rebuild():
    reg, s = _world()
    zs = ZeroRebuildSum(Sum(s["f"], Neg(s["f"])), s["X"])
    assert simplify(zs, reg) != Z
    assert canonicalize(Sum(MySum(), s["f"])) != s["f"]
    assert canonicalize(Product(MyProduct(), s["f"])) != s["f"]


def test_k1_a_caller_constructor_of_its_own_leaves_the_node_standing():
    reg, s = _world()
    sp = SigPairing(s["a"], Sum(s["X"], Neg(s["X"])), "t")
    out = simplify(sp, reg)  # no TypeError out of the library
    assert out is sp
    assert _status(Sum(sp, s["f"]), Sum(s["f"], sp), reg, "expand") == "CLOSED"  # an opaque operand


def test_k1_a_caller_multi_eval_is_rebuilt_in_its_class():
    reg, s = _world()
    m = MyMultiEval(s["w"], Sum(s["X"], s["Y"]), s["Y"])
    out = simplify(m, reg)
    assert type(out) is MyMultiEval
    assert type(m._rebuild((s["w"], s["Y"], s["X"]))) is MyMultiEval


# ---------------------------------------------------------------- the twins (M-1, M-2, M-3)

def _twins(s):
    f, g, X, Y, a, w = s["f"], s["g"], s["X"], s["Y"], s["a"], s["w"]
    mp, tp, ts = MyPairing(a, X), TypedPairing(a, X), TypedSum(X, Y)
    F = Act(MyInterior(X), a)
    return {
        "MP = MP": (mp, MyPairing(a, X)),
        "MP + f = f + MP": (Sum(mp, f), Sum(f, mp)),
        "MP - MP = 0": (Sum(mp, Neg(mp)), Z),
        "f (MP + g) = f MP + f g": (Product(f, Sum(mp, g)), Sum(Product(f, mp), Product(f, g))),
        "X(MP g) = X(MP) g + MP X(g)": (Act(X, Product(mp, g)), Sum(Product(Act(X, mp), g), Product(mp, Act(X, g)))),
        "TP + f = f + TP": (Sum(tp, f), Sum(f, tp)),
        "TP - TP = 0": (Sum(tp, Neg(tp)), Z),
        "TS + Y = Y + TS": (Sum(ts, Y), Sum(Y, ts)),
        "MySum(f-f, X) = MySum(0, X)": (MySum(Sum(f, Neg(f)), X), MySum(Z, X)),
        "MyPower(f+g, 2) = MyPower(g+f, 2)": (MyPower(Sum(f, g), Integer(2)), MyPower(Sum(g, f), Integer(2))),
        "MyPairing(a, X-X) = MyPairing(a, 0)": (MyPairing(a, Sum(X, Neg(X))), MyPairing(a, Z)),
        "MyMultiEval(w, X+Y, Y) = MyMultiEval(w, Y+X, Y)":
            (MyMultiEval(w, Sum(X, Y), Y), MyMultiEval(w, Sum(Y, X), Y)),
        "[X,Y](F) = X(Y(F)) - Y(X(F))": (Act(Commutator(X, Y), F), Sum(Act(X, Act(Y, F)), Neg(Act(Y, Act(X, F))))),
    }


TWINS = sorted(_twins(_world()[1]))


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("goal", TWINS)
def test_twin_a_callers_node_is_an_opaque_typed_operand(goal, path):
    reg, s = _world()
    lhs, rhs = _twins(s)[goal]
    assert _status(lhs, rhs, reg, path) == "CLOSED", goal


def test_m1_a_callers_evaluation_inherits_the_type_never_the_zero():
    reg, s = _world()
    assert kind_of(MyPairing(s["a"], s["X"]), reg).kind == "function"
    assert kind_of(MyMultiEval(s["w"], s["X"], s["Y"]), reg).kind == "function"
    assert kind_of(MultiEval(s["w"], Z, s["Y"]), reg).zero  # the library's own: a typed zero
    # an empty caller sum / a caller's sum of zeros: no value claim either (KC S-2)
    for e in (MySum(), MySum(Z, Z), Product(Z, MyProduct(s["f"]))):
        k = kind_of(e, reg) if e.__class__ is not Product else kind_of(e.children[1], reg)
        assert k.kind != "zero" and not k.zero, (e, k)
    assert kind_of(Sum(), reg).kind == "zero"  # the library's empty sum is the numeral's place
    for e in (MyPairing(s["a"], Z), MyMultiEval(s["w"], s["X"], s["X"]), MyMultiEval(s["w"], Z, s["Y"]),
              MyMultiEval(Z, s["X"], s["Y"])):
        k = kind_of(e, reg)
        assert k.kind != "zero" and not k.zero, (e, k)


# ---------------------------------------------------------------- the zero (M-4)

def _m4(s):
    f, X, a, P = s["f"], s["X"], s["a"], s["P"]
    lx = CARTAN_TM.lie(X)
    my_lie = MyLie(lx._calculus_name, X, calculus=lx._calculus)
    return {
        "MyAct(Interior(X), f)": MyAct(Interior(X), f),
        "Act(MyMVI(P), a)": Act(MyMVI(P), a),
        "Act(MyLie_X, 1)": Act(my_lie, ONE),
    }


@pytest.mark.parametrize("name", sorted(_m4(_world()[1])))
def test_m4_one_judgment_of_a_callers_zero(name):
    reg, s = _world()
    x = _m4(s)[name]
    k = kind_of(x, reg)
    assert k.kind != "zero" and not k.zero, (name, k)
    assert _status(x, Z, reg, "expand") != "CLOSED"
    bad = undefined_goal(Power(x, Integer(-1)), Power(x, Integer(-1)), reg)
    assert not (bad and bad[0] == "INVALID"), bad  # never "a power of a zero"


def test_m4_the_library_operators_zero_stays():
    reg, s = _world()
    assert kind_of(Act(Interior(s["X"]), s["f"]), reg).kind == "zero"
    assert kind_of(Act(MultivectorInterior(s["P"]), s["a"]), reg).kind == "zero"


# ---------------------------------------------------------------- K-5

def test_k5_the_untyped_gate_names_the_attributes_the_typing_reads():
    from jacopy.proof.result import _undeclared_structure as reason  # noqa: PLC2701

    reg, s = _world()
    text = reason("left", s["a"])
    assert "value_kind" not in text and "wedge_degree" in text


# ---------------------------------------------------------------- ratchets

NORMALIZERS = ("algorithms/canonicalize.py", "algorithms/simplify.py", "algorithms/sort_product.py",
               "algorithms/collect_terms.py", "algorithms/normalize_alternating.py", "algorithms/product_rule.py",
               "algorithms/factor_terms.py", "algorithms/flatten.py", "algorithms/distribute.py")
READS = {"Neg", "Sum", "Product", "Power", "Wedge", "Pairing", "MultiEval"}


def _names(n):
    if isinstance(n, ast.Name):
        return {n.id.lstrip("_")}
    if isinstance(n, ast.Attribute):
        return {n.attr.lstrip("_")}
    if isinstance(n, ast.Tuple):
        return set().union(*(_names(e) for e in n.elts)) if n.elts else set()
    return set()


def _bare_reads(src):
    out = []
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "isinstance" \
                and len(node.args) == 2 and _names(node.args[1]) & READS:
            out.append(ast.unparse(node))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "_rebuild":
            out.append(ast.unparse(node))
    return out


def test_ratchet_every_normalizer_reads_an_operand_class_by_library_instance():
    found = {m: _bare_reads((ROOT / m).read_text()) for m in NORMALIZERS}
    assert not any(found.values()), {m: v for m, v in found.items() if v}


def test_wrong_fix_a_bare_isinstance_or_rebuild_is_seen():
    src = "def f(x, kids):\n    if isinstance(x, (Sum, _Product)):\n        return x._rebuild(kids)\n"
    assert len(_bare_reads(src)) == 2


# ---------------------------------------------------------------- wrong fixes

def _module(name):
    import importlib

    return importlib.import_module(name)  # the module (a package may re-export a function of that name)


def test_wrong_fix_reading_the_class_flattens_a_callers_empty_sum(monkeypatch):
    C = _module("jacopy.algorithms.canonicalize")

    _, s = _world()
    monkeypatch.setattr(C, "library_instance", isinstance)
    assert canonicalize(Sum(MySum(Integer(2)), Integer(3))) == Integer(5)


def test_wrong_fix_running_the_callers_rebuild(monkeypatch):
    import jacopy.core.fields as F

    reg, s = _world()
    monkeypatch.setattr(F, "library_rebuild", lambda node, kids: node._rebuild(tuple(kids)))
    zs = ZeroRebuildSum(Sum(s["f"], Neg(s["f"])), s["X"])
    monkeypatch.setattr(_module("jacopy.algorithms.canonicalize"), "library_rebuild", F.library_rebuild)
    assert canonicalize(zs) == Z


def test_wrong_fix_inheriting_the_value_of_a_callers_evaluation(monkeypatch):
    import jacopy.central.objects.kind as K

    reg, s = _world()
    monkeypatch.setattr(K, "_inherited_type", lambda expr, typed, bare=None, force=False: typed)
    k = kind_of(MyMultiEval(s["w"], Z, s["Y"]), reg)  # a zero vector in a slot: the library's typed zero
    assert k.kind == "zero" or k.zero
