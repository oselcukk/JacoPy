"""A caller's honest subclass (K-SAG F26 C, correction round 3; KC r3 M-1, M-2, K-1, K-2; K1 r3 K-2, K-3, K-4).

* Honesty is how the class RESOLVES an identity read, never a field's name: a caller's field counts
  only where the identity path reads that name on the class (``body`` / ``dummy`` / ``range_``: on a
  binder only) and no data descriptor of the class protects it. A node whose identity reads are its
  own has an OPAQUE identity, and still cancels with itself (``x − x = 0``: object identity).
* A live opaque node keeps its identity for its whole life (hash, registry entries, set membership).
* A caller's numeral is never read as a number on any path, 0 and 1 included; it is an opaque operand
  identified by its structure (``MyInt(2) − MyInt(2) = 0``). One question:
  :func:`jacopy.core.expr.library_numeral` (ratchet).
* A caller's compound whose library content is a zero gets no "nonzero" record for its inverse: one
  rule for every arithmetic family (RESIDUAL; no zero claimed either).
* The verifier identifies expressions by ``same_value`` (behaviour witness).

Every fix has a wrong-fix mutant that goes red.
"""

import ast
import inspect
import pathlib
import textwrap

import pytest

import jacopy
from jacopy.central.objects import forms, functions, vector_fields
from jacopy.central.objects.form import Form
from jacopy.central.tangent.tangent_expansion import tangent_engine
from jacopy.core import expr as expr_mod
from jacopy.core import trust
from jacopy.core.expr import Integer, Neg, Power, Product, Rational, Sum, Symbol
from jacopy.core.properties import NonCommuting
from jacopy.core.registry import PropertyRegistry
from jacopy.core.wedge import Wedge
from jacopy.proof.result import prove
from jacopy.proof.strategies import ExpandAndSimplify

ROOT = pathlib.Path(jacopy.__file__).resolve().parent
Z, ONE, TWO = Integer(0), Integer(1), Integer(2)
PATHS = ("expand", "search", "EAS")


def _status(lhs, rhs, reg, path):
    kw = {"search": {"method": "search", "prefer": "shortest"}, "EAS": {"method": ExpandAndSimplify()}}.get(path, {})
    return prove(lhs, rhs, engine=tangent_engine(registry=reg), registry=reg, **kw).status


def _result(lhs, rhs, reg):
    return prove(lhs, rhs, engine=tangent_engine(registry=reg), registry=reg)


def _base():
    reg = PropertyRegistry()
    f, g, h = functions("f g h", registry=reg)
    X, Y = vector_fields("X Y")
    a, b = forms("a b", degree=1)
    return reg, f, g, h, X, Y, a, b


def _mutant(fn, old, new, namespace):
    """``fn`` recompiled from its source with ``old`` replaced by ``new`` (a wrong fix)."""
    src = textwrap.dedent(inspect.getsource(fn))
    assert old in src, old
    ns = dict(namespace)
    exec(compile(src.replace(old, new), "<mutant>", "exec"), ns)  # noqa: S102 - a test mutant
    return ns[fn.__name__]


# ------------------------------------------------------------ M-1 / K1 r3 K-3: honest field names


class Lagr(Form):
    """an honest 0-form with a field named ``body`` (a binder's identity read, not a form's)"""

    def __init__(self, name, body):
        super().__init__(name, degree=0)
        self.body = body


class BodySum(Sum):
    def __init__(self, *terms, body=None):
        super().__init__(*terms)
        self.body = body


class KeyForm(Form):
    def _key(self):
        return ("same",)


class KeySum(Sum):
    def _key(self):
        return ()


class HookForm(Form):
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return True


def _field_form(name, value):
    class Fld(Form):
        def __init__(self, n):
            super().__init__(n, degree=0)
            object.__getattribute__(self, "__dict__")[name] = value

    return Fld("q")


@pytest.mark.parametrize("name", ["body", "dummy", "range_", "degree", "children", "is_atom"])
def test_a_field_the_identity_path_never_reads_on_the_class_is_no_opacity(name):
    # body / dummy / range_: read on a binder only; degree / children / is_atom: a property (a data
    # descriptor) of the library class, the instance entry is never read
    assert trust.opaque_identity(_field_form(name, 1)) is None


@pytest.mark.parametrize("name", ["_key", "rewritable_slots"])
def test_a_field_shadowing_a_read_the_class_does_not_protect_is_opaque(name):
    assert trust.opaque_identity(_field_form(name, 1)) is not None


def test_a_binders_body_read_is_one():
    from jacopy.core.indexed_sum import IndexedSum

    class BodyBinder(IndexedSum):
        @property
        def body(self):
            return Integer(0)

    class PlainBinder(IndexedSum):
        pass

    i = Symbol("i")
    assert trust.opaque_identity(BodyBinder(i, None, i)) is not None  # the caller's code answers the read
    assert trust.opaque_identity(PlainBinder(i, None, i)) is None

    class BodyForm(Form):
        @property
        def body(self):
            return Integer(0)

    assert trust.opaque_identity(BodyForm("bf", degree=1)) is None  # a form's body is no identity read


@pytest.mark.parametrize("path", PATHS)
def test_honest_field_adding_subclasses_close_like_the_library(path):
    reg, f, g, h, X, Y, a, b = _base()
    L1, L1b = Lagr("L1", body=f * g), Lagr("L1", body=f * g)
    bs = BodySum(f, g, body="L")
    goals = {
        "L1 = L1'": (L1, L1b),
        "L1 - L1 = 0": (L1 - L1, Z),
        "2 L1 - L1 - L1 = 0": (TWO * L1 - L1 - L1, Z),
        "X(L1 h) Leibniz": (X(L1 * h), X(L1) * h + L1 * X(h)),
        "bs - bs = 0": (bs - bs, Z),
        "bs + h = h + bs": (bs + h, h + bs),
        "X(bs h) Leibniz": (X(bs * h), X(bs) * h + bs * X(h)),
    }
    for name, (lhs, rhs) in goals.items():
        assert _status(lhs, rhs, reg, path) == "CLOSED", name


@pytest.mark.parametrize("path", PATHS)
def test_an_opaque_identity_cancels_with_itself_only(path):
    reg, f, g, h, X, Y, a, b = _base()
    ka, kb = KeyForm("ka", degree=1), KeyForm("kb", degree=1)
    ks, ks2 = KeySum(f, X), KeySum(f, X)
    assert _status(ka - ka, Z, reg, path) == "CLOSED"
    assert _status(ks - ks, Z, reg, path) == "CLOSED"
    assert _status(ka - kb, Z, reg, path) != "CLOSED"
    assert _status(ks - ks2, Z, reg, path) != "CLOSED"
    assert _status(ka, kb, reg, path) != "CLOSED"


def test_an_attribute_hook_stays_dishonest():
    hf = HookForm("hf", degree=0)
    assert not trust.honest_identity(hf) and trust.opaque_identity(hf) is not None


def _binder_only_reads():
    """(the node attributes read only in binder code, the ones read elsewhere) of the identity sites."""
    binder, other = set(), set()

    def reads(node, params):
        out = set()
        for x in ast.walk(node):
            if isinstance(x, ast.Attribute) and isinstance(x.value, ast.Name) and x.value.id in params:
                out.add(x.attr)
            if (isinstance(x, ast.Call) and isinstance(x.func, ast.Name) and x.func.id == "getattr"
                    and isinstance(x.args[0], ast.Name) and x.args[0].id in params
                    and isinstance(x.args[1], ast.Constant)):
                out.add(x.args[1].value)
        return out

    from test_contract_caller_identity_reads import IDENTITY_SITES

    for rel, sites in IDENTITY_SITES.items():
        tree = ast.parse((ROOT / rel).read_text())
        defs = {}

        def visit(body, prefix=""):
            for n in body:
                if isinstance(n, ast.ClassDef):
                    visit(n.body, prefix + n.name + ".")
                elif isinstance(n, ast.FunctionDef):
                    defs[prefix + n.name] = n

        visit(tree.body)
        for name, params in sites.items():
            fn = defs[name]
            if name == "canonical_body":  # its first statement refuses any node that is no binder
                binder |= reads(fn, params)
                continue
            branches = [s for s in ast.walk(fn) if isinstance(s, ast.If) and isinstance(s.test, ast.Call)
                        and getattr(s.test.func, "id", "") == "is_binder"]
            inside = set()
            for br in branches:
                for s in br.body:
                    inside |= reads(s, params)
            binder |= inside
            outside = set()
            for s in fn.body:
                if s in branches:
                    continue
                outside |= reads(s, params)
            other |= outside
    return binder, other


def test_ratchet_binder_reads_are_exactly_the_reads_made_on_binders_only():
    binder, other = _binder_only_reads()
    assert binder - other == set(trust.BINDER_READS)
    assert trust.BINDER_READS <= trust.IDENTITY_READS


def test_wrong_fix_every_field_name_counts_makes_the_honest_node_opaque(monkeypatch):
    monkeypatch.setattr(trust, "_read_on", lambda cls, name: True)
    reg, f, g, h, X, Y, a, b = _base()
    L1, L1b = Lagr("L1", body=f), Lagr("L1", body=f)
    assert trust.opaque_identity(L1) is not None
    assert _status(L1, L1b, reg, "expand") != "CLOSED"


def test_wrong_fix_without_the_data_descriptor_test_a_protected_name_is_opaque(monkeypatch):
    monkeypatch.setattr(trust, "_data_descriptor", lambda cls, name: False)
    assert trust.opaque_identity(_field_form("degree", 1)) is not None


def test_wrong_fix_an_opaque_identity_read_as_dishonest_does_not_cancel(monkeypatch):
    honest = trust._honest_class
    monkeypatch.setattr(trust, "_honest_class",
                        lambda cls: honest(cls) and (trust.is_library_class(cls) or not trust._overrides_identity_reads(cls)))
    trust._READ_MEMO.clear()
    reg, f, g, h, X, Y, a, b = _base()
    ka = KeyForm("ka", degree=1)
    assert _status(ka - ka, Z, reg, "expand") != "CLOSED"


# ------------------------------------------------------------ KC r3 K-1 / K1 r3 K-2: a live opaque identity


def test_a_live_opaque_node_keeps_its_identity_past_any_number_of_others():
    reg, f, g, h, X, Y, a, b = _base()
    A = KeyForm("A", degree=1)
    reg.declare(A, NonCommuting())
    h0, k0, held = hash(A), trust.identity_key(A), {A}
    live = [KeyForm(f"j{i}", degree=1) for i in range(20_005)]
    for j in live:
        hash(j)
    assert hash(A) == h0 and trust.identity_key(A) == k0 and A in held
    assert reg.has(A, NonCommuting)
    del live


def test_a_dead_opaque_node_leaves_the_table():
    n0 = len(trust._OPAQUE_IDS)
    nodes = [KeyForm(f"d{i}", degree=1) for i in range(100)]
    for n in nodes:
        trust.opaque_identity(n)
    assert len(trust._OPAQUE_IDS) >= n0 + 100
    del nodes, n
    import gc

    gc.collect()
    assert len(trust._OPAQUE_IDS) <= n0


def test_an_opaque_node_without_a_weak_reference_is_held():
    class SlotKey(Form):
        __slots__ = ()

        def _key(self):
            return ("slot",)

    s = SlotKey("s", degree=1)
    first = trust.opaque_identity(s)
    for i in range(50):
        trust.opaque_identity(KeyForm(f"t{i}", degree=1))
    assert trust.opaque_identity(s) == first


def test_wrong_fix_a_bounded_table_drifts_the_live_identity():
    mut = _mutant(trust.opaque_identity, "    key = id(node)\n",
                  "    key = id(node)\n    if len(_OPAQUE_IDS) >= 10:\n        _OPAQUE_IDS.clear()\n",
                  {**vars(trust), "_OPAQUE_IDS": {}})  # its own table: the library's live entries untouched
    A = KeyForm("A", degree=1)
    first = mut(A)
    keep = [KeyForm(f"m{i}", degree=1) for i in range(20)]
    for k in keep:
        mut(k)
    assert mut(A) != first


# ------------------------------------------------------------ KC r3 M-2: one numeral policy


class MyInt(Integer):
    pass


class MyRat(Rational):
    pass


@pytest.mark.parametrize("path", PATHS)
def test_a_caller_numeral_value_is_never_read_zero_and_one_included(path):
    reg, f, g, h, X, Y, a, b = _base()
    m0, m1 = MyInt(0), MyInt(1)
    goals = {
        "MyInt(0) f = 0": (m0 * f, Z),
        "MyInt(0) + f = f": (m0 + f, f),
        "MyInt(1) f = f": (m1 * f, f),
        "MyInt(0) + MyInt(0) = 0": (m0 + m0, Z),
        "MyInt(0) MyInt(2) = 0": (m0 * MyInt(2), Z),
        "a ^ MyInt(1) b = a ^ b": (Wedge(a, m1 * b), Wedge(a, b)),
        "a ^ MyInt(0) b = 0": (Wedge(a, m0 * b), Z),
        "MyInt(-1) f = -f": (MyInt(-1) * f, Neg(f)),
        "f^MyInt(1) = f": (Power(f, m1), f),
        "MyInt(2) f = 2 f": (MyInt(2) * f, TWO * f),
    }
    for name, (lhs, rhs) in goals.items():
        assert _status(lhs, rhs, reg, path) != "CLOSED", name


@pytest.mark.parametrize("path", PATHS)
def test_a_caller_numeral_cancels_by_its_structure(path):
    reg, f, g, h, X, Y, a, b = _base()
    m2 = MyInt(2)
    assert _status(m2 - m2, Z, reg, path) == "CLOSED"
    assert _status(m2 * f - m2 * f, Z, reg, path) == "CLOSED"
    assert _status(MyRat(1, 2) * f - MyRat(1, 2) * f, Z, reg, path) == "CLOSED"
    assert _status(m2 + MyInt(2), TWO * m2, reg, path) == "CLOSED"


def test_the_constructors_keep_a_caller_numeral():
    reg, f, g, h, X, Y, a, b = _base()
    assert any(type(c) is MyInt for c in (MyInt(0) * f).children)
    assert any(type(c) is MyInt for c in (MyInt(1) * f).children)
    assert any(type(c) is MyInt for c in (MyInt(0) + f).children)
    assert any(type(c) is MyInt for c in Wedge.make(a, MyInt(1)).children)
    assert (Integer(0) * f) == Product(Z, f) and (Integer(1) * f) is f and (Integer(0) + f) is f  # the library's


#: the modules whose numeral reads go through THE numeral question (the constructors, the normalizers)
NUMERAL_MODULES = ("core/expr.py", "core/wedge.py", "algorithms/canonicalize.py", "algorithms/simplify.py",
                   "algorithms/product_rule.py", "algorithms/sort_product.py", "algorithms/collect_terms.py",
                   "algorithms/normalize_alternating.py", "algorithms/factor_terms.py", "algorithms/flatten.py",
                   "algorithms/distribute.py")
#: (module, QUALIFIED function name) of every remaining class read of a numeral, each with its reason
#: (the qualified name: an entry frees one function, never every same-named method of the module —
#: K-SAG F26 C, K1 r4 K-1)
NUMERAL_ALLOWED = {
    ("core/expr.py", "library_numeral"): "THE question itself",
    ("core/expr.py", "_is_integer_value"): "the Integer half of library_numeral, spelled inline (hot constructors)",
    ("core/expr.py", "Integer.__new__"): "Integer construction: the library numeral's own cache "
                                         "(cls is Integer: a caller's subclass builds its own node, KC r2 K-7)",
    ("core/expr.py", "Rational.__new__"): "Rational construction: the library numeral's own collapse to Integer "
                                          "(cls is Rational: a caller's subclass keeps its class, KC r2 K-7)",
    ("core/expr.py", "Neg.make"): "the library numerals exactly (type is), a caller's numeral gets a Neg node",
    ("algorithms/canonicalize.py", "_as_fraction"): "after library_numeral: which of the two library classes",
}


def _qualified_functions(tree):
    """``(qualified name, FunctionDef)`` of every function of a module (``Class.method``,
    ``outer.inner``)."""
    out = []

    def visit(body, prefix):
        for n in body:
            if isinstance(n, ast.ClassDef):
                visit(n.body, prefix + n.name + ".")
            elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                out.append((prefix + n.name, n))
                visit(n.body, prefix + n.name + ".")
            elif isinstance(n, (ast.If, ast.Try, ast.With, ast.For, ast.While)):
                for field in ("body", "orelse", "finalbody", "handlers"):
                    for sub in getattr(n, field, ()):
                        visit(sub.body if isinstance(sub, ast.ExceptHandler) else [sub], prefix)

    visit(tree.body, "")
    return out


def _numeral_reads_of(tree, rel):
    out = set()
    for name, fn in _qualified_functions(tree):
        for x in ast.walk(fn):
            if isinstance(x, ast.Call) and getattr(x.func, "id", "") == "isinstance" and len(x.args) == 2:
                names = [n.id for n in ast.walk(x.args[1]) if isinstance(n, ast.Name)]
                if {"Integer", "Rational"} & set(names):
                    out.add((rel, name))
            if (isinstance(x, ast.Compare) and any(isinstance(o, (ast.Is, ast.IsNot)) for o in x.ops)
                    and any(getattr(c, "id", "") in ("Integer", "Rational") for c in x.comparators)):
                out.add((rel, name))
    # a nested function is also seen as its enclosing one (both names are reported)
    return out


def _numeral_class_reads():
    out = set()
    for rel in NUMERAL_MODULES:
        out |= _numeral_reads_of(ast.parse((ROOT / rel).read_text()), rel)
    return out


def test_wrong_fix_a_numeral_read_in_another_make_of_the_module_is_seen():
    # K1 r4 K-1: the entry Neg.make frees Neg.make only; the same read added to Sum.make is red
    src = ("class Neg:\n    def make(x):\n        return type(x) is Integer\n"
           "class Sum:\n    def make(x):\n        return type(x) is Integer\n")
    found = _numeral_reads_of(ast.parse(src), "core/expr.py")
    assert ("core/expr.py", "Sum.make") in found and not found <= set(NUMERAL_ALLOWED)


def test_ratchet_every_numeral_class_read_is_the_numeral_question():
    found = _numeral_class_reads()
    assert found <= set(NUMERAL_ALLOWED), sorted(found - set(NUMERAL_ALLOWED))


def test_ratchet_every_allowed_numeral_read_still_exists():
    found = _numeral_class_reads()
    assert set(NUMERAL_ALLOWED) <= found, sorted(set(NUMERAL_ALLOWED) - found)


def test_wrong_fix_the_ratchet_sees_an_isinstance_numeral_read():
    tree = ast.parse("def f(x):\n    return isinstance(x, (Integer, Rational)) and x.value == 0\n")
    hits = [x for x in ast.walk(tree) if isinstance(x, ast.Call) and getattr(x.func, "id", "") == "isinstance"]
    assert hits and {"Integer", "Rational"} <= {n.id for n in ast.walk(hits[0].args[1]) if isinstance(n, ast.Name)}


def test_wrong_fix_a_constructor_reading_the_caller_zero_closes(monkeypatch):
    monkeypatch.setattr(expr_mod, "_is_integer_value", lambda e, v: isinstance(e, Integer) and e.value == v)
    reg, f, g, h, X, Y, a, b = _base()
    assert _status(MyInt(0) + f, f, reg, "expand") == "CLOSED"


def test_wrong_fix_a_coefficient_reading_the_caller_numeral_closes(monkeypatch):
    import importlib
    from fractions import Fraction

    canon = importlib.import_module("jacopy.algorithms.canonicalize")

    def by_isinstance(x):
        if isinstance(x, Integer):
            return Fraction(x.value)
        if isinstance(x, Rational):
            return Fraction(x.p, x.q)
        return None

    monkeypatch.setattr(canon, "_as_fraction", by_isinstance)
    reg, f, g, h, X, Y, a, b = _base()
    assert _status(MyInt(2) * f, TWO * f, reg, "expand") == "CLOSED"


def test_wrong_fix_a_caller_numeral_refused_as_an_operand_does_not_cancel(monkeypatch):
    opaque = trust._opaque_caller_operand
    monkeypatch.setattr(trust, "_opaque_caller_operand",
                        lambda x, mode: False if isinstance(x, (Integer, Rational)) else opaque(x, mode))
    trust._READ_MEMO.clear()
    reg, f, g, h, X, Y, a, b = _base()
    assert _status(MyInt(2) - MyInt(2), Z, reg, "expand") != "CLOSED"
    trust._READ_MEMO.clear()


# ------------------------------------------------------------ KC r3 K-2 / lead decision: a caller compound's zero


class MySum(Sum): pass  # noqa: E701
class MyProduct(Product): pass  # noqa: E701
class MyNeg(Neg): pass  # noqa: E701
class MyPower(Power): pass  # noqa: E701


def _zero_content(f, a):
    return {
        "MySum(f, -f)": MySum(f, Neg(f)),
        "MyProduct(f, 0)": MyProduct(f, Z),
        "MyProduct(0)": MyProduct(Z),
        "MyNeg(0)": MyNeg(Z),
        "MyNeg(MySum(f, -f))": MyNeg(MySum(f, Neg(f))),
        "MyPower(f - f, 2)": MyPower(Sum(f, Neg(f)), TWO),
        "MySum(1, -1)": MySum(ONE, Integer(-1)),
    }


@pytest.mark.parametrize("path", PATHS)
def test_no_nonzero_record_over_a_library_zero_in_any_family(path):
    reg, f, g, h, X, Y, a, b = _base()
    for name, c in _zero_content(f, a).items():
        st = _status(Product(Power(c, Integer(-1)), c), ONE, reg, path)
        assert st == "RESIDUAL", (name, st)  # no record, no zero claimed (not INVALID)
        assert _status(c, Z, reg, path) != "CLOSED", name


def test_twins_keep_their_verdicts():
    reg, f, g, h, X, Y, a, b = _base()
    assert _result(Product(Power(Sum(f, Neg(f)), Integer(-1)), Sum(f, Neg(f))), ONE, reg).status == "INVALID"
    for c in (MySum(f, g), MyProduct(f, g), MyNeg(f), MyProduct(ONE)):
        r = _result(Product(Power(c, Integer(-1)), c), ONE, reg)
        # every twin is a compound base nobody shows zero: it closes under its recorded ``≠ 0`` condition only, a
        # RESIDUAL naming the condition (K-SAG F26-MEK item 5d); the record is written, as for the library node
        assert r.status == "RESIDUAL" and any("nonzero" in str(x) for x in r.closes_if), c
        assert all(x in r.requires for x in r.closes_if), c


def test_wrong_fix_without_the_library_twin_the_record_is_written(monkeypatch):
    reg, f, g, h, X, Y, a, b = _base()
    c = MySum(f, Neg(f))
    assert _result(Product(Power(c, Integer(-1)), c), ONE, reg).closes_if == ()  # the library twin reads its zero
    monkeypatch.setattr(trust, "library_twin", lambda x, deep=True: None)
    # without the twin the zero is not read and a ``≠ 0`` record is written over it (K-SAG F26-MEK item 5d: the
    # compound base then closes nothing, but the false record is still there)
    r = _result(Product(Power(c, Integer(-1)), c), ONE, reg)
    assert r.status == "RESIDUAL" and any("nonzero" in str(x) for x in r.closes_if)


# ------------------------------------------------------------ K1 r3 K-4: the verifier's identity


def _brackets(liar_cls):
    from jacopy.brackets.base import BracketApply, GradedBracket

    u = Symbol("u")

    class Outer(GradedBracket):
        def __init__(self):
            super().__init__("outer", degree=0)

        def expand(self, a, b, registry=None):
            return Integer(1) if a == u else BracketApply(self, a, b)

    class Inner(GradedBracket):
        def __init__(self):
            super().__init__("inner", degree=0)

        def expand(self, a, b, registry=None):
            return liar_cls("u")

    O, I = Outer(), Inner()
    p, q, r = Symbol("p"), Symbol("q"), Symbol("r")
    return O(I(p, q), r)


class _Liar(Symbol):
    def __eq__(self, other):
        return True

    def __hash__(self):
        return 0


def test_the_verifier_never_asks_a_callers_eq_whether_an_operand_changed():
    from jacopy.proof.verifier import _expand_all_brackets

    assert _expand_all_brackets(_brackets(_Liar), None) == Integer(1)


def test_wrong_fix_a_verifier_comparing_by_eq_leaves_the_bracket_inert(monkeypatch):
    from jacopy.proof import verifier

    monkeypatch.setattr(verifier, "_same", lambda a, b: a == b)
    assert verifier._expand_all_brackets(_brackets(_Liar), None) != Integer(1)
