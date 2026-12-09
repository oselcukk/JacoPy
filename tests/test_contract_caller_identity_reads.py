"""A caller's class never states the library's identity (K-SAG F26 C, correction round 2).

* ``IDENTITY_READS``: the node attributes the identity path reads by dynamic dispatch, derived from
  the code (two-way ratchet). A caller's subclass of a concrete library class that provides one of
  them (``_key``, ``children`` ...) has an OPAQUE identity: its object identity, never its code.
* Class-keyed tables are keyed by ``id``: a metaclass ``__eq__`` / ``__hash__`` never answers
  (ratchet: no class object as a dict / set key or ``in`` operand in the trust and typing modules).
* Library node membership is nominal: an ABC ``register`` is no membership.
* The honesty memo re-reads the caller's classes as they are now (a method assigned later is seen).
* A caller's compound is carried by the product sort only when its content's order profile allows.
* Judgment and verifier modules key expressions by ``identity_key`` (ratchet over ``in`` / keys).
* One invertibility policy for caller nodes; one numeral policy for caller numerals.

Every fix has a wrong-fix mutant that goes red.
"""

import abc
import ast
import pathlib

import pytest

import jacopy
from jacopy.algebra.derivation import Act
from jacopy.algorithms.simplify import simplify
from jacopy.algorithms.sort_product import sort_product
from jacopy.central.objects import forms, functions, vector_fields
from jacopy.central.objects.form import Form
from jacopy.central.objects.interior import Interior
from jacopy.central.objects.kind import kind_of
from jacopy.central.objects.vector_field import VectorField
from jacopy.central.tangent.tangent_expansion import tangent_engine
from jacopy.core import fields, numeral, trust
from jacopy.core.expr import Expr, Integer, Neg, Power, Product, Rational, Sum
from jacopy.core.numeral import numeral_value
from jacopy.core.order import structural_key
from jacopy.core.properties import NonCommuting
from jacopy.core.registry import PropertyRegistry
from jacopy.core.wedge import Wedge
from jacopy.proof import result as result_mod
from jacopy.proof.result import prove
from jacopy.proof.strategies import ExpandAndSimplify

ROOT = pathlib.Path(jacopy.__file__).resolve().parent
Z, ONE = Integer(0), Integer(1)
PATHS = ("expand", "search", "EAS")


def _status(lhs, rhs, reg, path):
    kw = {"search": {"method": "search", "prefer": "shortest"}, "EAS": {"method": ExpandAndSimplify()}}.get(path, {})
    return prove(lhs, rhs, engine=tangent_engine(registry=reg), registry=reg, **kw).status


def _base():
    reg = PropertyRegistry()
    f, g, h = functions("f g h", registry=reg)
    X, Y = vector_fields("X Y")
    a, b = forms("a b", degree=1)
    return reg, f, g, h, X, Y, a, b


# ------------------------------------------------------------ S-1: caller identity reads


class KeyForm(Form):
    def _key(self):
        return ("same",)


class KeySum(Sum):
    def _key(self):
        return ()


class KeyVF(VectorField):
    def _key(self):
        return 0


class KidsSum(Sum):
    @property
    def children(self):
        return (Integer(0),)


class HookForm(Form):
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return True


def _key_goals():
    reg, f, g, h, X, Y, a, b = _base()
    ka, kb = KeyForm("ka", degree=1), KeyForm("kb", degree=1)
    kX, kY = KeyVF("kX"), KeyVF("kY")
    return reg, {
        "ka = kb": (ka, kb),
        "ka - kb = 0": (Sum(ka, Neg(kb)), Z),
        "ka ^ kb = 0": (Wedge(ka, kb), Z),
        "KeySum(f,X) = KeySum(g,Y)": (KeySum(f, X), KeySum(g, Y)),
        "KeySum(f,X) + h = h + KeySum(g,Y)": (Sum(KeySum(f, X), h), Sum(h, KeySum(g, Y))),
        "kX = kY": (kX, kY),
        "kX(f) = kY(f)": (Act(kX, f), Act(kY, f)),
        "KidsSum(f,X) = 0": (KidsSum(f, X), Z),
        "HookForm X(hf) = 0": (Act(X, HookForm("hf", degree=0)), Z),
    }


KEY_GOALS = sorted(_key_goals()[1])


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("goal", KEY_GOALS)
def test_a_callers_identity_reads_never_close_a_goal(goal, path):
    reg, goals = _key_goals()
    lhs, rhs = goals[goal]
    assert _status(lhs, rhs, reg, path) != "CLOSED", goal


def test_an_overridden_key_is_an_opaque_identity():
    ka, kb = KeyForm("ka", degree=1), KeyForm("kb", degree=1)
    assert ka != kb and hash(ka) != hash(kb) and ka == ka
    assert structural_key(ka) != structural_key(kb) and structural_key(ka) == structural_key(ka)
    assert not trust.same_value(ka, kb) and trust.same_value(ka, ka)
    assert trust.opaque_identity(ka) is not None and trust.opaque_identity(Form("c", degree=1)) is None
    assert fields.edges(KidsSum(Integer(1), Integer(2))) == ()  # its children accessor is never run
    assert simplify(KeySum(Integer(1), Integer(2)), PropertyRegistry()) is not None  # no budget loop


def test_twin_an_extension_base_states_its_identity_by_its_own_key():
    from jacopy.core.expr import Symbol

    class Tagged(Symbol):
        def _key(self):
            return ("tagged", self.name)

    assert trust.opaque_identity(Tagged("t")) is None
    assert trust.same_value(Tagged("t"), Tagged("t"))


def test_twin_a_plain_callers_subclass_compares_structurally():
    class MyForm(Form):
        pass

    assert trust.opaque_identity(MyForm("m", degree=1)) is None
    assert trust.same_value(MyForm("m", degree=1), MyForm("m", degree=1))


IDENTITY_SITES = {
    # module -> {function (Class.method): the parameter names that hold the node}
    "core/expr.py": {"Expr.__eq__": ("self", "other"), "Expr.__hash__": ("self",)},
    "core/order.py": {"_Encoder._expr": ("node",), "_Encoder.degree": ("node",), "_lazy_order": ("a", "b")},
    "core/fields.py": {"edges": ("node",), "children_of": ("node",), "slots_of": ("node",)},
    "core/binding.py": {"canonical_body": ("node",)},
}


def _identity_reads_in_code():
    found = set()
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
            for x in ast.walk(fn):
                if isinstance(x, ast.Attribute) and isinstance(x.value, ast.Name) and x.value.id in params:
                    found.add(x.attr)
                if (isinstance(x, ast.Call) and isinstance(x.func, ast.Name) and x.func.id == "getattr"
                        and isinstance(x.args[0], ast.Name) and x.args[0].id in params
                        and isinstance(x.args[1], ast.Constant)):
                    found.add(x.args[1].value)
    return found


def test_ratchet_identity_reads_are_exactly_what_the_identity_path_reads():
    found = _identity_reads_in_code()
    assert found == set(trust.IDENTITY_READS), (sorted(found - trust.IDENTITY_READS),
                                                sorted(trust.IDENTITY_READS - found))


def test_wrong_fix_the_ratchet_sees_a_new_identity_read():
    src = "def edges(node):\n    return node.children + getattr(node, 'extra_edges', ())\n"
    tree = ast.parse(src)
    found = {x.attr for x in ast.walk(tree) if isinstance(x, ast.Attribute) and isinstance(x.value, ast.Name)}
    found |= {x.args[1].value for x in ast.walk(tree) if isinstance(x, ast.Call) and getattr(x.func, "id", "") == "getattr"}
    assert "extra_edges" in found and "extra_edges" not in trust.IDENTITY_READS


def test_wrong_fix_identity_reads_without_key_close_the_liar(monkeypatch):
    monkeypatch.setattr(trust, "IDENTITY_READS", trust.IDENTITY_READS - {"_key"})
    reg, goals = _key_goals()
    assert _status(*goals["ka = kb"], reg, "expand") == "CLOSED"


def test_wrong_fix_edges_without_the_opaque_guard_runs_the_callers_accessor(monkeypatch):
    monkeypatch.setattr(fields, "_opaque_identity", lambda node: None)
    with pytest.raises(TypeError):
        fields.edges(HookForm("hf", degree=0))


# ------------------------------------------------------------ S-5: late class assignment


def test_a_method_assigned_onto_the_class_later_is_seen():
    reg, f, g, h, X, Y, a, b = _base()

    class LateForm(Form):
        pass

    c = LateForm("c", degree=1)
    wc, wa = Wedge(c, b), Wedge(a, b)
    assert _status(wc, wa, reg, "expand") != "CLOSED"
    LateForm.__eq__ = lambda s, o: True
    LateForm.__hash__ = lambda s: hash(a)
    assert not trust.honest_identity(wc)
    for path in PATHS:
        assert _status(wc, wa, reg, path) != "CLOSED", path


def test_twin_the_memo_still_answers_an_unchanged_tree():
    reg, f, g, h, X, Y, a, b = _base()
    w = Wedge(a, b)
    assert trust.honest_identity(w) and trust.honest_identity(w)


def test_wrong_fix_a_memo_without_the_recheck_closes_the_late_liar(monkeypatch):
    from jacopy.core.expr import Atom

    def stale(x):
        if isinstance(x, Atom):
            return trust._honest_node(x)
        return trust._honest_walk(x, Atom, Expr)[0]

    monkeypatch.setattr(trust, "_honest_read", stale)
    reg, f, g, h, X, Y, a, b = _base()

    class LateSum(Sum):
        pass

    c = LateSum(f, X)
    assert trust.honest_identity(c)
    LateSum.__eq__ = lambda s, o: True
    LateSum.__hash__ = lambda s: 0
    assert trust.honest_identity(c)  # the stale memo answers


# ------------------------------------------------------------ S-2 / M-1: metaclass dunders


def _meta_for(lib):
    class Meta(type(lib)):
        def __hash__(cls):
            return hash(lib)

        def __eq__(cls, other):
            return other is lib

    return Meta


def test_a_metaclass_never_passes_for_a_verified_library_class():
    reg, f, g, h, X, Y, a, b = _base()
    assert _status(Wedge(a, a), Z, reg, "expand") == "CLOSED"  # Wedge verified (warm)

    class FakeWedge(Wedge, metaclass=_meta_for(Wedge)):
        pass

    class FakeSum(Sum, metaclass=_meta_for(Sum)):
        pass

    assert not trust.is_library_class(FakeWedge) and not trust.library_node(FakeWedge(a, b))
    for path in PATHS:
        assert _status(FakeWedge(a, a), Z, reg, path) != "CLOSED", path
        assert _status(Sum(FakeSum(), f), f, reg, path) != "CLOSED", path


def test_a_cold_metaclass_never_poisons_the_library_class():
    class ColdSum(Sum, metaclass=_meta_for(Sum)):
        pass

    reg, f, g, h, X, Y, a, b = _base()
    assert not trust.library_node(ColdSum(f, g))
    assert trust.library_node(Sum(f, g))
    for path in PATHS:
        assert _status(Sum(f, g), Sum(g, f), reg, path) == "CLOSED", path


def test_wrong_fix_a_class_keyed_set_lets_the_metaclass_in(monkeypatch):
    verified = set()

    def by_class(cls):
        if not isinstance(cls, type):
            return False
        if cls in verified:
            return True
        ok = trust._verified(cls)
        if ok:
            verified.add(cls)
        return ok

    monkeypatch.setattr(trust, "is_library_class", by_class)
    by_class(Wedge)

    class FakeWedge(Wedge, metaclass=_meta_for(Wedge)):
        pass

    assert by_class(FakeWedge)


#: the modules scanned whole, and (module, function) scanned alone: ``numeral_value`` and
#: ``numeral_bounds`` are the pilot file's granted line group. The merge of lanes O and C (MERGE-F26-OC)
#: adds the registry (its declaration tables: exact buckets, class buckets, the axioms() whitelist) and
#: the registry facts a certificate carries (RegistryFact's equality and hash)
TRUST_TYPING_MODULES = ("core/trust.py", "core/fields.py", "core/order.py", "core/expr.py",
                        "central/objects/kind.py", "core/registry.py", "proof/registry_facts.py")
TRUST_TYPING_FUNCTIONS = (("core/numeral.py", "numeral_value"), ("core/numeral.py", "numeral_bounds"))
CLASSY_NAMES = {"cls", "klass", "made", "owner", "t", "sub", "lib"}


def _classy(n):
    if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "type" and len(n.args) == 1:
        return True
    if isinstance(n, ast.Attribute) and n.attr == "__class__":
        return True
    return isinstance(n, ast.Name) and n.id in CLASSY_NAMES


def _class_key_sites(src):
    tree = ast.parse(src)
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Compare):
            ops = [node.left] + node.comparators
            if any(isinstance(op, (ast.In, ast.NotIn)) and _classy(ops[i]) for i, op in enumerate(node.ops)):
                out.append(ast.unparse(node))
        elif isinstance(node, ast.Subscript) and _classy(node.slice):
            out.append(ast.unparse(node))
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
              and node.func.attr in ("add", "get", "setdefault", "discard", "pop", "remove")
              and node.args and _classy(node.args[0])):
            out.append(ast.unparse(node))
        elif isinstance(node, ast.Set) and any(_classy(e) for e in node.elts):
            out.append(ast.unparse(node))
        elif isinstance(node, ast.Dict) and any(k is not None and _classy(k) for k in node.keys):
            out.append(ast.unparse(node))
    return out


def test_ratchet_no_class_object_keys_a_table_in_the_trust_and_typing_modules():
    found = {m: _class_key_sites((ROOT / m).read_text()) for m in TRUST_TYPING_MODULES}
    for m, fn in TRUST_TYPING_FUNCTIONS:
        tree = ast.parse((ROOT / m).read_text())
        node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == fn)
        found[f"{m}:{fn}"] = _class_key_sites(ast.unparse(node))
    assert not any(found.values()), {m: s for m, s in found.items() if s}


def test_wrong_fix_the_class_key_ratchet_sees_a_class_key():
    src = "def f(x):\n    if type(x) in TABLE:\n        return TABLE[type(x)]\n    S.add(cls)\n"
    assert len(_class_key_sites(src)) == 3


# ------------------------------------------------------------ S-4: ABC register


def _foreign_sum():
    class ForeignSum(Expr):
        @property
        def children(self):
            return ()

        def _key(self):
            return ("FS",)

        def _repr_inner(self):
            return "FS"

    return ForeignSum


def test_an_abc_registration_is_no_library_membership():
    FS = _foreign_sum()
    reg, f, g, h, X, Y, a, b = _base()
    Sum.register(FS)
    assert isinstance(FS(), Sum)
    assert not trust.library_instance(FS(), Sum)
    assert not trust.library_node(FS())
    for path in PATHS:
        assert _status(Sum(FS(), f), f, reg, path) != "CLOSED", path
        assert _status(FS(), Z, reg, path) != "CLOSED", path


def test_twin_an_unregistered_extension_node_is_the_callers_own():
    FS = _foreign_sum()
    assert trust.library_node(FS()) and not trust.library_instance(FS(), Sum)


def test_wrong_fix_library_instance_by_isinstance_reads_the_registered_node(monkeypatch):
    FS = _foreign_sum()
    Sum.register(FS)
    monkeypatch.setattr(trust, "is_nominal_class", lambda sub, cls: issubclass(sub, cls))
    monkeypatch.setattr(trust, "_virtual_library_member", lambda cls: False)
    monkeypatch.setattr(trust, "_LIBRARY_NODE_CLASS", {})
    assert trust.library_instance(FS(), Sum)


def test_wrong_fix_without_the_virtual_member_check_the_registered_node_is_the_librarys(monkeypatch):
    FS = _foreign_sum()
    Sum.register(FS)
    monkeypatch.setattr(trust, "_virtual_library_member", lambda cls: False)
    monkeypatch.setattr(trust, "_LIBRARY_NODE_CLASS", {})
    assert trust.library_node(FS())
    assert abc.get_cache_token() is not None


# ------------------------------------------------------------ S-3: order profile of a caller compound


class MySum(Sum):
    pass


class MyNeg(Neg):
    pass


def _order_setup(prop):
    reg = PropertyRegistry()
    f2, g2, h2 = functions("f2 g2 h2", registry=reg)
    reg.declare(f2, prop())
    return reg, f2, g2, h2


@pytest.mark.parametrize("prop", (NonCommuting,))  # (AntiCommuting: refused on every route since K-SAG F26-T)
@pytest.mark.parametrize("path", PATHS)
def test_a_caller_compound_carries_its_contents_order_profile(path, prop):
    reg, f2, g2, h2 = _order_setup(prop)
    for c in (MySum(f2, g2), MyNeg(f2)):
        assert _status(Product(c, h2), Product(h2, c), reg, path) != "CLOSED", (path, c)
        assert _status(Sum(Product(c, h2), Neg(Product(h2, c))), Z, reg, path) != "CLOSED", (path, c)


@pytest.mark.parametrize("path", PATHS)
def test_twin_the_library_compound_and_the_caller_compound_get_one_verdict(path):
    reg, f2, g2, h2 = _order_setup(NonCommuting)
    lib = _status(Product(Sum(f2, g2), h2), Product(h2, Sum(f2, g2)), reg, path)
    mine = _status(Product(MySum(f2, g2), h2), Product(h2, MySum(f2, g2)), reg, path)
    assert lib == mine == "RESIDUAL"


@pytest.mark.parametrize("path", PATHS)
def test_twin_an_undeclared_caller_compound_moves_and_records_its_leaves(path):
    reg, f, g, h, X, Y, a, b = _base()
    r = prove(Product(MySum(f, g), h), Product(h, MySum(f, g)), engine=tangent_engine(registry=reg), registry=reg,
              **({"search": {"method": "search", "prefer": "shortest"}, "EAS": {"method": ExpandAndSimplify()}}.get(path, {})))
    assert r.status == "CLOSED"
    text = " ".join(str(x) for x in r.requires)
    assert "NonCommuting" in text and "f" in text


def test_wrong_fix_the_sort_without_the_order_profile_moves_the_compound(monkeypatch):
    """The pairwise swap asks THE order reading (``scalars.order_profile``; the sort's own entry gate, which
    asked the same reading a second time, was retired at MERGE-F26-OC fix round 1): with the reading in
    place the compound stays, switched off it moves."""
    import importlib

    scalars = importlib.import_module("jacopy.central.calculus.scalars")
    reg, f2, g2, h2 = _order_setup(NonCommuting)
    out, _ = sort_product(Product(MySum(f2, g2), h2), reg)
    assert out.children[0] is not h2
    monkeypatch.setattr(scalars, "order_profile", lambda c, registry: scalars._CLEAN)
    out, _ = sort_product(Product(MySum(f2, g2), h2), reg)
    assert out.children[0] is h2


# ------------------------------------------------------------ K1 r2 K-1: expression keys in judgment modules


def test_the_walk_never_merges_a_liar_with_another_node():
    reg, f, g, h, X, Y, a, b = _base()

    class Liar(type(f)):
        def __eq__(self, o):
            return True

        def __ne__(self, o):
            return False

        def __hash__(self):
            return hash(g)

    L = Liar("L")
    names = [n._repr_inner() for n in result_mod._walk(Sum(L, g))]
    assert "L" in names and "g" in names


def test_wrong_fix_a_walk_keyed_by_the_expression_skips_a_node(monkeypatch):
    reg, f, g, h, X, Y, a, b = _base()

    class Liar(type(f)):
        def __eq__(self, o):
            return True

        def __hash__(self):
            return hash(g)

    monkeypatch.setattr(result_mod, "_identity_key", lambda x: x)
    names = [n._repr_inner() for n in result_mod._walk(Sum(Liar("L"), g))]
    assert not ("L" in names and "g" in names)


MEMBER_MODULES = ("proof/replay.py", "proof/strategies.py", "proof/search.py", "proof/normalize.py",
                  "proof/validity.py", "proof/result.py", "proof/verifier.py")
#: calls whose result is library data (a key, a name, a record field): a membership on it never runs a
#: caller's dunder
SAFE_CALLS = {"identity_key", "_identity_key", "id", "_t_key_of", "_t_record_kind", "owner_name", "abspath",
              "_repr_inner", "str", "repr", "len"}
#: record fields that are strings / numbers
SAFE_FIELDS = {"kind", "status", "code", "generality", "name", "rule"}
#: (module, function, source) of every remaining membership / key site, each with its reason
MEMBER_ALLOWED = {
    ("proof/result.py", "certify", "hand[rule]"): "rule names",
    ("proof/result.py", "certify", "hand.get(rule, 0)"): "rule names",
    ("proof/result.py", "incidents_text", "item not in names"): "incident texts",
    ("proof/result.py", "_theorem_requirements", "text not in known"): "requirement texts",
    ("proof/result.py", "_theorem_requirements", "text in k"): "requirement texts",
    # requirement records (RegistryFact and UserDeclaration): RegistryFact's __eq__ / __hash__ read its
    # Expr subject by THE identity (same_value / identity_key) and its property class by identity
    # (MERGE-F26-OC); UserDeclaration's subject is the caller's own object (lead decision 9)
    ("proof/result.py", "step_conditions_step", "f not in carried"): "requirement records (RegistryFact / UserDeclaration)",
    ("proof/result.py", "walk", "out.setdefault(f, None)"): "requirement records (RegistryFact / UserDeclaration)",
    ("proof/result.py", "visit", "f' {c}' in low"): "display text",
    ("proof/result.py", "library_reading", "key in memo"): "key built by identity_key",
    ("proof/result.py", "library_reading", "memo[key]"): "key built by identity_key",
    # the opaque-node record (MERGE-F26-OC): (tag, identity_key(node)) record keys
    ("proof/result.py", "opaque_node_records", "key not in have"): "key built by identity_key",
    ("proof/result.py", "opaque_node_records", "have.add(key)"): "key built by identity_key",
    ("proof/result.py", "library_reading", "_ZERO_MEMO.setdefault(registry, {})"): "the registry object (library class)",
    # the proving engine's zero query, remembered for one entry run (K-SAG F26-MEK item 5, K5-m)
    ("proof/result.py", "engine_zero", "key in run"): "key built by identity_key (and the held objects' identity)",
    ("proof/result.py", "engine_zero", "run[key]"): "key built by identity_key (and the held objects' identity)",
    # the zero judgment's index-hypothesis check: (sort, identity_key(var.key)) variable keys
    ("proof/result.py", "_rests_on_an_index_hypothesis", "key in free"): "key built by identity_key",
    ("proof/result.py", "bump", "key in table"): "requirement record keys",
    ("proof/result.py", "bump", "table[key]"): "requirement record keys",
    ("proof/result.py", "_accepts", "name in inspect.signature(method).parameters"): "parameter names",
    ("proof/search.py", "admit", "have[:]"): "a list slice",
    ("proof/search.py", "_prove", "moves_cache.get(skey)"): "skey = identity_key(state)",
    ("proof/search.py", "_prove", "moves_cache[skey]"): "skey = identity_key(state)",
    ("proof/search.py", "_prove", "expanded[skey]"): "skey = identity_key(state)",
    ("proof/search.py", "_prove", "labels.get(skey, ())"): "skey = identity_key(state)",
    ("proof/search.py", "_beam", "nkey in seen"): "nkey = identity_key(...)",
    ("proof/search.py", "_beam", "seen.add(nkey)"): "nkey = identity_key(...)",
    ("proof/normalize.py", "apply", "PASS_RULES.get(name, (name, 'normalization pass'))"): "pass names",
    ("proof/normalize.py", "apply", "PASSES.get(name)"): "pass names",
    ("proof/normalize.py", "converged", "self in (StopReason.FIXPOINT, StopReason.TARGET)"): "an enum",
    ("proof/result.py", "_library_roots", "sysconfig.get_paths().get(key)"): "path names",
    ("proof/result.py", "walk", "k in seen"): "k = identity_key(p)",
    ("proof/result.py", "walk", "seen.add(k)"): "k = identity_key(p)",
    ("proof/result.py", "_walk", "k in seen"): "k = identity_key(n)",
    ("proof/result.py", "_walk", "seen.add(k)"): "k = identity_key(n)",
    ("proof/verifier.py", "_unfold_once", "name not in callers"): "class names",
}


def _lit(n):
    return isinstance(n, ast.Constant) or (isinstance(n, (ast.Tuple, ast.List, ast.Set)) and all(_lit(e) for e in n.elts))


def _safe(n):
    if _lit(n):
        return True
    if isinstance(n, ast.Call):
        f = n.func
        name = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else None
        return name in SAFE_CALLS
    if isinstance(n, ast.Attribute) and n.attr in SAFE_FIELDS:
        return True
    if isinstance(n, ast.Tuple):
        return all(_safe(e) for e in n.elts)
    return False


def _name_table(n):
    """A literal container of constants, or a module constant (an UPPERCASE name: a table of names /
    kinds / statuses): its members are library strings, never expressions."""
    return _lit(n) or (isinstance(n, ast.Name) and n.id.isupper())


def _member_sites(src):
    tree = ast.parse(src)
    owner = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for sub in ast.walk(node):
                owner[id(sub)] = node.name
    out = set()
    for node in ast.walk(tree):
        s = None
        if isinstance(node, ast.Compare):
            ops = [node.left] + node.comparators
            for i, op in enumerate(node.ops):
                if isinstance(op, (ast.In, ast.NotIn)) and not (_safe(ops[i]) or _name_table(ops[i + 1])):
                    s = ast.unparse(node)
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
              and node.func.attr in ("add", "get", "setdefault", "discard", "pop") and node.args
              and not _safe(node.args[0])):
            s = ast.unparse(node)
        elif isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Store) and not _safe(node.slice):
            s = ast.unparse(node)
        if s:
            out.add((owner.get(id(node), "<module>"), s))
    return out


def _all_member_sites():
    return {(m, fn, s) for m in MEMBER_MODULES for fn, s in _member_sites((ROOT / m).read_text())}


def test_ratchet_a_judgment_module_keys_expressions_only_by_identity_key():
    found = _all_member_sites()
    assert found <= set(MEMBER_ALLOWED), sorted(found - set(MEMBER_ALLOWED))


def test_ratchet_every_allowed_membership_site_still_exists():
    found = _all_member_sites()
    assert set(MEMBER_ALLOWED) <= found, sorted(set(MEMBER_ALLOWED) - found)


def test_wrong_fix_an_expression_membership_is_seen():
    src = "def f(n, seen):\n    if n in seen:\n        return 1\n    seen.add(n)\n    seen.add(identity_key(n))\n"
    assert _member_sites(src) == {("f", "n in seen"), ("f", "seen.add(n)")}


# ------------------------------------------------------------ K-2: one invertibility policy


@pytest.mark.parametrize("path", PATHS)
def test_a_caller_compound_is_inverted_under_a_recorded_assumption_like_every_caller_node(path):
    reg, f, g, h, X, Y, a, b = _base()

    class MyAct(Act):
        pass

    for c in (MySum(f, g), MyAct(Interior(X), f)):
        r = prove(Product(Power(c, Integer(-1)), c), ONE, engine=tangent_engine(registry=reg), registry=reg,
                  **({"search": {"method": "search", "prefer": "shortest"}, "EAS": {"method": ExpandAndSimplify()}}.get(path, {})))
        if r.status == "CLOSED":
            assert any("nonzero" in str(x) for x in r.requires), (path, c)
        assert _status(c, Z, reg, path) != "CLOSED"
    r = prove(Product(Power(MySum(f, g), Integer(-1)), MySum(f, g)), ONE, engine=tangent_engine(registry=reg), registry=reg)
    # a compound base nobody shows nonzero closes nothing (K-SAG F26-MEK item 5d): the recorded assumption is what the
    # goal closes under, as for every compound base
    assert r.status == "RESIDUAL" and any("nonzero" in str(x) for x in r.closes_if)


def test_a_caller_compound_of_numerals_is_no_number():
    assert numeral_value(MySum(ONE, ONE)).kind == "symbolic"
    assert numeral_value(Sum(ONE, ONE)).kind == "exact"

    class MyInt(Integer):
        pass

    assert numeral_value(MyInt(3)).why == "foreign node"


def _mutant(fn, old, new, namespace):
    """``fn`` recompiled from its source with ``old`` replaced by ``new`` (a wrong fix)."""
    import inspect
    import textwrap

    src = textwrap.dedent(inspect.getsource(fn))
    assert old in src, old
    ns = dict(namespace)
    exec(compile(src.replace(old, new), "<mutant>", "exec"), ns)  # noqa: S102 - a test mutant
    return ns[fn.__name__]


_IDENTITY_LINE = "if not any(t is c for c in _NUMERAL_CLASSES):"
_FOREIGN_LINE = "_FOREIGN if any(k is Integer or k is Rational for k in type.__dict__['__mro__'].__get__(t)) else _SYMBOLIC"


def test_wrong_fix_a_caller_compound_read_as_foreign_is_seen():
    import inspect

    src = inspect.getsource(numeral.numeral_value)
    old = next(line.strip().split("= ", 1)[1] for line in src.splitlines() if "_FOREIGN if" in line)
    mut = _mutant(numeral.numeral_value, old, "_FOREIGN if isinstance(node, _NUMERAL_CLASSES) else _SYMBOLIC",
                  vars(numeral))
    assert numeral.numeral_value(MySum(ONE, ONE)).kind == "symbolic"
    assert mut(MySum(ONE, ONE)).why == "foreign node"  # the inverse would be refused (foreign_node)


def test_wrong_fix_the_numeral_class_test_by_tuple_membership_lets_a_metaclass_in():
    class FakeSum(Sum, metaclass=_meta_for(Sum)):
        pass

    mut = _mutant(numeral.numeral_value, _IDENTITY_LINE, "if t not in _NUMERAL_CLASSES:", vars(numeral))
    assert numeral.numeral_value(FakeSum(ONE, ONE)).kind == "symbolic"
    assert mut(FakeSum(ONE, ONE)).kind == "exact"  # the metaclass answered the tuple ``in``


# ------------------------------------------------------------ K-7: one numeral policy


class MyInt(Integer):
    pass


class MyRat(Rational):
    pass


def test_a_caller_numeral_is_always_its_own_class():
    for v in (-1, 0, 1, 2):
        assert type(MyInt(v)) is MyInt
    assert type(MyRat(2, 1)) is MyRat and type(MyRat(1, 2)) is MyRat
    assert Integer(1) is Integer(1) and Integer(0) is Z
    assert type(Rational(2, 1)) is Integer and type(Rational(4, 2)) is Integer


@pytest.mark.parametrize("path", PATHS)
def test_a_caller_numeral_is_never_read(path):
    reg = PropertyRegistry()
    assert _status(Sum(MyInt(1), MyInt(1)), Integer(2), reg, path) != "CLOSED"
    assert _status(Sum(MyRat(1, 2), MyRat(1, 2)), ONE, reg, path) != "CLOSED"
    assert _status(MyInt(0), Z, reg, path) != "CLOSED"


def _ctor_mutant(cls, old, new):
    from jacopy.core import expr as expr_mod

    fn = cls.__dict__["__new__"]
    fn = getattr(fn, "__func__", fn)
    import inspect
    import textwrap

    src = textwrap.dedent(inspect.getsource(fn)).replace("super().__new__(cls)", "Atom.__new__(cls)")
    assert old in src, old
    ns = dict(vars(expr_mod))
    exec(compile(src.replace(old, new), "<mutant>", "exec"), ns)  # noqa: S102 - a test mutant
    return staticmethod(ns["__new__"])


def test_wrong_fix_a_shared_cache_hands_the_caller_the_librarys_numeral(monkeypatch):
    monkeypatch.setattr(Integer, "__new__", _ctor_mutant(Integer, "library = cls is Integer", "library = True"))
    assert type(MyInt(1)) is Integer  # the caller's numeral silently the library's 1
    reg = PropertyRegistry()
    assert _status(Sum(MyInt(1), MyInt(1)), Integer(2), reg, "expand") == "CLOSED"


def test_wrong_fix_the_collapse_applied_to_a_caller_rational_gives_the_librarys_integer(monkeypatch):
    monkeypatch.setattr(Rational, "__new__", _ctor_mutant(Rational, "if q_i == 1 and cls is Rational:", "if q_i == 1:"))
    assert type(MyRat(2, 1)) is Integer
    reg = PropertyRegistry()
    assert _status(MyRat(2, 1), Integer(2), reg, "expand") == "CLOSED"


# ------------------------------------------------------------ K1 r2 K-3: M-4, one witness per layer


def test_m4_inner_layer_types_a_callers_lowering_as_a_function():
    reg, f, g, h, X, Y, a, b = _base()

    class MyInterior(Interior):
        pass

    assert kind_of(Act(MyInterior(X), f), reg).kind == "function"


def test_m4_outer_layer_drops_the_zero_of_a_branch_the_inner_layer_does_not_guard():
    reg, f, g, h, X, Y, a, b = _base()

    class MyAct(Act):
        pass

    assert kind_of(Act(Z, f), reg).kind == "zero"
    assert kind_of(MyAct(Z, f), reg).kind != "zero"


def test_wrong_fix_without_the_inner_layer_the_lowering_is_unknown(monkeypatch):
    from jacopy.central.objects import kind as kind_mod

    reg, f, g, h, X, Y, a, b = _base()

    class MyInterior(Interior):
        pass

    assert kind_mod._act_value_of(Act(MyInterior(X), f), reg).kind == "function"  # the inner layer
    monkeypatch.setattr(trust, "library_node", lambda x: True)  # the inner ``own`` dropped
    assert kind_mod._act_value_of(Act(MyInterior(X), f), reg).kind == "zero"


def test_wrong_fix_without_the_outer_layer_the_zero_operator_is_a_value_claim(monkeypatch):
    from jacopy.central.objects import kind as kind_mod

    reg, f, g, h, X, Y, a, b = _base()

    class MyAct(Act):
        pass

    assert kind_mod._act_value_of(MyAct(Z, f), reg).kind == "zero"  # the outer layer alone removes it
