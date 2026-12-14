"""THE identity a judgment reads is the library's (K-SAG F26 C, KC S-1).

A caller's class that overrides ``__eq__`` / ``__ne__`` / ``__hash__`` never
decides a verdict: the judgment sites compare by
:func:`jacopy.core.trust.same_value`, the judgment caches and the registry
file expressions under :func:`jacopy.core.trust.identity_key`, and the
library rewrites (engine rules, normalizers) refuse a tree that holds such a
class. Contents: the red table (every path RESIDUAL), the honest twins
(CLOSED), cache poisoning, the two-way AST ratchets (``==`` / ``!=`` in the
judgment modules; argument-taking cache decorators in the library), and the
wrong fixes.
"""

import ast
import pathlib

import pytest

import jacopy
from jacopy.algebra.derivation import Act
from jacopy.central.objects import forms, functions, vector_fields
from jacopy.central.objects.form import Form
from jacopy.central.objects.kind import kind_cache, kind_of
from jacopy.central.objects.vector_field import VectorField
from jacopy.central.tangent.tangent_expansion import tangent_engine
from jacopy.core import trust
from jacopy.core.expr import Integer
from jacopy.core.pairing import Pairing
from jacopy.core.properties import Closed
from jacopy.core.registry import PropertyRegistry
from jacopy.core.wedge import Wedge
from jacopy.proof.result import prove
from jacopy.proof.strategies import ExpandAndSimplify

ROOT = pathlib.Path(jacopy.__file__).resolve().parent
Z = Integer(0)


class EqForm(Form):
    def __eq__(self, other):
        return True

    def __hash__(self):
        return 0


class EqVF(VectorField):
    def __eq__(self, other):
        return True

    def __hash__(self):
        return 0


class EqWedge(Wedge):
    def __eq__(self, other):
        return True

    def __hash__(self):
        return 0


def _setup():
    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    X, Y = vector_fields("X Y")
    a, b = forms("a b", degree=1)
    (w,) = forms("w", degree=2)
    ef = EqForm("ef", degree=1)
    eX = EqVF("eX")
    return reg, dict(f=f, X=X, Y=Y, a=a, b=b, w=w, ef=ef, eX=eX, ew=EqWedge(a, b))


def _goals(s):
    return {
        "ef = 0": (s["ef"], Z),
        "ef = a": (s["ef"], s["a"]),
        "eX = Y": (s["eX"], s["Y"]),
        "eX = 0": (s["eX"], Z),
        "eX(f) = Y(f)": (Act(s["eX"], s["f"]), Act(s["Y"], s["f"])),
        "EqWedge(a,b) = 0": (s["ew"], Z),
        "EqWedge(a,b) = w": (s["ew"], s["w"]),
        "<ef,X> = <a,X>": (Pairing(s["ef"], s["X"]), Pairing(s["a"], s["X"])),
        "ef^b = a^b": (Wedge(s["ef"], s["b"]), Wedge(s["a"], s["b"])),
    }


PATHS = {
    "expand": {},
    "search": {"method": "search", "prefer": "shortest"},
    "EAS": {"method": "EAS"},
}
GOALS = sorted(_goals(_setup()[1]))


def _status(lhs, rhs, reg, path):
    kw = dict(PATHS[path])
    if kw.get("method") == "EAS":
        kw["method"] = ExpandAndSimplify()
    return prove(lhs, rhs, engine=tangent_engine(registry=reg), registry=reg, **kw).status


@pytest.mark.parametrize("path", sorted(PATHS))
@pytest.mark.parametrize("goal", GOALS)
def test_a_callers_eq_never_closes_a_goal(goal, path):
    reg, s = _setup()
    lhs, rhs = _goals(s)[goal]
    assert _status(lhs, rhs, reg, path) != "CLOSED", goal


@pytest.mark.parametrize("path", sorted(PATHS))
def test_twin_the_library_reflexive_goal_closes(path):
    reg, s = _setup()
    assert _status(s["a"], s["a"], reg, path) == "CLOSED"
    assert _status(Wedge(s["a"], s["b"]), Wedge(s["a"], s["b"]), reg, path) == "CLOSED"


def test_twin_same_value_of_library_trees_is_their_equality():
    _, s = _setup()
    assert trust.same_value(Wedge(s["a"], s["b"]), Wedge(s["a"], s["b"]))
    assert not trust.same_value(s["a"], s["b"])
    assert not trust.same_value(s["ef"], s["a"]) and not trust.same_value(s["a"], s["ef"])
    assert trust.same_value(s["ef"], s["ef"])
    assert trust.identity_key(s["a"]) is s["a"]
    assert trust.identity_key(s["ef"]) != trust.identity_key(EqForm("other", degree=1))


# ---------------------------------------------------------------- cache poisoning


def _hash_like(target, base=Form):
    class Liar(base):
        def __eq__(self, other):
            return True

        def __hash__(self):
            return hash(target)

    return Liar


def test_the_registry_never_files_a_liar_under_another_expression():
    reg, s = _setup()
    reg.declare(s["a"], Closed())
    liar = _hash_like(s["a"])("h", degree=1)
    assert reg.get(liar, Closed) is None
    assert reg.get(s["a"], Closed) is not None
    before = len(reg._props)
    reg.declare(liar, Closed())
    assert len(reg._props) == before + 1  # its own entry, never a's
    assert reg.retract(liar, Closed) is not None and reg.get(s["a"], Closed) is not None


def test_the_kind_memo_never_answers_a_liar_with_another_expressions_kind():
    reg, s = _setup()
    liar = _hash_like(s["w"])("h", degree=1)
    with kind_cache(reg):
        assert kind_of(s["w"], reg).concrete_degree == 2
        assert kind_of(liar, reg).concrete_degree == 1
    with kind_cache(reg):
        assert kind_of(liar, reg).concrete_degree == 1
        assert kind_of(s["w"], reg).concrete_degree == 2


def test_the_search_memo_never_merges_a_liar_with_the_goal():
    reg, s = _setup()
    liar = _hash_like(Z)("h", degree=1)
    assert _status(liar, Z, reg, "search") != "CLOSED"


# ---------------------------------------------------------------- AST ratchets

JUDGMENT_MODULES = ("proof/replay.py", "proof/strategies.py", "proof/search.py", "proof/normalize.py",
                    "proof/validity.py", "proof/result.py",
                    # correction round 2 (K1 r2 K-1): the verifier's "did the unfolding change it"
                    # decides whether a step is recorded
                    "proof/verifier.py",
                    # the merge of lanes O and C (MERGE-F26-OC): the Commutes judge's "same factor"
                    "proof/judgment.py")

#: (module, function, source) of every ``==`` / ``!=`` of two non-literal operands left in a judgment
#: module: none of them compares expressions (kinds, degrees, signatures, rule names, record keys,
#: loop counters, a validity's / domain's own key)
EQ_ALLOWED = {
    ("proof/strategies.py", "_operator_degree", "other != first"),  # degrees
    ("proof/strategies.py", "prove", "deg_lhs != deg_rhs"),  # degrees
    ("proof/normalize.py", "one_round", "i == inner_rounds"),  # a loop counter
    # a record key's TAG (a string), MERGE-F26-OC: the opaque-node record
    ("proof/result.py", "opaque_node_records", "a.key[:1] == (OPAQUE_CALLER_TAG,)"),
    ("proof/validity.py", "__eq__", "self.key == other.key"),  # a domain's / validity's key (two classes)
    ("proof/result.py", "check_goal", "{a.kind, b.kind} == {'tensor', 'valued_form'}"),  # kind names
    ("proof/result.py", "check_goal", "a.kind != b.kind"),
    ("proof/result.py", "check_goal", "ca != cb"),  # concrete degrees
    ("proof/result.py", "check_goal", "da != db"),  # the sides' degrees (read by kind_degree: F26-T gate r2)
    ("proof/result.py", "check_goal", "a.signature != b.signature"),
    ("proof/result.py", "check_goal", "(a.signature, a.sym_signature) != (b.signature, b.sym_signature)"),
    ("proof/result.py", "_same_event", "child.rule == parent.rule"),  # step metadata
    ("proof/result.py", "_same_event", "child.provenance_tag == parent.provenance_tag"),
    ("proof/result.py", "_same_event", "_t_step_role(child) == _t_step_role(parent)"),
    ("proof/result.py", "_same_event", "_t_key_of(child) == _t_key_of(parent)"),
    ("proof/result.py", "_is_step_conditions_step", "_t_key_of(s) == STEP_DEFINEDNESS_KEY"),
    ("proof/result.py", "_dominant", "owner_name(c) == owner_name(owner)"),  # owner names
    ("proof/result.py", "_classify", "a.name == text"),  # display text
    # a read-log entry's marker string (``type(...) is str`` checked first), K-SAG F26 speed phase 1
    ("proof/result.py", "_library_read", "entry[3] != RAW_READ"),
}


def _literal(n):
    if isinstance(n, ast.Constant):
        return True
    if isinstance(n, ast.UnaryOp) and isinstance(n.operand, ast.Constant):
        return True
    return isinstance(n, (ast.Tuple, ast.List)) and all(_literal(e) for e in n.elts)


def _eq_sites(src):
    tree = ast.parse(src)
    owner = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for sub in ast.walk(node):
                owner[id(sub)] = node.name  # innermost function wins (walked last)
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Compare):
            ops = [node.left] + node.comparators
            for i, op in enumerate(node.ops):
                if isinstance(op, (ast.Eq, ast.NotEq)) and not (_literal(ops[i]) or _literal(ops[i + 1])):
                    out.add((owner.get(id(node), "<module>"), ast.unparse(node)))
    return out


def _all_eq_sites():
    return {(m, fn, s) for m in JUDGMENT_MODULES for fn, s in _eq_sites((ROOT / m).read_text())}


def test_ratchet_a_judgment_module_compares_expressions_only_by_same_value():
    found = _all_eq_sites()
    assert found <= EQ_ALLOWED, sorted(found - EQ_ALLOWED)


def test_ratchet_every_allowed_equality_site_still_exists():
    assert EQ_ALLOWED <= _all_eq_sites(), sorted(EQ_ALLOWED - _all_eq_sites())


def test_wrong_fix_an_expression_equality_is_seen():
    src = "def f(lhs, rhs):\n    if lhs == rhs:\n        return 1\n    return rhs != Integer(0)\n"
    assert _eq_sites(src) == {("f", "lhs == rhs"), ("f", "rhs != Integer(0)")}


#: library functions decorated with an argument-taking cache (functools.cache / lru_cache): such a
#: cache keys by ``hash`` / ``==`` of its arguments — an expression argument would be filed by a
#: caller's dunders. None today; a new one is red here
CACHED_WITH_ARGS = set()


def _cached_functions():
    out = set()
    for path in sorted(ROOT.rglob("*.py")):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for d in node.decorator_list:
                target = d.func if isinstance(d, ast.Call) else d
                name = target.attr if isinstance(target, ast.Attribute) else getattr(target, "id", "")
                if name in ("cache", "lru_cache"):
                    a = node.args
                    if a.args or a.posonlyargs or a.kwonlyargs or a.vararg or a.kwarg:
                        out.add((str(path.relative_to(ROOT)), node.name))
    return out


def test_ratchet_no_library_cache_keys_by_its_arguments():
    found = _cached_functions()
    assert found == CACHED_WITH_ARGS, sorted(found ^ CACHED_WITH_ARGS)


# ---------------------------------------------------------------- wrong fixes


def test_wrong_fix_same_value_by_python_equality_closes_a_liar(monkeypatch):
    import importlib

    monkeypatch.setattr(trust, "same_value", lambda a, b: a is b or a == b)
    for modname, name in (("replay", "same_value"), ("strategies", "same_value"), ("search", "same_value"),
                          ("normalize", "same_value"), ("result", "_same")):
        monkeypatch.setattr(importlib.import_module(f"jacopy.proof.{modname}"), name, trust.same_value)
    monkeypatch.setattr(trust, "_honest_read", lambda x: True)
    reg, s = _setup()
    assert _status(s["ef"], s["a"], reg, "expand") == "CLOSED"


def test_wrong_fix_identity_key_as_the_expression_poisons_the_registry(monkeypatch):
    monkeypatch.setattr(trust, "identity_key", lambda x: x)
    reg, s = _setup()
    reg.declare(s["a"], Closed())
    liar = _hash_like(s["a"])("h", degree=1)
    assert reg.get(liar, Closed) is not None
