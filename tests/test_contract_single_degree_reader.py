"""ONE reader of a degree (K-SAG F26-T T0.0, Q-T00-3; KS-1: no copies of a judge).

Outside THE judge (``central/objects/kind.py``: ``own_degree``, ``declared_graded`` and the typing helper
``_type_attr`` they use) no library function

* queries the registry for ``Graded`` — a literal ``Graded`` property argument, or an INDIRECT one: a
  property argument that is not a literal and does not resolve to a literal tuple without ``Graded`` (a loop
  over ``(NonCommuting, AntiCommuting)``) nor to a parameter of the enclosing function (a generic pass-through
  whose call sites are checked themselves);
* reads a node's ``degree`` attribute — through ``declared_attr`` / ``declared_value`` / ``library_value`` /
  ``getattr`` with ``"degree"``, or as ``x.degree`` on a receiver the function narrows to a library class
  whose instances carry a ``degree`` (``isinstance`` / ``type(x) is``).

Structural exclusions (no list): a bracket's degree SHIFT (the receiver is ``<…>.bracket``, a structure object,
not a node); ``self.degree`` inside a class whose own body defines ``degree`` (its own field); ``self.degree(…)``
method calls; the structural order's key encoder (``core/order.py`` ``_Encoder``: the value only builds a sort
key, never a degree, sign or type). The oracle is outside by its module boundary (independence). A runtime tripwire checks the same
over a corpus: every read of a library node's ``degree`` property comes from the judge.
"""
from __future__ import annotations

import ast
import importlib
import inspect
import os
import sys

import pytest

import jacopy

ROOT = os.path.dirname(os.path.abspath(jacopy.__file__))
JUDGE = {("central/objects/kind.py", name)
         for name in ("own_degree", "declared_graded", "_type_attr", "class_degree_reading")}
QUERIES = {"get", "peek", "lookup", "has", "lookup_all", "_raw", "_cascade"}
ATTR_READERS = {"declared_attr", "declared_value", "library_value", "_declared_attr", "_library_value", "getattr",
                "_type_attr"}
SAFE_PROPERTIES = {"NonCommuting", "AntiCommuting", "Scalar", "GradedCommutative", "Closed", "Symmetric",
                   "Antisymmetric", "GradedAntisymmetric", "SlotSymmetries", "NonDegenerate", "Poisson",
                   "UserDeclaration"}


def _load_packages():
    import jacopy.packages.metric_affine.frame_components  # noqa: F401
    import jacopy.packages.metric_affine.nonmetricity_forms  # noqa: F401
    import jacopy.packages.poisson.nambu  # noqa: F401
    import jacopy.packages.poisson.tilde  # noqa: F401


def _degree_classes():
    """Names of library Expr classes whose instances carry a ``degree`` property."""
    _load_packages()
    from jacopy.core.expr import Expr

    out, stack = set(), [Expr]
    while stack:
        for sub in stack.pop().__subclasses__():
            stack.append(sub)
            if sub.__module__.startswith("jacopy.") and isinstance(inspect.getattr_static(sub, "degree", None),
                                                                   property):
                out.add(sub)
    return out


DEGREE_CLASSES = _degree_classes()


def _module_of(rel):
    name = "jacopy." + rel[:-3].replace(os.sep, ".")
    if name.endswith(".__init__"):
        name = name[: -len(".__init__")]
    try:
        return importlib.import_module(name)
    except Exception:  # noqa: BLE001 - an optional dependency: names resolve by the bare name below
        return None


class _Scan(ast.NodeVisitor):
    def __init__(self, rel, module):
        self.rel, self.module, self.hits = rel, module, []
        self.fstack, self.cstack, self.routed, self.cnames = [], [], [], []

    # -- context ------------------------------------------------------- #
    def _fn(self):
        return self.fstack[-1][0] if self.fstack else "<module>"

    def _in_judge(self):
        return (self.rel, self._fn()) in JUDGE

    def _resolves_to_degree_class(self, node):
        for e in ast.walk(node):
            if isinstance(e, ast.Name):
                obj = getattr(self.module, e.id, None) if self.module is not None else None
                if obj is None:
                    # a local import: resolve by name among the library degree classes
                    if any(c.__name__ == e.id for c in DEGREE_CLASSES):
                        return True
                elif any(obj is c for c in DEGREE_CLASSES):
                    return True
        return False

    def _routed_else(self, test):
        """``X is Graded``: the else branch's query of ``X`` is not a Graded read (it went to the judge)."""
        if isinstance(test, ast.Compare) and len(test.ops) == 1 and isinstance(test.ops[0], ast.Is) \
                and isinstance(test.comparators[0], ast.Name) and test.comparators[0].id == "Graded":
            return ast.unparse(test.left)
        return None

    def visit_If(self, node):
        routed = self._routed_else(node.test)
        self.visit(node.test)
        for stmt in node.body:
            self.visit(stmt)
        self.routed.append(routed)
        for stmt in node.orelse:
            self.visit(stmt)
        self.routed.pop()

    def visit_IfExp(self, node):
        routed = self._routed_else(node.test)
        self.visit(node.test)
        self.visit(node.body)
        self.routed.append(routed)
        self.visit(node.orelse)
        self.routed.pop()

    def visit_ClassDef(self, node):
        own = any((isinstance(b, (ast.FunctionDef, ast.AsyncFunctionDef)) and b.name == "degree")
                  or (isinstance(b, ast.AnnAssign) and isinstance(b.target, ast.Name) and b.target.id == "degree")
                  or (isinstance(b, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "degree" for t in b.targets))
                  for b in node.body)
        self.cstack.append(own)
        self.cnames.append(node.name)
        self.generic_visit(node)
        self.cnames.pop()
        self.cstack.pop()

    def visit_FunctionDef(self, node):
        params = {a.arg for a in node.args.args + node.args.kwonlyargs + node.args.posonlyargs}
        narrowed, loops = set(), {}
        for n in ast.walk(node):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "isinstance" \
                    and len(n.args) == 2 and self._resolves_to_degree_class(n.args[1]):
                narrowed.add(ast.unparse(n.args[0]))
            if isinstance(n, ast.Compare) and isinstance(n.left, ast.Call) and isinstance(n.left.func, ast.Name) \
                    and n.left.func.id == "type" and n.left.args \
                    and any(self._resolves_to_degree_class(c) for c in n.comparators):
                narrowed.add(ast.unparse(n.left.args[0]))
            if isinstance(n, (ast.For, ast.comprehension)) and isinstance(n.target, ast.Name) \
                    and isinstance(n.iter, ast.Tuple):
                loops[n.target.id] = {ast.unparse(e) for e in n.iter.elts}
            if isinstance(n, (ast.For, ast.comprehension)) and isinstance(n.target, ast.Name) \
                    and isinstance(n.iter, ast.Call) and isinstance(n.iter.func, ast.Attribute) \
                    and n.iter.func.attr == "all_for":
                narrowed.add(n.target.id)  # every property of a node: its .degree is a raw Graded read
        self.fstack.append((node.name, params, narrowed, loops))
        self.generic_visit(node)
        self.fstack.pop()

    visit_AsyncFunctionDef = visit_FunctionDef

    def _ctx(self):
        return self.fstack[-1] if self.fstack else ("<module>", set(), set(), {})

    # -- reads --------------------------------------------------------- #
    def visit_Call(self, node):
        f = node.func
        name = f.attr if isinstance(f, ast.Attribute) else (f.id if isinstance(f, ast.Name) else None)
        if not self._in_judge():
            _, params, _, loops = self._ctx()
            if name in QUERIES and len(node.args) >= 2 and isinstance(f, ast.Attribute):
                receiver = ast.unparse(f.value)
                # the registry's own generic enumeration (all_for, hides) is the store, not a reader: its
                # literal Graded reads are still caught below; the judge asks it, never the reverse
                registry_like = "reg" in receiver
                arg = node.args[1]
                if ast.unparse(arg) in self.routed:
                    registry_like = False
                if isinstance(arg, ast.Name) and arg.id == "Graded":
                    self.hits.append(("graded-query", node.lineno, ast.unparse(node)))
                elif registry_like and not (isinstance(arg, ast.Constant) or (
                        isinstance(arg, ast.Name) and (arg.id in SAFE_PROPERTIES or arg.id in params or (
                            arg.id in loops and not ({"Graded"} & loops[arg.id]))))):
                    self.hits.append(("indirect-query", node.lineno, ast.unparse(node)))
            sort_key = self.rel == os.path.join("core", "order.py") and "_Encoder" in self.cnames
            if name in ATTR_READERS and len(node.args) >= 2 and isinstance(node.args[1], ast.Constant) \
                    and node.args[1].value == "degree" and not ast.unparse(node.args[0]).endswith(".bracket") \
                    and not sort_key:
                self.hits.append(("degree-attr-read", node.lineno, ast.unparse(node)))
        self.generic_visit(node)

    def visit_Attribute(self, node):
        if node.attr == "degree" and isinstance(node.ctx, ast.Load) and not self._in_judge():
            receiver = ast.unparse(node.value)
            own_field = receiver == "self" and self.cstack and self.cstack[-1]
            if not own_field and receiver in self._ctx()[2]:
                self.hits.append(("node-degree", node.lineno, receiver + ".degree"))
        self.generic_visit(node)


def _scan():
    hits = []
    for dp, _, fs in os.walk(ROOT):
        for fn in fs:
            if not fn.endswith(".py"):
                continue
            path = os.path.join(dp, fn)
            rel = os.path.relpath(path, ROOT)
            if rel.startswith("oracle" + os.sep):
                continue
            scan = _Scan(rel, _module_of(rel))
            scan.visit(ast.parse(open(path, encoding="utf-8").read()))
            hits.extend(f"{kind} {rel}:{line} {text[:100]}" for kind, line, text in scan.hits)
    return hits


def test_no_degree_reader_outside_the_judge():
    assert _scan() == []


def test_the_judge_reads_what_the_others_may_not():
    """Two-way: the judge's own functions DO the reads the ratchet forbids elsewhere (the rule is not
    vacuous), and every judge function is used outside kind.py."""
    from jacopy.central.objects import kind

    src = inspect.getsource(kind.own_degree) + inspect.getsource(kind.declared_graded)
    assert "node.degree" in src and "_declared_attr(node, \"degree\"" in src
    assert "registry.get(expr, Graded)" in src and "registry.lookup(expr, Graded" in src
    users = {"own_degree": 0, "declared_graded": 0, "declared_degree": 0, "degree_reading": 0,
             "class_degree_reading": 0}
    for dp, _, fs in os.walk(ROOT):
        for fn in fs:
            if fn.endswith(".py") and not (dp == os.path.join(ROOT, "central", "objects") and fn == "kind.py"):
                text = open(os.path.join(dp, fn), encoding="utf-8").read()
                for name in users:
                    users[name] += text.count(name + "(")
    assert all(users.values()), users


@pytest.mark.parametrize("snippet, kind", [
    ("def f(x, registry):\n    return registry.get(x, Graded)\n", "graded-query"),
    ("def f(x, registry):\n    for cls in (Graded, NonCommuting):\n        registry.lookup(x, cls)\n",
     "indirect-query"),
    ("def f(x, registry):\n    c = pick()\n    return registry.get(x, c)\n", "indirect-query"),
    ("def f(x):\n    return declared_attr(x, \"degree\")\n", "degree-attr-read"),
    ("def f(x):\n    if isinstance(x, Form):\n        return x.degree\n", "node-degree"),
    ("def f(x, registry):\n    for p in registry.all_for(x):\n        if p.degree == 0:\n            return p\n",
     "node-degree"),
])
def test_wrong_fix_the_scanner_catches_each_reader_shape(snippet, kind):
    """WRONG-FIX shapes: each second reader, written anywhere in the library, is caught."""
    from jacopy.central.objects import form

    scan = _Scan("algebra/example.py", form)
    scan.visit(ast.parse(snippet))
    assert [h[0] for h in scan.hits] == [kind]


@pytest.mark.parametrize("snippet", [
    "def f(x, registry):\n    for cls in (NonCommuting, AntiCommuting):\n        registry.lookup(x, cls)\n",
    "def f(x, registry, prop_cls):\n    return registry.get(x, prop_cls)\n",
    "def f(e):\n    return declared_attr(e.bracket, \"degree\")\n",
    "def f(k):\n    return k.degree\n",
])
def test_the_structural_exclusions_hold(snippet):
    from jacopy.central.objects import form

    scan = _Scan("algebra/example.py", form)
    scan.visit(ast.parse(snippet))
    assert scan.hits == []


def test_runtime_tripwire_every_node_degree_read_comes_from_the_judge(monkeypatch):
    """Over the T0.0 corpus (every S row, twin and wrong-fix world): each read of a library node's ``degree``
    property is made by THE judge (``own_degree``; frames inside ``core/trust.py`` — the recorded-read helpers
    the judge calls — are looked through)."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import test_contract_degree_judge as T

    seen = set()
    trust_file = os.path.join("core", "trust.py")
    for cls in DEGREE_CLASSES:
        prop = cls.__dict__.get("degree")
        if not isinstance(prop, property):
            continue

        def make(fget):
            def wrapped(self):
                frame = sys._getframe(1)
                while frame.f_code.co_filename.endswith(trust_file):
                    frame = frame.f_back
                seen.add((os.path.relpath(frame.f_code.co_filename, ROOT), frame.f_code.co_name))
                return fget(self)
            return property(wrapped)

        monkeypatch.setattr(cls, "degree", make(prop.fget))
    for setup, goal, engine in list(T.ROWS.values()) + list(T.AGREEING.values()):
        w = T._world()
        try:
            setup(w)
        except jacopy.errors.ConflictingDeclarationError:
            continue
        lhs, rhs = goal(w)
        T._closed_paths(lhs, rhs, engine(w), w["reg"])
    assert seen, "the corpus read no degree: the tripwire saw nothing"
    outside = {s for s in seen if s not in {("central/objects/kind.py", name) for name in ("own_degree", "_type_attr")}
               and not s[0].startswith("oracle" + os.sep)}
    # a degree property may read ANOTHER node's degree in its own body (a computed degree): its own class
    outside = {s for s in outside if s[1] != "degree"}
    assert outside == set()
