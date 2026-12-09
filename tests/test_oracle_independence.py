"""The oracle must stay independent of the engine it checks (SPEC §1):
no import of ``jacopy.proof`` / ``jacopy.algorithms``, no ``*Definition``
/ ``*Declaration`` rule, and from the rest of jacopy only expression-node
CLASSES (plus a few inert markers and engine-free readers). Enforced by an
AST scan of every module of ``jacopy/oracle`` and — because a helper the
oracle imports can reach the engine one call further down — by a scan of
the CALL CHAINS of every non-node function the oracle imports: no function
reachable from them may live in the engine (K-SAG F25G3 K4X-D K-3)."""

import ast
import builtins
import importlib
import inspect
import textwrap
import types
from pathlib import Path

import jacopy
from jacopy.core.expr import Expr

ORACLE = Path(jacopy.__file__).parent / "oracle"
FORBIDDEN_PREFIXES = ("jacopy.proof", "jacopy.algorithms")
#: non-node names the oracle may import from jacopy: the tangent bundle
#: marker (bundle check), the registry property classes (scalar
#: contract) and the library structure classes the models understand —
#: data markers compared by object identity, no rewriting logic — and the
#: engine-free trust readers (their call chains are scanned below).
ALLOWED_NON_NODES = {
    ("jacopy.central.objects.bundle", "TM"),
    ("jacopy.core.properties", "Scalar"),
    ("jacopy.core.properties", "Graded"),
    ("jacopy.core.properties", "NonCommuting"),
    # the library structure / carrier / bracket classes, compared by
    # object identity (never by class name)
    ("jacopy.central.algebroid.context", "Algebroid"),
    ("jacopy.central.algebroid.context", "AlgebroidCarrier"),
    ("jacopy.packages.poisson.core", "PoissonStructure"),
    ("jacopy.packages.poisson.nambu", "NambuPoissonStructure"),
    ("jacopy.central.tangent.schouten", "SchoutenBracket"),
    # the root of the error hierarchy (the oracle's own exceptions derive from it)
    ("jacopy.errors", "JacoPyError"),
    # the trust helpers (pure predicates on bundles: tangency, identity)
    ("jacopy.core.trust", "is_tangent_bundle"),
    ("jacopy.core.trust", "same_bundle"),
    # the trust readers (read-only views of sealed records and of library
    # declaration sets; no engine predicate, checked by call chain)
    ("jacopy.core.trust", "BundleMap"),
    ("jacopy.core.trust", "BundleSet"),
    ("jacopy.core.trust", "claimed_declarations"),
    ("jacopy.core.trust", "key_of"),
    ("jacopy.core.trust", "library_declarations"),
    ("jacopy.core.trust", "owner_of"),
    ("jacopy.core.trust", "record_kind"),
    ("jacopy.core.trust", "step_label"),
    ("jacopy.core.trust", "step_role"),
    # THE identity key of an expression (the value memo of realize: a caller's __eq__ / __hash__
    # never hands it another expression's value; K-SAG F26 C, KC S-1): checked by call chain
    ("jacopy.core.trust", "identity_key"),
    # THE caller's interrupt test (a predicate on an exception and the installed signal handlers; defined below
    # the engine, K-SAG F26 package follow-up round 2, item 1): checked by call chain
    ("jacopy.core.interrupt", "caller_interrupt"),
}

#: engine classes a reader may name as a NOMINAL TYPE MARKER only
#: (``type(x) is C``, ``C in type(x).__mro__``, ``C.__dict__[slot]``):
#: never called, never passed to ``isinstance`` / ``issubclass`` (an ABC
#: registration could answer), never asked for a method
TYPE_MARKERS = {
    ("jacopy.proof.expansion", "Definition"),
    ("jacopy.proof.result", "Assumption"),
    ("jacopy.proof.step", "ProofStep"),
}
#: the attributes a type marker may be asked for (raw class data)
MARKER_ATTRS = {"__dict__", "__mro__", "__name__", "__qualname__", "__module__"}


def _imports():
    for path in sorted(ORACLE.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    yield path, a.name, None
            elif isinstance(node, ast.ImportFrom) and node.module:
                for a in node.names:
                    yield path, node.module, a.name


def test_oracle_modules_exist():
    names = {p.name for p in ORACLE.rglob("*.py")}
    assert {"values.py", "realize.py", "check.py", "report.py", "hook.py", "tangent.py"} <= names


def test_no_engine_imports():
    bad = [(p.name, m, n) for p, m, n in _imports() if m.startswith(FORBIDDEN_PREFIXES)]
    assert not bad, bad


def test_no_rule_imports():
    bad = [(p.name, m, n) for p, m, n in _imports()
           if n and (n.endswith("Definition") or n.endswith("Declaration"))]
    assert not bad, bad


def test_only_node_classes_from_jacopy():
    bad = []
    for p, mod, name in _imports():
        if not mod.startswith("jacopy.") or mod.startswith("jacopy.oracle"):
            continue
        if name is None:
            bad.append((p.name, mod, "module import"))
            continue
        if (mod, name) in ALLOWED_NON_NODES:
            continue
        obj = getattr(importlib.import_module(mod), name)
        if not (isinstance(obj, type) and issubclass(obj, Expr)):
            bad.append((p.name, mod, name))
    assert not bad, bad


def test_every_allowed_name_is_used():
    """A stale allowance is a hole waiting to be used: every entry is
    imported by some oracle module."""
    used = {(m, n) for _, m, n in _imports() if n is not None}
    assert not (ALLOWED_NON_NODES - used), sorted(ALLOWED_NON_NODES - used)


def test_no_dynamic_imports():
    """The import scans above only see static imports: the oracle has no
    ``importlib`` / ``__import__`` / ``sys.modules`` route around them."""
    bad = []
    for path in sorted(ORACLE.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id in ("importlib", "__import__"):
                bad.append((path.name, node.lineno, node.id))
            elif isinstance(node, ast.Attribute) and node.attr in ("modules", "import_module") and isinstance(node.value, ast.Name) and node.value.id in ("sys", "importlib"):
                bad.append((path.name, node.lineno, f"{node.value.id}.{node.attr}"))
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                names = [a.name for a in node.names] + ([node.module] if isinstance(node, ast.ImportFrom) and node.module else [])
                if any(n.split(".")[0] == "importlib" for n in names):
                    bad.append((path.name, node.lineno, "importlib"))
    assert not bad, bad


# --------------------------------------------------------------------- #
# Call chains of the non-node functions the oracle imports               #
# --------------------------------------------------------------------- #


def _forbidden(modname) -> bool:
    return isinstance(modname, str) and modname.startswith(FORBIDDEN_PREFIXES)


def _in_library(modname) -> bool:
    return isinstance(modname, str) and (modname == "jacopy" or modname.startswith("jacopy."))


def _parents(tree):
    out = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            out[child] = node
    return out


def _marker_use_ok(node, parents) -> bool:
    """Is this occurrence of a type marker a raw, nominal use?"""
    parent = parents.get(node)
    if isinstance(parent, ast.Call) and parent.func is node:
        return False  # constructing / calling engine code
    if isinstance(parent, ast.Attribute) and parent.value is node:
        return parent.attr in MARKER_ATTRS
    if isinstance(parent, ast.Call) and isinstance(parent.func, ast.Name) and parent.func.id in ("isinstance", "issubclass"):
        return False  # an ABC registration / __subclasshook__ would answer
    if isinstance(parent, ast.Tuple):
        grand = parents.get(parent)
        if isinstance(grand, ast.Call) and isinstance(grand.func, ast.Name) and grand.func.id in ("isinstance", "issubclass"):
            return False
    return True


def _functions_of(obj):
    """The Python functions whose bodies run when ``obj`` is used: a
    function itself; for a class, its own methods (construction included)."""
    if isinstance(obj, (types.FunctionType, types.MethodType)):
        return [inspect.unwrap(getattr(obj, "__func__", obj))]
    if isinstance(obj, type):
        out = []
        for v in vars(obj).values():
            if isinstance(v, (staticmethod, classmethod)):
                v = v.__func__
            if isinstance(v, property):
                out.extend(f for f in (v.fget, v.fset, v.fdel) if f is not None)
            elif isinstance(v, types.FunctionType):
                out.append(v)
        return out
    return []


def _resolve(name, local, glb):
    if name in local:
        return True, local[name]
    if name in glb:
        return True, glb[name]
    return False, None


def _chain_violations(start_name, start):
    """Every engine object reachable from ``start`` through static name
    resolution (module globals, function-local imports, ``module.attr`` /
    ``Class.attr``, ``self.method`` inside a class): a function of the
    engine, an engine module, or an engine class used other than as a
    nominal type marker. Dynamic dispatch on VALUES (a method of an
    argument, ``getattr``) is not followed: the readers only read raw
    fields and library descriptors."""
    bad, seen = [], set()
    todo = [(f, (start_name,), None) for f in _functions_of(start)]
    if _forbidden(getattr(start, "__module__", None)):
        bad.append(((start_name,), f"{start.__module__}.{getattr(start, '__qualname__', start)}"))
    while todo:
        fn, path, owner_cls = todo.pop()
        if id(fn) in seen or not _in_library(getattr(fn, "__module__", None)):
            continue
        seen.add(id(fn))
        try:
            src = textwrap.dedent(inspect.getsource(fn))
        except (OSError, TypeError):
            continue
        tree = ast.parse(src)
        parents = _parents(tree)
        glb = fn.__globals__
        local = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                for a in node.names:
                    if _forbidden(node.module) and (node.module, a.name) not in TYPE_MARKERS:
                        bad.append((path, f"import {node.module}.{a.name}"))
                    mod = importlib.import_module(node.module)
                    local[a.asname or a.name] = getattr(mod, a.name, None) or importlib.import_module(f"{node.module}.{a.name}")
            elif isinstance(node, ast.Import):
                for a in node.names:
                    if _forbidden(a.name):
                        bad.append((path, f"import {a.name}"))
                    local[(a.asname or a.name).split(".")[0]] = importlib.import_module((a.asname and a.name) or a.name.split(".")[0])

        def visit(obj, node, label):
            mod = obj.__name__ if isinstance(obj, types.ModuleType) else getattr(obj, "__module__", None)
            if isinstance(obj, types.ModuleType):
                if _forbidden(mod):
                    bad.append((path, f"module {mod}"))
                return
            if _forbidden(mod):
                key = (mod, getattr(obj, "__name__", None))
                if not (isinstance(obj, type) and key in TYPE_MARKERS and _marker_use_ok(node, parents)):
                    bad.append((path + (label,), f"{mod}.{getattr(obj, '__qualname__', obj)}"))
                return
            if _in_library(mod) and not (isinstance(obj, type) and issubclass(obj, Expr)):
                for f in _functions_of(obj):
                    todo.append((f, path + (label,), obj if isinstance(obj, type) else None))

        cls_ctx = getattr(fn, "__qualname__", "").rpartition(".")[0]
        own_cls = None
        if cls_ctx and "<" not in cls_ctx:
            own_cls = glb.get(cls_ctx.split(".")[0])
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                ok, obj = _resolve(node.id, local, glb)
                if ok and obj is not None and not hasattr(builtins, node.id):
                    visit(obj, node, node.id)
            elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                base = node.value.id
                if base in ("self", "cls") and isinstance(own_cls, type):
                    obj = getattr(own_cls, node.attr, None)
                    if obj is not None:
                        visit(obj, node, f"{own_cls.__name__}.{node.attr}")
                    continue
                ok, holder = _resolve(base, local, glb)
                if ok and isinstance(holder, (types.ModuleType, type)) and node.attr not in MARKER_ATTRS:
                    obj = getattr(holder, node.attr, None)
                    if obj is not None and not isinstance(obj, (int, str, float, tuple, frozenset, dict, set, list)):
                        visit(obj, node, f"{base}.{node.attr}")
    return bad


def test_trust_readers_reach_no_engine_function():
    """Every non-node function / class the oracle imports from jacopy
    reaches no engine function by any call chain: the oracle's decision
    reads (which axiom a proof used, whether a metric is the modeled
    one) are its own, never an engine predicate it would mirror."""
    bad = []
    for mod, name in sorted(ALLOWED_NON_NODES):
        obj = getattr(importlib.import_module(mod), name)
        if isinstance(obj, type) and (mod, name) not in {("jacopy.core.trust", "BundleMap"), ("jacopy.core.trust", "BundleSet")}:
            continue  # a data marker: compared by identity, its methods are not the oracle's reads
        bad.extend(_chain_violations(f"{mod}.{name}", obj))
    assert not bad, bad


def test_chain_scan_sees_an_indirect_engine_call():
    """False-fix control of the scan itself: the engine-side reader
    :func:`jacopy.core.trust.structure_declarations` reaches the engine's
    ``is_declaring_structure`` one call down — the scan must say so (a
    scan that only reads the oracle's own imports would not)."""
    from jacopy.core import trust

    found = _chain_violations("structure_declarations", trust.structure_declarations)
    assert any("is_declaring_structure" in what for _, what in found), found
    found = _chain_violations("structure_declares", trust.structure_declares)
    assert any("declares" in what for _, what in found), found
