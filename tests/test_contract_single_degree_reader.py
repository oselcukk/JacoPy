"""ONE reader of a degree (K-SAG F26-T T0.0, Q-T00-3; KS-1: no copies of a judge), DEFAULT-DENY (gate r1 K1 K-1, K-2).

Outside THE judge (``central/objects/kind.py``: :data:`JUDGE`) no library function reads a degree, in any
spelling. The scan is default-deny: a read that cannot be shown NOT to be one is red.

* **Registry queries of ``Graded``.** A query call — ``get`` / ``peek`` / ``lookup`` / ``has`` /
  ``lookup_all`` / ``hides`` / ``_raw`` / ``_cascade`` on any receiver, a store bucket's ``of`` / ``holds`` /
  ``drop``, the same names reached through ``getattr(receiver, "<name>")`` — whose property argument
  (positional or keyword) denotes ``Graded`` (the name, a module attribute ``x.Graded``, a local alias) is red;
  so is one whose property argument cannot be resolved: it must be a constant, a property class other than
  ``Graded`` (resolved through the module), a local bound only to such values, a loop variable over a literal
  tuple without ``Graded``, or a parameter of the enclosing function (a pass-through: every function that
  forwards a parameter into a query is itself a query, and ITS call sites are checked the same way). The store
  itself (a class that defines the query methods) implements them generically.
* **Degree attributes.** The attributes :data:`DEGREE_ATTRS` (``degree``, ``_degree``, ``wedge_degree``,
  ``multivector_degree``): loaded on a receiver not shown to be a non-node is red. A receiver is shown a
  non-node by its binding: ``self`` / ``cls`` in a class that defines or assigns the attribute (its own field);
  a value built by a call to a non-Expr class or a function whose return annotation names no expression type
  (``kind_of`` -> ``Kind``, ``degree_reading`` -> ``DegreeReading``); a parameter annotated with such a type; a
  loop over such values; an attribute ``self.f`` the class assigns such a value. A method CALL ``x.degree(...)``
  is no attribute read (a node's degree is no method).
* **Dynamic reads.** ``getattr`` / ``hasattr`` / ``attrgetter`` / ``declared_attr`` / ``declared_value`` /
  ``library_value`` / ``user_stated`` / ``_type_attr`` (and every library function that forwards a parameter as
  the attribute name to one of them) with a degree attribute literal is red; with a NON-literal name it is red
  unless the name is a constant string, the loop variable over a declared field list (the fields protocol:
  ``__slots__``, ``_slotnames``, ``reference_field_names`` -- the node's identity data) or a pass-through
  parameter, or the receiver is a module or a class. ``vars(x)``, ``x.__dict__`` (read: not as ``.update``'s
  receiver) of a receiver not shown a class, and ``<...>.<degree attr>.fget`` are red.

Structural exclusions (rules, never a list): a bracket's degree SHIFT (``<...>.bracket``, a structure object);
the structural order's key encoder (``core/order.py`` ``_Encoder``: the value only builds a sort key); the
oracle (independence; its module boundary). Two-way: the judge's own functions DO these reads.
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
KIND = os.path.join("central", "objects", "kind.py")
#: THE judge: the functions of kind.py that read degrees, and nothing else
JUDGE = {(KIND, name) for name in ("own_degree", "declared_graded", "graded_degree", "_type_attr",
                                    "class_degree_reading", "_symbolic_graded_declarations")}
DEGREE_ATTRS = {"degree", "_degree", "wedge_degree", "multivector_degree"}
QUERIES = {"get", "peek", "lookup", "has", "lookup_all", "hides", "_raw", "_cascade"}
BUCKET = {"of", "holds", "drop"}
QUERY_KEYWORDS = {"prop_cls", "cls", "kind", "prop_classes"}
READERS = {"declared_attr": 1, "declared_value": 1, "library_value": 1, "_declared_attr": 1, "_library_value": 1,
           "getattr": 1, "hasattr": 1, "_type_attr": 1, "user_stated": 1, "_user_stated": 1, "_provider": 1}
FIELD_LISTS = {"__slots__", "_slotnames", "reference_field_names", "slot_names", "identity_fields",
               "field_names", "CONTEXT_FIELDS", "REFERENCE_FIELDS", "fields"}
DICT_MAKERS = {"dict", "defaultdict", "OrderedDict", "Counter"}
COLLECTION_WORDS = ("Tuple", "List", "Iterable", "Sequence", "tuple", "list")
#: annotation words of a DEGREE CARRIER: an expression node, or a property declaration (``Graded``): their degree
#: is the judge's to read
EXPR_WORDS = ("Expr", "Any", "Atom", "Symbol", "Form", "Node", "Graded", "Property")
#: the judge's outputs (kind.py): a value they return is THE judge's reading, its fields are read freely
JUDGE_OUTPUTS = {"declared_graded", "declared_degree", "degree_reading", "own_degree", "kind_of", "graded_degree",
                 "anticommuting_parity", "class_degree_reading"}


def _load_packages():
    import jacopy.packages.metric_affine.frame_components  # noqa: F401
    import jacopy.packages.metric_affine.nonmetricity_forms  # noqa: F401
    import jacopy.packages.poisson.nambu  # noqa: F401
    import jacopy.packages.poisson.tilde  # noqa: F401


def _module_of(rel):
    name = "jacopy." + rel[:-3].replace(os.sep, ".")
    if name.endswith(".__init__"):
        name = name[: -len(".__init__")]
    try:
        return importlib.import_module(name)
    except Exception:  # noqa: BLE001 - an optional dependency: names then resolve to nothing (red stays red)
        return None


def _library_files():
    for dp, _, fs in os.walk(ROOT):
        for fn in sorted(fs):
            if fn.endswith(".py"):
                path = os.path.join(dp, fn)
                rel = os.path.relpath(path, ROOT)
                if not rel.startswith("oracle" + os.sep):
                    yield rel, path


def _expr_class(obj) -> bool:
    """A DEGREE-CARRIER class: an expression class, or a property class (``Graded`` carries a declared degree)."""
    from jacopy.core.expr import Expr
    from jacopy.core.properties import Property

    return isinstance(obj, type) and issubclass(obj, (Expr, Property))


def _judge_output(obj) -> bool:
    from jacopy.central.objects import kind

    return getattr(obj, "__module__", None) == kind.__name__ and getattr(obj, "__name__", None) in JUDGE_OUTPUTS


def _graded():
    from jacopy.core.properties import Graded

    return Graded


def _non_node_annotation(text: str) -> bool:
    """A return / parameter annotation naming a value that is no expression node."""
    if not text or text in ("None", "inspect._empty", "_empty"):
        return False
    return not any(w in text for w in EXPR_WORDS)


def _callee_name(call):
    f = call.func
    if isinstance(f, ast.Attribute):
        return f.attr
    if isinstance(f, ast.Name):
        return f.id
    if isinstance(f, ast.Call) and _callee_name(f) == "getattr" and len(f.args) >= 2 \
            and isinstance(f.args[1], ast.Constant) and isinstance(f.args[1].value, str):
        return f.args[1].value  # getattr(receiver, "lookup")(...): the method it names
    return None


def _query_prop_args(call):
    name = _callee_name(call)
    out = []
    if name in QUERIES and isinstance(call.func, (ast.Attribute, ast.Call)):
        out += call.args[1:2]
    if name in BUCKET and isinstance(call.func, ast.Attribute):
        out += call.args[:1]
    if name in QUERIES | BUCKET:
        out += [k.value for k in call.keywords if k.arg in QUERY_KEYWORDS]
    return out


def _reader_name_args(call, extra):
    name = _callee_name(call)
    if isinstance(call.func, ast.Call):
        return []
    idx = READERS.get(name)
    out = []
    if idx is not None and len(call.args) > idx:
        out.append(call.args[idx])
    for i, role in extra.get(name, {}).items():
        if role == "attr" and len(call.args) > i:
            out.append(call.args[i])
    if name == "attrgetter":
        out += list(call.args)
    return out


def _dict_names(tree):
    """Names the module binds to a dict (a display, a comprehension, ``dict(...)``): their ``get`` is no query."""
    out = set()
    for n in ast.walk(tree):
        if isinstance(n, (ast.Assign, ast.AnnAssign)) and _is_dict_value(n.value):
            for t in (n.targets if isinstance(n, ast.Assign) else [n.target]):
                out.update(_names(t))
    return out


def _is_dict_value(v):
    if isinstance(v, (ast.Dict, ast.DictComp)):
        return True
    return isinstance(v, ast.Call) and isinstance(v.func, (ast.Name, ast.Attribute)) and _callee_name(v) in DICT_MAKERS


def _dict_receiver(call, dict_names):
    f = call.func
    return isinstance(f, ast.Attribute) and (
        (isinstance(f.value, ast.Name) and f.value.id in dict_names) or _is_dict_value(f.value))


def _pass_through_functions():
    """``{function name: {argument index: role}}`` of every library function that forwards one of its own
    parameters as a query's property argument (role ``"query"``) or as a dynamic attribute name (role
    ``"attr"``): their call sites are checked like the primitive's (default-deny closure)."""
    out = {}
    for _, path in _library_files():
        tree = ast.parse(open(path, encoding="utf-8").read())
        dicts = _dict_names(tree)
        for fn in ast.walk(tree):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)) or fn.name in QUERIES | BUCKET:
                continue  # the store's own query methods are the primitives themselves
            params = [a.arg for a in fn.args.posonlyargs + fn.args.args]
            for call in ast.walk(fn):
                if not isinstance(call, ast.Call) or _dict_receiver(call, dicts):
                    continue
                for role, args in (("query", _query_prop_args(call)), ("attr", _reader_name_args(call, {}))):
                    for a in args:
                        if isinstance(a, ast.Name) and a.id in params:
                            out.setdefault(fn.name, {})[params.index(a.id)] = role
    return out


def _paths(target, prefix=()):
    """``(name, index path)`` of every name an unpacking target binds (``i, (_, k)``: ``i`` (0,), ``k`` (1, 1))."""
    if isinstance(target, ast.Name):
        return [(target.id, prefix)]
    if isinstance(target, (ast.Tuple, ast.List)):
        return [p for i, t in enumerate(target.elts) for p in _paths(t, prefix + (i,))]
    if isinstance(target, ast.Starred):
        return [(n, prefix + (None,)) for n in _names(target.value)]
    return []


def _names(target):
    if isinstance(target, ast.Name):
        return [target.id]
    if isinstance(target, (ast.Tuple, ast.List)):
        return [n for t in target.elts for n in _names(t)]
    if isinstance(target, ast.Starred):
        return _names(target.value)
    return []


def _routed_else(test):
    """``X is Graded`` / ``X in DEGREE_ATTRIBUTES``: the else branch's query / dynamic read of ``X`` is no
    degree read (the if branch took it to the judge)."""
    if isinstance(test, ast.Compare) and len(test.ops) == 1:
        right = test.comparators[0]
        if isinstance(test.ops[0], ast.Is) and isinstance(right, ast.Name) and right.id == "Graded":
            return ast.unparse(test.left)
        if isinstance(test.ops[0], ast.In) and ast.unparse(right).endswith("DEGREE_ATTRIBUTES"):
            return ast.unparse(test.left)
    return None


class _Scan(ast.NodeVisitor):
    def __init__(self, rel, module, passes=None):
        self.rel, self.module, self.hits = rel, module, []
        self.passes = passes if passes is not None else {}
        self.fstack, self.cstack, self.routed = [], [], []
        self._callees, self._update_receivers, self._dicts, self._visiting = set(), set(), set(), set()

    # ------------------------------------------------------------------ context
    def _fn(self):
        return self.fstack[-1]["name"] if self.fstack else "<module>"

    def _in_judge(self):
        return any((self.rel, f["name"]) in JUDGE for f in self.fstack)

    def _resolve(self, name):
        """The module-level object ``name`` denotes (a function-local import too, a builtin, a library
        property class)."""
        import builtins

        from jacopy.core import properties

        for f in reversed(self.fstack):
            if name in f["imports"]:
                return f["imports"][name]
        for space in (self.module, builtins, properties):
            if space is not None and hasattr(space, name):
                return getattr(space, name)
        return None

    def _narrowed_non_node(self, name):
        """``name`` is narrowed in the enclosing function by ``isinstance(name, C)`` to a class ``C`` that is
        no expression class (a signature-language record, a property, a Kind)."""
        for f in reversed(self.fstack):
            if name in f["narrow"]:
                return f["narrow"][name]
        return False

    def _bindings(self, name):
        for f in reversed(self.fstack):
            if name in f["bind"] or name in f["params"]:
                return f
        return None

    # ------------------------------------------------------------------ classes / functions
    def visit_Module(self, node):
        self._dicts = _dict_names(node)
        self._callees = {id(n.func) for n in ast.walk(node) if isinstance(n, ast.Call)}
        self._update_receivers = {id(n.func.value) for n in ast.walk(node) if isinstance(n, ast.Call)
                                  and isinstance(n.func, ast.Attribute) and n.func.attr == "update"}
        self.generic_visit(node)

    def visit_ClassDef(self, node):
        own, fields = set(), {}
        for n in ast.walk(node):
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name in DEGREE_ATTRS:
                own.add(n.name)
            targets = list(getattr(n, "targets", [])) + ([n.target] if isinstance(n, ast.AnnAssign) else [])
            for t in targets:
                if isinstance(t, ast.Name) and t.id in DEGREE_ATTRS:
                    own.add(t.id)
                if isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id in ("self", "cls"):
                    if t.attr in DEGREE_ATTRS:
                        own.add(t.attr)
                    fields.setdefault(t.attr, []).append(getattr(n, "value", None))
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value in DEGREE_ATTRS:
                own.add(n.value)  # a __slots__ entry / object.__setattr__ name: the class's own storage
        obj = self._resolve(node.name)
        methods = {b.name for b in node.body if isinstance(b, (ast.FunctionDef, ast.AsyncFunctionDef))}
        self.cstack.append({"name": node.name, "own": own, "fields": fields,
                            "expr": _expr_class(obj) if obj is not None else True,
                            "store": {"get", "lookup"} <= methods or {"of", "holds"} <= methods})
        self.generic_visit(node)
        self.cstack.pop()

    def visit_FunctionDef(self, node):
        params = {}
        for a in node.args.posonlyargs + node.args.args + node.args.kwonlyargs:
            params[a.arg] = ast.unparse(a.annotation) if a.annotation is not None else ""
        bind, imports = {}, {}
        for n in ast.walk(node):
            if isinstance(n, ast.ImportFrom) and n.module:
                try:
                    mod = importlib.import_module(n.module)
                except Exception:  # noqa: BLE001
                    mod = None
                for al in n.names:
                    imports[al.asname or al.name] = getattr(mod, al.name, None) if mod is not None else None
            if isinstance(n, ast.Assign):
                for t in n.targets:
                    if isinstance(t, ast.Name):
                        bind.setdefault(t.id, []).append(("value", n.value))
                    elif isinstance(t, (ast.Tuple, ast.List)) and isinstance(n.value, (ast.Tuple, ast.List)) \
                            and len(t.elts) == len(n.value.elts):
                        for te, ve in zip(t.elts, n.value.elts):
                            for nm in _names(te):
                                bind.setdefault(nm, []).append(("value", ve if isinstance(te, ast.Name) else None))
                    else:  # unpacked from one value: the element at its position
                        for nm, path in _paths(t):
                            bind.setdefault(nm, []).append(("unpack", (n.value, path)))
            elif isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name):
                bind.setdefault(n.target.id, []).append(("annot", ast.unparse(n.annotation)))
            elif isinstance(n, ast.AugAssign) and isinstance(n.target, ast.Name):
                bind.setdefault(n.target.id, []).append(("value", None))
            elif isinstance(n, ast.NamedExpr):
                bind.setdefault(n.target.id, []).append(("value", n.value))
            elif isinstance(n, (ast.For, ast.AsyncFor)):  # (a comprehension's target is its own scope)
                for nm, path in _paths(n.target):
                    bind.setdefault(nm, []).append(("elem", (n.iter, path)) if path else ("iter", n.iter))
            elif isinstance(n, ast.withitem) and n.optional_vars is not None:
                for nm in _names(n.optional_vars):
                    bind.setdefault(nm, []).append(("value", None))
            elif isinstance(n, ast.ExceptHandler) and n.name:
                bind.setdefault(n.name, []).append(("value", None))
        frame = {"name": node.name, "params": params, "bind": bind, "imports": imports, "narrow": {}}
        self.fstack.append(frame)
        for n in ast.walk(node):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "isinstance" \
                    and len(n.args) == 2 and isinstance(n.args[0], ast.Name):
                classes = n.args[1].elts if isinstance(n.args[1], ast.Tuple) else [n.args[1]]
                objs = [self._resolve(c.id) if isinstance(c, ast.Name) else self._resolve_attr(c) for c in classes]
                ok = all(isinstance(o, type) and not _expr_class(o) for o in objs)
                prev = frame["narrow"].get(n.args[0].id, True)
                frame["narrow"][n.args[0].id] = prev and ok
        self.generic_visit(node)
        self.fstack.pop()

    def _resolve_attr(self, e):
        if isinstance(e, ast.Attribute) and isinstance(e.value, ast.Name):
            base = self._resolve(e.value.id)
            return getattr(base, e.attr, None) if base is not None else None
        return None

    visit_AsyncFunctionDef = visit_FunctionDef

    def _comprehension_frame(self, node):
        bind = {}
        for gen in node.generators:
            for nm, path in _paths(gen.target):
                bind.setdefault(nm, []).append(("elem", (gen.iter, path)) if path else ("iter", gen.iter))
        return {"name": self._fn(), "params": {}, "bind": bind, "imports": {}, "narrow": {}}

    def visit_ListComp(self, node):
        self.fstack.append(self._comprehension_frame(node))
        self.generic_visit(node)
        self.fstack.pop()

    visit_SetComp = visit_GeneratorExp = visit_DictComp = visit_ListComp

    def visit_Lambda(self, node):
        params = {a.arg: "" for a in node.args.args}
        self.fstack.append({"name": self._fn(), "params": params, "bind": {}, "imports": {}, "narrow": {}})
        self.generic_visit(node)
        self.fstack.pop()

    def visit_If(self, node):
        routed = _routed_else(node.test)
        self.visit(node.test)
        for stmt in node.body:
            self.visit(stmt)
        self.routed.append(routed)
        for stmt in node.orelse:
            self.visit(stmt)
        self.routed.pop()

    def visit_IfExp(self, node):
        routed = _routed_else(node.test)
        self.visit(node.test)
        self.visit(node.body)
        self.routed.append(routed)
        self.visit(node.orelse)
        self.routed.pop()

    # ------------------------------------------------------------------ value classification
    def _denotes_graded(self, e, depth=0):
        if depth > 6:
            return False
        if isinstance(e, ast.Name):
            if e.id == "Graded":
                return True
            f = self._bindings(e.id)
            if f is not None and e.id in f["bind"]:
                return any(v is not None and self._denotes_graded(v, depth + 1) for _, v in f["bind"][e.id])
            return self._resolve(e.id) is _graded()
        if isinstance(e, ast.Attribute):
            return e.attr == "Graded"
        if isinstance(e, (ast.Tuple, ast.List, ast.Set)):
            return any(self._denotes_graded(x, depth + 1) for x in e.elts)
        return False

    def _safe_property(self, e, depth=0):
        """A query's property argument that is resolved, and is not ``Graded``."""
        if depth > 6 or self._denotes_graded(e):
            return False
        if isinstance(e, ast.Constant):
            return True
        if isinstance(e, ast.Call):
            return _callee_name(e) not in ("type", "getattr", "vars")
        if isinstance(e, (ast.Tuple, ast.List)):
            return all(self._safe_property(x, depth + 1) for x in e.elts)
        if ast.unparse(e) in self.routed:
            return True
        if isinstance(e, ast.Name):
            f = self._bindings(e.id)
            if f is not None:
                if e.id in f["params"] and e.id not in f["bind"]:
                    return True  # a pass-through: the function is a query, its call sites are checked
                binds = f["bind"].get(e.id, [])
                return bool(binds) and all(v is not None and (
                    self._safe_property(v, depth + 1) if kind == "value" else self._safe_iter(v, depth + 1))
                    for kind, v in binds)
            obj = self._resolve(e.id)
            return obj is not None and obj is not _graded() and not (
                isinstance(obj, type) and issubclass(_graded(), obj))
        return False

    def _safe_iter(self, e, depth):
        if isinstance(e, (ast.Tuple, ast.List, ast.Set)):
            return all(self._safe_property(x, depth + 1) for x in e.elts)
        return False

    def _non_node(self, e, depth=0):
        """Is the value of ``e`` shown to be no expression node?"""
        if depth > 8:
            return False
        if isinstance(e, ast.Constant):
            return True
        if isinstance(e, ast.Call):
            return self._non_node_call(e)
        if isinstance(e, ast.IfExp):
            return self._non_node(e.body, depth + 1) and self._non_node(e.orelse, depth + 1)
        if isinstance(e, ast.BoolOp):
            return all(self._non_node(v, depth + 1) for v in e.values)
        if isinstance(e, (ast.Tuple, ast.List)):  # an unpacked element of a collection of records
            return all(self._non_node(v, depth + 1) for v in e.elts)
        if isinstance(e, ast.Subscript):
            return self._non_node_collection(e.value, depth + 1)
        if isinstance(e, ast.Attribute):
            return self._non_node_attribute(e, depth)
        if isinstance(e, ast.Name):
            return self._non_node_name(e.id, depth)
        return False

    def _non_node_call(self, e):
        f = e.func
        obj = None
        if isinstance(f, ast.Name):
            obj = self._resolve(f.id)
        elif isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name):
            base = self._resolve(f.value.id)
            obj = getattr(base, f.attr, None) if base is not None and inspect.ismodule(base) else None
        if obj is None:
            return False
        if _judge_output(obj):
            return True
        if isinstance(obj, type):
            return not _expr_class(obj)
        try:
            ann = inspect.signature(obj).return_annotation
        except (TypeError, ValueError):
            return False
        text = ann if isinstance(ann, str) else getattr(ann, "__name__", repr(ann))
        return _non_node_annotation(str(text))

    def _non_node_collection(self, e, depth):
        if isinstance(e, (ast.Tuple, ast.List, ast.Set)):
            return all(self._non_node(x, depth + 1) for x in e.elts)
        if isinstance(e, (ast.ListComp, ast.GeneratorExp, ast.SetComp)):
            self.fstack.append(self._comprehension_frame(e))
            try:
                return self._non_node(e.elt, depth + 1)
            finally:
                self.fstack.pop()
        if isinstance(e, ast.Name):
            f = self._bindings(e.id)
            if f is None:
                return False
            key = (id(f), e.id, "many")
            if key in self._visiting:
                return True  # a fixpoint: the other bindings decide
            if e.id in f["params"]:
                ann = f["params"][e.id]
                if not (_non_node_annotation(ann) and any(w in ann for w in COLLECTION_WORDS)):
                    return False
                if e.id not in f["bind"]:
                    return True
            binds = f["bind"].get(e.id, [])
            self._visiting.add(key)
            try:
                return bool(binds) and all(v is not None and (
                    (kind == "value" and self._non_node_collection(v, depth + 1))
                    or (kind == "iter" and self._non_node_collection(v, depth + 1))
                    or (kind == "annot" and _non_node_annotation(v) and any(w in v for w in COLLECTION_WORDS)))
                    for kind, v in binds)
            finally:
                self._visiting.discard(key)
        if isinstance(e, ast.Subscript):
            return self._non_node_collection(e.value, depth + 1)
        if isinstance(e, ast.Attribute):
            ann = self._field_annotation(e)
            return ann is not None and _non_node_annotation(ann) and any(
                w in ann for w in ("Tuple", "List", "Iterable", "Sequence"))
        if isinstance(e, ast.Call):
            import builtins

            f = e.func
            obj = self._resolve(f.id) if isinstance(f, ast.Name) else None
            if obj in (builtins.list, builtins.tuple, builtins.set, builtins.frozenset, builtins.sorted,
                       builtins.reversed):
                return bool(e.args) and self._non_node_collection(e.args[0], depth + 1)
            return not isinstance(obj, type) and self._non_node_call(e)
        return False

    def _non_node_attribute(self, e, depth):
        if isinstance(e.value, ast.Name) and e.value.id in ("self", "cls") and self.cstack:
            values = self.cstack[-1]["fields"].get(e.attr, [])
            return bool(values) and all(v is not None and self._non_node(v, depth + 1) for v in values)
        ann = self._field_annotation(e)
        return ann is not None and _non_node_annotation(ann)

    def _field_annotation(self, e):
        """The declared annotation of the field ``e.attr`` of a parameter ``e.value`` annotated with a class that
        declares its fields (a dataclass / record: ``data: AlgebroidData`` and ``data.type``), else ``None``."""
        if not (isinstance(e, ast.Attribute) and isinstance(e.value, ast.Name)):
            return None
        f = self._bindings(e.value.id)
        if f is None or e.value.id not in f["params"] or e.value.id in f["bind"]:
            return None
        cls = self._resolve(f["params"][e.value.id].strip("'\""))
        if not isinstance(cls, type) or _expr_class(cls):
            return None
        for klass in cls.__mro__:
            ann = getattr(klass, "__annotations__", {}).get(e.attr)
            if ann is not None:
                return ann if isinstance(ann, str) else getattr(ann, "__name__", repr(ann))
        return None

    def _non_node_name(self, name, depth):
        if self._narrowed_non_node(name):
            return True
        f = self._bindings(name)
        if f is None:
            obj = self._resolve(name)
            return obj is not None and not isinstance(obj, type) and not _expr_class(type(obj)) \
                and not inspect.isfunction(obj)
        key = (id(f), name, "one")
        if key in self._visiting:
            return True  # a binding that refers back to itself: the other bindings decide (a fixpoint)
        if name in f["params"]:
            if not _non_node_annotation(f["params"][name]):
                return False
            if name not in f["bind"]:
                return True
        binds = f["bind"].get(name, [])
        if not binds:
            return False
        declared = [v for kind, v in binds if kind == "annot"]
        if declared:  # a local's declared type is its type in the whole scope (as a type checker reads it)
            return all(_non_node_annotation(v) for v in declared)
        self._visiting.add(key)
        try:
            return self._all_bindings_non_node(binds, depth)
        finally:
            self._visiting.discard(key)

    def _non_node_elem(self, coll, path, depth):
        """An element of the collection ``coll``, navigated by the unpacking ``path``, is no node."""
        if depth > 10:
            return False
        if path and path[0] is None:
            return self._non_node_collection(coll, depth + 1)
        if isinstance(coll, (ast.Tuple, ast.List, ast.Set)):
            return all(self._non_node_at(x, path, depth + 1) for x in coll.elts)
        if isinstance(coll, (ast.ListComp, ast.GeneratorExp, ast.SetComp)):
            self.fstack.append(self._comprehension_frame(coll))
            try:
                return self._non_node_at(coll.elt, path, depth + 1)
            finally:
                self.fstack.pop()
        if isinstance(coll, ast.Subscript):
            return self._non_node_elem(coll.value, path, depth + 1)
        if isinstance(coll, ast.Call) and coll.args:
            name = _callee_name(coll)
            if name == "zip" and path:
                i = path[0]
                return i < len(coll.args) and self._non_node_elem(coll.args[i], path[1:], depth + 1)
            if name == "enumerate" and path:
                return path[0] == 0 or self._non_node_elem(coll.args[0], path[1:], depth + 1)
            if name in ("sorted", "list", "tuple", "reversed", "set"):
                return self._non_node_elem(coll.args[0], path, depth + 1)
            return not path and self._non_node_collection(coll, depth + 1)
        if isinstance(coll, ast.Name):
            if not path:
                return self._non_node_collection(coll, depth + 1)
            f = self._bindings(coll.id)
            binds = f["bind"].get(coll.id, []) if f is not None else []
            return bool(binds) and all(kind == "value" and v is not None and self._non_node_elem(v, path, depth + 1)
                                       for kind, v in binds)
        return False

    def _non_node_at(self, e, path, depth):
        """The value ``e``, navigated by the unpacking ``path``, is no node."""
        if not path:
            return self._non_node(e, depth + 1)
        if isinstance(e, (ast.Tuple, ast.List)) and path[0] is not None and path[0] < len(e.elts):
            return self._non_node_at(e.elts[path[0]], path[1:], depth + 1)
        if isinstance(e, ast.Name):
            f = self._bindings(e.id)
            binds = f["bind"].get(e.id, []) if f is not None else []
            return bool(binds) and all(v is not None and (
                (kind == "value" and self._non_node_at(v, path, depth + 1))
                or (kind == "iter" and self._non_node_elem(v, path, depth + 1))) for kind, v in binds)
        return False

    def _all_bindings_non_node(self, binds, depth):
        for kind, v in binds:
            if kind == "elem":
                if not self._non_node_elem(v[0], v[1], depth + 1):
                    return False
                continue
            if kind == "unpack":
                value, path = v
                if isinstance(value, (ast.Tuple, ast.List, ast.Name)):
                    ok = self._non_node_at(value, path, depth + 1)
                elif isinstance(value, ast.Subscript) and not isinstance(value.slice, ast.Slice):
                    ok = self._non_node_elem(value.value, path, depth + 1)  # one element, unpacked
                else:
                    ok = self._non_node_elem(value, path[1:], depth + 1)  # an element of a sequence
                if not ok:
                    return False
                continue
            if v is None:
                return False
            if kind == "value" and not self._non_node(v, depth + 1):
                return False
            if kind == "iter" and not self._non_node_collection(v, depth + 1):
                return False
            if kind == "annot" and not _non_node_annotation(v):
                return False
        return True

    def _field_list_name(self, e):
        """``e`` iterates a declared field list (the fields protocol: the node's identity data), or is the
        ``name`` of such a field (``f.name`` for ``f`` in ``dataclasses.fields(v)``)."""
        if isinstance(e, ast.Attribute) and e.attr == "name":
            e = e.value
        if not isinstance(e, ast.Name):
            return False
        f = self._bindings(e.id)
        if f is None:
            return False
        binds = f["bind"].get(e.id, [])
        return bool(binds) and all(kind == "iter" and v is not None and any(
            (isinstance(x, ast.Name) and x.id in FIELD_LISTS) or (isinstance(x, ast.Attribute) and x.attr in FIELD_LISTS)
            for x in ast.walk(v)) for kind, v in binds)

    def _const_strings(self, e) -> bool:
        """``e`` is a literal (or module-level constant) collection of strings, none a degree attribute."""
        if isinstance(e, (ast.Tuple, ast.List, ast.Set)):
            return all(isinstance(x, ast.Constant) and isinstance(x.value, str) and x.value not in DEGREE_ATTRS
                       for x in e.elts)
        if isinstance(e, ast.Name) and self._bindings(e.id) is None:
            obj = self._resolve(e.id)
            return isinstance(obj, (tuple, list, frozenset, set)) and bool(obj) and all(
                isinstance(x, str) and x not in DEGREE_ATTRS for x in obj)
        return False

    def _const_name(self, e):
        if isinstance(e, ast.Constant):
            return isinstance(e.value, str)
        if not isinstance(e, ast.Name):
            return False
        f = self._bindings(e.id)
        if f is None:
            obj = self._resolve(e.id)
            return isinstance(obj, str) and obj not in DEGREE_ATTRS
        binds = f["bind"].get(e.id, [])
        return bool(binds) and all(kind == "iter" and v is not None and self._const_strings(v) for kind, v in binds)

    def _class_or_module(self, e, seen=None):
        seen = set() if seen is None else seen
        if isinstance(e, ast.Call):
            name = _callee_name(e)
            if name in ("type", "import_module"):
                return True
            if name == "get" and ast.unparse(e.func) == "sys.modules.get":
                return True
            if name == "getattr" and e.args:  # an attribute of a module / class walked by name
                return self._class_or_module(e.args[0], seen)
            return False
        if isinstance(e, ast.Name):
            if e.id == "self" and self.cstack and not self.cstack[-1]["expr"]:
                return True
            if e.id in seen:
                return True  # the walk's own fixpoint (found = getattr(found, part))
            f = self._bindings(e.id)
            if f is not None:
                binds = f["bind"].get(e.id, [])
                if e.id in f["params"] and not binds:
                    ann = f["params"][e.id]
                    return e.id in ("cls", "klass", "mcs") or ann.startswith(("type", "Type"))
                seen = seen | {e.id}
                return bool(binds) and all(v is not None and (
                    (kind == "iter" and "__mro__" in ast.unparse(v))
                    or (kind == "value" and self._class_or_module(v, seen))) for kind, v in binds)
            obj = self._resolve(e.id)
            return obj is not None and (isinstance(obj, type) or inspect.ismodule(obj))
        if isinstance(e, ast.Attribute) and isinstance(e.value, ast.Name) and self._bindings(e.value.id) is None:
            obj = self._resolve(e.value.id)
            return obj is not None and (isinstance(obj, type) or inspect.ismodule(obj))
        return False

    # ------------------------------------------------------------------ reads
    def _hit(self, kind, node):
        self.hits.append((kind, node.lineno, ast.unparse(node)))

    def visit_Call(self, node):
        name = _callee_name(node)
        if not self._in_judge():
            store = bool(self.cstack and self.cstack[-1]["store"])
            a_dict = _dict_receiver(node, self._dicts)
            props = [] if a_dict else _query_prop_args(node)
            roles = self.passes.get(name, {}) if isinstance(node.func, (ast.Name, ast.Attribute)) and not a_dict else {}
            props += [node.args[i] for i, role in roles.items() if role == "query" and len(node.args) > i]
            for arg in props:
                if self._denotes_graded(arg):
                    self._hit("graded-query", node)
                elif not store and not self._safe_property(arg):
                    self._hit("indirect-query", node)
            sort_key = self.rel == os.path.join("core", "order.py") and any(c["name"] == "_Encoder" for c in self.cstack)
            receiver = node.args[0] if node.args else None
            for arg in (_reader_name_args(node, self.passes) if self._a_reader(node) else ()):
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    if arg.value in DEGREE_ATTRS and not sort_key and not (
                            receiver is not None and ast.unparse(receiver).endswith(".bracket")):
                        self._hit("degree-attr-read", node)
                elif not (self._const_name(arg) or self._field_list_name(arg) or self._pass_through(arg)
                          or ast.unparse(arg) in self.routed
                          or (receiver is not None and self._class_or_module(receiver))):
                    self._hit("dynamic-attr", node)
            if name == "vars" and isinstance(node.func, ast.Name) and node.args \
                    and not self._class_or_module(node.args[0]):
                self._hit("dict-access", node)
        self.generic_visit(node)

    def _a_reader(self, call) -> bool:
        """Is the callee a dynamic attribute reader: a primitive (resolved by identity: the trust layer's
        ``declared_attr`` / ``declared_value`` / ``library_value`` / ``user_stated``, the builtins
        ``getattr`` / ``hasattr``, ``operator.attrgetter``, THE judge's ``_type_attr``) or a library function
        forwarding a parameter to one (:func:`_pass_through_functions`)? An unresolved callee of a reader's
        name is a reader (default-deny)."""
        import builtins
        import operator

        from jacopy.central.objects import kind
        from jacopy.core import trust

        name = _callee_name(call)
        if name in self.passes and any(r == "attr" for r in self.passes[name].values()):
            return True
        if name not in READERS and name != "attrgetter":
            return False
        prims = {id(o) for o in (trust.declared_attr, trust.declared_value, trust.library_value, trust.user_stated,
                                 builtins.getattr, builtins.hasattr, operator.attrgetter, kind._type_attr)}
        f = call.func
        obj = self._resolve(f.id) if isinstance(f, ast.Name) else self._resolve_attr(f)
        return obj is None or id(obj) in prims

    def _pass_through(self, arg):
        if not isinstance(arg, ast.Name) or not self.fstack:
            return False
        f = self.fstack[-1]
        return arg.id in f["params"] and arg.id not in f["bind"] and f["name"] in self.passes

    def visit_Attribute(self, node):
        if isinstance(node.ctx, ast.Load) and not self._in_judge():
            receiver = node.value
            if node.attr == "__dict__" and not self._class_or_module(receiver) \
                    and id(node) not in self._update_receivers:
                self._hit("dict-access", node)
            if node.attr == "fget" and isinstance(receiver, ast.Attribute) and receiver.attr in DEGREE_ATTRS:
                self._hit("node-degree", node)
            if node.attr in DEGREE_ATTRS and id(node) not in self._callees and not self._own_field(receiver, node.attr) \
                    and not self._defining_a_degree() and not self._non_node(receiver) \
                    and not ast.unparse(receiver).endswith(".bracket"):
                self._hit("node-degree", node)
        self.generic_visit(node)

    def _defining_a_degree(self) -> bool:
        """Inside a class's own degree attribute (``def degree(self)``): the definition of the node's degree
        computes it (from its stored data or its parts); that is the node's own degree, not a second reader."""
        return bool(self.cstack) and bool(self.fstack) and self.fstack[-1]["name"] in DEGREE_ATTRS

    def _own_field(self, receiver, attr):
        """``self.<attr>`` in a class that defines / assigns / slots the attribute, or ``self._degree`` (an
        object's private storage, read by its own class)."""
        return isinstance(receiver, ast.Name) and receiver.id in ("self", "cls") and bool(self.cstack) \
            and (attr in self.cstack[-1]["own"] or attr.startswith("_"))


_PASSES = None


def _passes():
    global _PASSES
    if _PASSES is None:
        _PASSES = _pass_through_functions()
    return _PASSES


def _scan_source(src, rel="algebra/example.py", module=None):
    from jacopy.central.objects import form

    scan = _Scan(rel, module if module is not None else form, _passes())
    scan.visit(ast.parse(src))
    return scan.hits


def _scan():
    _load_packages()
    hits = []
    for rel, path in _library_files():
        scan = _Scan(rel, _module_of(rel), _passes())
        scan.visit(ast.parse(open(path, encoding="utf-8").read()))
        hits.extend(f"{kind} {rel}:{line} {text[:110]}" for kind, line, text in scan.hits)
    return hits


def test_no_degree_reader_outside_the_judge():
    assert _scan() == []


def test_the_judge_reads_what_the_others_may_not():
    """Two-way: the judge's own functions DO the reads the scan forbids elsewhere (the same scan run over them,
    renamed out of :data:`JUDGE`, is red), and every judge function is used outside kind.py."""
    from jacopy.central.objects import kind

    for name in ("own_degree", "declared_graded", "_symbolic_graded_declarations"):
        src = inspect.getsource(getattr(kind, name))
        scan = _Scan("algebra/example.py", kind, _passes())
        scan.visit(ast.parse(src))
        assert scan.hits, name
    users = {"own_degree": 0, "declared_graded": 0, "declared_degree": 0, "degree_reading": 0,
             "class_degree_reading": 0, "anticommuting_parity": 0}
    for rel, path in _library_files():
        if rel != KIND:
            text = open(path, encoding="utf-8").read()
            for name in users:
                users[name] += text.count(name + "(")
    assert all(users.values()), users


#: every shape of the K1 r1 evasion probe (``k1_scan_evasion.py``, 21 shapes and the control), the mutant M2,
#: the other degree attributes (K-2) and the pass-through closure
EVASIONS = {
    "literal (control)": "def f(x, registry):\n    return registry.get(x, Graded)\n",
    "alias name, receiver 'r'": "def f(x, r):\n    G = Graded\n    return r.get(x, G)\n",
    "alias name, receiver 'registry'": "def f(x, registry):\n    G = Graded\n    return registry.get(x, G)\n",
    "module attr properties.Graded": "def f(x, registry):\n    return registry.get(x, properties.Graded)\n",
    "getattr(registry,'get')": "def f(x, registry):\n    return getattr(registry, 'get')(x, Graded)\n",
    "kwarg prop_cls=Graded": "def f(x, registry):\n    return registry.get(x, prop_cls=Graded)\n",
    "self.get in a method": "class R:\n    def f(self, x):\n        return self.get(x, Graded)\n",
    "bucket.of(Graded)": "def f(x, registry):\n    return registry._props[x].of(Graded)\n",
    "type(p).__name__ == 'Graded' over all_for":
        "def f(x, registry):\n    for p in registry.all_for(x):\n        if type(p).__name__ == 'Graded':\n"
        "            return getattr(p, 'deg' + 'ree')\n",
    "all_for + getattr(p,'degree')":
        "def f(x, registry):\n    for p in registry.all_for(x):\n        if isinstance(p, Graded):\n"
        "            return getattr(p, 'degree')\n",
    "list(all_for) then p.degree":
        "def f(x, registry):\n    ps = list(registry.all_for(x))\n    return [p.degree for p in ps if isinstance(p, Graded)]\n",
    "getattr computed name": "def f(x):\n    name = 'deg' + 'ree'\n    return getattr(x, name)\n",
    "vars(x)['_degree']": "def f(x):\n    if isinstance(x, Form):\n        return vars(x)['_degree']\n",
    "x.__dict__['_degree']": "def f(x):\n    return x.__dict__['_degree']\n",
    "x._degree on narrowed Form": "def f(x):\n    if isinstance(x, Form):\n        return x._degree\n",
    "type(x).degree.fget(x)": "def f(x):\n    return type(x).degree.fget(x)\n",
    "attrgetter('degree')": "def f(x):\n    return operator.attrgetter('degree')(x)\n",
    "x.degree unnarrowed (duck)": "def f(op):\n    return op.degree.parity()\n",
    "x.degree narrowed via hasattr": "def f(op):\n    if hasattr(op, 'degree'):\n        return op.degree\n",
    "narrowed by issubclass(type(x), Form)": "def f(x):\n    if issubclass(type(x), Form):\n        return x.degree\n",
    "narrowed alias then attr": "def f(x):\n    if isinstance(x, Form):\n        y = x\n        return y.degree\n",
    "lambda body": "T = {Form: lambda op: op.degree}\n",
    "M2: getattr(registry, 'lookup')(n, Graded).prop":
        "def f(n, registry):\n    return getattr(registry, 'lookup')(n, Graded).prop\n",
    "wedge_degree attribute": "def f(c):\n    return c.wedge_degree\n",
    "multivector_degree attribute": "def f(op):\n    return op.multivector_degree\n",
    "declared_attr of wedge_degree": "def f(c):\n    return declared_attr(c, 'wedge_degree')\n",
    "a pass-through query helper": "def g(x, registry, cls):\n    return registry.get(x, cls)\n\ndef f(x, registry):\n"
                                   "    return g(x, registry, Graded)\n",
    "a loop over Graded": "def f(x, registry):\n    for cls in (Graded, Scalar):\n        registry.lookup(x, cls)\n",
}


@pytest.mark.parametrize("label", sorted(EVASIONS))
def test_wrong_fix_every_evasion_shape_is_caught(label, monkeypatch):
    """WRONG-FIX shapes: each second reader, written anywhere in the library, is red (K1 r1 K-1: 21 shapes, the
    mutant M2, the other degree attributes of K-2, a query forwarded through a helper)."""
    if label == "a pass-through query helper":
        monkeypatch.setattr(sys.modules[__name__], "_PASSES", dict(_passes(), g={2: "query"}))
    assert _scan_source(EVASIONS[label]), label


EXCLUSIONS = [
    "def f(x, registry):\n    for cls in (NonCommuting, AntiCommuting):\n        registry.lookup(x, cls)\n",
    "def f(x, registry, prop_cls):\n    return registry.get(x, prop_cls)\n",
    "def f(e):\n    return declared_attr(e.bracket, \"degree\")\n",
    "def f(x, registry):\n    k = kind_of(x, registry)\n    return k.degree\n",
    "def f(x, registry):\n    return [k.degree for k in [kind_of(c, registry) for c in x.children]]\n",
    "class A:\n    def __init__(self):\n        self._degree = 1\n\n    def d(self):\n        return self._degree\n",
    "def f(x, registry):\n    return degree_reading(x, registry).exterior_degree\n",
    "def f(node):\n    return [getattr(node, n) for n in type(node).__slots__]\n",
    "def f(cls):\n    return cls.__dict__.get('x')\n",
    "def f(node):\n    return node.degree(1)\n",
]


@pytest.mark.parametrize("snippet", EXCLUSIONS)
def test_the_structural_exclusions_hold(snippet):
    from jacopy.central.objects import kind

    assert _scan_source(snippet, module=kind) == []


@pytest.mark.parametrize("mutant", [
    "graded = getattr(registry, 'lookup')(n, Graded).prop",  # the K1 r1 mutant M2
    "graded = registry.lookup(n, Graded).prop",  # M1
    "graded = n.degree",
])
def test_wrong_fix_a_second_reader_in_the_library_is_red(mutant):
    """The mutants of the K1 r1 gate, written into the real ``_consistently_odd`` (scanned with its module)."""
    from jacopy.central.calculus import scalars

    src = inspect.getsource(scalars._consistently_odd)
    body = src.replace("    certified = anticommuting_parity(n)\n", f"    {mutant}\n    certified = anticommuting_parity(n)\n")
    assert body != src
    scan = _Scan(os.path.join("central", "calculus", "scalars.py"), scalars, _passes())
    scan.visit(ast.parse(body))
    assert scan.hits, mutant


def test_runtime_tripwire_every_node_degree_read_comes_from_the_judge(monkeypatch):
    """Over the T0.0 corpus and the gate round 1 rows: each read of a library node's ``degree`` property is
    made by THE judge (``own_degree``; frames inside ``core/trust.py`` -- the recorded-read helpers the judge
    calls -- are looked through), or by a degree property's own body (a computed degree)."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import test_contract_degree_judge as T

    _load_packages()
    from jacopy.core.expr import Expr

    classes, stack = set(), [Expr]
    while stack:
        for sub in stack.pop().__subclasses__():
            stack.append(sub)
            if sub.__module__.startswith("jacopy.") and isinstance(sub.__dict__.get("degree"), property):
                classes.add(sub)
    seen = set()
    trust_file = os.path.join("core", "trust.py")
    for cls in classes:
        prop = cls.__dict__["degree"]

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
    outside = {s for s in seen if s not in {(KIND, "own_degree"), (KIND, "_type_attr")}
               and not s[0].startswith("oracle" + os.sep) and s[1] not in DEGREE_ATTRS}
    assert outside == set()
