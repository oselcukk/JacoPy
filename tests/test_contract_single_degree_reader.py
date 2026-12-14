"""ONE reader of a degree (K-SAG F26-T T0.0, Q-T00-3; KS-1: no copies of a judge), DEFAULT-DENY (gate r1 K1 K-1,
K-2; gate r2 ruling 4).

Two halves, both default-deny:

* **At runtime** (``tests/_degree_tripwire.py``; ``conftest`` arms it for the whole session with
  ``JACOPY_DEGREE_TRIPWIRE=1`` and for the tests marked ``degree_tripwire`` in every run): every
  library read of a node's degree attribute, of a ``Graded`` declaration's degree and every registry query of
  ``Graded`` is checked against its call stack: THE judge does it, or a structural rule allows it. Whatever the
  spelling, a read that runs is seen.
* **Statically** (this file): outside THE judge (``central/objects/kind.py``: :data:`JUDGE`) no library function
  reads a degree, in any spelling. A read that cannot be SHOWN not to be one is red. Nothing is trusted that
  the code does not establish: no annotation (a parameter is shown no node only when EVERY call site the library
  has passes one shown so — an interprocedural fixpoint, :func:`_inference` — a function referenced as a value
  or a method called on a receiver the scan cannot resolve has call sites it cannot see), no ``isinstance``
  outside the branch it guards (narrowing is flow-sensitive: the ``if`` body of a positive test, the rest of
  the block after a negative test that leaves it), no helper's NAME (only a degree property's own body reads
  ``self``'s parts), no receiver-name suffix.

Rules:

* **Registry queries of ``Graded``.** A query call — ``get`` / ``peek`` / ``lookup`` / ``has`` / ``lookup_all``
  / ``hides`` / ``_raw`` / ``_cascade`` on any receiver, a store bucket's ``of`` / ``holds`` / ``drop``, the
  same names reached through ``getattr(receiver, "<name>")`` or ``operator.methodcaller`` — with ``Graded`` in
  any argument (positional, keyword, ``*`` / ``**`` unpacking) is red; so is one whose property argument cannot
  be resolved (a parameter forwards: every function that forwards a parameter into a query is itself a query,
  and ITS call sites are checked the same way). ``Graded`` passed to any other call (but ``isinstance`` /
  ``issubclass``) or used as a subscript is red; a bound query method taken as a value is red.
* **Degree attributes.** :data:`DEGREE_ATTRS` loaded on a receiver not shown to be a non-node is red; so is a
  subscript by a degree attribute's name (``type(x).__dict__["degree"]``, ``asdict(p)["degree"]``), a class
  pattern naming one (``case Form(degree=k)``), ``vars`` / ``__dict__`` / ``asdict`` / ``astuple`` /
  ``__reduce_ex__`` / ``__getstate__`` of a receiver not shown no node, ``.fget`` / ``.__get__`` of a degree
  attribute or of a ``getattr`` by a computed name.
* **Dynamic reads.** ``getattr`` / ``hasattr`` / ``attrgetter`` / ``inspect.getattr_static`` /
  ``__getattribute__`` / ``declared_attr`` / ``declared_value`` / ``library_value`` / ``user_stated`` /
  ``_type_attr`` (and every library function forwarding a parameter as the attribute name to one) with a degree
  attribute literal is red; with a non-literal name it is red unless the name is a constant string, the loop
  variable over a declared field list (the node's identity data), a pass-through parameter, or the receiver is
  a module or a class. A reader primitive taken as a VALUE (``functools.partial(getattr, x)``, ``map(getattr,
  ...)``, ``functools.reduce(getattr, ...)``) is red.

Structural exclusions (rules, never a list of sites): a class's own field ``self.<attr>`` (its storage); a
degree property's own body reading ``self``'s parts (the computed degree); a value THE judge returns
(``kind_of`` -> ``Kind``, ``degree_reading`` -> ``DegreeReading``) or a non-expression class builds; the
structural order's key encoder (``core/order.py`` ``_Encoder``, the class object: the value only builds a sort
key); the oracle (independence; its module boundary). Two-way: the judge's own functions DO these reads.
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
                                    "class_degree_reading", "_degree_declarations", "bracket_degree_shift",
                                    "hides_declarations", "declaration_payload", "declared_properties")}
DEGREE_ATTRS = {"degree", "_degree", "wedge_degree", "multivector_degree"}
#: gate r3 K1 K-1: keys that hold a node's degree among their fields (indexing one is a degree read)
IDENTITY_KEYS = {"_key", "structural_key", "identity_fields_key", "_lazy_order"}
#: gate r3 K1 K-1: the registry's private stores (read only by the store and THE judge)
REGISTRY_STORES = {"_props", "_by_class", "_by_predicate"}
#: gate r3 K1 K-1: string methods that parse a text
TEXT_PARSERS = {"split", "rsplit", "partition", "rpartition", "find", "rfind", "index", "rindex", "startswith",
                "endswith", "count", "search", "match", "fullmatch", "findall", "finditer", "sub"}
REGISTRY = os.path.join("core", "registry.py")
ORDER = os.path.join("core", "order.py")
QUERIES = {"get", "peek", "lookup", "has", "lookup_all", "hides", "_raw", "_cascade"}
BUCKET = {"of", "holds", "drop"}
QUERY_KEYWORDS = {"prop_cls", "cls", "kind", "prop_classes"}
READERS = {"declared_attr": 1, "declared_value": 1, "library_value": 1, "_declared_attr": 1, "_library_value": 1,
           "getattr": 1, "hasattr": 1, "_type_attr": 1, "user_stated": 1, "_user_stated": 1, "_provider": 1,
           "getattr_static": 1}
FIELD_LISTS = {"__slots__", "_slotnames", "reference_field_names", "slot_names", "identity_fields",
               "field_names", "CONTEXT_FIELDS", "REFERENCE_FIELDS", "fields", "_slot_names"}
DICT_MAKERS = {"dict", "defaultdict", "OrderedDict", "Counter"}
#: calls that read every field of their argument
DUMPS = {"asdict", "astuple", "__reduce_ex__", "__reduce__", "__getstate__"}
#: the judge's outputs (kind.py): a value they return is THE judge's reading, its fields are read freely
#: (``declared_graded`` returns the ``Graded`` DECLARATION itself, a degree carrier: its ``degree`` is read by
#: ``graded_degree``, so it is no judge output — the hole the runtime tripwire found in this round)
JUDGE_OUTPUTS = {"declared_degree", "degree_reading", "own_degree", "kind_of", "graded_degree",
                 "class_degree_reading", "type_degree", "typed_answer", "declaration_payload",
                 "bracket_degree_shift"}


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


def _reader_primitives():
    import builtins
    import operator

    from jacopy.central.objects import kind
    from jacopy.core import trust

    return {id(o) for o in (trust.declared_attr, trust.declared_value, trust.library_value, trust.user_stated,
                            builtins.getattr, builtins.hasattr, operator.attrgetter, operator.methodcaller,
                            inspect.getattr_static, kind._type_attr)}


def _code_key(obj):
    """``(file relative to the library, first line)`` of a LIBRARY function (unwrapped), else ``None``."""
    try:
        obj = inspect.unwrap(getattr(obj, "__func__", obj))
    except Exception:  # noqa: BLE001 - an object that cannot be unwrapped is no function the scan can see
        return None
    code = getattr(obj, "__code__", None)
    if code is None or not inspect.isfunction(obj):
        return None
    fn = os.path.abspath(code.co_filename)
    if not fn.startswith(ROOT + os.sep):
        return None
    return os.path.relpath(fn, ROOT), code.co_firstlineno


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
    """Every argument of a query / bucket call (any position, keyword, unpacking): the property is among them."""
    name = _callee_name(call)
    if name not in QUERIES | BUCKET or not isinstance(call.func, (ast.Attribute, ast.Call)):
        return []
    out = list(call.args[1:2]) if name in QUERIES else list(call.args[:1])
    out += [k.value for k in call.keywords if k.arg in QUERY_KEYWORDS or k.arg is None]
    out += [a for a in call.args if isinstance(a, ast.Starred)]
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
    if name == "__getattribute__":
        out += list(call.args[1:2] if _getattribute_on_object(call) else call.args[:1])
    return out


def _getattribute_on_object(call) -> bool:
    f = call.func
    return isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id in ("object", "type")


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


def _exits(stmts) -> bool:
    """Does the block leave its enclosing block on every path (its last statement returns, raises, continues
    or breaks)?"""
    return bool(stmts) and isinstance(stmts[-1], (ast.Return, ast.Raise, ast.Continue, ast.Break))


class _Evidence:
    """What one scan of the library saw: for every library function (``(file, first line)``), the evidence of
    each parameter at each call site (``one``: the value is no node; ``many``: a collection of no nodes;
    ``cls``: a class or a module), of each returned value, the functions referenced as values (``escaped``: call
    sites the scan cannot see) and the method names called on receivers it cannot resolve."""

    def __init__(self):
        self.params, self.defaults, self.methods = {}, {}, {}
        self.calls = {}  # key -> {param: [(one, many, cls)]}
        self.ret, self.ret_many = {}, {}
        self.escaped, self.escaped_names = set(), set()

    def solve(self):
        out = {"one": {}, "many": {}, "cls": {}, "ret": {}, "ret_many": {}}
        for key, params in self.params.items():
            blind = key in self.escaped or self.methods.get(key) in self.escaped_names
            seen = self.calls.get(key, {})
            for level, i in (("one", 0), ("many", 1), ("cls", 2)):
                out[level][key] = {p: (not blind and bool(seen.get(p)) and all(e[i] for e in seen[p]))
                                   for p in params}
            out["ret"][key] = all(self.ret.get(key, [True]))
            out["ret_many"][key] = all(self.ret_many.get(key, [True]))
        return out


class _Scan(ast.NodeVisitor):
    def __init__(self, rel, module, passes=None, infer=None, collect=None):
        self.rel, self.module, self.hits = rel, module, []
        self.passes = passes if passes is not None else {}
        self.infer, self.collect = infer, collect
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
        """``name`` narrowed, at this point of the flow, to a class that is no expression class."""
        return any(f["narrow"].get(name) for f in reversed(self.fstack))

    def _bindings(self, name):
        for f in reversed(self.fstack):
            if name in f["bind"] or name in f["params"]:
                return f
        return None

    def _param_ok(self, f, name, level):
        """Is the parameter ``name`` of the function of frame ``f`` shown (``level``) at every call site?"""
        if f.get("self") == name:
            return level == "one" and not (self.cstack and self.cstack[-1]["expr"])
        if f.get("clsparam") == name:
            return level == "cls"
        key = f.get("key")
        if key is None:
            return False
        if self.infer is None:
            return True  # the optimistic first pass of the fixpoint
        return self.infer[level].get(key, {}).get(name, False)

    # ------------------------------------------------------------------ classes / functions
    def visit_Module(self, node):
        self._dicts = _dict_names(node)
        self._callees = {id(n.func) for n in ast.walk(node) if isinstance(n, ast.Call)}
        self._callees |= {id(d) for n in ast.walk(node) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef,
                                                                             ast.ClassDef)) for d in n.decorator_list}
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
        obj = self._resolve(node.name) if not self.fstack and not self.cstack else None
        methods = {b.name for b in node.body if isinstance(b, (ast.FunctionDef, ast.AsyncFunctionDef))}
        assigned = {t.id for b in node.body if isinstance(b, (ast.Assign, ast.AnnAssign))
                    for t in (b.targets if isinstance(b, ast.Assign) else [b.target]) if isinstance(t, ast.Name)}
        self.cstack.append({"name": node.name, "own": own, "fields": fields, "obj": obj,
                            "expr": _expr_class(obj) if obj is not None else True,
                            "members": methods | assigned | set(fields),
                            "store": {"get", "lookup"} <= methods or {"of", "holds"} <= methods})
        for d in node.decorator_list:
            self.visit(d)
        for b in node.body:
            self.visit(b)
        self.cstack.pop()

    def _def_key(self, node):
        first = min([node.lineno] + [d.lineno for d in node.decorator_list])
        return (self.rel, first)

    def visit_FunctionDef(self, node):
        params = {}
        for a in node.args.posonlyargs + node.args.args + node.args.kwonlyargs:
            params[a.arg] = True
        for a in (node.args.vararg, node.args.kwarg):
            if a is not None:
                params[a.arg] = True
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
                # the annotation is not trusted: the bound value decides (none: unknown)
                bind.setdefault(n.target.id, []).append(("value", n.value))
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
            elif isinstance(n, (ast.MatchAs, ast.MatchStar)) and getattr(n, "name", None):
                bind.setdefault(n.name, []).append(("value", None))
            # a collection grown in place: every element put in it is one of its elements
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and isinstance(n.func.value, ast.Name):
                if n.func.attr in ("append", "add", "appendleft") and n.args:
                    bind.setdefault(n.func.value.id, []).append(("item", n.args[-1]))
                elif n.func.attr == "insert" and len(n.args) == 2:
                    bind.setdefault(n.func.value.id, []).append(("item", n.args[1]))
                elif n.func.attr in ("extend", "update", "extendleft") and n.args:
                    bind.setdefault(n.func.value.id, []).append(("items", n.args[0]))
            if isinstance(n, ast.Assign):
                for t in n.targets:
                    if isinstance(t, ast.Subscript) and isinstance(t.value, ast.Name):
                        bind.setdefault(t.value.id, []).append(("item", n.value))
            if isinstance(n, ast.AugAssign) and isinstance(n.target, ast.Name):
                bind[n.target.id][-1] = ("items", n.value)
        key = self._def_key(node)
        decorators = {ast.unparse(d) for d in node.decorator_list}
        if node.name in ("__init_subclass__", "__class_getitem__", "__new__"):
            decorators.add("classmethod")  # implicitly bound to the class
        in_class = bool(self.cstack) and (not self.fstack or self.fstack[-1].get("class_level"))
        first = (node.args.posonlyargs + node.args.args)[:1]
        frame = {"name": node.name, "params": params, "bind": bind, "imports": imports, "narrow": {}, "key": key,
                 "localdefs": {}, "property": "property" in decorators,
                 "self": first[0].arg if in_class and first and "staticmethod" not in decorators
                 and "classmethod" not in decorators else None,
                 "clsparam": first[0].arg if in_class and first and "classmethod" in decorators else None}
        if self.fstack:
            self.fstack[-1]["localdefs"][node.name] = key
        if self.collect is not None:
            self.collect.params[key] = list(params)
            self.collect.positional[key] = [a.arg for a in node.args.posonlyargs + node.args.args]
            args = node.args.posonlyargs + node.args.args
            defaults = dict(zip([a.arg for a in args][len(args) - len(node.args.defaults):], node.args.defaults))
            defaults.update({a.arg: d for a, d in zip(node.args.kwonlyargs, node.args.kw_defaults) if d is not None})
            self.collect.defaults[key] = {p: (self._non_node(d), self._non_node_collection(d, 0),
                                              self._class_or_module(d)) for p, d in defaults.items()}
            if in_class:
                self.collect.methods[key] = node.name
            if node.args.vararg is not None or node.args.kwarg is not None:
                self.collect.escaped.add(key)
        for d in node.decorator_list:
            self.visit(d)
        self.visit(node.args)
        self.fstack.append(frame)
        self._visit_block(node.body)
        self.fstack.pop()

    visit_AsyncFunctionDef = visit_FunctionDef

    def _resolve_attr(self, e):
        if isinstance(e, ast.Attribute) and isinstance(e.value, ast.Name):
            base = self._resolve(e.value.id)
            return getattr(base, e.attr, None) if base is not None else None
        return None

    # ------------------------------------------------------------------ flow-sensitive narrowing
    def _narrowing(self, test):
        """``[(name, positive)]`` a test narrows: ``isinstance(name, C)`` / ``type(name) is C`` to classes that
        are no expression class (``positive``), or their negation (``not isinstance``, ``is not``)."""
        if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
            return [(n, not pos) for n, pos in self._narrowing(test.operand)]
        if isinstance(test, ast.Call) and isinstance(test.func, ast.Name) and test.func.id == "isinstance" \
                and len(test.args) == 2 and isinstance(test.args[0], ast.Name) \
                and self._resolve("isinstance") is isinstance:
            classes = test.args[1].elts if isinstance(test.args[1], ast.Tuple) else [test.args[1]]
            return [(test.args[0].id, True)] if self._non_node_classes(classes) else []
        if isinstance(test, ast.Compare) and len(test.ops) == 1 and isinstance(test.ops[0], (ast.Is, ast.IsNot)) \
                and isinstance(test.left, ast.Call) and isinstance(test.left.func, ast.Name) \
                and test.left.func.id == "type" and len(test.left.args) == 1 and isinstance(test.left.args[0], ast.Name):
            if self._non_node_classes(test.comparators):
                return [(test.left.args[0].id, isinstance(test.ops[0], ast.Is))]
        return []

    def _non_node_classes(self, classes) -> bool:
        objs = [self._resolve(c.id) if isinstance(c, ast.Name) else self._resolve_attr(c) for c in classes]
        return bool(objs) and all(isinstance(o, type) and not _expr_class(o) for o in objs)

    def _visit_block(self, stmts):
        frame = self.fstack[-1] if self.fstack else None
        pushed = []
        for st in stmts:
            self.visit(st)
            if frame is None:
                continue
            names = []
            if isinstance(st, ast.If) and _exits(st.body) and not st.orelse:
                names = [n for n, pos in self._narrowing(st.test) if not pos]
            elif isinstance(st, ast.Assert):
                names = [n for n, pos in self._narrowing(st.test) if pos]
            for n in names:
                if not frame["narrow"].get(n):
                    frame["narrow"][n] = True
                    pushed.append(n)
        for n in pushed:
            frame["narrow"].pop(n, None)

    def _with_narrowing(self, names, stmts):
        frame = self.fstack[-1] if self.fstack else None
        pushed = []
        if frame is not None:
            for n in names:
                if not frame["narrow"].get(n):
                    frame["narrow"][n] = True
                    pushed.append(n)
        self._visit_block(stmts)
        for n in pushed:
            frame["narrow"].pop(n, None)

    def visit_If(self, node):
        routed = _routed_else(node.test)
        self.visit(node.test)
        narrows = self._narrowing(node.test)
        self._with_narrowing([n for n, pos in narrows if pos], node.body)
        self.routed.append(routed)
        self._with_narrowing([n for n, pos in narrows if not pos], node.orelse)
        self.routed.pop()

    def visit_For(self, node):
        self.visit(node.target)
        self.visit(node.iter)
        self._visit_block(node.body)
        self._visit_block(node.orelse)

    visit_AsyncFor = visit_For

    def visit_While(self, node):
        self.visit(node.test)
        self._visit_block(node.body)
        self._visit_block(node.orelse)

    def visit_With(self, node):
        for item in node.items:
            self.visit(item)
        self._visit_block(node.body)

    visit_AsyncWith = visit_With

    def visit_Try(self, node):
        self._visit_block(node.body)
        for h in node.handlers:
            if h.type is not None:
                self.visit(h.type)
            self._visit_block(h.body)
        self._visit_block(node.orelse)
        self._visit_block(node.finalbody)

    visit_TryStar = visit_Try

    def visit_IfExp(self, node):
        routed = _routed_else(node.test)
        self.visit(node.test)
        narrows = self._narrowing(node.test)
        frame = self.fstack[-1] if self.fstack else None
        pushed = [n for n, pos in narrows if pos and frame is not None and not frame["narrow"].get(n)]
        for n in pushed:
            frame["narrow"][n] = True
        self.visit(node.body)
        for n in pushed:
            frame["narrow"].pop(n, None)
        self.routed.append(routed)
        self.visit(node.orelse)
        self.routed.pop()

    def _comprehension_frame(self, node):
        bind = {}
        for gen in node.generators:
            for nm, path in _paths(gen.target):
                bind.setdefault(nm, []).append(("elem", (gen.iter, path)) if path else ("iter", gen.iter))
        return {"name": self._fn(), "params": {}, "bind": bind, "imports": {}, "narrow": {}, "key": None,
                "localdefs": {}}

    def visit_ListComp(self, node):
        self.fstack.append(self._comprehension_frame(node))
        self.generic_visit(node)
        self.fstack.pop()

    visit_SetComp = visit_GeneratorExp = visit_DictComp = visit_ListComp

    def visit_Lambda(self, node):
        params = {a.arg: True for a in node.args.args}
        self.fstack.append({"name": self._fn(), "params": params, "bind": {}, "imports": {}, "narrow": {},
                            "key": None, "localdefs": {}})
        self.generic_visit(node)
        self.fstack.pop()

    def visit_Return(self, node):
        if self.collect is not None and self.fstack and self.fstack[-1].get("key") is not None:
            key = self.fstack[-1]["key"]
            v = node.value
            self.collect.ret.setdefault(key, []).append(v is None or self._non_node(v))
            self.collect.ret_many.setdefault(key, []).append(v is None or self._non_node_collection(v, 0))
        self.generic_visit(node)

    def visit_Yield(self, node):
        if self.collect is not None and self.fstack and self.fstack[-1].get("key") is not None:
            key = self.fstack[-1]["key"]
            self.collect.ret.setdefault(key, []).append(False)  # a generator: no one value
            # what a generator YIELDS is the collection its callers iterate (``for n in iter_nodes(c)``): each
            # yielded value must be shown no node, or the loop variable is a node (fix round 4, test audit
            # B-1: an empty evidence list read as "no node" made every generator's items safe)
            v = node.value
            many = v is None or (self._non_node_collection(v, 0) if isinstance(node, ast.YieldFrom)
                                 else self._non_node(v))
            self.collect.ret_many.setdefault(key, []).append(many)
        self.generic_visit(node)

    visit_YieldFrom = visit_Yield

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
        if isinstance(e, ast.Starred):
            return self._denotes_graded(e.value, depth + 1)
        if isinstance(e, ast.Dict):
            return any(v is not None and self._denotes_graded(v, depth + 1) for v in e.values)
        if isinstance(e, ast.Subscript):
            return self._denotes_graded(e.value, depth + 1)
        return False

    def _safe_property(self, e, depth=0):
        """A query's property argument that is resolved, and is not ``Graded``."""
        if depth > 6 or self._denotes_graded(e):
            return False
        if isinstance(e, ast.Constant):
            return True
        if isinstance(e, ast.Call):
            return _callee_name(e) not in ("type", "getattr", "vars", "globals", "locals")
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
                    self._safe_property(v, depth + 1) if kind in ("value", "item") else self._safe_iter(v, depth + 1))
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
        if isinstance(e, (ast.JoinedStr, ast.Compare, ast.Dict, ast.DictComp, ast.Set, ast.SetComp, ast.ListComp,
                          ast.GeneratorExp)):
            return True  # a string, a bool, a container: none carries a degree attribute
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

    def _callee_object(self, f):
        if isinstance(f, ast.Name):
            if self._bindings(f.id) is not None:
                return None
            return self._resolve(f.id)
        if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name):
            if self._bindings(f.value.id) is not None:
                return None
            base = self._resolve(f.value.id)
            return getattr(base, f.attr, None) if base is not None and (
                inspect.ismodule(base) or isinstance(base, type)) else None
        return None

    def _non_node_call(self, e):
        f = e.func
        if isinstance(f, ast.Name):
            for fr in reversed(self.fstack):
                if f.id in fr.get("localdefs", {}):
                    return self._ret_ok(fr["localdefs"][f.id], "ret")
        if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id in ("self", "cls") \
                and self.cstack and self.cstack[-1]["obj"] is not None:
            meth = inspect.getattr_static(self.cstack[-1]["obj"], f.attr, None)
            key = _code_key(meth)
            return key is not None and self._ret_ok(key, "ret")
        obj = self._callee_object(f)
        if obj is None:
            return False
        if _judge_output(obj):
            return True
        if isinstance(obj, type):
            return not _expr_class(obj)
        key = _code_key(obj)
        return key is not None and self._ret_ok(key, "ret")

    def _ret_ok(self, key, level):
        if self.infer is None:
            return True
        return self.infer[level].get(key, False)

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
            binds = f["bind"].get(e.id, [])
            if e.id in f["params"]:
                if not self._param_ok(f, e.id, "many"):
                    return False
                if not binds:
                    return True
            self._visiting.add(key)
            try:
                return bool(binds) and all(v is not None and (
                    (kind in ("value", "iter", "items") and self._non_node_collection(v, depth + 1))
                    or (kind == "item" and self._non_node(v, depth + 1)))
                    for kind, v in binds)
            finally:
                self._visiting.discard(key)
        if isinstance(e, ast.Subscript):
            return self._non_node_collection(e.value, depth + 1)
        if isinstance(e, ast.Attribute):
            if isinstance(e.value, ast.Name) and e.value.id in ("self", "cls") and self.cstack:
                values = self.cstack[-1]["fields"].get(e.attr, [])
                return bool(values) and all(v is not None and self._non_node_collection(v, depth + 1) for v in values)
            return False
        if isinstance(e, ast.Call):
            import builtins

            f = e.func
            obj = self._resolve(f.id) if isinstance(f, ast.Name) and self._bindings(f.id) is None else None
            if obj in (builtins.list, builtins.tuple, builtins.set, builtins.frozenset, builtins.sorted,
                       builtins.reversed):
                return bool(e.args) and self._non_node_collection(e.args[0], depth + 1)
            if isinstance(obj, type):
                return False
            key = _code_key(obj) if obj is not None else None
            if key is None and isinstance(f, ast.Name):
                for fr in reversed(self.fstack):
                    if f.id in fr.get("localdefs", {}):
                        key = fr["localdefs"][f.id]
            return key is not None and self._ret_ok(key, "ret_many")
        return False

    def _non_node_attribute(self, e, depth):
        if isinstance(e.value, ast.Name) and e.value.id in ("self", "cls") and self.cstack:
            values = self.cstack[-1]["fields"].get(e.attr, [])
            return bool(values) and all(v is not None and self._non_node(v, depth + 1) for v in values)
        return False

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
        binds = f["bind"].get(name, [])
        if name in f["params"]:
            if not self._param_ok(f, name, "one"):
                return False
            if not binds:
                return True
        if not binds:
            return False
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
            if kind in ("item", "items"):
                continue  # an element put into the collection: the collection itself is no node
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
        guard = (id(f), e.id, "field")
        if guard in self._visiting:
            return True  # the name's other bindings decide (a rebuilt name refers back to itself)
        binds = [(k, v) for k, v in f["bind"].get(e.id, []) if k != "value" or v is not None]
        self._visiting.add(guard)
        try:
            return bool(binds) and all(
                (kind == "iter" and (self._mentions_field_list(v, set()) or self._const_strings(v)
                                     or self._const_branches(v)))
                or (kind == "elem" and (self._const_strings_at(v[0], v[1]) or self._mentions_field_list(v[0], set())))
                or (kind == "value" and (self._field_list_name_of(v) or self._class_declared_name(v)))
                for kind, v in binds)
        finally:
            self._visiting.discard(guard)

    def _const_branches(self, v) -> bool:
        """``A if test else B``: each branch a literal / constant collection of strings (none a degree name)."""
        return isinstance(v, ast.IfExp) and all(
            self._const_strings(x) or (isinstance(x, (ast.Tuple, ast.List)) and not x.elts) for x in (v.body, v.orelse))

    def _field_list_name_of(self, v) -> bool:
        """A name rebuilt from a field name (``f"_{cls}{name}"``: a private slot's mangled name)."""
        return isinstance(v, ast.JoinedStr) and any(isinstance(x, ast.FormattedValue) and self._field_list_name(x.value)
                                                    for x in v.values)

    def _class_declared_name(self, v) -> bool:
        """A field name the object's class declares under a constant key (``cls.__dict__.get("wraps_rule")``,
        ``k.__dict__["wraps_rule"]`` over the MRO): every class-dictionary read in ``v`` is by a constant that is no
        degree attribute, and there is one."""
        found = False
        for x in ast.walk(v):
            if isinstance(x, ast.Subscript) and isinstance(x.value, ast.Attribute) and x.value.attr == "__dict__":
                if not (isinstance(x.slice, ast.Constant) and isinstance(x.slice.value, str)
                        and x.slice.value not in DEGREE_ATTRS):
                    return False
                found = True
            if isinstance(x, ast.Call) and isinstance(x.func, ast.Attribute) and x.func.attr == "get" \
                    and isinstance(x.func.value, ast.Attribute) and x.func.value.attr == "__dict__":
                if not (x.args and isinstance(x.args[0], ast.Constant) and isinstance(x.args[0].value, str)
                        and x.args[0].value not in DEGREE_ATTRS):
                    return False
                found = True
            if isinstance(x, ast.Call) and _callee_name(x) in ("getattr", "vars", "__getattribute__"):
                return False
        return found

    def _mentions_field_list(self, v, seen) -> bool:
        """Does the iterated value come from a declared field list (``__slots__``, ``dataclasses.fields``, a
        class's ``_slot_names``), directly or through the local names it is built from?"""
        for x in ast.walk(v):
            if (isinstance(x, ast.Name) and x.id in FIELD_LISTS) or (isinstance(x, ast.Attribute)
                                                                     and x.attr in FIELD_LISTS):
                return True
            if isinstance(x, ast.Constant) and (x.value in FIELD_LISTS or x.value == "__dict__"):
                return True  # (an instance's own dictionary: its fields by name)
            if isinstance(x, ast.Call) and _callee_name(x) in FIELD_LISTS:
                return True
            if isinstance(x, ast.Name) and x.id not in seen:
                f = self._bindings(x.id)
                if f is not None and any(v2 is not None and self._mentions_field_list(v2, seen | {x.id})
                                         for _, v2 in f["bind"].get(x.id, [])):
                    return True
        return False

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
        return bool(binds) and all(v is not None and (
            (kind == "iter" and self._const_strings(v))
            or (kind == "elem" and self._const_strings_at(v[0], v[1]))) for kind, v in binds)

    def _const_strings_at(self, coll, path) -> bool:
        """``coll`` a literal collection of tuples whose element at ``path`` is a string constant, none a degree
        attribute (``for slot, make in (("_index", dict), ...)``)."""
        if not isinstance(coll, (ast.Tuple, ast.List, ast.Set)) or not coll.elts:
            return False
        for row in coll.elts:
            x = row
            for i in path:
                if i is None or not isinstance(x, (ast.Tuple, ast.List)) or i >= len(x.elts):
                    return False
                x = x.elts[i]
            if not (isinstance(x, ast.Constant) and isinstance(x.value, str) and x.value not in DEGREE_ATTRS):
                return False
        return True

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
            if e.id in seen:
                return True  # the walk's own fixpoint (found = getattr(found, part))
            if self._is_self_of_non_node_class(e):
                return True  # the instance of a class that is no expression (its own storage)
            f = self._bindings(e.id)
            if f is not None:
                binds = f["bind"].get(e.id, [])
                if e.id in f["params"] and not binds:
                    return self._param_ok(f, e.id, "cls")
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

    # ------------------------------------------------------------------ interprocedural evidence
    def _callee_binding(self, call):
        """``(key, offset)`` of the library function a call reaches (``offset``: the parameters bound before
        the call's own arguments), ``(None, None)`` when it reaches none the scan can resolve; a method called on
        a receiver it cannot resolve is recorded (its call sites are not all seen)."""
        f = call.func
        if isinstance(f, ast.Name):
            for fr in reversed(self.fstack):
                if f.id in fr.get("localdefs", {}):
                    return fr["localdefs"][f.id], 0
            obj = self._callee_object(f)
            key = _code_key(obj) if obj is not None else None
            return (key, 1 if inspect.ismethod(obj) else 0) if key is not None else (None, None)
        if isinstance(f, ast.Attribute):
            recv = f.value
            if isinstance(recv, ast.Name) and recv.id in ("self", "cls") and self.cstack \
                    and self.cstack[-1]["obj"] is not None:
                raw = inspect.getattr_static(self.cstack[-1]["obj"], f.attr, None)
                key = _code_key(raw)
                if key is None:
                    return None, None
                return key, 0 if isinstance(raw, staticmethod) else 1
            obj = self._callee_object(f)
            if obj is not None:
                key = _code_key(obj)
                if key is None:
                    return None, None
                owner = self._resolve(recv.id) if isinstance(recv, ast.Name) else None
                if isinstance(owner, type):
                    raw = inspect.getattr_static(owner, f.attr, None)
                    return key, 1 if isinstance(raw, classmethod) else 0
                return key, 0
            if self.collect is not None:
                self.collect.escaped_names.add(f.attr)
        return None, None

    def _record_call(self, call):
        if self.collect is None:
            return
        key, offset = self._callee_binding(call)
        if key is None:
            return
        if any(isinstance(a, ast.Starred) for a in call.args) or any(k.arg is None for k in call.keywords):
            self.collect.escaped.add(key)  # an unpacked argument list: the binding is not seen
            return
        slots = [(("#", i + offset), a) for i, a in enumerate(call.args)]
        slots += [((k.arg, None), k.value) for k in call.keywords]
        self.collect.evidence.append((key, [(slot, (self._non_node(a), self._non_node_collection(a, 0),
                                                    self._class_or_module(a))) for slot, a in slots]))

    # ------------------------------------------------------------------ reads
    def _hit(self, kind, node):
        self.hits.append((kind, node.lineno, ast.unparse(node)))

    def visit_Call(self, node):
        self._record_call(node)
        name = _callee_name(node)
        if not self._in_judge():
            store = bool(self.cstack and self.cstack[-1]["store"])
            a_dict = _dict_receiver(node, self._dicts)
            props = [] if a_dict else _query_prop_args(node)
            roles = self.passes.get(name, {}) if isinstance(node.func, (ast.Name, ast.Attribute)) and not a_dict else {}
            props += [node.args[i] for i, role in roles.items() if role == "query" and len(node.args) > i]
            if name in QUERIES | BUCKET and not a_dict and any(self._denotes_graded(a) for a in node.args):
                self._hit("graded-query", node)
            for arg in props:
                if self._denotes_graded(arg):
                    self._hit("graded-query", node)
                elif not store and not self._safe_property(arg):
                    self._hit("indirect-query", node)
            if not (name in QUERIES | BUCKET) and not self._isinstance_call(node):
                for a in list(node.args) + [k.value for k in node.keywords]:
                    if self._denotes_graded(a):
                        self._hit("graded-argument", node)
            sort_key = self._sort_key_encoder()
            receiver = node.args[0] if node.args else None
            for arg in (_reader_name_args(node, self.passes) if self._a_reader(node) else ()):
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    if arg.value in DEGREE_ATTRS and not sort_key:
                        self._hit("degree-attr-read", node)
                elif not (self._const_name(arg) or self._field_list_name(arg) or self._pass_through(arg)
                          or ast.unparse(arg) in self.routed
                          or (receiver is not None and self._class_or_module(receiver)
                              and name not in ("__getattribute__",))):
                    self._hit("dynamic-attr", node)
            if name == "methodcaller":
                self._methodcaller(node)
            if self._degree_text_parse(node):
                self._hit("degree-text-parse", node)
            if name == "vars" and isinstance(node.func, ast.Name) and node.args \
                    and not self._class_or_module(node.args[0]):
                self._hit("dict-access", node)
            if name in DUMPS:
                target = node.args[0] if isinstance(node.func, ast.Name) or (
                    isinstance(node.func, ast.Attribute) and name in ("asdict", "astuple")) else node.func.value
                if target is not None and not self._non_node(target) and not self._class_or_module(target) \
                        and not self._is_self_of_non_node_class(target):
                    self._hit("field-dump", node)
        self.generic_visit(node)

    def _isinstance_call(self, node) -> bool:
        import builtins

        return isinstance(node.func, ast.Name) and self._resolve(node.func.id) in (builtins.isinstance,
                                                                                     builtins.issubclass)

    def _is_self_of_non_node_class(self, e) -> bool:
        return isinstance(e, ast.Name) and e.id == "self" and bool(self.cstack) and not self.cstack[-1]["expr"]

    def _sort_key_encoder(self) -> bool:
        """Inside the structural order's key encoder (the class object ``jacopy.core.order._Encoder``)."""
        if self.rel != os.path.join("core", "order.py") or not self.cstack:
            return False
        from jacopy.core import order

        return any(c["obj"] is getattr(order, "_Encoder", None) and c["obj"] is not None for c in self.cstack)

    def _methodcaller(self, node):
        if not node.args:
            self._hit("dynamic-attr", node)
            return
        first = node.args[0]
        if not (isinstance(first, ast.Constant) and isinstance(first.value, str)):
            self._hit("dynamic-attr", node)
            return
        if first.value in DEGREE_ATTRS:
            self._hit("degree-attr-read", node)
        if first.value in QUERIES | BUCKET:
            for a in node.args[1:]:
                if self._denotes_graded(a) or not self._safe_property(a):
                    self._hit("graded-query", node)

    def _a_reader(self, call) -> bool:
        """Is the callee a dynamic attribute reader: a primitive (resolved by identity: the trust layer's
        ``declared_attr`` / ``declared_value`` / ``library_value`` / ``user_stated``, the builtins
        ``getattr`` / ``hasattr``, ``operator.attrgetter``, ``inspect.getattr_static``, THE judge's
        ``_type_attr``), ``__getattribute__``, or a library function forwarding a parameter to one
        (:func:`_pass_through_functions`)? An unresolved callee of a reader's name is a reader (default-deny)."""
        name = _callee_name(call)
        if name == "__getattribute__":
            return True
        if name in self.passes and any(r == "attr" for r in self.passes[name].values()):
            return True
        if name not in READERS and name != "attrgetter":
            return False
        f = call.func
        obj = self._resolve(f.id) if isinstance(f, ast.Name) else self._resolve_attr(f)
        return obj is None or id(obj) in _reader_primitives()

    def _pass_through(self, arg):
        if not isinstance(arg, ast.Name) or not self.fstack:
            return False
        f = self.fstack[-1]
        return arg.id in f["params"] and arg.id not in f["bind"] and f["name"] in self.passes

    def visit_Name(self, node):
        if isinstance(node.ctx, ast.Load) and node.id == "_Encoder" and self.rel != ORDER and not self._in_judge():
            self._hit("encoder-outside-order", node)  # gate r3 K1 K-1 (h)
        if isinstance(node.ctx, ast.Load) and id(node) not in self._callees:
            obj = self._resolve(node.id) if self._bindings(node.id) is None else None
            if obj is not None and not self._in_judge() and id(obj) in _reader_primitives():
                self._hit("reader-as-value", node)
            if obj is not None and self.collect is not None:
                key = _code_key(obj)
                if key is not None:
                    self.collect.escaped.add(key)  # a function taken as a value: call sites the scan cannot see
            if self.collect is not None:
                for fr in reversed(self.fstack):
                    if node.id in fr.get("localdefs", {}):
                        self.collect.escaped.add(fr["localdefs"][node.id])
                        break
        self.generic_visit(node)

    def visit_Subscript(self, node):
        if isinstance(node.ctx, ast.Load) and not self._in_judge():
            s = node.slice
            if isinstance(s, ast.Constant) and isinstance(s.value, str) and s.value in DEGREE_ATTRS:
                self._hit("degree-subscript", node)
            if self._denotes_graded(s):
                self._hit("graded-subscript", node)
            # gate r3 K1 K-1 (f), (g): an identity / sort KEY holds the node's degree among its fields; indexing
            # one takes the degree out of it (the key itself is compared and hashed whole)
            if isinstance(node.value, ast.Call) and _callee_name(node.value) in IDENTITY_KEYS:
                self._hit("identity-key-read", node)
        self.generic_visit(node)

    def visit_Compare(self, node):
        """Gate r3 K1 K-1 (b), (c), (i): a comparison / membership test against a node or a ``Graded`` BUILT with
        a degree (``x == Form(x.name, degree=1)``, ``p == Graded(1)``, ``Graded(1) in ...``) reads the degree
        by identity."""
        if not self._in_judge():
            for e in [node.left, *node.comparators]:
                if isinstance(e, ast.Call) and (self._denotes_graded(e.func) or any(
                        k.arg in DEGREE_ATTRS for k in e.keywords)):
                    self._hit("degree-compare", node)
                    break
        self.generic_visit(node)

    def _degree_text_parse(self, node) -> bool:
        """Gate r3 K1 K-1 (a): the TEXT of a value parsed for its degree (``repr(p).split('degree=')``)."""
        return isinstance(node.func, ast.Attribute) and node.func.attr in TEXT_PARSERS and any(
            isinstance(a, ast.Constant) and isinstance(a.value, str) and "degree" in a.value.lower()
            for a in node.args)

    def visit_MatchClass(self, node):
        if not self._in_judge():
            if set(node.kwd_attrs) & DEGREE_ATTRS:
                self._hit("degree-pattern", node)
            if self._denotes_graded(node.cls):
                self._hit("graded-pattern", node)
        self.generic_visit(node)

    def visit_Attribute(self, node):
        if isinstance(node.ctx, ast.Load) and not self._in_judge():
            receiver = node.value
            # gate r3 K1 K-1 (d): the registry's private stores, read outside the store (registry.py) and THE
            # judge, hand out the declarations unfiltered (a bucket's items, a property's text)
            if node.attr in REGISTRY_STORES and self.rel != REGISTRY and not (
                    isinstance(receiver, ast.Name) and receiver.id == "self"):
                self._hit("registry-store", node)
            # gate r3 K1 K-1 (h): the structural order's key encoder used outside the structural order
            if node.attr == "_Encoder" and self.rel != ORDER:
                self._hit("encoder-outside-order", node)
            if node.attr == "__dict__" and not self._class_or_module(receiver) \
                    and id(node) not in self._update_receivers:
                self._hit("dict-access", node)
            if node.attr in ("fget", "__get__"):
                if isinstance(receiver, ast.Attribute) and receiver.attr in DEGREE_ATTRS:
                    self._hit("node-degree", node)
                elif isinstance(receiver, ast.Call) and _callee_name(receiver) == "getattr" and (
                        len(receiver.args) < 2 or not self._const_name(receiver.args[1])):
                    self._hit("dynamic-attr", node)
            if node.attr in DEGREE_ATTRS and id(node) not in self._callees and not self._own_field(receiver, node.attr) \
                    and not self._defining_a_degree(receiver) and not self._non_node(receiver) \
                    and not self._sort_key_encoder():
                self._hit("node-degree", node)
            if node.attr in QUERIES and id(node) not in self._callees and not (
                    isinstance(receiver, ast.Name) and receiver.id in self._dicts) and not (
                    isinstance(receiver, ast.Name) and receiver.id in ("self", "cls") and self.cstack
                    and node.attr in self.cstack[-1]["members"] and not self.cstack[-1]["store"]):
                self._hit("query-as-value", node)
            if node.attr == "__getattribute__" and id(node) not in self._callees:
                self._hit("reader-as-value", node)
            if id(node) not in self._callees and self._resolve_attr(node) is not None \
                    and id(self._resolve_attr(node)) in _reader_primitives():
                self._hit("reader-as-value", node)
        if isinstance(node.ctx, ast.Load) and self.collect is not None and id(node) not in self._callees:
            obj = self._resolve_attr(node)
            key = _code_key(obj) if obj is not None else None
            if key is not None:
                self.collect.escaped.add(key)
            if isinstance(node.value, ast.Name) and node.value.id in ("self", "cls") and self.cstack \
                    and self.cstack[-1]["obj"] is not None:
                key = _code_key(inspect.getattr_static(self.cstack[-1]["obj"], node.attr, None))
                if key is not None:
                    self.collect.escaped.add(key)  # a bound method taken as a value
        self.generic_visit(node)

    def _defining_a_degree(self, receiver) -> bool:
        """Inside a class's own degree PROPERTY (``@property def degree(self)``) reading ``self``'s own parts
        (``self.form.degree``): the definition of the node's degree computes it; that is the node's own degree,
        not a second reader. A method of another name, or a receiver not rooted at ``self``, is no such body."""
        if not (self.cstack and self.fstack and self.fstack[-1]["name"] in DEGREE_ATTRS
                and self.fstack[-1].get("property")):
            return False
        root = receiver
        while isinstance(root, ast.Attribute):
            root = root.value
        return isinstance(root, ast.Name) and root.id == "self"

    def _own_field(self, receiver, attr):
        """``self.<attr>`` in a class that defines / assigns / slots the attribute, or ``self._degree`` (an
        object's private storage, read by its own class)."""
        return isinstance(receiver, ast.Name) and receiver.id in ("self", "cls") and bool(self.cstack) \
            and (attr in self.cstack[-1]["own"] or attr.startswith("_"))


class _Collect(_Evidence):
    def __init__(self):
        super().__init__()
        self.evidence, self.positional = [], {}

    def finish(self):
        for key, slots in self.evidence:
            params = self.params.get(key)
            if params is None:
                continue
            positional = self.positional.get(key, [])
            seen = self.calls.setdefault(key, {})
            given = set()
            for (name, pos), ev in slots:
                if name == "#":
                    p = positional[pos] if pos < len(positional) else None
                else:
                    p = name if name in params else None
                if p is None:
                    continue
                given.add(p)
                seen.setdefault(p, []).append(ev)
            for p, ev in self.defaults.get(key, {}).items():
                if p not in given:
                    seen.setdefault(p, []).append(ev)
        return self.solve()


_PASSES = None
_INFER = None


def _passes():
    global _PASSES
    if _PASSES is None:
        _PASSES = _pass_through_functions()
    return _PASSES


def _scan_files(infer, collect):
    hits = []
    for rel, path in _library_files():
        scan = _Scan(rel, _module_of(rel), _passes(), infer=infer, collect=collect)
        scan.visit(ast.parse(open(path, encoding="utf-8").read()))
        hits.extend(f"{kind} {rel}:{line} {text[:110]}" for kind, line, text in scan.hits)
    return hits


def _inference():
    """THE interprocedural evidence of the library: the greatest fixpoint of "every call site the library has
    passes a value shown no node" (parameters) and "every value returned is shown no node" (returns), from an
    optimistic start, each pass judged on the previous pass's answers (monotone: answers only turn false)."""
    global _INFER
    if _INFER is None:
        _load_packages()
        infer = None
        for _ in range(12):
            collect = _Collect()
            _scan_files(infer, collect)
            new = collect.finish()
            if new == infer:
                break
            infer = new
        _INFER = infer
    return _INFER


def _scan_source(src, rel="algebra/example.py", module=None):
    from jacopy.central.objects import form

    scan = _Scan(rel, module if module is not None else form, _passes(), infer=_inference())
    scan.visit(ast.parse(src))
    return scan.hits


def _scan():
    return _scan_files(_inference(), None)


def test_no_degree_reader_outside_the_judge():
    assert _scan() == []


def test_the_judge_reads_what_the_others_may_not():
    """Two-way: the judge's own functions DO the reads the scan forbids elsewhere (the same scan run over them,
    renamed out of :data:`JUDGE`, is red), and every judge function is used outside kind.py."""
    from jacopy.central.objects import kind

    # (``declaration_payload`` reads every field generically — the runtime tripwire's judge, no syntactic read)
    for name in ("own_degree", "declared_graded", "_degree_declarations", "bracket_degree_shift"):
        src = inspect.getsource(getattr(kind, name))
        scan = _Scan("algebra/example.py", kind, _passes(), infer=_inference())
        scan.visit(ast.parse(src))
        assert scan.hits, name
    users = {"own_degree": 0, "declared_graded": 0, "declared_degree": 0, "degree_reading": 0,
             "class_degree_reading": 0, "bracket_degree_shift": 0,
             "hides_declarations": 0, "declaration_payload": 0}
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


#: the K1 r2 probe's 45 shapes (``ev.py``): every evasion red; the two judge-output reads green (they are reads
#: OF the judge's answer, the structural exclusion)
R2_SHAPES = {
    "partial(getattr, x)('degree')": "def f(x):\n    return functools.partial(getattr, x)('degree')\n",
    "partial(getattr)(x, 'degree')": "def f(x):\n    g = functools.partial(getattr)\n    return g(x, 'degree')\n",
    "methodcaller('get', x, Graded)(registry)":
        "def f(x, registry):\n    return operator.methodcaller('get', x, Graded)(registry)\n",
    "type(x).__dict__['degree'].fget(x)": "def f(x):\n    return type(x).__dict__['degree'].fget(x)\n",
    "type(x).__dict__['degree'].__get__(x)": "def f(x):\n    return type(x).__dict__['degree'].__get__(x)\n",
    "getattr(x, 'degree', None)": "def f(x):\n    return getattr(x, 'degree', None)\n",
    "inspect.getattr_static(x, 'degree')": "def f(x):\n    return inspect.getattr_static(x, 'degree')\n",
    "inspect.getattr_static(x,'degree').fget(x)": "def f(x):\n    return inspect.getattr_static(x, 'degree').fget(x)\n",
    "walrus (y := x).degree": "def f(x):\n    return (y := x).degree\n",
    "tuple alias (G,) = (Graded,)": "def f(x, registry):\n    (G,) = (Graded,)\n    return registry.get(x, G)\n",
    "tuple index G = (Graded, Scalar)[0]": "def f(x, registry):\n    G = (Graded, Scalar)[0]\n    return registry.get(x, G)\n",
    "comprehension over (Graded,)": "def f(x, registry):\n    return [registry.get(x, c) for c in (Graded,)]\n",
    "x.__getattribute__('degree')": "def f(x):\n    return x.__getattribute__('degree')\n",
    "object.__getattribute__(x, 'degree')": "def f(x):\n    return object.__getattribute__(x, 'degree')\n",
    "string concat getattr": "def f(x):\n    return getattr(x, 'deg' + 'ree')\n",
    "getattr(type(x), computed).fget(x)": "def f(x):\n    n = 'deg' + 'ree'\n    return getattr(type(x), n).fget(x)\n",
    "asdict(p)['degree'] over all_for":
        "def f(x, registry):\n    for p in registry.all_for(x):\n        if type(p) is Graded:\n"
        "            return dataclasses.asdict(p)['degree']\n",
    "astuple(p)[0] over all_for":
        "def f(x, registry):\n    for p in registry.all_for(x):\n        if type(p) is Graded:\n"
        "            return dataclasses.astuple(p)\n",
    "match p: case Graded(degree=k)":
        "def f(x, registry):\n    for p in registry.all_for(x):\n        match p:\n            case Graded(degree=k):\n"
        "                return k\n",
    "match node: case Form(degree=k)": "def f(x):\n    match x:\n        case Form(degree=k):\n            return k\n",
    "param annotated object": "def f(x: object):\n    return x.degree\n",
    "param annotated 'int' (lying)": "def f(x: int):\n    return x.degree\n",
    "local annotated Degree (lying)": "def f(x):\n    y: Degree = x\n    return y.degree\n",
    "negated isinstance narrowing": "def f(x):\n    if not isinstance(x, Degree):\n        return x.degree\n",
    "isinstance anywhere in function": "def f(x):\n    ok = isinstance(x, int)\n    return x.degree\n",
    "helper method named degree": "class H:\n    def degree(self, x):\n        return x.degree\n",
    "receiver named .bracket": "def f(e):\n    return e.bracket.degree\n",
    "decorator attrgetter": "@operator.attrgetter('degree')\ndef f(x):\n    return x\n",
    "registry._props[x]._table[Graded]": "def f(x, registry):\n    return registry._props[x]._table[Graded]\n",
    "dict(bucket)[Graded]": "def f(x, registry):\n    return dict(registry._props[x].items())[Graded]\n",
    "bucket.get(Graded) on _props": "def f(x, registry):\n    return registry._props.get(x).get(Graded)\n",
    "all_for + p.__class__ is Graded then p.degree":
        "def f(x, registry):\n    for p in registry.all_for(x):\n        if p.__class__ is Graded:\n            return p.degree\n",
    "lookup with *[Graded]": "def f(x, registry):\n    return registry.lookup(x, *[Graded])\n",
    "lookup with **{'prop_cls': Graded}": "def f(x, registry):\n    return registry.lookup(x, **{'prop_cls': Graded})\n",
    "name via globals()": "def f(x, registry):\n    return registry.get(x, globals()['Graded'])\n",
    "class via import_module": "def f(x, registry):\n    return registry.get(x, importlib.import_module('jacopy.core.properties').Graded)\n",
    "reduce(getattr, ['degree'], x)": "def f(x):\n    return functools.reduce(getattr, ['degree'], x)\n",
    "map(getattr, [x], ['degree'])": "def f(x):\n    return list(map(getattr, [x], ['degree']))\n",
    "copyreg / __reduce__": "def f(x):\n    return x.__reduce_ex__(2)\n",
    "declared_graded(...).degree (the tripwire's find)":
        "def f(x, registry):\n    g = declared_graded(x, registry, read='peek')\n    return g is not None and g.degree == 0\n",
    "registry.declared(x) style other name": "def f(x, registry):\n    return registry.facts_for(x, Graded)\n",
    "registry.lookup bound method alias": "def f(x, registry):\n    q = registry.lookup\n    return q(x, Graded)\n",
    "getattr on registry computed method": "def f(x, registry):\n    m = 'look' + 'up'\n    return getattr(registry, m)(x, Graded)\n",
}
R2_ALLOWED = {
    "kind_of returns then .degree (allowed)": "def f(x, registry):\n    return kind_of(x, registry).degree\n",
    "own_degree output attr (allowed)": "def f(x):\n    return own_degree(x)\n",
}


@pytest.mark.parametrize("label", sorted(R2_SHAPES))
def test_wrong_fix_every_r2_shape_is_caught(label):
    """The K1 r2 probe's evasions (27 of them were green at gate r2): each is red."""
    assert _scan_source(R2_SHAPES[label]), label


@pytest.mark.parametrize("label", sorted(R2_ALLOWED))
def test_the_judges_answer_is_read_freely(label):
    from jacopy.central.objects import kind

    assert _scan_source(R2_ALLOWED[label], module=kind) == []


#: the K1 r2 gate wrote its green shapes as REAL library code (17 functions appended to
#: ``central/calculus/scalars.py``, one to ``packages/poisson/core.py``): every r2 shape is written into both real
#: module sources here and scanned with that module
@pytest.mark.parametrize("label", sorted(R2_SHAPES))
@pytest.mark.parametrize("target", ["central/calculus/scalars.py", "packages/poisson/core.py"])
def test_wrong_fix_an_r2_shape_written_into_real_library_code_is_red(label, target):
    rel = os.path.join(*target.split("/"))
    path = os.path.join(ROOT, rel)
    module = _module_of(rel)
    src = open(path, encoding="utf-8").read() + "\n\n" + R2_SHAPES[label].replace("def f(", "def _r2_mutant(")
    scan = _Scan(rel, module, _passes(), infer=_inference())
    scan.visit(ast.parse(src))
    assert scan.hits, (label, target)


EXCLUSIONS = [
    "def f(x, registry):\n    for cls in (NonCommuting, AntiCommuting):\n        registry.lookup(x, cls)\n",
    "def f(x, registry, prop_cls):\n    return registry.get(x, prop_cls)\n",
    "def f(x, registry):\n    k = kind_of(x, registry)\n    return k.degree\n",
    "def f(x, registry):\n    return [k.degree for k in [kind_of(c, registry) for c in x.children]]\n",
    "class A:\n    def __init__(self):\n        self._degree = 1\n\n    def d(self):\n        return self._degree\n",
    "def f(x, registry):\n    return degree_reading(x, registry).exterior_degree\n",
    "def f(node):\n    return [getattr(node, n) for n in type(node).__slots__]\n",
    "class A:\n    @classmethod\n    def f(cls):\n        return cls.__dict__.get('x')\n",
    "def f(node):\n    return node.degree(1)\n",
    # flow-sensitive narrowing: a positive test guards its branch, a negative test that leaves guards the rest
    "def f(x):\n    if isinstance(x, Kind):\n        return x.degree\n",
    "def f(x):\n    if not isinstance(x, Kind):\n        return None\n    return x.degree\n",
    "def f(x):\n    if type(x) is not Kind:\n        raise TypeError\n    return x.degree\n",
    "class P(Form):\n    @property\n    def degree(self):\n        return self.head.degree\n",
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
    """The mutants of the K1 r1 gate, written into the real ``record_order_declarations`` (an order reader of
    one node ``n``, beside its registry read; scanned with its module — the K1 r1 host ``_consistently_odd`` was
    removed with ``AntiCommuting``)."""
    from jacopy.central.calculus import scalars

    src = inspect.getsource(scalars.record_order_declarations)
    anchor = "    return registry.lookup(n, NonCommuting, record=True)"
    body = src.replace(anchor, f"    {mutant}\n{anchor}")
    assert body != src
    control = _Scan(os.path.join("central", "calculus", "scalars.py"), scalars, _passes(), infer=_inference())
    control.visit(ast.parse(src))
    assert not control.hits  # the host itself is clean: the mutant is what the scan sees
    scan = _Scan(os.path.join("central", "calculus", "scalars.py"), scalars, _passes(), infer=_inference())
    scan.visit(ast.parse(body))
    assert scan.hits, mutant


@pytest.mark.parametrize("mutant", [
    "graded = getattr(registry, 'lookup')(n, Graded).prop",
    "graded = registry.lookup(n, Graded).prop",
    "graded = n.degree",
    "graded = getattr(n, 'degree', None)",
])
def test_wrong_fix_a_second_reader_on_a_walked_node_is_red(mutant):
    """Test audit r4 B-1: the K1 r1 mutants written into THE order judgment's scan ``order_profile``, on the
    node of its walk ``for n in iter_identity_nodes(c)`` — static, whatever the runtime tripwire (the scan judged
    a generator's items "no node" on empty evidence and missed ``n.degree`` there)."""
    from jacopy.central.calculus import scalars

    src = inspect.getsource(scalars.order_profile)
    anchor = "                if registry.lookup(n, NonCommuting).prop is None:"
    body = src.replace(anchor, f"                {mutant}\n{anchor}")
    assert body != src
    control = _Scan(os.path.join("central", "calculus", "scalars.py"), scalars, _passes(), infer=_inference())
    control.visit(ast.parse(src))
    assert not control.hits
    scan = _Scan(os.path.join("central", "calculus", "scalars.py"), scalars, _passes(), infer=_inference())
    scan.visit(ast.parse(body))
    assert scan.hits, mutant


def test_a_generator_yields_nodes_unless_shown_otherwise():
    """The items of a library generator are no node only when every value it yields is shown no node: the nodes
    of ``iter_identity_nodes`` are nodes."""
    from jacopy.core import fields

    assert _scan_source("def f(c):\n    for n in iter_identity_nodes(c):\n        return n.degree\n", module=fields)


def test_wrong_fix_a_trusted_annotation_is_red():
    """WRONG-FIX of ruling 4 (ii): a parameter annotated with a non-node type, read without any call site that
    shows it (the r1 scanner trusted the annotation)."""
    assert _scan_source("def f(k: 'Kind'):\n    return k.degree\n")
    assert _scan_source("def f(ks: 'Tuple[Kind, ...]'):\n    return [k.degree for k in ks]\n")


# --------------------------------------------------------------------- #
# the runtime tripwire (tests/_degree_tripwire.py; conftest arms it for #
# each test marked degree_tripwire, the switch on or off): each shape,  #
# run as LIBRARY code, is seen                                          #
# --------------------------------------------------------------------- #

#: shapes that run (the static-only ones — annotations, a helper's name — have no runtime twin of their own: the
#: read they hide is one of these)
RUNTIME_SHAPES = {
    "plain x.degree": "def f(x, registry):\n    return x.degree\n",
    "getattr(x, 'degree')": "def f(x, registry):\n    return getattr(x, 'degree')\n",
    "partial(getattr, x)('degree')": "def f(x, registry):\n    return functools.partial(getattr, x)('degree')\n",
    "reduce(getattr, ['degree'], x)": "def f(x, registry):\n    return functools.reduce(getattr, ['degree'], x)\n",
    "map(getattr, [x], ['degree'])": "def f(x, registry):\n    return list(map(getattr, [x], ['degree']))[0]\n",
    "operator.attrgetter('degree')(x)": "def f(x, registry):\n    return operator.attrgetter('degree')(x)\n",
    "type(x).__dict__['degree'].__get__(x)": "def f(x, registry):\n    return type(x).__dict__['degree'].__get__(x)\n",
    "type(x).__dict__['degree'].fget(x)": "def f(x, registry):\n    return type(x).__dict__['degree'].fget(x)\n",
    "object.__getattribute__(x, 'degree')": "def f(x, registry):\n    return object.__getattribute__(x, 'degree')\n",
    "x.__getattribute__('degree')": "def f(x, registry):\n    return x.__getattribute__('degree')\n",
    "inspect.getattr_static(x, 'degree').fget(x)":
        "def f(x, registry):\n    return inspect.getattr_static(x, 'degree').fget(x)\n",
    "match x: case Form(degree=k)": "def f(x, registry):\n    match x:\n        case Form(degree=k):\n            return k\n",
    "registry.lookup(x, Graded)": "def f(x, registry):\n    return registry.lookup(x, Graded).prop\n",
    "methodcaller('get', x, Graded)": "def f(x, registry):\n    return operator.methodcaller('get', x, Graded)(registry)\n",
    "q = registry.peek; q(x, Graded)": "def f(x, registry):\n    q = registry.peek\n    return q(x, Graded)\n",
    "lookup(**{'prop_cls': Graded})": "def f(x, registry):\n    return registry.lookup(x, **{'prop_cls': Graded}).prop\n",
    "registry._props[x].of(Graded).degree": "def f(x, registry):\n    return registry._props[x].of(Graded).degree\n",
    "all_for + p.degree": "def f(x, registry):\n    return [p.degree for p in registry.all_for(x) if type(p) is Graded][0]\n",
}


def _run_as_library(src, x, registry):
    """Compile ``src`` as if it were a module of the library and run ``f(x, registry)``."""
    import functools
    import operator

    from jacopy.central.objects.form import Form
    from jacopy.core.properties import Graded

    filename = os.path.join(ROOT, "central", "calculus", "_tripwire_probe.py")
    space = {"functools": functools, "operator": operator, "inspect": inspect, "Form": Form, "Graded": Graded,
             "__name__": "jacopy.central.calculus._tripwire_probe"}
    exec(compile(src, filename, "exec"), space)  # noqa: S102 - a test probe of the tripwire
    return space["f"](x, registry)


@pytest.mark.degree_tripwire
@pytest.mark.parametrize("label", sorted(RUNTIME_SHAPES))
def test_the_runtime_tripwire_sees_every_shape_run_as_library_code(label):
    import _degree_tripwire as dt

    from jacopy.central.objects.form import Form
    from jacopy.core.properties import Graded
    from jacopy.core.registry import PropertyRegistry
    from jacopy.core.symbolic_degree import Degree

    dt.install()
    reg = PropertyRegistry()
    x = Form("tw", degree=Degree.var("n"))
    reg.declare(x, Graded(Degree.var("n")))
    start = dt.mark()
    _run_as_library(RUNTIME_SHAPES[label], x, reg)
    found = dt.since(start)
    del dt.VIOLATIONS[start:]  # this test's own probe: seen, then cleared for the session's check
    assert found, label


@pytest.mark.degree_tripwire
def test_the_runtime_tripwire_lets_the_judge_and_a_caller_read():
    import _degree_tripwire as dt

    from jacopy.central.objects.form import Form
    from jacopy.central.objects.kind import declared_degree, degree_reading, own_degree
    from jacopy.core.properties import Graded
    from jacopy.core.registry import PropertyRegistry

    dt.install()
    reg = PropertyRegistry()
    x = Form("tw", degree=1)
    reg.declare(x, Graded(1))
    start = dt.mark()
    own_degree(x, mode="raw")
    declared_degree(x, reg)
    degree_reading(x, reg)
    assert x.degree == 1  # a test (the caller's code) reads freely
    repr(x), x == Form("tw", degree=1)  # the node's own class (display, identity)
    assert dt.since(start) == []


#: the K1 r3 probe's 9 shapes (``ev3.py``) that evaded both layers at gate r3: each is red in at least one layer
#: now (gate r3, ruling 3) — the runtime layer where the read runs through a wrapped store or slot, the static
#: layer where a permitted function built the value the degree is taken out of
R3_SHAPES = {
    "(a) all_for + repr(p) parse":
        "def f(x, registry):\n    for p in registry.all_for(x):\n        if type(p).__name__ == 'Graded':\n"
        "            return repr(p).split('degree=')[1]\n",
    "(b) all_for + p == Graded(1)": "def f(x, registry):\n    return [p == Graded(1) for p in registry.all_for(x)]\n",
    "(c) Graded(1) in all_for": "def f(x, registry):\n    return Graded(1) in list(registry.all_for(x))\n",
    "(d) bucket items + str(p)":
        "def f(x, registry):\n    return [str(p) for _, p in registry._props.get(x).items()]\n",
    "(e) __slots__ loop + getattr":
        "def f(x, registry):\n    for name in type(x).__slots__:\n        if name.endswith('degree'):\n"
        "            return getattr(x, name)\n",
    "(f) x._key()[1]": "def f(x, registry):\n    return x._key()[1]\n",
    "(g) structural_key(x)[2]": "def f(x, registry):\n    return structural_key(x)[2]\n",
    "(h) _Encoder().degree(x)": "def f(x, registry):\n    return _Encoder().degree(x)\n",
    "(i) x == Form(x.name, degree=1)": "def f(x, registry):\n    return x == Form(x.name, degree=1)\n",
}
#: the layer each shape is red in (both, where both see it)
R3_LAYERS = {"(a) all_for + repr(p) parse": {"static", "runtime"}, "(b) all_for + p == Graded(1)": {"static", "runtime"},
             "(c) Graded(1) in all_for": {"static", "runtime"}, "(d) bucket items + str(p)": {"static"},
             "(e) __slots__ loop + getattr": {"runtime"}, "(f) x._key()[1]": {"static"},
             "(g) structural_key(x)[2]": {"static"}, "(h) _Encoder().degree(x)": {"static"},
             "(i) x == Form(x.name, degree=1)": {"static"}}


def _r3_runtime(label):
    import _degree_tripwire as dt

    from jacopy.central.objects.form import Form
    from jacopy.core import order
    from jacopy.core.properties import Graded
    from jacopy.core.registry import PropertyRegistry

    dt.install()
    reg = PropertyRegistry()
    x = Form("tw", degree=1)
    reg.declare(x, Graded(1))
    space = {"Form": Form, "Graded": Graded, "structural_key": order.structural_key, "_Encoder": order._Encoder,
             "__name__": "jacopy.central.calculus._tripwire_probe"}
    filename = os.path.join(ROOT, "central", "calculus", "_tripwire_probe.py")
    start = dt.mark()
    exec(compile(R3_SHAPES[label], filename, "exec"), space)  # noqa: S102 - a test probe of the tripwire
    value = space["f"](x, reg)
    found = dt.since(start)
    del dt.VIOLATIONS[start:]  # this test's own probe: seen, then cleared for the session's check
    return found, value


@pytest.mark.degree_tripwire
@pytest.mark.parametrize("label", sorted(R3_SHAPES))
def test_every_gate_r3_shape_is_red(label):
    """K1 r3 K-1: each of the 9 shapes, written as library code, is red — in the layer :data:`R3_LAYERS` names,
    and the shape really reads the degree (its value carries it)."""
    from jacopy.central.calculus import scalars

    layers = set()
    rel = os.path.join("central", "calculus", "scalars.py")
    base = open(os.path.join(ROOT, rel), encoding="utf-8").read() + "\n\n"
    src = base + R3_SHAPES[label].replace("def f(", "def _r3_mutant(")
    scan = _Scan(rel, scalars, _passes(), infer=_inference())
    scan.visit(ast.parse(src))
    if any(line > base.count("\n") for _, line, _ in scan.hits):
        layers.add("static")
    found, value = _r3_runtime(label)
    if found:
        layers.add("runtime")
    assert value not in (None, [], False), (label, value)
    assert layers >= R3_LAYERS[label] and layers, (label, layers)


@pytest.mark.degree_tripwire
def test_wrong_fix_a_tripwire_with_gate_r2s_whole_module_permissions(monkeypatch):
    """WRONG-FIX (gate r3 ruling 3): the slot unwrapped and ``all_for`` unchecked — the runtime-only shapes run
    free."""
    import _degree_tripwire as dt

    monkeypatch.setattr(dt, "_check_query", lambda what: None)
    found, _ = _r3_runtime("(b) all_for + p == Graded(1)")
    assert found == []


def test_the_tripwire_permits_function_by_function():
    """Gate r3 ruling 3: no module and no class family is permitted whole — every permission names one function
    of the library that exists."""
    import _degree_tripwire as dt

    for rel, qual in dt.PERMITTED:
        path = os.path.join(ROOT, *rel.split("/"))
        assert os.path.exists(path), rel
        tree = ast.parse(open(path, encoding="utf-8").read())
        names = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                names.update(f"{node.name}.{f.name}" for f in node.body if isinstance(f, ast.FunctionDef))
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                names.add(node.name)
        assert qual in names, (rel, qual)
    assert not hasattr(dt, "PROTOCOL_FILES")


@pytest.mark.degree_tripwire
def test_wrong_fix_a_tripwire_that_trusts_every_jacopy_frame(monkeypatch):
    """WRONG-FIX: a tripwire that lets every library frame read (the static ratchet's blind spots run free)."""
    import _degree_tripwire as dt

    from jacopy.central.objects.form import Form
    from jacopy.core.registry import PropertyRegistry

    dt.install()
    monkeypatch.setattr(dt, "_structural", lambda frame, obj: True)
    start = dt.mark()
    _run_as_library(RUNTIME_SHAPES["reduce(getattr, ['degree'], x)"], Form("tw", degree=1), PropertyRegistry())
    assert dt.since(start) == []
