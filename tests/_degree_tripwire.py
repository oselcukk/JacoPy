"""The suite-wide runtime tripwire of the one degree reader (K-SAG F26-T T0 gate r2, ruling 4 (i)).

DEFAULT-DENY at runtime, whatever the spelling of the read: for the whole test session (``conftest``), every
read of a library node's degree attribute (``degree``, ``wedge_degree``, ``multivector_degree``: every
property of that name on a library expression class), every read of a ``Graded`` declaration's ``degree``,
and every registry query of ``Graded`` (``get`` / ``peek`` / ``lookup`` / ``lookup_all`` / ``has`` / ``hides``
/ ``_raw`` / ``_cascade`` / ``all_for`` and a store bucket's ``of`` / ``holds`` / ``drop``) is checked against
its call stack. It is allowed only when the first library frame doing it is THE degree judge
(:data:`JUDGE_FUNCTIONS` in ``central/objects/kind.py``), after looking through:

* the trust layer's recorded-read helpers (``declared_attr`` & co., the judge reads a caller's attribute
  through them), a library degree property's own body (a computed degree reading its parts), the standard
  library (``functools.reduce(getattr, ...)`` is the library frame that called it) and this module;

or when that frame is STRUCTURAL by rule (never by a list of call sites):

* a method of the read object's own class family (its identity, display, comparison: the frame's function is
  defined in a class of ``type(obj).__mro__``);
* the generic field protocol, which reads every field of a node by its field list (``core/fields.py``,
  ``core/expr.py``, ``core/trust.py``'s identity readers, the structural order's key encoder in
  ``core/order.py``; ``dataclasses`` / ``copy`` / ``pickle``);
* the store itself for a query (the registry calling its own query methods: a ``Scalar`` read's shadowing
  rule reads ``Graded`` raw inside the store);
* the oracle (independence: its module boundary).

A read by code outside the library (a test, a caller's class) is the caller's own. A violation is recorded;
``conftest`` fails the test that made it.
"""
from __future__ import annotations

import os
import sys
import sysconfig

import jacopy

ROOT = os.path.dirname(os.path.abspath(jacopy.__file__)) + os.sep
DEGREE_ATTRIBUTES = ("degree", "wedge_degree", "multivector_degree")
#: THE degree judge: the functions of ``central/objects/kind.py`` that read a degree (the AST ratchet's JUDGE)
JUDGE_FUNCTIONS = ("own_degree", "declared_graded", "graded_degree", "_type_attr", "class_degree_reading",
                   "_degree_declarations", "bracket_degree_shift", "hides_declarations", "declaration_payload")
#: the generic field protocol: modules that read every field of a node by its field list
PROTOCOL_FILES = tuple(os.path.join(ROOT, *p) for p in (("core", "fields.py"), ("core", "expr.py"),
                                                          ("core", "trust.py"), ("core", "order.py")))
PROTOCOL_STDLIB = ("dataclasses.py", "copy.py", "copyreg.py", "pickle.py")
_STDLIB = os.path.realpath(sysconfig.get_paths()["stdlib"]) + os.sep
_THIS = os.path.abspath(__file__)

VIOLATIONS: list = []
_STATE = {"installed": False, "modules": 0, "wrapped": set(), "look_through": set(), "judge": set(),
          "own": {}, "stdlib": {}, "graded": None, "registry_file": None}


def _with_nested(code) -> set:
    """``code`` and every code object nested in it (its comprehensions, generator expressions, lambdas)."""
    out, stack = set(), [code]
    while stack:
        c = stack.pop()
        out.add(c)
        stack.extend(k for k in c.co_consts if hasattr(k, "co_code"))
    return out


def _is_stdlib(filename: str) -> bool:
    hit = _STATE["stdlib"].get(filename)
    if hit is None:
        real = os.path.realpath(filename) if not filename.startswith("<") else filename
        hit = filename.startswith("<frozen") or (real.startswith(_STDLIB) and "site-packages" not in real)
        _STATE["stdlib"][filename] = hit
    return hit


def _own_codes(cls) -> set:
    """The code objects of every function the class family of ``cls`` defines (methods, properties' accessors,
    static / class methods): a frame running one of them is the object's own class reading its own field."""
    hit = _STATE["own"].get(cls)
    if hit is None:
        hit = set()
        for k in cls.__mro__:
            if not k.__module__.startswith("jacopy."):
                continue
            for v in vars(k).values():
                for f in (getattr(v, "__func__", v), getattr(v, "fget", None), getattr(v, "fset", None),
                          getattr(getattr(v, "fget", None), "__wrapped__", None)):
                    code = getattr(f, "__code__", None)
                    if code is not None:
                        hit |= _with_nested(code)
        _STATE["own"][cls] = hit
    return hit


def _first_frame():
    """The first frame above the read that is not looked through (``None``: none)."""
    f = sys._getframe(1)
    look = _STATE["look_through"]
    while f is not None:
        code = f.f_code
        fn = code.co_filename
        if code in look or fn == _THIS or (_is_stdlib(fn) and not fn.endswith(PROTOCOL_STDLIB)):
            f = f.f_back
            continue
        return f
    return None


def _structural(frame, obj) -> bool:
    code = frame.f_code
    fn = code.co_filename
    if code in _STATE["judge"] or not fn.startswith(ROOT) or fn.endswith(PROTOCOL_STDLIB):
        return True
    if fn.startswith(os.path.join(ROOT, "oracle") + os.sep) or fn in PROTOCOL_FILES:
        return True
    return obj is not None and code in _own_codes(type(obj))


def _record(kind: str, frame, what: str) -> None:
    code = frame.f_code
    VIOLATIONS.append((kind, os.path.relpath(code.co_filename, ROOT), code.co_name, frame.f_lineno, what))


def _check_read(obj, attr: str) -> None:
    frame = _first_frame()
    if frame is None or _structural(frame, obj):
        return
    _record("degree-read", frame, f"{type(obj).__name__}.{attr}")


def _check_query(what: str) -> None:
    f = sys._getframe(1)
    while f is not None and f.f_code.co_filename == _THIS:
        f = f.f_back
    if f is None or f.f_code.co_filename == _STATE["registry_file"]:
        return  # the store calling its own query methods
    frame = _first_frame()
    if frame is None or _structural(frame, None):
        return
    if frame.f_code.co_filename == _STATE["registry_file"]:
        return
    _record("graded-query", frame, what)


class _TrippedProperty(property):
    """A library degree property whose every read is checked (a ``property``: type checks still see one)."""


def _trip_property(prop: property, attr: str) -> property:
    fget = prop.fget
    _STATE["look_through"].add(fget.__code__)

    def tripped(self):
        _check_read(self, attr)
        return fget(self)

    tripped.__wrapped__ = fget
    return _TrippedProperty(tripped, prop.fset, prop.fdel, prop.__doc__)


def _wrap_classes() -> None:
    from jacopy.core.expr import Expr

    seen, stack = set(), [Expr]
    while stack:
        for sub in stack.pop().__subclasses__():
            if sub in seen:
                continue
            seen.add(sub)
            stack.append(sub)
            if sub in _STATE["wrapped"] or not sub.__module__.startswith("jacopy."):
                continue
            _STATE["wrapped"].add(sub)
            for attr in DEGREE_ATTRIBUTES:
                v = sub.__dict__.get(attr)
                if type(v) is property and v.fget is not None:
                    setattr(sub, attr, _trip_property(v, attr))
                    _STATE["own"].clear()


def _graded_degree_field():
    from jacopy.core.properties import Graded

    def get(self):
        _check_read(self, "degree")
        return self.__dict__["degree"]

    def put(self, value):
        self.__dict__["degree"] = value

    _STATE["look_through"].update((get.__code__, put.__code__))
    Graded.degree = _TrippedProperty(get, put)
    _STATE["graded"] = Graded


def _wrap_registry() -> None:
    from jacopy.core import registry as R

    Graded = _STATE["graded"]
    _STATE["registry_file"] = R.__file__

    def names_graded(args, kwargs, index):
        vals = list(args[index:index + 1]) + [kwargs[k] for k in ("prop_cls", "prop_classes", "cls") if k in kwargs]
        for v in vals:
            if v is Graded:
                return True
            if isinstance(v, (tuple, list, set, frozenset)) and any(x is Graded for x in v):
                return True
        return False

    def wrap(cls, name, index):
        orig = getattr(cls, name)

        def tripped(self, *args, **kwargs):
            if names_graded(args, kwargs, index):
                _check_query(f"{cls.__name__}.{name}(Graded)")
            return orig(self, *args, **kwargs)

        tripped.__wrapped__ = orig
        setattr(cls, name, tripped)

    for name in ("get", "peek", "lookup", "lookup_all", "has", "hides", "_raw", "_cascade"):
        wrap(R.PropertyRegistry, name, 1)
    for name in ("of", "holds", "drop"):
        wrap(R._ClassTable, name, 0)


def install() -> None:
    """Wrap every library degree property, ``Graded.degree`` and the registry's ``Graded`` queries (once);
    wrap the library classes defined since the last call (a package imported by a later test)."""
    if not _STATE["installed"]:
        from jacopy.central.objects import kind

        _STATE["judge"] = set().union(*(_with_nested(getattr(kind, n).__code__) for n in JUDGE_FUNCTIONS))
        import jacopy.core.trust as trust

        _STATE["look_through"].update(getattr(trust, n).__code__ for n in (
            "declared_attr", "declared_value", "library_value", "user_stated", "_provider"))
        _graded_degree_field()
        _wrap_registry()
        _STATE["installed"] = True
    if len(sys.modules) != _STATE["modules"]:
        _STATE["modules"] = len(sys.modules)
        _wrap_classes()


def mark() -> int:
    return len(VIOLATIONS)


def since(start: int) -> list:
    return VIOLATIONS[start:]
