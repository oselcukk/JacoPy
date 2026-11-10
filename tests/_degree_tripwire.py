"""The suite-wide runtime tripwire of the one degree reader (K-SAG F26-T T0 gate r2, ruling 4 (i); gate r3,
ruling 3).

DEFAULT-DENY at runtime, whatever the spelling of the read: for the whole test session (``conftest``), every
read of a library node's degree attribute (``degree``, ``wedge_degree``, ``multivector_degree``: every
property of that name on a library expression class), every read of a degree SLOT a library class stores it
in (``_degree``, ``_wedge_degree``, ``_multivector_degree``: the storage behind those properties), every read
of a ``Graded`` declaration's ``degree``, every registry query of ``Graded`` (``get`` / ``peek`` / ``lookup`` /
``lookup_all`` / ``has`` / ``hides`` / ``_raw`` / ``_cascade`` and a store bucket's ``of`` / ``holds`` /
``drop``) and every ``all_for`` whose answer holds a ``Graded`` is checked against its call stack.

The read is looked through: the trust layer's recorded-read helpers (``declared_attr`` & co., the judge reads a
caller's attribute through them), a library degree property's own body (a computed degree reading its parts),
the standard library (``functools.reduce(getattr, ...)`` is the library frame that called it) and this module.
The first frame left is allowed only when it is

* a function of THE degree judge (:data:`JUDGE_FUNCTIONS` in ``central/objects/kind.py``);
* code outside the library (a test, a caller's class: the caller's own read), or the generic copy / pickle /
  dataclass protocol of the standard library;
* a method of the read object's own class family reading ITS OWN ``self`` (its storage, identity, display:
  the frame's ``self`` is the object read; never another node);
* a function named in :data:`PERMITTED` — FUNCTION by function, each with its reason (no module and no class
  family is allowed whole; gate r3, ruling 3): the generic field protocol, the identity and the structural
  order's key, the oracle's model readers;
* for a query, the store itself (the registry calling its own query methods).

A read by code outside the library is the caller's own. A violation is recorded; ``conftest`` fails the test
that made it.

What this layer cannot see is the static ratchet's (``tests/test_contract_single_degree_reader.py``): a degree
taken out of a value a permitted function built (an identity / sort key indexed, the structural encoder run
outside the structural order, a comparison against a node built with a degree, a declaration's text parsed,
the registry's private stores read).

``JACOPY_DEGREE_TRIPWIRE_CENSUS=<dir>`` (a measuring mode, never a test run's): the broad rules of gate r2
(whole protocol modules, the oracle, the read object's class family) decide, and every grant the function-level
rules above would NOT make is written to ``<dir>/census-<pid>.txt`` at exit (how :data:`PERMITTED` is kept
complete).

The switch (K-SAG F26-T, Faz 2.6): the session-wide tripwire is OFF by default and ``JACOPY_DEGREE_TRIPWIRE=1``
turns it on (:func:`enabled`); off, ``conftest`` installs no wrapper at all. A gate round and every merge need a
green fast run with it on (``audit/tools/run_tests.py --degree-tripwire``). The tripwire's own tests carry
``@pytest.mark.degree_tripwire``: ``conftest`` arms it for each of them (:func:`arm`) and takes it off again
afterwards (:func:`uninstall`), so they prove the guard in every run, the switch on or off.
"""
from __future__ import annotations

import atexit
import os
import sys
import sysconfig
import weakref

import jacopy

ROOT = os.path.dirname(os.path.abspath(jacopy.__file__)) + os.sep
DEGREE_ATTRIBUTES = ("degree", "wedge_degree", "multivector_degree")
#: the slots a library class stores a degree in (the storage behind :data:`DEGREE_ATTRIBUTES`)
DEGREE_SLOTS = tuple("_" + a for a in DEGREE_ATTRIBUTES)
#: THE degree judge: the functions of ``central/objects/kind.py`` that read a degree (the AST ratchet's JUDGE)
JUDGE_FUNCTIONS = ("own_degree", "declared_graded", "graded_degree", "_type_attr", "class_degree_reading",
                   "_degree_declarations", "bracket_degree_shift", "hides_declarations", "declaration_payload",
                   "declared_properties")
PROTOCOL_STDLIB = ("dataclasses.py", "copy.py", "copyreg.py", "pickle.py")

#: the library functions allowed to read a degree that are no judge function and no own-``self`` read, each
#: with its reason (gate r3, ruling 3: function by function). Keyed ``(path under jacopy/, qualified name)``.
#: Kept by the census mode (below) over the fast suite: every entry fired there, none is missing there.
PERMITTED = {
    # the generic field protocol: reads every field of a node by its field list (identity, copy, rebuild)
    ("core/fields.py", "field_values"): "the generic field protocol (every field by the field list)",
    ("core/fields.py", "rebuilt_as"): "the generic rebuild of a node from its fields",
    ("core/expr.py", "slot_state"): "a node's slot state for copy / pickle (every slot by the slot list)",
    # the structural order's key: the encoder builds a sort key, never hands a degree out (the static ratchet
    # forbids the encoder outside core/order.py and indexing the key)
    ("core/order.py", "_Encoder.degree"): "the structural order's key",
    # the oracle: an independent model of the node (independence — it never asks the judge it checks)
    ("oracle/check.py", "_owner_obstruction"): "the oracle's model",
    ("oracle/check.py", "_poisson_bivector_owner"): "the oracle's model",
    ("oracle/check.py", "_structure_info"): "the oracle's model",
    ("oracle/check.py", "max_exterior_degree"): "the oracle's model",
    ("oracle/check.py", "scan"): "the oracle's model",
    ("oracle/check.py", "structure_bivector_keys"): "the oracle's model",
    ("oracle/realize.py", "_compound_declared"): "the oracle's model (a declared compound: unsupported)",
    ("oracle/realize.py", "_declared_constant"): "the oracle's independent Scalar contract",
    ("oracle/realize.py", "_form"): "the oracle's model",
    ("oracle/realize.py", "_nambu_sharp"): "the oracle's model",
    ("oracle/realize.py", "_pvector"): "the oracle's model",
    ("oracle/realize.py", "_symbol"): "the oracle's model",
    ("oracle/realize.py", "_vector_field"): "the oracle's model",
    ("oracle/realize.py", "atom_key"): "the oracle's model",
}

_STDLIB = os.path.realpath(sysconfig.get_paths()["stdlib"]) + os.sep
_THIS = os.path.abspath(__file__)
_CENSUS = os.environ.get("JACOPY_DEGREE_TRIPWIRE_CENSUS")

VIOLATIONS: list = []
CENSUS: dict = {}
#: classes are held WEAKLY (a caller's class, a test's throwaway class, is never kept alive by the tripwire)
_STATE = {"installed": False, "modules": 0, "wrapped": weakref.WeakSet(), "look_through": set(), "judge": set(),
          "own": weakref.WeakKeyDictionary(), "stdlib": {}, "graded": None, "registry_file": None}
#: gate r2's whole-module permissions — the census mode's reference only
_BROAD_FILES = tuple(os.path.join(ROOT, *p) for p in (("core", "fields.py"), ("core", "expr.py"),
                                                      ("core", "trust.py"), ("core", "order.py")))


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
    static / class methods)."""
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


def _key_of(code):
    return (os.path.relpath(code.co_filename, ROOT).replace(os.sep, "/"), getattr(code, "co_qualname", code.co_name))


def _qualified(code):
    """``(path, qualified name)`` of a frame's function; a nested code (a comprehension, a lambda) answers for
    the function that defines it (its qualified name up to ``<locals>``)."""
    rel, qual = _key_of(code)
    head = qual.split(".<locals>")[0]
    return rel, head


def _own_self_read(frame, obj) -> bool:
    if obj is None or frame.f_code not in _own_codes(type(obj)):
        return False
    f = frame
    while f is not None and f.f_code in _own_codes(type(obj)):  # a comprehension inside the method: its parent
        try:
            if f.f_locals.get("self") is obj:
                return True
        except Exception:  # noqa: BLE001 - an unreadable frame grants nothing
            return False
        if not f.f_code.co_name.startswith("<"):
            return False
        f = f.f_back
    return False


def _allowed(frame, obj) -> bool:
    code = frame.f_code
    fn = code.co_filename
    if code in _STATE["judge"] or not fn.startswith(ROOT) or fn.endswith(PROTOCOL_STDLIB):
        return True
    key = _qualified(code)
    if key in PERMITTED:
        if _CENSUS:
            CENSUS[("PERMITTED",) + key] = CENSUS.get(("PERMITTED",) + key, 0) + 1
        return True
    return _own_self_read(frame, obj)


def _broad(frame, obj) -> bool:
    """Gate r2's rules (whole protocol modules, the oracle, the read object's class family): the census only."""
    code = frame.f_code
    fn = code.co_filename
    if fn.startswith(os.path.join(ROOT, "oracle") + os.sep) or fn in _BROAD_FILES:
        return True
    return obj is not None and code in _own_codes(type(obj))


def _structural(frame, obj) -> bool:
    if _allowed(frame, obj):
        return True
    if _CENSUS and _broad(frame, obj):
        key = _qualified(frame.f_code)
        CENSUS[key] = CENSUS.get(key, 0) + 1
        return True
    return False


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


def _trip_slot(slot, attr: str) -> property:
    """A degree SLOT (a member descriptor) whose every read is checked; the storage stays the slot's."""

    def get(self):
        _check_read(self, attr)
        return slot.__get__(self, type(self))

    def put(self, value):
        slot.__set__(self, value)

    def drop(self):
        slot.__delete__(self)

    _STATE["look_through"].update((get.__code__, put.__code__, drop.__code__))
    tripped = _TrippedProperty(get, put, drop)
    tripped.__wrapped__ = slot
    return tripped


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
            for slot_name in DEGREE_SLOTS:
                v = sub.__dict__.get(slot_name)
                if v is not None and type(v).__name__ == "member_descriptor":
                    setattr(sub, slot_name, _trip_slot(v, slot_name))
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

    # ``all_for`` names no property class: its answer is checked — one holding a Graded is a Graded query
    orig_all_for = R.PropertyRegistry.all_for

    def all_for(self, expr):
        props = list(orig_all_for(self, expr))
        if any(type(p) is Graded for p in props):
            _check_query("PropertyRegistry.all_for (a Graded in the answer)")
        return iter(props)

    all_for.__wrapped__ = orig_all_for
    R.PropertyRegistry.all_for = all_for


def _write_census() -> None:
    if not CENSUS:
        return
    os.makedirs(_CENSUS, exist_ok=True)
    with open(os.path.join(_CENSUS, f"census-{os.getpid()}.txt"), "a", encoding="utf-8") as fh:
        for key, n in sorted(CENSUS.items()):
            fh.write("\t".join(key) + f"\t{n}\n")


def install() -> None:
    """Wrap every library degree property and slot, ``Graded.degree``, the registry's ``Graded`` queries and
    ``all_for`` (once); wrap the library classes defined since the last call (a package imported by a later
    test)."""
    if not _STATE["installed"]:
        from jacopy.central.objects import kind

        _STATE["judge"] = set().union(*(_with_nested(getattr(kind, n).__code__) for n in JUDGE_FUNCTIONS))
        import jacopy.core.trust as trust

        _STATE["look_through"].update(getattr(trust, n).__code__ for n in (
            "declared_attr", "declared_value", "library_value", "user_stated", "_provider"))
        _graded_degree_field()
        _wrap_registry()
        if _CENSUS:
            atexit.register(_write_census)
        _STATE["installed"] = True
    if len(sys.modules) != _STATE["modules"]:
        _STATE["modules"] = len(sys.modules)
        _wrap_classes()


def mark() -> int:
    return len(VIOLATIONS)


def since(start: int) -> list:
    return VIOLATIONS[start:]


# --------------------------------------------------------------------- #
# The switch (K-SAG F26-T, Faz 2.6): on for a session, or for one test  #
# --------------------------------------------------------------------- #

#: ``1`` arms the tripwire for the whole session (``conftest``); anything else leaves it off
SWITCH = "JACOPY_DEGREE_TRIPWIRE"
_MISSING = object()
#: what :func:`arm` saw before :func:`install` replaced it: ``(owner, name, original or _MISSING)``
_RESTORE: list = []
#: a library class -> {degree attribute / slot name: its original object} (classes held weakly)
_CLASS_ORIGINALS = weakref.WeakKeyDictionary()


def enabled(environ=None) -> bool:
    """Is the session-wide tripwire switched on (``JACOPY_DEGREE_TRIPWIRE=1``; the census mode implies it)?"""
    environ = os.environ if environ is None else environ
    return environ.get(SWITCH, "").strip() == "1" or bool(environ.get("JACOPY_DEGREE_TRIPWIRE_CENSUS"))


def installed() -> bool:
    return bool(_STATE["installed"])


def _library_classes():
    from jacopy.core.expr import Expr

    seen, stack = set(), [Expr]
    while stack:
        for sub in stack.pop().__subclasses__():
            if sub not in seen:
                seen.add(sub)
                stack.append(sub)
                if sub.__module__.startswith("jacopy."):
                    yield sub


def _remember_classes() -> None:
    for cls in _library_classes():
        mine = _CLASS_ORIGINALS.setdefault(cls, {})
        for name in DEGREE_ATTRIBUTES + DEGREE_SLOTS:
            v = cls.__dict__.get(name, _MISSING)
            if v is not _MISSING and name not in mine and not isinstance(v, _TrippedProperty):
                mine[name] = v


def arm() -> None:
    """:func:`install`, first recording every object it replaces, so that :func:`uninstall` puts the same
    objects back."""
    if not _STATE["installed"]:
        from jacopy.core import registry as R
        from jacopy.core.properties import Graded

        for owner, names in ((Graded, ("degree",)), (R._ClassTable, ("of", "holds", "drop")),
                             (R.PropertyRegistry, ("get", "peek", "lookup", "lookup_all", "has", "hides", "_raw",
                                                   "_cascade", "all_for"))):
            _RESTORE.extend((owner, n, owner.__dict__.get(n, _MISSING)) for n in names)
    if len(sys.modules) != _STATE["modules"]:
        _remember_classes()
    install()


def _unwrapped(cls, name, wrapper):
    """The original of a wrapper :func:`arm` did not see installed (a class wrapped by a later bare
    :func:`install`): a slot's member descriptor, or the property rebuilt around the original getter."""
    original = _CLASS_ORIGINALS.get(cls, {}).get(name, _MISSING)
    if original is not _MISSING:
        return original
    inner = getattr(wrapper, "__wrapped__", None)
    if inner is not None:  # a slot
        return inner
    return property(wrapper.fget.__wrapped__, wrapper.fset, wrapper.fdel, wrapper.__doc__)


def uninstall() -> None:
    """Undo :func:`arm` (the tripwire off again): every wrapped attribute gets its original back (a slot's
    stored values live in the slot and stay) and the module forgets what it wrapped, so a later :func:`arm`
    wraps afresh. Violations already recorded stay in :data:`VIOLATIONS`."""
    if not _STATE["installed"]:
        return
    for cls in list(_library_classes()):
        for name in DEGREE_ATTRIBUTES + DEGREE_SLOTS:
            v = cls.__dict__.get(name)
            if isinstance(v, _TrippedProperty):
                setattr(cls, name, _unwrapped(cls, name, v))
    _CLASS_ORIGINALS.clear()
    for owner, name, original in reversed(_RESTORE):
        if original is not _MISSING:
            setattr(owner, name, original)
        elif name in owner.__dict__:
            delattr(owner, name)
    del _RESTORE[:]
    # installed by a bare install() (nothing recorded): the wrappers carry their originals
    from jacopy.core import registry as R
    from jacopy.core.properties import Graded

    if isinstance(Graded.__dict__.get("degree"), _TrippedProperty):
        delattr(Graded, "degree")  # a dataclass field with a default factory: no class attribute
    for owner in (R.PropertyRegistry, R._ClassTable):
        for name, v in list(vars(owner).items()):
            if getattr(v, "__code__", None) is not None and v.__code__.co_filename == _THIS and \
                    hasattr(v, "__wrapped__"):
                setattr(owner, name, v.__wrapped__)
    _STATE.update(installed=False, modules=0, wrapped=weakref.WeakSet(), look_through=set(), judge=set(),
                  graded=None, registry_file=None)
    _STATE["own"].clear()
