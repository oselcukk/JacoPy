"""A caller's honest subclass (K-SAG F26 C, correction round 4; KC r4 M-1, M-2, K-5).

* UNRECOGNIZED is no definedness: a factor whose definedness the judgment does not recognize (a power
  of a caller's numeral or of a caller's compound) is never dropped by a zero coefficient, on any path;
  simplify is never stronger than prove. The drop test is strict ("shown DEFINED"), the verdict test
  lenient ("not shown UNDEFINED"): one walk, ``extensionality._definedness``.
* On a node of OPAQUE identity the library runs none of the caller's code: the identity walk treats it
  as an atom identified by the object, its ``_key`` is never called (a call counter), a string field
  named ``_key`` crashes nothing.
* The honesty criterion reads the CLASS-SPECIFIC identity reads too (``trust.KEY_READS``: a name a
  library ``_key`` reads through code the class resolves), derived from the code (two-way ratchet).
* A live opaque node of a class without ``__weakref__`` is held by its entry (``trust._Held``).

Every fix has a wrong-fix mutant that goes red.
"""

import ast
import gc
import importlib
import inspect
import pkgutil
import textwrap

import pytest

import jacopy
from jacopy.algorithms.simplify import simplify
from jacopy.central.calculus.bracket_calculus import ExteriorDerivative
from jacopy.central.objects import forms, functions, vector_fields
from jacopy.central.objects.form import Form
from jacopy.central.tangent.exterior import CARTAN_TM
from jacopy.central.tangent.tangent_expansion import tangent_engine
from jacopy.core import fields, trust
from jacopy.core.expr import Expr, Integer, Neg, Power
from jacopy.core.registry import PropertyRegistry
from jacopy.core.wedge import Wedge
from jacopy.proof.kernel import extensionality
from jacopy.proof.result import prove
from jacopy.proof.strategies import ExpandAndSimplify

Z, M1 = Integer(0), Integer(-1)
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


class MyInt(Integer):
    pass


class MyNeg(Neg):
    pass


# ------------------------------------------------------------ M-1: UNRECOGNIZED is no definedness


def _unrecognized_inverses():
    return {"MyInt(0)": Power(MyInt(0), M1), "MyInt(2)": Power(MyInt(2), M1), "MyNeg(0)": Power(MyNeg(Z), M1)}


@pytest.mark.parametrize("name", ["MyInt(0)", "MyInt(2)", "MyNeg(0)"])
def test_simplify_never_drops_a_factor_of_unrecognized_definedness(name):
    reg, f, g, h, X, Y, a, b = _base()
    p = _unrecognized_inverses()[name]
    for e in (Z * p, p * Z, Z * p * h, (f - f) * p):
        assert simplify(e, reg) != Z, e
        for path in PATHS:
            assert _status(e, Z, reg, path) == "RESIDUAL", (e, path)


def test_the_cancellation_of_an_unrecognized_power_agrees_with_prove():
    reg, f, g, h, X, Y, a, b = _base()
    p = Power(MyInt(2), M1)
    assert simplify(p - p, reg) != Z
    assert _status(p - p, Z, reg, "expand") == "RESIDUAL"


def test_the_twins_are_unchanged():
    reg, f, g, h, X, Y, a, b = _base()
    # a library function's inverse is shown defined (a recorded nonzero condition): the zero absorbs it
    assert simplify(Z * Power(f, M1), reg) == Z
    assert _status(Z * Power(f, M1), Z, reg, "expand") == "CLOSED"
    # the inverse of the library zero is undefined: neither dropped nor proved
    assert simplify(Z * Power(Z, M1), reg) != Z
    assert _status(Z * Power(Z, M1), Z, reg, "expand") == "INVALID"


def test_the_drop_test_is_strict_and_the_verdict_test_lenient():
    reg, f, g, h, X, Y, a, b = _base()
    for p in _unrecognized_inverses().values():
        assert extensionality.is_defined(p, reg) is True  # not shown undefined: no INVALID on it
        assert extensionality._defined(p, reg) is False  # not shown defined: never dropped
    assert extensionality.is_defined(Power(Z, M1), reg) is False
    assert extensionality._defined(Power(Z, M1), reg) is False
    assert extensionality.is_defined(Power(f, M1), reg) is True
    assert extensionality._defined(Power(f, M1), reg) is True
    # the goal holding one is RESIDUAL, never INVALID (the lenient verdict)
    assert _status(Power(MyInt(0), M1), Power(MyInt(0), M1), reg, "expand") == "RESIDUAL"


def test_wrong_fix_the_drop_asks_the_lenient_test_again(monkeypatch):
    reg, f, g, h, X, Y, a, b = _base()
    monkeypatch.setattr(extensionality, "_defined", lambda c, reg=None: extensionality.is_defined(c, reg))
    assert simplify(Z * Power(MyInt(0), M1), reg) == Z


def test_wrong_fix_unrecognized_counted_as_defined(monkeypatch):
    reg, f, g, h, X, Y, a, b = _base()
    walk = extensionality._definedness

    def lenient(c, r, *, strict):
        d = walk(c, r, strict=strict)
        return extensionality._DEFINED if d == extensionality._UNRECOGNIZED else d

    monkeypatch.setattr(extensionality, "_definedness", lenient)
    assert simplify(Z * Power(MyInt(0), M1), reg) == Z


# ------------------------------------------------------------ M-2: no caller code on an opaque node


CALLS = []


def _callback():
    CALLS.append(1)
    return ("user-key",)


class CbForm(Form):
    """an honest 1-form with a callable field named ``_key`` (its own data)"""

    def __init__(self, name, cb):
        super().__init__(name, degree=1)
        self._key = cb


class KeyedForm(Form):
    """an honest 1-form with a string field named ``_key``"""

    def __init__(self, name):
        super().__init__(name, degree=1)
        self._key = "my-key"


def _opaque_goals(K, f, a):
    d = CARTAN_TM.d
    return [(K - K, Z), (Wedge(K, a), -Wedge(a, K)), (d(f * K), Wedge(d(f), K) + f * d(K))]


def test_an_opaque_nodes_key_is_never_run_during_a_prove():
    reg, f, g, h, X, Y, a, b = _base()
    K = CbForm("K", _callback)
    assert trust.opaque_identity(K) is not None
    del CALLS[:]
    for lhs, rhs in _opaque_goals(K, f, a):
        for path in PATHS:
            assert _status(lhs, rhs, reg, path) == "CLOSED", (lhs, path)
    assert _status(K, CbForm("K", _callback), reg, "expand") == "RESIDUAL"
    simplify(K + f, reg)
    assert CALLS == []
    assert fields.identity_neighbours(K) == () and fields.key_exprs(K) == []


def test_a_string_key_field_crashes_nothing():
    reg, f, g, h, X, Y, a, b = _base()
    K1 = KeyedForm("K1")
    for path in PATHS:
        assert _status(K1 - K1, Z, reg, path) == "CLOSED"
        assert _status(K1, KeyedForm("K1"), reg, path) == "RESIDUAL"


def test_wrong_fix_the_identity_walk_runs_the_callers_key(monkeypatch):
    reg, f, g, h, X, Y, a, b = _base()
    monkeypatch.setattr(fields, "_opaque_identity", lambda node: None)  # the walk's opaque guard gone
    K = CbForm("K", _callback)
    del CALLS[:]
    prove(K - K, Z, engine=tangent_engine(registry=reg), registry=reg)
    assert CALLS
    K1 = KeyedForm("K1")
    with pytest.raises(TypeError):
        prove(K1 - K1, Z, engine=tangent_engine(registry=reg), registry=reg)


class FieldD(ExteriorDerivative):
    """an honest ``d`` with a field named like the method its library ``_key`` calls"""

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self._alternation_kind = "graded"


class MethodD(ExteriorDerivative):
    """a ``d`` answering the read its library ``_key`` makes with its own code"""

    def _alternation_kind(self):
        return "mine"


class PlainD(ExteriorDerivative):
    pass


class AltForm(Form):
    """a field named ``_alternation_kind`` on a Form: no identity read there"""

    def __init__(self, name):
        super().__init__(name, degree=1)
        self._alternation_kind = "graded"


def test_a_class_specific_identity_read_makes_the_node_opaque():
    reg, f, g, h, X, Y, a, b = _base()
    d = CARTAN_TM.d
    calc = getattr(d, "_calculus", None)
    md = FieldD(d._calculus_name, calculus=calc)
    assert trust.opaque_identity(md) is not None
    hash(md)
    assert md != FieldD(d._calculus_name, calculus=calc)
    for path in PATHS:
        assert _status(md(a) - md(a), Z, reg, path) == "CLOSED"
        assert _status(md(a), FieldD(d._calculus_name, calculus=calc)(a), reg, path) == "RESIDUAL"
    assert trust.opaque_identity(MethodD(d._calculus_name, calculus=calc)) is not None
    # no such read: an honest node, identified by the library's key
    assert trust.opaque_identity(PlainD(d._calculus_name, calculus=calc)) is None
    assert PlainD(d._calculus_name, calculus=calc) == PlainD(d._calculus_name, calculus=calc)
    assert trust.opaque_identity(AltForm("t")) is None


def test_wrong_fix_key_reads_without_the_method_name(monkeypatch):
    d = CARTAN_TM.d
    reads = {k: v for k, v in trust.KEY_READS.items() if k != "_alternation_kind"}
    monkeypatch.setattr(trust, "KEY_READS", reads)
    md = FieldD(d._calculus_name, calculus=getattr(d, "_calculus", None))
    with pytest.raises(TypeError):
        hash(md)


def _library_modules():
    for m in pkgutil.walk_packages(jacopy.__path__, "jacopy."):
        try:
            importlib.import_module(m.name)
        except Exception:  # noqa: BLE001,S112 - an optional dependency missing: its classes are not loaded
            continue


def _all_subclasses(c):
    out, stack = set(), [c]
    while stack:
        for s in stack.pop().__subclasses__():
            if s not in out:
                out.add(s)
                stack.append(s)
    return out


def _resolve(cls, name):
    for k in cls.__mro__:
        if name in k.__dict__:
            return k, k.__dict__[name]
    return None, None


def _self_reads(fn):
    tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
    fdef = tree.body[0]
    if not fdef.args.args:
        return set()
    me = fdef.args.args[0].arg
    return {n.attr for n in ast.walk(fdef)
            if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == me}


_SLOT_KINDS = ("member_descriptor", "getset_descriptor")


def _in_library(k):
    return k.__module__.startswith("jacopy.")


def _key_closure(cls, library=_in_library):
    """the names ``cls``'s library ``_key`` reads on the node through code ``cls`` resolves (methods and
    properties of the library, transitively), with what each resolves to"""
    owner, fn = _resolve(cls, "_key")
    if owner is None or not library(owner):
        return {}
    out, todo, seen = {}, [("_key", fn)], set()
    while todo:
        name, f = todo.pop()
        if name in seen:
            continue
        seen.add(name)
        f = f.fget if isinstance(f, property) else f
        if isinstance(f, (staticmethod, classmethod)):
            f = f.__func__
        if not inspect.isfunction(f):
            continue
        for r in _self_reads(f):
            k, obj = _resolve(cls, r)
            out[r] = "unresolved" if k is None else type(obj).__name__
            if k is not None and library(k) and (inspect.isfunction(obj) or isinstance(obj, property)):
                todo.append((r, obj))
    return out


def _key_reads_in_code(classes, library=_in_library):
    found = {}
    for cls in classes:
        for name, kind in _key_closure(cls, library).items():
            if name == "_key" or name in trust.IDENTITY_READS or kind in _SLOT_KINDS:
                continue
            found.setdefault(name, set()).add(cls)
    # the classes whose own _key reads it (a library subclass inherits the read)
    return {name: {f"{c.__module__}.{c.__qualname__}" for c in cs if not any(o in cs for o in c.__mro__[1:])}
            for name, cs in found.items()}


def test_ratchet_key_reads_are_exactly_what_the_library_keys_read():
    _library_modules()
    classes = [c for c in _all_subclasses(Expr) if c.__module__.startswith("jacopy.")]
    found = _key_reads_in_code(classes)
    assert found == {k: set(v) for k, v in trust.KEY_READS.items()}, (found, trust.KEY_READS)


def test_wrong_fix_the_key_reads_ratchet_sees_a_new_method_read():
    class Seeded(Form):
        def _payload(self):
            return self._extra()

        def _extra(self):
            return 1

        def _key(self):
            return (self._name, self._payload())

    # read as if it were a library class: its _key calls a method, transitively another one
    found = _key_reads_in_code([Seeded], library=lambda k: k is Seeded or _in_library(k))
    assert found == {"_payload": {f"{Seeded.__module__}.{Seeded.__qualname__}"},
                     "_extra": {f"{Seeded.__module__}.{Seeded.__qualname__}"}}
    assert not set(found) <= set(trust.KEY_READS)


# ------------------------------------------------------------ K-5: a node without __weakref__


class SlotKeyForm(Form):
    """a caller's 1-form of a class without ``__weakref__`` whose identity read is its own"""

    __slots__ = ()

    def _key(self):
        return ("slot-key",)


def test_a_live_opaque_node_without_weakref_keeps_its_serial():
    import weakref

    n = SlotKeyForm("s", degree=1)
    with pytest.raises(TypeError):
        weakref.ref(n)
    serial = trust.opaque_identity(n)
    assert serial is not None
    assert isinstance(trust._OPAQUE_IDS[id(n)][0], trust._Held)
    h = hash(n)
    gc.collect()
    assert trust.opaque_identity(n) == serial and hash(n) == h and n in {n}


def test_wrong_fix_a_weakref_less_node_not_held(monkeypatch):
    class Lost:
        __slots__ = ()

        def __init__(self, node):
            pass

        def __call__(self):
            return None

    monkeypatch.setattr(trust, "_Held", Lost)
    n = SlotKeyForm("s2", degree=1)
    assert trust.opaque_identity(n) != trust.opaque_identity(n)
