"""
THE structural total order on expressions (J-512 (b)).

:func:`structural_key` maps every expression to a key with two
properties every sorter, canonicalizer and orientation rule relies on:

* **Total.** Any two keys compare (``<``, ``==``, ``>``) — keys are
  tagged tuples, so two components of different Python types are
  never compared directly.
* **Consistent with equality.** ``structural_key(a) == structural_key(b)``
  exactly when ``a == b``. The key embeds the node's full identity
  payload (``type`` + ``_key()``), and binders are keyed nameless
  (:mod:`jacopy.core.binding`), so α-equivalent sums share a key.

The order is STRUCTURAL; names decide last. The key of a node is

``(rank, family, degree, arity, edge keys, payload)``

1. ``rank`` — numeral < bound marker < leaf (a node without edges) <
   node with edges (a compound node, or an operator atom carrying
   slots such as ``ι_X`` or ``[X, Y]_VF``) — simpler first;
2. ``family`` — the node class (module-qualified name, never a display
   name);
3. ``degree`` — the node's own degree attribute when it has one
   (``Degree`` / ``int``), so equally named objects of different
   degree never order by name;
4. ``arity`` — number of edges (children + slots);
5. the keys of the edges, recursively;
6. the identity payload (``_key()``, Exprs inside replaced by their
   keys) — the only component in which display names appear, i.e.
   the final tie-breaker.

Below a binder the ORDER (:func:`order_key`, :func:`structural_order`,
:func:`precedes`, :func:`sorted_structurally`) reads the variable the
binder binds by its binding position, never by its name: a sorter
working inside ``Σ_z φ(e_b, e_z)`` orders as inside ``Σ_a φ(e_b, e_a)``
(K-SAG F26-MEK item 7; :func:`bound_scope`).

Numerals order by value (``-1 < 1/2 < 2``). A payload object that is
not an Expr is encoded by value: numbers, strings, tuples, frozensets,
``Degree``, enums, types, and objects exposing ``_key()`` (bundles,
frames …) or ``_identity_key()`` (brackets). Anything else is refused with ``TypeError`` — an order that
silently compared ``repr`` text would identify different objects.
"""

from __future__ import annotations

import enum
from fractions import Fraction
from typing import Any, Dict, Iterable, List, Tuple

from jacopy.core.expr import Expr, Integer, Rational
from jacopy.core.fields import edges, payload_view
from jacopy.core.trust import opaque_identity
from jacopy.errors import JacoPyTypeError

# ranks
_NUMERAL, _MARKER, _ATOM, _COMPOUND = 0, 1, 2, 3

# payload tags (ints first in every encoded value: no cross-type compare)
_T_NONE, _T_BOOL, _T_NUM, _T_FLOAT, _T_STR, _T_TUPLE, _T_SET, _T_EXPR, _T_DEGREE, _T_KEYED, _T_ENUM, _T_TYPE, _T_BYTES, _T_DICT = range(14)


def _family(cls: type) -> tuple:
    # a caller's class can never spell a library family (its __module__ /
    # __qualname__ strings are claims; library-ness is verified by import
    # path in jacopy.core.trust; review K-66), and two DIFFERENT caller
    # classes with the same spelled name are different families: the class
    # object itself identifies a caller's class (review K-72; ``==`` of
    # nodes compares types too). Library families stay deterministic.
    from jacopy.core.trust import is_library_class

    name = f"{cls.__module__}.{cls.__qualname__}"
    if is_library_class(cls):
        return (name,)
    return ("caller:" + name, _caller_serial(cls))


import itertools as _itertools  # noqa: E402
import weakref as _weakref  # noqa: E402

#: id(caller class) -> (weak reference to it, serial). Keyed by IDENTITY:
#: a class's (or its metaclass's) ``__eq__`` / ``__hash__`` is never asked
#: (gate 2 round 8, X-5); weak: the class is not kept alive (round 7 note
#: 3); a serial is never reused, so a dead class's id cannot alias a new one.
_CALLER_SERIALS: dict = {}
_SERIAL = _itertools.count(1)


def _caller_serial(cls) -> int:
    k = id(cls)
    entry = _CALLER_SERIALS.get(k)
    if entry is not None and entry[0]() is cls:
        return entry[1]

    def _forget(ref, k=k):
        cur = _CALLER_SERIALS.get(k)
        if cur is not None and cur[0] is ref:
            del _CALLER_SERIALS[k]

    serial = next(_SERIAL)
    _CALLER_SERIALS[k] = (_weakref.ref(cls, _forget), serial)
    return serial


class _Encoder:
    """One key computation. ``env`` maps the atom-sort variables bound
    on the current path to their binder depth; the memo is keyed by
    node identity, binder depth and that environment."""

    __slots__ = ("memo", "_keep", "_active")

    def __init__(self) -> None:
        self._active: set = set()
        self.memo: Dict[Tuple, Tuple] = {}
        self._keep: List[Expr] = []  # every encoded node stays alive: memo ids stay unique

    def expr(self, node: Expr, depth: int, env: Dict = None) -> Tuple:
        env = env or {}
        mk = (id(node), depth, frozenset(env.items()) if env else None)
        hit = self.memo.get(mk)
        if hit is not None:
            return hit
        self._keep.append(node)  # a temporary node built by some _key() keeps its id unique while we run
        out = self._expr(node, depth, env)
        self.memo[mk] = out
        return out

    def _expr(self, node: Expr, depth: int, env: Dict) -> Tuple:
        from jacopy.core.binding import (
            BoundVar, binder_var, binds_index_label, canonical_body, is_binder, keying_marked, marker_base, range_key, reserved_labels,
        )

        if type(node) is Integer or type(node) is Rational:
            # the library numerals EXACTLY, read from their own slots: a
            # subclass is not a numeral (it is keyed like any other node,
            # under its own family), so same_value agrees with == (K-66)
            if type(node) is Integer:
                value = Fraction(Integer.__dict__["_value"].__get__(node, Integer))
            else:
                value = Fraction(Rational.__dict__["_p"].__get__(node, Rational), Rational.__dict__["_q"].__get__(node, Rational))
            return (_NUMERAL, value)
        serial = opaque_identity(node)
        if serial is not None:
            # a caller's subclass of a concrete library class whose identity reads (``_key``,
            # ``children`` …) are its own code: keyed by its object identity alone, none of its code
            # run (K-SAG F26 C, KC r2 S-1; jacopy.core.trust.IDENTITY_READS)
            return (_ATOM, _family(type(node)), (), 0, (), self.value(("opaque-identity", serial), depth, env))
        if env and node.is_atom and not binds_index_label(node):
            level = env.get(BoundVar("atom", node))
            if level is not None:
                return (_MARKER, level)
        if is_binder(node):
            marked: Tuple = ()
            if depth == 0:
                bad = reserved_labels(node)
                if bad:
                    # a node of the binding service's own making, keyed on its own while the service works (an
                    # operator atom that carries this binder is hashed into a set of free variables): the
                    # markers it holds are those of the binders it stands under, and its own binders are
                    # numbered after them. Any other reserved label is a caller's, and refused. The key says
                    # where it starts, so it is the key of no expression keyed from the root (a binder keeps
                    # the key it was first asked for)
                    base = marker_base(bad)
                    if base is None:
                        from jacopy.errors import BinderCaptureError

                        raise BinderCaptureError(
                            f"index labels {sorted(bad)!r} use the reserved binder-marker prefix"
                        )
                    depth = base
                    marked = ((_T_NUM, base),)
            bv = binder_var(node.dummy)
            body = canonical_body(node, depth)
            self._keep.append(body)
            inner_env = env
            if bv.sort == "atom":
                inner_env = dict(env)
                inner_env[bv] = depth  # an inner binder of the same variable shadows the outer one
            with keying_marked():  # the body holds the marker of this binder
                inner = self.expr(body, depth + 1, inner_env)
            return (
                _COMPOUND,
                _family(type(node)),
                (),
                1,
                (inner,),
                (self.value(range_key(node.range_), depth, env),) + marked,
            )
        node_edges = edges(node)
        return (
            # a LEAF (no edges) before any node with edges — a parametric
            # operator atom (ι_X, [X,Y]_VF) ranks with the compound nodes:
            # simpler first, by structure, never by module spelling
            _COMPOUND if node_edges else _ATOM,
            _family(type(node)),
            self.degree(node),
            len(node_edges),
            tuple(self.expr(e, depth, env) for e in node_edges),
            self.value(node._key(), depth, env),
        )

    def degree(self, node: Expr) -> Tuple:
        from jacopy.core.symbolic_degree import Degree

        try:
            d = getattr(node, "degree", None)
        except Exception as exc:  # noqa: BLE001 - a failing degree accessor carries no ordering information
            from jacopy.core.interrupt import caller_interrupt  # noqa: WPS433 - the caller's interrupt passes

            if caller_interrupt(exc):
                raise  # the caller's interrupt passes (the model oracle's readers reach this: no engine import here)
            return ()
        if isinstance(d, Degree):
            return (self.value(d, 0, {}),)
        if isinstance(d, int) and not isinstance(d, bool):
            return ((_T_NUM, d),)
        return ()

    def value(self, v: Any, depth: int, env: Dict) -> Tuple:
        from jacopy.core.fields import _is_leaf
        from jacopy.core.symbolic_degree import Degree

        if not _is_leaf(v):  # exact-type leaves only: everything else through the shared descent
            return self._payload(v, depth, env)
        if v is None:
            return (_T_NONE,)
        if isinstance(v, bool):
            return (_T_BOOL, int(v))
        if isinstance(v, (int, Fraction)):
            return (_T_NUM, v)
        if isinstance(v, float):
            return (_T_FLOAT, v)
        if isinstance(v, str):
            return (_T_STR, v)
        if isinstance(v, bytes):
            return (_T_BYTES, v)
        if isinstance(v, Expr):
            return (_T_EXPR, self.expr(v, depth, env))
        if isinstance(v, Degree):
            return (_T_DEGREE, self.value(v.terms, depth, env))
        if isinstance(v, enum.Enum):
            return (_T_ENUM, _family(type(v)), v.name)
        if isinstance(v, type):
            return (_T_TYPE, _family(v))
        raise JacoPyTypeError(f"structural_key: unexpected leaf of type {type(v).__name__!r}")  # pragma: no cover

    def _payload(self, v: Any, depth: int, env: Dict) -> Tuple:
        # containers and keyed objects: THE shared descent of identity payloads
        view = payload_view(v)  # raises on an opaque holder (default-reject)
        if view is not None:
            if id(v) in self._active:
                from jacopy.errors import JacoPyValueError

                raise JacoPyValueError(f"cyclic identity payload through a {type(v).__name__}")
            self._active.add(id(v))
            try:
                return self._container(view, depth, env)
            finally:
                self._active.discard(id(v))
        raise JacoPyTypeError(  # pragma: no cover - payload_view raised already
            f"structural_key: cannot encode a payload value of type {type(v).__name__!r}"
        )

    def _container(self, view, depth: int, env: Dict) -> Tuple:
        kind, parts = view
        if kind == "tuple":
            return (_T_TUPLE, tuple(self.value(x, depth, env) for x in parts))
        if kind == "set":
            return (_T_SET, tuple(sorted(self.value(x, depth, env) for x in parts)))
        if kind == "dict":
            return (_T_DICT, tuple(sorted((self.value(k, depth, env), self.value(x, depth, env)) for k, x in parts)))
        obj, key = parts
        return (_T_KEYED, _family(type(obj)), self.value(key, depth, env))


def structural_key(expr: Expr) -> Tuple:
    """The structural key of ``expr`` (module docstring)."""
    if not isinstance(expr, Expr):
        raise JacoPyTypeError("structural_key expects an Expr")
    try:
        return _Encoder().expr(expr, 0)
    except RecursionError:
        from jacopy.errors import JacoPyValueError

        raise JacoPyValueError("structural_key: expression nested too deeply for the recursion limit") from None


# --------------------------------------------------------------------- #
# The order below a binder (K-SAG F26-MEK item 7)                       #
# --------------------------------------------------------------------- #
#
# The key of a whole binder is nameless (its body is keyed with the
# bound variable's marker). A sorter that works INSIDE a body (the
# operands of ``φ(e_b, e_z)`` under ``Σ_z``) keys a sub-expression on its
# own, where the bound ``e_z`` looks free and its NAME decided the order:
# ``Σ_a φ(e_b, e_a)`` and ``Σ_z φ(e_b, e_z)`` got different normal forms
# and a verdict depended on the dummy's name. The ORDER therefore reads the
# binders it happens under: those enclosing the engine's rewrite site
# (``jacopy.core.index.site_scope``, set by the firing gate) and those a
# tree pass has descended through (:class:`in_binder`). A variable they
# bind is read by its binding position, the nameless marker of its level;
# free names are read as before. IDENTITY (``structural_key``, ``==``,
# ``hash``, ``identity_key``) does not read this scope: a hash is kept on
# the node and a cache key is read elsewhere.

import contextvars as _contextvars  # noqa: E402

#: the dummies of the binders whose bodies a tree pass is in, outermost first (:class:`in_binder`)
_PASS_BINDERS = _contextvars.ContextVar("jacopy_order_pass_binders", default=())
_SITE_SCOPE = []  # [jacopy.core.index.site_scope], imported on first use (core.index sits above this module)


class in_binder:
    """``with in_binder(node):`` — the edges of ``node`` are worked on in its
    scope: below a binder, the order reads the variable it binds by its
    binding position (a no-op for any other node). THE descent of the tree
    passes enters it (:func:`jacopy.algorithms.base.pass_scope`)."""

    __slots__ = ("_node", "_token")

    def __init__(self, node: Expr) -> None:
        self._node = node
        self._token = None

    def __enter__(self) -> "in_binder":
        from jacopy.core.binding import is_binder

        if is_binder(self._node):
            self._token = _PASS_BINDERS.set(_PASS_BINDERS.get() + (self._node.dummy,))
        return self

    def __exit__(self, *exc) -> bool:
        if self._token is not None:
            _PASS_BINDERS.reset(self._token)
            self._token = None
        return False


def bound_scope() -> Tuple:
    """The dummies of the binders the current ordering happens under,
    outermost first: those enclosing the engine's current rewrite site,
    then those a tree pass has descended through (:class:`in_binder`)."""
    if not _SITE_SCOPE:
        from jacopy.core.index import site_scope

        _SITE_SCOPE.append(site_scope)
    return _SITE_SCOPE[0]().dummies() + _PASS_BINDERS.get()


def _scoped_key(enc: "_Encoder", node: Expr, dummies: Tuple) -> Tuple:
    """The key of ``node`` read under the binders of ``dummies`` (outermost
    first; the innermost binder of a variable binds it): a bound variable
    occurring free in ``node`` is read as the marker of its binder's level
    (an index label: :func:`jacopy.core.binding.index_marker`; an atom:
    its level in the encoder's environment); binders inside ``node`` are
    numbered after them, so no two markers alias and none aliases a
    caller's label (the reserved prefix). A node that holds a binder
    mentioning two of the bound variables (the operator atom
    ``∇_{Σ_t γ^t_su e_t}`` below ``Σ_s Σ_u``) is read like any other: the
    marked node is the binding service's own
    (:func:`jacopy.core.binding.marker_base`)."""
    from jacopy.core.binding import _MINTING, binder_var, free_vars, index_marker, is_binder, keying_marked, reserved_labels, substitute

    if is_binder(node) and reserved_labels(node):
        return enc.expr(node, 0)  # a caller's marker-prefixed label: refused as structural_key refuses it
    level = {}
    for i, d in enumerate(dummies):
        level[binder_var(d)] = (i, d)
    free = free_vars(node)
    env = {}
    for var, (i, d) in level.items():
        if var not in free:
            continue
        if var.sort == "index":
            marker = index_marker(d, i)
            token = _MINTING.set(True)  # the labelled atoms are rebuilt with the marker
            try:
                node = substitute(node, d, marker)
            finally:
                _MINTING.reset(token)
        else:
            env[var] = i
    with keying_marked():  # the node holds the markers of the binders it is read under
        return enc.expr(node, len(dummies), env)


def order_key(expr: Expr) -> Tuple:
    """THE ORDER key of ``expr`` where it stands: :func:`structural_key`,
    except that a variable bound by a binder the ordering happens under
    (:func:`bound_scope`) is read by its binding position, not by its name
    (``φ(e_b, e_z)`` under ``Σ_z`` orders its operands as ``φ(e_b, e_a)``
    under ``Σ_a``). Outside every binder it IS :func:`structural_key`.
    An order key, never an identity key."""
    if not isinstance(expr, Expr):
        raise JacoPyTypeError("order_key expects an Expr")
    dummies = bound_scope()
    try:
        if not dummies:
            return _Encoder().expr(expr, 0)
        return _scoped_key(_Encoder(), expr, dummies)
    except RecursionError:
        from jacopy.errors import JacoPyValueError

        raise JacoPyValueError("order_key: expression nested too deeply for the recursion limit") from None


def _cmp(x, y) -> int:
    return (x > y) - (x < y)


def _lazy_order(a: Expr, b: Expr, enc: "_Encoder") -> int:
    """The order of ``structural_key(a)`` vs ``structural_key(b)``,
    computed LAZILY: the key's components are compared in key order
    (rank, family, degree, arity, edges one by one, payload) and the
    comparison stops at the first difference, so two nodes that differ
    near the root are ordered without encoding their whole subtrees.
    Exactly the order of the full keys (numerals, binders and bound
    markers are compared through their full keys)."""
    if a is b:
        return 0
    from jacopy.core.binding import is_binder

    ta, tb = type(a), type(b)
    if (
        ta is Integer or ta is Rational or tb is Integer or tb is Rational
        or is_binder(a) or is_binder(b)
        or opaque_identity(a) is not None or opaque_identity(b) is not None
    ):
        return _cmp(enc.expr(a, 0), enc.expr(b, 0))
    ea, eb = edges(a), edges(b)
    ha = (_COMPOUND if ea else _ATOM, _family(type(a)), enc.degree(a), len(ea))
    hb = (_COMPOUND if eb else _ATOM, _family(type(b)), enc.degree(b), len(eb))
    c = _cmp(ha, hb)
    if c:
        return c
    for x, y in zip(ea, eb):
        c = _lazy_order(x, y, enc)
        if c:
            return c
    return _cmp(enc.value(a._key(), 0, {}), enc.value(b._key(), 0, {}))


def structural_order(a: Expr, b: Expr) -> int:
    """``-1`` / ``0`` / ``1`` as ``a`` sorts before / equal to / after
    ``b``; ``0`` exactly when ``a == b`` (the order of the full keys,
    compared lazily: :func:`_lazy_order`). Under a binder (:func:`bound_scope`)
    the order of :func:`order_key`."""
    if not isinstance(a, Expr) or not isinstance(b, Expr):
        raise JacoPyTypeError("structural_order expects Exprs")
    try:
        dummies = bound_scope()
        if dummies:
            enc = _Encoder()
            return 0 if a is b else _cmp(_scoped_key(enc, a, dummies), _scoped_key(enc, b, dummies))
        return _lazy_order(a, b, _Encoder())
    except RecursionError:
        from jacopy.errors import JacoPyValueError

        raise JacoPyValueError("structural_order: expression nested too deeply for the recursion limit") from None


def sorted_structurally(items: Iterable[Expr]) -> List[Expr]:
    """``items`` in structural order (stable for equal items); under a
    binder (:func:`bound_scope`) the order of :func:`order_key`."""
    items = list(items)
    enc = _Encoder()
    dummies = bound_scope()
    if dummies:
        return sorted(items, key=lambda e: _scoped_key(enc, e, dummies))
    return sorted(items, key=lambda e: enc.expr(e, 0))


def precedes(a: Expr, b: Expr) -> bool:
    """``a`` sorts strictly before ``b`` — THE orientation predicate of
    canonical-direction rules (``[u, v] → −[v, u]`` fires iff
    ``precedes(v, u)``): exactly one of two different expressions
    precedes the other, so an orientation never fires both ways."""
    return structural_order(a, b) < 0


def identity_fields_key(*fields) -> Tuple:
    """THE comparison key of a structure's IDENTITY FIELDS (K-SAG phase 2.5,
    root 3): an algebroid carrier (name, bundle, anchor), a frame (name,
    bundle), a connection (name, bundle), a section map (name, source,
    target), a calculus (name, bundle, the identity of its structure). A
    bundle is keyed by THE bundle identity
    (:func:`jacopy.core.trust.bundle_identity`, never a caller's ``__eq__``);
    a string, bool, int or ``None`` is itself; an expression (a Poisson
    structure's bivector) is keyed by its :func:`structural_key`; a callable
    (a calculus' anchor, bracket or grading hook) by :func:`callable_identity`;
    anything else is refused. A display name
    is ONE of the fields, never the whole key: two structures are the same
    only when every field agrees (:func:`same_identity`)."""
    from jacopy.central.objects.bundle import Bundle
    from jacopy.core.trust import bundle_identity

    out = []
    for f in fields:
        if isinstance(f, Bundle):
            out.append(bundle_identity(f))
        elif f is None or isinstance(f, (str, bool, int)):
            out.append(("value", f))
        elif isinstance(f, Expr):
            out.append(("expr", structural_key(f)))
        elif callable(f):
            out.append(("callable", callable_identity(f)))
        else:
            from jacopy.errors import JacoPyTypeError

            raise JacoPyTypeError(f"identity_fields_key: not an identity field: {type(f).__name__}")
    return tuple(out)


def _library_function(f) -> bool:
    """``f`` is a function DEFINED in the library and reachable at its
    qualified name: THE library-definition question of
    :func:`jacopy.core.trust.is_library_class` (the module's file must lie in
    the installed package and the path must resolve back to ``f`` itself), so
    a caller can neither claim a library name nor plant a module under one."""
    import types

    from jacopy.core.trust import is_library_definition

    return isinstance(f, types.FunctionType) and is_library_definition(f)


def _object_identity(obj) -> Tuple:
    """The identity of an object a callable is bound to: a LIBRARY structure
    that states its identity fields is identified by them (two equal
    structures bind equal methods); anything else by object identity."""
    from jacopy.core.trust import is_library_class

    own = getattr(type(obj), "identity_fields", None)
    if is_library_class(type(obj)) and callable(own):
        return ("structure", _family(type(obj)), identity_fields_key(*own(obj)))
    return ("object", _object_serial(obj))


def callable_identity(f) -> Tuple:
    """THE identity of a callable that gives a structure its meaning (a
    calculus' anchor, bracket, grading hooks; K-SAG F25-I):

    * a LIBRARY function: its module and qualified name (stable across
      pickles and processes);
    * a method bound to an object: the function's identity and the
      object's (a library structure by its identity fields);
    * a LIBRARY callable object that states ``identity_fields`` (a library
      hook): its class and those fields;
    * anything else (a caller's function, lambda, closure, callable object):
      the object itself, by a process-local serial that is never reused —
      two different callables are never one identity, the same callable
      always is. Never its name or its source text."""
    import types

    from jacopy.core.trust import is_library_class

    if isinstance(f, types.MethodType):
        return ("method", callable_identity(f.__func__), _object_identity(f.__self__))
    if _library_function(f):
        return ("function", f.__module__, f.__qualname__)
    own = getattr(type(f), "identity_fields", None)
    if not isinstance(f, type) and is_library_class(type(f)) and callable(own):
        return ("library-callable", _family(type(f)), identity_fields_key(*own(f)))
    return ("object", _object_serial(f))


#: id(object) -> (reference to it, serial): the identity of a callable /
#: object that states none. Weak where the object allows it (it is not kept
#: alive; a dead object's id cannot alias a new one: a serial is never
#: reused), strong otherwise (a builtin callable).
_OBJECT_SERIALS: dict = {}


def _object_serial(obj) -> int:
    k = id(obj)
    entry = _OBJECT_SERIALS.get(k)
    if entry is not None and entry[0]() is obj:
        return entry[1]
    serial = next(_SERIAL)
    try:
        def _forget(ref, k=k):
            cur = _OBJECT_SERIALS.get(k)
            if cur is not None and cur[0] is ref:
                del _OBJECT_SERIALS[k]

        ref = _weakref.ref(obj, _forget)
    except TypeError:
        ref = (lambda o=obj: o)  # not weak-referenceable: kept alive with its serial
    _OBJECT_SERIALS[k] = (ref, serial)
    return serial


def same_identity(a: Tuple, b: Tuple) -> bool:
    """Do two identity-field tuples (same field order) denote one structure?
    The ONE "identity fields equal" core of ``Algebroid`` carriers,
    :meth:`~jacopy.central.objects.frame.Frame.owns` and
    :meth:`~jacopy.central.objects.connection.Connection.owns`."""
    return len(a) == len(b) and identity_fields_key(*a) == identity_fields_key(*b)


__all__ = ["bound_scope", "callable_identity", "identity_fields_key", "in_binder", "order_key", "precedes", "same_identity", "sorted_structurally", "structural_key", "structural_order"]
