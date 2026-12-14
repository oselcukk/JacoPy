"""
The node FIELD CONTRACT: what every field of an expression node is.

A node's data falls into exactly four roles, and every generic
operation (walking, substitution, binding, ordering, matching) reads
the role from ONE place — this module — instead of re-deciding it per
class:

1. **Edges** — the node's sub-expressions: ``children`` (structural,
   rebuilt with ``_rebuild``) together with ``rewritable_slots``
   (operator payload, rebuilt with ``with_slots``), for EVERY node, not
   only atoms. An Expr-valued field that carries identity (it appears
   in ``_key()``) is an edge unless it is declared a reference: a
   metric inside a Hodge star, the operand of a musical map. Edges are
   walked, substituted, bound, ordered.
2. **References** — a field naming the OWNER structure a node belongs
   to (the bivector ``π`` of a Poisson sharp, the bracket object of a
   bracket application). Part of identity, never walked nor
   substituted: substituting inside it would detach the node from its
   structure. A class declares them by attribute name in
   ``reference_fields`` (default ``()``); a reference may be an Expr or
   a structure object whose own identity holds Exprs.
3. **Display name** — the string a node prints with. For an opaque
   atom (a Symbol, a Form, a VectorField, a plain Derivation) the name
   IS the identity. For a parametric operator (an interior product
   ``ι_X``, a Lie bracket of vector fields, a covariant derivative) the
   parameters determine the node and the name is presentation only: it
   must not enter ``_key()``; a rebuild with the SAME parameters keeps a
   custom name, a rebuild with other ones is another node and drops it
   (:func:`rebuilt_display_name`: a name chosen for one node never labels
   another). A class says which with ``display_name_is_identity``
   (default ``True``).
4. **Metadata** — everything else in ``_key()`` that is not an Expr
   (degrees, bundles, flags): part of identity, not traversed.

No node may carry evaluation context (a property registry): a node is
a value, the registry is the context it is read in (J-008).

ONE identity scanner (:func:`payload_view`, :func:`key_exprs`,
:func:`iter_identity_nodes`) decides which Exprs a node's identity
holds — descending through tuples, lists, sets, dict keys and values
and through non-Expr objects that expose ``_key()`` /
``_identity_key()``. The structural order encodes identity with the
same descent, and every "does X occur / which names are taken"
question walks the same graph, so nothing that is identity can hide
from walking.

The CONFORMANCE gate (:func:`check_node`) checks a node instance
against the contract and returns every violation; the test suite runs
it over a construction recipe for every library node class.
"""

from __future__ import annotations

import copy
import pickle
from dataclasses import dataclass
from typing import Any, Iterator, List, Tuple

from jacopy.core.expr import Expr, NodeMeta
from jacopy.errors import JacoPyTypeError, JacoPyValueError

#: Class attribute naming the reference fields (attribute names).
REFERENCE_FIELDS = "reference_fields"
#: Class attribute: does the display name carry identity?
DISPLAY_NAME_IS_IDENTITY = "display_name_is_identity"


def children_of(node: Expr) -> Tuple[Expr, ...]:
    """The structural children of ``node``."""
    return tuple(node.children)


def slots_of(node: Expr) -> Tuple[Expr, ...]:
    """The ``rewritable_slots`` of ``node`` (``()`` when it exposes none),
    for ANY node — compound nodes may carry slots too."""
    slots = getattr(node, "rewritable_slots", None)
    return tuple(slots) if slots else ()


def rebuilt_display_name(node: Expr, new_slots: Tuple[Expr, ...]):
    """The custom display name a rebuild of ``node`` with ``new_slots``
    carries: the node's own when every slot is the same value
    (:func:`jacopy.core.trust.same_value`; a rebuild that changes nothing,
    ``with_carrier``), ``None`` when any differs — the rebuilt node is
    another node, and a name the caller chose for ``node`` would make a
    transcript show two unequal nodes alike (``X -> f·X``; K4X-D2 K-3).
    THE rule of every ``with_slots`` of a node whose display name is not
    its identity."""
    from jacopy.core.trust import same_value

    name = getattr(node, "custom_name", None)
    if name is None:
        return None
    old = slots_of(node)
    new = tuple(new_slots)
    if len(old) == len(new) and all(same_value(a, b) for a, b in zip(old, new)):
        return name
    return None


def edges(node: Expr) -> Tuple[Expr, ...]:
    """Every sub-expression edge of ``node``: children, then slots. A node
    with an OPAQUE identity (:func:`jacopy.core.trust.opaque_identity`: a
    caller's subclass of a concrete library class whose ``children`` /
    ``rewritable_slots`` / … are its own code) shows none: its accessors
    are never run (K-SAG F26 C, KC r2 S-1 / K-1)."""
    if _opaque_identity(node) is not None:
        return ()
    return children_of(node) + slots_of(node)


_OPAQUE_IDENTITY = None


def _opaque_identity(node):
    global _OPAQUE_IDENTITY
    if _OPAQUE_IDENTITY is None:  # bound once (trust imports this module lazily); a hot path of edges()
        from jacopy.core.trust import opaque_identity

        _OPAQUE_IDENTITY = opaque_identity
    return _OPAQUE_IDENTITY(node)


def rebuilt_as(node: Expr, out):
    """THE class-keeping step of every library rebuild (``_rebuild`` /
    ``with_slots`` of a library node class, K-SAG F26 C): ``out`` is the node
    the library class's method built for ``node``'s new edges, spelled with the
    LIBRARY class. A caller's subclass of a concrete library class rebuilt by an
    inherited method stays in its own class — never silently the library's
    node, which library rules then rewrite (``MyMultiEval(w, X, Y)`` became
    ``w(X, Y)``).

    For ``node`` of a library class, or ``out`` of ``node``'s own class,
    ``out`` is the answer. For a caller's class that adds no construction or
    state of its own (no ``__init__`` / ``__new__`` / new ``__slots__`` between
    it and the library class of ``out``), the answer is ``out``'s state in the
    caller's class. Otherwise the library cannot build the caller's node: the
    answer is ``node`` itself, unchanged (no rewrite below a caller's node the
    library does not know how to rebuild; never the library class)."""
    from jacopy.core.trust import is_library_class

    cls, made = type(node), type(out)
    if made is cls or is_library_class(cls):
        return out
    if not (is_library_class(made) and isinstance(node, made)):
        return node
    for k in cls.__mro__:
        if k is made:
            break
        if is_library_class(k):
            continue
        if "__init__" in k.__dict__ or "__new__" in k.__dict__ or tuple(k.__dict__.get("__slots__", ()) or ()):
            return node
    twin = object.__new__(cls)
    for k in made.__mro__:
        slots = k.__dict__.get("__slots__", ()) or ()
        for name in ((slots,) if isinstance(slots, str) else slots):
            if name in ("__dict__", "__weakref__"):
                continue
            if name.startswith("__") and not name.endswith("__"):
                name = f"_{k.__name__.lstrip('_')}{name}"  # a private slot is stored mangled
            try:
                value = object.__getattribute__(out, name)
            except AttributeError:
                continue
            if type(value) is NodeMeta:
                continue  # the library's per-node cache of ``out``: never a caller's node's (K-SAG PERF-2, D1)
            object.__setattr__(twin, name, value)
    state = getattr(out, "__dict__", None)
    if state:
        for name, value in state.items():
            object.__setattr__(twin, name, value)
    return twin


def _library_method(cls, name):
    """The LIBRARY definition of method ``name`` a caller's subclass ``cls``
    of a concrete library class inherits or overrides: the first library
    class in its MRO that defines it, and that class."""
    from jacopy.core.trust import is_library_class

    for k in cls.__mro__:
        if is_library_class(k) and name in k.__dict__:
            return k, k.__dict__[name]
    return None, None


def library_rebuild(node: Expr, new_children):
    """THE rebuild a library rewrite asks of ``node`` with ``new_children``
    (K-SAG F26 C, KC S-3 / K-1): the node's own ``_rebuild`` for the
    library's node (a library class, or a caller's class built on an
    extension base: its own protocol). For a caller's subclass of a concrete
    library class the caller's code is never run: neither an overridden
    ``_rebuild`` (``ZeroRebuildSum`` answering ``0``) nor its own
    constructor — the LIBRARY class's method builds the library node and
    :func:`rebuilt_as` keeps the caller's class (or leaves the node
    unchanged when the library cannot build it: ``SigPairing`` with its own
    ``__init__``)."""
    from jacopy.core.trust import library_node, opaque_identity

    new_children = tuple(new_children)
    if library_node(node):
        return node._rebuild(new_children)
    if opaque_identity(node) is not None:
        return node  # its edges are the caller's code (an overridden ``children``): never rebuilt (KC r2 S-1)
    owner, method = _library_method(type(node), "_rebuild")
    if owner is not None and owner.__name__ != "Expr":
        try:
            return rebuilt_as(node, method(node, new_children))
        except Exception as exc:  # noqa: BLE001 - the library method on a caller's node: the node stays
            from jacopy.core.interrupt import caller_interrupt  # noqa: WPS433 - the caller's interrupt passes

            if caller_interrupt(exc):
                raise  # the caller's interrupt passes (the model oracle's readers reach this: no engine import here)
            return node
    lib = next((k for k in type(node).__mro__ if _is_library(k)), None)
    if lib is None or getattr(lib, "__abstractmethods__", None):
        return node
    try:
        return rebuilt_as(node, lib(*new_children))  # Expr's default rebuild, spelled with the library class
    except Exception as exc:  # noqa: BLE001 - the library class cannot hold these children: the node stays
        from jacopy.core.interrupt import caller_interrupt  # noqa: WPS433 - the caller's interrupt passes

        if caller_interrupt(exc):
            raise  # the caller's interrupt passes (the model oracle's readers reach this: no engine import here)
        return node


def library_with_slots(node: Expr, *new_slots):
    """:func:`library_rebuild` for the slots of ``node`` (``with_slots``)."""
    from jacopy.core.trust import library_node, opaque_identity

    if library_node(node):
        return node.with_slots(*new_slots)
    if opaque_identity(node) is not None:
        return node  # its slots are the caller's code: never rebuilt (KC r2 S-1)
    owner, method = _library_method(type(node), "with_slots")
    if owner is None:
        return node
    try:
        return rebuilt_as(node, method(node, *new_slots))
    except Exception as exc:  # noqa: BLE001 - the library method on a caller's node: the node stays
        from jacopy.core.interrupt import caller_interrupt  # noqa: WPS433 - the caller's interrupt passes

        if caller_interrupt(exc):
            raise  # the caller's interrupt passes (the model oracle's readers reach this: no engine import here)
        return node


def _is_library(k) -> bool:
    from jacopy.core.trust import is_library_class

    return is_library_class(k)


def rebuild(node: Expr, new_edges: Tuple[Expr, ...]) -> Expr:
    """Rebuild ``node`` with ``new_edges`` (children first, then slots,
    in :func:`edges` order). Returns ``node`` itself when every edge is
    identical (no rebuild, no metadata risk). A node with an opaque
    identity has no edges (:func:`edges`): it is returned unchanged."""
    if _opaque_identity(node) is not None:
        if tuple(new_edges):
            raise JacoPyValueError(f"rebuild: {type(node).__name__} has an opaque identity and no edges")
        return node
    kids = children_of(node)
    slots = slots_of(node)
    new_edges = tuple(new_edges)
    if len(new_edges) != len(kids) + len(slots):
        raise JacoPyValueError(
            f"rebuild: {type(node).__name__} has {len(kids)} children and "
            f"{len(slots)} slots, got {len(new_edges)} edges"
        )
    new_kids, new_slots = new_edges[: len(kids)], new_edges[len(kids):]
    out = node
    if any(a is not b for a, b in zip(new_kids, kids)):
        out = library_rebuild(out, new_kids)
    if any(a is not b for a, b in zip(new_slots, slots)):
        out = library_with_slots(out, *new_slots)
    return out


def iter_edge_nodes(expr: Expr) -> Iterator[Expr]:
    """Pre-order traversal through every edge of every node (children
    and slots of compound nodes and atoms alike)."""
    if not isinstance(expr, Expr):
        raise JacoPyTypeError("iter_edge_nodes expects an Expr")
    stack = [expr]
    while stack:
        node = stack.pop()
        yield node
        stack.extend(reversed(edges(node)))


def reference_field_names(node_or_cls) -> Tuple[str, ...]:
    """The declared reference fields of a node (or class)."""
    cls = node_or_cls if isinstance(node_or_cls, type) else type(node_or_cls)
    names = getattr(cls, REFERENCE_FIELDS, ())
    if isinstance(names, str):
        raise JacoPyTypeError(f"{cls.__name__}.reference_fields must be a tuple of attribute names")
    return tuple(names)


def references(node: Expr) -> Tuple[Any, ...]:
    """The values of ``node``'s declared reference fields."""
    return tuple(getattr(node, name) for name in reference_field_names(node))


def display_name_is_identity(node_or_cls) -> bool:
    """Does the display name of this node class carry identity?"""
    cls = node_or_cls if isinstance(node_or_cls, type) else type(node_or_cls)
    flag = getattr(cls, DISPLAY_NAME_IS_IDENTITY, True)
    if not isinstance(flag, bool):
        raise JacoPyTypeError(f"{cls.__name__}.display_name_is_identity must be a bool")
    return flag


#: Value types that hold no Expr and are identity by value (leaves).
def _is_leaf(v: Any) -> bool:
    """A value that holds no Expr: decided by EXACT type (a subclass of
    ``int`` or ``tuple`` may carry anything), an enum member only when
    its value is a leaf."""
    if v is None or id(type(v)) in (_LEAF_TYPE_IDS or _leaf_type_ids()):
        return True  # an exact leaf type (classes that live as long as the process: an identity test)
    if isinstance(v, Expr):
        return True
    if isinstance(v, type):
        # a class object is an identity TAG compared by ``is`` (Bundle keys
        # hold their class): its attributes are not part of the identity,
        # exactly like a module global a node's methods read (review K-54,
        # by design; docs/explanation/trust-model.md)
        return True
    if isinstance(v, _enum.Enum):
        val = _enum_value(v)
        return not isinstance(val, Expr) and _is_leaf(val)  # an Expr value is entered, not hidden
    return False


import enum as _enum  # noqa: E402
from fractions import Fraction as _Fraction  # noqa: E402

#: the ids of the exact leaf types ``str, bytes, bool, int, float, Fraction, Degree`` of
#: :func:`_is_leaf`, bound at first use (symbolic_degree imports the core; K-SAG PERF O4). These
#: classes are held here (their ids are never reused), so an id among them is one of them: no class's
#: ``__eq__`` / ``__hash__`` asked.
_LEAF_TYPE_IDS: frozenset = frozenset()
_LEAF_TYPES: tuple = ()


def _leaf_type_ids() -> frozenset:
    global _LEAF_TYPE_IDS, _LEAF_TYPES
    from jacopy.core.symbolic_degree import Degree

    _LEAF_TYPES = (str, bytes, bool, int, float, _Fraction, Degree)
    _LEAF_TYPE_IDS = frozenset(id(c) for c in _LEAF_TYPES)
    return _LEAF_TYPE_IDS


def _type_is_one_of(t, classes) -> bool:
    """Is the class ``t`` one of ``classes``, by IDENTITY (never ``in``: a
    metaclass ``__eq__`` would answer; K-SAG F26 C, KC r2 S-2)?"""
    return any(t is c for c in classes)


def _stored_field(obj, name):
    """A dataclass field AS STORED (the instance dict / slot), not an
    attribute a subclass property could answer instead."""
    import types

    try:
        d = object.__getattribute__(obj, "__dict__")
    except AttributeError:
        d = None
    if d is not None and name in d:
        return d[name]
    for klass in type(obj).__mro__:
        slot = klass.__dict__.get(name)
        if isinstance(slot, types.MemberDescriptorType):
            return slot.__get__(obj, type(obj))
    return getattr(obj, name)


def _enum_value(member):
    """The member's REAL value — the enum machinery's own ``_value_``
    in the member's instance dict, not a ``value`` a caller's Enum may
    redefine (review K-53)."""
    return object.__getattribute__(member, "__dict__")["_value_"]


def payload_view(v: Any):
    """THE descent rule of identity payloads (shared with
    :mod:`jacopy.core.order`), DEFAULT-REJECT by EXACT type: ``None`` for
    a leaf (Expr, ``str``/``bytes``/``bool``/``int``/``float``/
    ``Fraction``/``Degree``, a type, an enum member with a leaf value),
    else ``(kind, parts)``:

    * ``"tuple"`` — tuples, namedtuples (read through ``tuple.__iter__``,
      so an overridden iteration hides nothing), lists, deques, the
      library's ``FrozenList``;
    * ``"set"`` — sets, frozensets, ``FrozenSet``;
    * ``"dict"`` — dicts, ``FrozenDict`` and read-only mapping proxies (``parts`` =
      ``(key, value)`` pairs read through ``dict.items``: keys are
      scanned too);
    * ``"keyed"`` — ``(object, identity)`` for an object exposing
      ``_key()`` / ``_identity_key()``, a dataclass instance (its
      fields, by name), or an enum member whose value is not a leaf.

    Any other value — a subclass of a container or of a number, an
    unknown holder — raises :class:`~jacopy.errors.JacoPyTypeError`: it
    could hide an Expr from walking, so it is refused, never silently a
    leaf."""
    import collections
    import dataclasses
    import enum
    import types

    if _is_leaf(v):
        return None
    t = type(v)
    if _type_is_one_of(t, (tuple, list, collections.deque)):
        return ("tuple", tuple(v))
    if isinstance(v, tuple) and hasattr(t, "_fields") and t.__iter__ is tuple.__iter__:
        return ("tuple", tuple(tuple.__iter__(v)))
    if _type_is_one_of(t, (frozenset, set)):
        return ("set", tuple(v))
    if t is dict:
        return ("dict", tuple(dict.items(v)))
    from jacopy.core.frozen import FrozenDict, FrozenList, FrozenSet

    # the library's read-only containers (a constructed rule's frozen public
    # state, round 12): exact library types, read through the BASE methods
    if t is FrozenList:
        return ("tuple", tuple(list.__iter__(v)))
    if t is FrozenSet:
        return ("set", tuple(set.__iter__(v)))
    if t is FrozenDict:
        return ("dict", tuple(dict.items(v)))
    if t is types.MappingProxyType:
        # the proxied mapping cannot be reached by exact type: a caller's
        # dict subclass behind the proxy could answer items() with
        # anything (review K-52) — refused like any other unknown holder
        raise JacoPyTypeError(
            "identity payload of type 'mappingproxy' is refused: the proxied mapping could hide an Expr "
            "(hold a plain dict or tuple instead)"
        )
    if isinstance(v, enum.Enum):
        return ("keyed", (v, _enum_value(v)))
    if isinstance(v, (tuple, list, dict, set, frozenset, int, float, str, bytes)):
        raise JacoPyTypeError(
            f"identity payload of type {t.__name__!r} subclasses a builtin container / value: "
            "it could hide an Expr (use the builtin type, or give it _key())"
        )
    keyfn = getattr(v, "_key", None)
    if not callable(keyfn):
        keyfn = getattr(v, "_identity_key", None)
    if callable(keyfn):
        return ("keyed", (v, keyfn()))
    if dataclasses.is_dataclass(v) and not isinstance(v, type):
        return ("keyed", (v, tuple((f.name, _stored_field(v, f.name)) for f in dataclasses.fields(v))))
    raise JacoPyTypeError(
        f"identity payload of type {t.__name__!r} is opaque: give it _key() / _identity_key() "
        "or hold it in a tuple / dict / dataclass (an unknown holder could hide an Expr)"
    )


def iter_payload(v: Any, *, strict: bool = True) -> Iterator[Any]:
    """THE payload walker: every value reached from ``v`` through
    :func:`payload_view` (containers and keyed objects are entered, an
    Expr is not), each container visited ONCE — a cyclic payload is
    walked in bounded time. ``strict=False`` skips opaque values instead
    of raising."""
    limit = _depth_limit()
    stack = [(v, 0)]
    seen = set()
    keep = []  # every visited object stays alive: an id in `seen` is never reused (review S-10)
    while stack:
        cur, depth = stack.pop()
        if isinstance(cur, Expr) or _is_leaf(cur):
            yield cur
            continue
        if id(cur) in seen:
            continue
        if depth > limit:
            raise JacoPyValueError(
                f"identity payload nested deeper than {limit} levels (an unbounded identity graph: "
                "a _key() that builds a new object on every call?)"
            )
        seen.add(id(cur))
        keep.append(cur)
        try:
            view = payload_view(cur)
        except JacoPyTypeError:
            if strict:
                raise
            yield cur
            continue
        yield cur
        kind, parts = view
        if kind == "dict":
            for k, val in parts:
                stack.extend(((k, depth + 1), (val, depth + 1)))
        elif kind == "keyed":
            stack.append((parts[1], depth + 1))
        else:
            stack.extend((x, depth + 1) for x in parts)


def value_exprs(v: Any) -> List[Expr]:
    """Every Expr inside a payload value (an Expr is not entered)."""
    return [x for x in iter_payload(v) if isinstance(x, Expr)]


def key_exprs(node: Expr) -> List[Expr]:
    """Every Expr the identity ``node._key()`` holds (through the shared
    descent :func:`payload_view`; an Expr is not entered). None for a node
    with an OPAQUE identity (:func:`jacopy.core.trust.opaque_identity`): its
    ``_key`` is the caller's code and is never run (K-SAG F26 C, KC r4 M-2)."""
    if _opaque_identity(node) is not None:
        return []
    return value_exprs(node._key())


def reference_exprs(node: Expr) -> List[Expr]:
    """Every Expr held by ``node``'s declared references (a reference
    that is an Expr, or the Exprs inside a referenced structure)."""
    out: List[Expr] = []
    for r in references(node):
        out.extend(value_exprs(r) if not isinstance(r, Expr) else [r])
    return out


def identity_neighbours(node: Expr) -> Tuple[Expr, ...]:
    """Every Expr directly inside ``node``'s identity: its edges, then
    any other Expr its ``_key()`` holds (references and — for a
    non-conforming node — hidden payload). A node with an OPAQUE identity
    (:func:`jacopy.core.trust.opaque_identity`) is an atom of the identity
    graph, identified by the object alone: none of its accessors, fields or
    its ``_key`` are read (K-SAG F26 C, KC r4 M-2)."""
    if _opaque_identity(node) is not None:
        return ()
    out = list(children_of(node) + slots_of(node))  # edges(node), the opaque guard asked once
    if _is_binder(node):
        return tuple(out)  # a binder's key is the canonical image of its body, not more identity
    for e in value_exprs(node._key()) + reference_exprs(node):  # key_exprs(node), the guard asked once
        if not any(e is x for x in out):
            out.append(e)
    return tuple(out)


def _depth_limit() -> int:
    """How deep an identity graph may nest before it is called unbounded
    (the interpreter's recursion limit: every recursive key computation
    would fail there anyway)."""
    import sys

    return max(1000, sys.getrecursionlimit())


def iter_identity_nodes(expr: Expr) -> Iterator[Expr]:
    """Pre-order traversal of the IDENTITY graph: every node reachable
    through edges, references and identity payload. The walk behind
    "which names are taken" and "does X occur" (a probe must avoid
    everything that is identity, walked or not)."""
    if not isinstance(expr, Expr):
        from jacopy.errors import JacoPyTypeError

        raise JacoPyTypeError("iter_identity_nodes expects an Expr")
    limit = _depth_limit()
    stack = [(expr, 0)]
    seen = set()
    keep = []  # visited nodes stay alive: their ids are never reused within the walk
    while stack:
        node, depth = stack.pop()
        if id(node) in seen:
            continue
        if depth > limit:
            raise JacoPyValueError(f"identity graph nested deeper than {limit} levels (unbounded?)")
        seen.add(id(node))
        keep.append(node)
        yield node
        stack.extend((n, depth + 1) for n in reversed(identity_neighbours(node)))


#: Class attribute naming CONTEXT fields: non-identity back-pointers to
#: a context object whose identity the node carries otherwise (a
#: derivation's owning calculus, identified in the key by its name).
CONTEXT_FIELDS = "context_fields"


def context_field_names(node_or_cls) -> Tuple[str, ...]:
    cls = node_or_cls if isinstance(node_or_cls, type) else type(node_or_cls)
    names = getattr(cls, CONTEXT_FIELDS, ())
    if isinstance(names, str):
        raise JacoPyTypeError(f"{cls.__name__}.context_fields must be a tuple of attribute names")
    return tuple(names)


def field_values(node: Expr) -> List[Tuple[str, Any]]:
    """Every stored field of ``node``: ``(name, value)`` for each set
    ``__slots__`` entry along the MRO and each ``__dict__`` entry. The
    library's per-node cache (a :class:`~jacopy.core.expr.NodeMeta` in
    Expr's ``_meta`` slot; K-SAG PERF-2) is not a field."""
    out: List[Tuple[str, Any]] = []
    seen = set()
    for klass in type(node).__mro__:
        slots = klass.__dict__.get("__slots__", ())
        if isinstance(slots, str):
            slots = (slots,)
        for name in slots:
            if name in seen or name in ("__dict__", "__weakref__"):
                continue
            seen.add(name)
            try:
                value = object.__getattribute__(node, name)
            except AttributeError:
                continue
            if type(value) is NodeMeta:
                continue
            out.append((name, value))
    d = getattr(node, "__dict__", None)
    if d:
        out.extend((k, v) for k, v in d.items() if k not in seen)
    return out


def _display_name(node: Expr):
    name = getattr(node, "name", None)
    return name if isinstance(name, str) and name else None


def _key_strings(node: Expr) -> List[str]:
    return [x for x in iter_payload(node._key()) if isinstance(x, str)]


@dataclass(frozen=True)
class Violation:
    """One breach of the field contract by a node instance."""

    cls: str
    code: str
    detail: str = ""

    def __str__(self) -> str:
        return f"{self.cls}: {self.code}" + (f" ({self.detail})" if self.detail else "")


#: The violation codes :func:`check_node` reports.
VIOLATION_CODES = (
    "hidden-payload",      # an Expr in _key() that is neither an edge nor a reference
    "unkeyed-field",       # an Expr-valued field outside the identity (two unequal nodes would be ==)
    "reference-is-edge",   # a declared reference also exposed as an edge
    "rebuild-children",    # _rebuild(children) is not an equal node with the same display
    "rebuild-slots",       # with_slots(*slots) is not an equal node with the same display
    "name-in-identity",    # display name declared non-identity but present in _key()
    "derived-name",        # a key string spelled from an Expr of the identity (renaming cannot reach it)
    "opaque-key",          # _key() holds a value the identity scanner cannot read
    "unhashable-key",      # _key() is not hashable (the Expr contract requires it)
    "registry-field",      # the node stores a property registry (under any name, at any depth)
    "opaque-field",        # a field holding a value the identity scanner cannot read (not declared context)
    "pickle",              # pickle round-trip fails or changes the node
    "copy",                # copy / deepcopy round-trip fails or changes the node
)


def _is_binder(node: Expr) -> bool:
    from jacopy.core.indexed_sum import IndexedSum

    return isinstance(node, IndexedSum)


def _stores_registry(node: Expr) -> bool:
    from jacopy.core.registry import PropertyRegistry

    for klass in type(node).__mro__:
        slots = klass.__dict__.get("__slots__", ())
        if isinstance(slots, str):
            slots = (slots,)
        if "_registry" in slots or "registry" in slots:
            return True
    return any(
        isinstance(x, PropertyRegistry) for _, v in field_values(node) for x in iter_payload(v, strict=False)
    )


def check_node(node: Expr) -> Tuple[Violation, ...]:
    """Check one node instance against the field contract; return every
    violation (``()`` when it conforms). A node nested beyond the
    recursion limit raises :class:`~jacopy.errors.JacoPyValueError`."""
    try:
        return _check_node(node)
    except RecursionError:
        raise JacoPyValueError("check_node: expression nested too deeply for the recursion limit") from None


def _check_node(node: Expr) -> Tuple[Violation, ...]:
    if not isinstance(node, Expr):
        raise JacoPyTypeError("check_node expects an Expr")
    cls = type(node).__name__
    out: List[Violation] = []
    node_edges = edges(node)
    refs = references(node)

    try:
        hash(node._key())
    except TypeError as exc:
        out.append(Violation(cls, "unhashable-key", str(exc)[:120]))
    try:
        ref_exprs = reference_exprs(node)
        in_key = key_exprs(node)
        key_strings = _key_strings(node)
    except JacoPyTypeError as exc:
        return (Violation(cls, "opaque-key", str(exc)[:120]),)
    # a key string spelled from the display of an Expr in the identity:
    # renaming / α-converting that Expr cannot reach the string (K1-16)
    shown = {e._repr_inner() for e in in_key + ref_exprs}
    for st in key_strings:
        for r in shown:
            if r and r != st and r in st:
                out.append(Violation(cls, "derived-name", f"{st!r} spells {r!r}"))
                break
    # (1)/(2) every Expr in the identity is an edge or a reference
    if not _is_binder(node):  # a binder's key is the canonical image of its body (jacopy.core.binding)
        for e in in_key:
            if any(e is x or e == x for x in node_edges):
                continue
            if any(e is r or e == r for r in ref_exprs):
                continue
            out.append(Violation(cls, "hidden-payload", repr(e)))
    for r in refs:
        if isinstance(r, Expr) and any(r is x or r == x for x in node_edges):
            out.append(Violation(cls, "reference-is-edge", repr(r)))
    # every stored field is readable, and every Expr in it is identity
    context = set(context_field_names(node)) | set(reference_field_names(node))
    known = list(node_edges) + in_key + ref_exprs
    for name, v in field_values(node):
        if name in context:
            continue
        try:
            held = value_exprs(v)
        except JacoPyTypeError:
            out.append(Violation(cls, "opaque-field", f"{name}: {type(v).__name__}"))
            continue
        if _is_binder(node):
            continue
        for e in held:
            if not any(e is k or e == k for k in known):
                out.append(Violation(cls, "unkeyed-field", f"{name}={e!r}"))

    # rebuild round-trips with the SAME slots keep equality AND the display
    # (a custom name survives; other slots drop it: rebuilt_display_name)
    shown = repr(node)
    kids = children_of(node)
    if kids:
        try:
            r = node._rebuild(kids)
            if r != node or repr(r) != shown:
                out.append(Violation(cls, "rebuild-children", f"{shown} -> {r!r}"))
        except Exception as exc:  # noqa: BLE001 - any failure is a violation
            from jacopy.core.interrupt import caller_interrupt  # noqa: WPS433 - the caller's interrupt passes

            if caller_interrupt(exc):
                raise
            out.append(Violation(cls, "rebuild-children", f"{type(exc).__name__}: {exc}"))
    slots = slots_of(node)
    if slots:
        try:
            r = node.with_slots(*slots)
            if r != node or repr(r) != shown:
                out.append(Violation(cls, "rebuild-slots", f"{shown} -> {r!r}"))
        except Exception as exc:  # noqa: BLE001
            from jacopy.core.interrupt import caller_interrupt  # noqa: WPS433 - the caller's interrupt passes

            if caller_interrupt(exc):
                raise
            out.append(Violation(cls, "rebuild-slots", f"{type(exc).__name__}: {exc}"))

    # (3) a non-identity display name stays out of the key
    if not display_name_is_identity(node):
        name = _display_name(node)
        if name is not None and name in _key_strings(node):
            out.append(Violation(cls, "name-in-identity", repr(name)))

    # no evaluation context inside a value: no registry slot / attribute at all
    if _stores_registry(node):
        out.append(Violation(cls, "registry-field", "_registry"))

    # value semantics: pickle / copy / deepcopy give an equal node
    try:
        back = pickle.loads(pickle.dumps(node))
        if back != node or type(back) is not type(node):
            out.append(Violation(cls, "pickle", "round-trip changes the node"))
    except Exception as exc:  # noqa: BLE001
        from jacopy.core.interrupt import caller_interrupt  # noqa: WPS433 - the caller's interrupt passes

        if caller_interrupt(exc):
            raise
        out.append(Violation(cls, "pickle", f"{type(exc).__name__}: {exc}"))
    for fn, label in ((copy.copy, "copy"), (copy.deepcopy, "deepcopy")):
        try:
            back = fn(node)
            if back != node or type(back) is not type(node):
                out.append(Violation(cls, "copy", f"{label} changes the node"))
                break
        except Exception as exc:  # noqa: BLE001
            from jacopy.core.interrupt import caller_interrupt  # noqa: WPS433 - the caller's interrupt passes

            if caller_interrupt(exc):
                raise
            out.append(Violation(cls, "copy", f"{label}: {type(exc).__name__}: {exc}"))
            break
    return tuple(out)


__all__ = [
    "CONTEXT_FIELDS",
    "iter_payload",
    "DISPLAY_NAME_IS_IDENTITY",
    "context_field_names",
    "field_values",
    "identity_neighbours",
    "iter_identity_nodes",
    "payload_view",
    "reference_exprs",
    "value_exprs",
    "REFERENCE_FIELDS",
    "VIOLATION_CODES",
    "Violation",
    "check_node",
    "children_of",
    "display_name_is_identity",
    "edges",
    "iter_edge_nodes",
    "key_exprs",
    "rebuild",
    "rebuilt_as",
    "reference_field_names",
    "references",
    "slots_of",
]
