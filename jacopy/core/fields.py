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
   must not enter ``_key()`` and every rebuild must keep a custom
   name. A class says which with ``display_name_is_identity``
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

from jacopy.core.expr import Expr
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


def edges(node: Expr) -> Tuple[Expr, ...]:
    """Every sub-expression edge of ``node``: children, then slots."""
    return children_of(node) + slots_of(node)


def rebuild(node: Expr, new_edges: Tuple[Expr, ...]) -> Expr:
    """Rebuild ``node`` with ``new_edges`` (children first, then slots,
    in :func:`edges` order). Returns ``node`` itself when every edge is
    identical (no rebuild, no metadata risk)."""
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
        out = out._rebuild(new_kids)
    if any(a is not b for a, b in zip(new_slots, slots)):
        out = out.with_slots(*new_slots)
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


def payload_view(v: Any):
    """THE descent rule of identity payloads (shared with
    :mod:`jacopy.core.order`): ``None`` for a leaf value (number,
    string, Expr, type …), else ``(kind, parts)`` with ``kind`` one of
    ``"tuple"`` (tuples and lists, ordered), ``"set"`` (sets,
    frozensets), ``"dict"`` (``parts`` = ``(key, value)`` pairs) or
    ``"keyed"`` (``parts`` = ``(object, its identity key)``: an object
    exposing ``_key()`` or ``_identity_key()``)."""
    if isinstance(v, Expr) or v is None or isinstance(v, (str, bytes, int, float, type)):
        return None
    if isinstance(v, (tuple, list)):
        return ("tuple", tuple(v))
    if isinstance(v, (frozenset, set)):
        return ("set", tuple(v))
    if isinstance(v, dict):
        return ("dict", tuple(v.items()))
    keyfn = getattr(v, "_key", None)
    if not callable(keyfn):
        keyfn = getattr(v, "_identity_key", None)
    if callable(keyfn):
        return ("keyed", (v, keyfn()))
    return None


def value_exprs(v: Any) -> List[Expr]:
    """Every Expr inside a payload value (an Expr is not entered)."""
    out: List[Expr] = []
    stack = [v]
    seen = set()
    while stack:
        cur = stack.pop()
        if isinstance(cur, Expr):
            out.append(cur)
            continue
        if id(cur) in seen:
            continue
        seen.add(id(cur))
        view = payload_view(cur)
        if view is None:
            continue
        kind, parts = view
        if kind == "dict":
            for k, val in parts:
                stack.extend((k, val))
        elif kind == "keyed":
            stack.append(parts[1])
        else:
            stack.extend(parts)
    return out


def key_exprs(node: Expr) -> List[Expr]:
    """Every Expr the identity ``node._key()`` holds (through the shared
    descent :func:`payload_view`; an Expr is not entered)."""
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
    non-conforming node — hidden payload)."""
    out = list(edges(node))
    for e in key_exprs(node) + reference_exprs(node):
        if not any(e is x for x in out):
            out.append(e)
    return tuple(out)


def iter_identity_nodes(expr: Expr) -> Iterator[Expr]:
    """Pre-order traversal of the IDENTITY graph: every node reachable
    through edges, references and identity payload. The walk behind
    "which names are taken" and "does X occur" (a probe must avoid
    everything that is identity, walked or not)."""
    if not isinstance(expr, Expr):
        from jacopy.errors import JacoPyTypeError

        raise JacoPyTypeError("iter_identity_nodes expects an Expr")
    stack = [expr]
    seen = set()
    while stack:
        node = stack.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        yield node
        stack.extend(reversed(identity_neighbours(node)))


def field_values(node: Expr) -> List[Tuple[str, Any]]:
    """Every stored field of ``node``: ``(name, value)`` for each set
    ``__slots__`` entry along the MRO and each ``__dict__`` entry."""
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
                out.append((name, object.__getattribute__(node, name)))
            except AttributeError:
                continue
    d = getattr(node, "__dict__", None)
    if d:
        out.extend((k, v) for k, v in d.items() if k not in seen)
    return out


def _display_name(node: Expr):
    name = getattr(node, "name", None)
    return name if isinstance(name, str) and name else None


def _key_strings(node: Expr) -> List[str]:
    out: List[str] = []
    stack = [node._key()]
    while stack:
        cur = stack.pop()
        if isinstance(cur, str):
            out.append(cur)
            continue
        view = payload_view(cur)
        if view is None:
            continue
        kind, parts = view
        if kind == "dict":
            for k, val in parts:
                stack.extend((k, val))
        elif kind == "keyed":
            stack.append(parts[1])
        else:
            stack.extend(parts)
    return out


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
    "registry-field",      # the node stores a property registry (under any name)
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
    return any(isinstance(v, PropertyRegistry) for _, v in field_values(node))


def check_node(node: Expr) -> Tuple[Violation, ...]:
    """Check one node instance against the field contract; return every
    violation (``()`` when it conforms)."""
    if not isinstance(node, Expr):
        raise JacoPyTypeError("check_node expects an Expr")
    cls = type(node).__name__
    out: List[Violation] = []
    node_edges = edges(node)
    refs = references(node)

    ref_exprs = reference_exprs(node)
    in_key = key_exprs(node)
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
    # every stored Expr field is part of the identity
    if not _is_binder(node):
        known = list(node_edges) + in_key + ref_exprs
        for name, v in field_values(node):
            for e in value_exprs(v):
                if not any(e is k or e == k for k in known):
                    out.append(Violation(cls, "unkeyed-field", f"{name}={e!r}"))

    # rebuild round-trips keep equality AND the display (a custom name survives)
    shown = repr(node)
    kids = children_of(node)
    if kids:
        try:
            r = node._rebuild(kids)
            if r != node or repr(r) != shown:
                out.append(Violation(cls, "rebuild-children", f"{shown} -> {r!r}"))
        except Exception as exc:  # noqa: BLE001 - any failure is a violation
            out.append(Violation(cls, "rebuild-children", f"{type(exc).__name__}: {exc}"))
    slots = slots_of(node)
    if slots:
        try:
            r = node.with_slots(*slots)
            if r != node or repr(r) != shown:
                out.append(Violation(cls, "rebuild-slots", f"{shown} -> {r!r}"))
        except Exception as exc:  # noqa: BLE001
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
        out.append(Violation(cls, "pickle", f"{type(exc).__name__}: {exc}"))
    for fn, label in ((copy.copy, "copy"), (copy.deepcopy, "deepcopy")):
        try:
            back = fn(node)
            if back != node or type(back) is not type(node):
                out.append(Violation(cls, "copy", f"{label} changes the node"))
                break
        except Exception as exc:  # noqa: BLE001
            out.append(Violation(cls, "copy", f"{label}: {type(exc).__name__}: {exc}"))
            break
    return tuple(out)


__all__ = [
    "DISPLAY_NAME_IS_IDENTITY",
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
    "reference_field_names",
    "references",
    "slots_of",
]
