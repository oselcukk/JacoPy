"""
Expression tree, the foundation of jacopy.

Every symbolic object in the package lives in this tree. Nodes are
immutable; operators (`+`, `-`, `*`, `**`) build new trees.

This module deliberately stays minimal: structural representation,
equality, hashing, traversal, and a few trivial normalisations (drop
zeros in sums, drop ones in products, collapse zero-factor products).
Non-trivial rewriting, Koszul signs, Leibniz rule, bracket expansion,
lives in `jacopy.algorithms` and later layers.
"""

from __future__ import annotations

import numbers
from abc import ABC, abstractmethod
from math import gcd as _gcd
from typing import Any, Iterator, Tuple


# --------------------------------------------------------------------- #
# Base class                                                            #
# --------------------------------------------------------------------- #


def slots_reduce_ex(obj, protocol):
    """``__reduce_ex__`` for a slotted library class: pickle protocols 0
    and 1 cannot carry ``__slots__`` state, so every protocol uses the
    protocol-2 reduction (a class's own ``__reduce__`` still wins; review
    K-65)."""
    return object.__reduce_ex__(obj, max(protocol, 2))


def slot_state(obj):
    """The default pickle / copy state of ``obj``, captured by hand: what
    ``object.__getstate__`` returns (Python 3.11+) and what the protocol-2
    reduction builds on Python 3.10, which has no ``object.__getstate__``:
    the instance dictionary (``None`` when absent or empty), paired with a
    dictionary of the SET slots along the class's MRO
    (``copyreg._slotnames``) when there is one."""
    import copyreg

    try:
        d = object.__getattribute__(obj, "__dict__")
    except AttributeError:
        d = None
    state = d if d else None
    slots = {}
    for name in copyreg._slotnames(type(obj)):
        try:
            slots[name] = getattr(obj, name)
        except AttributeError:
            continue
    return (state, slots) if slots else state


#: the default state of an object: ``object.__getstate__`` where Python has it (3.11+), else
#: :func:`slot_state` (Python 3.10, which ``requires-python >= 3.10`` admits)
_object_state = getattr(object, "__getstate__", None) or slot_state


def state_slots(state) -> dict:
    """The saved fields of a default pickle / copy state (:func:`slot_state`'s
    shape: ``(dict or None, slots)``, or a bare dictionary). A class whose
    restoration must pass its constructor's judgment reads its saved fields
    here — those a pickle written by an older version lacks are simply absent
    (K-SAG F26-T fix round 8)."""
    if type(state) is tuple and len(state) == 2:
        d, slots = state
        return {**(d or {}), **(slots or {})}
    return dict(state or {})


def restore_slots(obj, state) -> None:
    """Set the saved fields of ``state`` on ``obj`` (what the default
    restoration does), for a ``__setstate__`` that then asks the class's
    constructor judgment of the restored object."""
    for name, value in state_slots(state).items():
        object.__setattr__(obj, name, value)


#: slots a restored library node may lack: the per-node cache, and a frame's index base, whose absence has a
#: declared reading (:func:`jacopy.central.objects.frame.stored_index_base`)
_MAY_BE_UNSET = frozenset({"_meta", "_index_base"})


def refuse_unsaved_fields(obj, saved) -> None:
    """Refuse a restored node whose saved state (the field names ``saved``)
    lacks a field its class declares: a pickle written by a version that did
    not record it. The field is part of the node's identity and cannot be
    guessed; unrefused, the node would fail later, inside ``hash`` or
    ``repr``, with an ``AttributeError`` that names no cause (gate r8 M-a,
    gate r9 K1). Only the NAMES are compared: no field of the node is read."""
    import copyreg

    missing = [n for n in copyreg._slotnames(type(obj)) if n not in _MAY_BE_UNSET and n not in saved]
    if missing:
        from jacopy.errors import JacoPyValueError

        raise JacoPyValueError(
            f"{type(obj).__name__}: this object was saved by an earlier version of the library, which did not record "
            f"{', '.join(missing)}; that part of its identity cannot be guessed. Build the object again with this "
            "version"
        )


class NodeMeta:
    """What the library knows of ONE node of a PURE library tree (K-SAG
    PERF-2): every node of the tree (its edges, all the way down) is of a
    library class, of honest identity, with readable edges
    (:func:`jacopy.core.trust.pure_library_tree`). Its presence in the node's
    ``_meta`` slot IS that fact; ``hash`` is the node's library hash once
    computed (``None`` before; a marker when its key holds a value the cache
    does not keep, :func:`jacopy.core.trust.hash_keepable`: hashed afresh).

    Written by the library only (:func:`jacopy.core.trust._mark_pure`, the
    honesty walk; :meth:`Expr.__hash__`), only on a node of a library class
    whose tree is pure — never on a tree holding a caller's node (invariant
    D1: a caller's class is re-asked at every read). Read only on a node of a
    library class, through the slot descriptor (no caller's code answers).
    The node is immutable, so the facts never go stale; they die with the
    node (nothing is kept alive). Never pickled or copied
    (:meth:`Expr.__getstate__`): a hash is process-local.

    ``kinds`` is the node's typing cache (K-SAG F26-T T0.2,
    :func:`jacopy.central.objects.kind.kind_of`): ``None`` or a small mapping
    from the typing context (registry identity and version, real-typing mode)
    to the answer and the reads it rests on; written and read by the typing
    only, it dies with the node and is never pickled or copied either."""

    __slots__ = ("hash", "kinds")

    def __init__(self) -> None:
        self.hash = None
        self.kinds = None


class Expr(ABC):
    """Abstract base class for all expressions.

    Subclasses are immutable. Structural equality and hashing are derived
    from the node's type together with a canonical ``_key()`` payload
    provided by each subclass.

    The one slot ``_meta`` is the library's per-node cache (:class:`NodeMeta`;
    unset until the library learns the node's tree is pure). It is not a
    field of the node: no identity, edge, pickle or copy reads it.
    """

    __slots__ = ("_meta",)

    def __reduce_ex__(self, protocol):
        return slots_reduce_ex(self, protocol)

    def __getstate__(self):
        # the default slot state without the library's per-node cache (a NodeMeta in ``_meta``):
        # a pickle or copy carries the node's fields only (K-SAG PERF-2; a caller's own ``_meta``
        # value, which is no NodeMeta, is carried as before)
        state = _object_state(self)
        if type(state) is tuple and len(state) == 2 and type(state[1]) is dict \
                and type(state[1].get("_meta")) is NodeMeta:
            slots = {k: v for k, v in state[1].items() if k != "_meta"}
            return (state[0], slots) if slots else state[0]
        return state

    def __setstate__(self, state) -> None:
        # THE restoration of a node (pickle, copy): the saved fields are set as the default restoration sets
        # them; a library node that lacks a declared field is refused by name; then the node is asked what its
        # constructor asks (:meth:`_restored`), so what a constructor refuses today a pickle does not bring in
        d, slots = state if type(state) is tuple and len(state) == 2 else (state, None)
        if d:
            self.__dict__.update(d)
        for name, value in (slots or {}).items():
            object.__setattr__(self, name, value)
        if _is_library_class(type(self)):
            refuse_unsaved_fields(self, slots or ())
        self._restored()

    def _restored(self) -> None:
        """The constructor's refusals, asked of the restored node. A class
        whose constructor refuses some arguments overrides it with the same
        judgment the constructor calls; the default asks nothing."""

    # ---- structural protocol ---------------------------------------- #

    @property
    @abstractmethod
    def children(self) -> Tuple["Expr", ...]:
        """Tuple of immediate children. Atoms return ``()``."""

    @property
    def is_atom(self) -> bool:
        return len(self.children) == 0

    def _rebuild(self, new_children: Tuple["Expr", ...]) -> "Expr":
        """Return a new node of the same type with ``new_children``.

        Default: ``type(self)(*new_children)``. Subclasses whose
        constructor signature doesn't match the children tuple (e.g.
        :class:`BracketApply`, which carries a non-Expr bracket
        reference outside its children) override this hook.
        """
        return type(self)(*new_children)

    @abstractmethod
    def _key(self) -> Any:
        """Canonical payload for equality / hashing.

        Must be hashable and structurally unique: two expressions of the
        same concrete class are equal iff their ``_key()``s are equal.
        """

    # ---- equality and hashing --------------------------------------- #

    def __eq__(self, other: object) -> bool:
        if self is other:
            return True
        if not isinstance(other, Expr):
            return NotImplemented
        t = type(self)
        if t is not type(other):
            return False
        if _HONEST_LIBRARY.get(id(t)) is not t and (_opaque_identity(self) is not None or _opaque_identity(other) is not None):
            # a caller's subclass of a concrete library class with identity reads of its own: its
            # object identity only, its ``_key`` never run (K-SAG F26 C, KC r2 S-1)
            return False
        return self._key() == other._key()

    def __hash__(self) -> int:
        t = type(self)
        if _HONEST_LIBRARY.get(id(t)) is not t:
            serial = _opaque_identity(self)
            if serial is not None:
                return hash((t.__name__, "opaque-identity", serial))
        elif _MARKED_CLASSES.get(id(t)) is t:
            # a node of a library class some node of which was marked pure: its own mark may carry
            # the hash (K-SAG PERF-2; read through the slot's descriptor, never by dispatch)
            try:
                meta = META_OF(self)
            except AttributeError:
                meta = None
            if type(meta) is NodeMeta:
                h = meta.hash
                if h is None:
                    key = self._key()
                    h = hash((t.__name__, key))
                    meta.hash = h if _hash_keepable(self, key) else _NOT_KEPT
                    return h
                if h is not _NOT_KEPT:
                    return h
        return hash((t.__name__, self._key()))

    # ---- traversal -------------------------------------------------- #

    def walk(self) -> Iterator["Expr"]:
        """Pre-order traversal yielding ``self`` followed by descendants
        through ``children`` only. :func:`jacopy.core.traverse.iter_nodes`
        also descends into the ``rewritable_slots`` of operator atoms."""
        yield self
        for child in self.children:
            yield from child.walk()

    def find(self, predicate) -> Iterator["Expr"]:
        """Yield descendants (including self) satisfying ``predicate``."""
        for node in self.walk():
            if predicate(node):
                yield node

    def replace_at(self, path: Tuple[int, ...], new: "Expr") -> "Expr":
        """Return a new tree with ``new`` spliced at ``path``.

        ``path`` is a tuple of child indices, ``(1, 0)`` means "the
        first child of the second child". An empty path replaces the
        root. Rebuilding uses the raw constructor (no smart-ctor
        flattening), so the surrounding shape is preserved exactly.
        """
        if not isinstance(new, Expr):
            raise TypeError("replace_at: `new` must be an Expr")
        if not path:
            return new
        if self.is_atom:
            raise IndexError("replace_at: cannot descend into an atom")
        idx = path[0]
        children_list = list(self.children)
        if idx < 0 or idx >= len(children_list):
            raise IndexError(
                f"replace_at: index {idx} out of range for "
                f"{type(self).__name__} with {len(children_list)} children"
            )
        children_list[idx] = children_list[idx].replace_at(path[1:], new)
        from jacopy.core.fields import library_rebuild

        return library_rebuild(self, tuple(children_list))

    def clone(self) -> "Expr":
        """Return ``self``.

        :class:`Expr` instances are immutable, so structural sharing is
        always safe. ``clone()`` exists for API symmetry with mutable
        tree libraries; it does not copy.
        """
        return self

    # ---- bound-variable substitution -------------------------------- #

    def substitute_atom(self, dummy: "Expr", target: "Expr") -> "Expr":
        """Return ``self`` with every occurrence of ``dummy`` replaced by ``target``.

        ``dummy`` must be an :class:`Atom`. The default implementation
        does the obvious top-level match, then recurses through every
        edge (:func:`jacopy.core.fields.edges`: children and
        ``rewritable_slots``, for every node). Atoms that hide a sub-atom inside a private
        slot (e.g. a frame vector field carrying a ``FrameIndex``)
        override this method to expose that hidden state for
        substitution. Binders that introduce their own dummy (notably
        :class:`~jacopy.core.indexed_sum.IndexedSum`) override to
        respect shadowing.
        """
        if self == dummy:
            return target
        # every EDGE of the node field contract (children and slots of
        # atoms and compound nodes alike; K1-16): a metric inside a
        # Hodge star is substituted like the form it stars; an occurrence
        # OUTSIDE the edges (a structure reference) is refused by THE
        # policy of jacopy.core.binding, as under a binder (K-SAG F25G3
        # K4X-B K-4) — never a silent no-op
        from jacopy.core.binding import refuse_unreachable
        from jacopy.core.fields import edges, rebuild

        refuse_unreachable(self, dummy)

        own = edges(self)
        if not own:
            return self
        new = tuple(e.substitute_atom(dummy, target) for e in own)
        if all(a is b for a, b in zip(new, own)):
            return self
        return rebuild(self, new)

    # ---- operator overloading --------------------------------------- #

    def __add__(self, other):
        return Sum.make(self, _wrap(other))

    def __radd__(self, other):
        return Sum.make(_wrap(other), self)

    def __sub__(self, other):
        return Sum.make(self, Neg.make(_wrap(other)))

    def __rsub__(self, other):
        return Sum.make(_wrap(other), Neg.make(self))

    def __neg__(self):
        return Neg.make(self)

    def __pos__(self):
        return self

    def __mul__(self, other):
        return Product.make(self, _wrap(other))

    def __rmul__(self, other):
        return Product.make(_wrap(other), self)

    def __pow__(self, other):
        return Power(self, _wrap(other))

    # ---- repr -------------------------------------------------------- #

    def __repr__(self) -> str:
        return self._repr_inner()

    @abstractmethod
    def _repr_inner(self) -> str: ...


# --------------------------------------------------------------------- #
# Coercion helper                                                       #
# --------------------------------------------------------------------- #


def _wrap(value: object) -> "Expr":
    """Coerce a Python number into an :class:`Expr`.

    ``bool`` is rejected deliberately, ``True + Symbol("x")`` almost
    always reflects a bug, not a genuine arithmetic operation.
    """
    if isinstance(value, Expr):
        return value
    if isinstance(value, bool):
        raise TypeError("Cannot coerce bool to Expr")
    if isinstance(value, int):
        return Integer(value)
    if isinstance(value, numbers.Rational):
        return Rational(value.numerator, value.denominator)
    raise TypeError(
        f"Cannot coerce object of type {type(value).__name__!r} to Expr"
    )


def _library_instance(x, cls) -> bool:
    """:func:`jacopy.core.trust.library_instance` (imported on first use: the
    trust module reads this one's classes)."""
    global _LIBRARY_INSTANCE
    if _LIBRARY_INSTANCE is None:
        from jacopy.core.trust import library_instance

        _LIBRARY_INSTANCE = library_instance
    return _LIBRARY_INSTANCE(x, cls)


_LIBRARY_INSTANCE = None


def _opaque_identity(x):
    """:func:`jacopy.core.trust.opaque_identity` (imported on first use)."""
    global _OPAQUE_IDENTITY
    if _OPAQUE_IDENTITY is None:
        from jacopy.core.trust import opaque_identity

        _OPAQUE_IDENTITY = opaque_identity
    return _OPAQUE_IDENTITY(x)


_OPAQUE_IDENTITY = None
#: the ``_meta`` slot's own descriptor (``__get__(node)``): the library's per-node cache read without
#: attribute dispatch (a caller's class cannot answer it; raises ``AttributeError`` when unset)
META_OF = Expr._meta.__get__
#: THE trust module's table of library classes known honest (``id(class) -> class``; the same dict
#: object, filled there): the fast path of ``==`` / ``hash``
from jacopy.core.trust import _HONEST_LIBRARY, _MARKED_CLASSES, _NODE_META, hash_keepable as _hash_keepable  # noqa: E402,E501
from jacopy.core.trust import is_library_class as _is_library_class  # noqa: E402

_NODE_META[0] = NodeMeta  # the class of the pure-tree mark the trust module writes and reads (PERF-2)
#: ``NodeMeta.hash`` of a marked node whose key holds a value the hash cache does not keep
_NOT_KEPT = object()


def library_numeral(x) -> bool:
    """THE question every numeral VALUE read asks first (K-SAG F26 C, KC r3
    M-2: one policy, one helper): is ``x`` the library's own numeral — an
    :class:`Integer` or :class:`Rational` exactly? A caller's subclass
    (``class MyInt(Integer)``) is never read as a number on any path, its 0
    and 1 included (``MyInt(0)·f``, ``MyInt(1)·f``, ``MyInt(0) + f`` keep the
    caller's node): it is an opaque operand, identified by its structure
    (``MyInt(2) − MyInt(2) = 0``), its value never folded, dropped or
    absorbed. A rewrite reads a numeral's value only after this answers yes
    (ratchet: tests/test_contract_caller_identity_reads.py)."""
    t = type(x)
    return t is Integer or t is Rational


def _is_integer_value(expr: "Expr", value: int) -> bool:
    return type(expr) is Integer and expr.value == value  # library_numeral, the Integer half


# --------------------------------------------------------------------- #
# Atoms                                                                 #
# --------------------------------------------------------------------- #


class Atom(Expr):
    """An expression with no children."""

    __slots__ = ()

    @property
    def children(self) -> Tuple["Expr", ...]:
        return ()


class Symbol(Atom):
    """A named symbolic variable, e.g. ``Symbol("X")``."""

    __slots__ = ("_name",)

    def __init__(self, name: str):
        if not isinstance(name, str):
            raise TypeError("Symbol name must be a str")
        if not name:
            raise ValueError("Symbol name must be non-empty")
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    def _key(self) -> Any:
        return self._name

    def _repr_inner(self) -> str:
        return self._name


def _exact_int(value, what: str) -> int:
    """``value`` as an exact Python int when it is an exactly integral
    number — an integer type (``__index__``), an integral float, a
    ``numbers.Rational`` with denominator 1 (``Fraction(4, 2)``), a finite
    integral ``Decimal`` — read by EXACT conversion (the builtin types'
    own methods, never a subclass's). Anything non-integral is REFUSED,
    never truncated (reviews K-64, K-71)."""
    import decimal
    import numbers
    import operator

    from jacopy.errors import JacoPyTypeError, JacoPyValueError

    if isinstance(value, bool):
        # a bool is a truth value, not a number literal (K1-13)
        raise JacoPyTypeError(f"{what} needs an integer, got bool")
    if isinstance(value, int):
        return int.__index__(value)  # the int's own value (a subclass cannot answer instead)
    if isinstance(value, float):
        f = float.__float__(value)  # the float's own value
        if f == f and f not in (float("inf"), float("-inf")) and float.is_integer(f):
            return int(f)
        raise JacoPyValueError(f"{what} needs an integer, got {value!r} (not truncated)")
    if isinstance(value, decimal.Decimal):
        d = decimal.Decimal(value)  # an exact copy as the library Decimal
        if d.is_finite() and d == d.to_integral_value():
            return int(d)
        raise JacoPyValueError(f"{what} needs an integer, got {value!r} (not truncated)")
    if isinstance(value, numbers.Rational):
        num, den = _exact_int(value.numerator, what), _exact_int(value.denominator, what)
        if den != 0 and num % den == 0:
            return num // den
        raise JacoPyValueError(f"{what} needs an integer, got {value!r} (not truncated)")
    try:
        idx = operator.index(value)
    except TypeError:
        idx = None
    if idx is not None:
        return int.__index__(idx)
    if isinstance(value, (complex, numbers.Number)) or hasattr(value, "__float__"):
        raise JacoPyValueError(f"{what} needs an integer, got {value!r} (not truncated)")
    raise JacoPyTypeError(f"{what} needs an integer, got {type(value).__name__}")


class Integer(Atom):
    """Integer literal.

    Values ``-1``, ``0``, ``1`` are cached as singletons so that
    structural equality with common sentinels is cheap and references
    like :data:`Zero` and :data:`One` compare identical under ``is``.
    """

    __slots__ = ("_value",)

    _cache: "dict[int, Integer]" = {}

    def __new__(cls, value: int):
        v = _exact_int(value, "Integer")
        # the singleton cache is the LIBRARY numeral's: a caller's subclass always builds its own
        # node (never the library's 1, never a cached caller node; K-SAG F26 C, KC r2 K-7)
        library = cls is Integer
        if library:
            cached = Integer._cache.get(v)
            if cached is not None:
                return cached
        inst = super().__new__(cls)
        inst._value = v
        if library and v in (-1, 0, 1):
            Integer._cache[v] = inst
        return inst

    def __init__(self, value: int):
        # All state assigned in __new__; avoid clobbering cached instances.
        pass

    def __reduce__(self):
        # rebuilt through __new__ (the default slot-state protocol calls
        # __new__ without the value); keeps the -1/0/1 singletons
        return (type(self), (self._value,))

    @property
    def value(self) -> int:
        return self._value

    def _key(self) -> Any:
        return self._value

    def _repr_inner(self) -> str:
        return str(self._value)


class Rational(Atom):
    """A rational number ``p/q`` in lowest terms with ``q > 0``.

    Automatically collapses to :class:`Integer` when the denominator is
    one after reduction.
    """

    __slots__ = ("_p", "_q")

    def __new__(cls, p: int, q: int = 1):
        p_i, q_i = _exact_int(p, "Rational numerator"), _exact_int(q, "Rational denominator")
        if q_i == 0:
            raise ZeroDivisionError("Rational denominator cannot be zero")
        if q_i < 0:
            p_i, q_i = -p_i, -q_i
        g = _gcd(abs(p_i), q_i)
        if g:
            p_i //= g
            q_i //= g
        if q_i == 1 and cls is Rational:
            return Integer(p_i)  # the library's collapse; a caller's subclass keeps its class (KC r2 K-7)
        inst = super().__new__(cls)
        inst._p = p_i
        inst._q = q_i
        return inst

    def __init__(self, p: int, q: int = 1):
        pass

    def __reduce__(self):
        return (type(self), (self._p, self._q))

    @property
    def p(self) -> int:
        return self._p

    @property
    def q(self) -> int:
        return self._q

    def _key(self) -> Any:
        return (self._p, self._q)

    def _repr_inner(self) -> str:
        return f"{self._p}/{self._q}"


# --------------------------------------------------------------------- #
# Compound expressions                                                  #
# --------------------------------------------------------------------- #


class Neg(Expr):
    """Unary negation ``-x``.

    Kept as a first-class node rather than ``-1 * x`` so that the sign
    is easy to pattern-match against later, many rewrite rules and
    proof-display routines care about whether a term is negated.
    """

    __slots__ = ("_arg",)

    def __init__(self, arg: Expr):
        if not isinstance(arg, Expr):
            raise TypeError("Neg argument must be an Expr")
        self._arg = arg

    @property
    def arg(self) -> Expr:
        return self._arg

    @classmethod
    def make(cls, arg: Expr) -> Expr:
        """Smart constructor: the negation of a numeral literal is the
        signed literal (``-Integer(3)`` is ``Integer(-3)``, ``-0`` is
        ``0``), so ``x - 0`` drops the zero; any other argument gets a
        ``Neg`` node (the raw constructor stays a first-class node for
        rules). K1-13."""
        if not isinstance(arg, Expr):
            raise TypeError("Neg argument must be an Expr")
        if type(arg) is Integer:
            return Integer(-arg.value)
        if type(arg) is Rational:
            return Rational(-arg.p, arg.q)
        return cls(arg)

    @property
    def children(self) -> Tuple[Expr, ...]:
        return (self._arg,)

    def _key(self) -> Any:
        return self._arg

    def _repr_inner(self) -> str:
        inner = self._arg._repr_inner()
        # Avoid "--x" surfacing in output; the algorithm layer will
        # ultimately normalise double negations.
        return f"(-{inner})"


class Sum(Expr):
    """n-ary sum. Order of children is preserved as given."""

    __slots__ = ("_children",)

    def __init__(self, *children: Expr):
        for c in children:
            if not isinstance(c, Expr):
                raise TypeError("Sum children must be Expr")
        self._children = tuple(children)

    @property
    def children(self) -> Tuple[Expr, ...]:
        return self._children

    @classmethod
    def make(cls, *args: Expr) -> Expr:
        """Smart constructor.

        Flattens nested sums (associativity), drops integer zeros, and
        collapses trivial cases (no terms -> ``0``; one term -> that
        term). No commutative reordering or like-term collection, that
        belongs to the algorithms layer.
        """
        flat: list[Expr] = []
        for a in args:
            if _library_instance(a, Sum):  # a caller's subclass is one term, never flattened (K-SAG F26 C)
                flat.extend(a._children)
            else:
                flat.append(a)
        flat = [x for x in flat if not _is_integer_value(x, 0)]
        if not flat:
            return Zero
        if len(flat) == 1:
            return flat[0]
        return cls(*flat)

    def _key(self) -> Any:
        return self._children

    def _repr_inner(self) -> str:
        return "(" + " + ".join(c._repr_inner() for c in self._children) + ")"


class Product(Expr):
    """n-ary product. Non-commutative by default.

    Commutativity, anti-commutativity and graded (Koszul) signs live
    in :mod:`jacopy.algorithms.sort_product`; this class only stores
    the ordered tuple of factors.
    """

    __slots__ = ("_children",)

    def __init__(self, *children: Expr):
        for c in children:
            if not isinstance(c, Expr):
                raise TypeError("Product children must be Expr")
        self._children = tuple(children)

    @property
    def children(self) -> Tuple[Expr, ...]:
        return self._children

    @classmethod
    def make(cls, *args: Expr) -> Expr:
        """Smart constructor.

        Flattens nested products, drops integer ones, and collapses
        trivial cases. Preserves factor order. A zero factor is kept as the
        leading ``0`` of ``0·(the other factors)``: whether that is the
        zero (the factors defined and typed) is THE typed zero judgment's
        decision, made where the registry is known
        (``algorithms.simplify.absorb_zero_products``); a product of
        numerals only is ``0``.
        """
        flat: list[Expr] = []
        for a in args:
            if _library_instance(a, Product):  # a caller's subclass is one factor, never flattened (K-SAG F26 C)
                flat.extend(a._children)
            else:
                flat.append(a)
        if any(_is_integer_value(x, 0) for x in flat):
            rest = [x for x in flat if not _is_integer_value(x, 0) and not _is_integer_value(x, 1)]
            if not rest or all(library_numeral(x) for x in rest):
                return Zero
            return cls(Zero, *rest)
        flat = [x for x in flat if not _is_integer_value(x, 1)]
        if not flat:
            return One
        if len(flat) == 1:
            return flat[0]
        return cls(*flat)

    def _key(self) -> Any:
        return self._children

    def _repr_inner(self) -> str:
        return "(" + " * ".join(c._repr_inner() for c in self._children) + ")"


class FactorContext:
    """The ORDERED rest of a product around one marked factor: ``c₁·…·cₖ``
    before it and ``d₁·…·dₘ`` after it.

    Two terms ``c·x·d`` and ``c·y·d`` with the SAME context collect as
    ``c·(x + y)·d`` (distributivity, valid in any ring). A
    :class:`Product` is non-commutative and its graded (Koszul) signs
    live in :mod:`jacopy.algorithms.sort_product`, so a context is never
    a multiset of factors: ``h·k·[a,b]`` and ``k·h·[b,a]`` do not share
    one (for 1-forms ``k·h = −h·k``). A rule that collects two terms
    compares their contexts with ``==`` and puts the collected factor
    back at the SAME position (:meth:`fill`)."""

    __slots__ = ("before", "after")

    def __init__(self, before: Tuple["Expr", ...] = (), after: Tuple["Expr", ...] = ()) -> None:
        self.before = tuple(before)
        self.after = tuple(after)

    @classmethod
    def around(cls, factors, k: int) -> "FactorContext":
        """The context of ``factors[k]`` in the ordered ``factors``."""
        factors = tuple(factors)
        return cls(factors[:k], factors[k + 1:])

    @property
    def empty(self) -> bool:
        return not self.before and not self.after

    @property
    def factors(self) -> Tuple["Expr", ...]:
        """Every context factor, in order (the marked position removed)."""
        return self.before + self.after

    def fill(self, x: "Expr") -> "Expr":
        """``c·x·d`` with ``x`` at the marked position (a Product ``x`` is
        spliced in, keeping the order)."""
        if self.empty:
            return x
        inner = x.children if isinstance(x, Product) else (x,)
        return Product(*self.before, *inner, *self.after)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, FactorContext):
            return NotImplemented
        return self.before == other.before and self.after == other.after

    def __hash__(self) -> int:
        return hash((FactorContext, self.before, self.after))

    def __repr__(self) -> str:
        return f"FactorContext(before={self.before!r}, after={self.after!r})"


#: the largest natural exponent :meth:`Power.natural_expansion` expands into a product (the size budget)
NATURAL_EXPANSION_LIMIT = 4096


class Power(Expr):
    """Exponentiation ``base ** exp``.

    No evaluation is performed; even ``Power(One, anything)`` is
    preserved. Later passes may rewrite trivial powers.
    """

    __slots__ = ("_base", "_exp")

    def __init__(self, base: Expr, exp: Expr):
        if not isinstance(base, Expr) or not isinstance(exp, Expr):
            raise TypeError("Power operands must be Expr")
        self._base = base
        self._exp = exp

    @property
    def base(self) -> Expr:
        return self._base

    @property
    def exp(self) -> Expr:
        return self._exp

    @property
    def children(self) -> Tuple[Expr, ...]:
        return (self._base, self._exp)

    def natural_expansion(self) -> "Expr | None":
        """THE definition of a natural power: ``b**n`` for a natural
        number literal ``n`` IS the ``n``-fold product ``b·…·b``
        (``b**0 = 1`` for a defined ``b`` — ``None`` for an undefined one —,
        ``b**1 = b``); ``None`` for any other exponent.
        Every degree / kind / Leibniz law of :class:`Power` is read off
        this expansion (K1-8), so no dispatch table re-decides it."""
        v = self.exponent_value()  # THE numeral reading (Neg(Neg(2)) is 2)
        if v is None or v.denominator != 1 or v < 0:
            return None
        n = int(v)
        if n == 0:
            # b**0 = 1 only for a DEFINED base (THE definedness judgment,
            # which sits above core: ``(0^(−1))**0`` is not 1, K-SAG F25)
            from jacopy.proof.kernel.extensionality import is_defined  # noqa: WPS433

            return One if is_defined(self._base) else None
        if n == 1:
            return self._base
        if n > NATURAL_EXPANSION_LIMIT:
            # THE size budget of a natural power (K-SAG F25-6 pilot P1 correction round 2, KP K-r1): the
            # n-fold product of 2^(2^20) factors is no object the library builds; a named error, never an
            # OverflowError / MemoryError out of a prove entry (the gate reports a library error as RESIDUAL)
            from jacopy.errors import JacoPyValueError  # noqa: WPS433

            raise JacoPyValueError(f"a natural power with exponent {n} exceeds the expansion budget "
                                   f"({NATURAL_EXPANSION_LIMIT} factors)")
        return Product(*([self._base] * n))

    def exponent_class(self) -> str:
        """THE domain class of the exponent: what the power is defined on, for
        a SCALAR base (a function or an ℝ-constant; a non-natural power of any
        other value is no object — :func:`~jacopy.central.objects.kind.kind_of`).

        * ``"natural"`` — a numeral ``n ≥ 1``: the ``n``-fold product, defined
          wherever the product is;
        * ``"zero"`` — the numeral 0: ``b^0 = 1`` (``0^0 = 1``);
        * ``"negative"`` — a negative integer: defined for ``b ≠ 0``;
        * ``"root"`` — a positive non-integer rational ``p/q``: a real root,
          defined for ``b ≥ 0`` (``0^(p/q) = 0``);
        * ``"negative_root"`` — a negative non-integer rational: defined for
          ``b > 0``;
        * ``"irrational"`` — a closed numeral with no exact value
          (``2^(1/2)``): a real power whose sign the reading does not
          decide, defined for ``b > 0`` like a symbolic one (named apart so
          that no text calls a numeral "symbolic");
        * ``"undefined"`` — a closed numeral with no value (``0^(−1)`` as an
          exponent): the power is undefined whatever the base;
        * ``"symbolic"`` — an exponent holding a symbol: a real power, defined
          for ``b > 0`` (``0^e`` only for ``e > 0``).

        One reading for the typing, the definedness judgment and the gate's
        recorded condition; a numeral exponent is read by its VALUE
        (:meth:`exponent_value`: ``Neg(1)``, ``Sum(1, −2)``, ``Product(−1, 1)``
        are ``−1``, never "symbolic"; "symbolic" is THE reading's word for a
        symbol, :mod:`jacopy.core.numeral`)."""
        from jacopy.core.numeral import numeral_value  # noqa: WPS433 - the reader imports this module

        r = numeral_value(self._exp)
        if r.kind == "symbolic":
            return "symbolic"
        if r.kind == "undefined":
            return "undefined"
        if r.kind == "unevaluated":
            # an irrational numeral, or a caller's numeral node the library does
            # not read: a real power the reading cannot place
            return "irrational"
        v = r.value
        if v.denominator == 1:
            if v >= 1:
                return "natural"
            return "zero" if v == 0 else "negative"
        return "root" if v > 0 else "negative_root"

    def exponent_value(self):
        """The exponent as a :class:`fractions.Fraction` when it is a closed
        numeral with an exact value (THE numeral reading,
        :func:`jacopy.core.numeral.numeral_value`: an Integer, a Rational, a
        negation, a numeral sum / product / power of them), else ``None``."""
        from jacopy.core.numeral import numeral_value  # noqa: WPS433 - the reader imports this module

        r = numeral_value(self._exp)
        return r.value if r.kind == "exact" else None

    def _key(self) -> Any:
        return (self._base, self._exp)

    def _repr_inner(self) -> str:
        return f"({self._base._repr_inner()}**{self._exp._repr_inner()})"


# --------------------------------------------------------------------- #
# Convenience singletons                                                #
# --------------------------------------------------------------------- #

Zero: Integer = Integer(0)
One: Integer = Integer(1)
NegOne: Integer = Integer(-1)
