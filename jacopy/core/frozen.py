"""Read-only builtin containers: the values a constructed rule's public
containers become (``jacopy.proof.expansion``, round 12).

``FrozenList``, ``FrozenDict`` and ``FrozenSet`` subclass ``list``, ``dict``
and ``set``, so every READ behaves as before: ``==`` with a plain container,
``isinstance(x, list)``, iteration, ``x + [y]`` / ``x | {y}`` (which return
plain, editable containers). Every mutator raises
:class:`~jacopy.errors.JacoPyAttributeError` naming the freeze.

Copy semantics: ``copy.copy`` returns the container itself (it is
immutable, like a ``tuple``); ``copy.deepcopy`` returns a NEW frozen
container of the same type holding deep copies of the items (a mutable
user object inside is not shared); pickling round-trips to the frozen type
(a self-containing ``FrozenList`` / ``FrozenDict`` too).
``.copy()``, ``list(x)``, ``dict(x)``, ``set(x)`` give a plain, editable copy.

They remain instances of ``collections.abc.MutableSequence`` /
``MutableMapping`` / ``MutableSet``: those ABCs register the builtin types,
so a subclass cannot leave them without ceasing to be a ``list`` / ``dict``
/ ``set`` — keeping ``isinstance`` of the builtin was the point. The base
methods called unbound (``list.append(x, …)``) bypass the refusal: that is
deliberate tampering, outside the threat model."""

from __future__ import annotations

__all__ = ["FrozenDict", "FrozenList", "FrozenSet", "is_frozen_container"]


def _refuse(self, *args, **kwargs):
    from jacopy.errors import JacoPyAttributeError

    raise JacoPyAttributeError(
        f"{type(self).__name__}: a constructed rule's public containers are frozen at construction "
        "(build the value in the constructor, or keep mutable state in a private '_' field)"
    )


def _fill_list(obj, items):
    list.extend(obj, items)
    object.__setattr__(obj, "_sealed", True)


def _fill_dict(obj, items):
    dict.update(obj, items)
    object.__setattr__(obj, "_sealed", True)


def _fill_set(obj, items):
    set.update(obj, items)
    object.__setattr__(obj, "_sealed", True)


def _empty(cls):
    obj = cls.__new__(cls)
    object.__setattr__(obj, "_sealed", False)
    return obj


class _Frozen:
    __slots__ = ()

    def __init__(self, *args, **kwargs):
        # the first __init__ fills the container; a second one is a mutation
        if getattr(self, "_sealed", False):
            _refuse(self)
        self._base.__init__(self, *args, **kwargs)
        object.__setattr__(self, "_sealed", True)

    def __setattr__(self, name, value):
        _refuse(self)

    def __delattr__(self, name):
        _refuse(self)  # gate 2 round 13 X-7: ``del x._sealed`` would reopen __init__

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        # a NEW frozen container of deep-copied items (memoized first, so a
        # self-containing container deep-copies to a self-containing copy)
        new = _empty(type(self))
        memo[id(self)] = new
        self._fill(new, self._deep_items(memo))
        return new

    def __reduce_ex__(self, protocol):
        # built empty, memoized, then filled by the state setter: pickle's
        # memo resolves a container that contains itself
        return (_empty, (type(self),), self._state(), None, None, type(self)._setter)


class FrozenList(_Frozen, list):
    """A ``list`` whose mutators are refused (see the module docstring)."""

    __slots__ = ("_sealed",)
    _base = list

    append = extend = insert = pop = remove = clear = sort = reverse = _refuse
    __setitem__ = __delitem__ = __iadd__ = __imul__ = _refuse

    def _state(self):
        return list(list.__iter__(self))

    @staticmethod
    def _setter(obj, items):
        _fill_list(obj, items)

    @staticmethod
    def _fill(obj, items):
        _fill_list(obj, items)

    def _deep_items(self, memo):
        import copy

        return [copy.deepcopy(v, memo) for v in list.__iter__(self)]


class FrozenSet(_Frozen, set):
    """A ``set`` whose mutators are refused (see the module docstring)."""

    __slots__ = ("_sealed",)
    _base = set

    add = discard = remove = pop = clear = update = _refuse
    intersection_update = difference_update = symmetric_difference_update = _refuse
    __ior__ = __iand__ = __isub__ = __ixor__ = _refuse

    def _state(self):
        return list(set.__iter__(self))

    @staticmethod
    def _setter(obj, items):
        _fill_set(obj, items)

    @staticmethod
    def _fill(obj, items):
        _fill_set(obj, items)

    def _deep_items(self, memo):
        import copy

        return [copy.deepcopy(v, memo) for v in set.__iter__(self)]


class FrozenDict(_Frozen, dict):
    """A ``dict`` whose mutators are refused (see the module docstring)."""

    __slots__ = ("_sealed",)
    _base = dict

    __setitem__ = __delitem__ = __ior__ = _refuse
    clear = pop = popitem = setdefault = update = _refuse

    @classmethod
    def fromkeys(cls, iterable, value=None):
        return cls(dict.fromkeys(iterable, value))

    def _state(self):
        return list(dict.items(self))

    @staticmethod
    def _setter(obj, items):
        _fill_dict(obj, items)

    @staticmethod
    def _fill(obj, items):
        _fill_dict(obj, items)

    def _deep_items(self, memo):
        import copy

        return [(copy.deepcopy(k, memo), copy.deepcopy(v, memo)) for k, v in dict.items(self)]


_FROZEN_TYPES = (FrozenList, FrozenDict, FrozenSet)


def is_frozen_container(v) -> bool:
    """``v`` is exactly one of the library's frozen containers."""
    return type(v) in _FROZEN_TYPES
