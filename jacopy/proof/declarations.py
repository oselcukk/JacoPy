"""
THE declaration licence: an assumption is usable only where its owner
declares it.

The single source of "X is declared on S" is the structure object
``S`` itself — its ``declarations`` set, filled by ``declare=(...)`` at
construction or by ``S.with_declarations(...)``. Nothing else
licenses an assumption: no engine or prover keyword, no rule object on
its own say-so, no free-text ``from_axioms``.

The contract:

* An ASSUMPTION rule (``role == "assumption"``) is a
  :class:`DeclaredRule`: it names its licence — a declaration key of
  its ``owner`` — in the class attribute :attr:`DeclaredRule.licence`
  (plus :meth:`DeclaredRule.licence_args` for parametric declarations
  such as ``("r-closure", R)``). Constructing one for an owner that
  does not declare the licence raises
  :class:`~jacopy.errors.MissingDeclarationError`; the engine checks
  again (:func:`assert_licensed`) when a rule is registered AND every
  time it fires (``ExpansionEngine._fire``, the one firing gate), so a
  rule whose owner was swapped — or whose parameters changed — after
  construction never fires unlicensed. (Recording the licence on the
  produced step, for the result's requirements, is the classifier's
  job in the proof layer's migration.)
* A structure's ``declarations`` must be a ``frozenset`` (an immutable
  record): a mutable set could change under a registered rule.
* Declaration keys match by TYPE and value: ``("r-closure", True)``
  does not license ``("r-closure", 1)``.
* A consumer that needs declarations (a prover, an engine builder)
  calls :func:`require_declarations` — the ONE "declaration required"
  check, with one error and one message.
* A USER-SPECIFIC property that no structure declares is an
  :class:`~jacopy.proof.expansion.ExplicitAssumption`: licensed by the
  caller's own statement, reported as such (:class:`ExplicitLicence`),
  never as a declaration of the owner it names.

:func:`licence_of` classifies any rule: a :class:`Licence` (declared on
an owner), an :class:`ExplicitLicence` (the caller's assumption), or
``None`` (a definition — or a legacy assumption rule that does not yet
follow the contract; :func:`unlicensed_assumption_classes` lists those
for the migration gate).
"""

from __future__ import annotations

from abc import ABCMeta
from typing import Any, FrozenSet, Iterable, List, Optional, Tuple

from jacopy.errors import JacoPyAttributeError, JacoPyTypeError, MissingDeclarationError, UnknownDeclarationError
from jacopy.proof.expansion import Definition, ExplicitAssumption

#: Class attribute a declaring structure MAY expose: the keys it knows.
#: When present, a key outside it is a typo, refused with
#: :class:`~jacopy.errors.UnknownDeclarationError` (never a silent "not
#: declared").
VOCABULARY_ATTR = "DECLARATION_VOCABULARY"


# --------------------------------------------------------------------- #
# Reading a structure's declarations                                    #
# --------------------------------------------------------------------- #


def declarations_of(owner) -> FrozenSet[Any]:
    """The declaration set of a structure (its ``declarations``)."""
    if owner is None:
        raise JacoPyTypeError("declarations are read off a structure; got None")
    decl = getattr(owner, "declarations", None)
    if decl is None:
        raise JacoPyTypeError(
            f"{type(owner).__name__} carries no declaration set; only a structure "
            "with `declarations` (declare=(...) / with_declarations) can license assumptions"
        )
    if type(decl) is not frozenset:
        raise JacoPyTypeError(
            f"{type(owner).__name__}.declarations must be a frozenset (an immutable record), "
            f"got {type(decl).__name__}"
        )
    return decl


def _typed(flag) -> Any:
    """A declaration key compared by type AND value (``True`` ≠ ``1``)."""
    if isinstance(flag, tuple):
        return ("tuple", tuple(_typed(x) for x in flag))
    return (type(flag), flag)


def vocabulary_of(owner) -> Optional[Tuple[Any, ...]]:
    """The structure's declaration vocabulary, when its class gives one."""
    vocab = getattr(type(owner), VOCABULARY_ATTR, None)
    return tuple(vocab) if vocab is not None else None


def _flag_name(flag) -> Any:
    return flag[0] if isinstance(flag, tuple) and flag else flag


def _check_vocabulary(owner, flags: Iterable[Any]) -> None:
    vocab = vocabulary_of(owner)
    if vocab is None:
        return
    bad = [f for f in flags if _flag_name(f) not in vocab]
    if bad:
        raise UnknownDeclarationError(
            f"{owner!r} has no declaration {bad[0]!r}; its vocabulary is {list(vocab)}"
        )


def declares(owner, flag) -> bool:
    """Does ``owner`` declare ``flag``? (The one question.)"""
    _check_vocabulary(owner, (flag,))
    want = _typed(flag)
    return any(_typed(d) == want for d in declarations_of(owner))


def missing_declarations(owner, *flags) -> Tuple[Any, ...]:
    """The ``flags`` ``owner`` does not declare, in the order asked."""
    _check_vocabulary(owner, flags)
    have = {_typed(d) for d in declarations_of(owner)}
    out: List[Any] = []
    seen = set()
    for f in flags:
        t = _typed(f)
        if t not in have and t not in seen:
            seen.add(t)
            out.append(f)
    return tuple(out)


def _fmt_flags(flags) -> str:
    return ", ".join(repr(f) for f in flags)


def require_declarations(owner, *flags, what: str) -> None:
    """Raise :class:`~jacopy.errors.MissingDeclarationError` unless
    ``owner`` declares every flag. ``what`` names the consumer (a
    theorem, rule or engine) for the message."""
    if not isinstance(what, str) or not what:
        raise JacoPyTypeError("require_declarations needs `what` (the consumer's name)")
    missing = missing_declarations(owner, *flags)
    if not missing:
        return
    have = sorted(declarations_of(owner), key=repr)
    raise MissingDeclarationError(
        f"{what} needs the declaration(s) {_fmt_flags(missing)} on {owner!r}, which declares "
        f"{have if have else 'nothing'}. Declarations live on the structure: build it with "
        f"declare=({_fmt_flags(missing)},) or use .with_declarations({_fmt_flags(missing)}).",
        owner=owner,
        missing=missing,
        what=what,
    )


# --------------------------------------------------------------------- #
# Licences                                                              #
# --------------------------------------------------------------------- #


class Licence:
    """An assumption licensed by ``owner``'s declaration ``flag``."""

    __slots__ = ("owner", "flag")

    def __init__(self, owner, flag) -> None:
        if owner is None:
            raise JacoPyTypeError("a Licence needs its owner structure")
        object.__setattr__(self, "owner", owner)
        object.__setattr__(self, "flag", flag)

    def __setattr__(self, name, value):  # pragma: no cover - immutability guard
        raise JacoPyAttributeError("Licence is immutable")

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Licence):
            return NotImplemented
        return _typed(self.flag) == _typed(other.flag) and (self.owner is other.owner or self.owner == other.owner)

    def __hash__(self) -> int:
        from jacopy.proof.ownership import owner_name

        return hash(("Licence", owner_name(self.owner), self.flag))

    def holds(self) -> bool:
        """Does the owner (still) declare the flag?"""
        return declares(self.owner, self.flag)

    def describe(self) -> str:
        from jacopy.proof.ownership import owner_name

        return f"declared {self.flag!r} of {owner_name(self.owner)}"

    def __repr__(self) -> str:
        return f"Licence({self.owner!r}, {self.flag!r})"


class ExplicitLicence:
    """An assumption the CALLER stated for one instance
    (:class:`~jacopy.proof.expansion.ExplicitAssumption`). Reported as
    the caller's, even when the rule names an owner."""

    __slots__ = ("statement",)

    def __init__(self, statement: str) -> None:
        object.__setattr__(self, "statement", statement)

    def __setattr__(self, name, value):  # pragma: no cover - immutability guard
        raise JacoPyAttributeError("ExplicitLicence is immutable")

    def __eq__(self, other: object) -> bool:
        return isinstance(other, ExplicitLicence) and self.statement == other.statement

    def __hash__(self) -> int:
        return hash(("ExplicitLicence", self.statement))

    def holds(self) -> bool:
        return True

    def describe(self) -> str:
        return f"explicit assumption (stated by the caller): {self.statement}"

    def __repr__(self) -> str:
        return f"ExplicitLicence({self.statement!r})"


class _LicensedMeta(ABCMeta):
    """Checks the licence after the WHOLE constructor chain has run
    (subclasses set ``owner`` in their own ``__init__``)."""

    def __call__(cls, *args, **kwargs):
        obj = super().__call__(*args, **kwargs)
        assert_licensed(obj)
        return obj


class DeclaredRule(Definition, metaclass=_LicensedMeta):
    """Base of every assumption rule licensed by a structure
    declaration (module docstring). Subclasses set :attr:`licence` and
    an ``owner`` (in ``__init__``); construction for an owner that does
    not declare the licence raises
    :class:`~jacopy.errors.MissingDeclarationError`."""

    role = "assumption"

    #: The declaration key of the owner that licenses this rule.
    licence: Optional[str] = None

    def __init_subclass__(cls, **kw):
        super().__init_subclass__(**kw)
        if "licence_key" in cls.__dict__:
            raise JacoPyTypeError(
                f"{cls.__name__} overrides licence_key; the key is always (licence, *licence_args()) "
                "— set `licence` and `licence_args` instead"
            )

    def licence_args(self) -> Tuple[Any, ...]:
        """Parameters of a parametric declaration (``()`` = plain flag):
        the licence key becomes ``(licence, *args)``."""
        return ()

    @property
    def licence_key(self):
        """The exact key looked up in the owner's declarations."""
        lic = type(self).licence
        if not isinstance(lic, str) or not lic:
            raise JacoPyTypeError(f"{type(self).__name__}.licence must name a declaration key")
        args = tuple(self.licence_args())
        return (lic, *args) if args else lic


def licence_of(rule) -> Optional[object]:
    """The licence of a rule: :class:`Licence` for a
    :class:`DeclaredRule`, :class:`ExplicitLicence` for an
    :class:`~jacopy.proof.expansion.ExplicitAssumption`, ``None``
    otherwise (definitions; legacy assumption rules)."""
    if isinstance(rule, DeclaredRule):
        return Licence(rule.owner, rule.licence_key)
    if isinstance(rule, ExplicitAssumption):
        return ExplicitLicence(f"{rule.instance._repr_inner()} = {rule.target._repr_inner()}")
    return None


def assert_licensed(rule) -> None:
    """Refuse a :class:`DeclaredRule` whose owner does not declare its
    licence (or that has no owner). Other rules pass unchanged — the
    legacy assumption classes are tracked by
    :func:`unlicensed_assumption_classes`."""
    if isinstance(rule, DeclaredRule):
        owner = getattr(rule, "owner", None)
        if owner is None:
            raise JacoPyTypeError(f"{type(rule).__name__} is a declared rule and needs its owner structure")
        require_declarations(owner, rule.licence_key, what=getattr(rule, "name", type(rule).__name__))


def is_licensed(rule) -> bool:
    """True for a rule that may fire as an assumption: a
    :class:`DeclaredRule` whose owner declares its licence, or an
    explicit assumption."""
    lic = licence_of(rule)
    if lic is None:
        return False
    try:
        return lic.holds()
    except (MissingDeclarationError, UnknownDeclarationError, TypeError):
        return False


def unlicensed_assumption_classes(classes: Iterable[type]) -> Tuple[type, ...]:
    """The assumption-role rule classes among ``classes`` that do not
    follow the contract (neither :class:`DeclaredRule` nor
    :class:`~jacopy.proof.expansion.ExplicitAssumption`)."""
    out = []
    for c in classes:
        if not isinstance(c, type) or not issubclass(c, Definition):
            continue
        if getattr(c, "role", None) != "assumption":
            continue
        if issubclass(c, (DeclaredRule, ExplicitAssumption)):
            continue
        out.append(c)
    return tuple(out)


__all__ = [
    "DeclaredRule",
    "ExplicitLicence",
    "Licence",
    "VOCABULARY_ATTR",
    "assert_licensed",
    "declarations_of",
    "declares",
    "is_licensed",
    "licence_of",
    "missing_declarations",
    "require_declarations",
    "unlicensed_assumption_classes",
    "vocabulary_of",
]
