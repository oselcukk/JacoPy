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

Threat model: ``docs/explanation/trust-model.md`` ("What is and is not
defended") — every public way to define, register, copy or wrap a rule
or a structure is in scope; touching library internals is not.
"""

from __future__ import annotations

from abc import ABC, ABCMeta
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


class DeclaringStructure(ABC):
    """NOMINAL marker of a structure that may license assumptions. The
    library's structure classes qualify by being library classes (their
    module identity verified by import path); a caller's structure class
    opts in explicitly — ``DeclaringStructure.register(MyStructure)`` or
    by subclassing. Any other object carrying a ``declarations``
    attribute (a namespace, a look-alike) is refused: a licence is a
    statement OF A STRUCTURE, not of whatever has the attribute.

    Registration is for the caller's OWN structure classes: a builtin or
    standard-library class (``types.SimpleNamespace``, ``dict`` …) or a
    library class is refused (:class:`~jacopy.errors.JacoPyTypeError`). A registration
    lasts for the process (the ``abc`` semantics). See
    ``docs/explanation/trust-model.md`` for what is and is not defended."""

    @classmethod
    def register(cls, subclass):
        _check_registrable(subclass)
        return ABCMeta.register(cls, subclass)


def _check_registrable(subclass) -> None:
    import sys

    from jacopy.core.trust import is_library_class

    if not isinstance(subclass, type):
        raise JacoPyTypeError("DeclaringStructure.register expects a class")
    top = (getattr(subclass, "__module__", "") or "").split(".")[0]
    if top in ("builtins", "__builtin__") or top in getattr(sys, "stdlib_module_names", ()):
        raise JacoPyTypeError(
            f"{subclass.__qualname__} is a builtin / standard-library class: register your own structure class"
        )
    if top == "jacopy" or is_library_class(subclass):
        raise JacoPyTypeError(f"{subclass.__qualname__} is a library class: library structures need no registration")


def is_declaring_structure(owner) -> bool:
    from jacopy.core.trust import is_library_class

    return isinstance(owner, DeclaringStructure) or (
        is_library_class(type(owner)) and hasattr(type(owner), "declarations")
    )


def declarations_of(owner) -> FrozenSet[Any]:
    """The declaration set of a structure (its ``declarations``)."""
    if owner is None:
        raise JacoPyTypeError("declarations are read off a structure; got None")
    if not is_declaring_structure(owner):
        raise JacoPyTypeError(
            f"{type(owner).__name__} is not a declaring structure (a library structure, or a class "
            "registered with jacopy.proof.declarations.DeclaringStructure)"
        )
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
    """A declaration key compared by type AND value (``True`` ≠ ``1``);
    an Expr parameter by its structural key (never by an ``==`` a node
    class might get wrong)."""
    from jacopy.core.expr import Expr
    from jacopy.core.order import structural_key

    if isinstance(flag, tuple):
        return ("tuple", tuple(_typed(x) for x in flag))
    if isinstance(flag, Expr):
        return ("expr", structural_key(flag))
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


#: Class attributes that define a rule's licence: fixed at class
#: creation (no later assignment, no override anywhere in the MRO).
_LICENCE_ATTRS = ("licence", "licence_args", "licence_key")


def _gate(rw):
    """``rw`` wrapped so that every call checks the licence first (the
    raw body is held in a closure, not exposed as a parameter)."""
    if getattr(rw, "_licence_gated", False):
        return rw

    def rewrite(self, expr):
        assert_licensed(self)
        return rw(self, expr)

    rewrite._licence_gated = True
    rewrite.__doc__ = getattr(rw, "__doc__", None)
    rewrite.__name__ = "rewrite"
    return rewrite


class _LicensedMeta(ABCMeta):
    """The licence is a property of the rule CLASS, fixed when it is
    created, and is checked whenever the rule is built and whenever its
    ``rewrite`` runs — whoever calls it (the engine's firing gate, a
    wrapper, a hand-written prover).

    Every way the public API offers to give a declared rule a
    ``rewrite`` ends at a gated method: defined in the class body,
    inherited from any base or mixin anywhere in the MRO, or assigned to
    the class after creation. Assigning ``rewrite`` on an INSTANCE is
    refused (:class:`DeclaredRule.__setattr__`)."""

    def __new__(mcls, name, bases, ns, **kw):
        if "rewrite" in ns:
            ns["rewrite"] = _gate(ns["rewrite"])
        cls = super().__new__(mcls, name, bases, ns, **kw)
        resolved = getattr(cls, "rewrite", None)
        if resolved is not None and not getattr(resolved, "_licence_gated", False):
            # inherited from a mixin that is not a DeclaredRule: gate it here
            type.__setattr__(cls, "rewrite", _gate(resolved))
        return cls

    def __call__(cls, *args, **kwargs):
        obj = super().__call__(*args, **kwargs)
        assert_licensed(obj)
        return obj

    def __setattr__(cls, name, value):
        if name in _LICENCE_ATTRS:
            raise JacoPyAttributeError(f"{cls.__name__}.{name} is fixed at class creation")
        if name == "rewrite":
            value = _gate(value)
        super().__setattr__(name, value)


class DeclaredRule(Definition, metaclass=_LicensedMeta):
    """Base of every assumption rule licensed by a structure
    declaration (module docstring). Subclasses set :attr:`licence` and
    an ``owner`` (in ``__init__``); construction for an owner that does
    not declare the licence raises
    :class:`~jacopy.errors.MissingDeclarationError`, and so does every
    ``rewrite`` call made while the licence does not hold."""

    role = "assumption"

    #: The declaration key of the owner that licenses this rule.
    licence: Optional[str] = None

    def __init_subclass__(cls, **kw):
        super().__init_subclass__(**kw)
        for klass in cls.__mro__:
            if klass is DeclaredRule:
                break
            if "licence_key" in klass.__dict__:
                raise JacoPyTypeError(
                    f"{cls.__name__} overrides licence_key (in {klass.__name__}); the key is always "
                    "(licence, *licence_args()) — set `licence` and `licence_args` instead"
                )

    def __setattr__(self, name, value):
        if name == "rewrite":
            raise JacoPyAttributeError(
                f"{type(self).__name__}: a declared rule's rewrite is defined by its class "
                "(an instance attribute would bypass the licence)"
            )
        super().__setattr__(name, value)

    def licence_args(self) -> Tuple[Any, ...]:
        """Parameters of a parametric declaration (``()`` = plain flag):
        the licence key becomes ``(licence, *args)``."""
        return ()

    @property
    def licence_key(self):
        """The exact key looked up in the owner's declarations (read-only
        view of :func:`licence_key_of`)."""
        return licence_key_of(self)


def licence_key_of(rule) -> Any:
    """THE licence key of a declared rule, computed from its CLASS — the
    class's ``licence`` and ``licence_args`` — never from an instance or
    subclass override."""
    cls = type(rule)
    lic = None
    args_fn = None
    for klass in cls.__mro__:
        if lic is None and "licence" in klass.__dict__:
            lic = klass.__dict__["licence"]
        if args_fn is None and "licence_args" in klass.__dict__:
            args_fn = klass.__dict__["licence_args"]
        if klass is DeclaredRule:
            break
    if not isinstance(lic, str) or not lic:
        raise JacoPyTypeError(f"{cls.__name__}.licence must name a declaration key")
    args = tuple(args_fn(rule)) if args_fn is not None else ()
    return (lic, *args) if args else lic


def licence_of(rule) -> Optional[object]:
    """The licence of a rule: :class:`Licence` for a
    :class:`DeclaredRule`, :class:`ExplicitLicence` for an
    :class:`~jacopy.proof.expansion.ExplicitAssumption`, ``None``
    otherwise (definitions; legacy assumption rules)."""
    if isinstance(rule, DeclaredRule):
        return Licence(rule.owner, licence_key_of(rule))
    if isinstance(rule, ExplicitAssumption):
        return ExplicitLicence(f"{rule.instance._repr_inner()} = {rule.target._repr_inner()}")
    return None


def assert_licensed(rule) -> None:
    """Refuse a :class:`DeclaredRule` whose owner does not declare its
    licence (or that has no owner). Other rules pass unchanged here; the
    firing gate (:func:`assert_fire_licensed`) handles every rule."""
    if isinstance(rule, DeclaredRule):
        owner = getattr(rule, "owner", None)
        if owner is None:
            raise JacoPyTypeError(f"{type(rule).__name__} is a declared rule and needs its owner structure")
        require_declarations(owner, licence_key_of(rule), what=getattr(rule, "name", type(rule).__name__))


#: THE MIGRATION LIST (2026-10-17, main 903fe08): library rule classes
#: whose instances fire as assumptions without following the licence
#: contract yet. Each becomes a DeclaredRule (or is shown to be a
#: definition / a cited theorem) in its lane; the list must be empty at
#: the tour's end. ``_InstanceOf`` is a delegating wrapper: its licence
#: is its wrapped rule's (the gate checks both) and it must expose the
#: wrapped rule explicitly (poisson lane, phase 3).
LEGACY_ASSUMPTION_RULES = frozenset(
    {
        "jacopy.central.algebroid.declarations.AnchorMorphismDeclaration",
        "jacopy.central.algebroid.declarations.AntisymmetryDeclaration",
        "jacopy.central.algebroid.declarations.JacobiDeclaration",
        "jacopy.central.algebroid.declarations.LeftLeibnizDeclaration",
        "jacopy.central.algebroid.declarations.MetricInvarianceDeclaration",
        "jacopy.central.algebroid.declarations.RightLeibnizDeclaration",
        "jacopy.central.algebroid.declarations.SymmetricPartDeclaration",
        "jacopy.central.tangent.anholonomy.HolonomicFrameDefinition",
        "jacopy.packages.drinfeld.roytenberg.PsiTwistedFIDeclaration",
        "jacopy.packages.drinfeld.roytenberg.TwistedFIDeclaration",
        "jacopy.packages.drinfeld.tilde_calculus.FISharpPairingSwapDefinition",
        "jacopy.packages.drinfeld.tilde_calculus.NambuMorphismDeclaration",
        "jacopy.packages.generalized.bourbaki_exact.IsotropyDeclaration",
        "jacopy.packages.generalized.bourbaki_exact.SymPartChiSwapDeclaration",
        "jacopy.packages.generalized.bourbaki_precalculus.Axiom914Declaration",
        "jacopy.packages.generalized.bourbaki_severa.PhiIsotropyDeclaration",
        "jacopy.packages.generalized.bourbaki_severa.SymPartCollectDeclaration",
        "jacopy.packages.generalized.bourbaki_structure.BourbakiInvarianceDeclaration",
        "jacopy.packages.generalized.courant_axioms.C3IdentityDeclaration",
        "jacopy.packages.generalized.courant_axioms.CourantInvarianceDeclaration",
        "jacopy.packages.generalized.courant_axioms.DLeibnizDefinition",
        "jacopy.packages.generalized.courant_axioms.DNumericHomogeneityDeclaration",
        "jacopy.packages.generalized.courant_axioms.SkewSwapCompositeDefinition",
        "jacopy.packages.generalized.exact_locality_projector.ProjectorAbsorbsExactFormsDefinition",
        "jacopy.packages.generalized.r_twisted.RFluxClosureDeclaration",
        "jacopy.packages.metric_affine.admissible.AdmissibilityDeclaration",
        "jacopy.packages.metric_affine.admissible.CourantLocalityDefinition",
        "jacopy.packages.metric_affine.admissible.MetricCompatibilityCollection",
        "jacopy.packages.metric_affine.admissible.ModifiedTorsionFreeDeclaration",
        "jacopy.packages.metric_affine.component_workflow.ConcreteDeltaDefinition",
        "jacopy.packages.metric_affine.component_workflow.IndexedSumUnrollDefinition",
        "jacopy.packages.metric_affine.decomposition.BracketFrameDecompositionDefinition",
        "jacopy.packages.metric_affine.decomposition.ConnectionFrameDecompositionDefinition",
        "jacopy.packages.metric_affine.e_koszul.AdmissibilityMetricPairCollection",
        "jacopy.packages.metric_affine.e_koszul.EKoszulDeclaration",
        "jacopy.packages.metric_affine.e_koszul.NullLocalityDefinition",
        "jacopy.packages.metric_affine.metric.MetricCompatibilityDefinition",
        "jacopy.packages.metric_affine.metric.TorsionFreeDefinition",
        "jacopy.packages.poisson.core.PoissonSNDeclaration",
        "jacopy.packages.poisson.koszul_jacobi._InstanceOf",
        "jacopy.packages.poisson.nambu.NambuFIDeclaration",
        "jacopy.packages.poisson.symplectic.PoissonOmegaBridgeDeclaration",
        "jacopy.packages.poisson.symplectic.SharpFlatIdentityDeclaration",
        "jacopy.packages.poisson.symplectic.SymplecticClosedDeclaration",
    }
)


def _qualname(cls: type) -> str:
    return f"{cls.__module__}.{cls.__qualname__}"


def contained_rules(rule) -> Tuple[Any, ...]:
    """``rule`` and every rule it holds, however held: in a field (slot
    or ``__dict__``), at any depth of a tuple / list / set / dict (keys
    and values), in a ``functools.partial`` (function, arguments,
    keywords), in a function's closure cells and defaults, in a bound
    method, or behind an explicit ``wrapped_rules()``. A delegating
    wrapper's licence is its wrapped rules' too (review K-36). Other
    objects are not entered: a rule held there would be invisible, so a
    holder that keeps rules elsewhere must expose them with
    ``wrapped_rules()``."""
    import functools
    import types as _types

    out: List[Any] = []
    stack = [rule]
    seen = set()
    keep = []
    while stack:
        r = stack.pop()
        if id(r) in seen:
            continue
        seen.add(id(r))
        keep.append(r)
        if isinstance(r, Definition):
            out.append(r)
            values = []
            for klass in type(r).__mro__:
                slots = klass.__dict__.get("__slots__", ())
                for name in (slots,) if isinstance(slots, str) else slots:
                    try:
                        values.append(object.__getattribute__(r, name))
                    except AttributeError:
                        continue
            values.extend(getattr(r, "__dict__", {}).values())
            wrapped = getattr(r, "wrapped_rules", None)
            if callable(wrapped):
                values.extend(wrapped())
            stack.extend(values)
        elif isinstance(r, (tuple, list, set, frozenset)):
            stack.extend(r)
        elif isinstance(r, dict):
            for k, v in r.items():
                stack.extend((k, v))
        elif isinstance(r, functools.partial):
            stack.append(r.func)
            stack.extend(r.args)
            stack.extend((r.keywords or {}).values())
        elif isinstance(r, _types.MethodType):
            stack.extend((r.__self__, r.__func__))
        elif isinstance(r, _types.FunctionType):
            for cell in r.__closure__ or ():
                try:
                    stack.append(cell.cell_contents)
                except ValueError:
                    continue
            stack.extend(r.__defaults__ or ())
            stack.extend((r.__kwdefaults__ or {}).values())
    return tuple(out)


def assert_fire_licensed(rule) -> None:
    """THE firing gate (``ExpansionEngine._fire`` and every
    :class:`DeclaredRule` ``rewrite``): for ``rule`` and every rule it
    wraps, an assumption — by the rule's EFFECTIVE role, instance role
    included — fires only when licensed: a DeclaredRule whose owner
    declares its licence, an explicit assumption, a caller's own rule
    class (an assumption recorded as the caller's), or a library class
    on the migration list :data:`LEGACY_ASSUMPTION_RULES`."""
    from jacopy.proof.expansion import effective_role, is_library_rule

    for r in contained_rules(rule):
        if isinstance(r, DeclaredRule):
            assert_licensed(r)
            continue
        if effective_role(r) != "assumption" or isinstance(r, ExplicitAssumption):
            continue
        if not is_library_rule(r):
            continue  # the caller's own rule: classified as the caller's assumption
        if _qualname(type(r)) in LEGACY_ASSUMPTION_RULES:
            continue
        raise MissingDeclarationError(
            f"library rule {type(r).__name__} fires as an assumption without a licence: make it a "
            "DeclaredRule of its structure (jacopy.proof.declarations)",
            owner=getattr(r, "owner", None),
            what=getattr(r, "name", type(r).__name__),
        )


#: id(step) -> (weakref to the step, label): how the rule that produced
#: an ENGINE step is licensed — recorded by the engine when it builds the
#: step (identity-keyed like the mint table: copies carry nothing).
_STEP_LICENCES: dict = {}

#: The labels :func:`record_step_licence` writes.
STEP_LICENCE_LABELS = ("declared", "caller")


def rule_licence_label(rule) -> Optional[str]:
    """How an assumption rule (and every rule it wraps) is licensed:
    ``"declared"`` — a structure declaration holds for it (a licensed
    DeclaredRule, or a library rule on the migration list, which is
    built only from its structure's declarations); ``"caller"`` — the
    caller's own statement (an explicit assumption, a caller-defined
    rule class). ``None`` for a rule that is not an assumption."""
    from jacopy.proof.expansion import effective_role, is_library_rule

    labels = []
    for r in contained_rules(rule):
        if isinstance(r, DeclaredRule):
            labels.append("declared" if is_licensed(r) else None)
        elif isinstance(r, ExplicitAssumption):
            labels.append("caller")
        elif effective_role(r) == "assumption":
            if not is_library_rule(r):
                labels.append("caller")
            elif _qualname(type(r)) in LEGACY_ASSUMPTION_RULES:
                labels.append("declared")
            else:
                labels.append(None)
    if not labels:
        return None
    if None in labels:
        return None
    return "caller" if "caller" in labels else "declared"


def record_step_licence(step, rule) -> None:
    """Engine-private: record how ``rule`` licensed ``step``."""
    import weakref

    label = rule_licence_label(rule)
    if label is None:
        return
    k = id(step)

    def _forget(ref, k=k):
        cur = _STEP_LICENCES.get(k)
        if cur is not None and cur[0] is ref:
            del _STEP_LICENCES[k]

    _STEP_LICENCES[k] = (weakref.ref(step, _forget), label)


def step_licence_label(step) -> Optional[str]:
    """The licence label the engine recorded on ``step`` (``None`` for a
    step the engine did not build, or any copy)."""
    hit = _STEP_LICENCES.get(id(step))
    if hit is None or hit[0]() is not step:
        return None
    return hit[1]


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
    :class:`~jacopy.proof.expansion.ExplicitAssumption`) — by CLASS role;
    instance roles are caught by the firing gate (the migration test
    also scans for classes that assign ``self.role``)."""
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
    "STEP_LICENCE_LABELS",
    "record_step_licence",
    "rule_licence_label",
    "step_licence_label",
    "DeclaringStructure",
    "LEGACY_ASSUMPTION_RULES",
    "assert_fire_licensed",
    "contained_rules",
    "is_declaring_structure",
    "licence_key_of",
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
