"""
THE trust helper: is a class one of the package's own?

One question, one answer, used by every place that grants something to
library code and not to a caller's code — kernel facts carried by class
attributes, declaring structures, rule roles (``expansion.is_library_rule``),
derivation tables, deep-freeze of inference parameters.
"""

from __future__ import annotations

#: classes verified as library classes (only positive answers are
#: cached: a class asked about before its module finished binding it is
#: re-checked later)
_VERIFIED: set = set()


def is_library_class(cls: type) -> bool:
    """(see :func:`_verified`)"""
    if not isinstance(cls, type):
        return False
    if cls in _VERIFIED:
        return True
    ok = _verified(cls)
    if ok:
        _VERIFIED.add(cls)
    return ok


def _verified(cls: type) -> bool:
    """Is ``cls`` one of the package's own classes? Only those may grant
    a kernel fact by a class attribute (``acts_as_tangent_vector_field``,
    ``definitionally_nondegenerate``, ``real_linear_edges``) or own
    declarations without an explicit opt-in: a caller's class asserting
    such a property is an ASSUMPTION (J-501 kind 3) and must enter
    through a recorded channel — a registry declaration
    (``NonDegenerate``) or an explicit assumption — never silently.

    The module identity is verified by the IMPORT PATH, not by the
    ``__module__`` string alone: the class must be reachable under its
    ``__qualname__`` from a loaded ``jacopy`` module whose file lies in
    the installed package. A class that merely claims
    ``__module__ = "jacopy…"`` is not one (review K-24); injecting a
    class into a library module's namespace is patching the library
    (outside the threat model, as everywhere in :mod:`jacopy.proof`)."""
    import os
    import sys

    import jacopy

    if not isinstance(cls, type):
        return False
    mod = getattr(cls, "__module__", "") or ""
    if not (mod == "jacopy" or mod.startswith("jacopy.")):
        return False
    module = sys.modules.get(mod)
    path = getattr(module, "__file__", None)
    root = os.path.dirname(os.path.abspath(jacopy.__file__))
    if not path or not os.path.abspath(path).startswith(root + os.sep):
        return False
    obj = module
    for part in cls.__qualname__.split("."):
        obj = getattr(obj, part, None)
        if obj is None:
            return False
    return obj is cls





# --------------------------------------------------------------------- #
# The single derivation points of trust-relevant facts                  #
# --------------------------------------------------------------------- #
#
# INVARIANT. Every trust-relevant fact (a rule's role, a step's licence
# label, tangency, bundle / structure identity, declared-ness,
# library-ness) is derived ONLY from (a) the library-verified type,
# (b) the owner's declarations, (c) kernel-minted sealed records — never
# from a mutable instance attribute, never from a dunder a caller's class
# can override (``__eq__`` / ``__ne__`` / ``__hash__`` / ``__getattr__``),
# and never by default-accept: an absent or unknown fact is "unknown" /
# a rejection, never "declared" / "definition". An AST guard
# (tests/test_contract_trust_invariant.py) keeps every read routed here.


def rule_role(rule):
    """THE role of a rule: a caller's rule class is always the caller's
    ``"assumption"``; a library rule's role is its CLASS attribute (an
    instance cannot reassign it), and a library wrapper declaring
    ``wraps_rule = "<field>"`` has the role of the rule it wraps."""
    cls = type(rule)
    if not is_library_class(cls):
        return "assumption"
    field = cls.__dict__.get("wraps_rule") or next(
        (k.__dict__["wraps_rule"] for k in cls.__mro__ if "wraps_rule" in k.__dict__), None
    )
    if isinstance(field, str):
        return rule_role(object.__getattribute__(rule, field))
    role = None
    for k in cls.__mro__:
        if "role" in k.__dict__:
            role = k.__dict__["role"]
            break
    return role if isinstance(role, str) else None


def is_tangent_bundle(b) -> bool:
    """THE tangent-bundle test: the library ``TangentBundle`` class
    exactly (never a caller's ``is_tangent`` attribute or subclass)."""
    from jacopy.central.objects.bundle import TangentBundle

    return type(b) is TangentBundle


def bundle_identity(b):
    """THE identity of a bundle: the LIBRARY ``Bundle._key`` (type,
    name, dimension) — called as the library function, so a caller's
    subclass overriding ``_key`` / ``__eq__`` cannot change it. A value
    that is not a ``Bundle`` is identified by object identity only."""
    from jacopy.central.objects.bundle import Bundle

    if isinstance(b, Bundle):
        return ("bundle",) + Bundle._key(b)
    return ("object", id(b))


def same_bundle(a, b) -> bool:
    """Bundle identity by :func:`bundle_identity` (never ``==``)."""
    if a is b:
        return True
    return bundle_identity(a) == bundle_identity(b)


def same_structure(a, b) -> bool:
    """Structure (owner) identity: the same object; or two instances of
    the same LIBRARY structure class equal under that library class's
    own ``__eq__`` (a caller's class is identified by object identity
    only — its ``__eq__`` grants nothing)."""
    if a is b:
        return True
    if a is None or b is None or type(a) is not type(b) or not is_library_class(type(a)):
        return False
    eq = None
    for k in type(a).__mro__:
        if "__eq__" in k.__dict__:
            eq = k.__dict__["__eq__"]
            break
    if eq is None or not is_library_class(_owner_class(type(a), "__eq__")):
        return False
    return eq(a, b) is True


def _owner_class(cls, name):
    for k in cls.__mro__:
        if name in k.__dict__:
            return k
    return object


def same_value(a, b) -> bool:
    """Identity of two Expr values by their STRUCTURAL KEY (the library's
    encoding of type + identity payload) — never a caller-overridden
    ``__eq__``. Non-Expr values: object identity."""
    from jacopy.core.expr import Expr
    from jacopy.core.order import structural_key

    if a is b:
        return True
    if isinstance(a, Expr) and isinstance(b, Expr):
        return structural_key(a) == structural_key(b)
    return False


__all__ = ["bundle_identity", "same_value", "is_library_class", "is_tangent_bundle", "rule_role", "same_bundle", "same_structure"]
