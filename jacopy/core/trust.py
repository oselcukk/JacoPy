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



__all__ = ["is_library_class"]
