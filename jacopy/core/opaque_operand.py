"""The engine's OPAQUE OPERAND: a fresh library atom standing for a caller's node.

K-SAG lane E (Phase 2.6 decisions 7, 8 and 9). A library rule fires at a site
only over the library's own objects (:func:`jacopy.core.trust.library_node`).
A site holding an honest caller's node (``MySum(a, b)``, a ``MyVF`` atom) below
it is rewritten by first replacing every maximal caller node outside a head
position with an :class:`OpaqueOperand` that carries the node's INHERITED type
(:func:`jacopy.central.objects.kind.kind_of`) and its ORDER profile
(:func:`jacopy.central.calculus.scalars.order_profile`) and nothing else; the
rule matches, is judged and rewrites the abstract site; the result is mapped
back (:mod:`jacopy.proof.operand_abstraction`). No rule ever holds the
caller's node: its class, children and code are not reachable from the
placeholder.

Contract (``tests/test_contract_opaque_operand.py``):

* a library atom (``library_node`` true, no edges, no children);
* its identity is its SERIAL alone, fresh per process and never reused: the
  structural key is ``("opaque-operand", serial)`` (a builtin pair, so the
  library hash may be kept), two placeholders made for different sources
  are never equal, and an equality-keyed cache never answers one for
  another;
* ``kind`` (never a value claim: ``zero`` and ``any_degree`` are false) and
  ``profile`` are copies of the source's readings; ``source_key`` is the
  source's :func:`jacopy.core.trust.identity_key`. None of them enters the
  structural key or the hash;
* immutable, never pickled (an engine-internal object), never declared in a
  registry (:func:`refuse_registry_subject`), never part of a result."""

from __future__ import annotations

import itertools
from typing import Any

from jacopy.core.expr import Atom

__all__ = ["OpaqueOperand", "is_opaque_operand", "refuse_registry_subject"]

#: the serials of :class:`OpaqueOperand`: fresh for the process, never reused
_SERIALS = itertools.count(1)


class OpaqueOperand(Atom):
    """A typed placeholder for a caller's node inside an abstract rule site
    (module docstring). Built by :mod:`jacopy.proof.operand_abstraction`
    only."""

    __slots__ = ("_serial", "_kind", "_profile", "_source_key")

    def __init__(self, kind: Any, profile: Any, source_key: Any) -> None:
        if getattr(kind, "zero", False) or getattr(kind, "any_degree", False):
            from jacopy.errors import JacoPyValueError

            raise JacoPyValueError("an opaque operand never inherits a value claim (zero / any degree)")
        object.__setattr__(self, "_serial", next(_SERIALS))
        object.__setattr__(self, "_kind", kind)
        object.__setattr__(self, "_profile", profile)
        object.__setattr__(self, "_source_key", source_key)

    def __setattr__(self, name, value):
        from jacopy.errors import JacoPyAttributeError

        raise JacoPyAttributeError("an opaque operand is immutable")

    def __delattr__(self, name):
        from jacopy.errors import JacoPyAttributeError

        raise JacoPyAttributeError("an opaque operand is immutable")

    @property
    def serial(self) -> int:
        return self._serial

    @property
    def kind(self):
        """The inherited type of the source (a ``Kind``)."""
        return self._kind

    @property
    def degree(self):
        """The degree THE degree law (:func:`jacopy.algebra.derivation.degree_of`)
        gives a node of the inherited type, read off ``kind`` (one source): a
        function 0, a form / multivector its degree, a vector field its
        derivation degree 0."""
        from jacopy.core.symbolic_degree import Degree

        k = self._kind.kind
        if k in ("form", "multivector"):
            return self._kind.degree
        return Degree.const(0)

    @property
    def profile(self):
        """The order profile of the source (an ``OrderProfile``), copied as read."""
        return self._profile

    @property
    def source_key(self):
        """The source's identity key (never part of this node's identity)."""
        return self._source_key

    def _key(self) -> Any:
        return ("opaque-operand", self._serial)

    def _repr_inner(self) -> str:
        return f"⟦#{self._serial}:{self._kind.kind}⟧"

    def __reduce_ex__(self, protocol):
        from jacopy.errors import JacoPyTypeError

        raise JacoPyTypeError("an opaque operand is engine-internal: it is never pickled")

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self


def is_opaque_operand(x) -> bool:
    """Is ``x`` an :class:`OpaqueOperand` (its exact class)?"""
    return type(x) is OpaqueOperand


def refuse_registry_subject(expr=None, cls=None) -> None:
    """THE registry guard: a placeholder (or its class) is never the subject of
    a declaration (:class:`~jacopy.errors.JacoPyValueError`); a registry never
    holds one."""
    if (expr is not None and type(expr) is OpaqueOperand) or (
            isinstance(cls, type) and issubclass(cls, OpaqueOperand)):
        from jacopy.errors import JacoPyValueError

        raise JacoPyValueError("an opaque operand is engine-internal: it is never declared in a registry")
