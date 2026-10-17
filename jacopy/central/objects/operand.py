"""
THE operand predicate: is this expression a legitimate operand here?

One three-valued verdict for every consumer that receives operands —
algebroid constructors and provers, section types, locality
projectors, generic probes:

* ``"valid"`` — known to be of the requested kind (and bundle, and
  degree);
* ``"invalid"`` — known NOT to be (another bundle, another kind,
  a sum of different known types);
* ``"unknown"`` — not typable from the expression (an opaque atom with
  no bundle, a symbol the registry says nothing about).

The policy is DEFAULT-REJECT: :func:`require_operand` refuses
``"unknown"`` as well as ``"invalid"`` (raising
:class:`~jacopy.errors.ForeignOperandError`); a consumer that wants to
accept an untyped operand must say so explicitly per call
(``unknown="accept"``).

Structure identity of a NODE (``[u, v]_E`` belongs to which
algebroid?) is :func:`owner_verdict`: the node's tree-visible
structure name AND its bundle must both match — a name alone never
identifies a structure (two algebroids called ``"E"`` over different
bundles are different structures).

The type facts come from the one type query,
:func:`~jacopy.central.objects.kind.kind_of`.
"""

from __future__ import annotations

import functools
import inspect
from typing import Any, Callable, Dict, Iterable, Optional, Tuple

from jacopy.core.expr import Expr
from jacopy.errors import ForeignOperandError, JacoPyTypeError, JacoPyValueError

VALID = "valid"
INVALID = "invalid"
UNKNOWN = "unknown"
VERDICTS = (VALID, INVALID, UNKNOWN)

#: The operand kinds the predicate decides.
OPERAND_KINDS = ("section", "vector", "form", "function", "multivector")


def is_tangent_bundle(b) -> bool:
    """THE tangent-bundle test: the library ``TangentBundle`` class
    EXACTLY. A caller's Bundle claiming ``is_tangent`` — or subclassing
    ``TangentBundle`` — is not TM (the same rule as every kernel fact a
    class could claim: only library classes grant one; review S-11 /
    K-46)."""
    from jacopy.central.objects.bundle import TangentBundle

    return type(b) is TangentBundle


def same_bundle(a, b) -> bool:
    """Bundle identity for typing: equal bundles; the tangent bundle in
    any of its dimension flavours is one bundle (two declared
    dimensions must agree)."""
    if a == b:
        return True
    if is_tangent_bundle(a) and is_tangent_bundle(b):
        da, db = getattr(a, "dim", None), getattr(b, "dim", None)
        return da is None or db is None or da == db
    return False


def combine(verdicts: Iterable[str]) -> str:
    """The verdict of a combination whose every part must qualify: any
    ``invalid`` → ``invalid``; else any ``unknown`` → ``unknown``; else
    ``valid`` (an empty combination is ``valid``)."""
    vs = tuple(verdicts)
    for v in vs:
        if v not in VERDICTS:
            raise JacoPyValueError(f"not a verdict: {v!r}")
    if INVALID in vs:
        return INVALID
    if UNKNOWN in vs:
        return UNKNOWN
    return VALID


def operand_verdict(
    expr: Expr,
    *,
    kind: str,
    bundle=None,
    degree: Optional[int] = None,
    registry=None,
) -> str:
    """Is ``expr`` an operand of ``kind``?

    * ``"section"`` — a section of ``bundle`` (required); ``"vector"``
      is the same question with ``bundle`` defaulting to ``TM``;
    * ``"form"`` — a ``degree``-form (any degree when ``degree`` is
      ``None``) over ``bundle`` (default ``TM``);
    * ``"function"`` — a function (0-form, numeral);
    * ``"multivector"`` — a ``degree``-multivector.

    Zero inhabits every kind. Never guesses: a bivector is not a
    2-form, a form on another bundle is not a form here, a TM vector
    field is not a section of ``E ≠ TM``."""
    from jacopy.central.objects.bundle import TM
    from jacopy.central.objects.kind import kind_of

    if not isinstance(expr, Expr):
        raise JacoPyTypeError("operand_verdict expects an Expr")
    if kind not in OPERAND_KINDS:
        raise JacoPyValueError(f"unknown operand kind {kind!r}; expected one of {OPERAND_KINDS}")
    if kind == "section" and bundle is None:
        raise JacoPyValueError("a section verdict needs the bundle the section must belong to")
    want_bundle = bundle if bundle is not None else TM
    k = kind_of(expr, registry)
    if k.kind == "zero":
        return VALID
    if k.kind == "mismatch":
        return INVALID
    if k.kind == "unknown":
        return UNKNOWN
    if kind in ("section", "vector"):
        if k.kind != "vector":
            return INVALID
        if k.bundle is None:
            return UNKNOWN
        return VALID if same_bundle(k.bundle, want_bundle) else INVALID
    if kind == "function":
        return VALID if k.kind == "function" else INVALID
    want = "form" if kind == "form" else "multivector"
    if k.kind != want:
        return INVALID
    if k.bundle is not None and not same_bundle(k.bundle, want_bundle):
        return INVALID
    if degree is None:
        return VALID
    cd = k.concrete_degree
    if cd is None:
        return UNKNOWN  # symbolic or unknown degree: not decidable here
    return VALID if cd == degree else INVALID


def require_operand(
    expr: Expr,
    *,
    kind: str,
    role: str = "operand",
    bundle=None,
    degree: Optional[int] = None,
    registry=None,
    unknown: str = "refuse",
) -> Expr:
    """:func:`operand_verdict`, enforced: return ``expr`` when valid,
    raise :class:`~jacopy.errors.ForeignOperandError` when invalid, and
    — by default — when unknown (``unknown="accept"`` lets an untyped
    operand through, explicitly)."""
    if unknown not in ("refuse", "accept"):
        raise JacoPyValueError("unknown must be 'refuse' or 'accept'")
    v = operand_verdict(expr, kind=kind, bundle=bundle, degree=degree, registry=registry)
    if v == VALID or (v == UNKNOWN and unknown == "accept"):
        return expr
    where = f" of {bundle!r}" if bundle is not None and kind == "section" else ""
    deg = f" of degree {degree}" if degree is not None else ""
    if v == INVALID:
        msg = f"{role} {expr!r} is not a {kind}{where}{deg}"
    else:
        msg = (
            f"{role} {expr!r} cannot be typed as a {kind}{where}{deg} "
            "(construct it from the structure, e.g. E.sections(...), or declare its type)"
        )
    raise ForeignOperandError(msg, operand=expr, role=role, verdict=v)


def owner_verdict(structure, node: Expr) -> str:
    """Does ``node`` belong to ``structure``? ``"valid"`` when its
    tree-visible structure name (``algebroid_name``) AND its ``bundle``
    match; ``"invalid"`` when either is known to differ or the node
    names no structure; ``"unknown"`` when the name matches but the
    node carries no bundle to confirm it."""
    if not isinstance(node, Expr):
        raise JacoPyTypeError("owner_verdict expects an Expr node")
    name = getattr(node, "algebroid_name", None)
    if not isinstance(name, str):
        return INVALID
    if name != getattr(structure, "name", None):
        return INVALID
    nb = getattr(node, "bundle", None)
    if nb is None:
        return UNKNOWN
    return VALID if same_bundle(nb, getattr(structure, "bundle", None)) else INVALID


def owns(structure, node: Expr) -> bool:
    """``owner_verdict(structure, node) == "valid"`` — the one ownership
    test rules use (``Algebroid.owns``)."""
    return owner_verdict(structure, node) == VALID


#: The role groups :func:`operand_roles` understands, with their kind.
ROLE_KINDS = {"sections": "section", "vectors": "vector", "forms": "form", "functions": "function", "multivectors": "multivector"}


def operand_roles(*, owner: Optional[str] = None, probes: Tuple[str, ...] = (), registry: str = "registry", **groups: Tuple[str, ...]):
    """Declare a prover's operand roles ONCE; every call is checked.

    ``owner`` names the parameter holding the structure (its ``bundle``
    types the ``sections``; required exactly when ``sections`` are
    declared — a tangent-bundle prover with only ``vectors`` / ``forms``
    / ``functions`` / ``probes`` has none); each group (``sections``, ``vectors``,
    ``forms``, ``functions``, ``multivectors``) lists parameter names.
    ``probes`` are generic-function parameters checked by
    :func:`jacopy.proof.kernel.extensionality.require_generic_function`
    against EVERY other Expr-valued argument (declared in a role or
    not). A parameter whose value is ``None`` is
    skipped (an optional operand the prover mints itself). The
    declaration is kept on the wrapper as ``__operand_roles__`` for the
    inventory test."""
    for g in groups:
        if g not in ROLE_KINDS:
            raise JacoPyValueError(f"unknown operand role group {g!r}; expected one of {tuple(ROLE_KINDS)}")
    if groups.get("sections") and owner is None:
        raise JacoPyTypeError("operand_roles: sections need owner= (the structure parameter whose bundle they belong to)")

    def deco(fn: Callable) -> Callable:
        sig = inspect.signature(fn)
        named = {registry, *probes, *(n for names in groups.values() for n in names)} | ({owner} if owner else set())
        missing = sorted(n for n in named - {registry} if n not in sig.parameters)
        if missing:
            raise JacoPyTypeError(f"{fn.__qualname__}: operand_roles names unknown parameters {missing}")

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            bound = sig.bind(*args, **kwargs)
            bound.apply_defaults()
            values: Dict[str, Any] = bound.arguments
            struct = values[owner] if owner else None
            reg = values.get(registry)
            operands = []
            for group, names in groups.items():
                k = ROLE_KINDS[group]
                for n in names:
                    v = values[n]
                    if v is None:
                        continue
                    b = getattr(struct, "bundle", None) if k == "section" else None
                    require_operand(v, kind=k, role=n, bundle=b, registry=reg)
                    operands.append(v)
            if probes:
                from jacopy.proof.kernel.extensionality import require_generic_function

                for n in probes:
                    v = values[n]
                    if v is None:
                        continue
                    # the probe avoids EVERY other Expr argument, declared or not
                    others = [val for name, val in values.items() if name != n and isinstance(val, Expr)]
                    require_generic_function(v, avoid=others, registry=reg)
            return fn(*args, **kwargs)

        wrapper.__operand_roles__ = {"owner": owner, "probes": tuple(probes), **{g: tuple(v) for g, v in groups.items()}}
        return wrapper

    return deco


__all__ = [
    "INVALID",
    "OPERAND_KINDS",
    "ROLE_KINDS",
    "UNKNOWN",
    "VALID",
    "VERDICTS",
    "combine",
    "operand_roles",
    "operand_verdict",
    "owner_verdict",
    "owns",
    "require_operand",
    "is_tangent_bundle",
    "same_bundle",
]
