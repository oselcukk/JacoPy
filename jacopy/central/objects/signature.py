"""Declared operator signatures and THE general checker (shadow typing, pilot P2).

A :class:`Signature` is DATA: the operand slot of an operator node, the kinds
its operand may have (binding a degree name and a bundle name), the domain of
arguments it acts on, and a list of :class:`Case` rows mapping an argument
pattern (and an optional degree condition) to a result type. One checker,
:func:`check_signature`, reads every signature the same way:

* **degrees** are :class:`~jacopy.core.symbolic_degree.Degree` values; a
  result degree is a small expression tree (``Deg("k") - Deg("p")``), never
  parsed text. A degree the input does not state propagates as unknown.
* **conditions** (``where``) are decided with ``Degree.as_int``. When a
  condition cannot be decided (a symbolic degree), every case that may apply
  takes part and their results are JOINED: equal results stay, the bare zero
  joins any value (it is a value of every space), equal kinds of different
  degrees give that kind of an unknown degree, anything else is unknown. The
  ``otherwise`` clause joins only when no case may apply.
* **bundles**: every slot naming the same bundle (``"B"``) is unified by
  :func:`~jacopy.central.objects.operand.unify_bundles`; a clash is a
  mismatch. A value carries the unified bundle only when its own argument
  states one (``_carried_bundle`` semantics); a free zero carries the unified
  bundle.
* **zero**: zeroness is decided after the typing (THE single zero rule): a
  zero operand / argument zeroes the computed value; a zero DIRECTION (the
  numeral as the operand) is typed as a generic nonzero operand of the slot
  and then zeroed.

Shadow mode (:func:`shadow_act`): the typing of an ``Act`` whose operator is
a library :class:`Interior` / :class:`MultivectorInterior` is recomputed from
its signature beside the legacy typing and every divergence is recorded in
memory (:func:`shadow_log`). It never changes the legacy result and never
raises. It runs only when ``JACOPY_SHADOW_TYPING=1`` (read once at import) or
inside :func:`shadow_typing`; otherwise the hook costs one flag read.
"""

from __future__ import annotations

import contextvars
import os
import threading
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import Callable, Dict, List, Mapping, Optional, Tuple

from jacopy.algebra.grading import Unknown
from jacopy.core.symbolic_degree import Degree

ENV_FLAG = "JACOPY_SHADOW_TYPING"


# --- degree expressions and conditions ---------------------------------------


class Deg:
    """A linear degree expression over named degrees: ``Deg("k") - 1``."""

    __slots__ = ("coeffs", "const")

    def __init__(self, name: Optional[str] = None, *, coeffs: Optional[Mapping[str, int]] = None,
                 const: int = 0) -> None:
        self.coeffs: Dict[str, int] = dict(coeffs or {})
        if name is not None:
            self.coeffs[name] = self.coeffs.get(name, 0) + 1
        self.const = const

    @staticmethod
    def _lift(other) -> "Deg":
        if isinstance(other, Deg):
            return other
        if isinstance(other, int) and not isinstance(other, bool):
            return Deg(const=other)
        raise TypeError(f"not a degree expression: {other!r}")

    def __add__(self, other) -> "Deg":
        o = Deg._lift(other)
        coeffs = dict(self.coeffs)
        for n, c in o.coeffs.items():
            coeffs[n] = coeffs.get(n, 0) + c
        return Deg(coeffs=coeffs, const=self.const + o.const)

    def __neg__(self) -> "Deg":
        return Deg(coeffs={n: -c for n, c in self.coeffs.items()}, const=-self.const)

    def __sub__(self, other) -> "Deg":
        return self + (-Deg._lift(other))

    def evaluate(self, bindings: Mapping[str, object]):
        """The :class:`Degree` under ``bindings``; ``Unknown`` when a name is
        unbound or bound to an unknown degree."""
        total = Degree.const(self.const)
        for name, c in self.coeffs.items():
            value = bindings.get(name, Unknown)
            if isinstance(value, int) and not isinstance(value, bool):
                value = Degree.const(value)
            if not isinstance(value, Degree):
                return Unknown
            total = total + value * c
        return total

    def eq(self, n: int) -> "Cond":
        return Cond(self, "==", n)

    def ge(self, n: int) -> "Cond":
        return Cond(self, ">=", n)

    def __repr__(self) -> str:
        parts = [f"{c}*{n}" if c != 1 else n for n, c in sorted(self.coeffs.items())]
        if self.const or not parts:
            parts.append(str(self.const))
        return " + ".join(parts)


@dataclass(frozen=True)
class Cond:
    """A degree condition ``lhs <op> n``; :meth:`decide` is ``True``,
    ``False`` or ``None`` (not decidable: a symbolic or unknown degree)."""

    lhs: Deg
    op: str
    n: int

    def decide(self, bindings) -> Optional[bool]:
        value = self.lhs.evaluate(bindings)
        c = value.as_int() if isinstance(value, Degree) else None
        if c is None:
            return None
        if self.op == "==":
            return c == self.n
        if self.op == ">=":
            return c >= self.n
        raise ValueError(f"unknown condition operator {self.op!r}")


# --- slot patterns and results -----------------------------------------------


@dataclass(frozen=True)
class Var:
    """The operand of one kind: binds its degree to ``degree`` and its bundle
    to ``bundle`` (names; ``None`` binds nothing)."""

    degree: Optional[str] = None
    bundle: Optional[str] = None


@dataclass(frozen=True)
class ZeroDirection:
    """The numeral 0 as the operand: typed as a generic nonzero operand of the
    slot — of the degree ``degree_from(node)`` states, or ``degree`` — then
    zeroed. Its bundle is unstated (the argument's bundle decides)."""

    degree_name: Optional[str] = None
    degree_from: Optional[Callable] = None
    degree: int = 1


@dataclass(frozen=True)
class Arg:
    """An argument pattern: its kind; ``degree`` binds the argument's exterior
    degree (any degree, unknown included); ``sig`` binds a tensor's ``(q, r)``;
    ``parts`` matches only an inhomogeneous tensor (components ``(q, r)``)."""

    kind: str
    degree: Optional[str] = None
    bundle: Optional[str] = None
    values: Optional[str] = None
    sig: Optional[Tuple[str, str]] = None
    parts: bool = False


@dataclass(frozen=True)
class Zero:
    """The bare zero (the numeral)."""


@dataclass(frozen=True)
class Function:
    """A function."""


@dataclass(frozen=True)
class FreeZero:
    """A zero of the family ``family`` of an open degree, carrying the
    unified bundle ``bundle``."""

    family: str
    bundle: Optional[str] = None


@dataclass(frozen=True)
class Form:
    """A form of degree ``degree`` (``None``: inhomogeneous); ``below_zero``:
    concrete degree 0 is a function and a negative one the zero."""

    degree: Optional[Deg]
    bundle: Optional[str] = None
    below_zero: bool = False


@dataclass(frozen=True)
class ValuedForm:
    """A form of degree ``degree`` with values bound to ``values``."""

    degree: Deg
    bundle: Optional[str] = None
    values: Optional[str] = None


@dataclass(frozen=True)
class Tensor:
    """A tensor of signature ``sig`` (two degree expressions)."""

    sig: Tuple[Deg, Deg]
    bundle: Optional[str] = None


@dataclass(frozen=True)
class Componentwise:
    """An inhomogeneous tensor, each component ``(q, r)`` mapped to ``sig``
    under ``where``; a component outside ``where`` is a mismatch."""

    sig: Tuple[Deg, Deg]
    where: Optional[Cond] = None
    bundle: Optional[str] = None


@dataclass(frozen=True)
class Case:
    arg: Arg
    result: object
    where: Optional[Cond] = None


MISMATCH_RESULT = "mismatch"
UNKNOWN_RESULT = "unknown"


@dataclass(frozen=True)
class Signature:
    """The declared typing of one operator node class."""

    node: str
    #: the operand slot of the node (an accessor: no attribute is read by a computed name)
    operand: Callable
    operand_kinds: Mapping[str, object]
    cases: Tuple[Case, ...]
    #: ``(degree name, accessor)``: the degree the node states for its operand; a contradiction is unknown
    agrees: Optional[Tuple[str, Callable]] = None
    #: the argument kinds the operator is defined on (``None``: the cases decide)
    domain: Optional[Tuple[str, ...]] = None
    otherwise_known: str = MISMATCH_RESULT
    otherwise_unknown: str = UNKNOWN_RESULT
    #: a KNOWN operand of a kind outside ``operand_kinds`` on a known argument: unknown (an operand
    #: another convention may read, ι_Λ of a bivector) or a mismatch (an operand the node cannot have)
    operand_otherwise_known: str = UNKNOWN_RESULT
    #: may the branch be typed by this signature (:func:`real_typing`)? Only a branch whose signature turns
    #: no legacy unknown / mismatch row known (the known ratchet, K-SAG F26-T T0.3) is marked real
    real: bool = False


def _vector_slot(op):
    return op.vector


def _multivector_slot(op):
    return op.multivector


def _stated_multivector_degree(op):
    from jacopy.central.objects.kind import own_degree  # noqa: WPS433 - THE degree judge (F26-T T0.0 r1 K-2)

    return own_degree(op, mode="raw", attr="multivector_degree")


INTERIOR = Signature(
    node="Interior",
    operand=_vector_slot,
    operand_kinds={"vector": Var(degree=None, bundle="B"), "zero": ZeroDirection(degree=1)},
    cases=(
        Case(Arg("zero"), FreeZero("form", bundle="B")),
        Case(Arg("function"), Zero()),
        Case(Arg("form", degree="k", bundle="B"), Form(Deg("k") - 1, bundle="B", below_zero=True)),
        Case(Arg("valued_form", degree="k", bundle="B", values="V"),
             ValuedForm(Deg("k") - 1, bundle="B", values="V")),
        Case(Arg("tensor", parts=True, bundle="B"),
             Componentwise((Deg("q"), Deg("r") - 1), where=Deg("r").ge(1), bundle="B")),
        Case(Arg("tensor", sig=("q", "r"), bundle="B"), Tensor((Deg("q"), Deg("r") - 1), bundle="B"),
             where=Deg("r").ge(1)),
    ),
)

MULTIVECTOR_INTERIOR = Signature(
    node="MultivectorInterior",
    operand=_multivector_slot,
    operand_kinds={
        "function": Var(degree="p"),
        "vector": Var(degree="p", bundle="B"),
        "multivector": Var(degree="p", bundle="B"),
        "zero": ZeroDirection(degree_name="p", degree_from=_stated_multivector_degree),
    },
    agrees=("p", _stated_multivector_degree),
    operand_otherwise_known=MISMATCH_RESULT,  # a form, a tensor, an operator is no multivector
    real=True,  # the known ratchet passes: no legacy unknown / mismatch row turns known
    # lead decision (F25-6, K3d S-1): ι_P, P ∈ Γ(Λ^p TM) with p = 0 included, acts on Ω^•(M) only
    domain=("zero", "function", "form"),
    cases=(
        Case(Arg("zero"), FreeZero("form", bundle="B")),
        Case(Arg("function"), Function(), where=Deg("p").eq(0)),  # ι_f g = f·g
        Case(Arg("function"), Zero(), where=Deg("p").ge(1)),
        Case(Arg("form", degree="k", bundle="B"), Form(Deg("k") - Deg("p"), bundle="B", below_zero=True)),
    ),
)

SIGNATURES: Dict[str, Signature] = {s.node: s for s in (INTERIOR, MULTIVECTOR_INTERIOR)}


# --- the checker -------------------------------------------------------------


def _kinds():
    from jacopy.central.objects import kind as K

    return K


def _operand_degree(k: "Kind"):
    """The degree an operand kind states: a function is a 0-vector, a vector a
    1-vector, a multivector its degree."""
    if k.kind == "function":
        return Degree.const(0)
    if k.kind == "vector":
        return Degree.const(1)
    degree = _kinds().kind_degree(k)
    return degree if isinstance(degree, Degree) else Unknown


def _same_kind(a, b) -> bool:
    """Two kinds are the same type, zero marks included; bundles (and the
    values' bundles) by THE bundle identity, :func:`jacopy.core.trust.same_bundle`."""
    from jacopy.core.trust import same_bundle

    if (a.bundle is None) != (b.bundle is None):
        return False
    if a.bundle is not None and not same_bundle(a.bundle, b.bundle):
        return False
    if (a.values is None) != (b.values is None):
        return False
    if a.values is not None and not _same_kind(a.values, b.values):
        return False
    bare_a, bare_b = replace(a, bundle=None, values=None), replace(b, bundle=None, values=None)
    return bare_a == bare_b and a.zero == b.zero and a.any_degree == b.any_degree


def _join(results):
    """THE join of the results of the cases an undecided condition leaves
    open: equal types stay; the type of the bare numeral (a value of every
    space) gives way to the other; one kind of different degrees is that kind
    of an unknown degree; anything else is unknown."""
    K = _kinds()
    out = results[0]
    for r in results[1:]:
        if _same_kind(out, r):
            continue
        if r.kind == "zero" and not r.zero:
            continue
        if out.kind == "zero" and not out.zero:
            out = r
            continue
        if out.known and _same_kind(replace(out, degree=Unknown), replace(r, degree=Unknown)):
            out = K.Kind(out.kind, Unknown, bundle=out.bundle, values=out.values)
            continue
        return K.UNKNOWN
    return out


def _match(pattern: Arg, inner: "Kind", bindings) -> Optional[dict]:
    if not isinstance(pattern, Arg):
        raise TypeError(f"_match: not an argument pattern: {type(pattern).__name__}")
    if inner.kind != pattern.kind:
        return None
    if pattern.parts != (inner.parts is not None):
        return None
    b = dict(bindings)
    if pattern.degree is not None:
        degree = _kinds().kind_degree(inner)
        b[pattern.degree] = degree if isinstance(degree, Degree) else Unknown
    if pattern.sig is not None:
        q, r = inner.signature if inner.signature is not None else inner.sym_signature or (Unknown, Unknown)
        b[pattern.sig[0]], b[pattern.sig[1]] = q, r
    if pattern.values is not None:
        b["values:" + pattern.values] = inner.values
    if pattern.bundle is not None:
        b.setdefault("bundles:" + pattern.bundle, []).append(inner.bundle)
        b["own:" + pattern.bundle] = inner.bundle
    return b


def _bundle(name, b, *, carried: bool):
    """``(ok, bundle)``: the unification of the slots naming ``name``; carried
    only when the argument states its own bundle."""
    if name is None:
        return True, None
    from jacopy.central.objects.operand import unify_bundles

    ok, unified = unify_bundles(b.get("bundles:" + name, []))
    if not ok:
        return False, None
    if carried and b.get("own:" + name) is None:
        return True, None
    return True, unified


def _build(result, b):
    K = _kinds()
    if isinstance(result, Zero):
        return K.ZERO, "zero"
    if isinstance(result, Function):
        return K.FUNCTION, "function"
    if isinstance(result, FreeZero):
        ok, bundle = _bundle(result.bundle, b, carried=False)
        return (K._free_zero(result.family, bundle), "free_zero") if ok else (K.MISMATCH, "bundle_clash")
    ok, bundle = _bundle(getattr(result, "bundle", None), b, carried=True)
    if not ok:
        return K.MISMATCH, "bundle_clash"
    if isinstance(result, Form):
        if result.degree is None:
            return K.Kind("form", bundle=bundle), "form"
        d = result.degree.evaluate(b)
        if not isinstance(d, Degree):
            return K.Kind("form", bundle=bundle), "form_open_degree"
        if result.below_zero:
            return K._form_or_lower(d, bundle), "form"
        return K.Kind("form", d, bundle=bundle), "form"
    if isinstance(result, ValuedForm):
        d = result.degree.evaluate(b)
        return K._valued_form(d, bundle, b.get("values:" + result.values)), "valued_form"
    if isinstance(result, Tensor):
        q, r = (x.evaluate(b) for x in result.sig)
        if not (isinstance(q, Degree) and isinstance(r, Degree)):
            return K.UNKNOWN, "unbound_signature"
        return K._tensor_sig_kind(q, r, bundle), "tensor"
    raise TypeError(f"unknown signature result {result!r}")


def _componentwise(case: Case, inner, b):
    K = _kinds()
    res: Componentwise = case.result
    ok, bundle = _bundle(res.bundle, b, carried=True)
    if not ok:
        return K.MISMATCH, "bundle_clash"
    parts = []
    for q, r in inner.parts:
        cb = dict(b, q=q, r=r)
        if res.where is not None and res.where.decide(cb) is False:
            return K.MISMATCH, "component_outside_where"
        parts.append(tuple(x.evaluate(cb) for x in res.sig))
    return K._parts_kind(parts, bundle), "componentwise"


def _value(sig: Signature, op, arg, registry):
    """The typing of ``Act(op, arg)`` by ``sig`` BEFORE the zero rule: ``(kind,
    case, code, zero_direction)``."""
    K = _kinds()
    operand = sig.operand(op)
    ok_ = K._as_vector(K.kind_of(operand, registry))
    slot = sig.operand_kinds.get(ok_.kind)
    b: dict = {}
    zero_direction = False
    if isinstance(slot, ZeroDirection):
        zero_direction = True
        if slot.degree_name is not None:
            b[slot.degree_name] = slot.degree_from(op) if slot.degree_from is not None else Degree.const(slot.degree)
    elif isinstance(slot, Var):
        if slot.degree is not None:
            b[slot.degree] = _operand_degree(ok_)
        if slot.bundle is not None:
            b.setdefault("bundles:" + slot.bundle, []).append(ok_.bundle)
    else:
        if ok_.known and sig.operand_otherwise_known == MISMATCH_RESULT and K.kind_of(arg, registry).known:
            return K.MISMATCH, "operand", "operand_outside_signature", False
        return K.UNKNOWN, "operand", "operand_outside_signature", False
    if sig.agrees is not None and not zero_direction:
        name, stated_of = sig.agrees
        stated = stated_of(op)
        mine = b.get(name, Unknown)
        if isinstance(mine, Degree) and isinstance(stated, Degree) and mine != stated:
            return K.UNKNOWN, "agrees", "operand_degree_contradicts_node", False
        if not isinstance(mine, Degree):
            b[name] = stated
    inner = K.kind_of(arg, registry)
    if not inner.known:
        return (K.UNKNOWN if sig.otherwise_unknown == UNKNOWN_RESULT else K.MISMATCH), "otherwise_unknown", \
            "arg_not_typed", zero_direction
    if sig.domain is not None and inner.kind not in sig.domain:
        return K.MISMATCH, "domain", "arg_outside_domain", zero_direction
    candidates: List[Tuple[int, Case, dict]] = []
    for i, case in enumerate(sig.cases):
        cb = _match(case.arg, inner, b)
        if cb is None:
            continue
        w = case.where.decide(cb) if case.where is not None else True
        if w is False:
            continue
        candidates.append((i, case, cb))
        if w is True:
            break
    if not candidates:
        return (K.MISMATCH if sig.otherwise_known == MISMATCH_RESULT else K.UNKNOWN), "otherwise_known", \
            "no_case", zero_direction
    built = []
    for i, case, cb in candidates:
        if isinstance(case.result, Componentwise):
            built.append((i,) + _componentwise(case, inner, cb))
        else:
            built.append((i,) + _build(case.result, cb))
    if len(built) == 1:
        i, kind, code = built[0]
        return kind, f"case{i}", code, zero_direction
    return _join([k for _, k, _ in built]), "+".join(f"case{i}" for i, _, _ in built), "joined", zero_direction


def check_signature(sig: Signature, expr, registry=None):
    """THE checker: ``(Kind, case_id, code)`` of ``Act(op, arg)`` by ``sig``,
    with the zero rule applied after the typing. Compared with the legacy
    dispatch value: :func:`kind_of` carries an edge's known error up after the
    dispatch, for both alike, so a divergence it masks is recorded too."""
    K = _kinds()
    kind, case, code, zero_direction = _value(sig, expr.op, expr.arg, registry)
    if zero_direction:
        kind = K._zeroed(kind)
    if kind.known:
        zeros = [k for k in (K.kind_of(expr.op, registry), K.kind_of(expr.arg, registry)) if K._is_zero_kind(k)]
        if zeros:
            kind = K._zero_of(kind, [k for k in zeros if k.kind != "zero"])
    return kind, case, code


# --- shadow mode -------------------------------------------------------------


_ENABLED = [os.environ.get(ENV_FLAG) == "1"]
_LOCK = threading.Lock()
_LOG: List[dict] = []
_STATS = {"agree": 0, "diverge": 0, "raised": 0}


def _describe(k: "Kind") -> tuple:
    bundle = k.bundle
    name = getattr(bundle, "name", None) if bundle is not None else None
    return (k.kind, repr(_kinds().kind_degree(k)), name if name is not None else (repr(bundle) if bundle is not None else None),
            bool(k.zero), bool(k.any_degree), repr(k.signature or k.sym_signature),
            None if k.values is None else k.values.kind, None if k.parts is None else repr(sorted(map(repr, k.parts))))


def _same(a, b) -> bool:
    return _same_kind(a, b)


def _signature_of(op) -> Optional[Signature]:
    from jacopy.central.objects.interior import Interior
    from jacopy.central.objects.multivector_interior import MultivectorInterior

    if type(op) is Interior:
        return INTERIOR
    if type(op) is MultivectorInterior:
        return MULTIVECTOR_INTERIOR
    return None


def shadow_act(expr, legacy, registry=None):
    """The shadow hook of ``kind_of`` on an ``Act``: returns ``legacy``
    unchanged; when shadow typing is on and the operator has a signature, the
    signature's typing is computed and a divergence recorded. Inside a
    :func:`real_typing` block whose branches name the operator's signature
    (``sig.node``), the signature's typing IS the answer (K-SAG F26-T T0.1)."""
    real = _REAL.get()
    if not _ENABLED[0] and not real:
        return legacy
    sig = _signature_of(expr.op)
    if sig is None:
        return legacy
    if sig.node in real:
        kind, _case, _code = check_signature(sig, expr, registry)
        return kind
    if not _ENABLED[0]:
        return legacy
    try:
        shadow, case, code = check_signature(sig, expr, registry)
        legacy_seen = legacy
    except Exception as exc:  # noqa: BLE001 - the shadow never raises into the typing
        from jacopy.proof.expansion import caller_interrupt  # noqa: WPS433 - the caller's interrupt passes

        if caller_interrupt(exc):
            raise
        with _LOCK:
            _STATS["raised"] += 1
            _LOG.append({"node": repr(expr), "op": sig.node, "legacy": _describe(legacy), "shadow": None,
                         "case": None, "code": "shadow_raised", "error": f"{type(exc).__name__}: {exc}",
                         "registry_version": getattr(registry, "version", None)})
        return legacy
    with _LOCK:
        if _same(legacy_seen, shadow):
            _STATS["agree"] += 1
        else:
            _STATS["diverge"] += 1
            _LOG.append({"node": repr(expr), "op": sig.node, "legacy": _describe(legacy_seen),
                         "shadow": _describe(shadow), "case": case, "code": code,
                         "registry_version": getattr(registry, "version", None)})
    return legacy


def shadow_log() -> List[dict]:
    """The recorded divergences (a copy)."""
    with _LOCK:
        return list(_LOG)


def shadow_stats() -> dict:
    with _LOCK:
        return dict(_STATS)


def reset_shadow() -> None:
    with _LOCK:
        _LOG.clear()
        for key in _STATS:
            _STATS[key] = 0


#: the branches typed by their signature (T0.1): signature node names (``"Interior"``, ...); empty: none.
#: PER CONTEXT (a thread, an asyncio task): one thread's block never changes another's typing (K-SAG F26-T T0
#: gate r2, ruling 5)
_REAL: "contextvars.ContextVar[frozenset]" = contextvars.ContextVar("jacopy_real_typing", default=frozenset())


def real_branches() -> frozenset:
    """The signature node names typed in REAL mode in this context (:func:`real_typing`): part of every typing
    memo and cache key."""
    return _REAL.get()


@contextmanager
def real_typing(branches):
    """Inside the block the operator branches named in ``branches`` (signature node names: ``"Interior"``,
    ``"MultivectorInterior"``) are typed by their signature, not by the legacy branch (K-SAG F26-T T0.1). The
    mode belongs to this context only (a thread, a task: a context variable) and is part of the key of every
    typing memo and cache (a block changes it: no answer of the other mode is read); this thread's active memo
    is emptied on entry and on exit. A branch whose signature is not marked real (``Signature.real``: the known
    ratchet would see a legacy unknown turn known, ``Interior`` until lane B decides the ``i_Df`` rows) is
    refused here, at runtime (K-SAG F26-T T0 gate r2, ruling 5). Lane T-A / T-B open the branches one by
    one; when every branch is real the flag is removed and the signature is the one path."""
    names = frozenset(branches)
    unknown = names - set(SIGNATURES)
    if unknown:
        raise ValueError(f"real_typing: no signature for {sorted(unknown)}")
    unmarked = sorted(n for n in names if SIGNATURES[n].real is not True)
    if unmarked:
        raise ValueError(
            f"real_typing: the branch(es) {unmarked} are not marked real: their signature typing would turn a "
            "legacy unknown or mismatch row known (the known ratchet, K-SAG F26-T T0.3)")
    token = _REAL.set(names)
    _reset_active_memo()
    try:
        yield
    finally:
        _REAL.reset(token)
        _reset_active_memo()


def _reset_active_memo() -> None:
    from jacopy.central.objects.kind import reset_active_memo  # noqa: WPS433 - the typing imports this module

    reset_active_memo()


@contextmanager
def shadow_typing(enabled: bool = True):
    """Shadow typing on (or off) inside the block, whatever the environment."""
    previous = _ENABLED[0]
    _ENABLED[0] = enabled
    try:
        yield
    finally:
        _ENABLED[0] = previous
