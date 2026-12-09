"""
The expansion pass's "looked here, no rule" memo (K-SAG F26 I3).

ONE expansion pass (:func:`jacopy.proof.normalize._expand`, and the loop of
:meth:`~jacopy.proof.expansion.ExpansionEngine.expand`) asks the firing gate
at every site of the expression, step after step; a step rewrites one site,
so the next walk asks the same unchanged sites again. A site whose gate
answer was a PURE refusal — observed, never assumed — is not asked again
within the pass while nothing it could depend on changed:

* the answer is observed in the gate (:meth:`Observation.end`): no candidate
  matched, no registry read was logged, no membership claim, no rule event,
  no abstraction of a caller node, and the registry epoch, the engine epoch
  and the citation per-call state did not move during the call;
* the KEY of a site is every stored field of every node of the site's tree
  (not ``==``, not ``identity_key``: two equal nodes that differ in a field
  outside their ``_key`` — a display name, a binder's dummy — get different
  keys), with the scope of the site (each binder's variable, dummy and
  range). Only library classes are read; a caller's node, value or range
  makes the site bypass the memo (it is asked as before);
* the STAMP of the memo (engine epoch, registry epoch, the proof context and
  the context variables the gate's rules read) is read at the start of every
  step and after every query the memo did not answer; when it moved, the memo
  is emptied at once;
* the memo lives in one pass only (a local of the pass), is never shared with
  a nested computation (a rule's own normalization opens its own), and is
  never opened inside :func:`jacopy.proof.result.certify` or the chain replay.

Off by default. Environment (read once, at import):

* ``JACOPY_EMPTY_MEMO=1`` — use the memo (stage 1: pure refusals only);
* ``JACOPY_EMPTY_MEMO_SHADOW=1`` — shadow mode: every query is still
  computed; where the memo WOULD have answered, its answer is compared with
  the computed one (answer, read count, claim count, rule events, exception
  type). A mismatch is counted, the first ones kept (:data:`MISMATCHES`), and
  :class:`ShadowMismatch` (a ``BaseException``: no engine boundary swallows
  it) is raised;
* ``JACOPY_EMPTY_MEMO_READS=1`` — stage 2a: a refusal that left registry
  reads (no claim, no event) is kept too, but only when no read log was open
  around the query, and it answers only where none is open either;
* ``JACOPY_EMPTY_MEMO_LOG=<path>`` — append the counters (at exit) and every
  shadow mismatch to ``path`` as JSON lines.
"""

from __future__ import annotations

import os
import sys
from fractions import Fraction

__all__ = ["ShadowMismatch", "Observation", "EmptyMemo", "open_memo", "STATS", "MISMATCHES", "settings"]


def _flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "on", "true", "yes")


#: use the memo (stage 1)
ENABLED = _flag("JACOPY_EMPTY_MEMO")
#: shadow mode (compute every query, compare with the memo's answer)
SHADOW = _flag("JACOPY_EMPTY_MEMO_SHADOW")
#: stage 2a (refusals that left reads, only with no read log open around the query)
READS = _flag("JACOPY_EMPTY_MEMO_READS")
#: JSON-lines log of the counters and the shadow mismatches
LOG = os.environ.get("JACOPY_EMPTY_MEMO_LOG") or None

#: entries per pass before the memo is emptied (bounds memory, never correctness)
MAX_ENTRIES = 200_000
#: mismatches kept in :data:`MISMATCHES`
MISMATCH_KEEP = 20

#: process-wide counters (only moved while the memo is on)
STATS: dict = {}
#: the first shadow mismatches (dicts)
MISMATCHES: list = []


def settings() -> dict:
    return {"enabled": ENABLED, "shadow": SHADOW, "reads": READS}


def _count(name: str, n: int = 1) -> None:
    STATS[name] = STATS.get(name, 0) + n


class ShadowMismatch(BaseException):
    """The memo's answer and the computed answer differ (shadow mode). A
    ``BaseException`` so that no engine boundary (``except Exception``) can
    hide it from a test run."""


# --------------------------------------------------------------------- #
# kernel detection                                                      #
# --------------------------------------------------------------------- #

_KERNEL_CODES: list = []


def _kernel_code_ids() -> frozenset:
    if not _KERNEL_CODES:
        import inspect

        from jacopy.proof import replay as _replay  # noqa: WPS433
        from jacopy.proof import result as _result  # noqa: WPS433

        codes = []
        for fn in (_result.certify, _replay.replay):
            inner = inspect.unwrap(fn)
            code = getattr(inner, "__code__", None)
            if code is not None:
                codes.append(code)
        _KERNEL_CODES.append((tuple(codes), frozenset(id(c) for c in codes)))
    return _KERNEL_CODES[0][1]


def _in_kernel() -> bool:
    """Is :func:`~jacopy.proof.result.certify` (or the chain replay) running
    on this thread's stack? Asked once per pass, only while the memo is on."""
    ids = _kernel_code_ids()
    f = sys._getframe(1)
    while f is not None:
        if id(f.f_code) in ids:
            return True
        f = f.f_back
    return False


# --------------------------------------------------------------------- #
# the stamp                                                             #
# --------------------------------------------------------------------- #

_STAMP_VARS: list = []


def _stamp_vars() -> list:
    if not _STAMP_VARS:
        from jacopy.central.objects import signature as _signature  # noqa: WPS433
        from jacopy.core import binding as _binding  # noqa: WPS433
        from jacopy.core import index as _index  # noqa: WPS433
        from jacopy.core import order as _order  # noqa: WPS433
        from jacopy.oracle import hook as _hook  # noqa: WPS433
        from jacopy.proof import registry_facts as _facts  # noqa: WPS433
        from jacopy.proof import result as _result  # noqa: WPS433
        from jacopy.proof import theorems as _theorems  # noqa: WPS433
        from jacopy.proof.kernel import extensionality as _ext  # noqa: WPS433

        _STAMP_VARS.extend((
            _facts._CONTEXT, _theorems._IN_MODULO, _theorems._JUST_DERIVED, _signature._REAL,
            _result._IN_ZERO_JUDGMENT, _ext._IN_ZERO_TYPING, _result._ENGINE_ZERO_LEVEL, _result._PROVER_DEPTH,
            _result._SEAL, _hook._mode_override, _hook._active, _binding._MINTING, _binding._KEYING_MARKED,
            _index._SITE, _index._CLAIMS, _index._STARTS, _order._PASS_BINDERS,
        ))
    return _STAMP_VARS


#: the library objects the hot path reads, bound once (:func:`_bind`; the modules import this one lazily)
_ENGINE_EPOCH = _REGISTRY_EPOCH = _READS = _PENDING = _RUN_TOKEN = _EXPR = _BOUND_VAR = None


def _bind() -> None:
    global _ENGINE_EPOCH, _REGISTRY_EPOCH, _READS, _PENDING, _RUN_TOKEN, _EXPR, _BOUND_VAR
    if _EXPR is not None:
        return
    from jacopy.central.objects.kind import _run_token  # noqa: WPS433
    from jacopy.core.binding import BoundVar  # noqa: WPS433
    from jacopy.core.expr import Expr  # noqa: WPS433
    from jacopy.core.registry import _EPOCH, _READS as reads  # noqa: WPS433
    from jacopy.proof.expansion import _ENGINE_EPOCH as engine_epoch  # noqa: WPS433
    from jacopy.proof.theorems import _PENDING as pending  # noqa: WPS433

    _ENGINE_EPOCH, _REGISTRY_EPOCH, _READS, _PENDING = engine_epoch, _EPOCH, reads, pending
    _RUN_TOKEN, _BOUND_VAR = _run_token, BoundVar
    _stamp_vars()
    _EXPR = Expr


def _stamp() -> tuple:
    return (_ENGINE_EPOCH[0], _REGISTRY_EPOCH[0], _RUN_TOKEN(), *[v.get() for v in _STAMP_VARS])


def _same_stamp(a, b) -> bool:
    if a is None or b is None or a[0] != b[0] or a[1] != b[1]:
        return False
    for x, y in zip(a[2:], b[2:]):
        if x is not y:
            return False
    return True


# --------------------------------------------------------------------- #
# the observation (written by the firing gate)                          #
# --------------------------------------------------------------------- #


class Observation:
    """What the firing gate saw during ONE query (``_firings(_observe=…)``).
    ``pure``: no match, no claim, no event, no abstraction, nothing moved;
    ``reads``: the length of the gate's read log; ``upper_free``: no read
    log was open around the query (stage 2a)."""

    __slots__ = ("pure", "reads", "claims", "raised", "upper_free", "moved", "_start")

    def __init__(self) -> None:
        self.pure = False
        self.moved = False
        self.reads = -1
        self.claims = -1
        self.raised = False
        self.upper_free = False
        self._start = None

    def begin(self) -> None:
        self.upper_free = not getattr(_READS, "stack", None)
        self._start = (_ENGINE_EPOCH[0], _REGISTRY_EPOCH[0], _PENDING.get())

    def end(self, out, matched: bool, raised: bool, reads: int, claims: int, foreign) -> None:
        start = self._start
        self.reads = reads
        self.claims = claims
        self.raised = raised
        self.moved = not (start is not None and start[0] == _ENGINE_EPOCH[0] and start[1] == _REGISTRY_EPOCH[0]
                          and start[2] is _PENDING.get())
        self.pure = not out and not matched and not raised and claims == 0 and foreign is not True and not self.moved


# --------------------------------------------------------------------- #
# the key                                                               #
# --------------------------------------------------------------------- #


class _Bypass(Exception):
    pass


#: ``id(class) -> (class, slot descriptors, has __dict__)`` or ``(class, None, None)`` for a non-library class
_FIELDS: dict = {}
#: ``id(class) -> (class, bool)``: library classes of non-Expr values
_LIBRARY_VALUE: dict = {}
_UNSET = ("unset",)
_PLAIN = (str, int, bool, type(None), float, Fraction, bytes, complex)


def _library_rule(d) -> bool:
    """Is ``d`` a library rule (THE trust helper)? A test may patch this to
    make an artificial rule count as the library's."""
    from jacopy.proof.expansion import is_library_rule  # noqa: WPS433

    return is_library_rule(d)


def _is_library_class(cls) -> bool:
    from jacopy.core.trust import is_library_class  # noqa: WPS433

    return is_library_class(cls)


def _fields_of(cls):
    hit = _FIELDS.get(id(cls))
    if hit is not None and hit[0] is cls:
        return hit[1], hit[2]
    descs = None
    has_dict = None
    if _is_library_class(cls):
        descs = []
        seen = set()
        for klass in cls.__mro__:
            slots = klass.__dict__.get("__slots__", ())
            if isinstance(slots, str):
                slots = (slots,)
            for name in slots:
                if name in seen or name in ("__dict__", "__weakref__", "_meta"):
                    continue
                seen.add(name)
                desc = klass.__dict__.get(name)
                if desc is None and name.startswith("__") and not name.endswith("__"):
                    desc = klass.__dict__.get(f"_{klass.__name__.lstrip('_')}{name}")
                if desc is None or not hasattr(desc, "__get__"):
                    descs = None
                    break
                descs.append(desc)
            if descs is None:
                break
        has_dict = bool(getattr(cls, "__dictoffset__", 0))
    _FIELDS[id(cls)] = (cls, None if descs is None else tuple(descs), has_dict)
    return (None if descs is None else tuple(descs)), has_dict


def _library_value_class(cls) -> bool:
    hit = _LIBRARY_VALUE.get(id(cls))
    if hit is not None and hit[0] is cls:
        return hit[1]
    ok = _is_library_class(cls)
    _LIBRARY_VALUE[id(cls)] = (cls, ok)
    return ok


class EmptyMemo:
    """The memo of ONE expansion pass (see the module docstring)."""

    __slots__ = ("engine", "table", "nodes", "intern", "keep", "stamp", "cands", "inert", "predicted")

    def __init__(self, engine) -> None:
        _bind()
        self.engine = engine
        self.table: dict = {}
        self.nodes: dict = {}
        self.intern: dict = {}
        self.keep: list = []
        self.stamp = None
        self.cands: dict = {}
        self.inert = False
        self.predicted = None

    # -- the stamp ------------------------------------------------------ #

    def refresh(self) -> None:
        """Read the stamp; empty the memo when it moved."""
        now = _stamp()
        if _same_stamp(now, self.stamp):
            return
        if self.table:
            _count("cleared")
        self._clear()
        self.stamp = now
        self.inert = not self._usable()

    def _clear(self) -> None:
        self.table.clear()
        self.cands.clear()
        self.nodes.clear()
        self.intern.clear()
        self.keep.clear()

    def _usable(self) -> bool:
        """Whether the context lets the memo answer at all: no inherited
        claim collector (a nested computation about an outer site), and
        every registry in reach of the context of the library's exact class
        without a caller's predicate."""
        from jacopy.core.index import _STARTS  # noqa: WPS433
        from jacopy.proof.registry_facts import current_context  # noqa: WPS433

        if _STARTS.get()[1]:
            _count("bypass:inherited-collector")
            return False
        ctx = current_context()
        regs = [ctx[0] if ctx else None, getattr(self.engine, "_registry", None)]
        for reg in regs:
            if reg is not None and not _plain_registry(reg):
                _count("bypass:registry")
                return False
        return True

    # -- the key -------------------------------------------------------- #

    def _candidates_ok(self, site) -> bool:
        t = type(site)
        hit = self.cands.get(t)
        if hit is not None:
            return hit
        from jacopy.algebra.derivation import Act  # noqa: WPS433

        ok = True
        rules = [d for _, d in self.engine._candidates(site)]
        if isinstance(site, Act):
            from jacopy.proof.expansion import _SCALAR_CONTRACT  # noqa: WPS433

            rules.append(_SCALAR_CONTRACT)
        for d in rules:
            if not _library_rule(d):
                ok = False
                break
            reg = getattr(d, "_registry", None)
            if reg is not None and not _plain_registry(reg):
                ok = False
                break
        self.cands[t] = ok
        return ok

    def node(self, x) -> int:
        hit = self.nodes.get(id(x))
        if hit is not None and hit[0] is x:
            return hit[1]
        descs, has_dict = _fields_of(type(x))
        if descs is None:
            raise _Bypass("node")
        t = type(x)
        parts = [t]
        for desc in descs:
            try:
                v = desc.__get__(x, t)
            except AttributeError:
                parts.append(_UNSET)
                continue
            parts.append(self.enc(v))
        if has_dict:
            d = object.__getattribute__(x, "__dict__")
            parts.append(("dict", tuple((k, self.enc(v)) for k, v in d.items())))
        flat = tuple(parts)
        no = self.intern.get(flat)
        if no is None:
            no = len(self.intern)
            self.intern[flat] = no
        self.nodes[id(x)] = (x, no)
        return no

    def enc(self, v):
        t = type(v)
        if t is str:
            return v
        if isinstance(v, _EXPR):
            return self.node(v)
        if t is tuple or t is list:
            return (t, *[self.enc(x) for x in v])
        if t is int or t is bool or t is bytes or t is complex:
            return (t, v)
        if v is None:
            return None
        if t is float:
            return (t, v.hex())
        if t is Fraction:
            return (t, v.numerator, v.denominator)
        if t is frozenset or t is set:
            return (t, *[self.enc(x) for x in v])  # in iteration order (finer than set equality)
        if t is dict:
            return (t, *[(self.enc(k), self.enc(x)) for k, x in v.items()])
        if t is _BOUND_VAR:
            return ("bound-var", v.sort, self.enc(v.key))
        if (isinstance(v, type) and _library_value_class(v)) or _library_value_class(t):
            self.keep.append(v)  # its id is not reused while the memo stands
            return ("is", id(v))
        raise _Bypass("value")

    def key(self, site, scope):
        """The memo key of ``site`` under ``scope``, or ``None`` (bypass)."""
        if self.inert:
            return None
        try:
            if not self._candidates_ok(site):
                _count("bypass:rule")
                return None
            n = self.node(site)
            bindings = scope._bindings
            if not bindings:
                return n
            return (n, *[(self.enc(var), self.node(dummy), self.enc(range_)) for var, dummy, range_ in bindings])
        except _Bypass as exc:
            _count(f"bypass:{exc.args[0]}")
            return None
        except RecursionError:
            _count("bypass:depth")
            return None

    # -- the queries ---------------------------------------------------- #

    def skips(self, key) -> bool:
        """Does the memo answer ``key`` ("no rule here")? In shadow mode it
        never does; it remembers what it would have answered."""
        _count("queries")
        self.predicted = None
        if key is None:
            return False
        entry = self.table.get(key)
        if entry is None:
            return False
        if entry:
            # a refusal that left reads (stage 2a): only where no read log is open now either
            if not READS or getattr(_READS, "stack", None):
                _count("not-answered:open-log")
                return False
        if SHADOW:
            self.predicted = entry
            _count("shadow:would-hit")
            return False
        _count("hits")
        return True

    def observation(self, key):
        return None if key is None else Observation()

    def after(self, site, scope, key, obs, step) -> None:
        """After a computed query: compare (shadow), keep a pure refusal,
        re-read the stamp."""
        if self.predicted is not None:
            self._compare(site, scope, key, obs, step, None)
        if key is not None:
            if step is None and obs.pure:
                if obs.reads == 0:
                    self._store(key, 0)
                elif READS and obs.upper_free:
                    self._store(key, obs.reads)
                else:
                    _count("unstored:reads")
            elif step is not None:
                _count("unstored:fired")
            elif obs.reads < 0:
                _count("unstored:unobserved")
            elif obs.raised:
                _count("unstored:event")
            elif obs.moved:
                _count("unstored:moved")
            elif obs.claims:
                _count("unstored:claims")
            else:
                _count("unstored:matched-or-abstracted")
        self.refresh()

    def failed(self, site, scope, key, exc) -> None:
        """A computed query raised (never kept)."""
        if key is not None:
            _count("unstored:exception")
        if self.predicted is not None:
            self._compare(site, scope, key, None, None, exc)

    def _store(self, key, reads) -> None:
        if len(self.table) >= MAX_ENTRIES or len(self.nodes) >= 4 * MAX_ENTRIES:
            _count("full")
            self._clear()
            return  # the key's node numbers were just dropped
        self.table[key] = reads
        _count("stored")

    def _compare(self, site, scope, key, obs, step, exc) -> None:
        predicted = self.predicted
        self.predicted = None
        diff = []
        if exc is not None:
            diff.append(f"exception {type(exc).__name__}")
        else:
            if step is not None:
                diff.append("answer (a rule fired)")
            if obs.reads != predicted:
                diff.append(f"reads {predicted} -> {obs.reads}")
            if obs.claims != 0:
                diff.append(f"claims 0 -> {obs.claims}")
            if obs.raised:
                diff.append("rule event")
            if not diff and not obs.pure:
                diff.append("not pure (abstraction / citation state / epoch moved)")
        if not diff:
            _count("shadow:agree")
            return
        _count("shadow:mismatch")
        record = {
            "site": _text(site), "scope": _text(scope), "key": repr(key)[:300], "predicted_reads": predicted,
            "differs": diff, "stamp": repr(self.stamp)[:300],
        }
        if len(MISMATCHES) < MISMATCH_KEEP:
            MISMATCHES.append(record)
        _log(dict(record, kind="mismatch"))
        raise ShadowMismatch(f"empty-memo shadow mismatch: {diff} at {record['site'][:200]}") from exc


def _text(x) -> str:
    try:
        inner = getattr(x, "_repr_inner", None)
        return (inner() if inner is not None else repr(x))[:400]
    except Exception:  # noqa: BLE001 - a diagnostic only
        return f"<{type(x).__name__}>"


def _plain_registry(reg) -> bool:
    """A registry of the library's exact class whose predicates are the library's own."""
    from jacopy.core.registry import PropertyRegistry  # noqa: WPS433

    if type(reg) is not PropertyRegistry:
        return False
    for pred, _prop in tuple(reg._by_predicate):
        if not str(getattr(pred, "__module__", "") or "").startswith("jacopy."):
            return False
    return True


def open_memo(engine):
    """The memo of one pass of ``engine``, or ``None``: off, not the
    library's exact engine, or inside the proof kernel."""
    if not (ENABLED or SHADOW):
        return None
    from jacopy.proof.expansion import ExpansionEngine  # noqa: WPS433

    if type(engine) is not ExpansionEngine:
        return None
    if _in_kernel():
        _count("off:kernel")
        return None
    _count("passes")
    return EmptyMemo(engine)


def _log(record) -> None:
    if not LOG:
        return
    import json

    try:
        with open(LOG, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
    except OSError:
        pass


def _at_exit() -> None:
    _log({"kind": "stats", "pid": os.getpid(), "settings": settings(), "stats": dict(STATS),
          "mismatches": len(MISMATCHES)})


if LOG:
    import atexit

    atexit.register(_at_exit)
