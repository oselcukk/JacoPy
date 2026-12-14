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
  makes the site bypass the memo (it is asked as before), and so does a
  registry holding a caller's PREDICATE declaration (the context's, the
  engine's, one a rule holds: its answers are the caller's code's);
* the STAMP of the memo (engine epoch, registry epoch, the proof context and
  the context variables the gate's rules read) is read at the start of every
  step and after every query the memo did not answer; when it moved, the memo
  is emptied at once;
* the memo lives in one pass only (a local of the pass), is never shared with
  a nested computation (a rule's own normalization opens its own), and is
  never opened inside :func:`jacopy.proof.result.certify` or the chain replay
  (a context variable their entries set, :func:`kernel_entry`).

On by default, stage 1 and stage 2a. Environment (read once, at import;
:func:`_settings_from`):

* ``JACOPY_EMPTY_MEMO=0`` — turn the memo off (stage 1 and stage 2a); unset,
  empty or ``1`` — on (stage 1: pure refusals);
* ``JACOPY_EMPTY_MEMO_READS=0`` — turn stage 2a off only; unset, empty or
  ``1`` — stage 2a follows ``JACOPY_EMPTY_MEMO`` (on unless the memo is
  off): a refusal that left registry reads (no claim, no event) is kept too,
  but only when no read log was open around the query, and it answers only
  where none is open either;
* ``JACOPY_EMPTY_MEMO_SHADOW=1`` — shadow mode: every query is still
  computed; where the memo WOULD have answered, its answer is compared with
  the computed one (answer, read count, claim count, rule events, exception
  type). A mismatch is counted, the first ones kept (:data:`MISMATCHES`), and
  :class:`ShadowMismatch` (a ``BaseException`` of its own: no engine
  boundary swallows it) is raised;
* ``JACOPY_EMPTY_MEMO_LOG=<path>`` — append the counters (at exit) and every
  shadow mismatch to ``path`` as JSON lines.
"""

from __future__ import annotations

import contextvars
import functools
import os
from fractions import Fraction

__all__ = ["ShadowMismatch", "Observation", "EmptyMemo", "open_memo", "in_kernel", "kernel_entry", "STATS",
           "MISMATCHES", "settings"]


_ON = ("1", "on", "true", "yes")
_OFF = ("0", "off", "false", "no")


def _flag(environ, name: str) -> bool:
    """An opt-in switch: on only for an explicit on value."""
    return environ.get(name, "").strip().lower() in _ON


def _switch(environ, name: str, default: bool) -> bool:
    """A switch that is ``default`` unless set: off for an explicit off value, on for an explicit on value."""
    value = environ.get(name, "").strip().lower()
    if value in _OFF:
        return False
    if value in _ON:
        return True
    return default


def _settings_from(environ) -> tuple:
    """``(enabled, shadow, reads, log)`` from an environment mapping. The memo (stage 1) is on unless
    ``JACOPY_EMPTY_MEMO`` is off; stage 2a is on unless ``JACOPY_EMPTY_MEMO_READS`` is off, and its default
    follows the memo's (``JACOPY_EMPTY_MEMO=0`` turns both off). Shadow mode and the log are opt-in."""
    enabled = _switch(environ, "JACOPY_EMPTY_MEMO", True)
    shadow = _flag(environ, "JACOPY_EMPTY_MEMO_SHADOW")
    reads = _switch(environ, "JACOPY_EMPTY_MEMO_READS", enabled)
    log = environ.get("JACOPY_EMPTY_MEMO_LOG") or None
    return enabled, shadow, reads, log


#: use the memo (stage 1), shadow mode (compute every query, compare with the memo's answer), stage 2a
#: (refusals that left reads, only with no read log open around the query), the JSON-lines log of the counters
#: and the shadow mismatches
ENABLED, SHADOW, READS, LOG = _settings_from(os.environ)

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
    """What shadow mode raises when the memo's answer and the computed answer differ (the mismatch is its
    message). A ``BaseException`` of its own, not a ``JacoPyError``: an engine boundary may catch an
    ``Exception``, and every boundary of the library lets a non-``Exception`` through
    (:func:`jacopy.core.interrupt.caller_interrupt`). Not ``SystemExit``: a thread reports it (a ``SystemExit``
    ends a thread silently), and it is never confused with the caller's ``sys.exit()``. A diagnostic of shadow
    mode only (off by default)."""


# --------------------------------------------------------------------- #
# the kernel switch                                                     #
# --------------------------------------------------------------------- #

#: set while THE proof kernel runs (:func:`jacopy.proof.result.certify`, the chain replay
#: :func:`jacopy.proof.replay.replay`; :func:`kernel_entry`): no pass memo is opened under it
_KERNEL = contextvars.ContextVar("jacopy_empty_memo_kernel", default=False)


def in_kernel() -> bool:
    """Is THE proof kernel (:func:`~jacopy.proof.result.certify`, the chain replay) running in this context?"""
    return _KERNEL.get()


def kernel_entry(fn):
    """Mark ``fn`` as an entry of THE proof kernel: while it runs (in this context, nested calls included) the
    pass memo is never opened, and the kernel reads no cached judgment a memo-answered pass computed
    (:func:`memo_answers`)."""

    @functools.wraps(fn)
    def kernel(*args, **kwargs):
        token = _KERNEL.set(True)
        try:
            return fn(*args, **kwargs)
        finally:
            _KERNEL.reset(token)

    return kernel


#: the mark a judgment cache puts on the key of an answer computed while :func:`memo_answers` held
MEMO_ANSWERED = ("computed while the pass memo answered",)


def memo_answers() -> bool:
    """Would a pass opened now take the memo's answers (the memo on, not in shadow mode, outside the kernel)?
    A judgment cache the kernel reads (:func:`jacopy.proof.result.library_reading`,
    :func:`jacopy.proof.result.engine_zero`) keeps an answer computed while this holds under a key marked
    :data:`MEMO_ANSWERED`, which the kernel never looks up: THE kernel's verdict never rests on the memo."""
    return ENABLED and not SHADOW and not _KERNEL.get()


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
_ENGINE_EPOCH = _REGISTRY_EPOCH = _READS = _PENDING = _RUN_TOKEN = _EXPR = _BOUND_VAR = _REGISTRY = None


def _bind() -> None:
    global _ENGINE_EPOCH, _REGISTRY_EPOCH, _READS, _PENDING, _RUN_TOKEN, _EXPR, _BOUND_VAR, _REGISTRY
    if _EXPR is not None:
        return
    from jacopy.central.objects.kind import _run_token  # noqa: WPS433
    from jacopy.core.binding import BoundVar  # noqa: WPS433
    from jacopy.core.expr import Expr  # noqa: WPS433
    from jacopy.core.registry import _EPOCH, _READS as reads, PropertyRegistry  # noqa: WPS433
    from jacopy.proof.expansion import _ENGINE_EPOCH as engine_epoch  # noqa: WPS433
    from jacopy.proof.theorems import _PENDING as pending  # noqa: WPS433

    _ENGINE_EPOCH, _REGISTRY_EPOCH, _READS, _PENDING = engine_epoch, _EPOCH, reads, pending
    _RUN_TOKEN, _BOUND_VAR, _REGISTRY = _run_token, BoundVar, PropertyRegistry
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


_PURE, _READS_N, _CLAIMS_N, _RAISED, _UPPER_FREE, _MOVED, _START = range(7)


class Observation:
    """What the firing gate saw during ONE query (handed to ``_firings``
    beside its arguments). ``pure``: no match, no claim, no event, no
    abstraction, nothing moved; ``reads``: the length of the gate's read log;
    ``upper_free``: no read log was open around the query (stage 2a). One
    query's record (a fresh object per query, never shared): its fields live
    in one list."""

    __slots__ = ("_rec",)

    def __init__(self) -> None:
        self._rec = [False, -1, -1, False, False, False, None]

    pure = property(lambda self: self._rec[_PURE])
    reads = property(lambda self: self._rec[_READS_N])
    claims = property(lambda self: self._rec[_CLAIMS_N])
    raised = property(lambda self: self._rec[_RAISED])
    upper_free = property(lambda self: self._rec[_UPPER_FREE])
    moved = property(lambda self: self._rec[_MOVED])

    def begin(self) -> None:
        rec = self._rec
        rec[_UPPER_FREE] = not getattr(_READS, "stack", None)
        rec[_START] = (_ENGINE_EPOCH[0], _REGISTRY_EPOCH[0], _PENDING.get())

    def end(self, out, matched: bool, raised: bool, reads: int, claims: int, foreign) -> None:
        rec = self._rec
        start = rec[_START]
        moved = not (start is not None and start[0] == _ENGINE_EPOCH[0] and start[1] == _REGISTRY_EPOCH[0]
                     and start[2] is _PENDING.get())
        rec[_READS_N] = reads
        rec[_CLAIMS_N] = claims
        rec[_RAISED] = raised
        rec[_MOVED] = moved
        rec[_PURE] = not out and not matched and not raised and claims == 0 and foreign is not True and not moved


# --------------------------------------------------------------------- #
# the key                                                               #
# --------------------------------------------------------------------- #


#: what the key encoder returns for a value it does not read (a caller's node, value or range): the site bypasses
_NO = ("no key",)
#: ``id(class) -> (class, bool)``: is the class the library's own (nodes and values)
_LIBRARY: dict = {}


def _library_rule(d) -> bool:
    """Is ``d`` a library rule (THE trust helper)? A test may patch this to
    make an artificial rule count as the library's."""
    from jacopy.proof.expansion import is_library_rule  # noqa: WPS433

    return is_library_rule(d)


def _is_library_class(cls) -> bool:
    from jacopy.core.trust import is_library_class  # noqa: WPS433

    return is_library_class(cls)


def _library(cls) -> bool:
    hit = _LIBRARY.get(id(cls))
    if hit is not None and hit[0] is cls:
        return hit[1]
    ok = _is_library_class(cls)
    _LIBRARY[id(cls)] = (cls, ok)
    return ok


_FIELD_VALUES = []


def _field_values(node):
    """THE library's reading of a node's stored fields (:func:`jacopy.core.fields.field_values`: every set slot
    along the MRO and every ``__dict__`` entry; the per-node cache is not a field)."""
    if not _FIELD_VALUES:
        from jacopy.core.fields import field_values  # noqa: WPS433

        _FIELD_VALUES.append(field_values)
    return _FIELD_VALUES[0](node)


class EmptyMemo:
    """The memo of ONE expansion pass (see the module docstring)."""

    # the memo is ONE pass's local object (never shared between threads or passes); its changing state lives in
    # its containers: ``state`` = [stamp, inert, predicted]
    __slots__ = ("engine", "table", "nodes", "intern", "keep", "cands", "state")

    def __init__(self, engine) -> None:
        _bind()
        self.engine = engine
        self.table: dict = {}
        self.nodes: dict = {}
        self.intern: dict = {}
        self.keep: list = []
        self.cands: dict = {}
        self.state = [None, False, None]

    # -- the stamp ------------------------------------------------------ #

    def refresh(self) -> None:
        """Read the stamp; empty the memo when it moved."""
        now = _stamp()
        state = self.state
        if _same_stamp(now, state[0]):
            return
        if self.table:
            _count("cleared")
        self._clear()
        state[0] = now
        state[1] = not self._usable()

    def _clear(self) -> None:
        self.table.clear()
        self.cands.clear()
        self.nodes.clear()
        self.intern.clear()
        self.keep.clear()

    def _usable(self) -> bool:
        """Whether the context lets the memo answer at all: no inherited
        claim collector (a nested computation about an outer site), and
        the context's and the engine's registries of the library's exact
        class."""
        from jacopy.core.index import _STARTS  # noqa: WPS433
        from jacopy.proof.registry_facts import current_context  # noqa: WPS433

        if _STARTS.get()[1]:
            _count("bypass:inherited-collector")
            return False
        ctx = current_context()
        regs = [ctx[0] if ctx else None, getattr(self.engine, "_registry", None)]
        for reg in regs:
            why = None if reg is None else _registry_refusal(reg)
            if why is not None:
                _count("bypass:" + why)
                return False
        return True

    # -- the key -------------------------------------------------------- #

    def _candidates_refusal(self, site):
        """Why the candidates of ``site`` make it bypass the memo (``"rule"``: a caller's rule; ``"registry"`` /
        ``"predicate"``: a registry a rule holds), or ``None``. Judged once per site class while the stamp stands."""
        t = type(site)
        hit = self.cands.get(t, False)
        if hit is not False:
            return hit
        from jacopy.algebra.derivation import Act  # noqa: WPS433

        why = None
        rules = [d for _, d in self.engine._candidates(site)]
        if isinstance(site, Act):
            from jacopy.proof.expansion import _SCALAR_CONTRACT  # noqa: WPS433

            rules.append(_SCALAR_CONTRACT)
        for d in rules:
            if not _library_rule(d):
                why = "rule"
                break
            for reg in _held_registries(d):
                why = _registry_refusal(reg)
                if why is not None:
                    break
            if why is not None:
                break
        self.cands[t] = why
        return why

    def node(self, x):
        """The number of ``x``'s tree in this memo: equal numbers = the same class and the same stored fields, all
        the way down. :data:`_NO` for a node of a caller's class or holding a value the encoder does not read."""
        hit = self.nodes.get(id(x))
        if hit is not None and hit[0] is x:
            return hit[1]
        t = type(x)
        if not _library(t):
            return _NO
        parts = [t]
        for name, v in _field_values(x):
            e = self.enc(v)
            if e is _NO:
                return _NO
            parts.append((name, e))
        flat = tuple(parts)
        no = self.intern.get(flat)
        if no is None:
            no = len(self.intern)
            self.intern[flat] = no
        self.nodes[id(x)] = (x, no)
        return no

    def _all(self, t, values):
        out = [t]
        for x in values:
            e = self.enc(x)
            if e is _NO:
                return _NO
            out.append(e)
        return tuple(out)

    def enc(self, v):
        """A plain, hashable encoding of a field value (no caller's ``__eq__`` / ``__hash__`` is asked), or
        :data:`_NO`."""
        t = type(v)
        if t is str:
            return v
        if isinstance(v, _EXPR):
            return self.node(v)
        if t is tuple or t is list or t is frozenset or t is set:
            return self._all(t, v)  # a set in iteration order (finer than set equality)
        if t is int or t is bool or t is bytes or t is complex:
            return (t, v)
        if v is None:
            return None
        if t is float:
            return (t, v.hex())
        if t is Fraction:
            return (t, v.numerator, v.denominator)
        if t is dict:
            return self._all(t, [x for item in v.items() for x in item])
        if t is _BOUND_VAR:
            e = self.enc(v.key)
            return _NO if e is _NO else ("bound-var", v.sort, e)
        if t is _REGISTRY and v.has_predicate_declarations():
            return _NO  # a registry with a caller's predicate declaration answers by the caller's code
        if (isinstance(v, type) and _library(v)) or _library(t):
            self.keep.append(v)  # its id is not reused while the memo stands
            return ("is", id(v))
        return _NO

    def key(self, site, scope):
        """The memo key of ``site`` under ``scope``, or ``None`` (bypass)."""
        if self.state[1]:
            return None
        try:
            why = self._candidates_refusal(site)
            if why is not None:
                _count("bypass:" + why)
                return None
            n = self.node(site)
            if n is _NO:
                _count("bypass:node")
                return None
            bindings = scope._bindings
            if not bindings:
                return n
            out = [n]
            for var, dummy, range_ in bindings:
                entry = (self.enc(var), self.node(dummy), self.enc(range_))
                if entry[0] is _NO or entry[1] is _NO or entry[2] is _NO:
                    _count("bypass:scope")
                    return None
                out.append(entry)
            return tuple(out)
        except RecursionError:
            _count("bypass:depth")
            return None

    # -- the queries ---------------------------------------------------- #

    def skips(self, key) -> bool:
        """Does the memo answer ``key`` ("no rule here")? In shadow mode it
        never does; it remembers what it would have answered."""
        _count("queries")
        state = self.state
        state[2] = None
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
            state[2] = entry
            _count("shadow:would-hit")
            return False
        _count("hits")
        return True

    def observation(self, key):
        return None if key is None else Observation()

    def after(self, site, scope, key, obs, step) -> None:
        """After a computed query: compare (shadow), keep a pure refusal,
        re-read the stamp."""
        if self.state[2] is not None:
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
        """A computed query raised (never kept). The caller's interrupt (a
        time limit, ``KeyboardInterrupt``; :func:`~jacopy.core.interrupt.caller_interrupt`)
        is no answer of the site: it is not compared (it would land wherever
        the computation stands) and propagates unchanged."""
        if key is not None:
            _count("unstored:exception")
        if self.state[2] is not None:
            from jacopy.core.interrupt import caller_interrupt  # noqa: WPS433

            if caller_interrupt(exc):
                self.state[2] = None
                _count("shadow:interrupted")
                return
            self._compare(site, scope, key, None, None, exc)

    def _store(self, key, reads) -> None:
        if len(self.table) >= MAX_ENTRIES or len(self.nodes) >= 4 * MAX_ENTRIES:
            _count("full")
            self._clear()
            return  # the key's node numbers were just dropped
        self.table[key] = reads
        _count("stored")

    def _compare(self, site, scope, key, obs, step, exc) -> None:
        predicted = self.state[2]
        self.state[2] = None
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
            "differs": diff, "stamp": repr(self.state[0])[:300],
        }
        if len(MISMATCHES) < MISMATCH_KEEP:
            MISMATCHES.append(record)
        _log(dict(record, kind="mismatch"))
        raise ShadowMismatch(f"empty-memo shadow mismatch: {diff} at {record['site'][:200]}") from exc


def _text(x) -> str:
    try:
        inner = getattr(x, "_repr_inner", None)
        return (inner() if inner is not None else repr(x))[:400]
    except Exception as exc:  # noqa: BLE001 - a diagnostic only
        from jacopy.core.interrupt import caller_interrupt  # noqa: WPS433

        if caller_interrupt(exc):
            raise
        return f"<{type(x).__name__}>"


def _registry_refusal(reg):
    """Why the memo may not rest on the answers of ``reg``, or ``None``. ``"registry"``: not of the library's exact
    class (a subclass may answer by its own code). ``"predicate"``: it holds a caller's PREDICATE declaration
    (:meth:`~jacopy.core.registry.PropertyRegistry.declare_for_predicate`): its answer is the caller's code's,
    which may read a node's identity or outside state, not a function of the node's fields and the registry's
    version (a declaration made later moves the registry epoch, so the context is judged again)."""
    from jacopy.core.registry import PropertyRegistry  # noqa: WPS433

    if type(reg) is not PropertyRegistry:
        return "registry"
    if reg.has_predicate_declarations():
        return "predicate"
    return None


def _held_registries(rule) -> list:
    """The registries a rule holds: its stored fields, and the stored fields of the non-node objects among them
    (a structure, an algebra, a calculus holding its own registry)."""
    from jacopy.core.registry import PropertyRegistry  # noqa: WPS433

    out = []
    for _, v in _field_values(rule):
        if isinstance(v, PropertyRegistry):
            out.append(v)
        elif not isinstance(v, (_EXPR, str, int, float, tuple, list, dict, frozenset, set, type)) and v is not None:
            out.extend(w for _, w in _field_values(v) if isinstance(w, PropertyRegistry))
    return out


def open_memo(engine):
    """The memo of one pass of ``engine``, or ``None``: off, not the
    library's exact engine, or inside the proof kernel."""
    if not (ENABLED or SHADOW):
        return None
    from jacopy.proof.expansion import ExpansionEngine  # noqa: WPS433

    if type(engine) is not ExpansionEngine:
        return None
    if _KERNEL.get():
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
    except OSError as exc:  # a diagnostic log that cannot be written is not the proof's business
        from jacopy.core.interrupt import caller_interrupt  # noqa: WPS433

        if caller_interrupt(exc):
            raise


def _at_exit() -> None:
    _log({"kind": "stats", "pid": os.getpid(), "settings": settings(), "stats": dict(STATS),
          "mismatches": len(MISMATCHES)})


if LOG:
    import atexit

    atexit.register(_at_exit)
