"""The expansion pass memo (K-SAG F26 I3, :mod:`jacopy.proof.empty_memo`): the fixes of its adversarial review.

* a caller's PREDICATE declaration (an answer that is a function of the node's identity or of outside state, not
  of its fields and the registry version) makes the memo step aside;
* :class:`~jacopy.proof.empty_memo.ShadowMismatch` is a class of its own (never confused with ``SystemExit``,
  never silently swallowed by a thread);
* the kernel switch is a context variable set by :func:`~jacopy.proof.result.certify` and the chain replay;
* the kernel never reads a cached answer computed by a pass that could take the memo's answers;
* each condition of the purity, the key and the stamp has a test that turns red when it is dropped.

Every chain test runs the same normalization with the memo off, on and in shadow mode and asks for the same
chain.
"""
from __future__ import annotations

import pytest

from jacopy.algebra.derivation import Act
from jacopy.central.objects import functions, vector_fields
from jacopy.central.objects.kind import typing_run
from jacopy.core.expr import Sum, Symbol
from jacopy.core.properties import Scalar
from jacopy.core.registry import PropertyRegistry
from jacopy.proof import empty_memo as M
from jacopy.proof.expansion import ExpansionEngine
from jacopy.proof.normalize import StopReason, normalize

MODES = ("off", "on", "shadow")


def _set_mode(monkeypatch, mode, *, reads=False, library_like=False):
    monkeypatch.setattr(M, "ENABLED", mode == "on")
    monkeypatch.setattr(M, "SHADOW", mode == "shadow")
    monkeypatch.setattr(M, "READS", reads)
    monkeypatch.setattr(M, "LOG", None)
    monkeypatch.setattr(M, "MISMATCHES", [])
    if library_like:
        monkeypatch.setattr(M, "_library_rule", lambda d: True)
    M.STATS.clear()


def _fp(nf):
    return (
        nf.expr._repr_inner(), StopReason(nf.stopped_by).value, len(nf.chain),
        tuple((st.rule, st.before._repr_inner(), st.after._repr_inner(), len(getattr(st, "registry_facts", ()) or ()))
              for st in nf.chain),
    )


def _norm(eng, expr, reg, passes=(), **kw):
    with typing_run():
        return _fp(normalize(eng, expr, reg, passes=passes, record=True, rounds=6, **kw))


def _all_modes(monkeypatch, build, *, library_like=False, reads=False):
    out, stats = {}, {}
    for mode in MODES:
        _set_mode(monkeypatch, mode, reads=reads, library_like=library_like)
        eng, expr, reg, passes = build()
        try:
            out[mode] = _norm(eng, expr, reg, passes)
        except M.ShadowMismatch as exc:
            out[mode] = ("shadow mismatch", str(exc))
        stats[mode] = dict(M.STATS)
    return out, stats


def _same_everywhere(monkeypatch, build, *, library_like=False, reads=False):
    out, stats = _all_modes(monkeypatch, build, library_like=library_like, reads=reads)
    assert out["on"] == out["off"], (out, stats)
    assert out["shadow"] == out["off"], (out, stats)
    assert stats["shadow"].get("shadow:mismatch", 0) == 0
    return out["off"], stats


# --------------------------------------------------------------------- #
# 1. a caller's predicate declaration                                    #
# --------------------------------------------------------------------- #


def _identity_predicate(where):
    """``c1 == c2`` (same fields, different objects); a predicate declares ``Scalar`` on ``c2`` only, by
    identity. The Scalar contract turns ``X(c2)`` into 0 and leaves ``X(c1)``: equal sites, different answers.
    ``where``: the registry holding the predicate is the engine's (and the context's), or a rule's own."""
    def build():
        reg = PropertyRegistry()
        (X,) = vector_fields("X")
        c1, c2 = Symbol("c"), Symbol("c")
        assert c1 == c2
        if where == "engine":
            reg.declare_for_predicate(lambda e: e is c2, Scalar())
            return ExpansionEngine([], registry=reg), Sum(Act(X, c1), Act(X, c2)), reg, ()
        from jacopy.proof.expansion import Definition

        own = PropertyRegistry()
        own.declare_for_predicate(lambda e: e is c2, Scalar())

        class OwnScalar(Definition):
            """``X(e) -> 0`` when ``e`` is Scalar in the rule's own registry (an unlogged peek)."""

            name = "test: X(e) -> 0 when e is Scalar in the rule's registry"
            anchor = Act

            def __init__(self):
                self._registry = own

            def matches(self, expr):
                return self._registry.peek(expr.children[1], Scalar) is not None

            def rewrite(self, expr):
                from jacopy.core.expr import Integer

                return Integer(0)

        return ExpansionEngine([OwnScalar()], registry=reg), Sum(Act(X, c1), Act(X, c2)), reg, ()

    return build


@pytest.mark.parametrize("reads", (False, True))
def test_identity_predicate_on_the_engine_registry(monkeypatch, reads):
    chain, stats = _same_everywhere(monkeypatch, _identity_predicate("engine"), reads=reads)
    assert chain[2] == 1 and chain[0] == "(X(c) + 0)"
    assert stats["on"].get("bypass:predicate", 0) >= 1 and stats["on"].get("hits", 0) == 0


@pytest.mark.parametrize("reads", (False, True))
def test_identity_predicate_on_a_rules_registry(monkeypatch, reads):
    chain, stats = _same_everywhere(monkeypatch, _identity_predicate("rule"), library_like=True, reads=reads)
    assert chain[2] == 1
    assert stats["on"].get("bypass:predicate", 0) >= 1  # the rule's sites (other sites may still be answered)


def test_predicate_declared_mid_pass_turns_the_memo_aside(monkeypatch):
    """A predicate declared by a (bypassed) caller rule in the middle of a walk: from then on the memo steps
    aside (the stamp moved; the context is judged again)."""
    from jacopy.proof.expansion import Definition

    def build():
        reg = PropertyRegistry()
        (X,) = vector_fields("X")
        (k,) = functions("k", registry=reg)
        c1, c2 = Symbol("c"), Symbol("c")

        class DeclaresAtK(Definition):
            name = "test: declares a predicate at k, never fires"
            anchor = Symbol

            def matches(self, expr):
                if expr == k and not getattr(self, "_done", False):
                    self._done = True
                    reg.declare_for_predicate(lambda e: e is c2, Scalar())
                return False

            def rewrite(self, expr):
                return expr

        return ExpansionEngine([DeclaresAtK()], registry=reg), Sum(Act(X, c1), k, Act(X, c1), Act(X, c2)), reg, ()

    chain, stats = _same_everywhere(monkeypatch, build)
    assert chain[2] == 1


# --------------------------------------------------------------------- #
# 2. ShadowMismatch is a class of its own                                #
# --------------------------------------------------------------------- #


def _raises_once_at_x():
    """A rule that raises at ``x`` on its first call and fires there afterwards (an impure refusal first)."""
    from jacopy.proof.expansion import Definition, ExplicitAssumption

    reg = PropertyRegistry()
    x, y, y2 = functions("x y y2", registry=reg)

    class RaisesThenFires(Definition):
        name = "test: raises once at x, then x -> y2"
        anchor = Symbol

        def matches(self, expr):
            if expr != x:
                return False
            self._calls = getattr(self, "_calls", 0) + 1
            if self._calls <= 1:
                raise ValueError("first call")
            return True

        def rewrite(self, expr):
            return y2

    return ExpansionEngine([RaisesThenFires(), ExplicitAssumption(y, y2)], registry=reg), Sum(x, y), reg, ()


def _provoke_mismatch(monkeypatch):
    """Shadow mode with the "no rule event" purity condition dropped: the next normalization disagrees."""
    real_end = M.Observation.end

    def lax_end(self, out, matched, raised, reads, claims, foreign):
        real_end(self, out, matched, False, reads, claims, foreign)

    _set_mode(monkeypatch, "shadow", library_like=True)
    monkeypatch.setattr(M.Observation, "end", lax_end)


def test_shadow_mismatch_is_its_own_base_exception():
    assert issubclass(M.ShadowMismatch, BaseException)
    assert not issubclass(M.ShadowMismatch, (Exception, SystemExit, KeyboardInterrupt))
    assert M.ShadowMismatch is not SystemExit


def test_shadow_mismatch_never_catches_sys_exit():
    import sys

    with pytest.raises(SystemExit) as info:
        try:
            sys.exit(3)
        except M.ShadowMismatch:  # must not catch the caller's exit
            pytest.fail("ShadowMismatch caught sys.exit()")
    assert info.value.code == 3


def test_shadow_mismatch_is_reported_by_a_thread(monkeypatch):
    """A mismatch in a worker thread is reported by the default ``threading.excepthook`` (which ends a thread
    raising ``SystemExit`` silently)."""
    import io
    import sys
    import threading

    _provoke_mismatch(monkeypatch)
    seen = []
    text = io.StringIO()

    def hook(args):
        seen.append(args.exc_type)
        real_err = sys.stderr
        sys.stderr = text
        try:
            threading.__excepthook__(args)  # the default hook, writing to ``text``
        finally:
            sys.stderr = real_err

    monkeypatch.setattr(threading, "excepthook", hook)
    done = []

    def work():
        eng, expr, reg, passes = _raises_once_at_x()
        _norm(eng, expr, reg, passes)
        done.append(True)

    t = threading.Thread(target=work)
    t.start()
    t.join()
    assert seen == [M.ShadowMismatch] and not done
    assert M.STATS.get("shadow:mismatch", 0) == 1
    assert "ShadowMismatch" in text.getvalue()  # reported, not swallowed


def test_shadow_mismatch_passes_every_library_boundary(monkeypatch):
    _provoke_mismatch(monkeypatch)
    eng, expr, reg, passes = _raises_once_at_x()
    with pytest.raises(M.ShadowMismatch, match="shadow mismatch"):
        _norm(eng, expr, reg, passes)


# --------------------------------------------------------------------- #
# 3. the kernel switch is a context variable                             #
# --------------------------------------------------------------------- #


def _inverse_power_goal(k):
    """A goal holding ``(f + k·g − g)^(-1)``: the kernel's definedness judgment normalizes the base."""
    from jacopy.core.expr import Integer, Neg, Power, Product

    reg = PropertyRegistry()
    f, g = functions("f g", registry=reg)
    return Power(Sum(f, Product(Integer(k), g), Neg(g)), Integer(-1)), reg


def _spy_kernel(monkeypatch):
    """Count the memos opened while :func:`~jacopy.proof.result.certify` runs (a depth counter around the
    module's ``certify``, which every entry looks up at call time)."""
    from jacopy.proof import result as R

    depth, opened = [0], []
    real_certify, real_open = R.certify, M.open_memo

    def certify(*a, **k):
        depth[0] += 1
        try:
            return real_certify(*a, **k)
        finally:
            depth[0] -= 1

    def open_memo(engine):
        memo = real_open(engine)
        if memo is not None and depth[0]:
            opened.append(memo)
        return memo

    monkeypatch.setattr(R, "certify", certify)
    monkeypatch.setattr(M, "open_memo", open_memo)
    return opened


def test_kernel_switch_survives_a_replaced_code_object(monkeypatch):
    """IPython's ``%autoreload`` replaces a function's ``__code__``; the kernel is still recognized (it was a
    frozen set of code objects found on the stack)."""
    import inspect

    from jacopy.proof import prove
    from jacopy.proof import result as R

    _set_mode(monkeypatch, "on")
    P, reg = _inverse_power_goal(2)
    prove(P, P, registry=reg)  # the first use (a lazily built kernel table, if any, is built here)
    inner = inspect.unwrap(R.certify)
    opened = _spy_kernel(monkeypatch)
    monkeypatch.setattr(inner, "__code__", inner.__code__.replace())
    M.STATS.clear()
    P, reg = _inverse_power_goal(3)
    prove(P, P, registry=reg)
    assert M.STATS.get("off:kernel", 0) >= 1  # passes were asked for inside the kernel ...
    assert opened == []  # ... and none was opened


def test_kernel_switch_is_set_by_certify_and_replay(monkeypatch):
    from jacopy.proof import replay as RP
    from jacopy.proof import result as R

    seen = []

    def look(*_a, **_k):
        seen.append(M.in_kernel())
        raise _Stop()

    class _Stop(BaseException):
        pass

    from types import SimpleNamespace

    assert M.in_kernel() is False
    monkeypatch.setattr(R, "_context_registry", look)  # the first thing certify asks
    with pytest.raises(_Stop):
        R.certify(R.Goal(Symbol("a"), Symbol("a")), R.ProofChain([]))
    monkeypatch.setattr(RP, "same_value", look)  # the first thing replay asks of a step
    step = SimpleNamespace(before=Symbol("a"), after=Symbol("a"), rule="r", registry_facts=())
    with pytest.raises(_Stop):
        RP.replay(Symbol("a"), [step])
    assert seen == [True, True]
    assert M.in_kernel() is False


# --------------------------------------------------------------------- #
# 4. the kernel reads no cached answer a memo-answered pass computed      #
# --------------------------------------------------------------------- #


def _cache_spy(monkeypatch, name):
    """Spy on ``result.<name>`` (``library_reading`` / ``engine_zero``): per call, whether the kernel runs and
    whether the call computed (a pass was opened, or refused inside the kernel) or answered from its cache; and
    where each base was last computed (in the kernel or outside it, with the memo on)."""
    from jacopy.proof import result as R

    depth, log, last = [0], [], {}
    real_certify, real = R.certify, getattr(R, name)

    def certify(*a, **k):
        depth[0] += 1
        try:
            return real_certify(*a, **k)
        finally:
            depth[0] -= 1

    def work():
        return M.STATS.get("passes", 0) + M.STATS.get("off:kernel", 0)

    def spy(b, *rest, **kw):
        key = R._identity_key(b)
        before = work()
        out = real(b, *rest, **kw)
        computed = work() > before
        if computed:
            last[key] = depth[0] > 0
        log.append((depth[0] > 0, computed, last.get(key)))
        return out

    monkeypatch.setattr(R, "certify", certify)
    monkeypatch.setattr(R, name, spy)
    return log


def _kernel_read_a_memo_answer(log):
    return [e for e in log if e[0] and not e[1] and e[2] is False]


@pytest.mark.parametrize("mode", ("on", "off"))
def test_kernel_reads_no_memo_computed_engine_zero(monkeypatch, mode):
    """``_ENGINE_ZERO_RUN``: the entry gate asks the proving engine whether ``g + f − g`` is zero with the memo
    on; THE kernel asks again and must compute its own answer (memo off under it)."""
    from jacopy.core.expr import Integer, Neg, Power
    from jacopy.proof import prove
    from jacopy.proof.expansion import ExplicitAssumption

    _set_mode(monkeypatch, mode)
    log = _cache_spy(monkeypatch, "engine_zero")
    reg = PropertyRegistry()
    f, g, h = functions("f g h", registry=reg)
    eng = ExpansionEngine([ExplicitAssumption(f, h)], registry=reg)
    P = Power(Sum(g, f, Neg(g)), Integer(-1))
    r = prove(P, P, engine=eng, registry=reg)
    assert any(e[0] for e in log)  # the kernel asked
    assert _kernel_read_a_memo_answer(log) == []
    if mode == "on":
        assert any(not e[0] and e[1] for e in log)  # the entry computed it with the memo on
    assert r.status == "RESIDUAL"


@pytest.mark.parametrize("mode", ("on", "off"))
def test_kernel_reads_no_memo_computed_library_reading(monkeypatch, mode):
    """``_ZERO_MEMO`` (process-wide): the library zero judgment of ``f + 2g − g`` computed outside the kernel
    with the memo on is not what THE kernel reads."""
    from jacopy.proof import prove

    _set_mode(monkeypatch, mode)
    log = _cache_spy(monkeypatch, "library_reading")
    P, reg = _inverse_power_goal(2)
    r = prove(P, P, registry=reg)
    assert any(e[0] for e in log)
    assert _kernel_read_a_memo_answer(log) == []
    assert r.status == "RESIDUAL"


def test_kernel_reads_the_cache_with_the_memo_off(monkeypatch):
    """With the memo off nothing changes: the kernel answers from the cache the entry filled (no recomputation;
    the cost of the fix is paid only with the memo on)."""
    from jacopy.proof import prove

    _set_mode(monkeypatch, "off")
    computed = []
    from jacopy.proof import result as R

    real_normalize_lr = R.library_reading
    depth = [0]
    real_certify = R.certify

    def certify(*a, **k):
        depth[0] += 1
        try:
            return real_certify(*a, **k)
        finally:
            depth[0] -= 1

    def spy(b, registry=None):
        memo = R._ZERO_MEMO_NONE if registry is None else (R._ZERO_MEMO or {}).get(registry, {})
        key = R._identity_key(b) if registry is None else (registry.version, R._identity_key(b))
        computed.append((depth[0] > 0, key, key not in memo))
        return real_normalize_lr(b, registry)

    monkeypatch.setattr(R, "certify", certify)
    monkeypatch.setattr(R, "library_reading", spy)
    P, reg = _inverse_power_goal(4)
    prove(P, P, registry=reg)
    outside = {key for kernel, key, miss in computed if not kernel and miss}
    again = [miss for kernel, key, miss in computed if kernel and key in outside]
    assert outside and again and not any(again)  # what the entry computed, the kernel read from the cache
