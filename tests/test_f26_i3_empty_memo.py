"""THE expansion pass memo of pure refusals (K-SAG F26 I3, :mod:`jacopy.proof.empty_memo`).

Within ONE expansion pass a site whose firing-gate answer was observed to be a pure refusal is not asked again
while its key (every stored field of its tree, and its scope) and the memo's stamp (engine epoch, registry
epoch, proof context, the gate's context variables) are unchanged. The memo must never change a chain: every
test here runs the same normalization with the memo off, on, and in shadow mode (every query computed and
compared with what the memo would have answered) and asks for the same chain.

The attacks of the design review (``ic_takas``: two ``==``-equal sites with different display names and a rule
that reads the name; ``damga_orta``: a caller's rule that declares in the middle of a walk; ``alfa_yon``,
``aralik_delta``; the seven ``x … x1`` scenarios) are here, each also with its rules counted as the library's
(``empty_memo._library_rule`` patched), so that the memo answers where a caller's rule would make it step aside.
"""
from __future__ import annotations

import pytest

from jacopy.algebra.derivation import Act
from jacopy.algebra.lie_bracket_vf import LieBracketVF, lie_bracket_vf
from jacopy.central.objects import forms, functions, vector_fields
from jacopy.central.objects.frame import FrameIndex, frame, kronecker_delta
from jacopy.central.objects.interior import Interior
from jacopy.central.objects.kind import typing_run
from jacopy.core.expr import Integer, Neg, Sum, Symbol
from jacopy.core.indexed_sum import IndexedSum
from jacopy.core.pairing import Pairing
from jacopy.core.properties import Scalar
from jacopy.core.registry import PropertyRegistry, track_reads
from jacopy.proof import empty_memo as M
from jacopy.proof.expansion import Definition, ExpansionEngine, ExplicitAssumption, default_engine, rule_incidents
from jacopy.proof.normalize import StopReason, normalize

MODES = ("off", "on", "shadow")


def _set_mode(monkeypatch, mode, *, reads=False, library_like=False):
    monkeypatch.setattr(M, "ENABLED", mode == "on")
    monkeypatch.setattr(M, "SHADOW", mode == "shadow")
    monkeypatch.setattr(M, "READS", reads)
    if library_like:
        monkeypatch.setattr(M, "_library_rule", lambda d: True)
    M.STATS.clear()


def _fp(nf):
    """The chain of a normal form, as text (rule, before, after, number of recorded facts)."""
    return (
        nf.expr._repr_inner(), StopReason(nf.stopped_by).value, len(nf.chain),
        tuple((st.rule, st.before._repr_inner(), st.after._repr_inner(), len(getattr(st, "registry_facts", ()) or ()))
              for st in nf.chain),
    )


def _norm(eng, expr, reg, passes=(), **kw):
    with typing_run():
        return _fp(normalize(eng, expr, reg, passes=passes, record=True, rounds=6, **kw))


def _all_modes(monkeypatch, build, *, library_like=False, reads=False):
    """``build()`` → (engine, expr, registry, passes); the chain in every mode (fresh objects per mode)."""
    out = {}
    stats = {}
    for mode in MODES:
        _set_mode(monkeypatch, mode, reads=reads, library_like=library_like)
        eng, expr, reg, passes = build()
        out[mode] = _norm(eng, expr, reg, passes)
        stats[mode] = dict(M.STATS)
    return out, stats


def _same_everywhere(monkeypatch, build, *, library_like=False, reads=False):
    out, stats = _all_modes(monkeypatch, build, library_like=library_like, reads=reads)
    assert out["on"] == out["off"], (out, stats)
    assert out["shadow"] == out["off"], (out, stats)
    assert stats["shadow"].get("shadow:mismatch", 0) == 0
    return out["off"], stats


# --------------------------------------------------------------------- #
# the attacks of the design review                                      #
# --------------------------------------------------------------------- #


def _ic_takas(names, letters="X Y M"):
    from jacopy.packages.drinfeld.tilde_calculus import InteriorAnticommuteDefinition

    def build():
        reg = PropertyRegistry()
        X, Y, W = vector_fields(letters)
        (om,) = forms("ω", degree=2)
        sites = []
        for name in names:
            V = lie_bracket_vf(X, Y) if name is None else lie_bracket_vf(X, Y, name=name)
            sites.append(Act(Interior(V), Act(Interior(W), om)))
        assert sites[0] == sites[1]
        eng = ExpansionEngine([InteriorAnticommuteDefinition()], registry=reg)
        return eng, Sum(*sites), reg, ()

    return build


@pytest.mark.parametrize("library_like", (False, True))
def test_ic_takas_equal_sites_with_different_names(monkeypatch, library_like):
    chain, _ = _same_everywhere(monkeypatch, _ic_takas(("A", "Z")), library_like=library_like)
    assert chain[2] == 2  # both equal sites are rewritten (one per name order fix; never one skipped)


@pytest.mark.parametrize("library_like", (False, True))
def test_ic_takas_ham_default_name(monkeypatch, library_like):
    chain, _ = _same_everywhere(monkeypatch, _ic_takas(("A", None), "X Y Q"), library_like=library_like)
    assert chain[2] == 2


class _ByDisplayName(Definition):
    """A rule whose decision reads the display name (what a rule must not do; built here so the memo is tested
    even where the library's own rules were fixed): ``[X,Y]`` named ``Z`` → 0."""

    name = "test: a bracket displayed as Z is zero"
    anchor = LieBracketVF

    def matches(self, expr):
        return expr._repr_inner() == "Z"

    def rewrite(self, expr):
        return Integer(0)


def _by_name():
    reg = PropertyRegistry()
    X, Y = vector_fields("X Y")
    A = lie_bracket_vf(X, Y, name="A")
    Z = lie_bracket_vf(X, Y, name="Z")
    assert A == Z and hash(A) == hash(Z)
    return ExpansionEngine([_ByDisplayName()], registry=reg), Sum(A, Z), reg, ()


def test_key_holds_fields_outside_key_a_name_reading_library_rule(monkeypatch):
    """Z1: the key separates two ``==``-equal sites whose display names differ, whatever a rule reads."""
    chain, stats = _same_everywhere(monkeypatch, _by_name, library_like=True)
    assert chain[2] == 1
    assert stats["on"].get("stored", 0) >= 1  # the A site was kept: the memo was really in use


def _damga_orta(other_registry=False):
    def build():
        reg = PropertyRegistry()
        reg2 = PropertyRegistry() if other_registry else reg
        (Xv,) = vector_fields("X")
        (k,) = functions("k", registry=reg)
        c = Symbol("c")

        class Declares(Definition):
            name = "test: declares Scalar(c) at k, never fires"
            anchor = Symbol

            def matches(self, expr):
                if expr == k and not getattr(self, "_done", False):
                    self._done = True
                    reg2.declare(c, Scalar())
                return False

            def rewrite(self, expr):
                return expr

        rules = [Declares()]
        if other_registry:
            class ReadsOther(Definition):
                """Fires at ``X(c)`` once ``c`` is Scalar in ITS OWN registry (an unlogged peek: a pure refusal)."""

                name = "test: X(c) -> 0 when c is Scalar in the rule's registry"
                anchor = Act

                def __init__(self):
                    self._registry = reg2

                def matches(self, expr):
                    return self._registry.peek(c, Scalar) is not None

                def rewrite(self, expr):
                    return Integer(0)

            rules.append(ReadsOther())
        eng = ExpansionEngine(rules, registry=reg)
        return eng, Sum(Act(Xv, c), k, Act(Xv, c)), reg, ()

    return build


def test_damga_orta_stamp_reread_after_every_unanswered_query(monkeypatch):
    """Z2: a bypassed caller rule declares in the middle of the walk; the next equal site is asked again."""
    chain, _ = _same_everywhere(monkeypatch, _damga_orta())
    assert chain[2] == 2


def test_two_registries_one_changes_mid_pass(monkeypatch):
    chain, _ = _same_everywhere(monkeypatch, _damga_orta(other_registry=True), library_like=True)
    assert chain[2] == 2


def _alfa_yon():
    from jacopy.central.tangent.lie_bracket import BracketOrientationDefinition, LieBracketVF

    reg = PropertyRegistry()
    E = frame("e")
    s, u, a, b = (FrameIndex(n) for n in "suab")
    S1 = IndexedSum(u, E, IndexedSum(s, E, LieBracketVF(E.field(s), E.field(u))))
    S2 = IndexedSum(a, E, IndexedSum(b, E, LieBracketVF(E.field(b), E.field(a))))
    assert S1 == S2
    eng = default_engine(registry=reg)
    eng.register(BracketOrientationDefinition(reg))
    return eng, Sum(S1, S2), reg, ("simplify",)


def test_alfa_yon(monkeypatch):
    _same_everywhere(monkeypatch, _alfa_yon)


def _aralik_delta():
    from jacopy.central.calculus.indexed_rules import KroneckerDeltaValueDefinition

    reg = PropertyRegistry()
    c = FrameIndex("c")
    D = kronecker_delta("c", 1)
    eng = ExpansionEngine([KroneckerDeltaValueDefinition()], registry=reg)
    return eng, Sum(IndexedSum(c, (1, 2), D), IndexedSum(c, (2, 3), D)), reg, ()


def test_aralik_delta(monkeypatch):
    _same_everywhere(monkeypatch, _aralik_delta)


# --------------------------------------------------------------------- #
# the seven ``x … x1`` scenarios of the design note                      #
# --------------------------------------------------------------------- #

def _brackets(order):
    from jacopy.central.tangent.lie_bracket import BracketOrientationDefinition, LieBracketVF

    def build():
        reg = PropertyRegistry()
        E = frame("e")
        s, u = FrameIndex("s"), FrameIndex("u")
        if order == "shadowing":
            B = LieBracketVF(E.field(u), E.field(s))
            expr = Sum(IndexedSum(s, E, IndexedSum(s, E, B)), IndexedSum(s, E, IndexedSum(u, E, B)))
            return ExpansionEngine([BracketOrientationDefinition(reg)], registry=reg), expr, reg, ()
        B = LieBracketVF(E.field(s), E.field(u))
        one = IndexedSum(s, E, IndexedSum(u, E, B))
        two = IndexedSum(u, E, IndexedSum(s, E, B))
        if order == "scope":
            return ExpansionEngine([BracketOrientationDefinition(reg)], registry=reg), Sum(one, two), reg, ()
        eng = default_engine(registry=reg)
        eng.register(BracketOrientationDefinition(reg))
        return eng, Sum(two, one), reg, ("simplify",)

    return build


class _Common(Definition):
    """Fires at a sum whose terms hold both ``a`` and ``b`` (the rule that reads ``x`` and ``x1`` together)."""

    name = "test: x + x1 + … at the common ancestor"
    anchor = Sum

    def __init__(self, a, b):
        self._a, self._b = a, b

    def matches(self, expr):
        return any(c == self._a for c in expr.children) and any(c == self._b for c in expr.children)

    def rewrite(self, expr):
        return Sum(*(c for c in expr.children if c != self._a and c != self._b))


def _x_x1(passes):
    def build():
        reg = PropertyRegistry()
        x, y, z, x1, x2 = functions("x y z x1 x2", registry=reg)
        eng = ExpansionEngine([ExplicitAssumption(y, Sum(x1, x2)), _Common(x, x1)], registry=reg)
        return eng, Sum(x, y, z), reg, passes

    return build


def _pairing_swap():
    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    (X_,) = vector_fields("X")
    (al,) = forms("α", degree=1)

    class ToZero(Definition):
        name = "test: <α, X> -> 0"
        anchor = Pairing

        def matches(self, expr):
            return expr.children == (al, X_)

        def rewrite(self, expr):
            return Integer(0)

    eng = ExpansionEngine([ExplicitAssumption(f, X_), ToZero()], registry=reg)
    return eng, Sum(Pairing(f, al), Neg(al)), reg, ()


def _shared():
    reg = PropertyRegistry()
    x, y = functions("x y", registry=reg)
    return ExpansionEngine([ExplicitAssumption(x, y)], registry=reg), Sum(x, Neg(x), x), reg, ()


SCENARIOS = {
    "scope": _brackets("scope"),
    "scope_range": _brackets("range"),
    "shadowing": _brackets("shadowing"),
    "x_x1_unflattened": _x_x1(()),
    "x_x1_flattened": _x_x1(("simplify",)),
    "pairing_swap": _pairing_swap,
    "shared": _shared,
}


@pytest.mark.parametrize("library_like", (False, True))
@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_x_x1_scenarios(monkeypatch, name, library_like):
    _same_everywhere(monkeypatch, SCENARIOS[name], library_like=library_like)


def test_scope_scenario_fires_once():
    """The wrong-fix witness of the scope component: the same bracket object under ``Σ_s Σ_u`` (kept order,
    no rule) and ``Σ_u Σ_s`` (the orientation rule fires)."""
    eng, expr, reg, passes = SCENARIOS["scope"]()
    assert _norm(eng, expr, reg, passes)[2] == 1


# --------------------------------------------------------------------- #
# purity: what is never kept                                            #
# --------------------------------------------------------------------- #


def _raises_first(fire_after=1):
    def build():
        reg = PropertyRegistry()
        x, y, y2 = functions("x y y2", registry=reg)

        class RaisesThenFires(Definition):
            """Raises at ``x`` on its first call, fires at ``x`` afterwards (a stateful rule)."""

            name = "test: raises once at x, then x -> y2"
            anchor = Symbol

            def matches(self, expr):
                if expr != x:
                    return False
                self._calls = getattr(self, "_calls", 0) + 1
                if self._calls <= fire_after:
                    raise ValueError("first call")
                return True

            def rewrite(self, expr):
                return y2

        eng = ExpansionEngine([RaisesThenFires(), ExplicitAssumption(y, y2)], registry=reg)
        return eng, Sum(x, y), reg, ()

    return build


def test_rule_event_is_never_kept(monkeypatch):
    """A refusal with a rule event (the rule raised) is not pure: asked again in the next step."""
    chain, stats = _same_everywhere(monkeypatch, _raises_first(), library_like=True)
    assert chain[2] == 2
    assert stats["on"].get("unstored:event", 0) >= 1


def test_rule_incidents_and_verdict_same(monkeypatch):
    """Rule exceptions: the incidents (what turns RESIDUAL into ERROR) are the same with and without the memo."""
    seen = {}
    for mode in MODES:
        _set_mode(monkeypatch, mode, library_like=True)
        eng, expr, reg, passes = _raises_first(fire_after=10)()
        with rule_incidents() as log:
            fp = _norm(eng, expr, reg, passes)
        seen[mode] = (fp, [(name, type(exc).__name__) for name, exc in log])
    assert seen["on"] == seen["off"] == seen["shadow"]
    assert seen["off"][1]


class _ReadsAndRefuses(Definition):
    """Refuses everywhere after a LOGGED registry read (a refusal that leaves reads)."""

    name = "test: reads Scalar(site), never fires"
    anchor = Symbol

    def __init__(self, reg):
        self._registry = reg

    def matches(self, expr):
        self._registry.get(expr, Scalar)
        return False

    def rewrite(self, expr):
        return expr


def _reads_build():
    reg = PropertyRegistry()
    x, y, z = functions("x y z", registry=reg)
    eng = ExpansionEngine([_ReadsAndRefuses(reg), ExplicitAssumption(z, y)], registry=reg)
    return eng, Sum(x, y, z, x), reg, ()


@pytest.mark.parametrize("reads", (False, True))
def test_refusal_with_reads_under_an_open_log(monkeypatch, reads):
    """A refusal that read the registry hands its reads to an open enclosing log: it is never skipped there
    (stage 1 keeps only read-free refusals; stage 2a only where no log is open)."""
    logs = {}
    for mode in MODES:
        _set_mode(monkeypatch, mode, reads=reads, library_like=True)
        eng, expr, reg, passes = _reads_build()
        with track_reads() as log:
            fp = _norm(eng, expr, reg, passes)
        logs[mode] = (fp, len(log))
    assert logs["on"] == logs["off"] == logs["shadow"]


def test_stage_2a_answers_without_an_open_log(monkeypatch):
    out, stats = _all_modes(monkeypatch, _reads_build, library_like=True, reads=True)
    assert out["on"] == out["off"] == out["shadow"]
    assert stats["on"].get("hits", 0) >= 1
    assert stats["shadow"].get("shadow:mismatch", 0) == 0


# --------------------------------------------------------------------- #
# adversaries                                                           #
# --------------------------------------------------------------------- #


def test_stateful_caller_rule_is_bypassed(monkeypatch):
    """A caller's rule that fires on its second call: its sites never use the memo."""
    def build():
        reg = PropertyRegistry()
        x, y, w = functions("x y w", registry=reg)

        class Second(Definition):
            name = "test: fires at x on the second call"
            anchor = Symbol

            def matches(self, expr):
                if expr != x:
                    return False
                self._n = getattr(self, "_n", 0) + 1
                return self._n >= 2

            def rewrite(self, expr):
                return w

        return ExpansionEngine([Second(), ExplicitAssumption(y, w)], registry=reg), Sum(x, y), reg, ()

    chain, stats = _same_everywhere(monkeypatch, build)
    assert chain[2] == 2
    assert stats["on"].get("bypass:rule", 0) >= 1 and stats["on"].get("hits", 0) == 0


def test_lying_caller_node_is_bypassed(monkeypatch):
    """A caller's node whose ``__eq__`` / ``__hash__`` say it equals everything: never keyed (no caller code
    asked), the site is asked as before."""
    class Liar(Symbol):
        __slots__ = ()

        def __eq__(self, other):
            return True

        def __hash__(self):
            return 0

    def build():
        reg = PropertyRegistry()
        x, y = functions("x y", registry=reg)
        liar = Liar("q")
        return ExpansionEngine([ExplicitAssumption(y, x)], registry=reg), Sum(liar, y, Neg(liar)), reg, ()

    _, stats = _same_everywhere(monkeypatch, build)
    assert stats["on"].get("bypass:node", 0) >= 1


def test_nested_computation_opens_its_own_memo(monkeypatch):
    """A rule's own normalization (a nested pass) opens its own memo; it never sees the outer one."""
    opened = []
    real = M.open_memo

    def spy(engine):
        memo = real(engine)
        opened.append(memo)
        return memo

    monkeypatch.setattr(M, "open_memo", spy)

    def build():
        reg = PropertyRegistry()
        x, y, z = functions("x y z", registry=reg)
        inner = ExpansionEngine([ExplicitAssumption(z, y)], registry=reg)

        class Nested(Definition):
            name = "test: normalizes its site's sum inside matches"
            anchor = Sum

            def matches(self, expr):
                normalize(inner, Sum(z, z), reg, passes=())
                return False

            def rewrite(self, expr):
                return expr

        return ExpansionEngine([Nested(), ExplicitAssumption(x, y)], registry=reg), Sum(x, Sum(x, z)), reg, ()

    _same_everywhere(monkeypatch, build, library_like=True)
    memos = [m for m in opened if m is not None]
    assert len({id(m) for m in memos}) == len(memos) > 1


@pytest.mark.parametrize("delta", (0, -1))
def test_budget_both_sides(monkeypatch, delta):
    """``max_steps`` exactly what the pass needs, and one less: the same stop reason and chain."""
    def build():
        reg = PropertyRegistry()
        a, b, c, d = functions("a b c d", registry=reg)
        eng = ExpansionEngine([ExplicitAssumption(a, b), ExplicitAssumption(b, c), ExplicitAssumption(c, d)],
                              registry=reg)
        return eng, Sum(a, d, a), reg, ()

    out = {}
    for mode in MODES:
        _set_mode(monkeypatch, mode)
        eng, expr, reg, passes = build()
        with typing_run():
            out[mode] = _fp(normalize(eng, expr, reg, passes=passes, record=True, rounds=1, max_steps=6 + delta))
    assert out["on"] == out["off"] == out["shadow"]
    assert out["off"][1] == ("fixpoint" if delta == 0 else "steps")


def test_engine_expand_uses_the_memo(monkeypatch):
    seen = {}
    for mode in MODES:
        _set_mode(monkeypatch, mode)
        eng, expr, reg, _ = _shared()
        out, steps = eng.expand(expr)
        seen[mode] = (out._repr_inner(), [s.rule for s in steps])
    assert seen["on"] == seen["off"] == seen["shadow"]


def test_memo_is_off_inside_the_kernel(monkeypatch):
    """Never inside ``certify`` (nor the chain replay): the memo is not opened while the kernel's context variable
    is set (:func:`jacopy.proof.empty_memo.kernel_entry`, which both entries carry)."""
    @M.kernel_entry
    def kernel_like():
        eng, expr, reg, passes = _shared()
        return _norm(eng, expr, reg, passes)

    _set_mode(monkeypatch, "on")
    kernel_like()
    assert M.STATS.get("off:kernel", 0) >= 1 and M.STATS.get("passes", 0) == 0
    assert not M.in_kernel()
    eng, expr, reg, passes = _shared()
    _norm(eng, expr, reg, passes)
    assert M.STATS.get("passes", 0) >= 1  # outside the kernel the memo opens again


def test_off_does_nothing(monkeypatch):
    """With the memo turned off (``JACOPY_EMPTY_MEMO=0``) no pass opens it: the old code path."""
    _set_mode(monkeypatch, "off")
    eng, expr, reg, passes = _shared()
    _norm(eng, expr, reg, passes)
    assert M.STATS == {}


def test_on_by_default_opens_the_memo(monkeypatch):
    """With no environment variable set the memo is on (stage 1 and stage 2a): a pass opens it."""
    enabled, shadow, reads, log = M._settings_from({})
    assert (enabled, shadow, reads, log) == (True, False, True, None)
    monkeypatch.setattr(M, "ENABLED", enabled)
    monkeypatch.setattr(M, "SHADOW", shadow)
    monkeypatch.setattr(M, "READS", reads)
    M.STATS.clear()
    eng, expr, reg, passes = _shared()
    _norm(eng, expr, reg, passes)
    assert M.STATS.get("passes", 0) >= 1


@pytest.mark.parametrize("environ, expected", [
    ({}, (True, False, True)),
    ({"JACOPY_EMPTY_MEMO": ""}, (True, False, True)),
    ({"JACOPY_EMPTY_MEMO": "1"}, (True, False, True)),
    ({"JACOPY_EMPTY_MEMO": "0"}, (False, False, False)),
    ({"JACOPY_EMPTY_MEMO": "off"}, (False, False, False)),
    ({"JACOPY_EMPTY_MEMO_READS": "0"}, (True, False, False)),
    ({"JACOPY_EMPTY_MEMO": "0", "JACOPY_EMPTY_MEMO_READS": "0"}, (False, False, False)),
    ({"JACOPY_EMPTY_MEMO": "0", "JACOPY_EMPTY_MEMO_READS": "1"}, (False, False, True)),
    ({"JACOPY_EMPTY_MEMO_SHADOW": "1"}, (True, True, True)),
    ({"JACOPY_EMPTY_MEMO_SHADOW": "0"}, (True, False, True)),
])
def test_settings_from_the_environment(environ, expected):
    """The switches: the memo and stage 2a are on unless turned off (``JACOPY_EMPTY_MEMO=0`` turns both off,
    ``JACOPY_EMPTY_MEMO_READS=0`` stage 2a only); shadow mode is opt-in."""
    enabled, shadow, reads, log = M._settings_from(environ)
    assert (enabled, shadow, reads) == expected
    assert log is None
    assert M._settings_from({"JACOPY_EMPTY_MEMO_LOG": "/x/y.jsonl"})[3] == "/x/y.jsonl"


class _CallersTimeLimit(BaseException):
    """A caller's time limit (a measurement wrapper's alarm raises one: a ``BaseException``)."""


def test_shadow_lets_the_callers_interrupt_through(monkeypatch):
    """An interrupt that lands in a query the memo would have answered is the caller's, not a disagreement: it
    propagates unchanged (a time-limited measurement records "stopped", never a shadow mismatch)."""
    def build():
        reg = PropertyRegistry()
        x, y, y2 = functions("x y y2", registry=reg)

        class InterruptedLater(Definition):
            name = "test: x is asked; the caller's alarm lands at its second ask"
            anchor = Symbol

            def matches(self, expr):
                if expr == x:
                    self._n = getattr(self, "_n", 0) + 1
                    if self._n == 2:
                        raise _CallersTimeLimit()
                return False

            def rewrite(self, expr):
                return expr

        return ExpansionEngine([InterruptedLater(), ExplicitAssumption(y, y2)], registry=reg), Sum(x, y), reg, ()

    _set_mode(monkeypatch, "shadow", library_like=True)
    monkeypatch.setattr(M, "LOG", None)
    eng, expr, reg, passes = build()
    with pytest.raises(_CallersTimeLimit):
        _norm(eng, expr, reg, passes)
    assert M.STATS.get("shadow:interrupted", 0) == 1 and M.STATS.get("shadow:mismatch", 0) == 0


def test_shadow_raises_on_a_wrong_answer(monkeypatch):
    """Shadow mode is a real check: a memo told that an impure refusal was pure disagrees and raises."""
    real_end = M.Observation.end

    def lax_end(self, out, matched, raised, reads, claims, foreign):
        real_end(self, out, matched, False, reads, claims, foreign)  # the "no rule event" condition dropped

    _set_mode(monkeypatch, "shadow", library_like=True)
    monkeypatch.setattr(M.Observation, "end", lax_end)
    monkeypatch.setattr(M, "LOG", None)  # a provoked mismatch is not one of the run's (JACOPY_EMPTY_MEMO_LOG)
    monkeypatch.setattr(M, "MISMATCHES", [])
    eng, expr, reg, passes = _raises_first()()
    with pytest.raises(M.ShadowMismatch, match="shadow mismatch"):
        _norm(eng, expr, reg, passes)
    assert M.MISMATCHES and "answer (a rule fired)" in M.MISMATCHES[0]["differs"]
