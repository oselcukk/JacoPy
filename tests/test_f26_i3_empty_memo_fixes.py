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
