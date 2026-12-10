"""The typing memories and THE library zero judgment; THE kernel's own typing run (K-SAG F26 speed
phase 2, correction 1).

Inside THE library zero judgment's own normalization (:data:`jacopy.proof.result._IN_ZERO_JUDGMENT`) the
definedness of a power does not read the library's normal form (no judgment re-enters itself), so a power
types differently there: ``((2^(1/2))^2 - 2)^(-1)`` is a mismatch outside (its base is 0) and unknown inside.
None of the memories that outlive one ``kind_of`` call (the node cache, K-SAG F26-T T0.2; the registry-free
context cache, phase 2 item A; the run's shared table, item B) is read or written while the judgment is open:
an answer typed inside is never given outside, nor the reverse, for the same tree or an equal new one.

THE kernel (:func:`jacopy.proof.result.certify`) re-walks a chain independently: it types in a run of its own,
also when a ``prove`` calls it, so a typing the producer's search left (right or wrong) is never its answer.
"""
from __future__ import annotations

import pytest

import jacopy.central.objects.kind as K
from jacopy.algebra.derivation import Act
from jacopy.central.objects import functions, vector_fields
from jacopy.central.objects.kind import FUNCTION, kind_cache, kind_of, typing_run
from jacopy.central.tangent.exterior import CARTAN_TM
from jacopy.core.expr import Integer, Power, Rational, Sum
from jacopy.core.registry import PropertyRegistry
from jacopy.core.trust import identity_key
from jacopy.proof import result as R
from jacopy.proof.registry_facts import registry_context
from jacopy.proof.result import Goal, ProofChain, certify


def _zero():
    """``(2^(1/2))^2 - 2``: a closed constant THE library's normal form reads as 0 (a new tree each call)."""
    return Sum(Power(Power(Integer(2), Rational(1, 2)), Integer(2)), Integer(-2))


def _power():
    """``((2^(1/2))^2 - 2)^(-1)``: no object outside the judgment (mismatch), unknown inside it."""
    return Power(_zero(), Integer(-1))


def _inside(fn):
    """``fn()`` with THE library zero judgment open (as its own normalization runs)."""
    token = R._IN_ZERO_JUDGMENT.set(True)
    try:
        return fn()
    finally:
        R._IN_ZERO_JUDGMENT.reset(token)


def _fresh(x, reg):
    """The typing of ``x`` outside any run (no node cache, no context cache, no shared table)."""
    token = getattr(K._RUN_STATE, "token", None)
    K._RUN_STATE.token = None
    try:
        with kind_cache(reg):
            return kind_of(x, reg)
    finally:
        K._RUN_STATE.token = token


def _pass(reg, x):
    """One matching pass's typing of ``x`` (its own block reading the run's shared table)."""
    with kind_cache(reg, run=True):
        return kind_of(x, reg)


@pytest.fixture
def reg():
    r = PropertyRegistry()
    functions("f", registry=r)
    return r


def _reference(reg):
    """The fresh typings outside / inside the judgment, which the memories must reproduce (they differ)."""
    out, inn = _fresh(_power(), reg), _inside(lambda: _fresh(_power(), reg))
    assert out.kind == "mismatch" and inn.kind == "unknown"
    return out, inn


def test_node_cache_typed_inside_is_not_the_answer_outside(reg):
    out, inn = _reference(reg)
    e = _power()
    with typing_run():
        assert _inside(lambda: kind_of(e, reg)) == inn
        assert kind_of(e, reg) == out


def test_node_cache_typed_outside_is_not_the_answer_inside(reg):
    out, inn = _reference(reg)
    e = _power()
    with typing_run():
        assert kind_of(e, reg) == out
        assert _inside(lambda: kind_of(e, reg)) == inn


def test_the_context_cache_keeps_nothing_inside_the_judgment(reg):
    """The registry-free path: no tree of the measured sample types differently inside the judgment there
    (a power's definedness asks a registry), so the context cache is closed by the same rule, and checked
    structurally."""
    e = _power()
    with registry_context(reg), typing_run():
        _inside(lambda: kind_of(e, None))
        meta = K._pure_meta(e)
        assert meta is not None and not meta.kinds
        kind_of(e, None)
        assert meta.kinds  # outside the judgment it is kept


def test_run_table_typed_inside_is_not_the_answer_for_an_equal_new_tree_outside(reg):
    out, inn = _reference(reg)
    with typing_run():
        assert _inside(lambda: _pass(reg, _power())) == inn
        assert _pass(reg, _power()) == out


def test_run_table_typed_outside_is_not_the_answer_for_an_equal_new_tree_inside(reg):
    out, inn = _reference(reg)
    with typing_run():
        assert _pass(reg, _power()) == out
        assert _inside(lambda: _pass(reg, _power())) == inn


def test_one_blocks_memo_typed_inside_is_not_the_answer_outside(reg):
    """A ``kind_cache`` block the judgment's normalization reuses (the same registry) keeps no answer across
    the judgment's border (the memo is that of the judgment only while it is open)."""
    out, inn = _reference(reg)
    with kind_cache(reg):
        assert _inside(lambda: kind_of(_power(), reg)) == inn
        assert kind_of(_power(), reg) == out
    with kind_cache(reg):
        assert kind_of(_power(), reg) == out
        assert _inside(lambda: kind_of(_power(), reg)) == inn


def test_nothing_is_kept_while_the_judgment_is_open(reg):
    e = _power()
    with typing_run():
        _inside(lambda: _pass(reg, e))
        _inside(lambda: kind_of(e, None))
        meta = K._pure_meta(e)
        assert meta is not None and not meta.kinds
        table = K._run_table(reg, reg.version)
        assert table is not None and identity_key(e) not in table[0]


def test_without_the_bypass_the_answers_mix(reg, monkeypatch):
    """The wrong fix (the memories open inside the judgment) gives the inside answer outside: the tests above
    see it."""
    monkeypatch.setattr(K, "_in_zero_judgment", lambda: False)
    out, inn = _reference(reg)
    e = _power()
    with typing_run():
        assert _inside(lambda: kind_of(e, reg)) == inn
        assert kind_of(e, reg) == inn != out


# --------------------------------------------------------------------- #
# THE kernel's own typing run                                            #
# --------------------------------------------------------------------- #


def _ill_typed_goal():
    reg = PropertyRegistry()
    (x,) = vector_fields("X")
    e = Act(CARTAN_TM.d, x)  # d of a vector field: a known type error
    return reg, e


def _plant(e, reg, kind) -> None:
    """Put a WRONG typing of ``e`` into this run's memories (the node cache and the shared table), as a
    producer's search would have left it."""
    with kind_cache(reg, run=True):
        kind_of(e, reg)
    meta = K._pure_meta(e)
    assert meta is not None and meta.kinds
    for key, entry in list(meta.kinds.items()):
        meta.kinds[key] = entry[:2] + (kind,) + entry[3:]
    table = K._run_table(reg, reg.version)
    if table is not None:
        table[0][identity_key(e)] = (kind, ())
    assert kind_of(e, reg) == kind  # the producer's run reads the planted typing


def test_certify_reads_no_typing_the_producers_run_left():
    reg, e = _ill_typed_goal()
    assert certify(Goal(e, e), ProofChain([]), registry=reg).status == "INVALID"
    with typing_run():
        token = K._run_token()
        _plant(e, reg, FUNCTION)
        with kind_cache(reg):
            memo = K._active_memo()
            res = certify(Goal(e, e), ProofChain([]), registry=reg)
            assert res.status == "INVALID", res.reason
            assert K._active_memo() is memo  # the producer's memo is resumed afterwards
        assert K._run_token() is token  # and so is its run
    assert K._run_token() is None


def test_without_its_own_run_certify_reads_the_planted_typing(monkeypatch):
    """The wrong fix (certify inside the producer's run) closes the ill-typed goal: the test above sees it."""
    real = K.typing_run.__init__

    def shared(self, *, fresh=False):
        real(self, fresh=False)

    monkeypatch.setattr(K.typing_run, "__init__", shared)
    reg, e = _ill_typed_goal()
    with typing_run():
        _plant(e, reg, FUNCTION)
        assert certify(Goal(e, e), ProofChain([]), registry=reg).status == "CLOSED"
