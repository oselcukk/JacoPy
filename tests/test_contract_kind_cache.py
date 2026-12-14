"""THE typing cache and the real-typing flag (K-SAG F26-T T0.1, T0.2).

* T0.2: a node of a pure library tree keeps its typings (``NodeMeta.kinds``), keyed by the registry's identity
  and version and the real-typing mode; a hit replays the reads the computation made. Invariants D-K1 (a caller's
  node is never kept), D-K2 (a declaration change is never answered from before it), D-K3 (the cache never
  changes a verdict or its ``requires``), D-K4 (an error is never kept), D-K5 (never pickled or copied).
* KT r1 K-1: a memo entry computed with no read log open captures its reads too (a private log), so a warm
  ``kind_cache`` answer replays them: cold and warm ``requires`` are the same.
* T0.1: :func:`jacopy.central.objects.signature.real_typing` types the named branches by their signature; the
  mode is part of every cache key and the active memo is emptied on entry and exit.
"""
from __future__ import annotations

import copy
import pickle

import pytest

from jacopy.algebra.derivation import Act
from jacopy.central.objects import forms, functions, vector_fields
from jacopy.central.objects.form import Form
from jacopy.central.objects.kind import kind_cache, kind_of, typing_run
from jacopy.central.objects.multivector_interior import MultivectorInterior
from jacopy.central.objects.signature import real_typing
from jacopy.central.tangent.exterior import CARTAN_TM
from jacopy.central.tangent.tangent_expansion import tangent_engine
from jacopy.core.expr import Integer, Product, Sum, Symbol
from jacopy.core.properties import Graded
from jacopy.core.registry import PropertyRegistry, track_reads
from jacopy.core.symbolic_degree import Degree
from jacopy.core.wedge import Wedge
from jacopy.proof.result import prove

D = CARTAN_TM.d
N = Degree.var("n")


@pytest.fixture
def run():
    """The test body is one typing run (the scope of the node cache)."""
    with typing_run():
        yield


def _meta_kinds(node):
    import jacopy.central.objects.kind as K

    meta = K._pure_meta(node)
    return None if meta is None else meta.kinds


def _requires(res):
    return sorted(str(q) for q in res.requires)


def _dgn_world():
    reg = PropertyRegistry()
    (f2,) = functions("f2", registry=reg)
    reg.declare(D, Graded(N))
    return reg, f2, Act(D, Act(D, f2))


# --------------------------------------------------------------------- #
# KT r1 K-1 / D-K3: a warm answer replays the reads of its computation   #
# --------------------------------------------------------------------- #


def test_a_warm_kind_cache_keeps_the_symbolic_equation_in_requires():
    reg, f2, lhs = _dgn_world()
    cold = prove(lhs, Integer(0), engine=tangent_engine(registry=reg), registry=reg)
    with kind_cache(reg):
        kind_of(D, reg)  # warmed with no read log open
        warm = prove(lhs, Integer(0), engine=tangent_engine(registry=reg), registry=reg)
    assert cold.status == warm.status == "CLOSED"
    assert _requires(cold) == _requires(warm)
    assert any("its declared degree n equals its own degree 1" in q for q in _requires(warm))


def test_a_memo_entry_made_with_no_log_open_holds_its_reads():
    reg, f2, lhs = _dgn_world()
    with kind_cache(reg):
        kind_of(lhs, reg)
        with track_reads() as log:
            kind_of(lhs, reg)
    assert any("equals its own degree" in str(e) for e in log), log


def test_wrong_fix_a_warm_answer_without_its_reads(monkeypatch):
    """The wrong fix is seen in the reads a warm ``kind_of`` leaves in the caller's log (``certify`` types in a
    run of its own, K-SAG F26 speed phase 2 correction 1, so a ``prove``'s ``requires`` no longer shows it)."""
    real = kind_cache._Memo.store

    def store(self, key, node, value):  # WRONG-FIX: the answer kept, the reads dropped (no replay)
        real(self, key, node, value)
        self._reads.pop(key, None)

    monkeypatch.setattr(kind_cache._Memo, "store", store)
    monkeypatch.setattr("jacopy.central.objects.kind._node_cache_get", lambda node, registry, version: None)
    reg, f2, lhs = _dgn_world()
    with track_reads() as cold:
        k_cold = kind_of(D, reg)  # no memo open: computed, its reads in the log
    with kind_cache(reg):
        kind_of(D, reg)  # warmed with no read log open
        with track_reads() as warm:
            k_warm = kind_of(D, reg)
    assert k_warm == k_cold
    assert any("equals its own degree" in str(e) for e in cold), cold
    assert not any("equals its own degree" in str(e) for e in warm), warm


# --------------------------------------------------------------------- #
# T0.2: the node's own cache                                            #
# --------------------------------------------------------------------- #


def _compound():
    reg = PropertyRegistry()
    f2, g2 = functions("f2 g2", registry=reg)
    (a,) = forms("a", degree=1)
    return reg, Wedge(Product(f2, a), Sum(a, Product(g2, a)))


def test_a_pure_compound_keeps_its_typing_and_a_hit_replays_its_reads(monkeypatch):
    import jacopy.central.objects.kind as K

    reg, e = _compound()
    with typing_run():
        with track_reads() as first:
            k1 = kind_of(e, reg)
        assert _meta_kinds(e), "the pure compound keeps its typing"
        monkeypatch.setattr(K, "_kind_of_impl", lambda expr, registry=None: (_ for _ in ()).throw(AssertionError(expr)))
        with track_reads() as second:
            k2 = kind_of(e, reg)  # answered by the node's cache: no typing runs
    assert k2 == k1 and list(second) == list(first)


def test_the_cache_is_one_runs_only(monkeypatch):
    """Outside a typing run nothing is kept; another run never reads an earlier run's typing (a change to the
    library's code between two proofs is seen)."""
    import jacopy.central.objects.kind as K

    reg, e = _compound()
    kind_of(e, reg)
    assert not _meta_kinds(e)
    with typing_run():
        k1 = kind_of(e, reg)
    real = K._kind_of_impl
    monkeypatch.setattr(K, "_kind_of_impl", lambda expr, registry=None: K.UNKNOWN if expr is e else real(expr, registry))
    with typing_run():
        assert kind_of(e, reg) != k1


def test_wrong_fix_the_run_out_of_the_cache(monkeypatch):
    import jacopy.central.objects.kind as K

    token = K._RunToken()
    monkeypatch.setattr(K, "_run_token", lambda: token)  # WRONG-FIX: one run forever
    reg, e = _compound()
    k1 = kind_of(e, reg)
    real = K._kind_of_impl
    monkeypatch.setattr(K, "_kind_of_impl", lambda expr, registry=None: K.UNKNOWN if expr is e else real(expr, registry))
    assert kind_of(e, reg) == k1  # the earlier answer, read across the change


@pytest.mark.usefixtures("run")
def test_d_k2_a_declaration_is_never_answered_from_before_it():
    reg = PropertyRegistry()
    s, t = Symbol("s"), Symbol("t")
    e = Sum(Product(s, t), Product(t, s))
    before = kind_of(e, reg)
    reg.declare(s, Graded(0))
    reg.declare(t, Graded(0))
    after = kind_of(e, reg)
    assert before.kind != "function" and after.kind == "function"


@pytest.mark.usefixtures("run")
def test_wrong_fix_d_k2_the_version_out_of_the_key(monkeypatch):
    import jacopy.central.objects.kind as K

    real = K._cache_key
    monkeypatch.setattr(K, "_cache_key", lambda registry, version: real(registry, 0))  # WRONG-FIX
    reg = PropertyRegistry()
    s, t = Symbol("s"), Symbol("t")
    e = Sum(Product(s, t), Product(t, s))
    before = kind_of(e, reg)
    reg.declare(s, Graded(0))
    reg.declare(t, Graded(0))
    assert kind_of(e, reg) == before  # the stale answer


class _LateForm(Form):
    """A caller's node: its typing is re-asked at every read (a method assigned later is seen)."""


@pytest.mark.usefixtures("run")
def test_d_k1_a_tree_holding_a_callers_node_is_never_kept():
    reg = PropertyRegistry()
    (f2,) = functions("f2", registry=reg)
    c = _LateForm("c", degree=1)
    e = Product(f2, c)
    assert kind_of(e, reg).kind == "form"
    assert _meta_kinds(e) is None
    _LateForm.is_constant = True  # the caller's class changes what it states
    try:
        assert kind_of(e, reg).kind == "function"
    finally:
        del _LateForm.is_constant


@pytest.mark.usefixtures("run")
def test_wrong_fix_d_k1_a_callers_tree_kept(monkeypatch):
    import jacopy.central.objects.kind as K
    from jacopy.core.expr import NodeMeta

    metas = {}
    monkeypatch.setattr(K, "_pure_meta", lambda node: metas.setdefault(id(node), NodeMeta()))  # WRONG-FIX
    monkeypatch.setattr(K, "_keepable_reads", lambda reads: True)
    reg = PropertyRegistry()
    (f2,) = functions("f2", registry=reg)
    c = _LateForm("c", degree=1)
    e = Product(f2, c)
    assert kind_of(e, reg).kind == "form"
    _LateForm.is_constant = True
    try:
        assert kind_of(e, reg).kind == "form"  # the stale answer of a caller's node
    finally:
        del _LateForm.is_constant


@pytest.mark.usefixtures("run")
def test_d_k4_an_error_is_never_kept():
    from jacopy.errors import ConflictingDeclarationError

    reg = PropertyRegistry()
    f2, g2 = functions("f2 g2", registry=reg)
    e = Product(f2, g2)
    PropertyRegistry._order_declaration_conflict, guard = (lambda self, prop, expr=None, cls=None: None,
                                                           PropertyRegistry._order_declaration_conflict)
    try:
        reg.declare(e, Graded(1))
    finally:
        PropertyRegistry._order_declaration_conflict = guard
    for _ in range(2):
        with pytest.raises(ConflictingDeclarationError):
            kind_of(e, reg)
    assert not _meta_kinds(e)


@pytest.mark.usefixtures("run")
def test_d_k5_a_copy_or_pickle_carries_no_typing():
    reg, e = _compound()
    kind_of(e, reg)
    assert _meta_kinds(e)
    for other in (copy.copy(e), copy.deepcopy(e), pickle.loads(pickle.dumps(e))):
        assert not _meta_kinds(other)


@pytest.mark.usefixtures("run")
def test_the_cache_changes_no_verdict():
    """D-K3 over a few rows: cold (fresh nodes) and warm (the same nodes typed before) give the same status and
    the same requires."""
    reg = PropertyRegistry()
    f2, g2 = functions("f2 g2", registry=reg)
    a, b = forms("a b", degree=1)
    X, Y = vector_fields("X Y")
    s = Symbol("s")
    reg.declare(s, Graded(1))
    eng = tangent_engine(registry=reg)
    rows = [(Wedge(a, b), Product(Integer(-1), Wedge(b, a))), (Act(D, Act(D, f2)), Integer(0)),
            (Product(Product(f2, g2), s), Product(s, Product(f2, g2))), (Act(X, Product(f2, g2)),
                                                                         Sum(Product(Act(X, f2), g2),
                                                                             Product(f2, Act(X, g2))))]
    for lhs, rhs in rows:
        first = prove(lhs, rhs, engine=eng, registry=reg)
        second = prove(lhs, rhs, engine=eng, registry=reg)
        assert (first.status, _requires(first)) == (second.status, _requires(second)), lhs


# --------------------------------------------------------------------- #
# T0.1: the real-typing flag                                            #
# --------------------------------------------------------------------- #


def _mv_row():
    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    (X,) = vector_fields("X")
    return reg, Act(MultivectorInterior.of(f, reg), X)


@pytest.mark.usefixtures("run")
def test_real_typing_types_the_branch_by_its_signature_cold_and_warm():
    """``ι_f^MV X`` (a 0-vector along a vector field, G5-15): legacy types it a vector, the signature a mismatch.
    Outside the block the legacy answer, inside the signature's, whatever was typed before."""
    reg, e = _mv_row()
    legacy = kind_of(e, reg).kind  # warm: the node keeps the legacy typing
    with real_typing({"MultivectorInterior"}):
        inside = kind_of(e, reg).kind
        with kind_cache(reg):
            assert kind_of(e, reg).kind == inside
    assert kind_of(e, reg).kind == legacy
    with kind_cache(reg):
        assert kind_of(e, reg).kind == legacy
        with real_typing({"MultivectorInterior"}):
            assert kind_of(e, reg).kind == inside  # the memo of the enclosing block is emptied on entry
        assert kind_of(e, reg).kind == legacy  # ... and on exit
    assert legacy == "vector" and inside == "mismatch"


def test_real_typing_refuses_an_unknown_branch():
    with pytest.raises(ValueError):
        with real_typing({"NoSuchSignature"}):
            pass


@pytest.mark.usefixtures("run")
def test_wrong_fix_the_mode_out_of_the_cache_key(monkeypatch):
    import jacopy.central.objects.kind as K

    monkeypatch.setattr(K, "_cache_key", lambda registry, version: (id(registry), version))  # WRONG-FIX
    reg, e = _mv_row()
    legacy = kind_of(e, reg).kind
    with real_typing({"MultivectorInterior"}):
        assert kind_of(e, reg).kind == legacy  # the other mode's answer, read back


class _InertMode:
    """A mode variable whose ``set`` changes nothing (the WRONG-FIX of a skipped block)."""

    def get(self):
        return frozenset()

    def set(self, value):
        return None

    def reset(self, token):
        return None


def test_wrong_fix_the_block_skipped(monkeypatch):
    import jacopy.central.objects.signature as S

    monkeypatch.setattr(S, "_REAL", _InertMode())  # WRONG-FIX: the context manager's effect never applied
    reg, e = _mv_row()
    with kind_cache(reg), real_typing({"MultivectorInterior"}):
        assert kind_of(e, reg).kind == "vector"  # the legacy answer inside the block: the real test is red


# --------------------------------------------------------------------- #
# T0 gate r2, ruling 5: the mode is per context, keys the memo, and only #
# a branch marked real can be entered                                    #
# --------------------------------------------------------------------- #


def test_real_typing_refuses_a_branch_not_marked_real():
    """``Interior`` is not marked real (its signature would turn the ``i_Df`` rows known: the known ratchet):
    the block refuses it at runtime, not only a test."""
    from jacopy.central.objects.signature import SIGNATURES, real_branches

    assert SIGNATURES["Interior"].real is False and SIGNATURES["MultivectorInterior"].real is True
    with pytest.raises(ValueError, match="not marked real"):
        with real_typing({"Interior"}):
            pass
    assert real_branches() == frozenset()


def test_wrong_fix_an_unmarked_branch_entered(monkeypatch):
    import dataclasses

    import jacopy.central.objects.signature as S

    monkeypatch.setitem(S.SIGNATURES, "Interior", dataclasses.replace(S.INTERIOR, real=True))  # WRONG-FIX
    with real_typing({"Interior"}):
        assert S.real_branches() == frozenset({"Interior"})


def _mode_in_two_threads():
    """``ι_f^MV X`` typed by thread B inside its own memo while thread A is in a real block (the K1 r2 K-4
    repro): A's answer, B's mode, B's memo answer and B's answer for an equal fresh node."""
    import threading

    reg, e = _mv_row()
    go_b, done_a, out = threading.Event(), threading.Event(), {}

    def thread_b():
        from jacopy.central.objects.signature import real_branches

        with typing_run(), kind_cache(reg):
            out["b_before"] = kind_of(e, reg).kind
            go_b.set()
            done_a.wait(10)
            out["b_mode"] = real_branches()
            out["b_memo"] = kind_of(e, reg).kind
            out["b_fresh"] = kind_of(Act(MultivectorInterior.of(e.op.multivector, reg), e.arg), reg).kind

    tb = threading.Thread(target=thread_b)
    tb.start()
    go_b.wait(10)
    with real_typing({"MultivectorInterior"}):
        out["a"] = kind_of(e, reg).kind
        done_a.set()
        tb.join(10)
    return out


def test_the_mode_is_per_thread():
    out = _mode_in_two_threads()
    assert out["a"] == "mismatch"
    assert out["b_mode"] == frozenset()
    assert out["b_before"] == out["b_memo"] == out["b_fresh"] == "vector"


def test_wrong_fix_a_process_wide_mode(monkeypatch):
    """WRONG-FIX: the mode one module-wide value (the gate r2 K-4 shape): thread B reads A's mode."""
    import jacopy.central.objects.signature as S

    class _Global:
        value = frozenset()

        def get(self):
            return _Global.value

        def set(self, value):
            old, _Global.value = _Global.value, value
            return old

        def reset(self, token):
            _Global.value = token

    monkeypatch.setattr(S, "_REAL", _Global())
    out = _mode_in_two_threads()
    assert out["b_mode"] == frozenset({"MultivectorInterior"})


@pytest.mark.usefixtures("run")
def test_the_memo_is_keyed_by_the_mode(monkeypatch):
    """With the memo emptying on entry / exit switched off, the memo's own key still holds the mode: no answer
    of the other mode is read back."""
    import jacopy.central.objects.signature as S

    monkeypatch.setattr(S, "_reset_active_memo", lambda: None)
    reg, e = _mv_row()
    with kind_cache(reg):
        assert kind_of(e, reg).kind == "vector"
        with real_typing({"MultivectorInterior"}):
            assert kind_of(e, reg).kind == "mismatch"
        assert kind_of(e, reg).kind == "vector"


@pytest.mark.usefixtures("run")
def test_wrong_fix_the_mode_out_of_the_memo_key(monkeypatch):
    import jacopy.central.objects.kind as K
    import jacopy.central.objects.signature as S

    monkeypatch.setattr(S, "_reset_active_memo", lambda: None)
    monkeypatch.setattr(K, "_typing_mode", lambda: frozenset())  # WRONG-FIX: no key holds the mode
    reg, e = _mv_row()
    with kind_cache(reg):
        assert kind_of(e, reg).kind == "vector"
        with real_typing({"MultivectorInterior"}):
            assert kind_of(e, reg).kind == "vector"  # the other mode's answer, read back
