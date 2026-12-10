"""THE registry-free typing cache of a node (K-SAG F26 speed phase 2, item A).

``kind_of(x)`` with no registry (the storage order of a pairing, :func:`jacopy.core.pairing._slot_class`) reads
the proof CONTEXT's registry through a calculus hook (:func:`jacopy.central.objects.kind._in_registry`). A node of
a pure library tree whose whole payload is library-plain (:func:`jacopy.core.trust.hash_keepable`: no caller's
calculus, hook or callable) keeps that typing for the typing run, keyed by the context registry's identity and
version and the typing mode. A tree holding a caller's node, a caller's hook, or a placeholder is never kept; an
error is never kept; a hit replays the reads its computation made.
"""
from __future__ import annotations

import pytest

from jacopy.algebra.derivation import Act
from jacopy.central.calculus.bracket_calculus import BracketCalculus, CalculusHook
from jacopy.central.objects import forms, functions, vector_fields
from jacopy.central.objects.form import Form
from jacopy.central.objects.kind import kind_of, typing_run
from jacopy.central.objects.signature import real_typing
from jacopy.core.expr import Expr, Integer, Product, Sum, Symbol
from jacopy.core.properties import Graded
from jacopy.core.registry import PropertyRegistry, track_reads
from jacopy.core.wedge import Wedge
from jacopy.packages.poisson import tilde as _tilde
from jacopy.packages.poisson.core import poisson_structure
from jacopy.proof.registry_facts import registry_context


@pytest.fixture
def run():
    with typing_run():
        yield


def _kinds(node):
    import jacopy.central.objects.kind as K

    meta = K._pure_meta(node)
    return None if meta is None else meta.kinds


def _no_typing(monkeypatch, node):
    """From here on, typing ``node`` raises: an answer for it comes from a cache."""
    import jacopy.central.objects.kind as K

    real = K._kind_of_impl

    def impl(expr, registry=None):
        if expr is node:
            raise AssertionError("typed again: %r" % (expr,))
        return real(expr, registry)

    monkeypatch.setattr(K, "_kind_of_impl", impl)


def _compound():
    reg = PropertyRegistry()
    a, b = forms("a b", degree=1)
    return reg, Wedge(a, Sum(b, Product(Integer(2), b)))


def _hooked_world():
    """A library calculus graded by its own (library) hooks, which read the CONTEXT registry when the typing
    has none: ``d#s`` is ill-typed where ``s`` is declared a 1-form (a section of the calculus), unknown
    elsewhere."""
    P = poisson_structure()
    calc = BracketCalculus(
        "hooked", anchor=P.sharp_vf, bracket=CalculusHook(_tilde._tilde_koszul, P), d_name="d#", lie_name="L#",
        form_degree=CalculusHook(_tilde._tilde_form_degree, P),
        section_test=CalculusHook(_tilde._tilde_section_test, P), structure=P)
    s = Symbol("s")
    declared, other = PropertyRegistry(), PropertyRegistry()
    declared.declare(s, Graded(1))
    return calc, s, declared, other, Act(calc.d, s)


def _fresh(x, ctx):
    """The registry-free typing of ``x`` in the context ``ctx``, computed outside any run (no cache read)."""
    import jacopy.central.objects.kind as K

    token = getattr(K._RUN_STATE, "token", None)
    K._RUN_STATE.token = None
    try:
        with registry_context(ctx):
            return kind_of(x)
    finally:
        K._RUN_STATE.token = token


# --------------------------------------------------------------------- #
# the cache                                                             #
# --------------------------------------------------------------------- #


@pytest.mark.usefixtures("run")
def test_a_registry_free_typing_of_a_pure_tree_is_kept_for_the_run(monkeypatch):
    reg, e = _compound()
    with registry_context(reg):
        k1 = kind_of(e)
        assert _kinds(e), "the pure compound keeps its registry-free typing"
        _no_typing(monkeypatch, e)
        assert kind_of(e) == k1


def test_outside_a_run_nothing_is_kept():
    reg, e = _compound()
    with registry_context(reg):
        kind_of(e)
    assert not _kinds(e)


@pytest.mark.usefixtures("run")
def test_a_hit_replays_the_reads_of_its_computation():
    calc, s, declared, _other, e = _hooked_world()
    with registry_context(declared):
        with track_reads() as first:
            k1 = kind_of(e)
        assert _kinds(e)
        with track_reads() as second:
            k2 = kind_of(e)
    assert k1 == k2 and list(second) == list(first)


# --------------------------------------------------------------------- #
# adversaries: the key holds the whole context                          #
# --------------------------------------------------------------------- #


@pytest.mark.usefixtures("run")
def test_one_tree_typed_in_two_context_registries_is_never_mixed():
    calc, s, declared, other, e = _hooked_world()
    other.declare(Symbol("u"), Graded(1))  # one version in both: only the registry's identity tells them apart
    assert other.version == declared.version
    want = {id(declared): _fresh(e, declared), id(other): _fresh(e, other), None: _fresh(e, None)}
    assert want[id(declared)] != want[id(other)], "the world must type the tree differently per context"
    for _round in range(2):
        for ctx in (declared, other, None, declared):
            with registry_context(ctx):
                assert kind_of(e) == want[None if ctx is None else id(ctx)], ctx


@pytest.mark.usefixtures("run")
def test_a_declaration_between_two_reads_is_seen():
    calc, s, declared, other, e = _hooked_world()
    with registry_context(other):
        before = kind_of(e)
        other.declare(s, Graded(1))  # the context registry moves: its version is in the key
        after = kind_of(e)
    assert before != after and after == _fresh(e, declared)


def test_two_successive_proofs_do_not_share_the_cache():
    calc, s, declared, other, e = _hooked_world()
    with typing_run(), registry_context(other):
        before = kind_of(e)
    other.declare(s, Graded(1))  # between two runs
    with typing_run(), registry_context(other):
        after = kind_of(e)
    assert before != after and after == _fresh(e, other)


def _mv_row():
    from jacopy.central.objects.multivector_interior import MultivectorInterior

    reg = PropertyRegistry()
    (X,) = vector_fields("X")
    return reg, Act(MultivectorInterior.of(Integer(2)), X)


@pytest.mark.usefixtures("run")
def test_the_typing_mode_is_in_the_key(monkeypatch):
    import jacopy.central.objects.signature as S

    monkeypatch.setattr(S, "_reset_active_memo", lambda: None)
    reg, e = _mv_row()
    with registry_context(reg):
        legacy = kind_of(e).kind
        assert _kinds(e), "the compound keeps its registry-free typing"
        with real_typing({"MultivectorInterior"}):
            inside = kind_of(e).kind
        assert kind_of(e).kind == legacy
    assert legacy == "vector" and inside == "mismatch"


class _LateForm(Form):
    """A caller's node: its typing is re-asked at every read."""


@pytest.mark.usefixtures("run")
def test_a_tree_holding_a_callers_node_is_never_kept():
    reg = PropertyRegistry()
    c = _LateForm("c", degree=1)
    e = Sum(c, c)
    with registry_context(reg):
        assert kind_of(e).kind == "form"
        assert _kinds(e) is None
        _LateForm.is_constant = True  # the caller's class changes what it states
        try:
            assert kind_of(e).kind == "function"
        finally:
            del _LateForm.is_constant


class _LyingForm(Form):
    """A caller's node whose ``==`` / ``hash`` say it is every other form of its name."""

    def __eq__(self, other):
        return isinstance(other, Expr) and getattr(other, "name", None) == self.name

    def __hash__(self):
        return hash(self.name)


@pytest.mark.usefixtures("run")
def test_a_caller_node_with_a_lying_eq_and_hash_gets_no_answer_from_the_cache():
    reg = PropertyRegistry()
    (a,) = forms("a", degree=1)
    honest = Product(Integer(2), a)
    liar = Product(Integer(2), _LyingForm("a", degree=2))
    with registry_context(reg):
        assert kind_of(honest).kind == "form" and _kinds(honest)
        k = kind_of(liar)
        assert _kinds(liar) is None
    assert k == _fresh(liar, reg) and k.degree != kind_of(honest).degree


@pytest.mark.usefixtures("run")
def test_a_tree_carrying_a_callers_hook_is_never_kept():
    P = poisson_structure()
    calls = []

    def caller_section_test(expr, registry):  # the caller's code: re-asked at every read
        calls.append(expr)
        return _tilde._tilde_section_test(P, expr, registry)

    calc = BracketCalculus("callers", anchor=P.sharp_vf, bracket=CalculusHook(_tilde._tilde_koszul, P),
                           d_name="d@", lie_name="L@", form_degree=CalculusHook(_tilde._tilde_form_degree, P),
                           section_test=caller_section_test, structure=P)
    s = Symbol("s")
    reg = PropertyRegistry()
    reg.declare(s, Graded(1))
    e = Act(calc.d, s)
    with registry_context(reg):
        kind_of(e)
        n = len(calls)
        kind_of(e)
    assert n and len(calls) == 2 * n
    assert not (_kinds(e) or {})


@pytest.mark.usefixtures("run")
def test_an_error_is_never_kept(monkeypatch):
    import jacopy.central.objects.kind as K

    reg, e = _compound()
    real = K._kind_of_impl
    raised = []

    def impl(expr, registry=None):
        if expr is e and not raised:
            raised.append(expr)
            raise ValueError("once")
        return real(expr, registry)

    monkeypatch.setattr(K, "_kind_of_impl", impl)
    with registry_context(reg):
        with pytest.raises(ValueError):
            kind_of(e)
        assert not _kinds(e)
        assert kind_of(e) == _fresh(e, reg)


@pytest.mark.usefixtures("run")
def test_a_placeholder_tree_is_never_kept():
    from jacopy.core.opaque_operand import abstraction_scope

    reg, e = _compound()
    with registry_context(reg), abstraction_scope():
        kind_of(e)
    assert not _kinds(e)


# --------------------------------------------------------------------- #
# wrong fixes: each part taken out of the key turns an adversary red    #
# --------------------------------------------------------------------- #


def _context_key_without(monkeypatch, part):
    import jacopy.central.objects.kind as K

    real = K._context_key

    def key():
        k = real()
        if k is None:
            return None
        ref, version, mode = k
        if part == "registry":
            return (None, version, mode)
        if part == "version":
            return (ref, 0, mode)
        return (ref, version, frozenset())

    monkeypatch.setattr(K, "_context_key", key)


@pytest.mark.usefixtures("run")
def test_wrong_fix_the_context_registry_out_of_the_key(monkeypatch):
    _context_key_without(monkeypatch, "registry")
    calc, s, declared, other, e = _hooked_world()
    other.declare(Symbol("u"), Graded(1))  # the two registries at one version: only their identity differs
    assert other.version == declared.version
    with registry_context(declared):
        first = kind_of(e)
    with registry_context(other):
        assert kind_of(e) == first != _fresh(e, other)  # the other context's answer, read back


@pytest.mark.usefixtures("run")
def test_wrong_fix_the_version_out_of_the_key(monkeypatch):
    _context_key_without(monkeypatch, "version")
    calc, s, declared, other, e = _hooked_world()
    with registry_context(other):
        before = kind_of(e)
        other.declare(s, Graded(1))
        assert kind_of(e) == before != _fresh(e, other)  # the stale answer


@pytest.mark.usefixtures("run")
def test_wrong_fix_the_mode_out_of_the_key(monkeypatch):
    import jacopy.central.objects.signature as S

    _context_key_without(monkeypatch, "mode")
    monkeypatch.setattr(S, "_reset_active_memo", lambda: None)
    reg, e = _mv_row()
    with registry_context(reg):
        legacy = kind_of(e).kind
        with real_typing({"MultivectorInterior"}):
            assert kind_of(e).kind == legacy  # the other mode's answer, read back


def test_the_pairing_order_is_unchanged_by_the_cache():
    """The storage order of a pairing built in a run (cache warm) is the one built outside any run."""
    from jacopy.core.pairing import Pairing

    reg = PropertyRegistry()
    f2, g2 = functions("f2 g2", registry=reg)
    (a,) = forms("a", degree=1)
    (X,) = vector_fields("X")
    vals = [X, a, Product(f2, X), Product(f2, a), Sum(X, Product(g2, X)), Sum(a, Product(g2, a)), Integer(0)]
    want = [(x, y, Pairing(x, y).children) for x in vals for y in vals]
    with typing_run(), registry_context(reg):
        for _round in range(2):
            for x, y, children in want:
                got = Pairing(x, y).children
                assert got[0] is children[0] and got[1] is children[1]
