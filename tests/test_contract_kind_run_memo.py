"""THE run's shared typing table (K-SAG F26 speed phase 2, item B).

Each matching pass (``ExpansionEngine._firings``) opens its own ``kind_cache``; the passes of one proof asked
the same atoms again and again (in the Courant representative 172,447 typings repeated an earlier pass's).
A ``kind_cache(registry, run=True)`` block reads and writes a table that lives for the TYPING RUN (one proof
entry: no memo between two proofs), keyed by the registry (its identity, held weakly), its version and the typing
mode: a declaration, a mode change or another registry is never answered from before it. Only a library node
whose whole payload is library-plain is kept (a plain library atom, or a pure library tree:
:func:`jacopy.core.trust.hash_keepable`), with library reads only; never a caller's node or hook, never a
placeholder (an abstraction keeps its own memo), never an error. A hit replays the recorded reads.
"""
from __future__ import annotations

import collections

import pytest

from jacopy.algebra.derivation import Act
from jacopy.central.calculus.bracket_calculus import BracketCalculus, CalculusHook
from jacopy.central.objects import forms, functions, vector_fields
from jacopy.central.objects.form import Form
from jacopy.central.objects.kind import kind_cache, kind_of, typing_run
from jacopy.central.objects.signature import real_typing
from jacopy.central.tangent.exterior import CARTAN_TM
from jacopy.central.tangent.tangent_expansion import tangent_engine
from jacopy.core.expr import Expr, Integer, Product, Sum, Symbol
from jacopy.core.properties import Graded
from jacopy.core.registry import PropertyRegistry, track_reads
from jacopy.core.symbolic_degree import Degree
from jacopy.packages.poisson import tilde as _tilde
from jacopy.packages.poisson.core import poisson_structure
from jacopy.proof.result import prove

D = CARTAN_TM.d
N = Degree.var("n")


def _pass(reg, x):
    """One matching pass's typing of ``x`` (its own block, as ``_firings`` opens it)."""
    with kind_cache(reg, run=True):
        return kind_of(x, reg)


def _fresh(x, reg):
    """The typing of ``x`` computed outside any run (no table, no node cache)."""
    import jacopy.central.objects.kind as K

    token = getattr(K._RUN_STATE, "token", None)
    K._RUN_STATE.token = None
    try:
        with kind_cache(reg):
            return kind_of(x, reg)
    finally:
        K._RUN_STATE.token = token


def _counting(monkeypatch):
    import jacopy.central.objects.kind as K

    real = K._kind_of_impl
    seen = collections.Counter()

    def impl(expr, registry=None):
        seen[id(expr)] += 1
        return real(expr, registry)

    monkeypatch.setattr(K, "_kind_of_impl", impl)
    return seen


@pytest.fixture
def run():
    with typing_run():
        yield


# --------------------------------------------------------------------- #
# the table                                                             #
# --------------------------------------------------------------------- #


@pytest.mark.usefixtures("run")
def test_a_second_pass_reads_the_first_pass_typing_of_an_atom(monkeypatch):
    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    seen = _counting(monkeypatch)
    k1 = _pass(reg, f)
    k2 = _pass(reg, f)
    assert k1 == k2 and seen[id(f)] == 1


@pytest.mark.usefixtures("run")
def test_an_equal_new_tree_reads_the_typing_of_the_first(monkeypatch):
    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    (a,) = forms("a", degree=1)
    first, second = Product(f, a), Product(f, a)
    assert first is not second and first == second
    seen = _counting(monkeypatch)
    assert _pass(reg, first) == _pass(reg, second)
    assert seen[id(first)] == 1 and seen[id(second)] == 0


def test_in_a_proof_no_atom_is_typed_twice_by_the_matching_passes(monkeypatch):
    """Inside the engine's matching passes, a plain library atom is typed once per registry version."""
    import jacopy.central.objects.kind as K
    from jacopy.core import trust
    from jacopy.proof.expansion import ExpansionEngine

    real = K._kind_of_impl
    real_firings = ExpansionEngine._firings
    seen = collections.Counter()
    depth = [0]

    def firings(self, *a, **k):
        depth[0] += 1
        try:
            return real_firings(self, *a, **k)
        finally:
            depth[0] -= 1

    def impl(expr, registry=None):
        if depth[0] and registry is not None and trust._HONEST_PLAIN_LEAF.get(id(type(expr))) is type(expr) \
                and trust.hash_keepable(expr, expr._key()):
            seen[(id(expr), registry.version, K._typing_mode())] += 1
        return real(expr, registry)

    monkeypatch.setattr(K, "_kind_of_impl", impl)
    monkeypatch.setattr(ExpansionEngine, "_firings", firings)
    reg = PropertyRegistry()
    (f2,) = functions("f2", registry=reg)
    reg.declare(D, Graded(N))
    res = prove(Act(D, Act(D, f2)), Integer(0), engine=tangent_engine(registry=reg), registry=reg)
    assert res.status == "CLOSED"
    assert seen and max(seen.values()) == 1, seen.most_common(3)


@pytest.mark.usefixtures("run")
def test_a_hit_replays_the_reads_of_its_computation():
    reg = PropertyRegistry()
    (f2,) = functions("f2", registry=reg)
    reg.declare(D, Graded(N))
    with track_reads() as first:
        k1 = _pass(reg, D)
    with track_reads() as second:
        k2 = _pass(reg, D)
    assert k1 == k2 and list(second) == list(first) and len(first)


def test_the_cache_changes_no_verdict():
    reg = PropertyRegistry()
    (f2,) = functions("f2", registry=reg)
    reg.declare(D, Graded(N))
    lhs = Act(D, Act(D, f2))
    a = prove(lhs, Integer(0), engine=tangent_engine(registry=reg), registry=reg)
    b = prove(lhs, Integer(0), engine=tangent_engine(registry=reg), registry=reg)
    assert a.status == b.status == "CLOSED"
    assert sorted(map(str, a.requires)) == sorted(map(str, b.requires))
    assert [str(s) for s in a.chain.steps] == [str(s) for s in b.chain.steps]


# --------------------------------------------------------------------- #
# adversaries                                                           #
# --------------------------------------------------------------------- #


def _two_registries():
    s = Symbol("s")
    one, two = PropertyRegistry(), PropertyRegistry()
    one.declare(s, Graded(0))  # a function in ``one``
    two.declare(Symbol("u"), Graded(0))  # one version in both: only the registry's identity tells them apart
    assert one.version == two.version
    return s, one, two


@pytest.mark.usefixtures("run")
def test_one_atom_in_two_registries_is_never_mixed():
    s, one, two = _two_registries()
    want = {id(one): _fresh(s, one), id(two): _fresh(s, two)}
    assert want[id(one)] != want[id(two)]
    for _round in range(2):
        for reg in (one, two, one):
            assert _pass(reg, s) == want[id(reg)]


@pytest.mark.usefixtures("run")
def test_a_declaration_between_two_passes_is_seen():
    s, one, two = _two_registries()
    before = _pass(two, s)
    two.declare(s, Graded(0))
    after = _pass(two, s)
    assert before != after and after == _fresh(s, two)


def test_two_successive_proofs_share_nothing():
    s, one, two = _two_registries()
    with typing_run():
        before = _pass(two, s)
    two.declare(s, Graded(0))
    with typing_run():
        after = _pass(two, s)
    assert before != after and after == _fresh(s, two)


def _mv_row():
    from jacopy.central.objects.multivector_interior import MultivectorInterior

    reg = PropertyRegistry()
    (X,) = vector_fields("X")
    return reg, Act(MultivectorInterior.of(Integer(2)), X)


@pytest.mark.usefixtures("run")
def test_the_typing_mode_is_in_the_key(monkeypatch):
    import jacopy.central.objects.signature as S

    monkeypatch.setattr(S, "_reset_active_memo", lambda: None)
    monkeypatch.setattr("jacopy.central.objects.kind._node_cache_get", lambda node, registry, version: None)
    reg, e = _mv_row()
    legacy = _pass(reg, e).kind
    with real_typing({"MultivectorInterior"}):
        inside = _pass(reg, e).kind
    assert _pass(reg, e).kind == legacy
    assert legacy == "vector" and inside == "mismatch"


class _LateForm(Form):
    """A caller's atom: its typing is re-asked at every read."""


@pytest.mark.usefixtures("run")
def test_a_callers_atom_is_never_kept():
    reg = PropertyRegistry()
    c = _LateForm("c", degree=1)
    assert _pass(reg, c).kind == "form"
    _LateForm.is_constant = True  # the caller's class changes what it states
    try:
        assert _pass(reg, c).kind == "function"
    finally:
        del _LateForm.is_constant


class _LyingForm(Form):
    """A caller's atom whose ``==`` / ``hash`` say it is every other form of its name."""

    def __eq__(self, other):
        return isinstance(other, Expr) and getattr(other, "name", None) == self.name

    def __hash__(self):
        return hash(self.name)


@pytest.mark.usefixtures("run")
def test_a_caller_node_with_a_lying_eq_and_hash_gets_no_answer_from_the_table():
    reg = PropertyRegistry()
    (a,) = forms("a", degree=1)
    liar = _LyingForm("a", degree=2)
    assert _pass(reg, a).degree != _pass(reg, liar).degree
    assert _pass(reg, liar) == _fresh(liar, reg)


@pytest.mark.usefixtures("run")
def test_an_atom_carrying_a_callers_hook_is_never_kept(monkeypatch):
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
    # the table alone (the node's own typing cache, older than this item, keeps a pure tree whatever its
    # payload; that cache is not this item's)
    monkeypatch.setattr("jacopy.central.objects.kind._node_cache_get", lambda node, registry, version: None)
    _pass(reg, e)
    n = len(calls)
    _pass(reg, e)
    assert n and len(calls) == 2 * n


@pytest.mark.usefixtures("run")
def test_an_error_is_never_kept(monkeypatch):
    import jacopy.central.objects.kind as K

    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    real = K._kind_of_impl
    raised = []

    def impl(expr, registry=None):
        if expr is f and not raised:
            raised.append(expr)
            raise ValueError("once")
        return real(expr, registry)

    monkeypatch.setattr(K, "_kind_of_impl", impl)
    with pytest.raises(ValueError):
        _pass(reg, f)
    assert _pass(reg, f) == _fresh(f, reg)


@pytest.mark.usefixtures("run")
def test_nothing_is_kept_or_read_while_an_abstraction_is_open(monkeypatch):
    from jacopy.core.opaque_operand import abstraction_scope

    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    seen = _counting(monkeypatch)
    with abstraction_scope():
        _pass(reg, f)
    _pass(reg, f)
    with abstraction_scope():
        _pass(reg, f)
    assert seen[id(f)] == 3


@pytest.mark.usefixtures("run")
def test_a_block_without_run_keeps_its_own_memo(monkeypatch):
    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    seen = _counting(monkeypatch)
    for _ in range(2):
        with kind_cache(reg):
            kind_of(f, reg)
    assert seen[id(f)] == 2


# --------------------------------------------------------------------- #
# wrong fixes: each part taken out of the key turns an adversary red    #
# --------------------------------------------------------------------- #


def _run_key_without(monkeypatch, part):
    import jacopy.central.objects.kind as K

    real = K._run_key

    def key(registry, version):
        ref, ver, mode = real(registry, version)
        if part == "registry":
            return (None, ver, mode)
        if part == "version":
            return (ref, 0, mode)
        return (ref, ver, frozenset())

    monkeypatch.setattr(K, "_run_key", key)


@pytest.mark.usefixtures("run")
def test_wrong_fix_the_registry_out_of_the_key(monkeypatch):
    _run_key_without(monkeypatch, "registry")
    s, one, two = _two_registries()
    first = _pass(one, s)
    assert _pass(two, s) == first != _fresh(s, two)  # the other registry's answer, read back


@pytest.mark.usefixtures("run")
def test_wrong_fix_the_version_out_of_the_key(monkeypatch):
    _run_key_without(monkeypatch, "version")
    s, one, two = _two_registries()
    before = _pass(two, s)
    two.declare(s, Graded(0))
    assert _pass(two, s) == before != _fresh(s, two)  # the stale answer


@pytest.mark.usefixtures("run")
def test_wrong_fix_the_mode_out_of_the_key(monkeypatch):
    import jacopy.central.objects.signature as S

    _run_key_without(monkeypatch, "mode")
    monkeypatch.setattr(S, "_reset_active_memo", lambda: None)
    monkeypatch.setattr("jacopy.central.objects.kind._node_cache_get", lambda node, registry, version: None)
    reg, e = _mv_row()
    legacy = _pass(reg, e).kind
    with real_typing({"MultivectorInterior"}):
        assert _pass(reg, e).kind == legacy  # the other mode's answer, read back
