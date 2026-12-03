"""Contract: the fresh-name service and the binding contract
(jacopy.core.fresh, jacopy.core.binding).

The principle tests are PROPERTY tests over seeded random Σ-trees with
both dummy sorts (Symbol dummies and frame-index labels), checked
against an independent numerical evaluator written here (it shares no
code with the library's binding):

* capture-avoidance: value(e[v := t]) == value(e) with v := value(t);
* α-invariance: renaming bound dummies keeps the canonical key;
* free variables are distinguished: renaming a FREE variable changes it;
* free_vars agrees with an independent free-variable walk.

Then adversarial probes: sentinel-named user atoms, reserved labels,
same-named dummies of the two sorts, shadowing, simultaneous swaps,
binders hidden in operator slots, opaque ranges."""

from __future__ import annotations

import random

import pytest

from jacopy.central.objects.frame import FrameIndex, KroneckerDelta, kronecker_delta
from jacopy.core.binding import (
    INDEX_POOL,
    BoundVar,
    binder_var,
    canonical_binder_key,
    free_vars,
    fresh_var,
    instantiate_binder,
    occurs_free,
    push_into_binder,
    rename_binder,
    substitute,
    substitute_many,
)
from jacopy.core.expr import Integer, Neg, Product, Sum, Symbol
from jacopy.core.fresh import candidates, fresh_name, fresh_names, names_in
from jacopy.core.indexed_sum import IndexedSum
from jacopy.errors import BinderCaptureError

SYMS = ("i", "j", "k")
LABELS = ("a", "b", "c")
SRANGE = (0, 1, 2)
IRANGE = (0, 1)


# --------------------------------------------------------------------- #
# independent model                                                     #
# --------------------------------------------------------------------- #


def ev(e, env):
    if isinstance(e, Integer):
        return e.value
    if isinstance(e, Symbol):
        return env[("s", e.name)]
    if isinstance(e, FrameIndex):
        return env[("l", e.name)]
    if isinstance(e, KroneckerDelta):
        return 1 if env[("l", e.upper)] == env[("l", e.lower)] else 0
    if isinstance(e, Neg):
        return -ev(e.arg, env)
    if isinstance(e, Sum):
        return sum(ev(c, env) for c in e.children)
    if isinstance(e, Product):
        out = 1
        for c in e.children:
            out *= ev(c, env)
        return out
    if isinstance(e, IndexedSum):
        d = e.dummy
        key = ("l", d.name) if isinstance(d, FrameIndex) else ("s", d.name)
        return sum(ev(e.body, {**env, key: v}) for v in e.range_)
    raise TypeError(type(e).__name__)


def model_free(e):
    """Independent free-variable walk over the model's node types."""
    if isinstance(e, Integer):
        return set()
    if isinstance(e, Symbol):
        return {("s", e.name)}
    if isinstance(e, FrameIndex):
        return {("l", e.name)}
    if isinstance(e, KroneckerDelta):
        return {("l", e.upper), ("l", e.lower)}
    if isinstance(e, IndexedSum):
        d = e.dummy
        key = ("l", d.name) if isinstance(d, FrameIndex) else ("s", d.name)
        return model_free(e.body) - {key}
    out = set()
    for c in e.children:
        out |= model_free(c)
    return out


def as_model(vs):
    out = set()
    for v in vs:
        if v.sort == "index":
            out.add(("l", v.key))
        elif isinstance(v.key, Symbol):
            out.add(("s", v.key.name))
        elif isinstance(v.key, Integer):
            continue
    return out


def rand_expr(rng, depth):
    if depth == 0 or rng.random() < 0.25:
        r = rng.random()
        if r < 0.45:
            return Symbol(rng.choice(SYMS))
        if r < 0.65:
            return Integer(rng.randint(-2, 3))
        return kronecker_delta(rng.choice(LABELS), rng.choice(LABELS))
    r = rng.random()
    if r < 0.25:
        return Sum(rand_expr(rng, depth - 1), rand_expr(rng, depth - 1))
    if r < 0.5:
        return Product(rand_expr(rng, depth - 1), rand_expr(rng, depth - 1))
    if r < 0.6:
        return Neg(rand_expr(rng, depth - 1))
    if r < 0.8:
        return IndexedSum(Symbol(rng.choice(SYMS)), SRANGE, rand_expr(rng, depth - 1))
    return IndexedSum(FrameIndex(rng.choice(LABELS)), IRANGE, rand_expr(rng, depth - 1))


def rand_env(rng):
    env = {("s", s): rng.randint(-3, 3) for s in SYMS}
    env.update({("l", lab): rng.choice(IRANGE) for lab in LABELS})
    return env


def alpha_rename_all(e, rng):
    """Rename every bound dummy (outermost first) to a fresh name of
    its sort through the library's capture-checked rename."""
    if isinstance(e, IndexedSum):
        body = alpha_rename_all(e.body, rng)
        node = IndexedSum(e.dummy, e.range_, body)
        new = fresh_var(e.dummy, avoid=(node,), hint=rng.choice(("p", "q", "r", "z")))
        return rename_binder(node, new)
    if e.is_atom:
        return e
    return e._rebuild(tuple(alpha_rename_all(c, rng) for c in e.children))


SEEDS = range(60)


@pytest.mark.parametrize("seed", SEEDS)
def test_substitution_is_capture_avoiding(seed):
    rng = random.Random(seed)
    for _ in range(8):
        e = rand_expr(rng, 4)
        env = rand_env(rng)
        # atom sort: v := t, with t mentioning the other symbols (capture bait)
        v = Symbol(rng.choice(SYMS))
        t = rand_expr(rng, 2)
        got = substitute(e, v, t)
        expected_env = {**env, ("s", v.name): ev(t, env)}
        assert ev(got, env) == ev(e, expected_env), (e, v, t, got)
        # index sort: a := b (label renaming, capture bait: b bound inside)
        a, b = rng.sample(LABELS, 2)
        got = substitute(e, FrameIndex(a), FrameIndex(b))
        expected_env = {**env, ("l", a): env[("l", b)]}
        assert ev(got, env) == ev(e, expected_env), (e, a, b, got)


@pytest.mark.parametrize("seed", SEEDS)
def test_alpha_invariance_and_free_distinction(seed):
    rng = random.Random(1000 + seed)
    for _ in range(8):
        e = rand_expr(rng, 4)
        renamed = alpha_rename_all(e, rng)
        assert canonical_binder_key(renamed) == canonical_binder_key(e), (e, renamed)
        env = rand_env(rng)
        assert ev(renamed, env) == ev(e, env)
        # renaming a FREE symbol to an unused one changes the key
        free_syms = [v.key for v in free_vars(e) if v.sort == "atom" and isinstance(v.key, Symbol)]
        if free_syms:
            s = rng.choice(free_syms)
            other = substitute(e, s, Symbol("zz_free"))
            assert canonical_binder_key(other) != canonical_binder_key(e)


@pytest.mark.parametrize("seed", SEEDS)
def test_free_vars_agrees_with_an_independent_walk(seed):
    rng = random.Random(2000 + seed)
    for _ in range(10):
        e = rand_expr(rng, 4)
        assert as_model(free_vars(e)) == model_free(e), e


@pytest.mark.parametrize("seed", range(30))
def test_simultaneous_substitution(seed):
    rng = random.Random(3000 + seed)
    for _ in range(6):
        e = rand_expr(rng, 3)
        env = rand_env(rng)
        i, j = Symbol("i"), Symbol("j")
        swapped = substitute_many(e, {i: j, j: i})
        env2 = {**env, ("s", "i"): env[("s", "j")], ("s", "j"): env[("s", "i")]}
        assert ev(swapped, env) == ev(e, env2)


# --------------------------------------------------------------------- #
# adversarial probes                                                     #
# --------------------------------------------------------------------- #

i, j, k = Symbol("i"), Symbol("j"), Symbol("k")


def test_sentinel_named_user_atoms_do_not_alias():
    # main 903fe08 (ledger J-007 case 3): these were == with equal hash
    for name in ("$bound_0", "$_probe_", "s1", "§0§", "\x00b0"):
        a = IndexedSum(i, SRANGE, i * i)
        b = IndexedSum(i, SRANGE, i * Symbol(name))
        assert canonical_binder_key(a) != canonical_binder_key(b), name


def test_reserved_index_labels_are_refused():
    # refused where a caller's label is made (phase 2: FrameIndex /
    # frame_index_str ask binding.check_label) ...
    with pytest.raises(BinderCaptureError):
        kronecker_delta("a", "\x00b0")
    with pytest.raises(BinderCaptureError):
        FrameIndex("\x00b0")
    # ... by the atom's own constructor (it asks the same label constructor since K-SAG F26-T fix round 9) ...
    from jacopy.central.objects.frame import KroneckerDelta

    with pytest.raises(BinderCaptureError):
        KroneckerDelta("a", "\x00b0")
    # ... and, for an atom restored around the constructors (a saved state), where it is keyed
    forged = KroneckerDelta.__new__(KroneckerDelta)
    object.__setattr__(forged, "_upper", "a")
    object.__setattr__(forged, "_lower", "\x00b0")
    S = IndexedSum(FrameIndex("a"), IRANGE, forged * kronecker_delta("a", "c"))
    with pytest.raises(BinderCaptureError):
        canonical_binder_key(S)


def test_symbol_dummy_does_not_bind_a_label():
    sym = IndexedSum(Symbol("s"), IRANGE, kronecker_delta("s", "c"))
    idx = IndexedSum(FrameIndex("s"), IRANGE, kronecker_delta("s", "c"))
    assert BoundVar("index", "s") in free_vars(sym)
    assert BoundVar("index", "s") not in free_vars(idx)
    assert canonical_binder_key(sym) != canonical_binder_key(idx)
    env = {("l", "s"): 0, ("l", "c"): 1, ("s", "s"): 0}
    assert ev(sym, env) == 0 and ev(idx, env) == 1


def test_shadowing_and_nested_same_dummy():
    inner = IndexedSum(i, SRANGE, i)
    outer = IndexedSum(i, SRANGE, inner * j)
    assert substitute(outer, i, k) is outer  # i is not free
    assert occurs_free(j, outer) and not occurs_free(i, outer)
    # Σᵢ Σⱼ i (= 9) vs Σᵢ Σⱼ j (= 9) differ structurally (level markers)
    a = IndexedSum(i, SRANGE, IndexedSum(j, SRANGE, i))
    b = IndexedSum(i, SRANGE, IndexedSum(j, SRANGE, j))
    assert canonical_binder_key(a) != canonical_binder_key(b)
    c = IndexedSum(k, SRANGE, IndexedSum(i, SRANGE, k))
    assert canonical_binder_key(a) == canonical_binder_key(c)


def test_substitution_into_a_binder_renames_instead_of_capturing():
    S = IndexedSum(i, SRANGE, i * j)
    got = substitute(S, j, i)  # main: Σ_i (i * i) — captured
    assert isinstance(got, IndexedSum) and got.dummy != i
    assert BoundVar("atom", i) in free_vars(got)


def test_with_dummy_semantics():
    S = IndexedSum(i, SRANGE, i * j)
    with pytest.raises(BinderCaptureError):
        rename_binder(S, j)  # main: Σ_j (j * j)
    assert rename_binder(S, k) == IndexedSum(k, SRANGE, k * j)
    with pytest.raises(BinderCaptureError):
        rename_binder(S, FrameIndex("i"))  # another sort
    F = IndexedSum(FrameIndex("a"), IRANGE, kronecker_delta("a", "b"))
    with pytest.raises(BinderCaptureError):
        rename_binder(F, FrameIndex("b"))


def test_instantiate_and_push_into_binder():
    S = IndexedSum(i, SRANGE, i * j)
    assert instantiate_binder(S, k) == k * j
    pushed = push_into_binder(S, (i,), lambda body: body * i)  # outer operand mentions i
    assert isinstance(pushed, IndexedSum) and pushed.dummy != i
    env = {("s", "i"): 2, ("s", "j"): 5, ("s", "k"): 0}
    assert ev(pushed, env) == ev(S, env) * 2
    plain = push_into_binder(S, (k,), lambda body: body * k)
    assert plain.dummy == i


def test_index_value_must_be_an_index():
    with pytest.raises(TypeError):
        substitute(kronecker_delta("a", "b"), FrameIndex("a"), Symbol("x"))


def test_binder_hidden_in_a_slot_is_keyed_in_scope():
    from jacopy.central.objects import vector_fields
    from jacopy.central.objects.interior import Interior

    (X,) = vector_fields("X")
    t = FrameIndex("t")
    inner_free = IndexedSum(t, IRANGE, kronecker_delta("$bound_0", "c") * X)
    inner_bound = IndexedSum(t, IRANGE, kronecker_delta("t", "c") * X)
    a, b = Interior(inner_free), Interior(inner_bound)
    assert canonical_binder_key(a) != canonical_binder_key(b)


def test_ranges_are_identified_by_value_never_by_repr():
    class Opaque:
        def __repr__(self):
            return "R"

    with pytest.raises(TypeError):
        canonical_binder_key(IndexedSum(i, Opaque(), i))
    with pytest.raises(TypeError):
        canonical_binder_key(IndexedSum(i, [0, 1], i))  # unhashable
    assert canonical_binder_key(IndexedSum(i, (0, 1), i)) != canonical_binder_key(IndexedSum(i, (0, 2), i))


def test_fresh_var_sorts_and_refusals():
    a = FrameIndex("a")
    S = IndexedSum(a, IRANGE, kronecker_delta("a", "s"))
    new = fresh_var(a, avoid=(S,))
    assert isinstance(new, FrameIndex) and new.name not in {"a", "s"}
    assert new.name in INDEX_POOL or new.name.startswith("a")
    assert binder_var(new).sort == "index"
    with pytest.raises(TypeError):
        fresh_var(Integer(3))


# --------------------------------------------------------------------- #
# the fresh-name service                                                 #
# --------------------------------------------------------------------- #


def test_fresh_name_is_deterministic_total_and_avoids_slots_labels_dummies():
    from jacopy.central.objects import vector_fields
    from jacopy.central.objects.interior import Interior

    (h,) = vector_fields("h")
    claim = Interior(h) * kronecker_delta("h1", "b") + IndexedSum(Symbol("h2"), SRANGE, Symbol("h2"))
    taken = names_in(claim)
    assert {"h", "h1", "h2", "b"} <= taken  # slot atom, index label, binder dummy
    n = fresh_name("h", avoid=(claim,))
    assert n not in taken and n == "h3"
    assert fresh_name("h", avoid=(claim,)) == n  # no hidden state
    assert fresh_names(("h", "h"), avoid=(claim,)) == ("h3", "h4")
    gen = candidates("w", ("s", "t"))
    assert [next(gen) for _ in range(6)] == ["w", "s", "t", "w1", "s1", "t1"]
    with pytest.raises(ValueError):
        fresh_name()


@pytest.mark.parametrize("seed", range(20))
def test_fresh_name_never_collides(seed):
    rng = random.Random(4000 + seed)
    names = [rng.choice(["h", "h1", "h2", "h3", "x", "y"]) for _ in range(rng.randint(1, 6))]
    e = Sum(*[Symbol(n) for n in names]) if len(names) > 1 else Symbol(names[0])
    n = fresh_name("h", avoid=(e,))
    assert n not in names
