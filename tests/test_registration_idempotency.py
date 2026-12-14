"""J-013: registrations are idempotent and the built-in load is a transaction.

* A failure at any point of the built-in load leaves the three
  registries as they were; the retry gives exactly the registries of a
  clean load (no doubled family rules).
* An equal second declaration is a no-op at every level; a conflicting
  one raises, naming both values.
"""

from __future__ import annotations

import pytest

from jacopy.core.expr import Symbol
from jacopy.core.properties import Graded, ProofRef, PropertyProvenance, Scalar, Symmetric
from jacopy.core.registry import PropertyRegistry


def _snapshot(sk):
    return (
        [(f.cls, f.tag) for f in sk._FAMILIES],
        [(r.spec, r.order, r.why) for r in sk._FAMILY_RULES],
        [type(k) for k in sk._KINDS],
    )


@pytest.mark.parametrize("fail_at", range(0, 30, 3))
def test_a_failed_builtin_load_rolls_back_and_the_retry_is_clean(fail_at, monkeypatch):
    import jacopy.research.nambu_kind as nk
    import jacopy.research.structure_kinds as sk

    sk.ensure_builtin_kinds()
    clean = _snapshot(sk)  # a clean load in this process
    # simulate a fresh process: empty registries, not loaded
    saved = (list(sk._FAMILIES), list(sk._FAMILY_RULES), list(sk._KINDS))
    sk._FAMILIES.clear(), sk._FAMILY_RULES.clear(), sk._KINDS.clear()
    monkeypatch.setattr(sk, "_BUILTINS_LOADED", False)
    counter = {"n": 0}
    originals = {}
    for mod in (sk, nk):  # engine_assembly imports them from structure_kinds at call time
        for name in ("register_family", "register_family_rule", "register_structure_kind"):
            if hasattr(mod, name):
                fn = getattr(mod, name)
                originals[(mod, name)] = fn

                def wrapped(*a, _fn=fn, **k):
                    counter["n"] += 1
                    if counter["n"] == fail_at + 1:
                        raise RuntimeError("injected failure during the built-in load")
                    return _fn(*a, **k)

                monkeypatch.setattr(mod, name, wrapped)
    try:
        failed = False
        try:
            sk.ensure_builtin_kinds()
        except RuntimeError:
            failed = True
        if failed:
            assert (sk._FAMILIES, sk._FAMILY_RULES, sk._KINDS) == ([], [], [])  # rolled back
            assert sk._BUILTINS_LOADED is False
        for (mod, name), fn in originals.items():
            monkeypatch.setattr(mod, name, fn)
        sk.ensure_builtin_kinds()  # the retry
        assert _snapshot(sk)[0] == clean[0]
        assert sorted(map(repr, _snapshot(sk)[1])) == sorted(map(repr, clean[1]))
        assert len(sk._FAMILY_RULES) == len(clean[1])
    finally:
        sk._FAMILIES[:], sk._FAMILY_RULES[:], sk._KINDS[:] = saved


_CONCURRENT_FIRST_LOAD = r"""
import threading, time
import jacopy.research.engine_assembly as ea
import jacopy.research.structure_kinds as sk

orig = ea._register_central_builtins
def slow():  # widen the window in which a second thread could read
    time.sleep(0.3)
    orig()
ea._register_central_builtins = slow

barrier = threading.Barrier(6)
seen = []
def reader():
    barrier.wait()
    seen.append(len(sk.family_rules()))
threads = [threading.Thread(target=reader) for _ in range(6)]
for t in threads:
    t.start()
for t in threads:
    t.join()
print(sorted(seen), len(sk.family_rules()))
"""


def test_concurrent_first_loads_all_see_the_full_registries():
    # K-SAG gate 2 K-1: a thread that is not running the built-in load
    # waits for it; none returns early and reads partly loaded registries
    import os
    import subprocess
    import sys

    out = subprocess.run(
        [sys.executable, "-c", _CONCURRENT_FIRST_LOAD],
        capture_output=True,
        text=True,
        timeout=300,
        env=dict(os.environ),
    )
    assert out.returncode == 0, out.stderr
    seen, total = out.stdout.strip().rsplit(" ", 1)
    counts = eval(seen)  # a printed list of ints
    assert int(total) > 0 and counts == [int(total)] * 6


PROPS = [Graded(0), Graded(1), Symmetric(), Scalar(), Symmetric(provenance=PropertyProvenance.DERIVED, proof=ProofRef("t"))]


@pytest.mark.parametrize("level", ["exact", "class", "predicate"])
def test_equal_redeclaration_is_a_no_op_and_a_conflict_raises(level):
    x = Symbol("x")
    pred = lambda e: e == x  # noqa: E731

    def declare(reg, prop):
        if level == "exact":
            reg.declare(x, prop)
        elif level == "class":
            reg.declare_for_class(Symbol, prop)
        else:
            reg.declare_for_predicate(pred, prop)

    for p in PROPS:
        reg = PropertyRegistry()
        if level == "predicate" and isinstance(p, Graded):
            # an order declaration is never made by a predicate (K-SAG lane E, E-FIX-3)
            from jacopy.errors import ConflictingDeclarationError

            with pytest.raises(ConflictingDeclarationError):
                declare(reg, p)
            assert len(reg) == 0
            continue
        declare(reg, p)
        n = len(reg)
        declare(reg, p)  # equal: no-op
        assert len(reg) == n
        for q in PROPS:
            if type(q) is type(p) and q != p and not (level == "predicate" and isinstance(q, Graded)):
                if level == "predicate":
                    declare(reg, q)  # a predicate entry is a list: another value is another entry
                else:
                    with pytest.raises(ValueError, match="conflicting"):
                        declare(reg, q)


def test_equal_redeclaration_inside_a_scope_rolls_back_cleanly():
    x = Symbol("x")
    reg = PropertyRegistry()
    reg.declare(x, Graded(0))
    with reg.scope():
        reg.declare(x, Graded(0))
        reg.declare(x, Symmetric())
    assert reg.get(x, Graded) == Graded(0) and reg.get(x, Symmetric) is None


# --------------------------------------------------------------------- #
# K3-1: an idempotent re-declaration never aliases a library helper     #
# --------------------------------------------------------------------- #


def test_fresh_unclaimed_name_avoids_declared_and_used_names():
    from jacopy.central.objects import functions
    from jacopy.core.fresh import fresh_unclaimed_name

    reg = PropertyRegistry()
    (h,) = functions("h", registry=reg)
    assert fresh_unclaimed_name("h", registry=reg) != "h"  # declared in the registry
    assert fresh_unclaimed_name("h", avoid=(Symbol("h1"),), registry=reg) not in ("h", "h1")  # used in the claim
    assert fresh_unclaimed_name("h", registry=PropertyRegistry()) == "h"


def test_a_users_h_is_never_the_locality_helpers_probe():
    # main: prove_locality_anchor_annihilation declared its auxiliary 'h' in
    # the caller's registry; with an idempotent declare, the user's own h
    # (here even the claim's f) would silently BE the generic probe
    from jacopy.central.algebroid import algebroid
    from jacopy.central.algebroid.theorems import prove_locality_anchor_annihilation
    from jacopy.central.objects import Bundle, functions
    from jacopy.core.traverse import iter_nodes

    reg = PropertyRegistry()
    (h,) = functions("h", registry=reg)
    E = algebroid("E", Bundle("E"), declare=("local", "left-leibniz", "anchor-morphism"))
    u, v = E.sections("u v")
    _res = prove_locality_anchor_annihilation(E, u, v, h, registry=reg)
    assert _res.status == "UNVERIFIED", _res.reason  # a narrative chain (K-SAG F25 round 2)
    chain, thm = _res.chain, _res.theorem
    probes = {n for s in chain.steps for n in iter_nodes(s.before)
              if isinstance(n, Symbol) and n != h and str(n).startswith("h")}
    assert probes and all(p.name != "h" for p in probes)
