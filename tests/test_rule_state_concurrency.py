"""Gate 2 S-2 — a rule is an immutable value: no per-call state on it.

``TheoremDefinition`` kept a modulo match's normalization (between
``matches`` and ``rewrite``) and the side derivation (between
``rewrite`` and ``side_steps``) on the INSTANCE. Threads sharing one
engine overwrote each other's state: false CLOSED results whose
requirements had lost the (false) caller rule of the modulo engine, and
crashes. The state now lives in the caller's context.
"""

from __future__ import annotations

import contextvars
import sys
import threading
import time

import pytest

from jacopy.algebra.derivation import Act, Derivation
from jacopy.core.expr import Integer, Sum, Symbol
from jacopy.core.properties import Graded
from jacopy.core.registry import PropertyRegistry
from jacopy.errors import JacoPyValueError
from jacopy.proof import Definition, ExpansionEngine, Theorem
from jacopy.proof.expansion import ActOverSumOpDefinition
from jacopy.proof.registry_facts import registry_context
from jacopy.proof.result import prove
from jacopy.proof.theorems import TheoremDefinition

D, E, F = (Derivation(n, degree=0) for n in "DEF")
x = Symbol("x")


class FalseFD(Definition):
    """A caller's FALSE rule F(x) → D(x): every proof using it must say so."""

    anchor = Act
    name = "caller: F(x) -> D(x)"

    def matches(self, e):
        return e == Act(F, x)

    def rewrite(self, e):
        return Act(D, x)


def _setup(n_goals=4):
    reg = PropertyRegistry()
    reg.declare(x, Graded(0))
    zs = [Symbol(f"z{i}") for i in range(n_goals)]
    for z in zs:
        reg.declare(z, Graded(0))
    lhs = Sum(Act(D, x), Act(E, x))
    r = prove(lhs, Act(Sum(D, E), x), engine=ExpansionEngine([ActOverSumOpDefinition()]), registry=reg)
    T = Theorem("lin", "D(x)+E(x)=(D+E)(x)", lhs, Act(Sum(D, E), x), r.chain).with_structural_requires(reg)
    goals = [(Sum(Act(F, x), Act(E, x), z), Sum(z, Act(Sum(D, E), x))) for z in zs]
    return reg, T, goals


def _verdict(res):
    if res.status != "CLOSED":
        return "not closed"
    return "closed, caller recorded" if any(a.kind == "caller" for a in res.requires) else "FALSE CLOSED"


def run_threads_with_a_deadline(worker, n, deadline_s):
    """Start ``worker(i)`` on ``n`` daemon threads under a tiny switch interval and join them against ONE
    shared deadline. A thread still alive after it is a failed assert naming the threads (a wrong fix
    that makes a proof loop is red in ``deadline_s``, not at the run's global time limit); daemon threads
    cannot keep the interpreter alive after the session."""
    old = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        threads = [threading.Thread(target=worker, args=(i,), daemon=True, name=f"race-{i}") for i in range(n)]
        for t in threads:
            t.start()
        end = time.monotonic() + deadline_s
        for t in threads:
            t.join(max(0.0, end - time.monotonic()))
    finally:
        sys.setswitchinterval(old)
    alive = [t.name for t in threads if t.is_alive()]
    assert not alive, f"threads {alive} did not finish within {deadline_s} s (a proof does not terminate)"


def test_threads_sharing_one_engine_never_lose_a_requirement():
    reg, T, goals = _setup()
    engine = ExpansionEngine([TheoremDefinition(T, modulo=ExpansionEngine([FalseFD()]))])
    results = [[] for _ in range(4)]

    def worker(i):
        for k in range(60):
            lhs, rhs = goals[(i + k) % len(goals)]
            try:
                results[i].append(_verdict(prove(lhs, rhs, engine=engine, registry=reg)))
            except Exception as exc:  # noqa: BLE001 — a crash is a finding
                results[i].append(f"crash {type(exc).__name__}: {exc}")

    run_threads_with_a_deadline(worker, 4, 300)
    flat = [v for r in results for v in r]
    assert len(flat) == 240
    assert set(flat) == {"closed, caller recorded"}, {v: flat.count(v) for v in set(flat)}


def test_a_match_in_one_context_is_invisible_in_another():
    """asyncio-style contexts: the pending modulo match of context A is not
    the state of context B; a rewrite without a decided site refuses."""
    reg, T, goals = _setup(1)
    td = TheoremDefinition(T, modulo=ExpansionEngine([FalseFD()]))
    site = goals[0][0]
    ctx_a, ctx_b = contextvars.copy_context(), contextvars.copy_context()

    def match():
        with registry_context(reg):
            return td.matches(site)

    assert ctx_a.run(match)
    with pytest.raises(JacoPyValueError):
        ctx_b.run(td.rewrite, site)
    out = ctx_a.run(td.rewrite, site)
    assert out != site and ctx_a.run(td.side_steps, site)
    assert ctx_a.run(td.side_steps, site) == ()   # consumed once


def test_no_rule_class_in_the_proof_layer_writes_per_call_state():
    """AST audit: outside construction / copy protocol, a rule class of the
    proof layer writes no instance attribute except the reviewed memo
    (``TheoremDefinition._verdict``: an atomic (key, verdict) pair of a
    deterministic function of the engine state) and the lazy cited theorem
    (``CitedTheoremMixin._cited_theorem``: a deterministic memo)."""
    import ast
    import pathlib

    import jacopy

    root = pathlib.Path(jacopy.__file__).parent
    files = sorted((root / "proof").rglob("*.py")) + [root / "packages/generalized/_cited_rule.py"]
    allowed = {("TheoremDefinition", "_verdict"), ("CitedTheoremMixin", "_cited_theorem"),
               ("ExpansionEngine", "_version"), ("ExpansionEngine", "_owners"),
               ("_DeferredRule", "built"), ("SearchStrategy", "last_stats"), ("SearchStrategy", "last_solutions")}
    found = set()
    for path in files:
        for cls in [n for n in ast.walk(ast.parse(path.read_text(encoding="utf-8"))) if isinstance(n, ast.ClassDef)]:
            for fn in [n for n in cls.body if isinstance(n, ast.FunctionDef)]:
                if fn.name in ("__init__", "__new__", "__setstate__", "__copy__", "__deepcopy__", "bound_to"):
                    continue
                for n in ast.walk(fn):
                    targets = n.targets if isinstance(n, ast.Assign) else [n.target] if isinstance(n, (ast.AugAssign, ast.AnnAssign)) else []
                    for t in targets:
                        if isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == "self":
                            found.add((cls.name, t.attr))
    assert found <= allowed, sorted(found - allowed)
