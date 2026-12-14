"""The shared kind_of memo is sound (K-SAG F25-4 lane D).

:class:`jacopy.central.objects.kind.kind_cache` shares one ``kind_of`` memo across calls
(the prove gate's ``untyped_goal`` / ``check_goal``, and one matching pass of the
expansion engine, ``ExpansionEngine._firings``). It must

* never answer across a registry change: every mutation path of
  :class:`~jacopy.core.registry.PropertyRegistry` bumps ``version`` (checked over the
  class's AST: a method that writes the registry's state bumps it), and the memo drops
  itself when the version moves;
* replay the registry reads behind a memoized answer into the asking decision's read log
  (one rule never borrows another rule's reads);
* stay on its own thread.
"""

from __future__ import annotations

import ast
import inspect
import threading

import pytest

from jacopy.central.objects import vector_fields
from jacopy.central.objects.kind import kind_cache, kind_of
from jacopy.core.expr import Symbol
from jacopy.core.properties import Closed, Graded
from jacopy.core.registry import PropertyRegistry, track_reads

_STATE = ("_props", "_by_class", "_by_predicate", "_strict", "_axiom_whitelist")


def _writes_state(fn: ast.FunctionDef) -> bool:
    """Does the method write the registry state (an assignment, augmented assignment,
    ``del`` or mutating call on ``self.<state>`` or on a local bound from it)?"""
    aliases = set()

    def on_state(node) -> bool:
        while isinstance(node, (ast.Subscript, ast.Attribute, ast.Call)):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "self" \
                    and node.attr in _STATE:
                return True
            node = node.func if isinstance(node, ast.Call) else node.value
        return isinstance(node, ast.Name) and node.id in aliases

    for node in ast.walk(fn):
        if isinstance(node, ast.Assign) and isinstance(node.value, (ast.Subscript, ast.Call, ast.Attribute)) \
                and on_state(node.value):
            aliases.update(t.id for t in node.targets if isinstance(t, ast.Name))
    for node in ast.walk(fn):
        targets = []
        if isinstance(node, (ast.Assign, ast.AugAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        elif isinstance(node, ast.Delete):
            targets = node.targets
        for t in targets:
            if isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == "self" \
                    and t.attr in _STATE:
                return True
            if isinstance(t, ast.Subscript) and on_state(t.value):
                return True
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
                and node.func.attr in ("append", "pop", "clear", "update", "setdefault", "remove", "insert", "extend",
                                       # the registry's identity-keyed class tables (MERGE-F26-OC: _ClassTable)
                                       "put", "drop", "opened") \
                and on_state(node.func.value):
            return True
    return False


def _bumps(fn: ast.FunctionDef) -> bool:
    """A bump is ``self._version += ...`` or a call of the module-level ``_bump(self)``
    (pinned by :func:`test_the_bump_helper_moves_the_version`); no other call counts."""
    for n in ast.walk(fn):
        if isinstance(n, ast.AugAssign) and isinstance(n.target, ast.Attribute) and n.target.attr == "_version":
            return True
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "_bump" \
                and len(n.args) == 1 and not n.keywords \
                and isinstance(n.args[0], ast.Name) and n.args[0].id == "self":
            return True
    return False


def _bump_helper_moves_the_version(fn: ast.FunctionDef) -> bool:
    """Does the helper's own body hold ``<first arg>._version += 1``?"""
    if not fn.args.args:
        return False
    arg = fn.args.args[0].arg
    return any(isinstance(n, ast.AugAssign) and isinstance(n.op, ast.Add)
               and isinstance(n.target, ast.Attribute) and n.target.attr == "_version"
               and isinstance(n.target.value, ast.Name) and n.target.value.id == arg
               and isinstance(n.value, ast.Constant) and n.value.value == 1
               for stmt in fn.body for n in ast.walk(stmt))


def test_the_bump_helper_moves_the_version():
    from jacopy.core import registry
    tree = ast.parse(inspect.getsource(registry))
    helpers = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_bump"]
    assert len(helpers) == 1, helpers
    assert _bump_helper_moves_the_version(helpers[0])


def test_wrong_fix_a_bump_helper_without_the_increment_is_seen():
    src = "def _bump(registry):\n    _EPOCH[0] += 1\n"
    assert not _bump_helper_moves_the_version(ast.parse(src).body[0])


def test_wrong_fix_a_call_under_another_name_is_not_a_bump():
    for call in ("_touch(self)", "self._bump()", "_bump(other)", "_bump()"):
        src = f"class R:\n    def declare(self, e, p):\n        self._props[e] = p\n        {call}\n"
        fn = ast.parse(src).body[0].body[0]
        assert _writes_state(fn) and not _bumps(fn), call


def _methods():
    src = inspect.getsource(PropertyRegistry)
    cls = ast.parse(src).body[0]
    return [n for n in cls.body if isinstance(n, ast.FunctionDef)]


def test_every_mutation_path_bumps_the_version():
    writers = [f.name for f in _methods() if f.name != "__init__" and _writes_state(f)]
    assert set(writers) >= {"declare", "retract", "declare_for_class", "retract_for_class",
                            "declare_for_predicate", "set_strict", "_restore", "axioms"}, writers
    missing = [f.name for f in _methods() if f.name in writers and not _bumps(f)]
    assert not missing, missing


def test_wrong_fix_a_writer_without_a_bump_is_seen():
    src = "class R:\n    def declare(self, e, p):\n        bucket = self._props[e]\n        bucket[type(p)] = p\n"
    fn = ast.parse(src).body[0].body[0]
    assert _writes_state(fn) and not _bumps(fn)


def test_the_version_moves_on_every_public_mutation():
    reg = PropertyRegistry()
    s = Symbol("s")
    seen = [reg.version]

    def step():
        assert reg.version != seen[-1]
        seen.append(reg.version)

    reg.declare(s, Graded(1)); step()
    reg.retract(s, Graded); step()
    reg.declare_for_class(Symbol, Graded(2)); step()
    reg.retract_for_class(Symbol, Graded); step()
    reg.declare_for_predicate(lambda e: e == s, Closed()); step()  # no order declaration by a predicate (E-FIX-3)
    reg.set_strict(True); step()
    with reg.axioms([Graded]):
        step()
    step()
    with reg.scope():
        reg.declare(Symbol("t"), Graded(1))
    step()


def _stale_probe():
    reg = PropertyRegistry()
    s = Symbol("s")
    with kind_cache(reg):
        before = kind_of(s, reg).kind
        reg.declare(s, Graded(1))
        after = kind_of(s, reg).kind
    return before, after


def test_the_memo_never_answers_across_a_declaration():
    assert _stale_probe() == ("unknown", "form")


def test_wrong_fix_a_memo_kept_across_a_declaration_is_stale(monkeypatch):
    monkeypatch.setattr(PropertyRegistry, "version", property(lambda self: 0))
    assert _stale_probe() == ("unknown", "unknown")


def _untyped_probe():
    from jacopy.proof.result import untyped_goal

    reg = PropertyRegistry()
    X, Y = vector_fields("X Y")
    from jacopy.core.pairing import Pairing

    s = Symbol("s")
    goal = (Pairing(s, X), Pairing(s, Y))
    with kind_cache(reg):  # an enclosing memo: untyped_goal's own block reuses it
        before = untyped_goal(*goal, registry=reg)
        reg.declare(s, Graded(1))
        after = untyped_goal(*goal, registry=reg)
    return before, after


def test_untyped_goal_sees_a_declaration_made_inside_an_enclosing_memo():
    before, after = _untyped_probe()
    assert before is not None and after is None, (before, after)


def test_wrong_fix_untyped_goal_through_a_stale_memo(monkeypatch):
    monkeypatch.setattr(PropertyRegistry, "version", property(lambda self: 0))
    before, after = _untyped_probe()
    assert before is not None and after is not None


def test_a_memoized_answer_replays_its_reads():
    reg = PropertyRegistry()
    s = Symbol("s")
    reg.declare(s, Graded(1))
    with kind_cache(reg):
        with track_reads() as first:
            kind_of(s, reg)
        with track_reads() as second:
            kind_of(s, reg)  # answered from the memo
    assert first and list(second) == list(first), (first, second)


def test_wrong_fix_without_the_replay_the_second_decision_records_nothing(monkeypatch):
    monkeypatch.setattr(kind_cache._Memo, "_log", classmethod(lambda cls: None))
    reg = PropertyRegistry()
    s = Symbol("s")
    reg.declare(s, Graded(1))
    with kind_cache(reg):
        kind_of(s, reg)
        with track_reads() as second:
            kind_of(s, reg)
    assert not second


def test_another_thread_does_not_use_the_memo():
    import jacopy.central.objects.kind as K

    reg = PropertyRegistry()
    s, t = Symbol("s"), Symbol("t")
    reg.declare(t, Graded(2))
    with kind_cache(reg):
        kind_of(s, reg)
        memo = K._active_memo()[1]
        out = {}
        th = threading.Thread(target=lambda: out.setdefault("k", kind_of(t, reg).kind))
        th.start()
        th.join()
        assert out["k"] == "form"
        assert dict.__contains__(memo, s) and not dict.__contains__(memo, t)
