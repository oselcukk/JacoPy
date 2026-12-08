"""The UNVERIFIED census of the library theorem builders (K-SAG F25 round 2,
lane P: "prove_* builders: convert, do not remove").

Every module-level ``prove_*`` of ``jacopy.central`` and ``jacopy.packages``
is a ``@prover`` builder: it builds its goal and returns THE kernel's
``ProofResult``. A builder whose chain cannot be replayed yet declares why
(``@prover(unverified="...")``); the declarations are THE census, kept
honest by the ``tests/conftest.py`` fixture (an undeclared builder
returning UNVERIFIED, or a declared one returning CLOSED, fails the test that
ran it; a declared builder may still close a degenerate instance). This
ratchet:

* every builder is a ``@prover`` (statically, every module);
* the number of declared-UNVERIFIED builders per package never grows above
  its ceiling (lower the ceiling when a builder becomes CLOSED; never raise it);
* every declaration states a reason;
* wrong-fix controls: an undecorated builder is seen; an undeclared
  UNVERIFIED verdict is recorded (a declaration is an upper bound).
"""

from __future__ import annotations

import ast
import importlib
import pathlib

import pytest

import jacopy
from jacopy.core.expr import Integer, Symbol
from jacopy.proof import result as R

ROOT = pathlib.Path(jacopy.__file__).resolve().parent

#: declared-UNVERIFIED builders per package (the start of the ratchet,
#: K-SAG F25 round 2; may only decrease; K-SAG F26 MEK-instance: drinfeld 7 → 4 (tilde (D.5)-(D.7)),
#: generalized 16 → 15 (θ-double Jacobi): the declared-FI instances are derived; poisson 9 → 0: the
#: [π,π]_SN = 0 / dω = 0 instances are derived)
CEILING = {
    "central/algebroid": 5,
    "central/tangent": 0,
    "packages/drinfeld": 4,
    "packages/generalized": 15,
    "packages/metric_affine": 5,
    "packages/poisson": 0,
}


def _package_of(rel: str) -> str:
    parts = rel.split("/")
    return "/".join(parts[:2])


def scan_builders(sources):
    """``[(package, module path, name, decorated)]`` for every module-level
    ``prove_*`` function of the given ``(relative path, tree)`` sources."""
    out = []
    for rel, tree in sources:
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("prove_"):
                decorated = any(
                    (isinstance(d, ast.Call) and getattr(d.func, "id", None) == "prover")
                    for d in node.decorator_list
                )
                out.append((_package_of(rel), rel, node.name, decorated))
    return out


def _library_sources():
    for sub in ("central", "packages"):
        for path in sorted((ROOT / sub).rglob("*.py")):
            yield path.relative_to(ROOT).as_posix(), ast.parse(path.read_text(encoding="utf-8"))


def _builders():
    found = []
    for pkg, rel, name, decorated in scan_builders(_library_sources()):
        module = importlib.import_module("jacopy." + rel[:-3].replace("/", "."))
        found.append((pkg, rel, name, decorated, getattr(module, name)))
    return found


def test_every_builder_is_a_prover():
    missing = [(rel, name) for _, rel, name, decorated, fn in _builders()
               if not (decorated and getattr(fn, "__jacopy_prover__", False))]
    assert not missing, missing


def test_the_unverified_census_only_shrinks():
    counts = {}
    for pkg, rel, name, _, fn in _builders():
        reason = getattr(fn, "unverified_reason", None)
        if reason is not None:
            assert reason.strip() and len(reason) > 20, (rel, name, reason)
            counts[pkg] = counts.get(pkg, 0) + 1
    for pkg in set(counts) | set(CEILING):
        assert pkg in CEILING, f"a new package with UNVERIFIED builders: {pkg}"
        assert counts.get(pkg, 0) <= CEILING[pkg], (pkg, counts.get(pkg, 0), CEILING[pkg])


def test_wrong_fix_an_undecorated_builder_is_seen(tmp_path):
    src = "def prove_thing(x):\n    return x\n\n@prover()\ndef prove_ok(x):\n    return x\n"
    rows = scan_builders([("packages/fake/mod.py", ast.parse(src))])
    assert rows == [("packages/fake", "packages/fake/mod.py", "prove_thing", False),
                    ("packages/fake", "packages/fake/mod.py", "prove_ok", True)]


def _hand_built(goal_lhs, goal_rhs):
    from jacopy.proof.chain import ProofChain
    from jacopy.proof.step import ProofStep

    return R.certify(R.Goal(goal_lhs, goal_rhs),
                     ProofChain([ProofStep(goal_lhs, goal_rhs, rule="by hand", justification="the author's word")]))


def test_census_records_both_directions():
    a = Symbol("a")

    @R.prover()
    def prove_undeclared():
        return _hand_built(a, Integer(0))

    @R.prover(unverified="a declared narrative argument that the engine does not derive")
    def prove_declared_but_closed():
        return R.prove(a, a)

    @R.prover(unverified="a declared narrative argument that the engine does not derive")
    def prove_declared():
        return _hand_built(a, Integer(0))

    del R.CENSUS_MISMATCHES[:]
    try:
        assert prove_undeclared().status == "UNVERIFIED"
        assert prove_declared_but_closed().status == "CLOSED"
        assert prove_declared().status == "UNVERIFIED"
        # a declaration is an upper bound: a declared builder may close a degenerate instance
        kinds = [m[2] for m in R.CENSUS_MISMATCHES]
        assert kinds == ["undeclared UNVERIFIED"], R.CENSUS_MISMATCHES
    finally:
        del R.CENSUS_MISMATCHES[:]


def test_only_the_outermost_builder_is_judged():
    a = Symbol("a")

    @R.prover()
    def prove_inner():
        return _hand_built(a, Integer(0))

    @R.prover(unverified="it cites a narrative helper result that the engine does not derive")
    def prove_outer():
        return prove_inner()

    del R.CENSUS_MISMATCHES[:]
    try:
        assert prove_outer().status == "UNVERIFIED"
        assert not R.CENSUS_MISMATCHES
    finally:
        del R.CENSUS_MISMATCHES[:]


def test_a_reason_is_required():
    with pytest.raises(ValueError):
        R.prover(unverified="  ")
