"""What a claim records, and what a citation of it lists, do not follow the order a set is walked in (K-SAG F26-T
fix round 10b, item 2; the acceptance audit of fix round 10, finding K2).

The variables a step mentions are a set of names; the order a Python set of names is walked in changes with the
interpreter's hash seed, from one process to the next. The collector of a chain's record walked such a set: a
theorem whose chain is one citation step about several names, cited again, listed its requirements in an order
that changed with the seed (the verdict and the steps did not). Every walk of the index, schema and citation
subsystem now follows the order of the step's own record, of the binders, or of the names.
"""

from __future__ import annotations

import os
import subprocess
import sys

from jacopy.central.objects.frame import frame
from jacopy.core.binding import BoundVar
from jacopy.core.expr import Symbol
from jacopy.core.index import EMPTY_SCOPE, IndexRequirement, claim_requirements, index_names, new_claim, state_claim

_E = frame("e")
SEEDS = ("0", "1", "2", "3", "7", "11")

#: one fresh process: a lemma about several free names, cited (level 1), the citing chain made a theorem and cited
#: again (level 2); prints the record of each citation, the requirements of each result and the result's text
_PROGRAM = r"""
from jacopy.algebra.derivation import Act
from jacopy.central.objects import functions
from jacopy.central.objects.frame import FrameIndex, frame, kronecker_delta as kd
from jacopy.core.expr import Product, Sum
from jacopy.core.index import requirements_among
from jacopy.core.indexed_sum import IndexedSum
from jacopy.core.registry import PropertyRegistry
from jacopy.packages.metric_affine.metric_affine_expansion import metric_affine_engine
from jacopy.proof.expansion import ExpansionEngine
from jacopy.proof.result import prove
from jacopy.proof.strategies import ExpandAndSimplify
from jacopy.proof.theorems import Theorem, TheoremDefinition

reg = PropertyRegistry()
(f,) = functions("f", registry=reg)
e = frame("e")
for names in (("c", "b"), ("x", "y", "z", "w"), ("q", "p", "n", "m", "k")):
    lhs = Sum(*(IndexedSum(FrameIndex("s"), e, Product(kd("s", n), Act(e.field("s"), f))) for n in names))
    rhs = Sum(*(Act(e.field(n), f) for n in names))
    for method in ({}, {"method": ExpandAndSimplify()}):
        chain = prove(lhs, rhs, engine=metric_affine_engine(registry=reg), registry=reg, **method).chain
        for level in (1, 2):
            theorem = Theorem(f"L{level}", "cited", lhs, rhs, chain).with_structural_requires(registry=reg)
            citation = TheoremDefinition(theorem)
            engine = ExpansionEngine()
            engine.register(citation)
            result = prove(lhs, rhs, engine=engine, registry=reg)
            print(level, result.status, len(result.chain))
            print("record:", [str(r) for r in citation.recorded_equality()[0]])
            print("requires:", [a.name for a in result.requires])
            print("steps:", [[str(r) for r in requirements_among(s.registry_facts)] for s in result.chain])
            print(result)
            chain = result.chain
"""


def _run(seed):
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = dict(os.environ, PYTHONHASHSEED=seed, PYTHONPATH=root, PYTHONDONTWRITEBYTECODE="1")
    done = subprocess.run([sys.executable, "-c", _PROGRAM], env=env, capture_output=True, timeout=600)
    assert done.returncode == 0, done.stderr.decode(errors="replace")[-2000:]
    return done.stdout


def test_records_and_requirements_are_the_same_bytes_whatever_the_hash_seed():
    """Six fresh processes, six hash seeds: the records of the citations, the requirements and the printed
    results are byte for byte the same. (With the collector walking a set, the four-name case gave nine
    different texts over twenty seeds.)"""
    outputs = {seed: _run(seed) for seed in SEEDS}
    reference = outputs[SEEDS[0]]
    assert b"CLOSED" in reference and b"RESIDUAL" not in reference
    assert reference.count(b"record:") == 12
    for seed, out in outputs.items():
        assert out == reference, f"PYTHONHASHSEED={seed} prints another text"


def _var(name):
    return BoundVar("index", name)


def test_the_collector_follows_the_record_of_the_step_not_the_set_of_its_variables():
    """Whatever order the step's free variables are handed over in, the claim lists the step's requirements in
    the step's own order, then the context names by name."""
    names = ("m", "z", "a", "q", "c", "k", "b", "y")
    record = tuple(IndexRequirement(_var(n), _E) for n in names)
    free = [_var(n) for n in names] + [BoundVar("atom", Symbol("f"))]
    whole = free + [_var(n) for n in ("w", "d", "r")]
    orders = (free, free[::-1], sorted(free, key=repr), free[3:] + free[:3])
    claims = []
    for order in orders:
        claim = new_claim()
        state_claim(claim, record, EMPTY_SCOPE, frozenset(order), frozenset(whole))
        claims.append(claim_requirements(claim))
    expected = record + tuple(IndexRequirement(_var(n), None) for n in ("d", "r", "w"))
    assert all(c == expected for c in claims)


def test_a_variable_mentioned_with_no_record_is_a_fact_in_every_order():
    record = (IndexRequirement(_var("b"), _E),)
    for free in (("a", "b"), ("b", "a")):
        claim = new_claim()
        state_claim(claim, record, EMPTY_SCOPE, frozenset(_var(n) for n in free))
        assert claim["facts"] == {_var("a")}
        assert claim_requirements(claim) == record


def test_the_index_names_come_in_the_order_of_the_names():
    names = ("m", "z", "a", "q", "c")
    assert [v.key for v in index_names(frozenset(_var(n) for n in names))] == sorted(names)
    assert [v.key for v in index_names([_var(n) for n in names] + [BoundVar("atom", Symbol("f"))])] == sorted(names)


def test_the_variables_a_site_is_about_come_in_a_fixed_order_free_atoms_included():
    """``Scope.reach``: after the bound variables and the free names, the other free variables come in the
    structural order of their atoms, whatever order they are given in."""
    atoms = [BoundVar("atom", Symbol(n)) for n in ("u", "g", "x", "a", "p")]
    given = [_var("b")] + atoms + [_var("a")]
    forward = list(EMPTY_SCOPE.reach(given))
    assert forward == list(EMPTY_SCOPE.reach(given[::-1])) == list(EMPTY_SCOPE.reach(given[2:] + given[:2]))
    assert forward[:2] == [_var("a"), _var("b")]
    assert set(forward[2:]) == set(atoms)
