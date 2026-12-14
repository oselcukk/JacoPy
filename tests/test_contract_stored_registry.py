"""A registry and an engine saved in one process work in another (K-SAG F26-T fix round 9, item 3; gate r9 MK M-1).

The registry files a declaration under its property CLASS, and it keyed that table by ``id(class)`` so that no
class's own ``__eq__`` / ``__hash__`` decides a lookup. An ``id`` is an address of the process that made it: the
table went into a pickle with those addresses as keys, and in a new process every lookup missed —
``reg.lookup(f, Graded)`` answered "nothing declared" for a registry that held the declaration, a correct proof was
refused with "declare it", and an engine saved with that registry lost every fact it had been built on. The same
dictionary round-tripped inside ONE process worked (the addresses were still right), which is why no test saw it.
The tables now pickle their (class, value) pairs and file them again where they are loaded.
"""

from __future__ import annotations

import base64
import os
import pickle
import subprocess
import sys
from pathlib import Path

import pytest

import jacopy
import jacopy.central.tangent as tangent
from jacopy.core.properties import Graded
from jacopy.proof.result import prove

ROOT = Path(__file__).resolve().parent.parent

_DUMP = r"""
import base64, pickle, sys
import jacopy
import jacopy.packages.metric_affine as MA
from jacopy.central.algebroid import algebroid
from jacopy.central.objects import Bundle
from jacopy.central.objects.frame import Frame
from jacopy.core.pairing import Pairing

reg = jacopy.PropertyRegistry()
(f,) = jacopy.functions("f", registry=reg)
(X,) = jacopy.vector_fields("X")
E = algebroid("E", Bundle("E"), declare=("local", "regular"))
(u,) = E.sections("u")
nE = MA.e_connection(E)
Dn = MA.derived_algebroid(E, nE)
deng = MA.derived_engine(E, Dn, nE, Frame("e", bundle=E.bundle), registry=reg)
goal = (Pairing(MA.d_derived(Dn, f), u), E.act(u, f))
assert jacopy.prove(*goal, engine=deng, registry=reg).status == "CLOSED"  # it closes where it was built
payload = dict(reg=reg, f=f, X=X, deng=deng, goal=goal)
sys.stdout.write(base64.b64encode(pickle.dumps(payload, protocol=int(sys.argv[1]))).decode())
"""


def _saved_elsewhere(protocol: int) -> dict:
    """The objects of ``_DUMP``, built and pickled by ANOTHER interpreter process."""
    env = dict(os.environ, PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE="1")
    done = subprocess.run([sys.executable, "-B", "-c", _DUMP, str(protocol)], capture_output=True, text=True,
                          env=env, cwd=str(ROOT), timeout=300)
    assert done.returncode == 0, done.stderr[-2000:]
    return pickle.loads(base64.b64decode(done.stdout))


@pytest.fixture(scope="module", params=[2, pickle.HIGHEST_PROTOCOL])
def loaded(request):
    return _saved_elsewhere(request.param)


def test_a_registry_saved_in_another_process_keeps_its_declarations(loaded):
    reg, f = loaded["reg"], loaded["f"]
    assert len(reg) == 1
    assert isinstance(reg.lookup(f, Graded).prop, Graded)
    assert isinstance(reg.get(f, Graded), Graded)


def test_a_proof_closes_with_a_registry_saved_in_another_process(loaded):
    # gate r9 MK M-1: RESIDUAL, "an operand has no shown type … (declare it …)", for a declared f
    res = tangent.prove_cartan_magic_on_functions(loaded["X"], loaded["f"], registry=loaded["reg"])
    assert res.status == "CLOSED", res.reason


def test_an_engine_saved_in_another_process_keeps_what_it_was_built_on(loaded):
    lhs, rhs = loaded["goal"]
    res = prove(lhs, rhs, engine=loaded["deng"], registry=loaded["reg"])
    assert res.status == "CLOSED", res.reason
    # and with a registry declared afresh in this process: the engine carries its own
    reg = jacopy.PropertyRegistry()
    reg.declare(loaded["f"], Graded(0))
    assert prove(lhs, rhs, engine=loaded["deng"], registry=reg).status == "CLOSED"


def test_the_class_table_pickles_its_pairs_not_its_addresses():
    from jacopy.core.registry import _ClassTable, _ExprTable

    table = _ClassTable([(Graded, "a")])
    again = pickle.loads(pickle.dumps(table))
    assert again.of(Graded) == "a" and again == table
    reduced = repr(table.__reduce__())
    assert str(id(Graded)) not in reduced  # no address of this process travels in the pickle
    (f,) = jacopy.functions("f", registry=jacopy.PropertyRegistry())
    exprs = _ExprTable([(f, {Graded: "a"})])
    again = pickle.loads(pickle.dumps(exprs))
    assert again.get(f).of(Graded) == "a" and str(id(Graded)) not in repr(exprs.__reduce__())


def test_a_table_saved_with_another_process_s_addresses_is_filed_again():
    """What a pickle written before this fix restores: the slot state, its keys the saving process's addresses."""
    from jacopy.core.registry import _ClassTable, _ExprTable

    stale = id(Graded) + 4096  # not this process's address of the class
    table = _ClassTable.__new__(_ClassTable)
    table.__setstate__((None, {"_d": {stale: (Graded, "a")}, "_factory": dict}))
    assert table.of(Graded) == "a" and table.holds(Graded) and table.opened(int) == {}
    (f,) = jacopy.functions("f", registry=jacopy.PropertyRegistry())
    exprs = _ExprTable.__new__(_ExprTable)
    exprs.__setstate__((None, {"_d": {("stale", 1): (f, table)}}))
    assert exprs.get(f) is table and f in exprs
