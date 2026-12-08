"""A chain a verdict was read from no longer changes (K-SAG F26 core round, mk-A1).

``show_equal`` returned a mutable ``CertifiedChain``: a step could be appended and its ``requires`` replaced after
THE kernel sealed it, and a ``ProofResult``'s chain could grow after the verdict (``prove(...).chain.append(…)``
left a CLOSED result with a step the kernel never judged). A ``Theorem`` whose requirements were derived kept the
caller's chain: appending to it afterwards left the record's cached ``chain_replayed`` True while the record's own
chain no longer replayed (``TheoremBook.add`` verified, ``cite`` accepted, ``from_theorem`` UNVERIFIED).

* ``CertifiedChain``, every ``ProofResult.chain`` and the proof of a derived ``Theorem`` are sealed
  (``jacopy.proof.replay.SealedChain``): ``append`` / ``extend`` raise, ``requires`` is read-only, a chain has no
  item assignment.
* The caller's own chain stays the caller's: a result or a derived record holds a sealed copy of its steps, so a
  later change to the caller's chain changes nothing that was read from the copy.
* A copy (pickle, deepcopy) of a sealed chain is sealed; ``ProofChain(chain.steps)`` is the way to extend one.
"""

from __future__ import annotations

import copy
import pickle

import pytest

import jacopy as j
from jacopy.errors import JacoPyValueError
from jacopy.proof.chain import ProofChain
import jacopy.proof.replay as _replay
from jacopy.proof.result import Goal, ProofResult, certify
from jacopy.proof.theorems import Theorem, TheoremBook, TheoremDefinition
from jacopy.proof.verifier import CertifiedChain


@pytest.fixture()
def setting():
    reg = j.PropertyRegistry()
    f, h = j.functions("f h", registry=reg)
    return reg, f, h


class _Missing:  # the type before this round (the red run: every isinstance check fails)
    pass


SealedChain = getattr(_replay, "SealedChain", _Missing)


def sealed(chain):
    return _replay.sealed(chain)


def _false_step():
    return j.ProofStep(j.One, j.Zero, "display")


def test_certified_chain_takes_no_step_after_the_verdict(setting):
    reg, f, _ = setting
    c = j.show_equal(j.Sum(f, j.Zero), f, registry=reg)
    assert isinstance(c, CertifiedChain) and isinstance(c, SealedChain) and isinstance(c, ProofChain)
    n = len(c)
    with pytest.raises(JacoPyValueError, match="sealed"):
        c.append(_false_step())
    with pytest.raises(JacoPyValueError, match="sealed"):
        c.extend([_false_step()])
    with pytest.raises((TypeError, AttributeError)):
        c[0] = _false_step()  # type: ignore[index]
    assert len(c) == n


def test_certified_chain_requires_is_read_only(setting):
    reg, f, _ = setting
    c = j.show_equal(j.Sum(f, j.Zero), f, registry=reg)
    before = c.requires
    with pytest.raises(AttributeError):
        c.requires = ()  # type: ignore[misc]
    assert c.requires == before


@pytest.mark.parametrize("status_goal", ["closed", "residual", "invalid_free"])
def test_every_result_chain_is_sealed(setting, status_goal):
    reg, f, h = setting
    if status_goal == "closed":
        r = j.prove(j.Sum(f, j.Zero), f, registry=reg)
        assert r.closed
    elif status_goal == "residual":
        r = j.prove(f, h, registry=reg)
        assert r.status == "RESIDUAL"
    else:
        r = ProofResult.invalid(Goal(f, h), "a reason")
    assert isinstance(r.chain, SealedChain)
    with pytest.raises(JacoPyValueError, match="sealed"):
        r.chain.append(_false_step())
    if r.closed:
        with pytest.raises(JacoPyValueError, match="sealed"):
            r.require().append(_false_step())
    assert r.status == ("CLOSED" if status_goal == "closed" else r.status)


def test_a_closed_result_keeps_the_steps_it_was_judged_on(setting):
    reg, f, _ = setting
    chain = ProofChain(list(j.show_equal(j.Sum(f, j.Zero), f, registry=reg).steps))
    r = certify(Goal(j.Sum(f, j.Zero), f), chain, registry=reg)
    assert r.closed
    n = len(r.chain)
    chain.append(_false_step())  # the caller's chain is the caller's
    assert len(chain) == n + 1 and len(r.chain) == n and r.closed


def test_derived_theorem_is_not_changed_by_its_source_chain(setting):
    reg, f, _ = setting
    plain = ProofChain(list(j.show_equal(j.Sum(f, j.Zero), f, registry=reg).steps))
    t = Theorem("ok", "f+0 = f", j.Sum(f, j.Zero), f, plain).with_structural_requires(reg)
    assert t.chain_replayed and isinstance(t.proof, SealedChain)
    n = len(t.proof)
    plain.append(j.ProofStep(f, j.Zero, "display"))
    # the record's chain is the one it was judged on: its cached verdict and every reader agree
    assert len(t.proof) == n and t.chain_replayed
    assert ProofResult.from_theorem(t, registry=reg).status == "CLOSED"
    book = TheoremBook()
    book.add(t)
    assert book.is_verified("ok") and TheoremDefinition(t).citable
    with pytest.raises(JacoPyValueError, match="sealed"):
        t.proof.append(_false_step())


def test_an_underived_theorem_keeps_the_callers_chain(setting):
    reg, f, _ = setting
    plain = ProofChain(list(j.show_equal(j.Sum(f, j.Zero), f, registry=reg).steps))
    t = Theorem("raw", "f+0 = f", j.Sum(f, j.Zero), f, plain)
    assert t.proof is plain and not t.requires_verified  # nothing was read from it yet


def test_copies_of_a_sealed_chain_are_sealed(setting):
    reg, f, _ = setting
    c = j.show_equal(j.Sum(f, j.Zero), f, registry=reg)
    for dup in (pickle.loads(pickle.dumps(c)), copy.deepcopy(c), copy.copy(c)):
        assert type(dup) is CertifiedChain and len(dup) == len(c) and dup.requires == c.requires
        with pytest.raises(JacoPyValueError, match="sealed"):
            dup.append(_false_step())
    r = j.prove(j.Sum(f, j.Zero), f, registry=reg)
    dup = copy.deepcopy(r.chain)
    with pytest.raises(JacoPyValueError, match="sealed"):
        dup.append(_false_step())


def test_extending_means_a_new_chain(setting):
    reg, f, _ = setting
    c = j.show_equal(j.Sum(f, j.Zero), f, registry=reg)
    longer = ProofChain(c.steps)
    longer.append(_false_step())
    assert len(longer) == len(c) + 1
    # a new chain is judged again: the false step does not close 1 = 0
    assert certify(Goal(j.Sum(f, j.Zero), j.Zero), longer, registry=reg).status != "CLOSED"


def test_sealed_is_idempotent(setting):
    reg, f, _ = setting
    c = j.show_equal(j.Sum(f, j.Zero), f, registry=reg)
    assert sealed(c) is c
    plain = ProofChain(c.steps)
    s = sealed(plain)
    assert s is not plain and isinstance(s, SealedChain) and s.steps == plain.steps


@pytest.mark.parametrize("method", ["append", "extend"])
def test_the_base_class_method_does_not_open_the_seal(setting, method):
    # ``ProofChain.append(sealed_chain, step)`` (the base class's method called on a sealed chain) changed it: a
    # derived theorem kept chain_replayed True while from_theorem said UNVERIFIED (K-SAG F26 core fix 1)
    reg, f, _ = setting
    plain = ProofChain(list(j.show_equal(j.Sum(f, j.Zero), f, registry=reg).steps))
    t = Theorem("ok", "f+0 = f", j.Sum(f, j.Zero), f, plain).with_structural_requires(reg)
    r = j.prove(j.Sum(f, j.Zero), f, registry=reg)
    c = j.show_equal(j.Sum(f, j.Zero), f, registry=reg)
    for chain in (t.proof, r.chain, c):
        n = len(chain)
        with pytest.raises(JacoPyValueError, match="sealed"):
            if method == "append":
                ProofChain.append(chain, _false_step())
            else:
                ProofChain.extend(chain, [_false_step()])
        assert len(chain) == n
    assert t.chain_replayed and ProofResult.from_theorem(t, registry=reg).status == "CLOSED"
    assert r.closed
