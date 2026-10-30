"""K-SAG Faz 2.5 round 5, lane C: caller records, fresh names, oracle.

* F25G4 S-2 (G4-7): a caller's subclass of the library Schouten-Nijenhuis
  bracket is the caller's bracket. The library SN formula never unfolds it
  (one predicate, ``is_library_schouten``, for the rule and the oracle); the
  verifier unfolds it by the caller's own ``expand`` and records that as a
  ``caller`` requirement (one caller-code test with the engine's rule step).
* F25G4 K2 K-4: a plain caller ``GradedBracket`` unfolded by
  ``prove_jacobi`` / ``prove_equivalence`` is recorded the same way.
"""

from __future__ import annotations

import pytest

from jacopy.algebra.lie_bracket_vf import LieBracketVF
from jacopy.brackets.base import BracketApply, GradedBracket
from jacopy.central.objects import functions, p_vectors, vector_fields
from jacopy.central.tangent.schouten import SN, SchoutenBracket, is_library_schouten
from jacopy.central.tangent.tangent_expansion import tangent_engine
from jacopy.core.expr import Integer, Neg, Sum
from jacopy.core.registry import PropertyRegistry
from jacopy.proof.result import prove
from jacopy.proof.theorems import Theorem
from jacopy.proof.verifier import prove_equivalence, prove_jacobi


@pytest.fixture(scope="module")
def env():
    reg = PropertyRegistry()
    f, g, h = functions("f g h", registry=reg)
    X, Y = vector_fields("X Y")
    (P2,) = p_vectors("P2", degree=2)
    return dict(reg=reg, f=f, g=g, h=h, X=X, Y=Y, P2=P2, eng=tangent_engine(registry=reg))


class ZeroSN(SchoutenBracket):
    """A caller's bracket: the library's name and flags, zero by its own definition."""

    def expand(self, a, b, registry=None):
        return Integer(0)


class TwinSN(SchoutenBracket):
    """A caller's subclass that defines nothing of its own."""


class ZeroBracket(GradedBracket):
    def __init__(self):
        super().__init__("Bz", degree=0)

    def expand(self, a, b, registry=None):
        return Integer(0)


def _callers(result):
    return [r for r in result.requires if getattr(r, "kind", None) == "caller"]


def test_the_library_sn_predicate_is_the_exact_library_class():
    assert is_library_schouten(SN)
    assert is_library_schouten(SchoutenBracket())
    assert not is_library_schouten(ZeroSN())
    assert not is_library_schouten(TwinSN())


@pytest.mark.parametrize("method", [None, "search"])
def test_a_caller_sn_subclass_is_not_unfolded_by_the_library_formula(env, method):
    M = ZeroSN()
    kw = {} if method is None else {"method": method}
    lhs = BracketApply(M, env["X"], env["Y"])
    r = prove(lhs, LieBracketVF(env["X"], env["Y"]), engine=env["eng"], registry=env["reg"], **kw)
    assert r.status != "CLOSED"
    d = prove(Sum(lhs, Neg(LieBracketVF(env["X"], env["Y"]))), Integer(0), engine=env["eng"],
              registry=env["reg"], **kw)
    assert d.status != "CLOSED"
    # the right twin: the library bracket itself
    t = prove(BracketApply(SN, env["X"], env["Y"]), LieBracketVF(env["X"], env["Y"]), engine=env["eng"],
              registry=env["reg"], **kw)
    assert t.status == "CLOSED" and not _callers(t)


def test_a_caller_sn_subclass_unfolds_by_its_own_definition_as_a_caller_requirement(env):
    M = ZeroSN()
    r = prove_jacobi(M, env["X"], env["P2"], env["Y"], registry=env["reg"])
    assert r.status == "CLOSED"
    rec = _callers(r)
    assert rec and any("ZeroSN" in str(x) for x in rec)
    assert any("caller bracket" in s.justification and "ZeroSN" in s.justification for s in r.chain.steps)
    thm = Theorem("jac_zero_sn", "jacobi", r.goal.lhs, r.goal.rhs, r.chain).with_structural_requires(env["reg"])
    assert any(getattr(x, "kind", None) == "caller" for x in thm.requires)
    # the two caller-defined unfoldings can never be told apart from the library's
    assert prove_equivalence(M, SN, env["X"], env["Y"], registry=env["reg"]).status != "CLOSED"


def test_the_library_sn_jacobi_and_equivalence_carry_no_caller_record(env):
    r = prove_equivalence(SN, SchoutenBracket(), env["X"], env["Y"], registry=env["reg"])
    assert r.status == "CLOSED" and not _callers(r)


def test_a_caller_twin_subclass_is_still_the_callers_bracket(env):
    T = TwinSN()
    r = prove_equivalence(T, T, env["X"], env["Y"], registry=env["reg"])
    assert r.status == "CLOSED"
    assert any("TwinSN" in str(x) for x in _callers(r))


def test_a_plain_caller_bracket_expansion_is_recorded(env):
    B = ZeroBracket()
    for r in (prove_jacobi(B, env["f"], env["g"], env["h"], registry=env["reg"], engine=env["eng"]),
              prove_equivalence(B, B, env["X"], env["Y"], registry=env["reg"], engine=env["eng"])):
        assert r.status == "CLOSED"
        assert any("ZeroBracket" in str(x) for x in _callers(r))



def test_the_oracle_realizes_sn_on_the_same_predicate(env):
    # the oracle may not import library logic (test_oracle_independence): its
    # own exact-type test answers as is_library_schouten does
    from jacopy.oracle.check import check_equal

    for b in (SN, SchoutenBracket(), ZeroSN(), TwinSN()):
        r = check_equal(BracketApply(b, env["X"], env["Y"]), LieBracketVF(env["X"], env["Y"]), registry=env["reg"])
        assert (r.verdict == "AGREE") == is_library_schouten(b), (type(b).__name__, r.verdict)
