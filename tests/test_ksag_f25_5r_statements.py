"""K-SAG Faz 2.5 round 5, lane R (lane C sweep, item (d)): a Theorem's
statement never claims more than its goal.

Many library records prove an operator identity APPLIED to a function
(``Act(V, h) = 0`` for the caller's ``h``) while the statement text claims the
operator identity itself. THE rule (one place, :class:`Theorem`): the
statement of a probe-application goal is qualified FROM THE GOAL, appended
once, never rewriting the author's words — "[proved applied to the given
function h]", or the operator identity for a certified generic probe (THE
probe judge's fresh ProbeFunction).
"""

import dataclasses

from jacopy.algebra.derivation import Act
from jacopy.central.objects import functions, vector_fields
from jacopy.core.expr import Integer, Neg, Sum
from jacopy.core.registry import PropertyRegistry
from jacopy.proof.chain import ProofChain
from jacopy.proof.kernel.extensionality import fresh_generic_function
import jacopy.proof.theorems as TH


def _thm(lhs, rhs, statement="X(h) = Y(h)"):
    return TH.Theorem(name="t", statement=statement, lhs=lhs, rhs=rhs, proof=ProofChain([]))


def test_a_probe_application_goal_qualifies_its_statement_once():
    reg = PropertyRegistry()
    (h,) = functions("h", registry=reg)
    X, Y = vector_fields("X Y")
    t = _thm(Sum(Act(X, h), Neg(Act(Y, h))), Integer(0), "X = Y")
    assert t.statement == "X = Y [proved applied to the given function h]"
    again = dataclasses.replace(t)  # re-run of the rule: idempotent
    assert again.statement == t.statement
    assert dataclasses.replace(t, statement="X = Y").statement == t.statement  # computed from the goal
    p = fresh_generic_function(avoid=(X, Y), hint="p").atom
    assert _thm(Act(X, p), Act(Y, p), "X = Y").statement == "X = Y [applied to the certified generic probe p: the operator identity]"
    # other goals are untouched; a mixed goal (two functions) is not a probe application
    (g,) = functions("g", registry=reg)
    assert _thm(X, Y, "X = Y").statement == "X = Y"
    assert _thm(Act(X, h), Act(Y, g), "X h = Y g").statement == "X h = Y g"


def test_library_records_carry_the_qualifier():
    from jacopy.packages.generalized.bourbaki_exact import exact_bourbaki_context, prove_lemma_91

    reg = PropertyRegistry()
    (h,) = functions("h", registry=reg)
    E = exact_bourbaki_context("E")
    (u,) = E.sections("u")
    (z,) = E.quintet.z_sections("z")
    r = prove_lemma_91(E, u, z, h, registry=reg)
    assert r.status == "CLOSED"
    assert r.theorem.statement.startswith("ρ([u, χz]_E) = 0")
    assert r.theorem.statement.endswith("[proved applied to the given function h]")


def test_wrong_fix_without_the_rule_the_record_overclaims(monkeypatch):
    monkeypatch.setattr(TH, "qualified_statement", lambda statement, lhs, rhs: statement)
    reg = PropertyRegistry()
    (h,) = functions("h", registry=reg)
    X, Y = vector_fields("X Y")
    assert _thm(Act(X, h), Act(Y, h), "X = Y").statement == "X = Y"  # the ratchet above would be red
