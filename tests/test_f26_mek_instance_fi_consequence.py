"""K-SAG F26 MEK-instance, fix 1: the FI pairing-swap consequence is DERIVED, never declared.

``Π(dι_{Πa}b) = −Π(dι_{Πb}a)`` follows from the declared fundamental identity at ``(a, b)`` and ``(b, a)``,
Lie antisymmetry and the Koszul symmetric part ``[a,b] + [b,a] = dι_{Πa}b + dι_{Πb}a``. It used to be a rule
of role ``assumption`` whose proof was one hand-built step, added by the structure next to the FI
declaration: a result resting on it listed it in ``requires`` as a second declaration, and a CLOSED verdict
rested on a consequence no engine had derived. The contract: the only declaration is the FI; the consequence
is a record the engine derives from it (:mod:`jacopy.proof.instances`), and the builders cite that record.
"""

from __future__ import annotations

import pytest

from jacopy.algebra.derivation import Act
from jacopy.central.objects import forms, functions, vector_fields
from jacopy.central.objects.interior import Interior
from jacopy.central.tangent.exterior import d
from jacopy.core.expr import Neg
from jacopy.core.registry import PropertyRegistry

NAMINGS = [("omega eta", "W"), ("kedi kopek", "Tilki")]
FI_NAME = "declared FI (bracket morphism): [Πω, Πη] = Π[ω,η]_Kos"


def _nambu(p, names, declare=True):
    from jacopy.packages.poisson.nambu import nambu_structure

    reg = PropertyRegistry()
    f, h = functions("f h", registry=reg)
    (W,) = vector_fields(names[1])
    om, et = forms(names[0], degree=p)
    N = nambu_structure(p=p)
    if declare:
        N = N.with_declarations("fundamental-identity")
    return reg, f, h, W, om, et, N


def _all_steps(steps, seen=None):
    """Every step of a chain, the chains of the records it cites included (each record once)."""
    seen = set() if seen is None else seen
    for s in steps:
        yield s
        cited = getattr(s, "cites", None)
        if cited is not None:
            if id(cited) not in seen:
                seen.add(id(cited))
                yield from _all_steps(list(cited.proof.steps), seen)
        else:
            yield from _all_steps(list(s.children), seen)


def _cited_records(steps, seen=None):
    seen = {} if seen is None else seen
    for s in steps:
        cited = getattr(s, "cites", None)
        if cited is not None:
            if id(cited) not in seen:
                seen[id(cited)] = cited
                _cited_records(list(cited.proof.steps), seen)
        else:
            _cited_records(list(s.children), seen)
    return list(seen.values())


def _declared(result):
    return [a for a in result.requires if getattr(a, "kind", None) == "declared"]


@pytest.mark.parametrize("p", [1, 2])
def test_an_fi_structure_declares_the_fi_alone(p):
    import jacopy.packages.drinfeld.tilde_calculus as tc
    from jacopy.proof.expansion import effective_role

    reg, f, h, W, om, et, N = _nambu(p, NAMINGS[0])
    assert [type(r).__name__ for r in N.engine_rules(reg, phase="declared")] == ["NambuMorphismDeclaration"]
    engine = tc._tilde_engine(N, reg)
    assumed = [r for r in engine.definitions if effective_role(r) == "assumption"]
    assert [type(r).__name__ for r in assumed] == ["NambuMorphismDeclaration"]


@pytest.mark.parametrize("names", NAMINGS)
@pytest.mark.parametrize("cond", [2, 3])
def test_conditions_two_three_rest_on_the_fi_alone(names, cond):
    import jacopy.packages.drinfeld.tilde_calculus as tc
    from jacopy.proof.replay import unaccountable_steps

    reg, f, h, W, om, et, N = _nambu(2, names)
    prover = {2: tc.prove_tilde_calculus_condition_two, 3: tc.prove_tilde_calculus_condition_three}[cond]
    r = prover(N, om, et, W, f, h, registry=reg)
    assert r.status == "CLOSED", r.reason
    assert [a.name for a in _declared(r)] == [FI_NAME]
    assert not any("FI consequence" in getattr(a, "name", "") for a in r.requires)
    steps = list(r.chain.steps)
    assert unaccountable_steps(steps) == ()
    for record in _cited_records(steps):
        assert record.chain_replayed and not record.legacy, record.name
        assert unaccountable_steps(list(record.proof.steps)) == (), record.name
        assert [a.name for a in record.requires if getattr(a, "kind", None) == "declared"] in ([], [FI_NAME])
    assert not any("FI consequence" in s.rule and getattr(s, "cites", None) is None for s in _all_steps(steps))


@pytest.mark.parametrize("names", NAMINGS)
def test_the_consequence_is_a_derived_record(names):
    import jacopy.packages.drinfeld.tilde_calculus as tc

    reg, f, h, W, om, et, N = _nambu(2, names)
    engine = tc._tilde_engine(N, reg)
    record = tc.fi_pairing_swap(engine, N, om, et, reg)
    lhs = N.sharp_vf(d(Act(Interior(N.sharp_vf(om)), et)))
    rhs = Neg(N.sharp_vf(d(Act(Interior(N.sharp_vf(et)), om))))
    assert record.lhs == lhs and record.rhs == rhs
    assert record.chain_replayed and not record.legacy
    assert [a.name for a in _declared(record)] == [FI_NAME]
    from jacopy.proof.replay import unaccountable_steps

    assert unaccountable_steps(list(record.proof.steps)) == ()


@pytest.mark.parametrize("names", NAMINGS)
def test_no_fi_declaration_no_consequence(names):
    import jacopy.packages.drinfeld.tilde_calculus as tc

    reg, f, h, W, om, et, N = _nambu(2, names, declare=False)
    engine = tc._tilde_engine(N, reg)
    assert tc.fi_pairing_swap(engine, N, om, et, reg) is None
