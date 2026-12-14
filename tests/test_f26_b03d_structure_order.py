"""K-SAG F26 B03 fix: the order of structures does not change what an assembled engine assumes or proves.

B03 added the FI pairing-swap consequence to the tilde engine an FI-declaring structure HOSTS; an
FI-declaring structure that was a MEMBER of ``assemble_engine`` (not the first structure) did not get it,
and the rule's key did not name its structure (two FI-declaring structures kept the host's rule only).
So the B03 swap identity closed with ``structures=(N1, N2)`` and was left RESIDUAL with ``(N2, N1)``.

The contract: for every order of three structures (two declaring the FI, one not; one name set
meaningless), the engine's rule keys, owners, verdicts and requirements are the same; the swap closes
exactly for the FI-declaring structures and rests on that structure's declaration alone.
"""

from __future__ import annotations

import itertools

import pytest

from jacopy.algebra.derivation import Act
from jacopy.central.objects import forms, functions
from jacopy.central.objects.interior import Interior
from jacopy.central.tangent.exterior import d
from jacopy.central.tangent.lie_bracket import lie_bracket
from jacopy.core.expr import Integer, Sum
from jacopy.core.registry import PropertyRegistry

#: two name sets of three structures; the first meaningless (no verdict may rest on a name)
NAMINGS = [("kedi", "kopek", "balik"), ("Π₁", "Π₂", "Π₃")]
#: which of the three structures declare the fundamental identity
DECLARES = (True, False, True)


def _world(names):
    from jacopy.packages.poisson.nambu import nambu_structure

    reg = PropertyRegistry()
    (h,) = functions("h", registry=reg)
    a, b = forms("a b", degree=2)
    structures = tuple(
        nambu_structure(n, p=2, declare=("fundamental-identity",) if fi else ())
        for n, fi in zip(names, DECLARES)
    )
    return reg, h, a, b, structures


def _swap(N, a, b, h):
    """``Π(dι_{Πb}a) + Π(dι_{Πa}b)`` on ``h`` (B03's Lambda^p slot): zero under N's FI."""

    def term(x, y):
        return N.sharp_vf(d(Act(Interior(N.sharp_vf(x)), y)))

    return Act(Sum(term(b, a), term(a, b)), h)


def _morphism(N, a, b):
    from jacopy.packages.poisson.nambu import nambu_koszul_bracket

    return lie_bracket(N.sharp_vf(a), N.sharp_vf(b)), N.sharp_vf(nambu_koszul_bracket(N, a, b))


def _scope(r):
    return r.status, frozenset((x.kind, x.name, getattr(getattr(x, "owner", None), "name", None)) for x in r.requires)


def _summary(order, reg, h, a, b, structures):
    from jacopy.core.trust import key_of
    from jacopy.proof.result import prove
    from jacopy.proof.strategies import ExpandAndSimplify
    from jacopy.research import assemble_engine

    goals = [_swap(N, a, b, h) for N in structures]
    morph = [_morphism(N, a, b) for N in structures]
    eng = assemble_engine(*goals, *(m[0] for m in morph), registry=reg, structures=order)
    keys = frozenset(key_of(r) for r in eng.definitions)
    swaps = [
        prove(g, Integer(0), method=ExpandAndSimplify(), registry=reg, engine=eng, max_steps=600000)
        for g in goals
    ]
    morphs = [prove(lhs, rhs, engine=eng, registry=reg) for lhs, rhs in morph]
    return keys, dict(eng.owners), [_scope(r) for r in swaps], [_scope(r) for r in morphs]


@pytest.mark.parametrize("names", NAMINGS)
def test_three_structures_in_every_order_assume_and_prove_the_same(names):
    reg, h, a, b, structures = _world(names)
    base = _summary(structures, reg, h, a, b, structures)
    keys, owners, swaps, morphs = base
    # the swap closes exactly where the structure declares the FI, and rests on THAT declaration
    for N, fi, (status, scope) in zip(structures, DECLARES, swaps):
        assert status == ("CLOSED" if fi else "RESIDUAL"), (N.name, status)
        declared = {(name, owner) for kind, name, owner in scope if kind == "declared"}
        assert {owner for _, owner in declared} == ({N.name} if fi else set())
    for N, fi, (status, _) in zip(structures, DECLARES, morphs):
        assert status == ("CLOSED" if fi else "RESIDUAL"), (N.name, status)
    for order in itertools.permutations(structures):
        if order == structures:
            continue
        assert _summary(order, reg, h, a, b, structures) == base, [N.name for N in order]


@pytest.mark.parametrize("names", NAMINGS)
def test_each_fi_declaring_structure_carries_its_own_swap_rule_in_every_order(names):
    from jacopy.core.trust import key_of
    from jacopy.packages.drinfeld.tilde_calculus import FIPairingSwapConsequence
    from jacopy.research import assemble_engine

    reg, h, a, b, structures = _world(names)
    declaring = {N.name for N, fi in zip(structures, DECLARES) if fi}
    for order in itertools.permutations(structures):
        eng = assemble_engine(*(N.sharp_vf(a) for N in structures), registry=reg, structures=order)
        swaps = [r for r in eng.definitions if isinstance(r, FIPairingSwapConsequence)]
        assert sorted(r.owner.name for r in swaps) == sorted(declaring), [N.name for N in order]
        assert len({key_of(r) for r in swaps}) == len(swaps)
        # a structure that declares nothing gets no swap rule, whatever its place
        assert not any(r.owner.name not in declaring for r in swaps)
