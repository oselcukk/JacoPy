"""K-SAG F26 MEK-instance, second family: ``[π,π]_SN = 0`` and ``dω = 0`` in their expanded faces.

``prove_poisson_jacobi`` used to combine its two legs (``[π,π](df,dg,dh) = 2·Σ_cyc`` without the declaration,
``[π,π](df,dg,dh) = 0`` with it) by a hand-built "combine the two legs; divide by 2" step; the general SN
evaluation and the closedness instances did the same. The legs are now cited as records
(``tilde._declared_face_zero``, :mod:`jacopy.proof.instances`), so the instance replays, the builders citing it
are CLOSED, and their requirements name the declaration. A face the declaration does not kill, or a seed that
is not the instance, is never accounted for.
"""

from __future__ import annotations

import pytest

from jacopy.core.expr import Integer, Neg, Sum
from jacopy.core.registry import PropertyRegistry
from jacopy.proof.strategies import ProofFailure


def _poisson(names, declare=True):
    import jacopy
    from jacopy.packages.poisson.core import poisson_structure

    reg = PropertyRegistry()
    f, g, h = jacopy.functions(names[0], registry=reg)
    alpha, beta, gamma = jacopy.forms(names[1], degree=1)
    X, Y, Z = jacopy.vector_fields(names[2])
    P = poisson_structure("pi", declare=("poisson",)) if declare else poisson_structure("pi")
    return reg, (f, g, h), (alpha, beta, gamma), (X, Y, Z), P


def _declaration_named(result, text):
    return any(a.kind == "declared" and text in a.name for a in result.requires)


PNAMES = [("f g h", "alpha beta gamma", "X Y Z"), ("kedi kopek kus", "a1 a2 a3", "P Q S")]


@pytest.mark.parametrize("names", PNAMES)
def test_poisson_jacobi_closes_and_names_the_declaration(names):
    from jacopy.packages.poisson.showcase import prove_poisson_jacobi

    reg, (f, g, h), _, _, P = _poisson(names)
    res = prove_poisson_jacobi(P, f, g, h, registry=reg)
    assert res.status == "CLOSED", res.summary()
    assert _declaration_named(res, "[π, π]_SN = 0")
    assert res.theorem is not None and res.theorem.chain_replayed and not res.theorem.legacy
    assert not any("combine the two legs" in s.rule for s in res.chain.steps)


def _sn_face(names):
    from jacopy.central.tangent.exterior import d
    from jacopy.central.tangent.schouten import sn_bracket
    from jacopy.core.multi_eval import MultiEval
    from jacopy.packages.poisson.showcase import showcase_engine
    from jacopy.packages.poisson.tilde import _normalized_by

    reg, (f, g, h), _, _, P = _poisson(names, declare=False)
    node = MultiEval(sn_bracket(P.pi, P.pi), d(f), d(g), d(h), alternating=True, slot_kind="covector")
    bare = showcase_engine(P, registry=reg, declare_poisson=False)
    return reg, (f, g, h), P, node, bare, _normalized_by(bare, node, reg)


@pytest.mark.parametrize("names", PNAMES)
def test_declared_face_needs_the_declaration(names):
    """With the declaration withheld from the killing engine there is no instance (the face is not zero by
    definitions); with it, the instance replays and names the declaration."""
    from jacopy.packages.poisson.showcase import showcase_engine
    from jacopy.packages.poisson.tilde import _declared_face_zero

    reg, _, P, node, bare, face = _sn_face(names)
    with pytest.raises(ProofFailure):
        _declared_face_zero(node, face, bare, bare, reg, "no declaration")
    declared = showcase_engine(P, registry=reg)  # declare_poisson=True: the structure is declared here
    zero = _declared_face_zero(node, face, bare, declared, reg, "declared")
    assert zero.chain_replayed and not zero.legacy
    assert any(a.kind == "declared" for a in zero.requires)


@pytest.mark.parametrize("names", PNAMES)
def test_wrong_twins_of_the_jacobi_face_are_not_derived(names):
    from jacopy.packages.poisson.showcase import showcase_engine
    from jacopy.packages.poisson.tilde import _declared_face_zero
    from jacopy.proof.instances import zero_in_face

    reg, (f, g, h), P, node, bare, face = _sn_face(names)
    zero = _declared_face_zero(node, face, bare, showcase_engine(P, registry=reg), reg, "declared")
    br = P.bracket
    twins = [
        Sum(br(f, br(g, h)), Neg(br(g, br(h, f))), br(h, br(f, g))),   # one sign flipped
        Sum(br(f, br(g, h)), br(g, br(h, f))),                        # one term missing
        Sum(br(f, br(h, g)), br(g, br(h, f)), br(h, br(f, g))),       # arguments swapped in one bracket
        Sum(face, face, Integer(1)),                                   # not the face
    ]
    for seed in twins:
        with pytest.raises(ProofFailure):
            zero_in_face("twin", seed, [zero], engine=bare, registry=reg)


@pytest.mark.parametrize("names", PNAMES)
def test_poisson_family_closes(names):
    from jacopy.packages.poisson import showcase, tilde

    reg, (f, g, h), (alpha, beta, gamma), (X, Y, Z), P = _poisson(names)
    for res in (
        showcase.prove_hamiltonian_morphism(P, f, g, h, registry=reg),
        tilde.prove_d_tilde_squared_on_exacts(P, f, g, h, registry=reg),
        tilde.prove_lie_tilde_d_iota_commutation_on_exacts(P, f, g, X, h, registry=reg),
        tilde.prove_lie_tilde_d_iota_exact_on_exacts(P, f, g, X, h, registry=reg),
        tilde.prove_lie_tilde_d_iota_commutation_general(P, alpha, beta, X, gamma, registry=reg),
        tilde.prove_lie_tilde_d_iota_exact_general(P, alpha, beta, X, gamma, registry=reg),
    ):
        assert res.status == "CLOSED", res.summary()
        assert not any(a.kind in ("legacy", "unreplayed") for a in res.requires)
        assert _declaration_named(res, "[π, π]_SN = 0")


@pytest.mark.parametrize("names", PNAMES)
def test_hamiltonian_flow_invariance_closes(names):
    from jacopy.packages.poisson.symplectic import prove_hamiltonian_flow_invariance, symplectic_structure

    reg, (f, g, h), _, (X, Y, Z), _P = _poisson(names)
    res = prove_hamiltonian_flow_invariance(symplectic_structure("omega"), f, Y, Z, registry=reg)
    assert res.status == "CLOSED", res.summary()
    # the closedness enters as the structure's stated hypothesis (as before), named in the requirements
    assert any(a.kind in ("declared", "hypothesis") and "dω = 0" in a.name for a in res.requires)
    assert not any(a.kind in ("legacy", "unreplayed") for a in res.requires)
