"""An algebroid on the tangent bundle is the tangent algebroid, or it is
refused (K-SAG F26-T fix round 7, gate r7 adversary S3 / mathematics gate S-1).

``(TM, σ, [·,·]_σ)`` with ``σ ≠ id`` is a legitimate object (``(TM, 0, 0)``,
a bundle of abelian Lie algebras; ``(TM, N, [·,·]_N)`` for a (1,1)-tensor
``N``), but the library builds every algebroid on a tangent bundle as the
tangent algebroid: its anchor is the identity literally and its bracket the
Lie bracket. ``algebroid("A", TM, anchor_name="σ")`` dropped the anchor
silently, and ``σ(X) = X``, ``[X,Y]_A = [X,Y]`` and the hierarchy axioms closed
with no requirement. The constructor now refuses what it cannot express and
says what to write instead; an algebroid on a tangent bundle with the identity
anchor is the tangent algebroid (documented).
"""

from __future__ import annotations

import pytest

from jacopy.central.algebroid.context import Algebroid, AnchoredVF, algebroid, tangent_algebroid
from jacopy.central.objects import vector_fields
from jacopy.central.objects.bundle import TM, Bundle, TangentBundle
from jacopy.central.tangent.lie_bracket import lie_bracket


@pytest.mark.parametrize("bundle", [TM, TangentBundle(dim=3)], ids=["TM", "TM3"])
@pytest.mark.parametrize("declare", [(), ("lie",)], ids=["bare", "lie"])
def test_another_anchor_on_the_tangent_bundle_is_refused(bundle, declare):
    for build in (lambda: algebroid("A", bundle, anchor_name="σ", declare=declare),
                  lambda: Algebroid("A", bundle, anchor_name="σ", declare=declare)):
        with pytest.raises(ValueError, match=r"tangent_algebroid\(\).*Bundle"):
            build()


def test_another_anchor_on_another_bundle_is_kept():
    A = algebroid("A", Bundle("B"), anchor_name="σ")
    (X,) = A.sections("X")
    assert A.anchor_name == "σ" and isinstance(A.anchor(X), AnchoredVF) and A.anchor(X).anchor_name == "σ"


def test_an_algebroid_on_the_tangent_bundle_with_the_identity_anchor_is_the_tangent_algebroid():
    X, Y = vector_fields("X Y")
    for A in (tangent_algebroid(), algebroid("A", TM), algebroid("TM", TangentBundle(dim=3), declare=("metric",))):
        assert A.is_tangent and A.anchor(X) is X and A.bracket(X, Y) == lie_bracket(X, Y)


def test_the_anchor_node_is_not_built_on_the_tangent_bundle():
    # the second reading of rho(X) on TM (a node typed mismatch beside anchor(X) is X) is refused at construction
    (X,) = vector_fields("X")
    with pytest.raises(ValueError, match="identity"):
        AnchoredVF(tangent_algebroid(), X)
    with pytest.raises(ValueError, match="identity"):
        AnchoredVF(algebroid("A", TM).carrier, X)


def test_a_derived_context_of_a_tangent_algebroid_is_the_tangent_algebroid():
    # fix round 8 (gate r8 MK M-1 = K1 M-1; chef's decision 1): E^∇ has the base's anchor and the bracket
    # [u,v] - Λ(u,v); on TM the locality operator vanishes, so it is the tangent algebroid again (round 7 refused
    # it). Its bridges are measured in test_contract_tangent_derived.py
    from jacopy.packages.metric_affine.derived import derived_algebroid
    from jacopy.packages.metric_affine.e_connection import e_connection

    X, Y = vector_fields("X Y")
    D = derived_algebroid(tangent_algebroid(), e_connection(tangent_algebroid()))
    assert D.is_tangent and D.anchor(X) is X and D.bracket(X, Y) == lie_bracket(X, Y)
