"""K-SAG F26 MEK-instance, fix 2: the FI-collapse builder takes the shared tilde path.

``prove_fi_collapses_twisted_compat`` (``H(U, R(eta, mu)) = 0`` under the declared FI) proved on the
FI-declaring tilde engine directly, so the FI pairing-swap records the residual calls for were never derived:
at p = 2 the verdict depended on the argument order (CLOSED for one order, RESIDUAL for the swapped one, and
which order closed depended on the names). The contract: both orders close for every naming, and the only
declaration the result rests on is the FI itself (the pairing swap is a derived record, never a declaration).
"""

from __future__ import annotations

import pytest

from jacopy.central.objects import forms, vector_fields
from jacopy.core.registry import PropertyRegistry

NAMINGS = [("zz yy xx", "Cc"), ("kedi kopek kus", "Tilki")]
FI_NAME = "declared FI (bracket morphism): [Πω, Πη] = Π[ω,η]_Kos"


def _setup(names):
    from jacopy.packages.poisson.nambu import nambu_structure

    reg = PropertyRegistry()
    (U,) = vector_fields(names[1])
    x, y, z = forms(names[0], degree=2)
    (H,) = forms("Hr", degree=4)
    Y1, Y2 = vector_fields("Yr1 Yr2")
    N = nambu_structure(p=2, declare=("fundamental-identity",))
    return reg, N, H, U, (x, y), [Y1, Y2]


@pytest.mark.parametrize("names", NAMINGS, ids=[n[0].split()[0] for n in NAMINGS])
@pytest.mark.parametrize("order", ["first-second", "second-first"])
def test_fi_collapse_closes_in_either_argument_order(names, order):
    from jacopy.packages.drinfeld.roytenberg import prove_fi_collapses_twisted_compat

    reg, N, H, U, (x, y), slots = _setup(names)
    eta, mu = (x, y) if order == "first-second" else (y, x)
    res = prove_fi_collapses_twisted_compat(N, H, U, eta, mu, slots, registry=reg)
    assert res.status == "CLOSED", res.reason
    assumed = sorted({q.name for q in res.requires if q.kind in ("declared", "hypothesis", "legacy")})
    assert assumed == [FI_NAME]
