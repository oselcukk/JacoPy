"""Merge items of K-SAG F25-4 that join two lanes' work (merge round 5).

Each test pins one join: the second lane's site now asks the first lane's
single source, and a wrong fix (the old local copy back) turns it red.
"""
from __future__ import annotations

import pytest

from jacopy.central.objects import PVector, Tensor, forms, functions, vector_fields
from jacopy.core.expr import Integer
from jacopy.core.registry import PropertyRegistry


# --------------------------------------------------------------------------- #
# lanes T5 and R: the locality projector's bundle map is THE musical carrier  #
# judgment (kind.musical_carrier_fit), not a copy                             #
# --------------------------------------------------------------------------- #


def _projector_carriers():
    reg = PropertyRegistry()
    (h,) = functions("h", registry=reg)
    (U,) = vector_fields("U")
    (om,) = forms("ω", degree=1)
    (B,) = forms("B", degree=2)
    C = Tensor("C", upper=0, lower=2)
    Cup = Tensor("Cu", upper=2, lower=0)
    (P,) = (PVector("P", degree=2),)
    return reg, h, U, om, B, C, Cup, P


def test_the_projector_bundle_map_is_the_musical_carrier():
    from jacopy.packages.generalized.exact_locality_projector import linear_projector

    reg, h, U, om, B, C, Cup, P = _projector_carriers()
    for ok in (C, B, Integer(0)):
        assert linear_projector(ok, U, om, registry=reg)[0] == Integer(0)
    for bad in (om, h, P, Cup):
        with pytest.raises(TypeError):
            linear_projector(bad, U, om, registry=reg)


def test_wrong_fix_a_projector_that_does_not_ask_the_carrier_judgment(monkeypatch):
    import jacopy.central.objects.kind as K
    from jacopy.packages.generalized.exact_locality_projector import linear_projector

    reg, h, U, om, B, C, Cup, P = _projector_carriers()
    monkeypatch.setattr(K, "musical_carrier_fit", lambda op, registry=None: "ok")
    # the judgment is the only gate: with it waved through, a bivector passes
    assert linear_projector(P, U, om, registry=reg)[0] == Integer(0)
