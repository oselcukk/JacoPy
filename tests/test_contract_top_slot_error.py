"""The top-slot Jacobi builder's ERROR carries its Dorfman leg's exception (K-SAG F26 package follow-up round 2,
item 4; audit finding pk-examples-error).

``prove_top_slot_jacobi`` (``packages/drinfeld/examples.py``) rebuilds a failed Dorfman leg's verdict by hand: an
``ERROR`` leg made an ``ERROR`` verdict naming the exception in its reason, but its ``error`` field was ``None``
(the builders that go through :func:`jacopy.proof.legs.leg_failed` carry it since the first package round). Now
the hand-built verdict carries the leg's ``error`` too; every other failed leg carries none (unchanged).
"""

from __future__ import annotations

import jacopy as j
from jacopy.core.expr import Integer
from jacopy.proof.result import Goal, engine_failure

INJECTED = "injected library bug in the Dorfman leg"


def _top_slot(monkeypatch, leg):
    import jacopy.packages.drinfeld.double as DM
    from jacopy.packages.drinfeld.examples import prove_top_slot_jacobi
    from jacopy.packages.poisson import nambu_structure

    monkeypatch.setattr(DM, "prove_dorfman_jacobi_form", leg)
    p = 2
    reg = j.PropertyRegistry()
    U, V, W = j.vector_fields("U V W")
    a, b, c = j.forms("α β γ", degree=p)
    A, B, C = j.forms("A B C", degree=2 * p + 1)
    slots = j.vector_fields(" ".join(f"Y{i}" for i in range(2 * p + 1)))
    r, _ = prove_top_slot_jacobi(nambu_structure("Π", p=p), U, a, A, V, b, B, W, c, C, slots, registry=reg)
    return r


def test_an_error_dorfman_leg_carries_its_exception(monkeypatch):
    r = _top_slot(monkeypatch, lambda *a, **kw: engine_failure(Goal(Integer(1), Integer(1)), KeyError(INJECTED)))
    assert r.status == "ERROR" and not r.closed
    assert r.error is not None and r.error.type_name == "KeyError" and INJECTED in r.error.message
    assert "error: KeyError" in r.summary()


def test_a_residual_dorfman_leg_carries_no_exception(monkeypatch):
    def residual(*a, **kw):
        reg = j.PropertyRegistry()
        f, h = j.functions("f_res h_res", registry=reg)
        return j.prove(f, h, registry=reg)

    r = _top_slot(monkeypatch, residual)
    assert r.status == "RESIDUAL" and r.error is None
