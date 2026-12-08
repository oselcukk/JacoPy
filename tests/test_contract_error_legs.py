"""A leg whose result is ``ERROR`` did not close (K-SAG F26 core round, audit finding ck-S1).

``ERROR`` (the library's own exception while a proof ran, mk-A2) is a sixth status. A multi-leg builder that
tested "the leg did not close" by listing the old failing statuses (``RESIDUAL``, ``BUDGET``, ``INVALID``) read an
``ERROR`` leg as closed: it built the leg's theorem from an empty chain and went on, and the library's exception
vanished from the builder's verdict (its reason and ``summary()``).

* A leg that did not reach its goal (any status but ``CLOSED`` / ``UNVERIFIED``) makes the builder's verdict
  (:func:`jacopy.proof.legs.leg_failed`): an ``ERROR`` leg makes an ``ERROR`` verdict naming the exception.
* A builder that rebuilds a failed leg's verdict by hand keeps ``ERROR`` as ``ERROR`` (never ``RESIDUAL``).
* The builder's ``ERROR`` carries the leg's ``error`` (the exception's type, message and module; K-SAG F26 package
  follow-up round, item 2): before, only the reason named it, and ``result.error`` was ``None``.
"""

from __future__ import annotations

import pytest

import jacopy as j
from jacopy.core.expr import Integer
from jacopy.proof.result import Goal, engine_failure

INJECTED = "injected library bug"


def _error(lhs, rhs, where):
    return engine_failure(Goal(lhs, rhs), KeyError(f"{INJECTED} in the {where} leg"))


@pytest.fixture()
def nambu_args():
    from jacopy.packages.poisson import nambu_structure

    reg = j.PropertyRegistry()
    U, V, W = j.vector_fields("U V W")
    omega, eta, mu = j.forms("omega eta mu", degree=1)
    (ff,) = j.functions("f", registry=reg)
    (Y,) = j.vector_fields("Y")
    N = nambu_structure("Pi_FI", p=1, declare=("fundamental-identity",))
    return (N, U, omega, V, eta, W, mu, ff, [Y]), reg


def test_an_error_in_the_bridge_leg_is_the_builders_error(nambu_args, monkeypatch):
    import jacopy.packages.drinfeld.twist as TW
    from jacopy.packages.drinfeld import prove_nambu_double_jacobi_via_twist

    real = TW._kernel_prove
    calls = []

    def kernel(lhs, rhs, **kw):
        calls.append(1)
        if len(calls) == 1:
            return _error(lhs, rhs, "bridge")
        return real(lhs, rhs, **kw)

    monkeypatch.setattr(TW, "_kernel_prove", kernel)
    args, reg = nambu_args
    r = prove_nambu_double_jacobi_via_twist(*args, registry=reg)
    assert r.status == "ERROR" and not r.closed
    assert "bridge" in r.reason and INJECTED in r.reason
    assert INJECTED in r.summary()
    assert len(calls) == 1  # the builder stopped at the failed leg


def test_an_error_in_the_dorfman_leg_is_the_builders_error(nambu_args, monkeypatch):
    import jacopy.packages.drinfeld.double as DM
    import jacopy.packages.drinfeld.twist as TW
    from jacopy.packages.drinfeld import prove_nambu_double_jacobi_via_twist

    real = TW._kernel_prove
    calls = []

    def kernel(lhs, rhs, **kw):
        calls.append(1)
        if len(calls) == 1:
            # the bridge leg reaches a goal: a fast stand-in (the real bridge takes minutes); its record is
            # only an unreplayed theorem the builder never gets to cite
            return real(Integer(0), Integer(0), **kw)
        return real(lhs, rhs, **kw)

    def dorfman(*a, **kw):
        return _error(Integer(1), Integer(1), "Dorfman")

    monkeypatch.setattr(TW, "_kernel_prove", kernel)
    monkeypatch.setattr(DM, "prove_dorfman_jacobi_form", dorfman)
    args, reg = nambu_args
    r = prove_nambu_double_jacobi_via_twist(*args, registry=reg)
    assert r.status == "ERROR" and not r.closed
    assert "Dorfman" in r.reason and INJECTED in r.reason
    assert INJECTED in r.summary()
    assert len(calls) == 1  # the bridge leg ran; the citing proof after the failed leg did not


def test_an_error_in_the_top_slot_dorfman_leg_stays_an_error(monkeypatch):
    import jacopy.packages.drinfeld.double as DM
    from jacopy.packages.drinfeld.examples import prove_top_slot_jacobi
    from jacopy.packages.poisson import nambu_structure

    def dorfman(*a, **kw):
        return _error(Integer(1), Integer(1), "Dorfman")

    monkeypatch.setattr(DM, "prove_dorfman_jacobi_form", dorfman)
    p = 2
    reg = j.PropertyRegistry()
    U, V, W = j.vector_fields("U V W")
    a, b, c = j.forms("α β γ", degree=p)
    A, B, C = j.forms("A B C", degree=2 * p + 1)
    slots = j.vector_fields(" ".join(f"Y{i}" for i in range(2 * p + 1)))
    r, _ = prove_top_slot_jacobi(nambu_structure("Π", p=p), U, a, A, V, b, B, W, c, C, slots, registry=reg)
    assert r.status == "ERROR" and not r.closed
    assert "Dorfman" in r.reason and INJECTED in r.reason and "KeyError" in r.reason
    assert INJECTED in r.summary()


def test_the_builders_error_carries_the_legs_exception():
    from jacopy.proof.legs import leg_failed

    reg = j.PropertyRegistry()
    f, h = j.functions("f h", registry=reg)
    goal = Goal(f, h)
    sub = _error(f, h, "bridge")
    r = leg_failed(goal, "bridge", sub)
    assert r.status == "ERROR" and r.goal == goal
    assert r.error is not None and r.error == sub.error and r.error.type_name == "KeyError"
    assert INJECTED in r.error.message
    assert "error: KeyError" in r.summary()
    # every other failed leg carries no exception (unchanged)
    residual = j.prove(f, h, registry=reg)
    assert residual.status == "RESIDUAL" and leg_failed(goal, "bridge", residual).error is None


def test_a_builder_whose_leg_raised_names_the_exception_in_its_error(nambu_args, monkeypatch):
    import jacopy.packages.drinfeld.twist as TW
    from jacopy.packages.drinfeld import prove_nambu_double_jacobi_via_twist

    monkeypatch.setattr(TW, "_kernel_prove", lambda lhs, rhs, **kw: _error(lhs, rhs, "bridge"))
    args, reg = nambu_args
    r = prove_nambu_double_jacobi_via_twist(*args, registry=reg)
    assert r.status == "ERROR" and r.error is not None and r.error.type_name == "KeyError", (r.status, r.error)
