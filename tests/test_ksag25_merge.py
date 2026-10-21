"""K-SAG phase 2.5 merge (lanes Y, K, U): the intersections of the lanes.

* M-1 — THE typing (lane Y, ``kind_of``) reads an algebroid node's bundle
  from its identity (lane K, ``section_bundle``): one source for the
  section typing of ``[u, v]_E``, ``g_E``, ``L_E``, ``g♯``, ``ρ``, ``J``.
  A bare-name node keeps the operand-only typing (decision D4).

Each test carries a wrong-fix check: with the identity reading removed the
wrong case is typed again.
"""

from __future__ import annotations

import pytest

from jacopy.central.algebroid import algebroid
from jacopy.central.algebroid import context as ctx
from jacopy.central.objects import Bundle
from jacopy.central.objects.kind import kind_of
from jacopy.core.registry import PropertyRegistry


@pytest.fixture
def reg():
    return PropertyRegistry()


def _two():
    E = algebroid("E", Bundle("E"), declare=("metric",))
    F = algebroid("F", Bundle("F"))
    u, u2 = E.sections("u u2")
    v, w = F.sections("v w")
    return E, F, (u, u2), (v, w)


def test_m1_a_node_of_E_on_sections_of_F_is_a_type_error(reg):
    E, _, _, (v, w) = _two()
    for node in (E.bracket(v, w), E.metric(v, w), E.anchor(v)):
        assert kind_of(node, reg).kind == "mismatch", node


def test_m1_a_node_of_E_on_its_own_sections_is_a_section_of_E(reg):
    E, _, (u, u2), _ = _two()
    k = kind_of(E.bracket(u, u2), reg)
    assert k.kind == "vector" and k.bundle == Bundle("E")
    assert kind_of(E.metric(u, u2), reg).kind == "function"
    assert kind_of(E.anchor(u), reg).kind == "vector"


def test_m1_a_bare_name_node_is_typed_from_its_operands(reg):
    _, _, _, (v, w) = _two()
    k = kind_of(ctx.AlgebroidBracket("E", v, w), reg)
    assert k.kind == "vector" and k.bundle == Bundle("F")  # no identity: not judged on E (D4)


def test_m1_wrong_fix_without_the_identity_reading(reg, monkeypatch):
    import jacopy.central.objects.kind as kind

    monkeypatch.setattr(kind, "_node_section_bundle", lambda node, registry=None: None)
    E, _, _, (v, w) = _two()
    assert kind_of(E.bracket(v, w), reg).kind == "vector"
