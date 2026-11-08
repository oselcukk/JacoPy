"""A generic probe's NAME is nobody else's (K-SAG F25-4, merge of lanes O and P4).

A function probe is generic only when the one exact declaration involving its
name is its own VISIBLE ``Graded(0)`` (a function and nothing else). Any other
declaration that mentions the name makes it non-generic: another property on
the probe, visible or hidden (``axioms()``, strict mode), or a declaration on
another expression holding the name (``f·h``). A section probe carries no
declaration at all. The ownership question is lane O's
``PropertyRegistry.claimed_names``; it is read-only.
"""
from __future__ import annotations

import pytest

from jacopy.central.objects import Bundle, functions
from jacopy.core.expr import Product, Symbol
from jacopy.core.properties import Closed, Graded, NonCommuting, Scalar
from jacopy.core.registry import PropertyRegistry
from jacopy.proof.kernel.extensionality import function_probe_conditions, section_probe_conditions


def _fresh(reg):
    (g,) = functions("g", registry=reg)
    return g


def test_a_probe_built_by_functions_is_generic():
    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    g = _fresh(reg)
    assert function_probe_conditions(f, avoid=(g,), registry=reg) == ()


def test_a_hidden_noncommuting_probe_is_not_generic():
    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    g = _fresh(reg)
    reg.declare(f, NonCommuting())
    with reg.axioms([Graded]):
        assert function_probe_conditions(f, avoid=(g,), registry=reg) != ()
    # visible, it is refused by the visible reading as before
    assert function_probe_conditions(f, avoid=(g,), registry=reg) != ()


@pytest.mark.parametrize("hidden", [Scalar(), NonCommuting()], ids=["Scalar", "NonCommuting"])
def test_a_hidden_declaration_on_the_probe_is_named(hidden):
    reg = PropertyRegistry()
    f, g = Symbol("f"), _fresh(reg)
    reg.declare(f, Graded(0))
    reg.declare(f, hidden)
    with reg.axioms([Graded]):
        reasons = function_probe_conditions(f, avoid=(g,), registry=reg)
    assert reasons and any("'f'" in r for r in reasons), reasons


def test_a_declaration_on_another_expression_holding_the_name_makes_it_non_generic():
    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    g = _fresh(reg)
    h = Symbol("h")
    # any declaration claims the name (Graded(1) on f·h, of no degree read from its type, is refused since
    # K-SAG lane E E-FIX-3)
    reg.declare(Product(f, h), Closed())
    reasons = function_probe_conditions(f, avoid=(g,), registry=reg)
    assert any("involving the name 'f'" in r for r in reasons), reasons
    # the twin: a declaration on an expression WITHOUT the name leaves it generic
    reg2 = PropertyRegistry()
    (f2,) = functions("f", registry=reg2)
    reg2.declare(Product(Symbol("k"), h), Closed())
    assert function_probe_conditions(f2, avoid=(_fresh(reg2),), registry=reg2) == ()


def test_a_hidden_own_graded_zero_does_not_excuse_the_name():
    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    g = _fresh(reg)
    with reg.axioms([Scalar]):
        assert function_probe_conditions(f, avoid=(g,), registry=reg) != ()


def test_a_section_probe_whose_name_is_claimed_is_not_generic():
    from jacopy.central.algebroid import algebroid

    BE = Bundle("E")
    E = algebroid("E", BE)
    reg = PropertyRegistry()
    w, v = E.sections("w v")
    assert section_probe_conditions(w, bundle=BE, avoid=(v,), registry=reg) == ()
    reg.declare(Product(Symbol("h"), w), Closed())  # any declaration (E-FIX-3: was Graded(1))
    reasons = section_probe_conditions(w, bundle=BE, avoid=(v,), registry=reg)
    assert any("involving the name 'w'" in r for r in reasons), reasons


def test_claimed_names_besides_leaves_out_only_that_declaration():
    reg = PropertyRegistry()
    f = Symbol("f")
    reg.declare(f, Graded(0))
    assert "f" in reg.claimed_names()
    assert "f" not in reg.claimed_names(besides=(f, Graded(0)))
    reg.declare(f, NonCommuting())
    assert "f" in reg.claimed_names(besides=(f, Graded(0)))
    v0 = reg.version
    reg.claimed_names(besides=(f, Graded(0)))
    assert reg.version == v0  # read-only
