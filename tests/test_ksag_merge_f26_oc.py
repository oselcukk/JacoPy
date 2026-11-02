"""K-SAG Faz 2.6 merge of lanes O (the order judgment) and C (the caller subclass trust boundary): the lines
the two lanes left to each other, each with its regression test and a wrong-fix control.

* a. an open goal names each conflicting order declaration for what it is: an even-degree value declared
  ``AntiCommuting`` is no "function (Graded(0))".
"""

from __future__ import annotations

import pytest

from jacopy.central.objects import forms, functions
from jacopy.core.expr import Product
from jacopy.core.properties import AntiCommuting, NonCommuting
from jacopy.core.registry import PropertyRegistry
from jacopy.proof.result import prove


# --------------------------------------------------------------------- #
# a. the conflicting declarations an open goal names                    #
# --------------------------------------------------------------------- #


def _conflicts():
    reg = PropertyRegistry()
    f2, h1, g = functions("f2 h1 g", registry=reg)
    reg.declare(f2, NonCommuting())
    reg.declare(h1, AntiCommuting())
    w1, w2 = forms("w1 w2", degree=2)
    for s in (w1, w2):
        reg.declare(s, AntiCommuting())
    return reg, f2, h1, g, w1, w2


@pytest.mark.parametrize("method", ("expand", "search"))
def test_a_an_open_goal_names_what_conflicts(method):
    reg, f2, h1, g, w1, w2 = _conflicts()
    even = prove(Product(w1, w2), Product(w2, w1), registry=reg, method=method)
    assert even.status == "RESIDUAL"
    assert "w1 (a value of even degree also declared AntiCommuting)" in even.reason, even.reason
    assert "function" not in even.reason.split("conflicting declarations:")[1], even.reason
    nc = prove(Product(f2, g), Product(g, f2), registry=reg, method=method)
    assert nc.status == "RESIDUAL" and "f2 (a function (Graded(0)) also declared NonCommuting)" in nc.reason
    ac = prove(Product(h1, g), Product(g, h1), registry=reg, method=method)
    assert ac.status == "RESIDUAL" and "h1 (a function (Graded(0)) also declared AntiCommuting)" in ac.reason
    # the twin: undeclared factors close, nothing is named
    plain = prove(Product(g, g), Product(g, g), registry=reg, method=method)
    assert plain.status == "CLOSED"


def test_a_wrong_fix_the_report_of_conflicting_functions_only_is_seen(monkeypatch):
    import jacopy.central.calculus.scalars as S

    real = S.order_conflicts
    reg, f2, h1, g, w1, w2 = _conflicts()
    monkeypatch.setattr(S, "order_conflicts", lambda expr, registry: tuple(
        (n, why) for n, why in real(expr, registry) if "function" in why))
    even = prove(Product(w1, w2), Product(w2, w1), registry=reg)
    assert even.status == "RESIDUAL" and "w1 (" not in (even.reason or "")
