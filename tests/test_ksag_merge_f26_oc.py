"""K-SAG Faz 2.6 merge of lanes O (the order judgment) and C (the caller subclass trust boundary): the lines
the two lanes left to each other, each with its regression test and a wrong-fix control.

* a. an open goal names each conflicting order declaration for what it is: an even-degree value declared
  ``AntiCommuting`` is no "function (Graded(0))".
* b. where the lanes met, one verdict: an application of a NonCommuting function and a NonCommuting caller
  compound never move (every path), their undeclared twins do.
"""

from __future__ import annotations

import pytest

from jacopy.central.objects import forms, functions, vector_fields
from jacopy.core.expr import Product, Sum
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


# --------------------------------------------------------------------- #
# b. one verdict where the two lanes met: the sort, the gate, the judge  #
# --------------------------------------------------------------------- #


class MySum(Sum):
    pass


PATHS = ("expand", "search")


def _prove(lhs, rhs, reg, method):
    from jacopy.central.tangent.tangent_expansion import tangent_engine

    return prove(lhs, rhs, engine=tangent_engine(registry=reg), registry=reg, method=method)


@pytest.mark.parametrize("method", PATHS)
def test_b_an_application_of_a_noncommuting_function_never_moves(method):
    """``X(f2)·h2 = h2·X(f2)`` (f2 NonCommuting): THE order judgment reads the application's argument (lane O,
    R1-S2); lane C's tree closed it on expand (its sort read no subtree). One verdict after the merge."""
    reg = PropertyRegistry()
    f, h, f2, h2 = functions("f h f2 h2", registry=reg)
    reg.declare(f2, NonCommuting())
    (X,) = vector_fields("X")
    assert _prove(Product(X(f2), h2), Product(h2, X(f2)), reg, method).status == "RESIDUAL"
    assert _prove(Product(X(f), h), Product(h, X(f)), reg, method).status == "CLOSED"  # the twin


def test_b_wrong_fix_an_order_reading_of_the_root_only_is_seen(monkeypatch):
    import jacopy.central.calculus.scalars as S
    import jacopy.core.fields as F

    reg = PropertyRegistry()
    f2, h2 = functions("f2 h2", registry=reg)
    reg.declare(f2, NonCommuting())
    (X,) = vector_fields("X")
    monkeypatch.setattr(F, "iter_identity_nodes", lambda c: iter((c,)))
    monkeypatch.setattr(S, "_PROFILE_CACHE", {})
    assert _prove(Product(X(f2), h2), Product(h2, X(f2)), reg, "expand").status == "CLOSED"


@pytest.mark.parametrize("method", PATHS)
def test_b_a_noncommuting_caller_compound_never_moves(method):
    """KC r4 O4: ``c·v = v·c`` with ``c = MySum(v, v)`` declared NonCommuting was CLOSED on lane O's tree (its
    bare canonical form read the caller's sum as a library sum) and RESIDUAL on lane C's; the twins close."""
    reg = PropertyRegistry()
    u, v = functions("u v", registry=reg)
    reg.declare(u, NonCommuting())
    c = MySum(v, v)
    reg.declare(c, NonCommuting())
    assert _prove(Product(c, v), Product(v, c), reg, method).status == "RESIDUAL"
    assert _prove(Product(c, u), Product(u, c), reg, method).status == "RESIDUAL"
    assert _prove(Product(Sum(v, v), v), Product(v, Sum(v, v)), reg, method).status == "CLOSED"
    assert _prove(Product(Sum(u, v), u), Product(u, Sum(u, v)), reg, method).status == "RESIDUAL"
