"""A plain exact number is a goal side (K-SAG F26 core round, finding mk-40).

``prove(f - f, 0)`` raised ``TypeError: Goal sides must be Exprs`` (a documented pitfall): the Python ``0`` had to
be written ``jacopy.Zero``.

* An ``int`` (``0``, ``1``, ``-3``) or a ``fractions.Fraction`` side is read as the library's number (``Integer``,
  ``Rational``) on ``Goal`` and on ``prove``: the verdict is the one the library's number gets.
* A ``bool`` (no number here), a ``float`` (not exact) and a ``str`` are refused with a ``TypeError`` that says
  what to write instead.
"""

from __future__ import annotations

from fractions import Fraction

import pytest

import jacopy as j
from jacopy.core.expr import Integer, Rational
from jacopy.proof.result import Goal


@pytest.fixture()
def setting():
    reg = j.PropertyRegistry()
    f, h = j.functions("f h", registry=reg)
    return reg, f, h


@pytest.mark.parametrize("py, lib", [(0, Integer(0)), (1, Integer(1)), (-3, Integer(-3)),
                                     (Fraction(1, 2), Rational(1, 2)), (Fraction(4, 2), Integer(2))])
def test_an_exact_number_is_the_librarys_number(setting, py, lib):
    _, f, _ = setting
    g = Goal(f, py)
    assert g.rhs == lib and type(g.rhs) is type(lib)
    assert Goal(py, f).lhs == lib


def test_prove_with_a_plain_zero_and_one(setting):
    reg, f, h = setting
    assert j.prove(j.Sum(f, j.Neg(f)), 0, registry=reg).status == "CLOSED"
    assert j.prove(j.Sum(f, j.Neg(f)), 0, registry=reg).status == j.prove(j.Sum(f, j.Neg(f)), j.Zero,
                                                                          registry=reg).status
    assert j.prove(0, j.Sum(f, j.Neg(f)), registry=reg).status == "CLOSED"
    assert j.prove(j.Sum(j.One, j.Zero), 1, registry=reg).status == "CLOSED"
    assert j.prove(f, 0, registry=reg).status == "RESIDUAL"  # a false goal stays open
    assert j.prove(j.One, 0, registry=reg).status != "CLOSED"
    r = j.prove(j.Sum(f, j.Neg(f)), Fraction(0, 5), registry=reg)
    assert r.status == "CLOSED"


@pytest.mark.parametrize("bad, word", [(True, "bool"), (False, "bool"), (0.0, "float"), (1.5, "float"),
                                       ("0", "str")])
def test_bool_float_and_str_are_refused(setting, bad, word):
    reg, f, _ = setting
    with pytest.raises(TypeError, match=f"Goal sides must be Exprs.*{word}"):
        j.prove(f, bad, registry=reg)
    with pytest.raises(TypeError, match=word):
        Goal(bad, f)
