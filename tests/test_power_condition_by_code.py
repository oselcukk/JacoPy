"""The kernel reads a recorded power condition by its structural code, never
by its text (K-SAG F26 name dependence, item 3).

``power_domain`` records the condition of ``f^(−1/2)`` as ``f > 0: …``. The
kernel's check of a recorded condition (``refuted_record``) chose what the
condition is about by the text's prefix, the exponent's first: a function
named ``-1/2`` made ``-1/2 > 0: …`` read as a condition on the exponent
``-1/2``, which the kernel refutes — ``CLOSED`` became ``INVALID`` for the
name alone. The condition now carries its code and the role of its operand
(base or exponent) as structural fields, through the record and its replay.
"""

from __future__ import annotations

import pickle
import warnings

import pytest

import jacopy
from jacopy import functions, prove
from jacopy.central.tangent import tangent_engine
from jacopy.core.expr import Integer, Power, Rational, Sum, Neg
from jacopy.proof.kernel.power_domain import Condition, refuted_record

NAMES = ("f", "-1/2", "1/2", "0", "-1", "2")


def _prove(lhs, rhs, reg, root):
    eng = None if root == "default" else tangent_engine(registry=reg)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return prove(lhs, rhs, engine=eng, registry=reg)


@pytest.mark.parametrize("root", ["default", "tangent"])
@pytest.mark.parametrize("exponent", [Rational(-1, 2), Rational(1, 2), Integer(-1)])
def test_verdict_does_not_depend_on_the_function_name(root, exponent):
    verdicts = {}
    for name in NAMES:
        reg = jacopy.PropertyRegistry()
        f, = functions(name, registry=reg)
        p = Power(f, exponent)
        r1 = _prove(p, p, reg, root)
        r2 = _prove(Sum(p, Neg(p)), Integer(0), reg, root)
        verdicts[name] = (r1.status, r2.status, len(r1.requires), len(r2.requires))
    assert len(set(verdicts.values())) == 1, verdicts
    assert verdicts["f"][0] == "CLOSED"


def test_a_refuted_condition_stays_invalid():
    """A record THE library refutes is still refuted: ``0`` declared as the base
    of an inverse square root, ``(1 − 1 − 1)^(1/2)``."""
    reg = jacopy.PropertyRegistry()
    f, = functions("f", registry=reg)
    p = Power(Sum(f, Neg(f)), Rational(-1, 2))
    assert _prove(p, p, reg, "default").status in ("INVALID", "RESIDUAL")
    q = Power(Sum(Integer(1), Neg(Integer(2))), Rational(1, 2))
    assert _prove(q, q, reg, "default").status == "INVALID"


def test_refuted_record_reads_the_code_not_the_text():
    reg = jacopy.PropertyRegistry()
    g, = functions("-1/2", registry=reg)
    p = Power(g, Rational(-1, 2))
    base_positive = Condition("-1/2 > 0: (-1/2)^(-1/2) is defined only then", code="positive", operand="base")
    assert refuted_record(p, base_positive, reg) is None
    # the same text with the exponent's role and code: the exponent −1/2 is no positive number
    exp_positive = Condition("-1/2 > 0: …", code="power_of_zero", operand="exponent")
    assert refuted_record(p, exp_positive, reg) is not None
    # a zero base refutes a base condition whatever the text
    z = Power(Sum(g, Neg(g)), Rational(-1, 2))
    assert refuted_record(z, Condition("anything", code="nonzero", operand="base"), reg) is not None


def test_condition_survives_pickling():
    c = Condition("f > 0: f^(-1/2) is defined only then", code="positive", operand="base")
    back = pickle.loads(pickle.dumps(c))
    assert back == c and type(back) is Condition
    assert (back.code, back.operand) == ("positive", "base")
