"""K-SAG F25-5 lane D: completeness of the central calculus (tangent engine,
calculus rules), each identity with a false twin that stays open.

* MERGE-F25-5 item 3: ``[0, Y]_VF = 0`` is a rule of the tangent engine
  (``LieBracketZeroDefinition``), not only a ``prove`` closure.
"""
from __future__ import annotations

import pytest

from jacopy import prove
from jacopy.algebra.lie_bracket_vf import LieBracketVF
from jacopy.central.objects import Bundle, forms, functions, vector_fields
from jacopy.central.objects.vector_field import VectorField
from jacopy.central.tangent.lie_bracket import LieBracketZeroDefinition
from jacopy.central.tangent.tangent_expansion import tangent_engine
from jacopy.core.expr import Integer, Neg, Power, Product, Sum
from jacopy.core.registry import PropertyRegistry

X, Y = vector_fields("X Y")
(a,) = forms("a", degree=1)


def _env():
    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    return reg, f, tangent_engine(registry=reg)


# ===================================================================== #
# [0, Y]_VF                                                              #
# ===================================================================== #


@pytest.mark.parametrize("br", [LieBracketVF(Integer(0), Y), LieBracketVF(X, Integer(0))], ids=["[0,Y]", "[X,0]"])
def test_the_bracket_with_the_zero_vector_field_expands_to_zero(br):
    reg, f, eng = _env()
    out, steps = eng.expand(Sum(br, X))
    assert any(s.rule == LieBracketZeroDefinition.name for s in steps)
    assert prove(Sum(br, X), X, engine=eng, registry=reg).status == "CLOSED"
    assert prove(Sum(br, X), Sum(X, Y), engine=eng, registry=reg).status != "CLOSED"  # the false twin


def test_the_zero_bracket_rule_derives_from_the_commutator_definition():
    reg, f, _ = _env()
    eng = tangent_engine(registry=reg, mode="foundational")
    res = prove(Sum(LieBracketVF(Integer(0), Y), X), X, engine=eng, registry=reg)
    assert res.status == "CLOSED" and not res.requires
    text = str(res)
    assert "Lie bracket definition" in text and "AgreementOnGenerators" in text


def test_the_zero_bracket_rule_never_drops_an_ill_typed_operand():
    reg, f, eng = _env()
    u = VectorField("u", bundle=Bundle("E"))
    bad = [LieBracketVF(Integer(0), a), LieBracketVF(Integer(0), u),
           LieBracketVF(Integer(0), Product(Power(Integer(0), Integer(-1)), Y))]
    for br in bad:
        _, steps = eng.expand(br)
        assert not any(s.rule == LieBracketZeroDefinition.name for s in steps), br
        assert prove(br, Integer(0), engine=eng, registry=reg).status != "CLOSED", br


def test_wrong_fix_without_the_zero_bracket_rule_the_bracket_stays_inert(monkeypatch):
    monkeypatch.setattr(LieBracketZeroDefinition, "matches", lambda self, expr: False)
    reg, f, eng = _env()
    out, steps = eng.expand(LieBracketVF(Integer(0), Y))
    assert out == LieBracketVF(Integer(0), Y) and not steps
