"""K-SAG phase 2.5, lane R: single-rule soundness (root 6) and the merge gaps.

Every reproduction of a false CLOSED is a regression test (RESIDUAL / INVALID /
inert rule) next to a correct twin of the same family that closes, and every fix
has a wrong-fix control: with the fix switched off (monkeypatched back to the old
behaviour) the reproduction closes again.
"""

from __future__ import annotations

import pytest

from jacopy.algebra.derivation import Act
from jacopy.core.expr import FactorContext, Integer, Neg, Product, Sum
from jacopy.core.registry import PropertyRegistry
from jacopy.central.objects import forms, functions, vector_fields
from jacopy.proof.result import prove


# --------------------------------------------------------------------- #
# T2a S3: collection rules compare the ORDERED cofactor context         #
# --------------------------------------------------------------------- #


def _sym_part_setup():
    from jacopy.central.algebroid import algebroid, algebroid_engine

    reg = PropertyRegistry()
    f, g = functions("f g", registry=reg)
    h, k = functions("h k", registry=reg, degree=1)  # odd: k·h = −h·k
    al, be = forms("alpha beta", degree=1)
    M = algebroid("E", declare=("metric",))
    a, b = M.sections("a b")
    return reg, f, g, h, k, al, be, M, a, b, algebroid_engine(M, registry=reg)


def _odd_pair(M, a, b, h, k):
    return Sum(Product(h, k, M.bracket(a, b)), Product(k, h, M.bracket(b, a)))


def test_symmetric_part_does_not_collect_reordered_odd_cofactors():
    reg, f, g, h, k, al, be, M, a, b, eng = _sym_part_setup()
    gi = M.sharp(M.D(M.metric(a, b)))
    # h·k·[a,b] + k·h·[b,a] = h·k·([a,b] − [b,a]) for odd h, k: NOT h·k·g⁻¹Dg(a,b)
    assert prove(eng, _odd_pair(M, a, b, h, k), Product(h, k, gi), registry=reg).status == "RESIDUAL"
    lhs = Sum(Product(al, be, M.bracket(a, b)), Product(be, al, M.bracket(b, a)))
    assert prove(eng, lhs, Product(al, be, gi), registry=reg).status == "RESIDUAL"
    # the correct twins close
    twin = Product(h, k, Sum(M.bracket(a, b), Neg(M.bracket(b, a))))
    assert prove(eng, _odd_pair(M, a, b, h, k), twin, registry=reg).status == "CLOSED"
    even = Sum(Product(f, g, M.bracket(a, b)), Product(g, f, M.bracket(b, a)))
    assert prove(eng, even, Product(f, g, gi), registry=reg).status == "CLOSED"
    same = Sum(Product(h, k, M.bracket(a, b)), Product(h, k, M.bracket(b, a)))
    assert prove(eng, same, Product(h, k, gi), registry=reg).status == "CLOSED"


def test_factor_context_is_ordered_and_positional():
    from jacopy.core.expr import Symbol

    p, q, x = Symbol("p"), Symbol("q"), Symbol("x")
    assert FactorContext.around((p, x, q), 1) == FactorContext((p,), (q,))
    assert FactorContext.around((p, q, x), 2) != FactorContext.around((q, p, x), 2)
    assert FactorContext.around((p, x, q), 1) != FactorContext.around((p, q, x), 2)
    assert FactorContext((p,), (q,)).fill(Product(x, x)) == Product(p, x, x, q)
    assert FactorContext().fill(x) is x


def _metric_affine_setup():
    from jacopy.central.algebroid import algebroid
    from jacopy.central.objects import Bundle
    from jacopy.central.objects.frame import Frame
    from jacopy.packages.metric_affine.e_connection import e_connection

    reg = PropertyRegistry()
    h, k = functions("h k", registry=reg, degree=1)
    E = algebroid("E", Bundle("E"), declare=("local", "regular", "metric"))
    u, v, w = E.sections("u v w")
    return reg, h, k, E, u, v, w, e_connection(E), Frame("e", bundle=E.bundle)


def test_metric_affine_collections_compare_the_ordered_context():
    from jacopy.packages.metric_affine.admissible import AdmissibilityDeclaration, MetricCompatibilityCollection
    from jacopy.packages.metric_affine.e_koszul import AdmissibilityMetricPairCollection

    reg, h, k, E, u, v, w, nab, fr = _metric_affine_setup()
    g = E.metric
    pair = AdmissibilityMetricPairCollection(E, nab, fr)
    swapped = Sum(Product(h, k, g(E.bracket(u, v), w)), Product(k, h, g(E.bracket(v, u), w)))
    same = Sum(Product(h, k, g(E.bracket(u, v), w)), Product(h, k, g(E.bracket(v, u), w)))
    assert not pair.matches(swapped) and pair.matches(same)
    adm = AdmissibilityDeclaration(E, nab, fr)
    assert not adm.matches(Sum(Product(h, k, E.bracket(u, v)), Product(k, h, E.bracket(v, u))))
    assert adm.matches(Sum(Product(h, k, E.bracket(u, v)), Product(h, k, E.bracket(v, u))))
    comp = MetricCompatibilityCollection(E, nab)
    t1 = g(nab(u, v), w)
    t2 = g(v, nab(u, w))
    assert comp.matches(Sum(Product(h, k, t1), Product(h, k, t2)))
    assert not comp.matches(Sum(Product(h, k, t1), Product(k, h, t2)))
    # the collected term keeps the context's position
    out = pair.rewrite(Sum(Product(h, g(E.bracket(u, v), w), k), Product(h, g(E.bracket(v, u), w), k)))
    assert isinstance(out, Product) and out.children[0] == h and out.children[-1] == k


def test_wrong_fix_a_multiset_context_reopens_the_odd_pair(monkeypatch):
    from jacopy.core.order import structural_key

    def multiset_eq(self, other):
        return sorted(map(structural_key, self.factors)) == sorted(map(structural_key, other.factors))

    monkeypatch.setattr(FactorContext, "__eq__", multiset_eq)
    reg, f, g, h, k, al, be, M, a, b, eng = _sym_part_setup()
    gi = M.sharp(M.D(M.metric(a, b)))
    assert prove(eng, _odd_pair(M, a, b, h, k), Product(h, k, gi), registry=reg).status == "CLOSED"


# --------------------------------------------------------------------- #
# T2a M1: the Cartan magic formula is a statement about FORMS           #
# --------------------------------------------------------------------- #


def _magic_setup():
    from jacopy.central.tangent.cartan_rules import MagicFormulaDefinition
    from jacopy.central.tangent.tangent_expansion import tangent_engine

    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    X, Y, Z = vector_fields("X Y Z")
    eng = tangent_engine(registry=reg)
    eng.register(MagicFormulaDefinition(reg))
    return reg, f, X, Y, Z, eng, MagicFormulaDefinition(reg)


def _lie_of_bivector_goal(f, X, Y, Z):
    from jacopy.algebra.lie_bracket_vf import LieBracketVF as LB
    from jacopy.central.tangent.exterior import CARTAN_TM
    from jacopy.core.wedge import Wedge

    lhs = Act(CARTAN_TM.lie(X), Product(f, Wedge(Y, Z)))
    rhs = Sum(Product(Act(X, f), Wedge(Y, Z)), Product(f, Wedge(LB(X, Y), Z)), Product(f, Wedge(Y, LB(X, Z))))
    return lhs, rhs


def test_magic_formula_fires_on_forms_only():
    from jacopy.central.algebroid import algebroid
    from jacopy.central.objects import p_vectors
    from jacopy.central.objects.interior import Interior
    from jacopy.central.tangent.exterior import CARTAN_TM, d
    from jacopy.core.wedge import Wedge

    reg, f, X, Y, Z, eng, magic = _magic_setup()
    L = lambda V, x: Act(CARTAN_TM.lie(V), x)  # noqa: E731
    (P,) = p_vectors("P", degree=2)
    (al,) = forms("alpha", degree=1)
    (w,) = forms("w", degree=2)
    (u,) = algebroid("E").sections("u")
    assert not magic.matches(L(X, Wedge(Y, Z))) and not magic.matches(L(X, P))
    assert not magic.matches(L(u, al))  # an E-section is no direction of the TM Cartan calculus
    assert magic.matches(L(X, al))
    # the Lie derivative of a bivector is a Schouten bracket: it closes (it raised before)
    assert prove(eng, *_lie_of_bivector_goal(f, X, Y, Z), registry=reg).status == "CLOSED"
    twin = Sum(Act(Interior(X), d(w)), d(Act(Interior(X), w)))
    assert prove(eng, L(X, w), twin, registry=reg).status == "CLOSED"


def _magic_on_a_bivector():
    from jacopy.central.objects.interior import Interior
    from jacopy.central.tangent.cartan_rules import MagicFormulaDefinition
    from jacopy.central.tangent.exterior import CARTAN_TM, d
    from jacopy.core.wedge import Wedge
    from jacopy.proof.expansion import ExpansionEngine

    reg = PropertyRegistry()
    X, Y, Z = vector_fields("X Y Z")
    P = Wedge(Y, Z)
    claim = Sum(Act(Interior(X), d(P)), d(Act(Interior(X), P)))  # the magic shape, meaningless on a bivector
    eng = ExpansionEngine([MagicFormulaDefinition(reg)])
    return prove(eng, Act(CARTAN_TM.lie(X), P), claim, registry=reg).status


def test_magic_does_not_rewrite_a_bivector():
    assert _magic_on_a_bivector() != "CLOSED"


def test_wrong_fix_magic_by_positive_degree(monkeypatch):
    from jacopy.algebra.derivation import degree_of
    from jacopy.central.calculus.bracket_calculus import LieDerivative
    from jacopy.central.tangent.cartan_rules import MagicFormulaDefinition

    def old_matches(self, expr):  # the degree test it replaced
        if not (isinstance(expr, Act) and isinstance(expr.op, LieDerivative)):
            return False
        try:
            k = degree_of(expr.arg, self._registry).as_int()
        except ValueError:
            return False
        return k is not None and k >= 1

    monkeypatch.setattr(MagicFormulaDefinition, "matches", old_matches)
    assert _magic_on_a_bivector() == "CLOSED"


# --------------------------------------------------------------------- #
# T2a M2: the Schouten bracket is R-bilinear and C-infinity-Leibniz      #
# --------------------------------------------------------------------- #


def _sn_goals():
    from jacopy.central.tangent.exterior import CARTAN_TM
    from jacopy.central.tangent.schouten import sn_bracket
    from jacopy.core.wedge import Wedge

    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    X, Y, Z = vector_fields("X Y Z")
    YZ = Wedge(Y, Z)
    L = Act(CARTAN_TM.lie(X), Neg(YZ))
    true = [
        (L, Neg(Act(CARTAN_TM.lie(X), YZ))),
        (sn_bracket(X, Neg(YZ)), Neg(sn_bracket(X, YZ))),
        (sn_bracket(Neg(Wedge(X, Y)), Z), Neg(sn_bracket(Wedge(X, Y), Z))),
        (sn_bracket(X, Product(Integer(2), YZ)), Product(Integer(2), sn_bracket(X, YZ))),
        (sn_bracket(X, Product(f, YZ)), Sum(Product(f, sn_bracket(X, YZ)), Product(Act(X, f), YZ))),
    ]
    false = [(sn_bracket(X, Neg(YZ)), sn_bracket(X, YZ))]
    return reg, true, false


def test_schouten_expansion_through_negation_sums_and_coefficients():
    from jacopy.central.tangent.tangent_expansion import tangent_engine

    reg, true, false = _sn_goals()
    for lhs, rhs in true:
        assert prove(tangent_engine(registry=reg), lhs, rhs, registry=reg).status == "CLOSED", lhs
    for lhs, rhs in false:
        assert prove(tangent_engine(registry=reg), lhs, rhs, registry=reg).status == "RESIDUAL", lhs


def test_wrong_fix_an_inert_negated_operand_refuses_the_identity(monkeypatch):
    from jacopy.central.tangent import schouten
    from jacopy.central.tangent.tangent_expansion import tangent_engine

    real = schouten._sn_expand

    def inert(a, b, registry):  # the old shape: no linearity, no coefficient
        if any(isinstance(x, (Neg, Sum, Product)) for x in (a, b)):
            return None
        return real(a, b, registry)

    monkeypatch.setattr(schouten, "_sn_expand", inert)
    reg, true, _ = _sn_goals()
    assert prove(tangent_engine(registry=reg), *true[1], registry=reg).status == "RESIDUAL"
