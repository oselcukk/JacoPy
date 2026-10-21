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
