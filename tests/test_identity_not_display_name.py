"""K-SAG lane A — identity and de-duplication never by display name
(J-512 (f); found by lane B's sweep of repr-based decisions).

Two structurally DIFFERENT terms may print the same (a 1-form and a
2-form both named ``a``; a symbol and a form of one name). Every
decision in lane A's files that compares, de-duplicates, keys a linear
system or picks a fresh name uses the structural identity
(``core.order.structural_key``) or the one fresh-name service
(``core.fresh``), never ``_repr_inner()``.
"""

from __future__ import annotations

from fractions import Fraction

from jacopy.central.objects.form import Form
from jacopy.core.expr import Integer, Neg, Product, Rational, Sum, Symbol
from jacopy.packages.poisson.koszul_jacobi import _gauss_solve, _to_vec


def test_two_terms_with_one_display_name_are_two_unknowns():
    a1, a2 = Form("a", degree=1), Form("a", degree=2)
    assert a1._repr_inner() == a2._repr_inner() and a1 != a2
    vec = _to_vec(Sum(a1, Neg(a2)))
    assert sorted(vec.values()) == [Fraction(-1), Fraction(1)]   # not merged into 0
    # the linear phase must not "prove" a2 = a1
    row = _to_vec(a1)
    target = _to_vec(a2)
    keys = sorted(set(row) | set(target))
    assert _gauss_solve([row], target, keys) is None


def test_numeric_coefficients_are_read_from_the_value():
    s = Symbol("s")
    assert _to_vec(Product(Integer(3), s)) == _to_vec(Sum(s, s, s))
    assert list(_to_vec(Product(Rational(2, 3), s)).values()) == [Fraction(2, 3)]


def test_an_r_flux_closure_is_keyed_by_its_bivector_not_its_name():
    from jacopy.central.objects import Bundle, PVector
    from jacopy.packages.generalized.r_twisted import RFluxClosureDeclaration
    from jacopy.packages.poisson.nambu import NambuPoissonStructure
    from jacopy.core.trust import rule_key

    R = PVector("R", degree=3)
    N1 = NambuPoissonStructure(PVector("θ", degree=2))
    N2 = NambuPoissonStructure(PVector("θ", degree=2, bundle=Bundle("E")))
    assert N1.pi._repr_inner() == N2.pi._repr_inner() and N1.pi != N2.pi
    r1, r2 = RFluxClosureDeclaration(N1, R), RFluxClosureDeclaration(N2, R)
    assert r1.identity != r2.identity
    assert rule_key(r1) != rule_key(r2)


def test_fresh_names_see_every_name_in_the_identity():
    from jacopy.central.algebroid import algebroid
    from jacopy.central.algebroid.theorems import _fresh_section
    from jacopy.central.objects import Bundle, functions
    from jacopy.core.registry import PropertyRegistry
    from jacopy.research.axiom_suite import AxiomSuite

    E = algebroid("E", Bundle("E"))
    w, x = E.sections("w x")
    # a compound argument hides w: its printed form is not "w"
    aux = _fresh_section(E, Sum(w, x))
    assert aux.name not in ("w", "x")
    reg = PropertyRegistry()
    (h,) = functions("ħ", registry=reg)
    assert "ħ" in AxiomSuite._names_in(Sum(Product(h, x), w))

