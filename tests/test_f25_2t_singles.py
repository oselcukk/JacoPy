"""Phase 2.5 round 2, lane T item 7: single rule faults found by the F25G gates.

* T2b M-2 / K3 S-3: on an independent base algebroid A, Def 9.1 law (1) reads
  ``ℒ^Z_V(f z) = f ℒ^Z_V z + ρ_A(V)(f) z`` — the rule wrote ``V(f)`` (a section
  acting on a function, ill-typed);
* T2b M-1: χ's declared isotropy holds on the Z-values the engine produces
  (``ℒ^Z_V y``, ``d ι_V y``): those values are typed as Z-sections;
* T2b K-1: (9.14) fires only when the outer ℒ^R, the inner ι and the bracket
  share one base;
* K1 K-1: the courant identity (i) never pulls a numeral 0 out of its slot
  (THE pull-out: a zero stays in the slot).
"""

import pytest

from jacopy.algebra.derivation import Act
from jacopy.central.algebroid import algebroid, algebroid_engine
from jacopy.central.objects import functions, vector_fields
from jacopy.core.expr import Integer, Product, Sum
from jacopy.core.registry import PropertyRegistry
from jacopy.proof.result import prove


def _quintet_on_a():
    import jacopy.packages.generalized.bourbaki_precalculus as P

    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    A = algebroid("A", declare=("antisymmetric",))
    (sa,) = A.sections("sa")
    B = P.BourbakiPreCalculus()
    (z,) = B.z_sections("z")
    eng = P.bourbaki_engine(reg, bracket=A.bracket, base_engine=algebroid_engine(A, registry=reg))
    return reg, f, A, sa, z, eng, P


def test_law_1_on_an_independent_base_reads_the_anchor():
    reg, f, A, sa, z, eng, P = _quintet_on_a()
    lhs = P.BLieZ(sa, Product(f, z), base=A)
    right = Sum(Product(f, P.BLieZ(sa, z, base=A)), Product(Act(A.anchor(sa), f), z))
    wrong = Sum(Product(f, P.BLieZ(sa, z, base=A)), Product(Act(sa, f), z))
    assert prove(lhs, right, engine=eng, registry=reg).status == "CLOSED"
    assert prove(lhs, wrong, engine=eng, registry=reg).status != "CLOSED"


def test_law_1_on_tm_is_unchanged():
    import jacopy.packages.generalized.bourbaki_precalculus as P

    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    (V,) = vector_fields("V")
    (z,) = P.BourbakiPreCalculus().z_sections("z")
    eng = P.bourbaki_engine(reg)
    lhs = P.BLieZ(V, Product(f, z))
    assert prove(lhs, Sum(Product(f, P.BLieZ(V, z)), Product(Act(V, f), z)), engine=eng, registry=reg).status == "CLOSED"


def test_axiom_914_needs_one_base():
    import jacopy.packages.generalized.bourbaki_precalculus as P

    reg, f, A, sa, z, eng, _ = _quintet_on_a()
    (X,) = vector_fields("X")
    rule = P.Axiom914Declaration(A.bracket)
    mixed = P.BLieR(X, P.BIota(sa, z, base=A))  # outer TM, inner A
    assert not rule.matches(mixed)
    (sb,) = A.sections("sb")
    assert rule.matches(P.BLieR(sb, P.BIota(sa, z, base=A), base=A))
    assert not P.Axiom914Declaration().matches(P.BLieR(sb, P.BIota(sa, z, base=A), base=A))  # Lie bracket: TM


def test_isotropy_holds_on_engine_produced_z_values():
    import jacopy.packages.generalized.bourbaki_exact as Xe
    import jacopy.packages.generalized.bourbaki_precalculus as P
    import jacopy.packages.generalized.bourbaki_structure as S

    reg = PropertyRegistry()
    functions("f", registry=reg)
    U, V = vector_fields("U V")
    B = P.BourbakiPreCalculus()
    z, y = B.z_sections("z y")
    E = Xe.exact_bourbaki_context("E")
    eng = Xe.exact_bourbaki_engine(E, reg, isotropic=True)
    for other in (y, P.BLieZ(V, y), P.BD(P.BIota(V, y))):
        assert prove(S.BMetric(E, Xe.ChiSec(E, z), Xe.ChiSec(E, other)), Integer(0), engine=eng, registry=reg).status == "CLOSED", other


def test_courant_identity_i_keeps_a_zero_in_its_slot():
    from jacopy.packages.generalized.courant_axioms import C3IdentityDeclaration, courant_context

    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    E = courant_context("E")
    x, R = E.sections("x R")
    rule = C3IdentityDeclaration(E, reg)
    assert not rule.matches(E.bracket(x, Product(Integer(0), R)))
    assert rule.matches(E.bracket(x, Product(f, R)))


def test_a_function_coefficient_commutes_past_a_section_value():
    # F25G T2a M-1: Γ(E) is a C∞(M)-module — [b,a]·f = f·[b,a]; an odd-graded coefficient does not commute
    from jacopy.core.properties import Graded

    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    M = algebroid("E", declare=("metric", "symmetric-part"))
    a, b = M.sections("a b")
    eng = algebroid_engine(M, registry=reg)
    B = M.bracket
    assert prove(Product(B(b, a), f), Product(f, B(b, a)), engine=eng, registry=reg).status == "CLOSED"
    assert prove(Sum(Product(f, B(a, b)), Product(B(b, a), f)), Product(f, Sum(B(a, b), B(b, a))), engine=eng,
                 registry=reg).status == "CLOSED"
    from jacopy.core.expr import Symbol

    h = Symbol("h")
    reg.declare(h, Graded(1))
    assert prove(Product(B(b, a), h), Product(h, B(b, a)), engine=eng, registry=reg).status != "CLOSED"
