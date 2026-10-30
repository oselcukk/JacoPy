"""K-SAG Faz 2.5 round 5, lane R: the Bourbaki splitting data and quintet slots.

Three soundness findings of the F25G4 gate round, each with its public-API
regression, a wrong-fix control (the old code path patched back in: the
regression turns red) and a correct twin that still closes:

* G4-4 (T2b S-1, K-N5; KS-4): the splitting rules of an exact structure E were
  scoped by the CARRIER of the bracket / anchor around the φ, χ nodes. Two
  structures on one carrier (another quintet) share that bracket and anchor,
  so E's Lemma 9.1 closed ``[φ_E2 U, χ_E2 z] = χ_E2(ℒ^Z_U z)`` of E2 with E's
  hypotheses. The scope is now the STRUCTURE identity of the φ / χ node.
* G4-17 (K3e S-3; KS-3): a Bourbaki quintet slot took every typed zero
  ("a zero: of every slot"), so ``ι_X(0·a) + r = r`` (a TM 1-form zero in a
  Z slot) closed. A typed zero ``0·x`` now carries the type of ``x``; only the
  untyped numeral ``0`` is the zero of whichever slot it fills.
* G4-18 (K3e L2-5; KS-8, KS-1, KS-4): χ is a datum of an EXACT almost-Bourbaki
  algebroid only (B Definition 8.1) and the right splitting φ exists because the
  exact sequence (8.5) splits (B Section 8, after Definition 8.1, Eq. (8.6)).
  ``ρ(χz) = 0`` closed with no requirement on a structure declaring nothing.
  Now χ / φ of a structure that does not declare ``exact`` are never built
  (MissingDeclarationError), the splitting rules are DeclaredRules of an exact
  structure, and their steps record (8.5) / (8.6).

Also F25G3 T1 K-4: ``value_part`` no longer special-cases the algebroid bracket
(THE typing types it).
"""

import copy
import inspect
import pickle

import pytest

from jacopy.algebra.derivation import Act
from jacopy.central.objects import forms, functions, vector_fields
from jacopy.central.objects.kind import kind_of
from jacopy.core.expr import Integer, Neg, Product, Sum
from jacopy.core.registry import PropertyRegistry
from jacopy.errors import MissingDeclarationError
from jacopy.proof.result import prove
import jacopy.packages.generalized.bourbaki_exact as X
import jacopy.packages.generalized.bourbaki_precalculus as P
import jacopy.packages.generalized.bourbaki_severa as SV
import jacopy.packages.generalized.bourbaki_structure as S


def _reg():
    reg = PropertyRegistry()
    (h,) = functions("h", registry=reg)
    return reg, h


# --------------------------------------------------------------------- #
# G4-4: the splitting rules are scoped by the structure identity         #
# --------------------------------------------------------------------- #


def _two_structures_on_one_carrier():
    E = X.exact_bourbaki_context("XE")  # quintet B
    E2 = X.exact_bourbaki_context("XE", quintet=P.BourbakiPreCalculus("B3"))  # same carrier, another quintet
    return E, E2


def _liez_goal(alg, other):
    (U,) = vector_fields("U")
    (z,) = other.quintet.z_sections("z3")
    lhs = other.bracket(X.PhiSec(other, U), X.ChiSec(other, z))
    rhs = X.ChiSec(other, P.BLieZ(U, z))
    reg, _ = _reg()
    return prove(lhs, rhs, engine=X.exact_bourbaki_engine(alg, reg), registry=reg)


def _anchor_goal(alg, other):
    reg, h = _reg()
    (z,) = other.quintet.z_sections("z3")
    return prove(Act(other.anchor(X.ChiSec(other, z)), h), Integer(0),
                 engine=X.exact_bourbaki_engine(alg, reg), registry=reg)


def test_g4_4_one_structures_lemma_91_never_closes_anothers_nodes():
    E, E2 = _two_structures_on_one_carrier()
    assert E.bracket(Integer(0), Integer(0)) == E2.bracket(Integer(0), Integer(0))  # one carrier: one bracket node
    assert _liez_goal(E, E2).status != "CLOSED"
    assert _anchor_goal(E, E2).status != "CLOSED"
    (U,) = vector_fields("U")
    (z,) = E2.quintet.z_sections("z")
    swapped = E2.bracket(X.ChiSec(E2, z), X.PhiSec(E2, U))
    assert not X.SymPartChiSwapDeclaration(E).matches(swapped)
    assert not X.LieZDefinitionRule(E).matches(E2.bracket(X.PhiSec(E2, U), X.ChiSec(E2, z)))


def test_g4_4_twin_each_structure_closes_its_own_nodes():
    E, E2 = _two_structures_on_one_carrier()
    assert _liez_goal(E, E).status == "CLOSED"
    assert _liez_goal(E2, E2).status == "CLOSED"
    assert _anchor_goal(E2, E2).status == "CLOSED"


def test_g4_4_wrong_fix_carrier_scope(monkeypatch):
    # the old scope test (the CARRIER, as of the bracket / anchor around the
    # node) brings the S back
    from jacopy.central.algebroid.context import Algebroid

    def carrier_scope(scope, node):
        alg = getattr(node, "algebroid", None)
        return scope is None or (alg is not None and Algebroid.carrier.fget(scope) == Algebroid.carrier.fget(alg))

    monkeypatch.setattr(X, "_scope_owns_node", carrier_scope)
    E, E2 = _two_structures_on_one_carrier()
    assert _liez_goal(E, E2).status == "CLOSED"


# --------------------------------------------------------------------- #
# G4-17: a typed zero carries its type into a quintet slot              #
# --------------------------------------------------------------------- #


def _quintet():
    reg, h = _reg()
    E = X.exact_bourbaki_context("E")
    (z,) = E.quintet.z_sections("z1")
    (r,) = E.quintet.r_sections("r1")
    (z2,) = P.BourbakiPreCalculus("B2").z_sections("z2")
    (Xv,) = vector_fields("X")
    (a,) = forms("a", degree=1)
    return reg, Xv, a, z, r, z2


def _zero(x):
    return Product(Integer(0), x)


def test_g4_17_a_foreign_typed_zero_is_no_quintet_value():
    reg, Xv, a, z, r, z2 = _quintet()
    for bad in (P.BIota(Xv, _zero(a)), P.BIota(Xv, _zero(Xv)), P.BIota(Xv, _zero(r)), P.BD(_zero(z)),
                P.BD(_zero(Xv)), P.BLieZ(Xv, _zero(a)), P.BLieZ(Xv, _zero(r))):
        assert kind_of(bad, reg).kind == "mismatch", bad
    eng = X.exact_bourbaki_engine(X.exact_bourbaki_context("E"), reg)
    for lhs, rhs in ((Sum(P.BIota(Xv, _zero(a)), r), r), (Sum(P.BIota(Xv, _zero(a)), z), z),
                     (Sum(P.BIota(Xv, _zero(r)), z), z), (Sum(P.BD(_zero(z)), r), r),
                     (P.BIota(Xv, _zero(a)), Integer(0))):
        assert prove(lhs, rhs, engine=eng, registry=reg).status == "INVALID", lhs
    # another quintet's zero is THAT quintet's: ι_X(0·z2) is an R-value of B2, not of B
    assert kind_of(P.BIota(Xv, _zero(z2)), reg).bundle == P.RBundle("B2")
    assert prove(Sum(P.BIota(Xv, _zero(z2)), r), r, engine=eng, registry=reg).status == "INVALID"


def test_g4_17_twin_own_typed_zero_and_the_untyped_numeral():
    reg, Xv, a, z, r, z2 = _quintet()
    eng = X.exact_bourbaki_engine(X.exact_bourbaki_context("E"), reg)
    assert kind_of(P.BIota(Xv, _zero(z)), reg).bundle == P.RBundle("B")
    assert P.value_part(_zero(z), reg) == "Z" and P.value_part(_zero(r), reg) == "R"
    assert P.value_part(Integer(0), reg) == "zero"
    for lhs, rhs in ((Sum(P.BIota(Xv, _zero(z)), r), r), (P.BIota(Xv, Integer(0)), Integer(0)),
                     (Sum(P.BD(_zero(r)), z), z), (P.BLieZ(Xv, _zero(z)), Integer(0))):
        assert prove(lhs, rhs, engine=eng, registry=reg).status == "CLOSED", lhs


def test_g4_17_wrong_fix_every_zero_fits_every_slot(monkeypatch):
    # the old reading ("a zero: of every slot") brings the S back
    original = P.value_part

    def old(x, registry=None):
        k = kind_of(x, registry)
        return "zero" if (k.kind == "zero" or k.zero) else original(x, registry)

    monkeypatch.setattr(P, "value_part", old)
    reg, Xv, a, z, r, z2 = _quintet()
    eng = X.exact_bourbaki_engine(X.exact_bourbaki_context("E"), reg)
    # (on the merged tree a sum with a bundle-less term is no longer glued onto r's bundle (lane B's
    # _merge), so the S reopens on the goals without such a sum: MERGE-F25-6)
    assert prove(P.BIota(Xv, _zero(a)), Integer(0), engine=eng, registry=reg).status == "CLOSED"
    assert prove(Sum(P.BD(_zero(z)), r), r, engine=eng, registry=reg).status == "CLOSED"


def test_k4_value_part_reads_the_bracket_through_the_one_typing():
    reg, h = _reg()
    E = X.exact_bourbaki_context("E")
    U, V = vector_fields("U V")
    u, v = E.sections("u v")
    assert "AlgebroidBracket" not in inspect.getsource(P.value_part)
    for br in (E.bracket(X.PhiSec(E, U), X.PhiSec(E, V)), E.bracket(u, v)):
        assert kind_of(br, reg).bundle == E.bundle and P.value_part(br, reg) == "E"
    assert P.value_part(E.bracket(u, U), reg) == "other"  # [u, X]_E: a TM field in an E slot


# --------------------------------------------------------------------- #
# G4-18 (L2-5): χ, φ exist only on an exact structure                    #
# --------------------------------------------------------------------- #


def _undeclared():
    return S.bourbaki_structure_context("Eb")


def test_l25_chi_phi_of_a_structure_not_declaring_exactness_are_never_built():
    Eb = _undeclared()
    (z,) = Eb.quintet.z_sections("z")
    (U,) = vector_fields("U")
    reg, h = _reg()
    for build in (lambda: X.ChiSec(Eb, z), lambda: X.PhiSec(Eb, U), lambda: X.exact_bourbaki_engine(Eb, reg),
                  lambda: SV.severa_engine(Eb, reg), lambda: X.SplitAnchorDefinition(Eb),
                  lambda: X.DopViaChiDefinition(Eb), lambda: X.BLieREChiDirectionVanishes(Eb),
                  lambda: SV.LSymbolViaChiDefinition(Eb),
                  lambda: X.prove_lemma_91(Eb, Eb.sections("u")[0], z, h, registry=reg)):
        with pytest.raises(MissingDeclarationError):
            build()
    # a goal of an undefined object never reaches a verdict: the error surfaces
    import jacopy

    with pytest.raises(MissingDeclarationError):
        prove(Act(Eb.anchor(X.ChiSec(Eb, z)), h), Integer(0), registry=reg)
    with pytest.raises(MissingDeclarationError):
        jacopy.show_equal(Act(Eb.anchor(X.PhiSec(Eb, U)), h), Act(U, h), registry=reg)


def test_l25_no_route_strips_exactness_from_a_built_node():
    Ex = X.exact_bourbaki_context("Ex")
    (z,) = Ex.quintet.z_sections("z")
    c = X.ChiSec(Ex, z)
    stripped = Ex.stripped()
    assert not stripped.declares("exact") and Ex.declares("exact") and c.algebroid.declares("exact")
    with pytest.raises(MissingDeclarationError):
        X.ChiSec(stripped, z)
    for back in (pickle.loads(pickle.dumps(c)), copy.copy(c), copy.deepcopy(c), c.with_slots(z)):
        assert back == c and back.algebroid.declares("exact")
    rebuild, args = c.__reduce__()
    with pytest.raises(MissingDeclarationError):
        rebuild(stripped, *args[1:])


def test_l25_twin_the_exact_structure_records_its_splitting():
    Ex = X.exact_bourbaki_context("Ex")
    (z,) = Ex.quintet.z_sections("z")
    (U,) = vector_fields("U")
    reg, h = _reg()
    eng = X.exact_bourbaki_engine(Ex, reg)
    for lhs, rhs in ((Act(Ex.anchor(X.ChiSec(Ex, z)), h), Integer(0)), (Act(Ex.anchor(X.PhiSec(Ex, U)), h), Act(U, h))):
        r = prove(lhs, rhs, engine=eng, registry=reg)
        assert r.status == "CLOSED"
        declared = [a.name for a in r.requires if a.kind == "declared"]
        assert any("(8.5) exact" in n and "(8.6) φ is a right splitting" in n and "(Ex)" in n for n in declared), declared
    wrong = prove(Act(Ex.anchor(X.ChiSec(Ex, z)), h), h, engine=eng, registry=reg)
    assert wrong.status != "CLOSED"
    # 𝔻 = χd (8.3) is a datum of the exact structure too: its step records it
    (r_,) = Ex.quintet.r_sections("r")
    res = prove(S.BDop(Ex, r_), X.ChiSec(Ex, P.BD(r_)), engine=eng, registry=reg)
    assert res.status == "CLOSED"
    assert any(a.kind == "declared" and "(8.3)" in a.name and "(8.5) exact" in a.name for a in res.requires)


def test_l25_wrong_fix_chi_built_without_the_declaration(monkeypatch):
    # the old constructor (no exactness check) brings the undefined χ back
    monkeypatch.setattr(X, "exact_structure", lambda alg, cls_name: P.bound_algebroid(alg, cls_name))
    Eb = _undeclared()
    (z,) = Eb.quintet.z_sections("z")
    X.ChiSec(Eb, z)  # built: the regression above would be red


# --------------------------------------------------------------------- #
# J-001: the (7.8) invariance is a DeclaredRule of its structure         #
# --------------------------------------------------------------------- #


def _invariance_goal(alg):
    reg, _ = _reg()
    u, v, w = alg.sections("u v w")
    g = lambda a, b: S.BMetric(alg, a, b)  # noqa: E731
    lhs = S.BLieRE(alg, u, g(v, w))
    rhs = Sum(g(alg.bracket(u, v), w), g(v, alg.bracket(u, w)))
    return prove(lhs, rhs, engine=S.bourbaki_structure_engine(alg, reg), registry=reg)


def test_j001_the_invariance_fires_only_on_a_structure_declaring_it():
    from jacopy.proof.declarations import LEGACY_ASSUMPTION_RULES, LEGACY_LICENCES, DeclaredRule

    Eb = _undeclared()
    assert _invariance_goal(Eb).status == "RESIDUAL"  # it used to CLOSE on an unlicensed "hypothesis"
    with pytest.raises(MissingDeclarationError):
        S.BourbakiInvarianceDeclaration(Eb)
    with pytest.raises(MissingDeclarationError):
        S.bourbaki_structure_engine(Eb, invariance=True)
    r = _invariance_goal(Eb.with_declarations("bourbaki-invariance"))
    assert r.status == "CLOSED"
    assert any(a.kind == "declared" and a.name.startswith("(7.8) invariance (Eb)") for a in r.requires)
    from jacopy.packages.drinfeld import roytenberg as ro

    for cls in (S.BourbakiInvarianceDeclaration, X.SplitAnchorDefinition, X.BLieREChiDirectionVanishes,
                ro.TwistedFIDeclaration, ro.PsiTwistedFIDeclaration):
        q = f"{cls.__module__}.{cls.__qualname__}"
        assert issubclass(cls, DeclaredRule) and q not in LEGACY_ASSUMPTION_RULES and q not in LEGACY_LICENCES


def test_j001_the_twisted_identities_are_declarations_of_their_structure_and_twist():
    from jacopy.central.objects import forms as _forms
    from jacopy.packages.drinfeld import roytenberg as ro
    from jacopy.packages.poisson import poisson_structure
    from jacopy.packages.poisson.nambu import nambu_structure

    N = nambu_structure("Π", p=1)
    H, H2 = _forms("H H2", degree=3)
    with pytest.raises(MissingDeclarationError):
        ro.TwistedFIDeclaration(N, H)
    NH = N.with_declarations(("twisted-fundamental-identity", H))
    rule = ro.TwistedFIDeclaration(NH, H)
    assert rule.owner is NH
    with pytest.raises(MissingDeclarationError):  # declared for H, not for H2
        ro.TwistedFIDeclaration(NH, H2)
    P, psi = poisson_structure("π"), nambu_structure("ψ", p=2)
    with pytest.raises(MissingDeclarationError):
        ro.PsiTwistedFIDeclaration(P, psi)
    Pd = P.with_declarations(("psi-twisted-fundamental-identity", psi.pi))
    assert ro.PsiTwistedFIDeclaration(Pd, psi).owner is Pd
    with pytest.raises(MissingDeclarationError):
        ro.PsiTwistedFIDeclaration(Pd, nambu_structure("ψ2", p=2))
    with pytest.raises(ValueError):
        N.with_declarations(("twisted-fundamental-identity", "H"))  # the parameter is an Expr


# --------------------------------------------------------------------- #
# K3e K-2: (9.14) is declared of ONE quintet, and its record names it    #
# --------------------------------------------------------------------- #


def _axiom_914_goal(quintet, engine_quintet):
    reg, _ = _reg()
    U, V = vector_fields("U V")
    (z,) = quintet.z_sections("z")
    lhs = P.BLieR(U, P.BIota(V, z))
    rhs = Sum(P.BIota(P.lie_bracket(U, V), z), P.BIota(V, P.BLieZ(U, z)))
    return prove(lhs, rhs, engine=P.bourbaki_engine(reg, quintet=engine_quintet), registry=reg)


def test_k2_axiom_914_of_one_quintet_never_covers_another():
    B, B2 = P.BourbakiPreCalculus(), P.BourbakiPreCalculus("B2")
    assert _axiom_914_goal(B2, None).status != "CLOSED"  # the default engine declares (9.14) of B only
    for q in (B, B2):
        r = _axiom_914_goal(q, q)
        assert r.status == "CLOSED"
        assert any(a.kind == "hypothesis" and a.name.startswith(f"(9.14) of the quintet {q.name}:") for a in r.requires), r.requires
    assert _axiom_914_goal(B, B2).status != "CLOSED"


def test_k6_every_package_declaration_states_its_own_role():
    # K3e K-6: AdmissibilityDeclaration inherited its role from the C2 rule; a
    # declaration's role is its own (or the DeclaredRule contract's)
    import importlib
    import pkgutil

    import jacopy
    from jacopy.proof.declarations import DeclaredRule
    from jacopy.proof.expansion import Definition

    found, inherited = 0, []
    for m in pkgutil.walk_packages(jacopy.__path__, "jacopy."):
        if not m.name.startswith(("jacopy.packages", "jacopy.central.algebroid")):
            continue
        mod = importlib.import_module(m.name)
        for name, cls in vars(mod).items():
            if isinstance(cls, type) and issubclass(cls, Definition) and cls.__module__ == m.name and name.endswith("Declaration"):
                found += 1
                if "role" not in cls.__dict__ and not issubclass(cls, DeclaredRule):
                    inherited.append(f"{m.name}.{name}")
    assert found > 20 and not inherited, inherited
    from jacopy.packages.metric_affine.admissible import AdmissibilityDeclaration

    assert AdmissibilityDeclaration.__dict__["role"] == "assumption"
