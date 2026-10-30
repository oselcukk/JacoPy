"""K-SAG Faz 2.5 round 4, lane R (bq): the opaque nodes of the generalized
package are BOUND to the structure / morphism they are a datum of.

Two soundness findings with one root — an opaque node that did not know
whose structure it meant:

* Ψ (``general_twist``): ``PsiSec`` / ``PsiInvSec`` carried no morphism, were
  typed as "u's own bundle" and ``Ψ⁻¹(Ψ(x)) → x`` fired for any ``x``, so
  ``Ψ⁻¹Ψ(w_F) = w_F`` CLOSED for a section of ANOTHER algebroid (an undefined
  object). Now ``PsiSec(psi, u)`` is bound to a :class:`TwistMorphism`
  (the algebroid's carrier + the morphism's label), typed as a section of its
  bundle, and the inverse rule fires only for one morphism.
* Bourbaki (``bourbaki_structure`` / ``bourbaki_exact``): ``BMetric``,
  ``BLieRE``, ``BDop``, ``BSymbolL``, ``PhiSec``, ``ChiSec`` carried no
  algebroid; ``part_slot("E")`` typed "E" as ANY non-tangent bundle, so
  ``ℒ^R_{ρ_E(u_F)} g(v,w) = ℒ^R_{ρ_E(u_F)} g(w,v)`` CLOSED (T1 K-4 / T2b L2-4);
  and the structure knew no (R, Z), so χ of two quintets met in one metric and
  a g-value carried no R (KS-NEW-2). Now every node takes its
  ``BourbakiAlgebroid`` (required: the algebroid WITH its quintet), keys by
  carrier + quintet, types its E / R / Z slots as sections of THAT structure's
  bundles through ``kind_of`` (one source: no ``_PART_NODES`` table for them),
  and the structure rules fire only on their own structure's nodes.

Also here (lane R addition): the splitting rules of ``bourbaki_exact`` refuse
a bare-name scope with ``TypeError`` instead of staying silently inert.
"""
import pickle

import pytest

from jacopy.central.algebroid.context import Algebroid, algebroid
from jacopy.central.objects import Bundle, functions, vector_fields
from jacopy.central.objects.kind import Kind, kind_of
from jacopy.core.expr import Integer, Neg, Sum
from jacopy.core.registry import PropertyRegistry
from jacopy.core.trust import same_structure
from jacopy.proof.result import prove
import jacopy.packages.generalized.bourbaki_exact as X
import jacopy.packages.generalized.bourbaki_precalculus as P
import jacopy.packages.generalized.bourbaki_structure as S
import jacopy.packages.generalized.general_twist as GT


# --------------------------------------------------------------------- #
# Bug 1: Ψ is bound to its morphism                                       #
# --------------------------------------------------------------------- #


def _psi():
    reg = PropertyRegistry()
    E = S.bourbaki_structure_context("E")  # a Bourbaki algebroid: twisted_metric / twisted_d build its g, 𝔻
    F = algebroid("F", Bundle("F"))
    u, v = E.sections("u v")
    (w,) = F.sections("w")
    psi = GT.twist_morphism(E)
    eng = GT.general_twist_engine(E, registry=reg)
    return reg, E, F, u, v, w, psi, eng


def test_psi_inverse_of_psi_of_a_foreign_section_is_invalid():
    # the probe of the finding: Ψ_E(w_F) is undefined — no CLOSED on it
    reg, E, F, u, v, w, psi, eng = _psi()
    assert kind_of(GT.PsiSec(psi, w), reg).kind == "mismatch"
    res = prove(GT.PsiInvSec(psi, GT.PsiSec(psi, w)), w, engine=eng, registry=reg)
    assert res.status == "INVALID"


def test_psi_inverse_of_psi_closes_on_its_own_section():
    reg, E, F, u, v, w, psi, eng = _psi()
    assert kind_of(GT.PsiSec(psi, u), reg).bundle == E.bundle
    res = prove(GT.PsiInvSec(psi, GT.PsiSec(psi, u)), u, engine=eng, registry=reg)
    assert res.status == "CLOSED" and list(res.requires) == []
    # and Ψ Ψ⁻¹ = id too
    assert prove(GT.PsiSec(psi, GT.PsiInvSec(psi, u)), u, engine=eng, registry=reg).status == "CLOSED"


def test_two_twists_on_one_algebroid_or_bundle_are_different_morphisms():
    reg, E, F, u, v, w, psi, eng = _psi()
    psi_a, psi_b = GT.TwistMorphism(E, "Ψ_A"), GT.TwistMorphism(E, "Ψ_B")
    assert psi_a != psi_b and not same_structure(psi_a, psi_b)
    # Ψ_A⁻¹ Ψ_B u is a well-typed section of E, but no identity
    res = prove(GT.PsiInvSec(psi_a, GT.PsiSec(psi_b, u)), u, engine=eng, registry=reg)
    assert res.status != "CLOSED" and res.status != "INVALID"
    assert not GT.PsiInverseDefinition().matches(GT.PsiInvSec(psi_a, GT.PsiSec(psi_b, u)))
    # the canonical twist of ANOTHER algebroid on the SAME bundle: another morphism
    E2 = Algebroid("E2", E.bundle)
    psi2 = GT.twist_morphism(E2)
    assert psi2 != psi and psi2.label == psi.label
    res2 = prove(GT.PsiInvSec(psi2, GT.PsiSec(psi, u)), u, engine=eng, registry=reg)
    assert res2.status != "CLOSED"


def test_twist_morphism_identity_is_structural_not_a_name():
    reg, E, F, u, v, w, psi, eng = _psi()
    # the same structure built again: the same morphism (carrier identity)
    assert psi == GT.twist_morphism(algebroid("E", Bundle("E"))) and hash(psi) == hash(GT.twist_morphism(E))
    assert psi == GT.twist_morphism(S.bourbaki_structure_context("E"))
    assert same_structure(psi, GT.TwistMorphism(E.with_declarations("jacobi")))  # declarations: hypotheses
    # another label, another anchor, another bundle: other morphisms
    assert psi != GT.TwistMorphism(E, "Φ")
    assert psi != GT.twist_morphism(Algebroid("E", E.bundle, anchor_name="σ"))
    assert psi != GT.twist_morphism(F)
    assert psi.identity_fields() == ("E", E.bundle, "ρ", "Ψ")
    with pytest.raises(TypeError):
        GT.TwistMorphism("E")
    with pytest.raises(TypeError):
        GT.TwistMorphism(E.bundle)


def test_psi_nodes_require_their_morphism_and_keep_it():
    reg, E, F, u, v, w, psi, eng = _psi()
    for bad in (None, "Ψ", E, E.bundle):
        with pytest.raises(TypeError):
            GT.PsiSec(bad, u)
        with pytest.raises(TypeError):
            GT.PsiInvSec(bad, u)
    with pytest.raises(TypeError):
        GT.PsiSec(u)  # the old one-argument signature
    n = GT.PsiInvSec(psi, GT.PsiSec(psi, u))
    assert n.morphism is psi and n.u.morphism is psi
    # the morphism enters the key: Ψ_A(u) ≠ Ψ_B(u); with_slots keeps it
    assert GT.PsiSec(GT.TwistMorphism(E, "Ψ_A"), u) != GT.PsiSec(GT.TwistMorphism(E, "Ψ_B"), u)
    assert n.with_slots(v).morphism == psi and n.with_slots(v) == GT.PsiInvSec(psi, v)
    # pickling keeps equality and the hash
    back = pickle.loads(pickle.dumps(n))
    assert back == n and hash(back) == hash(n) and back.morphism == psi
    from jacopy.core.fields import check_node

    assert check_node(n) == ()


def test_twist_builders_use_a_morphism_of_the_algebroid():
    reg, E, F, u, v, w, psi, eng = _psi()
    br = GT.twisted_bracket(E, u, v)
    assert br.morphism == psi and br.u.u.morphism == psi
    other = GT.TwistMorphism(E, "Φ")
    assert GT.twisted_bracket(E, u, v, psi=other).morphism == other
    assert GT.twisted_metric(E, u, v).algebroid is E and GT.twisted_d(E, GT.twisted_metric(E, u, v)).morphism == psi
    with pytest.raises(TypeError):
        GT.twisted_bracket(E, u, v, psi=GT.twist_morphism(F))  # a morphism of F does not twist E
    with pytest.raises(TypeError):
        GT.twisted_anchor(E, u, psi="Ψ")


def test_wrong_fix_psi_inverse_without_the_morphism_check(monkeypatch):
    # the record of the wrong fix: with the morphism check dropped the
    # two-twist identity closes again
    reg, E, F, u, v, w, psi, eng = _psi()
    monkeypatch.setattr(GT.PsiInverseDefinition, "_same_morphism", staticmethod(lambda a, b: True))
    psi_a, psi_b = GT.TwistMorphism(E, "Ψ_A"), GT.TwistMorphism(E, "Ψ_B")
    assert prove(GT.PsiInvSec(psi_a, GT.PsiSec(psi_b, u)), u, engine=eng, registry=reg).status == "CLOSED"


def test_wrong_fix_psi_typed_as_its_operands_bundle(monkeypatch):
    # the record of the wrong fix: the old polymorphic typing (Ψ(u) a section
    # of "u's own bundle", no morphism) lets Ψ_E⁻¹Ψ_E(w_F) = w_F close again
    from jacopy.central.objects.kind import typed_from_operands

    reg, E, F, u, v, w, psi, eng = _psi()

    def polymorphic(self, registry=None):
        k = kind_of(self.u, registry)
        return typed_from_operands(Kind("vector", bundle=k.bundle if k.kind == "vector" else None),
                                   ((self.u, "vector"),), registry)

    monkeypatch.setattr(GT.PsiSec, "value_kind", polymorphic)
    monkeypatch.setattr(GT.PsiInvSec, "value_kind", polymorphic)
    assert prove(GT.PsiInvSec(psi, GT.PsiSec(psi, w)), w, engine=eng, registry=reg).status == "CLOSED"
    # the slot alone relaxed ("any vector") is already caught by the goal gate:
    # the value is still a section of the MORPHISM's bundle, the rhs of F's
    monkeypatch.undo()
    monkeypatch.setattr(GT, "_psi_slot", lambda psi: "vector")
    assert prove(GT.PsiInvSec(psi, GT.PsiSec(psi, w)), w, engine=eng, registry=reg).status != "CLOSED"


# --------------------------------------------------------------------- #
# Bug 2: the Bourbaki nodes are bound to their algebroid                  #
# --------------------------------------------------------------------- #


def _bourbaki():
    reg = PropertyRegistry()
    E = X.exact_bourbaki_context()
    u, v, w = E.sections("u v w")
    F = algebroid("F")
    (uF,) = F.sections("uF")
    eng = S.bourbaki_structure_engine(E, reg)  # (7.8) declared on E
    return reg, E, F, u, v, w, uF, eng


def _other(E, name=None, *, quintet=None, anchor_name=None):
    """Another Bourbaki algebroid on E's bundle: another name, quintet or anchor."""
    return P.BourbakiAlgebroid(
        name or E.name, E.bundle, anchor_name=anchor_name or E.anchor_name,
        quintet=quintet or E.quintet,
    )


def _g(alg):
    return lambda a, b: S.BMetric(alg, a, b)


def _instance(alg, u, v, w):
    g = _g(alg)
    return S.BLieRE(alg, u, g(v, w)), Sum(g(alg.bracket(u, v), w), g(v, alg.bracket(u, w)))


def test_foreign_direction_goal_is_invalid():
    # the probe of the finding: ρ_E(u_F) is undefined — the recorded (7.8)
    # instance and the symmetry goal about it must not close
    reg, E, F, u, v, w, uF, eng = _bourbaki()
    g = _g(E)
    lhs = S.BLieRE(E, uF, g(v, w))
    assert kind_of(lhs, reg).kind == "mismatch"
    assert prove(lhs, S.BLieRE(E, uF, g(w, v)), engine=eng, registry=reg).status == "INVALID"
    assert prove(*_instance(E, uF, v, w), engine=eng, registry=reg).status == "INVALID"
    assert not S.BourbakiInvarianceDeclaration(E, reg).matches(lhs)


def test_own_structure_twin_closes_with_the_recorded_declaration():
    reg, E, F, u, v, w, uF, eng = _bourbaki()
    res = prove(*_instance(E, u, v, w), engine=eng, registry=reg)
    assert res.status == "CLOSED"
    assert any(a.name.startswith("(7.8) invariance (E)") for a in res.requires)
    g = _g(E)
    assert prove(S.BLieRE(E, u, g(v, w)), S.BLieRE(E, u, g(w, v)), engine=eng, registry=reg).status == "CLOSED"


def test_two_bourbaki_structures_on_one_bundle_do_not_share_rules():
    reg, E, F, u, v, w, uF, eng = _bourbaki()
    # E2: another algebroid over THE SAME bundle (its sections are E's
    # sections): well-typed nodes of another structure
    E2 = _other(E, "E2")
    lhs2, rhs2 = _instance(E2, u, v, w)
    assert kind_of(lhs2, reg).known
    assert not S.BourbakiInvarianceDeclaration(E, reg).matches(lhs2)
    res = prove(lhs2, rhs2, engine=eng, registry=reg)
    assert res.status not in ("CLOSED", "INVALID")
    # the same name with another anchor: another structure too
    E3 = _other(E, anchor_name="σ")
    assert S.BMetric(E3, u, v) != S.BMetric(E, u, v)
    assert not S.BLieREDerivationDefinition(E, reg).matches(S.BLieRE(E3, u, S.BMetric(E3, functions("f", registry=reg)[0] * v, w)))
    # the declarations are hypotheses, not identity: the declaration-stripped
    # copy (general_twist_engine's) owns E's nodes
    plain = E.stripped()
    assert plain.declarations == frozenset() and plain != E and P.same_algebroid(plain, E)
    assert S.BMetric(plain, u, v) == S.BMetric(E, u, v)
    # (7.8) is a DeclaredRule (J-001, K-SAG F25-5 lane R): not built for the
    # stripped copy; a copy declaring it owns E's nodes
    from jacopy.errors import MissingDeclarationError

    with pytest.raises(MissingDeclarationError):
        S.BourbakiInvarianceDeclaration(plain, reg)
    assert S.BourbakiInvarianceDeclaration(plain.with_declarations("bourbaki-invariance"), reg).matches(_instance(E, u, v, w)[0])
    assert E.with_declarations("jacobi").quintet == E.quintet


def test_two_quintets_on_one_carrier_are_different_bourbaki_structures():
    # KS-NEW-2 (b)/(c): the quintet (R, Z) ENTERS the structural identity
    reg, E, F, u, v, w, uF, eng = _bourbaki()
    B2 = P.BourbakiPreCalculus("B2")
    EB2 = _other(E, quintet=B2).with_declarations("bourbaki-invariance")  # the same carrier, another (R, Z)
    assert EB2 != E and not P.same_algebroid(EB2, E) and P.same_algebroid(EB2, EB2.stripped())
    assert EB2.identity_fields() == E.identity_fields()[:3] + (B2.R, B2.Z)
    # they share no node ...
    assert S.BMetric(EB2, u, v) != S.BMetric(E, u, v) and hash(S.BMetric(EB2, u, v)) != hash(S.BMetric(E, u, v))
    # ... and no rule: E's declared (7.8) does not open EB2's ℒ^R
    lhs2, rhs2 = _instance(EB2, u, v, w)
    assert kind_of(lhs2, reg).known
    assert not S.BourbakiInvarianceDeclaration(E, reg).matches(lhs2)
    assert prove(lhs2, rhs2, engine=eng, registry=reg).status not in ("CLOSED", "INVALID")
    assert prove(lhs2, rhs2, engine=S.bourbaki_structure_engine(EB2, reg), registry=reg).status == "CLOSED"
    # (c) the g-value carries ITS R: downstream typing tells the two apart
    assert kind_of(S.BMetric(E, u, v), reg).bundle == E.R == E.quintet.R
    assert kind_of(S.BMetric(EB2, u, v), reg).bundle == B2.R
    assert kind_of(S.BDop(E, S.BMetric(EB2, u, v)), reg).kind == "mismatch"  # E's 𝔻 of EB2's g
    assert kind_of(S.BDop(E, S.BMetric(E, u, v)), reg).bundle == E.bundle
    assert kind_of(S.BLieRE(E, u, S.BMetric(E, v, w)), reg).bundle == E.R
    assert kind_of(S.BLieRE(E, u, S.BMetric(EB2, v, w)), reg).kind == "mismatch"


def test_chi_of_two_quintets_never_meet_in_one_metric():
    # KS-NEW-2 (b): g(χ_E z_{B2}, χ_E y_B) — χ_E takes Z-sections of E's OWN
    # quintet; z_{B2} is a Z-section of another one
    reg, E, F, u, v, w, uF, eng = _bourbaki()
    B, B2 = E.quintet, P.BourbakiPreCalculus("B2")
    z, y = B.z_sections("z y")
    (z2,) = B2.z_sections("z2")
    (r2,) = B2.r_sections("r2")
    xeng = X.exact_bourbaki_engine(E, reg, isotropic=True)
    assert kind_of(X.ChiSec(E, z2), reg).kind == "mismatch"
    assert kind_of(X.ChiSec(E, z), reg).bundle == E.bundle
    mixed = S.BMetric(E, X.ChiSec(E, z2), X.ChiSec(E, y))
    assert kind_of(mixed, reg).kind == "mismatch"
    assert prove(Sum(mixed, Neg(mixed)), Integer(0), engine=xeng, registry=reg).status == "INVALID"
    assert prove(mixed, Integer(0), engine=xeng, registry=reg).status == "INVALID"
    # the own-quintet twin: CLOSED by the declared isotropy
    twin = S.BMetric(E, X.ChiSec(E, z), X.ChiSec(E, y))
    assert prove(twin, Integer(0), engine=xeng, registry=reg).status == "CLOSED"
    # 𝔻, 𝕃, ℒ^R of E take R-sections of E's OWN quintet
    (f,) = functions("f", registry=reg)
    for node in (S.BDop(E, r2), S.BSymbolL(E, f, r2), S.BLieRE(E, u, r2)):
        assert kind_of(node, reg).kind == "mismatch", node
    # the exact structure on B2: χ_{EB2}(z2) typed, its own ρχ = 0 closes
    EB2 = X.exact_bourbaki_context(quintet=B2)
    assert EB2.quintet == B2 and kind_of(X.ChiSec(EB2, z2), reg).bundle == EB2.bundle
    from jacopy.algebra.derivation import Act

    (h,) = functions("h", registry=reg)
    assert prove(Act(EB2.anchor(X.ChiSec(EB2, z2)), h), Integer(0),
                 engine=X.exact_bourbaki_engine(EB2, reg), registry=reg).status == "CLOSED"


def test_structure_free_definitional_rules_keep_the_inputs_structure():
    # the alg-free definitional rules (bilinearity, symmetry, 𝔻 first order,
    # 𝕃 linearity, Ψ linearity) rewrite WITHIN one node's own structure
    reg, E, F, u, v, w, uF, eng = _bourbaki()
    (f,) = functions("f", registry=reg)
    EB2 = _other(E, quintet=P.BourbakiPreCalculus("B2"))
    (r,) = EB2.quintet.r_sections("r")
    from jacopy.core.traverse import iter_nodes

    def structures(expr):
        return {type(n).__name__: n.algebroid for n in iter_nodes(expr) if hasattr(n, "algebroid")}

    g = S.BMetric(EB2, f * u, v)
    out = S.BMetricBilinearityDefinition(reg).rewrite(g)
    assert set(structures(out).values()) == {EB2}
    out = S.BMetricSymmetryDefinition().rewrite(S.BMetric(EB2, v, u))
    assert out.algebroid == EB2
    out = S.BDopFirstOrderDefinition(reg).rewrite(S.BDop(EB2, f * r))
    assert {k: a == EB2 for k, a in structures(out).items()} == {"BDop": True, "BSymbolL": True}
    out = S.BSymbolLLinearityDefinition(reg).rewrite(S.BSymbolL(EB2, f, Sum(r, r)))
    assert set(structures(out).values()) == {EB2}
    out = S.BLieREDerivationDefinition(EB2, reg).rewrite(S.BLieRE(EB2, u, f * r))
    assert set(structures(out).values()) == {EB2}
    psi = GT.TwistMorphism(E, "Ψ_x")
    out = GT.PsiLinearityDefinition(reg).rewrite(GT.PsiSec(psi, Sum(u, f * v)))
    assert {n.morphism for n in iter_nodes(out) if hasattr(n, "morphism")} == {psi}


def test_wrong_fix_quintet_not_in_the_structure_identity(monkeypatch):
    # the record of the wrong fix: identity by carrier alone lets EB2's ℒ^R
    # inherit E's declared (7.8) and E's χ accept another quintet's Z-section
    from jacopy.central.algebroid.context import Algebroid as _A

    reg, E, F, u, v, w, uF, eng = _bourbaki()
    B2 = P.BourbakiPreCalculus("B2")
    EB2 = _other(E, quintet=B2)
    lhs2, rhs2 = _instance(EB2, u, v, w)
    monkeypatch.setattr(P, "structure_identity", lambda alg: (_A.carrier.fget(alg), None))
    assert prove(lhs2, rhs2, engine=eng, registry=reg).status == "CLOSED"
    monkeypatch.undo()
    monkeypatch.setattr(X, "z_section_of", lambda alg: P.part_slot("Z"))  # any quintet's Z
    (z2,) = B2.z_sections("z2")
    (y,) = E.quintet.z_sections("y")
    mixed = S.BMetric(E, X.ChiSec(E, z2), X.ChiSec(E, y))
    assert prove(mixed, Integer(0), engine=X.exact_bourbaki_engine(E, reg, isotropic=True), registry=reg).status == "CLOSED"


def test_metric_slots_are_sections_of_the_structures_own_e():
    # KS-NEW-2 (a): g(q_F, χy) with q a section of an unrelated algebroid
    reg, E, F, u, v, w, uF, eng = _bourbaki()
    z, y = E.quintet.z_sections("z y")
    xeng = X.exact_bourbaki_engine(E, reg, isotropic=True)
    bad = S.BMetric(E, uF, X.ChiSec(E, y))
    assert kind_of(bad, reg).kind == "mismatch"
    assert prove(Sum(bad, Neg(bad)), Integer(0), engine=xeng, registry=reg).status == "INVALID"
    assert prove(bad, bad, engine=xeng, registry=reg).status == "INVALID"
    for node in (S.BDop(E, S.BMetric(E, uF, v)), S.BSymbolL(E, functions("f", registry=reg)[0], S.BMetric(E, v, uF)),
                 S.BLieRE(E, uF, S.BMetric(E, v, w))):
        assert kind_of(node, reg).kind == "mismatch", node
    # the twin: g(χz, χy) = 0 by the declared isotropy
    twin = S.BMetric(E, X.ChiSec(E, z), X.ChiSec(E, y))
    assert prove(twin, Integer(0), engine=xeng, registry=reg).status == "CLOSED"


def test_phi_chi_of_another_structure_never_mix_with_this_ones_rules():
    reg, E, F, u, v, w, uF, eng = _bourbaki()
    (z,) = E.quintet.z_sections("z")
    (U,) = vector_fields("U")
    E2 = _other(E, "E2").with_declarations("exact")  # χ, φ exist on an exact structure only (F25G4 L2-5)
    xeng = X.exact_bourbaki_engine(E, reg, isotropic=True)
    # E2's φ, χ are sections of the same bundle: well-typed in E's g, but no
    # rule of E's splitting data applies to them
    mixed = S.BMetric(E, X.ChiSec(E2, z), X.PhiSec(E2, U))
    assert kind_of(mixed, reg).known
    assert not X.Iota99Definition(E).matches(mixed)
    assert prove(mixed, P.BIota(U, z), engine=xeng, registry=reg).status != "CLOSED"
    assert prove(S.BMetric(E, X.ChiSec(E, z), X.PhiSec(E, U)), P.BIota(U, z), engine=xeng, registry=reg).status == "CLOSED"
    (h,) = functions("h", registry=reg)
    from jacopy.algebra.derivation import Act

    # ρ_E(χ_{E2} z) is not killed by E's exactness; ρ_E(χ_E z) is
    assert prove(Act(E.anchor(X.ChiSec(E2, z)), h), Integer(0), engine=xeng, registry=reg).status != "CLOSED"
    assert prove(Act(E.anchor(X.ChiSec(E, z)), h), Integer(0), engine=xeng, registry=reg).status == "CLOSED"


def test_bourbaki_nodes_require_their_algebroid_and_keep_it():
    reg, E, F, u, v, w, uF, eng = _bourbaki()
    (f,) = functions("f", registry=reg)
    (U,) = vector_fields("U")
    (r,) = E.quintet.r_sections("r")
    for bad in (None, "E", E.carrier, E.bundle, algebroid("E", E.bundle)):  # a PLAIN algebroid has no (R, Z)
        with pytest.raises(TypeError):
            S.BMetric(bad, u, v)
        with pytest.raises(TypeError):
            S.BLieRE(bad, u, r)
        with pytest.raises(TypeError):
            S.BDop(bad, r)
        with pytest.raises(TypeError):
            S.BSymbolL(bad, f, r)
        with pytest.raises(TypeError):
            X.PhiSec(bad, U)
        with pytest.raises(TypeError):
            X.ChiSec(bad, r)
    with pytest.raises(TypeError):
        S.BMetric(u, v)  # the old signature
    nodes = (S.BMetric(E, u, v), S.BLieRE(E, u, r), S.BDop(E, r), S.BSymbolL(E, f, r), X.PhiSec(E, U), X.ChiSec(E, r))
    from jacopy.core.fields import check_node

    for n in nodes:
        assert n.algebroid is E
        assert n.with_slots(*n.rewritable_slots) == n and n.with_slots(*n.rewritable_slots).algebroid is E
        back = pickle.loads(pickle.dumps(n))
        assert back == n and hash(back) == hash(n) and back.algebroid == E
        assert check_node(n) == ()
    # the structure's E flows into the kind of its E-valued nodes
    assert kind_of(X.PhiSec(E, U), reg).bundle == E.bundle
    assert kind_of(S.BDop(E, r), reg).bundle == E.bundle
    assert kind_of(S.BSymbolL(E, f, r), reg).bundle == E.bundle


def test_e_is_typed_from_the_structure_not_from_a_node_table():
    # one source: the "E" part is read through kind_of (the node carries its
    # algebroid's bundle), the node-class table for E is empty
    reg, E, F, u, v, w, uF, eng = _bourbaki()
    (r,) = E.quintet.r_sections("r")
    (U,) = vector_fields("U")
    assert P._PART_NODES["E"] == () and not any(c in P._PART_NODES["R"] for c in (S.BMetric, S.BLieRE))
    assert P.value_part(S.BDop(E, r), reg) == "E" and P.value_part(X.PhiSec(E, U), reg) == "E"
    assert P.value_part(uF, reg) == "E"  # a section of ANOTHER algebroid is an "E"-part value too...
    # ...which is why the structure nodes do not ask the part but THEIR bundle
    assert kind_of(S.BMetric(E, uF, v), reg).kind == "mismatch"


def test_splitting_rule_scopes_refuse_a_bare_name():
    # lane R addition: a str scope has no identity — refused, never silently inert
    reg, E, F, u, v, w, uF, eng = _bourbaki()
    from jacopy.errors import MissingDeclarationError
    from jacopy.packages.generalized.bourbaki_severa import LSymbolViaChiDefinition, PhiIsotropyDeclaration

    for cls in (X.LieZDefinitionRule, X.SymPartChiSwapDeclaration, X.Iota99Definition):
        with pytest.raises(TypeError):
            cls("E")
        with pytest.raises(TypeError):
            cls(E.carrier)
        cls(None)
        cls(E)
    # the rules licensed by the exactness (8.5) are DeclaredRules of ONE exact
    # structure (K-SAG F25-5 lane R, F25G4 L2-5, J-001): an owner is required,
    # and a structure that does not declare "exact" is refused
    for cls in (X.SplitAnchorDefinition, X.DopViaChiDefinition, X.BLieREChiDirectionVanishes, LSymbolViaChiDefinition):
        for bad in ("E", E.carrier, None):
            with pytest.raises(TypeError):
                cls(bad)
        with pytest.raises(MissingDeclarationError):
            cls(E.stripped())
        cls(E)
    with pytest.raises(TypeError):
        PhiIsotropyDeclaration("E")
    PhiIsotropyDeclaration(E)


def test_wrong_fix_structure_check_dropped(monkeypatch):
    # the record of the wrong fix: with the ownership test dropped, another
    # structure's data inherits E's declared (7.8)
    reg, E, F, u, v, w, uF, eng = _bourbaki()
    E2 = _other(E, "E2")
    g2 = _g(E2)
    # E2's ℒ^R opened by E's declared law (E's brackets on the right)
    lhs = S.BLieRE(E2, u, g2(v, w))
    rhs = Sum(g2(E.bracket(u, v), w), g2(v, E.bracket(u, w)))
    assert prove(lhs, rhs, engine=eng, registry=reg).status != "CLOSED"
    monkeypatch.setattr(S, "_own_structure", lambda rule_alg, node: True)
    assert prove(lhs, rhs, engine=eng, registry=reg).status == "CLOSED"


def test_wrong_fix_slots_typed_as_any_non_tangent_section(monkeypatch):
    # the record of the wrong fix: the old part_slot("E") (any non-TM section)
    # lets the foreign-direction goal close
    reg, E, F, u, v, w, uF, eng = _bourbaki()
    monkeypatch.setattr(S, "section_of", lambda alg: P.part_slot("E"))
    g = _g(E)
    assert prove(S.BLieRE(E, uF, g(v, w)), S.BLieRE(E, uF, g(w, v)), engine=eng, registry=reg).status == "CLOSED"
