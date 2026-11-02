"""Metric-affine package — Phase 4.F.3: the E-Koszul formula family
[MC Prop 3.7-3.8, ADM Prop 3.12 one direction]."""

import pytest

from jacopy.core.expr import Integer
from jacopy.core.registry import PropertyRegistry
from jacopy.proof.strategies import ExpandAndSimplify, ProofFailure
from jacopy.central.objects import Bundle
from jacopy.central.objects.frame import Frame
from jacopy.central.algebroid import algebroid
from jacopy.packages.metric_affine.e_connection import e_connection
from jacopy.packages.metric_affine.modified import _engine
from jacopy.packages.metric_affine.e_koszul import (
    _koszul_lhs,
    _koszul_rhs_clean,
    prove_e_generalized_koszul,
    prove_e_koszul_formula,
)


@pytest.fixture()
def setup():
    reg = PropertyRegistry()
    E = algebroid("E", Bundle("E"), declare=("local", "regular"))
    u, v, w = E.sections("u v w")
    nabla = e_connection(E)
    fr = Frame("e", bundle=E.bundle)
    return reg, E, u, v, w, nabla, fr


class TestEGeneralizedKoszul:
    def test_identity_closes_without_declarations(self, setup):
        """The defect-block identity holds for an ARBITRARY
        E-connection, purely definitionally."""
        reg, E, u, v, w, nabla, fr = setup
        assert prove_e_generalized_koszul(
            E, nabla, fr, u, v, w, registry=reg
        ).require().steps


class TestEKoszulFormula:
    def test_closes_with_declarations(self, setup):
        """ᴸT = 0 + Q = 0 declared ⟹ the clean modified Koszul
        formula — E-LC ⟹ E-Koszul (with 4.F.1's TF ⟹ admissible,
        one direction of ADM Prop 3.12)."""
        reg, E, u, v, w, nabla, fr = setup
        assert prove_e_koszul_formula(
            E, nabla, fr, u, v, w, registry=reg
        ).require().steps

    def test_honest_without_declarations(self, setup):
        """The clean formula is FALSE for a general connection —
        must not close without the declarations."""
        reg, E, u, v, w, nabla, fr = setup
        with pytest.raises(ProofFailure):
            ExpandAndSimplify().prove(
                _koszul_lhs(E, nabla, fr, u, v, w),
                _koszul_rhs_clean(E, u, v, w),
                registry=reg,
                engine=_engine(E, fr, reg),
            )


class TestKoszulAdmissibleImpliesLC:
    """Phase 4.F.3b [ADM Prop 3.12 ⟸] — completes the equivalence
    E-LC ⟺ admissible + E-Koszul."""

    def test_compatible_closes(self, setup):
        """Q(∇,g) = 0 — fully mechanical, NO non-degeneracy: the
        Koszul(u,v,w)+Koszul(u,w,v) combination."""
        from jacopy.packages.metric_affine.e_koszul import (
            prove_e_koszul_admissible_implies_compatible,
        )

        reg, E, u, v, w, nabla, fr = setup
        chain = prove_e_koszul_admissible_implies_compatible(
            E, nabla, fr, u, v, w, registry=reg
        ).require()
        assert chain.steps

    def test_torsion_free_closes(self, setup):
        """g(ᴸT,w) = 0 mechanical + one labeled non-degeneracy
        step."""
        from jacopy.packages.metric_affine.e_koszul import (
            prove_e_koszul_admissible_implies_torsion_free,
        )

        reg, E, u, v, w, nabla, fr = setup
        res = prove_e_koszul_admissible_implies_torsion_free(
            E, nabla, fr, u, v, w, registry=reg
        )
        # the conclusion is the narrative non-degeneracy step
        assert res.status == "UNVERIFIED"
        chain = res.chain
        assert len(chain.steps) == 2
        assert chain.steps[0].children  # mechanical leg
        assert not chain.steps[1].children  # labeled stripping

    def test_honest_without_admissibility(self, setup):
        """E-Koszul alone (without admissibility) must NOT give
        Q = 0."""
        from jacopy.core.expr import Integer
        from jacopy.packages.metric_affine.e_koszul import (
            EKoszulDeclaration,
            e_nonmetricity,
        )

        reg, E, u, v, w, nabla, fr = setup
        engine = _engine(E, fr, reg)
        engine.register(EKoszulDeclaration(E, nabla, fr))
        with pytest.raises(ProofFailure):
            ExpandAndSimplify().prove(
                e_nonmetricity(E, nabla, u, v, w),
                Integer(0),
                registry=reg,
                engine=engine,
            )


class TestMetricLieDerivative:
    """Phase 4.F.5 [ADM Prop 3.14]."""

    def test_closes_for_e_lc(self, setup):
        from jacopy.packages.metric_affine.e_koszul import (
            prove_metric_lie_derivative_identity,
        )

        reg, E, u, v, w, nabla, fr = setup
        assert prove_metric_lie_derivative_identity(
            E, nabla, fr, u, v, w, registry=reg
        ).require().steps

    def test_honest_without_declarations(self, setup):
        """The identity is FALSE for a general connection."""
        from jacopy.algebra.derivation import Act
        from jacopy.core.expr import Neg, Sum
        from jacopy.packages.metric_affine.admissible import (
            modified_bracket,
        )

        reg, E, u, v, w, nabla, fr = setup
        g = E.metric
        lhs = Sum(
            Act(E.anchor(v), g(u, w)),
            Neg(g(modified_bracket(E, nabla, fr, v, u), w)),
            Neg(g(u, modified_bracket(E, nabla, fr, v, w))),
        )
        rhs = Sum(g(nabla(u, v), w), g(u, nabla(w, v)))
        with pytest.raises(ProofFailure):
            ExpandAndSimplify().prove(
                lhs, rhs, registry=reg, engine=_engine(E, fr, reg)
            )


class TestKoszulReferenceDecomposition:
    """Phase 4.F.5 [ADM Prop 3.13, identity form]."""

    def test_closes(self, setup):
        from jacopy.packages.metric_affine.e_connection import (
            e_connection,
        )
        from jacopy.packages.metric_affine.e_koszul import (
            prove_koszul_reference_decomposition,
        )

        reg, E, u, v, w, nabla, fr = setup
        nbar = e_connection(E, "∇̄")
        assert prove_koszul_reference_decomposition(
            E, nabla, nbar, fr, u, v, w, registry=reg
        ).require().steps


class TestFundamentalTheoremComponents:
    """[MC Thm 3.2, eq (3.44)] — ledger K3.a (2026-09-23)."""

    def test_lowered_344_closes(self, setup):
        from jacopy.packages.metric_affine.e_connection import e_connection
        from jacopy.packages.metric_affine.e_koszul import (
            fundamental_theorem_components,
            prove_fundamental_theorem_components,
        )

        reg, E, u, v, w, nabla, fr = setup
        kconn = e_connection(E, "K∇")
        res = prove_fundamental_theorem_components(
            E, nabla, kconn, fr, registry=reg
        )
        chain = res.require()
        assert chain.steps
        lhs, rhs = fundamental_theorem_components(E, nabla, kconn, fr, "b", "c", "d")
        # the goal is (3.44) itself, K∇ named on the right-hand side (F25G2
        # K3 K-2: the E-Koszul components were substituted into the goal, a
        # tautology); the engine derives them from K∇'s declaration
        assert res.goal.lhs == lhs and res.goal.rhs == rhs
        assert "K∇" in repr(res.goal.rhs)
        names = sorted(a.name for a in res.requires)
        # besides the two declarations: at most the ONE aggregate of the absent order declarations the
        # accepted factor moves rest on (K-SAG F26-KO K-3, KS-8: a later NonCommuting declaration unmeets it)
        undeclared = [n for n in names if n.startswith("registry: relies on undeclared properties")]
        names = [n for n in names if n not in undeclared]
        assert len(undeclared) <= 1, undeclared
        assert len(names) == 2 and any("E-Koszul (E, K∇)" in n for n in names) \
            and any("null locality" in n for n in names), names
        assert any(s.rule.startswith("declared E-Koszul") for s in chain.steps)

    def test_wrong_fix_without_the_e_koszul_declaration_it_does_not_close(self, setup):
        """The derivation needs K∇'s declaration: the same goal with only the
        null locality operator registered stays a residual."""
        from jacopy.packages.metric_affine.e_connection import e_connection
        from jacopy.packages.metric_affine.e_koszul import (
            NullLocalityDefinition,
            fundamental_theorem_components,
        )
        from jacopy.proof.result import prove

        reg, E, u, v, w, nabla, fr = setup
        kconn = e_connection(E, "K∇")
        lhs, rhs = fundamental_theorem_components(E, nabla, kconn, fr, "b", "c", "d")
        eng = _engine(E, fr, reg)
        eng.register(NullLocalityDefinition(E))
        assert prove(lhs, rhs, engine=eng, registry=reg, method=ExpandAndSimplify()).status == "RESIDUAL"

    def test_honest_without_null_locality(self, setup):
        # with a general locality operator the K-corrections do not
        # vanish and the L = 0 decomposition is false
        from jacopy.core.expr import Sum, Neg
        from jacopy.packages.metric_affine.e_connection import e_connection
        from jacopy.packages.metric_affine.e_koszul import (
            EKoszulDeclaration,
            fundamental_theorem_components,
        )
        from jacopy.packages.metric_affine.modified import _engine
        from jacopy.packages.poisson.tilde import _normalized_by

        reg, E, u, v, w, nabla, fr = setup
        kconn = e_connection(E, "K∇")
        lhs, rhs = fundamental_theorem_components(E, nabla, kconn, fr, "b", "c", "d")
        eng = _engine(E, fr, reg)
        eng.register(EKoszulDeclaration(E, kconn, fr))
        assert _normalized_by(eng, Sum(lhs, Neg(rhs)), reg) != Integer(0)
