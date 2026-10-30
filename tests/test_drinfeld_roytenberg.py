"""Drinfeld package — Phase 6.F.1: the concrete Roytenberg bracket
[TW (5.2), arXiv:2409.11973] on TM ⊕ Λᵖ and the H-closure theorem TW (5.13)."""

import pytest

from jacopy.core.expr import Integer, Neg, Sum
from jacopy.core.registry import PropertyRegistry
from jacopy.central.objects import forms, functions, vector_fields
from jacopy.packages.poisson.nambu import nambu_structure
from jacopy.proof.strategies import ExpandAndSimplify
import jacopy.packages.drinfeld.roytenberg as ro


def _setup(p):
    reg = PropertyRegistry()
    f, h = functions("f h", registry=reg)
    U, V, W = vector_fields("U V W")
    om, et = forms("ωr ηr", degree=p)
    (B,) = forms("Br", degree=p + 1)
    (H,) = forms("Hr", degree=p + 2)
    slots = list(
        vector_fields(" ".join(f"Yr{i}" for i in range(1, p + 1)))
    )
    return reg, f, h, U, V, W, om, et, B, H, slots, nambu_structure(p=p)


@pytest.mark.parametrize("p", [1, 2])
class TestRoytenbergBracket:
    def test_twists_off_is_dorfman(self, p):
        """All switches off → the standard Dorfman double (engine
        equality; the κ node groups the same terms)."""
        from jacopy.packages.drinfeld.double import (
            _ev,
            dorfman_double,
        )
        from jacopy.packages.drinfeld.tilde_calculus import (
            _tilde_engine,
        )

        reg, f, h, U, V, W, om, et, B, H, slots, N = _setup(p)
        vec0, form0 = ro.roytenberg_bracket(
            N, U, om, V, et, with_tilde=False, with_r=False
        )
        dv, df = dorfman_double(U, om, V, et)
        from jacopy.algebra.derivation import Act

        for node in (
            _ev(Sum(form0, Neg(df)), slots),
            Act(Sum(vec0, Neg(dv)), h),
        ):
            chain = ExpandAndSimplify().prove(
                node,
                Integer(0),
                registry=reg,
                engine=_tilde_engine(N, reg, declare_fi=False),
                max_steps=10000,
            )
            assert chain is not None

    def test_full_bracket_has_eight_components(self, p):
        reg, f, h, U, V, W, om, et, B, H, slots, N = _setup(p)
        vec, form = ro.roytenberg_bracket(N, U, om, V, et, H=H)
        # vec: [U,V] + ℒ̃ + 𝒦̃ + R ; form: [ , ]_Kos + ℒ + 𝒦 + H
        assert len(vec.children) == 4
        assert len(form.children) == 4


@pytest.mark.parametrize("p", [1, 2])
class TestTwistedLinearity:
    """TW (5.6)-(5.7): the concrete H is C∞-bilinear — zero symbols."""

    def test_h_bilinearity(self, p):
        reg, f, h, U, V, W, om, et, B, H, slots, N = _setup(p)
        c1, c2 = (r.require() for r in ro.prove_h_bilinearity(
            H, U, V, f, slots, registry=reg
        ))
        assert c1.steps and c2.steps


@pytest.mark.parametrize("p", [1, 2])
class TestHClosure:
    """TW (5.13): the new twisted-Jacobi requirement measures dH."""

    def test_defect_equals_dh(self, p):
        reg, f, h, U, V, W, om, et, B, H, slots, N = _setup(p)
        chain = ro.prove_h_closure_measures_dh(
            N, H, U, V, W, slots, registry=reg
        ).require()
        assert chain.steps

    def test_exact_h_satisfies_condition(self, p):
        """Corollary: H = dB (the Ševera image) passes TW (5.13) by
        d² = 0. The p = 2 closure takes ~14 s (1016 steps), so it
        runs only with JACOPY_RUN_SLOW=1 (verified offline)."""
        import os

        if p == 2 and not os.environ.get("JACOPY_RUN_SLOW"):
            pytest.skip(
                "1016-step closure; set JACOPY_RUN_SLOW=1 to run"
            )
        reg, f, h, U, V, W, om, et, B, H, slots, N = _setup(p)
        chain = ro.prove_h_closure_for_exact_h(
            N, B, U, V, W, slots, registry=reg
        ).require()
        assert chain.steps


class TestTwistedJacobi:
    """6.F.2: the classical 'twisted Courant ⟺ dH = 0', mechanical."""

    def test_jacobi_defect_equals_dh_p1(self):
        """Form-component Leibniz-Jacobi defect of the H-twisted
        Dorfman bracket = ι_Wι_Vι_U dH (declaration-free, no cited
        instances needed). p = 2 verified offline: 1613 steps/21 s."""
        reg, f, h, U, V, W, om, et, B, H, slots, N = _setup(1)
        (mu,) = forms("μr", degree=1)
        res = ro.prove_h_twisted_jacobi_measures_dh(
            N, H, U, om, V, et, W, mu, f, slots, registry=reg
        )
        chain, used = res.require(), res.lemmas
        assert chain.steps

    @pytest.mark.parametrize("p", [1, 2])
    def test_fi_collapses_twisted_compat(self, p):
        """TW (5.14)'s extra term H(U, R(η,μ)) dies under the declared
        FI — the twisted Jacobi-compat family collapses to the
        proven untwisted DD (D.8) (arXiv:2312.06584)."""
        reg, f, h, U, V, W, om, et, B, H, slots, N = _setup(p)
        (mu,) = forms("μr", degree=p)
        chain = ro.prove_fi_collapses_twisted_compat(
            N, H, U, et, mu, slots, registry=reg
        ).require()
        assert chain.steps

    @pytest.mark.parametrize("p", [1, 2])
    def test_twisted_calculus_obstruction_pinned_open(self, p):
        """TW (5.9)-1: generic (Π, H) do NOT satisfy the twisted
        calculus condition — the obstruction is honest-nonzero
        (mixing H with the tilde side is a genuine constraint)."""
        from jacopy.core.expr import Integer
        from jacopy.proof.strategies import ProofFailure
        from jacopy.packages.drinfeld.double import _ev
        from jacopy.packages.drinfeld.tilde_calculus import (
            _tilde_engine,
        )

        reg, f, h, U, V, W, om, et, B, H, slots, N = _setup(p)
        (mu,) = forms("μr", degree=p)
        node = _ev(
            ro.twisted_calculus_obstruction_one(N, H, U, V, mu),
            slots,
        )
        with pytest.raises(ProofFailure):
            ExpandAndSimplify().prove(
                node,
                Integer(0),
                registry=reg,
                engine=_tilde_engine(N, reg, declare_fi=False),
                max_steps=20000,
            )


@pytest.mark.parametrize("p", [1, 2])
class TestMasterEquationDictionary:
    """6.F.3: bosonic readings of the proto-bialgebroid master
    equations TW (3.11)-(3.15) for (μ, γ, φ, ψ) = (Lie, Π, H, 0)."""

    def test_twisted_fi_kills_r_twist_h(self, p):
        """Twisted-Poisson FI consistency [TW (7.25) with H] — not the
        bosonic TW (3.11), which is the bi-degree (1,3) A-sector (audit
        0b00e1b V-M4 / M4-1): under the declared H-twisted FI the
        corrected R-twist R′_H vanishes."""
        from jacopy.errors import MissingDeclarationError

        reg, f, h, U, V, W, om, et, B, H, slots, N = _setup(p)
        # the twisted FI is the structure's declaration for THIS twist (J-001)
        with pytest.raises(MissingDeclarationError):
            ro.prove_twisted_fi_kills_r_twist_h(N, H, om, et, h, registry=reg)
        N = N.with_declarations(("twisted-fundamental-identity", H))
        res = ro.prove_twisted_fi_kills_r_twist_h(N, H, om, et, h, registry=reg)
        chain = res.require()
        assert chain.steps
        assert any(a.kind == "declared" and a.name.startswith("declared H-twisted FI") for a in res.requires)

    def test_h_correction_is_bilinear(self, p):
        """The H-correction of R′_H is C∞-bilinear — the TW (7.26)
        anomaly is H-independent."""
        reg, f, h, U, V, W, om, et, B, H, slots, N = _setup(p)
        c1, c2 = (r.require() for r in ro.prove_r_twist_h_correction_bilinear(
            N, H, om, et, f, h, registry=reg
        ))
        assert c1.steps and c2.steps

    def test_jacobiator_a_obstruction_pinned(self, p):
        """TW (5.12): generic (Π, H) violate the A-Jacobiator
        requirement — honest-fail pinned."""
        from jacopy.algebra.derivation import Act
        from jacopy.core.expr import Integer
        from jacopy.proof.strategies import ProofFailure
        from jacopy.packages.drinfeld.tilde_calculus import (
            _tilde_engine,
        )

        reg, f, h, U, V, W, om, et, B, H, slots, N = _setup(p)
        node = Act(
            ro.jacobiator_a_obstruction(N, H, U, V, W), h
        )
        with pytest.raises(ProofFailure):
            ExpandAndSimplify().prove(
                node,
                Integer(0),
                registry=reg,
                engine=_tilde_engine(N, reg, declare_fi=False),
                max_steps=20000,
            )


class TestFreePsiMasterEquations:
    """The last 6.F.3 leftover: the free trivector ψ for the
    TW (3.12)/(3.15) master-equation components."""

    def _hosts(self):
        from jacopy.packages.poisson import poisson_structure
        from jacopy.packages.poisson.nambu import nambu_structure

        reg = PropertyRegistry()
        f, h = functions("fp hp", registry=reg)
        om, et = forms("ωp ηp", degree=1)
        return reg, f, h, om, et, poisson_structure(), nambu_structure("ψ", p=2)

    def test_r_psi_antisymmetric_and_bilinear(self):
        reg, f, h, om, et, P, PSI = self._hosts()
        c1, c2, c3 = (r.require() for r in ro.prove_r_twist_psi_properties(
            PSI, om, et, f, h, registry=reg
        ))
        assert c1.steps and c2.steps and c3.steps

    def test_psi_twisted_fi_consistency(self):
        """TW (3.12) quasi-Poisson face: under the declared ψ-twisted
        FI, the anchor defect IS the free R-twist."""
        from jacopy.errors import MissingDeclarationError

        reg, f, h, om, et, P, PSI = self._hosts()
        # the ψ-twisted FI is the structure's declaration for THIS ψ (J-001)
        with pytest.raises(MissingDeclarationError):
            ro.prove_psi_twisted_fi_consistency(P, PSI, om, et, h, registry=reg)
        P = P.with_declarations(("psi-twisted-fundamental-identity", PSI.pi))
        res = ro.prove_psi_twisted_fi_consistency(P, PSI, om, et, h, registry=reg)
        chain = res.require()
        assert chain.steps
        assert any(a.kind == "declared" and a.name.startswith("declared ψ-twisted FI") for a in res.requires)

    def test_sn_compat_node_structural(self):
        """TW (3.15) carrier [π,ψ]_SN exists as a node."""
        reg, f, h, om, et, P, PSI = self._hosts()
        n = ro.sn_compat_node(P, PSI)
        assert "SN" in n._repr_inner()
