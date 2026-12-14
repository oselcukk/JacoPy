"""Drinfeld package — Phase 6.C: the double bracket on TM ⊕ T*M.

The STANDARD double (zero tilde side) IS the Dorfman bracket; its
Leibniz-algebroid properties close mechanically. The Poisson double
(LWX/triangular) construction is exercised structurally."""

import pytest

from jacopy.core.expr import Integer, Neg, Sum
from jacopy.core.pairing import Pairing
from jacopy.core.registry import PropertyRegistry
from jacopy.central.objects import forms, functions, vector_fields
from jacopy.central.tangent.lie_bracket import lie_bracket
from jacopy.packages.poisson import poisson_structure
from jacopy.packages.drinfeld.double import (
    canonical_pairing,
    dorfman_double,
    poisson_double,
    prove_dorfman_jacobi_form,
    prove_dorfman_right_leibniz_form,
    prove_dorfman_symmetric_part,
    prove_poisson_double_right_leibniz_form,
    prove_poisson_double_right_leibniz_vec,
    prove_poisson_double_symmetric_part_form,
    prove_poisson_double_symmetric_part_vec,
)


@pytest.fixture()
def setup():
    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    U, V, W, Y = vector_fields("U V W Y")
    om, et, mu = forms("ω η μ", degree=1)
    return reg, f, U, V, W, Y, om, et, mu


class TestStandardDouble:
    def test_is_dorfman(self, setup):
        """The standard double's components ARE the Dorfman
        formula."""
        from jacopy.algebra.derivation import Act
        from jacopy.central.objects.interior import Interior
        from jacopy.central.tangent.exterior import CARTAN_TM, d

        _, _, U, V, _, _, om, et, _ = setup
        vec, form = dorfman_double(U, om, V, et)
        assert vec == lie_bracket(U, V)
        expected_form = Sum(
            Act(CARTAN_TM.lie(U), et),
            Neg(Act(CARTAN_TM.lie(V), om)),
            d(Act(Interior(V), om)),
        )
        assert form == expected_form

    def test_right_leibniz_form(self, setup):
        reg, f, U, V, _, Y, om, et, _ = setup
        chain = prove_dorfman_right_leibniz_form(
            U, om, V, et, f, [Y], registry=reg
        ).require()
        assert chain.steps

    def test_symmetric_part_is_exact(self, setup):
        """[e₁,e₂] + [e₂,e₁] = (0, d⟨e₁,e₂⟩₊)."""
        reg, f, U, V, _, Y, om, et, _ = setup
        chain = prove_dorfman_symmetric_part(
            U, om, V, et, f, [Y], registry=reg
        ).require()
        assert chain.steps

    def test_leibniz_jacobi_form(self, setup):
        """The flagship: the standard Dorfman bracket's
        Leibniz-Jacobi, form component (92 steps, cited
        VF-Jacobi)."""
        reg, f, U, V, W, Y, om, et, mu = setup
        _res = prove_dorfman_jacobi_form(
            U, om, V, et, W, mu, f, [Y], registry=reg
        )
        chain, used = _res.require(), _res.lemmas
        assert chain.steps
        assert used  # VF-Jacobi instances entered as citations


class TestPoissonDouble:
    def test_reduces_to_dorfman_plus_tilde(self, setup):
        """Structural: the Poisson double = standard Dorfman +
        π-tilde corrections; with the Koszul term removed and sharp
        terms dropped it matches the standard double."""
        reg, _, U, V, _, _, om, et, _ = setup
        P = poisson_structure()
        vec, form = poisson_double(P, U, om, V, et)
        std_vec, std_form = dorfman_double(U, om, V, et)
        # The standard parts are literally contained:
        assert std_vec in vec.children
        for t in std_form.children:
            assert t in form.children


class TestHigherDegreeDouble:
    """User probe 2026-08-04: the double on TM ⊕ Λᵖ (higher
    Dorfman) — degree-general; p = 2 in-suite, p = 7 verified
    offline (sym 157 / rL 144 / Jacobi 2483 steps)."""

    def test_p2_symmetric_part(self, setup):
        reg, f, U, V, _, _, _, _, _ = setup
        Y1, Y2 = vector_fields("Z1 Z2")
        om2, et2 = forms("Ω2 H2", degree=2)
        chain = prove_dorfman_symmetric_part(
            U, om2, V, et2, f, [Y1, Y2], registry=reg
        ).require()
        assert chain.steps

    def test_p2_right_leibniz(self, setup):
        reg, f, U, V, _, _, _, _, _ = setup
        Y1, Y2 = vector_fields("Z1 Z2")
        om2, et2 = forms("Ω2 H2", degree=2)
        chain = prove_dorfman_right_leibniz_form(
            U, om2, V, et2, f, [Y1, Y2], registry=reg
        ).require()
        assert chain.steps

    def test_p2_jacobi(self, setup):
        reg, f, U, V, W, _, _, _, _ = setup
        Y1, Y2 = vector_fields("Z1 Z2")
        om2, et2, mu2 = forms("Ω2 H2 M2", degree=2)
        _res = prove_dorfman_jacobi_form(
            U, om2, V, et2, W, mu2, f, [Y1, Y2], registry=reg
        )
        chain, used = _res.require(), _res.lemmas
        assert chain.steps


class TestPoissonDoubleTheorems:
    """Phase 6.D: the LWX/triangular double's Leibniz-algebroid
    properties — anchor ρ(U+ω) = U + π♯ω, generalized exterior
    derivative 𝒟 = d + d̃ with d̃ = −π♯d. All hold for ANY bivector
    (no [π,π] declaration in the engine)."""

    def test_symmetric_part_form(self, setup):
        reg, f, U, V, W, Y, om, et, mu = setup
        P = poisson_structure()
        chain = prove_poisson_double_symmetric_part_form(
            P, U, om, V, et, [Y], registry=reg
        ).require()
        assert chain.steps

    def test_symmetric_part_vec(self, setup):
        reg, f, U, V, W, Y, om, et, mu = setup
        (ga,) = forms("γp", degree=1)
        P = poisson_structure()
        chain = prove_poisson_double_symmetric_part_vec(
            P, U, om, V, et, ga, registry=reg
        ).require()
        assert chain.steps

    def test_right_leibniz_form(self, setup):
        reg, f, U, V, W, Y, om, et, mu = setup
        P = poisson_structure()
        chain = prove_poisson_double_right_leibniz_form(
            P, U, om, V, et, f, [Y], registry=reg
        ).require()
        assert chain.steps

    def test_right_leibniz_vec(self, setup):
        """Needed the interior vector-slot linearity rule
        (ι_{f·V}(dω) = f·ι_V(dω)) — the 6.D residual that taught
        InteriorVectorLinearityDefinition."""
        reg, f, U, V, W, Y, om, et, mu = setup
        (ga,) = forms("γp", degree=1)
        P = poisson_structure()
        chain = prove_poisson_double_right_leibniz_vec(
            P, U, om, V, et, f, ga, registry=reg
        ).require()
        assert chain.steps

    def test_anchor_is_sum_of_anchors(self, setup):
        from jacopy.algebra.derivation import Act
        from jacopy.packages.poisson.core import SharpVF
        from jacopy.packages.drinfeld.double import (
            poisson_double_anchor_action,
        )

        reg, f, U, V, W, Y, om, et, mu = setup
        P = poisson_structure()
        assert poisson_double_anchor_action(P, U, om, f) == Sum(
            Act(U, f), Act(SharpVF(P.pi, om), f)
        )


class TestNambuDoubleTheorems:
    """Phase 6.D-devam: the Nambu double on TM ⊕ Λᵖ T*M [App D] —
    anchor ρ(U+ω) = U + Πω DD (D.4), the DD (D.1)-(D.3) linearity-anomaly
    cancellation inside right-Leibniz, and the symmetric part with
    the g_Z contribution (the Z-side bracket is Leibniz for p ≥ 2).
    All declaration-free (any (p+1)-vector). p = 2 in-suite; p = 3
    verified offline (27/92/45/126 steps)."""

    def _setup(self, p):
        from jacopy.packages.poisson.nambu import nambu_structure

        reg = PropertyRegistry()
        f, h = functions("f h", registry=reg)
        U, V = vector_fields("U V")
        om, et = forms("ωn ηn", degree=p)
        slots = list(
            vector_fields(" ".join(f"Yn{i}" for i in range(1, p + 1)))
        )
        return reg, f, h, U, V, om, et, slots, nambu_structure(p=p)

    def test_p2_symmetric_part_vec(self):
        from jacopy.packages.drinfeld.double import (
            prove_nambu_double_symmetric_part_vec,
        )

        reg, f, h, U, V, om, et, slots, N = self._setup(2)
        chain = prove_nambu_double_symmetric_part_vec(
            N, U, om, V, et, h, registry=reg
        ).require()
        assert chain.steps

    def test_p2_symmetric_part_form(self):
        from jacopy.packages.drinfeld.double import (
            prove_nambu_double_symmetric_part_form,
        )

        reg, f, h, U, V, om, et, slots, N = self._setup(2)
        chain = prove_nambu_double_symmetric_part_form(
            N, U, om, V, et, slots, registry=reg
        ).require()
        assert chain.steps

    def test_p2_right_leibniz_vec(self):
        from jacopy.packages.drinfeld.double import (
            prove_nambu_double_right_leibniz_vec,
        )

        reg, f, h, U, V, om, et, slots, N = self._setup(2)
        chain = prove_nambu_double_right_leibniz_vec(
            N, U, om, V, et, f, h, registry=reg
        ).require()
        assert chain.steps

    def test_p2_right_leibniz_form(self):
        from jacopy.packages.drinfeld.double import (
            prove_nambu_double_right_leibniz_form,
        )

        reg, f, h, U, V, om, et, slots, N = self._setup(2)
        chain = prove_nambu_double_right_leibniz_form(
            N, U, om, V, et, f, slots, registry=reg
        ).require()
        assert chain.steps

    def test_p1_gz_vanishes_by_alternation(self):
        """p = 1 consistency: the SAME symmetric-part statement with
        the g_Z term closes — g_Z(ω,η) = ι_{Πω}η + ι_{Πη}ω dies by
        alternation of Π, recovering the Poisson double's d⟨,⟩₊."""
        from jacopy.packages.drinfeld.double import (
            prove_nambu_double_symmetric_part_form,
        )

        reg, f, h, U, V, om, et, slots, N = self._setup(1)
        chain = prove_nambu_double_symmetric_part_form(
            N, U, om, V, et, slots, registry=reg
        ).require()
        assert chain.steps
