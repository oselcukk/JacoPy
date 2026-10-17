"""K-SAG migration register: ONE list of known consumer-code holes.

Every entry is a strict-xfail regression test that asserts the SOUND
behaviour: it fails today and must flip (and its xfail marker be removed)
when the owning lane fixes the hole. The count of xfail entries in this
file must reach 0 before ``fix/k-sag`` is merged into ``main``
(``test_the_register_lists_its_entries`` keeps the count visible).

Entry naming: ``test_<finding id>_<lane>_<ledger item>_<what>``; the xfail
reason repeats the finding id, the owning lane and the ledger item.
"""

from __future__ import annotations

import pytest

from jacopy.algebra.derivation import Act
from jacopy.central.algebroid import algebroid, algebroid_engine
from jacopy.central.algebroid.operators import Jacobiator, MappedSection, predator, section_map
from jacopy.central.calculus.bracket_calculus import ExteriorDerivative
from jacopy.central.objects import Bundle, Form, forms
from jacopy.central.objects.bundle import TangentBundle
from jacopy.central.objects.interior import Interior
from jacopy.central.objects.multivector import PVector
from jacopy.central.objects.vector_field import VectorField
from jacopy.central.tangent.schouten import SN
from jacopy.core.binding import canonical_binder_key
from jacopy.core.expr import Integer, Neg, Symbol
from jacopy.core.multi_eval import MultiEval
from jacopy.core.order import precedes, structural_key
from jacopy.core.pairing import Pairing
from jacopy.core.properties import Scalar
from jacopy.core.registry import PropertyRegistry
from jacopy.proof.declarations import rule_licence_label
from jacopy.proof.expansion import ExpansionEngine
from jacopy.proof.result import prove
from jacopy.proof.theorems import Theorem, TheoremDefinition

# --------------------------------------------------------------------- #
# Lane D (J-003): engine options must not manufacture a declaration      #
# --------------------------------------------------------------------- #


@pytest.mark.xfail(strict=True, reason="S-19, lane D, J-003: poisson_engine's declare_sn default builds a "
                   "with_declarations copy, so an undeclaring structure's [pi,pi]_SN = 0 is labelled 'declared'")
def test_S19_laneD_J003_poisson_engine_default_does_not_declare_for_the_structure():
    from jacopy.packages.poisson.core import poisson_engine, poisson_structure

    P = poisson_structure("π")  # declares nothing
    reg = PropertyRegistry()
    res = prove(poisson_engine(registry=reg, structures=(P,)), SN(P.pi, P.pi), Integer(0), registry=reg)
    assert not any(a.kind == "declared" for a in res.requires)


@pytest.mark.xfail(strict=True, reason="S-19, lane D, J-003: nambu_tilde_engine(declare_fi=True) builds a "
                   "with_declarations copy, so the FI rule of an undeclaring structure is labelled 'declared'")
def test_S19_laneD_J003_nambu_declare_fi_does_not_declare_for_the_structure():
    from jacopy.packages.drinfeld.tilde_calculus import NambuMorphismDeclaration, nambu_tilde_engine
    from jacopy.packages.poisson.nambu import nambu_structure

    N = nambu_structure("Π")  # declares nothing
    eng = nambu_tilde_engine(N, PropertyRegistry(), declare_fi=True)
    labels = [rule_licence_label(r) for r in eng.definitions if isinstance(r, NambuMorphismDeclaration)]
    assert labels and "declared" not in labels


# --------------------------------------------------------------------- #
# Lanes C/D + B: skew constructor flag and name-based calculus identity  #
# --------------------------------------------------------------------- #


@pytest.mark.xfail(strict=True, reason="S-20, lanes C/D + B, J-512: ExteriorDerivative(skew=True) is an "
                   "unrecorded antisymmetry and belongs_to identifies calculi by name, so m([u,u]_C) = 0 closes "
                   "for a Leibniz-level C without an antisymmetry requirement")
def test_S20_lanesCD_B_J512_leibniz_level_m_uu_never_closes_without_antisymmetry():
    reg = PropertyRegistry()
    C = algebroid("C", Bundle("C"), declare=("leibniz",))
    (u,) = C.sections("u")
    (m,) = forms("m", degree=1, bundle=C.bundle)
    d_skew = ExteriorDerivative("Cartan-C", name="d_C", skew=True)
    node = MultiEval(Act(d_skew, m), u, u, slot_kind="vector", alternating=True)
    r1 = prove(ExpansionEngine([]), node, Integer(0), registry=reg)
    r2 = prove(algebroid_engine(C, registry=reg), node, Neg(Pairing(m, C.bracket(u, u))), registry=reg)
    closed = []
    if r1.closed and r2.closed:
        t1 = Theorem("t1", "d_C(m)(u,u) = 0", node, Integer(0), r1.chain).with_structural_requires()
        t2 = Theorem("t2", "d_C(m)(u,u) = -m([u,u])", node, Neg(Pairing(m, C.bracket(u, u))),
                     r2.chain).with_structural_requires()
        eng = ExpansionEngine([TheoremDefinition(t2, reverse=True), TheoremDefinition(t1)])
        r3 = prove(eng, Neg(Pairing(m, C.bracket(u, u))), Integer(0), registry=reg)
        closed.append(r3)
    for r in closed:
        assert not (r.closed and not any("antisym" in a.name for a in r.requires))
    # the alternation itself is not a free constructor fact
    assert not (r1.closed and not r1.requires)


# --------------------------------------------------------------------- #
# Lanes B/D (J-512): a structure's bivector is never a caller's __eq__   #
# --------------------------------------------------------------------- #


class _AnyBivector(PVector):
    def __eq__(self, other):
        return isinstance(other, PVector)

    def __ne__(self, other):
        return not self.__eq__(other)

    __hash__ = PVector.__hash__


@pytest.mark.xfail(strict=True, reason="S-21, lanes B/D, J-512: PoissonSNDeclaration tests its first slot with "
                   "expr.a == pi, so a caller's lying PVector closes [sigma, pi]_SN = 0")
def test_S21_lanesBD_J512_a_lying_bivector_is_not_pi_in_the_SN_axiom():
    from jacopy.packages.poisson.core import poisson_engine, poisson_structure

    P = poisson_structure("π", declare=("poisson",))
    reg = PropertyRegistry()
    eng = poisson_engine(registry=reg, structures=(P,), declare_sn=False)
    res = prove(eng, SN(_AnyBivector("σ", degree=2), P.pi), Integer(0), registry=reg)
    assert not res.closed


@pytest.mark.xfail(strict=True, reason="S-21, lanes B/D, J-512: the Poisson definitional rules test expr.pi == pi, "
                   "so {f,g}_sigma of a caller's lying PVector unfolds as pi(df,dg)")
def test_S21_lanesBD_J512_a_lying_bivector_bracket_is_not_unfolded_by_pi():
    from jacopy.central.objects import functions
    from jacopy.packages.poisson.core import PoissonBracketDefinition, PoissonBracketValue, poisson_structure

    P = poisson_structure("π")
    f, g = functions("f g", registry=PropertyRegistry())
    assert not PoissonBracketDefinition(P).matches(PoissonBracketValue(_AnyBivector("σ", degree=2), f, g))


# --------------------------------------------------------------------- #
# Lane D (J-004): tangency only from the one helper                      #
# --------------------------------------------------------------------- #


class _SubTM(TangentBundle):
    pass


def _closes_scalar_contract(op):
    c = Symbol("c")
    reg = PropertyRegistry()
    reg.declare(c, Scalar())
    res = prove(ExpansionEngine([]), Act(op, c), Integer(0), registry=reg)
    return res.closed and not [a for a in res.requires if a.kind != "registry"]


@pytest.mark.xfail(strict=True, reason="K-60, lane D, J-004: VectorField.section_value uses isinstance(TangentBundle), "
                   "so a section of a TangentBundle subclass is treated as a derivation")
def test_K60_laneD_J004_section_of_a_tm_subclass_is_not_a_derivation():
    assert not _closes_scalar_contract(VectorField("u", bundle=_SubTM()))


@pytest.mark.xfail(strict=True, reason="K-60, lane D, J-004: MappedSection(tangent=True) / Jacobiator(tangent=True) "
                   "take tangency from a constructor argument")
def test_K60_laneD_J004_tangency_is_not_a_constructor_argument():
    E = algebroid("E", Bundle("E"))
    u, v, w = E.sections("u v w")
    assert not _closes_scalar_contract(MappedSection("Φ", u, tangent=True))
    assert not _closes_scalar_contract(Jacobiator("E", u, v, w, tangent=True))


@pytest.mark.xfail(strict=True, reason="K-60, lane D, J-004: SectionMap.targets_tangent uses isinstance(TangentBundle) "
                   "and predator() accepts a map into a TangentBundle subclass")
def test_K60_laneD_J004_a_map_into_a_tm_subclass_does_not_target_tm():
    E = algebroid("E", Bundle("E"))
    u, v = E.sections("u v")
    phi = section_map("Φ", E.bundle, _SubTM())
    assert not phi.targets_tangent
    with pytest.raises(Exception):
        predator(E, phi, u, v)


@pytest.mark.xfail(strict=True, reason="K-60, lane D, J-004: a caller's VectorField subclass can override section_value")
def test_K60_laneD_J004_an_overridden_section_value_grants_nothing():
    class Mine(VectorField):
        @property
        def section_value(self):
            return False

    assert not _closes_scalar_contract(Mine("u", bundle=Bundle("E")))


# --------------------------------------------------------------------- #
# Lane B (core; J-007, K1-16): identity keys (moved from the contract    #
# tests; phase-dependent since phase 1)                                  #
# --------------------------------------------------------------------- #


@pytest.mark.xfail(strict=True, reason="K1-16, lane B, K1-16: Interior keeps its repr-derived display name in _key(), "
                   "so the bound name leaks into identity; passes once display names leave the key")
def test_K1_16_laneB_K1_16_alpha_equivalent_sums_in_slots_share_the_key():
    from jacopy.central.objects import vector_fields
    from jacopy.central.objects.frame import FrameIndex, kronecker_delta
    from jacopy.core.indexed_sum import IndexedSum

    (X,) = vector_fields("X")
    t, u = FrameIndex("t"), FrameIndex("u")
    irange = (0, 1)
    a = Interior(IndexedSum(t, irange, kronecker_delta("t", "c") * X))
    b = Interior(IndexedSum(u, irange, kronecker_delta("u", "c") * X))
    assert canonical_binder_key(a) == canonical_binder_key(b)


@pytest.mark.xfail(strict=True, reason="S-5, lane B, J-007: IndexedSum._key still uses the $bound_<depth> sentinel, so "
                   "a sentinel-named atom makes == disagree with structural_key; passes once _key = canonical_binder_key")
def test_S5_laneB_J007_sentinel_named_atom_keeps_key_and_equality_together():
    from jacopy.core.indexed_sum import IndexedSum

    i = Symbol("i")
    a = IndexedSum(i, (0, 1), i * i)
    b = IndexedSum(i, (0, 1), i * Symbol("$bound_0"))
    assert (a == b) == (structural_key(a) == structural_key(b))
    assert not (a == b and precedes(a, b))


def _B(q):
    """A bracket application whose identity holds ``q`` through a declared reference."""
    from jacopy.brackets.base import BracketApply
    from jacopy.brackets.derived import DerivedBracket
    from jacopy.central.objects import vector_fields

    X, Y = vector_fields("X Y")
    return BracketApply(DerivedBracket(SN, q, degree_Q=1), X, Y)


_j, _k = Symbol("j"), Symbol("k")


@pytest.mark.xfail(strict=True, reason="S-8, lane B, J-007: IndexedSum._key still substitutes a sentinel and cannot "
                   "reach a reference, so bound and free j coincide")
def test_S8_laneB_J007_bound_vs_free_in_a_reference():
    from jacopy.core.indexed_sum import IndexedSum

    assert IndexedSum(_j, (0, 1), _B(_j)) != IndexedSum(_k, (0, 1), _B(_j))


@pytest.mark.xfail(strict=True, reason="M-3, lane B, K1-16: alpha-equivalence through a reference needs identity "
                   "keys without derived names")
def test_M3_laneB_K1_16_alpha_equivalent_through_a_reference():
    from jacopy.core.indexed_sum import IndexedSum

    assert structural_key(IndexedSum(_j, (0, 1), _B(_j))) == structural_key(IndexedSum(_k, (0, 1), _B(_k)))


# --------------------------------------------------------------------- #
# The register itself                                                    #
# --------------------------------------------------------------------- #

#: finding id -> (owning lane, ledger item). Shrinks to {} before merge.
REGISTER = {
    "S-19 poisson_engine default": ("D", "J-003"),
    "S-19 nambu declare_fi": ("D", "J-003"),
    "S-20 skew flag + name-based calculus identity": ("C/D + B", "J-512"),
    "S-21 SN axiom first slot": ("B/D", "J-512"),
    "S-21 Poisson bracket definition": ("B/D", "J-512"),
    "K-60 section of a TM subclass": ("D", "J-004"),
    "K-60 tangent= constructor argument": ("D", "J-004"),
    "K-60 map into a TM subclass": ("D", "J-004"),
    "K-60 overridden section_value": ("D", "J-004"),
    "K1-16 alpha-equivalent sums in slots": ("B", "K1-16"),
    "S-5 sentinel-named atom": ("B", "J-007"),
    "S-8 bound vs free in a reference": ("B", "J-007"),
    "M-3 alpha-equivalence through a reference": ("B", "K1-16"),
}


def test_the_register_lists_its_entries():
    import sys

    module = sys.modules[__name__]
    entries = [n for n, f in vars(module).items() if n.startswith("test_") and any(
        m.name == "xfail" for m in getattr(f, "pytestmark", ()))]
    assert len(entries) == len(REGISTER), (sorted(entries), sorted(REGISTER))
