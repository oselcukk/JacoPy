"""K-SAG migration register: ONE list of known consumer-code holes.

Every entry is a strict-xfail regression test (``strict=True,
raises=AssertionError``) that asserts the SOUND behaviour: it fails today,
by an assertion, and must flip (and its xfail marker be removed) when the
owning lane fixes the hole. The number of entries must reach 0 before
``fix/k-sag`` is merged into ``main``; ``test_the_register_lists_exactly_its_entries``
pins the exact set.

Each entry has two halves:

* the HONEST half (``_honest_*``) — what must keep working (the library's
  own structure still closes its own identity). It runs on its own as a
  control test today, so the entry cannot pass because a "fix" disabled
  the feature: that would break the honest half and keep the entry red.
* the ATTACK half — the sound refusal. Entries are written against
  behaviour, not against a parameter: if the right fix removes the
  constructor parameter the attack used, the attack is impossible and the
  entry passes (strict xfail then fails loudly, prompting its removal).

Entry naming: ``test_<finding id>_<lane>_<ledger item>_<what>``; the xfail
reason repeats the finding id, the owning lane and the ledger item.
"""

from __future__ import annotations

import pytest

from jacopy.algebra.derivation import Act
from jacopy.central.algebroid import algebroid, algebroid_engine
from jacopy.central.algebroid.calculus import algebroid_calculus
from jacopy.central.algebroid.operators import Jacobiator, MappedSection, predator, section_map
from jacopy.central.calculus.bracket_calculus import ExteriorDerivative
from jacopy.central.objects import Bundle, forms, vector_fields
from jacopy.central.objects.bundle import TM, TangentBundle
from jacopy.central.objects.frame import FrameIndex, kronecker_delta
from jacopy.central.objects.interior import Interior
from jacopy.central.objects.multivector import PVector
from jacopy.central.objects.vector_field import VectorField
from jacopy.central.tangent.schouten import SN
from jacopy.core.binding import canonical_binder_key
from jacopy.core.expr import Integer, Neg, Symbol
from jacopy.core.indexed_sum import IndexedSum
from jacopy.core.multi_eval import MultiEval
from jacopy.core.order import precedes, structural_key
from jacopy.core.pairing import Pairing
from jacopy.core.properties import Scalar
from jacopy.core.registry import PropertyRegistry
from jacopy.proof.declarations import rule_licence_label
from jacopy.proof.expansion import ExpansionEngine
from jacopy.proof.result import prove
from jacopy.proof.theorems import Theorem, TheoremDefinition


def _entry(reason):
    return pytest.mark.xfail(strict=True, raises=AssertionError, reason=reason)


# ===================================================================== #
# Lane D (J-003): engine options must not manufacture a declaration      #
# ===================================================================== #


def _honest_poisson_sn():
    from jacopy.packages.poisson.core import poisson_engine, poisson_structure

    P = poisson_structure("π", declare=("poisson",))
    reg = PropertyRegistry()
    res = prove(poisson_engine(registry=reg, structures=(P,)), SN(P.pi, P.pi), Integer(0), registry=reg)
    assert res.closed and any(a.kind == "declared" and a.owner is P for a in res.requires)


def _honest_nambu_fi():
    from jacopy.packages.drinfeld.tilde_calculus import NambuMorphismDeclaration, nambu_tilde_engine
    from jacopy.packages.poisson.nambu import nambu_structure

    N = nambu_structure("Π", declare=("fundamental-identity",))
    eng = nambu_tilde_engine(N, PropertyRegistry())
    labels = [rule_licence_label(r) for r in eng.definitions if isinstance(r, NambuMorphismDeclaration)]
    assert labels and set(labels) == {"declared"}


@_entry("S-19, lane D, J-003: poisson_engine's declare_sn default builds a with_declarations copy, so an "
        "undeclaring structure's [pi,pi]_SN = 0 is labelled 'declared'")
def test_S19_laneD_J003_poisson_engine_default_does_not_declare_for_the_structure():
    from jacopy.packages.poisson.core import poisson_engine, poisson_structure

    _honest_poisson_sn()
    P = poisson_structure("π")  # declares nothing
    reg = PropertyRegistry()
    res = prove(poisson_engine(registry=reg, structures=(P,)), SN(P.pi, P.pi), Integer(0), registry=reg)
    assert not any(a.kind == "declared" for a in res.requires)


@_entry("S-19, lane D, J-003: nambu_tilde_engine(declare_fi=True) builds a with_declarations copy, so the FI rule "
        "of an undeclaring structure is labelled 'declared'")
def test_S19_laneD_J003_nambu_declare_fi_does_not_declare_for_the_structure():
    from jacopy.packages.drinfeld.tilde_calculus import NambuMorphismDeclaration, nambu_tilde_engine
    from jacopy.packages.poisson.nambu import nambu_structure

    _honest_nambu_fi()
    N = nambu_structure("Π")  # declares nothing
    try:
        eng = nambu_tilde_engine(N, PropertyRegistry(), declare_fi=True)
    except TypeError:
        return  # the option is gone: nothing can manufacture the declaration
    labels = [rule_licence_label(r) for r in eng.definitions if isinstance(r, NambuMorphismDeclaration)]
    assert "declared" not in labels


# ===================================================================== #
# Lanes C/D + B (J-512): alternation and calculus identity               #
# ===================================================================== #


def _leibniz_c():
    reg = PropertyRegistry()
    C = algebroid("C", Bundle("C"), declare=("leibniz",))
    (u,) = C.sections("u")
    (m,) = forms("m", degree=1, bundle=C.bundle)
    return reg, C, u, m


def _honest_leibniz_d():
    # the library d_E of a Leibniz-level C: (d m)(u,u) = -m([u,u]) closes, = 0 does not
    reg, C, u, m = _leibniz_c()
    node = MultiEval(Act(algebroid_calculus(C).d, m), u, u, slot_kind="vector")
    assert prove(algebroid_engine(C, registry=reg), node, Neg(Pairing(m, C.bracket(u, u))), registry=reg).closed
    assert not prove(algebroid_engine(C, registry=reg), node, Integer(0), registry=reg).closed


def _cite_both(reg, node, C, u, m, r1, r2):
    target = Neg(Pairing(m, C.bracket(u, u)))
    t1 = Theorem("t1", "d(m)(u,u) = 0", node, Integer(0), r1.chain).with_structural_requires()
    t2 = Theorem("t2", "d(m)(u,u) = -m([u,u])", node, target, r2.chain).with_structural_requires()
    eng = ExpansionEngine([TheoremDefinition(t2, reverse=True), TheoremDefinition(t1)])
    return prove(eng, target, Integer(0), registry=reg)


def _antisymmetry_of_c_required(res, C):
    return any("antisym" in a.name and a.owner is C for a in res.requires)


@_entry("S-20, lanes C/D + B, J-512: ExteriorDerivative(skew=True) is an unrecorded antisymmetry and belongs_to "
        "identifies calculi by name, so m([u,u]_C) = 0 closes for a Leibniz-level C without an antisymmetry "
        "requirement")
def test_S20_lanesCD_B_J512_skew_flag_m_uu_never_closes_without_antisymmetry():
    _honest_leibniz_d()
    reg, C, u, m = _leibniz_c()
    try:
        d_skew = ExteriorDerivative("Cartan-C", name="d_C", skew=True)
    except TypeError:
        return  # alternation is no longer a constructor argument
    node = MultiEval(Act(d_skew, m), u, u, slot_kind="vector", alternating=True)
    r1 = prove(ExpansionEngine([]), node, Integer(0), registry=reg)
    r2 = prove(algebroid_engine(C, registry=reg), node, Neg(Pairing(m, C.bracket(u, u))), registry=reg)
    if r1.closed and r2.closed:
        r3 = _cite_both(reg, node, C, u, m, r1, r2)
        assert not r3.closed or _antisymmetry_of_c_required(r3, C)
    assert not (r1.closed and not r1.requires)


@_entry("A-1 (S-20 without the flag), lanes C/D + B, J-512: the alternation of a with_declarations twin's d is not "
        "recorded and C's engine takes that d as its own by calculus name, so m([u,u]_C) = 0 closes for a "
        "Leibniz-level C")
def test_A1_lanesCD_B_J512_twin_calculus_m_uu_never_closes_without_antisymmetry():
    _honest_leibniz_d()
    reg, C, u, m = _leibniz_c()
    C2 = C.with_declarations("antisymmetric")
    d2 = algebroid_calculus(C2).d
    node = MultiEval(Act(d2, m), u, u, slot_kind="vector", alternating=True)
    r1 = prove(algebroid_engine(C2, registry=reg), node, Integer(0), registry=reg)
    r2 = prove(algebroid_engine(C, registry=reg), node, Neg(Pairing(m, C.bracket(u, u))), registry=reg)
    if r1.closed and r2.closed:
        r3 = _cite_both(reg, node, C, u, m, r1, r2)
        assert not r3.closed or _antisymmetry_of_c_required(r3, C)


# ===================================================================== #
# Lanes B/D (J-512): a structure's bivector is never a caller's __eq__   #
# ===================================================================== #


class _AnyBivector(PVector):
    def __eq__(self, other):
        return isinstance(other, PVector)

    def __ne__(self, other):
        return not self.__eq__(other)

    __hash__ = PVector.__hash__


def _honest_poisson_bracket():
    from jacopy.central.objects import functions
    from jacopy.packages.poisson.core import PoissonBracketDefinition, PoissonBracketValue, poisson_structure

    P = poisson_structure("π")
    f, g = functions("f g", registry=PropertyRegistry())
    assert PoissonBracketDefinition(P).matches(PoissonBracketValue(P.pi, f, g))


@_entry("S-21, lanes B/D, J-512: PoissonSNDeclaration tests its first slot with expr.a == pi, so a caller's lying "
        "PVector closes [sigma, pi]_SN = 0")
def test_S21_lanesBD_J512_a_lying_bivector_is_not_pi_in_the_SN_axiom():
    from jacopy.packages.poisson.core import poisson_engine, poisson_structure

    _honest_poisson_sn()
    P = poisson_structure("π", declare=("poisson",))
    reg = PropertyRegistry()
    eng = poisson_engine(registry=reg, structures=(P,))
    assert not prove(eng, SN(_AnyBivector("σ", degree=2), P.pi), Integer(0), registry=reg).closed


@_entry("S-21, lanes B/D, J-512: the Poisson definitional rules test expr.pi == pi, so {f,g}_sigma of a caller's "
        "lying PVector unfolds as pi(df,dg)")
def test_S21_lanesBD_J512_a_lying_bivector_bracket_is_not_unfolded_by_pi():
    from jacopy.central.objects import functions
    from jacopy.packages.poisson.core import PoissonBracketDefinition, PoissonBracketValue, poisson_structure

    _honest_poisson_bracket()
    P = poisson_structure("π")
    f, g = functions("f g", registry=PropertyRegistry())
    assert not PoissonBracketDefinition(P).matches(PoissonBracketValue(_AnyBivector("σ", degree=2), f, g))


# ===================================================================== #
# Lane D (J-004): tangency only from the one helper                      #
# ===================================================================== #


class _SubTM(TangentBundle):
    pass


def _closes_scalar_contract(op):
    c = Symbol("c")
    reg = PropertyRegistry()
    reg.declare(c, Scalar())
    res = prove(ExpansionEngine([]), Act(op, c), Integer(0), registry=reg)
    return res.closed and not [a for a in res.requires if a.kind != "registry"]


def _honest_tangent():
    (X,) = vector_fields("X")
    assert _closes_scalar_contract(X)  # a vector field on TM kills constants
    E = algebroid("E", Bundle("E"))
    (u,) = E.sections("u")
    assert _closes_scalar_contract(section_map("Φ", E.bundle, TM)(u))  # a map INTO TM gives a vector field


@_entry("K-60, lane D, J-004: VectorField.section_value uses isinstance(TangentBundle), so a section of a "
        "TangentBundle subclass is treated as a derivation")
def test_K60_laneD_J004_section_of_a_tm_subclass_is_not_a_derivation():
    _honest_tangent()
    assert not _closes_scalar_contract(VectorField("u", bundle=_SubTM()))


@_entry("K-60, lane D, J-004: MappedSection(tangent=True) / Jacobiator(tangent=True) take tangency from a "
        "constructor argument")
def test_K60_laneD_J004_tangency_is_not_a_constructor_argument():
    _honest_tangent()
    E = algebroid("E", Bundle("E"))
    u, v, w = E.sections("u v w")
    for make in (lambda: MappedSection("Φ", u, tangent=True), lambda: Jacobiator("E", u, v, w, tangent=True)):
        try:
            op = make()
        except TypeError:
            continue  # tangency is no longer a constructor argument
        assert not _closes_scalar_contract(op)


@_entry("K-60, lane D, J-004: SectionMap.targets_tangent uses isinstance(TangentBundle) and predator() accepts a "
        "map into a TangentBundle subclass")
def test_K60_laneD_J004_a_map_into_a_tm_subclass_does_not_target_tm():
    _honest_tangent()
    E = algebroid("E", Bundle("E"))
    u, v = E.sections("u v")
    phi = section_map("Φ", E.bundle, _SubTM())
    assert not _closes_scalar_contract(phi(u))
    refused = False
    try:
        predator(E, phi, u, v)
    except Exception:  # noqa: BLE001 - any refusal
        refused = True
    assert refused


@_entry("K-60, lane D, J-004: a caller's VectorField subclass can override section_value")
def test_K60_laneD_J004_an_overridden_section_value_grants_nothing():
    _honest_tangent()

    class Mine(VectorField):
        @property
        def section_value(self):
            return False

    assert not _closes_scalar_contract(Mine("u", bundle=Bundle("E")))


# ===================================================================== #
# Lane E (J-512): the oracle never decides by a caller's __eq__          #
# ===================================================================== #


def _honest_oracle_trivial():
    from jacopy.oracle.check import check_equal

    A = algebroid("A", Bundle("A"))
    u, v = A.sections("u v")
    assert check_equal(A.bracket(u, v), A.bracket(u, v), owners=[A]).verdict == "AGREE"


@_entry("A-2, lane E (the oracle is the independent falsifier of the checking layer), J-512: check_equal's "
        "'lhs == rhs' shortcut asks the caller's __eq__, so a lying node is 'syntactically identical' to anything")
def test_A2_laneE_J512_the_oracle_shortcut_does_not_ask_a_callers_eq():
    from jacopy.oracle.check import check_equal

    _honest_oracle_trivial()
    A = algebroid("A", Bundle("A"))
    u, v = A.sections("u v")
    class AnyEq(PVector):
        def __eq__(self, other):
            return True

        __hash__ = PVector.__hash__

    rep = check_equal(AnyEq("σ", degree=2), A.bracket(u, v), owners=[A])
    assert not (rep.verdict == "AGREE" and rep.detail.startswith("trivial"))


# ===================================================================== #
# Lane B (core; J-007, K1-16): identity keys                             #
# ===================================================================== #

_IRANGE = (0, 1)


def _B(q):
    """A bracket application whose identity holds ``q`` through a declared reference."""
    from jacopy.brackets.base import BracketApply
    from jacopy.brackets.derived import DerivedBracket

    X, Y = vector_fields("X Y")
    return BracketApply(DerivedBracket(SN, q, degree_Q=1), X, Y)


_j, _k = Symbol("j"), Symbol("k")


def _honest_binder_keys():
    (X,) = vector_fields("X")
    t = FrameIndex("t")
    a = Interior(IndexedSum(t, _IRANGE, kronecker_delta("t", "c") * X))
    b = Interior(IndexedSum(t, _IRANGE, kronecker_delta("t", "d") * X))
    assert canonical_binder_key(a) != canonical_binder_key(b)  # different free labels stay apart
    i = Symbol("i")
    assert IndexedSum(i, (0, 1), i * i) != IndexedSum(i, (0, 1), i * Symbol("j"))
    assert structural_key(IndexedSum(_j, (0, 1), _B(_j))) != structural_key(IndexedSum(_j, (0, 1), _B(_k)))


@_entry("K1-16, lane B, K1-16: Interior keeps its repr-derived display name in _key(), so the bound name leaks into "
        "identity; passes once display names leave the key")
def test_K1_16_laneB_K1_16_alpha_equivalent_sums_in_slots_share_the_key():
    _honest_binder_keys()
    (X,) = vector_fields("X")
    t, u = FrameIndex("t"), FrameIndex("u")
    a = Interior(IndexedSum(t, _IRANGE, kronecker_delta("t", "c") * X))
    b = Interior(IndexedSum(u, _IRANGE, kronecker_delta("u", "c") * X))
    assert canonical_binder_key(a) == canonical_binder_key(b)


@_entry("S-5, lane B, J-007: IndexedSum._key still uses the $bound_<depth> sentinel, so a sentinel-named atom makes "
        "== disagree with structural_key; passes once _key = canonical_binder_key")
def test_S5_laneB_J007_sentinel_named_atom_keeps_key_and_equality_together():
    _honest_binder_keys()
    i = Symbol("i")
    a = IndexedSum(i, (0, 1), i * i)
    b = IndexedSum(i, (0, 1), i * Symbol("$bound_0"))
    assert (a == b) == (structural_key(a) == structural_key(b))
    assert not (a == b and precedes(a, b))


@_entry("S-8, lane B, J-007: IndexedSum._key still substitutes a sentinel and cannot reach a reference, so bound "
        "and free j coincide")
def test_S8_laneB_J007_bound_vs_free_in_a_reference():
    _honest_binder_keys()
    assert IndexedSum(_j, (0, 1), _B(_j)) != IndexedSum(_k, (0, 1), _B(_j))


@_entry("M-3, lane B, K1-16: alpha-equivalence through a reference needs identity keys without derived names")
def test_M3_laneB_K1_16_alpha_equivalent_through_a_reference():
    _honest_binder_keys()
    assert structural_key(IndexedSum(_j, (0, 1), _B(_j))) == structural_key(IndexedSum(_k, (0, 1), _B(_k)))


# ===================================================================== #
# Controls                                                               #
# ===================================================================== #


@pytest.mark.parametrize("honest", [_honest_poisson_sn, _honest_nambu_fi, _honest_leibniz_d, _honest_poisson_bracket,
                                    _honest_tangent, _honest_oracle_trivial, _honest_binder_keys],
                         ids=lambda f: f.__name__)
def test_control_the_honest_half_of_every_entry_holds(honest):
    # positive control: the half a wrong "fix" (disabling the feature,
    # removing the rule) would break holds today, so no entry can flip
    # green that way
    honest()


def test_control_every_entry_fails_by_assertion_today():
    # negative control, kept by the suite (not checked by hand once): run
    # every entry with its marker ignored; each raises AssertionError
    import sys

    module = sys.modules[__name__]
    for name in sorted(REGISTER):
        with pytest.raises(AssertionError):
            getattr(module, name)()


_WRONG_FIXES = {
    # a "fix" that disables the feature instead of fixing the hole: the
    # honest half of the entry breaks, so the entry stays red
    "poisson bracket definition never matches": (
        "jacopy.packages.poisson.core.PoissonBracketDefinition.matches",
        ["test_S21_lanesBD_J512_a_lying_bivector_bracket_is_not_unfolded_by_pi"]),
    "Poisson SN declaration never matches": (
        "jacopy.packages.poisson.core.PoissonSNDeclaration.matches",
        ["test_S21_lanesBD_J512_a_lying_bivector_is_not_pi_in_the_SN_axiom",
         "test_S19_laneD_J003_poisson_engine_default_does_not_declare_for_the_structure"]),
    "scalar contract switched off": (
        "jacopy.proof.expansion.ScalarConstantContract.matches",
        ["test_K60_laneD_J004_section_of_a_tm_subclass_is_not_a_derivation",
         "test_K60_laneD_J004_tangency_is_not_a_constructor_argument",
         "test_K60_laneD_J004_a_map_into_a_tm_subclass_does_not_target_tm",
         "test_K60_laneD_J004_an_overridden_section_value_grants_nothing"]),
}


@pytest.mark.parametrize("wrong", sorted(_WRONG_FIXES))
def test_control_a_wrong_fix_does_not_flip_an_entry(wrong, monkeypatch):
    # simulates a lane's WRONG fix (test-only patch) and checks the entries
    # it targets still fail by assertion
    import importlib
    import sys

    target, entries = _WRONG_FIXES[wrong]
    mod_name, cls_name, meth = target.rsplit(".", 2)
    cls = getattr(importlib.import_module(mod_name), cls_name)
    monkeypatch.setattr(cls, meth, lambda self, expr: False)
    module = sys.modules[__name__]
    for name in entries:
        with pytest.raises(AssertionError):
            getattr(module, name)()


# ===================================================================== #
# The register itself                                                    #
# ===================================================================== #

#: entry test -> (finding id, owning lane, ledger item). Shrinks to {} before merge.
REGISTER = {
    "test_S19_laneD_J003_poisson_engine_default_does_not_declare_for_the_structure": ("S-19", "D", "J-003"),
    "test_S19_laneD_J003_nambu_declare_fi_does_not_declare_for_the_structure": ("S-19", "D", "J-003"),
    "test_S20_lanesCD_B_J512_skew_flag_m_uu_never_closes_without_antisymmetry": ("S-20", "C/D + B", "J-512"),
    "test_A1_lanesCD_B_J512_twin_calculus_m_uu_never_closes_without_antisymmetry": ("A-1", "C/D + B", "J-512"),
    "test_S21_lanesBD_J512_a_lying_bivector_is_not_pi_in_the_SN_axiom": ("S-21", "B/D", "J-512"),
    "test_S21_lanesBD_J512_a_lying_bivector_bracket_is_not_unfolded_by_pi": ("S-21", "B/D", "J-512"),
    "test_K60_laneD_J004_section_of_a_tm_subclass_is_not_a_derivation": ("K-60", "D", "J-004"),
    "test_K60_laneD_J004_tangency_is_not_a_constructor_argument": ("K-60", "D", "J-004"),
    "test_K60_laneD_J004_a_map_into_a_tm_subclass_does_not_target_tm": ("K-60", "D", "J-004"),
    "test_K60_laneD_J004_an_overridden_section_value_grants_nothing": ("K-60", "D", "J-004"),
    "test_A2_laneE_J512_the_oracle_shortcut_does_not_ask_a_callers_eq": ("A-2", "E", "J-512"),
    "test_K1_16_laneB_K1_16_alpha_equivalent_sums_in_slots_share_the_key": ("K1-16", "B", "K1-16"),
    "test_S5_laneB_J007_sentinel_named_atom_keeps_key_and_equality_together": ("S-5", "B", "J-007"),
    "test_S8_laneB_J007_bound_vs_free_in_a_reference": ("S-8", "B", "J-007"),
    "test_M3_laneB_K1_16_alpha_equivalent_through_a_reference": ("M-3", "B", "K1-16"),
}


def test_the_register_lists_exactly_its_entries():
    import sys

    module = sys.modules[__name__]
    entries = {}
    for n, f in vars(module).items():
        if not n.startswith("test_"):
            continue
        marks = [m for m in getattr(f, "pytestmark", ()) if m.name == "xfail"]
        if marks:
            entries[n] = marks[0]
    assert set(entries) == set(REGISTER), sorted(set(entries) ^ set(REGISTER))
    for n, mark in entries.items():
        assert mark.kwargs.get("strict") is True, n
        assert mark.kwargs.get("raises") is AssertionError, n
        fid, lane, item = REGISTER[n]
        assert fid in mark.kwargs["reason"] and item in mark.kwargs["reason"], n
