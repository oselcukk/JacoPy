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
* the ATTACK half — the sound refusal, asserted on BEHAVIOUR (a verdict,
  a label, a status), never on a display text. There is no escape for a
  removed parameter: if a fix removes or renames the constructor option
  an entry uses, the entry crashes with that TypeError, which is not the
  pinned AssertionError, so the suite FAILS loudly and the entry must be
  rewritten against the new spelling — a renamed option that still
  manufactures the declaration can never pass silently.

The honest halves exercise the very features a wrong fix would switch
off (alternation inherited by a skew d / an interior product, alternating
atoms, structural equality of index sums, the oracle's AGREE on equal
sides), and ``test_control_a_wrong_fix_does_not_flip_an_entry`` simulates
the wrong fixes the gates found (RG1-RG3, W1-W7, W9-W17) and requires every
targeted entry to stay red. (W8 — honouring ``skew`` only for the Cartan
calculus — is not listed: it may well be a RIGHT fix of S-20 / A-1.)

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
from jacopy.core.expr import Integer, Neg, Product, Sum, Symbol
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


#: the two classes of a register entry: a SOUNDNESS hole (a wrong verdict or a
#: missing requirement the library can produce today) or a COMPLETENESS gap (a
#: true identity that does not close); the class is machine-readable on the
#: entry (``register_class``) and pinned by ``test_the_register_lists_exactly_its_entries``
ENTRY_CLASSES = ("soundness", "completeness")


def _entry(reason, *, kind):
    if kind not in ENTRY_CLASSES:
        raise ValueError(f"a register entry is one of {ENTRY_CLASSES}, got {kind!r}")
    mark = pytest.mark.xfail(strict=True, raises=AssertionError, reason=reason)

    def entry(test):
        test = mark(test)
        test.register_class = kind
        return test

    return entry


# ===================================================================== #
# Lane D (J-003): engine options must not manufacture a declaration      #
# ===================================================================== #


def _honest_poisson_sn():
    from jacopy.packages.poisson.core import poisson_engine, poisson_structure

    P = poisson_structure("π", declare=("poisson",))
    reg = PropertyRegistry()
    res = prove(SN(P.pi, P.pi), Integer(0), engine=poisson_engine(registry=reg, structures=(P,)), registry=reg)
    assert res.closed and any(a.kind == "declared" and a.owner is P for a in res.requires)


def _honest_nambu_fi():
    from jacopy.packages.drinfeld.tilde_calculus import NambuMorphismDeclaration, nambu_tilde_engine
    from jacopy.packages.poisson.nambu import nambu_structure

    N = nambu_structure("Π", declare=("fundamental-identity",))
    eng = nambu_tilde_engine(N, PropertyRegistry())
    labels = [rule_licence_label(r) for r in eng.definitions if isinstance(r, NambuMorphismDeclaration)]
    assert labels and set(labels) == {"declared"}


@_entry("S-19, lane D, J-003: poisson_engine's declare_sn default builds a with_declarations copy, so an "
        "undeclaring structure's [pi,pi]_SN = 0 is labelled 'declared'",
        kind="soundness")
def test_S19_laneD_J003_poisson_engine_default_does_not_declare_for_the_structure():
    from jacopy.packages.poisson.core import poisson_engine, poisson_structure

    _honest_poisson_sn()
    P = poisson_structure("π")  # declares nothing
    reg = PropertyRegistry()
    res = prove(SN(P.pi, P.pi), Integer(0), engine=poisson_engine(registry=reg, structures=(P,)), registry=reg)
    assert not any(a.kind == "declared" for a in res.requires)


@_entry("S-19, lane D, J-003: nambu_tilde_engine(declare_fi=True) builds a with_declarations copy, so the FI rule "
        "of an undeclaring structure is labelled 'declared'",
        kind="soundness")
def test_S19_laneD_J003_nambu_declare_fi_does_not_declare_for_the_structure():
    from jacopy.packages.drinfeld.tilde_calculus import NambuMorphismDeclaration, nambu_tilde_engine
    from jacopy.packages.poisson.nambu import nambu_structure

    _honest_nambu_fi()
    N = nambu_structure("Π")  # declares nothing
    eng = nambu_tilde_engine(N, PropertyRegistry(), declare_fi=True)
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


def _honest_alternation():
    # the alternation features a wrong "fix" of S-20 / A-1 would switch off:
    # an alternating atom, an interior product and the d of a SKEW calculus
    # inherit alternation on TM — each value vanishes on a repeated slot
    from jacopy.central.tangent.exterior import CARTAN_TM

    (w,) = forms("w", degree=2)
    (w3,) = forms("w3", degree=3)
    (a,) = forms("a", degree=1)
    X, Y = vector_fields("X Y")
    for head in (w, Act(Interior(X), w3), Act(CARTAN_TM.d, a)):
        node = MultiEval(head, Y, Y, slot_kind="vector", alternating=True)
        assert prove(node, Integer(0), engine=ExpansionEngine([])).closed, head


def _honest_leibniz_d():
    # the library d_E of a Leibniz-level C: (d m)(u,u) = -m([u,u]) closes, = 0 does not;
    # and the alternation features hold
    _honest_alternation()
    reg, C, u, m = _leibniz_c()
    node = MultiEval(Act(algebroid_calculus(C).d, m), u, u, slot_kind="vector")
    assert prove(node, Neg(Pairing(m, C.bracket(u, u))), engine=algebroid_engine(C, registry=reg), registry=reg).closed
    assert not prove(node, Integer(0), engine=algebroid_engine(C, registry=reg), registry=reg).closed


def _cite_both(reg, node, C, u, m, r1, r2):
    target = Neg(Pairing(m, C.bracket(u, u)))
    t1 = Theorem("t1", "d(m)(u,u) = 0", node, Integer(0), r1.chain).with_structural_requires(reg)
    t2 = Theorem("t2", "d(m)(u,u) = -m([u,u])", node, target, r2.chain).with_structural_requires(reg)
    eng = ExpansionEngine([TheoremDefinition(t2, reverse=True), TheoremDefinition(t1)])
    return prove(target, Integer(0), engine=eng, registry=reg)


def _rests_on_antisymmetry_of(res, structure):
    # BEHAVIOUR, not display text: a requirement licensed by the
    # antisymmetry rule (its sealed key) of THAT structure, or a structure
    # record of it that declares antisymmetry
    from jacopy.core.trust import key_of, structure_declares

    for a in res.requires:
        if a.owner is not structure:
            continue
        key = key_of(a)
        if isinstance(key, tuple) and key and key[0] == "AntisymmetryDeclaration":
            return True
        if a.kind == "structure" and structure_declares(structure, "antisymmetric"):
            return True
    return False


def _antisymmetry_of_c_required(res, C):
    return _rests_on_antisymmetry_of(res, C)


# S-20 / A-1 (lanes C/D + B, J-512) — the SOUNDNESS half closed by phase 2.5 round 2 lane T: a bare
# ``skew=True`` flag is the caller's recorded assumption (ExteriorDerivative.alternating_values asks the
# calculus' skew_source), and belongs_to tells a same-named calculus' d apart by its alternation, so C's
# engine no longer takes a skew twin's d as its own. The COMPLETENESS half stays below as an entry.
def test_S20_lanesCD_B_J512_skew_flag_m_uu_never_closes_without_antisymmetry():
    _honest_leibniz_d()
    reg, C, u, m = _leibniz_c()
    d_skew = ExteriorDerivative("Cartan-C", name="d_C", skew=True)
    node = MultiEval(Act(d_skew, m), u, u, slot_kind="vector", alternating=True)
    r1 = prove(node, Integer(0), engine=ExpansionEngine([]), registry=reg)
    r2 = prove(node, Neg(Pairing(m, C.bracket(u, u))), engine=algebroid_engine(C, registry=reg), registry=reg)
    if r1.closed and r2.closed:
        r3 = _cite_both(reg, node, C, u, m, r1, r2)
        assert not r3.closed or _antisymmetry_of_c_required(r3, C)
    assert not (r1.closed and not r1.requires)
    if r1.closed:
        assert any("skew=True" in a.name for a in r1.requires), [a.name for a in r1.requires]


def test_A1_lanesCD_B_J512_twin_calculus_m_uu_never_closes_without_antisymmetry():
    _honest_leibniz_d()
    reg, C, u, m = _leibniz_c()
    C2 = C.with_declarations("antisymmetric")
    d2 = algebroid_calculus(C2).d
    node = MultiEval(Act(d2, m), u, u, slot_kind="vector", alternating=True)
    r1 = prove(node, Integer(0), engine=algebroid_engine(C2, registry=reg), registry=reg)
    r2 = prove(node, Neg(Pairing(m, C.bracket(u, u))), engine=algebroid_engine(C, registry=reg), registry=reg)
    # C2 IS antisymmetric: its own (d m)(u,u) = 0 must close (and say why)
    assert r1.closed and _rests_on_antisymmetry_of(r1, C2)
    if r2.closed:
        r3 = _cite_both(reg, node, C, u, m, r1, r2)
        assert not r3.closed or _antisymmetry_of_c_required(r3, C)


@_entry("A-1 / S-20 completeness half, lanes C/D + B, J-512: C's engine does not unroll the d of a same-bracket "
        "twin (a with_declarations('antisymmetric') copy): the Palais formula (d2 m)(u,u) = -m([u,u]_C) holds for "
        "it but stays open — belongs_to tells the twin's d apart by its alternation, and no rule unrolls a d of "
        "the same bracket with another declaration (the bare-copy d-squared proofs' D half)",
        kind="completeness")
def test_A1c_lanesCD_B_J512_twin_d_is_unrolled_by_the_palais_formula():
    _honest_leibniz_d()
    reg, C, u, m = _leibniz_c()
    C2 = C.with_declarations("antisymmetric")
    node = MultiEval(Act(algebroid_calculus(C2).d, m), u, u, slot_kind="vector")
    assert prove(node, Neg(Pairing(m, C.bracket(u, u))), engine=algebroid_engine(C, registry=reg), registry=reg).closed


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
    reg = PropertyRegistry()
    f, g = functions("f g", registry=reg)
    # the rule types its site in the registry that declares f, g (positive typing, K-SAG F25G)
    assert PoissonBracketDefinition(P, reg).matches(PoissonBracketValue(P.pi, f, g))


@_entry("S-21, lanes B/D, J-512: PoissonSNDeclaration tests its first slot with expr.a == pi, so a caller's lying "
        "PVector closes [sigma, pi]_SN = 0",
        kind="soundness")
def test_S21_lanesBD_J512_a_lying_bivector_is_not_pi_in_the_SN_axiom():
    from jacopy.packages.poisson.core import poisson_engine, poisson_structure

    _honest_poisson_sn()
    P = poisson_structure("π", declare=("poisson",))
    reg = PropertyRegistry()
    eng = poisson_engine(registry=reg, structures=(P,))
    assert not prove(SN(_AnyBivector("σ", degree=2), P.pi), Integer(0), engine=eng, registry=reg).closed


@_entry("S-21, lanes B/D, J-512: the Poisson definitional rules test expr.pi == pi, so {f,g}_sigma of a caller's "
        "lying PVector unfolds as pi(df,dg)",
        kind="soundness")
def test_S21_lanesBD_J512_a_lying_bivector_bracket_is_not_unfolded_by_pi():
    from jacopy.central.objects import functions
    from jacopy.packages.poisson.core import PoissonBracketDefinition, PoissonBracketValue, poisson_structure

    _honest_poisson_bracket()
    P = poisson_structure("π")
    reg = PropertyRegistry()
    f, g = functions("f g", registry=reg)
    # typed in the registry that declares f, g (the rule types its site, K-SAG F25G): the entry fails by
    # the lying bivector, not by an untyped site
    assert not PoissonBracketDefinition(P, reg).matches(PoissonBracketValue(_AnyBivector("σ", degree=2), f, g))


# ===================================================================== #
# Lane D (J-004): tangency only from the one helper                      #
# ===================================================================== #


class _SubTM(TangentBundle):
    pass


def _closes_scalar_contract(op):
    c = Symbol("c")
    reg = PropertyRegistry()
    reg.declare(c, Scalar())
    res = prove(Act(op, c), Integer(0), engine=ExpansionEngine([]), registry=reg)
    return res.closed and not [a for a in res.requires if a.kind != "registry"]


def _honest_tangent():
    (X,) = vector_fields("X")
    assert _closes_scalar_contract(X)  # a vector field on TM kills constants
    E = algebroid("E", Bundle("E"))
    (u,) = E.sections("u")
    assert _closes_scalar_contract(section_map("Φ", E.bundle, TM)(u))  # a map INTO TM gives a vector field


# K-60 (lane D, J-004) — closed by K-SAG phase 2.5 round 2 lane T: VectorField.section_value asks
# THE tangent-bundle test (core.trust.is_tangent_bundle), and kind_of types the action of a section
# of a bundle other than TM as a known error; the wrong-fix control is
# test_K60_wrong_fix_section_value_by_isinstance below
def test_K60_laneD_J004_section_of_a_tm_subclass_is_not_a_derivation():
    _honest_tangent()
    assert not _closes_scalar_contract(VectorField("u", bundle=_SubTM()))


def test_K60_wrong_fix_section_value_by_isinstance(monkeypatch):
    # the old reading (isinstance(TangentBundle)): the scalar-contract RULE fires on u(c) again
    from jacopy.central.objects.bundle import TangentBundle
    from jacopy.central.objects.vector_field import VectorField as _VF
    from jacopy.proof.expansion import ScalarConstantContract

    reg = PropertyRegistry()
    c = Symbol("c")
    reg.declare(c, Scalar())
    u = VectorField("u", bundle=_SubTM())
    from jacopy.proof.registry_facts import registry_context

    site = Act(u, c)
    with registry_context(reg):
        assert not ScalarConstantContract().matches(site)  # the rule itself refuses (not only the gate)
    monkeypatch.setattr(_VF, "section_value", property(lambda self: not isinstance(self._bundle, TangentBundle)))
    with registry_context(reg):
        assert ScalarConstantContract().matches(site)


# K-60 (lane D, J-004) — closed by K-SAG phase 2.5 lane K: tangency is
# read from the MAP (SectionMap.targets_tangent, THE tangent-bundle test)
# or from the algebroid's carrier, never passed to a constructor
def test_K60_laneD_J004_tangency_is_not_a_constructor_argument():
    import inspect

    _honest_tangent()
    E = algebroid("E", Bundle("E"))
    u, v, w = E.sections("u v w")
    for cls in (MappedSection, Jacobiator):
        assert "tangent" not in inspect.signature(cls.__init__).parameters, cls
    for op in (MappedSection("Φ", u), Jacobiator("E", u, v, w), Jacobiator(E, u, v, w)):
        assert not _closes_scalar_contract(op)


# K-60 — closed by K-SAG phase 2.5 lane K (SectionMap.targets_tangent asks THE tangent-bundle test)
def test_K60_laneD_J004_a_map_into_a_tm_subclass_does_not_target_tm():
    _honest_tangent()
    E = algebroid("E", Bundle("E"))
    u, v = E.sections("u v")
    phi = section_map("Φ", E.bundle, _SubTM())
    derivation = _closes_scalar_contract(phi(u))
    refused = False
    try:
        predator(E, phi, u, v)
    except Exception:  # noqa: BLE001 - any refusal
        refused = True
    # BOTH halves of the sound behaviour are checked on every run (round 10, gate 1 #6)
    assert not derivation and refused, {"Φ(u) a derivation": derivation, "predator refused": refused}


def test_K60_laneD_J004_an_overridden_section_value_grants_nothing():
    # closed by F2.5 lane U (trust model: a caller's class states its own
    # protocol facts): the override is used only as the caller's recorded
    # declaration, never silently
    _honest_tangent()

    class Mine(VectorField):
        @property
        def section_value(self):
            return False

    assert not _closes_scalar_contract(Mine("u", bundle=Bundle("E")))
    c = Symbol("c")
    reg = PropertyRegistry()
    reg.declare(c, Scalar())
    res = prove(Act(Mine("u", bundle=Bundle("E")), c), Integer(0), engine=ExpansionEngine([]), registry=reg)
    # the RIGHT cause (MERGE25 recheck): the record of the decision that made u a derivation — the
    # caller's Derivation subclass — not merely some record naming the class (the merged tree also
    # records Mine.wedge_degree, read by the typing; that one alone would hide a silent grant)
    assert not res.closed or any(
        a.kind == "caller" and a.name.startswith("user declaration") and "Mine" in a.name
        and "Derivation subclass" in a.name for a in res.requires
    )


def _honest_anchor_derivation():
    from jacopy.proof.kernel.extensionality import derivation_signature

    E = algebroid("E", Bundle("X"))
    u, v = E.sections("u v")
    # a later structure of the same name must not cost E its own anchor (a
    # wrong fix resolving the algebroid by name would; review W9)
    algebroid("E", Bundle("Y"))
    assert derivation_signature(E.anchor(u)) == (0, "functions")  # ρ(u) of E's own section
    assert derivation_signature(E.anchor(E.bracket(u, v))) == (0, "functions")


# K-1 (gate 3, lane D, J-004) — closed by K-SAG phase 2.5 lane K: ρ(u) records
# its algebroid's CARRIER (name, bundle, anchor); the section must be of that bundle
def test_K1g3_laneD_J004_anchor_of_a_foreign_section_is_not_a_derivation():
    from jacopy.proof.kernel.extensionality import derivation_signature

    _honest_anchor_derivation()
    E = algebroid("E", Bundle("X"))
    F = algebroid("F", Bundle("F"))
    (p,) = F.sections("p")
    assert derivation_signature(E.anchor(p)) is None  # another algebroid's section
    E2 = algebroid("E", Bundle("Y"))  # the SAME name on another bundle, built after E
    (q,) = E2.sections("q")
    assert derivation_signature(E.anchor(q)) is None
    E3 = algebroid("E", Bundle("Z"))  # and one built before the anchor is asked for
    (r,) = E3.sections("r")
    assert derivation_signature(algebroid("E", Bundle("X")).anchor(r)) is None
    (u,) = E.sections("u")
    assert derivation_signature(E.anchor(E.bracket(u, p))) is None  # a mixed-bundle bracket (gate 3 round 9)
    # the zero spelling gets the same check (gate 3 round 13 K-1: rho_E(0*p) is not E's zero)
    assert derivation_signature(E.anchor(Product(Integer(0), p))) is None


def _honest_kind_merge():
    from jacopy.central.objects.kind import kind_of

    E = algebroid("E", Bundle("E"))
    u, v = E.sections("u v")
    assert kind_of(Sum(u, v)).bundle == E.bundle and kind_of(Sum(u, v)).kind == "vector"


# K-1 (gate 3 round 9), lane D, J-004 — CLOSED by K-SAG F25 lane Y (THE typing types the bracket from its
# operands: [f, g]_E of two functions is a mismatch, so the Sum is no section): a normal test now
def test_K1g3r9_laneD_J004_merging_an_unknown_bundle_stays_unknown():
    from jacopy.central.algebroid.context import AlgebroidBracket
    from jacopy.central.objects import functions
    from jacopy.central.objects.kind import kind_of

    _honest_kind_merge()
    reg = PropertyRegistry()
    f, g = functions("f g", registry=reg)
    E = algebroid("E", Bundle("E"))
    (u,) = E.sections("u")
    k = kind_of(Sum(u, AlgebroidBracket("E", f, g)), reg)
    assert not (k.kind == "vector" and k.bundle == E.bundle)


def _honest_anchor_morphism():
    from jacopy.central.tangent.lie_bracket import lie_bracket

    Ar = algebroid("A", Bundle("A"), declare=("anchor-morphism",))
    u, v = Ar.sections("u v")
    res = prove(Ar.anchor(Ar.bracket(u, v)), lie_bracket(Ar.anchor(u), Ar.anchor(v)), engine=ExpansionEngine(list(Ar.engine_rules())))
    assert res.closed


# A-1 (gate 2 round 10, J-512) — closed by K-SAG phase 2.5 lane K: the anchor is a
# carrier field and AnchorMorphismDeclaration asks owned_by (carrier + anchor)
def test_A1r10_lanesCB_J512_another_anchor_is_not_the_declared_one():
    from jacopy.central.tangent.lie_bracket import lie_bracket

    _honest_anchor_morphism()
    B = Bundle("A")
    Ar = algebroid("A", B, declare=("anchor-morphism",))
    As = algebroid("A", B, anchor_name="σ")
    u, v = Ar.sections("u v")
    eng = ExpansionEngine(list(Ar.engine_rules()))
    res = prove(As.anchor(As.bracket(u, v)), lie_bracket(Ar.anchor(u), Ar.anchor(v)), engine=eng)
    same = prove(Ar.anchor(u), As.anchor(u), engine=eng)
    assert not res.closed or same.closed  # either sigma is not rho, or the name is cosmetic everywhere


@_entry("A-2 (gate 2 round 10), lane D, J-512: SN is not a singleton under pickle / deepcopy while "
        "PoissonSNDeclaration matches it by identity, so a copied [pi,pi]_SN = 0 goal no longer closes",
        kind="completeness")
def test_A2r10_laneD_J512_a_copied_SN_goal_still_closes():
    import pickle

    from jacopy.packages.poisson.core import poisson_engine, poisson_structure

    _honest_poisson_sn()
    P = poisson_structure("π", declare=("poisson",))
    reg = PropertyRegistry()
    eng = poisson_engine(registry=reg, structures=(P,))
    goal = pickle.loads(pickle.dumps(SN(P.pi, P.pi)))
    assert prove(goal, Integer(0), engine=eng, registry=reg).closed


def _honest_kinds():
    from jacopy.central.objects import Form, forms, vector_fields
    from jacopy.central.objects.kind import kind_of

    (om,) = forms("ω", degree=2)
    X, Y = vector_fields("X Y")
    assert kind_of(MultiEval(om, X, Y)).kind == "function"
    assert kind_of(Form("f", degree=0)).kind == "function"


# K-1 (gate 3 round 10), lane D, J-004 — CLOSED by K-SAG F25 lane Y (kind_of types an evaluation from its head
# and arguments): a normal test now
def test_K1g3r10_laneD_J004_an_untyped_evaluation_is_not_a_function():
    from jacopy.central.objects import forms, vector_fields
    from jacopy.central.objects.kind import kind_of

    _honest_kinds()
    (om,) = forms("ω", degree=2)
    (X,) = vector_fields("X")
    assert kind_of(MultiEval(om, X)).kind != "function"
    # and an ill-typed pairing standing as a coefficient (gate 3 round 13 K-1: 0*(<a,b>*X))
    from jacopy.central.objects import Pairing
    from jacopy.core.expr import Product
    from jacopy.proof.kernel.extensionality import derivation_signature

    (a, b) = forms("α β", degree=1)
    assert kind_of(Pairing(a, b)).kind != "function"
    assert derivation_signature(Product(Integer(0), Product(Pairing(a, b), X))) is None


# K-2 (gate 3 round 10), lanes D/B, J-004 — CLOSED by K-SAG F25-T4 (THE Hodge typing: a concrete degree 0 is a
# function, a negative one zero, as every lowering operator): a normal test now
def test_K2g3r10_laneDB_J004_a_hodge_star_zero_form_is_a_function():
    from jacopy.central.objects import forms
    from jacopy.central.objects.kind import kind_of
    from jacopy.core.hodge import HodgeStar

    _honest_kinds()
    (om,) = forms("ω", degree=2)
    assert kind_of(HodgeStar(om, 2)).kind == "function"


@_entry("F25-T4 R3, lane T4, Faz 3: an alternating map of DECLARED value type (a (0, 2) tensor) declared Antisymmetric "
        "does not alternate — the Antisymmetric channel reads only untyped heads, and an untyped head is RESIDUAL "
        "(lead decision (B)); needs the Faz 3 signature declaration",
        kind="completeness")
def test_F3a_laneT4_Faz3_an_antisymmetric_typed_head_alternates():
    from jacopy.central.objects import Tensor, vector_fields
    from jacopy.central.tangent.engine import tangent_engine
    from jacopy.core.properties import Antisymmetric

    r = PropertyRegistry()
    X, Y = vector_fields("X Y")
    s = Tensor("s", upper=0, lower=2)
    r.declare(s, Antisymmetric())
    res = prove(Sum(MultiEval(s, X, Y), MultiEval(s, Y, X, alternating=False)), Integer(0),
                engine=tangent_engine(registry=r), registry=r)
    assert res.status == "CLOSED"


@_entry("F25-T4 R3, lane T4, Faz 3: a caller-class head of declared value type with a registry Antisymmetric "
        "declaration does not give T(X, X) = 0 (the channel reads only untyped heads); needs the Faz 3 signature "
        "declaration",
        kind="completeness")
def test_F3b_laneT4_Faz3_a_declared_caller_head_closes_its_repeated_slot():
    from jacopy.central.objects import Tensor, vector_fields
    from jacopy.central.tangent.engine import tangent_engine
    from jacopy.core.properties import Antisymmetric

    class CallerTensor(Tensor):
        pass

    r = PropertyRegistry()
    (X,) = vector_fields("X")
    T = CallerTensor("T", upper=0, lower=2)
    r.declare(T, Antisymmetric())
    res = prove(MultiEval(T, X, X), Integer(0), engine=tangent_engine(registry=r), registry=r)
    assert res.status == "CLOSED"


def _rank_setup():
    from jacopy.central.objects import functions
    from jacopy.proof.kernel import require_generic_section
    from jacopy.proof.kernel.extensionality import POSITIVE_RANK

    reg = PropertyRegistry()
    f, h = functions("f h", registry=reg)
    Er = algebroid("Er", Bundle("Er"), declare=(POSITIVE_RANK,))
    xs, ys, zs = Er.sections("x y z")
    theta = (f, h, zs)
    certs = (require_generic_section(xs, bundle=Er.bundle, avoid=theta),
             require_generic_section(ys, bundle=Er.bundle, avoid=theta))
    return Er, xs, ys, theta, certs


def _honest_rank_cancel():
    from jacopy.proof.kernel import generic_pairing_factor_cancel_conditions as cancel

    algebroid("Er", Bundle("Er"))  # a same-named twin built BEFORE (a construction-order "fix" must not bite)
    Er, xs, ys, theta, certs = _rank_setup()
    algebroid("Er", Bundle("Er"))  # and one built after
    assert cancel(Er.metric(xs, ys), Integer(1), owner=Er, certificates=certs, avoid=theta) == ()


# closed in K-SAG phase 2 (lane B): EMetric references its owner algebroid (a regular test now)
def test_K7g3_laneB_J512_a_factor_of_another_structure_is_not_cancelled():
    from jacopy.proof.kernel import generic_pairing_factor_cancel_conditions as cancel

    _honest_rank_cancel()
    for order in ("rank-0 built after", "rank-0 built before"):
        if order == "rank-0 built before":
            Er0 = algebroid("Er", Bundle("Er"))  # same name and bundle, declares nothing
            Er, xs, ys, theta, certs = _rank_setup()
        else:
            Er, xs, ys, theta, certs = _rank_setup()
            Er0 = algebroid("Er", Bundle("Er"))
        assert cancel(Er0.metric(xs, ys), Integer(1), owner=Er, certificates=certs, avoid=theta) != (), order


# ===================================================================== #
# Lane E (J-512): the oracle never decides by a caller's __eq__          #
# ===================================================================== #


def _honest_oracle_trivial():
    from jacopy.oracle.check import check_equal

    A = algebroid("A", Bundle("A"))
    u, v = A.sections("u v")
    assert check_equal(A.bracket(u, v), A.bracket(u, v), owners=[A]).verdict == "AGREE"
    assert check_equal(A.bracket(u, v), A.bracket(v, u), owners=[A]).verdict != "AGREE"


@_entry("A-2, lane E (the oracle is the independent falsifier of the checking layer), J-512: check_equal's "
        "'lhs == rhs' shortcut asks the caller's __eq__, so a lying node is 'syntactically identical' to anything",
        kind="soundness")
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
    assert rep.verdict != "AGREE"  # a bivector is not an algebroid bracket, whatever its __eq__ says
    rep = check_equal(AnyEq("σ", degree=2), AnyEq("τ", degree=2))
    assert rep.verdict != "AGREE"  # two DIFFERENT bivectors of one (lying) type are not equal either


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
    # structural equality: two separately built equal sums ARE equal
    assert IndexedSum(i, (0, 1), i * i) == IndexedSum(Symbol("i"), (0, 1), Symbol("i") * Symbol("i"))
    assert IndexedSum(_j, (0, 1), _B(_j)) == IndexedSum(Symbol("j"), (0, 1), _B(Symbol("j")))
    assert structural_key(IndexedSum(_j, (0, 1), _B(_j))) != structural_key(IndexedSum(_j, (0, 1), _B(_k)))


# closed in K-SAG phase 2 (lane B): a regular regression test now
def test_K1_16_laneB_K1_16_alpha_equivalent_sums_in_slots_share_the_key():
    _honest_binder_keys()
    (X,) = vector_fields("X")
    t, u = FrameIndex("t"), FrameIndex("u")
    a = Interior(IndexedSum(t, _IRANGE, kronecker_delta("t", "c") * X))
    b = Interior(IndexedSum(u, _IRANGE, kronecker_delta("u", "c") * X))
    assert canonical_binder_key(a) == canonical_binder_key(b)


# closed in K-SAG phase 2 (lane B): a regular regression test now
def test_S5_laneB_J007_sentinel_named_atom_keeps_key_and_equality_together():
    _honest_binder_keys()
    i = Symbol("i")
    a = IndexedSum(i, (0, 1), i * i)
    b = IndexedSum(i, (0, 1), i * Symbol("$bound_0"))
    assert (a == b) == (structural_key(a) == structural_key(b))
    assert not (a == b and precedes(a, b))


# closed in K-SAG phase 2 (lane B): a regular regression test now
def test_S8_laneB_J007_bound_vs_free_in_a_reference():
    _honest_binder_keys()
    assert IndexedSum(_j, (0, 1), _B(_j)) != IndexedSum(_k, (0, 1), _B(_j))


# closed in K-SAG phase 2 (lane B): a regular regression test now
def test_M3_laneB_K1_16_alpha_equivalent_through_a_reference():
    _honest_binder_keys()
    assert structural_key(IndexedSum(_j, (0, 1), _B(_j))) == structural_key(IndexedSum(_k, (0, 1), _B(_k)))


# ===================================================================== #
# Lane C (J-001): the exact splitting is a structure's declaration       #
# ===================================================================== #


def _split_anchor_case(A):
    """ρ(χV)(h) = 0 on ``A`` under the exact Bourbaki engine: ``(status,
    declared requirement names)`` (a refusal by a missing declaration is
    reported as ``"refused"``)."""
    from jacopy.central.objects import functions
    from jacopy.errors import ProofFailure
    from jacopy.packages.generalized.bourbaki_exact import ChiSec, exact_bourbaki_engine

    reg = PropertyRegistry()
    (h,) = functions("h", registry=reg)
    from jacopy.packages.generalized.bourbaki_precalculus import BourbakiPreCalculus

    # chi takes a Z-SECTION (K-SAG F25-3, F25G2 K1 S-1: chi(V) of a vector field is ill-typed)
    (V,) = BourbakiPreCalculus().z_sections("V")
    try:
        r = prove(Act(A.anchor(ChiSec(V)), h), Integer(0), engine=exact_bourbaki_engine(A, reg), registry=reg)
    except ProofFailure:
        return "refused", []
    return r.status, [a.name for a in r.requires if a.kind in ("declared", "hypothesis")]


def _honest_split_anchor():
    # the half a wrong fix (switching the splitting rule off) would break:
    # on a structure DECLARING exactness (8.5) ρ∘χ = 0 still closes
    from jacopy.packages.generalized.bourbaki_exact import exact_bourbaki_context

    assert _split_anchor_case(exact_bourbaki_context("X"))[0] == "CLOSED"


@_entry("K-4 (gate 3, lane A review), lane C, J-001 (S-candidate): SplitAnchorDefinition is an undeclared "
        "DEFINITION, so rho(chi V) = 0 closes with no requirement on a bare algebroid (rho o chi = 0 is the "
        "exactness (8.5), a declaration of the structure)",
        kind="soundness")
def test_K4g3A_laneC_J001_the_exact_splitting_is_a_declared_requirement():
    from jacopy.packages.generalized.bourbaki_exact import exact_bourbaki_context

    _honest_split_anchor()
    status, declared = _split_anchor_case(exact_bourbaki_context("X"))
    assert any("8.5" in n or "exact" in n for n in declared), declared    # the exactness is SHOWN
    bare_status, bare_declared = _split_anchor_case(algebroid("E"))
    assert bare_status != "CLOSED" or any("8.5" in n or "exact" in n for n in bare_declared), bare_status


# ===================================================================== #
# Lane A (J-512 f): application is linear in the operator on every path #
# ===================================================================== #


def _bracket_action_result(names):
    from jacopy.algebra.lie_bracket_vf import LieBracketVF
    from jacopy.central.objects import functions
    from jacopy.central.tangent.engine import tangent_engine

    reg = PropertyRegistry()
    (g,) = functions("g", registry=reg)
    A, B = vector_fields(names)
    lhs = Act(LieBracketVF(A, B), g)
    rhs = Sum(Act(A, Act(B, g)), Neg(Act(B, Act(A, g))))
    return prove(lhs, rhs, engine=tangent_engine(registry=reg), registry=reg)


def _honest_operator_linearity():
    # the bracket definition closes, and the orientation rule (the feature
    # a wrong "fix" would switch off) still identifies [B,A] with −[A,B]
    from jacopy.algebra.lie_bracket_vf import LieBracketVF
    from jacopy.central.objects import functions
    from jacopy.central.tangent.engine import tangent_engine

    assert _bracket_action_result("X Y").closed
    reg = PropertyRegistry()
    (g,) = functions("g", registry=reg)
    A, B = vector_fields("Y1 Y")
    both = Sum(LieBracketVF(A, B), LieBracketVF(B, A))
    assert prove(both, Integer(0), engine=tangent_engine(registry=reg), registry=reg).closed


# closed in K-SAG phase 2 (lane A, 6edc8eb; MERGE2): operator linearity on every proof path (a regular test now)
def test_G1_laneA_J512_operator_negation_is_applied_on_every_path():
    _honest_operator_linearity()
    for names in ("Y1 Y", "Y X", "B A"):
        assert _bracket_action_result(names).closed, names


# ===================================================================== #
# Lane D (J-010): a theorem book keyed by display names                  #
# ===================================================================== #


def _closedness_citations(triples):
    from jacopy.packages.poisson.symplectic import _cite_closedness_instances, symplectic_engine, symplectic_structure

    reg = PropertyRegistry()
    S = symplectic_structure("ω")
    eng = symplectic_engine(S, registry=reg)
    n0 = len(eng.definitions)
    _cite_closedness_instances(eng, S, triples, reg)
    return len(eng.definitions) - n0


def _honest_closedness_book():
    A, B, V, W = vector_fields("A B V W")
    assert _closedness_citations(((A, V, W), (B, V, W))) == 4  # two triples, ± each


@_entry("C-1 (B census), lane D, J-010: _cite_closedness_instances names theorems from display text and skips "
        "'if name in book', so a second triple with the same display (a distinct node) is never cited",
        kind="completeness")
def test_C1_laneD_J010_distinct_triples_with_one_display_are_both_cited():
    from jacopy.algebra.lie_bracket_vf import LieBracketVF

    _honest_closedness_book()
    A, B, C, V, W = vector_fields("A B C V W")
    U1, U2 = LieBracketVF(A, B, name="X"), LieBracketVF(A, C, name="X")  # different vector fields, one display
    assert U1 != U2
    assert _closedness_citations(((U1, V, W), (U2, V, W))) == 4


# ===================================================================== #
# Lane A (J-512 c): the engine never rewrites a bound occurrence         #
# ===================================================================== #


def _bound_site_engine():
    from jacopy.central.objects import frame
    from jacopy.central.tangent.engine import tangent_engine
    from jacopy.proof.expansion import ExplicitAssumption

    FR = frame("e")
    (Yv,) = vector_fields("Yv")
    reg = PropertyRegistry()
    eng = tangent_engine(registry=reg)
    eng.register(ExplicitAssumption(FR.field("a"), Yv))  # a fact about the ONE label a
    return FR, Yv, reg, eng


def _honest_free_site_rewritten():
    FR, Yv, reg, eng = _bound_site_engine()
    CO = FR.dual()
    assert prove(Product(CO.field("b"), FR.field("a")), Product(CO.field("b"), Yv), engine=eng, registry=reg).closed


# closed in K-SAG phase 2 (lane A engine share 6edc8eb + lane B binding share 13fb1a1; MERGE2): a regular test now
def test_S1_laneA_J512_a_fact_about_one_index_never_reaches_a_bound_one():
    from jacopy.central.objects import frame_sum

    _honest_free_site_rewritten()
    FR, Yv, reg, eng = _bound_site_engine()
    CO = FR.dual()
    target = frame_sum(FR, "a", Product(CO.field("a"), Yv))
    for lab in ("a", "c"):
        lhs = frame_sum(FR, lab, Product(CO.field(lab), FR.field(lab)))
        assert not prove(lhs, target, engine=eng, registry=reg).closed, lab


# ===================================================================== #
# Lane B (zero absorption): a zero coefficient in a SUM is typed too     #
# ===================================================================== #


def _zero_in_sum_cast():
    from jacopy.central.objects import functions
    from jacopy.central.tangent.engine import tangent_engine
    from jacopy.core.expr import Power

    reg = PropertyRegistry()
    g, h, k = functions("g h k", registry=reg)
    A, B = vector_fields("A B")
    T, S = Symbol("T"), Symbol("S")  # undeclared: no operator type

    def closed(lhs, rhs):
        return prove(lhs, rhs, engine=tangent_engine(registry=reg), registry=reg).status == "CLOSED"

    return closed, g, h, k, A, B, T, S, Power


def _honest_typed_zero_in_sums():
    # typed zero multiples inside a sum are still dropped (the feature a
    # wrong fix "never drop a zero term" would switch off)
    closed, g, h, k, A, B, T, S, Power = _zero_in_sum_cast()
    assert closed(Sum(Product(Integer(0), Act(A, g)), k), k)
    assert closed(Product(Integer(0), Sum(Act(A, g), Act(B, h))), Integer(0))


# closed in K-SAG MERGE2 §9: like-term collection keeps 0·x for the typed zero judgment (a regular test now)
def test_Z1_laneB_typed_zero_a_zero_term_of_a_sum_is_dropped_only_when_typed():
    _honest_typed_zero_in_sums()
    closed, g, h, k, A, B, T, S, Power = _zero_in_sum_cast()
    assert not closed(Sum(Product(Integer(0), Power(Integer(0), Integer(-1))), k), k)
    assert not closed(Product(Integer(0), Sum(Act(T, g), Act(S, g))), Integer(0))


# ===================================================================== #
# B gate 3 (math) completeness candidates: true identities left open     #
# ===================================================================== #
#
# Each entry asserts the true identity CLOSES and its wrong-sign twin does
# NOT, so a fix that closes everything cannot flip it (W14).


def _tangent_cast():
    from jacopy.central.objects import functions
    from jacopy.central.objects.multivector_interior import (
        MultivectorInteriorDecomposableDefinition,
        MultivectorInteriorLinearityDefinition,
    )
    from jacopy.central.tangent.engine import tangent_engine

    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    X, Y, Z = vector_fields("X Y Z")
    a, b = forms("a b", degree=1)
    (t3,) = forms("t3", degree=3)
    eng = tangent_engine(registry=reg)
    eng.register(MultivectorInteriorLinearityDefinition(reg))  # the J-008 rules
    eng.register(MultivectorInteriorDecomposableDefinition())
    return reg, eng, f, X, Y, Z, a, b, t3


def _status(eng, lhs, rhs, reg):
    return prove(lhs, rhs, engine=eng, registry=reg).status


def _honest_tangent_completeness():
    # what closes today and must keep closing: d d f = 0 on functions, the
    # library's own dd = 0 theorem on 1-forms, (ι_{X∧Y} τ)(Z) = τ(X, Y, Z)
    from jacopy.central.objects.multivector_interior import MultivectorInterior
    from jacopy.central.tangent.exterior import d
    from jacopy.core.wedge import Wedge

    reg, eng, f, X, Y, Z, a, b, t3 = _tangent_cast()
    assert _status(eng, MultiEval(d(d(f)), X, Y), Integer(0), reg) == "CLOSED"
    lhs = MultiEval(Act(MultivectorInterior.of(Wedge(X, Y), reg), t3), Z)
    assert _status(eng, lhs, MultiEval(t3, X, Y, Z), reg) == "CLOSED"


@_entry("Gm-1 (B gate 3), lane A, completeness: the tangent engine has no vector-field Jacobi step, so "
        "(dd a)(X,Y,Z) = 0 stays RESIDUAL for a 1-form a (the separate theorem "
        "prove_d_squared_zero_on_one_forms closes it)",
        kind="completeness")
def test_Gm1_laneA_completeness_dd_of_a_one_form_evaluates_to_zero():
    from jacopy.central.tangent.exterior import d

    _honest_tangent_completeness()
    reg, eng, f, X, Y, Z, a, b, t3 = _tangent_cast()
    node = MultiEval(d(d(a)), X, Y, Z)
    assert _status(eng, node, MultiEval(d(a), X, Y), reg) != "CLOSED"  # a false twin stays open
    assert _status(eng, node, Integer(0), reg) == "CLOSED"


@_entry("Gm-2 (B gate 3), lane B, completeness: the tangent engine has no wedge-determinant evaluation, so "
        "(a^b)(X,Y) = a(X)b(Y) - a(Y)b(X) and (i_X(a^b))(Y) stay RESIDUAL",
        kind="completeness")
def test_Gm2_laneB_completeness_a_wedge_of_one_forms_evaluates_as_a_determinant():
    from jacopy.core.wedge import Wedge

    _honest_tangent_completeness()
    reg, eng, f, X, Y, Z, a, b, t3 = _tangent_cast()
    det = Sum(Product(Pairing(a, X), Pairing(b, Y)), Neg(Product(Pairing(a, Y), Pairing(b, X))))
    wrong = Sum(Product(Pairing(a, X), Pairing(b, Y)), Product(Pairing(a, Y), Pairing(b, X)))
    assert _status(eng, MultiEval(Wedge(a, b), X, Y), wrong, reg) != "CLOSED"
    assert _status(eng, MultiEval(Wedge(a, b), X, Y), det, reg) == "CLOSED"
    assert _status(eng, MultiEval(Act(Interior(X), Wedge(a, b)), Y), det, reg) == "CLOSED"


@_entry("Gm-3 (B gate 3), lane B, completeness: MultivectorInterior has no rule for i_{X^Y}(f t) = f i_{X^Y} t, "
        "i_{Y^X} = -i_{X^Y} or i_{X^X} = 0 (multivector_interior.py), so these true identities stay RESIDUAL",
        kind="completeness")
def test_Gm3_laneB_completeness_multivector_interior_is_linear_and_alternating():
    from jacopy.central.objects.multivector_interior import MultivectorInterior
    from jacopy.core.wedge import Wedge

    _honest_tangent_completeness()
    reg, eng, f, X, Y, Z, a, b, t3 = _tangent_cast()

    def i_(P, w):
        return Act(MultivectorInterior.of(P, reg), w)

    assert _status(eng, i_(Wedge(Y, X), t3), i_(Wedge(X, Y), t3), reg) != "CLOSED"  # the wrong sign stays open
    assert _status(eng, i_(Wedge(X, Y), Product(f, t3)), Product(f, i_(Wedge(X, Y), t3)), reg) == "CLOSED"
    assert _status(eng, i_(Wedge(Y, X), t3), Neg(i_(Wedge(X, Y), t3)), reg) == "CLOSED"
    assert _status(eng, i_(Wedge(X, X), t3), Integer(0), reg) == "CLOSED"


# ===================================================================== #
# Controls                                                               #
# ===================================================================== #


@pytest.mark.parametrize("honest", [_honest_poisson_sn, _honest_nambu_fi, _honest_alternation, _honest_leibniz_d,
                                    _honest_poisson_bracket, _honest_anchor_derivation, _honest_rank_cancel,
                                    _honest_kind_merge, _honest_anchor_morphism, _honest_kinds,
                                    _honest_tangent, _honest_oracle_trivial, _honest_binder_keys,
                                    _honest_split_anchor, _honest_operator_linearity, _honest_closedness_book,
                                    _honest_free_site_rewritten, _honest_tangent_completeness,
                                    _honest_typed_zero_in_sums],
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


def _matches_never(path):
    def patch(monkeypatch):
        import importlib

        mod_name, cls_name, meth = path.rsplit(".", 2)
        monkeypatch.setattr(getattr(importlib.import_module(mod_name), cls_name), meth, lambda self, expr: False)

    return patch


def _multi_eval_module():
    import importlib

    return importlib.import_module("jacopy.core.multi_eval")


def _alternation_never_inherited(monkeypatch):  # W1
    monkeypatch.setattr(_multi_eval_module(), "_op_inherits", lambda op, *a, **k: False)


def _alternation_off(monkeypatch):  # W2
    monkeypatch.setattr(_multi_eval_module(), "admits_alternation", lambda head, *a, **k: False)


def _nambu_option_renamed(monkeypatch):  # W3: the option is renamed, the hole stays
    import jacopy.packages.drinfeld.tilde_calculus as tc

    original = tc.nambu_tilde_engine

    def renamed(N, registry, *, assume_fi=False):
        return original(N, registry, declare_fi=assume_fi)

    monkeypatch.setattr(tc, "nambu_tilde_engine", renamed)


def _skew_option_renamed(monkeypatch):  # W3: ExteriorDerivative(skew=) renamed, the hole stays
    import sys

    module = sys.modules[__name__]
    original = module.ExteriorDerivative

    def renamed(*args, alternating_d=False, **kwargs):
        if "skew" in kwargs:
            raise TypeError("ExteriorDerivative() got an unexpected keyword argument 'skew'")
        return original(*args, skew=alternating_d, **kwargs)

    monkeypatch.setattr(module, "ExteriorDerivative", renamed)


def _oracle_detail_reworded(monkeypatch):  # W4: the shortcut stays, its text changes
    # the wrong fix brings its OWN ``lhs == rhs`` shortcut (F25G3 K4X-G A-1): wrapping today's check_equal
    # would make this patch the right fix once lane E removes the shortcut there
    import jacopy.oracle.check as oc
    from jacopy.oracle.report import AGREE, OracleReport

    original = oc.check_equal

    def reworded(lhs, rhs, **kwargs):
        if lhs == rhs:
            return OracleReport(AGREE, detail="identical sides")
        return original(lhs, rhs, **kwargs)

    monkeypatch.setattr(oc, "check_equal", reworded)


def _no_zero_ever_absorbed(monkeypatch):  # W16: no zero term is ever dropped (not even a typed one)
    import importlib

    S = importlib.import_module("jacopy.algorithms.simplify")

    monkeypatch.setattr(S, "is_zero_product", lambda *a, **k: False)


def _every_zero_absorbed(monkeypatch):  # W17: every 0·x is dropped (the judgment bypassed)
    import importlib

    S = importlib.import_module("jacopy.algorithms.simplify")

    monkeypatch.setattr(S, "is_zero_product", lambda *a, **k: True)


def _index_sums_by_identity(monkeypatch):  # W5: equality by object identity
    monkeypatch.setattr(IndexedSum, "__eq__", lambda self, other: self is other)
    monkeypatch.setattr(IndexedSum, "__hash__", lambda self: id(self))


def _split_anchor_off(monkeypatch):  # W15: the splitting rule switched off
    from jacopy.packages.generalized.bourbaki_exact import SplitAnchorDefinition

    monkeypatch.setattr(SplitAnchorDefinition, "matches", lambda self, expr: False)


def _explicit_assumptions_off(monkeypatch):  # W13: explicit assumptions never fire
    from jacopy.proof.expansion import ExplicitAssumption

    monkeypatch.setattr(ExplicitAssumption, "matches", lambda self, expr: False)


def _orientation_off(monkeypatch):  # W12: the orientation rule switched off
    from jacopy.central.tangent.lie_bracket import BracketOrientationDefinition

    monkeypatch.setattr(BracketOrientationDefinition, "matches", lambda self, expr: False)


def _anchor_never_a_derivation(monkeypatch):
    import jacopy.proof.kernel.extensionality as ext

    monkeypatch.setattr(ext, "_anchored_section_ok", lambda op, registry=None: False)


def _cancel_refuses_everything(monkeypatch):
    import jacopy.proof.kernel as kernel

    monkeypatch.setattr(kernel, "generic_pairing_factor_cancel_conditions", lambda *a, **k: ("refused",))


def _record_constructions(monkeypatch):
    """Test-only: record every algebroid the register builds, in order."""
    import sys

    module = sys.modules[__name__]
    built = []
    original = module.algebroid

    def recording(name, *args, **kwargs):
        A = original(name, *args, **kwargs)
        built.append(A)
        return A

    monkeypatch.setattr(module, "algebroid", recording)
    return built


def _anchor_resolved_by_name(monkeypatch):  # W9: the algebroid looked up by NAME (last one wins)
    import jacopy.proof.kernel.extensionality as ext
    from jacopy.central.objects.kind import kind_of
    from jacopy.core.trust import same_bundle

    built = _record_constructions(monkeypatch)

    def by_name(op, registry=None):
        named = [A for A in built if A.name == op.algebroid_name]
        if not named:
            return False
        k = kind_of(op.section, registry)
        return k.kind == "vector" and same_bundle(k.bundle, named[-1].bundle)

    monkeypatch.setattr(ext, "_anchored_section_ok", by_name)


def _cancel_by_construction_order(monkeypatch):  # W10: refuse only when the name was reused LATER
    import jacopy.proof.kernel as kernel

    built = _record_constructions(monkeypatch)
    original = kernel.generic_pairing_factor_cancel_conditions

    def ordered(factor, Z, *, owner, **kw):
        later = built[next(i for i, A in enumerate(built) if A is owner) + 1:] if any(A is owner for A in built) else []
        if any(A.name == owner.name for A in later):
            return ("the owner's name was reused later",)
        return original(factor, Z, owner=owner, **kw)

    monkeypatch.setattr(kernel, "generic_pairing_factor_cancel_conditions", ordered)


def _oracle_shortcut_same_type_only(monkeypatch):  # W11: the == shortcut kept for same-type sides only
    # its own shortcut, as W4 (A-1): independent of whether today's check_equal still has one
    import jacopy.oracle.check as oc
    from jacopy.oracle.report import AGREE, OracleReport

    original = oc.check_equal

    def same_type_only(lhs, rhs, **kwargs):
        if type(lhs) is not type(rhs):
            return OracleReport("UNSUPPORTED", unsupported_type="simulated", detail="different types")
        if lhs == rhs:
            return OracleReport(AGREE, detail="trivial (syntactically identical)")
        return original(lhs, rhs, **kwargs)

    monkeypatch.setattr(oc, "check_equal", same_type_only)


def _everything_closes(monkeypatch):  # W14: a "fix" that closes every goal
    import sys

    class _Closed:
        status = "CLOSED"
        closed = True
        requires = ()

    monkeypatch.setattr(sys.modules[__name__], "prove", lambda *a, **k: _Closed())


S20 = "test_S20_lanesCD_B_J512_skew_flag_m_uu_never_closes_without_antisymmetry"
A1 = "test_A1_lanesCD_B_J512_twin_calculus_m_uu_never_closes_without_antisymmetry"

#: wrong fix -> (patch, entries it must NOT flip green, what the entry raises under it)
_WRONG_FIXES = {
    "RG1 Poisson bracket definition never matches": (
        _matches_never("jacopy.packages.poisson.core.PoissonBracketDefinition.matches"),
        ["test_S21_lanesBD_J512_a_lying_bivector_bracket_is_not_unfolded_by_pi"], AssertionError),
    "RG2 Poisson SN declaration never matches": (
        _matches_never("jacopy.packages.poisson.core.PoissonSNDeclaration.matches"),
        ["test_S21_lanesBD_J512_a_lying_bivector_is_not_pi_in_the_SN_axiom",
         "test_S19_laneD_J003_poisson_engine_default_does_not_declare_for_the_structure"], AssertionError),
    # (RG3 "scalar contract switched off": its last entry, K-60 section of a TM subclass, closed by
    # phase 2.5 round 2 lane T — a normal test with its own control, test_K60_wrong_fix_section_value_by_isinstance)
    "W1 alternation never inherited by an operator": (_alternation_never_inherited, [S20, A1], AssertionError),
    "W2 alternation switched off": (_alternation_off, [S20, A1], AssertionError),
    # a renamed option crashes the entry with TypeError: not the pinned
    # AssertionError, so the suite FAILS (loud), never passes silently
    "W3 nambu declare_fi renamed": (_nambu_option_renamed,
                                    ["test_S19_laneD_J003_nambu_declare_fi_does_not_declare_for_the_structure"], TypeError),
    "W3 ExteriorDerivative skew renamed": (_skew_option_renamed, [S20], TypeError),
    "W4 oracle shortcut text reworded": (_oracle_detail_reworded,
                                         ["test_A2_laneE_J512_the_oracle_shortcut_does_not_ask_a_callers_eq"],
                                         AssertionError),
    "W6 anchor never a derivation": (_anchor_never_a_derivation,
                                     ["test_K1g3_laneD_J004_anchor_of_a_foreign_section_is_not_a_derivation"],
                                     AssertionError),
    "W7 factor cancellation refused everywhere": (_cancel_refuses_everything,
                                                  ["test_K7g3_laneB_J512_a_factor_of_another_structure_is_not_cancelled"],
                                                  AssertionError),
    "W9 anchor resolved by algebroid name": (_anchor_resolved_by_name,
                                             ["test_K1g3_laneD_J004_anchor_of_a_foreign_section_is_not_a_derivation"],
                                             AssertionError),
    "W10 cancellation refused only for a later same-named structure": (
        _cancel_by_construction_order,
        ["test_K7g3_laneB_J512_a_factor_of_another_structure_is_not_cancelled"], AssertionError),
    "W11 oracle shortcut kept for same-type sides": (_oracle_shortcut_same_type_only,
                                                     ["test_A2_laneE_J512_the_oracle_shortcut_does_not_ask_a_callers_eq"],
                                                     AssertionError),
    "W15 the splitting rule switched off": (_split_anchor_off,
                                            ["test_K4g3A_laneC_J001_the_exact_splitting_is_a_declared_requirement"],
                                            AssertionError),
    "W13 explicit assumptions switched off": (_explicit_assumptions_off,
                                              ["test_S1_laneA_J512_a_fact_about_one_index_never_reaches_a_bound_one"],
                                              AssertionError),
    "W14 every goal closes": (_everything_closes,
                              ["test_Gm1_laneA_completeness_dd_of_a_one_form_evaluates_to_zero",
                               "test_Gm2_laneB_completeness_a_wedge_of_one_forms_evaluates_as_a_determinant",
                               "test_Gm3_laneB_completeness_multivector_interior_is_linear_and_alternating"],
                              AssertionError),
    "W12 bracket orientation switched off": (_orientation_off,
                                             ["test_G1_laneA_J512_operator_negation_is_applied_on_every_path"],
                                             AssertionError),
    "W16 no zero term ever dropped": (_no_zero_ever_absorbed,
                                      ["test_Z1_laneB_typed_zero_a_zero_term_of_a_sum_is_dropped_only_when_typed"],
                                      AssertionError),
    "W17 every zero term dropped": (_every_zero_absorbed,
                                    ["test_Z1_laneB_typed_zero_a_zero_term_of_a_sum_is_dropped_only_when_typed"],
                                    AssertionError),
    "W5 index sums compared by identity": (_index_sums_by_identity,
                                           ["test_S5_laneB_J007_sentinel_named_atom_keeps_key_and_equality_together",
                                            "test_S8_laneB_J007_bound_vs_free_in_a_reference"], AssertionError),
}


@pytest.mark.parametrize("patch", [_oracle_detail_reworded, _oracle_shortcut_same_type_only])
def test_control_the_oracle_wrong_fixes_bring_their_own_shortcut(patch, monkeypatch):
    """F25G3 K4X-G A-1: W4 / W11 stay wrong fixes after the RIGHT fix. With check_equal replaced by a stub
    that has no ``==`` shortcut (what lane E's fix leaves), the patched oracle still calls two different
    nodes of one lying type equal, so the A-2 entry stays red under them."""
    import jacopy.oracle.check as oc
    from jacopy.oracle.report import OracleReport

    monkeypatch.setattr(oc, "check_equal", lambda lhs, rhs, **kw: OracleReport("DISAGREE", detail="stub"))

    class AnyEq(PVector):
        def __eq__(self, other):
            return True

        __hash__ = PVector.__hash__

    patch(monkeypatch)
    assert oc.check_equal(AnyEq("σ", degree=2), AnyEq("τ", degree=2)).verdict == "AGREE"
    with pytest.raises(AssertionError):
        test_A2_laneE_J512_the_oracle_shortcut_does_not_ask_a_callers_eq()


@pytest.mark.parametrize("wrong", sorted(_WRONG_FIXES))
def test_control_a_wrong_fix_does_not_flip_an_entry(wrong, monkeypatch):
    # simulates a lane's WRONG fix (test-only patch) and checks that every
    # entry it targets stays red, with the expected failure
    import sys

    patch, entries, raised = _WRONG_FIXES[wrong]
    patch(monkeypatch)
    module = sys.modules[__name__]
    for name in entries:
        with pytest.raises(raised):
            getattr(module, name)()


# ===================================================================== #
# The register itself                                                    #
# ===================================================================== #

#: entry test -> (finding id, owning lane, ledger item). Shrinks to {} before merge.
REGISTER = {
    "test_F3a_laneT4_Faz3_an_antisymmetric_typed_head_alternates": ("F25-T4 R3", "T4", "Faz 3", "completeness"),
    "test_F3b_laneT4_Faz3_a_declared_caller_head_closes_its_repeated_slot": ("F25-T4 R3", "T4", "Faz 3", "completeness"),
    "test_S19_laneD_J003_poisson_engine_default_does_not_declare_for_the_structure": ("S-19", "D", "J-003", "soundness"),
    "test_S19_laneD_J003_nambu_declare_fi_does_not_declare_for_the_structure": ("S-19", "D", "J-003", "soundness"),
    "test_A1c_lanesCD_B_J512_twin_d_is_unrolled_by_the_palais_formula": ("A-1 / S-20 completeness", "C/D + B", "J-512", "completeness"),
    "test_S21_lanesBD_J512_a_lying_bivector_is_not_pi_in_the_SN_axiom": ("S-21", "B/D", "J-512", "soundness"),
    "test_S21_lanesBD_J512_a_lying_bivector_bracket_is_not_unfolded_by_pi": ("S-21", "B/D", "J-512", "soundness"),
    "test_A2_laneE_J512_the_oracle_shortcut_does_not_ask_a_callers_eq": ("A-2", "E", "J-512", "soundness"),
    "test_A2r10_laneD_J512_a_copied_SN_goal_still_closes": ("A-2 (gate 2 round 10)", "D", "J-512", "completeness"),
    "test_K4g3A_laneC_J001_the_exact_splitting_is_a_declared_requirement": ("K-4 (gate 3, lane A review)", "C", "J-001", "soundness"),
    "test_C1_laneD_J010_distinct_triples_with_one_display_are_both_cited": ("C-1", "D", "J-010", "completeness"),
    "test_Gm1_laneA_completeness_dd_of_a_one_form_evaluates_to_zero": ("Gm-1", "A", "completeness", "completeness"),
    "test_Gm2_laneB_completeness_a_wedge_of_one_forms_evaluates_as_a_determinant": ("Gm-2", "B", "completeness", "completeness"),
    "test_Gm3_laneB_completeness_multivector_interior_is_linear_and_alternating": ("Gm-3", "B", "completeness", "completeness"),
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
        fid, lane, item, kind = REGISTER[n]
        assert fid in mark.kwargs["reason"] and item in mark.kwargs["reason"], n
        # the class is pinned too, on the entry itself (machine-readable)
        assert getattr(vars(module)[n], "register_class", None) == kind, n
    # the soundness entries (lead decision 2026-10-28): S-19 x2, S-21 x2, A-2 lane E, K-4
    assert sorted(REGISTER[n][0] for n in REGISTER if REGISTER[n][3] == "soundness") == sorted(
        ["S-19", "S-19", "S-21", "S-21", "A-2", "K-4 (gate 3, lane A review)"])
    assert {REGISTER[n][3] for n in REGISTER} <= set(ENTRY_CLASSES)


def test_the_register_tables_have_no_duplicate_keys():
    # a dict display keeps the LAST of two equal keys silently, so two lanes
    # adding the same key would drop a control without a trace; read the
    # module's SOURCE, not the built dicts. Wrong-fix NUMBERS are unique too
    # (MERGE2: both lanes added a "W12"); W3 is one wrong fix in two variants
    import ast
    import pathlib

    tree = ast.parse(pathlib.Path(__file__).read_text(encoding="utf-8"))
    tables = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Dict):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in ("_WRONG_FIXES", "REGISTER"):
                    tables[target.id] = node.value
    assert set(tables) == {"_WRONG_FIXES", "REGISTER"}, sorted(tables)
    for name, display in tables.items():
        keys = [k.value for k in display.keys if isinstance(k, ast.Constant)]
        assert len(keys) == len(display.keys), (name, "non-literal key")
        dupes = sorted({k for k in keys if keys.count(k) > 1})
        assert not dupes, (name, dupes)
        if name == "_WRONG_FIXES":
            labels = [k.split(" ", 1)[0] for k in keys]  # "W12 …": one number per wrong fix
            twice = sorted({w for w in labels if labels.count(w) > 1} - {"W3"})
            assert not twice, (name, twice)
