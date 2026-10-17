"""Contract: the declaration licence (jacopy.proof.declarations).

* a declared rule exists only for an owner that declares its licence
  (construction, registration in an engine — also after an owner swap);
* the one "declaration required" check and its message;
* parametric declarations, vocabulary typos;
* explicit (caller) assumptions are reported as the caller's;
* the MIGRATION LIST of assumption rule classes not yet on the
  contract (strict: a new one fails, a migrated one must be deleted)."""

from __future__ import annotations

import importlib
import itertools
import pkgutil

import pytest

import jacopy
from jacopy.central.algebroid import algebroid
from jacopy.central.objects import Bundle
from jacopy.core.expr import Integer, Symbol
from jacopy.errors import MissingDeclarationError, ProofFailure, UnknownDeclarationError
from jacopy.proof.declarations import (
    DeclaredRule,
    ExplicitLicence,
    Licence,
    assert_licensed,
    declarations_of,
    declares,
    is_licensed,
    licence_of,
    missing_declarations,
    require_declarations,
    unlicensed_assumption_classes,
)
from jacopy.proof.expansion import Definition, ExpansionEngine, ExplicitAssumption


class Invariance(DeclaredRule):
    licence = "courant-invariance"
    name = "[C5] invariance"

    def __init__(self, owner):
        self.owner = owner

    def matches(self, expr):
        return False

    def rewrite(self, expr):  # pragma: no cover - never matches
        return expr


class Closure(DeclaredRule):
    """A PARAMETRIC licence: ("r-closure", R)."""

    licence = "r-closure"
    name = "d_θ R = 0"

    def __init__(self, owner, R):
        self._R = R
        self.owner = owner

    def licence_args(self):
        return (self._R,)

    def matches(self, expr):
        return False

    def rewrite(self, expr):  # pragma: no cover
        return expr


class Struct:
    """A minimal declaring structure with a vocabulary."""

    DECLARATION_VOCABULARY = ("fundamental-identity", "r-closure")

    def __init__(self, name, declare=()):
        self.name = name
        self._d = frozenset(declare)

    @property
    def declarations(self):
        return self._d

    def __repr__(self):
        return f"Struct({self.name!r})"


bare = algebroid("E", Bundle("E"))
decl = bare.with_declarations("courant-invariance")


def test_construction_needs_the_owners_declaration():
    with pytest.raises(MissingDeclarationError) as e:
        Invariance(bare)
    msg = str(e.value)
    assert "'courant-invariance'" in msg and "declare=(" in msg and ".with_declarations(" in msg
    assert e.value.missing == ("courant-invariance",) and e.value.owner is bare
    assert isinstance(e.value, ProofFailure)  # callers catching ProofFailure keep working
    rule = Invariance(decl)
    assert licence_of(rule) == Licence(decl, "courant-invariance")
    assert is_licensed(rule)
    with pytest.raises(TypeError):
        Invariance(None)


def test_owner_swap_is_caught_on_registration():
    rule = Invariance(decl)
    rule.owner = bare  # the bare structure of the same name: the tree cannot tell them apart
    with pytest.raises(MissingDeclarationError):
        ExpansionEngine().register(rule)
    assert not is_licensed(rule)
    ok = Invariance(decl)
    eng = ExpansionEngine()
    eng.register(ok)
    assert ok in eng.definitions


def test_parametric_licence():
    R, S = Symbol("R"), Symbol("S")
    N = Struct("N", declare=(("r-closure", R),))
    rule = Closure(N, R)
    assert rule.licence_key == ("r-closure", R)
    with pytest.raises(MissingDeclarationError):
        Closure(N, S)  # declared for R, used for S


def test_vocabulary_typo_is_refused_not_silently_undeclared():
    N = Struct("N", declare=("fundamental-identity",))
    assert declares(N, "fundamental-identity")
    with pytest.raises(UnknownDeclarationError):
        declares(N, "fundamental-identiy")


def test_require_declarations_reports_every_missing_key_once_in_order():
    N = Struct("N", declare=("fundamental-identity",))
    assert missing_declarations(N, "r-closure", "fundamental-identity", "r-closure") == ("r-closure",)
    require_declarations(N, "fundamental-identity", what="prover")
    with pytest.raises(MissingDeclarationError) as e:
        require_declarations(bare, "jacobi", "antisymmetric", what="prove_lie_jacobi")
    assert e.value.missing == ("jacobi", "antisymmetric") and e.value.what == "prove_lie_jacobi"
    with pytest.raises(TypeError):
        require_declarations(bare, "jacobi", what="")
    with pytest.raises(TypeError):
        declarations_of(object())
    with pytest.raises(TypeError):
        declarations_of(None)


def test_explicit_assumptions_are_the_callers():
    x = Symbol("x")
    a = ExplicitAssumption(x, Integer(0), owner=decl)
    lic = licence_of(a)
    assert isinstance(lic, ExplicitLicence) and is_licensed(a)
    assert "caller" in lic.describe() and "E" not in lic.describe().split(":")[0]
    assert lic == licence_of(ExplicitAssumption(x, Integer(0)))
    assert_licensed(a)  # no structure declaration needed


def test_definitions_have_no_licence():
    from jacopy.proof.expansion import ActOverSumOpDefinition

    assert licence_of(ActOverSumOpDefinition()) is None
    assert not is_licensed(ActOverSumOpDefinition())


def _library_definition_classes():
    pytest.importorskip("sympy")
    for m in pkgutil.walk_packages(jacopy.__path__, "jacopy."):
        importlib.import_module(m.name)
    seen, out = set(), []

    def walk(c):
        for s in c.__subclasses__():
            if s not in seen:
                seen.add(s)
                if s.__module__.startswith("jacopy."):
                    out.append(s)
                walk(s)

    walk(Definition)
    return out


#: THE MIGRATION LIST (2026-10-17, main 903fe08): assumption-role rule
#: classes that are not yet DeclaredRule (each becomes a DeclaredRule
#: with its licence, or is shown to be a definition / a cited theorem
#: and changes role). Owners: generalized lane (C), algebroid / poisson
#: / drinfeld / metric_affine lane (D). Must be empty at the tour's end.
LEGACY_ASSUMPTION_RULES = {
    "jacopy.central.algebroid.declarations.AnchorMorphismDeclaration",
    "jacopy.central.algebroid.declarations.AntisymmetryDeclaration",
    "jacopy.central.algebroid.declarations.JacobiDeclaration",
    "jacopy.central.algebroid.declarations.LeftLeibnizDeclaration",
    "jacopy.central.algebroid.declarations.MetricInvarianceDeclaration",
    "jacopy.central.algebroid.declarations.RightLeibnizDeclaration",
    "jacopy.central.algebroid.declarations.SymmetricPartDeclaration",
    "jacopy.central.tangent.anholonomy.HolonomicFrameDefinition",
    "jacopy.packages.drinfeld.roytenberg.PsiTwistedFIDeclaration",
    "jacopy.packages.drinfeld.roytenberg.TwistedFIDeclaration",
    "jacopy.packages.drinfeld.tilde_calculus.FISharpPairingSwapDefinition",
    "jacopy.packages.drinfeld.tilde_calculus.NambuMorphismDeclaration",
    "jacopy.packages.generalized.bourbaki_exact.IsotropyDeclaration",
    "jacopy.packages.generalized.bourbaki_exact.SymPartChiSwapDeclaration",
    "jacopy.packages.generalized.bourbaki_precalculus.Axiom914Declaration",
    "jacopy.packages.generalized.bourbaki_severa.PhiIsotropyDeclaration",
    "jacopy.packages.generalized.bourbaki_severa.SymPartCollectDeclaration",
    "jacopy.packages.generalized.bourbaki_structure.BourbakiInvarianceDeclaration",
    "jacopy.packages.generalized.courant_axioms.C3IdentityDeclaration",
    "jacopy.packages.generalized.courant_axioms.CourantInvarianceDeclaration",
    "jacopy.packages.generalized.courant_axioms.DLeibnizDefinition",
    "jacopy.packages.generalized.courant_axioms.DNumericHomogeneityDeclaration",
    "jacopy.packages.generalized.courant_axioms.SkewSwapCompositeDefinition",
    "jacopy.packages.generalized.exact_locality_projector.ProjectorAbsorbsExactFormsDefinition",
    "jacopy.packages.generalized.r_twisted.RFluxClosureDeclaration",
    "jacopy.packages.metric_affine.admissible.AdmissibilityDeclaration",
    "jacopy.packages.metric_affine.admissible.CourantLocalityDefinition",
    "jacopy.packages.metric_affine.admissible.MetricCompatibilityCollection",
    "jacopy.packages.metric_affine.admissible.ModifiedTorsionFreeDeclaration",
    "jacopy.packages.metric_affine.component_workflow.ConcreteDeltaDefinition",
    "jacopy.packages.metric_affine.component_workflow.IndexedSumUnrollDefinition",
    "jacopy.packages.metric_affine.decomposition.BracketFrameDecompositionDefinition",
    "jacopy.packages.metric_affine.decomposition.ConnectionFrameDecompositionDefinition",
    "jacopy.packages.metric_affine.e_koszul.AdmissibilityMetricPairCollection",
    "jacopy.packages.metric_affine.e_koszul.EKoszulDeclaration",
    "jacopy.packages.metric_affine.e_koszul.NullLocalityDefinition",
    "jacopy.packages.metric_affine.metric.MetricCompatibilityDefinition",
    "jacopy.packages.metric_affine.metric.TorsionFreeDefinition",
    "jacopy.packages.poisson.core.PoissonSNDeclaration",
    "jacopy.packages.poisson.nambu.NambuFIDeclaration",
    "jacopy.packages.poisson.symplectic.PoissonOmegaBridgeDeclaration",
    "jacopy.packages.poisson.symplectic.SharpFlatIdentityDeclaration",
    "jacopy.packages.poisson.symplectic.SymplecticClosedDeclaration",
}


def test_assumption_rules_follow_the_contract_or_are_on_the_migration_list():
    found = {f"{c.__module__}.{c.__qualname__}" for c in unlicensed_assumption_classes(_library_definition_classes())}
    new = sorted(found - LEGACY_ASSUMPTION_RULES)
    stale = sorted(LEGACY_ASSUMPTION_RULES - found)
    assert not new, f"assumption rules outside the licence contract: {new} (make them DeclaredRule)"
    assert not stale, f"migrated — delete from LEGACY_ASSUMPTION_RULES: {stale}"


def test_every_declared_rule_names_a_licence():
    for c in _library_definition_classes():
        if issubclass(c, DeclaredRule) and not getattr(c, "__abstractmethods__", None):
            assert isinstance(c.licence, str) and c.licence, c


@pytest.mark.parametrize("flags", [s for n in range(3) for s in itertools.combinations(("jacobi", "antisymmetric", "courant-invariance"), n)])
def test_declaration_matrix(flags):
    S = bare.with_declarations(*flags) if flags else bare
    for f in ("jacobi", "antisymmetric", "courant-invariance"):
        assert declares(S, f) == (f in flags)
    if "courant-invariance" in flags:
        assert is_licensed(Invariance(S))
    else:
        with pytest.raises(MissingDeclarationError):
            Invariance(S)
