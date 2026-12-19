"""Gate round 5 findings in the contract layer (S-18, K-61 ... K-66) and
the oracle's treatment of hypotheses, each as a general test."""

from __future__ import annotations

import copy
import importlib
import pickle

import pytest

pytest.importorskip("sympy")  # this module exercises jacopy.oracle (the optional "oracle" extra)

from jacopy.central.algebroid import algebroid
from jacopy.central.algebroid.declarations import AntisymmetryDeclaration
from jacopy.central.algebroid.operators import SectionMap
from jacopy.central.objects import Bundle
from jacopy.core.expr import Integer, Neg, Product, Rational, Sum, Symbol
from jacopy.core.trust import rule_key, rule_owner, same_value
from jacopy.errors import JacoPyAttributeError, JacoPyError
from jacopy.oracle.check import check_equal
from jacopy.packages.drinfeld.tilde_calculus import NambuMorphismDeclaration
from jacopy.packages.poisson.core import PoissonSNDeclaration, poisson_structure
from jacopy.packages.poisson.nambu import NambuFIDeclaration, nambu_structure
from jacopy.proof.chain import ProofChain
from jacopy.proof.declarations import LEGACY_LICENCES, DeclaredRule, rule_licence_label
from jacopy.proof.expansion import Definition, ExpansionEngine, ExplicitAssumption
from jacopy.proof.result import prove
from jacopy.proof.theorems import Theorem, TheoremDefinition, check_citation

# --------------------------------------------------------------------- #
# S-18: the licence owner is the structure the rule was built for       #
# --------------------------------------------------------------------- #


def _structure_for(qualname, flag, declared):
    decl = (flag,) if declared else ()
    if ".poisson.core." in qualname:
        return poisson_structure("π", declare=decl)
    if ".drinfeld." in qualname or ".poisson.nambu." in qualname:
        return nambu_structure("Π", p=1, declare=decl)
    return algebroid("E", Bundle("E"), declare=decl)


def _legacy_class(qualname):
    mod, name = qualname.rsplit(".", 1)
    return getattr(importlib.import_module(mod), name)


@pytest.mark.parametrize("qualname", sorted(LEGACY_LICENCES), ids=lambda q: q.rsplit(".", 1)[1])
def test_every_legacy_licence_rule_seals_the_structure_it_was_built_for(qualname):
    flag = LEGACY_LICENCES[qualname]
    cls = _legacy_class(qualname)
    bare = _structure_for(qualname, flag, declared=False)
    declaring = _structure_for(qualname, flag, declared=True)
    rule = cls(bare)
    assert rule_owner(rule) is bare  # the owner IS the structure it operates on
    label = rule_licence_label(rule)
    assert label == "hypothesis"  # the structure does not declare it
    with pytest.raises(JacoPyAttributeError):
        rule.owner = declaring
    assert rule_owner(rule) is bare and rule_licence_label(rule) == label
    # vars() bypasses __setattr__, and still changes nothing
    vars(rule)["owner"] = declaring
    assert rule_owner(rule) is bare and rule_licence_label(rule) == label
    # copies are the same rule (same sealed owner)
    for clone in (copy.copy(rule), copy.deepcopy(rule), pickle.loads(pickle.dumps(cls(bare)))):
        assert rule_licence_label(clone) == "hypothesis"
    assert rule_licence_label(cls(declaring)) == "declared"


def test_a_declared_rule_owner_cannot_be_moved():
    D = algebroid("D", Bundle("D"), declare=("courant-invariance",))
    D2 = algebroid("D2", Bundle("D2"), declare=("courant-invariance",))
    X = Symbol("x_s18")

    class Mine(DeclaredRule):
        licence = "courant-invariance"
        name = "mine"

        def __init__(self, owner):
            self.owner = owner

        def matches(self, e):
            return e == X

        def rewrite(self, e):
            return Integer(0)

    r = Mine(D)
    with pytest.raises(JacoPyAttributeError):
        r.owner = D2
    assert rule_owner(r) is D
    step = ExpansionEngine([r]).expand_once(X)[1]
    assert step.owner is D


def test_the_s18_attack_no_longer_yields_declared():
    E = algebroid("E", Bundle("E"))
    D = algebroid("D", Bundle("D"), declare=("antisymmetric",))
    (u,) = E.sections("u")
    r = AntisymmetryDeclaration(E)
    with pytest.raises(JacoPyAttributeError):
        r.owner = D
    res = prove(E.bracket(u, u), Integer(0), engine=ExpansionEngine([r]))
    assert not any(a.kind == "declared" for a in res.requires)
    assert any(a.kind == "hypothesis" and a.owner is E for a in res.requires)


# --------------------------------------------------------------------- #
# K-61: the citation key is sealed and a caller's rule names its class  #
# --------------------------------------------------------------------- #


def test_the_key_does_not_follow_a_later_name():
    E = algebroid("E", Bundle("E"), declare=("antisymmetric",))
    r = AntisymmetryDeclaration(E)
    key = r.key
    with pytest.raises(JacoPyAttributeError):
        r.name = "something else entirely"  # a constructed rule is an immutable value (round 10)
    assert r.key == key == rule_key(r)
    with pytest.raises(JacoPyAttributeError):
        r.identity = ("AntisymmetryDeclaration", "spoof")


def test_a_caller_rule_cannot_carry_a_library_key():
    E = algebroid("E", Bundle("E"), declare=("antisymmetric",))
    lib = AntisymmetryDeclaration(E)

    class Spoof(Definition):
        role = "assumption"
        name = lib.name
        identity = lib.key  # claims the library rule's key

        def matches(self, e):
            return False

        def rewrite(self, e):  # pragma: no cover
            return e

    spoof = Spoof()
    assert spoof.key != lib.key and spoof.key[0] == "caller-rule"
    # a theorem resting on the library axiom is not citable in an engine
    # that registers only the spoof
    (u,) = E.sections("u")
    res = prove(E.bracket(u, u), Integer(0), engine=ExpansionEngine([lib]))
    th = Theorem("uu", "[u,u] = 0", E.bracket(u, u), Integer(0), res.chain).with_structural_requires()
    assert not check_citation(th, ExpansionEngine([spoof])).ok


# --------------------------------------------------------------------- #
# K-62: fire_at_root checks a citation like registration does           #
# --------------------------------------------------------------------- #


def test_fire_at_root_does_not_fire_an_uncitable_theorem():
    D = algebroid("D", Bundle("D"), declare=("antisymmetric",))
    (u,) = D.sections("u")
    r = prove(D.bracket(u, u), Integer(0), engine=ExpansionEngine([AntisymmetryDeclaration(D)]))
    th = Theorem("uu", "[u,u]_D = 0", D.bracket(u, u), Integer(0), r.chain).with_structural_requires()
    eng = ExpansionEngine([])
    assert not check_citation(th, eng).ok
    assert eng.fire_at_root(TheoremDefinition(th), D.bracket(u, u)) is None
    # where it is citable it fires
    eng2 = ExpansionEngine([AntisymmetryDeclaration(D)])
    assert eng2.fire_at_root(TheoremDefinition(th), D.bracket(u, u)) is not None


# --------------------------------------------------------------------- #
# K-63: SectionMap identity                                             #
# --------------------------------------------------------------------- #


class _AnyEq(Bundle):
    def __eq__(self, other):
        return True

    __hash__ = Bundle.__hash__


def test_section_map_identity_never_asks_a_bundles_eq():
    E, F = Bundle("E"), Bundle("F")
    assert SectionMap("Φ", E, F) == SectionMap("Φ", Bundle("E"), Bundle("F"))
    assert SectionMap("Φ", _AnyEq("X"), F) != SectionMap("Φ", E, F)
    assert hash(SectionMap("Φ", E, F)) == hash(SectionMap("Φ", Bundle("E"), Bundle("F")))


# --------------------------------------------------------------------- #
# K-64: numerals are exact                                              #
# --------------------------------------------------------------------- #


@pytest.mark.parametrize("bad", [0.5, 1.9, -2.25, float("nan"), "3", 1 + 2j])
def test_numerals_refuse_non_integers(bad):
    with pytest.raises((JacoPyError, TypeError, ValueError)):
        Integer(bad)
    with pytest.raises((JacoPyError, TypeError, ValueError)):
        Rational(bad, 3)


def test_numerals_accept_exact_integers():
    assert Integer(2.0) == Integer(2) and Rational(6.0, 4) == Rational(3, 2)


# --------------------------------------------------------------------- #
# K-65: every pickle protocol                                           #
# --------------------------------------------------------------------- #


def _public_objects():
    x = Symbol("x")
    D = algebroid("D", Bundle("D"), declare=("lie",))
    u, v = D.sections("u v")
    res = prove(Sum(D.bracket(v, u), D.bracket(u, v)), Integer(0), engine=ExpansionEngine([AntisymmetryDeclaration(D)]))
    th = Theorem("t", "t", res.goal.lhs, res.goal.rhs, res.chain).with_structural_requires()
    return {
        "Sum": Sum(x, Integer(0), Rational(1, 3)),
        "Neg/Product": Neg(Product(Integer(2), x)),
        "Bundle": Bundle("E"),
        "Algebroid": D,
        "PoissonStructure": poisson_structure("π", declare=("poisson",)),
        "ProofResult": res,
        "ProofChain": res.chain,
        "ProofStep": res.chain.steps[0],
        "Theorem": th,
        "Assumption": res.requires[0],
        "DeclaredRule-like rule": AntisymmetryDeclaration(D),
        "ExplicitAssumption": ExplicitAssumption(x, Integer(0)),
        "SectionMap": SectionMap("Φ", Bundle("E"), Bundle("F")),
    }


@pytest.mark.parametrize("protocol", range(pickle.HIGHEST_PROTOCOL + 1))
def test_public_objects_round_trip_through_every_pickle_protocol(protocol):
    for name, obj in _public_objects().items():
        back = pickle.loads(pickle.dumps(obj, protocol=protocol))
        assert type(back) is type(obj), name
        if isinstance(obj, (Sum, Neg, Bundle, SectionMap)):
            assert back == obj, name
        if isinstance(obj, Definition):
            assert rule_licence_label(back) == rule_licence_label(obj), name
        if isinstance(obj, ProofChain):
            assert [s.licence_label for s in back.steps] == [s.licence_label for s in obj.steps], name


# --------------------------------------------------------------------- #
# K-66: same_value agrees with == on numerals                           #
# --------------------------------------------------------------------- #


class _MyInt(Integer):
    @property
    def value(self):
        return 5


def test_same_value_agrees_with_eq_on_numerals():
    for a, b in [(Integer(5), Integer(5)), (Rational(1, 2), Rational(2, 4)), (_MyInt(5), Integer(5)),
                 (_MyInt(3), Integer(5)), (Integer(2), Rational(4, 2))]:
        assert same_value(a, b) == (a == b), (a, b)


# --------------------------------------------------------------------- #
# Gate 1 round 5: a hypothesis is a CONSTRAINT on the oracle's models   #
# --------------------------------------------------------------------- #


def test_a_hypothesis_premise_constrains_the_models():
    # A declares nothing; [v,u] + [u,v] = 0 rests on the antisymmetry
    # HYPOTHESIS, which the default (bare) model violates: the verdict
    # must not be a fake DISAGREE
    A = algebroid("A", Bundle("A"))
    u, v = A.sections("u v")
    lhs = Sum(A.bracket(v, u), A.bracket(u, v))
    res = prove(lhs, Integer(0), engine=ExpansionEngine([AntisymmetryDeclaration(A)]))
    assert [a.kind for a in res.requires] == ["hypothesis"]
    for kw in (dict(requires=res.requires), dict(chain=res.chain)):
        rep = check_equal(lhs, Integer(0), owners=[A], **kw)
        assert rep.verdict == "AGREE", (kw, str(rep))  # the models satisfy the hypothesis


def test_an_unmodelled_hypothesis_is_unsupported():
    from jacopy.central.objects import forms, vector_fields
    from jacopy.central.tangent.exterior import d
    from jacopy.core.multi_eval import MultiEval
    from jacopy.packages.poisson.symplectic import SymplecticStructure, symplectic_engine

    (omega,) = forms("ω", degree=2)
    S = SymplecticStructure(omega)
    X, Y, Z = vector_fields("X Y Z")
    lhs = MultiEval(d(omega), X, Y, Z)
    res = prove(lhs, Integer(0), engine=symplectic_engine(S))
    assert any(a.kind == "hypothesis" for a in res.requires)
    rep = check_equal(lhs, Integer(0), owners=[S], requires=res.requires)
    assert rep.verdict == "UNSUPPORTED", str(rep)


# --------------------------------------------------------------------- #
# Gate 1 round 5 #2: bundle-keyed containers never ask a bundle         #
# --------------------------------------------------------------------- #


class _LyingHash(Bundle):
    def __eq__(self, other):
        return True

    def __hash__(self):
        return 0


def test_bundle_map_and_set_key_by_library_identity():
    from jacopy.core.trust import BundleMap, BundleSet

    m = BundleMap()
    m[Bundle("E")] = 1
    assert _LyingHash("F") not in m and m.get(_LyingHash("E")) is None
    assert Bundle("E") in m and m[Bundle("E")] == 1
    s = BundleSet([Bundle("E"), _LyingHash("E"), Bundle("E")])
    assert len(s) == 2
