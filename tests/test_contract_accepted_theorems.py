"""Theorems the library accepts without deriving them are listed in the result (K-SAG F26 labelling round).

Ten library rules state a THEOREM but are written as a rewrite rule (role ``definition``): the SN evaluations
of ``[π,π]`` (exact and general), the graded Leibniz of ``d`` over ``∧``, the SN orientation, the interior and
the twisted-interior anticommutation, the ``θ`` evaluation of a contraction interior, and the three cited Cartan
theorems (magic formula, ``ι_[X,Y]`` commutator, ``d² = 0``). A result whose chain FIRES one of them lists an
``accepted`` requirement naming the rule: "a theorem the library accepts; not derived in this chain".

* The record is added only where the rule fired (recognised by the step's SEALED rule key, never by a name);
  a result that does not fire it has none.
* It is carried through a citation: a result citing a theorem whose proof fired one carries it too.
* For the three cited Cartan theorems the record names the library prover of the case it derives separately
  (the 1-form case), and names nothing at a degree the library does not derive.
* It changes no verdict: the status is the base's, in default and foundational mode; no citation check, gate or
  kernel reads the kind (a citation is not refused because of it).
* The record's text depends on the rule, not on the names of the atoms (three name sets).
* An accepted theorem is not an assumption of the caller: a result resting on accepted theorems alone says
  "no assumptions of the caller; rests on N accepted library theorem(s), not derived in this chain" on its first
  line, never "assumption-free"; one that also has the caller's assumptions keeps "under the assumptions below"
  with the same addition.
* A caller's class of the same name, marked or not, gets no record (its key names its own class) and cannot
  remove the library rule's.
* Two-way list: the classes marked ``accepted_theorem`` / ``cited_theorem`` are the ten expected ones.
"""
from __future__ import annotations

import ast
import pathlib

import pytest

import jacopy
from jacopy.algebra.derivation import Act
from jacopy.brackets.base import BracketApply
from jacopy.central.objects import forms, functions, p_vectors, vector_fields
from jacopy.central.objects.interior import Interior
from jacopy.central.tangent.exterior import d
from jacopy.central.tangent.tangent_expansion import tangent_engine
from jacopy.core.expr import Integer, Neg, Sum
from jacopy.core.multi_eval import MultiEval
from jacopy.core.registry import PropertyRegistry
from jacopy.core.trust import key_of, record_kind
from jacopy.core.wedge import Wedge
from jacopy.proof import ExpandAndSimplify, UnrollToFoundations
from jacopy.proof.result import prove

NOT_DERIVED = "(a theorem the library accepts; not derived in this chain"
REST_ON = "rests on {n} accepted library theorem(s), not derived in this chain"

#: the ten rules (module path) — the two-way list of ``accepted_theorem`` / ``cited_theorem``
ACCEPTED = {
    "jacopy.packages.poisson.showcase.SNBivectorExactEvalDefinition",
    "jacopy.packages.poisson.showcase.SNBivectorGeneralEvalDefinition",
    "jacopy.central.tangent.cartan_rules.DWedgeLeibnizDefinition",
    "jacopy.central.tangent.schouten.SNOrientationDefinition",
    "jacopy.packages.drinfeld.tilde_calculus.InteriorAnticommuteDefinition",
    "jacopy.packages.generalized.r_twisted.TildeInteriorAnticommuteDefinition",
    "jacopy.packages.generalized.r_twisted.ThetaEvalOfContractionInteriorDefinition",
    "jacopy.central.tangent.cartan_rules.MagicFormulaDefinition",
    "jacopy.central.tangent.cartan_rules.LieIotaCommutatorDefinition",
    "jacopy.central.tangent.cartan_rules.DSquaredZeroDefinition",
}

#: three name sets: the record's text must not depend on them
NAME_SETS = {
    "plain": {"fn": "f g h", "vf": "X Y", "one": "a b c", "two": "w", "three": "t", "pv": ("P2", "Q1")},
    "kedi": {"fn": "kedi kopek serce", "vf": "Tavuk Balik", "one": "inek koyun keci", "two": "at", "three": "esek",
             "pv": ("Kedi2", "Kopek1")},
    "greek": {"fn": "φ ψ χ", "vf": "U V", "one": "α β γ", "two": "μ", "three": "ν", "pv": ("Π2", "Θ1")},
}


def _atoms(names, reg):
    fn = functions(names["fn"], registry=reg)
    vf = vector_fields(names["vf"])
    one = forms(names["one"], degree=1)
    (two,) = forms(names["two"], degree=2)
    (three,) = forms(names["three"], degree=3)
    return fn, vf, one, two, three


def _both(lhs, rhs, eng, reg):
    return (prove(lhs, rhs, engine=eng, registry=reg),
            prove(lhs, rhs, engine=eng, registry=reg, method=UnrollToFoundations(ExpandAndSimplify())))


def _iota(v, x):
    return Act(Interior(v), x)


# --------------------------------------------------------------------------------------------------------- #
# one small proof per rule: (class, display name, default result, foundational result)                       #
# --------------------------------------------------------------------------------------------------------- #

def _c01_sn_exact(names):
    from jacopy.central.tangent.schouten import sn_bracket
    from jacopy.packages.poisson.core import poisson_structure
    from jacopy.packages.poisson.showcase import SNBivectorExactEvalDefinition, showcase_engine

    reg = PropertyRegistry()
    (f, g, h), _, _, _, _ = _atoms(names, reg)
    P = poisson_structure()
    eng = showcase_engine(P, registry=reg, declare_poisson=False)
    rule = SNBivectorExactEvalDefinition(P)
    lhs = MultiEval(sn_bracket(P.pi, P.pi), d(f), d(g), d(h), alternating=True, slot_kind="covector")
    return (SNBivectorExactEvalDefinition, rule.name) + _both(lhs, rule.rewrite(lhs), eng, reg)


def _c02_sn_general(names):
    from jacopy.central.tangent.schouten import sn_bracket
    from jacopy.packages.poisson.core import poisson_structure
    from jacopy.packages.poisson.showcase import SNBivectorGeneralEvalDefinition, showcase_engine

    reg = PropertyRegistry()
    _, _, (a, b, c), _, _ = _atoms(names, reg)
    P = poisson_structure()
    eng = showcase_engine(P, registry=reg, declare_poisson=False)
    rule = SNBivectorGeneralEvalDefinition(P, reg)
    lhs = MultiEval(sn_bracket(P.pi, P.pi), a, b, c, alternating=True, slot_kind="covector")
    return (SNBivectorGeneralEvalDefinition, rule.name) + _both(lhs, rule.rewrite(lhs), eng, reg)


def _c03_dwedge(names):
    from jacopy.central.tangent.cartan_rules import DWedgeLeibnizDefinition

    reg = PropertyRegistry()
    _, _, (a, b, _c), _, _ = _atoms(names, reg)
    eng = tangent_engine(registry=reg)
    rule = DWedgeLeibnizDefinition(reg)
    eng.register(rule)
    return (DWedgeLeibnizDefinition, rule.name) + _both(
        d(Wedge(a, b)), Sum(Wedge(d(a), b), Neg(Wedge(a, d(b)))), eng, reg)


def _c04_sn_orientation(names):
    from jacopy.central.tangent.schouten import SN, SNOrientationDefinition

    reg = PropertyRegistry()
    _atoms(names, reg)
    eng = tangent_engine(registry=reg)
    p2, q1 = names["pv"]
    (P,) = p_vectors(p2, degree=2)
    (Q,) = p_vectors(q1, degree=1)
    lhs = Sum(BracketApply(SN, P, Q), BracketApply(SN, Q, P))
    return (SNOrientationDefinition, SNOrientationDefinition(reg).name) + _both(lhs, Integer(0), eng, reg)


def _c05_interior_anticommute(names):
    from jacopy.packages.drinfeld import tilde_calculus as tc
    from jacopy.packages.poisson.nambu import nambu_structure

    reg = PropertyRegistry()
    _, (X, Y), _, _, t = _atoms(names, reg)
    eng = tc.nambu_tilde_engine(nambu_structure("Π", p=1), reg)
    return (tc.InteriorAnticommuteDefinition, tc.InteriorAnticommuteDefinition.name) + _both(
        _iota(Y, _iota(X, t)), Neg(_iota(X, _iota(Y, t))), eng, reg)


def _c06_tilde_interior(names):
    from jacopy.central.objects.multivector import PVector
    from jacopy.central.objects.tilde_interior import TildeInterior
    from jacopy.packages.generalized.r_twisted import TildeInteriorAnticommuteDefinition
    from jacopy.proof.expansion import ExpansionEngine

    reg = PropertyRegistry()
    _, _, (om, et, _c), _, _ = _atoms(names, reg)
    eng = ExpansionEngine([TildeInteriorAnticommuteDefinition()])

    def ti(a, x):
        return Act(TildeInterior(a), x)

    R = PVector("R", degree=3)
    lhs = Sum(ti(om, ti(et, R)), ti(et, ti(om, R)))
    return (TildeInteriorAnticommuteDefinition, TildeInteriorAnticommuteDefinition.name) + _both(
        lhs, Integer(0), eng, reg)


def _c07_theta_contraction(names):
    from jacopy.central.objects.multivector import PVector
    from jacopy.packages.generalized.poisson_generalized import poisson_base
    from jacopy.packages.generalized.r_twisted import (
        ThetaEvalOfContractionInteriorDefinition,
        TildeContractionAsEvalDefinition,
        r_term,
    )
    from jacopy.proof.expansion import ExpansionEngine

    reg = PropertyRegistry()
    _, _, (om, et, ze), beta, _ = _atoms(names, reg)
    N = poisson_base()
    v = r_term(PVector("R", degree=3), om, et)
    rule = ThetaEvalOfContractionInteriorDefinition(N, reg)
    eng = ExpansionEngine([rule, TildeContractionAsEvalDefinition(reg)])
    lhs = MultiEval(N.pi, ze, _iota(v, beta), alternating=True, slot_kind="covector")
    return (ThetaEvalOfContractionInteriorDefinition, rule.name) + _both(lhs, rule.rewrite(lhs), eng, reg)


def _cartan(names, which, degree):
    from jacopy.central.tangent.cartan import L
    from jacopy.central.tangent.cartan_rules import (
        DSquaredZeroDefinition,
        LieIotaCommutatorDefinition,
        MagicFormulaDefinition,
    )

    reg = PropertyRegistry()
    _, (X, Y), (a, _b, _c), w, _ = _atoms(names, reg)
    x = a if degree == 1 else w
    if which == "magic":
        rule = MagicFormulaDefinition(reg)
        lhs, rhs = L(X, x), Sum(_iota(X, d(x)), d(_iota(X, x)))
    elif which == "lie-iota" and degree == 1:
        # on a 1-form the tangent engine evaluates ``ι_[X,Y] a`` before the commutator fires: the rule alone
        from jacopy.proof.expansion import ExpansionEngine

        rule = LieIotaCommutatorDefinition()
        lhs = _iota(jacopy.lie_bracket(X, Y), x)
        return (type(rule), rule.name) + _both(lhs, rule.rewrite(lhs), ExpansionEngine([rule], registry=reg), reg)
    elif which == "lie-iota":
        rule = LieIotaCommutatorDefinition()
        lhs, rhs = Sum(L(X, _iota(Y, x)), Neg(_iota(Y, L(X, x)))), _iota(jacopy.lie_bracket(X, Y), x)
    else:
        rule = DSquaredZeroDefinition()
        lhs, rhs = d(d(x)), Integer(0)
    eng = tangent_engine(registry=reg)
    eng.register(rule)
    return (type(rule), rule.name) + _both(lhs, rhs, eng, reg)


#: case id -> (builder, the separately proving library prover the record names, or None)
CASES = {
    "01-sn-exact-eval": (_c01_sn_exact, None),
    "02-sn-general-eval": (_c02_sn_general, None),
    "03-d-wedge-leibniz": (_c03_dwedge, None),
    "04-sn-orientation": (_c04_sn_orientation, None),
    "05-interior-anticommute": (_c05_interior_anticommute, None),
    "06-tilde-interior-anticommute": (_c06_tilde_interior, None),
    "07-theta-eval-contraction": (_c07_theta_contraction, None),
    "08-magic-1form": (lambda n: _cartan(n, "magic", 1),
                       "jacopy.central.tangent.cartan.prove_cartan_magic_on_one_forms"),
    "08-magic-2form": (lambda n: _cartan(n, "magic", 2), None),
    "09-lie-iota-1form": (lambda n: _cartan(n, "lie-iota", 1),
                          "jacopy.central.tangent.cartan.prove_L_iota_commutator"),
    "09-lie-iota-2form": (lambda n: _cartan(n, "lie-iota", 2), None),
    "10-d-squared-1form": (lambda n: _cartan(n, "d2", 1),
                           "jacopy.central.tangent.cartan.prove_d_squared_zero_on_one_forms"),
    "10-d-squared-2form": (lambda n: _cartan(n, "d2", 2), None),
}

#: the verdict of every case on the base (``2e60d3c``, measured): (default, foundational) per name set. The one
#: name-dependent foundational verdict is the base's own (logged; this round does not change verdicts)
BASE_VERDICT = {(case, names): ("CLOSED", "CLOSED") for case in CASES for names in NAME_SETS}
BASE_VERDICT[("09-lie-iota-2form", "kedi")] = ("CLOSED", "RESIDUAL")


def _accepted(res, rule_name=None):
    out = [a for a in res.requires if record_kind(a) == "accepted"]
    if rule_name is not None:
        out = [a for a in out if a.name.startswith(f"{rule_name} ")]
    return out


def _fired(res, cls):
    def walk(steps):
        for s in steps:
            yield s
            yield from walk(s.children)

    chain = res.chain
    return chain is not None and any(
        type(k) is tuple and k[:1] == (cls.__name__,) for k in (key_of(s) for s in walk(list(chain.steps))))


_MEMO: dict = {}


def _run(case, names):
    if (case, names) not in _MEMO:
        _MEMO[(case, names)] = CASES[case][0](NAME_SETS[names])
    return _MEMO[(case, names)]


@pytest.mark.parametrize("case", sorted(CASES))
def test_a_fired_accepted_theorem_is_listed_and_the_verdict_is_the_bases(case):
    cls, rule_name, res, found = _run(case, "plain")
    assert (res.status, found.status) == BASE_VERDICT[(case, "plain")]
    assert _fired(res, cls), "the probe must fire the rule"
    recs = _accepted(res, rule_name)
    assert len(recs) == 1, [str(a) for a in res.requires]
    assert str(recs[0]).startswith(f"accepted: {rule_name} {NOT_DERIVED}") and str(recs[0]).endswith(")")
    assert f"  requires {recs[0]}" in res.summary().splitlines()
    # the foundational transcript lists it too
    assert _fired(found, cls)
    assert len(_accepted(found, rule_name)) == 1, [str(a) for a in found.requires]


@pytest.mark.parametrize("case", sorted(CASES))
def test_the_cited_cartan_theorems_name_the_case_the_library_proves_separately(case):
    _cls, rule_name, res, _found = _run(case, "plain")
    prover = CASES[case][1]
    (rec,) = _accepted(res, rule_name)
    if prover is None:
        assert "proved separately" not in rec.name, rec.name
    else:
        assert f"; this case is proved separately by {prover}" in rec.name, rec.name


@pytest.mark.parametrize("names", ["kedi", "greek"])
@pytest.mark.parametrize("case", sorted(CASES))
def test_the_record_does_not_depend_on_the_atom_names(case, names):
    cls, rule_name, res, found = _run(case, names)
    _, _, plain, _ = _run(case, "plain")
    assert (res.status, found.status) == BASE_VERDICT[(case, names)]
    # listed exactly where the rule fired (which rules fire may depend on the names: the base's canonical order),
    # with the text of the plain name set
    for r in (res, found):
        assert len(_accepted(r, rule_name)) == (1 if _fired(r, cls) else 0), [str(a) for a in r.requires]
        assert {str(a) for a in _accepted(r, rule_name)} <= {str(a) for a in _accepted(plain, rule_name)}
    assert _fired(res, cls) or (case, names) == ("09-lie-iota-2form", "kedi")


def test_a_result_that_does_not_fire_an_accepted_theorem_lists_none():
    from jacopy.central.tangent.cartan_rules import (
        DSquaredZeroDefinition,
        DWedgeLeibnizDefinition,
        LieIotaCommutatorDefinition,
        MagicFormulaDefinition,
    )

    reg = PropertyRegistry()
    (f, h, _g), (X, _Y), (a, _b, _c), _, _ = _atoms(NAME_SETS["plain"], reg)
    # the always-on tangent engine carries the SN orientation; the four Cartan rules are registered here
    eng = tangent_engine(registry=reg)
    for rule in (MagicFormulaDefinition(reg), LieIotaCommutatorDefinition(), DSquaredZeroDefinition(),
                 DWedgeLeibnizDefinition(reg)):
        eng.register(rule)
    for lhs, rhs in ((Act(X, Sum(f, h)), Sum(Act(X, f), Act(X, h))), (d(Sum(f, h)), Sum(d(f), d(h))),
                     (_iota(X, Sum(a, a)), Sum(_iota(X, a), _iota(X, a)))):
        res = prove(lhs, rhs, engine=eng, registry=reg)
        assert res.status == "CLOSED", res.summary()
        assert res.chain is not None and len(res.chain.steps) > 0
        assert _accepted(res) == [], [str(x) for x in res.requires]
        assert "accepted library theorem" not in res.summary()


def test_the_summary_says_no_assumptions_of_the_caller_when_only_accepted_theorems_are_listed():
    _cls, rule_name, res, _found = _run("04-sn-orientation", "plain")
    assert res.status == "CLOSED"
    assert all(record_kind(a) == "accepted" for a in res.requires), [str(a) for a in res.requires]
    n = len({key_of(a) for a in res.requires})
    first = res.summary().splitlines()[0]
    assert first.endswith("  — no assumptions of the caller; " + REST_ON.format(n=n)), first
    assert "assumption-free" not in first and "under the assumptions below" not in first


def test_the_summary_keeps_the_callers_assumptions_and_adds_the_accepted_theorems():
    _cls, rule_name, res, _found = _run("01-sn-exact-eval", "plain")
    assert res.status == "CLOSED"
    others = [a for a in res.requires if record_kind(a) != "accepted"]
    assert others, "the probe's result carries other requirements"
    n = len({key_of(a) for a in _accepted(res)})
    assert n >= 1
    first = res.summary().splitlines()[0]
    assert first.endswith("  — under the assumptions below; " + REST_ON.format(n=n)), first


def test_the_record_is_carried_through_a_citation_and_the_citation_is_not_refused():
    from jacopy.central.tangent.schouten import SN, SNOrientationDefinition
    from jacopy.proof.chain import ProofChain
    from jacopy.proof.expansion import ExpansionEngine
    from jacopy.proof.theorems import Theorem, TheoremDefinition, check_citation

    reg = PropertyRegistry()
    (P,) = p_vectors("P2", degree=2)
    (Q,) = p_vectors("Q1", degree=1)
    rule_name = SNOrientationDefinition(reg).name
    r1 = prove(BracketApply(SN, Q, P), Neg(BracketApply(SN, P, Q)), engine=tangent_engine(registry=reg),
               registry=reg)
    assert r1.status == "CLOSED"
    assert len(_accepted(r1, rule_name)) == 1
    th = Theorem(name="sn_orient_P2_Q1", statement="[Q1,P2]_SN = -[P2,Q1]_SN", lhs=r1.goal.lhs, rhs=r1.goal.rhs,
                 proof=ProofChain(list(r1.chain.steps)), generality="generic-function").with_structural_requires(reg)
    assert [record_kind(a) for a in th.requires] == ["accepted"]
    assert not th.legacy
    # no SN orientation rule in the citing engine: only the citation
    eng2 = ExpansionEngine([TheoremDefinition(th)], registry=reg)
    assert check_citation(th, eng2, registry=reg).ok
    r2 = prove(BracketApply(SN, Q, P), Neg(BracketApply(SN, P, Q)), engine=eng2, registry=reg)
    assert r2.status == "CLOSED", r2.summary()
    assert not _fired(r2, SNOrientationDefinition)
    assert [str(a) for a in _accepted(r2, rule_name)] == [str(a) for a in _accepted(r1, rule_name)]
    assert not any("accepted" in str(c) for c in r2.closes_if)


def test_a_callers_class_of_the_same_name_gets_no_record_and_removes_none():
    from jacopy.central.tangent import cartan_rules as lib
    from jacopy.central.tangent.cartan import L
    from jacopy.proof.expansion import Definition

    class DSquaredZeroDefinition(Definition):  # the library rule's class name, the caller's class
        accepted_theorem = True
        cited_theorem = True

        def __init__(self):
            self.name = "caller d d = 0"

        def matches(self, expr):
            return isinstance(expr, Act) and isinstance(expr.arg, Act) and lib.DSquaredZeroDefinition._tm_d(
                expr.op) and lib.DSquaredZeroDefinition._tm_d(expr.arg.op)

        def rewrite(self, expr):
            return Integer(0)

    class MagicFormulaDefinition(lib.MagicFormulaDefinition):  # the caller's subclass, unmarked
        accepted_theorem = False
        cited_theorem = False

    reg = PropertyRegistry()
    _, (X, _Y), _, w, _ = _atoms(NAME_SETS["plain"], reg)
    eng = tangent_engine(registry=reg)
    eng.register(DSquaredZeroDefinition())
    res = prove(d(d(w)), Integer(0), engine=eng, registry=reg)
    assert any(record_kind(a) == "caller" for a in res.requires), res.summary()  # the caller's rule fired
    assert _accepted(res) == [], [str(a) for a in res.requires]
    eng = tangent_engine(registry=reg)
    eng.register(MagicFormulaDefinition(reg))
    res = prove(L(X, w), Sum(_iota(X, d(w)), d(_iota(X, w))), engine=eng, registry=reg)
    assert _accepted(res) == [], [str(a) for a in res.requires]
    # the library's rules are still listed
    for case in ("10-d-squared-2form", "08-magic-2form"):
        cls, rule_name, lres, _found = CASES[case][0](NAME_SETS["plain"])
        assert len(_accepted(lres, rule_name)) == 1


def _marked_classes():
    root = pathlib.Path(jacopy.__file__).resolve().parent
    out, names = set(), {}
    for path in sorted(root.rglob("*.py")):
        mod = ".".join(path.relative_to(root.parent).with_suffix("").parts)
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.ClassDef):
                continue
            names.setdefault(node.name, []).append(f"{mod}.{node.name}")
            for st in node.body:
                if isinstance(st, ast.Assign) and any(getattr(t, "id", None) in ("accepted_theorem", "cited_theorem")
                                                      for t in st.targets) \
                        and isinstance(st.value, ast.Constant) and st.value.value is True:
                    out.add(f"{mod}.{node.name}")
    return out, names


def test_the_marked_classes_are_the_ten_accepted_theorems():
    """Two-way list; the record is recognised by the first element of the rule's sealed key (its class name), so
    each of the ten class names is unique in the library."""
    marked, names = _marked_classes()
    assert marked == ACCEPTED, marked ^ ACCEPTED
    for path in ACCEPTED:
        assert names[path.rsplit(".", 1)[1]] == [path]


def test_no_verification_path_reads_the_accepted_kind():
    """The citation check, the kernel, the oracle and the replay never name the kind: an ``accepted`` record is
    display and record only."""
    root = pathlib.Path(jacopy.__file__).resolve().parent
    paths = sorted((root / "proof" / "kernel").rglob("*.py")) + sorted((root / "oracle").rglob("*.py")) + [
        root / "proof" / "theorems.py", root / "proof" / "replay.py"]
    hits = []
    for path in paths:
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Constant) and node.value == "accepted":
                hits.append(str(path.relative_to(root)))
    assert hits == []
    from jacopy.proof import result

    assert "accepted" in result.ASSUMPTION_KINDS
    assert "accepted" not in result.UNVERIFYING_KINDS
    assert "accepted" not in result._ENGINE_ZERO_REFUSED
