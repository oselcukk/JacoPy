"""K-SAG Faz 2.5 round 4, lane P4: the core proof kernel.

* K4X-A S-1: every premise of a composite inference goes through THE
  kernel (``certify``) — ``AgreementOnGenerators`` never mints
  ``lhs(g) = rhs(g)`` (nor ``lhs = rhs``) over a sub-chain the kernel did
  not certify.
"""

from __future__ import annotations

import pytest

import jacopy
from jacopy.central.objects import functions, vector_fields
from jacopy.central.tangent.engine import tangent_engine
from jacopy.core.expr import Integer, Neg, Sum
from jacopy.core.registry import PropertyRegistry
from jacopy.proof import AgreementOnGenerators, ExpandAndSimplify, PortfolioStrategy, Strategy, UnrollToFoundations
from jacopy.proof.chain import ProofChain
from jacopy.proof.result import prove
from jacopy.proof.step import ProofStep
from jacopy.proof.theorems import Theorem
from jacopy.proof.validity import GenericFunctions
from jacopy.proof.verifier import prove_operator_equation


@pytest.fixture(scope="module")
def env():
    reg = PropertyRegistry()
    g, h = functions("g h", registry=reg)
    X, Y = vector_fields("X Y")
    eng = tangent_engine(registry=reg)
    return dict(reg=reg, g=g, h=h, X=X, Y=Y, eng=eng)


class EmptyChain(Strategy):
    """A caller's (buggy) sub-strategy: proposes an empty chain."""

    name = "EmptyChain"

    def prove(self, lhs, rhs, *, registry=None, engine=None):
        return ProofChain()


class OtherGoal(Strategy):
    """A caller's sub-strategy returning the library's own minted chain of a
    DIFFERENT true goal (``h - h = 0``): non-empty, every step minted."""

    name = "OtherGoal"

    def __init__(self, h):
        self._h = h

    def prove(self, lhs, rhs, *, registry=None, engine=None):
        return ExpandAndSimplify().prove(Sum(self._h, Neg(self._h)), Integer(0), registry=registry, engine=engine)


class Delegate(Strategy):
    """A caller's sub-strategy that proposes the library's own chain."""

    name = "Delegate"

    def prove(self, lhs, rhs, *, registry=None, engine=None):
        return ExpandAndSimplify().prove(lhs, rhs, registry=registry, engine=engine)


class HandBuilt(Strategy):
    """A caller's sub-strategy that writes the premise as one hand-built step."""

    name = "HandBuilt"

    def prove(self, lhs, rhs, *, registry=None, engine=None):
        return ProofChain([ProofStep(lhs, rhs, rule="trust me", justification="the caller's word")])


class _Gens:
    def __init__(self, gens):
        self.generators = tuple(gens)


def _algebras(env, *avoid):
    return (GenericFunctions(avoid=avoid), _Gens((env["g"],)))


def test_agreement_never_closes_over_an_uncertified_sub_proof(env):
    """K4X-A S-1: ``X = Y`` and ``X = 0`` with a sub-strategy that proposes
    an empty chain, or a minted chain of another goal, never close — on any
    algebra, through ``prove`` and ``prove_operator_equation``, and the
    record built from the chain is not a replayed proof. (Wrong fix: a
    check of ``len(sub_chain) > 0`` only — ``OtherGoal`` stays closed.)"""
    reg, eng, X, Y, h = env["reg"], env["eng"], env["X"], env["Y"], env["h"]
    for sub in (EmptyChain(), OtherGoal(h)):
        for rhs in (Y, Integer(0)):
            for alg in _algebras(env, X, Y):
                for method in (AgreementOnGenerators(alg, sub_strategy=sub),
                               PortfolioStrategy([AgreementOnGenerators(alg, sub_strategy=sub)]),
                               UnrollToFoundations(AgreementOnGenerators(alg, sub_strategy=sub))):
                    res = prove(X, rhs, engine=eng, registry=reg, method=method)
                    assert res.status not in ("CLOSED", "UNVERIFIED"), (type(sub).__name__, rhs, alg, method, res)
        r = prove_operator_equation(X, Y, GenericFunctions(avoid=(X, Y)), registry=reg, engine=eng, sub_strategy=sub)
        assert not r.closed, r
        thm = Theorem("X_is_Y", "X = Y", X, Y, r.chain).with_structural_requires(reg)
        assert not thm.chain_replayed


def test_agreement_closes_over_a_certified_sub_proof(env):
    """The correct twin: ``L_X = X`` on functions closes with the default
    sub-strategy and with a caller's sub-strategy that proposes the
    library's chain; the wrong ``L_X = Y`` does not."""
    reg, eng, X, Y = env["reg"], env["eng"], env["X"], env["Y"]
    L = jacopy.lie_derivative(X)
    for sub in (None, Delegate()):
        for alg in _algebras(env, X, Y):
            assert prove(L, X, engine=eng, registry=reg, method=AgreementOnGenerators(alg, sub_strategy=sub)).closed
            assert not prove(L, Y, engine=eng, registry=reg,
                             method=AgreementOnGenerators(alg, sub_strategy=sub)).closed
    assert prove_operator_equation(L, X, _Gens((env["g"],)), registry=reg, engine=eng, sub_strategy=Delegate()).closed


def test_an_unverified_premise_leaves_the_conclusion_unverified(env):
    """A premise the kernel judges UNVERIFIED (a hand-built step that replays
    into it) makes the operator equation UNVERIFIED, never CLOSED; on a
    false premise it never reaches the goal."""
    reg, eng, X, Y = env["reg"], env["eng"], env["X"], env["Y"]
    L = jacopy.lie_derivative(X)
    for alg in _algebras(env, X, Y):
        res = prove(L, X, engine=eng, registry=reg, method=AgreementOnGenerators(alg, sub_strategy=HandBuilt()))
        assert res.status == "UNVERIFIED", res
        assert any("trust me" in a.name for a in res.legacy), res.requires
        bad = prove(X, Y, engine=eng, registry=reg, method=AgreementOnGenerators(alg, sub_strategy=HandBuilt()))
        assert bad.status != "CLOSED", bad


#: producers that attach children under a step they mint WITHOUT a kernel
#: premise check, and why the children are not the step's licence
_MINTS_OVER_UNCERTIFIED_CHILDREN = {
    # a fired rule's step: the licence is the rule (its firing gate, its
    # citation); the children are the rule's side normalization and, in
    # foundational mode, its derivation transcript — a cited theorem's
    # GENERIC proof, not a chain of this rewrite — whose own records are
    # walked by the classification
    ("jacopy/proof/expansion.py", "_build_step"),
    # a whole-expression wrapper of ONE minted local step (the same event at
    # a larger site) and the reversal of a minted step: the child is the
    # step's own twin, not a premise
    ("jacopy/proof/result.py", "_whole_step"),
    ("jacopy/proof/result.py", "_reversed_step"),
    # THE kernel's inference producer: its premises are the record's, the
    # rule's checker runs before it (no library caller attaches children)
    ("jacopy/proof/kernel/record.py", "_infer"),
    # a modulo citation's normalization step NF(expr - lhs): its children are
    # normalize's OWN recorded chain from that seed to that normal form (one
    # library producer, connected by construction; no proposer in between)
    ("jacopy/proof/theorems.py", "rewrite"),
}


def _mint_and_attach_sites():
    import ast
    import pathlib

    root = pathlib.Path(jacopy.__file__).resolve().parent
    out = []
    for path in sorted(root.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for fn in ast.walk(tree):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            called = set()
            for node in ast.walk(fn):
                if isinstance(node, ast.Call):
                    f = node.func
                    name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", None)
                    called.add(name)
                    if name == "ProofStep" and (len(node.args) >= 5 or any(k.arg == "children" for k in node.keywords)):
                        called.add("add_child")  # children given to the constructor
            if "add_child" in called and called & {"_mint", "_infer"}:
                rel = path.relative_to(root.parent).as_posix()
                out.append((rel, fn.name, "certified_premise" in called))
    return out


def test_every_minted_conclusion_over_sub_proofs_certifies_them():
    """Ratchet (K4X-A S-1 copy scan): a library function that mints a step
    and attaches children under it certifies those children through THE
    kernel (``certified_premise``), unless it is listed with the reason its
    children are not the step's licence."""
    sites = _mint_and_attach_sites()
    assert ("jacopy/proof/strategies.py", "prove", True) in sites, sites  # the scanner sees the known site
    bad = [(p, n) for p, n, ok in sites if not ok and (p, n) not in _MINTS_OVER_UNCERTIFIED_CHILDREN]
    assert not bad, bad
    stale = _MINTS_OVER_UNCERTIFIED_CHILDREN - {(p, n) for p, n, _ in sites}
    assert not stale, stale


def _graded_pair(degree):
    from jacopy.core.expr import Symbol
    from jacopy.core.properties import Graded

    g, h = Symbol("g"), Symbol("h")
    reg = PropertyRegistry()
    reg.declare(g, Graded(degree))
    reg.declare(h, Graded(degree))
    return g, h, reg


def test_a_chain_carried_to_a_registry_that_contradicts_it_does_not_close():
    """K2 K-2 (treated as S): ``g·h = h·g`` closed with ``g, h`` even is no
    proof where ``g, h`` are odd (there ``g·h = −h·g``). ``from_chain`` and
    ``from_theorem`` in the odd registry refuse it — the same judgment as
    the citation of the same record (``cite``); the correct twins (the
    chain in its own registry, in a registry that declares the same and
    more, and the true odd identity) close. (Wrong fix: comparing only the
    goal's symbols' kinds — both registries type ``g``, ``h`` alike.)"""
    from jacopy.core.expr import Product, Symbol
    from jacopy.core.properties import Graded
    from jacopy.proof.result import Goal, ProofResult
    from jacopy.proof.theorems import TheoremBook, check_citation, cite

    g, h, even = _graded_pair(0)
    _, _, odd = _graded_pair(1)
    lhs, rhs = Product(g, h), Product(h, g)
    r = prove(lhs, rhs, engine=tangent_engine(registry=even), registry=even)
    assert r.closed, r
    assert not prove(lhs, rhs, engine=tangent_engine(registry=odd), registry=odd).closed
    assert prove(lhs, Neg(rhs), engine=tangent_engine(registry=odd), registry=odd).closed

    carried = ProofResult.from_chain(r.chain, Goal(lhs, rhs), registry=odd)
    assert carried.status == "RESIDUAL", carried
    assert "registry" in carried.reason, carried.reason
    thm = Theorem("gh", "g h = h g", lhs, rhs, r.chain).with_structural_requires(even)
    assert ProofResult.from_theorem(thm, registry=odd).status == "RESIDUAL"
    # the citation's judgment of the same record agrees
    assert not check_citation(thm, tangent_engine(registry=odd), registry=odd).ok
    book = TheoremBook()
    book.add(thm)
    assert not prove(lhs, rhs, engine=cite(tangent_engine(registry=odd), book, "gh"), registry=odd).closed

    # a chain that CITES the even record carries the citation's registry reads
    # on its own step: carried to the odd registry it is refused too
    from jacopy.proof.expansion import ExpansionEngine

    by_citation = prove(lhs, rhs, engine=cite(ExpansionEngine([]), book, "gh"), registry=even,
                        simplify_normal_forms=False)
    assert by_citation.closed and any(s.rule.startswith("theorem gh") for s in by_citation.chain.steps)
    assert ProofResult.from_chain(by_citation.chain, Goal(lhs, rhs), registry=odd).status == "RESIDUAL"
    assert ProofResult.from_chain(by_citation.chain, Goal(lhs, rhs), registry=even).closed

    # correct twins
    assert ProofResult.from_chain(r.chain, Goal(lhs, rhs), registry=even).closed
    assert ProofResult.from_theorem(thm, registry=even).closed
    more = PropertyRegistry()
    more.declare(g, Graded(0))
    more.declare(h, Graded(0))
    more.declare(Symbol("k"), Graded(1))
    assert ProofResult.from_chain(r.chain, Goal(lhs, rhs), registry=more).closed


def test_a_premise_carried_from_another_registry_is_refused():
    """The premise check (K4X-A S-1) and the registry check (K2 K-2) are one
    kernel: a premise chain proved in another registry is refused."""
    from jacopy.core.expr import Product

    g, h, even = _graded_pair(0)
    _, _, odd = _graded_pair(1)
    even_chain = prove(Product(g, h), Product(h, g), engine=tangent_engine(registry=even), registry=even).chain

    from jacopy.proof.result import Goal, certified_premise
    from jacopy.errors import ProofFailure

    with pytest.raises(ProofFailure, match="registry"):
        certified_premise(Goal(Product(g, h), Product(h, g)), even_chain, registry=odd)
    assert certified_premise(Goal(Product(g, h), Product(h, g)), even_chain, registry=even)


@pytest.fixture(scope="module")
def graded():
    from jacopy.central.objects import forms, p_vectors

    reg = PropertyRegistry()
    f, g = functions("f g", registry=reg)
    X, Y = vector_fields("X Y")
    (al,) = forms("alpha", degree=1)
    (om,) = forms("omega", degree=2)
    (P,) = p_vectors("P", degree=2)
    return dict(reg=reg, f=f, g=g, X=X, Y=Y, al=al, om=om, P=P, eng=tangent_engine(registry=reg))


def test_an_inhomogeneous_side_is_compared_in_its_graded_algebra(graded):
    """T2a M-1 / K3 M-1: a side of Ω^• or Λ^• of no single degree is compared
    with the other side in the SAME graded algebra (the sum typing's reading:
    a function is a 0-form / 0-vector, a vector a 1-vector) — true identities
    close, false twins do not, and two kinds of no common algebra stay
    INVALID."""
    from jacopy.algebra.derivation import Act
    from jacopy.central.objects.interior import Interior
    from jacopy.central.tangent.schouten import sn_bracket
    from jacopy.core.pairing import Pairing

    G = graded
    reg, eng, f, g, X, Y, al, om, P = (G[k] for k in ("reg", "eng", "f", "g", "X", "Y", "al", "om", "P"))

    def status(l, r):
        return prove(l, r, engine=eng, registry=reg).status

    true = [
        (Sum(Sum(X, f), Neg(f)), X),
        (Sum(Sum(X, P), Neg(P)), X),
        (Sum(Act(Interior(X), Sum(al, om)), Neg(Act(Interior(X), om))), Pairing(al, X)),
        (sn_bracket(Sum(X, f), g), Act(X, g)),
        (sn_bracket(Sum(X, f), g), Sum(sn_bracket(X, g), sn_bracket(f, g))),
    ]
    for l, r in true:
        assert status(l, r) == "CLOSED", (l, r)
    false = [
        (Sum(Sum(X, f), Neg(f)), f),
        (sn_bracket(Sum(X, f), g), Act(Y, g)),
        (Sum(X, f), X),
        (Sum(al, om), f),
    ]
    for l, r in false:
        assert status(l, r) not in ("CLOSED", "UNVERIFIED"), (l, r)
    # no common graded algebra: still ill-typed
    assert status(Sum(al, om), X) == "INVALID"
    assert status(X, f) == "INVALID"
    assert status(Sum(X, P), al) == "INVALID"


def test_the_side_comparison_uses_the_typing_bundle_identity():
    """K4X-C M-1 (P4's copies): the goal gate's side comparison and the
    kernel's "lives in this bundle" tests read THE typing bundle identity
    (``operand.same_bundle``: TM in every dimension flavour is one bundle,
    two declared dimensions differ) — not the structures' trust identity."""
    from jacopy.central.objects import forms
    from jacopy.central.objects.bundle import tangent_bundle
    from jacopy.central.tangent.exterior import d
    from jacopy.proof.result import check_goal

    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    M3, M4 = tangent_bundle(dim=3), tangent_bundle(dim=4)
    (a3,) = forms("a3", degree=1, bundle=M3)
    (a4,) = forms("a4", degree=1, bundle=M4)
    assert check_goal(d(f), a3, reg) is None  # d f on TM against a 1-form on TM (dim 3): one bundle
    assert check_goal(a3, a4, reg) is not None  # two declared dimensions: different bundles


def test_an_undeclared_structure_in_a_typed_slot_closes_on_no_entry():
    """K1 K-5: the D5 exemption is retired on EVERY entry — a caller's operator
    that declares no output kind, in the vector slot of a pairing, makes the
    goal untyped (RESIDUAL naming it) through every method, strategy and the
    kernel itself; outside a typed slot the same structure is free algebra."""
    from jacopy.algebra.derivation import Act, Derivation
    from jacopy.central.objects import forms
    from jacopy.core.pairing import Pairing
    from jacopy.proof.result import Goal, ProofResult, untyped_goal
    from jacopy.proof.search import SearchStrategy

    class UserOp(Derivation):
        def __init__(self):
            super().__init__("D")

    reg = PropertyRegistry()
    X, = vector_fields("X")
    (a,) = forms("a", degree=1)
    eng = tangent_engine(registry=reg)
    x = Pairing(Act(UserOp(), a), X)
    goal = Sum(x, Neg(x))
    assert "declares no output kind" in (untyped_goal(goal, Integer(0), reg) or "")
    for method in ("expand", "search", ExpandAndSimplify(), SearchStrategy(), UnrollToFoundations(ExpandAndSimplify()),
                   PortfolioStrategy([SearchStrategy(), ExpandAndSimplify()])):
        res = prove(goal, Integer(0), engine=eng, registry=reg, method=method)
        assert res.status == "RESIDUAL" and "declares no output kind" in res.reason, (method, res)
    free = Sum(Act(UserOp(), a), Neg(Act(UserOp(), a)))
    closed = prove(free, Integer(0), engine=eng, registry=reg)
    assert closed.closed
    # the kernel refuses a transplanted chain of the same shape too
    carried = ProofResult.from_chain(ProofChain([]), Goal(goal, goal), registry=reg)
    assert carried.status == "RESIDUAL" and "declares no output kind" in carried.reason


def test_the_gates_caller_declaration_reaches_a_record_without_a_gate_step():
    """K4X-A K-2: a Theorem built from a chain with no gate step (a recorded
    normalization) and ``from_theorem`` on it carry the caller declaration the
    gate typed the claim by — the same caller record ``prove`` and
    ``from_chain`` give; one record, not two."""
    from jacopy.core.expr import Symbol
    from jacopy.core.pairing import Pairing
    from jacopy.proof.normalize import normalize
    from jacopy.proof.result import Goal, ProofResult

    class OneForm(Symbol):
        wedge_degree = 1

    reg = PropertyRegistry()
    X, Y = vector_fields("X Y")
    h = OneForm("h")
    lhs = Sum(Sum(Pairing(h, X), Pairing(h, Y)), Neg(Sum(Pairing(h, Y), Pairing(h, X))))
    eng = tangent_engine(registry=reg)

    def callers(reqs):
        return [a.name for a in reqs if a.kind == "caller"]

    expected = callers(prove(lhs, Integer(0), engine=eng, registry=reg).requires)
    assert expected and all("wedge_degree" in n for n in expected)
    nf = normalize(eng, lhs, reg, passes=("simplify",), record=True)
    thm = Theorem("t", "s", lhs, Integer(0), ProofChain(list(nf.chain))).with_structural_requires(reg)
    assert callers(thm.requires) == expected
    fr = ProofResult.from_theorem(thm, registry=reg)
    assert fr.closed and callers(fr.requires) == expected
    fc = ProofResult.from_chain(ProofChain(list(nf.chain)), Goal(lhs, Integer(0)), registry=reg)
    assert callers(fc.requires) == expected


def test_bracket_equivalence_proves_the_asked_statement_with_its_unfolding_recorded():
    """K4X-A K-3: ``prove_equivalence(B1, B2, a, b)``'s goal is ``B1(a, b) =
    B2(a, b)``, its chain unfolds the brackets as a recorded step, and the
    registry answers the unfolding read are hypotheses of the result — with
    the obstruction-form strategy and the lhs→rhs-form one alike; two brackets
    that differ on the pair do not close."""
    from jacopy.brackets.base import BracketApply
    from jacopy.brackets.derived import derived_bracket
    from jacopy.central.objects import p_vectors
    from jacopy.central.tangent import SN
    from jacopy.proof.search import SearchStrategy
    from jacopy.proof.verifier import prove_equivalence

    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    X, Y = vector_fields("X Y")
    for a, b in ((f, X), (X, f)):
        for strategy in (None, SearchStrategy()):
            r = prove_equivalence(SN, SN, a, b, registry=reg, strategy=strategy)
            assert r.closed, (a, b, strategy, r)
            assert r.goal.lhs == BracketApply(SN, a, b) == r.goal.rhs
            assert any(s.rule == "bracket-expand" for s in r.chain.steps)
            assert any(q.kind == "registry" and "Graded(degree=0) on f" in q.name for q in r.requires), r.requires
    (P,) = p_vectors("P", degree=2)
    db = derived_bracket(SN, P)
    assert not prove_equivalence(SN, db, X, Y, registry=reg).closed


def test_prove_jacobi_reports_on_the_jacobi_statement_when_its_signs_are_unknown():
    """K4X-A K-1: an undeterminable parity (or a bracket whose obstruction
    raises anything) is a RESIDUAL whose goal is the cyclic Jacobi sum on
    the asked triple, never ``[a, b] = 0``; no exception escapes."""
    from jacopy.brackets.base import BracketApply
    from jacopy.central.tangent.schouten import SchoutenBracket
    from jacopy.core.expr import Symbol
    from jacopy.proof.verifier import prove_jacobi

    a, b, c = Symbol("a"), Symbol("b"), Symbol("c")
    reg = PropertyRegistry()

    class Raising(SchoutenBracket):
        def graded_jacobi_obstruction(self, *args, **kwargs):
            raise TypeError("a caller's bracket that cannot state its obstruction")

    for br in (SchoutenBracket(), Raising()):
        r = prove_jacobi(br, a, b, c, registry=reg)
        assert r.status == "RESIDUAL", r
        assert r.goal.rhs == Integer(0)
        terms = r.goal.lhs.children
        assert len(terms) == 3 and all(isinstance(t, BracketApply) for t in terms), r.goal
        assert {(t.a, t.b.a, t.b.b) for t in terms} == {(a, b, c), (b, c, a), (c, a, b)}
        assert "Jacobi" in r.reason


#: library theorems CITED without a derivation (``cited_theorem = True``, no
#: builder): class path -> its literature citation, a verified
#: ``jacopy.bibliography.Citation`` (or a tuple of them), or ``None`` — shown as
#: "none recorded" in the foundational transcript. Their general derivation is
#: open completeness work (K-SAG F25-4, C M-2), not closed.
CITED_NOT_DERIVED = {
    "jacopy.central.tangent.cartan_rules.MagicFormulaDefinition": None,
    "jacopy.central.tangent.cartan_rules.LieIotaCommutatorDefinition": None,
    "jacopy.central.tangent.cartan_rules.DSquaredZeroDefinition": None,
}


def _cited_theorem_classes():
    import ast
    import pathlib

    root = pathlib.Path(jacopy.__file__).resolve().parent
    out = set()
    for path in sorted(root.rglob("*.py")):
        mod = ".".join(path.relative_to(root.parent).with_suffix("").parts)
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.ClassDef):
                continue
            for st in node.body:
                if isinstance(st, ast.Assign) and any(getattr(t, "id", None) == "cited_theorem" for t in st.targets) \
                        and isinstance(st.value, ast.Constant) and st.value.value is True:
                    out.add(f"{mod}.{node.name}")
    return out


def test_every_cited_theorem_is_listed_with_its_citation():
    """Ratchet (C M-2): a library rule cited as a theorem without a derivation
    is on the two-way list with its citation (a verified Citation or None);
    it has no proof builder; its ``source`` is the listed one."""
    import importlib

    from jacopy.bibliography import Citation
    from jacopy.proof.expansion import Definition, is_cited_theorem

    found = _cited_theorem_classes()
    assert found == set(CITED_NOT_DERIVED), (found ^ set(CITED_NOT_DERIVED))
    for path, citation in CITED_NOT_DERIVED.items():
        mod, name = path.rsplit(".", 1)
        cls = getattr(importlib.import_module(mod), name)
        assert issubclass(cls, Definition)
        assert cls.theorem_proof_builder is Definition.theorem_proof_builder, path  # no builder
        cits = citation if isinstance(citation, tuple) else (() if citation is None else (citation,))
        assert all(type(c) is Citation for c in cits), path
        src = cls.source
        assert (src if isinstance(src, tuple) else (() if src is None else (src,))) == cits, path


def _foundational(env_reg, rule, lhs, rhs):
    eng = tangent_engine(registry=env_reg)
    eng.register(rule)
    return (prove(lhs, rhs, engine=eng, registry=env_reg),
            prove(lhs, rhs, engine=eng, registry=env_reg, method=UnrollToFoundations(ExpandAndSimplify())))


def test_foundational_mode_closes_the_tangent_theorem_rules_and_says_what_is_cited():
    """C M-2: the Cartan theorem rules close in foundational mode too (no
    hand-built sub-proof); a cited theorem says so in the provenance
    ("cited theorem, no derivation inlined … literature citation: none
    recorded"); the Leibniz rule inlines THE library proof (agreement on a
    certified generic function). False twins stay open."""
    from jacopy.algebra.derivation import Act
    from jacopy.central.objects import forms
    from jacopy.central.objects.interior import Interior
    from jacopy.central.tangent.cartan import L
    from jacopy.central.tangent.cartan_rules import (
        DSquaredZeroDefinition,
        LieIotaCommutatorDefinition,
        MagicFormulaDefinition,
    )
    from jacopy.central.tangent.exterior import d
    from jacopy.central.tangent.lie_bracket import LieBracketLeibnizDefinition
    from jacopy.core.expr import Product

    reg = PropertyRegistry()
    (f,) = functions("f", registry=reg)
    X, Y = vector_fields("X Y")
    (a,) = forms("a", degree=1)
    (w,) = forms("w", degree=2)
    lb = jacopy.lie_bracket
    iota = lambda V, x: Act(Interior(V), x)  # noqa: E731
    cited = [
        (MagicFormulaDefinition(reg), L(X, a), Sum(iota(X, d(a)), d(iota(X, a)))),
        (MagicFormulaDefinition(reg), L(X, w), Sum(iota(X, d(w)), d(iota(X, w)))),
        (LieIotaCommutatorDefinition(), Sum(L(X, iota(Y, w)), Neg(iota(Y, L(X, w)))), iota(lb(X, Y), w)),
        (DSquaredZeroDefinition(), d(d(a)), Integer(0)),
    ]
    for rule, lhs, rhs in cited:
        eff, fnd = _foundational(reg, rule, lhs, rhs)
        assert eff.closed and fnd.closed, (rule.name, eff, fnd)
        notes = [p.name for p in fnd.provenance if p.name.startswith("cited theorem, no derivation inlined")]
        assert notes and all("literature citation: none recorded" in n for n in notes), fnd.provenance
        assert not any(p.name.startswith("cited theorem") for p in eff.provenance)
    before = dict(reg._props)
    lhs, rhs = lb(X, Product(f, Y)), Sum(Product(f, lb(X, Y)), Product(Act(X, f), Y))
    eff, fnd = _foundational(reg, LieBracketLeibnizDefinition(reg), lhs, rhs)
    assert eff.closed and fnd.closed, (eff, fnd)
    assert not any(p.name.startswith("cited theorem") for p in fnd.provenance)
    assert any(p.name == "AgreementOnGenerators" for p in fnd.provenance), fnd.provenance
    # false twins
    eff, fnd = _foundational(reg, MagicFormulaDefinition(reg), L(X, a), iota(X, d(a)))
    assert not eff.closed and not fnd.closed
    eff, fnd = _foundational(reg, LieBracketLeibnizDefinition(reg), lhs, Product(f, lb(X, Y)))
    assert not eff.closed and not fnd.closed
    # C K-1: the builder wrote nothing into the caller's registry
    assert dict(reg._props) == before
    from jacopy.core.expr import Symbol
    from jacopy.core.properties import Graded

    # never raises: no h_aux1 was declared behind the caller (it raised "conflicting Graded" before)
    reg.declare(Symbol("h_aux1"), Graded(degree=1))


#: the ONLY library places that call a strategy's ``prove`` directly, and why
#: the proposed chain is never embedded unchecked (KS-5): everywhere else a
#: sub-chain comes from ``certified_chain`` (proposed, then judged by THE kernel)
_DIRECT_STRATEGY_PROVE = {
    ("jacopy/proof/result.py", "certified_chain"),  # THE helper: certified_premise right after
    ("jacopy/proof/result.py", "_prove_by"),  # prove(method=…): certify right after
    ("jacopy/proof/verifier.py", "show_equal"),  # certify right after
    ("jacopy/proof/kernel/form_agreement.py", "prove"),  # AgreementOnVectorFields (certified_premise right after)
    ("jacopy/proof/strategies.py", "prove"),  # AgreementOnGenerators (certified_premise right after);
    # UnrollToFoundations / Portfolio return the member's chain to THEIR caller's kernel
}


def test_no_library_code_embeds_an_uncertified_sub_chain():
    """Ratchet (KS-5, the S-1 family): library code never takes a chain from
    ``<strategy>.prove(...)`` and embeds it (as children, a Theorem's proof, legs
    of a transcript) without THE kernel; the direct calls are exactly the listed
    ones, each followed by the kernel."""
    import ast
    import pathlib

    root = pathlib.Path(jacopy.__file__).resolve().parent
    found = set()
    for path in sorted(root.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for fn in ast.walk(tree):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for node in ast.walk(fn):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "prove":
                    found.add((path.relative_to(root.parent).as_posix(), fn.name))
    assert found == _DIRECT_STRATEGY_PROVE, (found ^ _DIRECT_STRATEGY_PROVE)


def test_certified_chain_refuses_what_the_kernel_refuses(env):
    """KS-5: ``certified_chain`` returns the kernel-certified transcript of a
    proposed sub-chain and raises ProofFailure for a chain that does not prove
    its goal (a caller's OtherGoal / EmptyChain proposer), as the strategy's own
    refusal does."""
    from jacopy.errors import ProofFailure
    from jacopy.proof.result import certified_chain

    reg, eng, X, Y, h = env["reg"], env["eng"], env["X"], env["Y"], env["h"]
    L = jacopy.lie_derivative(X)
    g = env["g"]
    from jacopy.algebra.derivation import Act

    ok = certified_chain(ExpandAndSimplify(), Act(L, g), Act(X, g), registry=reg, engine=eng)
    assert len(ok)
    for bad in (EmptyChain(), OtherGoal(h)):
        with pytest.raises(ProofFailure):
            certified_chain(bad, Act(X, g), Act(Y, g), registry=reg, engine=eng)
