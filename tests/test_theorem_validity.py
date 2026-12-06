"""J-002 — where a theorem may be used (its validity), end to end.

Agreement on generators proves an APPLIED equality ``D(a) = E(a)`` for
``a`` in the subalgebra the generators produce. The restriction is
carried by the proof step (``ProofStep.validity``), copied by every
producer that re-states a step, derived for a theorem
(``Theorem.validity`` = the meet over its chain) and decided at every
citation site by ONE function (``jacopy.proof.validity.admits``):
``TheoremDefinition``, ``CitedTheoremMixin`` and the chain replay.

The property tests use an INDEPENDENT oracle: derivations evaluated by
the Leibniz rule in sympy (no engine code imported for the value).
"""

from __future__ import annotations

import ast
import copy
import pathlib
import pickle
import random

import pytest

import jacopy
from jacopy.algebra.derivation import Act, Derivation
from jacopy.core.expr import Integer, Neg, Power, Product, Sum, Symbol
from jacopy.core.properties import Graded, Scalar
from jacopy.core.registry import PropertyRegistry
from jacopy.proof import Definition, ExpansionEngine, ProofStep, Theorem, TheoremBook
from jacopy.proof.chain import ProofChain
from jacopy.proof.registry_facts import registry_context
from jacopy.proof.result import prove
from jacopy.proof.strategies import ExpandAndSimplify, ProofFailure
from jacopy.proof.theorems import TheoremDefinition, check_citation, cite
from jacopy.proof.validity import (
    GeneratedSubalgebra,
    GenericFunctions,
    OnDomain,
    Universal,
    derive_validity,
)
from jacopy.proof.verifier import prove_operator_equation

sympy = pytest.importorskip("sympy")

D, E, F = Derivation("D", degree=0), Derivation("E", degree=0), Derivation("F", degree=0)


def _table(table, name="table"):
    class T(Definition):
        anchor = Act

        def matches(self, e):
            return isinstance(e, Act) and (e.op, e.arg) in table

        def rewrite(self, e):
            return table[(e.op, e.arg)]

    T.name = name
    return T()


class _Alg:
    def __init__(self, gens):
        self.generators = tuple(gens)


def _reg(*syms):
    reg = PropertyRegistry()
    for s in syms:
        reg.declare(s, Graded(0))
    return reg


def _aog_theorem(name, op1, op2, gens, table, reg, rule=None):
    rule = rule if rule is not None else _table(table)
    chain = prove_operator_equation(op1, op2, _Alg(gens), registry=reg, engine=ExpansionEngine([rule])).require()
    return Theorem(name, f"{op1} = {op2} on generators", op1, op2, chain).with_structural_requires(reg)


# --------------------------------------------------------------------- #
# the independent oracle                                                #
# --------------------------------------------------------------------- #


def _to_sympy(e, env):
    if isinstance(e, Symbol):
        return env[e]
    if isinstance(e, Integer):
        return sympy.Integer(e.value)
    if isinstance(e, Sum):
        return sympy.Add(*(_to_sympy(c, env) for c in e.children))
    if isinstance(e, Product):
        return sympy.Mul(*(_to_sympy(c, env) for c in e.children))
    if isinstance(e, Neg):
        return -_to_sympy(e.arg, env)
    if isinstance(e, Power):
        return _to_sympy(e.base, env) ** int(e.exp.value)
    raise TypeError(type(e))


def _leibniz(poly, values, env):
    """D(poly) by the Leibniz rule: Σ ∂poly/∂s · D(s) (sympy only)."""
    p = _to_sympy(poly, env)
    return sympy.expand(sum(sympy.diff(p, env[s]) * _to_sympy(v, env) for s, v in values.items()))


def _random_poly(rng, atoms, depth=2, powers=False):
    if depth == 0 or rng.random() < 0.3:
        return rng.choice(atoms + [Integer(rng.randint(1, 3))])
    k = rng.choice(["sum", "prod", "neg", "pow"] if powers else ["sum", "prod", "neg"])
    if k == "sum":
        return Sum(_random_poly(rng, atoms, depth - 1, powers), _random_poly(rng, atoms, depth - 1, powers))
    if k == "prod":
        return Product(_random_poly(rng, atoms, depth - 1, powers), _random_poly(rng, atoms, depth - 1, powers))
    if k == "neg":
        return Neg(_random_poly(rng, atoms, depth - 1, powers))
    return Power(rng.choice(atoms), Integer(rng.randint(2, 3)))


@pytest.mark.parametrize("seed", range(40))
def test_every_citation_of_an_agreement_is_true_in_the_oracle(seed):
    """D = E proved on ℝ[G]; D and E differ outside. The citing engine
    knows E everywhere and D nowhere: D(t) can only become E(t) through
    the theorem. Soundness: every CLOSED goal holds in the oracle;
    completeness: for t ∈ ℝ[G] the true goal closes."""
    rng = random.Random(seed)
    xs = [Symbol(f"x{i}") for i in range(5)]
    gens = rng.sample(xs, rng.randint(1, 3))
    outside = [s for s in xs if s not in gens]
    env = {s: sympy.Symbol(s.name) for s in xs}
    reg = _reg(*xs)
    val_D = {g: rng.choice(xs) for g in gens}
    val_D.update({s: Product(Integer(rng.randint(2, 4)), rng.choice(xs)) for s in outside})
    val_E = dict(val_D)
    for s in outside:
        val_E[s] = rng.choice(xs)  # E differs from D outside G
    on_gens = _table({**{(D, g): val_D[g] for g in gens}, **{(E, g): val_E[g] for g in gens}}, "gens")
    thm = _aog_theorem("DE", D, E, gens, None, reg, rule=on_gens)
    assert isinstance(thm.validity, OnDomain) and thm.validity.domain.generators == frozenset(gens)
    # the citing engine knows D only on the generators (the theorem's own
    # requirement) and E everywhere: D(z) for z outside can only move by a
    # (false) citation
    citing = ExpansionEngine([TheoremDefinition(thm), on_gens,
                              _table({(E, s): val_E[s] for s in outside}, "E outside")])
    t = _random_poly(rng, gens + outside[:1] if outside and rng.random() < 0.6 else gens)
    truth_D = _leibniz(t, val_D, env)
    truth_E = _leibniz(t, val_E, env)
    inside = all(s in gens for s in xs if s in _symbols(t))
    for claim, true in ((truth_D, True), (truth_E, sympy.expand(truth_D - truth_E) == 0)):
        rhs = _from_sympy(claim, env)
        try:
            ExpandAndSimplify().prove(Act(D, t), rhs, registry=reg, engine=citing)
            closed = True
        except ProofFailure:
            closed = False
        if closed:
            assert true, (seed, t, claim)
        if inside and true:
            assert closed, (seed, t, claim)


def _symbols(e):
    out = set()
    stack = [e]
    while stack:
        n = stack.pop()
        if isinstance(n, Symbol):
            out.add(n)
        stack.extend(n.children)
    return out


def _from_sympy(p, env):
    back = {v: k for k, v in env.items()}
    p = sympy.expand(p)
    if p == 0:
        return Integer(0)
    terms = []
    for term in sympy.Add.make_args(p):
        coeff, rest = term.as_coeff_Mul()
        factors = [Integer(int(coeff))] if coeff != 1 else []
        for b, k in rest.as_powers_dict().items():
            if b == 1:
                continue
            factors.extend([back[b]] * int(k))  # repeated factors, no Power node
        terms.append(factors[0] if len(factors) == 1 else Product(*factors) if factors else Integer(1))
    return terms[0] if len(terms) == 1 else Sum(*terms)


def test_abstract_derivation_leibniz_against_an_independent_evaluator():
    """The abstract ``Derivation`` entered the kernel's derivation table
    (J-002): the engine's product rule realizes the Leibniz rule with the
    Koszul sign, checked against sympy (degree 0) and the sign by hand
    (degree 1 on odd elements)."""
    rng = random.Random(7)
    xs = [Symbol(f"x{i}") for i in range(4)]
    env = {s: sympy.Symbol(s.name) for s in xs}
    reg = _reg(*xs)
    for _ in range(30):
        vals = {s: rng.choice(xs + [Integer(0), Integer(2)]) for s in xs}
        t = _random_poly(rng, xs)
        eng = ExpansionEngine([_table({(D, s): v for s, v in vals.items()})])
        rhs = _from_sympy(_leibniz(t, vals, env), env)
        ExpandAndSimplify().prove(Act(D, t), rhs, registry=reg, engine=eng)
    # degree 1 on two odd symbols: D(θ₁θ₂) = D(θ₁)θ₂ − θ₁D(θ₂)
    d1 = Derivation("δ", degree=1)
    t1, t2, y, z = Symbol("θ1"), Symbol("θ2"), Symbol("y"), Symbol("z")
    r = PropertyRegistry()
    r.declare(t1, Graded(1))
    r.declare(t2, Graded(1))
    r.declare(y, Graded(2))
    r.declare(z, Graded(2))
    eng = ExpansionEngine([_table({(d1, t1): y, (d1, t2): z})])
    ExpandAndSimplify().prove(Act(d1, Product(t1, t2)), Sum(Product(y, t2), Neg(Product(t1, z))), registry=r, engine=eng)
    from jacopy.proof.kernel.extensionality import derivation_signature

    assert derivation_signature(d1, r) == (1, "forms") and derivation_signature(D, reg) == (0, "forms")
    from jacopy.core.symbolic_degree import Degree

    assert derivation_signature(Derivation("S", degree=Degree.var("p")), reg) is None  # symbolic degree: refused


# --------------------------------------------------------------------- #
# sites: the one decision                                               #
# --------------------------------------------------------------------- #


def _setup():
    x, y, z, u, c = (Symbol(n) for n in "xyzuc")
    reg = _reg(x, y, z, u, c)
    thm = _aog_theorem("DE", D, E, (x,), {(D, x): u, (E, x): u}, reg)
    return x, y, z, u, c, reg, thm


def test_sites_inside_and_outside():
    from jacopy.core.multi_eval import MultiEval  # noqa: F401  (import check)

    x, y, z, u, c, reg, thm = _setup()
    td = TheoremDefinition(thm)
    with registry_context(reg):
        for a in (x, Integer(3), Neg(x), Sum(x, Integer(1)), Product(x, x), Power(x, Integer(2))):
            assert td.matches(Act(D, a)) and td.rewrite(Act(D, a)) == Act(E, a)
        for site in (D, Act(D, z), Act(D, Sum(x, z)), Act(D, Act(F, x)), Act(Sum(D, Integer(0)), x),
                     Act(Product(Integer(1), D), x), Act(D, Power(x, z))):
            assert not td.matches(site), site


@pytest.mark.parametrize("goal", ["pairing", "bracket", "composition", "neg", "sum"])
def test_an_applied_equality_is_not_substituted_in_other_contexts(goal):
    from jacopy.algebra.commutator import Commutator
    from jacopy.central.objects import forms
    from jacopy.core.multi_eval import MultiEval  # noqa: F401

    x, y, z, u, c, reg, thm = _setup()
    eng = ExpansionEngine([TheoremDefinition(thm), _table({(D, z): Integer(1), (E, z): Integer(0)}, "onz")])
    lhs, rhs = {
        "pairing": (Commutator(D, F), Commutator(E, F)),
        "bracket": (Commutator(F, D), Commutator(F, E)),
        "composition": (Act(D, Act(F, x)), Act(E, Act(F, x))),
        "neg": (Neg(Act(D, z)), Integer(0)),
        "sum": (Sum(Act(D, z), Integer(0)), Integer(0)),
    }[goal]
    assert not prove(lhs, rhs, engine=eng, registry=reg).closed


def test_two_domains_meet_and_the_order_does_not_matter():
    xs = [Symbol(f"g{i}") for i in range(4)]
    reg = _reg(*xs)
    ops = [Derivation(f"P{i}", degree=0) for i in range(5)]
    table = {(op, g): Integer(0) for op in ops for g in xs}
    chains = []
    domains = [xs[:3], xs[1:4], xs[1:3], [xs[1], xs[3]]]
    for i, dom in enumerate(domains):
        chains.append(prove_operator_equation(ops[i], ops[i + 1], _Alg(dom), registry=reg,
                                              engine=ExpansionEngine([_table(table)])).require())
    for k in range(1, 5):
        for order in (list(range(k)), list(reversed(range(k)))):
            steps = [s for i in order for s in chains[i].steps]
            v = derive_validity(ProofChain(steps))
            want = frozenset(xs)
            for i in range(k):
                want &= frozenset(domains[i])
            assert v == OnDomain(GeneratedSubalgebra(want))


def test_the_restriction_survives_every_step_copier_and_the_record():
    from jacopy.proof.result import _reversed_step, _whole_step

    x, y, z, u, c, reg, thm = _setup()
    parent = thm.proof.steps[0]
    assert isinstance(parent.validity, OnDomain)
    wrapped = _whole_step(Act(F, parent.before), Act(F, parent.after), parent, at_site=True)
    for s in (wrapped, _reversed_step(parent), copy.copy(parent), copy.deepcopy(parent), pickle.loads(pickle.dumps(parent))):
        assert s.validity == parent.validity
    for t in (copy.copy(thm), copy.deepcopy(thm), pickle.loads(pickle.dumps(thm))):
        assert t.validity == thm.validity
    assert any(a.kind == "domain" for a in thm.requires)


def test_every_step_copier_carries_the_validity():
    """A function that builds a ProofStep from another step's fields
    (``rule=s.rule``) must pass ``validity=`` (AST inventory)."""
    root = pathlib.Path(jacopy.__file__).parent
    missing = []
    for path in sorted(root.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Call) and getattr(node.func, "id", None) == "ProofStep"):
                continue
            kws = {k.arg: k.value for k in node.keywords}
            r = kws.get("rule")
            # a copier re-states ANOTHER STEP: its rule and its justification
            copies = (isinstance(r, ast.Attribute) and r.attr == "rule" and isinstance(r.value, ast.Name)
                      and any(isinstance(n, ast.Attribute) and n.attr == "justification"
                              and isinstance(n.value, ast.Name) and n.value.id == r.value.id
                              for n in ast.walk(node)))
            if copies and "validity" not in kws:
                missing.append(f"{path.relative_to(root.parent)}:{node.lineno}")
    assert missing == [], missing


def test_the_restricted_theorem_is_reported():
    x, y, z, u, c, reg, thm = _setup()
    check = check_citation(thm, ExpansionEngine([_table({(D, x): u, (E, x): u})]), registry=reg)
    assert check.ok and isinstance(check.validity, OnDomain) and "ℝ[x]" in str(check)
    assert "ℝ[x]" in TheoremDefinition(thm).name


# --------------------------------------------------------------------- #
# entry paths                                                           #
# --------------------------------------------------------------------- #


def test_every_entry_path_respects_the_domain():
    from jacopy.proof.search import SearchStrategy

    x, y, z, u, c, reg, thm = _setup()
    onz = _table({(D, z): Integer(1), (E, z): Integer(0)}, "onz")
    gens = _table({(D, x): u, (E, x): u})
    book = TheoremBook()
    book.add(thm)
    engines = {
        "TheoremDefinition": ExpansionEngine([TheoremDefinition(thm), onz]),
        "reverse": ExpansionEngine([TheoremDefinition(thm, reverse=True), onz]),
        "modulo": ExpansionEngine([TheoremDefinition(thm, modulo=ExpansionEngine([onz])), onz]),
        "cite": cite(ExpansionEngine([onz]), book, "DE"),
        "foundational": ExpansionEngine([TheoremDefinition(thm), onz]).with_mode("foundational"),
    }
    false_goals = [(Act(D, z), Integer(0)), (Act(E, z), Integer(1)), (Act(D, Sum(x, z)), Act(E, Sum(x, z)))]
    for name, eng in engines.items():
        for lhs, rhs in false_goals:
            assert not prove(lhs, rhs, engine=eng, registry=reg).closed, (name, lhs)
            with pytest.raises(ProofFailure):
                ExpandAndSimplify().prove(lhs, rhs, registry=reg, engine=eng)
            with pytest.raises(ProofFailure):
                SearchStrategy(max_depth=6, max_states=400).prove(lhs, rhs, registry=reg, engine=eng)
    # completeness: inside the algebra every path closes (the generator rule is the theorem's requirement)
    for name, eng in {"plain": ExpansionEngine([gens, TheoremDefinition(thm)]),
                      "reverse": ExpansionEngine([gens, TheoremDefinition(thm, reverse=True)])}.items():
        assert prove(Act(D, x), Act(E, x), engine=eng, registry=reg).closed, name


def test_a_cited_rule_mixin_stays_inert_for_a_restricted_theorem():
    from jacopy.packages.generalized._cited_rule import CitedTheoremMixin

    x, y, z, u, c, reg, thm = _setup()

    class Cites(CitedTheoremMixin, Definition):
        anchor = Act
        name = "cites DE"

        def _prove_cited(self):
            return thm

        def matches(self, e):
            return isinstance(e, Act) and e.op == D and self._licensed()

        def rewrite(self, e):
            return Act(E, e.arg)

    rule = Cites()
    assert not rule._licensed()
    assert ExpansionEngine([rule]).expand_once(Act(D, z))[1] is None


def test_replay_applies_an_applied_step_only_at_its_sites():
    from jacopy.proof.replay import chain_shape

    x, y, z, u, c, reg, thm = _setup()
    parent = thm.proof.steps[0]
    # the whole claim: fine
    assert chain_shape(D, E, [parent]).ok
    # used under a context (D → E inside a commutator / an application to z): refused
    from jacopy.algebra.commutator import Commutator

    assert not chain_shape(Commutator(D, F), Commutator(E, F), [parent]).ok
    assert not chain_shape(Act(D, z), Act(E, z), [parent]).ok
    # at a site in the domain: a congruence of the applied equality
    assert chain_shape(Act(D, x), Act(E, x), [parent]).ok


# --------------------------------------------------------------------- #
# the generic function: the only road to an object equality            #
# --------------------------------------------------------------------- #


def test_a_generic_function_gives_an_object_equality_and_forgeries_do_not():
    from jacopy.central.objects import vector_fields
    from jacopy.central.tangent.lie_bracket import lie_bracket
    from jacopy.central.tangent.tangent_expansion import tangent_engine

    reg = PropertyRegistry()
    X, Y, Z = vector_fields("X Y Z")
    J = Sum(lie_bracket(X, lie_bracket(Y, Z)), lie_bracket(Y, lie_bracket(Z, X)), lie_bracket(Z, lie_bracket(X, Y)))
    eng = tangent_engine(registry=reg)
    gf = GenericFunctions(avoid=(J,), registry=reg)
    chain = prove_operator_equation(J, Integer(0), gf, registry=reg, engine=eng).require()
    thm = Theorem("jac", "Jacobi", J, Integer(0), chain).with_structural_requires(reg)
    assert isinstance(thm.validity, Universal) and not any(a.kind == "domain" for a in thm.requires)

    (f,) = gf.generators

    class Duck:
        generators = (f,)

    class Sub(GenericFunctions):
        __slots__ = ()

    for alg in (Duck(), Sub(avoid=(J,), registry=reg)):
        ch = prove_operator_equation(J, Integer(0), alg, registry=reg, engine=eng).require()
        assert isinstance(Theorem("j", "j", J, Integer(0), ch).with_structural_requires(reg).validity, OnDomain)


def test_validity_is_derived_not_supplied():
    x, y, z, u, c, reg, thm = _setup()
    # a hand-built claim of an object equality is not a producer's record
    hand = ProofStep(D, E, rule="AgreementOnGenerators", key=("strategy", "agreement-on-generators"),
                     validity=Universal())
    t = Theorem("hand", "D = E", D, E, ProofChain([hand])).with_structural_requires()
    assert t.legacy or not t.chain_replayed
    assert not TheoremDefinition(t).citable
    with pytest.raises(TypeError):
        ProofStep(D, E, rule="r", validity="everywhere")


def test_a_jacobi_combination_of_sharp_vector_fields_is_an_object_equality():
    """Koszul (zero_vf_jacobi, notebook bracket_twist_research_interface
    §1.5): the vector-field Jacobi combination of X, π♯α, π♯β is ZERO as a
    vector field, by agreement on a generic function — and so may be
    cited inside a pairing ⟨c, J⟩."""
    from jacopy.central.objects import bivector, forms, vector_fields
    from jacopy.central.objects import Pairing
    from jacopy.central.tangent.lie_bracket import lie_bracket
    from jacopy.central.tangent.tangent_expansion import tangent_engine
    from jacopy.packages.poisson.core import SharpVF
    from jacopy.proof.kernel.extensionality import derivation_signature, is_tangent_vector_field

    reg = PropertyRegistry()
    (X,) = vector_fields("X")
    P = bivector("P")
    a, b, c = forms("α β γ", degree=1)
    S, T = SharpVF(P, a), SharpVF(P, b)
    assert is_tangent_vector_field(S, reg) and derivation_signature(S, reg) == (0, "functions")
    J = Sum(lie_bracket(X, lie_bracket(S, T)), lie_bracket(S, lie_bracket(T, X)), lie_bracket(T, lie_bracket(X, S)))
    eng = tangent_engine(registry=reg)
    chain = prove_operator_equation(J, Integer(0), GenericFunctions(avoid=(J,), registry=reg), registry=reg, engine=eng).require()
    thm = Theorem("jacS", "Jacobi with sharps", J, Integer(0), chain).with_structural_requires(reg)
    assert isinstance(thm.validity, Universal)
    assert prove(Pairing(c, J), Pairing(c, Integer(0)), engine=ExpansionEngine([TheoremDefinition(thm)]), registry=reg).closed


def test_a_sharp_is_a_vector_field_only_for_a_bivector_on_tm_and_a_one_form():
    from jacopy.central.objects import Bundle, bivector, forms, functions
    from jacopy.central.objects.multivector import PVector
    from jacopy.packages.poisson.core import SharpVF
    from jacopy.proof.kernel.extensionality import derivation_signature, is_tangent_vector_field

    reg = PropertyRegistry()
    (h,) = functions("h", registry=reg)
    (a,) = forms("α", degree=1)
    (w,) = forms("ω", degree=2)
    P = bivector("P")
    assert is_tangent_vector_field(SharpVF(P, a), reg)
    from jacopy.central.tangent.exterior import d
    from jacopy.core.expr import Symbol as _Sym
    from jacopy.core.properties import Graded as _Graded

    (aA,) = forms("aA", degree=1, bundle=Bundle("A"))
    odd = _Sym("θodd")
    reg.declare(odd, _Graded(1))
    refused = [
        SharpVF(PVector("Q", degree=3), a),                       # not a bivector
        SharpVF(PVector("R", degree=2, bundle=Bundle("E")), a),   # a bivector of another bundle
        SharpVF(P, w),                                           # not a 1-form
        SharpVF(P, h),                                           # a function
        SharpVF(P, aA),                                          # a 1-form of another bundle (gate 2 K-1)
        SharpVF(P, odd),                                         # a 1-form of no known bundle (default reject)
        SharpVF(P, Sum(aA, d(h))),                               # read part by part, not by the merged kind
    ]
    for ok in (SharpVF(P, d(h)), SharpVF(P, Sum(a, d(h))), SharpVF(P, Product(h, a)), SharpVF(P, Neg(a))):
        assert is_tangent_vector_field(ok, reg), ok
    for s in refused:
        assert not is_tangent_vector_field(s, reg), s
        assert derivation_signature(s, reg) is None, s


def test_a_granted_sharp_satisfies_leibniz_in_the_model():
    """The grant is checked against the model oracle: the engine's value of
    (π♯α)(f·g) equals π(α, d(f·g)) — built directly, not by the engine —
    which is Leibniz in f·g because d is; a wrong formula is refuted. (The
    oracle has no value for the bare SharpVF node, so the engine's
    expansion is what is compared.)"""
    pytest.importorskip("sympy")
    from jacopy.central.objects import bivector, forms, functions
    from jacopy.central.tangent.exterior import d
    from jacopy.core.multi_eval import MultiEval
    from jacopy.oracle import check_equal
    from jacopy.packages.poisson.core import PoissonStructure, SharpVF
    from jacopy.packages.poisson.tilde import normalized_by, tilde_engine

    reg = PropertyRegistry()
    f, g = functions("f g", registry=reg)
    P = bivector("P")
    (a,) = forms("α", degree=1)
    eng = tilde_engine(PoissonStructure(P), registry=reg)
    value = normalized_by(eng, Act(SharpVF(P, a), Product(f, g)), reg)

    def pi(x, y):
        return MultiEval(P, x, y, alternating=True, slot_kind="covector")

    assert check_equal(value, pi(a, d(Product(f, g))), registry=reg).verdict == "AGREE"
    assert check_equal(value, pi(a, Product(d(f), g)), registry=reg).verdict == "DISAGREE"


def test_every_constructor_from_a_chain_carries_the_domain():
    """Gate 2 S-1: ``ProofResult.from_chain`` built a result over an
    agreement chain WITHOUT the domain record. Every public road from a
    chain to a result / record derives requirements through ONE function
    (``result._classify``), which states the domain."""
    import inspect

    from jacopy.proof.result import Goal, ProofResult, structural_requires

    x, y, z, u, c, reg, thm = _setup()
    chain = thm.proof
    built = {}
    for name, member in inspect.getmembers(ProofResult):
        if not name.startswith("from_"):
            continue
        if name == "from_chain":
            built[name] = member(chain, Goal(D, E))
        elif name == "from_theorem":
            built[name] = member(thm)
        else:  # a new constructor must be listed here
            pytest.fail(f"unlisted ProofResult constructor {name}: add it to this test")
    assert set(built) == {"from_chain", "from_theorem"}
    records = {n: r.requires for n, r in built.items()}
    records["structural_requires"] = structural_requires(thm)
    records["with_structural_requires"] = Theorem("t", "t", D, E, chain).with_structural_requires().requires
    for name, req in records.items():
        doms = [a for a in req if a.kind == "domain"]
        assert len(doms) == 1 and "ℝ[x]" in doms[0].name, (name, [a.kind for a in req])
    # the one deriver: no other code builds requirement records from steps
    root = pathlib.Path(jacopy.__file__).parent
    callers = set()
    for path in sorted(root.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for fn in ast.walk(tree):
            if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for n in ast.walk(fn):
                    if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "_classify" and path.name == "result.py":
                        callers.add(fn.name)
    # THE kernel (K-SAG F25 round 2); the gate's reading of an inner zero proof asks the same deriver for the KINDS of
    # the records its non-citation steps carry and builds no record (K-SAG F26-MEK item 5d, part 2)
    assert callers == {"certify", "_theorem_requirements", "_unverified_by_citations_only"}, callers


def test_an_ill_typed_sharp_jacobi_is_not_an_object_equality():
    """Gate 2 K-1 (C2): with α, β 1-forms of ANOTHER bundle the Jacobi
    combination of X, π♯α, π♯β is ill-typed; it must not become Universal
    nor be cited inside a pairing."""
    from jacopy.central.objects import Bundle, Pairing, bivector, forms, vector_fields
    from jacopy.central.tangent.lie_bracket import lie_bracket
    from jacopy.central.tangent.tangent_expansion import tangent_engine
    from jacopy.packages.poisson.core import SharpVF

    reg = PropertyRegistry()
    (X,) = vector_fields("X")
    P = bivector("P")
    a, b = forms("αA βA", degree=1, bundle=Bundle("A"))
    (c,) = forms("γ", degree=1)
    S, T = SharpVF(P, a), SharpVF(P, b)
    J = Sum(lie_bracket(X, lie_bracket(S, T)), lie_bracket(S, lie_bracket(T, X)), lie_bracket(T, lie_bracket(X, S)))
    eng = tangent_engine(registry=reg)
    try:
        chain = prove_operator_equation(J, Integer(0), GenericFunctions(avoid=(J,), registry=reg), registry=reg, engine=eng).require()
    except ProofFailure:
        return  # refused outright: no theorem at all
    thm = Theorem("jacA", "ill-typed", J, Integer(0), chain).with_structural_requires(reg)
    assert not isinstance(thm.validity, Universal)
    assert not prove(Pairing(c, J), Pairing(c, Integer(0)), engine=ExpansionEngine([TheoremDefinition(thm)]), registry=reg).closed


@pytest.mark.parametrize("which", ["h·d", "h·ι_X", "h·L_X"])
def test_a_function_multiple_of_a_forms_derivation_satisfies_leibniz_in_the_model(which):
    """Gate 3 K-2 made the kernel the one certificate and it now certifies a
    central function multiple of a forms-domain derivation (M-F1-r4 K-4 list).
    Each is checked in the model oracle: graded Leibniz on α∧β with the
    derivation's sign, and a wrong sign refuted."""
    from jacopy.central.objects import Wedge, forms, functions, vector_fields
    from jacopy.central.objects.interior import Interior
    from jacopy.central.tangent.exterior import CARTAN_TM
    from jacopy.oracle import check_equal
    from jacopy.proof.kernel.extensionality import derivation_signature

    reg = PropertyRegistry()
    (h,) = functions("h", registry=reg)
    (X,) = vector_fields("X")
    a, b = forms("α β", degree=1)
    op, sign = {"h·d": (Product(h, CARTAN_TM.d), -1), "h·ι_X": (Product(h, Interior(X)), -1),
                "h·L_X": (Product(h, CARTAN_TM.lie(X)), 1)}[which]
    assert derivation_signature(op, reg) is not None
    lhs = Act(op, Wedge(a, b))
    good = Sum(Wedge(Act(op, a), b), Product(Integer(sign), Wedge(a, Act(op, b))))
    bad = Sum(Wedge(Act(op, a), b), Product(Integer(-sign), Wedge(a, Act(op, b))))
    assert check_equal(lhs, good, registry=reg).verdict == "AGREE"
    assert check_equal(lhs, bad, registry=reg).verdict == "DISAGREE"


def test_an_agreement_that_concludes_nothing_is_a_refusal():
    """Gate 3 K-2: a caller's Derivation subclass passed the strategy's own
    certificate while the kernel concluded OnDomain(∅) — a "proved" theorem
    valid nowhere. One source now: the agreement refuses."""

    class U(Derivation):
        __slots__ = ()

    x, y, z, u, c, reg, _ = _setup()
    Ux = U("U", degree=0)
    with pytest.raises(ProofFailure, match="DERIVATIONS only"):
        prove_operator_equation(Ux, D, _Alg((x,)), registry=reg,
                                engine=ExpansionEngine([_table({(Ux, x): u, (D, x): u})])).require()


def test_replay_reads_membership_in_the_proof_registry():
    """Gate 1 note 4: replay decided OnDomain membership with no registry —
    a registry-certified constant was refused. It reads the current
    proof's registry context now."""
    from jacopy.proof.replay import chain_shape

    x, y, z, u, c, reg, thm = _setup()
    reg2 = _reg(x, u)
    reg2.declare(c, Scalar())
    parent = thm.proof.steps[0]
    site_lhs, site_rhs = Act(D, Product(c, x)), Act(E, Product(c, x))
    assert not chain_shape(site_lhs, site_rhs, [parent]).ok          # c undeclared: not a member
    with registry_context(reg2):
        assert chain_shape(site_lhs, site_rhs, [parent]).ok          # c a certified constant: c·x ∈ ℝ[x]
