"""Pin the verdicts the example notebooks demonstrate (K-SAG F25, lane NB).

The notebook check only detects crashing cells; the notebooks hold no
asserts, so a verdict change (CLOSED -> RESIDUAL, a lost ``requires``
entry, a closed proof that now needs a declaration) went unnoticed.  This
module rebuilds the notebook computations through the public API and
asserts every verdict the executed notebooks show:

* ``examples/algebroid_declarations_demo.ipynb``
* ``examples/proof_system_demo.ipynb``
* ``examples/bracket_twist_walkthrough.ipynb``
* ``examples/bracket_twist_research_interface.ipynb``

The notebooks themselves are not read and not changed.  Computations that
take minutes are skipped unless ``JACOPY_RUN_SLOW`` is set (the suite's
usual marker).  ``TestWrongFixControl`` shows that a changed verdict turns
the pin red.

Where a notebook narrative disagrees with the verdict the library gives
today, the library verdict is what is pinned and the disagreement is
noted at the pin (never silently).
"""

import os
import types

import pytest

import jacopy
from jacopy.algebra.derivation import Act
from jacopy.algebra.lie_bracket_vf import LieBracketVF
from jacopy.central.objects import forms, functions, vector_fields
from jacopy.core.expr import Integer, Neg, Product, Sum
from jacopy.core.pairing import Pairing
from jacopy.core.registry import PropertyRegistry
from jacopy.proof.strategies import ExpandAndSimplify, ProofFailure

slow = pytest.mark.skipif(
    not os.environ.get("JACOPY_RUN_SLOW"),
    reason="minutes (notebook computation); set JACOPY_RUN_SLOW=1",
)


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def status_of(out):
    """``'/'.join`` of the distinct statuses of a prover result (or tuple of results)."""
    results = out if isinstance(out, tuple) else (out,)
    return "/".join(sorted({r.status for r in results}))


def pin(observed, expected):
    """Assert a dict of observed verdicts equals the pinned one (readable diff)."""
    assert observed == expected, {
        k: (observed.get(k), expected.get(k))
        for k in set(observed) | set(expected)
        if observed.get(k) != expected.get(k)
    }


def checked(thunk):
    """Status of a prover call; ``FAILED`` when it raises ``ProofFailure``."""
    try:
        return status_of(thunk())
    except ProofFailure:
        return "FAILED"


def normalized_by(engine, expr, registry):
    nf = jacopy.normalize(engine, expr, registry)
    if nf.stopped_by == "steps":
        raise RuntimeError(f"ExpansionEngine did not converge within 1024 steps; {nf.detail}")
    return nf.expr


def fmt(expr):
    return str(expr)


# ==========================================================================
# 1. algebroid_declarations_demo.ipynb
# ==========================================================================

ALG_STATEMENTS = (
    "[u,fv] = rho(u)(f)v + f[u,v]",
    "[fu,v] = -rho(v)(f)u + f[u,v] + L(Df,u,v)",
    "rho([u,v])(f) = [rho u,rho v](f)",
    "J(u,v,w) = 0",
)
ALG_SETS = (
    ("(none)", ()),
    ("almost-leibniz", ("almost-leibniz",)),
    ("local", ("local",)),
    ("pre-leibniz", ("pre-leibniz",)),
    ("leibniz", ("leibniz",)),
)

#: statement -> declaration set -> number of proof steps when it closes, None when inert
ALG_TABLE = {
    "(none)":         (None, None, None, None),
    "almost-leibniz": (2, None, None, None),
    "local":          (2, 2, None, None),
    "pre-leibniz":    (2, None, 4, None),
    "leibniz":        (2, None, None, 2),
}


class TestAlgebroidDeclarationsDemo:
    @pytest.fixture(scope="class")
    def env(self):
        from jacopy.central.algebroid import algebroid

        reg = PropertyRegistry()
        f, g = functions("f g", registry=reg)
        return reg, f, g, algebroid

    @staticmethod
    def _statements(alg, f):
        from jacopy.central.algebroid import jacobiator, locality_term

        u, v, w = alg.sections("u v w")
        return [
            (alg.bracket(u, Product(f, v)),
             Sum(Product(Act(alg.anchor(u), f), v), Product(f, alg.bracket(u, v)))),
            (alg.bracket(Product(f, u), v),
             Sum(Neg(Product(Act(alg.anchor(v), f), u)), Product(f, alg.bracket(u, v)),
                 locality_term(alg, f, u, v))),
            (Act(alg.anchor(alg.bracket(u, v)), f),
             Act(LieBracketVF(alg.anchor(u), alg.anchor(v)), f)),
            (jacobiator(alg, u, v, w), Integer(0)),
        ]

    @staticmethod
    def _try(alg, reg, lhs, rhs):
        from jacopy.central.algebroid import algebroid_engine

        try:
            ch = ExpandAndSimplify().prove(lhs, rhs, registry=reg,
                                           engine=algebroid_engine(alg, registry=reg))
            return len(ch.steps)
        except ProofFailure:
            return None

    def test_comparative_table_four_statements_five_sets(self, env):
        """§1: every statement closes exactly in the sets containing its axiom (20 cells)."""
        from jacopy.central.algebroid import algebroid

        reg, f, _g, _ = env
        observed = {}
        for set_name, decl in ALG_SETS:
            alg = algebroid("E", declare=decl)
            observed[set_name] = tuple(
                self._try(alg, reg, lhs, rhs) for lhs, rhs in self._statements(alg, f))
        pin(observed, ALG_TABLE)

    def test_multi_step_proof_under_leibniz_is_closed(self, env):
        """§2: <Df,[u,g v]> closes under `leibniz`, using exactly the right-Leibniz axiom."""
        from jacopy.central.algebroid import algebroid, algebroid_engine

        reg, f, g, _ = env
        E = algebroid("E", declare=("leibniz",))
        u, v, _w = E.sections("u v w")
        lhs = Pairing(E.D(f), E.bracket(u, Product(g, v)))
        rhs = Sum(Product(Act(E.anchor(u), g), Act(E.anchor(v), f)),
                  Product(g, Act(E.anchor(E.bracket(u, v)), f)))
        chain = ExpandAndSimplify().prove(lhs, rhs, registry=reg,
                                          engine=algebroid_engine(E, registry=reg))
        assert chain.steps[-1].after == Integer(0)
        axioms = sorted({s.rule for s in chain.steps if "(E)" in s.rule})
        assert axioms == ["coboundary (E): \u27e8Df, u\u27e9 = \u03c1(u)(f)",
                          "right-Leibniz (E): [u, fv] = \u03c1(u)(f)v + f[u,v]"]

    def test_anchor_morphism_under_leibniz_alone_is_an_honest_residual(self, env):
        """§3a: the morphism statement does NOT close under `leibniz`; the residual is the R-term."""
        from jacopy.central.algebroid import algebroid, algebroid_engine

        reg, f, _g, _ = env
        E = algebroid("E", declare=("leibniz",))
        u, v, _w = E.sections("u v w")
        with pytest.raises(ProofFailure) as exc:
            ExpandAndSimplify().prove(
                Act(E.anchor(E.bracket(u, v)), f),
                Act(LieBracketVF(E.anchor(u), E.anchor(v)), f),
                registry=reg, engine=algebroid_engine(E, registry=reg))
        head = str(exc.value).splitlines()[0]
        assert head == ("ExpandAndSimplify left residual ((-ρ(u)(ρ(v)(f))) + ρ(v)(ρ(u)(f)) "
                        "+ ρ([u,v]_E)(f)) when proving ρ([u,v]_E)(f) == [ρ(u),ρ(v)]_VF(f)")

    def test_flagship_theorem_then_cite_requires(self, env):
        """§3a': derived theorem is UNVERIFIED (hand-combined legs); the cited proof is UNVERIFIED
        (its theorem does not replay) and its `requires` lists the two declared axioms and the unreplayed theorem."""
        from jacopy.central.algebroid import algebroid, algebroid_engine, prove_anchor_morphism
        from jacopy.central.tangent.lie_bracket import LieBracketActionDefinition
        from jacopy.proof.result import prove as prove_with_requirements
        from jacopy.proof.theorems import TheoremBook, cite

        reg, f, _g, _ = env
        E = algebroid("E", declare=("leibniz",))
        u, v, _w = E.sections("u v w")
        res = prove_anchor_morphism(E, u, v, f, registry=reg)
        assert res.status == "UNVERIFIED"
        thm = res.theorem
        assert thm.from_axioms == ("right-Leibniz (E)", "Leibniz-Jacobi (E)")

        book = TheoremBook()
        book.add(thm)
        assert book.is_requirements_derived(thm.name) is True
        assert book.is_chain_replayed(thm.name) is False

        eng = algebroid_engine(E, registry=reg)
        eng.register(LieBracketActionDefinition())
        cite(eng, book, thm.name, allow_legacy=True)
        lhs, rhs = Act(E.anchor(E.bracket(u, v)), f), Act(LieBracketVF(E.anchor(u), E.anchor(v)), f)
        chain2 = ExpandAndSimplify().prove(lhs, rhs, registry=reg, engine=eng)
        assert [s.provenance_tag for s in chain2.steps] == ["theorem", "axiom", "axiom", None]

        out = prove_with_requirements(lhs, rhs, engine=eng, registry=reg)
        # the stored notebook output says CLOSED; the executed cell (and the library) say
        # UNVERIFIED because the cited theorem's chain does not replay -- the honest verdict
        assert out.status == "UNVERIFIED"
        listed = [(a.kind, a.name) for a in out.requires if a.kind in ("declared", "unreplayed")]
        assert [k for k, _ in listed] == ["declared", "declared", "unreplayed"]
        assert listed[0][1].startswith("Leibniz-Jacobi (E)")
        assert listed[1][1].startswith("right-Leibniz (E)")
        assert listed[2][1].startswith("theorem anchor_morphism_E_u_v: chain does not replay")

    def test_missing_declaration_finder(self, env):
        """§3b: the anchor-morphism statement closes after adding exactly `anchor-morphism`."""
        from jacopy.central.algebroid import DECLARATIONS, algebroid

        reg, f, _g, _ = env
        E = algebroid("E", declare=("leibniz",))
        assert sorted(E.declarations) == ["jacobi", "right-leibniz"]

        def lhs_rhs(alg):
            u, v, _w = alg.sections("u v w")
            return (Act(alg.anchor(alg.bracket(u, v)), f),
                    Act(LieBracketVF(alg.anchor(u), alg.anchor(v)), f))

        assert self._try(E, reg, *lhs_rhs(E)) is None
        closes = {}
        for d_ in DECLARATIONS:
            if E.declares(d_):
                continue
            cand = E.with_declarations(d_)
            closes[d_] = self._try(cand, reg, *lhs_rhs(cand))
            if closes[d_] is not None:
                break
        assert closes == {"left-leibniz": None, "anchor-morphism": 4}

    def test_false_identity_stays_open_with_every_declaration(self, env):
        """§3c: [u, g v] = g [u,v] is false; no declaration set closes it."""
        from jacopy.central.algebroid import DECLARATIONS, algebroid, algebroid_engine

        reg, _f, g, _ = env
        E_all = algebroid("E", declare=("local", "jacobi", "anchor-morphism"))
        u, v = E_all.sections("u v")
        with pytest.raises(ProofFailure) as exc:
            ExpandAndSimplify().prove(
                E_all.bracket(u, Product(g, v)), Product(g, E_all.bracket(u, v)),
                registry=reg, engine=algebroid_engine(E_all, registry=reg))
        assert str(exc.value).splitlines()[0] == (
            "ExpandAndSimplify left residual (ρ(u)(g) * v) when proving [u,(g * v)]_E == (g * [u,v]_E)")

        E0 = algebroid("E")
        u, v = E0.sections("u v")
        assert self._try(E0, reg, E0.bracket(u, Product(g, v)), Product(g, E0.bracket(u, v))) is None
        for d_ in DECLARATIONS:
            cand = E0.with_declarations(d_)
            cu, cv = cand.sections("u v")
            assert self._try(cand, reg, cand.bracket(cu, Product(g, cv)),
                             Product(g, cand.bracket(cu, cv))) is None, d_


# ==========================================================================
# 2. proof_system_demo.ipynb
# ==========================================================================

class TestProofSystemDemo:
    @pytest.fixture(scope="class")
    def env(self):
        from jacopy.central.tangent import tangent_engine

        reg = PropertyRegistry()
        X, Y, Z = vector_fields("X Y Z")
        f, g = functions("f g", registry=reg)
        return reg, X, Y, Z, f, g, tangent_engine(registry=reg)

    @staticmethod
    def _jacobi(X, Y, Z, f):
        from jacopy.central.tangent import lie_bracket

        return Sum(
            Act(lie_bracket(X, lie_bracket(Y, Z)), f),
            Act(lie_bracket(Y, lie_bracket(Z, X)), f),
            Act(lie_bracket(Z, lie_bracket(X, Y)), f),
        )

    def test_definitional_expansion_fires_one_rule(self, env):
        from jacopy.central.tangent import lie_bracket

        _reg, X, Y, _Z, f, _g, eng = env
        out, steps = eng.expand(lie_bracket(X, Y)(f))
        assert [s.rule for s in steps] == ["Lie bracket definition: [X, Y](f) = X(Y(f)) - Y(X(f))"]
        assert out._repr_inner() == "(X(Y(f)) + (-Y(X(f))))"

    def test_full_proof_trace_leibniz_second_slot_is_closed(self, env):
        from jacopy.central.tangent import prove_leibniz_second_slot

        reg, X, Y, _Z, f, g, _eng = env
        res = prove_leibniz_second_slot(X, f, Y, g, registry=reg)
        assert res.status == "CLOSED"
        chain = res.require()
        assert chain.steps[-1].after == Integer(0)
        assert [s.provenance_tag for s in chain.steps][:2] == ["axiom", "axiom"]

    def test_prefer_api_search_finds_a_three_step_proof(self, env):
        """The ``prefer=`` search closes the antisymmetry identity within budget with the
        3-step proof (expand both brackets, one simplify) and every scorer picks a proof.

        The stored notebook output shows 27 states / 9 distinct proofs / lengths up to 6 and a
        per-scorer table; the executed cell now shows 1 proof of length 3 (the strategy stops at
        the optimal one), so the notebook prose "every proof the search found" is stale.  Only
        the verdict (closed, not budget-limited, shortest length 3) is pinned, not the counts.
        """
        from jacopy.central.tangent import lie_bracket
        from jacopy.proof import SearchStrategy
        from jacopy.proof.search import SCORERS

        reg, X, Y, _Z, f, _g, eng = env
        lhs = Act(lie_bracket(X, Y), f)
        rhs = Neg(Act(lie_bracket(Y, X), f))
        s = SearchStrategy(prefer="shortest")
        chain = s.prove(lhs, rhs, registry=reg, engine=eng)
        st = s.last_stats
        assert st["budget_exhausted"] is False
        assert st["solutions_found"] >= 1 and min(st["solution_lengths"]) == 3
        assert chain.steps[-1].after == Integer(0) and len(chain.steps) == 3
        for pref in ("shortest", "readable", "elementary"):
            scores = [SCORERS[pref](sol) for sol in s.last_solutions]
            assert scores, pref

    def test_jacobi_expand_and_simplify_closes(self, env):
        reg, X, Y, Z, f, _g, eng = env
        det = ExpandAndSimplify().prove(self._jacobi(X, Y, Z, f), Integer(0), registry=reg, engine=eng)
        assert det.steps[-1].after == Integer(0)

    def test_jacobi_small_budget_beam_fallback_still_closes(self, env):
        """BUDGET: the BFS window fills (budget_exhausted), the beam fallback still closes it;
        a portfolio with a tiny search recovers the deterministic proof."""
        from jacopy.proof import PortfolioStrategy, SearchStrategy

        reg, X, Y, Z, f, _g, eng = env
        jac = self._jacobi(X, Y, Z, f)
        s_small = SearchStrategy(prefer="shortest", max_states=2000)
        chain = s_small.prove(jac, Integer(0), registry=reg, engine=eng)
        st = s_small.last_stats
        assert (st["engine"], st["budget_exhausted"], st["solutions_found"]) == ("beam", True, 0)
        assert chain.steps[-1].after == Integer(0)

        pf = PortfolioStrategy([SearchStrategy(prefer="shortest", max_depth=4, max_states=50),
                                ExpandAndSimplify()])
        assert pf.prove(jac, Integer(0), registry=reg, engine=eng).steps[-1].after == Integer(0)

    @slow
    def test_jacobi_exhaustive_search_budget_is_exhausted_but_closes(self, env):
        """BUDGET at max_states=20000: no distinct BFS proof, beam engine, budget exhausted, and
        the strategy still returns a closing chain.  (The notebook prose says 'the chosen
        11-step proof'; the executed output shows 0 distinct proofs / a 21-step beam chain, so
        the prose is stale -- the executed verdict is what is pinned.)"""
        from jacopy.proof import SearchStrategy

        reg, X, Y, Z, f, _g, eng = env
        sj = SearchStrategy(prefer="shortest", max_states=20000, max_solutions=8)
        chain = sj.prove(self._jacobi(X, Y, Z, f), Integer(0), registry=reg, engine=eng)
        st = sj.last_stats
        assert (st["engine"], st["budget_exhausted"], st["solutions_found"]) == ("beam", True, 0)
        assert chain.steps[-1].after == Integer(0)

    def test_theorem_book_prove_once_cite_forever(self, env):
        from jacopy.central.tangent import lie_bracket, prove_antisymmetry
        from jacopy.proof import ExpansionEngine, Theorem, TheoremBook, cite
        from jacopy.proof.registry_facts import registry_context

        reg, X, Y, _Z, f, _g, _eng = env
        book = TheoremBook()
        thm = Theorem(
            name="lie_antisymmetry",
            statement="[X, Y](f) = -[Y, X](f)",
            lhs=Act(lie_bracket(X, Y), f),
            rhs=Neg(Act(lie_bracket(Y, X), f)),
            proof=prove_antisymmetry(X, Y, f, registry=reg).require(),
            generality="generic-function",
        ).with_structural_requires(reg)
        book.add(thm)
        assert thm.requires_verified is True and thm.legacy is False
        # the stored notebook output says "nothing -- a definitional theorem"; the executed cell
        # lists the one registry fact the theorem rests on (f is a function), which is the
        # honest requirement
        reqs = [str(a) for a in thm.requires]
        assert len(reqs) == 1 and "Graded(degree=0) on f" in reqs[0]

        cited = cite(ExpansionEngine([]), book, "lie_antisymmetry")
        with registry_context(reg):
            out, steps = cited.expand(Act(lie_bracket(X, Y), f))
        assert [(s.rule, s.provenance_tag) for s in steps] == [
            # the statement says what the goal is: applied to the given f (K-SAG F25-5 lane R)
            ("theorem lie_antisymmetry ⇒: [X, Y](f) = -[Y, X](f) [proved applied to the given function f]", "theorem")]
        assert out._repr_inner() == "(-[Y,X]_VF(f))"

        cited_f = cite(ExpansionEngine([], mode="foundational"), book, "lie_antisymmetry")
        with registry_context(reg):
            _out, steps = cited_f.expand(Act(lie_bracket(X, Y), f))
        assert steps[0].provenance_tag == "theorem"
        assert [c.rule for c in steps[0].children] == [
            "Lie bracket definition: [X, Y](f) = X(Y(f)) - Y(X(f))",
            "Lie bracket definition: [X, Y](f) = X(Y(f)) - Y(X(f))",
            "simplify",
        ]

    def test_symmetry_aware_simplify(self, env):
        from jacopy.algorithms.simplify import simplify
        from jacopy.core.expr import Symbol
        from jacopy.core.multi_eval import MultiEval

        _reg, X, Y, _Z, f, _g, _eng = env
        (w,) = forms("ω", degree=2)
        assert simplify(Sum(MultiEval(w, Y, X), MultiEval(w, X, Y))) == Integer(0)
        assert simplify(MultiEval(w, X, X)) == Integer(0)
        A, B = Symbol("A"), Symbol("B")
        assert simplify(Sum(Product(f, A), Product(f, B)))._repr_inner() == "(f * (A + B))"


# ==========================================================================
# 3. bracket_twist_walkthrough.ipynb
# ==========================================================================

class TestBracketTwistWalkthrough:
    @pytest.fixture(scope="class")
    def w(self):
        from jacopy.packages.poisson.nambu import nambu_structure

        class NS:
            pass

        n = NS()
        n.reg = PropertyRegistry()
        n.f, n.g, n.h = functions("f g h", registry=n.reg)
        n.U, n.V, n.W, n.X = vector_fields("U V W X")
        n.om, n.et, n.mu = forms("ω η μ", degree=1)
        n.N = nambu_structure("θ", p=1)
        n.om2, n.et2 = forms("ω₂ η₂", degree=2)
        n.om5, n.et5 = forms("ω₅ η₅", degree=5)
        n.X1, n.X2, n.X3, n.X4, n.X5 = vector_fields("X₁ X₂ X₃ X₄ X₅")
        n.slots2, n.slots5 = (n.X1, n.X2), (n.X1, n.X2, n.X3, n.X4, n.X5)
        n.N3 = nambu_structure("Π₃", p=2)
        n.N6 = nambu_structure("Π₆", p=5)
        return n

    # ---- Part 1 -----------------------------------------------------------

    def test_twist_is_the_nambu_tilde_calculus(self, w):
        from jacopy.packages.drinfeld.twist import (
            prove_pi_twist_form_is_nambu, prove_pi_twist_vec_is_nambu_plus_r,
            prove_twisted_kappa_tilde, prove_twisted_lie_tilde, prove_twisted_z_bracket_is_koszul,
            twist_engine, twisted_dorfman,
        )

        N, reg = w.N, w.reg

        def psi(vec, form):
            return Sum(vec, N.sharp_vf(form)), form

        def psi_inverse(vec, form):
            return Sum(vec, Neg(N.sharp_vf(form))), form

        v2, f2 = psi_inverse(*psi(w.U, w.om))
        eng = twist_engine(N, reg)
        assert normalized_by(eng, Sum(v2, Neg(w.U)), reg) == Integer(0)
        assert normalized_by(eng, Sum(f2, Neg(w.om)), reg) == Integer(0)
        tw_vec, tw_form = twisted_dorfman(psi, psi_inverse, w.U, w.om, w.V, w.et)
        assert tw_form._repr_inner().startswith("(L_(U + θ(ω))(η)")

        observed = {
            "form part = Nambu double form part": checked(
                lambda: prove_pi_twist_form_is_nambu(N, w.U, w.om, w.V, w.et, (w.X,), registry=reg)),
            "vector part = Nambu double vector part + R'": checked(
                lambda: prove_pi_twist_vec_is_nambu_plus_r(N, w.U, w.om, w.V, w.et, w.h, registry=reg)),
            "tilde Lie derivative": checked(
                lambda: prove_twisted_lie_tilde(N, w.om, w.V, w.h, registry=reg)),
            "tilde second action": checked(
                lambda: prove_twisted_kappa_tilde(N, w.et, w.U, w.h, registry=reg)),
            "twisted Z-bracket = Koszul": checked(
                lambda: prove_twisted_z_bracket_is_koszul(N, w.om, w.et, (w.X,), registry=reg)),
        }
        pin(observed, {k: "CLOSED" for k in observed})

    # The calculus conditions are pinned one prover call per test where a call takes seconds, so
    # that no test crosses the fast tier's per-test ceiling (tests/conftest.py, slow tier).
    def test_calculus_conditions(self, w):
        from jacopy.packages.drinfeld.calculus_conditions import (
            prove_calculus_condition_one, prove_calculus_condition_three,
            prove_calculus_condition_two, prove_kappa_bracket, prove_kappa_kappa,
        )

        reg, U, V, W, X = w.reg, w.U, w.V, w.W, w.X
        om, et, mu, f = w.om, w.et, w.mu, w.f
        observed = {
            "cond 1": checked(lambda: prove_calculus_condition_one(U, V, mu, f, (X,), registry=reg)),
            "cond 2": checked(lambda: prove_calculus_condition_two(U, W, et, f, (X,), registry=reg)),
            "cond 3": checked(lambda: prove_calculus_condition_three(W, V, om, f, (X,), registry=reg)),
            "kappa kappa": checked(lambda: prove_kappa_kappa(U, V, om, f, (X,), registry=reg)),
            "kappa bracket": checked(lambda: prove_kappa_bracket(U, V, om, f, (X,), registry=reg)),
        }
        pin(observed, {k: "CLOSED" for k in observed})

    @pytest.mark.parametrize("prover_name", ["prove_tilde_calculus_condition_one",
                                             "prove_tilde_calculus_condition_two",
                                             "prove_tilde_calculus_condition_three"])
    def test_tilde_calculus_condition_declared(self, w, prover_name):
        """(D.5)-(D.7): the declared Poisson condition enters as instance records the engine derives
        (K-SAG F26 MEK-instance; hand-built and UNVERIFIED before)."""
        import jacopy.packages.drinfeld.tilde_calculus as tc

        prover = getattr(tc, prover_name)
        assert checked(lambda: prover(w.N, w.om, w.et, w.W, w.f, w.h, registry=w.reg)) == "CLOSED"

    def test_tilde_calculus_condition_one_without_the_declaration(self, w):
        """Withholding the Poisson declaration is an honest RESIDUAL, not a proof."""
        from jacopy.packages.drinfeld.tilde_calculus import prove_tilde_calculus_condition_one

        assert checked(lambda: prove_tilde_calculus_condition_one(
            w.N, w.om, w.et, w.W, w.f, w.h, registry=w.reg, declare_fi=False)) == "RESIDUAL"

    def _compat_and_morphism(self, w):
        from jacopy.packages.drinfeld.bracket_morphism import (
            prove_morphism_compat_condition, prove_morphism_compat_condition_dual,
            prove_phi_z_is_morphism, prove_total_anchor_is_bracket_morphism,
        )
        from jacopy.packages.drinfeld.double import (
            prove_nambu_double_right_leibniz_form, prove_nambu_double_right_leibniz_vec,
            prove_nambu_double_symmetric_part_form, prove_nambu_double_symmetric_part_vec,
        )
        from jacopy.packages.drinfeld.metric_invariance import (
            prove_a_invariance_of_gz, prove_a_mixing_condition, prove_double_metric_invariance,
            prove_dual_mixing_condition, prove_z_metric_invariance,
        )
        from jacopy.packages.drinfeld.tilde_calculus import (
            prove_jacobi_compat_d8, prove_jacobi_compat_d9, prove_jacobi_compat_d10,
            prove_jacobi_compat_d11, prove_jacobi_compat_d12, prove_jacobi_compat_d13,
        )

        N, reg, U, V, W, X = w.N, w.reg, w.U, w.V, w.W, w.X
        om, et, mu, f, h = w.om, w.et, w.mu, w.f, w.h
        c = checked
        return {
            "(D.8)": c(lambda: prove_jacobi_compat_d8(N, U, et, mu, registry=reg)),
            "(D.9)": c(lambda: prove_jacobi_compat_d9(N, U, et, mu, (X,), registry=reg)),
            "(D.10)": c(lambda: prove_jacobi_compat_d10(N, om, et, W, registry=reg)),
            "(D.11)": c(lambda: prove_jacobi_compat_d11(N, om, V, W, f, h, registry=reg)),
            "(D.12)": c(lambda: prove_jacobi_compat_d12(N, om, V, W, h, registry=reg)),
            "(D.13)": c(lambda: prove_jacobi_compat_d13(N, mu, U, V, h, registry=reg)),
            "(D.14)": c(lambda: prove_z_metric_invariance(N, om, et, mu, [], registry=reg)),
            # (D.16) and (D.18) are conditions on (p-1)-forms: at p = 1 they are scalars and take NO
            # vector slot.  The notebook passes (X,) and the text says "all of them close", but the
            # kernel now rejects the ill-typed goal (INVALID); the well-typed call is pinned below.
            "(D.16) notebook args": c(lambda: prove_a_mixing_condition(N, U, V, mu, (X,), registry=reg)),
            "(D.17)": c(lambda: prove_a_invariance_of_gz(N, U, et, mu, [], registry=reg)),
            "(D.18) notebook args": c(lambda: prove_dual_mixing_condition(N, om, et, W, (X,), registry=reg)),
            "(D.19)": c(lambda: prove_double_metric_invariance(N, U, om, V, et, W, mu, [], registry=reg)),
            "(4.20)": c(lambda: prove_morphism_compat_condition(N, U, et, h, registry=reg)),
            "(4.20) dual": c(lambda: prove_morphism_compat_condition_dual(N, om, V, h, registry=reg)),
            "theta# is a bracket morphism": c(lambda: prove_phi_z_is_morphism(N, om, et, h, registry=reg)),
            "double symmetric part vec": c(lambda: prove_nambu_double_symmetric_part_vec(N, U, om, V, et, h, registry=reg)),
            "double symmetric part form": c(lambda: prove_nambu_double_symmetric_part_form(N, U, om, V, et, (X,), registry=reg)),
            "double right-Leibniz vec": c(lambda: prove_nambu_double_right_leibniz_vec(N, U, om, V, et, f, h, registry=reg)),
            "double right-Leibniz form": c(lambda: prove_nambu_double_right_leibniz_form(N, U, om, V, et, f, (X,), registry=reg)),
            "(4.19) anchor morphism": c(lambda: prove_total_anchor_is_bracket_morphism(N, U, om, V, et, h, registry=reg)),
            "(4.19) without Poisson declaration": c(
                lambda: prove_total_anchor_is_bracket_morphism(N, U, om, V, et, h, registry=reg, declare_fi=False)),
            # control (not in the notebook): the well-typed (D.16)/(D.18) at p = 1 take no slot
            "(D.16) well-typed": c(lambda: prove_a_mixing_condition(N, U, V, mu, [], registry=reg)),
            "(D.18) well-typed": c(lambda: prove_dual_mixing_condition(N, om, et, W, [], registry=reg)),
        }

    def test_compatibility_metric_invariance_and_morphism_conditions(self, w):
        observed = self._compat_and_morphism(w)
        expected = {k: "CLOSED" for k in observed}
        expected["(D.16) notebook args"] = "INVALID"
        expected["(D.18) notebook args"] = "INVALID"
        expected["(4.19) without Poisson declaration"] = "RESIDUAL"
        pin(observed, expected)

    # ---- Part 2 -----------------------------------------------------------

    def test_exceptional_bracket_cross_term_and_twist_linearity(self, w):
        from jacopy.packages.drinfeld.examples import (
            exceptional_courant_bracket, prove_exceptional_twist_inverse, prove_exceptional_twist_linear,
        )

        vec, f2, f5 = exceptional_courant_bracket(w.U, w.om2, w.om5, w.V, w.et2, w.et5)
        assert vec._repr_inner() == "[U,V]_VF"
        assert f2._repr_inner() == "(L_U(η₂) + (-ι_V(d(ω₂))))"
        assert f5._repr_inner() == ("(L_U(η₅) + (-ι_V(d(ω₅))) + (-(η₂ ∧ d(ω₂))))")
        observed = {
            "Psi_Pi is linear": checked(lambda: prove_exceptional_twist_linear(
                w.N3, w.N6, w.U, w.om2, w.om5, w.f, w.h, registry=w.reg)),
            "Psi_Pi^-1 Psi_Pi = id": checked(lambda: prove_exceptional_twist_inverse(
                w.N3, w.N6, w.U, w.om2, w.om5, w.h, registry=w.reg)),
        }
        pin(observed, {k: "CLOSED" for k in observed})

    def test_rotated_bracket_decomposition_and_library_agreement(self, w):
        from jacopy.packages.drinfeld.examples import boxtimes, exceptional_courant_bracket
        from jacopy.packages.generalized.exceptional_rotation import (
            exceptional_rotation_engine, prove_rotated_form_decomposition,
            prove_rotated_vector_decomposition, rotated_exceptional_bracket,
        )
        from jacopy.packages.poisson.nambu import NambuSharpLinearityDefinition

        N3, N6, reg = w.N3, w.N6, w.reg

        def pi_block(a2, a5):
            return Sum(N3.sharp_vf(a2), N6.sharp_vf(a5), boxtimes(N3, a5))

        def psi_pi(vec, a2, a5):
            return Sum(vec, pi_block(a2, a5)), a2, a5

        def psi_pi_inverse(vec, a2, a5):
            return Sum(vec, Neg(pi_block(a2, a5))), a2, a5

        mine = psi_pi_inverse(*exceptional_courant_bracket(*psi_pi(w.U, w.om2, w.om5),
                                                          *psi_pi(w.V, w.et2, w.et5)))
        lib = rotated_exceptional_bracket(N3, N6, w.U, w.om2, w.om5, w.V, w.et2, w.et5)
        eng = exceptional_rotation_engine(N3, reg)
        eng.register(NambuSharpLinearityDefinition(N6, reg))
        assert [str(normalized_by(eng, Sum(a, Neg(b)), reg)) for a, b in zip(mine, lib)] == ["0", "0", "0"]
        observed = {
            "form slots": checked(lambda: prove_rotated_form_decomposition(
                N3, N6, w.U, w.om2, w.om5, w.V, w.et2, w.et5, registry=reg)),
            "vector slot": checked(lambda: prove_rotated_vector_decomposition(
                N3, N6, w.U, w.om2, w.om5, w.V, w.et2, w.et5, registry=reg)),
        }
        pin(observed, {k: "CLOSED" for k in observed})

    def test_unrotated_exceptional_bracket_library_theorems(self, w):
        from jacopy.packages.drinfeld.examples import (
            prove_exceptional_right_leibniz, prove_exceptional_symmetric_part,
        )

        args = (w.N3, w.U, w.om2, w.om5, w.V, w.et2, w.et5)
        observed = {
            "symmetric part": checked(lambda: prove_exceptional_symmetric_part(
                *args, w.slots2, w.slots5, registry=w.reg)),
            "right-Leibniz": checked(lambda: prove_exceptional_right_leibniz(
                *args, w.f, w.slots2, w.slots5, registry=w.reg)),
        }
        pin(observed, {k: "CLOSED" for k in observed})

    @slow
    def test_rotated_bracket_right_leibniz_and_symmetric_part_close_in_all_slots(self, w):
        """The six literal-zero normalisations of §2.4 (about 90 s)."""
        from jacopy import multi_eval
        from jacopy.central.calculus import ActExpansionDefinition, MultiEvalArgLinearityDefinition
        from jacopy.core.wedge import Wedge  # noqa: F401  (the wedge rules below act on it)
        from jacopy.central.tangent.exterior import d
        from jacopy.packages.drinfeld.examples import (
            boxtimes, exceptional_courant_bracket, exceptional_pairing_five, exceptional_pairing_two,
        )
        from jacopy.packages.drinfeld.twist import FormProductToWedgeDefinition, WedgeSumScalarDefinition
        from jacopy.packages.generalized import exceptional_rotation_engine
        from jacopy.packages.poisson.nambu import NambuSharpLinearityDefinition
        from jacopy.research.engine_assembly import WedgeGradedOrderDefinition, WedgeScalarFactorDefinition

        N3, N6, reg, U, V, f, h = w.N3, w.N6, w.reg, w.U, w.V, w.f, w.h
        om2, om5, et2, et5 = w.om2, w.om5, w.et2, w.et5

        def pi_block(a2, a5):
            return Sum(N3.sharp_vf(a2), N6.sharp_vf(a5), boxtimes(N3, a5))

        def psi_pi(vec, a2, a5):
            return Sum(vec, pi_block(a2, a5)), a2, a5

        def psi_pi_inverse(vec, a2, a5):
            return Sum(vec, Neg(pi_block(a2, a5))), a2, a5

        def rotated(U_, a2, a5, V_, b2, b5):
            return psi_pi_inverse(*exceptional_courant_bracket(*psi_pi(U_, a2, a5), *psi_pi(V_, b2, b5)))

        engine2 = exceptional_rotation_engine(N3, reg)
        for rule in (NambuSharpLinearityDefinition(N6, reg), ActExpansionDefinition(reg),
                     MultiEvalArgLinearityDefinition(reg), WedgeSumScalarDefinition(reg),
                     FormProductToWedgeDefinition(reg), WedgeGradedOrderDefinition(reg),
                     WedgeScalarFactorDefinition(reg)):
            engine2.register(rule)

        def verdict(diff, probe):
            return "CLOSED" if normalized_by(engine2, probe(diff), reg) == Integer(0) else "RESIDUAL"

        rho_f = Act(Sum(U, pi_block(om2, om5)), f)
        lv, l2, l5 = rotated(U, om2, om5, Product(f, V), Product(f, et2), Product(f, et5))
        bv, b2, b5 = rotated(U, om2, om5, V, et2, et5)
        cv, c2, c5 = rotated(V, et2, et5, U, om2, om5)
        Ux, x2, x5 = psi_pi(U, om2, om5)
        Vy, y2, y5 = psi_pi(V, et2, et5)
        sv, s2, s5 = psi_pi_inverse(Integer(0),
                                    d(exceptional_pairing_two(Ux, x2, Vy, y2)),
                                    d(exceptional_pairing_five(Ux, x2, x5, Vy, y2, y5)))
        vec_probe = lambda e: Act(e, h)
        p2 = lambda e: multi_eval(e, *w.slots2)
        p5 = lambda e: multi_eval(e, *w.slots5)
        observed = {
            "right-Leibniz vector": verdict(Sum(lv, Neg(Product(f, bv)), Neg(Product(rho_f, V))), vec_probe),
            "right-Leibniz 2-form": verdict(Sum(l2, Neg(Product(f, b2)), Neg(Product(rho_f, et2))), p2),
            "right-Leibniz 5-form": verdict(Sum(l5, Neg(Product(f, b5)), Neg(Product(rho_f, et5))), p5),
            "symmetric part vector": verdict(Sum(bv, cv, Neg(sv)), vec_probe),
            "symmetric part 2-form": verdict(Sum(b2, c2, Neg(s2)), p2),
            "symmetric part 5-form": verdict(Sum(b5, c5, Neg(s5)), p5),
        }
        pin(observed, {k: "CLOSED" for k in observed})


# ==========================================================================
# 4. bracket_twist_research_interface.ipynb
# ==========================================================================

def suite_rows(report):
    """``(axiom, component, status)`` for every check of an axiom-suite report."""
    return [(r.axiom, r.component, r.status) for r in report.results]



class TestBracketTwistResearchInterface:
    @pytest.fixture(scope="class")
    def r(self):
        from jacopy.packages.poisson.nambu import nambu_structure
        from jacopy.research import AlgebroidData, Bracket, SectionType
        from jacopy.packages.drinfeld.double import canonical_pairing, dorfman_double
        from jacopy.central.tangent.exterior import d

        class NS:
            pass

        n = NS()
        n.reg = PropertyRegistry()
        n.f, n.g, n.h = functions("f g h", registry=n.reg)
        n.U, n.V, n.W = vector_fields("U V W")
        n.T = SectionType.generalized_tangent()
        n.om, n.et, n.mu = forms("ω η μ", degree=1)
        n.N = nambu_structure("θ", p=1)
        n.e1, n.e2, n.e3 = (n.T.section(n.U, n.om), n.T.section(n.V, n.et), n.T.section(n.W, n.mu))
        n.standard = AlgebroidData(
            bracket=Bracket.from_components(n.T, dorfman_double, name="Dorfman"),
            anchor=lambda e: e[0],
            pairing=lambda a, b: (canonical_pairing(*a, *b),),
            D=lambda p: n.T.section(Integer(0), d(p)),
            lie_R=lambda e, g: (Act(e[0], g),),
            name="Dorfman on TM⊕T*M",
        )
        return n

    # ---- Part 1 -----------------------------------------------------------

    def test_matrix_inverse_and_axiom_suite_of_the_dorfman_structure(self, r):
        from jacopy.research import AxiomSuite, BlockMatrix, Map, assemble_engine

        Psi = BlockMatrix(r.T, [[1, Map(r.N.sharp_vf, "θ♯")], [0, 1]], name="Ψ_θ")
        back = Psi.inverse()(Psi(r.e1))
        eng_diffs = [str(normalized_by(assemble_engine(c, registry=r.reg, structures=(r.N,)),
                                       Sum(c, Neg(o)), r.reg)) for c, o in zip(back, r.e1)]
        assert eng_diffs == ["0", "0"]

        rep = AxiomSuite(r.standard, registry=r.reg, probe=r.h, structures=(r.N,)).run(
            r.e1, r.e2, r.f, e3=r.e3)
        assert rep.all_closed
        assert [(a, c, s) for a, c, s in suite_rows(rep)] == [
            ("right-Leibniz", "TM", "CLOSED"), ("right-Leibniz", "Λ¹T*M", "CLOSED"),
            ("symmetric part", "TM", "CLOSED"), ("symmetric part", "Λ¹T*M", "CLOSED"),
            ("anchor morphism", "ρ on probe", "CLOSED"),
            ("metric invariance", "pairing component 1 (scalar)", "CLOSED"),
            ("Leibniz-Jacobi", "TM", "CLOSED"), ("Leibniz-Jacobi", "Λ¹T*M", "CLOSED"),
        ]

    def test_transport_suite_identification_and_r_prime(self, r):
        from jacopy.packages.drinfeld.double import nambu_double
        from jacopy.packages.drinfeld.twist import r_twist
        from jacopy.research import AxiomSuite, BlockMatrix, Map, assemble_engine

        N, reg = r.N, r.reg
        Psi = BlockMatrix(r.T, [[1, Map(N.sharp_vf, "θ♯")], [0, 1]], name="Ψ_θ")
        twisted = r.standard.transport(Psi)
        tsuite = AxiomSuite(twisted, registry=reg, probe=r.h, structures=(N,))
        rep = tsuite.run(r.e1, r.e2, r.f)
        assert rep.all_closed and len(rep.results) == 5
        assert {s for _, _, s in suite_rows(rep)} == {"CLOSED"}

        tw = twisted.bracket(r.e1, r.e2)
        nb = r.T.section(*nambu_double(N, r.U, r.om, r.V, r.et))
        eng = assemble_engine(*tw, *nb, registry=reg, structures=(N,))
        assert normalized_by(eng, Sum(tw[1], Neg(nb[1])), reg) == Integer(0)
        assert normalized_by(eng, Sum(tw[0], Neg(nb[0]), Neg(r_twist(N, r.om, r.et))), reg) == Integer(0)
        # the Poisson condition is an explicit declaration: R' vanishes under it, not without it
        eng_fi = assemble_engine(r_twist(N, r.om, r.et), registry=reg, structures=(N,), declare_fi=True)
        assert normalized_by(eng_fi, r_twist(N, r.om, r.et), reg) == Integer(0)
        assert normalized_by(eng, r_twist(N, r.om, r.et), reg) != Integer(0)

        # the engine explains itself: the base is the no-declaration tilde engine
        assert any("no fundamental-identity declaration" in line for line in tsuite.last_report)

    # one prover call per test, so that none crosses the fast tier's per-test ceiling
    @pytest.mark.parametrize("prover_name", ["prove_tilde_calculus_condition_one",
                                             "prove_tilde_calculus_condition_two",
                                             "prove_tilde_calculus_condition_three"])
    def test_tilde_calculus_conditions_need_the_declared_poisson_condition(self, r, prover_name):
        """(D.5)-(D.7) under the declared Poisson condition: CLOSED (derived instance records,
        K-SAG F26 MEK-instance; UNVERIFIED before)."""
        import jacopy.packages.drinfeld.tilde_calculus as tc

        prover = getattr(tc, prover_name)
        assert checked(lambda: prover(r.N, r.om, r.et, r.W, r.f, r.h, registry=r.reg,
                                      declare_fi=True)) == "CLOSED"

    def test_dialect_bridge_koszul_agreement(self, r):
        from jacopy.packages.generalized.dialect_bridge import prove_koszul_dialects_agree

        (X,) = vector_fields("X")
        res = prove_koszul_dialects_agree(r.N, r.om, r.et, X, registry=r.reg)
        assert res.status == "CLOSED"
        assert res.theorem.statement.startswith("[ω,η]_Π (Nambu dialect")

    @slow
    def test_dialect_bridge_theta_form_jacobi_by_citation(self, r):
        """About 3 minutes: the Jacobi identity of the Koszul bracket, cited into the Nambu dialect."""
        from jacopy.packages.generalized.dialect_bridge import prove_theta_form_jacobi_by_citation

        (X,) = vector_fields("X")
        res = prove_theta_form_jacobi_by_citation(r.N, r.om, r.et, r.mu, X, r.f, registry=r.reg)
        assert res.status == "CLOSED"
        assert res.theorem.from_axioms == ("dialect bridge Π(ω) = π♯(ω)",
                                           "declared Poisson condition (in the cited theorem)",
                                           "CITED: prove_general_koszul_jacobi")

    # ---- 1.5 higher order (slow) -----------------------------------------

    @staticmethod
    def _part_one_at_order(r, p, *, jacobi):
        """Rebuild the notebook's ``part_one_at_order``; return (rows, identification, statuses)."""
        import jacopy.packages.drinfeld.bracket_morphism as bm
        import jacopy.packages.drinfeld.metric_invariance as mi
        import jacopy.packages.drinfeld.tilde_calculus as tc
        from jacopy.central.tangent.cartan import L as Lie
        from jacopy.central.tangent.exterior import d
        from jacopy.packages.drinfeld.double import canonical_pairing, dorfman_double, nambu_double
        from jacopy.packages.drinfeld.twist import r_twist
        from jacopy.packages.poisson.nambu import nambu_structure
        from jacopy.research import (
            AlgebroidData, AxiomSuite, BlockMatrix, Bracket, Map, SectionType, assemble_engine,
        )

        reg, h, f, U, V, W = r.reg, r.h, r.f, r.U, r.V, r.W
        Np = nambu_structure("Π", p=p)
        Tp = SectionType.generalized_tangent(p)
        a, b, c = forms("ω η μ", degree=p)
        slots_m1 = tuple(vector_fields(" ".join(f"Y{i}" for i in range(1, p))))
        slots_p = tuple(vector_fields(" ".join(f"Y{i}" for i in range(1, p + 1))))
        s1, s2, s3 = Tp.section(U, a), Tp.section(V, b), Tp.section(W, c)
        Psi_p = BlockMatrix(Tp, [[1, Map(Np.sharp_vf, "Π")], [0, 1]], name="Ψ_Π")
        base = AlgebroidData(
            bracket=Bracket.from_components(Tp, dorfman_double, name="Dorfman"),
            anchor=lambda e: e[0], pairing=lambda x, y: (canonical_pairing(*x, *y),),
            D=lambda q: Tp.section(Integer(0), d(q)),
            lie_R=lambda e, g: (Lie(e[0], g),),
            name=f"Dorfman on TM⊕Λ{p}")
        rep = AxiomSuite(base, registry=reg, probe=h, structures=(Np,)).run(s1, s2, f, e3=s3 if jacobi else None)
        rep.extend(AxiomSuite(base.transport(Psi_p), registry=reg, probe=h, structures=(Np,)).run(s1, s2, f))
        tw = base.transport(Psi_p).bracket(s1, s2)
        nb_ = Tp.section(*nambu_double(Np, U, a, V, b))
        e_ = assemble_engine(*tw, *nb_, registry=reg, structures=(Np,))
        ident = (normalized_by(e_, Sum(tw[1], Neg(nb_[1])), reg),
                 normalized_by(e_, Act(Sum(tw[0], Neg(nb_[0]), Neg(r_twist(Np, a, b))), h), reg))
        checks = [
            ("(D.5)", lambda: tc.prove_tilde_calculus_condition_one(Np, a, b, W, f, h, registry=reg)),
            ("(D.6)", lambda: tc.prove_tilde_calculus_condition_two(Np, a, b, W, f, h, registry=reg)),
            ("(D.7)", lambda: tc.prove_tilde_calculus_condition_three(Np, a, b, W, f, h, registry=reg)),
            ("(D.8)", lambda: tc.prove_jacobi_compat_d8(Np, U, b, c, registry=reg)),
            ("(D.9)", lambda: tc.prove_jacobi_compat_d9(Np, U, b, c, slots_p, registry=reg)),
            ("(D.10)", lambda: tc.prove_jacobi_compat_d10(Np, a, b, W, registry=reg)),
            ("(D.11)", lambda: tc.prove_jacobi_compat_d11(Np, a, V, W, f, h, registry=reg)),
            ("(D.12)", lambda: tc.prove_jacobi_compat_d12(Np, a, V, W, h, registry=reg)),
            ("(D.13)", lambda: tc.prove_jacobi_compat_d13(Np, c, U, V, h, registry=reg)),
            ("(D.14)", lambda: mi.prove_z_metric_invariance(Np, a, b, c, slots_m1, registry=reg)),
            ("(D.16)", lambda: mi.prove_a_mixing_condition(Np, U, V, c, slots_m1, registry=reg)),
            ("(D.17)", lambda: mi.prove_a_invariance_of_gz(Np, U, b, c, slots_m1, registry=reg)),
            ("(D.18)", lambda: mi.prove_dual_mixing_condition(Np, a, b, W, slots_m1, registry=reg)),
            ("(D.19)", lambda: mi.prove_double_metric_invariance(Np, U, a, V, b, W, c, slots_m1, registry=reg)),
            ("(4.19)", lambda: bm.prove_total_anchor_is_bracket_morphism(Np, U, a, V, b, h, registry=reg)),
        ]
        return suite_rows(rep), ident, {label: status_of(thunk()) for label, thunk in checks}

    #: the Appendix-D rows of §1.5: D.5-D.7 carry the declared Poisson condition (derived instance
    #: records: CLOSED since K-SAG F26 MEK-instance)
    _D_STATUS = {"(D.5)": "CLOSED", "(D.6)": "CLOSED", "(D.7)": "CLOSED",
                 **{k: "CLOSED" for k in ("(D.8)", "(D.9)", "(D.10)", "(D.11)", "(D.12)", "(D.13)",
                                          "(D.14)", "(D.16)", "(D.17)", "(D.18)", "(D.19)", "(4.19)")}}

    @slow
    def test_higher_order_p2_axiom_suite_identification_and_appendix_d(self, r):
        """About 2 minutes; p = 2 includes the Leibniz-Jacobi identity on the 2-form slot."""
        rows, ident, statuses = self._part_one_at_order(r, 2, jacobi=True)
        assert {s for _, _, s in rows} == {"CLOSED"} and len(rows) == 13
        assert ("Leibniz-Jacobi", "Λ²T*M", "CLOSED") in rows
        assert ident == (Integer(0), Integer(0))
        pin(statuses, self._D_STATUS)

    @slow
    def test_higher_order_p3_axiom_suite_identification_and_appendix_d(self, r):
        """About 40 s; p = 3 including (D.19) double metric invariance (no Jacobi row)."""
        rows, ident, statuses = self._part_one_at_order(r, 3, jacobi=False)
        assert {s for _, _, s in rows} == {"CLOSED"} and len(rows) == 10
        assert not any(a == "Leibniz-Jacobi" for a, _, _ in rows)
        assert ident == (Integer(0), Integer(0))
        pin(statuses, self._D_STATUS)

    # ---- Part 2 -----------------------------------------------------------

    @pytest.fixture(scope="class")
    def x(self, r):
        from jacopy.central.tangent.cartan import L as Lie
        from jacopy.central.tangent.exterior import d
        from jacopy.core.wedge import Wedge
        from jacopy.packages.drinfeld.examples import (
            boxtimes, exceptional_courant_bracket, exceptional_pairing_five, exceptional_pairing_two,
        )
        from jacopy.packages.poisson.nambu import nambu_structure
        from jacopy.research import AlgebroidData, BlockMatrix, Bracket, Map, SectionType

        class NS:
            pass

        n = NS()
        n.T3 = SectionType.exceptional()
        n.N3 = nambu_structure("Π₃", p=2)
        n.N6 = nambu_structure("Π₆", p=5)
        n.om2, n.et2, n.ze2 = forms("ω₂ η₂ ζ₂", degree=2)
        n.om5, n.et5, n.ze5 = forms("ω₅ η₅ ζ₅", degree=5)
        n.x1 = n.T3.section(r.U, n.om2, n.om5)
        n.x2 = n.T3.section(r.V, n.et2, n.et5)
        n.x3 = n.T3.section(r.W, n.ze2, n.ze5)
        n.exceptional = AlgebroidData(
            bracket=Bracket.from_components(n.T3, exceptional_courant_bracket, name="exceptional Courant"),
            anchor=lambda e: e[0],
            pairing=lambda a, b: (exceptional_pairing_two(a[0], a[1], b[0], b[1]),
                                  exceptional_pairing_five(*a, *b)),
            D=lambda p2, p5: n.T3.section(Integer(0), d(p2), d(p5)),
            lie_R=lambda e, r1, r4: (Lie(e[0], r1), Sum(Lie(e[0], r4), Neg(Wedge(r1, d(e[1]))))),
            name="exceptional on TM⊕Λ²⊕Λ⁵",
        )
        P3 = Map(n.N3.sharp_vf, "Π₃")
        P6 = Map(n.N6.sharp_vf, "Π₆")
        BX = Map(lambda w5: boxtimes(n.N3, w5), "Π₃⊛Π₃")
        n.PsiPi = BlockMatrix(n.T3, [[1, P3, P6 + BX], [0, 1, 0], [0, 0, 1]], name="Ψ_Π")
        n.rotated = n.exceptional.transport(n.PsiPi)
        return n

    def test_exceptional_bracket_and_rotation_matrix_are_built(self, r, x):
        br = x.exceptional.bracket(x.x1, x.x2)
        assert str(br) == ("[U,V]_VF ⊕ (L_U(η₂) + (-ι_V(d(ω₂)))) ⊕ "
                           "(L_U(η₅) + (-ι_V(d(ω₅))) + (-(η₂ ∧ d(ω₂))))")
        assert "Π₃⊛Π₃" in str(x.PsiPi)

    @slow
    def test_exceptional_suite_unrotated(self, r, x):
        """About 50 s: includes Leibniz-Jacobi on the vector and 2-form slots (not the 5-form slot)."""
        from jacopy.research import AxiomSuite

        suite = AxiomSuite(x.exceptional, registry=r.reg, probe=r.h, structures=(x.N3, x.N6))
        rep = suite.run(x.x1, x.x2, r.f)
        rep.extend(suite.metric_invariance(x.x1, x.x2, x.x3))
        rep.extend(suite.jacobi(x.x1, x.x2, x.x3, components=(0, 1), max_steps=4000))
        assert rep.all_closed
        assert suite_rows(rep) == [
            ("right-Leibniz", "TM", "CLOSED"), ("right-Leibniz", "Λ²T*M", "CLOSED"),
            ("right-Leibniz", "Λ⁵T*M", "CLOSED"),
            ("symmetric part", "TM", "CLOSED"), ("symmetric part", "Λ²T*M", "CLOSED"),
            ("symmetric part", "Λ⁵T*M", "CLOSED"),
            ("anchor morphism", "ρ on probe", "CLOSED"),
            ("metric invariance", "pairing component 1 (1-form)", "CLOSED"),
            ("metric invariance", "pairing component 2 (4-form)", "CLOSED"),
            ("Leibniz-Jacobi", "TM", "CLOSED"), ("Leibniz-Jacobi", "Λ²T*M", "CLOSED"),
        ]

    @slow
    def test_exceptional_suite_rotated(self, r, x):
        """About 80 s: right-Leibniz, symmetric part, anchor morphism of the rotated bracket."""
        from jacopy.research import AxiomSuite

        suite = AxiomSuite(x.rotated, registry=r.reg, probe=r.h, structures=(x.N3, x.N6))
        rep = suite.run(x.x1, x.x2, r.f)
        assert rep.all_closed
        assert suite_rows(rep) == [
            ("right-Leibniz", "TM", "CLOSED"), ("right-Leibniz", "Λ²T*M", "CLOSED"),
            ("right-Leibniz", "Λ⁵T*M", "CLOSED"),
            ("symmetric part", "TM", "CLOSED"), ("symmetric part", "Λ²T*M", "CLOSED"),
            ("symmetric part", "Λ⁵T*M", "CLOSED"),
            ("anchor morphism", "ρ on probe", "CLOSED"),
        ]
        # the two wedge rules the first notebook wrote by hand are library rules, added by the scan
        report = "\n".join(suite.last_report)
        assert "wedge graded commutativity" in report and "wedge factor scalar pull-out" in report

    def test_term_separation_and_frame_formula(self, r, x):
        from jacopy.algorithms.simplify import simplify
        from jacopy.central.objects import frame
        from jacopy.core.multi_eval import MultiEval
        from jacopy.packages.generalized.exceptional_double import exceptional_double  # noqa: F401
        from jacopy.packages.generalized.exceptional_rotation import (
            prove_rotated_form_decomposition, prove_rotated_vector_decomposition,
            rotated_exceptional_bracket,
        )
        from jacopy.research import antisymmetrize_indices, assemble_engine, swap_indices

        N3, N6, reg = x.N3, x.N6, r.reg
        lib = x.T3.section(*rotated_exceptional_bracket(N3, N6, r.U, x.om2, x.om5, r.V, x.et2, x.et5))
        mine = x.rotated.bracket(x.x1, x.x2)
        eng = assemble_engine(*lib, *mine, registry=reg, structures=(N3, N6))
        assert [str(normalized_by(eng, Sum(a, Neg(b)), reg)) for a, b in zip(mine, lib)] == ["0", "0", "0"]
        observed = {
            "form slots": status_of(prove_rotated_form_decomposition(
                N3, N6, r.U, x.om2, x.om5, r.V, x.et2, x.et5, registry=reg)),
            "vector slot": status_of(prove_rotated_vector_decomposition(
                N3, N6, r.U, x.om2, x.om5, r.V, x.et2, x.et5, registry=reg)),
        }
        pin(observed, {k: "CLOSED" for k in observed})

        # 2.4: the antisymmetriser builds 5 Pi^{[a1a2a3} Pi^{a4a5]c}; swaps flip the sign
        fr = frame()
        co = fr.dual()

        def Pi3(*idx):
            return MultiEval(N3.pi, *(co.field(i) for i in idx), alternating=True, slot_kind="covector")

        product = Product(Pi3("a1", "a2", "a3"), Pi3("a4", "a5", "c"))
        anti = antisymmetrize_indices(product, ("a1", "a2", "a3", "a4", "a5"))
        formula = Product(Integer(5), anti)
        assert len(anti.children[1].children) == 120
        for a, b in (("a1", "a2"), ("a3", "a4"), ("a1", "a5")):
            assert simplify(Sum(formula, swap_indices(formula, a, b)), reg) == Integer(0)
        assert "c" in formula._repr_inner()

    def test_boxtimes_components_are_the_frame_formula(self, r, x):
        from jacopy.central.objects import frame
        from jacopy.packages.generalized.frame_evaluation import prove_boxtimes_components_are_413

        res = prove_boxtimes_components_are_413(x.N3, frame(), ("a1", "a2", "a3", "a4", "a5"), "c",
                                                registry=r.reg)
        assert res.status == "CLOSED"
        assert res.theorem is not None

    @slow
    def test_five_form_slot_jacobi_and_the_even_odd_family(self, r, x):
        """About 25 s.  The 5-form slot combines three legs by hand (UNVERIFIED); across the family
        TM + Lambda^p + Lambda^(2p+1) the top-slot Jacobi is UNVERIFIED for even p and an honest
        RESIDUAL (an obstruction) for odd p."""
        from jacopy.packages.drinfeld.examples import prove_exceptional_jacobi_five, prove_top_slot_jacobi
        from jacopy.packages.poisson.nambu import nambu_structure

        X5 = vector_fields("X₁ X₂ X₃ X₄ X₅")
        res, assumptions = prove_exceptional_jacobi_five(
            x.N3, r.U, x.om2, x.om5, r.V, x.et2, x.et5, r.W, x.ze2, x.ze5, X5,
            registry=r.reg, cite_dorfman=True)
        assert res.status == "UNVERIFIED"
        assert [s.rule for s in res.chain.steps] == [
            "top-slot Jacobiator = Dorfman Jacobiator + cross Jacobiator (linear split)",
            "cross Jacobiator normalizes to 0 (form level)",
            "Dorfman top-slot Leibniz-Jacobi (cited library theorem, 6.C)",
        ]
        assert assumptions == ("Dorfman Leibniz-Jacobi on the top slot (CITED, 6.C degree-general)",)

        verdicts = {}
        for p in (1, 2, 3, 4):
            a, b, c = forms("α β γ", degree=p)
            A, B, C = forms("A B C", degree=2 * p + 1)
            slots = vector_fields(" ".join(f"Y{i}" for i in range(2 * p + 1)))
            rr, _ = prove_top_slot_jacobi(nambu_structure("Π", p=p), r.U, a, A, r.V, b, B, r.W, c, C,
                                          slots, registry=r.reg, cite_dorfman=True)
            verdicts[p] = (rr.status, rr.residual._repr_inner()[:60] if rr.status == "RESIDUAL" else None)
        obstruction = "(-2 * (d(β) ∧ ι_W(d(α))))"
        assert verdicts == {1: ("RESIDUAL", obstruction), 2: ("UNVERIFIED", None),
                            3: ("RESIDUAL", obstruction), 4: ("UNVERIFIED", None)}

    @slow
    def test_rotated_is_the_exceptional_double_plus_r_prime(self, r, x):
        """About 35 s: the mixed R' conditions of §2.6, and the honest failure without the declaration."""
        from jacopy.packages.generalized.exceptional_double import (
            exceptional_double, exceptional_r_twist, prove_exceptional_r_twist_bidegree_split,
            prove_exceptional_r_twist_symmetric_part, prove_r22_reduces_to_lifted_cross_term,
            prove_r25_is_lie_tilde_equivariance_defect, prove_rotated_is_exceptional_double_plus_r,
        )
        from jacopy.research import assemble_engine

        N3, N6, reg = x.N3, x.N6, r.reg
        U, V, h = r.U, r.V, r.h
        double = x.T3.section(*exceptional_double(N3, N6, U, x.om2, x.om5, V, x.et2, x.et5))
        Rp = x.T3.section(exceptional_r_twist(N3, N6, x.om2, x.om5, x.et2, x.et5), Integer(0), Integer(0))
        diff = x.rotated.bracket(x.x1, x.x2) - double - Rp
        eng = assemble_engine(*diff, registry=reg, structures=(N3, N6))
        assert [str(normalized_by(eng, Act(diff[0], h), reg))] + [str(normalized_by(eng, c, reg)) for c in diff[1:]] \
            == ["0", "0", "0"]

        observed = {
            "rotated = double + (R',0,0)": status_of(prove_rotated_is_exceptional_double_plus_r(
                N3, N6, U, x.om2, x.om5, V, x.et2, x.et5, h, registry=reg)),
            "R' bidegree split": status_of(prove_exceptional_r_twist_bidegree_split(
                N3, N6, x.om2, x.om5, x.et2, x.et5, h, registry=reg)),
            "R'25 = tilde-equivariance defect": status_of(prove_r25_is_lie_tilde_equivariance_defect(
                N3, N6, x.om2, x.et5, h, registry=reg)),
            "sym R'": status_of(prove_exceptional_r_twist_symmetric_part(
                N3, N6, x.om2, x.om5, x.et2, x.et5, h, registry=reg)),
            "R'22 under declared FI": status_of(prove_r22_reduces_to_lifted_cross_term(
                N3, N6, x.om2, x.et2, h, registry=reg, declare_fi=True)),
            "R'22 without the declaration": checked(lambda: prove_r22_reduces_to_lifted_cross_term(
                N3, N6, x.om2, x.et2, h, registry=reg, declare_fi=False)),
        }
        expected = {k: "CLOSED" for k in observed}
        expected["R'22 without the declaration"] = "FAILED"
        pin(observed, expected)

    def test_display_layer_renders_the_closed_theorem(self, r, x):
        from jacopy.display import display_chain, display_theorem, theorem_to_latex_document
        from jacopy.packages.generalized.exceptional_double import prove_r25_is_lie_tilde_equivariance_defect

        res = prove_r25_is_lie_tilde_equivariance_defect(x.N3, x.N6, x.om2, x.et5, r.h, registry=r.reg)
        assert res.status == "CLOSED"
        thm, chain = res.theorem, res.require()
        assert "jacopy-theorem" in str(display_theorem(thm, max_steps=3))
        assert str(display_chain(chain, max_steps=2))
        assert theorem_to_latex_document(thm, max_steps=3).lstrip().startswith("\\documentclass")


# ==========================================================================
# wrong-fix control
# ==========================================================================

class TestWrongFixControl:
    """A changed verdict must turn the pins red.  Each control patches the verdict source (a
    status, or the rule that produces it) the way a wrong fix would and asserts that the pinned
    comparison then fails."""

    def test_pin_goes_red_when_a_status_changes(self):
        with pytest.raises(AssertionError):
            pin({"(D.8)": "RESIDUAL"}, {"(D.8)": "CLOSED"})
        pin({"(D.8)": "CLOSED"}, {"(D.8)": "CLOSED"})

    def test_a_prover_returning_another_status_turns_the_walkthrough_pin_red(self, monkeypatch):
        import jacopy.packages.drinfeld.tilde_calculus as tc

        probe = TestBracketTwistWalkthrough()
        from jacopy.packages.poisson.nambu import nambu_structure

        class NS:
            pass

        w = NS()
        w.reg = PropertyRegistry()
        w.f, w.g, w.h = functions("f g h", registry=w.reg)
        w.U, w.V, w.W, w.X = vector_fields("U V W X")
        w.om, w.et, w.mu = forms("ω η μ", degree=1)
        w.N = nambu_structure("θ", p=1)
        # the unpatched side, (D.8) CLOSED on these same objects, is the walkthrough's own pin
        # (TestBracketTwistWalkthrough::test_compatibility_metric_invariance_and_morphism_conditions);
        # computing it again here doubled this control's cost to the fast tier's ceiling (K-SAG F25-5 C)

        def wrong_fix(*a, **k):
            # a wrong fix that makes the prover stop closing (the verdict carrier is `.status`)
            return types.SimpleNamespace(status="RESIDUAL")

        monkeypatch.setattr(tc, "prove_jacobi_compat_d8", wrong_fix)
        bad = probe._compat_and_morphism(w)
        assert bad["(D.8)"] == "RESIDUAL"
        with pytest.raises(AssertionError):
            pin(bad, {k: "CLOSED" for k in bad} | {
                "(D.16) notebook args": "INVALID", "(D.18) notebook args": "INVALID",
                "(4.19) without Poisson declaration": "RESIDUAL"})

    def test_closing_a_false_identity_turns_the_algebroid_pin_red(self, monkeypatch):
        """A wrong fix that lets ExpandAndSimplify close an open residual flips the table."""
        from jacopy.central.algebroid import algebroid

        env = TestAlgebroidDeclarationsDemo()
        reg = PropertyRegistry()
        f, _g = functions("f g", registry=reg)
        alg = algebroid("E")
        lhs, rhs = env._statements(alg, f)[0]
        assert env._try(alg, reg, lhs, rhs) is None           # inert with no declaration
        monkeypatch.setattr(ExpandAndSimplify, "prove", lambda self, *a, **k: type("C", (), {"steps": [1]})())
        assert env._try(alg, reg, lhs, rhs) == 1              # the wrong fix "closes" it
        with pytest.raises(AssertionError):
            pin({"(none)": (1, None, None, None)}, {"(none)": ALG_TABLE["(none)"]})
