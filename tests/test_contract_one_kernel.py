"""One prove, one kernel (K-SAG F25 round 2, lane P; F25G T1 R-1).

A CLOSED (or UNVERIFIED) ``ProofResult`` is built in ONE sealed place,
``jacopy.proof.result.certify``: THE goal gate plus the replay of the
proposed chain. Every entry — ``prove`` with every ``method`` and every
``prefer``, every library ``Strategy`` (and a caller's own), ``show_equal``,
``ProofResult.from_chain`` / ``from_theorem``, ``Theorem.chain_replayed``,
``VanishingCondition.holds``, ``prove_operator_equation`` — reaches it.

* AST ratchet: the seal is set only in ``certify``; no library site builds
  a CLOSED / UNVERIFIED result itself; every ``Strategy`` subclass's
  ``prove`` is gated.
* Property: a goal THE gate refuses (INVALID / RESIDUAL) closes on no
  entry, with no method, no scorer and no strategy.
* Engine boundary: no prove entry lets an exception escape — a rule that
  raises is a RESIDUAL with its reason.
* Wrong-fix controls: a direct CLOSED construction raises; an ungated
  strategy is still gated; a kernel without the gate would close the
  F25G cases.
"""

from __future__ import annotations

import ast
import pathlib

import pytest

import jacopy
from jacopy.algebra.derivation import Act
from jacopy.brackets.derived import VanishingCondition
from jacopy.central.objects import forms, functions, p_vectors, vector_fields
from jacopy.central.objects.interior import Interior
from jacopy.central.tangent.engine import tangent_engine
from jacopy.central.tangent.exterior import CARTAN_TM, d
from jacopy.core.expr import Integer, Neg, Power, Product, Sum, Symbol
from jacopy.core.multi_eval import MultiEval
from jacopy.core.pairing import Pairing
from jacopy.core.registry import PropertyRegistry
from jacopy.errors import ProofFailure
from jacopy.packages.poisson.core import SharpVF
from jacopy.proof import (
    SCORERS,
    AgreementOnGenerators,
    ExpandAndSimplify,
    PortfolioStrategy,
    SearchStrategy,
    Strategy,
    UnrollToFoundations,
)
from jacopy.proof.chain import ProofChain
from jacopy.proof.normalize import normalize
from jacopy.proof.result import Goal, ProofResult, certify, goal_gate, prove
from jacopy.proof.step import ProofStep
from jacopy.proof.theorems import Theorem
from jacopy.proof.verifier import prove_operator_equation, show_equal

ROOT = pathlib.Path(jacopy.__file__).resolve().parent
Z = Integer(0)


@pytest.fixture(scope="module")
def env():
    reg = PropertyRegistry()
    g, h = functions("g h", registry=reg)
    X, Y = vector_fields("X Y")
    a, b = forms("a b", degree=1)
    (w,) = forms("w", degree=2)
    (P,) = p_vectors("P", degree=2)
    (P3,) = p_vectors("P3", degree=3)
    eng = tangent_engine(registry=reg)
    return dict(reg=reg, g=g, h=h, X=X, Y=Y, a=a, b=b, w=w, P=P, P3=P3, eng=eng)


def _refused(e):
    """Goals THE gate refuses (F25G K2 S-1, T1 S-1, K1/K-1 families and the
    lead's merge criterion ``⟨T,X⟩ = ⟨T,X⟩``)."""
    g, h, X, a, w, P, P3 = (e[k] for k in ("g", "h", "X", "a", "w", "P", "P3"))
    T = Symbol("T")
    U = Power(Z, Integer(-1))
    V = SharpVF(P, w)                               # P♯w: a 2-form through a bivector's sharp — ill-typed
    return [
        ("<dg,h> = h*g", Pairing(d(g), h), Product(h, g)),          # a 1-form paired with a function
        ("L_P g = P(g)", Act(CARTAN_TM.lie(P), g), Act(P, g)),      # a bivector as a Lie direction
        ("iota_f a = <a,f>", Act(Interior(g), a), Pairing(a, g)),  # a function as an interior direction
        ("<T,X> = <T,X>", Pairing(T, X), Pairing(T, X)),            # undeclared T (merge criterion)
        ("U = U", U, U),                                             # an undefined value
        ("g*P#w - g*P#w = 0", Sum(Product(g, V), Neg(Product(g, V))), Z),
        ("P3#a terms", Sum(Act(SharpVF(P3, a), g), Neg(Act(SharpVF(P3, a), g))), Z),
    ]


def _strategies(e):
    class Functions:
        generators = (e["g"],)

    out = [ExpandAndSimplify(), UnrollToFoundations(ExpandAndSimplify()),
           PortfolioStrategy([SearchStrategy(), ExpandAndSimplify()])]
    out += [SearchStrategy(prefer=p, max_states=400) for p in SCORERS]
    return out


def test_no_entry_closes_a_goal_the_gate_refuses(env):
    reg, eng = env["reg"], env["eng"]
    for label, lhs, rhs in _refused(env):
        verdict = goal_gate(lhs, rhs, reg)
        assert verdict is not None and verdict[0] in ("INVALID", "RESIDUAL"), label
        statuses = [prove(lhs, rhs, engine=eng, registry=reg).status]
        statuses += [prove(lhs, rhs, engine=eng, registry=reg, method="search", prefer=p).status for p in SCORERS]
        statuses += [prove(lhs, rhs, engine=eng, registry=reg, method=s).status for s in _strategies(env)]
        assert "CLOSED" not in statuses and "UNVERIFIED" not in statuses, (label, statuses)
        assert set(statuses) <= {verdict[0]}, (label, statuses)
        for s in _strategies(env):
            with pytest.raises(ProofFailure):
                show_equal(lhs, rhs, registry=reg, engine=eng, strategy=s)
            with pytest.raises(ProofFailure):
                s.prove(lhs, rhs, registry=reg, engine=eng)
        assert not VanishingCondition(Sum(lhs, Neg(rhs))).holds(reg), label


def _ungated_chain(eng, reg, lhs, rhs):
    """A chain for ``lhs − rhs → …`` produced by the (ungated) normalizer:
    machine-produced steps a caller can hand to the record constructors."""
    nf = normalize(eng, Sum(lhs, Neg(rhs)), reg, record=True, whole_steps=True)
    return nf.expr, ProofChain(list(nf.chain))


def test_record_constructors_ask_the_kernel(env):
    reg, eng = env["reg"], env["eng"]
    for label, lhs, rhs in _refused(env):
        final, chain = _ungated_chain(eng, reg, lhs, rhs)
        if not len(chain):
            continue
        goal = Goal(Sum(lhs, Neg(rhs)), final)
        res = ProofResult.from_chain(chain, goal, registry=reg)
        assert res.status in ("INVALID", "RESIDUAL"), (label, res.status)
        th = Theorem("bad", label, goal.lhs, goal.rhs, chain).with_structural_requires(reg)
        assert not th.chain_replayed, label
        assert ProofResult.from_theorem(th, registry=reg).status in ("INVALID", "RESIDUAL"), label


def test_the_typed_twins_close_on_every_entry(env):
    reg, eng, g, X = env["reg"], env["eng"], env["g"], env["X"]
    lhs, rhs = Pairing(d(g), X), Act(X, g)
    assert prove(lhs, rhs, engine=eng, registry=reg).closed
    assert prove(lhs, rhs, engine=eng, registry=reg, method="search").closed
    for s in _strategies(env):
        assert prove(lhs, rhs, engine=eng, registry=reg, method=s).closed, type(s).__name__
        assert show_equal(lhs, rhs, registry=reg, engine=eng, strategy=s)


def test_operator_equation_is_typed_applied_to_the_generators(env):
    """F25G K1 M-1: ``L_X = X`` on functions is well typed (the gate types
    ``L_X(g)`` and ``X(g)``), and closes; a wrong operator equation does not."""
    reg, eng, g, X, Y = env["reg"], env["eng"], env["g"], env["X"], env["Y"]

    class Functions:
        generators = (g,)

    assert goal_gate(jacopy.lie_derivative(X), X, reg) is not None  # as object equality: different kinds
    assert goal_gate(jacopy.lie_derivative(X), X, reg, on=(g,)) is None
    assert prove_operator_equation(jacopy.lie_derivative(X), X, Functions(), registry=reg, engine=eng).closed
    assert prove_operator_equation(X, jacopy.lie_derivative(X), Functions(), registry=reg, engine=eng).closed
    assert not prove_operator_equation(jacopy.lie_derivative(X), Y, Functions(), registry=reg, engine=eng).closed
    # a 1-form is no operator on functions: never closes (refused by the gate or by the certificate)
    res = prove(env["a"], X, engine=eng, registry=reg, method=AgreementOnGenerators(Functions()))
    assert res.status in ("INVALID", "RESIDUAL"), res


def test_a_callers_strategy_is_gated_too(env):
    """The kernel and the automatic gate cover a strategy the library does
    not know (statically invisible: a caller's class)."""
    reg, eng = env["reg"], env["eng"]
    label, lhs, rhs = _refused(env)[0]

    class Fabricate(Strategy):  # no decorator: Strategy gates every subclass's prove
        def prove(self, lhs, rhs, *, registry=None, engine=None):
            return _ungated_chain(engine, registry, lhs, rhs)[1]

    assert getattr(Fabricate.prove, "__jacopy_gated__", False)
    with pytest.raises(ProofFailure, match="INVALID"):
        Fabricate().prove(lhs, rhs, registry=reg, engine=eng)
    assert prove(lhs, rhs, engine=eng, registry=reg, method=Fabricate()).status == "INVALID"


def test_hand_built_chain_is_unverified_not_closed(env):
    reg, eng, g, X = env["reg"], env["eng"], env["g"], env["X"]
    lhs, rhs = Pairing(d(g), X), Act(X, g)
    chain = ProofChain([ProofStep(lhs, rhs, rule="by hand", justification="the author's word")])
    res = ProofResult.from_chain(chain, Goal(lhs, rhs), registry=reg)
    assert res.status == "UNVERIFIED" and not res.closed and res.reason
    narrative = ProofChain([ProofStep(Product(g, g), Z, rule="narrative", justification="a story")])
    assert certify(Goal(lhs, rhs), narrative, registry=reg).status == "UNVERIFIED"


def test_wrong_fix_a_direct_closed_result_raises(env):
    lhs = env["g"]
    for status in ("CLOSED", "UNVERIFIED"):
        with pytest.raises(ValueError, match="proof kernel"):
            ProofResult(goal=Goal(lhs, lhs), status=status, reason="x")


def test_wrong_fix_without_the_gate_the_kernel_would_close(env, monkeypatch):
    """The property test is not vacuous: with THE gate disabled the same
    entries close the F25G goals. The rules' own positive site typing
    (K-SAG F25 round 2 lane T, ``typed_site``) is a second layer below the
    gate: it is lifted too, or the rules would not fire on the ill-typed
    site and the control would say nothing about the gate."""
    import jacopy.proof.kernel.extensionality as ext
    import jacopy.proof.result as result
    import jacopy.proof.strategies as strategies

    reg, eng = env["reg"], env["eng"]
    label, lhs, rhs = _refused(env)[0]
    monkeypatch.setattr(result, "goal_gate", lambda *a, **k: None)
    monkeypatch.setattr(ext, "typed_site", lambda *a, **k: True)
    assert prove(lhs, rhs, engine=eng, registry=reg, method="search").status == "CLOSED", label
    assert strategies  # the strategies' gate imports the same function


# ------------------------------------------------------------------ #
# the engine boundary: no prove entry lets an exception escape        #
# ------------------------------------------------------------------ #


def test_a_rule_that_raises_is_a_reported_residual(env):
    from jacopy.proof.expansion import Definition, ExpansionEngine

    reg, g, X = env["reg"], env["g"], env["X"]

    class Explodes(Definition):
        name = "explodes"

        def matches(self, expr):
            return expr == Act(X, g)

        def rewrite(self, expr):
            raise RuntimeError("a rule that cannot build its result")

    eng = ExpansionEngine([Explodes()])
    for method in ("expand", "search", ExpandAndSimplify(), SearchStrategy()):
        res = prove(Act(X, g), Z, engine=eng, registry=reg, method=method)
        assert res.status == "RESIDUAL" and not res.closed, method
        assert "explodes" in res.reason and "RuntimeError" in res.reason, res.reason
    with pytest.raises(ProofFailure, match="explodes"):
        show_equal(Act(X, g), Z, registry=reg, engine=eng)


def test_a_strategy_that_raises_is_a_residual(env):
    reg, eng, g = env["reg"], env["eng"], env["g"]

    class Broken(Strategy):
        def prove(self, lhs, rhs, *, registry=None, engine=None):
            raise KeyError("a strategy bug")

    res = prove(g, g, engine=eng, registry=reg, method=Broken())
    assert res.status == "RESIDUAL" and "KeyError" in res.reason
    with pytest.raises(ProofFailure, match="KeyError"):
        Broken().prove(g, g, registry=reg)
    with pytest.raises(TypeError):
        Broken().prove(g, g, nonsense=1)  # a call that does not match the signature is the caller's error


def test_head_sum_family_raises_nowhere(env):
    """F25G K2 K-1: ``MultiEval(P3 + f, X, Y)`` raised ``MultiEvalSlotError``
    from ``normalize`` and the search. Every prove entry answers."""
    reg, eng, g, X, Y, P3 = (env[k] for k in ("reg", "eng", "g", "X", "Y", "P3"))
    lhs = MultiEval(Sum(P3, g), X, Y)
    for method in ("expand", "search", ExpandAndSimplify()):
        assert prove(lhs, Z, engine=eng, registry=reg, method=method).status in ("INVALID", "RESIDUAL")


# ------------------------------------------------------------------ #
# AST ratchet                                                        #
# ------------------------------------------------------------------ #


def _library_sources():
    for path in sorted(ROOT.rglob("*.py")):
        yield path, ast.parse(path.read_text(encoding="utf-8"))


def _enclosing_functions(tree):
    out = {}
    for fn in ast.walk(tree):
        if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for n in ast.walk(fn):
                out.setdefault(id(n), []).append(fn.name)
    return out


def scan_kernel_sites(sources):
    """Every library site that sets THE seal or builds a CLOSED /
    UNVERIFIED ``ProofResult``, as ``(relative path, enclosing function)``."""
    sites = []
    for path, tree in sources:
        rel = path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else path.name
        owners = _enclosing_functions(tree)
        for n in ast.walk(tree):
            if not isinstance(n, ast.Call):
                continue
            f = n.func
            name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", None)
            seal = isinstance(f, ast.Attribute) and f.attr == "set" and getattr(f.value, "id", None) == "_SEAL"
            closed = name == "ProofResult" and any(
                k.arg == "status" and isinstance(k.value, ast.Constant) and k.value.value in ("CLOSED", "UNVERIFIED")
                for k in n.keywords)
            if seal or closed:
                fns = owners.get(id(n), ["<module>"])
                sites.append((rel, fns[-1]))
    return sites


def test_only_the_kernel_seals():
    sites = scan_kernel_sites(_library_sources())
    assert sites and set(sites) == {("proof/result.py", "certify")}, sites


def test_wrong_fix_a_second_sealing_site_is_seen(tmp_path):
    src = tmp_path / "rogue.py"
    src.write_text("def shortcut(goal):\n    return ProofResult(goal=goal, status='CLOSED')\n", encoding="utf-8")
    assert scan_kernel_sites([(src, ast.parse(src.read_text()))]) == [("rogue.py", "shortcut")]


def test_every_library_strategy_is_gated():
    import importlib
    import pkgutil

    for mod in pkgutil.walk_packages(jacopy.__path__, "jacopy."):
        if ".tests" in mod.name:
            continue
        try:
            importlib.import_module(mod.name)
        except Exception:  # noqa: BLE001 - optional dependencies
            continue
    seen = []

    def walk(cls):
        for sub in cls.__subclasses__():
            if sub.__module__.startswith("jacopy."):
                seen.append(sub)
                assert getattr(sub.prove, "__jacopy_gated__", False), sub
            walk(sub)

    walk(Strategy)
    assert SearchStrategy in seen and ExpandAndSimplify in seen


def test_a_budget_is_never_swallowed_as_a_rule_that_raised(env):
    """A nested expansion that runs out of its budget inside a rule is a
    BUDGET verdict, not "a rule raised and was not applied" (a RESIDUAL
    would hide that the run was cut short)."""
    from jacopy.errors import ExpansionBudgetExceeded
    from jacopy.proof.expansion import Definition, ExpansionEngine

    reg, g, X = env["reg"], env["g"], env["X"]

    class Nested(Definition):
        name = "nested expansion"

        def matches(self, expr):
            if expr == Act(X, g):
                raise ExpansionBudgetExceeded("ExpansionEngine did not converge within 4 steps")
            return False

        def rewrite(self, expr):  # pragma: no cover
            return expr

    res = prove(Act(X, g), Z, engine=ExpansionEngine([Nested()]), registry=reg)
    assert res.status == "BUDGET", res
    assert isinstance(ExpansionBudgetExceeded("x"), RuntimeError) and isinstance(ExpansionBudgetExceeded("x"), ProofFailure)


def test_an_exhausted_budget_is_budget_whatever_the_transcript(monkeypatch):
    """F-review-5 probe_skew_flag: a cycle of citations exhausts the step
    budget; the kernel says BUDGET and never judges the shape of a
    transcript that stopped short (there the shape judgment raised on an
    expression too deep to print and the budget became a RESIDUAL).

    The cycle is the honest Palais formula of C's own d,
    ``(d m)(u,u) = -m([u,u])``, cited backwards next to the engine that
    unrolls it again. (The probe's cycle used the d of a bare ``skew=True``
    twin, which C's engine no longer unrolls since lane T, register S-20 /
    A-1.) A shape judgment that raises is simulated: the verdict stays
    BUDGET."""
    import jacopy.proof.result as result
    from jacopy.central.algebroid import algebroid, algebroid_engine
    from jacopy.central.algebroid.calculus import algebroid_calculus
    from jacopy.central.objects import Bundle
    from jacopy.proof.theorems import TheoremDefinition

    reg = PropertyRegistry()
    C = algebroid("C", Bundle("C"), declare=("leibniz",))
    (u,) = C.sections("u")
    (m,) = forms("m", degree=1, bundle=C.bundle)
    node = MultiEval(Act(algebroid_calculus(C).d, m), u, u, slot_kind="vector")
    target = Neg(Pairing(m, C.bracket(u, u)))
    r2 = prove(node, target, engine=algebroid_engine(C, registry=reg), registry=reg)
    assert r2.closed, r2.reason
    t2 = Theorem("t2", "d_C(m)(u,u) = -m([u,u])", node, target, r2.chain).with_structural_requires(reg)

    def cycle():
        eng = algebroid_engine(C, registry=reg)
        eng.register(TheoremDefinition(t2, reverse=True))
        return prove(target, Z, engine=eng, registry=reg)

    res = cycle()
    assert res.status == "BUDGET" and not res.closed, res.reason

    def deep(*a, **k):
        raise RecursionError("maximum recursion depth exceeded")

    monkeypatch.setattr(result, "chain_shape", deep)
    res = cycle()
    assert res.status == "BUDGET" and not res.closed, res.reason
