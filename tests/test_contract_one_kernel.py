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
import re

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
    site and the control would say nothing about the gate. So is the rules'
    evaluation-slot typing (``bracket_calculus._slot_ok``, THE slot judgment
    since K-SAG F25-5)."""
    import jacopy.central.calculus.bracket_calculus as bc
    import jacopy.proof.kernel.extensionality as ext
    import jacopy.proof.result as result
    import jacopy.proof.strategies as strategies

    reg, eng = env["reg"], env["eng"]
    label, lhs, rhs = _refused(env)[0]
    monkeypatch.setattr(result, "goal_gate", lambda *a, **k: None)
    monkeypatch.setattr(ext, "typed_site", lambda *a, **k: True)
    monkeypatch.setattr(bc, "_slot_ok", lambda *a, **k: True)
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


def _module_name(path):
    """``jacopy.<…>`` for a library file, else ``None`` (a synthetic module)."""
    path = pathlib.Path(path)
    if not path.is_relative_to(ROOT):
        return None
    parts = ("jacopy",) + path.relative_to(ROOT).with_suffix("").parts
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def _bindings(tree, module, package):
    """Every library SYMBOL each name of the module may be bound to, as a
    set of dotted paths: imports (aliases and relative imports resolved),
    the module's own top-level definitions, and plain re-bindings
    ``x = <bound name>`` / ``x = getattr(<bound>, "<attr>")`` at any scope.
    Names are resolved by what they are bound to, never by how they are
    spelled (F25G2 K1 K-1)."""
    out: dict = {}

    def bind(name, dotted):
        if dotted not in out.setdefault(name, set()):
            out[name].add(dotted)
            return True
        return False

    if module is not None:
        for n in tree.body:
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                bind(n.name, f"{module}.{n.name}")
            elif isinstance(n, (ast.Assign, ast.AnnAssign)):
                for t in (n.targets if isinstance(n, ast.Assign) else [n.target]):
                    if isinstance(t, ast.Name):
                        bind(t.id, f"{module}.{t.id}")
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for a in n.names:
                if a.asname:
                    bind(a.asname, a.name)
                else:
                    bind(a.name.split(".")[0], a.name.split(".")[0])
        elif isinstance(n, ast.ImportFrom):
            base = n.module or ""
            if n.level:
                pkg = (package or "").split(".")
                if n.level > 1:
                    pkg = pkg[: len(pkg) - (n.level - 1)]
                base = ".".join(p for p in pkg + ([n.module] if n.module else []) if p)
            for a in n.names:
                bind(a.asname or a.name, f"{base}.{a.name}")
    changed = True
    while changed:  # re-bindings, to a fixpoint (x = _SEAL; y = x); sets only grow
        changed = False
        for n in ast.walk(tree):
            if isinstance(n, ast.Assign):
                for t in n.targets:
                    if isinstance(t, ast.Name):
                        for dotted in _resolve(n.value, out):
                            changed |= bind(t.id, dotted)
    return out


def _resolve(node, bound):
    """The dotted library paths ``node`` may denote under ``bound``."""
    if isinstance(node, ast.Name):
        return set(bound.get(node.id, ()))
    if isinstance(node, ast.Attribute):
        return {f"{b}.{node.attr}" for b in _resolve(node.value, bound)}
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "getattr"
            and len(node.args) >= 2 and isinstance(node.args[1], ast.Constant) and isinstance(node.args[1].value, str)):
        return {f"{b}.{node.args[1].value}" for b in _resolve(node.args[0], bound)}
    return set()


def _object_at(dotted):
    """The object a dotted path names (imported), or ``None``."""
    import importlib

    parts = dotted.split(".")
    for i in range(len(parts), 0, -1):
        try:
            obj = importlib.import_module(".".join(parts[:i]))
        except Exception:  # noqa: BLE001 - not a module prefix
            continue
        try:
            for attr in parts[i:]:
                obj = getattr(obj, attr)
        except AttributeError:
            return None
        return obj
    return None


def calls_of(sources, target):
    """Every call of the library object ``target`` (or of a method of it,
    ``target`` = ``(obj, "method")``) in ``sources``, as ``(relative path,
    enclosing function, call node)`` — by SYMBOL resolution: an alias
    (``import … as``), a module attribute (``_r._SEAL.set``), a relative
    import or a re-binding is the same symbol; a same-named object is not."""
    obj, method = target if isinstance(target, tuple) else (target, None)
    found = []
    cache: dict = {}
    for path, tree in sources:
        path = pathlib.Path(path)
        rel = path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else path.name
        module = _module_name(path)
        package = None if module is None else (module if path.name == "__init__.py" else module.rpartition(".")[0])
        bound = _bindings(tree, module, package)
        owners = _enclosing_functions(tree)
        for n in ast.walk(tree):
            if not isinstance(n, ast.Call):
                continue
            f = n.func
            if method is not None:
                if not (isinstance(f, ast.Attribute) and f.attr == method):
                    continue
                f = f.value
            for dotted in _resolve(f, bound):
                if dotted not in cache:
                    cache[dotted] = _object_at(dotted)
                if cache[dotted] is obj:
                    found.append((rel, owners.get(id(n), ["<module>"])[-1], n))
                    break
    return found


def scan_kernel_sites(sources):
    """Every library site that sets THE seal or builds a CLOSED /
    UNVERIFIED ``ProofResult``, as ``(relative path, enclosing function)``."""
    import jacopy.proof.result as result

    sources = list(sources)
    sites = [(rel, fn) for rel, fn, _ in calls_of(sources, (result._SEAL, "set"))]
    for rel, fn, n in calls_of(sources, ProofResult):
        if any(k.arg == "status" and isinstance(k.value, ast.Constant) and k.value.value in ("CLOSED", "UNVERIFIED")
               for k in n.keywords):
            sites.append((rel, fn))
    return sites


def test_only_the_kernel_seals():
    sites = scan_kernel_sites(_library_sources())
    assert sites and set(sites) == {("proof/result.py", "certify")}, sites


def test_wrong_fix_a_second_sealing_site_is_seen(tmp_path):
    src = tmp_path / "rogue.py"
    src.write_text("from jacopy.proof.result import ProofResult\n"
                   "def shortcut(goal):\n    return ProofResult(goal=goal, status='CLOSED')\n", encoding="utf-8")
    assert scan_kernel_sites([(src, ast.parse(src.read_text()))]) == [("rogue.py", "shortcut")]


@pytest.mark.parametrize("body", [
    # F25G2 K1 K-1: an aliased import and a module attribute were invisible to a by-name scan
    "from jacopy.proof.result import _SEAL as _K\ndef rogue(goal):\n    _K.set(goal)\n",
    "from jacopy.proof import result as _r\ndef rogue(goal):\n    _r._SEAL.set(goal)\n",
    "import jacopy.proof.result as R\ndef rogue(goal):\n    s = R._SEAL\n    s.set(goal)\n",
    "import jacopy.proof.result\ndef rogue(goal):\n    getattr(jacopy.proof.result, '_SEAL').set(goal)\n",
    "from jacopy.proof.result import ProofResult as PR\ndef rogue(goal):\n    return PR(goal=goal, status='CLOSED')\n",
])
def test_wrong_fix_an_aliased_sealing_site_is_seen(tmp_path, body):
    src = tmp_path / "rogue.py"
    src.write_text(body, encoding="utf-8")
    assert scan_kernel_sites([(src, ast.parse(body))]) == [("rogue.py", "rogue")], body


def test_a_same_named_seal_is_not_the_seal(tmp_path):
    """Symbol resolution, not spelling: a caller's own ``_SEAL`` is not THE seal."""
    body = "import contextvars\n_SEAL = contextvars.ContextVar('mine')\ndef ok(goal):\n    _SEAL.set(goal)\n"
    src = tmp_path / "mine.py"
    src.write_text(body, encoding="utf-8")
    assert scan_kernel_sites([(src, ast.parse(body))]) == []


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


# ------------------------------------------------------------------ #
# every step is an equality (K-SAG F25 round 3, gate K2 S-1)           #
# ------------------------------------------------------------------ #
#
# ``prove(2·g, g)`` was CLOSED "assumption-free": the expansion pipeline
# minted a REPORT ``left → simplify(left − right)`` ("residual: lhs − rhs")
# as a step; with ``left = 2·rhs`` the difference is ``rhs`` and the
# transcript replayed ``lhs → … → rhs``. A minted step is a licensed
# ``before = after`` claim; what remains of a goal is the result's
# ``residual``, never a step. The ratchets: the false families close on no
# entry and through no record built from their transcripts; every step of
# every transcript is an equality (checked numerically on the scalar
# fuzz); every minting site of the library is in the census below.


def _false_families(e):
    """Goals that are false, of the shapes a non-equality step closes:
    ``lhs = k·rhs``, ``rhs + rhs = rhs``, ``lhs = lhs − x`` (F25G2 K2 p3 /
    p3b / p5), with functions, vector fields, forms and applied operators."""
    g, h, X, Y = (e[k] for k in ("g", "h", "X", "Y"))
    two = Integer(2)
    out = []
    for nm, r in (("g", g), ("X", X), ("dg", d(g)), ("X(g)", Act(X, g)), ("X(g)Y", Product(Act(X, g), Y))):
        for k in (2, 3, -1, -2):
            out.append((f"{k}*{nm} = {nm}", Product(Integer(k), r), r))
        out.append((f"{nm} + {nm} = {nm}", Sum(r, r), r))
        out.append((f"{nm} = {nm} + {nm}", r, Sum(r, r)))
    out += [
        ("(-2)(-g) = g", Product(Integer(-2), Neg(g)), g),
        ("X(2g) = X(g)", Act(X, Product(two, g)), Act(X, g)),
        ("(2X)(g) = X(g)", Act(Product(two, X), g), Act(X, g)),
        ("g = g - h", g, Sum(g, Neg(h))),
        ("X(g) = X(g) - Y(g)", Act(X, g), Sum(Act(X, g), Neg(Act(Y, g)))),
        ("2(2g) = 2g", Product(two, Product(two, g)), Product(two, g)),
        ("g = h", g, h),
    ]
    return out


def _all_entries(e, lhs, rhs):
    from jacopy.proof.expansion import ExpansionEngine

    reg, eng = e["reg"], e["eng"]
    out = [prove(lhs, rhs, engine=eng, registry=reg), prove(lhs, rhs, registry=reg),
           prove(lhs, rhs, engine=ExpansionEngine([]), registry=reg),
           prove(lhs, rhs, engine=eng, registry=reg, simplify_normal_forms=False)]
    out += [prove(lhs, rhs, engine=eng, registry=reg, method="search", prefer=p) for p in SCORERS]
    out += [prove(lhs, rhs, engine=eng, registry=reg, method=s) for s in _strategies(e)]
    return out


def test_a_false_goal_closes_on_no_entry(env):
    reg, eng = env["reg"], env["eng"]
    for label, lhs, rhs in _false_families(env):
        statuses = [r.status for r in _all_entries(env, lhs, rhs)]
        assert not {"CLOSED", "UNVERIFIED"} & set(statuses), (label, statuses)
        with pytest.raises(ProofFailure):
            show_equal(lhs, rhs, registry=reg, engine=eng)


def test_the_residual_is_reported_not_recorded_as_a_step(env):
    """The difference of the normal forms is the result's ``residual``; the
    transcript runs from ``lhs`` and every step is an equality."""
    reg, eng, g = env["reg"], env["eng"], env["g"]
    res = prove(Product(Integer(2), g), g, engine=eng, registry=reg)
    assert res.status == "RESIDUAL" and res.residual == g, res
    assert all("residual" not in s.rule for s in _walk_steps(res.chain.steps))
    res = prove(g, env["h"], engine=eng, registry=reg)
    assert res.status == "RESIDUAL" and res.residual == Sum(g, Neg(env["h"])), res


def _walk_steps(steps):
    for s in steps:
        yield s
        yield from _walk_steps(s.children)


def test_no_record_built_from_a_residual_transcript_closes(env):
    """The transported paths (F25G2 K2 S-1): ``from_chain``, a ``Theorem``
    (``chain_replayed``), ``from_theorem``, a ``TheoremBook`` and ``cite``.
    Every step lifted out of a RESIDUAL transcript proves only what it says."""
    from jacopy.errors import LegacyTheoremError
    from jacopy.proof.theorems import TheoremBook, cite

    reg, eng, g = env["reg"], env["eng"], env["g"]
    for label, lhs, rhs in _false_families(env):
        res = prove(lhs, rhs, engine=eng, registry=reg)
        assert res.status == "RESIDUAL", (label, res.status)
        assert ProofResult.from_chain(res.chain, Goal(lhs, rhs), registry=reg).status != "CLOSED", label
        th = Theorem("false", label, lhs, rhs, res.chain).with_structural_requires(reg)
        assert not th.chain_replayed, label
        assert ProofResult.from_theorem(th, registry=reg).status not in ("CLOSED", "UNVERIFIED"), label
        book = TheoremBook()
        try:
            book.add(th)
        except LegacyTheoremError:
            pass  # an empty chain for a non-trivial claim: not a proof at all
        else:
            assert not book.is_chain_replayed("false"), label
            with pytest.raises(LegacyTheoremError):
                cite(tangent_engine(registry=reg), book, "false")
        # every step of the transcript, spliced alone into a record of its
        # own claim, is a record of a TRUE equality: its claim closes only
        # where it is one (it is never a step between unequal sides)
        for s in _walk_steps(res.chain.steps):
            spliced = ProofResult.from_chain(ProofChain([s]), Goal(s.before, s.after), registry=reg)
            if spliced.status == "CLOSED":
                assert prove(s.before, s.after, engine=eng, registry=reg, method="search").status == "CLOSED", \
                    (label, s.rule)
    # the citation route: a book never takes the false record, so the false
    # consequence ``4g = 2g`` is not citable
    two = Integer(2)
    res = prove(Product(two, g), g, engine=eng, registry=reg)
    th = Theorem("two_g_is_g", "2g = g", Product(two, g), g, res.chain).with_structural_requires(reg)
    book = TheoremBook()
    book.add(th, unverified=True)
    with pytest.raises(LegacyTheoremError):
        cite(tangent_engine(registry=reg), book, "two_g_is_g")
    cited = cite(tangent_engine(registry=reg), book, "two_g_is_g", allow_legacy=True)
    out = prove(Product(two, Product(two, g)), Product(two, g), engine=cited, registry=reg)
    assert out.status != "CLOSED", out


def _scalar_value(e, point):
    from fractions import Fraction

    if isinstance(e, Integer):
        return Fraction(int(e._repr_inner()))
    if isinstance(e, Neg):
        return -_scalar_value(e.children[0], point)
    if isinstance(e, Sum):
        return sum((_scalar_value(c, point) for c in e.children), Fraction(0))
    if isinstance(e, Product):
        out = Fraction(1)
        for c in e.children:
            out *= _scalar_value(c, point)
        return out
    return point[e]


def test_every_step_of_every_transcript_is_an_equality(env):
    """Seeded scalar fuzz over ``g, h`` (F25G2 K2 p3b): each step of each
    transcript (children included), on every method, holds at random
    rational points; no false goal closes."""
    import random
    from fractions import Fraction

    reg, eng, g, h = env["reg"], env["eng"], env["g"], env["h"]
    rng = random.Random(20261028)

    def gen(depth):
        if depth == 0 or rng.random() < 0.3:
            c = rng.choice(["g", "h", "n"])
            return {"g": g, "h": h}.get(c) or Integer(rng.choice([-1, 2, 3]))
        op = rng.choice(["sum", "prod", "neg"])
        if op == "neg":
            return Neg(gen(depth - 1))
        a, b = gen(depth - 1), gen(depth - 1)
        return Sum(a, b) if op == "sum" else Product(a, b)

    points = [{g: Fraction(rng.randint(-9, 9), rng.randint(1, 5)), h: Fraction(rng.randint(-9, 9), rng.randint(1, 5))}
              for _ in range(3)]
    checked = 0
    for _ in range(120):
        lhs, rhs = gen(3), gen(2)
        true = all(_scalar_value(lhs, p) == _scalar_value(rhs, p) for p in points)
        for method in ("expand", "search", ExpandAndSimplify()):
            res = prove(lhs, rhs, engine=eng, registry=reg, method=method)
            if res.status in ("CLOSED", "UNVERIFIED"):
                assert true, (lhs, rhs, method, res.status)
            for s in _walk_steps(res.chain.steps):
                for p in points:
                    assert _scalar_value(s.before, p) == _scalar_value(s.after, p), (s.rule, s.before, s.after)
                checked += 1
    assert checked > 50


#: THE census of the library's minting sites (``jacopy.proof.step._mint``):
#: ``(path, enclosing function) → (calls, why the minted step is an
#: EQUALITY before = after)``. A minted step is a licensed rewrite; a new
#: site is classified here or the ratchet fails.
MINT_SITES = {
    ("proof/expansion.py", "_build_step"): (2, "the library engine's fired rule: the rule's own rewrite before → after; "
                                               "in foundational mode a cited theorem's identity note expr → expr (C M-2)"),
    ("proof/kernel/form_agreement.py", "prove"): (4, "agreement on k generic vector fields (equality of k-forms) / on a "
                                                      "generic 1-form (equality of vectors) and the evaluated check, "
                                                      "each minted over certified_premise"),
    ("proof/kernel/record.py", "_infer"): (1, "a kernel inference of the closed set INFERENCE_NAMES (equality logic), re-run by its checker"),
    ("proof/normalize.py", "apply"): (1, "a LIBRARY normalization pass: after = pass(before)"),
    ("proof/result.py", "_whole_step"): (1, "congruence: the whole-expression form of a minted local equality"),
    ("proof/result.py", "_reversed_step"): (1, "symmetry: a minted equality read backwards"),
    ("proof/result.py", "gate_declarations_step"): (1, "an identity start → start carrying the gate's declarations"),
    ("proof/result.py", "step_conditions_step"):
        (1, "an identity start → start carrying the conditions of the chain's intermediate powers (pilot P1)"),
    ("proof/result.py", "_prove"): (3, "left → right where simplify(left − right) = 0; left → right where it is the zero "
                                       "polynomial in its atoms (THE scalar polynomial judge, K-SAG F26-MEK item 5, K5-b); "
                                       "the simplification of the difference (a side computation)"),
    ("proof/search.py", "_sweep_moves"): (2, "the product-rule and simplify passes on the whole expression"),
    ("proof/strategies.py", "prove"): (2, "agreement on generators (an OnDomain equality) and its per-generator checks"),
    ("proof/strategies.py", "prove_jacobi"): (2, "the base bracket's definition; the canonical-form pipeline"),
    ("proof/theorems.py", "rewrite"): (1, "the modulo normalization expr − lhs → NF(expr − lhs)"),
    ("proof/verifier.py", "_recorded_unfold"): (1, "bracket nodes expanded by definition (one helper for prove_jacobi "
                                                  "and prove_equivalence, K4X-A K-3)"),
}


def scan_mint_sites(sources):
    from collections import Counter

    from jacopy.proof.step import _mint

    return Counter((rel, fn) for rel, fn, _ in calls_of(list(sources), _mint))


def _reports_a_residual(call):
    """A minted ``ProofStep(…)`` literal whose rule / key / justification
    names a residual: a report, not an equality."""
    for n in ast.walk(call):
        if isinstance(n, ast.Call) and getattr(n.func, "id", getattr(n.func, "attr", None)) == "ProofStep":
            for k in n.keywords:
                for c in ast.walk(k.value):
                    if isinstance(c, ast.Constant) and isinstance(c.value, str) and "residual" in c.value.lower():
                        return True
    return False


def test_every_minting_site_is_an_equality_producer():
    from jacopy.proof.step import _mint

    sources = list(_library_sources())
    seen = scan_mint_sites(sources)
    assert {k: n for k, n in seen.items()} == {k: v[0] for k, v in MINT_SITES.items()}, seen
    bad = [(rel, fn) for rel, fn, n in calls_of(sources, _mint) if _reports_a_residual(n)]
    assert not bad, bad


@pytest.mark.parametrize("body", [
    "from jacopy.proof.step import ProofStep, _mint as m\n"
    "def rogue(l, r):\n    return m(ProofStep(l, r, rule='residual: lhs - rhs'))\n",
    "from jacopy.proof import step as S\n"
    "def rogue(l, r):\n    return S._mint(S.ProofStep(l, r, rule='x', key=('pass', 'residual')))\n",
])
def test_wrong_fix_a_minted_report_is_seen(tmp_path, body):
    from jacopy.proof.step import _mint

    src = tmp_path / "rogue.py"
    src.write_text(body, encoding="utf-8")
    sources = [(src, ast.parse(body))]
    assert scan_mint_sites(sources) == {("rogue.py", "rogue"): 1}
    assert [_reports_a_residual(n) for _, _, n in calls_of(sources, _mint)] == [True]


# ------------------------------------------------------------------ #
# R-8: a sealed status is the kernel's (F25G2 T1 K-1)                  #
# ------------------------------------------------------------------ #


def scan_sealed_status_literals(sources):
    """Every ``"CLOSED"`` / ``"UNVERIFIED"`` literal outside a comparison
    (``status == "CLOSED"``, ``in ("CLOSED", …)`` are reads) and outside
    THE kernel module: a site that would BUILD a sealed status."""
    out = []
    for path, tree in sources:
        path = pathlib.Path(path)
        rel = path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else path.name
        if rel == "proof/result.py":
            continue
        parents = {}
        for n in ast.walk(tree):
            for c in ast.iter_child_nodes(n):
                parents[c] = n
        owners = _enclosing_functions(tree)
        for n in ast.walk(tree):
            if isinstance(n, ast.Constant) and n.value in ("CLOSED", "UNVERIFIED"):
                q = parents.get(n)
                while isinstance(q, (ast.Tuple, ast.List, ast.Set)):
                    q = parents.get(q)
                if isinstance(q, ast.Compare):
                    continue
                if isinstance(q, ast.Assign) and all(isinstance(t, ast.Name) and t.id == "_SEALED" for t in q.targets):
                    continue  # research/axiom_suite.py: the names it refuses without a kernel verdict
                out.append((rel, owners.get(id(n), ["<module>"])[-1], n.lineno))
    return out


def test_only_the_kernel_builds_a_sealed_status():
    assert scan_sealed_status_literals(_library_sources()) == []


def test_wrong_fix_a_sealed_status_built_outside_is_seen(tmp_path):
    body = ("def check(ok):\n    return Report('x', 'CLOSED' if ok else 'RESIDUAL')\n"
            "def read(r):\n    return r.status == 'CLOSED' or r.status in ('UNVERIFIED',)\n")
    src = tmp_path / "rogue.py"
    src.write_text(body, encoding="utf-8")
    assert [(rel, fn) for rel, fn, _ in scan_sealed_status_literals([(src, ast.parse(body))])] == [("rogue.py", "check")]


def test_an_axiom_suite_verdict_is_the_kernels(env):
    """``research.AxiomSuite``'s CLOSED is THE kernel's verdict on the
    component (its requirements included), never a normal form compared to 0."""
    from jacopy.research.axiom_suite import CheckResult

    reg, g = env["reg"], env["g"]
    with pytest.raises(ValueError, match="kernel"):
        CheckResult("x", "c", "CLOSED", 0.0)
    res = prove(g, g, registry=reg)
    with pytest.raises(ValueError, match="kernel"):
        CheckResult("x", "c", "RESIDUAL", 0.0, result=res, goal=res.goal)
    ok = CheckResult("x", "c", res.status, 0.0, result=res, goal=res.goal)
    assert ok.closed and ok.requires == res.requires
    # the verdict is bound to the component's goal (T2b K-N3): an unrelated
    # CLOSED result, or one without the component's goal, is refused
    from jacopy.proof.result import Goal

    with pytest.raises(ValueError, match="goal"):
        CheckResult("Jacobi", "slot (a,b,c)", res.status, 0.0, result=res, goal=Goal(env["h"], Integer(0)))
    with pytest.raises(ValueError, match="goal"):
        CheckResult("Jacobi", "slot (a,b,c)", res.status, 0.0, result=res)


# ------------------------------------------------------------------ #
# the gate is inside THE engine boundary (F25G2 K2 K-1)                #
# ------------------------------------------------------------------ #


def _deep(g, h, depth):
    e = g
    for i in range(depth):
        e = Sum(e, Neg(h)) if i % 2 else Product(e, h)
    return e


@pytest.mark.parametrize("depth", [400, 1500])
def test_a_goal_too_deep_to_type_is_a_reported_residual(env, depth):
    """``RecursionError`` in the gate's recursive judgments escaped every
    entry; it is a RESIDUAL naming it — on ``prove`` with every method, the
    strategies' own gated ``prove`` (a ProofFailure), ``show_equal`` and
    the kernel itself."""
    reg, eng, g, h = env["reg"], env["eng"], env["g"], env["h"]
    e = _deep(g, h, depth)
    # the depth guard that trips first is either Python's recursion limit or the library's own identity-graph
    # depth guard (JacoPyValueError "nested deeper than 1000 levels"): since the gate's power walk no longer
    # hashes deep trees (K-SAG F25-6 pilot P1), a 1500-deep goal reaches the latter first. Both are reported.
    too_deep = "RecursionError|nested deeper than"

    def reported(reason: str) -> bool:
        return re.search(too_deep, reason) is not None

    for method in ("expand", "search", ExpandAndSimplify()):
        for rhs in (e, Z):
            res = prove(e, rhs, engine=eng, registry=reg, method=method)
            assert res.status == "RESIDUAL" and reported(res.reason), (method, res.status, res.reason)
    with pytest.raises(ProofFailure, match=too_deep):
        ExpandAndSimplify().prove(e, Z, registry=reg, engine=eng)
    with pytest.raises(ProofFailure, match=too_deep):
        show_equal(e, e, registry=reg, engine=eng)
    res = certify(Goal(e, e), ProofChain([]), registry=reg)
    assert res.status == "RESIDUAL" and reported(res.reason)
    verdict = goal_gate(e, Z, reg)
    assert verdict[0] == "RESIDUAL" and reported(verdict[1])


def test_a_strategy_whose_gate_generators_raises_is_a_residual(env):
    reg, eng, g, h = env["reg"], env["eng"], env["g"], env["h"]

    class BadGenerators(Strategy):
        def gate_generators(self, lhs, rhs):
            raise ValueError("gate_generators boom")

        def prove(self, lhs, rhs, *, registry=None, engine=None):
            return ProofChain([])

    res = prove(g, g, engine=eng, registry=reg, method=BadGenerators())
    assert res.status == "RESIDUAL" and "gate_generators" in res.reason and "ValueError" in res.reason, res.reason
    with pytest.raises(ProofFailure, match="gate_generators"):
        BadGenerators().prove(g, g, registry=reg, engine=eng)
    with pytest.raises(ProofFailure, match="gate_generators"):
        show_equal(g, g, registry=reg, engine=eng, strategy=BadGenerators())
    assert not prove(g, h, engine=eng, registry=reg, method=BadGenerators()).closed


def test_wrong_fix_the_gate_outside_the_boundary_escapes(env, monkeypatch):
    """The control: a typing judgment that raises is what the boundary
    catches — the judgment itself still raises (the F25G2 K2 K-1 path), the
    gate and every entry answer RESIDUAL."""
    import jacopy.proof.result as result

    reg, g = env["reg"], env["g"]
    real = result.check_goal

    def raising(*a, **k):
        raise RecursionError("maximum recursion depth exceeded")

    monkeypatch.setattr(result, "check_goal", raising)
    with pytest.raises(RecursionError):
        result.check_goal(g, g, reg)
    assert goal_gate(g, g, reg)[0] == "RESIDUAL"
    assert prove(g, g, registry=reg).status == "RESIDUAL"
    monkeypatch.setattr(result, "check_goal", real)
    assert prove(g, g, registry=reg).closed


# ------------------------------------------------------------------ #
# entry contracts: a verdict has no truth value; a strategy is a       #
# Strategy (F25G2 K2 K-2, K-3)                                         #
# ------------------------------------------------------------------ #


def test_a_verdict_has_no_truth_value(env):
    reg, eng, g, h, a = env["reg"], env["eng"], env["g"], env["h"], env["a"]
    invalid = prove(Pairing(a, g), Z, engine=eng, registry=reg)
    assert invalid.status == "INVALID"
    closed = prove(g, g, engine=eng, registry=reg)
    for res in (invalid, closed, prove(g, h, engine=eng, registry=reg)):
        with pytest.raises(TypeError, match="closed"):
            bool(res)
        with pytest.raises(TypeError):
            if res:  # noqa: SIM108 - the idiom the old API made silently true
                pass
    assert closed.closed and not invalid.closed and closed.require() is closed.chain


@pytest.mark.parametrize("entry", ["show_equal", "prove_jacobi", "prove_equivalence", "agreement", "operator_equation"])
def test_every_entry_refuses_a_non_strategy(env, entry):
    """``show_equal(strategy=…)`` ran any object's ``prove`` (no automatic
    gate: not a Strategy); every entry asks what ``prove(method=…)`` asks."""
    from jacopy.proof.verifier import prove_equivalence, prove_jacobi

    reg, eng, g, h = env["reg"], env["eng"], env["g"], env["h"]

    class NotAStrategy:
        def prove(self, lhs, rhs, *, registry=None, engine=None):
            return ProofChain([])

    class Functions:
        generators = (g,)

    bad = NotAStrategy()
    with pytest.raises(ValueError, match="Strategy"):
        prove(g, h, engine=eng, registry=reg, method=bad)
    with pytest.raises(ValueError, match="Strategy"):
        if entry == "show_equal":
            show_equal(g, h, registry=reg, engine=eng, strategy=bad)
        elif entry == "prove_jacobi":
            prove_jacobi(None, g, g, g, registry=reg, strategy=bad)  # asked before the bracket is read
        elif entry == "prove_equivalence":
            prove_equivalence(g, h, registry=reg, engine=eng, strategy=bad)
        elif entry == "agreement":
            AgreementOnGenerators(Functions(), sub_strategy=bad)
        else:
            prove_operator_equation(g, h, Functions(), registry=reg, engine=eng, sub_strategy=bad)
